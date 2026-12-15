"""BSD quadrants → calibrated slopes → height, compared with AFM, with uncertainty.

Steps (``bsd_height``):

1. Quadrant sum (composition) and normalised differences ``Dx, Dy``.
2. AFM height warped onto the SE/BSD grid with the saved registration.
3. Calibrate ``[∂z/∂x, ∂z/∂y] = G·[Dx, Dy] + c`` on the overlap (robust fit,
   block bootstrap), plus a 2-fold *spatial* cross-validation (fit on one half
   of the overlap, evaluate on the other) so reported errors are not in-sample.
4. Frankot–Chellappa integration over the whole BSD field, plane removed.
5. Error maps vs AFM; same comparison for the instrument's saved
   shape-from-shading height.
6. Uncertainty: Monte Carlo of detector noise (signal-dependent σ per
   quadrant, propagated exactly through the normalisation) and calibration
   parameters (bootstrap draws) through the integrator; an additional scalar
   model-error term is estimated from the cross-validated residual.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..loaders.channel import Field
from ..registration.transforms import PairResult, frame_groups, warp_to_reference
from ..uncertainty.noise import fit_noise_model
from ..uncertainty.propagate import difference_signal_variance, monte_carlo_sigma
from .calibrate import afm_slopes, fit_height_calibration, fit_slope_calibration, smooth
from .integrate import frankot_chellappa, remove_plane
from .quadrants import QUADS, quadrant_signals


@dataclass
class HeightConfig:
    """Parameters for :func:`bsd_height`."""

    afm_key: str | None = None         # default: best processed AFM height
    calibration: str = "slope"         # "slope" or "height" (integrate-then-calibrate); see README
    calib_smooth_px: float = 4.0       # smoothing of D and AFM slopes for the fit (noise vs dilution)
    erode_px: int = 6                  # shrink overlap to avoid warp borders
    mc_samples: int = 24
    seed: int = 0
    highpass_um: float = 2.0           # scale separating "shape" from "long-wavelength" error
    edge_quantile: float = 0.97        # composition-edge mask threshold


@dataclass
class HeightResult:
    """All maps are on the SE/BSD reference grid (µm unless stated)."""

    sample: str
    field: str
    z_bsd: np.ndarray
    z_afm: np.ndarray
    z_instrument: np.ndarray | None
    error: np.ndarray                  # z_afm - z_bsd (plane removed in overlap), NaN outside
    sigma: dict[str, np.ndarray]
    overlap: np.ndarray
    edge_mask: np.ndarray
    signals: dict[str, np.ndarray]
    metrics: dict = field(default_factory=dict)


def _pick_afm(fld: Field, key: str | None) -> str:
    if key:
        return key
    c = [x for x in fld.by_modality("AFM_HEIGHT") if x.attrs.get("source") != "fire"]
    if not c:
        c = fld.by_modality("AFM_HEIGHT")
    c.sort(key=lambda x: (x.attrs.get("processing") != "processed", x.attrs.get("direction") != "trace", x.key))
    return c[0].key


def _group_of(fld: Field, key: str) -> str:
    return next(g.name for g in frame_groups(fld) if key in g.keys)


def _compare(z_ref: np.ndarray, z_est: np.ndarray, mask: np.ndarray, hp_px: float,
             fit_gain: bool = False) -> dict:
    """Plane-removed comparison of an estimate with the reference height."""
    m = mask & np.isfinite(z_ref) & np.isfinite(z_est)
    yy, xx = np.indices(z_ref.shape)
    cols = [z_est[m], np.ones(m.sum()), xx[m], yy[m]] if fit_gain else [np.ones(m.sum()), xx[m], yy[m]]
    A = np.c_[tuple(cols)]
    coef, *_ = np.linalg.lstsq(A, z_ref[m] - (0 if fit_gain else z_est[m]), rcond=None)
    gain = float(coef[0]) if fit_gain else 1.0
    plane = coef[-3] + coef[-2] * xx + coef[-1] * yy
    err = np.full(z_ref.shape, np.nan, np.float32)
    err[m] = (z_ref - gain * z_est - plane)[m]
    zr = z_ref[m] - (coef[-3] + coef[-2] * xx[m] + coef[-1] * yy[m])
    e = err[m]
    r = float(np.corrcoef(z_ref[m] - plane[m], gain * z_est[m])[0, 1])
    # high-pass (shape) error
    hp = lambda a: a - cv2.GaussianBlur(np.where(m, a, 0).astype(np.float32), (0, 0), hp_px) / \
        np.maximum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), hp_px), 1e-6)
    e_hp = hp(np.where(m, err, 0))[m]
    ref_hp = hp(np.where(m, z_ref - plane, 0))[m]
    return {"rmse_um": float(np.sqrt(np.mean(e ** 2))), "mae_um": float(np.mean(np.abs(e))),
            "afm_rms_um": float(np.sqrt(np.mean((zr - zr.mean()) ** 2))),
            "relative_rmse": float(np.sqrt(np.mean(e ** 2)) / max(np.std(zr), 1e-12)),
            "pearson_r": r, "fitted_gain": gain,
            "rmse_highpass_um": float(np.sqrt(np.mean(e_hp ** 2))),
            "afm_rms_highpass_um": float(np.sqrt(np.mean(ref_hp ** 2))),
            "n_pixels": int(m.sum())}, err


def bsd_height(fld: Field, reg: dict[str, PairResult], cfg: HeightConfig | None = None) -> HeightResult:
    """Run the full BSD→height→AFM comparison for one field."""
    cfg = cfg or HeightConfig()
    ref = fld[fld.reference]
    ref_group = next(g for g in frame_groups(fld) if g.name == "REF")
    qs = quadrant_signals(fld)
    if any(k not in ref_group.keys for k in qs.keys.values()):
        raise ValueError("BSD quadrants are not in the reference frame; register them first")
    dy_um, dx_um = (abs(v) for v in ref.pixel_size_um)

    # ---- AFM on the reference grid
    akey = _pick_afm(fld, cfg.afm_key)
    afm = fld[akey]
    res = reg[_group_of(fld, akey)]
    z_native = np.asarray(afm.data, np.float32)
    notes = []
    if afm.attrs.get("processing") != "processed":
        z_native = z_native - np.nanmedian(z_native, axis=1, keepdims=True)  # align rows
        notes.append("AFM not processed in export: rows median-aligned before use")
    z_afm = warp_to_reference(z_native, res.T, ref.shape)
    if res.status != "registered":
        notes.append("AFM registration is nominal only: comparison is unreliable")
    afm_pitch = max(abs(afm.pixel_size_um[0]), abs(afm.pixel_size_um[1]))
    sig_s = 0.5 * afm_pitch / dx_um  # match BSD to AFM lateral resolution
    overlap = np.isfinite(z_afm) & qs.valid
    overlap = cv2.erode(overlap.astype(np.uint8), np.ones((2 * cfg.erode_px + 1,) * 2, np.uint8)).astype(bool)
    z_afm = np.where(overlap, z_afm, np.nan)

    # ---- calibration (full overlap + 2-fold spatial CV)
    def integrate(p, q):
        return frankot_chellappa(p, q, dx_um, dy_um)

    s_cal = max(sig_s, cfg.calib_smooth_px)
    gx, gy = afm_slopes(z_afm, dx_um, dy_um, s_cal)
    dxs, dys = smooth(qs.dx, s_cal), smooth(qs.dy, s_cal)
    zero = np.zeros_like(qs.dx)
    basis = [integrate(qs.dx, zero), integrate(qs.dy, zero), integrate(zero, qs.dx), integrate(zero, qs.dy)]
    basis_s = [smooth(b, sig_s) for b in basis]

    def fit(mask, n_boot=200, domain=cfg.calibration):
        if domain == "height":
            return fit_height_calibration(basis_s, z_afm, mask, n_boot=n_boot, seed=cfg.seed)
        return fit_slope_calibration(dxs, dys, gx, gy, mask, n_boot=n_boot, seed=cfg.seed)

    def height_from(c) -> np.ndarray:
        if c.info.get("domain") == "height":  # same result, no re-integration needed
            z = sum(g * b for g, b in zip(c.G.ravel(), basis))
            return remove_plane(z, qs.valid)
        p, q = c.apply(qs.dx, qs.dy)
        return remove_plane(integrate(p, q), qs.valid)

    hp_px = cfg.highpass_um / dx_um
    results_by_domain = {}
    for domain in ("height", "slope"):
        c_d = fit(overlap, domain=domain)
        z_d = height_from(c_d)
        m_d, err_d = _compare(z_afm, smooth(z_d, sig_s), overlap, hp_px)
        folds = []
        cols = np.where(overlap.any(0))[0]
        mid = int(np.median(cols))
        cv_err = np.full(z_afm.shape, np.nan, np.float32)
        for train_left in (True, False):
            tr, te = overlap.copy(), overlap.copy()
            if train_left:
                tr[:, mid:] = False
                te[:, :mid] = False
            else:
                tr[:, :mid] = False
                te[:, mid:] = False
            try:
                c_f = fit(tr, n_boot=20, domain=domain)
            except ValueError:
                continue
            mf, ef = _compare(z_afm, smooth(height_from(c_f), sig_s), te, hp_px)
            cv_err[te] = ef[te]
            folds.append({"train": "left" if train_left else "right", "G": c_f.G.tolist(), **mf})
        cv_rmse = float(np.sqrt(np.mean([f["rmse_um"] ** 2 for f in folds]))) if folds else float("nan")
        results_by_domain[domain] = (c_d, z_d, m_d, err_d, folds, cv_rmse, cv_err)
    cal, z_bsd, m_all, err, folds, cv_rmse, cv_err = results_by_domain[cfg.calibration]
    other = "slope" if cfg.calibration == "height" else "height"
    m_gain, _ = _compare(z_afm, smooth(z_bsd, sig_s), overlap, hp_px, fit_gain=True)
    alt = {"calibration": results_by_domain[other][0].to_dict(), "vs_afm_in_sample": results_by_domain[other][2],
           "cv_rmse_um": results_by_domain[other][5]}

    # ---- instrument shape-from-shading for comparison
    z_inst, m_inst, m_inst_gain = None, None, None
    inst = fld.by_modality("BSD_HEIGHT")
    if inst:
        z_inst = np.where(qs.valid, inst[0].data, np.nan).astype(np.float32)
        m_inst, _ = _compare(z_afm, smooth(np.nan_to_num(z_inst), sig_s), overlap, hp_px)
        m_inst_gain, _ = _compare(z_afm, smooth(np.nan_to_num(z_inst), sig_s), overlap, hp_px, fit_gain=True)
        # baseline: instrument SfS scaled by ONE gain fitted on the train half, scored on the other
        zi_s = smooth(np.nan_to_num(z_inst), sig_s)
        cols_i = np.where(overlap.any(0))[0]
        mid_i = int(np.median(cols_i))
        e2 = []
        for left in (True, False):
            tr, te = overlap.copy(), overlap.copy()
            if left:
                tr[:, mid_i:] = False
                te[:, :mid_i] = False
            else:
                tr[:, :mid_i] = False
                te[:, mid_i:] = False
            g = _compare(z_afm, zi_s, tr, hp_px, fit_gain=True)[0]["fitted_gain"]
            e2.append(_compare(z_afm, g * zi_s, te, hp_px)[0]["rmse_um"] ** 2)
        m_inst_gain["cv_rmse_um_single_gain"] = float(np.sqrt(np.mean(e2)))

    # ---- uncertainty
    nm = {q: fit_noise_model(fld[qs.keys[q]].data) for q in QUADS}
    sig_q = {q: nm[q](qs.quads[q]) for q in QUADS}
    vdx, vdy = difference_signal_variance(qs.quads, sig_q)
    p0, q0 = cal.apply(qs.dx, qs.dy)

    def noise_draw(rng):
        pert = {q: qs.quads[q] + rng.standard_normal(qs.quads[q].shape).astype(np.float32) * sig_q[q] for q in QUADS}
        S = sum(pert.values())
        ddx = ((pert["NE"] + pert["SE"]) - (pert["NW"] + pert["SW"])) / S
        ddy = ((pert["NE"] + pert["NW"]) - (pert["SE"] + pert["SW"])) / S
        p, q = cal.apply(ddx, ddy)
        return p - p0, q - q0

    def calib_draw(rng):
        b = int(rng.integers(0, len(cal.boot_G)))
        p, q = cal.apply(qs.dx, qs.dy, cal.boot_G[b], cal.boot_c[b])
        return p - p0, q - q0

    pp = lambda z: remove_plane(z, qs.valid)
    sig = monte_carlo_sigma(integrate, {"noise": noise_draw, "calib": calib_draw}, n=cfg.mc_samples,
                            seed=cfg.seed, postprocess=pp)
    # noise is white per pixel; compare with AFM-resolution heights -> smoothed σ is what matters there,
    # but we report the native-resolution σ (conservative).
    # ---- composition edges (where the first-order model is least valid)
    Sn = smooth(qs.total / np.nanmedian(qs.total), 1.5)
    gS = np.hypot(*np.gradient(Sn))
    edge = gS > np.quantile(gS[qs.valid], cfg.edge_quantile)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    e_ov = err[overlap]
    on_edge = edge[overlap]
    # model-error term: CV residual variance not explained by noise+calibration,
    # estimated separately on and off composition edges (spatially varying σ)
    sigma_model = np.zeros_like(z_bsd, dtype=np.float32)
    model_terms = {}
    for name, cls in (("edges", edge), ("off_edges", ~edge)):
        sel = overlap & cls & np.isfinite(cv_err)
        if sel.sum() < 50:
            sel = overlap & np.isfinite(cv_err)
        v = float(np.mean(cv_err[sel] ** 2) - np.mean(sig["sigma_total"][sel] ** 2))
        model_terms[name] = float(np.sqrt(max(v, 0.0)))
        sigma_model[cls] = model_terms[name]
    sig["sigma_model"] = sigma_model
    sig["sigma_predicted"] = np.sqrt(sig["sigma_total"] ** 2 + sigma_model ** 2).astype(np.float32)
    cv_ov = overlap & np.isfinite(cv_err)

    def within(s, e=cv_err, m=cv_ov):
        return float(np.mean(np.abs(e[m]) <= 2 * s[m])) if m.any() else float("nan")

    metrics = {
        "afm_key": akey, "afm_group_status": res.status, "afm_pitch_um": afm_pitch, "bsd_pitch_um": dx_um,
        "calibration": cal.to_dict(),
        "alternative_calibration": {"domain": other, **alt},
        "vs_afm_in_sample": m_all, "vs_afm_gain_fitted": m_gain,
        "cross_validation": {"folds": folds, "rmse_um": cv_rmse},
        "instrument_sfs_vs_afm": m_inst, "instrument_sfs_vs_afm_gain_fitted": m_inst_gain,
        "uncertainty": {
            "noise_model_global_sigma": {q: nm[q].global_sigma for q in QUADS},
            "median_slope_noise_sigma_Dx": float(np.sqrt(np.median(vdx))),
            "median_slope_noise_sigma_Dy": float(np.sqrt(np.median(vdy))),
            "rms_sigma_noise_um": float(np.sqrt(np.mean(sig["sigma_noise"][qs.valid] ** 2))),
            "rms_sigma_calib_um": float(np.sqrt(np.mean(sig["sigma_calib"][qs.valid] ** 2))),
            "sigma_model_um": model_terms,
            "coverage_2sigma_noise_calib_only_cv": within(sig["sigma_total"]),
            "coverage_2sigma_with_model_term_cv": within(sig["sigma_predicted"]),
            "note": "coverage = fraction of held-out (CV) pixels with |error| <= 2σ; the model term is "
                    "estimated from the same CV residuals, so its coverage is calibrated by construction "
                    "on average and informative mainly per class (edges vs off-edges).",
            "mc_samples": cfg.mc_samples, "seed": cfg.seed},
        "composition_edges": {
            "fraction_of_overlap": float(on_edge.mean()) if on_edge.size else float("nan"),
            "rmse_on_edges_um": float(np.sqrt(np.mean(e_ov[on_edge] ** 2))) if on_edge.any() else float("nan"),
            "rmse_off_edges_um": float(np.sqrt(np.mean(e_ov[~on_edge] ** 2))) if (~on_edge).any() else float("nan")},
        "notes": notes,
    }
    return HeightResult(fld.sample, fld.name, z_bsd, z_afm, z_inst, err, sig, overlap, edge,
                        {"composition": qs.total, "Dx": qs.dx, "Dy": qs.dy,
                         "slope_noise_Dx": np.sqrt(vdx), "slope_noise_Dy": np.sqrt(vdy)}, metrics)
