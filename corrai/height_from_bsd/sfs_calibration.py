"""Rescale the instrument's shape-from-shading (SfS) height with AFM.

The FusionScope SfS map has good *shape* but an unreliable absolute scale
(the stored "processed" map passes an "Auto Adjust" step and is offset to
min = 0). Model, fitted in the AFM overlap only:

    z_AFM ≈ g · z_SfS + background(x, y)

i.e. one gain plus a low-order background (quadratic by default; it absorbs
offset, tilt and the bowl-shaped long-wavelength distortion of the SfS map,
which neither instrument fixes absolutely). A per-phase gain was tested and
did not help (see README). Errors come from a 2-fold spatial
cross-validation; uncertainty per pixel combines

* σ_noise – SfS pixel noise (Immerkær estimate) × g,
* σ_calib – conservative gain uncertainty × |plane-removed SfS height|, where
  the gain uncertainty is max(block-bootstrap std, half the difference between
  the gains fitted on the two CV halves) – the bootstrap alone proved far too
  optimistic on the polymer,
* σ_model – CV residual variance not explained by the two above, estimated
  separately on and off composition edges.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..loaders.channel import Field
from ..registration.transforms import PairResult, frame_groups, warp_to_reference
from ..uncertainty.noise import immerkaer_sigma
from .calibrate import smooth
from .integrate import remove_plane
from .pipeline import _compare, _group_of, _pick_afm


@dataclass
class SfsCalibration:
    """Result of :func:`calibrate_sfs` (maps on the SE/BSD reference grid, µm)."""

    sample: str
    field: str
    gain: float
    gain_std: float
    z_calibrated: np.ndarray          # g · z_SfS, plane removed over the valid field
    z_afm: np.ndarray
    error_cv: np.ndarray              # held-out (CV) error map, NaN outside overlap
    sigma: dict[str, np.ndarray]
    overlap: np.ndarray
    edge_mask: np.ndarray
    metrics: dict = field(default_factory=dict)


def afm_on_reference(fld: Field, reg: dict[str, PairResult], afm_key: str | None = None,
                     erode_px: int = 6) -> tuple[np.ndarray, np.ndarray, float, str, list[str], PairResult]:
    """AFM height warped onto the reference grid, plus the eroded overlap mask.

    Returns ``(z_afm, overlap, afm_pitch_um, afm_key, notes, registration)``.
    """
    ref = fld[fld.reference]
    key = _pick_afm(fld, afm_key)
    afm = fld[key]
    res = reg[_group_of(fld, key)]
    z = np.asarray(afm.data, np.float32)
    notes = []
    if afm.attrs.get("processing") != "processed":
        z = z - np.nanmedian(z, axis=1, keepdims=True)
        notes.append("AFM not processed in export: rows median-aligned before use")
    if res.status != "registered":
        notes.append("AFM registration is nominal only: comparison is unreliable")
    z_ref = warp_to_reference(z, res.T, ref.shape)
    ov = np.isfinite(z_ref)
    ov = cv2.erode(ov.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8)).astype(bool)
    pitch = max(abs(afm.pixel_size_um[0]), abs(afm.pixel_size_um[1]))
    return np.where(ov, z_ref, np.nan).astype(np.float32), ov, pitch, key, notes, res


def _design(z_est: np.ndarray, mask: np.ndarray, background: str = "quadratic") -> np.ndarray:
    yy, xx = np.nonzero(mask)
    X, Y = xx / mask.shape[1], yy / mask.shape[0]
    cols = [z_est[mask], np.ones(len(yy)), X, Y]
    if background == "quadratic":
        cols += [X * X, Y * Y, X * Y]
    return np.c_[tuple(cols)]


def _fit_gain_plane(z_ref: np.ndarray, z_est: np.ndarray, mask: np.ndarray,
                    background: str = "plane") -> np.ndarray:
    """Least squares ``z_ref ≈ g·z_est + background``; returns [g, background coefs...].

    ``background`` is ``"plane"`` (a + b·x + c·y) or ``"quadratic"`` (adds x², y², xy);
    x, y are normalised column/row coordinates.
    """
    return np.linalg.lstsq(_design(z_est, mask, background), z_ref[mask], rcond=None)[0]


def calibrate_sfs(fld: Field, reg: dict[str, PairResult], afm_key: str | None = None,
                  n_boot: int = 200, block_px: int = 64, seed: int = 0,
                  highpass_um: float = 2.0, edge_quantile: float = 0.97,
                  background: str = "quadratic") -> SfsCalibration:
    """Rescale the instrument SfS height with AFM and attach per-pixel uncertainty."""
    inst = fld.by_modality("BSD_HEIGHT")
    if not inst:
        raise ValueError(f"{fld.sample}/{fld.name}: no instrument BSD height (SfS) channel")
    ref = fld[fld.reference]
    ref_group = next(g for g in frame_groups(fld) if g.name == "REF")
    if inst[0].key not in ref_group.keys:
        raise ValueError("SfS height is not in the reference frame")
    dx_um = abs(ref.pixel_size_um[1])
    z_afm, overlap, afm_pitch, akey, notes, res = afm_on_reference(fld, reg, afm_key)
    valid = np.isfinite(inst[0].data)
    overlap &= valid
    z_raw = np.where(valid, inst[0].data, np.nanmedian(inst[0].data)).astype(np.float32)
    sig_s = 0.5 * afm_pitch / dx_um
    z_s = smooth(z_raw, sig_s)  # SfS at AFM lateral resolution for the fit
    hp_px = highpass_um / dx_um

    # ---- fit on the full overlap
    coef = _fit_gain_plane(z_afm, z_s, overlap, background)
    g = float(coef[0])

    # ---- spatial block bootstrap of the gain
    rng = np.random.default_rng(seed)
    rows, cols = np.nonzero(overlap)
    blk = (rows // block_px) * (overlap.shape[1] // block_px + 1) + cols // block_px
    ub, inv = np.unique(blk, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ub))]
    A = _design(z_s, overlap, background)
    y = z_afm[overlap]
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(ub), len(ub))])
        boot.append(np.linalg.lstsq(A[pick], y[pick], rcond=None)[0][0])
    g_std_boot = float(np.std(boot))

    # ---- 2-fold spatial CV (left/right halves of the overlap)
    mid = int(np.median(np.where(overlap.any(0))[0]))
    cv_err = np.full(z_afm.shape, np.nan, np.float32)
    folds = []
    for train_left in (True, False):
        tr, te = overlap.copy(), overlap.copy()
        if train_left:
            tr[:, mid:] = False
            te[:, :mid] = False
        else:
            tr[:, :mid] = False
            te[:, mid:] = False
        g_f = _fit_gain_plane(z_afm, z_s, tr, background)[0]
        m_f, e_f = _compare(z_afm, g_f * z_s, te, hp_px)
        cv_err[te] = e_f[te]
        folds.append({"train": "left" if train_left else "right", "gain": float(g_f), **m_f})
    cv_rmse = float(np.sqrt(np.mean([f["rmse_um"] ** 2 for f in folds])))
    fold_half_spread = 0.5 * abs(folds[0]["gain"] - folds[1]["gain"])
    g_std = max(g_std_boot, fold_half_spread)
    transferable = bool(fold_half_spread <= 0.15 * abs(g))
    if not transferable:
        notes.append(f"gain not transferable across the overlap (CV-half gains {folds[0]['gain']:.2f} vs "
                     f"{folds[1]['gain']:.2f}): absolute scale unreliable")
    m_in, _ = _compare(z_afm, g * z_s, overlap, hp_px)
    m_raw, _ = _compare(z_afm, z_s, overlap, hp_px)

    # ---- calibrated map and uncertainty
    z_pp = remove_plane(z_raw, valid)
    z_cal = (g * z_pp).astype(np.float32)
    s_noise = np.full(z_cal.shape, abs(g) * immerkaer_sigma(z_raw), np.float32)
    s_calib = (g_std * np.abs(z_pp)).astype(np.float32)
    Sn = smooth(sum(c_.data for c_ in fld.by_modality("BSD_Q")) if len(fld.by_modality("BSD_Q")) == 4
                else fld[ref.key].data, 1.5)
    Sn = np.where(np.isfinite(Sn), Sn, np.nanmedian(Sn)).astype(np.float32)
    gS = np.hypot(*np.gradient(Sn / np.nanmedian(Sn)))
    edge = gS > np.quantile(gS[valid], edge_quantile)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    s_model = np.zeros_like(z_cal)
    model_terms = {}
    base2 = s_noise ** 2 + s_calib ** 2
    for name, cls in (("edges", edge), ("off_edges", ~edge)):
        sel = overlap & cls & np.isfinite(cv_err)
        if sel.sum() < 50:
            sel = overlap & np.isfinite(cv_err)
        model_terms[name] = float(np.sqrt(max(np.mean(cv_err[sel] ** 2) - np.mean(base2[sel]), 0.0)))
        s_model[cls] = model_terms[name]
    s_pred = np.sqrt(base2 + s_model ** 2).astype(np.float32)
    cvm = overlap & np.isfinite(cv_err)
    e_ov, on_edge = cv_err[cvm], edge[cvm]
    metrics = {
        "afm_key": akey, "afm_registration_status": res.status, "sfs_key": inst[0].key,
        "model": f"z_AFM = g * z_SfS + {background} background", "gain": float(g),
        "gain_std": g_std, "gain_std_block_bootstrap": g_std_boot, "gain_half_spread_cv": fold_half_spread,
        "gain_transferable": transferable,
        "background_coef": [float(x) for x in coef[1:]],
        "vs_afm_raw_sfs": m_raw, "vs_afm_in_sample": m_in,
        "cross_validation": {"folds": folds, "rmse_um": cv_rmse},
        "uncertainty": {"sigma_noise_um": float(s_noise.flat[0]),
                        "rms_sigma_calib_um": float(np.sqrt(np.mean(s_calib[valid] ** 2))),
                        "sigma_model_um": model_terms,
                        "coverage_2sigma_cv": float(np.mean(np.abs(e_ov) <= 2 * s_pred[cvm])),
                        "note": "model term is estimated from the same CV residuals; coverage is "
                                "informative mainly per class (edges vs off-edges)."},
        "composition_edges": {
            "rmse_cv_on_edges_um": float(np.sqrt(np.mean(e_ov[on_edge] ** 2))) if on_edge.any() else None,
            "rmse_cv_off_edges_um": float(np.sqrt(np.mean(e_ov[~on_edge] ** 2))) if (~on_edge).any() else None},
        "sfs_processing_note": "stored SfS passes the instrument's 'Auto Adjust' step (min = 0); "
                               "absolute scale is therefore set here by AFM.",
        "notes": notes,
    }
    return SfsCalibration(fld.sample, fld.name, float(g), g_std, z_cal, z_afm, cv_err,
                          {"sigma_noise": s_noise, "sigma_calib": s_calib, "sigma_model": s_model,
                           "sigma_predicted": s_pred}, overlap, edge, metrics)
