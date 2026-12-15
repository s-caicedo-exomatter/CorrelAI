"""Compare BSD-height calibration variants by 2-fold spatial CV (held-out error only).

Variants: slope-domain with different smoothing of D before the fit, and
height-domain fits on band-passed heights. Used to choose defaults; results
in report/height/calibration_variants.json.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2, numpy as np
from corrai.loaders import load_sample
from corrai.registration.transforms import load_results, warp_to_reference
from corrai.height_from_bsd.quadrants import quadrant_signals
from corrai.height_from_bsd.calibrate import afm_slopes, fit_slope_calibration, fit_height_calibration, smooth
from corrai.height_from_bsd.integrate import frankot_chellappa, remove_plane
from corrai.height_from_bsd.pipeline import _compare, _pick_afm, _group_of

def hp(a, m, s):
    a0 = np.where(m, a, 0).astype(np.float32); w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
    return a - cv2.GaussianBlur(a0, (0, 0), s) / np.maximum(w, 1e-6)

out = {}
for sample, fname in (("brass", "main"), ("polymer", "fine"), ("polymer", "broad")):
    fld = load_sample("Data", sample)[fname]
    reg = load_results(f"report/registration/{sample}_{fname}.json")
    ref = fld[fld.reference]; qs = quadrant_signals(fld)
    dy_um, dx_um = (abs(v) for v in ref.pixel_size_um)
    ak = _pick_afm(fld, None); afm = fld[ak]
    zn = afm.data.astype(np.float32)
    if afm.attrs.get("processing") != "processed": zn = zn - np.nanmedian(zn, 1, keepdims=True)
    z_afm = warp_to_reference(zn, reg[_group_of(fld, ak)].T, ref.shape)
    ov = cv2.erode((np.isfinite(z_afm) & qs.valid).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    z_afm = np.where(ov, z_afm, np.nan)
    sig_s = 0.5 * abs(afm.pixel_size_um[1]) / dx_um
    I = lambda p, q: frankot_chellappa(p, q, dx_um, dy_um)
    zero = np.zeros_like(qs.dx)
    basis = [I(qs.dx, zero), I(qs.dy, zero), I(zero, qs.dx), I(zero, qs.dy)]
    cols = np.where(ov.any(0))[0]; mid = int(np.median(cols))
    halves = []
    for left in (True, False):
        tr, te = ov.copy(), ov.copy()
        if left: tr[:, mid:] = False; te[:, :mid] = False
        else: tr[:, :mid] = False; te[:, mid:] = False
        halves.append((tr, te))
    res = {}
    def evaluate(name, fitter):
        e2, rs = [], []
        for tr, te in halves:
            G = fitter(tr)
            z = remove_plane(sum(g * b for g, b in zip(G.ravel(), basis)), qs.valid)
            m, _ = _compare(z_afm, smooth(z, sig_s), te, 2.0 / dx_um)
            e2.append(m["rmse_um"] ** 2); rs.append(m["pearson_r"])
        res[name] = {"cv_rmse_nm": round(float(np.sqrt(np.mean(e2))) * 1e3, 1), "cv_r": round(float(np.mean(rs)), 3)}
    for s_d in (sig_s, 2.0, 4.0, 8.0):
        gx, gy = afm_slopes(z_afm, dx_um, dy_um, s_d)
        dxs, dys = smooth(qs.dx, s_d), smooth(qs.dy, s_d)
        evaluate(f"slope_smooth{s_d:.1f}px", lambda tr: fit_slope_calibration(dxs, dys, gx, gy, tr, n_boot=2).G)
    for band in (None, 1.0, 3.0, 6.0):
        if band is None:
            bs = [smooth(b, sig_s) for b in basis]; za = z_afm
        else:
            s = band / dx_um
            bs = [hp(smooth(b, sig_s), ov, s) for b in basis]; za = hp(z_afm, ov, s)
        evaluate(f"height_hp{band}um", lambda tr: fit_height_calibration(bs, za, tr, n_boot=2).G)
    m_inst = []
    inst = fld.by_modality("BSD_HEIGHT")[0].data
    for tr, te in halves:
        m, _ = _compare(z_afm, smooth(np.nan_to_num(inst), sig_s), te, 2.0 / dx_um); m_inst.append(m)
    res["instrument_sfs_as_stored"] = {"cv_rmse_nm": round(float(np.sqrt(np.mean([m['rmse_um']**2 for m in m_inst]))) * 1e3, 1),
                                       "cv_r": round(float(np.mean([m['pearson_r'] for m in m_inst])), 3)}
    out[f"{sample}/{fname}"] = res
    print(sample, fname, json.dumps(res, indent=0), flush=True)
Path("report/height").mkdir(parents=True, exist_ok=True)
Path("report/height/calibration_variants.json").write_text(json.dumps(out, indent=2))
