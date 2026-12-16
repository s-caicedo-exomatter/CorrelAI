"""Detect and rank features, validate them, and build a measurement plan.

Two modes are run for every field:

* **survey** (the challenge workflow): features are detected from the fast
  channels only, i.e. SE and BSD (raw instrument SfS height + BSD composition;
  the wire, which has no BSD, uses SE watershed objects). AFM and EDS/FIRE are
  attached *afterwards* as evidence and ground truth: precision/recall against
  AFM, physical-expectation checks for objects, and an optional AFM gain to
  convert relative relief into nm. Outputs ``survey_<sample>_<field>.*`` and
  ``survey_summary.md``.
* **calibrated** (after AFM is registered): the earlier mode below, kept for
  comparison. Outputs ``<sample>_<field>.*`` and ``summary.md``.

    python scripts/run_features.py --data Data --reg report/registration --out report/features

Height product per field (team decision, 15 Dec):
* brass, polymer: instrument shape-from-shading rescaled with AFM (``calibrate_sfs``),
  on the SE grid; polymer heights are flagged relative (gain not transferable);
* wire: no BSD, so the 20 µm AFM topography itself, on its own grid (positions nominal).

Extra evidence:
* brass: Cu and Zn Kα maps recomputed from the EDS cube, warped to SE;
* polymer: FIRE stiffness (log) warped to SE;
* wire: EDS Cu / Nb / Sn maps warped to the AFM grid;
* from the composition pipeline (``report/composition/<sample>_<field>/maps.npz``, if present):
  ``bsd_phase`` (automatic BSD phase map, only with ≥ 2 phases). It comes from the BSD images
  only; EDS maps from the composition pipeline are used there for validation, not passed here.

Composition features (``report/composition/<sample>_<field>/features.json``, if present) are
loaded next to the relief features: ``measurement_plan_combined`` merges both, with each
source's priorities divided by its top score (the two scores have different units). EDS point
spectra that fall inside a planned EDS map are dropped, except one representative per distinct
BSD contrast level (≥ ``--rep-contrast-sigma`` apart), compared across all maps of the field.
The EDS steps of that plan are drawn on the BSD sum in ``<sample>_<field>_eds.png``.

Run ``scripts/run_composition.py`` first to include the composition side.

Writes ``<sample>_<field>.json`` (stats, all features, plan, combined plan, demo queries),
``<sample>_<field>.png`` and ``summary.md``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from corrai.features.recommend import (MATERIALS, InstrumentTiming, describe_materials, measurement_plan,  # noqa: E402
                                      query, recommend, roughness_advice)
from corrai.features.schema import Grid  # noqa: E402
from corrai.composition.features import feature_from_dict  # noqa: E402
from corrai.features.objects import detect_objects, downsample_to  # noqa: E402
from corrai.features.topography import detect_relief_features  # noqa: E402
from corrai.features.validate import attach_map_evidence, validate_objects, validate_relief  # noqa: E402
from corrai.height_from_bsd.integrate import remove_plane  # noqa: E402
from corrai.height_from_bsd.sfs_calibration import afm_on_reference  # noqa: E402
from corrai.height_from_bsd.sfs_calibration import calibrate_sfs  # noqa: E402
from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.transforms import load_results, warp_to_reference  # noqa: E402

KIND_COLORS = {"pit": "#1f77b4", "protrusion": "#d62728", "groove": "#17becf", "ridge": "#ff7f0e",
               "object": "#2ca02c"}
MATERIAL: dict[str, str | None] = {}  # filled from --material (optional, described by the user)


def grid_of(ch, status="registered", name="") -> Grid:
    M = ch.pixel_to_world_matrix()
    return Grid(ch.shape, tuple(abs(v) for v in ch.pixel_size_um), (M[0, 2], M[1, 2]), name, status)


def bsd_field_inputs(s: str, fname: str, fld, reg):
    sc = calibrate_sfs(fld, reg)
    ref = fld[fld.reference]
    inst = fld.by_modality("BSD_HEIGHT")[0].data
    valid = np.isfinite(inst)
    comp = fld.by_modality("BSD_COMP")[0].data
    extra = {}
    if s == "brass" and "EDS" in reg and reg["EDS"].status == "registered":
        cube = next(iter(fld.cubes.values()))
        cu = cv2.GaussianBlur(cube.window_map(7900, 8200).astype(np.float32), (0, 0), 0.7)
        zn = cv2.GaussianBlur(cube.window_map(8500, 8780).astype(np.float32), (0, 0), 0.7)
        frac = cu / np.maximum(cu + zn, 1e-6)
        extra["eds_Cu_fraction"] = warp_to_reference(frac, reg["EDS"].T, ref.shape)
    if s == "polymer":
        stiff = [c for c in fld.by_modality("FIRE_STIFFNESS") if c.attrs.get("direction") == "trace"]
        grp = "FIRE" if "FIRE" in reg else None
        if stiff and grp and reg[grp].status == "registered":
            a = np.log(np.clip(stiff[0].data, 1e-6, None)).astype(np.float32)
            extra["fire_log_stiffness"] = warp_to_reference(a, reg[grp].T, ref.shape)
    afm_key = sc.metrics["afm_key"]
    afm_pitch = max(abs(v) for v in fld[afm_key].pixel_size_um)
    return dict(z=sc.z_calibrated, valid=valid, grid=grid_of(ref, name=f"{s}-{fname}"), sigma=sc.sigma["sigma_predicted"],
                z_afm=sc.z_afm, composition=comp, edge_mask=sc.edge_mask, extra_evidence=extra,
                height_label="height_sfs_afm_scaled", relative_scale=not sc.metrics["gain_transferable"]), \
        afm_pitch, {"height_source": f"{sc.metrics['sfs_key']} × {sc.metrics['gain']:.2f} (AFM-scaled)",
                    "gain_transferable": sc.metrics["gain_transferable"]}


def wire_inputs(fld, reg):
    afm = fld["afm_topography_retrace_20um_500px"]
    se = fld[fld.reference]
    T_afm = reg["AFM"].T
    extra = {}
    if reg["EDS"].status == "registered":
        T = np.linalg.inv(T_afm) @ reg["EDS"].T   # EDS px -> SE px -> AFM px
        for el in ("Cu", "Nb", "Sn"):
            extra[f"eds_{el}"] = warp_to_reference(fld[f"eds_{el}_60um_1000px"].data, T, afm.shape)
    z = afm.data.astype(np.float32)
    z = z - np.nanmedian(z, axis=1, keepdims=True)  # align rows
    _ = se
    return dict(z=z, valid=np.isfinite(z), grid=grid_of(afm, reg["AFM"].status, "wire-wire10"), sigma=None,
                z_afm=None, composition=None, edge_mask=None, extra_evidence=extra, height_label="afm_height",
                relative_scale=False), abs(afm.pixel_size_um[1]), {"height_source": afm.key + " (AFM itself)"}


def composition_evidence(comp_dir: Path, s: str, fname: str, shape) -> dict[str, np.ndarray]:
    """BSD phase map from ``run_composition.py`` on the SE grid, as extra evidence (BSD-derived only)."""
    p = comp_dir / f"{s}_{fname}" / "maps.npz"
    if not p.exists():
        return {}
    d = np.load(p)
    out = {}
    if "phases_no_mask" in d and d["phases_no_mask"].shape == tuple(shape):
        ph = d["phases_no_mask"].astype(np.float32)
        if len(np.unique(ph[ph >= 0])) >= 2:
            out["bsd_phase"] = np.where(ph >= 0, ph, np.nan)
    return out


def composition_features(comp_dir: Path, s: str, fname: str) -> list:
    p = comp_dir / f"{s}_{fname}" / "features.json"
    if not p.exists():
        return []
    return [feature_from_dict(d) for d in json.loads(p.read_text())["features"]]


def eds_plan_figure(comp_dir: Path, s: str, fname: str, comp_feats, feats, plan, grid, path: Path) -> None:
    """EDS part of the combined plan on the BSD sum (needs ``maps.npz`` from ``run_composition.py``)."""
    from corrai.composition.plots import plot_eds_plan
    p = comp_dir / f"{s}_{fname}" / "maps.npz"
    if not p.exists():
        return
    d = np.load(p)
    n_map = sum(x["action"] == "EDS map" for x in plan)
    n_pt = sum(x["action"] == "EDS point spectrum" for x in plan)
    title = (f"{s}/{fname}: EDS plan from BSD ({len(comp_feats)} composition features + relief features): "
             f"{n_map} maps, {n_pt} point spectra"
             + ("; positions NOMINAL" if grid.registration_status != "registered" else ""))
    plot_eds_plan(d["S"].astype(np.float32), d["valid"], d["contrast_type"] if "contrast_type" in d else None,
                  d["phases_no_mask"] if "phases_no_mask" in d else None, comp_feats, feats, plan, grid, title, path)


def _bsd_contrast(f) -> float | None:
    """BSD contrast of a feature in noise units (``bsd_composition.zscore_vs_ring``), None if missing."""
    z = (f.evidence.get("bsd_composition") or {}).get("zscore_vs_ring")
    return float(z) if z is not None and np.isfinite(z) else None


def points_inside_maps(plan: list[dict], feats_by_id: dict, min_contrast_diff: float = 2.0) -> list[dict]:
    """Drop EDS point spectra that fall inside a planned EDS map, keeping representatives.

    A map already measures every spot inside it, so a separate point spectrum there adds counts
    but no new location. All points inside any map are compared together: taken in order of |BSD
    contrast|, a point is kept as a representative only if its contrast differs by at least
    ``min_contrast_diff`` σ from every representative already kept, in any map. That leaves one
    spot per distinct contrast level in the whole field, measured with the better counting
    statistics of a point spectrum. Dropped points are listed on their map (``covers``) and on the
    representative with the closest contrast (``represents``). Points outside every map, and the
    point spectrum of each BSD phase (kind ``phase``), are always kept.
    """
    def inside(xy, b):
        return b[0] <= xy[0] <= b[0] + b[2] and b[1] <= xy[1] <= b[1] + b[3]

    maps = [p for p in plan if p["action"] == "EDS map" and p.get("scan_box_um")]
    host, z = {}, {}
    for p in plan:
        if p["action"] != "EDS point spectrum" or p.get("position_um") is None:
            continue
        f = feats_by_id.get(p["members"][0])
        if f is not None and f.kind == "phase":
            continue                                     # one point per phase is always kept
        hosts = [m for m in maps if inside(p["position_um"], m["scan_box_um"])]
        if hosts:
            host[id(p)] = max(hosts, key=lambda m: m["priority"])
            z[id(p)] = _bsd_contrast(f) if f is not None else None
    pts = sorted((p for p in plan if id(p) in host), key=lambda p: -abs(z[id(p)]) if z[id(p)] is not None else 0)
    kept = []
    for p in pts:
        zp = z[id(p)]
        if zp is not None and all(abs(zp - z[id(k)]) >= min_contrast_diff for k in kept):
            kept.append(p)
            p["representative_in_map"] = host[id(p)]["members"][0]
            p["represents"] = []
    drop = set()
    for p in pts:
        if p in kept:
            continue
        drop.add(id(p))
        host[id(p)].setdefault("covers", []).extend(p["members"])
        if kept and z[id(p)] is not None:
            min(kept, key=lambda k: abs(z[id(k)] - z[id(p)]))["represents"].extend(p["members"])
    out = [p for p in plan if id(p) not in drop]
    for i, p in enumerate(out, 1):
        p["step"] = i
    return out


def combined_plan(sources: list[list], min_contrast_diff: float = 2.0, max_scan_um: float = 30.0) -> list[dict]:
    """Measurement plan over several feature lists, each source's priorities scaled to its top score;
    point spectra inside a planned EDS map are reduced to representatives (:func:`points_inside_maps`)."""
    scaled = []
    for feats in sources:
        top = max((f.score for f in feats), default=0.0) or 1.0
        scaled += [dataclasses.replace(f, recommendations=[dict(r, priority=r["priority"] / top) for r in f.recommendations])
                   for f in feats]
    plan = measurement_plan(scaled, InstrumentTiming(), max_scan_um=max_scan_um)
    return points_inside_maps(plan, {f.id: f for f in scaled}, min_contrast_diff)


def plot(feats, maps, plan, grid, title, out, n_show=15, units="nm"):
    rel = maps["relief"] * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    lo, hi = np.nanpercentile(rel, [1, 99])
    v = max(abs(lo), abs(hi))
    ax[0].imshow(rel, cmap="RdBu_r", vmin=-v, vmax=v)
    for f in feats[:n_show]:
        r0, c0, r1, c1 = f.bbox_px
        ax[0].add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=KIND_COLORS[f.kind], lw=1.5))
        ax[0].text(c1, r0, f.id.split("-")[-1], color="k", fontsize=7,
                   bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
    ax[0].legend(handles=[mpatches.Patch(color=c, label=k) for k, c in KIND_COLORS.items()], fontsize=8, loc="lower left")
    ax[0].set_title(f"relief ({units}) and top-{n_show} features", fontsize=10)
    ax[1].imshow(maps["roughness"] * 1e3, cmap="magma", vmin=0, vmax=np.nanpercentile(maps["roughness"] * 1e3, 99))
    ax[1].set_title(f"local roughness Rq (1 µm window, {units})", fontsize=10)
    ax[2].imshow(rel, cmap="gray", vmin=-v, vmax=v)
    W = np.array([[1 / grid.pitch_um[1], 0], [0, 1 / grid.pitch_um[0]]])
    for p in plan[:8]:
        if p.get("scan_box_um"):
            x0, y0, w, h = p["scan_box_um"]
            c0 = (x0 - grid.origin_um[0]) * W[0, 0]
            r0 = (y0 - grid.origin_um[1]) * W[1, 1]
            col = "lime" if "AFM" in p["action"] else "yellow"
            ax[2].add_patch(mpatches.Rectangle((c0, r0), w * W[0, 0], h * W[1, 1], fill=False, ec=col, lw=2, ls="--"))
            ax[2].text(c0, r0, f"{p['step']}: {p['action']} ({p['est_time_min']} min)", color=col, fontsize=7,
                       bbox=dict(fc="k", ec="none", alpha=0.6, pad=0.5))
        elif p.get("position_um"):
            x, y = p["position_um"]
            ax[2].plot((x - grid.origin_um[0]) * W[0, 0], (y - grid.origin_um[1]) * W[1, 1], "y+", ms=12, mew=2)
            ax[2].text((x - grid.origin_um[0]) * W[0, 0] + 5, (y - grid.origin_um[1]) * W[1, 1],
                       f"{p['step']}: {p['action']}", color="yellow", fontsize=7)
    ax[2].set_xlim(0, rel.shape[1])
    ax[2].set_ylim(rel.shape[0], 0)
    ax[2].set_title("measurement plan (first 8 steps; green = AFM, yellow = EDS)", fontsize=10)
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=70)
    plt.close(fig)


def composition_edges(comp: np.ndarray, valid: np.ndarray, q: float = 0.97) -> np.ndarray:
    """Pixels on strong BSD-composition gradients (survey-only version of the edge mask)."""
    c = np.where(valid, comp, np.nanmedian(comp)).astype(np.float32)
    c = cv2.GaussianBlur(c / max(float(np.nanmedian(c)), 1e-12), (0, 0), 1.5)
    g = np.hypot(*np.gradient(c))
    e = g > np.quantile(g[valid], q)
    return cv2.dilate(e.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def survey_bsd_field(s: str, fname: str, fld, reg, out: Path) -> dict:
    """Survey from SE/BSD only, then validate with AFM and attach EDS/FIRE evidence."""
    ref = fld[fld.reference]
    inst = fld.by_modality("BSD_HEIGHT")[0]
    valid = np.isfinite(inst.data)
    z = remove_plane(np.where(valid, inst.data, 0), valid)          # raw SfS, relative units
    comp = fld.by_modality("BSD_COMP")[0].data
    grid = grid_of(ref, name=f"{s}-{fname}-survey")
    feats, maps, stats = detect_relief_features(
        z=z, valid=valid, grid=grid, sigma=None, z_afm=None, composition=comp,
        edge_mask=composition_edges(comp, valid), extra_evidence=None,
        height_label="bsd_sfs_height_survey", relative_scale=True)
    labels = maps["labels"]
    # ---- after detection: slower channels as evidence / ground truth
    z_afm, overlap, afm_pitch, akey, notes, res = afm_on_reference(fld, reg)
    val = validate_relief(feats, labels, z_afm, grid)
    evid = {}
    if s == "brass" and "EDS" in reg and reg["EDS"].status == "registered":
        cube = next(iter(fld.cubes.values()))
        cu = cv2.GaussianBlur(cube.window_map(7900, 8200).astype(np.float32), (0, 0), 0.7)
        zn = cv2.GaussianBlur(cube.window_map(8500, 8780).astype(np.float32), (0, 0), 0.7)
        evid["eds_Cu_fraction"] = warp_to_reference(cu / np.maximum(cu + zn, 1e-6), reg["EDS"].T, ref.shape)
    if s == "polymer":
        stiff = [c for c in fld.by_modality("FIRE_STIFFNESS") if c.attrs.get("direction") == "trace"]
        if stiff and "FIRE" in reg and reg["FIRE"].status == "registered":
            a = np.log(np.clip(stiff[0].data, 1e-6, None)).astype(np.float32)
            evid["fire_log_stiffness"] = warp_to_reference(a, reg["FIRE"].T, ref.shape)
    attach_map_evidence(feats, labels, evid)
    # ---- optional calibration to nm, only once AFM is available
    try:
        sc = calibrate_sfs(fld, reg)
        g = sc.metrics["gain"]
        for f in feats:
            f.properties["relief_nm_if_calibrated"] = g * f.properties["mean_relief_nm"]
        calib = {"gain": g, "transferable": sc.metrics["gain_transferable"]}
    except Exception as e:  # pragma: no cover - reported, not fatal
        calib = {"error": str(e)}
    for f in feats:
        f.properties["afm_coverage"] = f.properties.get("afm_coverage", 0.0)
    recommend(feats, grid, afm_pitch, material=MATERIAL.get(s))
    plan = measurement_plan(feats, InstrumentTiming())
    payload = {"sample": s, "field": fname, "mode": "survey (SE/BSD only; AFM/EDS/FIRE used after detection)",
               "detection_channels": [inst.key, fld.by_modality("BSD_COMP")[0].key],
               "stats": stats, "validation_vs_afm": val, "afm_key": akey, "calibration_after_afm": calib,
               "material": MATERIAL.get(s) or "not described", "measurement_plan": plan, "features": [f.to_dict() for f in feats[:150]]}
    (out / f"survey_{s}_{fname}.json").write_text(json.dumps(payload, indent=2, default=float))
    title = (f"SURVEY {s}/{fname}: {stats['n_features']} relief features from BSD only "
             f"(raw SfS, relative units) | vs AFM: precision "
             f"{_pct(val.get('precision'))} ({val.get('n_confirmed')}/{val.get('n_survey_in_ref')}), recall "
             f"{_pct(val.get('recall'))} ({val.get('n_ref_found')}/{val.get('n_ref_features')})")
    plot(feats, maps, plan, grid, title, out / f"survey_{s}_{fname}.png", units="relative SfS units")
    return {"field": f"{s}/{fname}", "survey_channels": "BSD SfS height + BSD comp", "n_features": stats["n_features"],
            "precision_vs_afm": _pct(val.get("precision")), "survey_in_afm": val.get("n_survey_in_ref"),
            "recall_vs_afm": _pct(val.get("recall")), "afm_features": val.get("n_ref_features"),
            "afm_gain_after": round(calib.get("gain", float("nan")), 2) if "gain" in calib else "-",
            "plan_steps": len(plan)}


def survey_wire(fld, reg, out: Path) -> dict:
    """Wire: no BSD, so the survey is SE only (watershed objects = filament bundles)."""
    se = fld[fld.reference]
    pw = 0.06  # segment at 60 nm (SE is 15 nm) for speed; filaments are ~2-3 µm
    img = downsample_to(se.data, se.pixel_size_um, pw)
    M = se.pixel_to_world_matrix()
    x0 = M[0, 2] - 0.5 * abs(se.pixel_size_um[1]) + 0.5 * pw
    y0 = M[1, 2] - 0.5 * abs(se.pixel_size_um[0]) + 0.5 * pw
    grid = Grid(img.shape, (pw, pw), (x0, y0), "wire-wire10-survey", "registered")
    feats, labels, stats = detect_objects(img, grid, feature_um=1.0, background_um=8.0, min_area_um2=0.5)
    # evidence after detection, all warped to the survey grid (SE px -> survey px is a pure scale)
    sx = abs(se.pixel_size_um[1]) / pw
    S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sx, 0.5 * sx - 0.5], [0, 0, 1.0]])
    evid = {}
    afm = fld["afm_topography_retrace_20um_500px"]
    z = (afm.data - np.nanmedian(afm.data, axis=1, keepdims=True)).astype(np.float32)
    if reg["AFM"].status == "registered":
        evid["afm_height"] = warp_to_reference(z, S @ reg["AFM"].T, img.shape)
    if reg["EDS"].status == "registered":
        for el in ("Cu", "Nb", "Sn"):
            evid[f"eds_{el}"] = warp_to_reference(fld[f"eds_{el}_60um_1000px"].data, S @ reg["EDS"].T, img.shape)
    attach_map_evidence(feats, labels, evid)
    checks = validate_objects(feats, labels, evid, {"afm_height": +1, "eds_Nb": +1, "eds_Cu": -1})
    for f in feats:
        cov = f.evidence.get("afm_height", {})
        f.properties["afm_coverage"] = 1.0 if "zscore_vs_ring" in cov else 0.0
    payload = {"sample": "wire", "field": "wire10", "mode": "survey (SE only; AFM/EDS used after detection)",
               "detection_channels": [se.key], "stats": stats, "physical_checks": checks,
               "features": [f.to_dict() for f in feats[:150]]}
    (out / "survey_wire_wire10.json").write_text(json.dumps(payload, indent=2, default=float))
    # figure: SE with object outlines + EDS Nb
    from skimage.segmentation import find_boundaries
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    lo, hi = np.percentile(img, [1, 99])
    ax[0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    b = find_boundaries(labels, mode="inner")
    ov = np.zeros((*img.shape, 4))
    ov[b] = (0.2, 1.0, 0.2, 1.0)
    ax[0].imshow(ov)
    ax[0].set_title(f"SE only: {stats['n_objects']} watershed objects (filament bundles)", fontsize=10)
    if "eds_Nb" in evid:
        ax[1].imshow(evid["eds_Nb"], cmap="magma")
        ax[1].imshow(ov)
        ax[1].set_title("EDS Nb (registered), used only AFTER detection, with the same outlines", fontsize=10)
    for a in ax:
        a.axis("off")
    txt = "; ".join(f"{k}: {_pct(v['fraction_expected'])} of {v['n_objects']} objects as expected "
                    f"({'+' if v['expected_sign'] > 0 else '-'})" for k, v in checks.items())
    fig.suptitle("SURVEY wire/wire10 (SE only) | " + txt, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "survey_wire_wire10.png", dpi=70)
    plt.close(fig)
    return {"field": "wire/wire10", "survey_channels": "SE only (watershed objects)", "n_features": stats["n_objects"],
            "precision_vs_afm": "-", "survey_in_afm": checks.get("afm_height", {}).get("n_objects"),
            "recall_vs_afm": "-", "afm_features": "-", "afm_gain_after": "-", "plan_steps": "-",
            "physical_checks": {k: _pct(v["fraction_expected"]) for k, v in checks.items()}}


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.0f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--reg", default="report/registration")
    ap.add_argument("--out", default="report/features")
    ap.add_argument("--composition", default="report/composition", help="composition report (maps.npz, features.json)")
    ap.add_argument("--rep-contrast-sigma", type=float, default=2.0,
                    help="EDS points inside a map are kept only if their BSD contrast differs by this many σ")
    ap.add_argument("--material", action="append", default=[], metavar="SAMPLE=TYPE",
                    help="optional material type per sample, used to choose how composition "
                         "contrast is confirmed. TYPE is one of: " + ", ".join(MATERIALS)
                         + ". Example: --material brass=metal --material polymer=polymer. "
                         "Without it, EDS is recommended by default.")
    args = ap.parse_args()
    for item in args.material:
        name, _, kind = item.partition("=")
        if kind not in MATERIALS:
            ap.error(f"--material {item}: TYPE must be one of {', '.join(MATERIALS)}\n" + describe_materials())
        MATERIAL[name] = kind
    comp_dir = Path(args.composition)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "wire10")]
    for s, fname in jobs:
        fld = load_sample(args.data, s)[fname]
        reg = load_results(Path(args.reg) / f"{s}_{fname}.json")
        if s == "wire":
            inp, afm_pitch, info = wire_inputs(fld, reg)
        else:
            inp, afm_pitch, info = bsd_field_inputs(s, fname, fld, reg)
            inp["extra_evidence"].update(composition_evidence(comp_dir, s, fname, inp["z"].shape))
        feats, maps, stats = detect_relief_features(**inp)
        # global consistency: does the height correlate with each evidence map at all?
        cons = {}
        for name, emap in inp["extra_evidence"].items():
            v = np.isfinite(emap) & np.isfinite(inp["z"]) & inp["valid"]
            if v.sum() > 100:
                cons[name] = round(float(np.corrcoef(inp["z"][v], emap[v])[0, 1]), 3)
        stats["height_vs_evidence_correlation"] = cons
        if s == "wire" and cons and max(abs(c) for c in cons.values()) < 0.15:
            msg = ("AFM height and EDS maps are uncorrelated at the nominal AFM position "
                   f"({cons}); raised Nb filaments should correlate with Nb. The AFM position is "
                   "likely wrong: EDS evidence for these features is not trustworthy until a landmark is found.")
            stats["warning"] = msg
            for f in feats:
                f.flags.append("EDS evidence unreliable: AFM position inconsistent with EDS (see stats.warning)")
        if s == "wire":
            for f in feats:
                f.properties["afm_coverage"] = 1.0
        recommend(feats, inp["grid"], afm_pitch, material=MATERIAL.get(s))
        plan = measurement_plan(feats, InstrumentTiming())
        comp_feats = composition_features(comp_dir, s, fname)
        plan_combined = combined_plan([feats, comp_feats], args.rep_contrast_sigma) if comp_feats else None
        demo = {}
        if s == "brass":
            q = query(feats, min_abs_relief_nm=15, evidence={"eds_Cu_fraction": 0.6}, min_confidence=0.3)
            demo["Cu-rich regions with notable relief (|relief| >= 15 nm, in the upper 40% of Cu/(Cu+Zn))"] = [
                {"id": f.id, "kind": f.kind, "relief_nm": round(f.properties["mean_relief_nm"], 1),
                 "Cu_fraction_percentile": round(f.evidence["eds_Cu_fraction"]["level_percentile_in_field"], 2),
                 "where_to_measure_roughness": roughness_advice(f, afm_pitch),
                 "recommendations": f.recommendations} for f in q]
        if "bsd_phase" in inp["extra_evidence"]:
            q = query(feats, kind=["pit", "groove"], evidence={"bsd_phase": 0.6}, min_confidence=0.3)
            demo["Pits and grooves in the brighter BSD phase (composition map from run_composition.py)"] = [
                {"id": f.id, "kind": f.kind, "relief_nm": round(f.properties["mean_relief_nm"], 1),
                 "bsd_phase_percentile": round(f.evidence["bsd_phase"]["level_percentile_in_field"], 2)} for f in q]
        if comp_feats:
            q = query(comp_feats, kind=["compositional_bright", "compositional_dark"], min_confidence=0.5, top=5)
            demo["Strongest compositional objects (composition features) and what to measure"] = [
                {"id": f.id, "kind": f.kind, "S_rel": round(f.properties["S_rel"], 4),
                 "evidence": {k: v["verdict"] for k, v in f.evidence.items()},
                 "recommendations": [r["action"] for r in f.recommendations]} for f in q]
        payload = {"sample": s, "field": fname, **info, "grid": {"name": inp["grid"].name,
                   "pitch_um": inp["grid"].pitch_um, "registration_status": inp["grid"].registration_status},
                   "stats": stats, "measurement_plan": plan, "queries": demo,
                   "composition": {"n_features": len(comp_feats),
                                   "evidence_maps": sorted(k for k in inp["extra_evidence"] if k == "bsd_phase")},
                   "measurement_plan_combined": plan_combined,
                   "features": [f.to_dict() for f in feats[:150]]}
        (out / f"{s}_{fname}.json").write_text(json.dumps(payload, indent=2, default=float))
        title = (f"{s}/{fname}: {stats['n_features']} relief features ({info['height_source']}); "
                 f"noise σ {stats['relief_noise_sigma_nm']:.1f} nm, threshold {stats['threshold_nm']:.1f} nm"
                 + ("; heights RELATIVE" if inp["relative_scale"] else "")
                 + ("; positions NOMINAL" if inp["grid"].registration_status != "registered" else ""))
        plot(feats, maps, plan, inp["grid"], title, out / f"{s}_{fname}.png")
        if plan_combined:
            eds_plan_figure(comp_dir, s, fname, comp_feats, feats, plan_combined, inp["grid"], out / f"{s}_{fname}_eds.png")
        for f in feats[:5]:
            rows.append({"field": f"{s}/{fname}", "id": f.id, "kind": f.kind,
                         "relief_nm": round(f.properties["mean_relief_nm"], 1),
                         "area_um2": round(f.area_um2, 2), "confidence": round(f.confidence, 2),
                         "evidence": "; ".join(f"{k}: {v['verdict']}" for k, v in f.evidence.items()),
                         "top_recommendation": f.recommendations[0]["action"] if f.recommendations else "-",
                         "flags": "; ".join(f.flags)})
        print(f"{s}/{fname}: composition features {len(comp_feats)}, combined plan steps "
              f"{len(plan_combined) if plan_combined else '-'}", flush=True)
        print(f"{s}/{fname}: {stats['counts']} | plan steps {len(plan)} | "
              f"AFM time {sum(p['est_time_min'] for p in plan if 'AFM' in p['action']):.0f} min", flush=True)
    hdr = list(rows[0])
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rows]
    (out / "summary.md").write_text("Top-5 features per field\n\n" + "\n".join(md) + "\n")

    # ---------------- survey mode (SE/BSD only for detection)
    srows = []
    for s, fname in jobs:
        fld = load_sample(args.data, s)[fname]
        reg = load_results(Path(args.reg) / f"{s}_{fname}.json")
        row = survey_wire(fld, reg, out) if s == "wire" else survey_bsd_field(s, fname, fld, reg, out)
        srows.append(row)
        print("SURVEY", json.dumps(row), flush=True)
    hdr = ["field", "survey_channels", "n_features", "precision_vs_afm", "survey_in_afm", "recall_vs_afm",
           "afm_features", "afm_gain_after", "plan_steps"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(str(r.get(h, "-")) for h in hdr) + " |" for r in srows]
    extra = [f"- {r['field']}: " + ", ".join(f"{k} {v}" for k, v in r["physical_checks"].items())
             for r in srows if "physical_checks" in r]
    (out / "survey_summary.md").write_text(
        "Survey mode: features detected from SE/BSD only; AFM/EDS/FIRE used afterwards for validation.\n\n"
        + "\n".join(md) + "\n\nPhysical checks for SE-only objects (fraction with the expected contrast "
        "sign inside objects vs. surrounding matrix):\n" + "\n".join(extra) + "\n")


if __name__ == "__main__":
    main()
