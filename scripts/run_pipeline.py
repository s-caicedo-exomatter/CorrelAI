"""The CorrAI measurement loop in five steps, with the existing data standing in for new measurements.

1. **Survey** (SE + BSD only): relief features from the instrument SfS height, composition
   features (compositional BSD objects and BSD phase regions with their EDS recommendations) built
   in memory by ``corrai.composition.features.build_composition_features`` from the BSD quadrants,
   without the relief classifier and without AFM/EDS evidence. Samples without any BSD image (the
   wire) use the SE-only phases and their EDS plan from the same function, and two kinds of AFM
   topography scan (``corrai.composition.se_relief``): SE spots that stand out from their phase,
   and one scan across each SE phase boundary to measure the height step; the SE watershed objects
   are counted for reference. Nothing is read from ``report/composition`` or ``report/features``.
   Wire11 (700 µm overview) has SE and EDS maps only, stored in the SE frame: its EDS steps are cut
   out of those maps without registration (no stage offset) and judged on the EDS phases alone; its
   reference phases come from k-means (k = 3) on all 8 element maps (``EDS_KMEANS_REFERENCE``).
2. **Suggest**: the material-aware measurement plan, made *before* any slow measurement
   (no AFM, EDS or FIRE is used for it).
3. **Measure + register (simulated)**: each scanning instrument (AFM, FIRE) starts with one coarse
   alignment scan at its current position (``--alignment-scan-um``, default 20 µm), registered with the
   wide search, to learn its stage offset; then every plan step the existing AFM / FIRE / EDS data covers is
   cut out of the raw map at the stage position and registered to the survey frame like a new
   measurement (``corrai.workflow.simulate``). The full-map registration is the ground truth.
4. **Validate**: does each simulated AFM scan confirm its features (same relief sign)? Wire AFM
   (``corrai.workflow.afm_checks``): an SE spot is confirmed when its relief beats 95 % of
   the same shape placed elsewhere in the scan (unsigned); a boundary scan when the phase-height step
   exceeds 3 standard errors. FIRE:
   stiffness contrast; EDS (brass): Cu/(Cu+Zn) contrast. Wire: each EDS map must contain both
   Nb-rich and Cu-rich phases, and each EDS point (simulated from the exported element maps,
   ``corrai.workflow.eds_maps``) must land in a pure phase, the same as at the planned spot. Each instrument learns its stage offset
   from its first confidently registered scan and aims the next ones with it.
5. **Display**: one figure per field (plan on the survey image, outcome per step, registration
   error with and without registration) and ``report/pipeline/summary.md``.

Run after ``run_registration.py`` (ground truth for steps 3–5)::

    python scripts/run_pipeline.py --material brass=metal --material polymer=polymer --material wire=metal
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from corrai.features.objects import detect_objects  # noqa: E402
from corrai.features.recommend import (MATERIALS, InstrumentTiming, measurement_plan,  # noqa: E402
                                       recommend)
from corrai.features.topography import contrast_zscore, detect_relief_features  # noqa: E402
from corrai.height_from_bsd.integrate import remove_plane  # noqa: E402
from corrai.loaders.catalog import load_sample  # noqa: E402
from corrai.registration.transforms import load_results, warp_to_reference  # noqa: E402
from corrai.workflow import alignment_steps, is_confident, learned_correction, simulate_step  # noqa: E402
from corrai.workflow.eds_maps import (element_keys, kmeans_reference, score_map_phases,  # noqa: E402
                                     score_map_reference, simulate_point)
from corrai.composition.features import build_composition_features  # noqa: E402
from corrai.composition.pipeline import BSD_MODALITIES  # noqa: E402
from corrai.composition.se_relief import boundary_step_scans, se_relief_candidates  # noqa: E402
from corrai.workflow.afm_checks import fit_phase_plane, phase_step, relief_vs_texture  # noqa: E402
from corrai.describe.record import build_record  # noqa: E402
from corrai.registration.transforms import frame_groups  # noqa: E402
from run_features import combined_plan, composition_edges, grid_of  # noqa: E402
from run_registration import CONFIGS  # noqa: E402

FIELDS = [("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "wire10"), ("wire", "wire11")]
#: element pair that separates the EDS phases of samples without a cube (exported maps only)
EDS_PHASE_ELEMENTS = {"wire": ("Nb", "Cu")}
#: fields whose EDS reference phases come from k-means on all element maps (number of clusters): the
#: wire 700 µm overview, where the Nb filaments are finer than the 0.7 µm pixels (filament core, Cu
#: stabiliser, mount), as in scripts/experiments/se_only_eds.py
EDS_KMEANS_REFERENCE = {("wire", "wire11"): 3}
#: SE-only AFM recommendations (corrai.composition.se_relief); recorded as used
SE_RELIEF_PARAMS = {"smooth_um": 0.15, "k": 4.0, "min_area_um2": 0.2, "background_um": 1.5, "band_um": 0.4,
                    "top_n": 15, "min_box_um": 6.0}
SE_STEP_PARAMS = {"box_um": 10.0, "min_share": 0.3, "pixel_um": 0.05}
#: relief survey (detect_relief_features defaults used by survey(); recorded as used)
RELIEF_PARAMS = {"scale_um": 3.0, "k": 3.0, "min_area_um2": 0.02}
RECOMMEND_PARAMS = {"top": 15, "comp_z": 2.0}
MATERIAL_RULE = {None: "EDS map when the feature is > 4 µm², else an EDS point spectrum (material not described)",
                 "metal": "EDS map when the feature is > 4 µm², else an EDS point spectrum",
                 "polymer": "FIRE mechanical map (EDS cannot separate hydrocarbons)",
                 "nanostructure": "high-resolution AFM below the EDS resolution, EDS above it"}
OUTCOME_COLORS = {"confirmed": "#2ca02c", "not confirmed": "#d62728", "registered": "#1f77b4",
                  "registration not confident": "#9467bd", "not simulable": "#9e9e9e", "no ground truth": "#ff7f0e"}


# ------------------------------------------------------------------ step 1: survey
def survey(s: str, fname: str, fld) -> dict:
    """Features from SE/BSD only: relief from the instrument SfS height, composition from the BSD
    quadrants (``build_composition_features``, no relief classifier, no AFM/EDS evidence)."""
    ref = fld[fld.reference]
    h = fld.by_modality("BSD_HEIGHT")[0]
    valid = np.isfinite(h.data)
    z = remove_plane(np.where(valid, h.data, 0), valid)
    comp = fld.by_modality("BSD_COMP")[0].data
    grid = grid_of(ref, name=f"{s}-{fname}-loop")
    feats, maps, stats = detect_relief_features(
        z=z, valid=valid, grid=grid, sigma=None, z_afm=None, composition=comp,
        edge_mask=composition_edges(comp, valid), extra_evidence=None,
        height_label="bsd_sfs_height_survey", relative_scale=True, **RELIEF_PARAMS)
    cf = build_composition_features(fld, s, fname)
    comp_feats = cf.feats if cf is not None else []
    params = {"detect.bsd_sfs_relief": {**RELIEF_PARAMS, "channel": h.key,
                                        "noise_sigma": round(stats["relief_noise_sigma_nm"] / 1e3, 5),
                                        "n_features": stats["n_features"]}}
    if comp_feats:
        params["detect.bsd_composition"] = {**cf.params["phases"], "n_features": len(comp_feats)}
        params["plan.composition"] = {k: cf.params[k] for k in ("cluster_um", "max_map_um", "cluster_min",
                                                                "eds_resolution_um", "boundary_box_um")}
    return {"feats": feats, "labels": maps["labels"], "z": np.where(valid, z, np.nan), "grid": grid,
            "stats": stats, "comp_feats": comp_feats, "image": comp, "params": params,
            "method_of": lambda f: "detect.bsd_sfs_relief" if f.source == "topography" else "detect.bsd_composition"}


def survey_se(s: str, fname: str, fld) -> dict:
    """Samples without BSD: SE-only phases and their EDS plan (``build_composition_features``);
    AFM plan from the same SE phases (``se_relief``): SE relief candidates and one height-step scan
    per phase boundary. The SE watershed objects are kept for reference only."""
    ref = fld[fld.reference]
    cf = build_composition_features(fld, s, fname)
    if cf is None or not cf.feats:
        raise ValueError(f"{s}/{fname}: no SE-only composition features (the SE reference image is missing?)")
    comp, m = cf.feats, cf.metrics
    img, phases, grid = cf.image, cf.phase_labels, cf.grid
    cands, cand_labels = se_relief_candidates(img, phases, grid, prefix=f"{s}-{fname}", **SE_RELIEF_PARAMS)
    steps = boundary_step_scans(phases, grid, prefix=f"{s}-{fname}", **SE_STEP_PARAMS)
    params = {"detect.se_phases": {"method": m["method"], "channel": m["se_channel"], "pitch_um": m["working_pitch_um"],
                                   "n_phases": m["n_phases"], "separation_D": round(m["separation_D"], 2)},
              "detect.se_relief": {**SE_RELIEF_PARAMS, "n_features": len(cands)},
              "detect.se_boundary_steps": {k: SE_STEP_PARAMS[k] for k in ("box_um", "min_share")} | {"n_features": len(steps)},
              "plan.composition": {k: cf.params[k] for k in ("cluster_um", "max_map_um", "cluster_min",
                                                             "eds_resolution_um", "boundary_box_um")},
              "plan.se_afm": {"min_box_um": SE_RELIEF_PARAMS["min_box_um"], "box_um": SE_STEP_PARAMS["box_um"],
                              "step_pixel_um": SE_STEP_PARAMS["pixel_um"]}}
    _, _, ostats = detect_objects(img, grid, feature_um=1.0, background_um=8.0, min_area_um2=0.5)
    return {"feats": cands + steps, "labels": np.zeros(ref.shape, np.int32), "grid": grid,
            "image": ref.data.astype(np.float32), "se_only": True,
            "sources": [cands, steps, comp], "cand_labels": cand_labels, "phase_labels": phases, "params": params,
            "method_of": lambda f: ("detect.se_boundary_steps" if f.kind == "phase_boundary" else "detect.se_relief")
            if f.source == "se_relief" else "detect.se_phases",
            "stats": {"n_features": len(cands) + len(steps), "n_se_relief": len(cands), "n_step_scans": len(steps),
                      "n_se_objects": ostats["n_objects"]}, "comp_feats": comp}


# ------------------------------------------------------------------ step 2: plan
def suggest(sv: dict, material: str | None, max_scan_um: float) -> list[dict]:
    """Plan made before any slow measurement: no feature is covered by AFM yet."""
    if sv.get("se_only"):           # AFM recommendations already made from the SE phases
        return combined_plan(sv["sources"], max_scan_um=max_scan_um)
    for f in sv["feats"]:
        f.properties["afm_coverage"] = 0.0
    recommend(sv["feats"], sv["grid"], afm_pitch_um=None, material=material)
    if sv["comp_feats"]:
        return combined_plan([sv["feats"], sv["comp_feats"]], max_scan_um=max_scan_um)
    return measurement_plan(sv["feats"], InstrumentTiming(), max_scan_um=max_scan_um)


def _group_of(fld, step) -> str | None:
    from corrai.workflow import source_group
    return source_group(fld, step["action"])


# ------------------------------------------------------------------ step 4 helpers
def _afm_height_key(keys: list[str], fld) -> str | None:
    """Prefer a processed trace AFM height channel among ``keys``."""
    hs = [k for k in keys if fld[k].modality == "AFM_HEIGHT"]
    hs.sort(key=lambda k: ("processed" not in k, "retrace" in k, k))
    return hs[0] if hs else None


def _sub_labels(labels: np.ndarray, feats: list, ids: list[str]) -> tuple[list, np.ndarray]:
    """Member features and a label map numbering them 1..n (as validate_relief expects)."""
    index = {f.id: i + 1 for i, f in enumerate(feats)}
    sub = [f for f in feats if f.id in ids]
    out = np.zeros(labels.shape, np.int32)
    for j, f in enumerate(sub, 1):
        out[labels == index[f.id]] = j
    return sub, out


def score_afm(st, fld, sv: dict) -> tuple[dict, np.ndarray | None]:
    """Does the simulated AFM scan confirm each member feature?

    As an operator would read a small scan: remove the scan's plane (fitted outside the survey
    features), then compare the mean height inside each feature with the rest of the scan. A
    feature is confirmed when the sign matches the survey (pit/groove down, protrusion/ridge up)
    and the mean exceeds 2 noise σ / √(independent pixels), the rule of ``validate_relief``.
    """
    key = _afm_height_key(list(st.crops), fld)
    if key is None or st.T_used is None:
        return {}, None
    ref = fld[fld.reference]
    z_ref = warp_to_reference(st.crops[key].data.astype(np.float32), st.T_used, ref.shape)
    fin = np.isfinite(z_ref)
    if fin.sum() < 200:
        return {"note": "scan too small on the survey grid"}, z_ref
    rr, cc = np.nonzero(fin)
    bg = fin & (sv["labels"] == 0)
    A = lambda r, c: np.c_[np.ones(r.size), c, r]
    br, bc = np.nonzero(bg) if bg.sum() > 100 else (rr, cc)
    coef = np.linalg.lstsq(A(br, bc), z_ref[br, bc].astype(np.float64), rcond=None)[0]
    flat = np.full(z_ref.shape, np.nan, np.float32)
    flat[rr, cc] = z_ref[rr, cc] - A(rr, cc) @ coef
    rest = flat[bg] if bg.sum() > 100 else flat[fin]
    sigma = float(1.4826 * np.median(np.abs(rest - np.median(rest))))
    index = {f.id: i + 1 for i, f in enumerate(sv["feats"])}
    per, n_cov, n_ok, res = {}, 0, 0, {}
    for fid in st.members:
        if fid not in index:
            continue
        f = sv["feats"][index[fid] - 1]
        reg = sv["labels"] == index[fid]
        cov = float(fin[reg].mean()) if reg.any() else 0.0
        if cov < 0.8:
            per[fid] = f"not covered ({cov:.0%})"
            continue
        mean = float(np.nanmean(flat[reg]) - np.median(rest))
        sign = -1 if f.kind in ("pit", "groove") else 1
        ok = bool(np.sign(mean) == sign and abs(mean) > 2 * sigma / np.sqrt(max(reg.sum() / 25.0, 1.0)))
        n_cov += 1
        n_ok += ok
        per[fid] = f"{f.kind}: AFM {mean*1e3:+.1f} nm vs rest of scan -> {'confirms' if ok else 'does not confirm'}"
        res[fid] = {"tested": True, "confirmed": ok, "afm_relief_nm": round(mean * 1e3, 1),
                    "threshold_nm": round(2 * sigma * 1e3 / np.sqrt(max(reg.sum() / 25.0, 1.0)), 1)}
    for fid in st.members:
        res.setdefault(fid, {"tested": False, "note": per.get(fid, "not a relief feature of this survey")})
    return {"afm_key": key, "n_members": len(per), "n_covered": n_cov, "n_confirmed": n_ok,
            "noise_nm": round(sigma * 1e3, 2), "per_feature": per, "member_results": res}, z_ref


def score_afm_se(st, fld, sv: dict) -> dict:
    """SE-only sample: read the simulated AFM scan where it really landed, on the SE working grid.

    SE spots (members ``…-SR``): relief vs random spots of the same shape (unsigned; the SE hypothesis
    dark = lower is checked and reported). Boundary scans (``…-SB``): phase-height step between the two
    planned SE phases (plane + one offset per phase).
    """
    key = _afm_height_key(list(st.crops), fld)
    if key is None or st.T_used is None:
        return {}
    ref, g = fld[fld.reference], sv["grid"]
    sy, sx = (abs(ref.pixel_size_um[i]) / g.pitch_um[i] for i in (0, 1))
    S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])     # survey px -> working px
    z = warp_to_reference(st.crops[key].data.astype(np.float32), S @ st.T_used, g.shape)
    fin = np.isfinite(z)
    if fin.sum() < 200:
        return {"afm_key": key, "note": "scan too small on the SE grid"}
    rr, cc = np.nonzero(fin)
    w = (slice(rr.min(), rr.max() + 1), slice(cc.min(), cc.max() + 1))
    zc, lab, cl = z[w], sv["phase_labels"][w], sv["cand_labels"][w]
    res, _ = fit_phase_plane(zc, lab)
    pw = float(g.pitch_um[0])
    feats = {f.id: (i, f) for i, f in enumerate(sv["feats"], 1)}
    per, n_cov, n_ok, n_sign, results = {}, 0, 0, 0, {}
    for fid in st.members:
        if fid not in feats:
            continue
        i, f = feats[fid]
        if f.kind == "phase_boundary":
            pa, pb = f.properties["phase_a"], f.properties["phase_b"]
            r = phase_step(zc, lab, pa, pb, pw)
            if not r["measured"]:
                per[fid] = f"phases {pa + 1}/{pb + 1}: not measured ({r.get('note')})"
                continue
            n_cov += 1
            n_ok += r["significant"]
            results[fid] = {"tested": True, "confirmed": r["significant"], **{k: r[k] for k in
                        ("step_nm", "stderr_nm", "texture_nm", "share_a", "share_b")}}
            per[fid] = (f"phases {pa + 1}/{pb + 1}: step {r['step_nm']:+.1f} ± {r['stderr_nm']:.1f} nm "
                        f"(phase {pb + 1} minus {pa + 1}) -> {'measured' if r['significant'] else 'not significant'}")
            continue
        region = cl == i
        cov = float(np.isfinite(zc[region]).mean()) if region.any() else 0.0
        if cov < 0.8:
            per[fid] = f"not covered ({cov:.0%})"
            continue
        r = relief_vs_texture(res, region & np.isfinite(zc), pw, exclude=cl > 0)
        if not r["measured"]:
            per[fid] = f"{f.kind}: {r['note']}"
            continue
        n_cov += 1
        n_ok += r["confirmed"]
        agree = (r["relief_nm"] < 0) == (f.kind == "se_dark_spot")
        n_sign += agree
        results[fid] = {"tested": True, "confirmed": r["confirmed"], "afm_relief_nm": r["relief_nm"],
                    "threshold_nm": r["random_q_nm"], "sign_as_se_suggests": bool(agree)}
        per[fid] = (f"{f.kind}: AFM {r['relief_nm']:+.1f} nm vs ring (same shape elsewhere in the scan: 95 % below {r['random_q_nm']:.0f} nm) -> "
                    f"{'confirms' if r['confirmed'] else 'does not confirm'}; sign {'as' if agree else 'opposite to'} SE suggests")
    for fid in st.members:
        results.setdefault(fid, {"tested": False, "note": per.get(fid, "")})
    return {"afm_key": key, "n_members": len(per), "n_covered": n_cov, "n_confirmed": n_ok, "n_sign_as_se": n_sign,
            "per_feature": per, "member_results": results}


def score_map(st, fld, sv: dict, name: str, img: np.ndarray, T: np.ndarray) -> dict:
    """Contrast (vs ring) of a registered simulated map at each member feature."""
    ref = fld[fld.reference]
    m = warp_to_reference(img.astype(np.float32), T, ref.shape)
    index = {f.id: i + 1 for i, f in enumerate(sv["feats"])}
    out = {}
    for fid in st.members:
        if fid in index:
            reg = sv["labels"] == index[fid]
        else:
            f = next((c for c in sv["comp_feats"] if c.id == fid), None)
            if f is None:
                continue
            r0, c0, r1, c1 = f.bbox_px
            reg = np.zeros(ref.shape, bool)
            reg[r0:r1, c0:c1] = True
        if reg.any() and np.isfinite(m[reg]).mean() > 0.5:
            out[fid] = round(float(contrast_zscore(m, reg)), 2)
    res = {fid: ({"tested": True, "confirmed": bool(np.isfinite(out[fid]) and abs(out[fid]) > 2), "zscore_vs_ring": out[fid]}
                 if fid in out else {"tested": False, "note": "not covered by the registered map"}) for fid in st.members}
    return {"map": name, "zscore_vs_ring": out, "member_results": res,
            "n_with_contrast": int(sum(abs(v) > 2 for v in out.values() if np.isfinite(v))), "n_scored": len(out)}


# ------------------------------------------------------------------ step 5: display
def figure(s, fname, fld, sv, plan, sims, summary, path: Path, source: str = "BSD") -> None:
    ref = fld[fld.reference]
    fig, ax = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1.15, 1]})
    img = sv["image"]
    lo, hi = np.nanpercentile(img, (1, 99))
    ax[0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    sim_by_step = {x.step: x for x in sims}
    for p in plan:
        x = sim_by_step[p["step"]]
        col = OUTCOME_COLORS[x.score.get("outcome", "not simulable")]
        if p.get("scan_box_um"):
            bx, by, bw, bh = p["scan_box_um"]
            cs, rs = ref.world_to_pixel(np.array([bx, bx + bw]), np.array([by, by + bh]))
            ax[0].add_patch(Rectangle((min(cs), min(rs)), abs(cs[1] - cs[0]), abs(rs[1] - rs[0]), fill=False,
                                      ec=col, lw=1.6 if x.simulable else 0.8, ls="-" if x.simulable else "--"))
            ax[0].text(min(cs), min(rs) - 4, str(p["step"]), color=col, fontsize=7)
        elif p.get("position_um"):
            c, r = ref.world_to_pixel(*p["position_um"])
            ax[0].plot(c, r, "+", color=col, ms=7)
    for k, c in OUTCOME_COLORS.items():
        ax[0].plot([], [], "s", color=c, label=k)
    ax[0].legend(loc="lower left", fontsize=8, framealpha=0.8)
    ax[0].set_title(f"{s}/{fname}: plan made from {source} only ({len(plan)} steps); colour = simulated outcome",
                    fontsize=10)
    ax[0].axis("off")
    reg = [x for x in sims if x.error_um is not None]
    if reg:
        y = np.arange(len(reg))
        ax[1].barh(y + 0.2, [x.error_nominal_um for x in reg], 0.4, color="#bdbdbd", label="stage coordinates")
        ax[1].barh(y - 0.2, [x.error_um for x in reg], 0.4, color="#1f77b4", label="after registration")
        ax[1].set_yticks(y, [f"step {x.step}: {x.action}" for x in reg], fontsize=8)
        ax[1].invert_yaxis()
        ax[1].set_xlabel("position error of the simulated scan (µm)")
        ax[1].legend(fontsize=8)
    elif any(x.shared_frame for x in sims):
        ax[1].text(0.5, 0.5, "EDS recorded with the survey (same frame):\nno stage offset, no registration error",
                   ha="center", va="center")
        ax[1].axis("off")
    else:
        ax[1].text(0.5, 0.5, "no simulable step with ground truth", ha="center", va="center")
        ax[1].axis("off")
    ax[1].set_title("registration of the simulated measurements vs ground truth", fontsize=10)
    fig.suptitle(summary["headline"], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ------------------------------------------------------------------ main loop
def run_field(s, fname, args, material) -> dict:
    t0 = time.time()
    fld = load_sample(args.data, s)[fname]
    reg = load_results(Path(args.reg) / f"{s}_{fname}.json")
    out = Path(args.out)
    smp = load_sample(args.data, s)
    se_only = not any(f.by_modality(m) for f in smp.fields.values() for m in BSD_MODALITIES)
    source = "SE" if se_only else "BSD"
    elements = EDS_PHASE_ELEMENTS.get(s)
    eds_keys = element_keys(fld, "EDS", elements) if se_only and elements else None
    k_ref = EDS_KMEANS_REFERENCE.get((s, fname))
    eds_ref = kmeans_reference(fld, "EDS", k_ref) if eds_keys and k_ref else None

    sv = (survey_se if se_only else survey)(s, fname, fld)                            # 1
    plan = suggest(sv, material, args.max_scan_um)                                            # 2
    cfg = CONFIGS[s]
    if args.alignment_scan_um > 0:          # coarse scan per instrument first, to learn its stage offset
        plan = alignment_steps(fld, plan, side_um=args.alignment_scan_um) + plan
    sims, learned = [], {}                                                  # 3
    for p in plan:          # in plan order; each instrument learns its stage correction from its first good scan
        if eds_keys and p["action"] == "EDS point spectrum":     # exported maps: simulate the spot directly
            x = simulate_point(fld, p, reg, elements, correction=learned.get("EDS"), reference=eds_ref)
        else:
            x = simulate_step(fld, p, reg, cfg, correction=learned.get(_group_of(fld, p)))
        if (x.simulable and x.registration is not None and x.group not in learned
                and is_confident(x.registration, cfg)):
            learned[x.group] = learned_correction(x.registration, next(iter(x.crops.values())), fld[fld.reference])
            x.score["learned_stage_correction"] = True
        sims.append(x)
    for x in sims:                                                          # 4
        if not x.simulable:
            x.score["outcome"] = "not simulable"
            continue
        if x.crops:
            x.score["measured_channels"] = sorted(x.crops)
        if x.action == "EDS point spectrum":     # simulated and scored by simulate_point
            x.score["validation_method"] = "validate.eds_point_phase"
            x.score["member_results"] = {m: {"tested": True, "confirmed": x.score.get("outcome") == "confirmed"}
                                         for m in x.members}
            continue
        x.score["validation_method"] = "validate.registered_only"
        if x.error_um is None:
            x.score["outcome"] = "no ground truth"
        if x.T_used is None:
            x.score["outcome"] = "registration not confident"
            x.score["note"] = "weak match and no learned correction yet: on the instrument this triggers a landmark request"
            continue
        if x.group == "AFM" or (x.action.startswith(("AFM", "high-resolution AFM")) and x.group):
            sc = score_afm_se(x, fld, sv) if se_only else score_afm(x, fld, sv)[0]
            x.score.update(sc)
            if sc:
                x.score["validation_method"] = "validate.afm_se" if se_only else "validate.afm_relief_sign"
            if sc.get("n_covered"):
                x.score["outcome"] = "confirmed" if sc["n_confirmed"] else "not confirmed"
            elif "n_covered" in sc:
                x.score["outcome"] = "registered"
        elif x.group == "FIRE":
            k = next((k for k in x.crops if fld[k].modality == "FIRE_STIFFNESS"
                      and fld[k].attrs.get("direction") == "trace"), None)
            if k is not None:
                x.score.update(score_map(x, fld, sv, k, np.log(np.clip(x.crops[k].data, 1e-6, None)),
                                         x.T_used))
                x.score["validation_method"] = "validate.map_contrast"
            if x.error_um is not None:
                x.score["outcome"] = "confirmed" if x.score.get("n_with_contrast") else "registered"
        elif x.group == "EDS":
            cu = next((k for k in x.crops if "Cu" in k), None)
            zn = next((k for k in x.crops if "Zn" in k), None)
            if eds_keys:                         # SE-only sample: does the map hold both EDS phases?
                if eds_ref is not None:          # reference phases from k-means on all element maps
                    x.score.update(score_map_reference(x.crop_px, eds_ref))
                    x.score["validation_method"] = "validate.eds_map_reference"
                else:
                    x.score.update(score_map_phases(x.crops, eds_keys, elements))
                    x.score["validation_method"] = "validate.eds_map_phases"
                if x.shared_frame:               # recorded with the survey: judged on the phases alone
                    x.score["outcome"] = "confirmed" if x.score["both_phases"] else "not confirmed"
                elif x.error_um is not None:
                    x.score["outcome"] = "confirmed" if x.score["both_phases"] else "registered"
                x.score["member_results"] = {m: {"tested": True, "confirmed": bool(x.score["both_phases"])}
                                             for m in x.members}
                continue
            if cu and zn:
                a, b = (cv2.GaussianBlur(np.nan_to_num(x.crops[k].data).astype(np.float32), (0, 0), 0.7)
                        for k in (cu, zn))
                x.score.update(score_map(x, fld, sv, "Cu/(Cu+Zn)", a / np.maximum(a + b, 1e-6), x.T_used))
                x.score["validation_method"] = "validate.map_contrast"
            if x.error_um is not None:
                x.score["outcome"] = "confirmed" if x.score.get("n_with_contrast") else "registered"

    t = InstrumentTiming()
    plan_min = sum(p.get("est_time_min", 0) for p in plan)
    sim_min = sum(p.get("est_time_min", 0) for p, x in zip(plan, sims) if x.simulable)
    ref = fld[fld.reference]
    full_afm_min = round(min(int(np.ceil(ref.size_um[1] / 0.05)), 2048) / t.afm_line_frequency_hz / 60, 1)
    afm = [x for x in sims if x.simulable and "n_confirmed" in x.score]
    n_cov = sum(x.score.get("n_covered") or 0 for x in afm)
    n_ok = sum(x.score.get("n_confirmed") or 0 for x in afm)
    errs = [x.error_um for x in sims if x.error_um is not None]
    errs0 = [x.error_nominal_um for x in sims if x.error_nominal_um is not None]
    aimed = [x for x in sims if x.aim_error_um is not None and not x.shared_frame]   # shared frame: nothing to aim
    aim_first = [x.aim_error_um for x in aimed if not x.aimed_with_correction]
    aim_corr = [x.aim_error_um for x in aimed if x.aimed_with_correction]
    n_sim = sum(x.simulable for x in sims)
    summary = {
        "field": f"{s}/{fname}", "material": material or "not described",
        "survey": (f"{len(sv['comp_feats'])} SE-phase features, {sv['stats']['n_se_relief']} SE relief candidates, "
                   f"{sv['stats']['n_step_scans']} phase-boundary step scans ({sv['stats']['n_se_objects']} SE objects, "
                   "reference only)"
                   if se_only else f"{sv['stats']['n_features']} relief + {len(sv['comp_feats'])} composition features"),
        "plan_steps": len(plan), "plan_time_min": round(plan_min, 1),
        "simulable_steps": n_sim, "simulated_time_min": round(sim_min, 1),
        "full_field_afm_min": full_afm_min,
        "not_simulable": {c: sum(1 for x in sims if not x.simulable and x.category == c)
                          for c in sorted({x.category for x in sims if not x.simulable})},
        "afm_features_covered": n_cov, "afm_features_confirmed": n_ok,
        "registration_error_um_median": round(float(np.median(errs)), 3) if errs else None,
        "stage_error_um_median": round(float(np.median(errs0)), 2) if errs0 else None,
        "aim_error_um_stage_only": round(float(np.median(aim_first)), 2) if aim_first else None,
        "aim_error_um_after_learning": round(float(np.median(aim_corr)), 2) if aim_corr else None,
        "n_aimed_with_correction": len(aim_corr),
        "eds_maps_simulated": sum(x.simulable and x.action == "EDS map" for x in sims),
        "eds_maps_confirmed": sum(x.score.get("outcome") == "confirmed" and x.action == "EDS map" for x in sims),
        "eds_points_simulated": sum(x.simulable and x.action == "EDS point spectrum" for x in sims),
        "eds_points_confirmed": sum(x.score.get("outcome") == "confirmed" and x.action == "EDS point spectrum" for x in sims),
        "runtime_s": round(time.time() - t0, 1)}
    summary["headline"] = (
        f"{s}/{fname}: {len(plan)} steps planned from {source}; {n_sim} simulable with existing data"
        + (f"; AFM confirms {n_ok}/{n_cov} targeted features" if n_cov else "")
        + (f"; EDS maps with {'two reference' if eds_ref is not None else 'both'} phases "
           f"{summary['eds_maps_confirmed']}/{summary['eds_maps_simulated']}, "
           f"EDS points in the planned phase {summary['eds_points_confirmed']}/{summary['eds_points_simulated']}"
           if eds_keys else "")
        + (f"; scans land {summary['aim_error_um_stage_only']} µm off target with stage coordinates, "
           f"{summary['aim_error_um_after_learning']} µm after learning the offset" if aim_first and aim_corr else "")
        + (f"; registration error {summary['registration_error_um_median']} µm" if errs else ""))
    params = dict(sv["params"])
    if not se_only:
        params["plan.relief"] = {**RECOMMEND_PARAMS, "material": material, "material_rule": MATERIAL_RULE[material]}
    params["plan.combined"] = {"max_scan_um": args.max_scan_um, "afm_line_hz": t.afm_line_frequency_hz,
                               "eds_s_per_px": t.eds_map_time_per_pixel_s}
    if args.alignment_scan_um > 0 and any(str(p["step"]).startswith("0") for p in plan):
        params["plan.alignment_scan"] = {"side_um": args.alignment_scan_um, "pixel_um": 0.08}
    params["simulate.crop_register"] = {"local_radius_um": 2.0}
    if eds_keys:
        params["simulate.eds_point"] = {"radius_um": 0.45, "elements": list(elements)}
        if eds_ref is not None:
            params["simulate.eds_point"]["reference"] = eds_ref.method
    for x in sims:
        vm = x.score.get("validation_method")
        if vm and vm not in params:
            params[vm] = {"map": x.score["map"]} if vm == "validate.map_contrast" else \
                {"elements": "/".join(elements)} if vm == "validate.eds_map_phases" and elements else \
                {"reference": eds_ref.method, "phases": " / ".join(eds_ref.names)} \
                if vm == "validate.eds_map_reference" and eds_ref is not None else {}
    record = build_record(sample=s, field=fname, material=material, fld=fld, groups=frame_groups(fld), reg=reg,
                          se_only=se_only, sv=sv, plan=plan, params=params)
    (out / f"{s}_{fname}.json").write_text(json.dumps(
        {"summary": summary, "plan": plan, "steps": [x.to_dict() for x in sims], "record": record},
        indent=2, default=float))
    figure(s, fname, fld, sv, plan, sims, summary, out / f"{s}_{fname}.png", source)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--reg", default="report/registration")
    ap.add_argument("--out", default="report/pipeline")
    ap.add_argument("--max-scan-um", type=float, default=10.0,
                    help="largest merged AFM/FIRE scan side (10 µm at 20 nm pixels = 500 lines ≈ 17 min)")
    ap.add_argument("--alignment-scan-um", type=float, default=20.0,
                    help="side of the coarse alignment scan done first by each scanning instrument "
                         "(0 = none; 20 µm at 80 nm pixels ≈ 8 min)")
    ap.add_argument("--fields", nargs="*", default=[f"{s}/{f}" for s, f in FIELDS])
    ap.add_argument("--material", action="append", default=[], metavar="SAMPLE=TYPE",
                    help="optional material per sample: " + ", ".join(MATERIALS))
    args = ap.parse_args()
    mats = {}
    for item in args.material:
        name, _, kind = item.partition("=")
        if kind not in MATERIALS:
            ap.error(f"--material {item}: TYPE must be one of {', '.join(MATERIALS)}")
        mats[name] = kind
    Path(args.out).mkdir(parents=True, exist_ok=True)
    rows = []
    for item in args.fields:
        s, fname = item.split("/")
        row = run_field(s, fname, args, mats.get(s))
        rows.append(row)
        print("PIPELINE", json.dumps({k: v for k, v in row.items() if k != "not_simulable"}), flush=True)
    cols = ["field", "survey", "plan_steps", "simulable_steps", "aim_error_um_stage_only",
            "aim_error_um_after_learning", "registration_error_um_median", "afm_features_confirmed",
            "afm_features_covered", "plan_time_min"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |" for r in rows]
    why = [f"- {r['field']}: " + ", ".join(f"{v}× {k}" for k, v in r["not_simulable"].items())
           for r in rows if r.get("not_simulable")]
    (Path(args.out) / "summary.md").write_text(
        "Measurement loop: plan from SE/BSD only, then the plan's steps simulated with the existing data "
        "(cropped at the stage position, registered like new measurements).\n\n" + "\n".join(md)
        + "\n\nWhy some steps cannot be simulated with the existing data:\n" + "\n".join(why)
        + "\n\nAim error: distance between the planned box centre and where the scan really lands (ground truth "
          "= registration of the full map). The first scan of each instrument is placed with stage coordinates; "
          "once it is registered with confidence, the stage offset is learned and later scans are aimed with it.\n")


if __name__ == "__main__":
    main()
