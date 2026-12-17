"""How the relief classifier's input features change the composition workflow.

The workflow separates relief from composition with the relief classifier's P(raised) + P(pit).
It is used in three places, and this study runs the full pipeline (``run_sample``) once per
feature set (``CompositionConfig.relief_features`` = "bsd", "se", "bsd+se") and scores each:

1. **Relief model** itself: spatial-CV balanced accuracy and ROC AUC relief vs flat.
2. **Separation (contrast-type map)**: every pixel with BSD contrast is called compositional,
   raised or pit. Scored against AFM on the labelled AFM pixels, with out-of-fold probabilities
   (honest): *composition purity* = share of pixels called compositional that AFM sees as flat;
   *relief leakage* = share of AFM-relief contrast pixels wrongly called compositional;
   *composition kept* = share of AFM-flat contrast pixels called compositional; *sign correct* =
   raised/pit right among AFM relief called relief. Plus the full-field fractions (full model) and
   how much the map changes against BSD-only outside the AFM.
3. **Phase map with the relief mask** (brass: scored against the EDS phases) and the **composition
   features** (objects flagged as relief, checked with AFM).

    python scripts/experiments/relief_feature_sets.py      # ~12 min → report/composition/relief_feature_sets.{json,md,png}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from corrai.composition import bsd_classifier as K  # noqa: E402
from corrai.composition.features import build_composition_features, feature_counts, validate_features  # noqa: E402
from corrai.composition.pipeline import RELIEF_FEATURE_SETS, CompositionConfig, afm_on_grid, run_sample  # noqa: E402
from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.transforms import load_results  # noqa: E402
from corrai.composition.plots import CONTRAST_CMAP  # noqa: E402

LABEL = {"bsd": "BSD-only", "se": "SE-only", "bsd+se": "BSD+SE"}


def separation(bc, P_honest, rl) -> dict:
    """Contrast-type map from out-of-fold P, scored against the AFM labels on contrast pixels."""
    cm = K.contrast_map(bc, P_honest)
    lab = rl.labels
    m = (lab >= 0) & (cm > 0)
    comp, rel = cm == 1, cm >= 2
    flat, afm_rel = lab == 0, lab > 0
    sign_ok = ((cm == 2) & (lab == 1)) | ((cm == 3) & (lab == 2))

    def frac(num, den):
        d = int((m & den).sum())
        return float((m & den & num).sum() / d) if d else float("nan")

    return {"contrast_px_labelled": int(m.sum()),
            "afm_relief_share_of_contrast": frac(afm_rel, np.ones_like(m)),
            "composition_purity": frac(flat, comp), "relief_leakage": frac(comp, afm_rel),
            "composition_kept": frac(comp, flat), "sign_correct": frac(sign_ok, afm_rel & rel)}


def composition_features(r, fld, reg_dir: str, cfg: CompositionConfig, P_honest: np.ndarray):
    """Composition features with this run's relief classifier (out-of-fold P inside the AFM area), AFM and
    EDS evidence, and their validation (the planning path builds them without the classifier)."""
    rp = Path(reg_dir) / f"{r.sample}_{r.field}.json"
    reg = load_results(rp) if rp.exists() else {}
    afm = afm_on_grid(fld, reg, fld[fld.reference].shape)
    eds_maps = eds_area = None
    b = r.arrays.get("bsd_vs_eds")
    if b is not None and "EDS" in reg and reg["EDS"].status == "registered":
        eds_maps, eds_area = {"eds_Cu_fraction_net": b["cu_frac_bsd"]}, b["eds_valid_bsd"]
    cf = build_composition_features(fld, r.sample, r.field, cfg, p_relief=P_honest, afm=afm, eds_maps=eds_maps,
                                    eds_area=eds_area)
    k = cf.params["phases"]["n_phases"]
    val = validate_features(cf.feats, afm_rows=cf.afm_rows, afm_area=cf.afm_area, object_labels=cf.objects.labels,
                            eds_maps=eds_maps, phase_labels=cf.phase_labels if k >= 2 else None)
    return cf.feats, val


def evaluate(res: dict, mode: str, maps: dict, smp, reg_dir: str, cfg: CompositionConfig) -> dict:
    out = {}
    for fname, r in res.items():
        if "relief" not in r.arrays or "rl" not in r.arrays["relief"]:
            continue
        rr = r.arrays["relief"]
        rl, bc = rr["rl"], r.arrays["contrast"]["bc_raw"]
        oof = rr["cv"].oof_proba
        P_h = np.where(np.isfinite(oof).all(-1, keepdims=True), oof, rr["P"])
        cm_full = rr["contrast_map"]
        v = bc.valid
        maps[(r.sample, fname, mode)] = cm_full
        cvm = r.metrics["relief"]["cv"]
        ph = r.metrics["phases"].get("relief model", {})
        feats, val_all = composition_features(r, smp[fname], reg_dir, cfg, P_h)
        objs = [f for f in feats if f.kind.startswith("compositional")]
        flagged = sum(any("relief classifier sees relief" in fl for fl in f.flags) for f in objs)
        val = val_all.get("afm", {})
        out[f"{r.sample}/{fname}"] = {
            "relief_model": {"balanced_accuracy": cvm["balanced_accuracy"], "recall_raised": cvm["recall_raised"],
                             "recall_pit": cvm["recall_pit"],
                             "auc_relief_vs_flat": r.metrics["relief"]["roc_auc_relief_vs_flat"]["model (out-of-fold)"]},
            "separation_vs_afm": separation(bc, P_h, rl),
            "full_field_fractions": {k: float((cm_full[v] == i).mean()) for i, k in
                                     ((1, "compositional"), (2, "raised"), (3, "pit"))},
            "phases_relief_mask": {"n_phases": ph.get("n_phases"), "masked_fraction": ph.get("masked_fraction"),
                                   "scores_vs_eds": ph.get("scores_vs_reference")},
            "phases_no_mask_n": r.metrics["phases"]["no mask"].get("n_phases"),
            "composition_objects": {"n": len(objs), "flagged_relief": flagged,
                                    "afm_covered": val.get("n_objects_covered"),
                                    "afm_flat_fraction": val.get("afm_flat_fraction"),
                                    "flagged_relief_afm_not_flat": val.get("flagged_relief_afm_not_flat")},
            "eds_recommendations": feature_counts(feats)["recommendations"],
        }
    return out


def map_changes(maps: dict, res_by_mode: dict) -> dict:
    """Share of contrast pixels (outside the AFM area) whose type differs from the BSD-only map."""
    out = {}
    for (smp, fname, mode), cm in maps.items():
        if mode == "bsd":
            continue
        ref = maps[(smp, fname, "bsd")]
        area = res_by_mode["bsd"][smp][fname].arrays["relief"]["rl"].area
        m = ((cm > 0) | (ref > 0)) & ~area
        out.setdefault(f"{smp}/{fname}", {})[LABEL[mode]] = float((cm[m] != ref[m]).mean()) if m.any() else float("nan")
    return out


def figure(maps: dict, res_by_mode: dict, path: Path) -> None:
    keys = sorted({(s, f) for s, f, _ in maps})
    fig, ax = plt.subplots(len(keys), 4, figsize=(17, 4.3 * len(keys)))
    ax = np.atleast_2d(ax)
    for i, (s, f) in enumerate(keys):
        r = res_by_mode["bsd"][s][f]
        bc = r.arrays["contrast"]["bc_raw"]
        S = np.where(bc.valid, bc.total, np.nan)
        lo, hi = np.nanpercentile(S, [1, 99])
        ax[i, 0].imshow(S, cmap="gray", vmin=lo, vmax=hi)
        ax[i, 0].contour(r.arrays["relief"]["rl"].area, levels=[0.5], colors="yellow", linewidths=1)
        ax[i, 0].set_title(f"{s}/{f}: BSD sum (AFM area in yellow)", fontsize=9)
        for j, mode in enumerate(RELIEF_FEATURE_SETS, 1):
            ax[i, j].imshow(maps[(s, f, mode)], cmap=CONTRAST_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
            ax[i, j].set_title(f"contrast type, relief model {LABEL[mode]}", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    ax[0, 1].legend(handles=[matplotlib.patches.Patch(color=CONTRAST_CMAP(i), label=l) for i, l in
                             enumerate(("no contrast", "compositional", "raised", "pit"))], fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


def markdown(rows: dict, changes: dict) -> str:
    f = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.2f}" if isinstance(x, float) else str(x))
    L = ["# Relief classifier input features: effect on the composition workflow", "",
         "Full pipeline run once per feature set (`CompositionConfig.relief_features`). Separation scores use "
         "out-of-fold probabilities on the labelled AFM pixels that have BSD contrast.", ""]
    fields = list(next(iter(rows.values())))
    sections = [
        ("1. Relief model (spatial CV)", lambda d: [d["relief_model"]["balanced_accuracy"], d["relief_model"]["recall_raised"],
                                                    d["relief_model"]["recall_pit"], d["relief_model"]["auc_relief_vs_flat"]],
         ["balanced acc.", "recall raised", "recall pit", "AUC relief vs flat"]),
        ("2. Separation of relief and composition vs AFM", lambda d: [d["separation_vs_afm"][k] for k in
                                                                      ("composition_purity", "relief_leakage", "composition_kept", "sign_correct")],
         ["composition purity", "relief leakage", "composition kept", "sign correct"]),
        ("3. Full field: share of valid pixels", lambda d: [d["full_field_fractions"][k] for k in ("compositional", "raised", "pit")],
         ["compositional", "raised", "pit"]),
        ("4. Phase map with the relief mask, composition objects", lambda d: [
            d["phases_relief_mask"]["n_phases"], d["phases_relief_mask"]["masked_fraction"],
            (d["phases_relief_mask"]["scores_vs_eds"] or {}).get("EDS area"),
            (d["phases_relief_mask"]["scores_vs_eds"] or {}).get("AFM area, near relief"),
            d["composition_objects"]["flagged_relief"], d["composition_objects"]["flagged_relief_afm_not_flat"]],
         ["phases", "masked", "phase vs EDS (EDS area)", "near AFM relief", "objects flagged relief", "flagged that AFM sees as relief"]),
    ]
    for title, get, hdr in sections:
        L += [f"## {title}", "", "| field | features | " + " | ".join(hdr) + " |", "|---|---|" + "---|" * len(hdr)]
        for fld in fields:
            for mode in RELIEF_FEATURE_SETS:
                L.append(f"| {fld} | {LABEL[mode]} | " + " | ".join(f(x) for x in get(rows[mode][fld])) + " |")
        L.append("")
    L += ["## 5. Contrast map outside the AFM: share of contrast pixels whose type changes vs BSD-only", "",
          "| field | SE-only | BSD+SE |", "|---|---|---|"]
    L += [f"| {k} | {f(v.get('SE-only'))} | {f(v.get('BSD+SE'))} |" for k, v in changes.items()]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--reg", default="report/registration")
    ap.add_argument("--out", default="report/composition")
    args = ap.parse_args()
    out = Path(args.out)
    rows, maps, res_by_mode = {}, {}, {}
    for mode in RELIEF_FEATURE_SETS:
        cfg = CompositionConfig(relief_features=mode)
        res_by_mode[mode], rows[mode] = {}, {}
        for sample in ("brass", "polymer"):
            t0 = time.time()
            res = run_sample(args.data, sample, args.reg, cfg)
            res_by_mode[mode][sample] = res
            rows[mode].update(evaluate(res, mode, maps, load_sample(args.data, sample), args.reg, cfg))
            print(f"{LABEL[mode]} {sample}: {time.time() - t0:.0f} s", flush=True)
    changes = map_changes(maps, res_by_mode)
    figure(maps, res_by_mode, out / "relief_feature_sets.png")
    (out / "relief_feature_sets.json").write_text(json.dumps({"rows": rows, "map_changes_vs_bsd": changes}, indent=2, default=float))
    md = markdown(rows, changes)
    (out / "relief_feature_sets.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
