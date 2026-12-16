"""Composition pipeline for every field: EDS, BSD vs EDS, contrast type, relief classifier, phases.

    python scripts/run_composition.py --data Data --reg report/registration --out report/composition

Requires the registration JSON files written by ``run_registration.py``. Per field it writes
``metrics.json``, one PNG per stage (``eds``, ``bsd_vs_eds``, ``contrast``, ``relief``, ``phases``,
``wire``; ``se_phases`` for fields without BSD), ``features.json`` (``Feature`` records for ``corrai.features``) and ``maps.npz`` (BSD sum, classes, P(relief) in %, phase maps on the reference grid;
not versioned). Across fields it writes
``summary.json`` and ``summary.md``. See ``corrai/composition/README.md`` for what each stage does.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from corrai.composition import plots  # noqa: E402
from corrai.composition.se_only import plot_se_only  # noqa: E402
from corrai.composition.pipeline import (RELIEF_FEATURES_BY_MATERIAL, CompositionConfig, relief_features_for,  # noqa: E402
                                        run_sample)
from corrai.features.recommend import MATERIALS, describe_materials  # noqa: E402


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def _save_npz(path: Path, arrays: dict, attempts: int = 3) -> None:
    """Write via a temporary file and retry: closing large files in a synced folder (OneDrive)
    can time out."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    for i in range(attempts):
        try:
            np.savez_compressed(tmp, **arrays)
            tmp.replace(path)
            return
        except OSError as e:
            print(f"writing {path.name} failed ({e}); retry {i + 1}/{attempts}", flush=True)
            time.sleep(5)
    print(f"giving up on {path}", flush=True)


def summary_row(sample: str, fname: str, m: dict) -> dict:
    row = {"sample": sample, "field": fname}
    eds = m.get("eds", {})
    row["eds_cube"] = bool(eds)
    b = m.get("bsd_vs_eds")
    row["dBSD_Cu_minus_Zn"] = f"{b['delta_bsd_cu_minus_zn']:+.4f} ({b['delta_bsd_significance']:.0f}σ)" if b else None
    row["r_BSD_EDS_reg/stage"] = f"{b['pixel_r_registered']:.2f} / {b['pixel_r_stage_position']:.2f}" if b else None
    c = m.get("contrast")
    row["objects_comp/topo/weak"] = "/".join(str(c["objects"].get(k, 0)) for k in ("compositional", "topographic", "weak")) if c else None
    afm = (c or {}).get("afm")
    row["topographic_raised_afm"] = "{}/{}".format(*afm["topographic_raised_over_15nm"]) if afm else None
    row["relief_sign_agree_afm"] = "{}/{}".format(*afm["objects"]["relief_sign_agreement"]) if afm else None
    rel = m.get("relief", {})
    cv = rel.get("cv")
    row["relief_cv_bal_acc"] = _r(cv["balanced_accuracy"]) if cv else None
    row["relief_found@flat_kept"] = f"{cv['relief_found']:.2f}@{cv['flat_kept']:.2f}" if cv else None
    auc = rel.get("roc_auc_relief_vs_flat")
    row["auc_model_vs_abs_d"] = f"{auc['model (out-of-fold)']:.2f}/{auc['|d|']:.2f}" if auc else None
    ph = m.get("phases")
    if ph:
        row["phases_k_no_mask/mask"] = "/".join(str(ph[k]["n_phases"]) for k in ph)
        sc = [ph[k].get("scores_vs_reference", {}).get("AFM area") for k in ph]
        row["phase_vs_eds_no_mask/mask"] = "/".join("-" if s is None else f"{s:.3f}" for s in sc) if any(sc) else None
    if "features" in m:
        row["composition_features"] = " ".join(f"{k}:{v}" for k, v in m["features"]["by_kind"].items()) or "0"
    so = m.get("se_only")
    if so:
        row["se_only_phases"] = f"{so['method']}: {so['n_phases']}"
    w = m.get("wire")
    if w:
        row["wire_elements"] = ",".join(w["elements"])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--reg", default="report/registration")
    ap.add_argument("--out", default="report/composition")
    ap.add_argument("--samples", nargs="*", default=["brass", "polymer", "wire"])
    ap.add_argument("--no-maps", action="store_true", help="skip maps.npz")
    ap.add_argument("--material", action="append", default=[], metavar="SAMPLE=TYPE",
                    help="optional material type per sample (same as run_features.py), used to choose the relief "
                         "classifier input: " + ", ".join(f"{k} -> {v}" for k, v in RELIEF_FEATURES_BY_MATERIAL.items())
                         + ". Without it: bsd. Example: --material brass=metal --material polymer=polymer")
    ap.add_argument("--relief-features", default=None, choices=["bsd", "se", "bsd+se"],
                    help="input features of the relief classifier for every sample; overrides --material "
                         "(default: from --material, else bsd)")
    args = ap.parse_args()
    material: dict[str, str] = {}
    for item in args.material:
        name, _, kind = item.partition("=")
        if kind not in MATERIALS:
            ap.error(f"--material {item}: TYPE must be one of {', '.join(MATERIALS)}\n" + describe_materials())
        material[name] = kind
    out = Path(args.out)
    rows = []
    for s in args.samples:
        t0 = time.time()
        cfg = CompositionConfig(relief_features=relief_features_for(material.get(s), args.relief_features))
        print(f"{s}: material {material.get(s) or 'not described'}, relief features {cfg.relief_features}", flush=True)
        res = run_sample(args.data, s, args.reg, cfg)
        for fname, r in res.items():
            od = out / f"{s}_{fname}"
            od.mkdir(parents=True, exist_ok=True)
            m, a = r.metrics, r.arrays
            (od / "metrics.json").write_text(json.dumps({"sample": s, "field": fname, **({"material": material[s]} if s in material else {}),
                                                         "config": cfg.__dict__, **m},
                                                        indent=2, default=float, ensure_ascii=False))
            cf_field = a.get("composition_field")
            if "eds" in a:
                plots.plot_eds(cf_field, a["eds"], od / "eds.png")
            if "wire" in a:
                plots.plot_wire(cf_field, a["wire"], od / "wire.png")
            if "bsd_vs_eds" in a:
                plots.plot_bsd_vs_eds(cf_field, a["bsd_vs_eds"], m["bsd_vs_eds"], od / "bsd_vs_eds.png")
            if "contrast" in a:
                plots.plot_contrast(a["contrast"], od / "contrast.png", f"{s}/{fname}")
            if "relief" in a:
                plots.plot_relief(a["contrast"]["bc_raw"], a["relief"], od / "relief.png", f"{s}/{fname}")
            if "phases" in a:
                plots.plot_phases(a["contrast"]["bc_raw"], a["pitch"], a["phases"], m["phases"], od / "phases.png",
                                  f"{s}/{fname}", a["phases"].get("truth"))
            if "se_only" in a:
                so = a["se_only"]
                plot_se_only(so["image"], so["phases"], so["features"], so["grid"],
                             f"{s}/{fname}: no BSD, phases from SE only ({m['se_only']['method']}); EDS plan from them",
                             od / "se_phases.png")
            if "features" in a:
                g = a["se_only"]["grid"] if "se_only" in a else None
                (od / "features.json").write_text(json.dumps(
                    {"sample": s, "field": fname, "source": "composition:se-only" if g else "composition",
                     "grid": {"name": g.name, "pitch_um": g.pitch_um, "origin_um": g.origin_um,
                              "note": "SE grid area-averaged to the working pitch (bbox_px / centroid_px refer to it)"} if g else
                             {"name": f"{s}-{fname}", "note": "reference (SE) grid of the field"},
                     "features": [f.to_dict() for f in a["features"]]}, indent=2, default=float, ensure_ascii=False))
            if not args.no_maps and "contrast" in a:
                bc = a["contrast"]["bc"]
                mp = {"S": bc.total.astype(np.float32), "valid": bc.valid,
                      "object_classes": a["contrast"]["objects"].class_map.astype(np.int8)}
                if "relief" in a:
                    mp["p_relief_percent"] = np.round(100 * np.nan_to_num(a["relief"]["P"])).astype(np.uint8)  # flat/raised/pit
                    mp["contrast_type"] = a["relief"]["contrast_map"].astype(np.int8)
                for nm, pm in a.get("phases", {}).items():
                    if nm != "truth":
                        mp[f"phases_{nm.replace(' ', '_')}"] = pm.labels
                        mp[f"relief_mask_{nm.replace(' ', '_')}"] = pm.relief
                if "bsd_vs_eds" in a:
                    mp["eds_cu_rich_on_bsd"] = a["bsd_vs_eds"]["cu_rich_bsd"]
                    mp["eds_cu_fraction_on_bsd"] = a["bsd_vs_eds"]["cu_frac_bsd"].astype(np.float16)
                _save_npz(od / "maps.npz", mp)
            rows.append(summary_row(s, fname, m))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        print(f"{s}: {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    hdr = list(dict.fromkeys(k for r in rows for k in r))
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join("" if r.get(h) is None else str(r.get(h)) for h in hdr) + " |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
