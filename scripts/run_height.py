"""BSD quadrants -> height, AFM comparison and uncertainty for every BSD field.

    python scripts/run_height.py --data Data --reg report/registration --out report/height

Requires the registration JSON files written by ``run_registration.py``.
Per field it writes ``metrics.json``, ``maps.npz`` (all maps on the SE grid)
and ``overview.png``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from corrai.height_from_bsd.pipeline import HeightConfig, bsd_height  # noqa: E402
from corrai.height_from_bsd.plots import plot_height, plot_sfs  # noqa: E402
from corrai.height_from_bsd.sfs_calibration import calibrate_sfs  # noqa: E402
from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.transforms import load_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--reg", default="report/registration")
    ap.add_argument("--out", default="report/height")
    args = ap.parse_args()
    rows, sfs_rows = [], []
    for s in ("brass", "polymer", "wire"):
        smp = load_sample(args.data, s)
        for fname, fld in smp.fields.items():
            if len(fld.by_modality("BSD_Q")) < 4:
                print(f"{s}/{fname}: no 4-quadrant BSD -> skipped")
                continue
            if not fld.by_modality("AFM_HEIGHT"):
                print(f"{s}/{fname}: no AFM -> skipped")
                continue
            reg = load_results(Path(args.reg) / f"{s}_{fname}.json")
            res = bsd_height(fld, reg, HeightConfig())
            od = Path(args.out) / f"{s}_{fname}"
            od.mkdir(parents=True, exist_ok=True)
            (od / "metrics.json").write_text(json.dumps(res.metrics, indent=2, default=float))
            np.savez_compressed(od / "maps.npz", z_bsd=res.z_bsd, z_afm=res.z_afm, error=res.error,
                                overlap=res.overlap, edge_mask=res.edge_mask,
                                **{k: v for k, v in res.sigma.items()},
                                **({"z_instrument": res.z_instrument} if res.z_instrument is not None else {}))
            plot_height(res, od / "overview.png", abs(fld[fld.reference].pixel_size_um[1]))
            m = res.metrics
            row = {"sample": s, "field": fname, "afm": m["afm_key"],
                   "afm_rms_nm": round(m["vs_afm_in_sample"]["afm_rms_um"] * 1e3, 1),
                   "bsd_rmse_in_sample_nm": round(m["vs_afm_in_sample"]["rmse_um"] * 1e3, 1),
                   "bsd_rmse_cv_nm": round(m["cross_validation"]["rmse_um"] * 1e3, 1),
                   "bsd_r": round(m["vs_afm_in_sample"]["pearson_r"], 3),
                   "bsd_rmse_highpass_nm": round(m["vs_afm_in_sample"]["rmse_highpass_um"] * 1e3, 1),
                   "afm_rms_highpass_nm": round(m["vs_afm_in_sample"]["afm_rms_highpass_um"] * 1e3, 1),
                   "sfs_rmse_nm": round(m["instrument_sfs_vs_afm"]["rmse_um"] * 1e3, 1) if m["instrument_sfs_vs_afm"] else None,
                   "sfs_r": round(m["instrument_sfs_vs_afm"]["pearson_r"], 3) if m["instrument_sfs_vs_afm"] else None,
                   "sfs_scaled_rmse_cv_nm": round(m["instrument_sfs_vs_afm_gain_fitted"]["cv_rmse_um_single_gain"] * 1e3, 1) if m["instrument_sfs_vs_afm"] else None,
                   "sigma_noise_nm": round(m["uncertainty"]["rms_sigma_noise_um"] * 1e3, 2),
                   "sigma_calib_nm": round(m["uncertainty"]["rms_sigma_calib_um"] * 1e3, 2),
                   "sigma_model_edges_nm": round(m["uncertainty"]["sigma_model_um"]["edges"] * 1e3, 1),
                   "sigma_model_off_nm": round(m["uncertainty"]["sigma_model_um"]["off_edges"] * 1e3, 1),
                   "coverage_2sigma_cv": round(m["uncertainty"]["coverage_2sigma_with_model_term_cv"], 3),
                   "alt_height_domain_rmse_cv_nm": round(m["alternative_calibration"]["cv_rmse_um"] * 1e3, 1),
                   "rmse_edges_nm": round(m["composition_edges"]["rmse_on_edges_um"] * 1e3, 1),
                   "rmse_off_edges_nm": round(m["composition_edges"]["rmse_off_edges_um"] * 1e3, 1),
                   "notes": m["notes"]}
            rows.append(row)
            print(json.dumps(row), flush=True)

            # instrument shape-from-shading rescaled with AFM (team's chosen height product)
            if fld.by_modality("BSD_HEIGHT"):
                sc = calibrate_sfs(fld, reg)
                (od / "sfs_metrics.json").write_text(json.dumps(sc.metrics, indent=2, default=float))
                np.savez_compressed(od / "sfs_maps.npz", z_calibrated=sc.z_calibrated, z_afm=sc.z_afm,
                                    error_cv=sc.error_cv, overlap=sc.overlap, edge_mask=sc.edge_mask, **sc.sigma)
                plot_sfs(sc, od / "sfs_overview.png")
                sm = sc.metrics
                sfs_rows.append({
                    "sample": s, "field": fname, "gain": round(sm["gain"], 3), "gain_std": round(sm["gain_std"], 3),
                    "gain_transferable": sm["gain_transferable"],
                    "cv_half_gains": [round(f["gain"], 2) for f in sm["cross_validation"]["folds"]],
                    "afm_rms_nm": round(sm["vs_afm_in_sample"]["afm_rms_um"] * 1e3, 1),
                    "raw_sfs_rmse_nm": round(sm["vs_afm_raw_sfs"]["rmse_um"] * 1e3, 1),
                    "rescaled_rmse_cv_nm": round(sm["cross_validation"]["rmse_um"] * 1e3, 1),
                    "cv_r": [round(f["pearson_r"], 2) for f in sm["cross_validation"]["folds"]],
                    "our_bsd_model_rmse_cv_nm": row["bsd_rmse_cv_nm"],
                    "sigma_model_edges_nm": round(sm["uncertainty"]["sigma_model_um"]["edges"] * 1e3, 1),
                    "sigma_model_off_nm": round(sm["uncertainty"]["sigma_model_um"]["off_edges"] * 1e3, 1),
                    "coverage_2sigma_cv": round(sm["uncertainty"]["coverage_2sigma_cv"], 3),
                    "notes": sm["notes"]})
                print("SfS:", json.dumps(sfs_rows[-1]), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(rows, indent=2))
    (Path(args.out) / "sfs_summary.json").write_text(json.dumps(sfs_rows, indent=2))
    for name, rr in (("summary.md", rows), ("sfs_summary.md", sfs_rows)):
        if rr:
            hdr = list(rr[0])
            md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            md += ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rr]
            (Path(args.out) / name).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
