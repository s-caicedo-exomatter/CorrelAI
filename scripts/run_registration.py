"""Register every field of every sample and write transforms + figures.

    python scripts/run_registration.py --data Data --out report/registration

Outputs per field: ``<sample>_<field>.json`` (transforms, metrics, drift) and
``<sample>_<field>_<group>.png`` (before/after overlays), plus a
``summary.json`` / ``summary.md`` table across all pairs.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
import skimage  # noqa: E402

from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.pipeline import RegConfig, register_field  # noqa: E402
from corrai.registration.plots import plot_pair  # noqa: E402
from corrai.registration.transforms import frame_groups, save_results  # noqa: E402

# Per-sample search radius (µm). Kept generous; see README for why the wire is tighter.
CONFIGS = {
    "brass": RegConfig(search_radius_um=15.0),
    "polymer": RegConfig(search_radius_um=8.0),
    # Wire AFM (20 µm, nested in the 60 µm SE field): stored stage coordinates are off by ≈19 µm, so it
    # needs a wide search; requiring ≥90 % overlap keeps edge positions from winning on the
    # quasi-periodic filament lattice. The watershed proxy is an independent cross-check.
    "wire": RegConfig(search_radius_um={"AFM": 22.0, "default": 4.0},
                      min_overlap={"AFM": 0.9, "default": 0.25},
                      kinds=("intensity", "gradient", "ws_mask")),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--out", default="report/registration")
    ap.add_argument("--samples", nargs="*", default=["brass", "polymer", "wire"])
    args = ap.parse_args()
    out = Path(args.out)
    env = {"python": platform.python_version(), "numpy": np.__version__, "skimage": skimage.__version__,
           "SimpleITK": sitk.Version_VersionString()}
    rows = []
    for s in args.samples:
        smp = load_sample(args.data, s)
        for fname, fld in smp.fields.items():
            groups = [g for g in frame_groups(fld) if g.name != "REF"]
            cfg = CONFIGS[s]
            if groups:
                results, shared = register_field(fld, cfg)
            else:  # single stored frame (e.g. wire 700 µm SE+EDS): only verify it
                from corrai.registration.pipeline import check_shared_frame
                results, shared = [], check_shared_frame(fld)
                print(f"{s}/{fname}: shared frame only -> {shared}", flush=True)
            save_results(results, out / f"{s}_{fname}.json",
                         extra={"config": {k: v for k, v in vars(cfg).items()}, "environment": env,
                                "shared_frame_check": shared,
                                "field_notes": fld.notes})
            for r in results:
                plot_pair(fld, r, out / f"{s}_{fname}_{r.group}.png")
                a, b, d = r.metrics["after"], r.metrics["before_metadata"], r.drift
                rows.append({"sample": s, "field": fname, "group": r.group, "status": r.status, "method": r.method,
                             "proxy": f"{r.proxies['best']['mov']} vs {r.proxies['best']['ref']} ({r.proxies['best']['kind']})",
                             "psr": round(r.proxies["best"]["psr"], 1), "consensus": r.proxies["consensus_top5"],
                             "ncc_before": round(b["ncc_intensity"], 3), "ncc_after": round(a["ncc_intensity"], 3),
                             "gradncc_after": round(a["ncc_gradient"], 3),
                             "shift_vs_stage_um": [round(v, 2) for v in r.metrics["correction_vs_metadata_um_xy"]],
                             "median_tile_residual_um": round(d.get("median_residual_um", float("nan")), 3),
                             "drift_um": round(d.get("linear_drift_across_overlap_um", float("nan")), 3),
                             "reliable_tiles": f"{d.get('n_reliable', 0)}/{d.get('n_tiles', 0)}",
                             "warnings": r.warnings})
                print(f"{s}/{fname}/{r.group}: NCC {b['ncc_intensity']:.2f} -> {a['ncc_intensity']:.2f}, "
                      f"PSR {r.proxies['best']['psr']:.1f}, {r.method}; {r.warnings}", flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    hdr = ["sample", "field", "group", "status", "proxy", "psr", "consensus", "ncc_before", "ncc_after", "gradncc_after",
           "shift_vs_stage_um", "median_tile_residual_um", "drift_um", "reliable_tiles", "warnings"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
