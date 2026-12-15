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
from corrai.registration.pipeline import RegConfig, landmark_transform, register_field  # noqa: E402
from corrai.registration.transforms import metadata_transform  # noqa: E402
from corrai.registration.plots import plot_pair  # noqa: E402
from corrai.registration.transforms import frame_groups, save_results  # noqa: E402

# Per-sample search radius (µm). Kept generous; see README for why the wire is tighter.
CONFIGS = {
    "brass": RegConfig(search_radius_um=15.0),
    "polymer": RegConfig(search_radius_um=8.0),
    # Wire AFM (20 µm, nested in the 60 µm SE field): stored stage coordinates are off by ≈19.5 µm, so it
    # needs a wide search; requiring ≥90 % overlap keeps edge positions from winning on the
    # quasi-periodic filament lattice. The watershed proxy is an independent cross-check.
    # An active entry in config/landmarks.json overrides this with its own (small) search window.
    "wire": RegConfig(search_radius_um={"AFM": 22.0, "default": 4.0},
                      min_overlap={"AFM": 0.9, "default": 0.25},
                      kinds=("intensity", "gradient", "ws_mask")),
}

DEFAULT_LANDMARKS = Path(__file__).resolve().parents[1] / "config" / "landmarks.json"


def needs_landmark(r, cfg) -> bool:
    """Safeguard: cross-correlation too weak to trust -> ask the user for a landmark."""
    weak = r.proxies["best"]["psr"] < cfg.weak_psr and r.proxies["consensus_top5"] < 0.6
    return r.status != "registered" or weak


def landmark_request_figure(fld, r, path) -> None:
    """Side-by-side moving / reference images with µm grids, to pick one common point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from corrai.registration import proxies as P
    best = r.proxies["best"]["mov"]
    ref = fld[r.reference_key]
    mov = fld[best] if best in fld.channels else fld[r.moving_keys[0]]
    fig, ax = plt.subplots(1, 2, figsize=(18, 9))
    for a, ch, name in ((ax[0], mov, "MOVING"), (ax[1], ref, "REFERENCE")):
        img = P.base_image(ch)
        step = max(1, int(np.ceil(max(img.shape) / 1500)))
        img = img[::step, ::step]
        h, w = ch.size_um
        lo, hi = np.nanpercentile(img, [1, 99])
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(0, w, h, 0))
        a.set_xticks(np.arange(0, w + 1e-6, max(1, round(w / 12))))
        a.set_yticks(np.arange(0, h + 1e-6, max(1, round(h / 12))))
        a.grid(color="cyan", alpha=0.4, lw=0.6)
        a.set_title(f"{name}: {ch.key} ({w:.0f} × {h:.0f} µm)", fontsize=10)
        a.set_xlabel("x (µm from left)")
        a.set_ylabel("y (µm from top)")
    fig.suptitle(f"{r.sample}/{r.field}/{r.group}: cross-correlation not reliable "
                 f"(PSR {r.proxies['best']['psr']:.1f}, status {r.status}). Pick ONE feature visible in both "
                 f"images and add its (x, y) in µm to config/landmarks.json", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Data")
    ap.add_argument("--out", default="report/registration")
    ap.add_argument("--samples", nargs="*", default=["brass", "polymer", "wire"])
    ap.add_argument("--append", action="store_true", help="keep summary rows of samples not re-run")
    ap.add_argument("--landmarks", default=str(DEFAULT_LANDMARKS), help="JSON file of manual landmarks")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "numpy": np.__version__, "skimage": skimage.__version__,
           "SimpleITK": sitk.Version_VersionString()}
    lm_path = Path(args.landmarks)
    landmarks = {k: v for k, v in json.loads(lm_path.read_text()).items() if not k.startswith("_")} \
        if lm_path.exists() else {}
    requests = []
    rows = []
    for s in args.samples:
        smp = load_sample(args.data, s)
        for fname, fld in smp.fields.items():
            groups = [g for g in frame_groups(fld) if g.name != "REF"]
            cfg = CONFIGS[s]
            init = {}
            for key, lm in landmarks.items():
                ls, lf, lg = key.split("/")
                if (ls, lf) != (s, fname):
                    continue
                ref = fld[fld.reference]
                mov = fld[lm["moving_key"]]
                (rdy, rdx), (mdy, mdx) = (tuple(abs(v) for v in c.pixel_size_um) for c in (ref, mov))
                mx, my = lm["moving_xy_um"]
                rx, ry = lm["reference_xy_um"]
                init[lg] = landmark_transform((mx / mdx - 0.5, my / mdy - 0.5), (rx / rdx - 0.5, ry / rdy - 0.5),
                                              metadata_transform(mov, ref))
                if "search_radius_um" in lm:
                    r_cfg = cfg.search_radius_um if isinstance(cfg.search_radius_um, dict) \
                        else {"default": cfg.search_radius_um}
                    cfg = RegConfig(**{**vars(cfg), "search_radius_um": {**r_cfg, lg: lm["search_radius_um"]}})
            if groups:
                results, shared = register_field(fld, cfg, init_T=init)
                for r in results:
                    lm = landmarks.get(f"{s}/{fname}/{r.group}")
                    if lm:
                        r.proxies["initialisation"] = {"type": "manual landmark", **lm}
                        r.warnings.append("initialised from a manual landmark (see proxies.initialisation)")
                    if needs_landmark(r, cfg):
                        fig = out / f"landmark_request_{s}_{fname}_{r.group}.png"
                        landmark_request_figure(fld, r, fig)
                        requests.append({"key": f"{s}/{fname}/{r.group}", "status": r.status,
                                         "psr": r.proxies["best"]["psr"], "consensus": r.proxies["consensus_top5"],
                                         "already_has_landmark": bool(lm), "figure": fig.name,
                                         "moving_key": r.proxies["best"]["mov"] if r.proxies["best"]["mov"]
                                         in fld.channels else r.moving_keys[0]})
            else:  # single stored frame (e.g. wire 700 µm SE+EDS): only verify it
                from corrai.registration.pipeline import check_shared_frame
                results, shared = [], check_shared_frame(fld)
                print(f"{s}/{fname}: shared frame only -> {shared}", flush=True)
            save_results(results, out / f"{s}_{fname}.json",
                         extra={"config": {k: v for k, v in vars(cfg).items()}, "environment": env,
                                "landmarks": {g: landmarks[f"{s}/{fname}/{g}"] for g in init},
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
    (out / "landmark_requests.json").write_text(json.dumps(requests, indent=2))
    if requests:
        print("\nSAFEGUARD: cross-correlation not reliable for:")
        for q in requests:
            print(f"  {q['key']}  (PSR {q['psr']:.1f}, status {q['status']}) -> see {out / q['figure']}")
        print(f"Add a landmark for each to {lm_path} (format: see its _help and the wire example), then re-run.")
    if args.append and (out / "summary.json").exists():
        old = [r for r in json.loads((out / "summary.json").read_text()) if r["sample"] not in args.samples]
        rows = old + rows
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    hdr = ["sample", "field", "group", "status", "proxy", "psr", "consensus", "ncc_before", "ncc_after", "gradncc_after",
           "shift_vs_stage_um", "median_tile_residual_um", "drift_um", "reliable_tiles", "warnings"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(str(r[h]) for h in hdr) + " |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
