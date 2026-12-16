"""Report figures for the composition pipeline (one PNG per stage and field)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from .maps import find_peaks  # noqa: E402
from .phases import masked_smooth  # noqa: E402

DPI = 72
CLASS_CMAP = ListedColormap([(0, 0, 0, 0), (0.1, 0.55, 1, 0.65), (1, 0.25, 0.1, 0.65), (1, 0.85, 0, 0.55)])
LABEL_CMAP = ListedColormap([(0.85, 0.85, 0.85), (0.85, 0.2, 0.1), (0.1, 0.4, 0.9)])
CONTRAST_CMAP = ListedColormap([(0.9, 0.9, 0.9), (0.1, 0.65, 0.2), (0.85, 0.2, 0.1), (0.1, 0.35, 0.9)])
PHASE_CMAP = ListedColormap([(0.85, 0.25, 0.2), (0.25, 0.45, 0.85), (0.3, 0.7, 0.3), (0.6, 0.4, 0.8), (0.9, 0.7, 0.2)])


def _show(ax, img, title="", cmap="gray", pct=(1, 99), cbar=True, extent=None, **kw):
    v = np.nanpercentile(img, pct)
    im = ax.imshow(img, cmap=cmap, vmin=v[0], vmax=v[1],
                   extent=None if extent is None else (extent[0], extent[1], extent[3], extent[2]), **kw)
    ax.set_title(title, fontsize=9)
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.046)
    return im


def _crop(mask: np.ndarray, pad: int = 10):
    rr, cc = np.nonzero(mask)
    return (slice(max(rr.min() - pad, 0), rr.max() + pad + 1), slice(max(cc.min() - pad, 0), cc.max() + pad + 1))


def _save(fig, out: Path) -> Path:
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_eds(cf, eds: dict, out: Path) -> Path:
    """Spectra with identified peaks and the element maps from the cube."""
    maps = eds["maps"]
    n = len(maps)
    fig = plt.figure(figsize=(4 * max(n, 3), 7.5))
    ax = fig.add_subplot(2, 1, 1)
    main = eds["spectra"].get("cumulative", eds["spectra"]["cube_sum"])
    for name, sp in eds["spectra"].items():
        if name == "cube_sum" and "cumulative" in eds["spectra"]:
            continue
        ax.semilogy(sp.energy_eV / 1e3, sp.counts_per_s_per_eV(), lw=0.8, label=f"{name} ({sp.live_time_s or 0:.1f} s live)")
    for p in find_peaks(main)[:10]:
        el, ln, _ = p["candidates"][0] if p["candidates"] else ("?", "", 0)
        ax.annotate(f"{el} {ln}", (p["energy_eV"] / 1e3, 1), textcoords="offset points", xytext=(0, -4), ha="center",
                    fontsize=7, rotation=90, xycoords=("data", "axes fraction"), va="top")
    ax.set(xlim=(0, 12), xlabel="energy (keV)", ylabel="counts / s / eV", title=f"{cf.sample}/{cf.name}: spectra")
    ax.legend(fontsize=8)
    for i, (el, m) in enumerate(maps.items()):
        a = fig.add_subplot(2, max(n, 3), max(n, 3) + i + 1)
        _show(a, ndi.gaussian_filter(m.per_second, 1.0), f"{el} {m.line}: net counts/s (σ=1 px)\nmedian SNR/px {np.median(m.snr):.1f}",
              cmap="viridis", extent=cf.cube.extent_um)
    return _save(fig, out)


def plot_bsd_vs_eds(cf, b: dict, m: dict, out: Path) -> Path:
    """Brass: BSD averaged onto the EDS grid, EDS Cu fraction and phases, per-phase scatter."""
    ext, ref = cf.cube.extent_um, cf.reference.extent_um
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.2))
    _show(axs[0], np.where(b["inside"], b["bsd_on_eds"], np.nan), "BSD averaged onto the EDS grid", "viridis", extent=ext)
    _show(axs[1], np.where(b["inside"], b["cu_frac"], np.nan), "EDS Cu / (Cu + Zn) counts", "viridis", extent=ext)
    _show(axs[2], np.where(b["inside"], b["phase_eds"], np.nan), "EDS phases (red Cu-rich)", "coolwarm", (0, 100), False, ext)
    for a in axs[:3]:
        a.set_xlim(ref[:2])
        a.set_ylim(ref[3], ref[2])
    for k, c, nm in ((1, "C3", "Cu-rich"), (0, "C0", "Zn-rich")):
        s = b["clean"] & (b["phase_eds"] == k)
        axs[3].scatter(b["bsd_on_eds"][s], b["cu_frac"][s], s=3, alpha=0.3, color=c, label=nm)
    axs[3].set(xlabel="BSD composition (a.u.)", ylabel="EDS Cu fraction",
               title=f"ΔBSD {m['delta_bsd_cu_minus_zn']:+.4f} ({m['delta_bsd_significance']:.0f}σ); "
                     f"r {m['pixel_r_registered']:.2f} (stage pos. {m['pixel_r_stage_position']:.2f})")
    axs[3].title.set_fontsize(9)
    axs[3].legend(fontsize=8, markerscale=3)
    return _save(fig, out)


def plot_contrast(arr: dict, out: Path, title: str) -> Path:
    """Sum, differences, object classes, d_peak vs S_rel, and (with AFM) d_peak vs AFM height."""
    bc, bc_raw, ob, rows = arr["bc"], arr["bc_raw"], arr["objects"], arr["afm_rows"]
    v = bc.valid
    lim = np.percentile(np.abs(bc_raw.d1[v] - np.median(bc_raw.d1[v])), 99.5)
    fig, axs = plt.subplots(2, 3, figsize=(18, 11))
    _show(axs[0, 0], bc.smoothed(bc.total), f"{title}: BSD sum S (= composition map)")
    for a, d, t in ((axs[0, 1], bc_raw.d1, "d₁ = (NE−SW)/(NE+SW)"), (axs[0, 2], bc_raw.d2, "d₂ = (NW−SE)/(NW+SE)")):
        im = a.imshow(d - np.median(d[v]), cmap="RdBu_r", vmin=-lim, vmax=lim)
        a.set_title(t + " (before crosstalk removal)", fontsize=9)
        plt.colorbar(im, ax=a, fraction=0.046)
    _show(axs[1, 0], bc.smoothed(bc.total), "classes: blue compositional · red topographic · yellow weak", cbar=False)
    axs[1, 0].imshow(ob.class_map, cmap=CLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
    for c, col in (("compositional", "C0"), ("topographic", "C3"), ("weak", "C1")):
        rr = [r for r in ob.table if r["class"] == c]
        rel = np.array([r["relief_detected"] for r in rr], bool)
        x = np.array([r["d_peak"] for r in rr])
        y = np.array([r["S_rel"] for r in rr])
        if len(rr):
            axs[1, 1].scatter(x[rel], y[rel], s=16, color=col, label=f"{c} (relief detected)")
            axs[1, 1].scatter(x[~rel], y[~rel], s=16, facecolors="none", edgecolors=col, label=f"{c} (no relief)")
    axs[1, 1].axvline(5, color="k", ls="--", lw=0.8)
    axs[1, 1].set(xscale="log", xlabel="d_peak (σ)", ylabel="S_rel", title="one point per object")
    axs[1, 1].legend(fontsize=7)
    if rows:
        for c, col in (("compositional", "C0"), ("topographic", "C3"), ("weak", "C1")):
            r_ = [x for x in rows if x["class"] == c]
            axs[1, 2].scatter([x["d_peak"] for x in r_], [x["h_extreme"] for x in r_], color=col, s=18, label=c)
        axs[1, 2].axhline(0, color="gray", lw=0.5)
        axs[1, 2].axvline(5, color="k", ls="--", lw=0.8)
        axs[1, 2].set(xscale="log", xlabel="BSD d_peak (σ)", ylabel="AFM extreme height vs ring (nm)",
                      title="objects inside the AFM scan")
        axs[1, 2].legend(fontsize=8)
    else:
        axs[1, 2].axis("off")
    return _save(fig, out)


def plot_relief(bc, rel: dict, out: Path, title: str) -> Path:
    """AFM labels and out-of-fold P (AFM area), and the contrast-type map of the whole field."""
    S = bc.smoothed(bc.total)
    has_afm = "rl" in rel
    fig, axs = plt.subplots(1, 4 if has_afm else 2, figsize=(22 if has_afm else 11, 5.6))
    axs = np.atleast_1d(axs)
    i = 0
    if has_afm:
        rl, cv = rel["rl"], rel["cv"]
        cr = _crop(rl.area)
        axs[0].imshow(S[cr], cmap="gray", vmin=np.percentile(S, 1), vmax=np.percentile(S, 99))
        axs[0].set_title(f"{title}: BSD sum (AFM area)", fontsize=9)
        axs[1].imshow(np.where(rl.labels >= 0, rl.labels, np.nan)[cr], cmap=LABEL_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axs[1].set_title("AFM labels: grey flat · red raised · blue pit", fontsize=9)
        oo = cv.oof_proba[cr]
        axs[2].imshow(np.clip(np.dstack([np.nan_to_num(oo[..., 1]), np.zeros(oo.shape[:2]), np.nan_to_num(oo[..., 2])]) * 1.5, 0, 1))
        axs[2].set_title("out-of-fold P(raised) red · P(pit) blue", fontsize=9)
        i = 3
    else:
        _show(axs[0], S, f"{title}: BSD sum", cbar=False)
        i = 1
    axs[i].imshow(rel["contrast_map"], cmap=CONTRAST_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axs[i].set_title("contrast type: green compositional · red raised · blue pit", fontsize=9)
    if has_afm:
        axs[i].contour(rel["rl"].area, [0.5], colors="y", linewidths=0.8, linestyles="--")
    return _save(fig, out)


def plot_phases(bc, pitch: float, ph: dict, m: dict, out: Path, title: str, truth: np.ndarray | None = None) -> Path:
    """Histogram (all vs interior pixels) with the chosen thresholds, and the phase maps."""
    pm0 = ph["no mask"]
    Ss, _ = masked_smooth(bc.total, bc.valid, m["no mask"]["smooth_um"] / pitch)
    gy, gx = np.gradient(np.nan_to_num(Ss, nan=np.nanmedian(Ss)))
    g = np.hypot(gx, gy)
    sel = bc.valid & np.isfinite(Ss)
    inner = sel & (g <= np.quantile(g[sel], 0.5))
    n_maps = len(ph) - ("truth" in ph) + (truth is not None)
    fig, axs = plt.subplots(1, 1 + n_maps, figsize=(6 * (1 + n_maps), 5.4))
    bins = np.linspace(*np.percentile(Ss[sel], [0.5, 99.9]), 200)
    axs[0].hist(Ss[sel], bins, color="0.6", label="all pixels")
    axs[0].hist(Ss[inner], bins, color="tab:blue", alpha=0.7, label="interiors (fit)")
    for t in pm0.thresholds:
        axs[0].axvline(t, color="k", ls="--")
    axs[0].set_yscale("log")
    axs[0].set(xlabel=f"smoothed BSD sum ({m['no mask']['smooth_um']} µm)",
               title=f"{title}: k = {m['no mask']['n_phases']} (no mask)")
    axs[0].legend(fontsize=8)
    j = 1
    if truth is not None:
        axs[j].imshow(np.where(truth >= 0, 1 - truth, np.nan), cmap=PHASE_CMAP, vmin=0, vmax=4, interpolation="nearest")
        axs[j].set_title("reference (EDS) phases: red darker (Cu-rich), blue brighter; white ignored", fontsize=8)
        j += 1
    for nm, pm in ph.items():
        if nm == "truth":
            continue
        k = m[nm]["n_phases"]
        L = pm.labels.astype(float)
        # colours as in the reference panel: brightest blue (1), next darker red (0), darker extras 2, 3, …
        lab = np.where(L == k - 1, 1, np.where(L == k - 2, 0, 2 + (k - 3 - L)))
        lab = np.where((pm.labels < 0) | pm.relief, np.nan, lab)
        axs[j].imshow(lab, cmap=PHASE_CMAP, vmin=0, vmax=4, interpolation="nearest")
        sc = m[nm].get("scores_vs_reference", {})
        s_txt = f"; vs EDS (AFM area) {sc['AFM area']:.3f}" if "AFM area" in sc else ""
        axs[j].set_title(f"{nm}: k = {k}; blue brightest, red next darker (white: masked){s_txt}", fontsize=8)
        if truth is not None:
            axs[j].contour(truth == 1, [0.5], colors="k", linewidths=0.4)
        j += 1
    return _save(fig, out)


def plot_wire(cf, w: dict, out: Path) -> Path:
    els = list(w["smoothed"])
    ext = cf.eds_maps[els[0]].extent_um
    fig, axs = plt.subplots(1, len(els) + 1, figsize=(4 * (len(els) + 1), 3.8))
    for a, el in zip(axs, els):
        _show(a, w["smoothed"][el], f"{cf.name}: {el} (exported, σ=2 px)", "viridis", cbar=False, extent=ext)

    def norm(a):
        lo, hi = np.percentile(a, [1, 99])
        return np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
    rgb_els = [e for e in ("Cu", "Nb", "Ta") if e in w["smoothed"]]
    if len(rgb_els) == 3:
        axs[-1].imshow(np.dstack([norm(w["smoothed"][e]) for e in rgb_els]), extent=(ext[0], ext[1], ext[3], ext[2]))
        axs[-1].set_title("R Cu · G Nb · B Ta", fontsize=9)
    else:
        axs[-1].axis("off")
    return _save(fig, out)


# ------------------------------------------------------------------ EDS measurement plan (run_features.py)

COMP_KIND_COLORS = {"compositional_bright": "#1f9ad6", "compositional_dark": "#d62728", "phase": "#ff9f1c"}


def plot_eds_plan(S: np.ndarray, valid: np.ndarray, contrast_type: np.ndarray | None, phases: np.ndarray | None,
                  comp_feats: list, other_feats: list, plan: list[dict], grid, title: str, out, n_show: int = 15,
                  dpi: int = 70) -> None:
    """EDS plan figure, laid out like the relief figure of ``run_features.py``.

    Left: BSD sum with the top composition features. Middle: contrast type (compositional / raised /
    pit, from the BSD classifier) with the BSD phase boundaries. Right: every EDS step of the
    combined plan on the BSD sum: maps (dashed boxes), point spectra (+; magenta = representative
    of merged points, cyan = phase point, yellow = other), and the point spectra merged into a
    map (small grey ×).
    """
    def px(x, y):
        return (x - grid.origin_um[0]) / grid.pitch_um[1], (y - grid.origin_um[1]) / grid.pitch_um[0]

    Sv = np.where(valid, S, np.nan)
    lo, hi = np.nanpercentile(Sv, [1, 99])
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    ax[0].imshow(Sv, cmap="gray", vmin=lo, vmax=hi)
    objs = [f for f in comp_feats if f.kind != "phase"]
    kinds = sorted({f.kind for f in objs[:n_show]})
    for f in objs[:n_show]:
        r0, c0, r1, c1 = f.bbox_px
        ax[0].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=COMP_KIND_COLORS.get(f.kind, "w"), lw=1.5))
        ax[0].text(c1, r0, f.id.split("-")[-1], color="k", fontsize=7, bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
    if kinds:
        ax[0].legend(handles=[plt.matplotlib.patches.Patch(color=COMP_KIND_COLORS[k], label=k) for k in kinds],
                     fontsize=8, loc="lower left")
    ax[0].set_title(f"BSD sum and top-{min(n_show, len(objs))} compositional objects", fontsize=10)

    if contrast_type is not None:
        ax[1].imshow(np.where(valid, contrast_type, 0), cmap=CONTRAST_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
        ax[1].legend(handles=[plt.matplotlib.patches.Patch(color=CONTRAST_CMAP(i), label=l) for i, l in
                              enumerate(("no contrast", "compositional", "raised", "pit"))], fontsize=8, loc="lower left")
    else:
        ax[1].imshow(Sv, cmap="gray", vmin=lo, vmax=hi)
    k = int(phases.max()) + 1 if phases is not None and phases.size else 0
    if k >= 2:
        ax[1].contour(phases, levels=np.arange(k - 1) + 0.5, colors="k", linewidths=1.2)
    ax[1].set_title("contrast type (BSD classifier)" + (f"; black = boundaries of {k} BSD phases" if k >= 2 else "; 1 BSD phase"),
                    fontsize=10)

    ax[2].imshow(Sv, cmap="gray", vmin=lo, vmax=hi)
    H, W = S.shape

    def label(c, r, text, col):
        c, r = float(np.clip(c, 0, W * 0.82)), float(np.clip(r, 12, H - 5))
        ax[2].text(c, r, text, color=col, fontsize=7, bbox=dict(fc="k", ec="none", alpha=0.6, pad=0.5))

    by_id = {f.id: f for f in list(comp_feats) + list(other_feats)}
    eds = [p for p in plan if p["action"].startswith("EDS")]
    covered = {c for p in eds for c in p.get("covers", [])}
    for cid in covered:
        if cid in by_id:
            r, c = by_id[cid].centroid_px
            ax[2].plot(c, r, "x", color="0.75", ms=6, mew=1.2)
    n_map = n_pt = 0
    for p in eds:
        if p["action"] == "EDS map" and p.get("scan_box_um"):
            n_map += 1
            x0, y0, w, h = p["scan_box_um"]
            c0, r0 = px(x0, y0)
            ax[2].add_patch(plt.Rectangle((c0, r0), w / grid.pitch_um[1], h / grid.pitch_um[0], fill=False, ec="yellow",
                                          lw=2, ls="--"))
            label(c0 + 3, r0 + 12, f"{p['step']}: map {w:.0f} µm" + (f", {len(p['covers'])} merged" if p.get("covers") else ""),
                  "yellow")
        elif p.get("position_um"):
            n_pt += 1
            c, r = px(*p["position_um"])
            f = by_id.get(p["members"][0])
            col = "magenta" if p.get("represents") else "cyan" if f is not None and f.kind == "phase" else "yellow"
            ax[2].plot(c, r, "+", color=col, ms=12, mew=2)
            extra = f" (+{len(p['represents'])})" if p.get("represents") else ""
            label(c + 8, r, f"{p['step']}: point{extra}", col)
    ax[2].set_xlim(0, S.shape[1])
    ax[2].set_ylim(S.shape[0], 0)
    from matplotlib.lines import Line2D
    ax[2].legend(handles=[plt.matplotlib.patches.Patch(fill=False, ec="yellow", ls="--", lw=2, label="EDS map"),
                          Line2D([], [], marker="+", ls="", color="yellow", ms=10, mew=2, label="point spectrum (object)"),
                          Line2D([], [], marker="+", ls="", color="cyan", ms=10, mew=2, label="point spectrum (phase)"),
                          Line2D([], [], marker="+", ls="", color="magenta", ms=10, mew=2, label="representative (+n merged)"),
                          Line2D([], [], marker="x", ls="", color="0.75", ms=7, mew=1.2, label="point merged into a map")],
                 fontsize=7, loc="lower left", facecolor="0.2", labelcolor="w", framealpha=0.8)
    ax[2].set_title(f"EDS plan: {n_map} maps, {n_pt} point spectra", fontsize=10)
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
