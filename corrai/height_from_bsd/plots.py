"""Figure for a :class:`~corrai.height_from_bsd.pipeline.HeightResult`."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _crop_box(mask: np.ndarray, pad: int = 10):
    r = np.where(mask.any(1))[0]
    c = np.where(mask.any(0))[0]
    return slice(max(r[0] - pad, 0), r[-1] + pad), slice(max(c[0] - pad, 0), c[-1] + pad)


def plot_height(res, out: str | Path, pitch_um: float) -> Path:
    """3×4 panel: signals, heights, errors, uncertainty, scatter."""
    m = res.metrics
    ov = res.overlap
    box = _crop_box(ov)
    ext = None
    fig, ax = plt.subplots(3, 4, figsize=(19, 14))

    def show(a, img, title, cmap="gray", sym=False, unit="", crop=False, vlim=None):
        im = img[box] if crop else img
        f = im[np.isfinite(im)]
        if vlim is None and f.size:
            lo, hi = np.percentile(f, [1, 99])
            if sym:
                hi = max(abs(lo), abs(hi))
                lo = -hi
            vlim = (lo, hi)
        h = a.imshow(im, cmap=cmap, vmin=vlim[0] if vlim else None, vmax=vlim[1] if vlim else None, extent=ext)
        a.set_title(title, fontsize=9)
        a.axis("off")
        cb = plt.colorbar(h, ax=a, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        if unit:
            cb.set_label(unit, fontsize=8)
        return vlim

    show(ax[0, 0], res.signals["composition"], "BSD composition (Σ quadrants)")
    show(ax[0, 1], res.signals["Dx"], "Dx = (E−W)/Σ", "RdBu_r", sym=True)
    show(ax[0, 2], res.signals["Dy"], "Dy = (N−S)/Σ", "RdBu_r", sym=True)
    over = np.where(res.edge_mask, 1.0, np.nan)
    show(ax[0, 3], res.signals["composition"], "composition edges (model least valid)")
    ax[0, 3].imshow(over, cmap="autumn", alpha=0.6)
    ax[0, 3].contour(ov, levels=[0.5], colors="cyan", linewidths=0.8)

    v = show(ax[1, 0], res.z_afm - np.nanmean(res.z_afm), "AFM height on SE grid (registered)", "viridis", unit="µm", crop=True)
    zb = res.z_bsd - np.nanmean(res.z_bsd[ov])
    show(ax[1, 1], zb, f"BSD height (this work), CV RMSE {m['cross_validation']['rmse_um']*1000:.0f} nm",
         "viridis", unit="µm", crop=True, vlim=v)
    if res.z_instrument is not None:
        zi = res.z_instrument - np.nanmean(res.z_instrument[ov])
        mi = m["instrument_sfs_vs_afm"]
        show(ax[1, 2], zi, f"instrument SfS height (as stored), RMSE {mi['rmse_um']*1000:.0f} nm",
             "viridis", unit="µm", crop=True, vlim=v)
    else:
        ax[1, 2].axis("off")
    show(ax[1, 3], res.error, f"error AFM − BSD (in-sample RMSE {m['vs_afm_in_sample']['rmse_um']*1000:.0f} nm)",
         "RdBu_r", sym=True, unit="µm", crop=True)

    show(ax[2, 0], res.sigma["sigma_noise"] * 1000, f"σ detector noise (MC), rms {m['uncertainty']['rms_sigma_noise_um']*1000:.1f} nm",
         "magma", unit="nm")
    show(ax[2, 1], res.sigma["sigma_calib"] * 1000, f"σ calibration (bootstrap MC), rms {m['uncertainty']['rms_sigma_calib_um']*1000:.1f} nm",
         "magma", unit="nm")
    show(ax[2, 2], res.sigma["sigma_predicted"] * 1000,
         f"σ predicted = noise⊕calib⊕model (edges {m['uncertainty']['sigma_model_um']['edges']*1000:.0f}, "
         f"off {m['uncertainty']['sigma_model_um']['off_edges']*1000:.0f} nm)", "magma", unit="nm")
    a = ax[2, 3]
    za = (res.z_afm - np.nanmean(res.z_afm[ov]))[ov]
    zbb = zb[ov]
    k = np.random.default_rng(0).choice(za.size, min(20000, za.size), replace=False)
    a.scatter(za[k], zbb[k], s=1, alpha=0.2, c="k")
    lim = np.percentile(np.r_[za, zbb], [0.5, 99.5])
    a.plot(lim, lim, "r--", lw=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("AFM height (µm)")
    a.set_ylabel("BSD height (µm)")
    a.set_title(f"r = {m['vs_afm_in_sample']['pearson_r']:.2f}, residual gain = {m['vs_afm_gain_fitted']['fitted_gain']:.2f} "
                f"({m['calibration'].get('domain', 'slope')}-domain calibration)",
                fontsize=9)
    fig.suptitle(f"{res.sample}/{res.field}: BSD quadrants → height vs AFM ({m['afm_key']}); "
                 f"pixel {pitch_um*1000:.1f} nm" + ("\n⚠ " + "; ".join(m["notes"]) if m["notes"] else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=72)
    plt.close(fig)
    return out


def plot_sfs(res, out: str | Path) -> Path:
    """2×3 panel for an AFM-rescaled instrument SfS (:class:`SfsCalibration`)."""
    m = res.metrics
    ov = res.overlap
    box = _crop_box(ov)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))

    def show(a, img, title, cmap="viridis", sym=False, unit="µm", vlim=None):
        f = img[np.isfinite(img)]
        if vlim is None and f.size:
            lo, hi = np.percentile(f, [1, 99])
            if sym:
                hi = max(abs(lo), abs(hi))
                lo = -hi
            vlim = (lo, hi)
        h = a.imshow(img, cmap=cmap, vmin=vlim[0], vmax=vlim[1])
        a.set_title(title, fontsize=9)
        a.axis("off")
        cb = plt.colorbar(h, ax=a, fraction=0.046, pad=0.02)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        return vlim

    zc = res.z_calibrated - np.nanmean(res.z_calibrated[ov])
    show(ax[0, 0], zc, f"SfS × g (g = {m['gain']:.2f} ± {m['gain_std']:.2f}), full field")
    ax[0, 0].contour(ov, levels=[0.5], colors="w", linewidths=0.8)
    za = (res.z_afm - np.nanmean(res.z_afm[ov]))[box]
    v = show(ax[0, 1], za, "AFM on SE grid (overlap)")
    show(ax[0, 2], zc[box], f"SfS × g (overlap), CV RMSE {m['cross_validation']['rmse_um']*1e3:.0f} nm", vlim=v)
    show(ax[1, 0], res.error_cv[box], "held-out (CV) error AFM − SfS×g", "RdBu_r", sym=True)
    sm = m["uncertainty"]["sigma_model_um"]
    show(ax[1, 1], res.sigma["sigma_predicted"] * 1e3,
         f"σ predicted (model: edges {sm['edges']*1e3:.0f}, off {sm['off_edges']*1e3:.0f} nm)", "magma", unit="nm")
    a = ax[1, 2]
    k = ov & np.isfinite(res.z_afm)
    xa = (res.z_afm - np.nanmean(res.z_afm[k]))[k]
    xb = zc[k]
    sel = np.random.default_rng(0).choice(xa.size, min(20000, xa.size), replace=False)
    a.scatter(xa[sel], xb[sel], s=1, alpha=0.2, c="k")
    lim = np.percentile(np.r_[xa, xb], [0.5, 99.5])
    a.plot(lim, lim, "r--", lw=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("AFM height (µm)")
    a.set_ylabel("SfS × g (µm)")
    folds = m["cross_validation"]["folds"]
    a.set_title(f"CV r = {folds[0]['pearson_r']:.2f} / {folds[1]['pearson_r']:.2f}; "
                f"CV-half gains {folds[0]['gain']:.2f} / {folds[1]['gain']:.2f}", fontsize=9)
    fig.suptitle(f"{res.sample}/{res.field}: instrument shape-from-shading rescaled with AFM ({m['afm_key']})"
                 + ("\n⚠ " + "; ".join(m["notes"]) if m["notes"] else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=72)
    plt.close(fig)
    return out
