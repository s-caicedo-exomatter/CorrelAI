"""Before/after overlay figures for registration results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..loaders.channel import Field  # noqa: E402
from . import proxies as P  # noqa: E402
from .transforms import PairResult, warp_to_reference  # noqa: E402


def _norm01(a: np.ndarray) -> np.ndarray:
    f = np.isfinite(a)
    if not f.any():
        return np.zeros_like(a)
    lo, hi = np.percentile(a[f], [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def composite(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """Magenta = reference, green = moving; white where both are bright."""
    r, m = _norm01(ref), _norm01(mov)
    m = np.where(np.isfinite(mov), m, 0)
    return np.dstack([r, np.where(np.isfinite(mov), m, r * 0.35), r])


def checkerboard(ref: np.ndarray, mov: np.ndarray, n: int = 8) -> np.ndarray:
    """Alternating tiles of reference and warped moving image."""
    r, m = _norm01(ref), _norm01(mov)
    yy, xx = np.indices(ref.shape)
    cb = ((yy * n // ref.shape[0]) + (xx * n // ref.shape[1])) % 2 == 0
    out = np.where(cb & np.isfinite(mov), m, r)
    return out


def plot_pair(fld: Field, res: PairResult, out: str | Path, max_px: int = 1000) -> Path:
    """Save a 4-panel figure: before, after, checkerboard, tile residuals."""
    ref = fld[res.reference_key]
    mov_key = res.proxies["best"]["mov"]
    if mov_key.startswith("eds_cube"):
        cube = next(iter(fld.cubes.values()))
        mov_img = cube.total_counts().astype(np.float32)
    else:
        mov_img = P.base_image(fld[mov_key])
    pol = res.proxies["best"]["polarity"]
    step = max(1, int(np.ceil(max(ref.shape) / max_px)))
    D = np.diag([1 / step, 1 / step, 1.0])
    D[:2, 2] = (1 / step - 1) / 2  # keep pixel-centre convention when decimating
    ref_img = P.base_image(ref)[::step, ::step] if step > 1 else P.base_image(ref)
    ref_disp = P.highpass(ref_img, 40)
    shp = ref_disp.shape
    mov_disp = pol * P.highpass(mov_img, 40 * max(1, mov_img.shape[0] / shp[0]))
    before = warp_to_reference(mov_disp, D @ np.asarray(res.T_metadata), shp)
    after = warp_to_reference(mov_disp, D @ res.T, shp)

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.9))
    ax[0].imshow(composite(ref_disp, before))
    init = "manual landmark" if res.proxies.get("initialisation") else "stage coords"
    ax[0].set_title(f"before ({init})\nNCC={res.metrics['before_metadata']['ncc_intensity']:.2f}", fontsize=9)
    ax[1].imshow(composite(ref_disp, after))
    a = res.metrics["after"]
    ax[1].set_title(f"after: {res.method}\nNCC={a['ncc_intensity']:.2f}  gradNCC={a['ncc_gradient']:.2f}", fontsize=9)
    ax[2].imshow(checkerboard(ref_disp, after), cmap="gray")
    ax[2].set_title("checkerboard (after)", fontsize=9)
    ax[3].imshow(_norm01(ref_disp), cmap="gray", alpha=0.6)
    pw = res.proxies["working_pitch_um"]
    ps = abs(ref.pixel_size_um[1]) * step
    tiles = res.drift.get("tiles", [])
    if tiles:
        c = np.array([t["center_rc"] for t in tiles]) * pw / ps
        s = np.array([t["shift_rc"] for t in tiles]) * pw / ps
        rel = np.array([t["reliable"] for t in tiles])
        # arrow length: 1 µm residual -> 8 % of the panel width
        sc = 0.08 * shp[1] / (1.0 / ps)
        for ok, col in ((True, "lime"), (False, "red")):
            k = rel == ok
            if k.any():
                ax[3].quiver(c[k, 1], c[k, 0], s[k, 1] * sc, -s[k, 0] * sc, color=col, angles="xy",
                             scale_units="xy", scale=1, width=0.006)
    d = res.drift
    ax[3].set_title(f"tile residuals (arrow 1 µm = 8% width; green=reliable)\nmedian {d.get('median_residual_um', float('nan')):.3f} µm, "
                    f"max {d.get('max_residual_um', float('nan')):.3f} µm", fontsize=9)
    for x in ax:
        x.axis("off")
    best = res.proxies["best"]
    fig.suptitle(f"{res.sample}/{res.field}: {res.group} → {res.reference_key} [{res.status}]   (proxy {best['mov']} vs {best['ref']}, "
                 f"{best['kind']}, PSR={best['psr']:.1f}, consensus={res.proxies['consensus_top5']:.1f})"
                 + ("\n⚠ " + "; ".join(res.warnings) if res.warnings else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out
