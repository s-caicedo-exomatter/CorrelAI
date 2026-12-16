"""Phase maps from BSD brightness after masking relief.

Weak compositional (phase) contrast, such as α/β brass (≈ 0.5 % yield step), is below the per-pixel
noise and only appears after smoothing over ~0.5 µm. Relief (scratches, pits, particles) is
much stronger and would leak into that smoothing and bias any threshold. So:

1. a relief mask: from any per-pixel relief score (a classifier's P(relief), an anomaly score,
   or AFM), thresholded and dilated (:func:`relief_mask`);
2. **normalised convolution**: smooth the BSD sum using only unmasked pixels,
   G(S·w) / G(w). Masked pixels get the average of their unmasked surroundings, and are left
   unassigned where too little unmasked area is nearby (:func:`masked_smooth`);
3. phases by brightness: Otsu (2 phases) or a Gaussian mixture (n phases) on the smoothed
   values of unmasked pixels (:func:`phase_map_by_contrast`).
4. optionally, the number of phases is chosen from the data (:func:`choose_n_phases`): a BIC
   candidate with an *effective* sample size, then physical acceptance tests per phase.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


def relief_mask(score: np.ndarray, threshold: float, valid: np.ndarray, pitch_um: float,
                dilate_um: float = 0.15) -> np.ndarray:
    """Pixels with ``score ≥ threshold``, dilated by ``dilate_um`` (relief edges and halos)."""
    m = np.nan_to_num(score, nan=0.0) >= threshold
    if dilate_um > 0:
        m = ndi.binary_dilation(m, iterations=max(int(round(dilate_um / pitch_um)), 1))
    return m & valid


def masked_smooth(img: np.ndarray, keep: np.ndarray, sigma_px: float,
                  min_weight: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Normalised convolution: Gaussian smoothing of ``img`` using only ``keep`` pixels.

    Returns ``(smoothed, weight)``; ``smoothed`` is NaN where the local fraction of kept pixels
    (``weight``) is below ``min_weight``.
    """
    w = keep.astype(np.float64)
    num = ndi.gaussian_filter(np.where(keep, img, 0.0), sigma_px)
    den = ndi.gaussian_filter(w, sigma_px)
    out = num / np.maximum(den, 1e-12)
    out[den < min_weight] = np.nan
    return out, den


@dataclass
class PhaseMap:
    labels: np.ndarray                 # int8 phase index (0 = darkest … n−1 = brightest), −1 unassigned
    smoothed: np.ndarray               # masked-smoothed brightness used for the decision
    thresholds: list[float]            # brightness thresholds between phases
    relief: np.ndarray                 # the relief mask that was excluded
    coverage: float                    # fraction of valid pixels that got a phase
    info: dict = field(default_factory=dict)


def phase_map_by_contrast(S: np.ndarray, valid: np.ndarray, pitch_um: float, relief: np.ndarray | None = None,
                          smooth_um: float = 0.6, n_phases: int = 2, min_weight: float = 0.2,
                          fit_mask: np.ndarray | None = None, seed: int = 0, **auto_kw) -> PhaseMap:
    """Phase map from the BSD sum ``S`` after excluding ``relief`` (bool mask; None = no masking).

    ``n_phases="auto"`` picks the number with :func:`choose_n_phases` (extra keyword arguments go
    there) and uses that model's thresholds, fitted on phase interiors only; the choice is stored
    in ``info["n_phases_choice"]``. On brass this interior fit alone puts the α/β threshold in the
    right place even without a relief mask (0.99 vs EDS, against 0.53 for Otsu on all pixels).

    Two phases: Otsu threshold. More: a 1-D Gaussian mixture, with thresholds where the posterior
    of neighbouring components cross. The thresholds are fitted on unmasked pixels only (and only
    inside ``fit_mask`` if given, e.g. where the relief mask is trustworthy). Phase 0
    is the darkest (lowest yield, lower mean Z for pure compositional contrast).
    """
    choice = None
    if n_phases == "auto":
        choice = choose_n_phases(S, valid, pitch_um, relief=relief, smooth_um=smooth_um, min_weight=min_weight,
                                 fit_mask=fit_mask, seed=seed, **auto_kw)
        n_phases = choice.n_phases
    relief = np.zeros(S.shape, bool) if relief is None else relief
    keep = valid & ~relief & np.isfinite(S)
    Ss, w = masked_smooth(np.nan_to_num(S), keep, smooth_um / pitch_um, min_weight)
    sel = keep & np.isfinite(Ss) & (fit_mask if fit_mask is not None else True)
    vals = Ss[sel]
    if choice is not None:
        thr = list(choice.table[n_phases - 1]["thresholds"])
    elif n_phases == 1:
        thr = []
    elif n_phases == 2:
        from skimage.filters import threshold_otsu
        thr = [float(threshold_otsu(vals))]
    else:
        thr = _gmm_thresholds(_fit_gmm(vals, n_phases, seed), vals)
    lab = np.full(S.shape, -1, np.int8)
    ok = valid & np.isfinite(Ss)
    lab[ok] = np.searchsorted(np.asarray(thr), Ss[ok]).astype(np.int8)
    info = {"masked_fraction": float((relief & valid).sum() / max(valid.sum(), 1)), "smooth_um": smooth_um,
            "n_phases": n_phases}
    if choice is not None:
        info["n_phases_choice"] = choice
    return PhaseMap(lab, Ss, thr, relief, float(ok.sum() / max(valid.sum(), 1)), info)


# --------------------------------------------------------------------------------------------
# Choosing the number of phases
# --------------------------------------------------------------------------------------------

def _fit_gmm(vals: np.ndarray, k: int, seed: int = 0, n_max: int = 200000):
    from sklearn.mixture import GaussianMixture
    x = vals[::max(vals.size // n_max, 1), None]
    return GaussianMixture(k, n_init=3, random_state=seed).fit(x)


def _gmm_thresholds(gm, vals: np.ndarray) -> list[float]:
    """Brightness thresholds where the most probable component (sorted by mean) changes."""
    k = gm.n_components
    if k == 1:
        return []
    order = np.argsort(gm.means_.ravel())
    grid = np.linspace(vals.min(), vals.max(), 4000)
    best = np.argmax(gm.predict_proba(grid[:, None])[:, order], 1)
    thr = []
    for j in range(1, k):
        idx = np.flatnonzero(best >= j)
        thr.append(float(grid[idx[0]]) if idx.size else float(vals.max()))
    return thr


def _open_fraction(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Binary opening with a disk (via two distance transforms; fast for large radii)."""
    if radius_px < 1 or not mask.any():
        return mask.copy()
    core = ndi.distance_transform_edt(mask) > radius_px
    if not core.any():
        return core
    return ndi.distance_transform_edt(~core) <= radius_px


@dataclass
class PhaseCountResult:
    n_phases: int                      # accepted number of phases
    n_bic: int                         # candidate from BIC (effective sample size)
    table: list[dict]                  # diagnostics for every k = 1 … k_max
    n_eff: float                       # effective number of independent samples used in BIC
    params: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"BIC candidate k = {self.n_bic} (N_eff ≈ {self.n_eff:.0f}); accepted k = {self.n_phases}",
                 f"{'k':>2s} {'ΔBIC':>8s} {'min D':>6s} {'max dip':>8s} {'min area µm²':>13s} "
                 f"{'min coher.':>10s}  pass  failing"]
        b0 = min(r["bic"] for r in self.table)
        for r in self.table:
            lines.append(f"{r['k']:2d} {r['bic'] - b0:8.1f} {r['min_D']:6.2f} {r['max_dip']:8.2f} "
                         f"{r['min_area_um2']:13.1f} {r['min_coherence']:10.2f}  {'yes' if r['passes'] else 'no ':4s}  "
                         f"{', '.join(r['failing'])}")
        return "\n".join(lines)


def choose_n_phases(S: np.ndarray, valid: np.ndarray, pitch_um: float, relief: np.ndarray | None = None,
                    smooth_um: float = 0.6, k_max: int = 5, min_weight: float = 0.2,
                    fit_mask: np.ndarray | None = None, min_D: float = 2.0, max_dip: float = 0.5,
                    min_area_um2: float = 1.0, min_area_frac: float = 0.005, min_coherence: float = 0.5,
                    interior_q: float = 0.5, seed: int = 0) -> PhaseCountResult:
    """Choose the number of BSD brightness phases after relief masking.

    0. **Phase interiors only.** Smoothing turns every boundary into a band of intermediate values,
       which fills the histogram between real phases and attracts mixture components. The fit and
       the histogram use only the ``interior_q`` fraction of unmasked pixels with the smallest
       gradient of the smoothed brightness. Without boundaries this drops pixels at random, so it
       does not bias the result.
    1. **BIC with an effective sample size.** The smoothed brightness of neighbouring pixels is
       nearly identical, so the pixel count overstates the evidence and plain BIC keeps adding
       components. The log-likelihood is scaled to ``N_eff = n_pixels / (4π σ_px²)``, the number of
       independent correlation areas of the Gaussian smoothing. The k with the lowest BIC is the
       candidate.
    2. **Acceptance tests**, walking down from the candidate to the largest k whose phases all pass:

       * *separation*: Ashman's ``D = √2 |μ_i − μ_j| / √(σ_i² + σ_j²) ≥ min_D`` for neighbouring
         components (D > 2 means the two Gaussians form a bimodal mixture);
       * *dip*: the **data** histogram between neighbouring means must drop to ≤ ``max_dip`` × the
         lower of the two peaks. Without this a smooth brightness drift (a broad, flat histogram)
         is split into "phases" with D ≈ 3.5;
       * *area*: each phase's coherent area ≥ ``min_area_um2`` and ≥ ``min_area_frac`` of the field;
       * *coherence*: ≥ ``min_coherence`` of each phase's pixels lie in regions that survive an
         opening with a disk of radius ``smooth_um``, i.e. real domains, not speckle or the thin
         intermediate band along every boundary.

    k = 1 always passes. The thresholds are choices; ``table`` reports every test value per k so
    the decision can be checked and its sensitivity judged.

    Known limits (synthetic tests and brass/polymer):

    * a large, flat, unmasked relief feature (an inclusion) is a real domain to this method and
      can become "the" second phase; mask relief first;
    * a phase with strong internal brightness variation fails the separation test even when the
      histogram shows a clear gap (polymer broad field, unmasked dark region: D ≈ 0.9, dip 0.00);
    * a brightness drift comparable to the phase step, together with a small phase (a few % of
      the field, i.e. a few effective samples), loses the small phase;
    * phases must be larger than the smoothing: sub-µm particles are objects, not phases.
    """
    relief = np.zeros(S.shape, bool) if relief is None else relief
    keep = valid & ~relief & np.isfinite(S)
    sigma_px = smooth_um / pitch_um
    Ss, _ = masked_smooth(np.nan_to_num(S), keep, sigma_px, min_weight)
    fm = fit_mask if fit_mask is not None else np.ones(S.shape, bool)
    sel = keep & np.isfinite(Ss) & fm
    gy, gx = np.gradient(np.where(np.isfinite(Ss), Ss, np.nanmedian(Ss[sel])))
    grad = np.hypot(gx, gy)
    if interior_q < 1:
        sel &= grad <= np.quantile(grad[sel], interior_q)
    vals = Ss[sel]
    region = valid & np.isfinite(Ss) & fm                 # pixels that get a phase (masked ones interpolated)
    n_region = int(region.sum())
    n_eff = max(sel.sum() / (4 * np.pi * sigma_px ** 2), 2.0)

    # data histogram for the dip test (robust range, lightly smoothed)
    lo, hi = np.percentile(vals, [0.1, 99.9])
    hist, edges = np.histogram(vals, bins=256, range=(lo, hi))
    hist = ndi.gaussian_filter1d(hist.astype(float), 1.5)
    centres = 0.5 * (edges[1:] + edges[:-1])

    table = []
    for k in range(1, k_max + 1):
        gm = _fit_gmm(vals, k, seed)
        x = vals[::max(vals.size // 200000, 1), None]
        loglik = gm.score(x)                              # mean log-likelihood per sample
        n_par = 3 * k - 1
        bic = -2 * n_eff * loglik + n_par * np.log(n_eff)
        order = np.argsort(gm.means_.ravel())
        mu = gm.means_.ravel()[order]
        sd = np.sqrt(gm.covariances_.ravel()[order])
        wt = gm.weights_[order]
        thr = _gmm_thresholds(gm, vals)
        lab = np.searchsorted(np.asarray(thr), Ss[region])
        D, dips, areas, coher = [], [], [], []
        for j in range(k - 1):
            D.append(float(np.sqrt(2) * (mu[j + 1] - mu[j]) / np.hypot(sd[j], sd[j + 1])))
            between = (centres >= mu[j]) & (centres <= mu[j + 1])
            pk = [hist[(centres >= m - s) & (centres <= m + s)].max(initial=0.0) for m, s in
                  ((mu[j], sd[j]), (mu[j + 1], sd[j + 1]))]
            valley = hist[between].min() if between.any() else min(pk)
            dips.append(float(min(valley / min(pk), 1.0)) if min(pk) > 0 else 1.0)   # empty peak counts as no dip
        for j in range(k):
            m = np.zeros(S.shape, bool)
            m[region] = lab == j
            core = _open_fraction(m, smooth_um / pitch_um)
            n_j = int(m.sum())
            areas.append(float(core.sum() * pitch_um ** 2))
            coher.append(float(core.sum() / n_j) if n_j else 0.0)
        min_area = max(min_area_um2, min_area_frac * n_region * pitch_um ** 2)
        failing = []
        if k > 1:
            if min(D) < min_D:
                failing.append("separation")
            if max(dips) > max_dip:
                failing.append("dip")
            if min(areas) < min_area:
                failing.append("area")
            if min(coher) < min_coherence:
                failing.append("coherence")
        table.append(dict(k=k, bic=float(bic), loglik=float(loglik), means=mu.tolist(), sigmas=sd.tolist(),
                          weights=wt.tolist(), thresholds=thr, D=D, dips=dips, areas_um2=areas, coherence=coher,
                          min_D=min(D, default=np.inf), max_dip=max(dips, default=0.0),
                          min_area_um2=min(areas), min_coherence=min(coher), failing=failing,
                          passes=not failing))
    n_bic = int(min(table, key=lambda r: r["bic"])["k"])
    n_ok = next(r["k"] for r in reversed(table[:n_bic]) if r["passes"])
    params = dict(smooth_um=smooth_um, k_max=k_max, interior_q=interior_q, min_D=min_D, max_dip=max_dip, min_area_um2=min_area_um2,
                  min_area_frac=min_area_frac, min_coherence=min_coherence)
    return PhaseCountResult(int(n_ok), n_bic, table, float(n_eff), params)
