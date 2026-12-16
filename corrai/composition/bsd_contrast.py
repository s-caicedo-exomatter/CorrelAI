"""Separate compositional from topographic BSD contrast using the four quadrants.

Physics (first order):

* **Sum** ``S = (NE + NW + SE + SW) / 4``: the backscatter yield. Mostly composition (mean Z, density),
  but tilted and edge pixels also change it, so topography leaks in.
* **Opposite-detector differences**, normalised by the pair sum:

      d_NE−SW = (NE − SW) / (NE + SW),     d_NW−SE = (NW − SE) / (NW + SE)

  A tilted facet sends more electrons toward the detector it faces. Composition changes the yield
  of both detectors of a pair equally, so it cancels in the normalised difference. A raised
  particle therefore shows a **dipole** (one side bright, the opposite side dark), while a pure
  composition change shows **no dipole**.

Note: steep relief also changes the *sum* (a side facing away from all detectors is shadowed for
every one of them), and this is not a local function of d. That is why a pixel-wise regression
S ~ f(d) removes only a small part of the topographic contrast (polymer: R² ≈ 0.2), and why the
separation is done per object here.

Each quadrant is first divided by its median (detector gain flat-field), so equal-yield pixels give
d = 0. The differences are smoothed (``smooth_px``), because a single pixel is shot-noise limited.

:func:`classify_objects` finds objects in S or d and gives each a compositional contrast (ΔS in
units of the S noise), a local directional strength (``d_peak``, |d| in units of its noise) and
a dipole-moment significance (``dipole``, a sensitive test for any relief):

* strong directional signal → ``topographic`` (its S contrast is at least partly shading);
* weak or no directional signal, clear S contrast → ``compositional``; if ``relief_detected``
  is also set, the object has shallow relief as well, but its S contrast is not explained by it;
* neither → ``weak``.

``composition_only`` masks the ``topographic`` objects instead of trying to correct them.

**Gradient crosstalk.** On the polymer, weak dipoles follow the brightness gradient
(d ≈ a·∂x ln S + b·∂y ln S, R² ≈ 0.8 inside low-relief objects), mainly north–south, with a sign
that flips with the S contrast. The AFM overlap shows this term is a *mixture*: AFM-flat dark spots
get bump-like dipoles (artefact), but the bright particles really are shallow pits (≈ 20 nm mean depth), and their
pit-like dipole is real. Removing the term makes the relief sign more reliable (polymer: 11/14 agree
with AFM, against 12/19 without) but hides shallow pits, and lowers the pixel-level agreement of d
with AFM slopes. The quadrant images are aligned to ≤ 0.12 px globally, so the artefact part is
not simple misregistration; its cause is open. :func:`remove_gradient_crosstalk`
fits a and b away from the strongly topographic objects and subtracts the term, and
:func:`analyse_bsd_contrast` runs classify → remove crosstalk → classify again. Check the result
against AFM where possible: on the polymer the fit also absorbs genuine relief that correlates with
∇S (the bright shallow pits), so a missing corrected dipole does not prove an object is flat.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage as ndi

from ..height_from_bsd.quadrants import QUADS, quadrant_signals
from ..loaders.channel import Field


@dataclass
class BSDContrast:
    """Quadrant sum and opposite-detector differences on the BSD (reference) grid."""

    quads: dict[str, np.ndarray]          # gain-normalised quadrants
    gains: dict[str, float]               # medians divided out
    total: np.ndarray                     # (NE+NW+SE+SW)/4, gain-normalised (≈1 for matrix)
    total_raw: np.ndarray                 # (NE+NW+SE+SW)/4 of the stored quadrants (comparable to bsd_composition)
    d_ne_sw: np.ndarray                   # (NE−SW)/(NE+SW), unsmoothed
    d_nw_se: np.ndarray                   # (NW−SE)/(NW+SE), unsmoothed
    smooth_px: float
    valid: np.ndarray
    d1: np.ndarray                        # smoothed NE−SW difference (crosstalk-corrected if `crosstalk`)
    d2: np.ndarray                        # smoothed NW−SE difference
    composition: np.ndarray | None = None  # instrument BSD composition, if present
    crosstalk: dict | None = None         # coefficients removed by remove_gradient_crosstalk
    notes: list[str] = field(default_factory=list)

    def smoothed(self, a: np.ndarray) -> np.ndarray:
        return ndi.gaussian_filter(a, self.smooth_px) if self.smooth_px > 0 else a

    @property
    def magnitude(self) -> np.ndarray:
        """Directional (shading) strength |d| from both smoothed differences."""
        return np.hypot(self.d1, self.d2)

    @property
    def direction_deg(self) -> np.ndarray:
        """Direction of the shading vector in detector-diagonal coordinates (0° = toward NE)."""
        return np.degrees(np.arctan2(self.d2, self.d1))


def _robust_sigma(a: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def bsd_contrast(fld: Field, smooth_px: float = 3.0) -> BSDContrast:
    """Compute the quadrant sum and opposite-detector difference maps of a field."""
    qs = quadrant_signals(fld)
    v = qs.valid
    gains = {q: float(np.median(qs.quads[q][v])) for q in QUADS}
    Q = {q: qs.quads[q] / gains[q] for q in QUADS}
    total = sum(Q.values()) / 4
    total_raw = sum(qs.quads.values()) / 4
    d1 = (Q["NE"] - Q["SW"]) / (Q["NE"] + Q["SW"])
    d2 = (Q["NW"] - Q["SE"]) / (Q["NW"] + Q["SE"])
    comp = fld.by_modality("BSD_COMP")
    comp_data = np.asarray(comp[0].data, np.float64) if comp else None
    notes = [f"quadrant gains (medians) {', '.join(f'{q} {g:.4f}' for q, g in gains.items())}"]
    if comp_data is not None:
        m = v & np.isfinite(comp_data)
        X = np.stack([qs.quads[q][m] for q in QUADS] + [np.ones(m.sum())], 1)
        w, *_ = np.linalg.lstsq(X, comp_data[m], rcond=None)
        notes.append("instrument composition = " + " + ".join(f"{wi:.3f}·{q}" for wi, q in zip(w, QUADS))
                     + f" + {w[-1]:.2g} (rms residual {np.std(comp_data[m] - X @ w):.1e})")
    d1, d2 = d1.astype(np.float32), d2.astype(np.float32)
    sm = (lambda a: ndi.gaussian_filter(a, smooth_px)) if smooth_px > 0 else (lambda a: a)
    return BSDContrast(Q, gains, total, total_raw, d1, d2, smooth_px, v, sm(d1), sm(d2), comp_data, None, notes)


def remove_gradient_crosstalk(bc: BSDContrast, exclude: np.ndarray | None = None,
                              clip: float | None = None, iterations: int = 5) -> BSDContrast:
    """Subtract the part of d1, d2 that is linear in ∇ ln S.

    Fitted by least squares on the valid pixels outside ``exclude`` (pass the strongly topographic
    objects, whose shading would otherwise bias the fit). Optional ``clip``: iterative sigma
    clipping of the residual. On the polymer it over-corrects (bright particles then show relief
    of the opposite sign), so it is off by default.

    Noise in the measured gradient dilutes the fitted slope (synthetic test: ≈ 0.6 of the true
    coefficient), so the correction is conservative: it removes most, not all, of the crosstalk. Returns a new :class:`BSDContrast` with corrected ``d1``/``d2`` and the
    coefficients in ``crosstalk`` (``{"d1": (a_x, a_y, offset, R² on the kept pixels), ...}``);
    the unsmoothed differences are kept.
    """
    v = bc.valid
    gy, gx = np.gradient(np.log(np.clip(bc.smoothed(bc.total), 1e-9, None)))
    base = v if exclude is None else v & ~exclude
    out, coefs = {}, {}
    for name, d in (("d1", bc.d1), ("d2", bc.d2)):
        fit = base.copy()
        for _ in range(iterations if clip else 1):
            X = np.stack([gx[fit], gy[fit], np.ones(fit.sum())], 1)
            c, *_ = np.linalg.lstsq(X, d[fit], rcond=None)
            res = d - (c[0] * gx + c[1] * gy + c[2])
            if not clip:
                break
            new = base & (np.abs(res) < clip * _robust_sigma(res[fit]))
            if np.array_equal(new, fit):
                break
            fit = new
        X = np.stack([gx[fit], gy[fit], np.ones(fit.sum())], 1)
        r2 = 1 - np.var(d[fit] - X @ c) / np.var(d[fit])
        out[name] = (d - (c[0] * gx + c[1] * gy)).astype(np.float32)
        coefs[name] = (float(c[0]), float(c[1]), float(c[2]), float(r2))
    note = "gradient crosstalk removed: " + "; ".join(
        f"{k} −= {a:.3f}·∂x lnS + {b:.3f}·∂y lnS (R² {r:.2f})" for k, (a, b, _, r) in coefs.items())
    return replace(bc, d1=out["d1"], d2=out["d2"], crosstalk=coefs, notes=bc.notes + [note])


@dataclass
class BSDObjects:
    labels: np.ndarray                    # object label image (0 = matrix)
    table: list[dict]                     # one row per object
    sigma_S: float                        # noise of the smoothed sum (matrix)
    sigma_d: float                        # noise of the smoothed |d| components (matrix)
    composition_only: np.ndarray          # total with topographic objects set to NaN
    class_map: np.ndarray                 # 0 matrix, 1 compositional, 2 topographic, 3 weak

    CLASSES = {0: "matrix", 1: "compositional", 2: "topographic", 3: "weak"}

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in ("compositional", "topographic", "weak")}
        for r in self.table:
            out[r["class"]] += 1
        return out


def classify_objects(bc: BSDContrast, s_thresh: float = 4.0, d_thresh: float = 5.0,
                     topo_peak: float = 5.0, relief_z: float = 5.0, min_area_px: int = 20,
                     ring_px: int = 6, n_null: int = 40, seed: int = 0) -> BSDObjects:
    """Find objects in the sum or the differences and classify each one.

    Detection: |ΔS| > ``s_thresh``·σ_S or |d| > ``d_thresh``·σ_d (smoothed maps, robust σ from the
    whole field). Pixels are merged with a 2-px closing so the bright and dark halves of one
    particle form one object.

    Per object:

    * ``S_contrast``: (mean S inside − median S in a ring of ``ring_px`` around it) / σ_S (signed);
      ``S_rel`` is the same as a relative change;
    * ``d_peak``: 95th percentile of |d| within 2 px of the object / σ_d: how strong the directional
      (shading) signal is locally. This separates the populations best;
    * ``dipole``: significance (z-score) of the first moment of the difference field,
      M_ij = mean(d_i · r_j) over the object dilated by 2 px (r = position from the centroid).
      For a bump h, ∫ ∇h · r dA = −2 ∫ h dA ≠ 0, so relief gives a moment; noise and *symmetric*
      effects (edge brightening, a uniform composition change) do not. The null distribution comes
      from the same mask placed at ``n_null`` random matrix positions. ``relief_detected`` =
      dipole ≥ ``relief_z``. Much more sensitive than ``d_peak``: shallow features pass it too;
    * ``relief``: sign of M projected on the median moment of the topographic objects
      (+1 = same relief as most particles, −1 = opposite, e.g. pit instead of bump);
    * ``class``: ``topographic`` if d_peak ≥ ``topo_peak``; otherwise ``compositional`` if
      |S_contrast| ≥ ``s_thresh``; otherwise ``weak``.

    ``topo_peak`` = 5 is calibrated against AFM on polymer fine: 12 of 13 objects above it are
    raised (peak > +15 nm), while a cut at 8 left 9 raised objects among the "compositional" ones.
    Lower cuts start to absorb the bright (shallow-pit) particles. Re-check on other samples.
    """
    v = bc.valid
    S = bc.smoothed(bc.total)
    d1, d2 = bc.d1, bc.d2
    s_med = float(np.median(S[v]))
    sigma_S = _robust_sigma(S[v])
    sigma_d = float(np.hypot(_robust_sigma(d1[v]), _robust_sigma(d2[v])) / np.sqrt(2))
    mag = np.hypot(d1 - np.median(d1[v]), d2 - np.median(d2[v]))
    det = v & ((np.abs(S - s_med) > s_thresh * sigma_S) | (mag > d_thresh * sigma_d))
    det = ndi.binary_closing(det, iterations=2) & v
    labels, n = ndi.label(det)
    sizes = ndi.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_area_px
    labels = np.where(keep[labels], labels, 0)
    labels, n = ndi.label(labels > 0)

    d1c, d2c = d1 - np.median(d1[v]), d2 - np.median(d2[v])
    free = v & ~ndi.binary_dilation(labels > 0, iterations=ring_px)
    rng = np.random.default_rng(seed)

    def moment(rows, cols, r0, c0):
        dy, dx = rows - rows.mean(), cols - cols.mean()
        a, b = d1c[rows + r0, cols + c0], d2c[rows + r0, cols + c0]
        return np.array([[np.mean(a * dx), np.mean(a * dy)], [np.mean(b * dx), np.mean(b * dy)]])

    rows_out = []
    H, W = labels.shape
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        pad = ring_px + 3
        sl2 = tuple(slice(max(s_.start - pad, 0), s_.stop + pad) for s_ in sl)
        lab = labels[sl2] == i
        ring = ndi.binary_dilation(lab, iterations=ring_px) & ~ndi.binary_dilation(lab, iterations=2) \
            & (labels[sl2] == 0) & v[sl2]
        near = ndi.binary_dilation(lab, iterations=2)
        S_in = float(S[sl2][lab].mean())
        S_ring = float(np.median(S[sl2][ring])) if ring.any() else s_med
        rr, cc = np.nonzero(near)
        M = moment(rr, cc, sl2[0].start, sl2[1].start)
        # null: the same footprint at random places in the matrix
        h, w = near.shape
        null = []
        for _ in range(20 * n_null):
            r0, c0 = rng.integers(0, H - h), rng.integers(0, W - w)
            if free[r0:r0 + h, c0:c0 + w][near].all():
                null.append(np.linalg.norm(moment(rr, cc, r0, c0)))
                if len(null) == n_null:
                    break
        dip = (np.linalg.norm(M) - np.mean(null)) / max(np.std(null), 1e-12) if len(null) >= 5 else float("nan")
        cy, cx = ndi.center_of_mass(lab)
        rows_out.append(dict(label=i, area_px=int(lab.sum()), row=float(cy + sl2[0].start), col=float(cx + sl2[1].start),
                             S_contrast=(S_in - S_ring) / sigma_S, S_rel=S_in / S_ring - 1, dipole=float(dip),
                             d_peak=float(np.percentile(mag[sl2][near], 95)) / sigma_d, M=M, n_null=len(null)))

    topo = [r["M"] for r in rows_out if r["d_peak"] >= topo_peak]
    M_ref = np.median(np.stack(topo), axis=0) if topo else None
    table, class_map = [], np.zeros(labels.shape, np.uint8)
    for r in rows_out:
        if r["d_peak"] >= topo_peak:
            cls = "topographic"
        elif abs(r["S_contrast"]) >= s_thresh:
            cls = "compositional"
        else:
            cls = "weak"
        M = r.pop("M")
        r["relief_detected"] = bool(r["dipole"] >= relief_z)
        r["relief"] = int(np.sign(np.sum(M * M_ref))) if (M_ref is not None and r["relief_detected"]) else 0
        r["class"] = cls
        table.append(r)
        class_map[labels == r["label"]] = {"compositional": 1, "topographic": 2, "weak": 3}[cls]

    comp_only = np.where(v & (class_map != 2), bc.total, np.nan)
    return BSDObjects(labels, table, sigma_S, sigma_d, comp_only, class_map)


def analyse_bsd_contrast(fld: Field, smooth_px: float = 3.0, crosstalk: bool = True,
                         **classify_kw) -> tuple[BSDContrast, BSDObjects]:
    """Sum/difference maps, optional crosstalk removal, and object classification for a field.

    Pass 1 classifies with the raw differences to find the strongly topographic objects; their
    surroundings are excluded from the crosstalk fit; pass 2 classifies with corrected differences.
    This assumes the coupled dipoles are weaker than strong relief. The AFM check on the polymer
    shows the removed term is partly real relief (shallow pits), see the module docstring.
    """
    bc = bsd_contrast(fld, smooth_px)
    ob = classify_objects(bc, **classify_kw)
    if not crosstalk:
        return bc, ob
    bc2 = remove_gradient_crosstalk(bc, exclude=ndi.binary_dilation(ob.class_map == 2, iterations=4))
    return bc2, classify_objects(bc2, **classify_kw)


def object_heights(ob: BSDObjects, height: np.ndarray, valid: np.ndarray, ring_px: int = 8,
                   gap_px: int = 3) -> list[dict]:
    """Height of each object relative to a ring around it, from a height map on the same grid
    (e.g. AFM warped onto the BSD grid). Only objects fully inside ``valid`` are returned.

    Each row extends the classification row with ``h_mean`` (mean height − ring median),
    ``h_extreme`` (95th or 5th percentile, whichever matches the sign of h_mean) and
    ``h_sigma`` (ring scatter / sqrt(effective independent samples), a rough σ of h_mean).
    """
    out = []
    for t in ob.table:
        lab = ob.labels == t["label"]
        if not valid[lab].all():
            continue
        ring = ndi.binary_dilation(lab, iterations=ring_px) & ~ndi.binary_dilation(lab, iterations=gap_px) \
            & (ob.labels == 0) & valid
        if ring.sum() < 20:
            continue
        base = float(np.median(height[ring]))
        h = float(height[lab].mean() - base)
        ext = float(np.percentile(height[lab], 95 if h >= 0 else 5) - base)
        sig = float(np.std(height[ring]) / np.sqrt(max(lab.sum() / 50, 1)))
        out.append({**t, "h_mean": h, "h_extreme": ext, "h_sigma": sig})
    return out
