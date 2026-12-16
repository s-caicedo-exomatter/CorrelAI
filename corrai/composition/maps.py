"""Element maps from the EDS spectral cube, sum spectra and peak identification.

The exported element maps are instrument values of unknown processing (brass ~1e-5 "%",
polymer mostly noise). Recomputing them from the cube makes the processing explicit:

    counts in [E − w/2, E + w/2]  −  linear background from two side windows

with the window width ``w`` tied to the detector resolution at that energy, side windows that
skip other lines of the requested elements, and optional normalisation by per-pixel live time
(counts per second, comparable between pixels with different dead time).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks as _find_peaks

from ..loaders.channel import SpectralCube
from .data import Spectrum
from .lines import LINES, fwhm_eV, identify, line_energy


@dataclass
class ElementMap:
    """A map recomputed from the cube (same grid and extent as the cube)."""

    element: str
    line: str
    energy_eV: float
    window_eV: tuple[float, float]
    background_windows_eV: list[tuple[float, float]]
    net_counts: np.ndarray            # background-subtracted counts per pixel
    background: np.ndarray            # estimated background under the peak, counts per pixel
    sigma: np.ndarray                 # Poisson σ of net_counts: sqrt(peak + background_var)
    per_second: np.ndarray | None     # net_counts / live time (None without live time)
    extent_um: tuple[float, float, float, float]

    @property
    def snr(self) -> np.ndarray:
        return self.net_counts / np.maximum(self.sigma, 1e-9)


def _window_sum(cube: SpectralCube, lo: float, hi: float) -> tuple[np.ndarray, int]:
    sel = (cube.energy_eV >= lo) & (cube.energy_eV <= hi)
    if not sel.any():
        return np.zeros(cube.shape), 0
    idx = np.flatnonzero(sel)
    a = np.asarray(cube.counts[:, :, idx[0]:idx[-1] + 1], dtype=np.float64).sum(-1)
    return a, int(sel.sum())


def element_map(cube: SpectralCube, element: str, line: str = "auto", width_fwhm: float = 1.2,
                beam_kV: float = 15.0, avoid_elements: tuple[str, ...] = (),
                live_time_s: np.ndarray | None = None) -> ElementMap:
    """Background-subtracted map of one element line from the cube.

    ``width_fwhm`` sets the integration window in units of the detector FWHM at that energy
    (1.2 FWHM captures ≈ 0.84 of a Gaussian peak at good signal-to-noise). Background side
    windows have the same width, start 0.75 FWHM beyond the peak window, and are dropped if
    they contain a line of ``avoid_elements`` (or of the element itself); with one side left
    the background is flat, with none it is zero (reported in ``background_windows_eV``).
    """
    name, E = line_energy(element, line, beam_kV)
    fw = fwhm_eV(E)
    w = width_fwhm * fw
    lo, hi = E - w / 2, E + w / 2
    peak, n_peak = _window_sum(cube, lo, hi)
    gap = 0.75 * fw
    others = [e for el in set(avoid_elements) | {element} for ln, e in LINES[el].items()
              if not (el == element and ln == name)]
    sides = []
    for a, b in ((lo - gap - w, lo - gap), (hi + gap, hi + gap + w)):
        clash = any(a - fwhm_eV(e) / 2 <= e <= b + fwhm_eV(e) / 2 for e in others)
        if a > 100 and b < cube.energy_eV[-1] and not clash:
            sides.append((a, b))
    bgs = []
    for a, b in sides:
        s, n = _window_sum(cube, a, b)
        if n:
            bgs.append((s / n, n))
    if bgs:
        per_bin = np.mean([b for b, _ in bgs], axis=0)
        n_bg = sum(n for _, n in bgs)
        background = per_bin * n_peak
        bg_var = per_bin * n_peak ** 2 / n_bg   # variance of the scaled background estimate
    else:
        background = np.zeros(cube.shape)
        bg_var = np.zeros(cube.shape)
    net = peak - background
    sigma = np.sqrt(np.maximum(peak, 0) + bg_var)
    lt = live_time_s if live_time_s is not None else cube.live_time_s
    per_s = net / np.asarray(lt, np.float64) if lt is not None else None
    return ElementMap(element, name, E, (lo, hi), sides, net, background, sigma, per_s, cube.extent_um)


def element_maps_from_cube(cube: SpectralCube, elements: list[str] | tuple[str, ...], **kw) -> dict[str, ElementMap]:
    """:func:`element_map` for several elements; each avoids the others' lines in its background."""
    return {el: element_map(cube, el, avoid_elements=tuple(e for e in elements if e != el), **kw)
            for el in elements}


def sum_spectrum(cube: SpectralCube, mask: np.ndarray | None = None, key: str = "cube_sum",
                 live_time_s: np.ndarray | None = None) -> Spectrum:
    """Sum of the cube's spectra over all pixels (or over ``mask``), as a :class:`Spectrum`."""
    m = np.ones(cube.shape, bool) if mask is None else np.asarray(mask, bool)
    counts = np.zeros(cube.counts.shape[-1])
    for r in np.flatnonzero(m.any(1)):           # row by row: keeps memory low on the memmap
        counts += np.asarray(cube.counts[r][m[r]], dtype=np.float64).sum(0)
    lt = live_time_s if live_time_s is not None else cube.live_time_s
    live = float(np.asarray(lt)[m].sum()) if lt is not None else None
    return Spectrum(key, counts, np.asarray(cube.energy_eV, np.float64), live, extent_um=cube.extent_um,
                    notes=[f"sum over {int(m.sum())} pixels"])


def find_peaks(spec: Spectrum, min_energy_eV: float = 200.0, min_significance: float = 5.0,
               elements=None) -> list[dict]:
    """Peaks in a spectrum, with significance and candidate X-ray lines.

    The background is a wide running minimum (≈ 4 FWHM) of the smoothed spectrum, smoothed
    again; a peak's significance is (net counts in ±0.6 FWHM) / sqrt(background in that window).
    Peaks below ``min_energy_eV`` (detector noise / zero peak) are ignored. ``candidates``
    lists lines within one FWHM, nearest first: overlaps (e.g. Ta Mα / Si Kα) show up as
    several candidates and need judgement.
    """
    e, c = spec.energy_eV, np.asarray(spec.counts, np.float64)
    de = spec.ev_per_bin
    sm = ndi.gaussian_filter1d(c, max(fwhm_eV(5000) / 2.355 / de, 1.0))
    bg = ndi.gaussian_filter1d(ndi.minimum_filter1d(sm, int(4 * fwhm_eV(5000) / de) | 1), 2 * fwhm_eV(5000) / de)
    idx, _ = _find_peaks(sm - bg, prominence=np.sqrt(np.maximum(bg, 1.0)))
    out = []
    for i in idx:
        if e[i] < min_energy_eV:
            continue
        fw = fwhm_eV(e[i])
        sel = np.abs(e - e[i]) <= 0.6 * fw
        net, b = float((c[sel] - bg[sel]).sum()), float(bg[sel].sum())
        sig = net / np.sqrt(max(b, 1.0))
        if sig < min_significance:
            continue
        out.append({"energy_eV": float(e[i]), "net_counts": net, "background_counts": b,
                    "significance": sig, "candidates": identify(float(e[i]), elements=elements)})
    return sorted(out, key=lambda d: -d["significance"])
