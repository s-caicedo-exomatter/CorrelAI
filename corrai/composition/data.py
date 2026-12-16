"""Load everything composition-related for one sample, on top of :func:`corrai.loaders.load_sample`.

``load_sample`` already provides BSD composition channels, exported EDS element maps and the
EDS spectral cube (with live time). This module adds what it leaves out, **without changing
it**: it calls ``load_sample`` and reads the remaining files directly.

Added here:

* **spectra**: the brass point spectrum (25 s, 4096 channels at 5 eV, with its 0.39 µm spot
  position) and the instrument's cumulative (sum) spectra of the brass and polymer maps;
* **per-pixel acquisition maps** of the cube: live time, real time, input and output count
  rate, and the derived dead-time fraction (brass: from the cube metadata; polymer: from the
  ``eds_*Rate``/``eds_*Time`` files);
* **provider-resampled maps**: brass ``eds_Cu/Zn_map_on_sem_grid`` (bilinear resampling of the
  90×90 maps onto the 1000×1000 SE grid by saved stage coordinates, no fitted shift).

Not loaded on purpose: brass ``composition_raw.tif`` (all NaN in the export; the processed BSD
composition is used instead).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from ..loaders import load_sample
from ..loaders.channel import Channel, Field, Sample, SpectralCube


@dataclass
class Spectrum:
    """One EDS spectrum (counts per energy bin) with its acquisition times."""

    key: str
    counts: np.ndarray
    energy_eV: np.ndarray
    live_time_s: float | None = None
    real_time_s: float | None = None
    input_rate_cps: float | None = None
    output_rate_cps: float | None = None
    extent_um: tuple[float, float, float, float] | None = None  # (x0, x1, y0, y1) of the spot/area
    meta: dict[str, Any] = field(default_factory=dict, repr=False)
    notes: list[str] = field(default_factory=list)

    @property
    def ev_per_bin(self) -> float:
        return float(np.median(np.diff(self.energy_eV)))

    @property
    def dead_time_fraction(self) -> float | None:
        if self.live_time_s and self.real_time_s:
            return 1.0 - self.live_time_s / self.real_time_s
        return None

    def counts_per_s_per_eV(self) -> np.ndarray:
        """Counts normalised by live time and bin width (comparable across spectra)."""
        lt = self.live_time_s or 1.0
        return self.counts / lt / self.ev_per_bin


@dataclass
class CompositionField:
    """Composition data of one field, plus the field itself for geometry and other channels."""

    sample: str
    name: str
    field: Field
    bsd_composition: list[Channel]
    eds_maps: dict[str, Channel]          # element -> exported (stored, uncalibrated) map
    cube: SpectralCube | None
    pixel_stats: dict[str, np.ndarray]    # live_time_s, real_time_s, input_rate_cps, output_rate_cps, dead_time
    spectra: dict[str, Spectrum]
    resampled: dict[str, np.ndarray]      # provider-resampled maps on the reference grid
    notes: list[str] = field(default_factory=list)

    @property
    def reference(self) -> Channel:
        return self.field[self.field.reference]

    def summary(self) -> dict[str, Any]:
        return {
            "sample": self.sample, "field": self.name, "reference": self.field.reference,
            "bsd_composition": [c.key for c in self.bsd_composition],
            "eds_maps": {el: f"{c.key} {c.shape}" for el, c in self.eds_maps.items()},
            "cube": None if self.cube is None else f"{self.cube.counts.shape} ({self.cube.energy_eV[0]:.0f}–"
                                                  f"{self.cube.energy_eV[-1]:.0f} eV)",
            "pixel_stats": sorted(self.pixel_stats),
            "spectra": {k: f"{len(s.counts)} ch, live {s.live_time_s} s" for k, s in self.spectra.items()},
            "resampled": sorted(self.resampled),
            "notes": self.notes,
        }


# ------------------------------------------------------------------ helpers
def _first(x):
    """Unwrap ``[[v]]`` / ``[v]`` metadata values."""
    while isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    return x


def _energy_axis(st: dict, n: int) -> np.ndarray:
    return float(st.get("offset", 0.0)) + np.arange(n) * float(st["eVperBin"])


def _pixel_stats_from(per_pixel: dict, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    names = {"liveTime": "live_time_s", "realTime": "real_time_s", "inputRate": "input_rate_cps",
             "outputRate": "output_rate_cps"}
    out = {}
    for src, dst in names.items():
        if src in per_pixel:
            a = np.asarray(per_pixel[src], dtype=np.float64)
            if a.size == np.prod(shape):
                out[dst] = a.reshape(shape)
    return out


def _add_dead_time(stats: dict[str, np.ndarray]) -> None:
    if "live_time_s" in stats and "real_time_s" in stats:
        with np.errstate(divide="ignore", invalid="ignore"):
            stats["dead_time"] = 1.0 - stats["live_time_s"] / stats["real_time_s"]


# --------------------------------------------------------------- per sample
def _brass_extras(sdir: Path, cf: CompositionField) -> None:
    d = sdir / "EDS"
    # per-pixel acquisition maps (stored in the cube metadata JSON)
    cm = json.loads((d / "eds_spectral_cube_metadata.json").read_text())
    if cf.cube is not None:
        cf.pixel_stats.update(_pixel_stats_from(cm.get("per_pixel_metadata", {}), cf.cube.shape))
        _add_dead_time(cf.pixel_stats)
    # instrument cumulative spectrum of the map
    if (d / "eds_cumulative_spectrum_counts.npy").exists() and cf.cube is not None:
        cs = cm.get("cumulative_spectrum_metadata", {})
        cf.spectra["cumulative"] = Spectrum(
            "cumulative", np.load(d / "eds_cumulative_spectrum_counts.npy").astype(np.float64),
            cf.cube.energy_eV.astype(np.float64), _first(cs.get("liveTime")), _first(cs.get("realTime")),
            _first(cs.get("inputRate")), _first(cs.get("outputRate")), cf.cube.extent_um, cs,
            notes=["instrument sum spectrum of the 40 µm EDS map"])
    # long point spectrum
    if (d / "eds_point_spectrum_counts.npy").exists():
        pm = json.loads((d / "eds_point_spectrum_counts.json").read_text())
        st, ps = pm["static_metadata"], pm.get("per_spectrum_metadata", {})
        counts = np.load(d / "eds_point_spectrum_counts.npy").astype(np.float64).ravel()
        e_file = d / "eds_point_spectrum_energy_eV.npy"
        energy = np.load(e_file).astype(np.float64) if e_file.exists() else _energy_axis(st, counts.size)
        x0, y0 = float(st["scanXstart"]), float(st["scanYstart"])
        ext = (x0, x0 + float(st["scanW"]), y0, y0 + float(st["scanH"]))
        sp = Spectrum("point", counts, energy, _first(ps.get("liveTime")), _first(ps.get("realTime")),
                      _first(ps.get("inputRate")), _first(ps.get("outputRate")), ext, pm,
                      notes=[f"{st['eVperBin']:.2f} eV/bin, offset {st.get('offset', 0):.2f} eV "
                             "(finer than the cube's 10 eV/bin)"])
        ref = cf.reference
        rx0, rx1, ry0, ry1 = ref.extent_um
        cx, cy = (ext[0] + ext[1]) / 2, (ext[2] + ext[3]) / 2
        if not (min(rx0, rx1) <= cx <= max(rx0, rx1) and min(ry0, ry1) <= cy <= max(ry0, ry1)):
            sp.notes.append(f"spot centre ({cx:.2f}, {cy:.2f}) µm lies outside the SE field "
                            f"x {rx0:.1f}..{rx1:.1f}, y {ry0:.1f}..{ry1:.1f} (stage coordinates)")
        cf.spectra["point"] = sp
    # provider-resampled Cu/Zn maps on the SE grid
    for stem, path in cf.field.derived.items():
        if stem.endswith("_map_on_sem_grid"):
            el = stem.split("_")[1]
            npy = path.with_suffix(".npy")
            cf.resampled[f"{el}_on_se_grid"] = np.load(npy) if npy.exists() else np.asarray(tifffile.imread(path), np.float32)
    if cf.resampled:
        cf.notes.append("resampled maps: provider's bilinear resampling by stage coordinates (no fitted shift); "
                        "the corrai EDS registration corrects ≈(4.4, 2.4) µm on top of that")
    cf.notes.append("composition_raw.tif not loaded (all NaN); composition_processed is the BSD composition")


def _polymer_extras(sdir: Path, cf: CompositionField) -> None:
    d = sdir / "fine_area" / "EDS"
    if cf.cube is None:
        return
    for src, dst in (("liveTime", "live_time_s"), ("realTime", "real_time_s"), ("inputRate", "input_rate_cps"),
                     ("outputRate", "output_rate_cps")):
        p = d / f"eds_{src}.npy"
        if p.exists():
            a = np.load(p).astype(np.float64)
            if a.size == np.prod(cf.cube.shape):
                cf.pixel_stats[dst] = a.reshape(cf.cube.shape)
    _add_dead_time(cf.pixel_stats)
    p = d / "eds_cumulative_spectrum_counts.npy"
    if p.exists():
        m = json.loads((d / "eds_cumulative_spectrum_counts.json").read_text())
        st = m.get("energy_calibration", {})
        counts = np.load(p).astype(np.float64)
        lt = float(np.nansum(cf.pixel_stats["live_time_s"])) if "live_time_s" in cf.pixel_stats else None
        rt = float(np.nansum(cf.pixel_stats["real_time_s"])) if "real_time_s" in cf.pixel_stats else None
        cf.spectra["cumulative"] = Spectrum("cumulative", counts, _energy_axis(st, counts.size) if st else
                                            cf.cube.energy_eV.astype(np.float64), lt, rt,
                                            extent_um=cf.cube.extent_um, meta=m,
                                            notes=["instrument sum spectrum; live/real time = sum over pixels"])
    cf.notes.append("EDS signal is weak (≈ 0.5 s/pixel); exported element maps are mostly noise. "
                    "Use cube-derived maps (element_maps_from_cube) and check peaks first (find_peaks).")


def load_composition(root: str | Path, sample: str, sample_obj: Sample | None = None) -> dict[str, CompositionField]:
    """Composition data of every field of ``sample``, keyed by field name.

    Pass an already loaded ``sample_obj`` (from :func:`corrai.loaders.load_sample`) to avoid
    loading twice. Fields without any composition data (e.g. the brass SE survey) are omitted.
    """
    smp = sample_obj if sample_obj is not None else load_sample(root, sample)
    out: dict[str, CompositionField] = {}
    for fname, fld in smp.fields.items():
        bsd = fld.by_modality("BSD_COMP")
        maps = {c.attrs.get("element") or c.key: c for c in fld.by_modality("EDS_MAP")}
        cube = next(iter(fld.cubes.values()), None)
        if not (bsd or maps or cube is not None):
            continue
        stats = {}
        if cube is not None and cube.live_time_s is not None:
            stats["live_time_s"] = np.asarray(cube.live_time_s, np.float64)
        cf = CompositionField(sample, fname, fld, bsd, maps, cube, stats, {}, {})
        if sample == "brass" and fname == "main":
            _brass_extras(smp.root, cf)
        elif sample == "polymer" and fname == "fine":
            _polymer_extras(smp.root, cf)
        elif sample == "wire":
            cf.notes.append("no spectral cube and no BSD in the wire package: exported maps only "
                            "(stored values clipped to [0, 1], not concentrations)")
        out[fname] = cf
    return out
