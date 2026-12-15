"""Load a whole sample package into :class:`~corrai.loaders.channel.Sample`.

Usage::

    from corrai.loaders import load_sample
    brass = load_sample("Data", "brass")
    se = brass["main"]["sem_secondary_electron"]
    print(se.pixel_size_um, se.units)

Field layout (one field = one registration problem, reference = SE):

=========  ===========  =========================================================
sample     field        content
=========  ===========  =========================================================
brass      main         SE, 4 BSD quadrants, BSD comp/height, AFM ×4, EDS Cu/Zn + cube
brass      survey       separate SE survey image (different stage location)
polymer    fine         SE 7.5/15 kV, 4 BSD, BSD comp/height, AFM, FIRE, EDS + cube
polymer    broad        SE, 4 BSD, BSD comp/height, AFM, FIRE (no EDS)
wire       wire10       SE 60 µm, EDS Cu/Nb/Sn/Ta 60 µm, AFM topo/phase 20 µm (×2)
wire       wire11       SE + EDS 700 µm overview (independent experiment)
=========  ===========  =========================================================
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import tifffile

from .channel import Channel, Field, Sample, SpectralCube
from .known_issues import issues_for
from .schemas import parse_geometry

SAMPLE_DIRS = {"brass": "Brass", "polymer": "Polymer", "wire": "Superconducting_Wire"}

REFERENCES = {
    ("brass", "main"): "sem_secondary_electron",
    ("brass", "survey"): "sem_secondary_electron_survey",
    # 7.5 kV SE shares the exact BSD frame (same kV, same stored extent); the
    # 15 kV SE is almost contrast-free.
    ("polymer", "fine"): "sem_se_7p5kV",
    ("polymer", "broad"): "sem_se_broad",
    ("wire", "wire10"): "se_60um_4000px",
    ("wire", "wire11"): "se_700um_1000px",
}

_ELEMENTS = {7: "N", 10: "Ne", 12: "Mg", 13: "Al", 14: "Si", 21: "Sc", 26: "Fe", 27: "Co",
             28: "Ni", 29: "Cu", 30: "Zn", 41: "Nb", 45: "Rh", 50: "Sn", 54: "Xe", 73: "Ta"}


# --------------------------------------------------------------------- helpers
def find_sample_dir(root: str | Path, sample: str) -> Path:
    """Locate ``.../data/<SampleDir>`` below ``root`` (searches 4 levels)."""
    target = SAMPLE_DIRS[sample]
    root = Path(root)
    for depth in range(5):
        for p in root.glob("/".join(["*"] * depth + ["data", target])):
            if p.is_dir():
                return p
    if (root / target).is_dir():
        return root / target
    raise FileNotFoundError(f"No data/{target} folder found under {root}")


def classify(stem: str, meta: dict) -> tuple[str, dict]:
    """Infer ``(modality, attrs)`` from a file stem and its sidecar."""
    s = stem.lower()
    attrs: dict = {}
    if "retrace" in s:
        attrs["direction"] = "retrace"
    elif "trace" in s:
        attrs["direction"] = "trace"
    for p in ("processed", "acquired", "raw"):
        if p in s:
            attrs["processing"] = p
    if "processing" not in attrs and meta.get("processing_state"):
        attrs["processing"] = str(meta["processing_state"]).lower()

    m = re.match(r"bsd_(ne|nw|se|sw)(_|$)", s)
    if m:
        attrs["quadrant"] = m.group(1).upper()
        return "BSD_Q", attrs
    if "composition" in s:
        return "BSD_COMP", attrs
    if "shape_from_shading" in s or s.startswith("bsd_height"):
        return "BSD_HEIGHT", attrs
    if s.startswith("fire_topography"):
        attrs["source"] = "fire"
        return "AFM_HEIGHT", attrs
    if s.startswith("fire_stiffness"):
        return "FIRE_STIFFNESS", attrs
    if s.startswith("fire_adhesion"):
        return "FIRE_ADHESION", attrs
    if s.startswith("fire_error"):
        return "FIRE_ERROR", attrs
    if s.startswith("afm_phase"):
        return "AFM_PHASE", attrs
    if s.startswith(("afm_height", "afm_topography")):
        return "AFM_HEIGHT", attrs
    if s.startswith(("sem_", "se_")):
        return "SE", attrs
    if s.startswith(("eds_", "element_map")):
        el = meta.get("element_symbol") or meta.get("element")
        if not el and meta.get("atomic_number"):
            el = _ELEMENTS.get(int(meta["atomic_number"]))
        if not el:
            mm = re.match(r"element_map_z(\d+)_(\w+)", s) or re.match(r"eds_([a-z]+)_", s)
            el = mm.group(mm.lastindex).capitalize() if mm else None
        attrs["element"] = el
        return "EDS_MAP", attrs
    raise ValueError(f"Cannot classify channel '{stem}'")


def _field_for(sample: str, rel: Path) -> str | None:
    """Field name for a file path relative to the sample dir (None = ignore)."""
    parts = [p.lower() for p in rel.parts]
    name = rel.name.lower()
    if sample == "brass":
        return "survey" if "optional_survey" in parts else "main"
    if sample == "polymer":
        return "broad" if "broad_area" in parts else "fine"
    if sample == "wire":
        return "wire11" if "_700um_" in name else "wire10"
    return None


def _is_derived(name: str) -> bool:
    """Provider-made resamplings/masks: kept as paths, never used as channels."""
    return any(t in name for t in ("_on_sem_grid", "_feature_aligned_to_sem", "overlap_mask",
                                   "on_afm_coordinate_grid"))


def _read_array(path: Path) -> np.ndarray:
    a = tifffile.imread(path) if path.suffix == ".tif" else np.load(path)
    return np.ascontiguousarray(a, dtype=np.float32)


# ------------------------------------------------------------------- loaders
def _load_cube(sample: str, sdir: Path) -> tuple[str, SpectralCube] | None:
    """Load the EDS spectral cube of brass/polymer (memory-mapped)."""
    if sample == "brass":
        d = sdir / "EDS"
        meta = json.loads((d / "eds_spectral_cube_metadata.json").read_text())
        st = meta["static_metadata"]
        lt = meta.get("per_pixel_metadata", {}).get("liveTime")
        live = np.asarray(lt, dtype=np.float64) if lt is not None else None
        field = "main"
    elif sample == "polymer":
        d = sdir / "fine_area" / "EDS"
        meta = json.loads((d / "eds_spectral_cube_counts.json").read_text())
        st = meta["acquisition_metadata"]
        live = np.load(d / "eds_liveTime.npy") if (d / "eds_liveTime.npy").exists() else None
        field = "fine"
    else:
        return None
    counts = np.load(d / "eds_spectral_cube_counts.npy", mmap_mode="r")
    energy = np.load(d / "eds_spectral_energy_eV.npy")
    x0, y0 = float(st["scanXstart"]), float(st["scanYstart"])
    # Field edges, same as the element-map sidecars (xEnd = xStart + W).
    extent = (x0, x0 + float(st["scanW"]), y0, y0 + float(st["scanH"]))
    if live is not None and live.shape != counts.shape[:2]:
        live = live.reshape(counts.shape[:2]) if live.size == np.prod(counts.shape[:2]) else None
    cube = SpectralCube("eds_cube", counts, energy, extent, live, meta,
                        notes=["counts as stored; energy = offset + bin*eVperBin"])
    return field, cube


def load_sample(root: str | Path, sample: str, apply_known_issues: bool = True,
                include_raw_afm: bool = True) -> Sample:
    """Load every image channel of one sample into a :class:`Sample`.

    Parameters
    ----------
    root:
        Folder containing the unzipped packages (searched for ``data/<Sample>``).
    sample:
        ``"brass"``, ``"polymer"`` or ``"wire"``.
    apply_known_issues:
        Apply the actions in :mod:`corrai.loaders.known_issues` (skip all-NaN
        arrays, fix the wire AFM extent). Applied actions are written to
        ``channel.notes``.
    include_raw_afm:
        If False, drop AFM height channels that are not processed/levelled.
    """
    sdir = find_sample_dir(root, sample)
    smp = Sample(sample, sdir)
    for js in sorted(sdir.rglob("*.json")):
        rel = js.relative_to(sdir)
        if "native_experiment" in rel.parts:
            continue
        stem = js.stem
        arr_path = next((js.with_suffix(e) for e in (".tif", ".npy") if js.with_suffix(e).exists()), None)
        fname = _field_for(sample, rel)
        if fname is None:
            continue
        fld = smp.fields.setdefault(fname, Field(fname, sample, REFERENCES.get((sample, fname))))
        if arr_path is None:
            continue
        if _is_derived(stem):
            fld.derived[stem] = arr_path
            continue
        meta = json.loads(js.read_text())
        geo = parse_geometry(meta)
        if geo is None:  # spectra, cubes, energy axes: handled separately
            continue
        notes: list[str] = []
        extent = geo.extent_um
        skip = False
        if apply_known_issues:
            for it in issues_for(sample, arr_path.name):
                if it["action"] == "skip":
                    skip = True
                elif it["action"] == "override_extent":
                    extent = tuple(it["extent_um"])
                    notes.append("EXTENT OVERRIDDEN: " + it["issue"])
                else:
                    notes.append(it["issue"])
        if skip:
            fld.notes.append(f"skipped {arr_path.name} (known issue: all-NaN export)")
            continue
        modality, attrs = classify(stem, meta)
        if not include_raw_afm and modality == "AFM_HEIGHT" and attrs.get("processing") not in ("processed",):
            continue
        attrs.update({"kV": geo.kV, "rotation_deg": geo.rotation_deg,
                      "correlated_flag": geo.correlated_flag, "region_name": geo.region_name,
                      "schema": geo.schema})
        data = _read_array(arr_path)
        if geo.shape_yx and tuple(geo.shape_yx) != data.shape and not notes:
            notes.append(f"sidecar shape {geo.shape_yx} != array shape {data.shape}")
        fld.channels[stem] = Channel(stem, sample, fname, modality, data, geo.units, extent,
                                     arr_path, meta, attrs, notes)
    cube = _load_cube(sample, sdir)
    if cube is not None:
        smp.fields[cube[0]].cubes[cube[1].key] = cube[1]
    for f in smp.fields.values():
        if f.reference and f.reference not in f.channels:
            raise KeyError(f"reference channel {f.reference} missing in {sample}/{f.name}")
    return smp
