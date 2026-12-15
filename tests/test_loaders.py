"""Tests for corrai.loaders (synthetic sidecars + optional real-data checks)."""
import json

import numpy as np
import pytest
import tifffile

from corrai.loaders import classify, load_sample, normalise_units, parse_geometry
from corrai.loaders.channel import Channel

from .conftest import requires_data


# ----------------------------------------------------------------- schemas
def _brass_meta(x0=10.0, w=20.0, n=100):
    return {"units": "um", "frame_info": {"xStart": x0, "xEnd": x0 + w, "yStart": -5.0, "yEnd": -5.0 + w,
                                          "samplesPerLine": n, "num_lines": n,
                                          "meta_data_raw_0": {"beamVoltage": 15000}},
            "region_info": {"regionIsCorrelated": False, "regionName": "R", "rotationAngle": 0}}


def test_parse_three_schemas():
    g = parse_geometry(_brass_meta())
    assert g.schema == "brass" and g.extent_um == (10.0, 30.0, -5.0, 15.0) and g.kV == 15.0
    poly = {"units": "µm", "source_frame_info": _brass_meta()["frame_info"], "source_region_info": {}}
    assert parse_geometry(poly).schema == "polymer" and parse_geometry(poly).units == "um"
    wire = {"region_origin_x_um": 1.0, "region_origin_y_um": 2.0, "scan_width_um": 60, "scan_height_um": 30,
            "shape_yx_pixels": [10, 20], "signal_units": "a.u."}
    g = parse_geometry(wire)
    assert g.schema == "wire" and g.extent_um == (1.0, 61.0, 2.0, 32.0) and g.shape_yx == (10, 20)
    assert parse_geometry({"units": "mask"}) is None


def test_normalise_units():
    assert normalise_units("Instrument signal; physical units ...") == "a.u."
    assert normalise_units("μm") == "um"
    assert normalise_units("nN/µm") == "nN/um"


@pytest.mark.parametrize("stem,mod,key,val", [
    ("bsd_NE", "BSD_Q", "quadrant", "NE"),
    ("bsd_sw_broad", "BSD_Q", "quadrant", "SW"),
    ("afm_height_trace_processed", "AFM_HEIGHT", "direction", "trace"),
    ("afm_topography_retrace_20um_500px", "AFM_HEIGHT", "direction", "retrace"),
    ("fire_topography_trace", "AFM_HEIGHT", "source", "fire"),
    ("element_map_Z30_Zn", "EDS_MAP", "element", "Zn"),
    ("eds_Nb_60um_1000px", "EDS_MAP", "element", "Nb"),
    ("composition_processed", "BSD_COMP", "processing", "processed"),
])
def test_classify(stem, mod, key, val):
    m, attrs = classify(stem, {})
    assert m == mod and attrs[key] == val


def test_channel_geometry_roundtrip():
    c = Channel("x", "s", "f", "SE", np.zeros((90, 90), np.float32), "a.u.", (0.0, 40.0, 0.0, 40.0), None)
    assert np.allclose(c.pixel_size_um, (40 / 90, 40 / 90))
    col, row = c.world_to_pixel(40 / 180, 40 - 40 / 180)  # first column, last row centre
    assert np.isclose(col, 0.0) and np.isclose(row, 89.0)


def test_load_synthetic_package(tmp_path):
    d = tmp_path / "pkg" / "data" / "Brass" / "SEM_BSD_AFM"
    d.mkdir(parents=True)
    for stem in ("sem_secondary_electron", "bsd_NE", "composition_raw"):
        tifffile.imwrite(d / f"{stem}.tif", np.ones((100, 100), np.float32))
        (d / f"{stem}.json").write_text(json.dumps(_brass_meta()))
    from corrai.loaders import catalog
    orig = catalog._load_cube
    catalog._load_cube = lambda s, p: None  # no cube in the synthetic package
    try:
        smp = load_sample(tmp_path, "brass")
    finally:
        catalog._load_cube = orig
    f = smp["main"]
    assert set(f.channels) == {"sem_secondary_electron", "bsd_NE"}  # composition_raw skipped
    assert any("composition_raw" in n for n in f.notes)
    assert f["bsd_NE"].attrs["quadrant"] == "NE"


# ---------------------------------------------------------- real data
@requires_data
def test_real_brass(data_root):
    smp = load_sample(data_root, "brass")
    f = smp["main"]
    assert f.reference == "sem_secondary_electron"
    assert len(f.by_modality("BSD_Q")) == 4
    assert f["sem_secondary_electron"].shape == (1000, 1000)
    assert f.cubes["eds_cube"].counts.shape == (90, 90, 2048)
    assert np.allclose(f["eds_Cu_element_map"].pixel_size_um, (40 / 90, 40 / 90))


@requires_data
def test_real_wire_afm_override(data_root):
    w = load_sample(data_root, "wire")["wire10"]
    a60 = w["afm_topography_retrace_60um_500px"]
    a20 = w["afm_topography_retrace_20um_500px"]
    assert a60.extent_um == pytest.approx(a20.extent_um, abs=1e-6)
    assert any("OVERRIDDEN" in n for n in a60.notes)
    raw = load_sample(data_root, "wire", apply_known_issues=False)["wire10"]
    assert raw["afm_topography_retrace_60um_500px"].size_um[1] == pytest.approx(60.0)


@requires_data
def test_real_polymer_fields(data_root):
    p = load_sample(data_root, "polymer")
    assert set(p.fields) == {"fine", "broad"}
    assert "eds_cube" in p["fine"].cubes and not p["broad"].cubes
    assert len(p["broad"].by_modality("BSD_Q")) == 4
