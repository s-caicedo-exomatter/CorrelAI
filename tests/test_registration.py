"""Tests for corrai.registration on synthetic data (no hackathon data needed)."""
import numpy as np
import cv2
import pytest

from corrai.loaders.channel import Channel, Field
from corrai.registration.pipeline import RegConfig, landmark_transform, register_field
from corrai.registration.quality import drift_summary, tile_residuals
from corrai.registration.refine import refine_mi
from corrai.registration.search import masked_ncc, search_translation
from corrai.registration.transforms import (decompose, frame_groups, load_results, metadata_transform,
                                            save_results, warp_to_reference)


def _texture(shape, seed=0, sigma=3):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), sigma)


def test_masked_ncc_identity_peak():
    a = _texture((80, 90))
    ncc_map, ov = masked_ncc(a, a)
    i, j = np.unravel_index(np.argmax(ncc_map), ncc_map.shape)
    assert (i - 79, j - 89) == (0, 0) and ncc_map[i, j] == pytest.approx(1.0, abs=1e-6)


def test_search_translation_with_inversion():
    big = _texture((200, 200))
    mov = -big[50:130, 60:150]
    pk = search_translation(big, mov, (45, 55), 20)
    assert pk.polarity == -1
    assert pk.offset_rc == pytest.approx((50, 60), abs=0.3)
    assert pk.psr > 5


def test_refine_recovers_scale():
    big = _texture((300, 300))
    A = np.array([[1.03, 0.0, 0], [0.0, 1.03, 0]])
    mov = cv2.warpAffine(big, A, (300, 300))[60:220, 80:240].copy()
    Ainv = cv2.invertAffineTransform(A)
    T_true = np.eye(3)
    T_true[:2] = np.c_[Ainv[:, :2], Ainv[:, :2] @ [80, 60] + Ainv[:, 2]]
    T0 = np.eye(3)
    T0[:2, 2] = [77, 59]
    r = refine_mi(big, mov, T0, "affine")
    assert np.abs(r["T"] - T_true).max() < 0.2
    assert r["metric_final"] < r["metric_init"]


def test_warp_roundtrip_and_decompose():
    img = _texture((60, 60))
    T = np.array([[1, 0, 5.0], [0, 1, -3.0], [0, 0, 1]])
    w = warp_to_reference(img, T, (60, 60))
    assert np.isnan(w[:, :5]).all()
    assert np.allclose(w[10:50, 10:50], img[13:53, 5:45], atol=1e-4)
    d = decompose(T)
    assert d["tx"] == 5 and d["scale_x"] == pytest.approx(1)


def test_tile_residuals_detect_shift():
    a = _texture((200, 200), sigma=2)
    b = np.roll(a, (2, -1), axis=(0, 1))
    tiles = tile_residuals(a, b, n_tiles=3)
    s = drift_summary(tiles, 0.1)
    assert s["n_reliable"] >= 6
    assert s["median_residual_px"] == pytest.approx(np.hypot(2, 1), abs=0.3)


def _field_with_offset(offset_um=(1.2, -0.8)):
    """SE (1 px = 0.05 µm) plus a coarser 'AFM' frame whose stage coords are off."""
    world = _texture((600, 600), seed=3, sigma=4)  # world grid at 0.025 µm
    se = cv2.resize(world, (300, 300), interpolation=cv2.INTER_AREA)      # 15 µm at 0.05
    x0, y0 = 4.0, 3.0                                                     # AFM true origin (µm)
    afm = world[int(y0 / 0.025):int((y0 + 8) / 0.025), int(x0 / 0.025):int((x0 + 8) / 0.025)]
    afm = cv2.resize(afm, (100, 100), interpolation=cv2.INTER_AREA)       # 8 µm at 0.08
    fld = Field("main", "synthetic", "se")
    fld.channels["se"] = Channel("se", "synthetic", "main", "SE", se, "a.u.", (0, 15, 0, 15), None)
    ox, oy = offset_um
    fld.channels["afm_height_trace_processed"] = Channel(
        "afm_height_trace_processed", "synthetic", "main", "AFM_HEIGHT", -afm, "um",
        (x0 + ox, x0 + ox + 8, y0 + oy, y0 + oy + 8), None, attrs={"processing": "processed"})
    return fld


def test_register_field_recovers_stage_error(tmp_path):
    fld = _field_with_offset()
    assert [g.name for g in frame_groups(fld)] == ["REF", "AFM"]
    res, _ = register_field(fld, RegConfig(search_radius_um=3.0))
    r = res[0]
    assert r.status == "registered"
    # correction should undo the injected stage error
    assert r.metrics["correction_vs_metadata_um_xy"] == pytest.approx([-1.2, 0.8], abs=0.08)
    assert r.metrics["after"]["ncc_intensity"] > 0.8
    p = save_results(res, tmp_path / "t.json")
    back = load_results(p)["AFM"]
    assert np.allclose(back.T, r.T)
    T_meta = metadata_transform(fld["afm_height_trace_processed"], fld["se"])
    assert not np.allclose(T_meta, r.T)


def test_unsupported_registration_falls_back_to_stage():
    fld = _field_with_offset((0.0, 0.0))
    rng = np.random.default_rng(9)
    c = fld["afm_height_trace_processed"]
    c.data = rng.normal(size=c.data.shape).astype(np.float32)  # pure noise: nothing to match
    r = register_field(fld, RegConfig(search_radius_um=3.0))[0][0]
    assert r.status == "nominal"
    assert np.allclose(r.T, r.T_metadata)


def test_landmark_transform_maps_point_and_keeps_scale():
    T_meta = np.array([[2.0, 0, 10.0], [0, 2.0, 20.0], [0, 0, 1]])
    T = landmark_transform((5.0, 7.0), (100.0, 50.0), T_meta)
    assert np.allclose(T @ [5.0, 7.0, 1.0], [100.0, 50.0, 1.0])
    assert np.allclose(T[:2, :2], T_meta[:2, :2])


def test_register_field_accepts_landmark_init():
    fld = _field_with_offset((4.0, -3.0))  # stage error larger than the search radius
    se, afm = fld["se"], fld["afm_height_trace_processed"]
    # true AFM origin is (4, 3) µm: AFM px (0,0) centre -> SE px
    true_ref_px = ((4.0 + 0.04) / 0.05 - 0.5, (3.0 + 0.04) / 0.05 - 0.5)
    T0 = landmark_transform((0.0, 0.0), (true_ref_px[0] + 3, true_ref_px[1] - 2),
                            metadata_transform(afm, se))  # landmark a few px off
    r = register_field(fld, RegConfig(search_radius_um=1.0), init_T={"AFM": T0})[0][0]
    assert r.status == "registered"
    assert np.allclose(r.T @ [0, 0, 1], [true_ref_px[0], true_ref_px[1], 1], atol=1.0)
