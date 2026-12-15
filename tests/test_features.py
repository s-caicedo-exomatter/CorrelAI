"""Tests for corrai.features on a synthetic surface with known features."""
import numpy as np
import pytest

from corrai.features.recommend import measurement_plan, query, recommend, roughness_advice
from corrai.features.schema import Grid
from corrai.features.topography import (detect_relief_features, level_percentile, local_roughness,
                                        relief_map)


def _scene(n=400, pitch=0.05, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] * pitch
    z = 0.01 * xx + 0.002 * rng.normal(size=(n, n))                     # tilt + 2 nm noise
    z -= 0.10 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / (2 * 0.5 ** 2))   # 100 nm pit at (5, 5) µm
    z += 0.05 * np.exp(-((xx - 15) ** 2 + (yy - 12) ** 2) / (2 * 0.4 ** 2))  # 50 nm bump at (15, 12)
    groove = (np.abs(yy - 16) < 0.1) & (xx > 3) & (xx < 10)                  # 7 µm long groove
    z[groove] -= 0.03
    comp = np.zeros_like(z)
    comp[yy < 10] = 1.0                                                      # "Cu-rich" upper half
    return z.astype(np.float32), comp.astype(np.float32), Grid((n, n), (pitch, pitch), (0.0, 0.0), "syn")


def test_relief_removes_tilt_without_halo():
    z, _, g = _scene()
    rel = relief_map(z, np.ones_like(z, bool), 0.05, 3.0)
    assert abs(np.nanmedian(rel)) < 0.002
    # ring around the pit must not be strongly positive (halo artefact)
    yy, xx = np.mgrid[0:400, 0:400] * 0.05
    ring = (np.hypot(xx - 5, yy - 5) > 1.5) & (np.hypot(xx - 5, yy - 5) < 2.5)
    assert np.nanmean(rel[ring]) < 0.005


def test_detects_pit_bump_and_groove_with_evidence():
    z, comp, g = _scene()
    feats, maps, stats = detect_relief_features(z, np.ones_like(z, bool), g, extra_evidence={"cu": comp},
                                                min_length_um=2.0)
    kinds = {f.kind for f in feats}
    assert {"pit", "protrusion", "groove"} <= kinds
    pit = next(f for f in feats if f.kind == "pit")
    assert pit.centroid_um == pytest.approx((5, 5), abs=0.15)
    assert pit.properties["mean_relief_nm"] < -20
    assert feats[0].kind == "pit"  # strongest feature ranked first
    assert pit.evidence["cu"]["level_percentile_in_field"] > 0.4
    assert stats["relief_noise_sigma_nm"] < 5


def test_query_and_plan():
    z, comp, g = _scene()
    feats, _, _ = detect_relief_features(z, np.ones_like(z, bool), g, extra_evidence={"cu": comp})
    rich = query(feats, evidence={"cu": 0.6}, min_abs_relief_nm=20)
    assert rich and all(f.centroid_um[1] < 10 for f in rich)  # all in the Cu-rich half
    poor = query(feats, evidence={"cu": -0.4})
    assert all(f.centroid_um[1] >= 10 for f in poor)
    recommend(feats, g, afm_pitch_um=0.05)
    assert any(r["action"] == "AFM topography scan" for f in feats for r in f.recommendations)
    plan = measurement_plan(feats)
    assert plan and all(p["est_time_min"] > 0 for p in plan)
    assert [p["step"] for p in plan] == list(range(1, len(plan) + 1))
    adv = roughness_advice(feats[0], 0.05)
    assert adv["action"] == "AFM roughness scan" and adv["pixel_um"] == 0.02


def test_level_percentile_and_roughness():
    img = np.r_[np.zeros((50, 100)), np.ones((50, 100))].astype(np.float32)
    reg = np.zeros_like(img, bool)
    reg[70:80, 10:20] = True
    assert level_percentile(img, reg) == pytest.approx(0.75)  # mid-rank of the upper value
    flat = np.zeros((100, 100), np.float32)
    assert np.nanmax(local_roughness(flat, 0.05)) == pytest.approx(0, abs=1e-6)
