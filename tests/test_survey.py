"""Tests for survey-mode validation (features/validate.py) and SE objects (features/objects.py)."""
import numpy as np

from corrai.features.objects import detect_objects
from corrai.features.recommend import recommend
from corrai.features.schema import Grid
from corrai.features.topography import detect_relief_features
from corrai.features.validate import attach_map_evidence, validate_objects, validate_relief


def _surface(n=200, pitch=0.05, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    z = rng.normal(0, 0.002, (n, n))
    z -= 0.05 * np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / (2 * 5 ** 2))   # pit
    z += 0.05 * np.exp(-((yy - 140) ** 2 + (xx - 140) ** 2) / (2 * 5 ** 2))  # protrusion
    grid = Grid((n, n), (pitch, pitch), (0.0, 0.0), "t", "registered")
    return z, grid


def _detect(z, grid):
    valid = np.ones(z.shape, bool)
    feats, maps, _ = detect_relief_features(z, valid, grid, sigma=None, z_afm=None, composition=None,
                                            edge_mask=None, extra_evidence=None, height_label="h",
                                            relative_scale=True)
    return feats, maps["labels"]


def test_validate_relief_perfect_reference():
    """Survey on the same surface as the reference: both features confirmed and found."""
    z, grid = _surface()
    feats, labels = _detect(z, grid)
    v = validate_relief(feats, labels, z.copy(), grid)
    assert v["precision"] == 1.0 and v["n_survey_in_ref"] >= 2
    assert v["recall"] == 1.0 and v["n_ref_features"] == 2
    assert all(f.properties["validated"] for f in feats)


def test_validate_relief_wrong_sign_and_missing():
    """Reference with flipped sign: nothing confirmed; uncovered reference gives no claim."""
    z, grid = _surface()
    feats, labels = _detect(z, grid)
    v = validate_relief(feats, labels, -z, grid)
    assert v["precision"] == 0.0 and v["recall"] == 0.0
    half = z.copy()
    half[:, :100] = np.nan                     # reference covers only the protrusion
    v2 = validate_relief(feats, labels, half, grid)
    assert v2["n_survey_in_ref"] == 1 and v2["precision"] == 1.0
    pit = next(f for f in feats if f.kind == "pit")
    assert pit.properties["validated"] is None


def test_attach_map_evidence_and_objects_check():
    z, grid = _surface()
    feats, labels = _detect(z, grid)
    emap = -z * 100                            # higher in the pit, lower on the protrusion
    attach_map_evidence(feats, labels, {"m": emap})
    pit = next(f for f in feats if f.kind == "pit")
    assert pit.evidence["m"]["zscore_vs_ring"] > 2
    chk = validate_objects(feats, labels, {"m": emap}, {"m": +1})
    assert chk["m"]["n_objects"] == 2 and chk["m"]["fraction_expected"] == 0.5


def test_detect_objects_finds_blobs():
    n, pitch = 240, 0.06
    yy, xx = np.mgrid[:n, :n]
    img = np.zeros((n, n))
    centres = [(60, 60), (60, 180), (180, 120)]
    for r, c in centres:
        img += ((yy - r) ** 2 + (xx - c) ** 2 < 20 ** 2).astype(float)
    img += np.random.default_rng(1).normal(0, 0.05, img.shape)
    grid = Grid((n, n), (pitch, pitch), (0.0, 0.0), "w", "registered")
    feats, labels, stats = detect_objects(img, grid, feature_um=0.5, background_um=6.0, min_area_um2=0.5)
    assert stats["n_objects"] == 3
    assert labels.max() == 3 and feats[0].id.endswith("O001")
    for f in feats:
        assert any(abs(f.centroid_px[0] - r) < 3 and abs(f.centroid_px[1] - c) < 3 for r, c in centres)


def test_recommend_material_aware():
    """Material is optional: polymer → FIRE map, metal or not given → EDS, nanostructure → AFM."""
    import pytest
    z, grid = _surface(pitch=0.02)   # features ~0.4 um wide, below the ~1 um EDS resolution
    for material, expected in (("polymer", "FIRE mechanical map"), ("metal", "EDS"), (None, "EDS"),
                               ("nanostructure", "high-resolution AFM")):
        feats, labels = _detect(z, grid)
        for f in feats:
            f.evidence["bsd_composition"] = {"zscore_vs_ring": 5.0}
        recommend(feats, grid, afm_pitch_um=0.05, material=material)
        actions = [r["action"] for f in feats for r in f.recommendations]
        assert any(a.startswith(expected) for a in actions), (material, actions)
    with pytest.raises(ValueError):
        recommend(feats, grid, afm_pitch_um=0.05, material="ceramic")


def test_survey_relief_on_brass():
    """Real data: brass relief from BSD only has a sensible mask fraction (skipped without data)."""
    import pytest
    from pathlib import Path
    from corrai.features.survey import survey_relief
    from corrai.loaders.catalog import load_sample
    if not any(Path("Data").glob("*Brass*")):
        pytest.skip("no data")
    r = survey_relief(load_sample("Data", "brass").fields["main"])
    assert r.relief.shape == r.height.shape and r.relief_sigma > 0
    assert 0.001 < r.topo_mask.mean() < 0.3
