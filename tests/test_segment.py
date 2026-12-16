"""Tests for the watershed segmentation proxy (synthetic data + optional real-data check)."""
import numpy as np
import pytest

from corrai.registration.pipeline import RegConfig, register_field
from corrai.registration.proxies import make_proxy
from corrai.registration.search import search_translation
from corrai.registration.segment import segmentation_proxy, watershed_segment

from .conftest import requires_data
from .test_registration import _field_with_offset


def _blobs(shape=(300, 300), n=40, r=(6, 10), seed=0, touching_pair=True):
    """Bright discs on a dark background; optionally one pair of touching discs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.zeros(shape, np.float32)
    centres = []
    while len(centres) < n:
        c = rng.uniform(15, np.array(shape) - 15)
        if all(np.hypot(*(c - d)) > 2.6 * r[1] for d in centres):
            centres.append(c)
    for cy, cx in centres:
        img[np.hypot(yy - cy, xx - cx) <= rng.uniform(*r)] = 1.0
    if touching_pair:  # two discs of radius 9 whose centres are 16 px apart
        for cx in (40, 56):
            img[np.hypot(yy - 280, xx - cx) <= 9] = 1.0
    return img + 0.05 * rng.normal(size=shape).astype(np.float32), len(centres) + 2 * touching_pair


def test_watershed_counts_and_splits_touching_objects():
    img, n_true = _blobs()
    seg = watershed_segment(img, pitch_um=0.1, feature_um=0.5, background_um=20.0)
    assert seg.foreground.mean() == pytest.approx((img > 0.5).mean(), abs=0.03)
    assert abs(seg.n_objects - n_true) <= 2
    # the touching pair must end up as two different labels
    assert seg.labels[280, 40] != seg.labels[280, 56] and seg.labels[280, 40] > 0 and seg.labels[280, 56] > 0
    assert seg.boundaries().any()


def test_segmentation_proxy_is_contrast_independent():
    """A different 'modality' (inverted, non-linear contrast, offset) gives the same mask proxy."""
    img, _ = _blobs(seed=1)
    other = -np.exp(2.0 * img) + 5.0                      # dark objects, non-linear response
    a = segmentation_proxy(img, "ws_mask", 0.1, 0.5)
    b = segmentation_proxy(other, "ws_mask", 0.1, 0.5)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] < -0.9  # same mask up to sign (search allows inversion)
    assert np.allclose(make_proxy(img, "ws_mask", 0.1, 0.5), a)
    with pytest.raises(ValueError):
        segmentation_proxy(img, "ws_nope", 0.1)


def test_ws_mask_search_recovers_shift():
    big, _ = _blobs((400, 400), n=60, seed=2, touching_pair=False)
    mov = -np.sqrt(big[120:280, 90:250] + 0.2)             # cropped, inverted, non-linear
    A = make_proxy(big, "ws_mask", 0.1, 0.5)
    B = make_proxy(mov, "ws_mask", 0.1, 0.5)
    pk = search_translation(A, B, (110, 100), 30, allow_inversion=True, min_overlap=0.9)
    assert pk.offset_rc == pytest.approx((120, 90), abs=0.6)
    assert pk.polarity == -1 and pk.psr > 5


def test_register_field_with_ws_kind_and_group_overlap():
    fld = _field_with_offset()
    cfg = RegConfig(search_radius_um={"AFM": 3.0}, min_overlap={"AFM": 0.9}, kinds=("ws_mask",))
    assert cfg.overlap("AFM") == 0.9 and cfg.overlap("EDS") == 0.25
    r = register_field(fld, cfg)[0][0]
    assert r.status == "registered" and r.proxies["best"]["kind"] == "ws_mask"
    assert r.metrics["correction_vs_metadata_um_xy"] == pytest.approx([-1.2, 0.8], abs=0.1)
    assert r.metrics["after"]["ncc_best_kind"] > 0.5


@requires_data
def test_wire_nested_afm_registers_far_from_stage(data_root):
    """Real data: the 20 µm wire AFM sits ≈(−5.5, −18.5) µm from its stored stage coordinates."""
    from corrai.loaders import load_sample
    from corrai.registration.pipeline import register_group
    from corrai.registration.transforms import frame_groups

    w = load_sample(data_root, "wire")["wire10"]
    g = next(x for x in frame_groups(w) if x.name == "AFM")
    cfg = RegConfig(search_radius_um={"AFM": 22.0}, min_overlap={"AFM": 0.9}, kinds=("ws_mask",))
    r = register_group(w, g, cfg)
    assert r.status == "registered"
    assert r.metrics["correction_vs_metadata_um_xy"] == pytest.approx([-5.5, -18.5], abs=0.5)
    assert r.drift["n_reliable"] >= 6


@requires_data
def test_wire_afm_position_confirmed_by_eds(data_root):
    """Independent check not used by the registration: at the registered position AFM height follows
    composition (raised Nb filaments, recessed Cu matrix); at the stage position it does not.

    Filament masks look alike all over the quasi-periodic lattice, so a wrong lattice position could
    still give a good mask NCC; this check would catch it.
    """
    from corrai.loaders import load_sample
    from corrai.registration import proxies as P
    from corrai.registration.transforms import warp_to_reference

    w = load_sample(data_root, "wire")["wire10"]
    cfg = RegConfig(search_radius_um={"AFM": 22.0, "default": 4.0}, min_overlap={"AFM": 0.9, "default": 0.25},
                    kinds=("intensity", "gradient", "ws_mask"))      # same as scripts/run_registration.py
    res = {r.group: r for r in register_field(w, cfg)[0]}
    assert res["AFM"].status == "registered" and res["EDS"].status == "registered"
    se, afm = w[w.reference], w["afm_topography_retrace_20um_500px"]
    eds = {el: warp_to_reference(w[f"eds_{el}_60um_1000px"].data, res["EDS"].T, se.shape) for el in ("Nb", "Cu")}

    def corr(T_afm, el):
        z = warp_to_reference(P.base_image(afm), T_afm, se.shape)
        ok = np.isfinite(z) & np.isfinite(eds[el])
        return np.corrcoef(z[ok][::7], eds[el][ok][::7])[0, 1]

    T, T_stage = res["AFM"].T, np.asarray(res["AFM"].T_metadata)
    assert corr(T, "Nb") > 0.4 and corr(T, "Cu") < -0.4                  # ≈ +0.63 / −0.66
    assert abs(corr(T_stage, "Nb")) < 0.15 and abs(corr(T_stage, "Cu")) < 0.15  # ≈ 0 at stage coords
