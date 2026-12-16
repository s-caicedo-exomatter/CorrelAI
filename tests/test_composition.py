"""Composition module: line table, cube-derived maps, peak finding, extra-data loader."""
import numpy as np
import pytest

from corrai.composition import (element_map, element_maps_from_cube, find_peaks, fwhm_eV, identify,
                                line_energy, load_composition, sum_spectrum)
from corrai.loaders.channel import SpectralCube

from .conftest import requires_data


def test_line_energy_switches_to_L_above_overvoltage():
    assert line_energy("Cu", beam_kV=15)[0] == "Ka"
    assert line_energy("Nb", beam_kV=15)[0] == "La"          # Nb Kα 16.6 keV > beam
    assert line_energy("Ta", beam_kV=15)[0] in ("La", "Ma")
    assert abs(line_energy("Cu", "Ka")[1] - 8048) < 5


def test_fwhm_grows_with_energy_and_matches_mn_ka():
    assert abs(fwhm_eV(5895) - 130) < 1
    assert fwhm_eV(1000) < fwhm_eV(5895) < fwhm_eV(10000)


def test_identify_finds_nearest_line():
    assert identify(8045)[0][:2] == ("Cu", "Ka")
    assert identify(8640)[0][:2] == ("Zn", "Ka")


def _synthetic_cube(shape=(20, 30), seed=0):
    """Cu Kα on the left half, Zn Kα on the right, flat background; known live time."""
    rng = np.random.default_rng(seed)
    e = np.arange(2048) * 10.0
    cube = np.zeros(shape + (e.size,))
    bg = 0.05
    def peak(E, amp):
        s = fwhm_eV(E) / 2.355
        return amp * np.exp(-0.5 * ((e - E) / s) ** 2)
    cube += bg
    cube[:, : shape[1] // 2] += peak(8048, 20)
    cube[:, shape[1] // 2:] += peak(8639, 20)
    counts = rng.poisson(cube).astype(np.uint16)
    lt = np.full(shape, 0.5)
    return SpectralCube("syn", counts, e, (0, 30, 0, 20), live_time_s=lt), counts


def test_cube_maps_separate_cu_and_zn():
    cube, _ = _synthetic_cube()
    m = element_maps_from_cube(cube, ["Cu", "Zn"])
    h = cube.shape[1] // 2
    assert m["Cu"].net_counts[:, :h].mean() > 10 * abs(m["Cu"].net_counts[:, h:].mean())
    assert m["Zn"].net_counts[:, h:].mean() > 10 * abs(m["Zn"].net_counts[:, :h].mean())
    # background removed: net ≈ 0 where the element is absent
    assert abs(m["Cu"].net_counts[:, h:].mean()) < 1.0
    np.testing.assert_allclose(m["Cu"].per_second, m["Cu"].net_counts / 0.5)
    # Cu background windows must not overlap Zn Kα
    for a, b in m["Cu"].background_windows_eV:
        assert not (a - 80 <= 8639 <= b + 80)


def test_sum_spectrum_and_peaks():
    cube, counts = _synthetic_cube()
    s = sum_spectrum(cube)
    assert s.counts.sum() == counts.sum()
    assert s.live_time_s == pytest.approx(0.5 * counts.shape[0] * counts.shape[1])
    found = {p["candidates"][0][:2] for p in find_peaks(s)}
    assert ("Cu", "Ka") in found and ("Zn", "Ka") in found


@requires_data
def test_load_composition_brass_extras(data_root):
    b = load_composition(data_root, "brass")["main"]
    assert set(b.eds_maps) == {"Cu", "Zn"}
    assert b.bsd_composition and b.cube is not None
    pt = b.spectra["point"]
    assert pt.counts.size == 4096 and pt.live_time_s == pytest.approx(24.97, abs=0.01)
    assert b.pixel_stats["live_time_s"].shape == b.cube.shape
    # instrument cumulative spectrum = sum of the cube
    cs = sum_spectrum(b.cube)
    assert cs.counts.sum() == pytest.approx(b.spectra["cumulative"].counts.sum(), rel=1e-6)
    em = element_map(b.cube, "Cu")
    assert np.median(em.snr) > 10


@requires_data
def test_load_composition_polymer_and_wire(data_root):
    p = load_composition(data_root, "polymer")
    assert len(p["fine"].eds_maps) == 12
    assert p["fine"].pixel_stats["input_rate_cps"].shape == (90, 90)
    assert p["broad"].bsd_composition and p["broad"].cube is None
    w = load_composition(data_root, "wire")
    assert w["wire10"].cube is None and {"Nb", "Sn", "Cu", "Ta"} <= set(w["wire10"].eds_maps)


# --- BSD compositional vs topographic contrast ------------------------------------------------

def _quadrant_field(seed=0, crosstalk=0.0):
    """Four synthetic BSD quadrants: a heavier disk (no relief) and a Gaussian bump (same yield).

    Model: Q_k = Y · (1 + g · n_k · ∇h) + noise, n_k = detector direction (NE = (+x, −y) …,
    row 0 at the top). ``crosstalk`` adds c·∂y ln Y to the N quadrants and subtracts it from S ones.
    """
    from corrai.loaders.channel import Channel, Field
    rng = np.random.default_rng(seed)
    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    Y = np.ones((n, n))
    disk = (xx - 60) ** 2 + (yy - 100) ** 2 < 12 ** 2
    Y = Y * (1 + 0.04 * ndi_smooth(disk.astype(float), 1.5))
    h = 6.0 * np.exp(-((xx - 140) ** 2 + (yy - 100) ** 2) / (2 * 6.0 ** 2))
    hy, hx = np.gradient(h)
    gy_lnY = np.gradient(np.log(Y))[0]
    dirs = {"NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1)}
    fld = Field("f", "syn", "se")
    for q, (ux, uy) in dirs.items():
        tilt = 0.3 * (ux * hx + uy * hy) / np.sqrt(2)
        xt = crosstalk * gy_lnY * (-uy)                      # N quadrants (uy = −1) get +c·∂y lnY
        img = Y * (1 + tilt + xt) * 0.15 + rng.normal(0, 0.0015, (n, n))
        fld.channels[f"bsd_{q.lower()}"] = Channel(f"bsd_{q.lower()}", "syn", "f", "BSD_Q", img.astype(np.float32),
                                                   "a.u.", (0, 20, 0, 20), None, attrs={"quadrant": q})
    comp = sum(c.data for c in fld.channels.values()) / 4
    fld.channels["bsd_composition"] = Channel("bsd_composition", "syn", "f", "BSD_COMP", comp, "a.u.", (0, 20, 0, 20), None)
    return fld, disk


def ndi_smooth(a, s):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(a, s)


def test_bsd_sum_equals_composition_and_disk_has_no_dipole():
    from corrai.composition.bsd_contrast import bsd_contrast
    fld, disk = _quadrant_field()
    bc = bsd_contrast(fld, smooth_px=2.0)
    np.testing.assert_allclose(bc.total_raw, fld["bsd_composition"].data, atol=1e-6)
    assert "0.250·NE" in bc.notes[1]
    # difference maps: strong at the bump, ≈ noise at the disk
    mag = bc.magnitude
    bump = (np.mgrid[0:200, 0:200][1] - 140) ** 2 + (np.mgrid[0:200, 0:200][0] - 100) ** 2 < 12 ** 2
    assert mag[bump].max() > 5 * mag[disk].max() / 2


def test_classify_objects_separates_disk_and_bump():
    from corrai.composition.bsd_contrast import analyse_bsd_contrast
    fld, _ = _quadrant_field()
    _, ob = analyse_bsd_contrast(fld, smooth_px=2.0)
    near = lambda r, c: min(ob.table, key=lambda t: (t["row"] - r) ** 2 + (t["col"] - c) ** 2)
    assert near(100, 60)["class"] == "compositional" and near(100, 60)["S_rel"] > 0.02
    assert near(100, 140)["class"] == "topographic" and near(100, 140)["relief_detected"]
    assert not near(100, 60)["relief_detected"]
    assert np.isnan(ob.composition_only[100, 140]) and np.isfinite(ob.composition_only[100, 60])


def test_gradient_crosstalk_is_removed():
    from corrai.composition.bsd_contrast import analyse_bsd_contrast, bsd_contrast, classify_objects
    # crosstalk weaker than real relief (disk d_peak < topo_peak), the regime the method assumes
    fld, _ = _quadrant_field(crosstalk=0.5)
    raw = classify_objects(bsd_contrast(fld, smooth_px=2.0))
    near = lambda ob: min(ob.table, key=lambda t: (t["row"] - 100) ** 2 + (t["col"] - 60) ** 2)
    assert near(raw)["relief_detected"]                      # crosstalk fakes relief on the disk …
    bc, ob = analyse_bsd_contrast(fld, smooth_px=2.0)
    assert not near(ob)["relief_detected"]                   # … and is gone after correction
    assert ob.counts()["topographic"] >= 1
    # N quadrants gain +c·∂y lnY: d1 = (NE−SW)/(NE+SW) ≈ c·∂y lnY, d2 = (NW−SE)/… ≈ c·∂y lnY
    # (fitted slope is diluted by noise in the measured gradient, so it underestimates c)
    assert 0.2 < bc.crosstalk["d1"][1] < 0.6


@requires_data
def test_polymer_bsd_contrast_populations(data_root):
    from corrai.composition.bsd_contrast import analyse_bsd_contrast
    from corrai.loaders import load_sample
    fld = load_sample(data_root, "polymer").fields["fine"]
    bc, ob = analyse_bsd_contrast(fld)
    np.testing.assert_allclose(bc.total_raw[bc.valid], bc.composition[bc.valid], atol=1e-6)
    bright = [r for r in ob.table if r["class"] == "compositional" and r["S_rel"] > 0]
    topo = [r for r in ob.table if r["class"] == "topographic"]
    assert len(bright) > 20 and len(topo) > 20
    assert sum(r["relief_detected"] for r in bright) < 0.2 * len(bright)   # bright particles: no relief
    assert sum(r["relief_detected"] for r in topo) >= 0.9 * len(topo)


# --- learned relief classifier -----------------------------------------------------------------

def _relief_scene(seed=0, n=300):
    """Quadrants for a field with raised bumps, pits and flat heavier disks, plus its height map."""
    from corrai.loaders.channel import Channel, Field
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    h = np.zeros((n, n)); Y = np.ones((n, n))
    for k in range(36):
        cy, cx = rng.uniform(15, n - 15, 2); r = rng.uniform(4, 8)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
        kind = k % 3
        if kind == 0: h += 40 * g                                   # raised (nm)
        elif kind == 1: h -= 40 * g; Y += 0.02 * g                  # pit, slightly brighter
        else: Y += 0.04 * (g > 0.5)                                 # flat, heavier disk
    Y = ndi.gaussian_filter(Y, 1.0)
    hy, hx = np.gradient(h / 40.0)                                 # slope proxy (px = 40 nm)
    dirs = {"NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1)}
    fld = Field("f", "syn", "se")
    for q, (ux, uy) in dirs.items():
        img = Y * (1 + 0.3 * (ux * hx + uy * hy) / np.sqrt(2)) * 0.15 + rng.normal(0, 0.0015, (n, n))
        fld.channels[f"bsd_{q.lower()}"] = Channel(f"bsd_{q.lower()}", "syn", "f", "BSD_Q", img.astype(np.float32),
                                                   "a.u.", (0, n * 0.04, 0, n * 0.04), None, attrs={"quadrant": q})
    return fld, h


def test_relief_classifier_learns_bumps_pits_and_flat_disks():
    from corrai.composition import bsd_classifier as K
    from corrai.composition.bsd_contrast import bsd_contrast
    fld, h = _relief_scene()
    bc = bsd_contrast(fld, smooth_px=2.0)
    F, names = K.bsd_features(bc, 0.04)
    assert F.shape[-1] == len(names) and set(K.select_features(names, ("sum",))) < set(range(len(names)))
    rng = np.random.default_rng(1)                               # independent AFM noise on trace / retrace
    rl = K.afm_relief_labels(h + rng.normal(0, 3.0, h.shape), h + rng.normal(0, 3.0, h.shape),
                             np.ones(h.shape, bool), 0.04, highpass_um=2.0)
    assert min(rl.info["counts"].values()) > 300
    cv = K.spatial_cv(F, rl, n_blocks=3, pitch_um=0.04, n_max=20000)
    assert cv.recall["raised"] > 0.7 and cv.recall["pit"] > 0.5 and cv.recall["flat"] > 0.9
    # trained on everything: the bright flat disks must not be called relief
    P = K.predict_proba_map(K.train(F, rl, n_max=20000), F)
    disks = (np.abs(h) < 0.5) & (bc.smoothed(bc.total) > 1.025)
    assert disks.sum() > 100 and np.mean(P[disks][:, 0] > 0.5) > 0.8
    cm = K.contrast_map(bc, P)
    assert np.mean(cm[disks] == 1) > 0.6                        # compositional contrast


# --- phase map after relief masking ------------------------------------------------------------

def test_relief_mask_rescues_weak_phase_contrast():
    from corrai.composition.phases import phase_map_by_contrast, relief_mask
    rng = np.random.default_rng(0)
    n = 400
    yy, xx = np.mgrid[0:n, 0:n]
    phase = (xx + 0.5 * yy) % 200 < 100                      # diagonal bands, True = brighter phase
    S = 1.0 + 0.005 * phase + rng.normal(0, 0.005, (n, n))   # 0.5 % step, buried in per-pixel noise
    relief = np.zeros((n, n), bool)
    relief[150:250, 50:200] = True                            # big dark "inclusion"
    for r in range(20, n, 60):
        relief[r:r + 3, :] = True                            # dark scratches
    S = np.where(relief, S - 0.08, S)
    valid = np.ones((n, n), bool)
    truth = phase.astype(int)
    def acc(pm):
        ok = (pm.labels >= 0) & ~relief
        return np.mean(pm.labels[ok] == truth[ok])
    pm0 = phase_map_by_contrast(S, valid, 0.03, relief=None, smooth_um=0.3)
    mask = relief_mask(relief.astype(float), 0.5, valid, 0.03, dilate_um=0.06)
    pm1 = phase_map_by_contrast(S, valid, 0.03, relief=mask, smooth_um=0.3)
    assert acc(pm0) < 0.75                                    # threshold grabs the relief, not the phases
    assert acc(pm1) > 0.95 and pm1.coverage > 0.9
    pm3 = phase_map_by_contrast(S, valid, 0.03, relief=None, smooth_um=0.3, n_phases=3)
    assert len(pm3.thresholds) == 2


def _phase_scene(k, drift=0.0, seed=0, n=400, step=0.3):
    """k brightness phases (bands, plus a small dark disk for k = 3) under unit pixel noise,
    with masked scratches; ``drift`` adds a linear brightness ramp across the field."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    truth = (np.sin((xx + yy) * 2 * np.pi / 260) > 0).astype(int) + 1 if k >= 2 else np.ones((n, n), int)
    if k >= 3:
        truth[(yy - 120) ** 2 + (xx - 280) ** 2 < 45 ** 2] = 0
    S = truth * step + drift * xx / n + rng.normal(0, 1, (n, n))
    relief = np.zeros((n, n), bool)
    for r0 in (60, 200, 330):
        relief[np.clip(r0 + (xx * 0.3).astype(int), 0, n - 1), xx] = True
    relief = ndi.binary_dilation(relief, iterations=3)
    S = S + np.where(relief, rng.choice([-4.0, 4.0], (n, n)), 0.0)
    return S, np.ones((n, n), bool), relief, truth


@pytest.mark.parametrize("k,drift", [(1, 0.0), (1, 0.6), (2, 0.0), (2, 0.2), (3, 0.0)])
def test_choose_n_phases_recovers_known_counts(k, drift):
    from corrai.composition.phases import choose_n_phases
    S, valid, relief, _ = _phase_scene(k, drift)
    r = choose_n_phases(S, valid, 0.05, relief=relief, smooth_um=0.6, k_max=4)
    assert r.n_phases == k, r.summary()
    assert len(r.table) == 4 and r.table[0]["passes"]


def test_auto_phase_map_with_relief_mask():
    """The weak-phase scene of the relief-mask test. With the relief masked, the automatic choice
    gives 2 phases and the right threshold. Without a mask the large, flat dark "inclusion" (9 % of
    the field) is a real domain: k = 2 is then inclusion vs rest, and k = 3 passes the tests but
    is not preferred by BIC (parsimony), so masking stays part of the recipe."""
    from corrai.composition.phases import phase_map_by_contrast, relief_mask
    rng = np.random.default_rng(0)
    n = 400
    yy, xx = np.mgrid[0:n, 0:n]
    phase = (xx + 0.5 * yy) % 200 < 100
    S = 1.0 + 0.005 * phase + rng.normal(0, 0.005, (n, n))
    relief = np.zeros((n, n), bool)
    relief[150:250, 50:200] = True
    for r in range(20, n, 60):
        relief[r:r + 3, :] = True
    S = np.where(relief, S - 0.08, S)
    valid = np.ones((n, n), bool)
    mask = relief_mask(relief.astype(float), 0.5, valid, 0.03, dilate_um=0.06)
    pm = phase_map_by_contrast(S, valid, 0.03, relief=mask, smooth_um=0.3, n_phases="auto")
    assert pm.info["n_phases"] == pm.info["n_phases_choice"].n_phases == 2
    ok = (pm.labels >= 0) & ~relief
    assert np.mean(pm.labels[ok] == phase[ok]) > 0.95
    un = phase_map_by_contrast(S, valid, 0.03, relief=None, smooth_um=0.3, n_phases="auto").info["n_phases_choice"]
    assert un.n_phases == 2 and un.table[2]["passes"]             # documented behaviour, see docstring
