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


# ------------------------------------------------------------------ pipeline

def test_relief_scores_perfect_and_flat_only():
    from corrai.composition.bsd_classifier import ReliefLabels, relief_scores
    lab = np.array([[0, 1, 2, -1]], np.int8)
    rl = ReliefLabels(lab, np.zeros(lab.shape), 1.0, np.ones(lab.shape, bool))
    perfect = np.eye(3)[np.clip(lab, 0, 2)].astype(float)
    s = relief_scores(perfect, rl)
    assert s["balanced_accuracy"] == 1.0 and s["relief_found"] == 1.0 and s["flat_kept"] == 1.0
    flat = np.zeros(lab.shape + (3,)); flat[..., 0] = 1
    s = relief_scores(flat, rl)
    assert abs(s["balanced_accuracy"] - 1 / 3) < 1e-9 and s["relief_found"] == 0.0


def test_phase_stage_scores_against_reference():
    from types import SimpleNamespace
    from corrai.composition.pipeline import CompositionConfig, phase_stage
    S, valid, relief, truth3 = _phase_scene(2)
    # reference: 1 = darker phase, 0 = brighter (as for brass Cu-rich / Zn-rich)
    truth = np.where(truth3 == 1, 1, 0)
    P = relief.astype(float)                              # a perfect relief detector
    cfg = CompositionConfig(phase_scales_um=(0.6,))
    m, arr = phase_stage(SimpleNamespace(total=S, valid=valid), 0.05, P, cfg, truth=truth,
                         afm_area=np.ones_like(valid), afm_relief=relief)
    for nm in ("no mask", "relief model"):
        assert m[nm]["n_phases"] == 2
        assert m[nm]["scores_vs_reference"]["AFM area, far from relief"] > 0.95
    assert m["relief model"]["masked_fraction"] > 0.05 and arr["relief model"].relief.any()


@requires_data
def test_afm_pair_finds_trace_and_retrace(data_root):
    from corrai.composition.pipeline import afm_pair
    from corrai.loaders import load_sample
    assert afm_pair(load_sample(data_root, "brass").fields["main"]) == ("afm_height_trace_processed", "afm_height_retrace_processed")
    pol = load_sample(data_root, "polymer").fields
    assert afm_pair(pol["fine"]) == ("afm_topography_trace_processed", "afm_topography_retrace_processed")
    assert afm_pair(pol["broad"]) == ("afm_topography_trace", "afm_topography_retrace")
    assert afm_pair(load_sample(data_root, "wire").fields["wire10"]) is None      # retrace only


def test_composition_features_feed_the_feature_tools():
    """Compositional objects and phase regions become Feature records that the topography-side
    tools (query, measurement_plan) accept, and survive a JSON round trip."""
    import json
    from corrai.composition.bsd_contrast import analyse_bsd_contrast
    from corrai.composition.features import feature_from_dict, object_features, phase_features
    from corrai.features.recommend import measurement_plan, query
    from corrai.features.schema import Grid
    fld, disk = _quadrant_field()
    _, ob = analyse_bsd_contrast(fld, smooth_px=2.0)
    grid = Grid((200, 200), (0.1, 0.1), (0.0, 0.0), "syn")
    P = np.zeros((200, 200, 3)); P[..., 0] = 1                    # classifier: all flat
    feats = object_features(ob, grid, prefix="syn", p_relief=P, eds_resolution_um=0.9)
    bright = [f for f in feats if f.kind == "compositional_bright"]
    assert len(bright) >= 1
    f = min(bright, key=lambda f: (f.centroid_px[0] - 100) ** 2 + (f.centroid_px[1] - 60) ** 2)
    assert abs(f.centroid_px[1] - 60) < 3 and f.source == "composition" and f.confidence > 0.5
    assert f.evidence["relief_classifier"]["verdict"].startswith("flat")
    # AFM / EDS are evidence only: the recommendations do not change when they are given
    afm_area = np.ones((200, 200), bool)
    eds = {"eds_X": np.random.default_rng(0).normal(size=(200, 200))}
    with_ref = object_features(ob, grid, prefix="syn", p_relief=P, eds_resolution_um=0.9, afm_area=afm_area, eds_maps=eds)
    assert [g.recommendations for g in with_ref] == [g.recommendations for g in feats]
    assert all("afm" in g.evidence and "eds_X" in g.evidence for g in with_ref)
    assert not any("afm" in g.evidence for g in feats)
    # no topographic object is converted (the bump at col 140)
    assert not any(abs(g.centroid_px[1] - 140) < 8 and abs(g.centroid_px[0] - 100) < 8 for g in feats)
    # phase regions: two halves
    labels = np.zeros((200, 200), np.int8); labels[:, 100:] = 1
    S = np.where(labels == 1, 1.01, 1.0)
    ph = phase_features(labels, S, grid, prefix="syn", n_phases=2, separation_D=4.0, map_box_um=6.0)
    assert sorted(p.properties["phase_index"] for p in ph) == [0, 1] and all(p.kind == "phase" for p in ph)
    recs = [r for p in ph for r in p.recommendations]
    points = [r for r in recs if r["action"] == "EDS point spectrum"]
    maps = [r for r in recs if r["action"] == "EDS map"]
    assert len(points) == 2 and len(maps) == 1                              # one point per phase, one boundary map
    x0, _, side, _ = maps[0]["scan_box_um"]
    assert x0 < 10.0 < x0 + side                                            # the map straddles the boundary (col 100 = 10 µm)
    assert all(abs(r["position_um"][0] - 10.0) > 3 for r in points)         # points deep inside each phase
    allf = feats + ph
    back = [feature_from_dict(json.loads(json.dumps(x.to_dict()))) for x in allf]
    assert [b.id for b in back] == [x.id for x in allf]
    assert query(back, kind="phase", top=5) and measurement_plan(back)
    assert phase_features(labels, S, grid, prefix="syn", n_phases=1, separation_D=0.0) == []


def test_composition_recommendations_points_maps_clusters():
    """Isolated small objects → point spectrum, large → map, a tight group → one map for the group."""
    from types import SimpleNamespace
    from corrai.composition.features import object_features
    from corrai.features.schema import Grid
    labels = np.zeros((300, 300), np.int32)
    rows = []

    def add(lab, r, c, rad):
        yy, xx = np.mgrid[:300, :300]
        labels[(yy - r) ** 2 + (xx - c) ** 2 <= rad ** 2] = lab
        rows.append({"label": lab, "class": "compositional", "S_rel": -0.03, "S_contrast": -8.0, "d_peak": 1.0,
                     "dipole": 0.1, "relief_detected": False})
    add(1, 40, 40, 2)                      # isolated, 0.4 µm → point
    add(2, 40, 250, 8)                     # 1.6 µm → map, and it takes in object 3, 4 µm away
    add(3, 80, 250, 2)
    for i, c in enumerate((150, 160, 170, 180)):
        add(10 + i, 220, c, 2)             # four small objects 1 µm apart → one group map
    ob = SimpleNamespace(labels=labels, table=rows)
    grid = Grid((300, 300), (0.1, 0.1), (0.0, 0.0), "syn")
    feats = object_features(ob, grid, prefix="syn", eds_resolution_um=0.9, cluster_um=5.0, cluster_min=3)
    by = {f.properties["bsd_object_label"]: f for f in feats}
    assert [r["action"] for r in by[1].recommendations] == ["EDS point spectrum"]
    assert [r["action"] for r in by[2].recommendations] == ["EDS map"] and by[3].recommendations == []
    assert by[3].properties["eds_group"] == by[2].id
    group = [by[k] for k in (10, 11, 12, 13)]
    recs = [r for f in group for r in f.recommendations]
    assert len(recs) == 1 and recs[0]["action"] == "EDS map" and recs[0]["why"].startswith("4 compositional objects")
    assert all(f.properties["eds_group_size"] == 4 for f in group)


def test_composition_group_maps_are_capped():
    """A chain of objects longer than max_map_um is split into maps that each fit in the cap."""
    from types import SimpleNamespace
    from corrai.composition.features import object_features
    from corrai.features.schema import Grid
    labels = np.zeros((100, 600), np.int32)
    yy, xx = np.mgrid[:100, :600]
    rows = []
    for i, c in enumerate(range(20, 590, 20)):        # 29 objects, 2 µm apart, a 57 µm chain
        labels[(yy - 50) ** 2 + (xx - c) ** 2 <= 4] = i + 1
        rows.append({"label": i + 1, "class": "compositional", "S_rel": 0.03, "S_contrast": 8.0, "d_peak": 1.0,
                     "dipole": 0.1, "relief_detected": False})
    grid = Grid((100, 600), (0.1, 0.1), (0.0, 0.0), "syn")
    feats = object_features(SimpleNamespace(labels=labels, table=rows), grid, prefix="syn",
                            cluster_um=5.0, cluster_min=3, max_map_um=20.0)
    maps = [r for f in feats for r in f.recommendations if r["action"] == "EDS map"]
    assert len(maps) >= 3 and all(r["scan_box_um"][2] <= 20.0 + 1e-9 for r in maps)
    covered = sum(f.properties.get("eds_group_size", 0) > 0 for f in feats)
    points = sum(r["action"] == "EDS point spectrum" for f in feats for r in f.recommendations)
    assert covered + points == len(feats)                 # every object is measured once


def test_points_inside_maps_keep_contrast_representatives():
    """Points inside any EDS map are dropped unless their BSD contrast differs by ≥ 2σ from the points
    kept so far, in any map; points outside every map stay."""
    import importlib.util
    from pathlib import Path
    from corrai.features.schema import Feature
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_features.py"
    spec = importlib.util.spec_from_file_location("run_features_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def feat(i, z, kind="pit"):
        return Feature(id=i, kind=kind, source="t", centroid_px=(0, 0), centroid_um=(0, 0), bbox_px=(0, 0, 1, 1),
                       area_um2=1.0, evidence={"bsd_composition": {"zscore_vs_ring": z}})
    zs = {"a": -5.0, "b": -4.5, "c": -2.5, "d": 3.0, "e": -4.8, "out": -4.0}
    feats = {k: feat(k, v) for k, v in zs.items()}
    feats["ph"] = Feature(id="ph", kind="phase", source="t", centroid_px=(0, 0), centroid_um=(0, 0), bbox_px=(0, 0, 1, 1), area_um2=1.0)
    plan = [{"action": "EDS map", "priority": 1.0, "scan_box_um": [0, 0, 10, 10], "members": ["M"]},
            {"action": "EDS map", "priority": 0.8, "scan_box_um": [20, 20, 10, 10], "members": ["N"]}]
    for k, xy in (("a", (1, 1)), ("b", (2, 2)), ("c", (3, 3)), ("d", (4, 4)), ("e", (25, 25)), ("out", (50, 50)), ("ph", (5, 5))):
        plan.append({"action": "EDS point spectrum", "priority": 0.5, "position_um": list(xy), "members": [k]})
    out = mod.points_inside_maps(plan, feats, min_contrast_diff=2.0)
    kept = {p["members"][0] for p in out if p["action"] == "EDS point spectrum"}
    # b (same map) and e (other map) are within 2σ of a; c, d differ enough; out is not in a map
    assert kept == {"a", "c", "d", "out", "ph"}       # the phase point is always kept
    maps = {p["members"][0]: p for p in out if p["action"] == "EDS map"}
    assert maps["M"]["covers"] == ["b"] and maps["N"]["covers"] == ["e"]
    assert sorted(next(p for p in out if p["members"] == ["a"])["represents"]) == ["b", "e"]
    assert [p["step"] for p in out] == list(range(1, len(out) + 1))


def test_se_features_shape_names_and_edges():
    """SE features: one per family and scale, NaN outside valid, gradient peaks on a step edge."""
    from corrai.composition.se_features import SE_FEATURE_GROUP, se_features, select_by_family, stack_features
    se = np.full((80, 80), 100.0); se[:, 40:] = 120.0                 # vertical step edge at col 40
    valid = np.ones_like(se, bool); valid[:5] = False
    F, names = se_features(se, valid, pitch_um=0.04, scales_um=(0.08, 0.16))
    assert F.shape == (80, 80, len(SE_FEATURE_GROUP) * 2) and len(names) == F.shape[-1]
    assert np.isnan(F[:5]).all() and np.isfinite(F[5:]).all()
    g = F[40, :, names.index("|gradE|@0.08")]
    assert abs(int(np.argmax(g)) - 39.5) <= 1.5                       # edge found
    assert F[40, 39, names.index("gx@0.08")] > 0                       # brighter to the right
    G, gn = stack_features((F, names), (F[..., :2], ["S@0.08", "d1@0.08"]))
    assert G.shape[-1] == F.shape[-1] + 2 and select_by_family(gn, ["S", "d1"]) == [len(names), len(names) + 1]


def test_relief_feature_sets_option():
    """The pipeline's relief classifier accepts BSD-only, SE-only and BSD+SE inputs."""
    import pytest
    from corrai.composition.bsd_contrast import bsd_contrast
    from corrai.composition.pipeline import RELIEF_FEATURE_SETS, CompositionConfig, relief_features
    fld, _ = _quadrant_field()
    bc = bsd_contrast(fld, 2.0)
    se = np.random.default_rng(0).normal(100, 1, bc.total.shape)
    n = {w: len(relief_features(bc, se, 0.1, w)[1]) for w in RELIEF_FEATURE_SETS}
    assert n["bsd+se"] == n["bsd"] + n["se"] and CompositionConfig().relief_features == "bsd"
    with pytest.raises(ValueError):
        relief_features(bc, None, 0.1, "se")
    with pytest.raises(ValueError):
        relief_features(bc, se, 0.1, "sem")


def test_relief_features_from_material():
    """Default BSD-only; a described material picks BSD+SE (metal) or BSD-only; an explicit choice wins."""
    import pytest
    from corrai.composition.pipeline import RELIEF_FEATURES_BY_MATERIAL, relief_features_for
    from corrai.features.recommend import MATERIALS
    assert set(RELIEF_FEATURES_BY_MATERIAL) == set(MATERIALS)
    assert relief_features_for(None) == "bsd"
    assert relief_features_for("metal") == "bsd+se" and relief_features_for("polymer") == "bsd"
    assert relief_features_for("metal", "bsd") == "bsd" and relief_features_for(None, "se") == "se"
    with pytest.raises(ValueError):
        relief_features_for("ceramic")


def test_se_only_phases_and_plan():
    """SE-only methods find a smooth bright disk in a rough darker matrix and plan EDS from it."""
    from corrai.composition.se_only import SE_ONLY_METHODS, se_eds_plan, se_phases
    from corrai.features.schema import Grid
    rng = np.random.default_rng(0)
    H = W = 300
    yy, xx = np.mgrid[:H, :W]
    disk = (yy - 150) ** 2 + (xx - 150) ** 2 < 80 ** 2
    se = np.where(disk, 1.1 + 0.02 * rng.normal(size=(H, W)), 0.85 + 0.15 * rng.normal(size=(H, W))).astype(np.float32)
    grid = Grid((H, W), (0.06, 0.06), (0.0, 0.0), "synthetic")
    valid = np.ones((H, W), bool)
    for m in ("contrast", "watershed"):
        assert m in SE_ONLY_METHODS
        ph = se_phases(m, se, valid, grid)
        assert ph.n_phases == 2, m
        assert np.mean((ph.labels == 1) == disk) > 0.95, m
        plan = se_eds_plan(ph, grid, prefix="t")
        acts = [r["action"] for f in plan["phases"] for r in f.recommendations]
        assert acts.count("EDS point spectrum") == 2 and acts.count("EDS map") == 1, m
        assert all("BSD" not in r["why"] for f in plan["phases"] for r in f.recommendations)
    # texture: disk and matrix separate, but the boundary band may come out as an extra phase
    ph = se_phases("texture", se, valid, grid)
    assert ph.n_phases >= 2 and np.mean(ph.labels[disk] > 0) > 0.95 and np.mean(ph.labels[~disk] == 0) > 0.8


def test_se_only_config():
    """Fields without BSD use texture+split by default; an unknown method is rejected."""
    import pytest
    from types import SimpleNamespace
    from corrai.composition.pipeline import CompositionConfig, se_only_stage
    from corrai.composition.se_only import SE_ONLY_METHODS
    assert CompositionConfig().se_only_method == "texture+split" in SE_ONLY_METHODS
    from corrai.composition.pipeline import BSD_MODALITIES
    assert set(BSD_MODALITIES) == {"BSD_Q", "BSD_COMP", "BSD_HEIGHT"}
    with pytest.raises(ValueError):
        se_only_stage("x", "y", SimpleNamespace(), CompositionConfig(se_only_method="kmeans"))


def test_build_composition_features_from_se_and_bsd_only():
    """Planning version: BSD objects and phases with EDS recommendations, no classifier, no references."""
    from corrai.composition.features import build_composition_features
    from corrai.loaders.channel import Channel
    fld, _ = _quadrant_field()
    se = fld["bsd_composition"].data
    fld.channels["se"] = Channel("se", "syn", "f", "SE", se, "a.u.", (0, 20, 0, 20), None)
    cf = build_composition_features(fld, "syn", "f")
    assert cf.source == "bsd" and cf.phase_labels.shape == se.shape
    objs = [f for f in cf.feats if f.kind.startswith("compositional")]
    assert objs and all(f.recommendations for f in objs)
    assert cf.params["relief_classifier"] is False
    for f in cf.feats:
        assert "p_relief" not in f.properties
        assert not {"afm", "relief_classifier"} & set(f.evidence)
        assert not any(k.startswith("eds") for k in f.evidence)


@requires_data
def test_build_composition_features_ignores_afm_and_eds(data_root):
    """The same features from the full field and from its SE/BSD channels only."""
    from corrai.composition.features import build_composition_features
    from corrai.loaders import load_sample
    from corrai.loaders.channel import Field
    full = load_sample(data_root, "brass").fields["main"]
    keep = {"SE", "BSD_Q", "BSD_COMP", "BSD_HEIGHT"}
    fast = Field(full.name, full.sample, full.reference,
                 channels={k: c for k, c in full.channels.items() if c.modality in keep})
    a = build_composition_features(full, "brass", "main")
    b = build_composition_features(fast, "brass", "main")
    assert [f.to_dict() for f in a.feats] == [f.to_dict() for f in b.feats]
    assert a.params["phases"]["n_phases"] >= 2
    assert sum(r["action"] == "EDS map" for f in b.feats for r in f.recommendations) >= 1
