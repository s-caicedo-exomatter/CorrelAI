"""Tests for the simulated measurement loop (corrai/workflow)."""
from pathlib import Path

import numpy as np
import pytest

from corrai.loaders.channel import Channel
from corrai.workflow import aim_box, crop_channel, crop_window

from .conftest import requires_data

REPO = Path(__file__).resolve().parents[1]


def _channel(nx=100, ny=80, x0=10.0, y0=-5.0, pitch=0.1) -> Channel:
    data = np.arange(nx * ny, dtype=np.float32).reshape(ny, nx)
    return Channel("c", "s", "f", "AFM_HEIGHT", data, "um", (x0, x0 + nx * pitch, y0, y0 + ny * pitch), Path("."))


def test_crop_window_and_channel_geometry():
    """A box in stage µm maps to the right pixels, and the crop keeps the stage extent."""
    ch = _channel()
    win, inside = crop_window(ch, [12.0, -4.0, 2.0, 1.5])         # x 12–14 µm, y −4 to −2.5 µm
    assert win == (10, 25, 20, 40) and inside == pytest.approx(1.0)
    cr = crop_channel(ch, win)
    assert cr.shape == (15, 20)
    assert cr.extent_um == pytest.approx((12.0, 14.0, -4.0, -2.5))
    assert cr.data[0, 0] == ch.data[10, 20]
    _, half = crop_window(ch, [19.0, -4.0, 2.0, 1.0])              # x 19–21 µm: half outside (map ends at 20)
    assert half == pytest.approx(0.5)


def test_aim_box_inverts_the_learned_offset():
    """With a learned stage offset, the requested stage box is shifted so the scan lands on target."""
    ref = _channel(nx=200, ny=200, x0=0.0, y0=0.0, pitch=0.1)
    C = np.array([[1.0, 0, 30.0], [0, 1.0, -20.0], [0, 0, 1]])     # truth = stage + (3.0, −2.0) µm
    box = aim_box([5.0, 5.0, 2.0, 2.0], C, ref)
    assert box == pytest.approx([2.0, 7.0, 2.0, 2.0])


@requires_data
def test_simulated_scan_is_registered_close_to_truth(data_root):
    """Brass EDS map cropped at the stage position: registration fixes most of the ~5 µm stage error."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from run_registration import CONFIGS

    from corrai.loaders.catalog import load_sample
    from corrai.registration.transforms import load_results
    from corrai.workflow import simulate_step

    reg_path = REPO / "report" / "registration" / "brass_main.json"
    if not reg_path.exists():
        pytest.skip("run scripts/run_registration.py first")
    fld = load_sample(data_root, "brass")["main"]
    reg = load_results(reg_path)
    ref = fld[fld.reference]
    x0, x1, y0, y1 = ref.extent_um
    ylo = min(y0, y1)
    x = simulate_step(fld, {"step": 1, "action": "EDS map", "members": [], "scan_box_um": [x0 + 2, ylo + 2, 24.0, 24.0]},
                      reg, CONFIGS["brass"])
    assert x.simulable and x.position_source == "registration", x.reason
    assert x.error_nominal_um > 3.0 and x.error_um < 2.0
    # a small, texture-poor EDS crop gives a weak match: the safeguard refuses it instead of guessing
    w = simulate_step(fld, {"step": 3, "action": "EDS map", "members": [], "scan_box_um": [x0 + 10, ylo + 3, 15.0, 15.0]},
                      reg, CONFIGS["brass"])
    assert w.simulable and w.T_used is None and w.error_um is None
    hr = simulate_step(fld, {"step": 2, "action": "high-resolution AFM", "members": [],
                             "scan_box_um": [x0 + 5, min(y0, y1) + 5, 3.0, 3.0], "suggested_pixel_um": 0.01},
                       reg, CONFIGS["brass"])
    assert not hr.simulable and hr.category == "needs finer pixels"


def test_eds_phase_map_and_map_score():
    """Two element maps give phase a / phase b / mixed; a crop over a boundary holds both phases."""
    from corrai.workflow.eds_maps import phase_map, score_map_phases
    a = np.zeros((60, 60), np.float32)
    a[:, 30:] = 1.0
    b = 1.0 - a
    ph = phase_map(a, b, pitch_um=0.06)
    assert (ph[:, :25] == 0).all() and (ph[:, 35:] == 1).all() and (ph[:, 29:31] == -1).any()
    cha, chb = _channel(60, 60), _channel(60, 60)
    cha.data[:], chb.data[:] = a, b
    sc = score_map_phases({"a": cha, "b": chb}, ("a", "b"), ("A", "B"))
    assert sc["both_phases"] and sc["A_fraction"] > 0.4 and sc["B_fraction"] > 0.4
    chb.data[:] = 0.0
    cha.data[:] = 1.0
    assert not score_map_phases({"a": cha, "b": chb}, ("a", "b"), ("A", "B"))["both_phases"]


@requires_data
def test_wire_eds_point_is_simulated_from_the_element_maps(data_root):
    """Wire: a point in the middle of a Cu-rich region lands in pure Cu, even with the ~1.7 µm stage offset."""
    from corrai.loaders.catalog import load_sample
    from corrai.registration.transforms import load_results
    from corrai.workflow.eds_maps import simulate_point

    reg_path = REPO / "report" / "registration" / "wire_wire10.json"
    if not reg_path.exists():
        pytest.skip("run scripts/run_registration.py first")
    fld = load_sample(data_root, "wire")["wire10"]
    reg = load_results(reg_path)
    # the first point of the wire plan: deepest point of the Cu matrix (2.3 µm from any filament)
    x = simulate_point(fld, {"step": 1, "action": "EDS point spectrum", "members": [],
                             "position_um": [-29.21, -36.78]}, reg, ("Nb", "Cu"))
    assert x.simulable and x.group == "EDS" and not x.aimed_with_correction
    assert 1.0 < x.aim_error_um < 2.5                       # stage coordinates only: lands ~1.7 µm off
    assert x.score["planned_spot"]["phase"] == "Cu" and x.score["outcome"] == "confirmed"


def test_se_relief_candidates_and_boundary_scan():
    """A dark spot inside a phase becomes an AFM candidate; two touching phases get one step scan."""
    from corrai.composition.se_relief import boundary_step_scans, se_relief_candidates
    from corrai.features.schema import Grid
    rng = np.random.default_rng(0)
    lab = np.zeros((300, 300), np.int32)
    lab[:, 150:] = 1
    img = np.where(lab == 1, 2.0, 1.0) + rng.normal(0, 0.02, lab.shape)
    yy, xx = np.ogrid[:300, :300]
    img[(yy - 80) ** 2 + (xx - 60) ** 2 < 36] -= 0.5          # dark spot in phase 0, far from the boundary
    g = Grid((300, 300), (0.06, 0.06), (0.0, 0.0), "t")
    feats, cl = se_relief_candidates(img, lab, g, prefix="t")
    assert feats and feats[0].kind == "se_dark_spot" and cl[80, 60] == 1
    assert abs(feats[0].centroid_px[0] - 80) < 2 and abs(feats[0].centroid_px[1] - 60) < 2
    assert feats[0].recommendations[0]["action"] == "AFM topography scan"
    steps = boundary_step_scans(lab, g, prefix="t", box_um=6.0)
    assert len(steps) == 1 and (steps[0].properties["phase_a"], steps[0].properties["phase_b"]) == (0, 1)
    x0, y0, w, h = steps[0].recommendations[0]["scan_box_um"]
    assert x0 < 150 * 0.06 < x0 + w                            # the box straddles the boundary


def test_afm_checks_phase_step_and_relief():
    from corrai.workflow.afm_checks import phase_step, relief_vs_texture, fit_phase_plane
    rng = np.random.default_rng(1)
    lab = np.zeros((200, 200), np.int32)
    lab[:, 100:] = 1
    yy, xx = np.mgrid[:200, :200]
    z = 0.001 * xx + 0.1 * (lab == 1) + rng.normal(0, 0.005, lab.shape)      # µm: plane + 100 nm step
    pit = (yy - 50) ** 2 + (xx - 40) ** 2 < 25
    z[pit] -= 0.08
    r = phase_step(z, lab, 0, 1, 0.06)
    assert r["measured"] and r["significant"] and abs(r["step_nm"] - 100) < 5
    res, _ = fit_phase_plane(z, lab)
    v = relief_vs_texture(res, pit, 0.06)
    assert v["measured"] and v["confirmed"] and v["relief_nm"] < -60
    flat = (yy - 150) ** 2 + (xx - 40) ** 2 < 25                              # same shape, no relief
    assert not relief_vs_texture(res, flat, 0.06, exclude=pit | flat)["confirmed"]
    assert not phase_step(z[:, :95], lab[:, :95], 0, 1, 0.06)["measured"]  # one phase only


@requires_data
def test_alignment_scan_first_per_instrument(data_root):
    """One coarse alignment scan per scanning instrument, at its current position, within its range."""
    from corrai.loaders.catalog import load_sample
    from corrai.workflow import alignment_steps, source_group

    fld = load_sample(data_root, "wire")["wire10"]
    plan = [{"step": 1, "action": "AFM topography scan", "members": ["x"], "scan_box_um": [0, 0, 3, 3]},
            {"step": 2, "action": "AFM topography scan", "members": ["y"], "scan_box_um": [5, 5, 3, 3]},
            {"step": 3, "action": "EDS map", "members": ["z"], "scan_box_um": [0, 0, 10, 10]}]
    al = alignment_steps(fld, plan, side_um=20.0)
    assert len(al) == 1 and al[0]["purpose"] == "alignment" and al[0]["members"] == []
    g = source_group(fld, "AFM topography scan")
    mov = fld[next(k for k in fld.channels if fld[k].modality == "AFM_HEIGHT" and "20um" in k)]
    x0, y0, w, h = al[0]["scan_box_um"]
    assert g == "AFM" and w <= 0.9 * min(mov.size_um) + 1e-9
    ex = mov.extent_um
    assert abs(x0 + w / 2 - (ex[0] + ex[1]) / 2) < 1e-6 and abs(y0 + h / 2 - (ex[2] + ex[3]) / 2) < 1e-6


@requires_data
def test_loop_runs_with_any_instrument(data_root):
    """A 'live' instrument (no ground truth, only the Instrument interface) goes through the same loop."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from run_registration import CONFIGS

    from corrai.loaders.catalog import load_sample
    from corrai.registration.transforms import load_results
    from corrai.workflow import Acquisition, NotAvailable, ReplayInstrument, simulate_step

    reg_path = REPO / "report" / "registration" / "brass_main.json"
    if not reg_path.exists():
        pytest.skip("run scripts/run_registration.py first")
    fld = load_sample(data_root, "brass")["main"]

    class LiveLike:                                # same members as a real adapter would have
        name = "EDS"

        def __init__(self):
            self._replay = ReplayInstrument(fld, "EDS")

        @property
        def pixel_um(self):
            return self._replay.pixel_um

        def acquire(self, box_um, pixel_um=None):
            return Acquisition(self._replay.acquire(box_um, pixel_um).channels)   # no window: no truth

    x0, _, y0, y1 = fld[fld.reference].extent_um
    step = {"step": 1, "action": "EDS map", "members": [], "scan_box_um": [x0 + 2, min(y0, y1) + 2, 24.0, 24.0]}
    x = simulate_step(fld, step, load_results(reg_path), CONFIGS["brass"], instrument=LiveLike())
    assert x.simulable and x.registration is not None and x.position_source == "registration"
    assert x.error_um is None                      # live: nothing to compare with
    with pytest.raises(NotAvailable):
        ReplayInstrument(fld, "EDS").acquire([0.0, 0.0, 5.0, 5.0])


def _shared_frame_field(separate_eds: bool = False):
    """SE reference and Nb/Cu EDS maps: Nb on the left half, Cu on the right. With ``separate_eds`` the
    EDS maps get their own (slightly larger) frame, as on wire10; otherwise they share the SE frame."""
    from corrai.loaders.channel import Field
    n, pitch = 60, 0.5
    ext = (0.0, n * pitch, 0.0, n * pitch)
    eds_ext = (-1.0, n * pitch + 1.0, -1.0, n * pitch + 1.0) if separate_eds else ext
    nb = np.zeros((n, n), np.float32)
    nb[:, : n // 2] = 1.0
    fld = Field("f", "wire", "se")
    fld.channels["se"] = Channel("se", "wire", "f", "SE", np.random.default_rng(0).random((n, n), dtype=np.float32),
                                 "a.u.", ext, Path("."))
    for el, d in (("Nb", nb), ("Cu", 1.0 - nb)):
        k = f"eds_{el}_30um_60px"
        fld.channels[k] = Channel(k, "wire", "f", "EDS_MAP", d, "a.u.", eds_ext, Path("."))
    return fld


def test_shared_frame_eds_map_is_cut_out_without_registration():
    """EDS maps stored in the survey frame (wire11): the box is cut out at its pixels, not registered."""
    from corrai.registration.pipeline import RegConfig
    from corrai.workflow import is_shared_frame, simulate_step, source_group
    fld = _shared_frame_field()
    assert source_group(fld, "EDS map") == "EDS" and is_shared_frame(fld, "EDS")
    x = simulate_step(fld, {"step": 1, "action": "EDS map", "members": [], "scan_box_um": [10.0, 5.0, 10.0, 10.0]},
                      {}, RegConfig())
    assert x.simulable and x.shared_frame and x.group == "EDS" and x.registration is None
    assert x.crop_px == (10, 30, 20, 40)                       # rows y 5–15 µm, cols x 10–20 µm at 0.5 µm
    assert np.allclose(x.T_used, [[1, 0, 20], [0, 1, 10], [0, 0, 1]])
    assert x.error_um is None and x.aim_error_um is None
    assert set(x.crops) == {"eds_Nb_30um_60px", "eds_Cu_30um_60px"}


def test_shared_frame_eds_point_lands_where_aimed():
    from corrai.workflow.eds_maps import element_keys, simulate_point
    fld = _shared_frame_field()
    assert element_keys(fld, "EDS", ("Nb", "Cu")) == ("eds_Nb_30um_60px", "eds_Cu_30um_60px")
    x = simulate_point(fld, {"step": 2, "action": "EDS point spectrum", "members": [], "position_um": [5.0, 15.0]},
                       {}, ("Nb", "Cu"))
    assert x.simulable and x.shared_frame and x.aim_error_um == pytest.approx(0.0)
    assert x.score["measured_spot"]["phase"] == "Nb" and x.score["outcome"] == "confirmed"


def test_separate_eds_frame_is_not_treated_as_shared():
    from corrai.workflow import is_shared_frame, source_group
    fld = _shared_frame_field(separate_eds=True)
    assert source_group(fld, "EDS map") == "EDS" and not is_shared_frame(fld, "EDS")


def test_kmeans_reference_scores_maps_and_points():
    """k-means reference on the element maps: three blocks -> three phases; a box over two blocks is
    two-phase, a point inside one block is pure."""
    from corrai.workflow.eds_maps import kmeans_reference, score_map_reference, simulate_point
    from corrai.loaders.channel import Field
    n, pitch = 60, 0.5
    ext = (0.0, n * pitch, 0.0, n * pitch)
    third = np.zeros((n, n), np.int8)
    third[:, 20:40], third[:, 40:] = 1, 2
    fld = Field("f", "wire", "se")
    fld.channels["se"] = Channel("se", "wire", "f", "SE", np.zeros((n, n), np.float32), "a.u.", ext, Path("."))
    for i, el in enumerate(("Nb", "Cu", "Si")):
        k = f"eds_{el}_30um_60px"
        fld.channels[k] = Channel(k, "wire", "f", "EDS_MAP", (third == i).astype(np.float32), "a.u.", ext, Path("."))
    ref = kmeans_reference(fld, "EDS", k=3)
    assert ref is not None and sorted(nm.split("+")[0] for nm in ref.names) == ["Cu", "Nb", "Si"]
    assert score_map_reference((0, 20, 10, 30), ref)["both_phases"]          # cols 10–30: Nb and Cu blocks
    assert not score_map_reference((0, 20, 45, 58), ref)["both_phases"]      # inside the Si block
    x = simulate_point(fld, {"step": 1, "action": "EDS point spectrum", "members": [], "position_um": [25.0, 10.0]},
                       {}, ("Nb", "Cu"), reference=ref)
    assert x.score["measured_spot"]["phase"].startswith("Si") and x.score["outcome"] == "confirmed"
