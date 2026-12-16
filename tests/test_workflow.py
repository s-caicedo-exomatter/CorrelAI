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
