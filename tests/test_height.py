"""Tests for BSD→height, calibration and uncertainty propagation."""
import numpy as np
import pytest

from corrai.height_from_bsd.calibrate import fit_slope_calibration
from corrai.height_from_bsd.integrate import frankot_chellappa, remove_plane
from corrai.uncertainty.noise import fit_noise_model, immerkaer_sigma
from corrai.uncertainty.propagate import difference_signal_variance, monte_carlo_sigma


def _surface(h=160, w=200, d=0.05):
    yy, xx = np.mgrid[0:h, 0:w] * d
    return 0.3 * np.exp(-((xx - 5) ** 2 + (yy - 4) ** 2) / 2) + 0.05 * np.sin(2 * xx) + 0.02 * xx


def test_integration_recovers_surface():
    z = _surface()
    q, p = np.gradient(z, 0.05, 0.05)
    zr = frankot_chellappa(p, q, 0.05, 0.05)
    err = remove_plane(zr) - remove_plane(z)
    assert np.sqrt(np.mean(err ** 2)) < 0.05 * z.std()


def test_integration_rejects_nan():
    with pytest.raises(ValueError):
        frankot_chellappa(np.full((4, 4), np.nan), np.zeros((4, 4)))


def test_integrator_is_linear():
    rng = np.random.default_rng(0)
    p1, q1, p2, q2 = (rng.normal(size=(40, 50)) for _ in range(4))
    a = frankot_chellappa(p1 + 2 * p2, q1 + 2 * q2)
    b = frankot_chellappa(p1, q1) + 2 * frankot_chellappa(p2, q2)
    assert np.allclose(a, b, atol=1e-4)


def test_calibration_recovers_gain_matrix():
    rng = np.random.default_rng(1)
    dx = rng.normal(size=(200, 200)).astype(np.float32)
    dy = rng.normal(size=(200, 200)).astype(np.float32)
    G = np.array([[0.8, 0.1], [-0.05, -1.2]])
    gx = G[0, 0] * dx + G[0, 1] * dy + 0.02 + 0.01 * rng.normal(size=dx.shape)
    gy = G[1, 0] * dx + G[1, 1] * dy - 0.03 + 0.01 * rng.normal(size=dx.shape)
    cal = fit_slope_calibration(dx, dy, gx, gy, np.ones_like(dx, bool), n_boot=20)
    assert np.allclose(cal.G, G, atol=0.01) and np.allclose(cal.c, [0.02, -0.03], atol=0.01)
    assert cal.boot_G.std(0).max() < 0.01


def test_immerkaer_matches_known_noise():
    rng = np.random.default_rng(2)
    base = np.tile(np.linspace(0, 1, 300, dtype=np.float32), (300, 1))
    img = base + rng.normal(scale=0.05, size=base.shape).astype(np.float32)
    assert immerkaer_sigma(img) == pytest.approx(0.05, rel=0.08)
    nm = fit_noise_model(img)
    assert nm.global_sigma == pytest.approx(0.05, rel=0.15)


def test_delta_method_matches_monte_carlo():
    rng = np.random.default_rng(3)
    q = {k: np.full((64, 64), v, np.float32) for k, v in zip(("NE", "NW", "SE", "SW"), (0.5, 0.4, 0.45, 0.35))}
    sig = {k: np.full((64, 64), 0.02, np.float32) for k in q}
    vdx, _ = difference_signal_variance(q, sig)
    draws = []
    for _ in range(400):
        pq = {k: q[k] + rng.normal(scale=0.02, size=q[k].shape) for k in q}
        S = sum(pq.values())
        draws.append(((pq["NE"] + pq["SE"]) - (pq["NW"] + pq["SW"])) / S)
    assert np.var(np.array(draws), axis=0).mean() == pytest.approx(vdx.mean(), rel=0.1)


def test_monte_carlo_sigma_scales_with_noise():
    integ = lambda p, q: frankot_chellappa(p, q)
    s1 = np.full((48, 48), 0.01, np.float32)
    draw = lambda s: (lambda rng: (rng.normal(size=s.shape) * s, rng.normal(size=s.shape) * s))
    a = monte_carlo_sigma(integ, {"noise": draw(s1)}, n=16, seed=0)
    b = monte_carlo_sigma(integ, {"noise": draw(2 * s1)}, n=16, seed=0)
    assert np.allclose(b["sigma_noise"], 2 * a["sigma_noise"], rtol=1e-4)
    assert np.allclose(a["sigma_total"], a["sigma_noise"])


def test_sfs_gain_plane_fit_recovers_gain():
    from corrai.height_from_bsd.sfs_calibration import _fit_gain_plane
    rng = np.random.default_rng(4)
    z = _surface().astype(np.float32)
    yy, xx = np.indices(z.shape)
    z_afm = 2.5 * z + 0.1 + 0.3 * xx / z.shape[1] - 0.2 * yy / z.shape[0] + 0.002 * rng.normal(size=z.shape)
    g, a, b, c = _fit_gain_plane(z_afm, z, np.ones_like(z, bool))
    assert g == pytest.approx(2.5, rel=0.01) and b == pytest.approx(0.3, abs=0.01)
