"""Propagate uncertainty through the BSD slope → height chain.

* :func:`difference_signal_variance` – first-order (delta-method) variance of
  the normalised quadrant differences from per-quadrant noise. Used as a fast
  per-pixel slope-noise map and to cross-check the Monte Carlo.
* :func:`monte_carlo_sigma` – per-pixel height σ by pushing random draws
  (detector noise, calibration parameters) through the *global* integration
  operator. Integration couples all pixels, so there is no cheap closed form
  for the per-pixel variance; Monte Carlo with a fixed seed is exact in
  expectation and deterministic.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Sampler = Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]]


def difference_signal_variance(q: dict[str, np.ndarray], sig: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Variance of ``Dx = ((NE+SE)-(NW+SW))/S`` and ``Dy = ((NE+NW)-(SE+SW))/S``.

    With ``A`` the sum of the positive quadrants and ``B`` of the negative
    ones, ``∂D/∂S_i = 2B/S²`` for i ∈ A and ``-2A/S²`` for i ∈ B.
    """
    tot = sum(q[k] for k in ("NE", "NW", "SE", "SW"))
    t2 = np.maximum(tot, 1e-12) ** 2
    out = []
    for pos, neg in ((("NE", "SE"), ("NW", "SW")), (("NE", "NW"), ("SE", "SW"))):
        A = sum(q[k] for k in pos)
        B = sum(q[k] for k in neg)
        v = sum((2 * B / t2) ** 2 * sig[k] ** 2 for k in pos) + sum((2 * A / t2) ** 2 * sig[k] ** 2 for k in neg)
        out.append(v.astype(np.float32))
    return out[0], out[1]


def monte_carlo_sigma(integrate: Callable[[np.ndarray, np.ndarray], np.ndarray],
                      samplers: dict[str, Sampler], n: int = 24, seed: int = 0,
                      postprocess: Callable[[np.ndarray], np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Per-pixel height σ for each named source of slope perturbation.

    Each sampler returns a slope perturbation ``(dp, dq)`` (µm/µm). Because
    the integrator is linear, integrating the perturbation alone gives the
    height perturbation. ``postprocess`` (e.g. plane removal) is applied to
    each realisation so σ refers to the same height definition as the result.
    Returns ``{"sigma_<name>": ..., "sigma_total": ...}``.
    """
    rng = np.random.default_rng(seed)
    pp = postprocess or (lambda z: z)
    out: dict[str, np.ndarray] = {}
    total = None
    for name, draw in samplers.items():
        acc = None
        for _ in range(n):
            dp, dq = draw(rng)
            z = pp(integrate(dp, dq)).astype(np.float64)
            acc = z * z if acc is None else acc + z * z
        s2 = acc / n
        out[f"sigma_{name}"] = np.sqrt(s2).astype(np.float32)
        total = s2 if total is None else total + s2
    out["sigma_total"] = np.sqrt(total).astype(np.float32) if total is not None else None
    return out
