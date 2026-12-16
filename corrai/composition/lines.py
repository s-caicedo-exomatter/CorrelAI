"""Characteristic X-ray line energies (eV) for the elements relevant to the three samples.

Values are standard tabulated energies (Kα1 / Lα1 / Mα), rounded to 1 eV; enough for
choosing integration windows at the ~130 eV resolution of an SDD detector, not for
fine peak-shape work.

Overlaps worth knowing at EDS resolution (≲ 150 eV apart):
* Ta Mα (1710) vs Si Kα (1740)
* Cu Lα (930) vs Zn Lα (1012) vs Ne Kα (849)
* Cu Kβ (8905) sits just above Zn Kα (8639); Ta Lα (8146) sits on Cu Kα (8048)
* Sc Kα (4091) vs Xe Lα (4110) vs Sn Lβ1 (3663) region
"""
from __future__ import annotations

import numpy as np

#: element -> {line name: energy in eV}
LINES: dict[str, dict[str, float]] = {
    "C": {"Ka": 277},
    "N": {"Ka": 392},
    "O": {"Ka": 525},
    "Ne": {"Ka": 849},
    "Mg": {"Ka": 1254},
    "Al": {"Ka": 1487},
    "Si": {"Ka": 1740},
    "Sc": {"Ka": 4091},
    "Fe": {"Ka": 6404, "Kb": 7058, "La": 705},
    "Co": {"Ka": 6930, "Kb": 7649, "La": 776},
    "Ni": {"Ka": 7478, "Kb": 8265, "La": 851},
    "Cu": {"Ka": 8048, "Kb": 8905, "La": 930},
    "Zn": {"Ka": 8639, "Kb": 9572, "La": 1012},
    "Nb": {"Ka": 16615, "La": 2166, "Lb": 2257},
    "Rh": {"Ka": 20216, "La": 2697},
    "Sn": {"Ka": 25271, "La": 3444, "Lb": 3663},
    "Xe": {"La": 4110},
    "Ta": {"La": 8146, "Ma": 1710},
}


def line_energy(element: str, line: str = "auto", beam_kV: float = 15.0) -> tuple[str, float]:
    """``(line, energy_eV)`` for an element.

    ``line="auto"`` picks the Kα line if it can be excited well (energy below
    ~ beam/1.5, i.e. overvoltage ≳ 1.5 on the absorption edge, approximated by the
    line energy) and otherwise the Lα (or Mα) line. At 15 kV this gives Cu Kα, Zn Kα,
    Nb Lα, Sn Lα and Ta Mα.
    """
    lines = LINES[element]
    if line != "auto":
        return line, float(lines[line])
    if "Ka" in lines and lines["Ka"] < beam_kV * 1000 / 1.5:
        return "Ka", float(lines["Ka"])
    for cand in ("La", "Ma"):
        if cand in lines:
            return cand, float(lines[cand])
    return "Ka", float(lines["Ka"])


def fwhm_eV(energy_eV: float, fwhm_mn_ka: float = 130.0) -> float:
    """Approximate SDD peak FWHM at ``energy_eV`` (Fiori model, scaled to FWHM at Mn Kα)."""
    e_mn = 5895.0
    fano_term = 2.5 * 0.12 * 3.76  # 2.5·F·ε  (F ≈ 0.12, ε = 3.76 eV per e-h pair in Si)
    noise2 = fwhm_mn_ka ** 2 - fano_term * e_mn
    return float(np.sqrt(max(noise2, 0.0) + fano_term * energy_eV))


def identify(energy_eV: float, tol_eV: float | None = None, elements=None) -> list[tuple[str, str, float]]:
    """Lines within ``tol_eV`` of a peak energy, nearest first: ``[(element, line, ΔE), ...]``.

    ``tol_eV`` defaults to one FWHM at that energy.
    """
    tol = fwhm_eV(energy_eV) if tol_eV is None else tol_eV
    out = []
    for el, lines in LINES.items():
        if elements is not None and el not in elements:
            continue
        for name, e in lines.items():
            if abs(e - energy_eV) <= tol:
                out.append((el, name, float(e - energy_eV)))
    return sorted(out, key=lambda t: abs(t[2]))
