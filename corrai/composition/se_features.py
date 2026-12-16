"""Per-pixel SE features for the relief classifier (same layout as :func:`.bsd_classifier.bsd_features`).

Why SE: the secondary-electron yield depends mainly on the local surface tilt and rises at edges,
and only weakly on atomic number, so SE carries relief that the BSD sum mixes with composition.
With an Everhart–Thornley detector on one side the slope facing the detector is brighter, so the
signed gradient also carries slope direction (like the BSD opposite-detector differences).

Features per scale σ (µm), on the SE image divided by its field median (so fields with different
detector gain compare):

* ``E``: smoothed SE − 1 (brightness);
* ``E_dog``: E_σ − E_4σ (local contrast against the surroundings);
* ``gx``, ``gy``: signed gradient components (slope direction relative to the detector);
* ``|gradE|``: gradient magnitude (edges, slopes), scale-normalised;
* ``max|gradE|``: maximum of the gradient magnitude within 2σ (edge nearby);
* ``hessE1``, ``hessE2``: Hessian eigenvalues (blob vs ridge; sign = bright/dark);
* ``stdE``: local standard deviation at 2σ (texture/roughness).

Each feature name is ``family@scale``; :data:`SE_FEATURE_GROUP`
lists them so a stacked BSD+SE matrix can be split again with :func:`select_by_family`.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

#: family names of the SE features (before "@scale")
SE_FEATURE_GROUP = ("E", "E_dog", "gx", "gy", "|gradE|", "max|gradE|", "hessE1", "hessE2", "stdE")


def se_features(se: np.ndarray, valid: np.ndarray, pitch_um: float,
                scales_um: tuple[float, ...] = (0.08, 0.16, 0.32, 0.64)) -> tuple[np.ndarray, list[str]]:
    """Per-pixel features from the SE image only. Returns ``(F[H, W, K], names)``; NaN outside ``valid``."""
    valid = valid & np.isfinite(se)
    med = float(np.median(se[valid]))
    E = np.where(valid, se / med, 1.0).astype(np.float64)
    feats, names = [], []

    def add(a, n):
        feats.append(a.astype(np.float32)); names.append(n)

    for s_um in scales_um:
        s = max(s_um / pitch_um, 0.5)
        Es = ndi.gaussian_filter(E, s)
        add(Es - 1, f"E@{s_um}")
        add(Es - ndi.gaussian_filter(E, 4 * s), f"E_dog@{s_um}")
        gy, gx = np.gradient(Es)
        add(gx * s, f"gx@{s_um}"); add(gy * s, f"gy@{s_um}")
        gm = np.hypot(gx, gy) * s
        add(gm, f"|gradE|@{s_um}")
        add(ndi.maximum_filter(gm, size=int(2 * 2 * s) | 1), f"max|gradE|@{s_um}")
        hyy = ndi.gaussian_filter(E, s, order=(2, 0)); hxx = ndi.gaussian_filter(E, s, order=(0, 2))
        hxy = ndi.gaussian_filter(E, s, order=(1, 1))
        tr, det = hxx + hyy, hxx * hyy - hxy ** 2
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        add((tr / 2 + disc) * s ** 2, f"hessE1@{s_um}"); add((tr / 2 - disc) * s ** 2, f"hessE2@{s_um}")
        m1 = ndi.gaussian_filter(E, 2 * s); m2 = ndi.gaussian_filter(E * E, 2 * s)
        add(np.sqrt(np.maximum(m2 - m1 * m1, 0)), f"stdE@{s_um}")
    F = np.stack(feats, -1)
    F[~valid] = np.nan
    return F, names


def stack_features(*parts: tuple[np.ndarray, list[str]]) -> tuple[np.ndarray, list[str]]:
    """Concatenate feature stacks ``(F, names)`` along the feature axis (e.g. BSD + SE)."""
    return np.concatenate([p[0] for p in parts], -1), [n for p in parts for n in p[1]]


def select_by_family(names: list[str], families) -> list[int]:
    """Indices of the features whose family (name before "@") is in ``families``."""
    fam = set(families)
    return [i for i, n in enumerate(names) if n.split("@")[0] in fam]
