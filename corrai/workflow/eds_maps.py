"""Simulated EDS measurements from exported element maps (fields without a spectral cube, e.g. the wire).

:func:`corrai.workflow.simulate_step` simulates EDS *maps* by cropping the existing EDS map and
registering the crop. It reports EDS *point spectra* as not simulable (on brass they are simulated
on the composition side from the cube). With exported element maps only, a point spectrum can be
simulated directly: the beam goes to the **stage** position of the point (shifted by the learned
stage correction once one EDS scan has been registered), and the measurement is the composition of
the element maps in a disk of the EDS resolution around where the beam really lands (known from
the full-map registration).

Composition phases come from two element maps ``(a, b)``, e.g. Nb and Cu on the wire: after
smoothing, ``a − b > margin`` is phase *a*, ``< −margin`` is phase *b*, the band between is mixed.
The checks:

* **EDS map** (:func:`score_map_phases`): does the measured crop contain both phases (each ≥
  ``min_share`` of its pixels)? A boundary map is meant to.
* **EDS point** (:func:`simulate_point`): does the spot land in a pure phase (≥ ``min_purity`` of
  the disk), and the same phase as at the planned position?

Where one element pair does not separate the phases (the wire 700 µm overview: the Nb filaments are
finer than its 0.7 µm pixels, so the Nb map is mostly empty), the reference is a k-means clustering
of all element maps (:func:`kmeans_reference`, as in ``scripts/experiments/se_only_eds.py``):
filament core, Cu stabiliser and mount. Maps are then confirmed when ≥ 2 reference phases each fill
≥ ``min_share`` of the box (:func:`score_map_reference`); points are checked as above with the
reference phases (``reference=`` in :func:`simulate_point`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from ..loaders.channel import Field
from ..registration.transforms import PairResult
from .simulate import SimulatedStep, aim_box, is_shared_frame, shared_frame_keys, source_group


def element_keys(fld: Field, group: str, elements: tuple[str, str]) -> tuple[str, str] | None:
    """Keys of the two element maps in ``group`` (e.g. ``eds_Nb_60um_1000px``), None if missing."""
    from ..registration.transforms import frame_groups
    g = next((x for x in frame_groups(fld) if x.name == group), None)
    pool = g.keys if g is not None else shared_frame_keys(fld, group)    # maps stored in the survey frame
    if not pool:
        return None
    keys = [next((k for k in pool if f"_{el}_" in k), None) for el in elements]
    return None if None in keys else (keys[0], keys[1])


def phase_map(a: np.ndarray, b: np.ndarray, pitch_um: float, smooth_um: float = 0.3,
              margin: float = 0.2) -> np.ndarray:
    """1 = phase a, 0 = phase b, −1 = mixed band (``|a − b| ≤ margin`` after smoothing)."""
    s = max(smooth_um / pitch_um, 0.5)
    d = ndi.gaussian_filter(np.nan_to_num(a.astype(np.float32)), s) - ndi.gaussian_filter(np.nan_to_num(b.astype(np.float32)), s)
    return np.where(d > margin, 1, np.where(d < -margin, 0, -1)).astype(np.int8)


def _disk(shape, r, c, rad):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - r) ** 2 + (xx - c) ** 2 <= rad ** 2


def _spot(ph: np.ndarray, r: float, c: float, rad_px: float, names: tuple[str, str]) -> dict:
    d = _disk(ph.shape, r, c, rad_px)
    v = ph[d]
    if v.size == 0:
        return {"inside_map": False}
    fa, fb = float(np.mean(v == 1)), float(np.mean(v == 0))
    top = names[0] if fa >= fb else names[1]
    return {"inside_map": True, "phase": top, "purity": round(max(fa, fb), 3),
            f"{names[0]}_fraction": round(fa, 3), f"{names[1]}_fraction": round(fb, 3)}


@dataclass
class EDSReference:
    """Reference EDS phases on the pixel grid of the element maps (−1 = no data)."""
    labels: np.ndarray
    names: list[str]
    method: str


def kmeans_reference(fld: Field, group: str, k: int = 3, smooth_px: float = 2.0, seed: int = 0) -> EDSReference | None:
    """k-means (``k`` clusters) on all element maps of ``group``, each smoothed by ``smooth_px``.

    Cluster names list the elements with the highest centre values (> 0.1, at most 3). Same reference
    as the wire11 study in ``scripts/experiments/se_only_eds.py``.
    """
    from sklearn.cluster import KMeans
    from ..registration.transforms import frame_groups
    g = next((x for x in frame_groups(fld) if x.name == group), None)
    keys = [k_ for k_ in (g.keys if g is not None else shared_frame_keys(fld, group)) if fld[k_].modality == "EDS_MAP"]
    if not keys:
        return None
    els = [next((p for p in key.split("_")[1:2]), key) for key in keys]
    X = np.stack([ndi.gaussian_filter(np.nan_to_num(fld[key].data.astype(np.float32)), smooth_px) for key in keys], -1)
    flat = X.reshape(-1, len(keys))
    km = KMeans(k, n_init=5, random_state=seed).fit(flat[::5])
    lab = km.predict(flat).reshape(X.shape[:2]).astype(np.int8)
    lab[~np.isfinite(fld[keys[0]].data)] = -1
    names = []
    for c in km.cluster_centers_:
        top = sorted(zip(c, els), reverse=True)[:3]
        names.append("+".join(e for v, e in top if v > 0.1) or "low signal")
    return EDSReference(lab, names, f"k-means (k = {k}) on {len(keys)} element maps ({', '.join(els)}), "
                                    f"each smoothed by {smooth_px:g} px")


def score_map_reference(win: tuple[int, int, int, int], ref: EDSReference, min_share: float = 0.2) -> dict:
    """Reference-phase fractions inside a map crop (``win`` = rows/cols on the element-map grid);
    ``both_phases`` when at least two reference phases each fill ≥ ``min_share`` of it."""
    r0, r1, c0, c1 = win
    t = ref.labels[r0:r1, c0:c1]
    t = t[t >= 0]
    n = len(ref.names)
    fr = np.bincount(t, minlength=n) / max(t.size, 1)
    return {"eds_phases": " / ".join(ref.names),
            "phase_fractions": {nm: round(float(f), 3) for nm, f in zip(ref.names, fr)},
            "both_phases": bool(n > 1 and np.sort(fr)[-2] >= min_share)}


def _spot_reference(lab: np.ndarray, r: float, c: float, rad_px: float, names: list[str]) -> dict:
    d = _disk(lab.shape, r, c, rad_px) & (lab >= 0)
    v = lab[d]
    if v.size == 0:
        return {"inside_map": False}
    fr = np.bincount(v, minlength=len(names)) / v.size
    i = int(fr.argmax())
    return {"inside_map": True, "phase": names[i], "purity": round(float(fr[i]), 3),
            "fractions": {nm: round(float(f), 3) for nm, f in zip(names, fr)}}


def score_map_phases(crops: dict, keys: tuple[str, str], names: tuple[str, str], min_share: float = 0.2) -> dict:
    """Phase fractions inside a simulated EDS map crop; ``both_phases`` when each ≥ ``min_share``."""
    a, b = crops[keys[0]], crops[keys[1]]
    ph = phase_map(a.data, b.data, float(abs(a.pixel_size_um[1])))
    n = ph.size
    fa, fb = float(np.sum(ph == 1) / n), float(np.sum(ph == 0) / n)
    return {"eds_phases": f"{names[0]} / {names[1]}", f"{names[0]}_fraction": round(fa, 3),
            f"{names[1]}_fraction": round(fb, 3), "mixed_fraction": round(1 - fa - fb, 3),
            "both_phases": bool(min(fa, fb) >= min_share)}


def simulate_point(fld: Field, step: dict, reg: dict[str, PairResult], elements: tuple[str, str],
                   correction: np.ndarray | None = None, radius_um: float = 0.45,
                   min_purity: float = 0.9, reference: EDSReference | None = None) -> SimulatedStep:
    """Simulate an EDS point spectrum from exported element maps (see the module docstring).

    ``reference``: reference phases on the element-map grid (e.g. :func:`kmeans_reference`) used
    instead of the two-element phase map."""
    out = SimulatedStep(step=step["step"], action=step["action"], members=list(step.get("members", [])),
                        simulable=False)
    gname = source_group(fld, "EDS map")
    keys = element_keys(fld, gname, elements) if gname else None
    if keys is None:
        out.category, out.reason = "no existing data", f"no {elements[0]}/{elements[1]} EDS maps"
        return out
    shared = is_shared_frame(fld, gname)
    truth = reg.get(gname)
    if shared:                                       # recorded with the survey: the map's pixels are the survey's
        T = np.eye(3)
    elif truth is None or truth.status != "registered":
        out.category, out.reason = "no ground truth", f"the full {gname} map is not registered"
        return out
    else:
        T = truth.T
    out.group, out.shared_frame = gname, shared
    ref = fld[fld.reference]
    mov = fld[keys[0]]
    pitch = float(abs(mov.pixel_size_um[1]))
    x, y = step["position_um"]
    xa, ya = x, y
    if correction is not None:                       # aim with the learned stage correction
        bx = aim_box([x - 0.5, y - 0.5, 1.0, 1.0], correction, ref)
        xa, ya = bx[0] + 0.5, bx[1] + 0.5
        out.aimed_with_correction = True
    c_m, r_m = mov.world_to_pixel(xa, ya)            # where the beam goes, in the map's own stage frame
    if not (0 <= r_m < mov.shape[0] and 0 <= c_m < mov.shape[1]):
        out.category, out.reason = "outside the existing scan", "the point lies outside the existing EDS map"
        return out
    # where it really lands on the survey (ground truth), and where the planned spot is in the map
    land = T @ np.array([c_m, r_m, 1.0])
    M = ref.pixel_to_world_matrix()
    lx, ly = M[0, 0] * land[0] + M[0, 2], M[1, 1] * land[1] + M[1, 2]
    c_ref, r_ref = ref.world_to_pixel(x, y)
    plan_m = np.linalg.inv(T) @ np.array([c_ref, r_ref, 1.0])
    rad = max(radius_um / pitch, 1.0)
    if reference is not None:
        measured = _spot_reference(reference.labels, r_m, c_m, rad, reference.names)
        planned = _spot_reference(reference.labels, plan_m[1], plan_m[0], rad, reference.names)
    else:
        ph = phase_map(fld[keys[0]].data, fld[keys[1]].data, pitch)
        measured = _spot(ph, r_m, c_m, rad, elements)
        planned = _spot(ph, plan_m[1], plan_m[0], rad, elements)
    out.simulable = True
    out.aim_error_um = float(np.hypot(lx - x, ly - y))
    out.position_source = ("recorded with the survey (shared frame)" if shared else
                           "learned stage correction" if correction is not None else "stage coordinates")
    ok = (measured.get("inside_map") and planned.get("inside_map") and measured["purity"] >= min_purity
          and measured["phase"] == planned["phase"])
    out.score.update({"measured_spot": measured, "planned_spot": planned, "landing_error_um": round(out.aim_error_um, 2),
                      "map_key": keys[0], "beam_px_in_map": [round(float(r_m), 1), round(float(c_m), 1)],
                      "planned_px_in_map": [round(float(plan_m[1]), 1), round(float(plan_m[0]), 1)],
                      "outcome": "confirmed" if ok else "not confirmed",
                      "note": (f"lands in pure {measured.get('phase')} like the planned spot" if ok else
                               f"lands in {measured.get('phase')} (purity {measured.get('purity')}), "
                               f"planned spot is {planned.get('phase')} (purity {planned.get('purity')})")})
    return out
