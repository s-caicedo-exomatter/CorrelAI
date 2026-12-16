"""Turn ranked features into a measurement plan, and answer simple queries.

Rules (deliberately simple and explainable):

* relief feature **not covered by AFM** → AFM topography scan;
* covered, but **smaller than ~10 AFM pixels** across → higher-resolution AFM;
* on a **composition edge** (BSD height least reliable) and not covered → AFM
  (higher priority, since BSD alone cannot be trusted there);
* clear **composition contrast** (BSD or an EDS evidence map) → the confirming
  technique for the material *the user describes* (optional): EDS for metals,
  a FIRE mechanical map for polymers (EDS cannot separate hydrocarbons such as
  PS and LDPE), high-resolution AFM for nanostructures below the EDS
  resolution; EDS by default when no material is given.

Nearby AFM requests are merged into one scan when that does not waste much
area, and each scan gets an acquisition-time estimate from stored instrument
parameters (AFM line frequency, EDS dwell time).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schema import Feature, Grid


@dataclass
class InstrumentTiming:
    """Acquisition parameters used for time estimates (taken from sidecars)."""

    afm_line_frequency_hz: float = 0.5       # brass AFM: afm_lineFrequency = 0.5
    eds_map_time_per_pixel_s: float = 0.5    # EDS maps: realTime 0.5 s per pixel
    eds_point_time_s: float = 60.0           # assumption for a point spectrum (not stored)


def _box_um(f: Feature, grid: Grid, margin: float = 0.5, min_um: float = 3.0) -> list[float]:
    r0, c0, r1, c1 = f.bbox_px
    dy, dx = (abs(v) for v in grid.pitch_um)
    w = max((c1 - c0) * dx * (1 + 2 * margin), min_um)
    h = max((r1 - r0) * dy * (1 + 2 * margin), min_um)
    side = max(w, h)  # AFM scans are square
    x, y = f.centroid_um
    return [x - side / 2, y - side / 2, side, side]  # x0, y0, width, height


#: How each material type confirms a composition contrast. The material is
#: optional and described by the user (it is not inferred from the data).
MATERIALS = {
    "metal": "EDS: elements differ between phases and the X-ray signal is strong.",
    "polymer": "FIRE mechanical map: blends such as PS/LDPE are all hydrocarbons, so EDS "
               "cannot separate them, while stiffness can.",
    "nanostructure": "high-resolution AFM (+ FIRE where available) for features smaller than "
                     "the EDS resolution (0.9 um at 15 kV); EDS only above that.",
}
EDS_RESOLUTION_UM = 0.9  # lateral EDS resolution at 15 kV (instrument setting; same value as
                         # ``eds_resolution_um`` in corrai.composition.features)


def describe_materials() -> str:
    """One line per supported material type, for a CLI prompt or the README."""
    return "\n".join(f"  {k:<13} {v}" for k, v in MATERIALS.items())


def _composition_rec(f: Feature, grid: Grid, material: str | None, why: str, score: float) -> dict:
    """The measurement that confirms a composition contrast, chosen by material type."""
    width = f.properties.get("width_um") or float(np.sqrt(f.area_um2))
    eds_ok = width >= EDS_RESOLUTION_UM
    if material == "polymer":
        return {"action": "FIRE mechanical map", "priority": score,
                "scan_box_um": _box_um(f, grid, margin=0.5), "suggested_pixel_um": 0.05,
                "why": why + "; polymer: EDS cannot separate hydrocarbons, stiffness can"}
    if material == "nanostructure" and not eds_ok:
        return {"action": "high-resolution AFM", "priority": score,
                "scan_box_um": _box_um(f, grid, margin=1.0, min_um=1.0),
                "suggested_pixel_um": round(max(width / 20, 0.002), 4),
                "why": why + f"; nanostructure: {width*1e3:.0f} nm is below the EDS resolution "
                             f"(~{EDS_RESOLUTION_UM:g} um), use AFM (+ FIRE) contrast instead"}
    big = f.area_um2 > 4.0
    rec = {"action": "EDS map" if big else "EDS point spectrum", "priority": score,
           "position_um": list(f.centroid_um),
           "scan_box_um": _box_um(f, grid, margin=0.3) if big else None, "why": why}
    if material is None:
        rec["why"] += ("; material not described: EDS by default (describe it as 'polymer' "
                       "for a FIRE map, or 'nanostructure' for sub-micron features)")
    return rec


def recommend(features: list[Feature], grid: Grid, afm_pitch_um: float | None,
              top: int = 15, comp_z: float = 2.0, material: str | None = None,
              covered_key: str = "afm_coverage") -> None:
    """Attach recommendations to the ``top`` features (in place).

    ``material`` is optional and comes from the user: one of :data:`MATERIALS`
    ("metal", "polymer", "nanostructure") or ``None``. It only changes how a
    composition contrast is confirmed; topography recommendations are the same
    for every material. ``covered_key`` is the property holding the
    existing-AFM coverage of each feature.
    """
    if material is not None and material not in MATERIALS:
        raise ValueError(f"unknown material {material!r}; use one of {sorted(MATERIALS)} or None")
    for f in features[:top]:
        recs: list[dict[str, Any]] = []
        cov = f.properties.get(covered_key) or 0.0
        width = f.properties.get("width_um", 0.0)
        on_edge = any("composition edge" in x for x in f.flags)
        if cov < 0.8 and f.confidence >= 0.3:
            pix = min(0.05, max(width / 20, 0.01)) if width else 0.05
            recs.append({"action": "AFM topography scan", "priority": f.score * (1.5 if on_edge else 1.0),
                         "scan_box_um": _box_um(f, grid), "suggested_pixel_um": round(pix, 3),
                         "why": ("relief estimated from BSD only; " if cov == 0 else "partly outside AFM; ")
                         + ("BSD height unreliable on this composition edge" if on_edge
                            else f"BSD relief {f.properties['mean_relief_nm']:.0f} nm needs AFM confirmation")})
        elif cov >= 0.8 and afm_pitch_um and width < 10 * afm_pitch_um:
            recs.append({"action": "high-resolution AFM", "priority": f.score,
                         "scan_box_um": _box_um(f, grid, margin=1.0, min_um=1.0),
                         "suggested_pixel_um": round(max(width / 20, 0.005), 4),
                         "why": f"feature {width*1e3:.0f} nm wide < 10 AFM pixels ({afm_pitch_um*1e3:.0f} nm)"})
        comp = [(k, v["zscore_vs_ring"]) for k, v in f.evidence.items()
                if "zscore_vs_ring" in v and np.isfinite(v["zscore_vs_ring"]) and abs(v["zscore_vs_ring"]) > comp_z]
        if comp:
            why = "composition contrast: " + ", ".join(f"{k} z={z:+.1f}" for k, z in comp)
            rec = _composition_rec(f, grid, material, why, f.score * 0.8)
            if not any(r["action"] == rec["action"] for r in recs):
                recs.append(rec)
        f.recommendations = recs


def _merge(boxes: list[dict], max_side_um: float = 30.0, waste: float = 1.6) -> list[dict]:
    """Greedily merge AFM requests whose union square is not much bigger than the parts."""
    out = [dict(b, members=[b["feature"]]) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i]["scan_box_um"], out[j]["scan_box_um"]
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                side = max(x1 - x0, y1 - y0)
                if side <= max_side_um and side ** 2 <= waste * (a[2] * a[3] + b[2] * b[3]):
                    out[i] = {"action": out[i]["action"], "scan_box_um": [x0, y0, side, side],
                              "suggested_pixel_um": min(out[i]["suggested_pixel_um"], out[j]["suggested_pixel_um"]),
                              "priority": out[i]["priority"] + out[j]["priority"],
                              "members": out[i]["members"] + out[j]["members"],
                              "why": out[i]["why"]}
                    out.pop(j)
                    changed = True
                    break
            if changed:
                break
    return out


def measurement_plan(features: list[Feature], timing: InstrumentTiming | None = None,
                     max_scan_um: float = 30.0) -> list[dict]:
    """Ordered list of measurements (AFM scans merged up to ``max_scan_um`` per side), with time estimates."""
    t = timing or InstrumentTiming()
    afm, other = [], []
    for f in features:
        for r in f.recommendations:
            item = dict(r, feature=f.id)
            (afm if r["action"].startswith(("AFM", "high-resolution AFM", "FIRE")) else other).append(item)
    plan = []
    for kind in ("AFM topography scan", "high-resolution AFM", "FIRE mechanical map"):
        for m in _merge([a for a in afm if a["action"] == kind], max_side_um=max_scan_um):
            n = int(np.ceil(m["scan_box_um"][2] / m["suggested_pixel_um"]))
            n = min(max(n, 64), 2048)
            plan.append({**m, "pixels": n, "est_time_min": round(n / t.afm_line_frequency_hz / 60, 1)})
    for o in other:
        if o["action"] == "EDS map" and o.get("scan_box_um"):
            n = 32
            plan.append({**o, "members": [o["feature"]], "pixels": n,
                         "est_time_min": round(n * n * t.eds_map_time_per_pixel_s / 60, 1)})
        else:
            plan.append({**o, "members": [o["feature"]], "est_time_min": round(t.eds_point_time_s / 60, 1)})
    plan.sort(key=lambda p: -p["priority"])
    for i, p in enumerate(plan, 1):
        p["step"] = i
        p.pop("feature", None)
    return plan


def query(features: list[Feature], kind: str | list[str] | None = None, min_abs_relief_nm: float | None = None,
          evidence: dict[str, float] | None = None, covered_by_afm: bool | None = None,
          min_confidence: float = 0.0, top: int = 10, evidence_mode: str = "percentile") -> list[Feature]:
    """Filter and rank features, e.g. "Cu-rich regions with notable relief"::

        query(feats, min_abs_relief_nm=20, evidence={"eds_Cu_fraction": +1.0})

    ``evidence`` maps an evidence name to a threshold; a negative threshold
    means "at most |thr|" (depleted). Modes:

    * ``"percentile"`` (default): fraction of the field below the feature
      (``{"eds_Cu_fraction": 0.6}`` = sits higher than 60 % of the field,
      i.e. in the Cu-rich phase; robust for two-phase maps);
    * ``"level"``: z-score against the field median;
    * ``"local"``: z-score against the feature's immediate surroundings.
    """
    key = {"percentile": "level_percentile_in_field", "level": "level_zscore_in_field",
           "local": "zscore_vs_ring"}[evidence_mode]
    kinds = [kind] if isinstance(kind, str) else kind
    out = []
    for f in features:
        if kinds and f.kind not in kinds:
            continue
        if min_abs_relief_nm is not None and abs(f.properties.get("mean_relief_nm", 0)) < min_abs_relief_nm:
            continue
        if covered_by_afm is not None and (f.properties.get("afm_coverage", 0) >= 0.8) != covered_by_afm:
            continue
        if f.confidence < min_confidence:
            continue
        ok = True
        for name, thr in (evidence or {}).items():
            z = f.evidence.get(name, {}).get(key, np.nan)
            if not np.isfinite(z) or (z < thr if thr >= 0 else z > -thr):
                ok = False
                break
        if ok:
            out.append(f)
    return sorted(out, key=lambda f: -f.score)[:top]


def roughness_advice(f: Feature, afm_pitch_um: float | None, target_pixel_um: float = 0.02) -> dict[str, Any]:
    """Where/how to measure roughness Rq on a feature.

    If existing AFM covers the feature, report its Rq directly (no new
    measurement); otherwise recommend a dedicated AFM scan around the feature
    with ``target_pixel_um`` sampling (20 nm by default).
    """
    if f.properties.get("afm_coverage", 0) >= 0.8 and "rq_afm_inside_nm" in f.properties:
        fine_enough = afm_pitch_um is not None and afm_pitch_um <= 2.5 * target_pixel_um
        return {"action": "use existing AFM" if fine_enough else "existing AFM (coarse) + optional finer scan",
                "rq_afm_inside_nm": round(f.properties["rq_afm_inside_nm"], 2),
                "afm_pixel_um": afm_pitch_um,
                "note": "Rq of the background-removed AFM relief inside the feature"}
    side = max(3.0, 2.0 * f.properties.get("eq_diameter_um", 1.0))
    x, y = f.centroid_um
    n = int(np.ceil(side / target_pixel_um))
    return {"action": "AFM roughness scan", "scan_box_um": [x - side / 2, y - side / 2, side, side],
            "pixel_um": target_pixel_um, "pixels": n,
            "bsd_rq_estimate_nm": round(f.properties.get("rq_inside_nm", float("nan")), 1),
            "note": "BSD-derived Rq is only indicative (semi-quantitative); measure with AFM"}
