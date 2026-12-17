"""The record ``scripts/run_pipeline.py`` writes next to its results: which channels a field has, which
methods (with parameters) detected the features and made the plan, and the features the plan uses.
:mod:`.describe` turns it, with the plan and the simulated steps, into a description. Nothing here
depends on the sample.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .methods import SE_METHOD_SUMMARY, describe_method

#: evidence names that come from the fast survey channels (the rest, e.g. afm, eds_*, fire_*, is reference
#: evidence that the plan never used)
SURVEY_EVIDENCE_PREFIXES = ("bsd", "se_", "relief_classifier", "height", "phase")


def channel_inventory(fld, groups) -> list[dict]:
    """One row per channel: modality, frame group, pixel size, field of view; the group of the reference
    channel is the survey frame."""
    group_of = {k: g.name for g in groups for k in g.keys}
    rows = []
    for k in sorted(fld.channels):
        c = fld.channels[k]
        g = group_of.get(k)
        rows.append({"key": k, "modality": c.modality, "group": g, "role": "survey" if g == "REF" else "measurement",
                     "pixel_um": round(float(abs(c.pixel_size_um[1])), 4),
                     "size_um": [round(float(v), 1) for v in c.size_um]})
    for k, cube in getattr(fld, "cubes", {}).items():
        rows.append({"key": k, "modality": "EDS_CUBE", "group": None, "role": "measurement",
                     "shape": list(cube.shape)})
    return rows


def registration_truth(reg: dict) -> dict:
    """Full-map registration of each measurement group: the ground truth of the simulation."""
    out = {}
    for g, r in reg.items():
        best = (r.proxies or {}).get("best", {})
        m = r.metrics or {}
        out[g] = {"status": r.status, "method": r.method, "psr": _num(best.get("psr")),
                  "correction_vs_stage_um": m.get("correction_vs_metadata_um_xy"),
                  "warnings": list(r.warnings)}
    return out


def _num(v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float):
        return round(v, 4) if np.isfinite(v) else None
    return v


def _scalars(d: dict, n: int = 12) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (bool, str)) or (isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)):
            out[k] = _num(v)
        if len(out) >= n:
            break
    return out


def feature_entry(f, method: str) -> dict:
    """Compact feature: what was found, from which method, with survey and reference evidence apart."""
    survey, reference = {}, {}
    for name, ev in f.evidence.items():
        item = {"verdict": ev.get("verdict"), **_scalars({k: v for k, v in ev.items() if k != "verdict"}, 4)}
        (survey if name.startswith(SURVEY_EVIDENCE_PREFIXES) else reference)[name] = item
    return {"id": f.id, "kind": f.kind, "source": f.source, "method": method, "confidence": _num(f.confidence),
            "area_um2": _num(f.area_um2), "centroid_um": [_num(v) for v in f.centroid_um],
            "properties": _scalars(f.properties), "survey_evidence": survey, "reference_evidence": reference,
            "flags": list(f.flags)}


def counts(feats: list, method_of) -> dict:
    out: dict[str, dict[str, int]] = {}
    for f in feats:
        m = method_of(f)
        out.setdefault(m, {})
        out[m][f.kind] = out[m].get(f.kind, 0) + 1
    return out


def build_record(*, sample: str, field: str, material: str | None, fld, groups, reg: dict, se_only: bool,
                 sv: dict, plan: list[dict], params: dict[str, dict[str, Any]]) -> dict:
    """Everything the describer needs besides the plan and the simulated steps.

    ``params``: method id → parameters actually used (only these methods are recorded, in order).
    ``sv["method_of"]``: function feature → detection method id.
    """
    method_of = sv["method_of"]
    all_feats = list(sv["feats"]) + list(sv["comp_feats"])
    members = {m for p in plan for m in p.get("members", [])}
    for p in plan:
        members |= set(p.get("covers", []) or [])
    p_se = params.get("detect.se_phases")
    if p_se is not None:
        p_se = dict(p_se, method_summary=SE_METHOD_SUMMARY.get(p_se.get("method"), ""))
        params = {**params, "detect.se_phases": p_se}
    return {
        "sample": sample, "field": field, "material": material,
        "survey_path": "SE" if se_only else "BSD",
        "survey_path_reason": ("no field of the sample has a BSD image (BSD_Q / BSD_COMP / BSD_HEIGHT): detection "
                               "uses the SE image" if se_only else "the field has BSD quadrants and the BSD SfS height"),
        "reference_channel": fld.reference,
        "channels": channel_inventory(fld, groups),
        "ground_truth_registration": registration_truth(reg),
        "methods": [describe_method(mid, p) for mid, p in params.items()],
        "features": {"n_by_method_and_kind": counts(all_feats, method_of),
                     "planned": [feature_entry(f, method_of(f)) for f in all_feats if f.id in members]},
    }
