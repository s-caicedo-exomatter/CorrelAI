"""Tools that answer microscopy questions from the CorrAI reports.

Each tool reads the JSON reports written by the scripts (``report/features``,
``report/composition``, ``report/pipeline``) and returns plain JSON. The
language layer (:mod:`corrai.ask.llm` or the offline :mod:`corrai.ask.fallback`)
only chooses a tool and its arguments; every number in an answer comes from a
tool result, never from the language model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..composition.features import feature_from_dict
from ..features.recommend import query, roughness_advice
from ..features.schema import Feature

FIELDS = {"brass/main": "metal (Cu–Zn brass, α/β phases + inclusion)",
          "polymer/fine": "polymer (PS/LDPE blend, 40 µm field)",
          "polymer/broad": "polymer (PS/LDPE blend, broad field)",
          "wire/wire10": "metal (Nb3Sn superconducting wire, 60 µm field, SE only, no BSD)",
          "wire/wire11": "metal (Nb3Sn wire, 700 µm overview of the cross-section, SE only; loop and plan only)"}

#: What each evidence map means, and what "high" / "low" mean for it.
EVIDENCE = {
    "eds_Cu_fraction": ("EDS Cu/(Cu+Zn) from the spectral cube (brass)", "more Cu-rich", "more Zn-rich"),
    "bsd_phase": ("BSD phase brightness (brass, from BSD only)", "brighter BSD phase", "darker BSD phase"),
    "fire_log_stiffness": ("FIRE stiffness, log (polymer)", "stiffer", "softer"),
    "eds_Cu": ("EDS Cu map (wire)", "more Cu-rich", "more Cu-poor"),
    "eds_Nb": ("EDS Nb map (wire)", "more Nb-rich", "more Nb-poor"),
    "eds_Sn": ("EDS Sn map (wire)", "more Sn-rich", "more Sn-poor"),
    "bsd_composition": ("BSD brightness vs surroundings (mean atomic number)", "brighter (higher Z)",
                        "darker (lower Z)"),
}
RELIEF_KINDS = ["pit", "protrusion", "groove", "ridge"]


@dataclass
class FieldData:
    """Everything the tools need for one field, loaded from the reports."""
    key: str
    relief: list[Feature]
    composition: list[Feature]
    plan: list[dict]
    survey: dict
    pipeline: dict
    report: dict = field(default_factory=dict)

    @property
    def all(self) -> list[Feature]:
        return self.relief + self.composition


def _read(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


@lru_cache(maxsize=16)
def load_field(report_dir: str, key: str) -> FieldData:
    """Load one field (``"brass/main"``…) from ``report_dir``."""
    if key not in FIELDS:
        raise KeyError(f"unknown field {key!r}; use one of {list(FIELDS)}")
    s, f = key.split("/")
    rd = Path(report_dir)
    rep = _read(rd / "features" / f"{s}_{f}.json") or {}
    comp = _read(rd / "composition" / f"{s}_{f}" / "features.json") or {}
    pipe = _read(rd / "pipeline" / f"{s}_{f}.json") or {}
    surv = _read(rd / "features" / f"survey_{s}_{f}.json") or {}
    relief = [feature_from_dict(d) for d in rep.get("features", [])]
    composition = [feature_from_dict(d) for d in comp.get("features", [])]
    plan = rep.get("measurement_plan_combined") or rep.get("measurement_plan") or pipe.get("plan") or []
    return FieldData(key, relief, composition, plan, surv, pipe.get("summary", {}), rep)


def _resolve_field(report_dir: str, field_: str | None) -> FieldData:
    if not field_:
        raise ValueError("field is required: one of " + ", ".join(FIELDS))
    key = field_.strip().lower()
    if key not in FIELDS:                        # accept "brass", "wire", "polymer fine"…
        hits = [k for k in FIELDS if k.startswith(key.split()[0].split("/")[0])]
        rest = key.replace("/", " ").split()[1:]
        if rest:
            hits = [k for k in hits if rest[0] in k] or hits
        if not hits:
            raise ValueError(f"unknown field {field_!r}; use one of {list(FIELDS)}")
        key = hits[0]
    return load_field(report_dir, key)


def summarise(f: Feature) -> dict[str, Any]:
    """Compact, JSON-safe description of a feature for an answer."""
    p = f.properties
    out = {"id": f.id, "kind": f.kind, "source": f.source,
           "position_um": [round(f.centroid_um[0], 2), round(f.centroid_um[1], 2)],
           "area_um2": round(f.area_um2, 3), "confidence": round(f.confidence, 2)}
    for k in ("mean_relief_nm", "extreme_relief_nm", "width_um", "length_um", "rq_inside_nm", "rq_afm_inside_nm"):
        if k in p and p[k] is not None:
            out[k] = round(float(p[k]), 2)
    if "relief_scale" in p:
        out["relief_scale"] = p["relief_scale"]
    ev = {}
    for name, e in f.evidence.items():
        v = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in e.items()
             if k in ("verdict", "relief_nm", "level_percentile_in_field", "zscore_vs_ring")}
        if v:
            ev[name] = v
    out["evidence"] = ev
    if f.recommendations:
        out["recommended"] = [{k: r[k] for k in ("action", "why") if k in r} for r in f.recommendations[:3]]
    if f.flags:
        out["flags"] = f.flags
    return out


# ----------------------------------------------------------------------------- tools
def list_fields(report_dir: str) -> dict:
    """Fields, their material and which evidence maps they have."""
    out = []
    for key, desc in FIELDS.items():
        d = load_field(report_dir, key)
        ev = sorted({k for f in d.all for k in f.evidence if k in EVIDENCE})
        out.append({"field": key, "material": desc, "relief_features": len(d.relief),
                    "composition_features": len(d.composition), "plan_steps": len(d.plan),
                    "evidence_maps": {k: EVIDENCE[k][0] for k in ev}})
    return {"fields": out,
            "note": "relief features come from the BSD shape-from-shading height (SE objects on the wire), "
                    "calibrated to nm with AFM where possible; composition features from BSD (SE on the wire)."}


def find_features(report_dir: str, field: str, kinds: list[str] | None = None,
                  min_abs_relief_nm: float | None = None, evidence: list[dict] | None = None,
                  source: str = "any", covered_by_afm: bool | None = None, top: int = 10) -> dict:
    """Filter and rank features. ``evidence`` items: ``{"name": <map>, "level": "high"|"low"}``
    (high = upper 40 % of the field, low = lower 40 %)."""
    d = _resolve_field(report_dir, field)
    pool = {"relief": d.relief, "composition": d.composition}.get(source, d.all)
    ev_thr = {}
    for e in evidence or []:
        name, level = e.get("name"), e.get("level", "high")
        if name not in EVIDENCE:
            return {"error": f"unknown evidence map {name!r}; available: {list(EVIDENCE)}"}
        ev_thr[name] = 0.6 if level == "high" else -0.4
    if ev_thr and not any(n in f.evidence for f in pool for n in ev_thr):
        avail = sorted({k for f in pool for k in f.evidence if k in EVIDENCE})
        return {"field": d.key, "n_found": 0, "features": [],
                "note": f"this field has no {list(ev_thr)} evidence; available: {avail}"}
    hits = query(pool, kind=kinds or None, min_abs_relief_nm=min_abs_relief_nm, evidence=ev_thr or None,
                 covered_by_afm=covered_by_afm, top=top, evidence_mode="percentile")
    return {"field": d.key, "n_found": len(hits), "features": [summarise(f) for f in hits],
            "criteria": {"kinds": kinds, "min_abs_relief_nm": min_abs_relief_nm,
                         "evidence": {n: ("upper 40 %" if t > 0 else "lower 40 %") for n, t in ev_thr.items()},
                         "source": source}}


def feature_details(report_dir: str, field: str, feature_id: str) -> dict:
    """Everything known about one feature."""
    d = _resolve_field(report_dir, field)
    f = next((x for x in d.all if x.id == feature_id), None)
    if f is None:
        return {"error": f"no feature {feature_id!r} in {d.key}"}
    out = summarise(f)
    out["properties"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.properties.items()}
    out["recommended"] = f.recommendations
    return out


def measurement_plan(report_dir: str, field: str, action: str | None = None, top: int = 12) -> dict:
    """The measurement plan made from SE/BSD only (AFM scans, EDS maps/points, FIRE maps)."""
    d = _resolve_field(report_dir, field)
    steps = [p for p in d.plan if not action or action.lower() in p["action"].lower()]
    keep = ("step", "action", "scan_box_um", "position_um", "suggested_pixel_um", "est_time_min", "why", "members")
    return {"field": d.key, "n_steps": len(steps),
            "total_time_min": round(sum(p.get("est_time_min", 0) for p in steps), 1),
            "steps": [{k: p[k] for k in keep if k in p} for p in steps[:top]]}


def _afm_pitch(d: FieldData) -> float | None:
    """Existing AFM pixel size, as recorded in the report's example queries (None if unknown)."""
    for rows in (d.report.get("queries") or {}).values():
        for r in rows if isinstance(rows, list) else []:
            w = r.get("where_to_measure_roughness") or {}
            if w.get("afm_pixel_um"):
                return float(w["afm_pixel_um"])
    return None


def roughness(report_dir: str, field: str, feature_ids: list[str]) -> dict:
    """Where and how to measure roughness Rq on given features."""
    d = _resolve_field(report_dir, field)
    pitch = _afm_pitch(d)
    out = []
    for fid in feature_ids:
        f = next((x for x in d.all if x.id == fid), None)
        if f is None:
            out.append({"id": fid, "error": "not found"})
            continue
        out.append({"id": fid, **roughness_advice(f, pitch)})
    return {"field": d.key, "advice": out}


def explain_contrast(report_dir: str, field: str) -> dict:
    """What the SE and BSD contrast mean on this field, with the measured numbers."""
    d = _resolve_field(report_dir, field)
    stats = d.report.get("stats", {})
    notes = [
        "BSD sum (mean of the four quadrants) follows mean atomic number Z, i.e. composition, but also carries "
        "some topography; opposite-detector differences follow surface slope, i.e. relief.",
        "Shape-from-shading height from BSD is semi-quantitative: AFM sets the nm scale where available.",
    ]
    if d.key.startswith("polymer"):
        notes.append("PS and LDPE are both hydrocarbons, so BSD and EDS contrast between them is weak; FIRE stiffness "
                     "separates them better.")
    if d.key.startswith("wire"):
        notes.append("The wire has no BSD: phases come from SE texture and brightness alone; EDS Nb/Cu/Sn maps are "
                     "used only as evidence.")
    out = {"field": d.key, "notes": notes,
           "height_vs_evidence_correlation": stats.get("height_vs_evidence_correlation"),
           "relief_noise_sigma_nm": stats.get("relief_noise_sigma_nm"),
           "composition_features": len(d.composition)}
    desc = d.report.get("descriptions") or d.survey.get("descriptions")
    if desc:
        out["descriptions"] = desc
    return out


def loop_results(report_dir: str, field: str) -> dict:
    """How the simulated measurement loop went on this field (alignment, aim error, confirmations)."""
    d = _resolve_field(report_dir, field)
    if not d.pipeline:
        return {"field": d.key, "note": "run scripts/run_pipeline.py first"}
    return {"field": d.key, **{k: v for k, v in d.pipeline.items() if k != "headline"},
            "headline": d.pipeline.get("headline")}


def describe(report_dir: str, sample: str | None = None, field: str | None = None, section: str | None = None,
             max_steps: int | None = 8) -> dict:
    """Task-4 descriptions (Sebastian's ``corrai.describe``): which signals support each conclusion, how each
    planned measurement was validated, and confidence per method and scan scale."""
    from ..describe.access import run_tool
    p = Path(report_dir) / "descriptions" / "descriptions.json"
    if not p.exists():
        return {"error": "run scripts/run_descriptions.py first"}
    args = {k: v for k, v in {"sample": sample, "field": field, "section": section, "max_steps": max_steps}.items()
            if v is not None}
    return {"text": run_tool(json.loads(p.read_text()), args)[:15000]}


def _describe_spec() -> dict:
    from ..describe.access import TOOL_DEFINITION
    return TOOL_DEFINITION["input_schema"]


TOOLS = {
    "list_fields": (list_fields, "List the measured fields, their material and which evidence maps each has. "
                    "Call this first if the question does not name a field.",
                    {"type": "object", "properties": {}}),
    "find_features": (find_features,
                      "Find and rank features (pits, protrusions, grooves, ridges from relief; compositional objects "
                      "and phases from BSD/SE) in one field, filtered by kind, relief and composition evidence. Use "
                      "it for questions like 'Cu-rich regions with notable relief' or 'softer protrusions'.",
                      {"type": "object", "properties": {
                          "field": {"type": "string", "enum": list(FIELDS)},
                          "kinds": {"type": "array", "items": {"type": "string"},
                                    "description": "e.g. pit, protrusion, groove, ridge, compositional_bright, "
                                                   "compositional_dark, phase"},
                          "min_abs_relief_nm": {"type": "number", "description": "minimum |mean relief| in nm"},
                          "evidence": {"type": "array", "items": {"type": "object", "properties": {
                              "name": {"type": "string", "enum": list(EVIDENCE)},
                              "level": {"type": "string", "enum": ["high", "low"]}}, "required": ["name"]},
                              "description": "composition filters: " + "; ".join(
                                  f"{k}: high={v[1]}, low={v[2]}" for k, v in EVIDENCE.items())},
                          "source": {"type": "string", "enum": ["any", "relief", "composition"]},
                          "covered_by_afm": {"type": "boolean"},
                          "top": {"type": "integer", "minimum": 1, "maximum": 30}},
                          "required": ["field"]}),
    "feature_details": (feature_details, "All properties, evidence and recommendations of one feature by id.",
                        {"type": "object", "properties": {"field": {"type": "string", "enum": list(FIELDS)},
                                                          "feature_id": {"type": "string"}},
                         "required": ["field", "feature_id"]}),
    "measurement_plan": (measurement_plan, "The measurement plan for a field, made from SE/BSD only: AFM scans, "
                         "EDS maps or point spectra, FIRE maps, with boxes in stage µm and time estimates. "
                         "Optionally filter by action (e.g. 'AFM', 'EDS').",
                         {"type": "object", "properties": {"field": {"type": "string", "enum": list(FIELDS)},
                                                           "action": {"type": "string"},
                                                           "top": {"type": "integer"}},
                          "required": ["field"]}),
    "roughness": (roughness, "Where and how to measure roughness (Rq) on given features: use existing AFM or a "
                  "new AFM scan box with pixel size.",
                  {"type": "object", "properties": {"field": {"type": "string", "enum": list(FIELDS)},
                                                    "feature_ids": {"type": "array", "items": {"type": "string"}}},
                   "required": ["field", "feature_ids"]}),
    "explain_contrast": (explain_contrast, "What SE/BSD contrast means physically on a field, with measured "
                         "correlations between height and composition evidence.",
                         {"type": "object", "properties": {"field": {"type": "string", "enum": list(FIELDS)}},
                          "required": ["field"]}),
    "loop_results": (loop_results, "Results of the simulated measurement loop on a field: stage offset learned by "
                     "the alignment scan, how close scans land to target, how many features AFM/EDS confirmed.",
                     {"type": "object", "properties": {"field": {"type": "string", "enum": list(FIELDS)}},
                      "required": ["field"]}),
}


TOOLS["describe"] = (describe, "Task-4 descriptions per sample and field: the channels, the detection and planning "
                     "methods with their parameters and what they found, each planned measurement with the signals "
                     "that chose it, how it was simulated and validated, and confidence from the counts of confirmed "
                     "targets. Use it for 'which signals support this', 'how confident', 'what changes across "
                     "channels and scales'. Call without arguments to list samples and fields.", _describe_spec())


def tool_specs() -> list[dict]:
    """Tool definitions in the Claude API format (name, description, input_schema)."""
    return [{"name": n, "description": desc, "input_schema": schema} for n, (_, desc, schema) in TOOLS.items()]


def call_tool(report_dir: str, name: str, args: dict) -> dict:
    """Run one tool by name; errors come back as ``{"error": ...}`` so the model can recover."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}"}
    try:
        return TOOLS[name][0](str(report_dir), **(args or {}))
    except (TypeError, ValueError, KeyError) as e:
        return {"error": str(e)}


def literature(report_dir: str, query: str, limit: int = 5) -> dict:
    """Published papers on a method or material, from Valency MCP Bond (never used for measured numbers)."""
    from .bond import literature as bond_literature
    return bond_literature(query, limit=limit)


TOOLS["literature"] = (literature, "Search published papers (Valency MCP Bond, 45M+ works) on a method, instrument "
                       "or material, e.g. 'BSD quadrant topography reconstruction' or 'Nb3Sn wire EDS'. Use it to "
                       "cite literature that supports a method or recommendation. Never take measured values from it.",
                       {"type": "object", "properties": {
                           "query": {"type": "string", "description": "what to search, in plain words"},
                           "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
                        "required": ["query"]})
