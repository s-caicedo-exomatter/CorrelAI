"""Read the descriptions (``report/descriptions/descriptions.json``) and hand them to an LLM.

::

    from corrai.describe import load_descriptions, get_section, to_llm_context, TOOL_DEFINITION, run_tool
    d = load_descriptions()
    get_section(d, "wire", "wire10", "validation")         # dict
    text = to_llm_context(d, samples=["polymer"])          # Markdown for a prompt
    # as a tool the model calls: tools=[TOOL_DEFINITION]; answer with run_tool(d, tool_use.input)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "report" / "descriptions" / "descriptions.json"
SECTIONS = ("data", "detection", "planning", "validation", "confidence", "findings")


def load_descriptions(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_PATH).read_text())


def fields(d: dict) -> list[tuple[str, str]]:
    return [(s, f) for s, sd in d["samples"].items() for f in sd["fields"]]


def get_section(d: dict, sample: str, field: str, section: str | None = None) -> Any:
    fd = d["samples"][sample]["fields"][field]
    return fd if section is None else fd[section]


def _methods_md(ms: list[dict]) -> list[str]:
    out = []
    for m in ms:
        shown = {k: v for k, v in m["params"].items() if k not in ("method_summary", "material_rule")}
        out.append(f"- **{m['id']}** ({', '.join(m['inputs']) or 'no image input'}): {m['description']}"
                   + (f" Parameters: {json.dumps(shown, ensure_ascii=False)}." if shown else ""))
    return out


def field_to_text(fd: dict, sections: tuple[str, ...] = SECTIONS, max_steps: int | None = None) -> str:
    L = [f"## {fd['sample']} / {fd['field']} (material: {fd['material'] or 'not described'})"]
    if "data" in sections:
        dt = fd["data"]
        L.append("### Data")
        L.append("Survey channels: " + ", ".join(f"{c['key']} ({c['modality']}, {c['pixel_um']} µm px, "
                                                 f"{c['size_um']} µm)" for c in dt["survey_channels"]))
        L.append("Measurement channels: " + "; ".join(
            f"{g}: " + ", ".join(c["key"] for c in cs) for g, cs in dt["measurement_channels"].items()))
        L.append("Modalities used for detection: " + ", ".join(dt["modalities_used_for_detection"]))
        L.append("Full-map registration (ground truth of the simulation): " + "; ".join(
            f"{g} {r['status']} (PSR {r['psr']}, correction vs stage {r['correction_vs_stage_um']} µm)"
            for g, r in dt["ground_truth_registration"].items()))
    if "detection" in sections:
        L += ["### Detection", fd["detection"]["text"]] + _methods_md(fd["detection"]["methods"])
    if "planning" in sections:
        pl = fd["planning"]
        L += ["### Planning", pl["text"]] + _methods_md(pl["methods"])
        for s in pl["steps"][:max_steps]:
            tg = "; ".join(f"{t['id'].split('-')[-1]} ({t.get('kind')}, by {t.get('detected_by')}, conf "
                           f"{t.get('confidence')}: " + ", ".join(f"{k}: {v}" for k, v in (t.get("survey_signals") or {}).items())
                           + ")" for t in s["targets"])
            L.append(f"- step {s['step']}: {s['action']} — {s['why']}" + (f" — targets: {tg}" if tg else ""))
    if "validation" in sections:
        v = fd["validation"]
        L += ["### Validation (simulated with the existing data)"] + _methods_md(v["processing"])
        for s in v["steps"][:max_steps]:
            if s["simulable"]:
                L.append(f"- step {s['step']} {s['action']}: {s['outcome']} [{s['validation_method']}]"
                         + (f"; {s['crop_px'][0]}×{s['crop_px'][1]} px cut from {', '.join(s['measured_channels'] or [])}"
                            if s.get("crop_px") else "")
                         + (f"; lands {s['lands_off_target_um']} µm off target"
                            + (" (aimed with the learned offset)" if s["aimed_with_learned_offset"] else "")
                            if s["lands_off_target_um"] is not None else
                            "; recorded with the survey (same frame): no stage offset, lands on the planned position"
                            if s.get("shared_frame") else "; landing position unknown (no ground truth)")
                         + (f"; registration error {s['registration_error_um']} µm"
                            if s["registration_error_um"] is not None else "") + f"; {s['result']}")
            else:
                L.append(f"- step {s['step']} {s['action']}: not simulable ({s['reason']})")
    if "confidence" in sections:
        c = fd["confidence"]
        L.append("### Confidence")
        for m in c["by_detection_method"]:
            if not m["checks"]:
                L.append(f"- detection {m['method']} ({', '.join(m['inputs'])}): {m['n_planned_targets']} planned targets, "
                         "none testable -> untested")
            for ck in m["checks"]:
                L.append(f"- detection {m['method']} ({', '.join(m['inputs'])}) checked by {ck['validation_method']} "
                         f"({', '.join(ck['checks_with'])}): {ck['n_confirmed']}/{ck['n_tested']} confirmed -> {ck['level']}")
        L += [f"- instrument {m['instrument_group']}: {m['n_simulated']}/{m['n_steps']} simulated, outcomes "
              f"{m['outcomes']}, median registration error {m['median_registration_error_um']} µm"
              for m in c["by_measurement_channel"]]
    if "findings" in sections:
        L += ["### Findings"] + [f"- {x}" for x in fd["findings"]]
    return "\n".join(L)


def to_llm_context(d: dict, samples: list[str] | None = None, sections: tuple[str, ...] = SECTIONS,
                   max_steps: int | None = None, max_chars: int | None = None, glossary: bool = True) -> str:
    parts = [f"# CorrAI descriptions ({d['schema']}, generated {d['generated']})", f"Task: {d['task']}"]
    if glossary:
        parts.append("## Outcomes\n" + "\n".join(f"- **{k}**: {v}" for k, v in d["how_to_read"]["outcomes"].items()))
        parts.append("## Confidence rule\n" + "\n".join(f"- **{k}**: {v}" for k, v in
                                                       d["how_to_read"]["confidence_rule"].items()))
    for s, sd in d["samples"].items():
        if samples is not None and s not in samples:
            continue
        for fd in sd["fields"].values():
            parts.append(field_to_text(fd, sections, max_steps))
        rows = sd["across_fields"]["rows"]
        parts.append(f"## {s}: across fields\n" + (sd["across_fields"]["note"] or "") + "\n" + "\n".join(
            f"- {r['field']} (survey {r['survey_pixel_um']} µm px, {r['survey_size_um']} µm): {r['method']} "
            f"{r['n_features']} features; " + (f"checked by {r['validation_method']}: {r['n_confirmed']}/{r['n_tested']} "
                                               f"confirmed -> {r['level']}" if r["validation_method"]
                                               else "no target tested -> untested") for r in rows))
    out = ""
    for p in parts:
        if max_chars and len(out) + len(p) + 2 > max_chars:
            return out + "\n\n[truncated]"
        out += ("\n\n" if out else "") + p
    return out


TOOL_DEFINITION = {
    "name": "corrai_descriptions",
    "description": ("CorrAI measurement-loop descriptions per sample and field: the channels, the detection and "
                    "planning methods with their parameters and what they found, each planned measurement with the "
                    "signals that chose it, how each was simulated and validated and the result, and confidence from "
                    "the counts of confirmed targets. Call without arguments to list samples and fields."),
    "input_schema": {"type": "object", "properties": {
        "sample": {"type": "string", "description": "sample name"},
        "field": {"type": "string", "description": "field name (all fields of the sample if omitted)"},
        "section": {"type": "string", "enum": list(SECTIONS), "description": "one section (all if omitted)"},
        "max_steps": {"type": "integer", "description": "list at most this many plan / validation steps"}}},
}


def run_tool(d: dict, args: dict[str, Any]) -> str:
    s = args.get("sample")
    if not s:
        return "Available (sample / field): " + ", ".join(f"{a}/{b}" for a, b in fields(d))
    if s not in d["samples"]:
        return f"Unknown sample {s!r}. Available: {', '.join(d['samples'])}"
    fs = d["samples"][s]["fields"]
    names = [args["field"]] if args.get("field") else list(fs)
    missing = [n for n in names if n not in fs]
    if missing:
        return f"Unknown field(s) {missing} for {s}. Available: {', '.join(fs)}"
    secs = (args["section"],) if args.get("section") else SECTIONS
    return "\n\n".join(field_to_text(fs[n], secs, args.get("max_steps")) for n in names)
