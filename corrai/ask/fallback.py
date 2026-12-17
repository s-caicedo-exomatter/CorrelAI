"""Offline answers without an LLM: a keyword parser that calls the same tools.

Covers the common question shapes (find features with relief/composition
filters, where to measure roughness, the measurement plan, the loop results,
what the contrast means). Use it when no API key is available; the answers are
plainer but rest on exactly the same tool results.
"""
from __future__ import annotations

import re

from .llm import Answer
from .tools import EVIDENCE, FIELDS, call_tool

_FIELD_WORDS = [("wire/wire10", ("wire", "nb3sn", "niobium", "filament", "superconduct", " nb", "nb-", " sn")),
                ("polymer/broad", ("broad",)),
                ("polymer/fine", ("polymer", " ps", "ldpe", "polyethylene", "polystyrene", "soft", "stiff", "fire")),
                ("brass/main", ("brass", " cu", "cu-", "copper", " zn", "zn-", "zinc", "inclusion"))]
_KINDS = {"pit": ("pit", "hole", "depression", "dent"), "protrusion": ("protrusion", "bump", "raised", "particle",
          "hill", "peak"), "groove": ("groove", "scratch", "trench"), "ridge": ("ridge",)}


def _field(q: str) -> str | None:
    for key, words in _FIELD_WORDS:
        if any(w in q for w in words):
            return key
    return None


def _evidence(q: str, field: str) -> list[dict]:
    ev = []
    rich = lambda el: re.search(rf"\b{el}[- ]?(rich|enriched|heavy)", q) or re.search(rf"\b(rich|high) in {el}\b", q)
    poor = lambda el: re.search(rf"\b{el}[- ]?(poor|depleted|lean)", q) or re.search(rf"\b(poor|low) in {el}\b", q)
    if field == "brass/main":
        if rich("cu") or rich("copper") or poor("zn") or poor("zinc"):
            ev.append({"name": "eds_Cu_fraction", "level": "high"})
        elif rich("zn") or rich("zinc") or poor("cu") or poor("copper"):
            ev.append({"name": "eds_Cu_fraction", "level": "low"})
        if "bright" in q:
            ev.append({"name": "bsd_phase", "level": "high"})
        elif "dark" in q:
            ev.append({"name": "bsd_phase", "level": "low"})
    if field and field.startswith("polymer"):
        if re.search(r"\bsoft", q):
            ev.append({"name": "fire_log_stiffness", "level": "low"})
        elif re.search(r"\b(stiff|hard)", q):
            ev.append({"name": "fire_log_stiffness", "level": "high"})
    if field == "wire/wire10":
        for el, name in (("cu", "eds_Cu"), ("copper", "eds_Cu"), ("nb", "eds_Nb"), ("niobium", "eds_Nb"),
                         ("sn", "eds_Sn"), ("tin", "eds_Sn")):
            if rich(el):
                ev.append({"name": name, "level": "high"})
            elif poor(el):
                ev.append({"name": name, "level": "low"})
    return ev


def _fmt_feature(f: dict) -> str:
    x, y = f["position_um"]
    bits = [f"{f['id']} ({f['kind']}, confidence {f.get('confidence', 0):.2f}) at ({x:.1f}, {y:.1f}) µm"]
    if "mean_relief_nm" in f:
        rel = "relative" in str(f.get("relief_scale", ""))
        bits.append(f"relief {f['mean_relief_nm']:+.0f}" + (" (relative units)" if rel else " nm"))
    afm = f.get("evidence", {}).get("afm", {}).get("verdict")
    if afm:
        bits.append(f"AFM {afm}")
    for name, e in f.get("evidence", {}).items():
        p = e.get("level_percentile_in_field")
        if p is None or name not in EVIDENCE or name == "bsd_phase":
            continue
        desc, hi, lo = EVIDENCE[name]
        bits.append(f"{hi} than {100 * p:.0f} % of the field" if p >= 0.5 else
                    f"{lo} than {100 * (1 - p):.0f} % of the field")
    rec = (f.get("recommended") or [{}])[0].get("action")
    if rec:
        bits.append(f"next: {rec}")
    return "; ".join(bits)


def format_paper(p: dict) -> str:
    """One line per paper: title (year) · authors · source, linked when a URL or DOI is known."""
    t = p.get("title", "untitled")
    t = f"[{t}]({p['url']})" if p.get("url") else t
    return " · ".join(filter(None, [f"{t}" + (f" ({p['year']})" if p.get("year") else ""),
                                    p.get("authors"), p.get("source")]))


def answer_offline(question: str, report_dir: str = "report") -> Answer:
    """Answer ``question`` with keyword rules and the CorrAI tools (no LLM)."""
    q = " " + question.lower() + " "
    fld = _field(q)
    calls = []

    def run(name, **kw):
        calls.append({"tool": name, "input": kw})
        return call_tool(report_dir, name, kw)

    want_papers = bool(re.search(r"\b(papers?|literature|references?|publications?|cite|citations?)\b", q))
    if want_papers and fld is not None and re.search(r"\b(where|measure|find|feature|region|pit|protrusion|rough)", q):
        main = answer_offline(re.sub(r"(?i)\bcite\b.*$", "", question).strip() or question, report_dir)
        m = re.search(r"(?i)\b(?:paper|papers|literature|reference)\s+(?:on|about|for|supporting)\s+(.+?)[.?!]*$", question)
        topic = m.group(1) if m else ("BSD quadrant topography reconstruction" if "brass" in q or "bsd" in q
                                      else question)
        r = call_tool(report_dir, "literature", {"query": topic, "limit": 2})
        calls = main.tool_calls + [{"tool": "literature", "input": {"query": topic, "limit": 2}}]
        extra = (r["error"] if "error" in r else "\n".join(f"- {format_paper(p)}" for p in r["papers"]))
        return Answer(main.text + f"\n\n**Supporting literature (Valency MCP Bond, \"{topic}\"):**\n\n" + extra,
                      calls, main.feature_ids, main.field, "offline")
    if want_papers:
        topic = re.sub(r"\b(find|search|give|show|me|papers?|literature|references?|publications?|on|about|for|"
                       r"cite|citations?|the|some|any|please)\b", " ", question, flags=re.I)
        r = run("literature", query=" ".join(topic.split()) or question, limit=5)
        if "error" in r:
            return Answer(r["error"], calls, [], fld, "offline")
        lines = [f"- {format_paper(p)}" for p in r["papers"]] or ["- no paper returned"]
        return Answer(f"**Papers from Valency MCP Bond** ({r['query']}):\n\n" + "\n".join(lines), calls, [], fld,
                      "offline")
    if fld is None:
        r = run("list_fields")
        lines = [f"- {x['field']}: {x['material']}; {x['relief_features']} relief and {x['composition_features']} "
                 f"composition features, {x['plan_steps']} planned measurements" for x in r["fields"]]
        return Answer("Which field? The question names no sample. Available:\n" + "\n".join(lines), calls, [], None,
                      "offline")
    if re.search(r"\b(loop|offset|alignment|land|simulat)", q):
        r = run("loop_results", field=fld)
        return Answer(r.get("headline") or r.get("note", ""), calls, [], fld, "offline")
    if re.search(r"\b(why|explain|contrast mean|what does .* contrast)", q):
        r = run("explain_contrast", field=fld)
        return Answer("\n".join(f"- {n}" for n in r["notes"]), calls, [], fld, "offline")
    if re.search(r"\b(plan|next measurement|what should i measure|which measurement)", q) and "rough" not in q:
        action = "AFM" if "afm" in q else "EDS" if "eds" in q else "FIRE" if "fire" in q else None
        r = run("measurement_plan", field=fld, action=action, top=8)
        lines = [f"{p['step']}. {p['action']} ({p.get('est_time_min', 0):.0f} min): {p.get('why', '')}"
                 for p in r["steps"]]
        return Answer(f"{fld}: {r['n_steps']} planned steps, {r['total_time_min']} min in total. First steps:\n"
                      + "\n".join(lines), calls, [], fld, "offline")

    kinds = [k for k, words in _KINDS.items() if any(re.search(rf"\b{w}", q) for w in words)] or None
    m = re.search(r"(\d+(?:\.\d+)?)\s*nm", q)
    min_rel = float(m.group(1)) if m else (15.0 if re.search(r"\b(relief|topograph|height|deep|tall)", q) else None)
    ev = _evidence(q, fld)
    source = "composition" if re.search(r"\b(phase|compositional object)", q) and not kinds else "any"
    r = run("find_features", field=fld, kinds=kinds, min_abs_relief_nm=min_rel, evidence=ev, source=source, top=5)
    if "error" in r:
        return Answer(r["error"], calls, [], fld, "offline")
    ids = [f["id"] for f in r["features"]]
    crit = ", ".join(filter(None, [", ".join(kinds) if kinds else "",
                                   f"|relief| ≥ {min_rel:g} nm" if min_rel else "",
                                   ", ".join(f"{n} {v}" for n, v in r["criteria"]["evidence"].items())]))
    if not ids:
        txt = f"{fld}: no feature matches ({crit or 'no filter'})." + (f" {r['note']}" if r.get("note") else "")
        return Answer(txt, calls, [], fld, "offline")
    lines = [f"- {_fmt_feature(f)}" for f in r["features"]]
    txt = f"**{fld}: {r['n_found']} feature(s) match** ({crit or 'top ranked'}):\n\n" + "\n".join(lines)
    if re.search(r"\b(rough\w*|rq)\b", q):
        rr = run("roughness", field=fld, feature_ids=ids[:3])
        adv = []
        for a in rr["advice"]:
            if a.get("action") == "AFM roughness scan":
                b = a["scan_box_um"]
                adv.append(f"- {a['id']}: new AFM scan of {b[2]:.1f} µm at ({b[0]:.1f}, {b[1]:.1f}) µm, "
                           f"{a['pixel_um'] * 1e3:.0f} nm pixels ({a['pixels']} lines)")
            elif "rq_afm_inside_nm" in a:
                adv.append(f"- {a['id']}: {a['action']}, Rq = {a['rq_afm_inside_nm']} nm from the registered AFM")
        txt += "\n\n**Where to measure roughness:**\n\n" + "\n".join(adv)
    return Answer(txt, calls, ids, fld, "offline")


def answer(question: str, report_dir: str = "report", use_llm: bool | None = None, **kw) -> Answer:
    """Claude if an API key and the ``anthropic`` package are available (or ``use_llm=True``),
    otherwise the offline keyword answer."""
    import os
    if use_llm is None:
        use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if use_llm:
        try:
            from .llm import ask
            return ask(question, report_dir, **kw)
        except ImportError:
            a = answer_offline(question, report_dir)
            a.text = "_(ANTHROPIC_API_KEY is set but the `anthropic` package is missing: `pip install anthropic`. " \
                     "Offline answer below.)_\n\n" + a.text
            return a
    return answer_offline(question, report_dir)


__all__ = ["answer", "answer_offline", "FIELDS"]
