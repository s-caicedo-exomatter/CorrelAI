"""Answer a natural-language question with Claude calling the CorrAI tools.

Claude only chooses tools and arguments and writes the answer; every number it
may quote comes from a tool result (see :mod:`corrai.ask.tools`). Needs the
``anthropic`` package and an API key in ``ANTHROPIC_API_KEY``; without them use
:func:`corrai.ask.fallback.answer_offline`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from .tools import call_tool, tool_specs

DEFAULT_MODEL = os.environ.get("CORRAI_MODEL", "claude-sonnet-5-5")

SYSTEM = """You answer questions about correlative microscopy data (SEM: SE and BSD; AFM; EDS; FIRE mechanical maps) \
analysed by the CorrAI pipeline on the FusionScope challenge samples (brass, PS/LDPE polymer, Nb3Sn wire).

Rules:
- Use the tools to get every fact and number. Never invent values, positions or feature IDs, and never use outside \
knowledge for measured quantities. If the tools do not hold the answer, say so plainly.
- Name the field, give feature IDs with their stage positions in µm, and say which evidence supports each claim \
(e.g. "AFM confirms −72 nm", "upper 40 % of Cu/(Cu+Zn)").
- When asked where or how to measure, give the recommended measurement (AFM scan box and pixel size, EDS map or \
point, FIRE map) from the tools, with its time estimate.
- For "which signals support this", "how confident" or "how does confidence change across channels and scales",
  use the describe tool and quote its confidence levels and counts.
- When a method or recommendation benefits from published support, call the literature tool (Valency MCP Bond) once and cite 1-2 papers by title and year. Papers support methods only, never measured values.
- Be concise: a short direct answer first, then at most 5 bullet points. Mention a limitation only if it matters \
(e.g. relief in relative units where AFM did not calibrate it, EDS cannot separate PS from LDPE)."""


@dataclass
class Answer:
    """An answer, the tool calls behind it and the feature IDs it rests on."""
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    feature_ids: list[str] = field(default_factory=list)
    field: str | None = None
    mode: str = "claude"


def _ids_and_field(result: Any, acc: list[str]) -> str | None:
    fld = None
    if isinstance(result, dict):
        fld = result.get("field") if isinstance(result.get("field"), str) else None
        for f in result.get("features", []) or []:
            if isinstance(f, dict) and "id" in f and f["id"] not in acc:
                acc.append(f["id"])
        if "id" in result and isinstance(result["id"], str) and result["id"] not in acc:
            acc.append(result["id"])
    return fld


def ask(question: str, report_dir: str = "report", model: str | None = None, client: Any = None,
        max_turns: int = 6, max_tokens: int = 1500) -> Answer:
    """Answer ``question`` with Claude using the CorrAI tools (tool-use loop)."""
    if client is None:
        import anthropic  # imported here so the rest of corrai works without it
        client = anthropic.Anthropic()
    messages: list[dict] = [{"role": "user", "content": question}]
    calls: list[dict] = []
    ids: list[str] = []
    fld = None
    for _ in range(max_turns):
        resp = client.messages.create(model=model or DEFAULT_MODEL, max_tokens=max_tokens, system=SYSTEM,
                                      tools=tool_specs(), messages=messages)
        uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        if resp.stop_reason != "tool_use" or not uses:
            text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
            return Answer(text.strip(), calls, ids, fld)
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in uses:
            out = call_tool(report_dir, b.name, dict(b.input))
            calls.append({"tool": b.name, "input": dict(b.input)})
            fld = _ids_and_field(out, ids) or fld
            results.append({"type": "tool_result", "tool_use_id": b.id,
                            "content": json.dumps(out, default=float)[:20000],
                            **({"is_error": True} if "error" in out else {})})
        messages.append({"role": "user", "content": results})
    return Answer("I could not finish within the tool-call budget; the tool results gathered so far are attached.",
                  calls, ids, fld)
