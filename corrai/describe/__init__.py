"""Task 4: describe the measurement loop's results for any sample.

``scripts/run_pipeline.py`` writes a ``record`` (channels, methods and parameters, planned features) with
each result; :func:`build_descriptions` turns ``report/pipeline/*.json`` into one description per field
(``scripts/run_descriptions.py`` writes ``report/descriptions/descriptions.json``); :mod:`.access` reads,
filters and renders it for an LLM. Method descriptions live in :mod:`.methods`.
"""
from .access import SECTIONS, TOOL_DEFINITION, field_to_text, fields, get_section, load_descriptions, run_tool, \
    to_llm_context
from .describe import build_descriptions, describe_field
from .methods import CONFIDENCE_RULE, METHODS, OUTCOMES

__all__ = ["build_descriptions", "describe_field", "load_descriptions", "get_section", "fields", "to_llm_context",
           "field_to_text", "TOOL_DEFINITION", "run_tool", "SECTIONS", "METHODS", "OUTCOMES", "CONFIDENCE_RULE"]
