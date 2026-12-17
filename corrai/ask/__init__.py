"""Answer natural-language questions about the analysed fields.

* :mod:`corrai.ask.tools`: tools that read the CorrAI reports (find features, plan, roughness, contrast, loop);
* :mod:`corrai.ask.llm`: Claude chooses the tools and writes the answer (needs ``ANTHROPIC_API_KEY``);
* :mod:`corrai.ask.fallback`: the same tools driven by keyword rules, for use without an API key.

Every number in an answer comes from a tool result, never from the language model.

    from corrai.ask import answer
    print(answer("Cu-rich regions with notable relief in brass: where should I measure roughness?").text)
"""
from .fallback import answer, answer_offline
from .llm import Answer, ask
from .tools import EVIDENCE, FIELDS, call_tool, tool_specs

__all__ = ["Answer", "EVIDENCE", "FIELDS", "answer", "answer_offline", "ask", "call_tool", "tool_specs"]
