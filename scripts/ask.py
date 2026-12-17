"""Ask CorrAI a question in plain language.

    python scripts/ask.py "Cu-rich regions with notable relief in brass: where should I measure roughness?"
    python scripts/ask.py --offline "softer protrusions in the polymer"
    python scripts/ask.py --figure answer.png "Nb-rich pits on the wire"

With ``ANTHROPIC_API_KEY`` set (and the ``anthropic`` package installed), Claude chooses the tools and writes the
answer; otherwise, or with ``--offline``, keyword rules call the same tools. Every number in the answer comes
from the CorrAI reports (run the scripts first), never from the language model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corrai.ask import answer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--report", default="report")
    ap.add_argument("--data", default="Data")
    ap.add_argument("--offline", action="store_true", help="keyword rules only, no LLM")
    ap.add_argument("--model", default=None, help="Claude model (default: $CORRAI_MODEL or claude-sonnet-5-5)")
    ap.add_argument("--figure", default=None, help="save the answer's features on the survey image to this PNG")
    ap.add_argument("--show-tools", action="store_true", help="print the tool calls behind the answer")
    args = ap.parse_args()
    kw = {"model": args.model} if args.model and not args.offline else {}
    a = answer(args.question, args.report, use_llm=False if args.offline else None, **kw)
    print(f"[{a.mode}] {a.text}")
    if args.show_tools:
        print(json.dumps(a.tool_calls, indent=2))
    if args.figure and a.field and a.feature_ids:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from corrai.ask.plot import plot_answer
        ax = plot_answer(a, args.data, args.report)
        ax.figure.savefig(args.figure, dpi=110, bbox_inches="tight")
        plt.close(ax.figure)
        print("figure:", args.figure)


if __name__ == "__main__":
    main()
