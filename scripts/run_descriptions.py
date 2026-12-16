"""Task 4: describe every measurement-loop result (``report/pipeline/*.json``, written by
``run_pipeline.py`` with its ``record``) as JSON for Python / LLM use, plus a Markdown rendering.

Works for any sample the loop has run on. Run after ``run_pipeline.py``::

    python scripts/run_descriptions.py
    # -> report/descriptions/descriptions.json, report/descriptions/descriptions.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corrai.describe import build_descriptions, to_llm_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", default="report/pipeline")
    ap.add_argument("--out", default="report/descriptions")
    args = ap.parse_args()
    d = build_descriptions(args.pipeline)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "descriptions.json").write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (out / "descriptions.md").write_text(to_llm_context(d) + "\n")
    n = sum(len(s["fields"]) for s in d["samples"].values())
    print(f"{n} fields of {', '.join(d['samples'])} -> {out}/descriptions.json, descriptions.md")


if __name__ == "__main__":
    main()
