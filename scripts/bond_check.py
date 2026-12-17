"""Check the Valency MCP Bond connection and show papers that support CorrAI's methods.

    export VALENCY_TOKEN=...        # https://hub.valency.io/settings/access-tokens
    pip install mcp
    python scripts/bond_check.py                 # lists Bond's tools, then one search per CorrAI method
    python scripts/bond_check.py "Nb3Sn wire EDS"  # one search
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corrai.ask import bond  # noqa: E402
from corrai.ask.fallback import format_paper  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", help="search one topic instead of all CorrAI methods")
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()
    if not bond.token():
        sys.exit("set VALENCY_TOKEN first (https://hub.valency.io/settings/access-tokens)")
    tools = bond.list_tools()
    print(f"Connected to {bond.BOND_URL}: {len(tools)} tools ({', '.join(t['name'] for t in tools[:6])}, ...)")
    queries = {args.query: args.query} if args.query else bond.METHOD_QUERIES
    for name, q in queries.items():
        r = bond.literature(q, limit=args.limit)
        print(f"\n## {name}")
        if "error" in r:
            print("  " + r["error"])
            continue
        for p in r["papers"]:
            print("  - " + format_paper(p))
        if not r["papers"]:
            print("  (no paper list recognised; raw response:)", str(r.get("raw"))[:600])


if __name__ == "__main__":
    main()
