"""Literature from Valency MCP Bond (https://mcp.valency.io/), for the question layer and the app.

Bond is Valency's MCP server over 45 M+ papers and preprints. CorrAI calls it to ground a
recommendation in published methods (e.g. "BSD quadrant topography", "FIRE stiffness mapping"):
measured numbers still come only from CorrAI's own tools, papers only support the method.

Setup: create a token at https://hub.valency.io/settings/access-tokens and set ``VALENCY_TOKEN``
(Colab: the Secrets panel). Without a token every call returns ``{"error": ...}`` and nothing breaks.

Transport: Streamable HTTP + ``Authorization: Bearer <token>``, with the official ``mcp`` Python SDK
(``pip install mcp``). The tool's argument names are read from the schema Bond advertises, so the
client does not hard-code them.
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

BOND_URL = os.environ.get("VALENCY_MCP_URL", "https://mcp.valency.io/")
SEARCH_TOOL = "semantic_search_papers"
QUERY_KEYS = ("query", "q", "text", "search_query", "prompt")
LIMIT_KEYS = ("limit", "max_results", "top_k", "k", "n", "num_results", "page_size")


def token() -> str | None:
    """The Valency bearer token from ``VALENCY_TOKEN`` (or ``VALENCY_API_TOKEN``), else None."""
    return os.environ.get("VALENCY_TOKEN") or os.environ.get("VALENCY_API_TOKEN") or None


def available() -> bool:
    """True when a token is set and the ``mcp`` SDK is installed."""
    if not token():
        return False
    try:
        import mcp
        del mcp
    except ImportError:
        return False
    return True


def build_arguments(schema: dict | None, query: str, limit: int) -> dict:
    """Map (query, limit) onto the argument names of a tool's advertised input schema.

    The query goes to the first known query key (else the first required string property);
    the limit goes to the first known limit key, if the schema has one.
    """
    props = (schema or {}).get("properties") or {}
    required = (schema or {}).get("required") or []
    qkey = next((k for k in QUERY_KEYS if k in props), None)
    if qkey is None:
        qkey = next((k for k in required if (props.get(k) or {}).get("type") == "string"),
                    next((k for k, v in props.items() if (v or {}).get("type") == "string"), "query"))
    args: dict[str, Any] = {qkey: query}
    lkey = next((k for k in LIMIT_KEYS if k in props), None)
    if lkey:
        args[lkey] = int(limit)
    return args


def _schema_of(tool) -> dict:
    """Input schema of an MCP Tool (``inputSchema`` in mcp 1.x, ``input_schema`` in 2.x)."""
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


def _content_to_data(result) -> Any:
    """Turn an MCP CallToolResult into JSON data (structured content, else parsed text blocks)."""
    sc = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if sc:
        return sc
    texts = [getattr(c, "text", "") for c in (getattr(result, "content", None) or []) if getattr(c, "text", None)]
    out = []
    for t in texts:
        try:
            out.append(json.loads(t))
        except (ValueError, TypeError):
            out.append(t)
    return out[0] if len(out) == 1 else out


def _http_transport(url: str, headers: dict):
    """Streamable HTTP client for both SDK generations (mcp 1.x and 2.x)."""
    import mcp.client.streamable_http as sh
    if hasattr(sh, "streamablehttp_client"):                       # mcp 1.x
        return sh.streamablehttp_client(url, headers=headers)
    return sh.streamable_http_client(url, http_client=sh.create_mcp_http_client(headers=headers))  # mcp 2.x


async def _session_call(fn, url: str | None, tok: str):
    url = url or BOND_URL
    from mcp import ClientSession
    async with _http_transport(url, {"Authorization": f"Bearer {tok}"}) as streams:
        read, write = streams[0], streams[1]
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


def _run(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures                       # inside a running loop (Jupyter/Colab, Gradio)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def list_tools(url: str | None = None) -> list[dict]:
    """Names, descriptions and input schemas of the tools Bond advertises."""
    tok = token()
    if not tok:
        raise RuntimeError("set VALENCY_TOKEN (https://hub.valency.io/settings/access-tokens)")

    async def fn(s):
        r = await s.list_tools()
        return [{"name": t.name, "description": t.description, "input_schema": _schema_of(t)} for t in r.tools]
    return _run(_session_call(fn, url, tok))


def call(name: str, arguments: dict, url: str | None = None) -> Any:
    """Call any Bond tool with explicit arguments and return its data."""
    tok = token()
    if not tok:
        raise RuntimeError("set VALENCY_TOKEN (https://hub.valency.io/settings/access-tokens)")

    async def fn(s):
        return _content_to_data(await s.call_tool(name, arguments))
    return _run(_session_call(fn, url, tok))


def _papers(data: Any) -> list[dict]:
    """Find the list of paper records in a Bond response, whatever its envelope."""
    if isinstance(data, list):
        return [p for p in data if isinstance(p, dict)]
    if isinstance(data, dict):
        for k in ("papers", "results", "items", "data", "works", "hits"):
            if isinstance(data.get(k), list):
                return _papers(data[k])
    return []


def _pick(p: dict, *keys):
    return next((p[k] for k in keys if p.get(k) not in (None, "", [])), None)


def compact(p: dict) -> dict:
    """Title, authors, year, venue/source, DOI or id and a link: the fields an answer cites."""
    authors = _pick(p, "authors", "author_names", "author")
    if isinstance(authors, list):
        authors = ", ".join((a.get("name") if isinstance(a, dict) else str(a)) for a in authors[:3]) + \
            (" et al." if len(authors) > 3 else "")
    year = _pick(p, "year", "publication_year")
    date = _pick(p, "published", "publication_date", "date", "created")
    doi = _pick(p, "doi")
    url = _pick(p, "url", "link", "pdf_url", "abs_url") or (f"https://doi.org/{doi}" if doi else None)
    return {k: v for k, v in {
        "title": _pick(p, "title"), "authors": authors,
        "year": year or (str(date)[:4] if date else None),
        "source": _pick(p, "venue", "journal", "source", "category"),
        "id": _pick(p, "id", "paper_id", "arxiv_id"), "doi": doi, "url": url,
    }.items() if v}


def literature(query: str, limit: int = 5, url: str | None = None, _schema: dict | None = None) -> dict:
    """Papers on a method or material from Valency MCP Bond (semantic search).

    Returns ``{"query", "source": "Valency MCP Bond", "papers": [...]}`` or ``{"error": ...}``.
    """
    if not token():
        return {"error": "Valency MCP Bond is not configured: set VALENCY_TOKEN "
                         "(https://hub.valency.io/settings/access-tokens)."}
    try:
        tok = token()

        async def fn(s):
            schema = _schema
            if schema is None:
                tools = {t.name: t for t in (await s.list_tools()).tools}
                if SEARCH_TOOL not in tools:
                    return {"error": f"Bond does not advertise {SEARCH_TOOL}"}
                schema = _schema_of(tools[SEARCH_TOOL])
            data = _content_to_data(await s.call_tool(SEARCH_TOOL, build_arguments(schema, query, limit)))
            return data
        data = _run(_session_call(fn, url, tok))
    except ImportError:
        return {"error": "pip install mcp  (needed to call Valency MCP Bond)"}
    except Exception as e:                                    # network / auth: report, never crash the answer
        return {"error": f"Valency MCP Bond call failed: {type(e).__name__}: {e}"}
    if isinstance(data, dict) and "error" in data and len(data) == 1:
        return data
    papers = [compact(p) for p in _papers(data)][: int(limit)]
    out = {"query": query, "source": "Valency MCP Bond (mcp.valency.io)", "papers": papers}
    if not papers:
        out["raw"] = data if len(json.dumps(data, default=str)) < 4000 else str(data)[:4000]
    return out


# Queries that ground each CorrAI method in the literature (used by the app and the CLI).
METHOD_QUERIES = {
    "BSD quadrant topography": "surface topography reconstruction from four-quadrant backscattered electron detector SEM",
    "BSD composition contrast": "backscattered electron contrast mean atomic number phase segmentation alloy",
    "SEM–AFM registration": "correlative SEM AFM image registration mutual information",
    "FIRE / AFM stiffness on polymer blends": "AFM nanomechanical stiffness mapping polystyrene polyethylene blend",
    "Nb3Sn wire EDS": "Nb3Sn superconducting wire microstructure EDS filament Cu matrix",
    "Adaptive / autonomous microscopy": "autonomous adaptive microscopy machine learning select measurement location",
}
