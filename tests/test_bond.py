"""Valency MCP Bond client: argument mapping, response parsing, the CorrAI tool, and a real MCP round trip
against a local fake Bond server (Streamable HTTP + bearer token), so no network or real token is needed."""
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corrai.ask import bond  # noqa: E402
from corrai.ask.tools import call_tool, tool_specs  # noqa: E402

PAPER = {"title": "Topography from four-quadrant BSE", "authors": [{"name": "A. One"}, {"name": "B. Two"}],
         "publication_date": "2021-05-01", "doi": "10.1000/xyz", "venue": "Ultramicroscopy"}


def test_build_arguments_follows_the_advertised_schema():
    s = {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["query"]}
    assert bond.build_arguments(s, "bse topography", 3) == {"query": "bse topography", "limit": 3}
    s2 = {"type": "object", "properties": {"search_text": {"type": "string"}, "max_results": {"type": "integer"}},
          "required": ["search_text"]}
    assert bond.build_arguments(s2, "x", 7) == {"search_text": "x", "max_results": 7}
    assert bond.build_arguments(None, "x", 2) == {"query": "x"}


def test_compact_and_envelopes():
    c = bond.compact(PAPER)
    assert c["title"].startswith("Topography") and c["year"] == "2021" and c["url"] == "https://doi.org/10.1000/xyz"
    assert c["authors"] == "A. One, B. Two"
    assert bond._papers({"results": [PAPER]}) == [PAPER] and bond._papers([PAPER, "x"]) == [PAPER]


def test_without_token_the_tool_reports_instead_of_failing(monkeypatch):
    monkeypatch.delenv("VALENCY_TOKEN", raising=False)
    monkeypatch.delenv("VALENCY_API_TOKEN", raising=False)
    assert "literature" in {t["name"] for t in tool_specs()}
    r = call_tool("report", "literature", {"query": "bse topography"})
    assert "VALENCY_TOKEN" in r["error"]


def test_offline_routes_paper_questions_to_bond(monkeypatch):
    from corrai.ask import fallback, tools
    seen = {}

    def fake(report_dir, query, limit=5):
        seen["q"] = query
        return {"query": query, "source": "Valency MCP Bond", "papers": [bond.compact(PAPER)]}
    monkeypatch.setitem(tools.TOOLS, "literature", (fake,) + tools.TOOLS["literature"][1:])
    a = fallback.answer_offline("Find papers on BSD quadrant topography reconstruction", "report")
    assert [c["tool"] for c in a.tool_calls] == ["literature"]
    assert "BSD quadrant topography reconstruction" in seen["q"] and "Topography from four-quadrant BSE" in a.text


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def fake_bond():
    """A local MCP server exposing semantic_search_papers over Streamable HTTP, requiring a bearer token."""
    pytest.importorskip("mcp")
    uvicorn = pytest.importorskip("uvicorn")
    try:
        from mcp.server.mcpserver import MCPServer as Server            # mcp 2.x
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Server                 # mcp 1.x
    srv = Server("fake-bond")

    @srv.tool()
    def semantic_search_papers(query: str, limit: int = 10) -> dict:
        """Search by meaning."""
        return {"results": [dict(PAPER, title=f"{PAPER['title']} [{query}]")] * min(limit, 2)}

    app = srv.streamable_http_app()

    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope["headers"]).get(b"authorization", b"")
            if auth != b"Bearer test-token":
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await app(scope, receive, send)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(guarded, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    th.join(5)


def test_round_trip_with_a_fake_bond_server(fake_bond, monkeypatch):
    monkeypatch.setenv("VALENCY_TOKEN", "test-token")
    names = [t["name"] for t in bond.list_tools(fake_bond)]
    assert "semantic_search_papers" in names
    r = bond.literature("bse topography", limit=2, url=fake_bond)
    assert r["papers"] and r["papers"][0]["title"].endswith("[bse topography]") and r["papers"][0]["year"] == "2021"


def test_wrong_token_is_reported(fake_bond, monkeypatch):
    monkeypatch.setenv("VALENCY_TOKEN", "wrong")
    r = bond.literature("x", url=fake_bond)
    assert "failed" in r["error"]


def test_app_papers_panel_uses_bond(fake_bond, monkeypatch):
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.setenv("VALENCY_TOKEN", "test-token")
    monkeypatch.setattr(bond, "BOND_URL", fake_bond)
    app = importlib.import_module("app")
    md = app.papers_view("BSD quadrant topography")
    assert "Topography from four-quadrant BSE" in md and "doi.org" in md


def test_offline_answers_the_question_then_adds_papers(monkeypatch):
    from corrai.ask import fallback, tools
    if not (Path(__file__).resolve().parents[1] / "report" / "features").is_dir():
        pytest.skip("no reports")
    monkeypatch.setitem(tools.TOOLS, "literature",
                        (lambda rd, query, limit=5: {"query": query, "papers": [bond.compact(PAPER)]},)
                        + tools.TOOLS["literature"][1:])
    a = fallback.answer_offline("Cu-rich regions with relief in brass: where to measure roughness? "
                                "Cite one paper on BSD topography.", "report")
    tl = [c["tool"] for c in a.tool_calls]
    assert tl[0] == "find_features" and "roughness" in tl and tl[-1] == "literature"
    assert "feature(s) match" in a.text and "Topography from four-quadrant BSE" in a.text
