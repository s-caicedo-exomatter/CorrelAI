"""Tests for the question layer (corrai/ask): tools, offline answers and the Claude tool-use loop."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from corrai.ask import answer_offline, ask, call_tool, tool_specs
from corrai.ask.tools import FIELDS

REPORT = Path(__file__).resolve().parents[1] / "report"
needs_reports = pytest.mark.skipif(not (REPORT / "features" / "brass_main.json").exists(),
                                   reason="run the scripts first (report/features missing)")


def test_tool_specs_are_valid_claude_tools():
    specs = tool_specs()
    names = {t["name"] for t in specs}
    assert {"find_features", "measurement_plan", "roughness", "list_fields"} <= names
    for t in specs:
        assert t["input_schema"]["type"] == "object" and t["description"]


def test_unknown_tool_and_bad_field_come_back_as_errors():
    assert "error" in call_tool(str(REPORT), "nope", {})
    assert "error" in call_tool(str(REPORT), "find_features", {"field": "granite"})


@needs_reports
def test_challenge_example_question_offline():
    """The challenge example: Cu-rich regions with notable relief, and where to measure roughness."""
    a = answer_offline("Cu-rich regions with notable relief in brass: where should I measure roughness?", str(REPORT))
    assert a.field == "brass/main" and a.feature_ids
    assert "Where to measure roughness" in a.text
    tools = [c["tool"] for c in a.tool_calls]
    assert tools == ["find_features", "roughness"]
    ev = a.tool_calls[0]["input"]["evidence"]
    assert ev == [{"name": "eds_Cu_fraction", "level": "high"}]
    r = call_tool(str(REPORT), "find_features", a.tool_calls[0]["input"])
    for f in r["features"]:                                    # every hit really is Cu-rich with relief
        assert f["evidence"]["eds_Cu_fraction"]["level_percentile_in_field"] >= 0.6
        assert abs(f["mean_relief_nm"]) >= 15


@needs_reports
def test_offline_routes_plan_loop_and_missing_field():
    assert answer_offline("What is the measurement plan for the wire?", str(REPORT)).tool_calls[0]["tool"] \
        == "measurement_plan"
    assert answer_offline("How did the loop go on brass?", str(REPORT)).tool_calls[0]["tool"] == "loop_results"
    a = answer_offline("Where are the deepest pits?", str(REPORT))
    assert a.field is None and "Which field" in a.text


@needs_reports
def test_claude_loop_with_a_fake_client():
    """The tool-use loop runs the tool Claude asks for and returns Claude's final text with the feature ids."""
    class FakeMessages:
        def __init__(self):
            self.calls = []

        def create(self, **kw):
            self.calls.append(kw)
            if len(self.calls) == 1:
                use = SimpleNamespace(type="tool_use", id="toolu_1", name="find_features",
                                      input={"field": "brass/main", "kinds": ["pit"], "top": 2})
                return SimpleNamespace(stop_reason="tool_use", content=[use])
            res = kw["messages"][-1]["content"][0]
            assert res["type"] == "tool_result" and res["tool_use_id"] == "toolu_1"
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Two pits.")])

    fake = SimpleNamespace(messages=FakeMessages())
    a = ask("pits in brass?", str(REPORT), client=fake)
    assert a.text == "Two pits." and a.field == "brass/main" and len(a.feature_ids) == 2
    assert fake.messages.calls[0]["tools"] == tool_specs()
    assert set(FIELDS) >= {a.field}


@pytest.mark.skipif(not (REPORT / "descriptions" / "descriptions.json").exists(),
                    reason="run scripts/run_descriptions.py first")
def test_describe_tool_reads_the_task4_descriptions():
    """The describe tool hands Claude Sebastian's task-4 descriptions (confidence per method and scale)."""
    assert "describe" in {t["name"] for t in tool_specs()}
    r = call_tool(str(REPORT), "describe", {"sample": "brass", "field": "main", "section": "confidence"})
    assert "text" in r and "Confidence" in r["text"]
    assert "Available" in call_tool(str(REPORT), "describe", {})["text"]


@needs_reports
def test_app_views_build(tmp_path):
    """The app's views build from the reports, one per challenge task (the live loop is exercised by test_workflow)."""
    import importlib
    import sys
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(REPORT.parent / "scripts"))
    data = REPORT.parent / "Data"
    if not any(data.glob("*Brass*")):
        pytest.skip("no data")
    app = importlib.import_module("app")
    assert "Task 1" in app.overview_html() and "What the challenge asks" in app.overview_html()
    gal, md = app.task1_view("brass/main")
    assert gal and "Composition" in md
    gal, md = app.task2_view("brass/main")
    assert "error vs AFM" in md
    fig, rows, info = app.task3_field("brass/main")
    assert rows and "measurements" in info
    conf, across, findings = app.task4_view("wire")
    assert "confidence" in conf.lower() or "badge" in conf
