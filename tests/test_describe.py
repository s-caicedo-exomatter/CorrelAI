"""Task-4 descriptions: built from measurement-loop results, for any sample."""
import json
import re
from pathlib import Path

import pytest

from corrai.describe import (METHODS, SECTIONS, TOOL_DEFINITION, build_descriptions, describe_field, load_descriptions,
                             run_tool, to_llm_context)
from corrai.describe.methods import confidence_level, describe_method

PIPELINE = Path(__file__).resolve().parents[1] / "report" / "pipeline"


def _synthetic_result() -> dict:
    """A loop result for an invented sample, shaped like run_pipeline.py's output."""
    feat = {"id": "foil-a-T001", "kind": "pit", "source": "topography", "method": "detect.bsd_sfs_relief",
            "confidence": 0.9, "area_um2": 2.0, "centroid_um": [1.0, 2.0], "properties": {"mean_relief_nm": -40.0},
            "survey_evidence": {"bsd_sfs_height_survey": {"verdict": "pit"}},
            "reference_evidence": {"afm": {"verdict": "confirms"}}, "flags": []}
    record = {"sample": "foil", "field": "a", "material": None, "survey_path": "BSD", "survey_path_reason": "has BSD",
              "reference_channel": "se", "ground_truth_registration": {"AFM": {"status": "registered", "psr": 12.0,
                                                                              "correction_vs_stage_um": [1, 2]}},
              "channels": [{"key": "se", "modality": "SE", "group": "REF", "role": "survey", "pixel_um": 0.02,
                            "size_um": [20, 20]},
                           {"key": "afm_h", "modality": "AFM_HEIGHT", "group": "AFM", "role": "measurement",
                            "pixel_um": 0.04, "size_um": [10, 10]}],
              "methods": [describe_method("detect.bsd_sfs_relief", {"scale_um": 3.0, "k": 3.0}),
                          describe_method("plan.combined", {"max_scan_um": 10}),
                          describe_method("simulate.crop_register", {}),
                          describe_method("validate.afm_relief_sign", {})],
              "features": {"n_by_method_and_kind": {"detect.bsd_sfs_relief": {"pit": 1}}, "planned": [feat]}}
    plan = [{"step": 1, "action": "AFM topography scan", "scan_box_um": [0, 0, 3, 3], "why": "BSD relief -40 nm",
             "members": ["foil-a-T001"], "est_time_min": 2.0},
            {"step": 2, "action": "EDS point spectrum", "position_um": [5, 5], "why": "contrast", "members": []}]
    steps = [{"step": 1, "action": "AFM topography scan", "members": ["foil-a-T001"], "simulable": True, "group": "AFM",
              "crop_px": [0, 75, 0, 75], "registration": {"psr": 9.0}, "error_um": 0.1, "aim_error_um": 1.5,
              "aimed_with_correction": False, "position_source": "registration",
              "score": {"outcome": "confirmed", "validation_method": "validate.afm_relief_sign", "afm_key": "afm_h",
                        "measured_channels": ["afm_h"], "per_feature": {"foil-a-T001": "pit: AFM -38 nm -> confirms"},
                        "member_results": {"foil-a-T001": {"tested": True, "confirmed": True}}}},
             {"step": 2, "action": "EDS point spectrum", "members": [], "simulable": False, "group": None,
              "category": "no existing data", "reason": "no existing data for 'EDS point spectrum'", "score": {}}]
    summary = {"plan_time_min": 3.0, "not_simulable": {"no existing data": 1}, "aim_error_um_stage_only": 1.5,
               "aim_error_um_after_learning": None, "registration_error_um_median": 0.1}
    return {"summary": summary, "plan": plan, "steps": steps, "record": record}


def test_any_sample_is_described_from_its_record_only():
    d = describe_field(_synthetic_result())
    assert d["sample"] == "foil" and set(SECTIONS) <= set(d)
    assert d["detection"]["methods"][0]["description"].startswith("Relief features")
    assert d["planning"]["steps"][0]["targets"][0]["survey_signals"] == {"bsd_sfs_height_survey": "pit"}
    v = d["validation"]["steps"]
    assert v[0]["crop_px"] == [75, 75] and v[0]["validation_method"] == "validate.afm_relief_sign"
    assert v[1]["simulable"] is False and "no existing data" in v[1]["reason"]
    ck = d["confidence"]["by_detection_method"][0]["checks"][0]
    assert (ck["n_tested"], ck["n_confirmed"], ck["level"], ck["checks_with"]) == (1, 1, "medium", ["afm_h"])
    assert any("1 of 1 confirmed" in f for f in d["findings"])


def test_confidence_rule():
    assert confidence_level(0, 0) == "untested"
    assert confidence_level(2, 2) == "medium" and confidence_level(2, 1) == "low"
    assert confidence_level(5, 4) == "high" and confidence_level(4, 2) == "medium" and confidence_level(5, 2) == "low"
    assert all(m["stage"] in ("detection", "planning", "simulation", "validation") for m in METHODS.values())


@pytest.mark.skipif(not any(PIPELINE.glob("*_*.json")), reason="run scripts/run_pipeline.py first")
def test_pipeline_results_are_described(tmp_path):
    """The committed loop results (written by run_pipeline.py with their record) describe every field."""
    d = build_descriptions(PIPELINE)
    assert {(s, f) for s, sd in d["samples"].items() for f in sd["fields"]} >= {
        ("brass", "main"), ("polymer", "fine"), ("polymer", "broad"), ("wire", "wire10")}
    for s, sd in d["samples"].items():
        for f, fd in sd["fields"].items():
            r = json.loads((PIPELINE / f"{s}_{f}.json").read_text())
            assert len(fd["planning"]["steps"]) == len(r["plan"]) == len(fd["validation"]["steps"])
            assert fd["detection"]["methods"] and fd["validation"]["processing"]
            for m in fd["detection"]["methods"] + fd["planning"]["methods"] + fd["validation"]["processing"]:
                assert not re.search(r"\{[a-z_]+\}", m["description"]), (s, f, m["id"])   # every parameter filled
            for st in fd["validation"]["steps"]:
                assert st["simulable"] is False or st["validation_method"] in METHODS
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d, allow_nan=False))
    d2 = load_descriptions(p)
    assert "wire / wire10" in to_llm_context(d2, samples=["wire"]) and "brass /" not in to_llm_context(d2, samples=["wire"])
    assert TOOL_DEFINITION["name"] == "corrai_descriptions"
    assert "wire/wire10" in run_tool(d2, {})
    assert "### Validation" in run_tool(d2, {"sample": "polymer", "field": "fine", "section": "validation"})
    assert "Unknown sample" in run_tool(d2, {"sample": "nope"})
