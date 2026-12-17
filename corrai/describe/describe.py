"""Describe a measurement-loop result (``report/pipeline/<sample>_<field>.json``) for any sample.

For each field: which channels it has and which were used to detect and to check; the detection and
planning methods with their parameters and what they found; each planned step with the signals that
chose it; how each step was simulated and scored, and what came out; and confidence per detection
method and measurement channel, from the counts of confirmed targets (``methods.CONFIDENCE_RULE``).
Across the fields of one sample, the same numbers side by side by pixel size and field of view.

Every statement is built from the result file: the methods' descriptions come from
:data:`.methods.METHODS`; findings are counts and values, never interpretations.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .methods import CONFIDENCE_RULE, METHODS, OUTCOMES, confidence_level, describe_method

SCHEMA = "corrai.descriptions/2"
#: replaces simulate_step's reason where it would describe something the loop does not do
NOT_SIMULABLE_TEXT = {"point spectrum": "EDS point spectrum: the loop has no exported element maps of this field to "
                                        "read a spot from, so it is not simulated"}
TASK = ("Apply feature detection and measurement planning to the datasets. Describe which signals support each "
        "conclusion and how confidence changes across channels and scan scales.")


def _round(v: Any, nd: int = 3) -> Any:
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, nd)
    if isinstance(v, dict):
        return {k: _round(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def _where(p: dict) -> dict:
    if p.get("scan_box_um"):
        x, y, w, h = p["scan_box_um"]
        return {"box_um": _round([x, y, w, h], 2)}
    if p.get("position_um"):
        return {"position_um": _round(list(p["position_um"]), 2)}
    return {}


def _target(f: dict | None, fid: str) -> dict:
    if f is None:
        return {"id": fid}
    return {"id": fid, "kind": f["kind"], "detected_by": f["method"], "confidence": f["confidence"],
            "area_um2": f["area_um2"],
            "survey_signals": {k: v.get("verdict") for k, v in f["survey_evidence"].items()},
            "flags": f["flags"]}


def _result_text(sc: dict) -> str:
    """What the scoring found, from the step's score (code-generated values only)."""
    if sc.get("per_feature"):
        return "; ".join(f"{k.split('-')[-1]}: {v}" for k, v in sc["per_feature"].items())
    if "zscore_vs_ring" in sc:
        z = sc["zscore_vs_ring"]
        return (f"{sc.get('map')}: contrast vs ring " + ", ".join(f"{k.split('-')[-1]} z={v:+.1f}" for k, v in z.items())
                if z else f"{sc.get('map')}: no member covered by the registered map")
    if "both_phases" in sc:
        if "phase_fractions" in sc:          # reference phases (e.g. k-means on all element maps)
            fr = sc["phase_fractions"]
            return (", ".join(f"{k} {v:.0%}" for k, v in fr.items())
                    + f" of the map; two reference phases: {sc['both_phases']}")
        fr = {k.replace("_fraction", ""): v for k, v in sc.items() if k.endswith("_fraction")}
        return (", ".join(f"{k} {v:.0%}" for k, v in fr.items()) + f" of the map; both phases: {sc['both_phases']}")
    if "measured_spot" in sc:
        m, p = sc["measured_spot"], sc.get("planned_spot", {})
        return (f"lands {sc.get('landing_error_um', float('nan')):.2f} µm from the planned spot; measured "
                f"{m.get('phase')} (purity {m.get('purity', float('nan')):.2f}); planned spot {p.get('phase')}")
    return sc.get("note", "")


def describe_field(result: dict) -> dict:
    """Description of one pipeline result (needs its ``record``)."""
    rec, plan, steps, summ = result["record"], result["plan"], result["steps"], result["summary"]
    feats = {f["id"]: f for f in rec["features"]["planned"]}
    methods = {m["id"]: m for m in rec["methods"]}
    by_stage = defaultdict(list)
    for m in rec["methods"]:
        by_stage[m["stage"]].append(m)

    # ---------------------------------------------------------------- data
    survey_ch = [c for c in rec["channels"] if c["role"] == "survey"]
    meas = defaultdict(list)
    for c in rec["channels"]:
        if c["role"] == "measurement":
            meas[c["group"] or c["modality"]].append(c)
    used_for_detection = sorted({i for m in by_stage["detection"] for i in m["inputs"]})
    data = {"reference_channel": rec["reference_channel"],
            "survey_channels": [{k: c.get(k) for k in ("key", "modality", "pixel_um", "size_um")} for c in survey_ch],
            "modalities_used_for_detection": used_for_detection,
            "measurement_channels": {g: [{k: c.get(k) for k in ("key", "modality", "pixel_um", "size_um", "shape")
                                          if c.get(k) is not None} for c in cs] for g, cs in meas.items()},
            "ground_truth_registration": rec["ground_truth_registration"]}

    # ---------------------------------------------------------------- detection
    n_by = rec["features"]["n_by_method_and_kind"]
    det_text = (f"Survey path: {rec['survey_path']} ({rec['survey_path_reason']}). "
                + "; ".join(f"{mid}: {sum(k.values())} features (" + ", ".join(f"{n} {kind}" for kind, n in k.items())
                            + ")" for mid, k in n_by.items()) + ".")
    detection = {"path": rec["survey_path"], "why_this_path": rec["survey_path_reason"],
                 "methods": by_stage["detection"], "found": n_by, "text": det_text}

    # ---------------------------------------------------------------- planning
    plan_steps = [{"step": p["step"], "action": p["action"], **_where(p), "est_time_min": p.get("est_time_min"),
                   "why": p.get("why", ""), "targets": [_target(feats.get(m), m) for m in p.get("members", [])]}
                  for p in plan]
    by_action = Counter(p["action"] for p in plan)
    planning = {"methods": by_stage["planning"], "material": rec["material"],
                "n_steps_by_action": dict(by_action), "total_time_min": summ.get("plan_time_min"),
                "steps": plan_steps,
                "text": f"{len(plan)} steps (" + ", ".join(f"{n}× {a}" for a, n in by_action.items())
                        + f"), {summ.get('plan_time_min')} min, planned before any slow measurement."}

    # ---------------------------------------------------------------- validation
    val_steps, outcomes = [], defaultdict(Counter)
    for p, x in zip(plan, steps):
        sc = x["score"]
        out = sc.get("outcome", "not simulable")
        outcomes[x["action"]][out] += 1
        row = {"step": x["step"], "action": x["action"], "simulable": x["simulable"], "outcome": out}
        if not x["simulable"]:
            row["reason"] = (NOT_SIMULABLE_TEXT.get(x.get("category")) or x.get("reason") or x.get("category"))
        else:
            row.update({"validation_method": sc.get("validation_method"),
                        "measured_channels": sc.get("measured_channels"),
                        "aimed_with_learned_offset": x.get("aimed_with_correction"),
                        "lands_off_target_um": None if x.get("shared_frame") else _round(x.get("aim_error_um"), 2),
                        "shared_frame": bool(x.get("shared_frame")),
                        "position_from": x.get("position_source"),
                        "registration_error_um": _round(x.get("error_um"), 3),
                        "crop_px": _crop(x.get("crop_px")),
                        "registration_psr": _round((x.get("registration") or {}).get("psr"), 1),
                        "result": _result_text(sc)})
        val_steps.append(row)
    validation = {"processing": by_stage["simulation"] + by_stage["validation"],
                  "outcomes_by_action": {a: dict(c) for a, c in outcomes.items()},
                  "not_simulable_reasons": summ.get("not_simulable", {}), "steps": val_steps}

    # ---------------------------------------------------------------- confidence (from counts)
    tested = defaultdict(lambda: [0, 0])          # (detection method, validation method) -> [tested, confirmed]
    by_kind = defaultdict(lambda: [0, 0])         # (detection method, validation method, kind)
    checked_on = defaultdict(set)                 # (detection method, validation method) -> maps / channels read
    for x in steps:
        vm = x["score"].get("validation_method")
        read = x["score"].get("map") or x["score"].get("afm_key")
        for fid, r in (x["score"].get("member_results") or {}).items():
            if not r.get("tested"):
                continue
            f = feats.get(fid)
            mid = f["method"] if f else "unknown"
            tested[(mid, vm)][0] += 1
            if read:
                checked_on[(mid, vm)].add(read)
            elif vm in METHODS:
                checked_on[(mid, vm)].update(METHODS[vm]["inputs"])
            tested[(mid, vm)][1] += bool(r.get("confirmed"))
            if f:
                by_kind[(mid, vm, f["kind"])][0] += 1
                by_kind[(mid, vm, f["kind"])][1] += bool(r.get("confirmed"))
    planned_by_method = Counter(feats[m]["method"] for p in plan for m in p.get("members", []) if m in feats)
    conf_methods = []
    for mid in n_by:
        checks = [{"validation_method": vm, "checks_with": sorted(checked_on[(mid, vm)]),
                   "n_tested": v[0], "n_confirmed": v[1], "level": confidence_level(*v),
                   "by_kind": {k: {"n_tested": w[0], "n_confirmed": w[1], "level": confidence_level(*w)}
                               for (m2, vm2, k), w in by_kind.items() if m2 == mid and vm2 == vm}}
                  for (m1, vm), v in tested.items() if m1 == mid]
        conf_methods.append({"method": mid, "inputs": METHODS[mid]["inputs"], "n_features": sum(n_by[mid].values()),
                             "n_planned_targets": planned_by_method.get(mid, 0), "checks": checks,
                             "level": "untested" if not checks else None})
    conf_channels = []
    for g in sorted({x.get("group") for x in steps if x.get("group")}):
        xs = [x for x in steps if x.get("group") == g]
        sim = [x for x in xs if x["simulable"]]
        aimed = [x for x in sim if not x.get("shared_frame")]          # shared frame: nothing was aimed
        errs = [x["error_um"] for x in sim if x.get("error_um") is not None]
        aim0 = [x["aim_error_um"] for x in aimed if x.get("aim_error_um") is not None and not x["aimed_with_correction"]]
        aim1 = [x["aim_error_um"] for x in aimed if x.get("aim_error_um") is not None and x["aimed_with_correction"]]
        conf_channels.append({"instrument_group": g, "n_steps": len(xs), "n_simulated": len(sim),
                              "outcomes": dict(Counter(x["score"].get("outcome", "not simulable") for x in xs)),
                              "median_registration_error_um": _round(_median(errs), 3),
                              "median_lands_off_target_um_stage_only": _round(_median(aim0), 2),
                              "median_lands_off_target_um_after_learning": _round(_median(aim1), 2),
                              "full_map_registration": rec["ground_truth_registration"].get(g, {}).get("status")})
    confidence = {"rule": CONFIDENCE_RULE, "by_detection_method": conf_methods, "by_measurement_channel": conf_channels}

    # ---------------------------------------------------------------- findings (sentences from numbers)
    sim_n = sum(x["simulable"] for x in steps)
    findings = [det_text, planning["text"],
                f"{sim_n} of {len(steps)} steps could be simulated with the existing data"
                + (" (not simulable: " + ", ".join(f"{n}× {r}" for r, n in summ.get("not_simulable", {}).items()) + ")"
                   if summ.get("not_simulable") else "") + "."]
    for a, c in outcomes.items():
        findings.append(f"{a}: " + ", ".join(f"{n} {o}" for o, n in c.items()) + ".")
    for cm in conf_methods:
        if not cm["checks"]:
            findings.append(f"Targets from {cm['method']}: none of the {cm['n_planned_targets']} planned could be "
                            "tested with the existing data -> confidence untested.")
        for ck in cm["checks"]:
            findings.append(f"Targets from {cm['method']} checked by {ck['validation_method']}: {ck['n_confirmed']} of "
                            f"{ck['n_tested']} confirmed -> confidence {ck['level']}"
                            + ("".join(f"; {k}: {v['n_confirmed']}/{v['n_tested']}" for k, v in ck["by_kind"].items())
                               if len(ck["by_kind"]) > 1 else "") + ".")
    if summ.get("aim_error_um_stage_only") is not None:
        findings.append(f"Scans landed {summ['aim_error_um_stage_only']} µm (median) from their targets with stage "
                        "coordinates" + (f", {summ['aim_error_um_after_learning']} µm after learning the stage offset "
                                         f"from the first confidently registered scan"
                                         if summ.get("aim_error_um_after_learning") is not None else "")
                        + (f"; registration error {summ['registration_error_um_median']} µm."
                           if summ.get("registration_error_um_median") is not None else "."))
    return _round({"sample": rec["sample"], "field": rec["field"], "material": rec["material"], "data": data,
                   "detection": detection, "planning": planning, "validation": validation,
                   "confidence": confidence, "findings": findings})


def _crop(c) -> list | None:
    """[rows, cols] of the crop cut from the existing map (crop_px = r0, r1, c0, c1)."""
    return None if not c else [int(c[1]) - int(c[0]), int(c[3]) - int(c[2])]


def _median(v: list) -> float | None:
    if not v:
        return None
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def across_fields(fields: dict[str, dict]) -> dict:
    """The fields of one sample side by side: survey pixel and field of view, features and confirmations per
    detection method. Only numbers; with one field, a note that no scale comparison is possible."""
    rows = []
    for name, d in fields.items():
        sc = d["data"]["survey_channels"]
        ref = next((c for c in sc if c["key"] == d["data"]["reference_channel"]), sc[0] if sc else {})
        for cm in d["confidence"]["by_detection_method"]:
            for ck in cm["checks"] or [{"validation_method": None, "n_tested": 0, "n_confirmed": 0, "level": "untested"}]:
                rows.append({"field": name, "survey_pixel_um": ref.get("pixel_um"), "survey_size_um": ref.get("size_um"),
                             "method": cm["method"], "n_features": cm["n_features"],
                             "validation_method": ck["validation_method"], "n_tested": ck["n_tested"],
                             "n_confirmed": ck["n_confirmed"], "level": ck["level"]})
    return {"rows": rows, "note": None if len(fields) > 1 else
            "one field in the loop for this sample: no comparison across scan scales"}


def build_descriptions(pipeline_dir: str | Path = "report/pipeline") -> dict:
    """Descriptions of every pipeline result with a ``record`` in ``pipeline_dir``, grouped by sample."""
    samples: dict[str, dict] = {}
    for p in sorted(Path(pipeline_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if "record" not in r:
            continue
        d = describe_field(r)
        d["source"] = str(p)
        samples.setdefault(d["sample"], {"fields": {}})["fields"][d["field"]] = d
    for s in samples.values():
        s["across_fields"] = across_fields(s["fields"])
    return {"schema": SCHEMA, "task": TASK, "generated": _dt.date.today().isoformat(),
            "how_to_read": {
                "per field": "data (channels; which were used to detect), detection (methods, parameters, what was "
                             "found), planning (methods; each step with the signals of its targets), validation "
                             "(how each step was simulated and scored, and the result), confidence (counts of "
                             "confirmed targets per detection method and per instrument), findings (sentences built "
                             "from those numbers)",
                "survey vs reference signals": "survey_signals are from the fast channels that chose the target; "
                                               "reference evidence (AFM/EDS/FIRE) is never used to plan",
                "outcomes": OUTCOMES, "confidence_rule": CONFIDENCE_RULE},
            "methods": {mid: describe_method(mid) for mid in METHODS},
            "samples": samples}
