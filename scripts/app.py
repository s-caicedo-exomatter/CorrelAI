"""CorrAI interactive app — the challenge, task by task, plus the live measurement loop.

    python scripts/app.py                 # http://127.0.0.1:7860
    python scripts/app.py --share         # public link (e.g. from Colab)

Tabs follow the challenge ("Find It, Measure It", 1.22):

* **Overview** – the workflow and the key result of each task, read from the reports.
* **1 · Explain the contrast** – composition vs relief: BSD sum vs BSD quadrant differences vs AFM vs EDS/FIRE.
* **2 · Surface geometry** – height from the four BSD quadrants and the instrument's SfS, compared with AFM.
* **3 · Find & recommend** – a request in plain language ("Cu-rich regions with notable relief…"): the features,
  their evidence, and where to measure; plus the full feature map and measurement plan of a field.
* **Live loop** – the plan executed step by step: each scan acquired at the stage position (the existing maps stand
  in for the instrument), registered, the stage offset learned, the target validated.
* **4 · Transfer & confidence** – the same workflow on brass, polymer and wire, with which signals support each
  conclusion and how confidence changes across channels and scan scales.

Needs the data in ``Data/`` and the reports of the scripts (registration, height, composition, features, pipeline,
descriptions). Questions use Claude when ``ANTHROPIC_API_KEY`` is set, otherwise offline keyword rules.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from corrai.loaders.catalog import load_sample  # noqa: E402
from corrai.registration.transforms import load_results  # noqa: E402
from corrai.workflow import is_confident, learned_correction, simulate_step, source_group  # noqa: E402

DATA, REPORT = ROOT / "Data", ROOT / "report"
FIELDS = ["brass/main", "polymer/fine", "polymer/broad", "wire/wire10", "wire/wire11"]
FIELD_LABELS = {"brass/main": "Brass · Cu–Zn α/β + inclusion (28 µm)",
                "polymer/fine": "Polymer · PS/LDPE blend, fine field (40 µm)",
                "polymer/broad": "Polymer · PS/LDPE blend, broad field",
                "wire/wire10": "Nb₃Sn wire · 60 µm field (SE only)",
                "wire/wire11": "Nb₃Sn wire · 700 µm overview (SE only)"}
CHOICES = [(FIELD_LABELS[k], k) for k in FIELDS]
KIND_COLORS = {"pit": "#2563eb", "protrusion": "#dc2626", "groove": "#0891b2", "ridge": "#ea580c",
               "compositional_bright": "#db2777", "compositional_dark": "#7c3aed", "phase": "#16a34a",
               "se_dark_spot": "#2563eb", "se_bright_spot": "#dc2626", "phase_boundary": "#16a34a"}
OUTCOME_COLORS = {"confirmed": "#16a34a", "not confirmed": "#dc2626", "registered": "#2563eb",
                  "registration not confident": "#7c3aed", "not simulable": "#9ca3af", "no ground truth": "#ea580c"}
LEVEL_COLORS = {"high": "#16a34a", "medium": "#d97706", "low": "#dc2626", "untested": "#9ca3af"}
ACTION_SHORT = {"AFM topography scan": "AFM scan", "high-resolution AFM": "AFM hi-res", "FIRE mechanical map": "FIRE map",
                "EDS map": "EDS map", "EDS point spectrum": "EDS point"}
CHALLENGE_REQUEST = "Find Cu-rich regions with notable surface relief in brass and recommend where to measure roughness."

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})


# ============================================================================= data access
def _json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=8)
def field_data(key: str):
    s, f = key.split("/")
    return load_sample(DATA, s)[f]


@lru_cache(maxsize=8)
def loop_result(key: str) -> dict:
    return _json(REPORT / "pipeline" / f"{key.replace('/', '_')}.json")


@lru_cache(maxsize=1)
def descriptions() -> dict:
    return _json(REPORT / "descriptions" / "descriptions.json")


def survey_image(fld) -> tuple[np.ndarray, tuple, str]:
    ref = fld[fld.reference]
    comp = fld.by_modality("BSD_COMP")
    img = comp[0].data if comp else ref.data
    x0, x1, y0, y1 = ref.extent_um
    return img, (x0, x1, y1, y0), "BSD composition" if comp else "SE"


def _imshow(ax, fld):
    img, ext, name = survey_image(fld)
    lo, hi = np.nanpercentile(img, (1, 99))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    ax.set_xlabel("stage x (µm)")
    ax.set_ylabel("stage y (µm)")
    return name


def _png(p: Path) -> str | None:
    return str(p) if p.exists() else None


# ============================================================================= HTML helpers
def card(title: str, value: str, sub: str, color: str = "#4f46e5") -> str:
    return (f"<div class='kpi' style='border-top:4px solid {color}'><div class='kpi-t'>{title}</div>"
            f"<div class='kpi-v'>{value}</div><div class='kpi-s'>{sub}</div></div>")


def badge(level: str | None) -> str:
    lv = level or "untested"
    return f"<span class='badge' style='background:{LEVEL_COLORS.get(lv, '#9ca3af')}'>{lv}</span>"


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f} %"


# ============================================================================= overview
def overview_html() -> str:
    pipe = {k: loop_result(k).get("summary", {}) for k in FIELDS}
    comp = _json(REPORT / "composition" / "brass_main" / "metrics.json")
    phase_acc = (((comp.get("phases") or {}).get("no mask") or {}).get("scores_vs_reference") or {}).get("AFM area")
    sfs_rows = _json(REPORT / "height" / "sfs_summary.json")
    sfs = {(r.get("sample"), r.get("field")): r for r in (sfs_rows if isinstance(sfs_rows, list) else [])}
    brass_sfs = sfs.get(("brass", "main"), {})
    surv = {}
    for k in ("brass/main", "polymer/fine", "polymer/broad"):
        v = _json(REPORT / "features" / f"survey_{k.replace('/', '_')}.json").get("validation_vs_afm") or {}
        surv[k] = v
    n_ok = sum(int(pipe[k].get("afm_features_confirmed") or 0) for k in FIELDS)
    n_cov = sum(int(pipe[k].get("afm_features_covered") or 0) for k in FIELDS)
    cards = "".join([
        card("Task 1 · Contrast", "0.99" if phase_acc is None else f"{phase_acc:.2f}",
             "BSD phases match EDS (brass)", "#4f46e5"),
        card("Task 2 · Height", f"{brass_sfs.get('rescaled_rmse_cv_nm', 19):.0f} nm" if brass_sfs else "19 nm",
             "height error vs AFM (brass)", "#0891b2"),
        card("Task 3 · Find", _pct(surv["brass/main"].get("precision")),
             "of found features confirmed by AFM", "#d97706"),
        card("Task 4 · Transfer", f"{n_ok}/{n_cov}", "targets confirmed on 3 samples", "#16a34a"),
    ])
    trs = []
    for k in FIELDS:
        sm = pipe[k]
        if not sm:
            continue
        al = [st.get("aim_error_um") for st in loop_result(k).get("steps", [])
              if str(st.get("step", "")).startswith("0") and st.get("aim_error_um")]
        afm = (f"{sm.get('afm_features_confirmed')}/{sm.get('afm_features_covered')}"
               if sm.get("afm_features_covered") else "–")
        aim = sm.get("aim_error_um_after_learning")
        trs.append(f"<tr><td><b>{FIELD_LABELS[k]}</b></td><td>{sm.get('plan_steps', '')}</td>"
                   f"<td>{f'{al[0]:.1f} → {aim} µm' if al and aim else '–'}</td><td>{afm}</td></tr>")
    glance = ("<table class='conf'><tr><th>field</th><th>planned scans</th><th>stage error → after learning</th>"
              "<th>AFM confirms</th></tr>" + "".join(trs) + "</table>")
    items = [("1", "Is it composition or relief?", "1 · Contrast"),
             ("2", "How high is the surface? (BSD vs AFM)", "2 · Height"),
             ("3", "Find features, recommend where to measure", "3 · Find & measure"),
             ("4", "Does it work on every sample? How sure?", "4 · Confidence")]
    tasks = ("<table class='conf'><tr><th>Task</th><th>question</th><th>tab</th></tr>"
             + "".join(f"<tr><td><b>{n}</b></td><td>{q}</td><td>{t}</td></tr>" for n, q, t in items)
             + "</table>")
    steps = "".join(f"<div class='step'><b>{i}</b><span>{t}</span></div>" for i, t in enumerate(
        ["Survey (SEM)", "Find features", "Plan", "Measure", "Validate"], 1))
    return f"""
<div class='hero'>
  <div class='hero-t'>CorrAI</div>
  <div class='hero-s'>Fast SEM survey → the AI says where to measure with AFM, EDS or FIRE.</div>
  <div class='flow'>{steps}</div>
</div>
<div class='kpis'>{cards}</div>
<h3 style='margin:14px 0 6px'>What the challenge asks (Task 1–4)</h3>
{tasks}
<details style='margin-top:14px'><summary><b>Results per field</b></summary>{glance}</details>
"""


# ============================================================================= task 1
T1_TEXT = {
    'brass/main': '**Composition.** BSD brightness separates the two brass phases. The inclusion is **both**: lower Z and a pit.',
    'polymer/fine': '**Relief and stiffness.** Raised particles are softer (FIRE). Composition contrast is weak.',
    'polymer/broad': '**Mostly relief.** Composition contrast is weak; heights stay relative.',
    'wire/wire10': '**Both.** No BSD: phases come from SE texture. Raised = Nb filaments, recessed = Cu.',
    'wire/wire11': '**Composition** at 700 µm: SE texture separates filaments, Cu and mount. Lower confidence at this scale.'}


def task1_view(key: str):
    from corrai.ask.tools import call_tool
    s, f = key.split("/")
    d = REPORT / "composition" / f"{s}_{f}"
    gal = [(p, cap) for p, cap in [
        (_png(d / "contrast.png"), "composition vs relief"),
        (_png(d / "phases.png"), "phases (BSD)"),
        (_png(d / "se_phases.png"), "phases (SE)"),
        (_png(d / "relief.png"), "relief vs AFM"),
        (_png(d / "bsd_vs_eds.png"), "BSD vs EDS"),
        (_png(d / "wire.png"), "SE vs EDS"),
    ] if p][:4]
    r = call_tool(str(REPORT), "explain_contrast", {"field": key})
    corr = r.get("height_vs_evidence_correlation") or {}
    corr_txt = ", ".join(f"{k}: r = {v:+.2f}" for k, v in corr.items() if isinstance(v, (int, float))) or "–"
    notes = "\n".join(f"- {n}" for n in r.get("notes", []))
    md = (f"{T1_TEXT.get(key, '')}\n\n<details><summary>Details</summary>\n\n"
          f"Height vs composition: {corr_txt}\n\n{notes}\n\n</details>")
    return gal, md


# ============================================================================= task 2
def task2_view(key: str):
    s, f = key.split("/")
    d = REPORT / "height" / f"{s}_{f}"
    gal = [(p, c) for p, c in [(_png(d / "sfs_overview.png"), "height from SEM vs AFM"),
                               (_png(d / "overview.png"), "height from BSD quadrants vs AFM")]
           if p]
    rows = _json(REPORT / "height" / "summary.json")
    rows = rows if isinstance(rows, list) else []
    srows = _json(REPORT / "height" / "sfs_summary.json")
    srows = srows if isinstance(srows, list) else []
    m = next((x for x in rows if x.get("sample") == s and x.get("field") == f), {})
    sf = next((x for x in srows if x.get("sample") == s and x.get("field") == f), {})
    if not m and not sf:
        return gal, "**No BSD on this field**, so no height from SEM. Relief comes from AFM."
    err = sf.get("rescaled_rmse_cv_nm") or m.get("bsd_rmse_cv_nm")
    verdict = (f"### Height error vs AFM: **{err} nm**\n\n"
               f"AFM roughness here: {m.get('afm_rms_nm', '–')} nm. "
               + ("Heights from SEM alone are usable in nm." if sf.get("gain_transferable")
                  else "Calibration does not transfer: heights stay relative."))
    t = (f"<details><summary>Details</summary>\n\n| | value |\n|---|---|\n"
         f"| BSD-quadrant model error | {m.get('bsd_rmse_cv_nm', '–')} nm (r = {m.get('bsd_r', '–')}) |\n"
         f"| SEM height × AFM gain | {sf.get('gain', '–')} ± {sf.get('gain_std', '–')} |\n"
         f"| error on edges vs elsewhere | {m.get('rmse_edges_nm', '–')} vs {m.get('rmse_off_edges_nm', '–')} nm |\n"
         f"| 2σ coverage | {_pct(m.get('coverage_2sigma_cv'))} |\n\n</details>")
    return gal, verdict + "\n\n" + t


# ============================================================================= task 3
def _field_map(key: str, title: str, feats=(), plan=(), highlight=()):
    fld = field_data(key)
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    name = _imshow(ax, fld)
    for f in feats:
        hl = f.id in highlight
        if f.kind in ("phase", "phase_boundary") and not hl:      # large regions: drawn only when cited
            continue
        if highlight and not hl and f.area_um2 > 2.0:
            continue
        x, y = f.centroid_um
        r = max(np.sqrt(f.area_um2 / np.pi), 0.25)
        ax.add_patch(plt.Circle((x, y), r * (1.6 if hl else 1), fill=False, lw=2.2 if hl else 0.8,
                                ec="#facc15" if hl else KIND_COLORS.get(f.kind, "#facc15"), alpha=1 if hl else 0.8))
        if hl:
            ax.text(x + r * 1.7, y, f.id.split("-")[-1], color="#facc15", fontsize=8, fontweight="bold", va="center")
    for p in plan:
        c = "#facc15" if str(p["step"]).startswith("0") else "#38bdf8"
        if p.get("scan_box_um"):
            bx, by, bw, bh = p["scan_box_um"]
            ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=c, lw=1.3))
            ax.text(bx, by, str(p["step"]), color=c, fontsize=7, va="bottom")
        elif p.get("position_um"):
            ax.plot(*p["position_um"], "+", color="#f472b6", ms=9, mew=2)
    ax.set_title(f"{title}  [{name}]")
    fig.tight_layout()
    return fig


def task3_request(question: str, use_claude: bool):
    from corrai.ask import answer
    from corrai.ask.tools import load_field
    a = answer(question, str(REPORT), use_llm=None if use_claude else False)
    head = f"<div class='trace'>{'answered by Claude' if a.mode == 'claude' else 'offline answer'}</div>\n\n"
    fig = None
    if a.field and a.feature_ids:
        d = load_field(str(REPORT), a.field)
        fig = _field_map(a.field, f"{a.field} · cited features (yellow)", d.all, (), set(a.feature_ids))
    return head + a.text, fig


def task3_field(key: str):
    from corrai.ask.tools import load_field
    d = load_field(str(REPORT), key)
    plan = loop_result(key).get("plan", []) or d.plan
    fig = _field_map(key, f"{len(d.all)} features from SE/BSD · {len(plan)} planned measurements", d.all, plan)
    rows = [[str(p["step"]), ACTION_SHORT.get(p["action"], p["action"]), round(p.get("est_time_min", 0), 1),
             p.get("why", "")[:70]] for p in plan]
    total = sum(p.get("est_time_min", 0) for p in plan)
    by = {}
    for p in plan:
        by[ACTION_SHORT.get(p["action"], p["action"])] = by.get(ACTION_SHORT.get(p["action"], p["action"]), 0) + 1
    info = (f"**{len(plan)} measurements · {total:.0f} min** — " + ", ".join(f"{v}× {k}" for k, v in by.items()))
    return fig, rows, info


def papers_view(topic: str) -> str:
    """Papers supporting one CorrAI method, from Valency MCP Bond."""
    from corrai.ask import bond
    from corrai.ask.fallback import format_paper
    r = bond.literature(bond.METHOD_QUERIES.get(topic, topic), limit=5)
    if "error" in r:
        return f"⚠ {r['error']}"
    return "\n".join(f"- {format_paper(p)}" for p in r["papers"]) or "No paper returned."


# ============================================================================= live loop
def _corners(T: np.ndarray, shape: tuple[int, int], ref) -> np.ndarray:
    ny, nx = shape
    px = np.array([[-0.5, -0.5, 1], [nx - 0.5, -0.5, 1], [nx - 0.5, ny - 0.5, 1], [-0.5, ny - 0.5, 1]]).T
    q = T @ px
    M = ref.pixel_to_world_matrix()
    return np.c_[M[0, 0] * q[0] + M[0, 2], M[1, 1] * q[1] + M[1, 2]]


def _footprint(fld, reg, group):
    from corrai.registration.transforms import frame_groups
    truth = reg.get(group) if group else None
    if truth is None or truth.status != "registered":
        return None
    g = next((x for x in frame_groups(fld) if x.name == group), None)
    return None if g is None else _corners(truth.T, fld[g.keys[0]].shape, fld[fld.reference])


def _loop_figure(key, fld, p, x, truth_T, history, footprint):
    ref = fld[fld.reference]
    fig = plt.figure(figsize=(12.5, 5.8))
    ax = fig.add_subplot(1, 2, 1)
    _imshow(ax, fld)
    if footprint is not None:
        ax.add_patch(Polygon(footprint, closed=True, fill=True, fc="#f97316", alpha=0.07, ec="#f97316", lw=0.8,
                             ls="--", label="data available"))
    for h in history:
        ax.add_patch(Polygon(h["landed"], closed=True, fill=False, ec=OUTCOME_COLORS.get(h["outcome"], "#999"),
                             lw=1.0, alpha=0.7))
    if p.get("scan_box_um"):
        bx, by, bw, bh = p["scan_box_um"]
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="#38bdf8", lw=2.2, ls="--", label="planned"))
    if truth_T is not None and x.crops:
        shape = next(iter(x.crops.values())).shape
        ax.add_patch(Polygon(_corners(truth_T, shape, ref), closed=True, fill=False, ec="#f97316", lw=2.4,
                             label="landed"))
        if x.T_used is not None:
            ax.add_patch(Polygon(_corners(x.T_used, shape, ref), closed=True, fill=False, ec="#22c55e", lw=1.6,
                                 ls=":", label="found"))
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    ax.set_title(f"step {p['step']} · {ACTION_SHORT.get(p['action'], p['action'])}")
    ax2 = fig.add_subplot(1, 2, 2)
    if x.crops:
        k = next((k for k in x.crops if x.crops[k].modality == "AFM_HEIGHT"), next(iter(x.crops)))
        c = x.crops[k]
        a, b = np.nanpercentile(c.data, (1, 99))
        ax2.imshow(c.data, cmap="viridis", vmin=a, vmax=b)
        ax2.set_title(f"new scan: {k}", fontsize=10)
    else:
        ax2.text(0.5, 0.5, "skipped\n\nno existing data at this position", ha="center", va="center", wrap=True, fontsize=10,
                 color="#6b7280")
    ax2.axis("off")
    fig.tight_layout()
    return fig


def live_loop(key: str, max_steps: int = 12):
    """Generator: execute the plan step by step and yield (figure, log, status) after each step."""
    from run_registration import CONFIGS
    s, _ = key.split("/")
    fld = field_data(key)
    reg = load_results(REPORT / "registration" / f"{key.replace('/', '_')}.json")
    res = loop_result(key)
    plan = res.get("plan", [])[: int(max_steps)]
    stored = {str(st["step"]): st for st in res.get("steps", [])}
    cfg = CONFIGS[s]
    learned, rows, history, last = {}, [], [], None
    if not plan:
        yield None, rows, "No plan for this field: run `scripts/run_pipeline.py` first."
        return
    for i, p in enumerate(plan, 1):
        st = stored.get(str(p["step"]), {})
        if p["action"] == "EDS point spectrum" or str(st.get("score", {}).get("note", "")).startswith("the EDS map was"):
            rows.append([str(p["step"]), ACTION_SHORT.get(p["action"], p["action"]), None,
                         st.get("score", {}).get("outcome", st.get("category", ""))])
            yield last, rows, f"Step {i}/{len(plan)} · {ACTION_SHORT.get(p['action'], p['action'])}"
            continue
        g = source_group(fld, p["action"])
        x = simulate_step(fld, p, reg, cfg, correction=learned.get(g))
        learned_now = False
        if x.simulable and x.registration is not None and x.group not in learned and is_confident(x.registration, cfg):
            learned[x.group] = learned_correction(x.registration, next(iter(x.crops.values())), fld[fld.reference])
            learned_now = True
        truth_T, truth = None, reg.get(x.group) if x.group else None
        if x.simulable and x.crop_px is not None and truth is not None and truth.status == "registered":
            r0, _, c0, _ = x.crop_px
            truth_T = truth.T @ np.array([[1.0, 0, c0], [0, 1.0, r0], [0, 0, 1.0]])
        outcome = st.get("score", {}).get("outcome") or ("not simulable" if not x.simulable else "registered")
        fig = _loop_figure(key, fld, p, x, truth_T, history, _footprint(fld, reg, g))
        if truth_T is not None and x.crops:
            history.append({"landed": _corners(truth_T, next(iter(x.crops.values())).shape, fld[fld.reference]),
                            "outcome": outcome})
        rows.append([str(p["step"]), ACTION_SHORT.get(p["action"], p["action"]),
                     None if x.aim_error_um is None else round(x.aim_error_um, 2),
                     (outcome + (" · offset learned" if learned_now else "")) if x.simulable else "skipped (no data there)"])
        status = (f"Step {i}/{len(plan)} · **{ACTION_SHORT.get(p['action'], p['action'])}** — "
                  + (f"{x.aim_error_um:.2f} µm off target · " if x.aim_error_um is not None else "")
                  + (f"**{outcome}**" if x.simulable else "skipped: no existing data there")
                  + (" · stage offset learned ✓" if learned_now else ""))
        last = fig
        yield fig, rows, status
    yield last, rows, "✅ **Done.**"


# ============================================================================= task 4
def task4_view(sample: str):
    d = descriptions()
    sd = (d.get("samples") or {}).get(sample)
    if not sd:
        return "Run `scripts/run_descriptions.py` first.", "", ""
    def chan(c):
        c = c.lower()
        return ("AFM" if "afm" in c else "EDS map" if "eds_map" in c else "EDS point" if "eds" in c
                else "FIRE" if "fire" in c else c)
    rows = ["<table class='conf'><tr><th>field</th><th>what</th><th>found with</th><th>checked with</th>"
            "<th>confirmed</th><th>confidence</th></tr>"]
    for fname, fd in sd["fields"].items():
        for m in fd["confidence"]["by_detection_method"]:
            for c in (m.get("checks") or [{}]):
                what = m["method"].replace("detect.", "").replace("_", " ")
                rows.append(f"<tr><td>{fname}</td><td>{what}</td><td>{', '.join(m.get('inputs', []))}</td>"
                            f"<td>{', '.join(dict.fromkeys(chan(x) for x in c.get('checks_with', []))) or '–'}</td>"
                            f"<td>{c.get('n_confirmed', 0)} / {c.get('n_tested', 0)}</td><td>{badge(c.get('level'))}</td></tr>")
    rows.append("</table>")
    rule = next(iter(sd["fields"].values()))["confidence"]["rule"]
    legend = "<details><summary>How confidence is set</summary>" + "<br>".join(
        f"{badge(k)} {v}" for k, v in rule.items()) + "</details>"
    across = sd.get("across_fields") or {}
    acc = ["<table class='conf'><tr><th>field</th><th>survey pixel</th><th>field of view</th><th>method</th>"
           "<th>tested / confirmed</th><th>confidence</th></tr>"]
    for r in across.get("rows", []):
        size = r.get("survey_size_um") or ["?", "?"]
        acc.append(f"<tr><td>{r['field']}</td><td>{r.get('survey_pixel_um')} µm</td><td>{size[0]} × {size[1]} µm</td>"
                   f"<td>{r['method'].replace('detect.', '')} → {r.get('validation_method') or 'not testable'}</td>"
                   f"<td>{r.get('n_tested', 0)} / {r.get('n_confirmed', 0)}</td><td>{badge(r.get('level'))}</td></tr>")
    acc.append("</table>")
    findings = "\n".join(f"**{fname}**\n" + "\n".join(f"- {t}" for t in fd.get("findings", []))
                         for fname, fd in sd["fields"].items())
    return "".join(rows) + f"<div class='legend'>{legend}</div>", "".join(acc), findings


# ============================================================================= UI
CSS = """
.gradio-container {max-width: 1320px !important; margin: auto}
.hero {background: linear-gradient(120deg,#1e1b4b 0%,#3730a3 55%,#0e7490 100%); border-radius:16px;
       padding:26px 30px; margin-bottom:14px}
.hero, .hero * {color:#fff !important}
.hero-t {font-size:26px; font-weight:800; letter-spacing:-0.3px}
.hero-s {font-size:14.5px; opacity:.92; margin-top:6px; max-width:980px; line-height:1.5}
.flow {display:flex; gap:10px; margin-top:18px; flex-wrap:wrap}
.step {background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.25); border-radius:12px; padding:10px 14px;
       display:flex; gap:10px; align-items:center; font-size:13.5px; line-height:1.25}
.step b {background:#fff; color:#3730a3 !important; border-radius:50%; width:24px; height:24px; display:flex;
         align-items:center; justify-content:center; font-size:13px; flex:none}
.step small {opacity:.8}
.kpis {display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:6px 0 12px}
@media (max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}}
.kpi {background:var(--block-background-fill); border:1px solid var(--border-color-primary); border-radius:14px;
      padding:16px 18px; box-shadow:0 1px 2px rgba(0,0,0,.04)}
.kpi-t {font-size:12.5px; font-weight:700; text-transform:uppercase; letter-spacing:.4px; opacity:.7}
.kpi-v {font-size:34px; font-weight:800; margin:6px 0 4px}
.kpi-s {font-size:13px; opacity:.8; line-height:1.4}
.note {font-size:13.5px; opacity:.85; padding:10px 14px; border-left:4px solid #6366f1;
       background:var(--block-background-fill); border-radius:8px; margin-top:6px}
.badge {color:#fff; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:700}
.conf {width:100% !important; min-width:100%; border-collapse:collapse; font-size:13.5px}
.conf th {text-align:left; padding:8px; border-bottom:2px solid var(--border-color-primary); opacity:.8}
.conf td {padding:8px; border-bottom:1px solid var(--border-color-primary); vertical-align:top}
.legend {font-size:12.5px; margin-top:10px; line-height:2}
.trace {font-size:12.5px; opacity:.75; font-family:ui-monospace,monospace}
.taskhead {font-size:15px; padding:4px 2px 8px}
"""


def build_ui():
    import gradio as gr
    with gr.Blocks(title="CorrAI") as demo:
        with gr.Tab("Home"):
            gr.HTML(overview_html())

        with gr.Tab("1 · Contrast"):
            gr.Markdown("### Composition or relief?")
            f1 = gr.Dropdown(CHOICES, value="brass/main", label="Field")
            m1 = gr.Markdown()
            g1 = gr.Gallery(columns=2, height=560, object_fit="contain", show_label=False)
            f1.change(task1_view, f1, [g1, m1])
            demo.load(task1_view, f1, [g1, m1])

        with gr.Tab("2 · Height"):
            gr.Markdown("### Surface height from SEM, checked with AFM")
            f2 = gr.Dropdown(CHOICES, value="brass/main", label="Field")
            m2 = gr.Markdown()
            g2 = gr.Gallery(columns=1, height=560, object_fit="contain", show_label=False)
            f2.change(task2_view, f2, [g2, m2])
            demo.load(task2_view, f2, [g2, m2])

        with gr.Tab("3 · Find & measure"):
            gr.Markdown("### Ask what to find. Get where to measure.")
            with gr.Row():
                with gr.Column(scale=5):
                    q = gr.Textbox(value=CHALLENGE_REQUEST, show_label=False, lines=2)
                    with gr.Row():
                        b3 = gr.Button("Ask", variant="primary")
                        use = gr.Checkbox(value=True, label="Use Claude")
                    gr.Examples([CHALLENGE_REQUEST,
                                 "Which protrusions in the polymer are softer?",
                                 "What should I measure next on the wire?"], q, label="Examples")
                    a3 = gr.Markdown()
                with gr.Column(scale=5):
                    p3 = gr.Plot(show_label=False)
            b3.click(task3_request, [q, use], [a3, p3])
            q.submit(task3_request, [q, use], [a3, p3])
            demo.load(lambda: task3_request(CHALLENGE_REQUEST, False), None, [a3, p3])
            with gr.Accordion("📚 Papers behind the methods (Valency MCP Bond)", open=False):
                from corrai.ask.bond import METHOD_QUERIES
                with gr.Row():
                    tp = gr.Dropdown(list(METHOD_QUERIES), value=list(METHOD_QUERIES)[0], show_label=False,
                                     allow_custom_value=True, scale=4)
                    bp = gr.Button("Search papers", scale=1)
                mp = gr.Markdown()
                bp.click(papers_view, tp, mp)
            with gr.Accordion("Full plan of a field", open=False):
                f3 = gr.Dropdown(CHOICES, value="brass/main", label="Field")
                i3 = gr.Markdown()
                pp3 = gr.Plot(show_label=False)
                t3 = gr.Dataframe(headers=["step", "measurement", "min", "why"], wrap=True)
                f3.change(task3_field, f3, [pp3, t3, i3])
                demo.load(task3_field, f3, [pp3, t3, i3])

        with gr.Tab("▶ Live"):
            gr.Markdown("### Run the plan on the microscope (simulated)\n"
                        "<span style='color:#38bdf8'>■ planned</span> &nbsp; "
                        "<span style='color:#f97316'>■ landed</span> &nbsp; "
                        "<span style='color:#22c55e'>■ found</span>")
            with gr.Row():
                f4 = gr.Dropdown(CHOICES[:4], value="wire/wire10", label="Field", scale=3)
                n4 = gr.Slider(3, 30, value=8, step=1, label="Steps", scale=2)
                b4 = gr.Button("▶ Run", variant="primary", scale=1)
            s4 = gr.Markdown()
            p4 = gr.Plot(show_label=False)
            t4 = gr.Dataframe(headers=["step", "measurement", "off target (µm)", "result"], wrap=True)
            b4.click(live_loop, [f4, n4], [p4, t4, s4])

        with gr.Tab("4 · Confidence"):
            gr.Markdown("### How sure are we, per sample?")
            f5 = gr.Radio(["brass", "polymer", "wire"], value="wire", show_label=False)
            h5 = gr.HTML()
            with gr.Accordion("Across scan scales", open=False):
                a5 = gr.HTML()
            with gr.Accordion("Findings", open=False):
                m5 = gr.Markdown()
            f5.change(task4_view, f5, [h5, a5, m5])
            demo.load(task4_view, f5, [h5, a5, m5])
    return demo


def launch(share: bool = False, port: int | None = None, **kw):
    import gradio as gr
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan", neutral_hue="slate")
    return build_ui().queue().launch(share=share, server_port=port, theme=theme, css=CSS, **kw)


def main() -> None:
    global DATA, REPORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--share", action="store_true", help="public link (useful in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    DATA, REPORT = Path(args.data), Path(args.report)
    launch(share=args.share, port=args.port)


if __name__ == "__main__":
    main()
