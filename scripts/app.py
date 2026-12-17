"""CorrAI interactive app: survey → plan → live measurement loop → questions.

    python scripts/app.py                 # http://127.0.0.1:7860
    python scripts/app.py --share         # public link (e.g. from Colab)

Tabs
1. **Survey** – the survey image (BSD composition, or SE for the wire) with the features found from SE/BSD alone.
2. **Plan** – the measurement plan made before any slow measurement, drawn on the survey.
3. **Live loop** – runs the measurement loop step by step, live: each planned scan is acquired from the instrument
   (here the existing map, cut at the stage position), registered to the survey, and the stage offset is learned
   from the first good scan. Each step shows where the scan was aimed, where it really landed, where registration
   put it, and its validation result.
4. **Ask** – questions in plain language (Claude with the CorrAI tools if ``ANTHROPIC_API_KEY`` is set, otherwise
   offline keyword rules), with the cited features circled.

Needs the data in ``Data/`` and the reports from ``run_registration.py`` and ``run_pipeline.py``.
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

FIELDS = ["brass/main", "polymer/fine", "polymer/broad", "wire/wire10", "wire/wire11"]
KIND_COLORS = {"pit": "#1f77b4", "protrusion": "#d62728", "groove": "#17becf", "ridge": "#ff7f0e",
               "compositional_bright": "#e377c2", "compositional_dark": "#9467bd", "phase": "#2ca02c",
               "se_dark_spot": "#1f77b4", "se_bright_spot": "#d62728", "phase_boundary": "#2ca02c"}
OUTCOME_COLORS = {"confirmed": "#2ca02c", "not confirmed": "#d62728", "registered": "#1f77b4",
                  "registration not confident": "#9467bd", "not simulable": "#9e9e9e", "no ground truth": "#ff7f0e"}
ACTION_SHORT = {"AFM topography scan": "AFM", "high-resolution AFM": "AFM hi-res", "FIRE mechanical map": "FIRE",
                "EDS map": "EDS map", "EDS point spectrum": "EDS point"}

DATA, REPORT = ROOT / "Data", ROOT / "report"


# ----------------------------------------------------------------------------- data access
@lru_cache(maxsize=8)
def field_data(key: str):
    s, f = key.split("/")
    return load_sample(DATA, s)[f]


@lru_cache(maxsize=8)
def loop_result(key: str) -> dict:
    p = REPORT / "pipeline" / f"{key.replace('/', '_')}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def survey_image(fld) -> tuple[np.ndarray, tuple, str]:
    ref = fld[fld.reference]
    comp = fld.by_modality("BSD_COMP")
    img = comp[0].data if comp else ref.data
    x0, x1, y0, y1 = ref.extent_um
    return img, (x0, x1, y1, y0), "BSD composition" if comp else "SE"


def _base(fld, title: str, figsize=(8.5, 8.0)):
    img, ext, name = survey_image(fld)
    fig, ax = plt.subplots(figsize=figsize)
    lo, hi = np.nanpercentile(img, (1, 99))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    ax.set_xlabel("stage x (µm)")
    ax.set_ylabel("stage y (µm)")
    ax.set_title(f"{title}  [{name}]", fontsize=10)
    return fig, ax


# ----------------------------------------------------------------------------- tab 1: survey
def survey_view(key: str):
    from corrai.ask.tools import load_field
    fld = field_data(key)
    d = load_field(str(REPORT), key)
    feats = d.all
    fig, ax = _base(fld, f"{key}: {len(feats)} features found from SE/BSD")
    for f in feats[:300]:
        x, y = f.centroid_um
        r = max(np.sqrt(f.area_um2 / np.pi), 0.25)
        ax.add_patch(plt.Circle((x, y), r, fill=False, lw=1.0, ec=KIND_COLORS.get(f.kind, "#ffcc00")))
    for k, c in KIND_COLORS.items():
        if any(f.kind == k for f in feats):
            ax.plot([], [], "o", mfc="none", mec=c, label=k)
    if feats:
        ax.legend(loc="lower left", fontsize=7, framealpha=0.8)
    rows = []
    for f in sorted(feats, key=lambda f: -f.score)[:40]:
        p = f.properties
        rows.append([f.id, f.kind, f"{f.centroid_um[0]:.1f}, {f.centroid_um[1]:.1f}", round(f.area_um2, 3),
                     None if p.get("mean_relief_nm") is None else round(float(p["mean_relief_nm"]), 1),
                     round(f.confidence, 2), (f.recommendations or [{}])[0].get("action", "")])
    s = loop_result(key).get("summary", {})
    info = f"**{key}** · survey: {s.get('survey', '?')} · material: {s.get('material', 'not described')}"
    return fig, rows, info


# ----------------------------------------------------------------------------- tab 2: plan
def plan_view(key: str):
    fld = field_data(key)
    res = loop_result(key)
    plan = res.get("plan", [])
    fig, ax = _base(fld, f"{key}: {len(plan)} planned measurements (from SE/BSD only)")
    for p in plan:
        c = "#ffcc00" if str(p["step"]).startswith("0") else "#00bfff"
        if p.get("scan_box_um"):
            bx, by, bw, bh = p["scan_box_um"]
            ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec=c, lw=1.3))
            ax.text(bx, by, str(p["step"]), color=c, fontsize=7, va="bottom")
        elif p.get("position_um"):
            ax.plot(*p["position_um"], "+", color="#ff66ff", ms=9)
            ax.text(p["position_um"][0], p["position_um"][1], str(p["step"]), color="#ff66ff", fontsize=7)
    ax.plot([], [], "s", mfc="none", mec="#ffcc00", label="alignment scan")
    ax.plot([], [], "s", mfc="none", mec="#00bfff", label="planned scan / map")
    ax.plot([], [], "+", color="#ff66ff", label="EDS point")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.8)
    rows = [[str(p["step"]), p["action"], round(p.get("est_time_min", 0), 1), p.get("why", "")[:120],
             ", ".join(m.split("-")[-1] for m in p.get("members", [])[:4])] for p in plan]
    total = sum(p.get("est_time_min", 0) for p in plan)
    return fig, rows, f"**{len(plan)} steps, {total:.0f} min in total.** Yellow: alignment scans; blue: scans and maps."


# ----------------------------------------------------------------------------- tab 3: live loop
def _corners(T: np.ndarray, shape: tuple[int, int], ref) -> np.ndarray:
    ny, nx = shape
    px = np.array([[-0.5, -0.5, 1], [nx - 0.5, -0.5, 1], [nx - 0.5, ny - 0.5, 1], [-0.5, ny - 0.5, 1]]).T
    q = T @ px
    M = ref.pixel_to_world_matrix()
    return np.c_[M[0, 0] * q[0] + M[0, 2], M[1, 1] * q[1] + M[1, 2]]


def _existing_footprint(fld, reg, group):
    """True position (survey µm) of the instrument's existing map: where data can be acquired in this replay."""
    from corrai.registration.transforms import frame_groups
    truth = reg.get(group) if group else None
    if truth is None or truth.status != "registered":
        return None
    g = next((x for x in frame_groups(fld) if x.name == group), None)
    return None if g is None else _corners(truth.T, fld[g.keys[0]].shape, fld[fld.reference])


def _step_figure(key, fld, p, x, truth_T, history, footprint=None):
    ref = fld[fld.reference]
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_subplot(1, 2, 1)
    img, ext, name = survey_image(fld)
    lo, hi = np.nanpercentile(img, (1, 99))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    if footprint is not None:
        ax.add_patch(Polygon(footprint, closed=True, fill=True, fc="#ff9900", alpha=0.08, ec="#ff9900", lw=0.8,
                             ls="--", label="existing scan of this instrument (true position)"))
    for h in history:                                   # earlier steps, faint, coloured by outcome
        if h.get("landed") is not None:
            ax.add_patch(Polygon(h["landed"], closed=True, fill=False, ec=OUTCOME_COLORS.get(h["outcome"], "#999"),
                                 lw=0.8, alpha=0.6))
    if p.get("scan_box_um"):
        bx, by, bw, bh = p["scan_box_um"]
        ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, ec="#00bfff", lw=2, ls="--", label="planned"))
    if truth_T is not None and x.crops:
        shape = next(iter(x.crops.values())).shape
        ax.add_patch(Polygon(_corners(truth_T, shape, ref), closed=True, fill=False, ec="#ff9900", lw=2,
                             label="where it really landed"))
        if x.T_used is not None:
            ax.add_patch(Polygon(_corners(x.T_used, shape, ref), closed=True, fill=False, ec="#33ff33", lw=1.5,
                                 ls=":", label=f"registered ({x.position_source})"))
    ax.legend(loc="lower left", fontsize=7, framealpha=0.85)
    ax.set_title(f"{key} · step {p['step']}: {p['action']}", fontsize=10)
    ax.set_xlabel("stage x (µm)")
    ax.set_ylabel("stage y (µm)")
    ax2 = fig.add_subplot(1, 2, 2)
    if x.crops:
        k = next((k for k in x.crops if x.crops[k].modality in ("AFM_HEIGHT",)), next(iter(x.crops)))
        c = x.crops[k]
        a, b = np.nanpercentile(c.data, (1, 99))
        ax2.imshow(c.data, cmap="viridis", vmin=a, vmax=b)
        ax2.set_title(f"acquired: {k} ({c.shape[1]}×{c.shape[0]} px)", fontsize=9)
    else:
        ax2.text(0.5, 0.5, f"not acquired:\n{x.reason}", ha="center", va="center", wrap=True, fontsize=10)
    ax2.axis("off")
    fig.tight_layout()
    return fig


def live_loop(key: str, max_steps: int = 40):
    """Generator: run the loop step by step and yield (figure, log rows, status) after each step."""
    from run_registration import CONFIGS
    s, _ = key.split("/")
    fld = field_data(key)
    reg = load_results(REPORT / "registration" / f"{key.replace('/', '_')}.json")
    res = loop_result(key)
    plan = res.get("plan", [])[:max_steps]
    stored = {str(st["step"]): st for st in res.get("steps", [])}
    cfg = CONFIGS[s]
    learned, rows, history = {}, [], []
    if not plan:
        yield None, rows, "No plan for this field: run `scripts/run_pipeline.py` first."
        return
    for i, p in enumerate(plan, 1):
        st = stored.get(str(p["step"]), {})
        if p["action"] == "EDS point spectrum" or (st.get("score", {}).get("note", "").startswith("the EDS map was")):
            rows.append([str(p["step"]), ACTION_SHORT.get(p["action"], p["action"]), "from loop run", "",
                         "", "", st.get("score", {}).get("outcome", st.get("category", ""))])
            yield None, rows, f"step {i}/{len(plan)}: {p['action']} (point/shared-frame step, taken from the loop run)"
            continue
        g = source_group(fld, p["action"])
        x = simulate_step(fld, p, reg, cfg, correction=learned.get(g))
        learned_now = False
        if x.simulable and x.registration is not None and x.group not in learned and is_confident(x.registration, cfg):
            learned[x.group] = learned_correction(x.registration, next(iter(x.crops.values())), fld[fld.reference])
            learned_now = True
        truth_T = None
        truth = reg.get(x.group) if x.group else None
        if x.simulable and x.crop_px is not None and truth is not None and truth.status == "registered":
            r0, _, c0, _ = x.crop_px
            truth_T = truth.T @ np.array([[1.0, 0, c0], [0, 1.0, r0], [0, 0, 1.0]])
        outcome = st.get("score", {}).get("outcome") or ("not simulable" if not x.simulable else "registered")
        fig = _step_figure(key, fld, p, x, truth_T, history, _existing_footprint(fld, reg, g))
        if truth_T is not None and x.crops:
            history.append({"landed": _corners(truth_T, next(iter(x.crops.values())).shape, fld[fld.reference]),
                            "outcome": outcome})
        psr = x.registration.proxies["best"]["psr"] if x.registration is not None else None
        rows.append([str(p["step"]), ACTION_SHORT.get(p["action"], p["action"]),
                     "aimed with learned offset" if x.aimed_with_correction else "stage coordinates",
                     None if x.aim_error_um is None else round(x.aim_error_um, 2),
                     None if x.error_um is None else round(x.error_um, 3),
                     None if psr is None else round(psr, 1),
                     outcome + (" · offset learned" if learned_now else "") if x.simulable else f"{outcome}: {x.category}"])
        status = (f"**step {i}/{len(plan)}** · {p['action']} · "
                  + (f"landed {x.aim_error_um:.2f} µm from the planned box; " if x.aim_error_um is not None else "")
                  + (f"registration error {x.error_um:.3f} µm; " if x.error_um is not None else "")
                  + (f"**{outcome}**" if x.simulable else f"not simulable: {x.reason}")
                  + (" — stage offset learned from this scan" if learned_now else ""))
        yield fig, rows, status
        plt.close(fig)
    s_ = res.get("summary", {})
    yield None, rows, f"**Done.** {s_.get('headline', '')}"


# ----------------------------------------------------------------------------- tab 4: ask
def ask_view(question: str, use_claude: bool):
    from corrai.ask import answer
    from corrai.ask.plot import plot_answer
    a = answer(question, str(REPORT), use_llm=None if use_claude else False)
    tools = " → ".join(c["tool"] for c in a.tool_calls)
    fig = None
    if a.field and a.feature_ids:
        ax = plot_answer(a, DATA, str(REPORT))
        fig = ax.figure
    return f"*{a.mode} · tools: {tools}*\n\n{a.text}", fig


# ----------------------------------------------------------------------------- UI
def build_ui():
    import gradio as gr
    with gr.Blocks(title="CorrAI") as demo:
        gr.Markdown("# CorrAI · find it, measure it\nFast SEM survey (SE + BSD) → plan → AFM / EDS / FIRE "
                    "where it matters. The live loop below acquires and registers each planned scan for real "
                    "(the existing maps stand in for the instrument).")
        with gr.Tab("1 · Survey"):
            f1 = gr.Dropdown(FIELDS, value=FIELDS[0], label="field")
            info1 = gr.Markdown()
            p1 = gr.Plot()
            t1 = gr.Dataframe(headers=["id", "kind", "position (µm)", "area (µm²)", "relief", "confidence",
                                       "recommended"], wrap=True)
            f1.change(survey_view, f1, [p1, t1, info1])
            demo.load(survey_view, f1, [p1, t1, info1])
        with gr.Tab("2 · Plan"):
            f2 = gr.Dropdown(FIELDS, value=FIELDS[0], label="field")
            info2 = gr.Markdown()
            p2 = gr.Plot()
            t2 = gr.Dataframe(headers=["step", "action", "time (min)", "why", "targets"], wrap=True)
            f2.change(plan_view, f2, [p2, t2, info2])
            demo.load(plan_view, f2, [p2, t2, info2])
        with gr.Tab("3 · Live loop"):
            gr.Markdown("Each scan is acquired at the **stage** position, registered to the survey, and the first "
                        "confident scan of each instrument teaches the loop its stage offset. Orange = where the "
                        "scan really landed, dashed blue = planned, dotted green = registered position.")
            with gr.Row():
                f3 = gr.Dropdown(FIELDS[:4], value="wire/wire10", label="field")
                n3 = gr.Slider(5, 40, value=12, step=1, label="steps to run")
                b3 = gr.Button("Run the loop", variant="primary")
            s3 = gr.Markdown()
            p3 = gr.Plot()
            t3 = gr.Dataframe(headers=["step", "action", "aimed with", "off target (µm)", "registration error (µm)",
                                       "PSR", "outcome"], wrap=True)
            b3.click(live_loop, [f3, n3], [p3, t3, s3])
        with gr.Tab("4 · Ask"):
            q = gr.Textbox(label="question", value="Cu-rich regions with notable relief in brass: where should I "
                                                   "measure roughness?")
            use = gr.Checkbox(value=True, label="use Claude (needs ANTHROPIC_API_KEY; otherwise offline rules)")
            b4 = gr.Button("Ask", variant="primary")
            gr.Examples(["Which protrusions in the polymer are softer, and how should I confirm them?",
                         "What should I measure next on the wire, and how long will it take?",
                         "On the wire, which signals support the conclusion that the SE-dark spots are pits?",
                         "How did the measurement loop go on brass?"], q)
            a4 = gr.Markdown()
            p4 = gr.Plot()
            b4.click(ask_view, [q, use], [a4, p4])
    return demo


def main() -> None:
    global DATA, REPORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--share", action="store_true", help="public link (useful in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    DATA, REPORT = Path(args.data), Path(args.report)
    build_ui().queue().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
