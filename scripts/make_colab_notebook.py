"""Build a self-contained Colab notebook from a CorrAI checkout.

Every .py file of the package (and the scripts, config and tests) is written
into the notebook as a ``%%writefile`` cell, so the notebook runs without
cloning the repository; only the challenge data is needed (Google Drive zip
or folder). Usage::

    python make_colab_notebook.py /path/to/CorrAI-main CorrAI_full_pipeline.ipynb
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_IN_COLAB = "/content/CorrAI"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str, hidden: bool = False) -> dict:
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def writefile(repo: Path, rel: Path) -> dict:
    src = (repo / rel).read_text(encoding="utf-8") or "# (empty file)\n"
    return code(f"%%writefile {ROOT_IN_COLAB}/{rel.as_posix()}\n{src}")


ORDER = ["loaders", "uncertainty", "registration", "height_from_bsd", "features", "composition", "workflow", "describe", "ask"]
TITLES = {
    "loaders": "Loading: metadata parsing, stage coordinates, known dataset issues",
    "uncertainty": "Uncertainty: noise model and propagation",
    "registration": "Registration: proxies, masked NCC search, MI refinement, safeguards, segmentation",
    "height_from_bsd": "Height from BSD: quadrants, slope calibration, integration, SfS calibration",
    "features": "Features: relief detection, survey mode, validation, recommendations",
    "composition": "Composition (Sebastian): BSD contrast, phases, EDS maps, relief classifier",
    "workflow": "Measurement loop: plan steps simulated with the existing data",
    "describe": "Task-4 descriptions (Sebastian): which signals support each conclusion, confidence per method and scale",
    "ask": "Questions in plain language: tools over the reports, Claude tool use, offline fallback",
}




def _src(c: dict) -> str:
    return "".join(c["source"])


def _cell(c: dict, text: str | None = None) -> dict:
    """Copy a cell from the getting-started notebook (outputs dropped), optionally with new text."""
    t = _src(c) if text is None else text
    return md(t) if c["cell_type"] == "markdown" else code(t)


def build(repo: Path) -> dict:
    gs = json.loads((repo / "notebooks" / "00_getting_started.ipynb").read_text(encoding="utf-8"))["cells"]
    by_id = {c.get("id"): c for c in gs}
    G = lambda i: by_id[i]
    pkgs = [p for p in ORDER if (repo / "corrai" / p).is_dir()]
    has_comp = "composition" in pkgs
    cells: list[dict] = []

    # ---------------------------------------------------------------- title
    cells.append(md(f"""
# CorrAI: Find It, Measure It (challenge 1.22), full pipeline

The whole CorrAI pipeline on the three FusionScope datasets (brass, polymer, Nb₃Sn wire), in one notebook that runs on
Google Colab. **All the code is in this notebook** (section 2): nothing is cloned, only the data is needed.

1. Setup: settings, dependencies, data from Google Drive
2. The `corrai` package (source code)
3. Run the test suite
4. Load samples, fields and channels
5. Display channels in physical (stage µm) coordinates
6. EDS: element maps recomputed from the spectral cube
7. Registration: run it, then apply it (AFM → SE grid)
8. Height product: instrument shape-from-shading rescaled with AFM
9. Nb₃Sn wire: 700 µm overview, 60 µm SE/EDS field, nested 20 µm AFM, registration
10. Survey: features from SE/BSD only, measurement plan, validation against AFM/EDS
{"11. Composition from BSD: phases and objects (EDS as evidence)" if has_comp else ""}
12. The measurement loop: survey → suggest → measure (simulated) → register → validate
13. Ask in plain language (Claude with the CorrAI tools, or offline rules); 13.1 literature from Valency MCP Bond
14. Interactive app (survey, plan, live loop, questions)
15. Summary and download

Runtime on a standard Colab CPU: about 45–55 min for everything (registration ~10 min, composition ~11 min, survey ~10 min, loop ~4 min).
Team: Ahmed Chelbi, Sebastian Caicedo-Dávila · https://github.com/s-caicedo-exomatter/CorrAI
"""))

    # ---------------------------------------------------------------- 1. setup
    cells.append(md("""
## 1. Setup

Put the three dataset folders (or their `.zip` files) in one Google Drive folder and set `DATA_ON_DRIVE`.
The native `.fsexp` files are not needed and are skipped (about 510 MB is copied).
`MATERIALS` is optional: it tells the measurement plan how to confirm composition contrast
(`metal` → EDS, `polymer` → FIRE mechanical map, `nanostructure` → high-resolution AFM below the EDS resolution).
"""))
    cells.append(code("""
# ---- settings -------------------------------------------------------------
DATA_ON_DRIVE = "/content/drive/MyDrive/CorrAI_data"   # folder with the 3 dataset folders or their .zip files
MATERIALS = {"brass": "metal", "polymer": "polymer", "wire": "metal"}   # optional: metal / polymer / nanostructure
RUN_TESTS = True                                       # section 3 (~3 min)
"""))
    cells.append(code(f"""
!pip -q install SimpleITK tifffile scikit-learn pytest
import os, sys, json, subprocess, importlib, shutil, zipfile
from pathlib import Path

REPO = Path("{ROOT_IN_COLAB}")
for d in ["corrai/" + p for p in {pkgs!r}] + ["scripts", "config", "tests", "report"]:
    (REPO / d).mkdir(parents=True, exist_ok=True)
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DATA = REPO / "Data"
REPORT = REPO / "report"
print("repo:", REPO)
"""))
    cells.append(code("""
# ---- data: Google Drive -> /content/CorrAI/Data (without the .fsexp natives) ----
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("not running in Colab: DATA_ON_DRIVE must be a local folder")
src = Path(DATA_ON_DRIVE)
DATA.mkdir(exist_ok=True)
for z in sorted(src.glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if not m.filename.endswith(".fsexp"):
                zf.extract(m, DATA)
    print("extracted", z.name)
for d in sorted(p for p in src.iterdir() if p.is_dir()):
    if not (DATA / d.name).exists():
        shutil.copytree(d, DATA / d.name, ignore=shutil.ignore_patterns("*.fsexp"))
    print("copied", d.name)
print("data:", DATA, sorted(p.name for p in DATA.iterdir()))
"""))

    # ---------------------------------------------------------------- 2. package
    cells.append(md("""
## 2. The `corrai` package

Each cell below writes one file of the package to `/content/CorrAI`. Run them all; they only write files.
In Colab you can collapse this section with the arrow next to its title.
"""))
    cells.append(writefile(repo, Path("corrai/__init__.py")))
    for i, p in enumerate(pkgs, 1):
        cells.append(md(f"### 2.{i} `corrai/{p}`: {TITLES[p]}"))
        for f in sorted((repo / "corrai" / p).glob("*.py"), key=lambda f: (f.name != "__init__.py", f.name)):
            cells.append(writefile(repo, f.relative_to(repo)))
    k = len(pkgs) + 1
    cells.append(md(f"### 2.{k} Scripts, configuration and tests"))
    for f in sorted((repo / "scripts").glob("run_*.py")) + sorted((repo / "scripts").glob("ask.py")) + sorted((repo / "scripts").glob("bond_check.py")) + sorted((repo / "scripts").glob("app.py")):
        cells.append(writefile(repo, f.relative_to(repo)))
    cells.append(writefile(repo, Path("config/landmarks.json")))
    for f in sorted((repo / "tests").glob("*.py")):
        cells.append(writefile(repo, f.relative_to(repo)))

    cells.append(md("### Check the environment"))
    cells.append(code("""
print("python:", sys.executable, sys.version.split()[0])
for mod in ["numpy", "scipy", "skimage", "cv2", "SimpleITK", "matplotlib", "tifffile", "sklearn", "pytest"]:
    try:
        m = importlib.import_module(mod)
        print(f"  {mod:12s} {getattr(m, '__version__', '') or getattr(m, 'Version_VersionString', lambda: '')()}")
    except ImportError:
        print(f"  {mod:12s} MISSING")
"""))
    cells.append(_cell(G("c4316ec8"), _src(G("c4316ec8")) + """


from IPython.display import Markdown, Image, display


def show_md(path):
    \"\"\"Display a Markdown report file.\"\"\"
    display(Markdown(Path(path).read_text()))


def show_png(*paths, width=1100):
    \"\"\"Display report figures that exist.\"\"\"
    for p in paths:
        if Path(p).exists():
            display(Markdown(f"`{p}`")); display(Image(filename=str(p), width=width))"""))

    # ---------------------------------------------------------------- 3. tests
    cells.append(md(_src(G("86a724d7")).replace("## 2. Run the test suite", "## 3. Run the test suite")))
    cells.append(code("if RUN_TESTS:\n" + "\n".join("    " + l for l in _src(G("1329c2c1")).splitlines())))

    # ---------------------------------------------------------------- 4-6 load / look / EDS
    cells.append(md(_src(G("e2886cbd")).replace("## 3. Load samples", "## 4. Load samples")))
    for i in ("f0fa77e6", "88362371", "0e24418b"):
        cells.append(_cell(G(i)))
    cells.append(md(_src(G("1c162189")).replace("## 4.", "## 5.")))
    cells.append(_cell(G("3dd849a3")))
    cells.append(md(_src(G("005b1779")).replace("(section 6)", "(section 7)")))
    cells.append(md(_src(G("0af1e23e")).replace("## 5.", "## 6.")))
    cells.append(_cell(G("e16d4209")))

    # ---------------------------------------------------------------- 7. registration
    cells.append(md("""
## 7. Registration

`scripts/run_registration.py` places every AFM, EDS and FIRE map on the SEM frame of its field:
metadata start → masked normalised cross-correlation on several image proxies (intensity, gradient, two feature
scales, watershed masks) → mutual-information refinement with physical limits on rotation, scale and shear →
tile residuals. When the evidence is weak the transform stays `nominal` and a landmark request is written instead
of a guess (polymer fine EDS). About 10 minutes.
"""))
    cells.append(code("""
!python scripts/run_registration.py
show_md(REPORT / "registration" / "summary.md")
"""))
    cells.append(md(_src(G("b7e0a236")).replace("## 6. Apply a saved registration", "### 7.1 Apply a saved registration")))
    cells.append(_cell(G("0422d3e4")))
    cells.append(_cell(G("94e3c613")))

    # ---------------------------------------------------------------- 8. height
    cells.append(md(_src(G("f5306a24")).replace("## 7.", "## 8.")))
    cells.append(_cell(G("1ebdaae2")))
    cells.append(md("""
### 8.1 All fields: BSD-quadrant height and SfS calibration

`scripts/run_height.py` also integrates a height from the four BSD quadrants (slopes calibrated against AFM,
Frankot–Chellappa integration, Monte Carlo uncertainty) and compares it with the SfS product on every field. About 4 minutes.
"""))
    cells.append(code("""
!python scripts/run_height.py
show_md(REPORT / "height" / "summary.md")
show_md(REPORT / "height" / "sfs_summary.md")
"""))

    # ---------------------------------------------------------------- 9. wire
    renum = {"## 8. Nb₃Sn": "## 9. Nb₃Sn", "### 8.1": "### 9.1", "### 8.2": "### 9.2", "### 8.3": "### 9.3",
             "### 8.4": "### 9.4", "### 8.5": "### 9.5", "### 8.6": "### 9.6",
             "(see the known issues in section 3)": "(see the known issues in section 4)",
             "Section 8.6": "Section 9.6", "(see 8.4)": "(see 9.4)"}
    def R(t: str) -> str:
        for a, b in renum.items():
            t = t.replace(a, b)
        return t
    cells.append(md(R(_src(G("440587ca")))))
    cells.append(_cell(G("dd935d64")))
    cells.append(md(R(_src(G("462263f8")))))
    cells.append(_cell(G("7e9fb06f")))
    cells.append(md("""
### 9.2 The 60 µm field (`wire10`): SE and EDS

The dashed rectangle marks where the 20 µm AFM scan sits **according to stage coordinates only**. Those coordinates
are off by about 19 µm; section 9.6 shows the registered position.
"""))
    cells.append(_cell(G("a70e875b")))
    for i in ("0c8d50af", "45d467a7", "f45cc5bb", "be80f02d", "bb4a1948", "d25c4134", "f68115ae", "d49b7bfe"):
        c = G(i)
        cells.append(md(R(_src(c))) if c["cell_type"] == "markdown" else _cell(c))

    # ---------------------------------------------------------------- 10. survey
    cells.append(md("""
## 10. Survey: find features from SE/BSD, then plan where to measure

This is the challenge question. Features are detected from the **fast channels only**:

* **brass, polymer:** relief = instrument SfS height (plane removed, relative units) minus a robust 3 µm background;
  regions above 3σ become pits, protrusions, grooves or ridges; BSD composition edges are flagged.
* **wire:** there is no BSD, so the SE image is segmented into filament bundles (watershed objects).

AFM, EDS and FIRE are used **only afterwards**: precision = survey features inside the AFM field that AFM confirms
with the same sign; recall = AFM relief features (same 3σ rule) that the survey also found. Each ranked feature
gets a recommended measurement (AFM scan box, high-resolution AFM, EDS point or map, FIRE map) with a time estimate.
About 10 minutes.
"""))
    if (repo / "scripts" / "run_composition.py").exists():
        cells.append(md("The composition pipeline (section 11) runs first, because the measurement plan also uses its BSD-only composition features (about 11 min)."))
        cells.append(code("!python scripts/run_composition.py"))
    cells.append(code("""
mat = " ".join(f"--material {k}={v}" for k, v in MATERIALS.items() if v)
!python scripts/run_features.py $mat
show_md(REPORT / "features" / "survey_summary.md")
"""))
    cells.append(md("### 10.1 Survey figures\nLeft: relief and the top-15 features. Middle: local roughness. Right: the first steps of the measurement plan."))
    cells.append(code("""
show_png(REPORT / "features" / "survey_brass_main.png", REPORT / "features" / "survey_polymer_fine.png",
         REPORT / "features" / "survey_polymer_broad.png", REPORT / "features" / "survey_wire_wire10.png")
"""))
    cells.append(md("### 10.2 The measurement plan of one field"))
    cells.append(code("""
plan = json.loads((REPORT / "features" / "survey_brass_main.json").read_text())
print("material:", plan["material"], "| validation vs AFM:",
      {k: plan["validation_vs_afm"][k] for k in ("precision", "recall", "n_survey_in_ref", "n_ref_features")})
for i, step in enumerate(plan["measurement_plan"][:10], 1):
    print(f"{i:2d}. {step.get('action'):24s} {step.get('est_time_min', float('nan')):5.1f} min  {step.get('why', '')[:90]}")
"""))
    cells.append(md("""
### 10.3 Try it: the material changes how composition contrast is confirmed

The material is optional and described by the user. Topography recommendations stay the same; only the
confirming measurement for composition contrast changes.
"""))
    cells.append(code("""
sys.path.insert(0, str(REPO / "scripts"))
from run_features import composition_edges, grid_of
from corrai.features.topography import detect_relief_features
from corrai.features.recommend import recommend
from corrai.height_from_bsd.integrate import remove_plane

fld = load_sample(DATA, "polymer")["fine"]
h = fld.by_modality("BSD_HEIGHT")[0]; valid = np.isfinite(h.data)
comp = fld.by_modality("BSD_COMP")[0].data
grid = grid_of(fld[fld.reference], name="polymer-fine-demo")
feats, maps, stats = detect_relief_features(remove_plane(np.where(valid, h.data, 0), valid), valid, grid,
    sigma=None, z_afm=None, composition=comp, edge_mask=composition_edges(comp, valid),
    extra_evidence=None, height_label="bsd_sfs_height_survey", relative_scale=True)
print(stats["n_features"], "features from BSD only (polymer fine)")
for material in [None, "metal", "polymer", "nanostructure"]:
    recommend(feats, grid, afm_pitch_um=None, material=material)
    print(f"material={material!s:<14} ->", ", ".join(sorted({r['action'] for f in feats for r in f.recommendations})))
"""))
    cells.append(md("### 10.4 Relief map for other modules\n`survey_relief(fld)` returns the BSD-only relief and a topography mask on the BSD grid, e.g. to mask relief before segmenting composition."))
    cells.append(code("""
from corrai.features.survey import survey_relief
r = survey_relief(samples["brass"]["main"])
fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
lo, hi = np.nanpercentile(r.relief, (1, 99))
axs[0].imshow(r.relief, cmap="RdBu_r", vmin=lo, vmax=hi); axs[0].set_title("brass: BSD-only relief (relative units)")
axs[1].imshow(r.topo_mask, cmap="gray"); axs[1].set_title(f"topography mask: {r.topo_mask.mean():.0%} of the field")
for ax in axs: ax.axis("off")
fig.tight_layout()
"""))

    # ---------------------------------------------------------------- 11. composition
    if has_comp:
        cells.append(md("""
## 11. Composition from BSD (Sebastian)

The instrument's BSD composition map is the mean of the four quadrants, so it carries topography too; the
quadrant differences carry the relief. `analyse_bsd_contrast` sorts BSD objects into compositional and topographic,
and `phase_map_by_contrast(..., n_phases="auto")` chooses the number of phases from phase interiors (BIC plus
separation, histogram-dip, area and coherence tests). On brass it recovers the two EDS phases.
"""))
        if (repo / "scripts" / "run_composition.py").exists():
            cells.append(md("### 11.1 EDS plan from BSD alone (and from SE alone for the wire)\nComposition objects and phase regions become features; nearby objects share one EDS map, isolated small ones get a point spectrum, and each phase gets one point. The wire has no BSD: its phases come from the SE image alone (texture + split), with the same EDS rules."))
            cells.append(code("""
show_png(REPORT / "features" / "brass_main_eds.png", REPORT / "features" / "polymer_fine_eds.png",
         REPORT / "composition" / "wire_wire10" / "se_phases.png")
for f in sorted((REPORT / "composition").glob("*.md")):
    show_md(f)
"""))
            cells.append(md("### 11.2 Phases and objects, step by step"))
        cells.append(code("""
from corrai.composition import analyse_bsd_contrast, phase_map_by_contrast
brass = samples["brass"]["main"]
bc, objects = analyse_bsd_contrast(brass)
print("BSD objects:", objects.counts())
pitch = float(abs(brass[brass.reference].pixel_size_um[0]))
pm = phase_map_by_contrast(bc.total, bc.valid, pitch_um=pitch, n_phases="auto")
print(pm.info["n_phases_choice"].summary())

fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
axs[0].imshow(bc.total, cmap="gray"); axs[0].set_title("BSD sum (composition + topography)")
axs[1].imshow(pm.labels, cmap="viridis"); axs[1].set_title(f"BSD phases (auto), coverage {pm.coverage:.0%}")
axs[2].imshow(warp_to_reference(ratio, reg["EDS"].T, brass[brass.reference].shape), cmap="coolwarm")
axs[2].set_title("EDS Cu/(Cu+Zn), registered (for comparison only)")
for ax in axs: ax.axis("off")
fig.tight_layout()
"""))

    # ---------------------------------------------------------------- 12. loop
    if (repo / "scripts" / "run_pipeline.py").exists():
        cells.append(md("""
## 12. The measurement loop: survey → suggest → measure → register → validate

A real session in five steps, with the existing data standing in for new measurements:

1. **Survey** (SE + BSD only): the relief and composition features above.
2. **Suggest**: the plan is made *before* any slow measurement (no AFM, EDS or FIRE used).
3. **Measure + register (simulated)**: each step the existing data covers is cut out of the raw AFM / FIRE /
   EDS map *at the stage position*, so the real stage offset is inside the crop, then registered to the survey
   frame like a new measurement. Each instrument learns its stage offset from its first confidently
   registered scan and aims the next ones with it. Each scanning instrument starts with a coarse
   20 µm **alignment scan** at its current position, only to learn that offset.
4. **Validate**: does the simulated AFM scan show the feature with the predicted sign?
5. **Display**: the plan on the survey image, coloured by outcome, and the position error of each scan.
"""))
        cells.append(code("""
mat = " ".join(f"--material {k}={v}" for k, v in MATERIALS.items() if v)
!python scripts/run_pipeline.py $mat
show_md(REPORT / "pipeline" / "summary.md")
show_png(REPORT / "pipeline" / "brass_main.png", REPORT / "pipeline" / "polymer_fine.png",
         REPORT / "pipeline" / "wire_wire10.png")
"""))
        if (repo / "scripts" / "run_descriptions.py").exists():
            cells.append(md("""
### 12.1 Descriptions (task 4)

`run_descriptions.py` turns each loop result into a description: the channels, the detection and planning methods
with their parameters, each planned measurement with the signals that chose it, how it was validated, and a
confidence level from the counts of confirmed targets, per method and per scan scale. Every sentence is built
from the numbers in the result files.
"""))
            cells.append(code("""
!python scripts/run_descriptions.py
from corrai.describe.access import load_descriptions, to_llm_context
desc = load_descriptions(REPORT / "descriptions" / "descriptions.json")
print(to_llm_context(desc, samples=["wire"], sections=("confidence", "findings"))[:4000])
"""))

    # ---------------------------------------------------------------- 13. questions
    if (repo / "corrai" / "ask").is_dir():
        cells.append(md("""
## 13. Ask in plain language

The results are exposed as tools (find features, measurement plan, roughness, contrast, loop results). With a
Claude API key in Colab's **Secrets** panel (key icon on the left, name `ANTHROPIC_API_KEY`, notebook access on),
Claude picks the tools and writes the answer; every number comes from the tool results. Without a key, keyword
rules call the same tools.
"""))
        cells.append(code("""
!pip -q install anthropic
try:
    from google.colab import userdata
    os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")
except Exception:
    print("no ANTHROPIC_API_KEY secret: answers use the offline keyword rules")
from corrai.ask import answer
from corrai.ask.plot import plot_answer


def ask_corrai(question, figure=True):
    a = answer(question, str(REPORT))
    display(Markdown(f"**Q:** {question}"))
    print(f"[{a.mode}; tools: {', '.join(c['tool'] for c in a.tool_calls)}]")
    print(a.text)
    if figure and a.field and a.feature_ids:
        plot_answer(a, DATA, str(REPORT)); plt.show()
    return a
"""))
        cells.append(code("""
ask_corrai("Cu-rich regions with notable relief in brass: where should I measure roughness?")
"""))
        cells.append(code("""
ask_corrai("Which protrusions in the polymer are softer, and how should I confirm them?")
ask_corrai("What should I measure next on the wire, and how long will it take?", figure=False)
"""))

        if (repo / "corrai" / "ask" / "bond.py").exists():
            cells.append(md("""
### 13.1 Literature from Valency MCP Bond

`corrai.ask.bond` calls **Valency MCP Bond** (`https://mcp.valency.io/`, the MCP server over 45M+ papers) to ground
each method in published work. Claude can call it as the `literature` tool. Create a token at
https://hub.valency.io/settings/access-tokens and store it in **Secrets** as `VALENCY_TOKEN`. Papers only support
methods: measured numbers still come from CorrAI's own tools.
"""))
            cells.append(code("""
!pip -q install mcp
try:
    from google.colab import userdata
    os.environ["VALENCY_TOKEN"] = userdata.get("VALENCY_TOKEN")
except Exception:
    print("no VALENCY_TOKEN secret: the literature tool will say it is not configured")
from corrai.ask import bond
from corrai.ask.fallback import format_paper
for name, query in list(bond.METHOD_QUERIES.items())[:3]:
    r = bond.literature(query, limit=3)
    lines = [f"- {format_paper(p)}" for p in r["papers"]] if "papers" in r else [r["error"]]
    display(Markdown(chr(10).join([f"**{name}**", ""] + lines)))
"""))
            cells.append(code("""
ask_corrai("Find Cu-rich regions with notable surface relief in brass, recommend where to measure roughness, "
           "and cite one paper supporting BSD-based topography.", figure=False)
"""))

    # ---------------------------------------------------------------- 14. app
    if (repo / "scripts" / "app.py").exists():
        cells.append(md("""
## 14. Interactive app

One tab per challenge task (explain the contrast, surface geometry, find & recommend in plain language, transfer &
confidence), an overview that maps the challenge's expected outputs to the results, and the **live loop** (each
planned scan acquired at the stage position, registered and validated step by step, with the stage offset learned
from the first good scan). Run the cell and open the public `gradio.live` link it prints.
"""))
        cells.append(code("""
!pip -q install gradio
import importlib, app as corrai_app
importlib.reload(corrai_app)
corrai_app.DATA, corrai_app.REPORT = DATA, REPORT
corrai_app.launch(share=True)
"""))

    # ---------------------------------------------------------------- 15. summary
    cells.append(md("""
## 15. Summary and download

* **Registration:** every AFM, EDS and FIRE map is placed automatically, except the noisy polymer fine EDS map,
  which gets a landmark request instead of a guess.
* **Survey:** about 2 in 3 features found from SE/BSD alone are confirmed by AFM; small, shallow relief is often
  missed, which is why the plan proposes targeted AFM scans rather than replacing them.
* **Loop:** the stage offsets (2–20 µm) are larger than the planned scans. One coarse alignment scan per instrument
  learns them, and the planned scans then land within 0.04–0.34 µm of their target; the simulated AFM scans confirm
  11 of 14 targeted features (brass 6/8, polymer 3/3, wire 2/3).
* **Limits:** BSD height needs AFM to give nm (the gain does not transfer on the polymer); EDS cannot tell PS from
  LDPE, so the plan recommends a FIRE map there.

The cell below zips `report/` (tables, JSON and figures) for download.
"""))
    cells.append(code("""
shutil.make_archive("/content/CorrAI_report", "zip", REPORT)
try:
    from google.colab import files
    files.download("/content/CorrAI_report.zip")
except ImportError:
    print("report zipped to /content/CorrAI_report.zip")
"""))
    return {"cells": cells, "metadata": {"colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    repo, out = Path(sys.argv[1]), Path(sys.argv[2])
    nb = build(repo)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
    print(f"wrote {out}: {len(nb['cells'])} cells ({n_code} code)")
