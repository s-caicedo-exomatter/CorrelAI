"""SE-only phase detection and EDS recommendations for fields without BSD: method comparison.

    python scripts/experiments/se_only_eds.py      # ≈ 2 min → report/composition/se_only_eds.{json,md,png}

Methods (:mod:`corrai.composition.se_only`, input = SE image only): ``contrast`` (the BSD phase
method on SE brightness), ``texture`` (mixture on SE brightness + local std), ``watershed`` (the
survey's segmentation, objects vs background; its objects also get the grouped-object EDS plan),
``superpixel`` (SLIC regions clustered on brightness + std).

Fields and references (used only to score, never by the methods):

* wire/wire10 (60 µm, SE 15 nm → 60 nm working grid): EDS Nb, Cu registered to SE. Reference =
  Nb-rich vs Cu-rich (Nb − Cu after 0.3 µm smoothing, |difference| < 0.2 = mixed band, not scored).
  AFM 20 µm (registered) for the height of each phase.
* wire/wire11 (700 µm overview, 0.7 µm grid): EDS C, N, O, Al, Si, Cu, Nb, Sn in the SE frame.
  Reference = k-means (k = 3) on the maps smoothed by 2 px (1.4 µm): filament core, Cu stabiliser, mount.
* brass/main (28 µm, BSD present but ignored): EDS Cu-rich (α) vs Zn-rich (β) from
  ``report/composition/brass_main/maps.npz`` (run ``run_composition.py`` first); the BSD phase
  map from the same file is scored too, as the BSD baseline.

Scores: phase purity (each found phase → its majority reference phase), adjusted Rand index,
reference phases recovered, boundary precision / recall within 0.5 µm; for the EDS plan: number
of maps and points, maps that hold ≥ 2 reference phases (each ≥ 20 % of the box), points in a pure
reference phase (≥ 90 % within 0.45 µm) and the reference phases the points sample.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from corrai.composition.se_only import SE_ONLY_METHODS, se_eds_plan, se_phases  # noqa: E402
from corrai.features.objects import downsample_to  # noqa: E402
from corrai.features.schema import Grid  # noqa: E402
from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.transforms import load_results, warp_to_reference  # noqa: E402

OUT = Path("report/composition")
TOL_UM = 0.5          # boundary tolerance
POINT_R_UM = 0.45     # EDS point: half the EDS resolution (0.9 µm)


# ------------------------------------------------------------------ fields

def _grid_for(ch, img_shape, pw, name):
    M = ch.pixel_to_world_matrix()
    x0 = M[0, 2] - 0.5 * abs(ch.pixel_size_um[1]) + 0.5 * pw
    y0 = M[1, 2] - 0.5 * abs(ch.pixel_size_um[0]) + 0.5 * pw
    return Grid(img_shape, (pw, pw), (x0, y0), name, "registered")


def wire10(data):
    fld = load_sample(data, "wire").fields["wire10"]
    reg = load_results(Path("report/registration/wire_wire10.json"))
    se = fld[fld.reference]
    pw = 0.06
    img = downsample_to(se.data, se.pixel_size_um, pw)
    sx = abs(se.pixel_size_um[1]) / pw
    S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sx, 0.5 * sx - 0.5], [0, 0, 1.0]])
    E = {el: warp_to_reference(fld[f"eds_{el}_60um_1000px"].data.astype(np.float32), S @ reg["EDS"].T, img.shape)
         for el in ("Cu", "Nb")}
    cov = np.isfinite(E["Nb"]) & np.isfinite(E["Cu"])
    d = ndi.gaussian_filter(np.nan_to_num(E["Nb"]), 0.3 / pw) - ndi.gaussian_filter(np.nan_to_num(E["Cu"]), 0.3 / pw)
    truth = np.where(cov, np.where(d > 0.2, 1, np.where(d < -0.2, 0, -1)), -1).astype(np.int8)
    hard = np.where(cov, (d > 0).astype(np.int8), -1).astype(np.int8)
    z = fld["afm_topography_retrace_20um_500px"].data.astype(np.float32)
    z = (z - np.nanmedian(z, axis=1, keepdims=True)) * 1000
    Z = warp_to_reference(z, S @ reg["AFM"].T, img.shape) if reg["AFM"].status == "registered" else None
    return dict(name="wire/wire10", img=img, valid=np.isfinite(img), grid=_grid_for(se, img.shape, pw, "wire-wire10"),
                truth=truth, hard=hard, truth_names=["Cu-rich", "Nb-rich"], afm=Z, bsd=None,
                note="EDS Nb vs Cu (registered); mixed band not scored")


def wire11(data):
    fld = load_sample(data, "wire").fields["wire11"]
    se = fld[fld.reference]
    pw = 0.7
    img = downsample_to(se.data, se.pixel_size_um, pw)
    els = ["Al", "C", "Cu", "N", "Nb", "O", "Si", "Sn"]
    X = np.stack([ndi.gaussian_filter(downsample_to(fld[f"eds_{e}_700um_1000px"].data, se.pixel_size_um, pw), 2.0)
                  for e in els], -1)
    km = KMeans(3, n_init=5, random_state=0).fit(X.reshape(-1, len(els))[::5])
    lab = km.predict(X.reshape(-1, len(els))).reshape(img.shape)
    names = []
    for c in km.cluster_centers_:
        top = sorted(zip(c, els), reverse=True)[:3]
        names.append("+".join(e for v, e in top if v > 0.1))
    truth = lab.astype(np.int8)
    return dict(name="wire/wire11", img=img, valid=np.isfinite(img), grid=_grid_for(se, img.shape, pw, "wire-wire11"),
                truth=truth, hard=truth, truth_names=names, afm=None, bsd=None,
                note="EDS k-means (k = 3) on 8 element maps, same frame as SE")


def brass(data):
    fld = load_sample(data, "brass").fields["main"]
    se = fld[fld.reference]
    mp = np.load(OUT / "brass_main" / "maps.npz")
    cov = np.isfinite(mp["eds_cu_fraction_on_bsd"].astype(np.float32)) & mp["valid"]
    truth = np.where(cov, mp["eds_cu_rich_on_bsd"].astype(np.int8), -1).astype(np.int8)
    pw = abs(se.pixel_size_um[1])
    img = se.data.astype(np.float32)
    bsd = mp["phases_no_mask"].astype(np.int8)
    return dict(name="brass/main", img=img, valid=mp["valid"] & np.isfinite(img), grid=_grid_for(se, img.shape, pw, "brass-main"),
                truth=truth, hard=truth, truth_names=["Zn-rich (β)", "Cu-rich (α)"], afm=None, bsd=bsd,
                note="EDS Cu-rich vs Zn-rich (pipeline, registered); BSD ignored by the SE methods")


# ------------------------------------------------------------------ scores

def phase_scores(lab, truth, hard, pitch):
    ok = (lab >= 0) & (truth >= 0)
    a, b = lab[ok].astype(int), truth[ok].astype(int)
    nt = int(truth.max()) + 1
    C = np.zeros((int(a.max()) + 1, nt))
    np.add.at(C, (a, b), 1)
    purity = float(C.max(1).sum() / C.sum())
    major = set(C.argmax(1)[C.sum(1) > 0.01 * C.sum()].tolist())
    step = max(a.size // 400000, 1)
    ari = float(adjusted_rand_score(b[::step], a[::step]))
    tol = max(TOL_UM / pitch, 1.5)
    both = (lab >= 0) & (hard >= 0)
    bm = find_boundaries(np.where(both, lab, -1), mode="inner") & ndi.binary_erosion(both, iterations=2)
    bt = find_boundaries(np.where(both, hard, -1), mode="inner") & ndi.binary_erosion(both, iterations=2)
    dt_t = ndi.distance_transform_edt(~bt)
    dt_m = ndi.distance_transform_edt(~bm)
    P = float((dt_t[bm] <= tol).mean()) if bm.any() else float("nan")
    R = float((dt_m[bt] <= tol).mean()) if bt.any() else float("nan")
    F = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return {"purity": purity, "ari": ari, "ref_phases_recovered": f"{len(major)}/{nt}", "boundary_precision": P,
            "boundary_recall": R, "boundary_f1": F}


def _px(grid, x, y):
    return (y - grid.origin_um[1]) / grid.pitch_um[0], (x - grid.origin_um[0]) / grid.pitch_um[1]


def plan_checks(feats, truth, grid):
    nt = int(truth.max()) + 1
    H, W = truth.shape
    maps, points = [], []
    for f in feats:
        for r in f.recommendations:
            if r["action"] == "EDS map":
                x0, y0, w, h = r["scan_box_um"]
                r0, c0 = _px(grid, x0, y0)
                r1, c1 = _px(grid, x0 + w, y0 + h)
                box = truth[max(int(r0), 0):min(int(np.ceil(r1)), H), max(int(c0), 0):min(int(np.ceil(c1)), W)]
                t = box[box >= 0]
                fr = np.bincount(t, minlength=nt) / max(t.size, 1)
                maps.append({"box_um": [x0, y0, w, h], "fractions": fr.tolist(), "two_phase": bool(np.sort(fr)[-2] >= 0.2) if nt > 1 else False,
                             "present": [int(i) for i in np.flatnonzero(fr >= 0.05)]})
            elif r["action"] == "EDS point spectrum":
                x, y = r["position_um"]
                rr, cc = _px(grid, x, y)
                rad = max(POINT_R_UM / grid.pitch_um[0], 1.0)
                yy, xx = np.ogrid[:H, :W]
                disk = (yy - rr) ** 2 + (xx - cc) ** 2 <= rad ** 2
                t = truth[disk & (truth >= 0)]
                fr = np.bincount(t, minlength=nt) / max(t.size, 1) if t.size else np.zeros(nt)
                points.append({"xy_um": [x, y], "ref_phase": int(fr.argmax()) if t.size else -1, "purity": float(fr.max()),
                               "pure": bool(fr.max() >= 0.9)})
    sampled = sorted({p["ref_phase"] for p in points if p["pure"]})
    in_maps = sorted({i for m in maps for i in m["present"]})
    return {"n_maps": len(maps), "map_area_um2": float(sum(m["box_um"][2] * m["box_um"][3] for m in maps)),
            "maps_two_phase": f"{sum(m['two_phase'] for m in maps)}/{len(maps)}", "n_points": len(points),
            "points_pure": f"{sum(p['pure'] for p in points)}/{len(points)}",
            "ref_phases_by_points": f"{len(sampled)}/{nt}", "ref_phases_in_maps": f"{len(in_maps)}/{nt}",
            "maps": maps, "points": points}


def afm_heights(lab, Z):
    if Z is None:
        return None
    ok = np.isfinite(Z) & (Z != 0) & (lab >= 0)
    if ok.sum() < 100:
        return None
    return {int(j): round(float(np.mean(Z[ok & (lab == j)])), 1) for j in np.unique(lab[ok])}


# ------------------------------------------------------------------ run

def run_field(fd):
    rows, plans = [], {}
    pitch = fd["grid"].pitch_um[0]
    ref = {"field": fd["name"], "method": "EDS reference", "n_phases": int(fd["truth"].max()) + 1,
           "afm_height_nm_by_phase": afm_heights(fd["truth"], fd["afm"]),
           "mixed_band_fraction": float(((fd["truth"] < 0) & (fd["hard"] >= 0)).sum() / max((fd["hard"] >= 0).sum(), 1))}
    rows.append(ref)
    cands = [(m, None) for m in SE_ONLY_METHODS]
    if fd["bsd"] is not None:
        cands.append(("BSD (baseline)", fd["bsd"]))
    for m, given in cands:
        t0 = time.time()
        if given is None:
            ph = se_phases(m, fd["img"], fd["valid"], fd["grid"])
            lab, k, D = ph.labels, ph.n_phases, ph.separation_D
            plan = se_eds_plan(ph, fd["grid"], prefix=fd["grid"].name)
        else:
            lab, k, D, plan, ph = given, int(given.max()) + 1, float("nan"), None, None
        dt = time.time() - t0
        row = {"field": fd["name"], "method": m, "seconds": round(dt, 1), "n_phases": k, "separation_D": round(D, 2),
               "phase_fractions": [round(float(x), 3) for x in np.bincount(lab[lab >= 0], minlength=k) / max((lab >= 0).sum(), 1)],
               **{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in phase_scores(lab, fd["truth"], fd["hard"], pitch).items()},
               "afm_height_nm_by_phase": afm_heights(lab, fd["afm"])}
        if plan is not None:
            for kind in ("phases", "objects"):
                if plan[kind] or kind == "phases":
                    pc = plan_checks(plan[kind], fd["truth"], fd["grid"])
                    row[f"plan_{kind}"] = {kk: v for kk, v in pc.items() if kk not in ("maps", "points")}
                    plans[(m, kind)] = pc
        if ph is not None and "table" in ph.info:
            row["k_table"] = [{kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in r.items()} for r in ph.info["table"]]
        rows.append(row)
        plans[(m, "labels")] = lab
        print(json.dumps({kk: v for kk, v in row.items() if kk != "k_table"}, ensure_ascii=False, default=str), flush=True)
    return rows, plans


def draw(fields, results, path):
    ncol = 2 + len(SE_ONLY_METHODS) + 1
    fig, axes = plt.subplots(len(fields), ncol, figsize=(3.3 * ncol, 3.6 * len(fields)))
    for i, fd in enumerate(fields):
        rows, plans = results[fd["name"]]
        g = fd["grid"]
        ext = [g.origin_um[0], g.origin_um[0] + g.shape[1] * g.pitch_um[1], g.origin_um[1] + g.shape[0] * g.pitch_um[0], g.origin_um[1]]
        ax = axes[i]
        lo, hi = np.nanpercentile(fd["img"], [1, 99])
        ax[0].imshow(fd["img"], cmap="gray", vmin=lo, vmax=hi, extent=ext)
        ax[0].set_title(f"{fd['name']}: SE (the only input)", fontsize=8)
        ax[1].imshow(np.ma.masked_less(fd["truth"], 0), cmap="tab10", vmin=0, vmax=9, extent=ext, interpolation="nearest")
        ax[1].set_title("EDS reference: " + " / ".join(fd["truth_names"]), fontsize=7)
        meths = list(SE_ONLY_METHODS) + (["BSD (baseline)"] if fd["bsd"] is not None else [])
        for j, m in enumerate(meths):
            a = ax[2 + j]
            lab = plans[(m, "labels")]
            a.imshow(np.ma.masked_less(lab, 0), cmap="Set2", vmin=0, vmax=7, extent=ext, interpolation="nearest")
            r = next(x for x in rows if x["method"] == m)
            t = f"{m}: k={r['n_phases']}, purity {r['purity']:.2f}, ARI {r['ari']:.2f}, bF1 {r['boundary_f1']:.2f}"
            for kind, col in (("objects", "gold"), ("phases", "red")):
                pc = plans.get((m, kind))
                if pc is None:
                    continue
                for mp in pc["maps"]:
                    x0, y0, w, h = mp["box_um"]
                    a.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=col, lw=1.4 if kind == "phases" else 0.7))
                for p in pc["points"]:
                    a.plot(*p["xy_um"], marker="x", color="red" if p["pure"] else "magenta", ms=7, mew=2)
                t += f"\n{kind} plan: {pc['n_maps']} maps ({pc['maps_two_phase']} 2-phase), {pc['n_points']} pts ({pc['points_pure']} pure)"
            a.set_title(t, fontsize=6.5)
        for a in ax[2 + len(meths):]:
            a.axis("off")
        for a in ax:
            a.tick_params(labelsize=6)
    fig.suptitle("SE-only phases and EDS plans vs EDS (reference used only for scoring). Red boxes / x: phase plan "
                 "(boundary maps, one point per phase); gold boxes: watershed objects grouped (5 µm, ≤ 20 µm); magenta x: point not in a pure phase",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def write_md(results, path):
    L = ["# SE-only phases and EDS recommendations (fields without BSD)", "",
         "Input to every method: the SE image only. EDS (and AFM) only score the result. "
         "See `scripts/experiments/se_only_eds.py` and `corrai/composition/se_only.py`.", ""]
    L += ["## Phase maps", "", "| field | method | k | D | purity | ARI | ref. phases | boundary P / R / F1 | AFM nm by phase | s |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, (rows, _) in results.items():
        for r in rows:
            if r["method"] == "EDS reference":
                L.append(f"| {name} | EDS reference | {r['n_phases']} | | | | | | {r['afm_height_nm_by_phase'] or ''} | |")
                continue
            L.append(f"| {name} | {r['method']} | {r['n_phases']} | {r['separation_D']} | {r['purity']:.2f} | {r['ari']:.2f} | "
                     f"{r['ref_phases_recovered']} | {r['boundary_precision']:.2f} / {r['boundary_recall']:.2f} / {r['boundary_f1']:.2f} | "
                     f"{r['afm_height_nm_by_phase'] or ''} | {r['seconds']} |")
    L += ["", "## EDS plans", "", "| field | method | plan | maps | map area µm² | 2-phase maps | points | pure points | ref. phases by points | ref. phases in maps |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, (rows, _) in results.items():
        for r in rows:
            for kind in ("phases", "objects"):
                pc = r.get(f"plan_{kind}")
                if pc:
                    L.append(f"| {name} | {r['method']} | {kind} | {pc['n_maps']} | {pc['map_area_um2']:.0f} | {pc['maps_two_phase']} | "
                             f"{pc['n_points']} | {pc['points_pure']} | {pc['ref_phases_by_points']} | {pc['ref_phases_in_maps']} |")
    path.write_text("\n".join(L) + "\n")


def main():
    fields = [wire10("Data"), wire11("Data"), brass("Data")]
    results = {}
    for fd in fields:
        print(f"== {fd['name']} ({fd['note']})", flush=True)
        results[fd["name"]] = run_field(fd)
    payload = {name: rows for name, (rows, _) in results.items()}
    (OUT / "se_only_eds.json").write_text(json.dumps(payload, indent=2, default=float, ensure_ascii=False))
    write_md(results, OUT / "se_only_eds.md")
    draw(fields, results, OUT / "se_only_eds.png")


if __name__ == "__main__":
    main()
