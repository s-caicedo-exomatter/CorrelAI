"""Research comparisons behind the composition pipeline's choices (not part of the pipeline).

    python scripts/experiments/composition_studies.py      # ≈ 10 min; writes report/composition/studies.{json,md}

1. Relief classifier, feature sets: spatial CV per field with all / sum-only / differences-only features.
2. Transfer: between the polymer fields, polymer → brass, brass → polymer (with and without the
   inclusion), brass + polymer training; ROC AUC of relief vs flat against training-free scores.
3. Brass crop without the inclusion: relief CV (too few examples) and phase from BSD (threshold).
4. Phase maps on brass: relief-mask variants × (Otsu 2 phases, GMM 3 phases, automatic), scored
   against EDS; smoothing scale; sensitivity of the automatic phase count.
5. Polymer phase counts by mask and smoothing scale (no ground truth).

Same protocol as the earlier notebook sections 7.4–7.9 (thresholds fitted inside the AFM ∩ EDS
area for the brass mask comparison), so the numbers are comparable with those.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.filters import threshold_otsu  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from corrai.composition import bsd_classifier as K  # noqa: E402
from corrai.composition import bsd_contrast, element_maps_from_cube, load_composition  # noqa: E402
from corrai.composition.phases import choose_n_phases, phase_map_by_contrast, relief_mask  # noqa: E402
from corrai.composition.pipeline import afm_on_grid, bsd_pitch, bsd_vs_eds_stage  # noqa: E402
from corrai.loaders import load_sample  # noqa: E402
from corrai.registration.transforms import load_results  # noqa: E402

DATA, REG, OUT = Path("Data"), Path("report/registration"), Path("report/composition")
FEATURE_SETS = {"all": ("sum", "differences", "mixed"), "sum only": ("sum",), "differences only": ("differences",)}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)


def setup(sample, fname):
    fld = load_sample(DATA, sample).fields[fname]
    reg_all = load_results(REG / f"{sample}_{fname}.json")
    bc = bsd_contrast(fld)
    pitch = bsd_pitch(fld)
    afm = afm_on_grid(fld, reg_all, bc.total.shape)
    rl = K.afm_relief_labels(afm.trace_nm, afm.retrace_nm, afm.area & bc.valid, pitch)
    F, names = K.bsd_features(bc, pitch)
    return dict(fld=fld, reg=reg_all, bc=bc, pitch=pitch, afm=afm, rl=rl, F=F, names=names)


def sel(d, fs):
    return d["F"][..., K.select_features(d["names"], FEATURE_SETS[fs])]


def score(P, rl):
    return {k: round(v, 3) for k, v in K.relief_scores(P, rl).items()}


def predict_on_area(model, F, area):
    return K.predict_proba_map(model, np.where(area[..., None], F, np.nan))


def main():
    res = {}
    R = {"fine": setup("polymer", "fine"), "broad": setup("polymer", "broad")}
    RB = setup("brass", "main")
    log("set up")

    # the brass inclusion: the largest connected pit region (dilated); used to score/train without it
    rlb = RB["rl"]
    lab_, n_ = ndi.label(ndi.binary_closing(rlb.labels == 2, iterations=3))
    sizes = ndi.sum(np.ones_like(lab_), lab_, range(1, n_ + 1))
    inclusion = ndi.binary_dilation(lab_ == (np.argmax(sizes) + 1), iterations=15)
    rlb_noinc = K.ReliefLabels(np.where(inclusion, -1, rlb.labels), rlb.relief_nm, rlb.sigma_nm, rlb.area, rlb.info)

    # ---------------------------------------------------------------- 1. feature sets
    cv = {}
    res["1_feature_sets_cv"] = {}
    for nm, d in (("polymer fine", R["fine"]), ("polymer broad", R["broad"]), ("brass", RB)):
        res["1_feature_sets_cv"][nm] = {}
        for fs in FEATURE_SETS:
            c = K.spatial_cv(sel(d, fs), d["rl"], pitch_um=d["pitch"])
            cv[(nm, fs)] = c
            row = score(c.oof_proba, d["rl"])
            if nm == "brass":
                row["without inclusion"] = score(c.oof_proba, rlb_noinc)
            res["1_feature_sets_cv"][nm][fs] = row
    log("1 feature sets")

    # ---------------------------------------------------------------- 2. transfer
    tr = res["2_transfer"] = {"polymer fields": {}, "polymer -> brass": {}, "brass -> polymer": {}}
    for src, dst in (("fine", "broad"), ("broad", "fine")):
        for fs in FEATURE_SETS:
            m = K.train(sel(R[src], fs), R[src]["rl"])
            tr["polymer fields"][f"{src} -> {dst}, {fs}"] = score(predict_on_area(m, sel(R[dst], fs), R[dst]["rl"].area), R[dst]["rl"])
    m_poly = {}
    for fs in FEATURE_SETS:
        m_poly[fs] = K.train([sel(R["fine"], fs), sel(R["broad"], fs)], [R["fine"]["rl"], R["broad"]["rl"]])
        P = predict_on_area(m_poly[fs], sel(RB, fs), rlb.area)
        tr["polymer -> brass"][fs] = {**score(P, rlb), "without inclusion": score(P, rlb_noinc)}
    P_b2p = {}
    for fs in FEATURE_SETS:
        m = K.train(sel(RB, fs), rlb)
        for dst in ("fine", "broad"):
            P = predict_on_area(m, sel(R[dst], fs), R[dst]["rl"].area)
            tr["brass -> polymer"][f"brass -> {dst}, {fs}"] = score(P, R[dst]["rl"])
            if fs == "all":
                P_b2p[("brass", dst)] = P
    m_noinc = K.train(RB["F"], rlb, mask=~inclusion)
    for dst in ("fine", "broad"):
        P = predict_on_area(m_noinc, R[dst]["F"], R[dst]["rl"].area)
        tr["brass -> polymer"][f"brass without inclusion -> {dst}, all"] = score(P, R[dst]["rl"])
        P_b2p[("brass_noinc", dst)] = P
    # brass CV with all polymer pixels added to each training fold
    rr_, cc_ = np.nonzero(rlb.area)
    H, W = rlb.labels.shape
    nb = 4
    br = np.clip(((np.arange(H) - rr_.min()) * nb) // (rr_.max() + 1 - rr_.min()), 0, nb - 1)
    bcl = np.clip(((np.arange(W) - cc_.min()) * nb) // (cc_.max() + 1 - cc_.min()), 0, nb - 1)
    fold = np.where(rlb.area, (br[:, None] + bcl[None, :]) % nb, -1)
    oof = np.full((H, W, 3), np.nan, np.float32)
    buf = int(1.0 / RB["pitch"])
    for k in range(nb):
        test = fold == k
        m = K.train([RB["F"], R["fine"]["F"], R["broad"]["F"]], [rlb, R["fine"]["rl"], R["broad"]["rl"]],
                    mask=[rlb.area & ~ndi.binary_dilation(test, iterations=buf), None, None], seed=k)
        P = K.predict_proba_map(m, np.where(test[..., None], RB["F"], np.nan))
        oof[test] = P[test]
    tr["brass + polymer training (brass CV)"] = {**score(oof, rlb), "without inclusion": score(oof, rlb_noinc)}
    # ROC AUC relief vs flat
    auc = tr["roc_auc_relief_vs_flat"] = {}
    for dst, d in (("polymer fine", R["fine"]), ("polymer broad", R["broad"]), ("brass", RB)):
        v = d["bc"].valid
        lab = d["rl"].labels >= 0
        yt = d["rl"].labels[lab] > 0
        dm = np.hypot(d["bc"].d1 - np.median(d["bc"].d1[v]), d["bc"].d2 - np.median(d["bc"].d2[v]))
        S = d["bc"].smoothed(d["bc"].total)
        row = {"|d|": roc_auc_score(yt, dm[lab]), "|S - median|": roc_auc_score(yt, np.abs(S - np.median(S[v]))[lab]),
               "own spatial CV": roc_auc_score(yt, np.nan_to_num(cv[(dst, "all")].oof_proba[..., 1:].sum(-1))[lab])}
        if dst != "brass":
            for tag in ("brass", "brass_noinc"):
                row[f"{tag} model"] = roc_auc_score(yt, np.nan_to_num(P_b2p[(tag, dst.split()[1])][..., 1:].sum(-1))[lab])
        else:
            row["polymer model"] = roc_auc_score(yt, np.nan_to_num(predict_on_area(m_poly["all"], RB["F"], rlb.area)[..., 1:].sum(-1))[lab])
        auc[dst] = {k: round(float(x), 3) for k, x in row.items()}
    log("2 transfer")

    # ---------------------------------------------------------------- brass EDS phases on the BSD grid
    cf = load_composition(DATA, "brass")["main"]
    maps = element_maps_from_cube(cf.cube, ["Cu", "Zn"])
    _, b = bsd_vs_eds_stage(cf, RB["reg"]["EDS"], maps, RB["bc"].total.shape, RB["bc"].valid)
    cu_rich, vph = b["cu_rich_bsd"], b["eds_valid_bsd"]
    pB, vb = RB["pitch"], RB["bc"].valid

    # ---------------------------------------------------------------- 3. brass crop without the inclusion
    ri, _ = np.nonzero(inclusion)
    crop = np.zeros(rlb.area.shape, bool)
    crop[ri.max() + 60 - 15:, :] = True
    crop &= rlb.area & vph
    rl_crop = K.ReliefLabels(np.where(crop, rlb.labels, -1), rlb.relief_nm, rlb.sigma_nm, crop, rlb.info)
    cr = res["3_brass_crop"] = {"pixels": int(crop.sum()), "cu_rich_fraction": float(cu_rich[crop].mean()),
                                "relief_labels": {c: int((rl_crop.labels == i).sum()) for i, c in enumerate(K.CLASSES)},
                                "relief": {}, "phase": {}}
    cr["relief"]["brass model with inclusion (out-of-fold)"] = score(np.where(crop[..., None], cv[("brass", "all")].oof_proba, np.nan), rl_crop)
    for fs in FEATURE_SETS:
        cr["relief"][f"crop-only CV, {fs}"] = score(K.spatial_cv(sel(RB, fs), rl_crop, pitch_um=pB).oof_proba, rl_crop)
    Pr = np.nan_to_num(cv[("brass", "all")].oof_proba[..., 1:].sum(-1))
    cr["relief"]["predicted relief fraction by phase (AFM)"] = {
        nm: [round(float(np.mean(Pr[m_] > 0.5)), 4), round(float(np.mean(rlb.labels[m_] > 0)), 4)]
        for nm, m_ in (("Cu-rich", crop & cu_rich), ("Zn-rich", crop & ~cu_rich))}
    F_ph, names_ph = K.bsd_features(RB["bc"], pB, scales_um=(0.08, 0.16, 0.32, 0.64, 1.28))
    ph_lab = K.phase_labels(np.where(cu_rich, 1, 0), crop, pB, boundary_um=1.0)
    for fs in FEATURE_SETS:
        c = K.spatial_cv(F_ph[..., K.select_features(names_ph, FEATURE_SETS[fs])], ph_lab, pitch_um=pB,
                         class_names=("Zn-rich", "Cu-rich"))
        cr["phase"][f"learned, {fs}"] = round(c.balanced_accuracy, 3)
    del F_ph
    lab_ph = ph_lab.labels >= 0
    for s_um in (0.3, 0.6, 1.0):
        Ss = ndi.gaussian_filter(RB["bc"].total, s_um / pB)
        pred = (Ss < threshold_otsu(Ss[crop])).astype(int)
        cr["phase"][f"Otsu threshold, {s_um} um"] = round(float(np.mean([np.mean(pred[lab_ph & (ph_lab.labels == c)] == c) for c in (0, 1)])), 3)
    log("3 crop")

    # ---------------------------------------------------------------- 4. phase maps on brass
    truth = K.phase_labels(np.where(cu_rich, 1, 0), vph, pB, boundary_um=1.0).labels
    eval_area = rlb.area & vph & (truth >= 0)
    near = ndi.binary_dilation(rlb.labels > 0, iterations=int(1.0 / pB)) & eval_area
    far = eval_area & ~near
    S3 = RB["bc"].smoothed(RB["bc"].total)
    sS = 1.4826 * np.median(np.abs(S3[vb] - np.median(S3[vb])))
    P_poly = predict_on_area(m_poly["all"], RB["F"], np.ones_like(vb))
    masks = {"none": None,
             "AFM relief (best case)": relief_mask((rlb.labels > 0).astype(float), 0.5, vb, pB),
             "brass model (out-of-fold)": relief_mask(np.nan_to_num(cv[("brass", "all")].oof_proba[..., 1:].sum(-1)), 0.5, vb, pB),
             "polymer model (transfer)": relief_mask(np.nan_to_num(P_poly[..., 1:].sum(-1)), 0.5, vb, pB),
             "|S - median| > 3 sigma": relief_mask(np.abs(S3 - np.median(S3[vb])) / sS, 3.0, vb, pB)}

    def bacc(pred, m):
        t, q = truth[m], pred[m]
        return round(float(np.mean([np.mean(q[t == c] == c) for c in (0, 1)])), 3)

    def scores(pred):
        return {"all": bacc(pred, eval_area), "near relief": bacc(pred, near), "far": bacc(pred, far)}

    ph = res["4_brass_phase_masks"] = {"eval_pixels": int(eval_area.sum()), "near": int(near.sum()), "far": int(far.sum()),
                                       "by_mask": {}, "smoothing_polymer_mask_otsu": {}, "sensitivity": {}}
    for nm, mk in masks.items():
        row = {"masked_fraction": round(float((mk & vb).sum() / vb.sum()), 4) if mk is not None else 0.0}
        pm2 = phase_map_by_contrast(RB["bc"].total, vb, pB, relief=mk, smooth_um=0.6, fit_mask=eval_area)
        row["Otsu, 2 phases"] = scores(np.where(pm2.labels >= 0, 1 - pm2.labels, -1))
        try:
            pm3 = phase_map_by_contrast(RB["bc"].total, vb, pB, relief=mk, smooth_um=0.6, n_phases=3, fit_mask=eval_area)
            row["GMM, 3 phases"] = scores(np.where(pm3.labels == 1, 1, np.where(pm3.labels == 2, 0, -1)))
        except Exception as e:                                   # noqa: BLE001
            row["GMM, 3 phases"] = f"failed ({type(e).__name__})"
        pma = phase_map_by_contrast(RB["bc"].total, vb, pB, relief=mk, smooth_um=0.6, n_phases="auto", fit_mask=eval_area)
        k = pma.info["n_phases"]
        row["auto"] = {"k": k, "n_bic": pma.info["n_phases_choice"].n_bic,
                       **(scores(np.where(pma.labels == k - 1, 0, np.where(pma.labels == k - 2, 1, -1))) if k >= 2 else {})}
        ph["by_mask"][nm] = row
    for s_um in (0.3, 0.6, 1.0):
        pm_ = phase_map_by_contrast(RB["bc"].total, vb, pB, relief=masks["polymer model (transfer)"], smooth_um=s_um, fit_mask=eval_area)
        ph["smoothing_polymer_mask_otsu"][str(s_um)] = scores(np.where(pm_.labels >= 0, 1 - pm_.labels, -1))
    variations = (dict(interior_q=1.0), dict(interior_q=0.7), dict(interior_q=0.3), dict(smooth_um=1.0),
                  dict(min_D=1.5), dict(min_D=3.0), dict(max_dip=0.3), dict(max_dip=0.7), dict(min_coherence=0.3),
                  dict(min_coherence=0.8), dict(min_area_frac=0.001, min_area_um2=0.3), dict(min_area_frac=0.02))
    for nm in ("none", "polymer model (transfer)"):
        ph["sensitivity"][nm] = {}
        for kw in variations:
            kw_ = {"smooth_um": 0.6, **kw}
            r = choose_n_phases(RB["bc"].total, vb, pB, relief=masks[nm], fit_mask=eval_area, k_max=4, **kw_)
            ph["sensitivity"][nm][", ".join(f"{a}={v}" for a, v in kw.items())] = r.n_phases
        pq = phase_map_by_contrast(RB["bc"].total, vb, pB, relief=masks[nm], smooth_um=0.6, n_phases="auto",
                                   fit_mask=eval_area, interior_q=1.0, k_max=4)
        thr2 = pq.info["n_phases_choice"].table[1]["thresholds"][0]
        lab2 = np.where(np.isfinite(pq.smoothed), (pq.smoothed > thr2).astype(int), -1)
        ph["sensitivity"][nm]["k=2 threshold fitted on all pixels (interior_q=1.0): score"] = bacc(np.where(lab2 >= 0, 1 - lab2, -1), eval_area)
    dark = (ndi.gaussian_filter(RB["bc"].total, 3) < np.median(RB["bc"].total[vb]) - 0.05) & vb & rlb.area
    ph["inclusion"] = {"bsd_dark_fraction_of_field": round(float(dark.sum() / vb.sum()), 4),
                       "afm_relief": round(float(np.mean(rlb.labels[dark] > 0)), 3),
                       "afm_flat": round(float(np.mean(rlb.labels[dark] == 0)), 3),
                       "covered_by_afm_relief_mask": round(float(np.mean(masks["AFM relief (best case)"][dark])), 3)}
    log("4 brass phases")

    # ---------------------------------------------------------------- 5. polymer phase counts
    pc = res["5_polymer_phase_counts"] = {}
    for f in ("fine", "broad"):
        d = R[f]
        oth = "broad" if f == "fine" else "fine"
        Pm = np.nan_to_num(K.predict_proba_map(K.train(R[oth]["F"], R[oth]["rl"]), d["F"])[..., 1:].sum(-1))
        v = d["bc"].valid
        variants = {"no mask": (None, None),
                    "AFM relief (AFM area)": (relief_mask((d["rl"].labels > 0).astype(float), 0.5, v, d["pitch"]), d["rl"].area),
                    f"model trained on {oth}": (relief_mask(Pm, 0.5, v, d["pitch"]), None)}
        pc[f] = {}
        for nm, (mk, fm) in variants.items():
            pc[f][nm] = {}
            for s_um in (0.2, 0.4, 0.6):
                r = choose_n_phases(d["bc"].total, v, d["pitch"], relief=mk, smooth_um=s_um, fit_mask=fm)
                pc[f][nm][str(s_um)] = {"k": r.n_phases, "n_bic": r.n_bic,
                                        "k2_D": round(r.table[1]["min_D"], 2), "k2_dip": round(r.table[1]["max_dip"], 2)}
    log("5 polymer phases")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "studies.json").write_text(json.dumps(res, indent=2, default=float, ensure_ascii=False))
    (OUT / "studies.md").write_text(to_markdown(res))
    log("written")


def esc(x) -> str:
    return str(x).replace("|", "\\|")


def to_markdown(res) -> str:
    L = ["# Composition studies", "", "Generated by `scripts/experiments/composition_studies.py`. "
         "Scores: balanced accuracy (chance 0.33 for relief, 0.5 for phases); relief found @ flat kept is "
         "P(raised)+P(pit) > 0.5.", ""]

    def rs(d):
        return f"{d['balanced_accuracy']:.2f} | {d['relief_found']:.2f} @ {d['flat_kept']:.2f}"
    L += ["## 1. Relief classifier: feature sets (spatial CV)", "", "| field | features | bal. acc | relief found @ flat kept |", "|---|---|---|---|"]
    for f, rows in res["1_feature_sets_cv"].items():
        for fs, d in rows.items():
            L.append(f"| {f} | {fs} | {rs(d)} |")
            if "without inclusion" in d:
                L.append(f"| {f}, without inclusion | {fs} | {rs(d['without inclusion'])} |")
    L += ["", "## 2. Transfer", "", "| experiment | bal. acc | relief found @ flat kept |", "|---|---|---|"]
    for grp in ("polymer fields", "polymer -> brass", "brass -> polymer"):
        for k, d in res["2_transfer"][grp].items():
            name = k if grp != "polymer -> brass" else f"polymer -> brass, {k}"
            L.append(f"| {name} | {rs(d)} |")
            if "without inclusion" in d:
                L.append(f"| {name}, scored without inclusion | {rs(d['without inclusion'])} |")
    d = res["2_transfer"]["brass + polymer training (brass CV)"]
    L.append(f"| brass + polymer training (brass CV) | {rs(d)} |")
    cols = sorted({k for r in res["2_transfer"]["roc_auc_relief_vs_flat"].values() for k in r})
    L += ["", "ROC AUC, relief vs flat (0.5 = no information):", "", "| field | " + " | ".join(esc(c) for c in cols) + " |"]
    L.append("|---|" + "---|" * len(cols))
    for f, r in res["2_transfer"]["roc_auc_relief_vs_flat"].items():
        L.append(f"| {f} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    cr = res["3_brass_crop"]
    L += ["", "## 3. Brass crop without the inclusion", "", f"{cr['pixels']} px, Cu-rich fraction {cr['cu_rich_fraction']:.2f}, "
          f"relief labels {cr['relief_labels']}", "", "| relief model | bal. acc | relief found @ flat kept |", "|---|---|---|"]
    for k, d in cr["relief"].items():
        if "balanced_accuracy" in d:
            L.append(f"| {k} | {rs(d)} |")
    L += ["", f"Predicted vs AFM relief fraction by phase: {cr['relief']['predicted relief fraction by phase (AFM)']}", "",
          "| phase from BSD | bal. acc |", "|---|---|"] + [f"| {k} | {v} |" for k, v in cr["phase"].items()]
    ph = res["4_brass_phase_masks"]
    L += ["", "## 4. Brass phase maps vs EDS", "", f"Evaluation pixels {ph['eval_pixels']} (near relief {ph['near']}, far {ph['far']}); "
          "thresholds fitted inside AFM ∩ EDS.", "", "| relief mask | masked | Otsu 2: all / near / far | GMM 3: all / near / far | auto: k, all / near / far |",
          "|---|---|---|---|---|"]

    def tri(d):
        return f"{d['all']:.3f} / {d['near relief']:.3f} / {d['far']:.3f}" if isinstance(d, dict) and "all" in d else str(d)
    for nm, r in ph["by_mask"].items():
        a = r["auto"]
        L.append(f"| {esc(nm)} | {100 * r['masked_fraction']:.1f} % | {tri(r['Otsu, 2 phases'])} | {tri(r['GMM, 3 phases'])} | "
                 f"{a['k']} (BIC {a['n_bic']}), {tri(a)} |")
    L += ["", "Smoothing (polymer-model mask, Otsu): " + "; ".join(f"{k} µm: {tri(v)}" for k, v in ph["smoothing_polymer_mask_otsu"].items()),
          "", "Sensitivity of the automatic phase count:", ""]
    for nm, r in ph["sensitivity"].items():
        L.append(f"* {esc(nm)}: " + "; ".join(f"{k} → {v}" for k, v in r.items()))
    L += ["", f"Inclusion: {ph['inclusion']}", "", "## 5. Polymer phase counts (k, BIC candidate)", "",
          "| field | mask | 0.2 µm | 0.4 µm | 0.6 µm |", "|---|---|---|---|---|"]
    for f, rows in res["5_polymer_phase_counts"].items():
        for nm, r in rows.items():
            L.append(f"| {f} | {nm} | " + " | ".join(f"{x['k']} ({x['n_bic']}); D {x['k2_D']}, dip {x['k2_dip']}" for x in r.values()) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if "--markdown-only" in sys.argv:            # rebuild studies.md from studies.json
        (OUT / "studies.md").write_text(to_markdown(json.loads((OUT / "studies.json").read_text())))
    else:
        main()
