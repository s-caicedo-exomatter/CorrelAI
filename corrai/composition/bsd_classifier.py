"""Learned classifier: BSD quadrants → surface relief (raised / pit / flat), trained on AFM.

Why a learned model: a fixed cut on the directional signal (``d_peak``) ignores shape, scale and
the coupling between brightness and shading. Here every pixel gets multi-scale features from the
four BSD quadrants only, and a gradient-boosted tree model learns the mapping to the relief that
AFM measures in the overlap. Applied to the full BSD field, a pixel with BSD contrast that the
model calls *flat* carries **compositional** contrast; one it calls *raised* or *pit* carries
**topographic** contrast (possibly on top of a compositional one, as for the bright pits on the
polymer).

Labels (from AFM, on the BSD grid): height high-passed against a local median (``highpass_um``),
classes by its robust noise σ_h: ``raised`` > ``k_relief``·σ_h, ``pit`` < −``k_relief``·σ_h,
``flat`` within ``k_flat``·σ_h; in between, and where trace and retrace disagree, pixels are
ignored. Features use physical scales (µm), so a model can be applied to a field with another
pixel size.

Evaluation is **spatial**: the AFM area is cut into blocks, folds are whole blocks, and training
pixels within ``buffer_um`` of a test block are dropped, so smoothing does not leak labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .bsd_contrast import BSDContrast

CLASSES = ("flat", "raised", "pit")

#: feature families by name prefix (before "@"): the sum image, the opposite-detector
#: differences, and the two that combine both (d projected on the brightness gradient).
FEATURE_GROUPS = {
    "sum": ("S", "S_dog", "|gradS|", "hess1", "hess2"),
    "differences": ("d1", "d2", "|d|", "max|d|"),
    "mixed": ("d_par", "d_perp"),
}


def select_features(names: list[str], groups=("sum", "differences", "mixed")) -> list[int]:
    """Indices of the features belonging to the given :data:`FEATURE_GROUPS`."""
    keep = {p for g in groups for p in FEATURE_GROUPS[g]}
    return [i for i, n in enumerate(names) if n.split("@")[0] in keep]


# ------------------------------------------------------------------ features

def bsd_features(bc: BSDContrast, pitch_um: float,
                 scales_um: tuple[float, ...] = (0.08, 0.16, 0.32, 0.64)) -> tuple[np.ndarray, list[str]]:
    """Per-pixel features from the quadrants only. Returns ``(F[H, W, K], names)``.

    Per scale σ: smoothed sum S (−1), local contrast S_σ − S_4σ, |∇S|, Hessian eigenvalues of S
    (blob vs ridge, sign = bright/dark), smoothed differences d₁, d₂, |d|, the maximum of |d| in a
    2σ neighbourhood, and d projected on / across the brightness-gradient direction (separates
    shading that follows the intensity edge from shading that does not).
    """
    S = bc.total.astype(np.float64)
    d1, d2 = bc.d_ne_sw.astype(np.float64), bc.d_nw_se.astype(np.float64)
    d1 = d1 - np.median(d1[bc.valid]); d2 = d2 - np.median(d2[bc.valid])
    feats, names = [], []

    def add(a, n):
        feats.append(a.astype(np.float32)); names.append(n)

    for s_um in scales_um:
        s = max(s_um / pitch_um, 0.5)
        Ss = ndi.gaussian_filter(S, s)
        add(Ss - 1, f"S@{s_um}")
        add(Ss - ndi.gaussian_filter(S, 4 * s), f"S_dog@{s_um}")
        gy, gx = np.gradient(Ss)
        gm = np.hypot(gx, gy)
        add(gm * s, f"|gradS|@{s_um}")                       # scale-normalised
        hyy = ndi.gaussian_filter(S, s, order=(2, 0)); hxx = ndi.gaussian_filter(S, s, order=(0, 2))
        hxy = ndi.gaussian_filter(S, s, order=(1, 1))
        tr, det = hxx + hyy, hxx * hyy - hxy ** 2
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        add((tr / 2 + disc) * s ** 2, f"hess1@{s_um}"); add((tr / 2 - disc) * s ** 2, f"hess2@{s_um}")
        a, b = ndi.gaussian_filter(d1, s), ndi.gaussian_filter(d2, s)
        add(a, f"d1@{s_um}"); add(b, f"d2@{s_um}")
        dm = np.hypot(a, b)
        add(dm, f"|d|@{s_um}")
        add(ndi.maximum_filter(dm, size=int(2 * 2 * s) | 1), f"max|d|@{s_um}")
        ux, uy = gx / (gm + 1e-12), gy / (gm + 1e-12)
        # d in detector-diagonal coordinates; use it as a 2-vector against the image gradient
        add(a * ux + b * uy, f"d_par@{s_um}"); add(-a * uy + b * ux, f"d_perp@{s_um}")
    F = np.stack(feats, -1)
    F[~bc.valid] = np.nan
    return F, names


# ------------------------------------------------------------------ labels

@dataclass
class ReliefLabels:
    labels: np.ndarray            # int8: −1 ignore, 0 flat, 1 raised, 2 pit
    relief_nm: np.ndarray         # high-passed AFM height on the BSD grid
    sigma_nm: float               # robust noise of relief_nm
    area: np.ndarray              # usable AFM area (bool)
    info: dict = field(default_factory=dict)


def afm_relief_labels(z_trace_nm: np.ndarray, z_retrace_nm: np.ndarray, area: np.ndarray, pitch_um: float,
                      highpass_um: float = 3.0, smooth_um: float = 0.08, k_relief: float = 4.0,
                      k_flat: float = 2.0, k_disagree: float = 3.0, erode_um: float = 0.4) -> ReliefLabels:
    """Pixel labels from trace/retrace AFM heights already warped onto the BSD grid (nm).

    ``area`` is where AFM data exist; it is eroded by ``erode_um`` to avoid edge effects.
    """
    s = max(smooth_um / pitch_um, 0.5)
    z = ndi.gaussian_filter(0.5 * (z_trace_nm + z_retrace_nm), s)
    hp = z - ndi.median_filter(z, size=int(highpass_um / pitch_um) | 1)
    area = ndi.binary_erosion(area, iterations=max(int(erode_um / pitch_um), 1))
    sig = float(1.4826 * np.median(np.abs(hp[area] - np.median(hp[area]))))
    dis = ndi.gaussian_filter(z_trace_nm - z_retrace_nm, s)
    sd = float(1.4826 * np.median(np.abs(dis[area] - np.median(dis[area]))))
    bad = np.abs(dis - np.median(dis[area])) > k_disagree * sd + k_relief * sig
    lab = np.full(hp.shape, -1, np.int8)
    lab[area & (np.abs(hp) < k_flat * sig)] = 0
    lab[area & (hp > k_relief * sig)] = 1
    lab[area & (hp < -k_relief * sig)] = 2
    lab[bad] = -1
    info = {"sigma_nm": sig, "trace_retrace_sigma_nm": sd, "ignored_disagree": int((bad & area).sum()),
            "counts": {c: int((lab == i).sum()) for i, c in enumerate(CLASSES)}}
    return ReliefLabels(lab, hp, sig, area, info)


def phase_labels(phase: np.ndarray, area: np.ndarray, pitch_um: float, boundary_um: float = 1.0) -> ReliefLabels:
    """Pixel labels from a phase map (integer 0…n−1, e.g. EDS phases warped onto the BSD grid).

    Pixels within ``boundary_um`` of a phase boundary are ignored: the EDS map is ~0.4 µm per pixel
    and blurred, so labels there are unreliable. Returned in the same container as relief labels
    (``relief_nm`` holds the phase map as float) so :func:`train` / :func:`spatial_cv` apply.
    """
    ph = np.where(area, phase, -1).astype(np.int8)
    edge = np.zeros(ph.shape, bool)
    for c in np.unique(ph[ph >= 0]):
        m = ph == c
        edge |= ndi.binary_dilation(m, iterations=max(int(boundary_um / pitch_um), 1)) & ~m & (ph >= 0)
    lab = np.where(edge, -1, ph).astype(np.int8)
    info = {"counts": {int(c): int((lab == c).sum()) for c in np.unique(lab[lab >= 0])},
            "ignored_boundary": int((edge & area).sum())}
    return ReliefLabels(lab, phase.astype(np.float32), float("nan"), area, info)


# ------------------------------------------------------------------ model

def make_model(seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced", random_state=seed)


def _n_classes(labels) -> int:
    labels = labels if isinstance(labels, (list, tuple)) else [labels]
    return max(int(np.max(l)) for l in labels) + 1


def _sample(mask: np.ndarray, labels: np.ndarray, n_max: int, rng, n_classes: int) -> np.ndarray:
    """Indices of up to n_max pixels from mask, at most n_max/n_classes per class."""
    idx = []
    for c in range(n_classes):
        cand = np.flatnonzero(mask.ravel() & (labels.ravel() == c))
        if cand.size:
            idx.append(rng.choice(cand, min(cand.size, n_max // n_classes), replace=False))
    return np.concatenate(idx) if idx else np.array([], int)


def _training_set(F, rl, mask, n_max, rng, n_classes):
    m = (rl.labels >= 0) & np.isfinite(F).all(-1)
    if mask is not None:
        m &= mask
    idx = _sample(m, rl.labels, n_max, rng, n_classes)
    return F.reshape(-1, F.shape[-1])[idx], rl.labels.ravel()[idx]


def train(F, rl, mask: np.ndarray | None = None, n_max: int = 60000, seed: int = 0):
    """Fit the model on labelled pixels (optionally restricted to ``mask``).

    ``F``/``rl`` may also be lists (one entry per field, same feature names) to train on several
    fields at once; ``mask`` is then a list too (or None). Each field contributes up to ``n_max``
    pixels, balanced over the classes. Any integer labels 0…n−1 work (relief or phase labels).
    """
    rng = np.random.default_rng(seed)
    if isinstance(F, (list, tuple)):
        nc = _n_classes([r.labels for r in rl])
        masks = mask if mask is not None else [None] * len(F)
        parts = [_training_set(f, r, m, n_max, rng, nc) for f, r, m in zip(F, rl, masks)]
        X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    else:
        X, y = _training_set(F, rl, mask, n_max, rng, _n_classes(rl.labels))
    model = make_model(seed).fit(X, y)
    model.n_label_classes_ = _n_classes([y])
    return model


def predict_proba_map(model, F: np.ndarray) -> np.ndarray:
    """Class probabilities per pixel ``[H, W, n_classes]`` (NaN where features are invalid)."""
    H, W, K = F.shape
    nc = getattr(model, "n_label_classes_", int(np.max(model.classes_)) + 1)
    X = F.reshape(-1, K)
    ok = np.isfinite(X).all(1)
    P = np.full((H * W, nc), np.nan, np.float32)
    if ok.any():
        proba = model.predict_proba(X[ok])
        P[np.flatnonzero(ok)[:, None], model.classes_[None, :]] = proba
    return P.reshape(H, W, nc)


@dataclass
class CVResult:
    oof_proba: np.ndarray                   # out-of-fold probabilities on the AFM area [H, W, 3]
    fold_map: np.ndarray                    # block/fold id per pixel (−1 outside)
    confusion: np.ndarray                   # rows true, cols predicted (pixels, labelled only)
    recall: dict
    precision: dict
    balanced_accuracy: float
    n_folds: int


def spatial_cv(F: np.ndarray, rl: ReliefLabels, n_blocks: int = 4, buffer_um: float = 1.0,
               pitch_um: float = 0.04, n_max: int = 60000, seed: int = 0,
               class_names: tuple[str, ...] | None = None) -> CVResult:
    """Block cross-validation over ``rl.area`` (n_blocks × n_blocks blocks, Latin-square folds so
    each fold is spread over the area). Training pixels within ``buffer_um`` of the test blocks are
    removed. Works for any integer labels (``class_names`` defaults to the relief classes)."""
    nc = _n_classes(rl.labels)
    class_names = class_names or (CLASSES if nc == 3 else tuple(str(i) for i in range(nc)))
    rr, cc = np.nonzero(rl.area)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    br = np.clip(((np.arange(F.shape[0]) - r0) * n_blocks) // max(r1 - r0, 1), 0, n_blocks - 1)
    bcl = np.clip(((np.arange(F.shape[1]) - c0) * n_blocks) // max(c1 - c0, 1), 0, n_blocks - 1)
    block = br[:, None] * n_blocks + bcl[None, :]
    # fold = (row + col) mod n_blocks → a Latin-square pattern: every fold spans all rows and columns
    fold = (br[:, None] + bcl[None, :]) % n_blocks
    fold_map = np.where(rl.area, fold, -1)
    oof = np.full(F.shape[:2] + (nc,), np.nan, np.float32)
    buf = max(int(buffer_um / pitch_um), 1)
    for k in range(n_blocks):
        test = fold_map == k
        train_mask = rl.area & ~ndi.binary_dilation(test, iterations=buf)
        model = train(F, rl, train_mask, n_max=n_max, seed=seed + k)
        P = predict_proba_map(model, np.where(test[..., None], F, np.nan))
        oof[test] = P[test][:, :nc] if P.shape[-1] >= nc else np.pad(P[test], ((0, 0), (0, nc - P.shape[-1])))
    y = rl.labels
    lab = (y >= 0) & np.isfinite(oof).all(-1)
    pred = np.argmax(np.nan_to_num(oof, nan=-1), -1)
    C = np.zeros((nc, nc), int)
    for t in range(nc):
        for p in range(nc):
            C[t, p] = int(((y == t) & (pred == p) & lab).sum())
    rec = {class_names[i]: C[i, i] / max(C[i].sum(), 1) for i in range(nc)}
    prec = {class_names[i]: C[i, i] / max(C[:, i].sum(), 1) for i in range(nc)}
    return CVResult(oof, fold_map, C, rec, prec, float(np.mean(list(rec.values()))), n_blocks)


def relief_scores(P: np.ndarray, rl: ReliefLabels) -> dict:
    """Scores of a probability map against relief labels: balanced accuracy and recall per class
    (argmax), plus relief vs flat with P(raised) + P(pit) > 0.5 (``relief_found``, ``flat_kept``)."""
    lab = rl.labels >= 0
    y = rl.labels[lab]
    pred = np.argmax(np.nan_to_num(P, nan=-1), -1)[lab]
    rec = [float(np.mean(pred[y == c] == c)) if (y == c).any() else float("nan") for c in range(len(CLASSES))]
    yt = y > 0
    yp = (np.nan_to_num(P[..., 1] + P[..., 2]) > 0.5)[lab]
    return {"balanced_accuracy": float(np.nanmean(rec)), **{f"recall_{c}": r for c, r in zip(CLASSES, rec)},
            "relief_found": float(np.mean(yp[yt])), "flat_kept": float(np.mean(~yp[~yt]))}


# ------------------------------------------------------------------ contrast map

def contrast_map(bc: BSDContrast, proba: np.ndarray, s_thresh: float = 4.0, d_thresh: float = 5.0,
                 p_relief: float = 0.5) -> np.ndarray:
    """Per-pixel contrast type: 0 none, 1 compositional, 2 topographic raised, 3 topographic pit.

    'Contrast' = |S − median| > s_thresh σ_S or |d| > d_thresh σ_d (smoothed, as in
    :func:`classify_objects`); its type comes from the model: relief if P(raised)+P(pit) ≥ p_relief.
    """
    v = bc.valid
    S = bc.smoothed(bc.total)
    sS = 1.4826 * np.median(np.abs(S[v] - np.median(S[v])))
    d1 = bc.d1 - np.median(bc.d1[v]); d2 = bc.d2 - np.median(bc.d2[v])
    sd = 1.4826 * np.median(np.abs(np.hypot(d1, d2)[v] - np.median(np.hypot(d1, d2)[v])))
    contrast = v & ((np.abs(S - np.median(S[v])) > s_thresh * sS) | (np.hypot(d1, d2) > d_thresh * sd * 2))
    contrast = ndi.binary_closing(contrast, iterations=2) & v
    P = np.nan_to_num(proba)
    relief = (P[..., 1] + P[..., 2]) >= p_relief
    out = np.zeros(S.shape, np.uint8)
    out[contrast & ~relief] = 1
    out[contrast & relief & (P[..., 1] >= P[..., 2])] = 2
    out[contrast & relief & (P[..., 2] > P[..., 1])] = 3
    return out
