"""Composition features as :class:`corrai.features.schema.Feature` records.

**Detection and recommendations use the electron images only.** The features (their position,
size, kind, score, confidence) and every recommendation come from the BSD quadrants (sum =
composition contrast, opposite-detector differences = relief shading) and from the relief
classifier's *prediction*, which also uses only the BSD images. AFM and EDS, where they exist,
are attached as **evidence** only (``afm``, ``eds_*``): they never change a recommendation. So
the same code gives the same plan on a new field with only SE/BSD. :func:`validate_features`
summarises how the BSD-only features compare with AFM and EDS.

Feature kinds:

* **compositional objects** (BSD objects of class "compositional", :func:`classify_objects`):
  kind ``compositional_bright`` / ``compositional_dark``;
* **phase regions** (connected regions of the automatic BSD phase map, only when ≥ 2 phases are
  found): kind ``phase``.

Topographic BSD objects are not converted: the relief detector already reports relief.

Scores follow the topography convention (signal × √area × confidence), with the signal in noise
units: |S contrast| (σ) for objects, Ashman's D between the phases for phase regions.

**Recommendations** (same format as :func:`corrai.features.recommend.recommend`, so
:func:`~corrai.features.recommend.measurement_plan` merges them). ``eds_resolution_um`` is the
EDS spatial resolution, an instrument setting, not EDS data.

* Objects are grouped when they lie within ``cluster_um`` (5 µm) of each other. A group larger
  than ``max_map_um`` (20 µm) is split greedily into sub-groups that fit in such a box. A
  (sub-)group gets **one EDS map** over all its members (on its strongest member) when it has
  ≥ ``cluster_min`` objects or contains an object at least ``eds_resolution_um`` across;
  otherwise each member (smaller than the EDS resolution) gets an **EDS point spectrum**.
* Phases: **one EDS map across a phase boundary** for each pair of touching phases, placed where
  a ``map_box_um`` box holds the most of both phases (each ≥ ``min_share``), and **one EDS point
  spectrum per phase**, at the point deepest inside its largest region.

Objects the relief classifier calls relief (P(relief) > 0.7) keep their feature, lose 30 % of
the confidence and get a flag: their BSD contrast may be partly shading.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from ..features.schema import Feature, Grid
from ..features.topography import contrast_zscore, level_percentile, level_zscore


def grid_of(ch, status: str = "registered", name: str = "") -> Grid:
    """Grid of a channel (same convention as ``scripts/run_features.py``)."""
    M = ch.pixel_to_world_matrix()
    return Grid(tuple(ch.shape), tuple(abs(v) for v in ch.pixel_size_um), (float(M[0, 2]), float(M[1, 2])), name, status)


def _box_um(bbox_px, centroid_um, grid: Grid, margin: float = 0.5, min_um: float = 3.0) -> list[float]:
    r0, c0, r1, c1 = bbox_px
    dy, dx = (abs(v) for v in grid.pitch_um)
    side = max((c1 - c0) * dx * (1 + 2 * margin), (r1 - r0) * dy * (1 + 2 * margin), min_um)
    x, y = centroid_um
    return [x - side / 2, y - side / 2, side, side]


def _map_evidence(emap: np.ndarray, region: np.ndarray, hi: str, lo: str) -> dict[str, Any]:
    zc = contrast_zscore(emap, region)
    pl = level_percentile(emap, region)
    return {"zscore_vs_ring": zc, "level_zscore_in_field": level_zscore(emap, region), "level_percentile_in_field": pl,
            "mean": float(np.nanmean(emap[region])),
            "verdict": (hi if zc > 2 else lo if zc < -2 else "no local contrast")
            + (f", sits above {pl:.0%} of the field" if pl >= 0.6 else f", sits below {1 - pl:.0%} of the field" if pl <= 0.4 else "")}


def _bbox(region: np.ndarray) -> tuple[int, int, int, int]:
    rr, cc = np.nonzero(region)
    return int(rr.min()), int(cc.min()), int(rr.max()) + 1, int(cc.max()) + 1


def object_features(ob, grid: Grid, *, prefix: str, p_relief: np.ndarray | None = None,
                    eds_resolution_um: float = 0.9, cluster_um: float = 5.0, cluster_min: int = 3,
                    max_map_um: float = 20.0, s_thresh: float = 4.0, afm_area: np.ndarray | None = None, afm_rows: list[dict] | None = None,
                    eds_maps: dict[str, np.ndarray] | None = None) -> list[Feature]:
    """Compositional BSD objects → features (see the module docstring).

    ``p_relief``: [H, W, 3] P(flat, raised, pit) predicted by the relief classifier from BSD.
    Evidence only (never used for the recommendations): ``afm_area`` / ``afm_rows`` (AFM coverage
    and :func:`object_heights` rows), ``eds_maps`` (composition maps on the same grid, e.g.
    ``{"eds_Cu_fraction_net": …}``, only where the EDS registration is reliable).
    """
    by_label = {r["label"]: r for r in (afm_rows or [])}
    dy, dx = (abs(v) for v in grid.pitch_um)
    px_area = dx * dy
    feats, regions = [], []
    for t in ob.table:
        if t["class"] != "compositional":
            continue
        region = ob.labels == t["label"]
        rr, cc = np.nonzero(region)
        cr, cc_ = float(rr.mean()), float(cc.mean())
        area = float(region.sum() * px_area)
        eq_d = float(np.sqrt(4 * area / np.pi))
        bright = t["S_rel"] > 0
        props = {"S_rel": float(t["S_rel"]), "S_contrast_sigma": float(t["S_contrast"]), "d_peak_sigma": float(t["d_peak"]),
                 "dipole_z": float(t["dipole"]), "eq_diameter_um": eq_d, "width_um": eq_d, "bsd_class": t["class"],
                 "bsd_object_label": int(t["label"])}
        ev: dict[str, dict[str, Any]] = {
            "bsd_composition": {"zscore_vs_ring": float(t["S_contrast"]), "S_rel": float(t["S_rel"]),
                                "verdict": "brighter (higher mean Z or density)" if bright else "darker (lower mean Z or density)"},
            "bsd_shading": {"d_peak_sigma": float(t["d_peak"]),
                            "verdict": "relief dipole detected" if t["relief_detected"] else "no relief dipole"}}
        flags = []
        conf = min(1.0, abs(float(t["S_contrast"])) / (2 * s_thresh))
        if p_relief is not None:
            near = ndi.binary_dilation(region, iterations=2)
            P = np.nanmean(p_relief[near], 0)
            if np.all(np.isfinite(P)):
                p_rel = float(P[1] + P[2])
                props["p_relief"] = p_rel
                ev["relief_classifier"] = {"p_flat": float(P[0]), "p_raised": float(P[1]), "p_pit": float(P[2]),
                                           "verdict": "flat (contrast is compositional)" if p_rel < 0.3 else
                                           ("raised" if P[1] >= P[2] else "pit") + (" (contrast may be partly shading)" if p_rel > 0.7 else "?")}
                if p_rel > 0.7:
                    conf *= 0.7
                    flags.append("relief classifier sees relief here: BSD contrast may be partly topographic")
        # reference evidence (AFM, EDS): reported, not used for the recommendations
        if afm_area is not None:
            cov = float(afm_area[region].mean())
            a = by_label.get(t["label"])
            if a is not None and cov >= 0.8:
                sig = abs(a["h_mean"]) > 3 * a["h_sigma"]
                ev["afm"] = {"coverage": cov, "h_mean_nm": float(a["h_mean"]), "h_extreme_nm": float(a["h_extreme"]),
                             "h_sigma_nm": float(a["h_sigma"]),
                             "verdict": ("raised" if a["h_mean"] > 0 else "pit") if sig else "flat within noise"}
            else:
                ev["afm"] = {"coverage": cov, "verdict": f"not covered ({cov:.0%} of the object)"}
        for name, emap in (eds_maps or {}).items():
            if np.isfinite(emap[region]).any():
                ev[name] = _map_evidence(emap, region, "locally enriched", "locally depleted")
        f = Feature(id=f"{prefix}-C{len(feats) + 1:03d}", kind="compositional_bright" if bright else "compositional_dark",
                    source="composition", centroid_px=(cr, cc_), centroid_um=grid.to_world(cr, cc_), bbox_px=_bbox(region),
                    area_um2=area, properties=props, evidence=ev, confidence=float(np.clip(conf, 0, 1)), flags=flags)
        f.score = abs(float(t["S_contrast"])) * np.sqrt(area) * f.confidence
        feats.append(f)
        regions.append(region)

    # clusters of objects: dilate each object by cluster_um / 2, connected unions = clusters
    cluster_of = np.full(len(feats), -1)
    if feats:
        r_px = max(1, int(round(cluster_um / 2 / min(dx, dy))))   # edges closer than cluster_um touch
        union = np.zeros(ob.labels.shape, bool)
        for reg in regions:
            union |= reg
        lab, _ = ndi.label(ndi.binary_dilation(union, ndi.generate_binary_structure(2, 1), iterations=r_px))
        cluster_of = np.array([int(lab[int(round(f.centroid_px[0])), int(round(f.centroid_px[1]))]) for f in feats])
    max_px = max_map_um / min(dx, dy)

    def split(members: list[int]) -> list[list[int]]:
        """Greedy split of a group into sub-groups that each fit in a max_map_um box: place the box
        (centred on a member) that covers the highest total score of objects, take them, repeat."""
        left = list(members)
        out = []
        while left:
            best, best_val = None, -1.0
            for i in left:
                r, c = feats[i].centroid_px
                cov = [j for j in left if feats[j].bbox_px[0] >= r - max_px / 2 and feats[j].bbox_px[2] <= r + max_px / 2
                       and feats[j].bbox_px[1] >= c - max_px / 2 and feats[j].bbox_px[3] <= c + max_px / 2]
                val = sum(feats[j].score for j in cov)
                if val > best_val:
                    best, best_val = cov, val
            best = best or [left[0]]
            out.append(best)
            left = [j for j in left if j not in best]
        return out

    for cid in np.unique(cluster_of):
        group = [int(i) for i in np.flatnonzero(cluster_of == cid)]
        if cid <= 0:
            subgroups = [[i] for i in group]
        else:
            r0 = min(feats[i].bbox_px[0] for i in group); r1 = max(feats[i].bbox_px[2] for i in group)
            c0 = min(feats[i].bbox_px[1] for i in group); c1 = max(feats[i].bbox_px[3] for i in group)
            subgroups = [group] if max(r1 - r0, c1 - c0) <= max_px else split(group)
        for members in subgroups:
            large = [i for i in members if feats[i].properties["eq_diameter_um"] >= eds_resolution_um]
            if len(members) >= cluster_min or large:
                members.sort(key=lambda i: -feats[i].score)
                lead = feats[members[0]]
                bbox = (min(feats[i].bbox_px[0] for i in members), min(feats[i].bbox_px[1] for i in members),
                        max(feats[i].bbox_px[2] for i in members), max(feats[i].bbox_px[3] for i in members))
                cy, cx = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                x, y = grid.to_world(cy, cx)
                extent = max((bbox[2] - bbox[0]) * dy, (bbox[3] - bbox[1]) * dx)
                side = max(extent, min(_box_um(bbox, (x, y), grid, margin=0.1)[2], max_map_um))
                n = len(members)
                why = (f"{n} compositional objects within {cluster_um:g} µm of each other: one map instead of {n} measurements"
                       if n > 1 else f"object {lead.properties['eq_diameter_um']:.2f} µm ≥ EDS resolution {eds_resolution_um:g} µm: "
                       "a map resolves it and its surroundings")
                if len(members) < len(group):
                    why += f" (part of a group of {len(group)}, split to keep maps ≤ {max_map_um:g} µm)"
                lead.recommendations.append({
                    "action": "EDS map", "priority": float(sum(feats[i].score for i in members)),
                    "position_um": [x, y], "scan_box_um": [x - side / 2, y - side / 2, side, side],
                    "suggested_pixel_um": eds_resolution_um / 2, "why": why})
                for i in members:
                    feats[i].properties["eds_group"] = lead.id
                    feats[i].properties["eds_group_size"] = n
                continue
            for i in members:
                f = feats[i]
                alone = len(group) == 1 or cid <= 0
                f.recommendations.append({
                    "action": "EDS point spectrum", "priority": f.score, "position_um": list(f.centroid_um), "scan_box_um": None,
                    "why": f"object {f.properties['eq_diameter_um']:.2f} µm < EDS resolution {eds_resolution_um:g} µm, "
                           + (f"no other object within {cluster_um:g} µm" if alone else
                              f"too few neighbours left after splitting its group to ≤ {max_map_um:g} µm maps")
                           + f"; BSD contrast {100 * f.properties['S_rel']:+.1f} %"})
    feats.sort(key=lambda f: -f.score)
    return feats


def _boundary_box(labels: np.ndarray, pa: int, pb: int, side_px: int, min_share: float):
    """Box (side ``side_px``) centred where both phases fill the most of it; None if never ≥ min_share each."""
    H, W = labels.shape
    side_px = int(min(side_px, H, W))
    fa = ndi.uniform_filter((labels == pa).astype(np.float32), side_px, mode="constant")
    fb = ndi.uniform_filter((labels == pb).astype(np.float32), side_px, mode="constant")
    score = np.minimum(fa, fb) * (fa + fb)
    h = side_px // 2
    inner = np.zeros_like(score, bool)
    inner[h:H - (side_px - h) + 1, h:W - (side_px - h) + 1] = True        # box fully inside the image
    score = np.where(inner, score, -1)
    r, c = np.unravel_index(int(np.argmax(score)), score.shape)
    if min(fa[r, c], fb[r, c]) < min_share:
        return None
    return (r - h, c - h, r - h + side_px, c - h + side_px), float(fa[r, c]), float(fb[r, c])


def phase_features(labels: np.ndarray, S_smoothed: np.ndarray, grid: Grid, *, prefix: str, n_phases: int,
                   separation_D: float, min_area_um2: float = 2.0, map_box_um: float = 10.0, min_share: float = 0.3,
                   eds_maps: dict[str, np.ndarray] | None = None, eds_area: np.ndarray | None = None) -> list[Feature]:
    """Connected regions of a BSD phase map (0 = darkest … n−1 brightest, −1 unassigned) → features.

    Confidence 1 − exp(−D/2) from the separation of the phases (0.85 for D = 3.8, as on brass).
    Recommendations (BSD only): one EDS map across the boundary of each pair of touching phases
    (box ``map_box_um``, each phase ≥ ``min_share`` of it) and one point spectrum per phase, at the
    deepest interior point of its largest region. ``eds_maps`` / ``eds_area``: evidence only.
    """
    if n_phases < 2:
        return []
    dy, dx = (abs(v) for v in grid.pitch_um)
    px_area = dx * dy
    conf = float(1 - np.exp(-separation_D / 2))
    med = float(np.nanmedian(S_smoothed[labels >= 0]))
    feats, masks, largest = [], [], {}
    for ph in range(n_phases):
        lab, n = ndi.label(labels == ph)
        if n == 0:
            continue
        sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
        keep = sorted(np.flatnonzero(sizes * px_area >= min_area_um2) + 1, key=lambda i: -sizes[i - 1])
        for rank, i in enumerate(keep):
            region = lab == i
            rr, cc = np.nonzero(region)
            cr, cc_ = float(rr.mean()), float(cc.mean())
            area = float(region.sum() * px_area)
            s_mean = float(np.nanmean(S_smoothed[region]))
            dist = ndi.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
            ir, ic = np.unravel_index(int(np.argmax(dist)), dist.shape)
            props = {"phase_index": ph, "n_phases": n_phases, "brightness_rank": f"{ph + 1} of {n_phases} (1 = darkest)",
                     "mean_bsd": s_mean, "bsd_rel_to_field": s_mean / med - 1, "separation_D": separation_D,
                     "eq_diameter_um": float(np.sqrt(4 * area / np.pi)),
                     "interior_depth_um": float(dist[ir, ic] * min(dx, dy)), "largest_region_of_phase": rank == 0}
            ev: dict[str, dict[str, Any]] = {"bsd_phase": {"phase_index": ph, "mean_bsd": s_mean,
                                                           "verdict": "brightest phase" if ph == n_phases - 1 else
                                                           "darkest phase" if ph == 0 else "intermediate phase"}}
            # reference evidence (EDS): reported, not used for the recommendations
            for name, emap in (eds_maps or {}).items():
                vals = emap[region & np.isfinite(emap)]
                if vals.size:
                    ev[name] = {"mean": float(vals.mean()), "std": float(vals.std()),
                                "coverage": float(vals.size / region.sum()),
                                "level_percentile_in_field": level_percentile(emap, region),
                                "verdict": f"mean {float(vals.mean()):.3f}"}
            if eds_area is not None:
                ev.setdefault("eds_coverage", {"fraction": float(eds_area[region].mean()),
                                               "verdict": f"{float(eds_area[region].mean()):.0%} inside the EDS map"})
            f = Feature(id="", kind="phase", source="composition", centroid_px=(cr, cc_), centroid_um=grid.to_world(cr, cc_),
                        bbox_px=_bbox(region), area_um2=area, properties=props, evidence=ev, confidence=conf)
            f.score = separation_D * np.sqrt(area) * conf
            if rank == 0:
                largest[ph] = len(feats)
                p_um = list(grid.to_world(float(ir), float(ic)))
                f.recommendations.append({
                    "action": "EDS point spectrum", "priority": f.score, "position_um": p_um, "scan_box_um": None,
                    "why": f"composition of BSD phase {ph + 1} of {n_phases}: deepest point of its largest region "
                           f"({props['interior_depth_um']:.1f} µm from the edge)"})
            feats.append(f)
            masks.append(region)
    # one EDS map across each boundary between touching phases
    side_px = max(1, int(round(map_box_um / min(dx, dy))))
    touch = ndi.binary_dilation
    for pa in range(n_phases):
        for pb in range(pa + 1, n_phases):
            if pa not in largest or pb not in largest:
                continue
            if not (touch(labels == pa, iterations=2) & (labels == pb)).any():
                continue
            hit = _boundary_box(labels, pa, pb, side_px, min_share)
            if hit is None:
                continue
            (r0, c0, r1, c1), fa, fb = hit
            box = np.zeros(labels.shape, bool)
            box[r0:r1, c0:c1] = True
            host = max(range(len(feats)), key=lambda i: (feats[i].properties["phase_index"] in (pa, pb)) * (masks[i] & box).sum())
            cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
            x, y = grid.to_world(cy, cx)
            side = (c1 - c0) * dx
            feats[host].recommendations.append({
                "action": "EDS map", "priority": float(feats[largest[pa]].score + feats[largest[pb]].score) / 2,
                "position_um": [x, y], "scan_box_um": [x - side / 2, y - side / 2, side, side],
                "why": f"boundary between BSD phases {pa + 1} and {pb + 1} of {n_phases}: the box holds {fa:.0%} / {fb:.0%} of them"})
    feats.sort(key=lambda f: -f.score)
    for i, f in enumerate(feats, 1):
        f.id = f"{prefix}-P{i:02d}"
    return feats


def validate_features(feats: list[Feature], *, afm_rows: list[dict] | None = None, afm_area: np.ndarray | None = None,
                      object_labels: np.ndarray | None = None, eds_maps: dict[str, np.ndarray] | None = None,
                      phase_labels: np.ndarray | None = None) -> dict[str, Any]:
    """Check BSD-only features against the references (AFM, EDS). Not used by the features themselves.

    * compositional objects under the AFM: share that AFM sees as flat (|h| ≤ 3σ), overall and
      for the objects the classifier flagged as relief;
    * compositional objects with a registered EDS map: share with local EDS contrast (|z| > 2), split
      by recommendation (point spectrum vs map), which tests the resolution rule;
    * phase regions: mean EDS value per BSD phase (what an EDS map of each phase would return).
    """
    out: dict[str, Any] = {}
    objs = [f for f in feats if f.kind.startswith("compositional")]
    if afm_rows and objs:
        by = {r["label"]: r for r in afm_rows}
        rows = []
        for f in objs:
            a = by.get(f.properties.get("bsd_object_label"))
            if a is None:
                continue
            if afm_area is not None and object_labels is not None:
                if afm_area[object_labels == a["label"]].mean() < 0.8:
                    continue
            rows.append((abs(a["h_mean"]) <= 3 * a["h_sigma"], f.properties.get("p_relief", np.nan) > 0.7))
        if rows:
            flat = np.array([r[0] for r in rows])
            flagged = np.array([r[1] for r in rows])
            out["afm"] = {"n_objects_covered": len(rows), "afm_flat_fraction": float(flat.mean()),
                          "n_flagged_relief": int(flagged.sum()),
                          "flagged_relief_afm_not_flat": float((~flat[flagged]).mean()) if flagged.any() else None}
    if eds_maps and objs and object_labels is not None:
        for name, emap in eds_maps.items():
            res = {}
            for action in ("EDS point spectrum", "in EDS map group"):
                sel = [f for f in objs if ("eds_group" in f.properties) == (action == "in EDS map group")]
                z = [contrast_zscore(emap, object_labels == f.properties["bsd_object_label"]) for f in sel]
                z = np.array([v for v in z if np.isfinite(v)])
                if z.size:
                    res[action] = {"n": int(z.size), "eds_local_contrast_fraction": float((np.abs(z) > 2).mean())}
            out[name] = {"objects_by_recommendation": res}
            if phase_labels is not None:
                k = int(phase_labels.max()) + 1
                out[name]["mean_per_bsd_phase"] = [float(np.nanmean(np.where(phase_labels == p, emap, np.nan)))
                                                   if np.isfinite(emap[phase_labels == p]).any() else None for p in range(k)]
    return out


def feature_from_dict(d: dict) -> Feature:
    """Inverse of :meth:`Feature.to_dict` (lists back to tuples where the schema uses tuples)."""
    d = dict(d)
    for k in ("centroid_px", "centroid_um", "bbox_px"):
        d[k] = tuple(d[k])
    return Feature(**d)


# ------------------------------------------------------------------ building the features of a field

@dataclass
class CompositionFeatures:
    """Composition features of one field and the maps they were built from.

    BSD fields: ``S``/``valid`` (BSD sum on the BSD grid), ``phase_labels`` ("no mask" phase map),
    ``objects`` (BSD objects), ``afm_rows`` / ``afm_area`` (only when AFM was passed, for
    :func:`validate_features`). SE-only fields: ``image`` (SE on the working grid), ``phases``
    (:class:`~corrai.composition.se_only.SEPhases`), ``phase_labels`` and ``grid`` on that grid.
    ``params``: the settings used, for records.
    """
    feats: list[Feature]
    source: str                                   # "bsd" or "se"
    grid: Grid
    params: dict[str, Any]
    phase_labels: np.ndarray | None = None
    S: np.ndarray | None = None
    valid: np.ndarray | None = None
    objects: Any = None
    afm_rows: list[dict] | None = None
    afm_area: np.ndarray | None = None
    image: np.ndarray | None = None
    phases: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)


def build_composition_features(fld, sample: str, fname: str, cfg=None, *, p_relief: np.ndarray | None = None,
                               afm=None, eds_maps: dict[str, np.ndarray] | None = None,
                               eds_area: np.ndarray | None = None) -> CompositionFeatures | None:
    """Compositional objects and phase regions of a field, with their EDS recommendations.

    Fields with 4 BSD quadrants: BSD objects (:func:`~corrai.composition.pipeline.contrast_stage`)
    and the automatic BSD phase map without relief mask, turned into features by
    :func:`object_features` and :func:`phase_features`. Fields without BSD: SE-only phases
    (:func:`~corrai.composition.pipeline.se_only_stage`) and :func:`~corrai.composition.se_only.se_eds_plan`.

    With the defaults only the SE/BSD channels are used: this is the planning version. The keyword
    arguments are optional extras: ``p_relief`` ([H, W, 3] relief classifier prediction: confidence
    × 0.7 and a flag where P(relief) > 0.7), ``afm`` (:class:`~corrai.composition.pipeline.AFMOnGrid`,
    evidence only) and ``eds_maps`` / ``eds_area`` (EDS on the BSD grid, evidence only).
    Returns None for a field with neither 4 BSD quadrants nor an SE reference image.
    """
    from .phases import phase_map_by_contrast
    from .pipeline import CompositionConfig, bsd_pitch, contrast_stage, se_only_stage
    cfg = cfg or CompositionConfig()
    prefix = f"{sample}-{fname}"
    eds_params = {"eds_resolution_um": cfg.eds_resolution_um, "cluster_um": cfg.eds_cluster_um,
                  "cluster_min": cfg.eds_cluster_min, "max_map_um": cfg.eds_max_map_um,
                  "boundary_box_um": cfg.eds_boundary_box_um}
    if len(fld.by_modality("BSD_Q")) >= 4:
        _, c = contrast_stage(fld, afm, cfg)
        bc = c["bc_raw"]
        pitch = bsd_pitch(fld)
        pm = phase_map_by_contrast(bc.total, bc.valid, pitch, relief=None, smooth_um=cfg.phase_smooth_um,
                                   n_phases="auto", k_max=cfg.k_max, seed=cfg.seed)
        ch = pm.info["n_phases_choice"]
        k = ch.n_phases
        grid = grid_of(fld[fld.reference], name=prefix)
        afm_area = None
        if afm is not None:
            from .bsd_classifier import afm_relief_labels
            afm_area = afm_relief_labels(afm.trace_nm, afm.retrace_nm, afm.area & bc.valid, pitch).area
        feats = object_features(c["objects"], grid, prefix=prefix, p_relief=p_relief,
                                eds_resolution_um=cfg.eds_resolution_um, cluster_um=cfg.eds_cluster_um,
                                cluster_min=cfg.eds_cluster_min, max_map_um=cfg.eds_max_map_um,
                                afm_area=afm_area, afm_rows=c["afm_rows"], eds_maps=eds_maps)
        sep = float(ch.table[k - 1]["min_D"]) if k >= 2 else 0.0
        feats += phase_features(pm.labels, pm.smoothed, grid, prefix=prefix, n_phases=k, separation_D=sep,
                                map_box_um=cfg.eds_boundary_box_um, eds_maps=eds_maps, eds_area=eds_area)
        params = {"objects": "BSD sum |dS| > 4 sigma, d_peak rule (classify_objects)",
                  "phases": {"relief_mask": None, "phase_smooth_um": cfg.phase_smooth_um, "k_max": cfg.k_max,
                             "n_phases": k, "separation_D": round(sep, 2)},
                  "relief_classifier": p_relief is not None, **eds_params}
        return CompositionFeatures(feats, "bsd", grid, params, phase_labels=pm.labels, S=bc.total, valid=bc.valid,
                                   objects=c["objects"], afm_rows=c["afm_rows"], afm_area=afm_area)
    if fld.reference in fld.channels and fld[fld.reference].modality == "SE":
        from .se_only import se_eds_plan
        m, a = se_only_stage(sample, fname, fld, cfg)
        ph, grid = a["phases"], a["grid"]
        plan = se_eds_plan(ph, grid, prefix=prefix, eds_resolution_um=cfg.eds_resolution_um,
                           cluster_um=cfg.eds_cluster_um, cluster_min=cfg.eds_cluster_min,
                           max_map_um=cfg.eds_max_map_um, map_box_um=cfg.eds_boundary_box_um)
        feats = sorted(plan["phases"] + plan["objects"], key=lambda f: -f.score)
        params = {"phases": {"method": m["method"], "channel": m["se_channel"], "pitch_um": m["working_pitch_um"],
                             "n_phases": m["n_phases"], "separation_D": round(m["separation_D"], 2)}, **eds_params}
        return CompositionFeatures(feats, "se", grid, params, phase_labels=ph.labels, image=a["image"], phases=ph,
                                   metrics=m)
    return None


def feature_counts(feats: list[Feature]) -> dict[str, Any]:
    """Number of features by kind and of EDS recommendations by action."""
    return {"n": len(feats), "by_kind": {k: sum(f.kind == k for f in feats) for k in sorted({f.kind for f in feats})},
            "recommendations": {a: sum(x["action"] == a for f in feats for x in f.recommendations)
                                for a in ("EDS map", "EDS point spectrum")}}
