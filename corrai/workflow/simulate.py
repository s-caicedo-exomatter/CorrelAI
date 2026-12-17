"""Simulate the measurements of a plan with the data that already exists.

The instrument would place each recommended scan where the **stage** thinks the
box is. We reproduce that by cutting the box out of the existing AFM / FIRE /
EDS map using that map's own stored stage coordinates (so its real stage
offset is inside the crop), then registering the crop to the survey frame like
a new measurement. The full-map registration gives the ground truth position.

Maps stored in the survey's own frame (e.g. the wire 700 µm overview, whose EDS maps share the SE
frame) were recorded with the survey: there is no stage offset to recover. Their steps are cut out
at the planned box and not registered (``shared_frame``); they have no registration or aim error.

Only steps the existing data covers can be simulated (a box at least half
inside the existing scan is simulated on that part, and the fraction is
reported); everything else is
reported as not simulable, with the reason (outside the existing scan, finer
pixels than available, too few pixels to register, point spectra).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..loaders.channel import Channel, Field
from ..registration.pipeline import RegConfig, register_group
from ..registration.transforms import PairResult, frame_groups, metadata_transform
from .instrument import (MIN_CROP_PX, MIN_FINITE, MIN_INSIDE, Instrument, NotAvailable,
                         ReplayInstrument, crop_channel, crop_window)

# re-exported for older imports (``from corrai.workflow.simulate import crop_window``)
__reexported__ = (MIN_CROP_PX, MIN_FINITE, MIN_INSIDE, crop_channel, crop_window)

#: Plan action → modality that the simulated measurement needs.
ACTION_SOURCE = {
    "AFM topography scan": "AFM",
    "high-resolution AFM": "AFM",
    "FIRE mechanical map": "FIRE",
    "EDS map": "EDS",
}
MIN_SHARED_CROP_PX = 3    # crops from the survey frame are not registered: a few pixels suffice
#: Measurement group → modality prefix of its channels (for maps stored in the survey frame).
GROUP_MODALITY = {"AFM": "AFM_HEIGHT", "FIRE": "FIRE", "EDS": "EDS_MAP"}


@dataclass
class SimulatedStep:
    """Outcome of simulating one plan step."""
    step: int
    action: str
    members: list[str]
    simulable: bool
    reason: str = ""
    category: str = ""                                    # short reason category when not simulable
    group: str = ""
    crop_px: tuple[int, int, int, int] | None = None      # r0, r1, c0, c1 in the full moving map
    registration: PairResult | None = None
    error_um: float | None = None                         # registered crop centre vs ground truth
    error_nominal_um: float | None = None                 # stage-coordinate crop centre vs ground truth
    aim_error_um: float | None = None                     # intended box centre vs where the scan really landed
    aimed_with_correction: bool = False
    T_used: np.ndarray | None = field(default=None, repr=False)   # crop px -> survey px actually used
    position_source: str = ""                             # "registration" or "learned stage correction"
    shared_frame: bool = False                            # data stored in the survey frame (no stage offset)
    crops: dict[str, Channel] = field(default_factory=dict, repr=False)
    score: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        r = self.registration
        return {"step": self.step, "action": self.action, "members": self.members, "simulable": self.simulable,
                "reason": self.reason, "category": self.category, "group": self.group, "crop_px": self.crop_px,
                "registration": None if r is None else {
                    "status": r.status, "method": r.method, "psr": r.proxies["best"]["psr"],
                    "best_kind": r.proxies["best"]["kind"], "warnings": r.warnings},
                "error_um": self.error_um, "error_nominal_um": self.error_nominal_um,
                "aim_error_um": self.aim_error_um, "aimed_with_correction": self.aimed_with_correction,
                "position_source": self.position_source, "shared_frame": self.shared_frame,
                "score": self.score}


def shared_frame_keys(fld: Field, group: str) -> list[str]:
    """Keys of the survey (``REF``) frame group whose modality belongs to measurement ``group``
    (e.g. EDS maps stored in the SE frame), in key order."""
    prefix = GROUP_MODALITY.get(group)
    ref_g = next((g for g in frame_groups(fld) if g.name == "REF"), None)
    if prefix is None or ref_g is None:
        return []
    return [k for k in ref_g.keys if fld[k].modality.startswith(prefix)]


def is_shared_frame(fld: Field, group: str) -> bool:
    """True when ``group``'s data sit only in the survey frame (no separate frame group of that name)."""
    return (group not in [g.name for g in frame_groups(fld) if g.name != "REF"]
            and bool(shared_frame_keys(fld, group)))


def source_group(fld: Field, action: str) -> str | None:
    """Frame group holding the data a plan action needs (e.g. AFM height may sit in the FIRE group).

    If no separate frame has it but the survey frame does (maps recorded with the survey), the
    measurement group name is returned all the same; :func:`is_shared_frame` tells the cases apart.
    """
    want = ACTION_SOURCE.get(action)
    if want is None:
        return None
    groups = [g for g in frame_groups(fld) if g.name != "REF"]
    names = [g.name for g in groups]
    if want in names:
        return want
    if want == "AFM":
        for g in groups:
            if "AFM_HEIGHT" in g.modalities:
                return g.name
    if shared_frame_keys(fld, want):
        return want
    return None


def _simulate_shared(fld: Field, step: dict, gname: str, out: SimulatedStep) -> SimulatedStep:
    """A step whose data were recorded with the survey: cut the planned box out, no registration."""
    keys = shared_frame_keys(fld, gname)
    out.group, out.shared_frame = gname, True
    box = step.get("scan_box_um")
    if not box:
        out.category, out.reason = "no scan box", "no scan box"
        return out
    mov = fld[keys[0]]
    win, inside = crop_window(mov, box)
    r0, r1, c0, c1 = win
    if inside < MIN_INSIDE:
        out.category = "outside the existing scan"
        out.reason = f"only {inside:.0%} of the box lies inside the existing {gname} map"
        return out
    if min(r1 - r0, c1 - c0) < MIN_SHARED_CROP_PX:
        out.category = "too few pixels"
        out.reason = f"crop of {r1 - r0}x{c1 - c0} px is smaller than {MIN_SHARED_CROP_PX} px"
        return out
    crops = {k: crop_channel(fld[k], win) for k in keys}
    if np.isfinite(crops[keys[0]].data).mean() < MIN_FINITE:
        out.category, out.reason = "invalid pixels", "crop is mostly invalid pixels"
        return out
    out.simulable, out.crop_px, out.crops = True, win, crops
    out.T_used = np.array([[1.0, 0, c0], [0, 1.0, r0], [0, 0, 1.0]])   # same frame as the survey
    out.position_source = "recorded with the survey (shared frame)"
    out.score["box_fraction_simulated"] = round(inside, 3)
    out.score["note"] = (f"the {gname} map was recorded with the survey (same frame): no stage offset, so no "
                         "registration and no aim error")
    return out


def _centre_error_um(T_a: np.ndarray, T_b: np.ndarray, shape: tuple[int, int], ref: Channel) -> float:
    c = np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2, 1.0])
    d = (T_a @ c - T_b @ c)[:2]
    dy, dx = (abs(v) for v in ref.pixel_size_um)
    return float(np.hypot(d[0] * dx, d[1] * dy))


def learned_correction(r: PairResult, crop: Channel, ref: Channel) -> np.ndarray:
    """Stage → survey correction ``C`` (reference px) learned from one registered measurement:
    true position = ``C @ stage position`` (``r.T = C @ T_stage``)."""
    return r.T @ np.linalg.inv(metadata_transform(crop, ref))


def aim_box(box_um: list[float], C: np.ndarray, ref: Channel) -> list[float]:
    """Stage box to request so that, after the learned correction ``C``, the scan lands on ``box_um``."""
    x0, y0, w, h = box_um
    xs, ys = np.array([x0, x0 + w, x0, x0 + w]), np.array([y0, y0, y0 + h, y0 + h])
    c, r = ref.world_to_pixel(xs, ys)
    p = np.linalg.inv(C) @ np.vstack([c, r, np.ones(4)])
    M = ref.pixel_to_world_matrix()
    wx, wy = M[0, 0] * p[0] + M[0, 2], M[1, 1] * p[1] + M[1, 2]
    cx, cy = (wx.min() + wx.max()) / 2, (wy.min() + wy.max()) / 2
    return [cx - w / 2, cy - h / 2, w, h]


def is_confident(r: PairResult, cfg: RegConfig) -> bool:
    """Registration good enough to learn the stage correction from it."""
    return r.status == "registered" and r.proxies["best"]["psr"] >= cfg.weak_psr


def simulate_step(fld: Field, step: dict, reg: dict[str, PairResult], cfg: RegConfig,
                  correction: np.ndarray | None = None, local_radius_um: float = 2.0,
                  instrument: Instrument | None = None) -> SimulatedStep:
    """Simulate one plan step: crop at the stage position, register the crop, compare with truth.

    With a ``correction`` learned from an earlier measurement of the same instrument, the scan is
    aimed with it (the stage box is shifted so the scan lands on the planned box) and registered
    in a ``local_radius_um`` window around the expected position, as on a real instrument after
    its first registered scan. ``instrument`` does the acquisition (default: replay of the existing
    map, :class:`~corrai.workflow.instrument.ReplayInstrument`); with a live instrument there is no
    ground truth and ``error_um`` stays None.
    """
    out = SimulatedStep(step=step["step"], action=step["action"], members=list(step.get("members", [])),
                        simulable=False)
    gname = source_group(fld, step["action"])
    if gname is None:
        point = step["action"] == "EDS point spectrum"
        out.category = "point spectrum" if point else "no existing data"
        out.reason = ("point spectrum (simulated on the composition side from the EDS cube)"
                      if point else f"no existing data for '{step['action']}'")
        return out
    if is_shared_frame(fld, gname):
        return _simulate_shared(fld, step, gname, out)
    out.group = gname
    inst = instrument if instrument is not None else ReplayInstrument(fld, gname)
    box = step.get("scan_box_um")
    if not box:
        out.category, out.reason = "no scan box", "no scan box"
        return out
    ref = fld[fld.reference]
    if correction is not None:
        box = aim_box(box, correction, ref)
        out.aimed_with_correction = True
    want = step.get("suggested_pixel_um") if step["action"] == "high-resolution AFM" else None
    try:
        acq = inst.acquire(box, want)
    except NotAvailable as e:
        out.category, out.reason = e.category, e.reason
        return out
    crops = acq.channels
    win = acq.meta.get("window_px")
    out.simulable, out.crop_px, out.crops = True, win, crops
    if "box_fraction" in acq.meta:
        out.score["box_fraction_simulated"] = round(acq.meta["box_fraction"], 3)
    keys = list(crops)

    # a field with the survey frame + this crop only: register it like a new measurement
    ref_g = next(x for x in frame_groups(fld) if x.name == "REF")
    sim = Field(name=fld.name, sample=fld.sample, reference=fld.reference,
                channels={**{k: fld[k] for k in ref_g.keys}, **crops})
    sim_g = next(x for x in frame_groups(sim) if x.name != "REF" and set(x.keys) == set(crops))
    sim_g.name = gname
    crop0 = crops[keys[0]]
    if correction is None:
        crop_cfg = replace(cfg, search_radius_um={"default": cfg.radius(gname)}, min_overlap={"default": 0.9})
        r = register_group(sim, sim_g, crop_cfg)
    else:
        crop_cfg = replace(cfg, search_radius_um={"default": local_radius_um}, min_overlap={"default": 0.9})
        r = register_group(sim, sim_g, crop_cfg, init_T=correction @ metadata_transform(crop0, ref))
    out.registration = r
    if is_confident(r, cfg):
        out.T_used, out.position_source = r.T, "registration"
    elif correction is not None:     # weak local match: keep the position predicted by the learned correction
        out.T_used, out.position_source = correction @ metadata_transform(crop0, ref), "learned stage correction"
    else:
        out.position_source = "none (weak match: landmark request)"

    truth = reg.get(gname)
    if truth is not None and truth.status == "registered" and win is not None:   # replay: ground truth known
        r0, _, c0, _ = win
        T_true = truth.T @ np.array([[1.0, 0, c0], [0, 1.0, r0], [0, 0, 1.0]])
        shape = crop0.shape
        if out.T_used is not None:      # a refused (weak) match gives no position, hence no error
            out.error_um = _centre_error_um(out.T_used, T_true, shape, ref)
        out.score["weak_match_error_um"] = None if out.T_used is not None else \
            round(_centre_error_um(r.T, T_true, shape, ref), 2)
        out.error_nominal_um = _centre_error_um(metadata_transform(crop0, ref), T_true, shape, ref)
        c = T_true @ np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2, 1.0])
        M = ref.pixel_to_world_matrix()
        bx, by, bw, bh = step["scan_box_um"]
        out.aim_error_um = float(np.hypot(M[0, 0] * c[0] + M[0, 2] - (bx + bw / 2),
                                          M[1, 1] * c[1] + M[1, 2] - (by + bh / 2)))
    else:
        out.score["note"] = f"no ground truth: the full {gname} map is not registered"
    return out


def alignment_steps(fld: Field, plan: list[dict], side_um: float = 20.0, pixel_um: float = 0.08,
                    line_hz: float = 0.5) -> list[dict]:
    """One coarse alignment scan per scanning instrument the plan uses (AFM, FIRE), placed first.

    On a real instrument the stage offset can be much larger than the small planned scans (about
    19 µm on the wire AFM), so a small first scan lands off target with too little structure to
    register. A larger, coarse scan at the instrument's **current position** (the centre of its
    last scan, in its own stage coordinates) is registered with the wide search only to learn the
    offset; the planned scans are then aimed with it. ``side_um`` is capped at 90 % of the
    instrument's scan range (the existing map), ``pixel_um`` sets the time (20 µm at 80 nm = 250
    lines ≈ 8 min at 0.5 lines/s).
    """
    out, seen = [], set()
    for p in plan:
        if p["action"] not in ("AFM topography scan", "high-resolution AFM", "FIRE mechanical map"):
            continue
        g = source_group(fld, p["action"])
        if g is None or g in seen:
            continue
        seen.add(g)
        grp = next(x for x in frame_groups(fld) if x.name == g)
        mov = fld[grp.keys[0]]
        x0, x1, y0, y1 = mov.extent_um
        side = float(min(side_um, 0.9 * min(mov.size_um)))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        action = "FIRE mechanical map" if g == "FIRE" and p["action"].startswith("FIRE") else "AFM topography scan"
        out.append({"step": f"0{chr(ord('a') + len(out))}", "action": action, "purpose": "alignment",
                    "members": [], "scan_box_um": [cx - side / 2, cy - side / 2, side, side],
                    "suggested_pixel_um": pixel_um,
                    "est_time_min": round(side / pixel_um / line_hz / 60, 1),
                    "why": f"alignment: coarse {side:.0f} µm scan at the {g} instrument's current position, "
                           "only to learn its stage offset before the small planned scans"})
    return out
