"""Show the features an answer refers to on the field's survey image."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .tools import load_field


def plot_answer(answer, data_root, report_dir: str = "report", ax=None, max_labels: int = 12):
    """Survey image (BSD composition, or SE for the wire) with the answer's features circled and labelled."""
    from ..loaders.catalog import load_sample
    if not answer.field:
        raise ValueError("the answer names no field")
    s, f = answer.field.split("/")
    fld = load_sample(data_root, s)[f]
    ref = fld[fld.reference]
    comp = fld.by_modality("BSD_COMP")
    img = comp[0].data if comp else ref.data
    d = load_field(str(report_dir), answer.field)
    feats = {x.id: x for x in d.all}
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    lo, hi = np.nanpercentile(img, (1, 99))
    x0, x1, y0, y1 = ref.extent_um
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(x0, x1, y1, y0))
    for i, fid in enumerate(answer.feature_ids[:max_labels]):
        ft = feats.get(fid)
        if ft is None:
            continue
        x, y = ft.centroid_um
        r = max(np.sqrt(ft.area_um2 / np.pi), 0.4)
        ax.add_patch(plt.Circle((x, y), r * 1.4, fill=False, ec="#ffcc00", lw=1.8))
        ax.text(x + r * 1.5, y, fid.split("-")[-1], color="#ffcc00", fontsize=8, va="center")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(f"{answer.field}: features in the answer", fontsize=10)
    return ax
