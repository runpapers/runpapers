#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 1G: Adjacent Donor #4 AP19 MERFISH+ spatial map and UMAP (0.64M cells, 10 classes)."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TEN_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "OPC-Oligo",
    "Vascular",
]

# Published Figure 1G legend display names
LEGEND_DISPLAY = {
    "Astro-Epen": "Astro-Epen",
    "CN CGE GABA": "CN CGE GABA",
    "CN LGE GABA": "CN LGE GABA",
    "CN MGE GABA": "CN MGE GABA",
    "Cx GABA": "Cx GABA",
    "F M GABA": "FM GABA",
    "F M Glut": "FM Glut",
    "Immune": "Immune",
    "OPC-Oligo": "OPC Oligo",
    "Vascular": "Vascular",
}


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    d = tc.load_merfish_obs(data_dir, "d4_ap19", ["Class"], need_spatial=True, need_umap=True)
    cls = d["Class"]
    xy_raw = d["X_spatial"]
    umap = d["X_umap"]

    keep = np.isin(cls, TEN_CLASSES)
    cls_k = cls[keep]
    xy_k = xy_raw[keep].copy()
    umap_k = umap[keep]
    n_total = int(len(cls))
    n_kept = int(keep.sum())

    # Align Donor #4 AP19 horizontally (curved top, flat bottom, Ependymal zone bottom-center)
    # matching StereoSeq_MERFISH_mutliscale_spatialmap_mainFig1.ipynb Cell 134:
    # Dryad X_spatial rotated by -45 deg aligns to X_spatial_rotated; then x = -x, invert_yaxis().
    xy_plot = tc.rotate_xy(xy_k, -45.0)
    xy_plot[:, 0] = -xy_plot[:, 0]

    fig = plt.figure(figsize=(13.2, 4.8), dpi=300, facecolor="white")

    # Left: MERFISH+ spatial map
    ax_s = fig.add_axes([0.032, 0.12, 0.43, 0.74])
    dominate = ["Astro-Epen", "OPC-Oligo", "CN LGE GABA"]
    minor = [c for c in TEN_CLASSES if c not in dominate]

    # Plot minor classes with slightly larger points, then dominant classes shuffled
    m_minor = np.isin(cls_k, minor)
    col_minor = np.array([tc.CLASS_CMAP[c] for c in cls_k[m_minor]], dtype=object)
    pm = rng.permutation(len(col_minor))
    ax_s.scatter(xy_plot[m_minor][pm, 0], xy_plot[m_minor][pm, 1], c=col_minor[pm], s=0.35, linewidths=0, rasterized=True, zorder=2)

    m_dom = np.isin(cls_k, dominate)
    col_dom = np.array([tc.CLASS_CMAP[c] for c in cls_k[m_dom]], dtype=object)
    pd_perm = rng.permutation(len(col_dom))
    ax_s.scatter(xy_plot[m_dom][pd_perm, 0], xy_plot[m_dom][pd_perm, 1], c=col_dom[pd_perm], s=0.10, alpha=0.85, linewidths=0, rasterized=True, zorder=3)

    xmin, ymin = xy_plot.min(axis=0)
    xmax, ymax = xy_plot.max(axis=0)
    dx_s = xmax - xmin
    dy_s = ymax - ymin

    # Dashed zoom box corresponding to Figure 1H-K progressive zoom region
    bx0 = xmin + 0.19 * dx_s
    by0 = ymin + 0.32 * dy_s
    rect = patches.Rectangle((bx0, by0), 0.34 * dx_s, 0.24 * dy_s, fill=False, edgecolor="k", ls="--", lw=1.8, zorder=6)
    ax_s.add_patch(rect)

    # 1 cm = 10,000 um scale bar at bottom-right
    sb_x = xmax - 10500.0
    sb_y = ymax + 0.08 * dy_s
    ax_s.plot([sb_x, sb_x + 10000.0], [sb_y, sb_y], color="k", lw=2.4, zorder=8)
    ax_s.text(sb_x + 5000.0, sb_y - 0.02 * dy_s, "1 cm", ha="center", va="bottom", fontsize=11)

    ax_s.set_xlim(xmin - 0.02 * dx_s, xmax + 0.02 * dx_s)
    ax_s.set_ylim(ymax + 0.14 * dy_s, ymin - 0.03 * dy_s)
    ax_s.set_aspect("equal", adjustable="box")
    ax_s.axis("off")
    fig.text(0.008, 0.94, "G", fontsize=17, fontweight="bold", va="top")
    fig.text(0.044, 0.94, "MERFISH+", fontsize=16, va="top", ha="left")

    # Middle: MERFISH+ UMAP (0.64 Million cells)
    ax_u = fig.add_axes([0.47, 0.08, 0.34, 0.78])
    cols_u = np.array([tc.CLASS_CMAP[c] for c in cls_k], dtype=object)
    pu = rng.permutation(n_kept)
    ax_u.scatter(umap_k[pu, 0], umap_k[pu, 1], c=cols_u[pu], s=0.12, alpha=0.85, linewidths=0, rasterized=True)
    ax_u.set_aspect("equal", adjustable="datalim")
    ax_u.axis("off")
    ax_u.set_title(f"MERFISH+ clustering of {n_kept / 1e6:.2f} Million cells", fontsize=13.5, pad=6)

    uxmin, uxmax = ax_u.get_xlim()
    uymin, uymax = ax_u.get_ylim()
    udx, udy = uxmax - uxmin, uymax - uymin
    ux0, uy0 = uxmin + 0.04 * udx, uymin + 0.04 * udy
    ax_u.annotate("", xy=(ux0 + 0.22 * udx, uy0), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3))
    ax_u.annotate("", xy=(ux0, uy0 + 0.22 * udy), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3))
    ax_u.text(ux0 + 0.11 * udx, uy0 - 0.03 * udy, "UMAP1", ha="center", va="top", fontsize=9)
    ax_u.text(ux0 - 0.03 * udx, uy0 + 0.11 * udy, "UMAP2", ha="right", va="center", rotation=90, fontsize=9)

    # Right: 10-class legend
    ax_l = fig.add_axes([0.82, 0.10, 0.17, 0.76])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10.5)
    ax_l.axis("off")
    for i, c in enumerate(TEN_CLASSES):
        y0 = 9.6 - i * 0.98
        ax_l.scatter([1.0], [y0], s=130, color=tc.CLASS_CMAP[c], edgecolors="none")
        ax_l.text(2.2, y0, LEGEND_DISPLAY[c], ha="left", va="center", fontsize=10.5)

    tc.save_figure(out_dir, "fig1g", fig)

    vc = pd.Series(cls_k).value_counts()
    metrics: dict[str, object] = {
        "n_cells_total_ap19": n_total,
        "n_cells_10_classes": n_kept,
        "n_cells_millions": round(n_kept / 1e6, 4),
        "n_major_classes_shown": len(TEN_CLASSES),
    }
    for c in TEN_CLASSES:
        metrics[f"count_{c.lower().replace(' ', '_').replace('-', '_')}"] = int(vc.get(c, 0))
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
