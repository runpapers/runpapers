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
"""Reproduce Figure 2A: UMAP of 60 human basal ganglia cell types (Donor #4, AP19)."""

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
import matplotlib.pyplot as plt
import numpy as np


# Printed Figure 2A abbreviated legend dot colors (published 2A legend retained pre-9/17/2025
# GPe MEIS2-SOX6 / GPe SOX6-CTXND1 swap from cluster_cmap_final.npy and salmon-red OPC dot;
# UMAP scatter and Figure S4A/2I use cluster_cmap_final_updated_9172025.npy).
FIG2A_PRINTED_LEGEND_COLORS = {
    "OPC": "#f45442",
    "GPe MEIS2-SOX6 GABA": "#bd3b6bc6",
    "GPe SOX6-CTXND1 GABA": "#469990",
}

LEGEND_LEFT = [
    ("Oligo OPALIN", "Oligo OPALIN"),
    ("Oligo PLEKHG1", "Oligo PLEKHG1"),
    ("OPC", "OPC"),
    (None, "..."),
    ("GPe MEIS2-SOX6 GABA", "GPe MEIS2-SOX6"),
    ("GPe SOX6-CTXND1 GABA", "GPe SOX6-CTXND1"),
    ("GPe-NDB-SI LHX6-LHX8-GBX1 GABA", "CN LHX6-GBX1"),
    ("GPin-BF Cholinergic GABA", "GPin-BF Chol"),
    ("GPi Core", "GPi Core"),
    ("GPi Shell", "GPi Shell"),
]

LEGEND_RIGHT = [
    ("STRd D1 Striosome MSN", "STRd D1 Striosome"),
    ("STRd D1 Matrix MSN", "STRd D1 Matrix"),
    ("STRv D1 MSN", "STRv D1"),
    ("STRd D2 Striosome MSN", "STRd D2 Striosome"),
    ("STRd D2 Matrix MSN", "STRd D2 Matrix"),
    ("STRv D2 MSN", "STRv D2"),
    ("STRd D2 StrioMat Hybrid MSN", "STR D2 SMYD2"),
    ("STRv D1 NUDAP MSN", "STRv D1 NUDAP"),
    ("STR D1D2 Hybrid MSN", "STR D1D2"),
    (None, "..."),
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    d = tc.load_merfish_obs(data_dir, "d4_ap19", ["Group", "Class"], need_umap=True)
    umap = d["X_umap"]
    groups = d["Group"]
    n_cells = int(len(groups))

    uniq_groups = sorted(set(groups.tolist()))
    colors = np.array([tc.CLUSTER_CMAP.get(g, "#888888") for g in groups], dtype=object)

    rng = np.random.default_rng(0)
    perm = rng.permutation(n_cells)

    fig = plt.figure(figsize=(10.5, 6.2), dpi=300, facecolor="white")
    ax = fig.add_axes([0.03, 0.06, 0.50, 0.88])
    ax.scatter(
        umap[perm, 0],
        umap[perm, 1],
        c=colors[perm],
        s=0.18,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")

    # UMAP1 / UMAP2 axis arrows in bottom-left
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    dx = xmax - xmin
    dy = ymax - ymin
    x0, y0 = xmin + 0.02 * dx, ymin + 0.02 * dy
    ax.annotate("", xy=(x0 + 0.16 * dx, y0), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4))
    ax.annotate("", xy=(x0, y0 + 0.16 * dy), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4))
    ax.text(x0 + 0.08 * dx, y0 - 0.03 * dy, "UMAP1", ha="center", va="top", fontsize=9)
    ax.text(x0 - 0.025 * dx, y0 + 0.08 * dy, "UMAP2", ha="right", va="center", rotation=90, fontsize=9)

    # Representative legend panel matching Figure 2A
    ax_leg = fig.add_axes([0.53, 0.06, 0.45, 0.88])
    ax_leg.set_xlim(0, 10)
    ax_leg.set_ylim(0, 11.5)
    ax_leg.axis("off")
    ax_leg.text(5.0, 10.9, "60 Transcriptomic cell types", ha="center", va="center", fontsize=14, fontweight="normal")

    for col_idx, items in enumerate([LEGEND_LEFT, LEGEND_RIGHT]):
        cx = 0.5 if col_idx == 0 else 5.5
        for row_idx, (raw_key, disp) in enumerate(items):
            cy = 9.8 - row_idx * 0.96
            if raw_key is None:
                ax_leg.text(cx, cy, "⋮", ha="center", va="center", fontsize=14, fontweight="bold")
            else:
                col = FIG2A_PRINTED_LEGEND_COLORS.get(raw_key, tc.CLUSTER_CMAP[raw_key])
                ax_leg.scatter([cx], [cy], s=140, color=col, edgecolors="none")
                ax_leg.text(cx + 0.45, cy, disp, ha="left", va="center", fontsize=10.5)

    tc.save_figure(out_dir, "fig2a", fig)

    metrics = {
        "n_cells_ap19": n_cells,
        "n_cell_types_in_taxonomy": len(tc.CLUSTER_CMAP),
        "n_cell_types_present_ap19": len(uniq_groups),
        "n_cell_types_absent_ap19": len(tc.CLUSTER_CMAP) - len(uniq_groups),
        "absent_cell_types_ap19": sorted(set(tc.CLUSTER_CMAP.keys()) - set(uniq_groups)),
        "umap_x_min": round(float(umap[:, 0].min()), 4),
        "umap_x_max": round(float(umap[:, 0].max()), 4),
        "umap_y_min": round(float(umap[:, 1].min()), 4),
        "umap_y_max": round(float(umap[:, 1].max()), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
