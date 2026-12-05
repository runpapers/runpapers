# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 1B: Total and spatially placed human Slide-tags nuclei by major cell class."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style


CLASS_SPECS = [
    ("SPN", "CN LGE GABA", "#E87D63", "#F5B8A8"),
    ("MGE", "CN MGE GABA", "#2C6B2F", "#93B393"),
    ("CGE", "CN CGE GABA", "#7D5233", "#C2A692"),
    ("Astro", "Astro-Epen", "#D62728", "#EB9090"),
    ("Oligo", "OPC-Oligo", "#F58518", "#F7BE86"),
    ("MG", "Immune", "#D95FB2", "#F2B3DE"),
    ("Vasc", "Vascular", "#00B7D4", "#8CE2EE"),
]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig1b")

    df = pd.read_csv(
        data_dir / "Human_Slidetags_cell_metadata_all_cells.csv.gz",
        usecols=["donor", "Class_name", "Spatially_Placed"],
        low_memory=False,
    )
    total_nuclei = int(len(df))
    spatial_nuclei = int(df["Spatially_Placed"].astype(bool).sum())
    n_donors = int(df["donor"].nunique())

    counts = (
        df.groupby("Class_name", dropna=False)["Spatially_Placed"]
        .agg(total="size", spatial="sum")
    )

    labels, totals, spatials, cols_dark, cols_light = [], [], [], [], []
    class_breakdown = {}
    for short, cls_name, c_dark, c_light in CLASS_SPECS:
        tot = int(counts.loc[cls_name, "total"]) if cls_name in counts.index else 0
        sp = int(counts.loc[cls_name, "spatial"]) if cls_name in counts.index else 0
        labels.append(short)
        totals.append(tot)
        spatials.append(sp)
        cols_dark.append(c_dark)
        cols_light.append(c_light)
        class_breakdown[short] = {"class_name": cls_name, "total": tot, "spatial": sp}

    fig, ax = plt.subplots(figsize=(4.5, 2.8), dpi=250)
    x = np.arange(len(labels))
    w = 0.39
    ax.bar(
        x - w / 2, totals, width=w, color=cols_dark,
        edgecolor="#222222", linewidth=0.75, zorder=3,
    )
    ax.bar(
        x + w / 2, spatials, width=w, color=cols_light,
        edgecolor="#222222", linewidth=0.75, zorder=3,
    )

    ax.set_yscale("log")
    ax.set_ylim(1000, 1.15e6)
    ax.set_yticks([1e3, 1e4, 1e5, 1e6])
    ax.set_yticklabels(["1k", "10k", "100k", "1M"], fontsize=9.5)
    ax.minorticks_off()
    ax.set_ylabel("Number of cells", fontsize=11, labelpad=4)

    # Staggered alternating x-tick labels matching the published Figure 1B layout
    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(labels))
    ax.tick_params(axis="x", length=0)
    for i, lab in enumerate(labels):
        y_off = -0.025 if i % 2 == 0 else -0.115
        ax.text(
            i, y_off, lab, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9.5, color="#111111",
        )

    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)

    # Bottom-left legend outside axes matching published placement
    leg_handles = [
        mpatches.Patch(facecolor="#7A7A7A", edgecolor="#222222", lw=0.8, label="Total nuclei"),
        mpatches.Patch(facecolor="#C6C6C6", edgecolor="#222222", lw=0.8, label="Spatial nuclei"),
    ]
    ax.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(-0.19, -0.06),
        frameon=False,
        fontsize=9.2,
        markerfirst=False,
        handlelength=1.1,
        handleheight=1.1,
        labelspacing=0.35,
    )

    ax.text(
        -0.50, 1.04, "B", transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top", ha="left",
    )

    fig.subplots_adjust(left=0.45, right=0.97, top=0.93, bottom=0.19)
    fig.savefig(out_dir / "fig1b.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_donors": n_donors,
            "total_nuclei": total_nuclei,
            "spatial_nuclei": spatial_nuclei,
            "n_class_bars": len(CLASS_SPECS),
            "class_counts": class_breakdown,
            "unplotted_minor_total": int(total_nuclei - sum(totals)),
            "unplotted_minor_spatial": int(spatial_nuclei - sum(spatials)),
        },
    )


if __name__ == "__main__":
    main()
