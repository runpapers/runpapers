# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 1E-G: Spatial maps of diffuse and compartmentalized SPN subtypes (donor s5)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    CLUSTERED_SPN_COLORS,
    DIFFUSE_SPN_COLORS,
    add_scalebar,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
)

DONOR_ID = "s5"
ZOOM_BOX = (6400.0, 8800.0, 13600.0, 16000.0)  # (x0, y0, x1, y1) in um


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig1efg")

    df = pd.read_csv(
        data_dir / "Human_Slidetags_cell_metadata_all_cells.csv.gz",
        usecols=[
            "donor", "Passed_Doublet_Removal", "Spatially_Placed",
            "celltype", "x_position", "y_position",
        ],
        low_memory=False,
    )
    sub = df[
        (df["donor"] == DONOR_ID)
        & df["Passed_Doublet_Removal"].astype(bool)
        & df["Spatially_Placed"].astype(bool)
    ].copy()

    bx0, by0, bx1, by1 = ZOOM_BOX
    in_zoom = (
        (sub["x_position"] >= bx0) & (sub["x_position"] <= bx1)
        & (sub["y_position"] >= by0) & (sub["y_position"] <= by1)
    )
    zoom_df = sub[in_zoom]

    fig = plt.figure(figsize=(10.5, 4.6), dpi=250)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.02], wspace=0.06)
    ax_e = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[0, 1])
    ax_g = fig.add_subplot(gs[0, 2])

    # Panel E: Diffusely distributed SPN subtypes
    ax_e.scatter(
        sub["x_position"], sub["y_position"],
        s=0.35, c="#DCDCDC", alpha=0.55, linewidths=0, rasterized=True,
    )
    diffuse_order = [
        ("STR D2 Matrix SPN", "D2 Matrix"),
        ("STR D1 Matrix SPN", "D1 Matrix"),
        ("STR D1D2 eSPN", "D1D2 eSPN"),
        ("STR D2 SMYD2-HTR7 SPN", "D2 SMYD2-HTR7"),
    ]
    for ct, _ in diffuse_order:
        sc = sub[sub["celltype"] == ct]
        ax_e.scatter(
            sc["x_position"], sc["y_position"],
            s=1.3, c=DIFFUSE_SPN_COLORS[ct], alpha=0.88, linewidths=0, rasterized=True,
        )
    ax_e.set_aspect("equal")
    ax_e.axis("off")
    add_scalebar(ax_e, 5000.0, "5 mm", loc=(0.68, 0.03), lw=2.0, fontsize=9)
    ax_e.text(0.01, 0.99, "E", transform=ax_e.transAxes, fontsize=14, fontweight="bold", va="top")

    # Legend below Panel E
    leg_e = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=DIFFUSE_SPN_COLORS["STR D1 Matrix SPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D1 Matrix"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=DIFFUSE_SPN_COLORS["STR D2 Matrix SPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D2 Matrix"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=DIFFUSE_SPN_COLORS["STR D1D2 eSPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D1D2 eSPN"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=DIFFUSE_SPN_COLORS["STR D2 SMYD2-HTR7 SPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D2 SMYD2-HTR7"),
    ]
    ax_e.legend(
        handles=leg_e, loc="upper center", bbox_to_anchor=(0.45, -0.02),
        ncol=2, frameon=False, fontsize=8.5, columnspacing=0.8, handletextpad=0.3,
    )

    # Panel F: Highly compartmentalized SPN subtypes + black zoom rectangle
    ax_f.scatter(
        sub["x_position"], sub["y_position"],
        s=0.35, c="#DCDCDC", alpha=0.55, linewidths=0, rasterized=True,
    )
    clustered_order = [
        ("STRd D2 Striosome SPN", "D2 Striosome"),
        ("STRd D1 Striosome SPN", "D1 Striosome"),
        ("STRv D1 NUDAP eSPN", "D1 NUDAP"),
        ("D1 KCNJ6", "D1 KCNJ6"),
    ]
    for ct, _ in clustered_order:
        sc = sub[sub["celltype"] == ct]
        ax_f.scatter(
            sc["x_position"], sc["y_position"],
            s=1.8, c=CLUSTERED_SPN_COLORS[ct], alpha=0.9, linewidths=0, rasterized=True,
        )
    ax_f.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color="black", lw=1.2, zorder=10)
    ax_f.set_aspect("equal")
    ax_f.axis("off")
    ax_f.text(0.01, 0.99, "F", transform=ax_f.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel G: Zoomed view of black rectangle
    ax_g.scatter(
        zoom_df["x_position"], zoom_df["y_position"],
        s=2.2, c="#CFCFCF", alpha=0.65, linewidths=0, rasterized=True,
    )
    zoom_counts = {}
    for ct, _ in clustered_order:
        sc = zoom_df[zoom_df["celltype"] == ct]
        zoom_counts[ct] = int(len(sc))
        ax_g.scatter(
            sc["x_position"], sc["y_position"],
            s=16.0, c=CLUSTERED_SPN_COLORS[ct], alpha=0.95,
            edgecolors="#333333", linewidths=0.22, zorder=5, rasterized=True,
        )
    ax_g.set_xlim(bx0, bx1)
    ax_g.set_ylim(by0, by1)
    ax_g.set_aspect("equal")
    ax_g.axis("off")
    add_scalebar(ax_g, 1000.0, "1 mm", loc=(0.82, -0.025), lw=2.0, fontsize=9)
    ax_g.text(-0.04, 1.03, "G", transform=ax_g.transAxes, fontsize=14, fontweight="bold", va="top")

    # Shared legend under F & G
    leg_fg = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=CLUSTERED_SPN_COLORS["STRd D1 Striosome SPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D1 Striosome"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=CLUSTERED_SPN_COLORS["STRd D2 Striosome SPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D2 Striosome"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=CLUSTERED_SPN_COLORS["D1 KCNJ6"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D1 KCNJ6"),
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7,
                      markerfacecolor=CLUSTERED_SPN_COLORS["STRv D1 NUDAP eSPN"],
                      markeredgecolor="#222222", markeredgewidth=0.6, label="D1 NUDAP"),
    ]
    ax_f.legend(
        handles=leg_fg, loc="upper center", bbox_to_anchor=(0.82, -0.02),
        ncol=2, frameon=False, fontsize=8.5, columnspacing=0.9, handletextpad=0.3,
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.14)
    fig.savefig(out_dir / "fig1efg.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "donor_id": DONOR_ID,
            "n_s5_placed_dr_cells": int(len(sub)),
            "zoom_box_um": {"x0": bx0, "y0": by0, "x1": bx1, "y1": by1},
            "zoom_width_um": float(bx1 - bx0),
            "zoom_height_um": float(by1 - by0),
            "zoom_clustered_counts": zoom_counts,
            "zoom_has_all_four_clustered_subtypes": bool(all(v > 0 for v in zoom_counts.values())),
        },
    )


if __name__ == "__main__":
    main()
