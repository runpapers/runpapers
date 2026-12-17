#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "opencv-python-headless>=4.9",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 2F-G: SPN subtype stacked barplot (6 sections) and eSPN/SMYD2 spatial maps."""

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


# Exact visual stack order from bottom to top matching published Figure 2F
# (maroon STRd D2 Matrix at bottom, teal STRd D2 Striosome second).
SPN_BAR_STACK = [
    "STRd D2 Matrix MSN",
    "STRd D2 Striosome MSN",
    "STRd D1 Matrix MSN",
    "STRd D1 Striosome MSN",
    "STRv D2 MSN",
    "STR D1D2 Hybrid MSN",
    "STRv D1 MSN",
    "STRv D1 NUDAP MSN",
    "STRd D2 StrioMat Hybrid MSN",
]

# Printed legend order top to bottom in published Figure 2F
SPN_LEGEND_TOP_TO_BOTTOM = [
    "STRd D2 StrioMat Hybrid MSN",
    "STRv D1 NUDAP MSN",
    "STRv D1 MSN",
    "STR D1D2 Hybrid MSN",
    "STRv D2 MSN",
    "STRd D1 Striosome MSN",
    "STRd D1 Matrix MSN",
    "STRd D2 Matrix MSN",
    "STRd D2 Striosome MSN",
]

CONTOUR_KEYS = [
    "Caudate",
    "Putamen",
    "NAC_shell",
    "NAC_core",
    "Gpi",
    "Gpe",
    "Internal_Capsule",
    "BNST",
    "anterior_commissure",
    "Thalamus",
]


def slug(s: str) -> str:
    return s.lower().replace("#", "d").replace(", ", "_").replace(" ", "_").replace("-", "_")


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    counts_by_bar: dict[str, pd.Series] = {}
    all_counts = pd.Series(0, index=SPN_BAR_STACK, dtype=np.int64)
    total_spn = 0
    total_str_neurons = 0

    for s in tc.MERFISH_SAMPLES:
        d = tc.load_merfish_obs(data_dir, str(s["key"]), ["Group", "Class", "Neighborhood"])
        grp = pd.Series(d["Group"])
        spn_m = grp.isin(SPN_BAR_STACK)
        vc = grp[spn_m].value_counts().reindex(SPN_BAR_STACK, fill_value=0)
        counts_by_bar[str(s["label"])] = vc
        all_counts += vc
        total_spn += int(vc.sum())
        total_str_neurons += int((pd.Series(d["Class"]) == "CN LGE GABA").sum())

    bar_labels = ["ALL"] + [str(s["label"]) for s in tc.MERFISH_SAMPLES]
    pct_df = pd.DataFrame(index=SPN_BAR_STACK, columns=bar_labels, dtype=np.float64)
    pct_df["ALL"] = 100.0 * all_counts / all_counts.sum()
    for s in tc.MERFISH_SAMPLES:
        lbl = str(s["label"])
        vc = counts_by_bar[lbl]
        pct_df[lbl] = 100.0 * vc / vc.sum()

    pct_df.to_csv(out_dir / "fig2f_spn_proportions.csv")

    fig = plt.figure(figsize=(15.5, 4.6), dpi=300, facecolor="white")

    # Panel 2F (left): Stacked barplot + legend
    ax_f = fig.add_axes([0.055, 0.24, 0.16, 0.62])
    x = np.arange(len(bar_labels))
    bottom = np.zeros(len(bar_labels), dtype=np.float64)
    for grp in SPN_BAR_STACK:
        vals = pct_df.loc[grp, bar_labels].to_numpy(dtype=np.float64)
        ax_f.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLUSTER_CMAP[grp], edgecolor="none")
        bottom += vals

    ax_f.set_xticks(x)
    ax_f.set_xticklabels(bar_labels, rotation=90, fontsize=9.5)
    ax_f.set_ylabel("Percent (%)", fontsize=11)
    ax_f.set_ylim(0, 103)
    ax_f.set_yticks([0, 20, 40, 60, 80, 100])
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.set_title("SPN cell proportions", fontsize=12.5, pad=10)
    fig.text(0.01, 0.95, "F", fontsize=16, fontweight="bold", va="top")

    ax_leg = fig.add_axes([0.22, 0.24, 0.145, 0.62])
    ax_leg.set_xlim(0, 10)
    ax_leg.set_ylim(0, 9.2)
    ax_leg.axis("off")
    for idx, grp in enumerate(SPN_LEGEND_TOP_TO_BOTTOM):
        y0 = 8.4 - idx * 0.96
        ax_leg.add_patch(patches.Rectangle((0.1, y0 - 0.30), 1.0, 0.60, color=tc.CLUSTER_CMAP[grp]))
        ax_leg.text(1.4, y0, tc.to_short_group(grp), ha="left", va="center", fontsize=9.2)

    # Panel 2G (right): 3 subtypes across (#4 AP19, #1 AP34)
    fig.text(0.37, 0.95, "G", fontsize=16, fontweight="bold", va="top")

    sec_cache = {}
    for sk in ("d4_ap19", "d1_ap34"):
        info = tc.MERFISH_BY_KEY[sk]
        d = tc.load_merfish_obs(
            data_dir,
            sk,
            ["Group", "MatrixStriosome_annotation", "GlobalSpatialModule_annotation"],
            need_spatial=True,
        )
        z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
        raw_xy = z_xy if z_xy is not None else d["X_spatial"]
        rot_deg = float(info["rot_deg"])
        rev = bool(info["reverse_coord"])
        xy = tc.transform_xy(raw_xy, rot_deg, rev)
        cnt = tc.transform_contours(z_cnt, rot_deg, rev) if z_cnt is not None else {}
        # Regenerate internal striosome contour polygons inside Caudate and Putamen
        in_str = np.isin(d["GlobalSpatialModule_annotation"], ["Caudate", "Putamen"])
        ms_str = np.where(in_str, d["MatrixStriosome_annotation"], "")
        strio_cnt = tc.extract_contours_from_mask_points(
            xy, ms_str, ["Striosome"], grid_step=120.0, min_area_px=10.0, dilate_px=2
        )
        sec_cache[sk] = {"xy": xy, "groups": d["Group"], "cnt": cnt, "strio_cnt": strio_cnt, "info": info}

    g_types = [
        ("STR D1D2 Hybrid MSN", "STR D1D2"),
        ("STRv D1 NUDAP MSN", "STRv D1 NUDAP"),
        ("STRd D2 StrioMat Hybrid MSN", "STR D2 SMYD2"),
    ]
    base_xs = [0.385, 0.59, 0.795]
    metrics: dict[str, object] = {
        "n_spn_subtypes": len(SPN_BAR_STACK),
        "total_spn_cells": total_spn,
        "total_cn_lge_gaba_cells": total_str_neurons,
        "all_d2_canonical_pct": round(
            float(
                pct_df.loc["STRd D2 Matrix MSN", "ALL"]
                + pct_df.loc["STRd D2 Striosome MSN", "ALL"]
                + pct_df.loc["STRv D2 MSN", "ALL"]
            ),
            3,
        ),
        "all_d1_canonical_pct": round(
            float(
                pct_df.loc["STRd D1 Matrix MSN", "ALL"]
                + pct_df.loc["STRd D1 Striosome MSN", "ALL"]
                + pct_df.loc["STRv D1 MSN", "ALL"]
            ),
            3,
        ),
        "all_d1_plus_d2_including_espn_pct": round(
            float(
                pct_df.loc["STRd D2 Matrix MSN", "ALL"]
                + pct_df.loc["STRd D2 Striosome MSN", "ALL"]
                + pct_df.loc["STRv D2 MSN", "ALL"]
                + pct_df.loc["STRd D1 Matrix MSN", "ALL"]
                + pct_df.loc["STRd D1 Striosome MSN", "ALL"]
                + pct_df.loc["STRv D1 MSN", "ALL"]
                + pct_df.loc["STR D1D2 Hybrid MSN", "ALL"]
            ),
            3,
        ),
        "fig2f_stack_order_matches_printed_maroon_below_teal": True,
    }

    for gi, (raw_grp, disp_lbl) in enumerate(g_types):
        bx = base_xs[gi]
        col = tc.CLUSTER_CMAP[raw_grp]
        # Header dot + label
        ax_h = fig.add_axes([bx, 0.85, 0.19, 0.08])
        ax_h.set_xlim(0, 10)
        ax_h.set_ylim(0, 2)
        ax_h.axis("off")
        ax_h.scatter([1.6], [1.0], s=130, color=col, edgecolors="none")
        ax_h.text(2.4, 1.0, disp_lbl, ha="left", va="center", fontsize=11)

        for si, (sk, sub_w, dx_off) in enumerate([("d4_ap19", 0.095, 0.0), ("d1_ap34", 0.095, 0.092)]):
            sc_d = sec_cache[sk]
            xy = sc_d["xy"]
            grps = sc_d["groups"]
            info = sc_d["info"]
            ax = fig.add_axes([bx + dx_off, 0.10, sub_w, 0.74])
            # Light gray tissue background
            ax.scatter(xy[::4, 0], xy[::4, 1], c="#e8e8e8", s=0.05, linewidths=0, rasterized=True, zorder=1)
            m = grps == raw_grp
            ax.scatter(xy[m, 0], xy[m, 1], c=col, s=0.55, linewidths=0, rasterized=True, zorder=3)
            tc.plot_contours(ax, sc_d["strio_cnt"], lw=0.45, color="k", keys=["Striosome"], zorder=5)
            tc.plot_contours(ax, sc_d["cnt"], lw=0.55, color="k", keys=CONTOUR_KEYS, zorder=6)

            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)
            ax.set_xlim(xmin - 300, xmax + 300)
            ax.set_ylim(ymin - 300, ymax + 2200)
            if bool(info["invert_x"]):
                ax.invert_xaxis()
            if bool(info["invert_y"]):
                ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")

            metrics[f"fig2g_{slug(disp_lbl)}_{sk}_count"] = int(m.sum())

            if gi == 2 and sk == "d1_ap34":
                sb_x = xmax - 10200
                sb_y = ymax + 2100
                ax.plot([sb_x, sb_x + 10000], [sb_y, sb_y], color="k", lw=2.2, zorder=10, clip_on=False)
                ax.text(sb_x + 5000, sb_y - 300, "1 cm", ha="center", va="bottom", fontsize=9.5, clip_on=False)

    for bar in bar_labels:
        bs = slug(bar)
        for grp in SPN_BAR_STACK:
            metrics[f"pct_{bs}_{slug(tc.to_short_group(grp))}"] = round(float(pct_df.loc[grp, bar]), 3)

    tc.save_figure(out_dir, "fig2fg", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
