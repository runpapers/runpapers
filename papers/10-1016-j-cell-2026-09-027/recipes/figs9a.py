#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S9A: Spatial distribution of Oligo OPALIN and Oligo PLEKHG1 across all
6 human MERFISH+ sections with 6 magnified insets (1-2 on #1 AP18, 3-4 on #4 AP26, 5-6 on #3 AP34).

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np

from _track2_common import (
    CLUSTER_CMAP,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    extract_region_contours_from_obs,
    get_dirs,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    load_zenodo_csv,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

CONTOUR_REGIONS = (
    "Caudate",
    "Putamen",
    "NAC_shell",
    "NAC_core",
    "GPe",
    "GPi",
    "White_matter",
    "BNST",
    "Thalamus",
    "anterior_commissure",
    "Olfactory_area",
    "IsCj",
    "Ependymal_zone",
    "Surrounding layers",
)

# 5 mm x 5 mm zoom boxes in transformed section coordinates (matched to published Fig S9A)
ZOOM_SPECS = [
    # (zoom_id, sec_label, x0, x1, y0, y1)
    (1, "#1, AP18", -9200.0, -4200.0, -14800.0, -9800.0),
    (2, "#1, AP18", -4000.0, 1000.0, -8200.0, -3200.0),
    (3, "#4, AP26", 1500.0, 6500.0, -1500.0, 3500.0),
    (4, "#4, AP26", -3800.0, 1200.0, -8500.0, -3500.0),
    (5, "#3, AP34", 1500.0, 6500.0, -4500.0, 500.0),
    (6, "#3, AP34", -7200.0, -2200.0, 200.0, 5200.0),
]


def main() -> None:
    data_dir, out_dir = get_dirs()

    xy_by_sec, grp_by_sec, cnt_by_sec = {}, {}, {}
    counts_sec = {}
    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=True)
        xy_by_sec[sec] = transform_xy(xy_raw, sec)
        grp = obs["Group"].astype(str).to_numpy()
        grp_by_sec[sec] = grp
        if MERFISH_SECTIONS[sec]["in_zenodo"]:
            cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
        else:
            reg = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
            cnt_raw = extract_region_contours_from_obs(xy_raw, reg, CONTOUR_REGIONS, grid_step=140.0, min_area_px=35.0)
            cnt_by_sec[sec] = transform_contours(cnt_raw, sec)
        counts_sec[sec] = {
            "Oligo OPALIN": int(np.sum(grp == "Oligo OPALIN")),
            "Oligo PLEKHG1": int(np.sum(grp == "Oligo PLEKHG1")),
        }

    col_op = CLUSTER_CMAP["Oligo OPALIN"]
    col_pl = CLUSTER_CMAP["Oligo PLEKHG1"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(16.5, 8.2), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.05], hspace=0.16, left=0.03, right=0.90, top=0.94, bottom=0.03)

    # Top row: 6 full sections
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 6, subplot_spec=gs_outer[0], width_ratios=[0.95, 0.85, 1.0, 0.95, 0.85, 1.15], wspace=0.06
    )
    rng = np.random.default_rng(0)
    zoom_by_sec = {}
    for zspec in ZOOM_SPECS:
        zoom_by_sec.setdefault(zspec[1], []).append(zspec)

    for i, sec in enumerate(SIX_SECTION_ORDER):
        ax = fig.add_subplot(gs_top[i])
        xy = xy_by_sec[sec]
        grp = grp_by_sec[sec]
        cnt = cnt_by_sec[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        bg_idx = rng.choice(len(xy), size=min(len(xy), 120000), replace=False)
        ax.scatter(xy[bg_idx, 0], xy[bg_idx, 1], c="#f0f0f0", s=0.06, linewidths=0, rasterized=True, zorder=1)
        m_op = grp == "Oligo OPALIN"
        m_pl = grp == "Oligo PLEKHG1"
        ax.scatter(xy[m_op, 0], xy[m_op, 1], c=col_op, s=0.14, alpha=0.85, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(xy[m_pl, 0], xy[m_pl, 1], c=col_pl, s=0.14, alpha=0.85, linewidths=0, rasterized=True, zorder=3)

        plot_contours(ax, cnt, lw=0.5, color="k")

        for zid, _, x0, x1, y0, y1 in zoom_by_sec.get(sec, []):
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.2, edgecolor="k", facecolor="none", zorder=15)
            ax.add_patch(rect)
            ax.text(x0 - 400, 0.5 * (y0 + y1), str(zid), fontsize=10, fontweight="bold", ha="right", va="center", zorder=16)

        ax.set_xlim(xmin - 800, xmax + 800)
        ax.set_ylim(ymax + 3500, ymin - 800)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(sec, fontsize=8.5, pad=3)
        sb_x = 0.5 * (xmin + xmax) - 5000.0
        add_scalebar(ax, sb_x, ymax + 2400, 10000.0, label="1 cm" if i == 0 else "", lw=2.0, fontsize=8, text_dy=-500)
        if i == 0:
            ax.text(-0.15, 1.16, "A", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")
        if i == 5:
            leg_h = [
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col_op, markersize=7, label="Oligo OPALIN"),
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col_pl, markersize=7, label="Oligo PLEKHG1"),
            ]
            ax.legend(handles=leg_h, loc="center left", bbox_to_anchor=(1.02, 0.62), frameon=False, fontsize=8.5, handletextpad=0.3)

    # Bottom block: 2 rows x 3 groups of 3 (merged, Oligo OPALIN, Oligo PLEKHG1)
    gs_bot = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[1], hspace=0.20, wspace=0.14)
    # Map zoom_id -> (row, col): 1:(0,0), 2:(1,0), 3:(0,1), 4:(1,1), 5:(0,2), 6:(1,2)
    z_grid_pos = {1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (1, 1), 5: (0, 2), 6: (1, 2)}

    zoom_metrics = {}
    for zid, sec, x0, x1, y0, y1 in ZOOM_SPECS:
        r, c = z_grid_pos[zid]
        gs_tri = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_bot[r, c], wspace=0.06)
        xy = xy_by_sec[sec]
        grp = grp_by_sec[sec]
        cnt = cnt_by_sec[sec]
        in_box = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        xy_b = xy[in_box]
        grp_b = grp[in_box]
        m_op = grp_b == "Oligo OPALIN"
        m_pl = grp_b == "Oligo PLEKHG1"
        zoom_metrics[f"zoom_{zid}"] = {
            "section": sec,
            "n_opalin": int(np.sum(m_op)),
            "n_plekhg1": int(np.sum(m_pl)),
            "plekhg1_share_pct": float(100.0 * np.sum(m_pl) / max(np.sum(m_op) + np.sum(m_pl), 1)),
        }

        for k, mode in enumerate(["merged", "Oligo OPALIN", "Oligo PLEKHG1"]):
            ax = fig.add_subplot(gs_tri[k])
            if mode in ("merged", "Oligo OPALIN"):
                ax.scatter(xy_b[m_op, 0], xy_b[m_op, 1], c=col_op, s=0.45, alpha=0.85, linewidths=0, rasterized=True, zorder=2)
            if mode in ("merged", "Oligo PLEKHG1"):
                ax.scatter(xy_b[m_pl, 0], xy_b[m_pl, 1], c=col_pl, s=0.45, alpha=0.85, linewidths=0, rasterized=True, zorder=3)
            plot_contours(ax, cnt, lw=0.55, color="k", xlim=(x0, x1), ylim=(y0, y1))
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("k")
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(mode, fontsize=8, pad=3)
            if k == 0:
                ax.text(-0.14, 0.96, str(zid), transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", va="top")
            if k == 2:
                add_scalebar(
                    ax,
                    x1 - 1250.0,
                    y1 - 320.0,
                    1000.0,
                    label="1 mm" if zid == 1 else "",
                    lw=1.8,
                    fontsize=7.5,
                    text_dy=-150.0,
                )

    fig.savefig(out_dir / "figs9a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "section_counts": counts_sec,
        "total_opalin": int(sum(v["Oligo OPALIN"] for v in counts_sec.values())),
        "total_plekhg1": int(sum(v["Oligo PLEKHG1"] for v in counts_sec.values())),
        "zoom_boxes": zoom_metrics,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
