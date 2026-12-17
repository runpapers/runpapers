#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "scikit-learn>=1.4",
#   "umap-learn>=0.5",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 5A-B: Spatial neighborhood clustering schematic on #1, AP34 (5A)
and 14 global spatial modules across 4 human MERFISH+ sections (#3 AP18, #4 AP19, #4 AP26,
#1 AP34; 5B top row). Note: Figure 5B bottom row (hand-drawn Allen Human Brain Atlas
anatomical plates) is a non-computational reference illustration.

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
from scipy.spatial import cKDTree
import umap

from _track2_common import (
    CLUSTER_CMAP,
    FOUR_ZENODO_ORDER,
    MERFISH_SECTIONS,
    REGION_CMAP,
    add_scalebar,
    get_dirs,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

# Canonical 14 spatial modules in published Figure 5B legend order
MODULE_LEGEND_ORDER = [
    ("Caudate", ["Caudate"], "#00d0ff"),
    ("Putamen", ["Putamen"], "#f032e6"),
    ("NAc_core", ["NAC_core", "NAc_core"], "#bfff45"),
    ("NAc_shell", ["NAC_shell", "NAc_shell"], "#5d00ff"),
    ("GPi", ["GPi", "Gpi"], "#f86a04"),
    ("GPe", ["GPe", "Gpe"], "#0034f2"),
    ("IsCj", ["IsCj"], "#aaffc3"),
    ("BNST", ["BNST"], "#730520"),
    ("Thalamus", ["Thalamus"], "#808000"),
    ("White_matter", ["White_matter", "Internal_Capsule"], "#3cb44b"),
    ("Anterior_commissure", ["anterior_commissure", "Anterior_commissure"], "#be08f5"),
    ("Ependymal_zone", ["Ependymal_zone"], "#33bfaf"),
    ("Olfactory_area", ["whitematter(Olfactory area)", "Olfactory_area", "Olfactory area"], "#dcbeff"),
    ("Striatopallidal_fibers", ["GrayMatter_fibers", "striatopallidal_fibers", "Striatopallidal_fibers"], "#ffe119"),
]


def main() -> None:
    data_dir, out_dir = get_dirs()

    # Load 4 original sections (Dryad obs + contour-aligned spatial coordinates + Zenodo contours)
    csv_by_sec, xy_by_sec, cnt_by_sec = {}, {}, {}
    module_counts_all: dict[str, int] = {}

    for sec in FOUR_ZENODO_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=True)
        csv_by_sec[sec] = obs
        xy_by_sec[sec] = transform_xy(xy_raw, sec)
        cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
        vc = obs["GlobalSpatialModule_annotation"].astype(str).value_counts()
        for k, v in vc.items():
            module_counts_all[k] = module_counts_all.get(k, 0) + int(v)

    # -----------------------------------------------------------------------
    # Panel 5A computations on #1, AP34: real r=150 um neighborhood counts + UMAP
    # -----------------------------------------------------------------------
    df34 = csv_by_sec["#1, AP34"]
    xy34 = xy_by_sec["#1, AP34"]
    grp34 = df34["Group"].astype(str).to_numpy()
    mod34 = df34["GlobalSpatialModule_annotation"].astype(str).to_numpy()

    # Exact author zoom windows for #1, AP34 (1 mm = 5000 um box; 0.5 mm = 1000 um box)
    z1_x0, z1_x1, z1_y0, z1_y1 = 3000.0, 8000.0, 500.0, 5500.0
    z2_x0, z2_x1, z2_y0, z2_y1 = 5000.0, 6000.0, 3000.0, 4000.0

    # Real r = 150 um cell-type neighborhood count table for cells in zoom 2
    in_z1 = (xy34[:, 0] >= z1_x0 - 200) & (xy34[:, 0] <= z1_x1 + 200) & (xy34[:, 1] >= z1_y0 - 200) & (xy34[:, 1] <= z1_y1 + 200)
    xy_z1 = xy34[in_z1]
    grp_z1 = grp34[in_z1]
    tree_z1 = cKDTree(xy_z1)
    in_z2_local = (xy_z1[:, 0] >= z2_x0) & (xy_z1[:, 0] <= z2_x1) & (xy_z1[:, 1] >= z2_y0) & (xy_z1[:, 1] <= z2_y1)
    z2_indices = np.nonzero(in_z2_local)[0]
    table_cols = ["Oligo OPALIN", "STRd D2 Matrix MSN", "STRd D2 Striosome MSN"]
    sample_rows = []
    # Pick 8 deterministic cells in zoom 2 with non-trivial neighborhood counts
    for idx_i in z2_indices[:8]:
        nbrs = tree_z1.query_ball_point(xy_z1[idx_i], r=150.0)
        nbr_g = grp_z1[nbrs]
        sample_rows.append([float(np.sum(nbr_g == c)) for c in table_cols])

    # Compute real r=150 um spatial neighborhood UMAP on a deterministic 40,000-cell subsample of #1, AP34
    rng = np.random.default_rng(0)
    sub_idx = np.sort(rng.choice(len(xy34), size=min(40000, len(xy34)), replace=False))
    uniq_g = sorted(set(grp34))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    g_int_all = np.array([g_to_i[g] for g in grp34], dtype=np.int32)
    tree_full = cKDTree(xy34)
    nbr_lists = tree_full.query_ball_point(xy34[sub_idx], r=150.0)
    feat = np.zeros((len(sub_idx), len(uniq_g)), dtype=np.float32)
    for row_i, nlist in enumerate(nbr_lists):
        if nlist:
            cnts = np.bincount(g_int_all[nlist], minlength=len(uniq_g))
            feat[row_i] = cnts / float(len(nlist))
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, n_components=2, random_state=0, n_jobs=1)
    umap_xy = reducer.fit_transform(feat)
    umap_mod = mod34[sub_idx]

    # -----------------------------------------------------------------------
    # Render Figure 5A-B
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(16.5, 9.2), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.92, 1.15], hspace=0.22, left=0.03, right=0.84, top=0.95, bottom=0.05)

    # --- Row 0: Panel A ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_outer[0], width_ratios=[0.95, 0.85, 0.85, 1.35, 1.15], wspace=0.14)

    # 5A.1: #1, AP34 cell-type map
    ax_a1 = fig.add_subplot(gs_a[0])
    perm34 = rng.permutation(len(xy34))
    sub_plot = perm34[:220000]
    cols34 = np.array([CLUSTER_CMAP.get(g, "#cccccc") for g in grp34[sub_plot]])
    ax_a1.scatter(xy34[sub_plot, 0], xy34[sub_plot, 1], c=cols34, s=0.10, linewidths=0, rasterized=True)
    ax_a1.add_patch(patches.Rectangle((z1_x0, z1_y0), z1_x1 - z1_x0, z1_y1 - z1_y0, lw=1.6, ls="--", edgecolor="k", facecolor="none", zorder=10))
    xmin, ymin = xy34.min(axis=0)
    xmax, ymax = xy34.max(axis=0)
    ax_a1.set_xlim(xmin - 400, xmax + 400)
    ax_a1.set_ylim(ymax + 2800, ymin - 400)
    ax_a1.set_aspect("equal")
    ax_a1.axis("off")
    add_scalebar(ax_a1, xmax - 10500, ymax + 1800, 10000.0, label="1 cm", lw=2.0, fontsize=8.5, text_dy=-450)
    ax_a1.text(-0.22, 1.08, "A", transform=ax_a1.transAxes, fontsize=15, fontweight="bold", va="top")

    # 5A.2: 1 mm zoom (5000 um box) + mini cell-type legend below
    gs_a2 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_a[1], height_ratios=[1.25, 0.75], hspace=0.14)
    ax_a2 = fig.add_subplot(gs_a2[0])
    in_b1 = (xy34[:, 0] >= z1_x0) & (xy34[:, 0] <= z1_x1) & (xy34[:, 1] >= z1_y0) & (xy34[:, 1] <= z1_y1)
    cols_b1 = np.array([CLUSTER_CMAP.get(g, "#cccccc") for g in grp34[in_b1]])
    ax_a2.scatter(xy34[in_b1, 0], xy34[in_b1, 1], c=cols_b1, s=0.7, linewidths=0, rasterized=True)
    ax_a2.add_patch(patches.Rectangle((z2_x0, z2_y0), z2_x1 - z2_x0, z2_y1 - z2_y0, lw=1.5, ls="--", edgecolor="k", facecolor="none", zorder=10))
    ax_a2.set_xlim(z1_x0, z1_x1)
    ax_a2.set_ylim(z1_y1 + 550, z1_y0)
    ax_a2.set_aspect("equal")
    ax_a2.axis("off")
    add_scalebar(ax_a2, z1_x1 - 1100, z1_y1 + 320, 1000.0, label="1 mm", lw=1.8, fontsize=8, text_dy=-100)

    ax_a2_leg = fig.add_subplot(gs_a2[1])
    ax_a2_leg.axis("off")
    leg_left = [("OPC", "OPC"), ("ImOligo", "ImOligo"), ("Oligo OPALIN", "Oligo OPALIN"), ("Astrocyte", "Astrocyte"), ("ImAstro", "ImAstro")]
    leg_right = [
        ("STRd D1 Matrix", "STRd D1 Matrix MSN"),
        ("STRd D2 Matrix", "STRd D2 Matrix MSN"),
        ("STRd D2 Striosome", "STRd D2 Striosome MSN"),
        ("Pericyte", "Pericyte"),
        ("Endo", "Endo"),
    ]
    h_leg = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CLUSTER_CMAP[k], markersize=6, label=lbl) for lbl, k in leg_left + leg_right]
    ax_a2_leg.legend(handles=h_leg, ncol=2, loc="upper left", bbox_to_anchor=(-0.05, 1.05), frameon=False, fontsize=6.5, columnspacing=0.6, handletextpad=0.2)

    # 5A.3: 0.5 mm zoom (1000 um box) with r=150 um circles
    gs_a3 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_a[2], height_ratios=[1.25, 0.75], hspace=0.14)
    ax_a3 = fig.add_subplot(gs_a3[0])
    in_b2 = (xy34[:, 0] >= z2_x0) & (xy34[:, 0] <= z2_x1) & (xy34[:, 1] >= z2_y0) & (xy34[:, 1] <= z2_y1)
    cols_b2 = np.array([CLUSTER_CMAP.get(g, "#cccccc") for g in grp34[in_b2]])
    ax_a3.scatter(xy34[in_b2, 0], xy34[in_b2, 1], c=cols_b2, s=3.2, linewidths=0, rasterized=True)
    for cx, cy in ((5440.0, 3600.0), (5820.0, 3260.0)):
        ax_a3.add_patch(patches.Circle((cx, cy), radius=150.0, lw=1.0, edgecolor="k", facecolor="none", zorder=10))
        ax_a3.plot([cx, cx - 106.0], [cy, cy - 106.0], color="k", lw=0.9, zorder=10)
    ax_a3.set_xlim(z2_x0, z2_x1)
    ax_a3.set_ylim(z2_y1 + 120, z2_y0)
    ax_a3.set_aspect("equal")
    ax_a3.axis("off")
    add_scalebar(ax_a3, z2_x1 - 520, z2_y1 + 70, 500.0, label="0.5 mm", lw=1.8, fontsize=8, text_dy=-25)
    fig.add_subplot(gs_a3[1]).axis("off")

    # 5A.4: Neighborhood count matrix schematic (populated from real r=150 um counts)
    ax_a4 = fig.add_subplot(gs_a[3])
    ax_a4.axis("off")
    row_lbls = ["Cell i", "Cell i+1", "Cell i+2", "Cell i+3", "...", "Cell i+(n-3)", "Cell i+(n-2)", "Cell i+(n-1)", "Cell i+n"]
    header_cols = [CLUSTER_CMAP["Oligo OPALIN"], CLUSTER_CMAP["STRd D2 Matrix MSN"], CLUSTER_CMAP["STRd D2 Striosome MSN"], "#dddddd"]
    ax_a4.set_xlim(-0.2, 5.2)
    ax_a4.set_ylim(-0.5, 10.5)
    # Header color boxes
    for ci, col in enumerate(header_cols):
        ax_a4.add_patch(patches.Rectangle((1.25 + ci * 0.92, 8.7), 0.84, 0.85, facecolor=col, edgecolor="k", lw=0.8))
    ax_a4.text(1.25 + 3 * 0.92 + 0.42, 9.12, "...", ha="center", va="center", fontsize=9)
    # Data rows
    r_idx_map = [0, 1, 2, 3, None, 4, 5, 6, 7]
    for ri, rlbl in enumerate(row_lbls):
        y0 = 7.7 - ri * 0.88
        if rlbl == "...":
            for xmid in (0.6, 1.67, 2.59, 3.51, 4.43):
                ax_a4.text(xmid, y0 + 0.35, ":", ha="center", va="center", fontsize=11)
            continue
        ax_a4.add_patch(patches.Rectangle((0.0, y0), 1.15, 0.72, facecolor="white", edgecolor="k", lw=0.7))
        ax_a4.text(0.08, y0 + 0.36, rlbl, ha="left", va="center", fontsize=7.5)
        vals = sample_rows[r_idx_map[ri]]
        for ci, v in enumerate(vals):
            ax_a4.add_patch(patches.Rectangle((1.25 + ci * 0.92, y0), 0.84, 0.72, facecolor="white", edgecolor="k", lw=0.7))
            ax_a4.text(1.25 + ci * 0.92 + 0.42, y0 + 0.36, f"{v:.1f}", ha="center", va="center", fontsize=7.5)
        ax_a4.add_patch(patches.Rectangle((1.25 + 3 * 0.92, y0), 0.84, 0.72, facecolor="white", edgecolor="k", lw=0.7))
        ax_a4.text(1.25 + 3 * 0.92 + 0.42, y0 + 0.36, "...", ha="center", va="center", fontsize=8)
    ax_a4.annotate("", xy=(-0.06, 4.8), xytext=(-0.60, 4.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6), annotation_clip=False)
    ax_a4.annotate("", xy=(5.65, 4.8), xytext=(5.05, 4.8), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6), annotation_clip=False)

    # 5A.5: Real spatial-neighborhood UMAP colored by spatial module
    ax_a5 = fig.add_subplot(gs_a[4])
    ucols = np.array([REGION_CMAP.get(m, "#cccccc") for m in umap_mod])
    ax_a5.scatter(umap_xy[:, 0], umap_xy[:, 1], c=ucols, s=0.18, alpha=0.55, linewidths=0, rasterized=True)
    ax_a5.axis("off")
    ux0, ux1 = umap_xy[:, 0].min(), umap_xy[:, 0].max()
    uy0, uy1 = umap_xy[:, 1].min(), umap_xy[:, 1].max()
    ax_a5.annotate("", xy=(ux0 + 0.25 * (ux1 - ux0), uy0), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax_a5.annotate("", xy=(ux0, uy0 + 0.28 * (uy1 - uy0)), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax_a5.text(ux0 + 0.12 * (ux1 - ux0), uy0 - 0.06 * (uy1 - uy0), "UMAP1", ha="center", va="top", fontsize=7.5)
    ax_a5.text(ux0 - 0.05 * (ux1 - ux0), uy0 + 0.14 * (uy1 - uy0), "UMAP2", ha="right", va="center", rotation=90, fontsize=7.5)

    # --- Row 1: Panel B (Spatial modules - MERFISH+, 4 sections) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], width_ratios=[0.95, 1.0, 0.95, 1.15], wspace=0.06)
    b_axes = []
    for i, sec in enumerate(FOUR_ZENODO_ORDER):
        ax = fig.add_subplot(gs_b[i])
        b_axes.append(ax)
        xy = xy_by_sec[sec]
        mod = csv_by_sec[sec]["GlobalSpatialModule_annotation"].astype(str).to_numpy()
        cnt = cnt_by_sec[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        perm = rng.permutation(len(xy))
        sub = perm[:240000]
        mcols = np.array([REGION_CMAP.get(x, "#cccccc") for x in mod[sub]])
        ax.scatter(xy[sub, 0], xy[sub, 1], c=mcols, s=0.14, linewidths=0, rasterized=True, zorder=2)
        plot_contours(ax, cnt, lw=0.45, color="k")
        ax.set_xlim(xmin - 600, xmax + 600)
        ax.set_ylim(ymax + 3200, ymin - 800)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0.50, -0.02, sec, transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
        if i == 0:
            ax.text(-0.14, 1.08, "B", transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")
            # D/V/M/L anatomical compass
            cx, cy, rlen = 0.06, 0.85, 0.09
            ax.annotate("", xy=(cx, cy + rlen), xytext=(cx, cy - rlen), xycoords="axes fraction", arrowprops=dict(arrowstyle="<->", color="k", lw=1.0))
            ax.annotate("", xy=(cx + rlen, cy), xytext=(cx - rlen, cy), xycoords="axes fraction", arrowprops=dict(arrowstyle="<->", color="k", lw=1.0))
            ax.text(cx, cy + rlen + 0.02, "D", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
            ax.text(cx, cy - rlen - 0.02, "V", transform=ax.transAxes, ha="center", va="top", fontsize=8)
            ax.text(cx - rlen - 0.02, cy, "M", transform=ax.transAxes, ha="right", va="center", fontsize=8)
            ax.text(cx + rlen + 0.02, cy, "L", transform=ax.transAxes, ha="left", va="center", fontsize=8)
        if i == 3:
            add_scalebar(ax, xmax - 10200, ymax + 2200, 10000.0, label="1 cm", lw=2.0, fontsize=9, text_dy=-450)
            leg_h = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=7.5, label=lbl) for lbl, _, col in MODULE_LEGEND_ORDER]
            ax.legend(handles=leg_h, loc="center left", bbox_to_anchor=(1.03, 0.48), frameon=False, fontsize=9, handletextpad=0.35)

    fig.text(0.32, b_axes[0].get_position().y1 + 0.02, "Spatial modules - MERFISH+", ha="center", va="bottom", fontsize=12.5)

    fig.savefig(out_dir / "fig5ab.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_sections_fig5b": 4,
        "n_spatial_modules": 14,
        "fig5a_ap34_n_cells": int(len(df34)),
        "fig5a_umap_subsample_n": int(len(sub_idx)),
        "fig5b_module_cell_counts": module_counts_all,
        "fig5b_bottom_ahba_plates": "not_reproduced_anatomical_illustration",
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
