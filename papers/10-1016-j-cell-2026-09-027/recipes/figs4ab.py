#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure S4A-B: Enlarged 60-cell-type UMAP (641,405 cells) and 36x36 Subclass correlation matrix."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc
from fig2b import SUBCLASS_ORDER_PREPRINT, compute_merfish_subclass_means_1e4

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def resolve_nonoverlapping_labels(
    anchors: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    box_w_frac: float = 0.028,
    box_h_frac: float = 0.036,
    n_iter: int = 500,
) -> np.ndarray:
    """Deterministic repulsive bounding-box solver so all 58 UMAP cluster numbers have zero overlap."""
    n = len(anchors)
    dx = xlim[1] - xlim[0]
    dy = ylim[1] - ylim[0]
    bw = box_w_frac * dx
    bh = box_h_frac * dy

    # Tiny deterministic radial jitter breaks exact ties without randomness
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pos = anchors.astype(np.float64).copy()
    pos[:, 0] += 1e-4 * dx * np.cos(angles)
    pos[:, 1] += 1e-4 * dy * np.sin(angles)

    x_lo, x_hi = xlim[0] - 0.04 * dx, xlim[1] + 0.08 * dx
    y_lo, y_hi = ylim[0] - 0.03 * dy, ylim[1] + 0.05 * dy

    for it in range(n_iter):
        step = np.zeros_like(pos)
        overlapped = np.zeros(n, dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                vx = pos[i, 0] - pos[j, 0]
                vy = pos[i, 1] - pos[j, 1]
                ox = bw - abs(vx)
                oy = bh - abs(vy)
                if ox > 0.0 and oy > 0.0:
                    overlapped[i] = True
                    overlapped[j] = True
                    # Push along normalized minimum-penetration direction with gentle radial component
                    sx = 1.0 if vx >= 0.0 else -1.0
                    sy = 1.0 if vy >= 0.0 else -1.0
                    if ox / bw < oy / bh:
                        push_x = 0.55 * ox * sx
                        push_y = 0.12 * oy * sy
                    else:
                        push_x = 0.12 * ox * sx
                        push_y = 0.55 * oy * sy
                    step[i, 0] += push_x
                    step[i, 1] += push_y
                    step[j, 0] -= push_x
                    step[j, 1] -= push_y

        # Gentle anchor spring keeps labels compactly around their cluster when free
        if it < n_iter - 80:
            pull = np.where(overlapped[:, None], 0.015, 0.04)
            step += pull * (anchors - pos)

        pos += 0.65 * step
        pos[:, 0] = np.clip(pos[:, 0], x_lo, x_hi)
        pos[:, 1] = np.clip(pos[:, 1], y_lo, y_hi)

        if not np.any(overlapped) and it > 60:
            break

    return pos


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    # Panel S4A: Donor #4 AP19 UMAP with numbered 0-59 cell-type legend
    d = tc.load_merfish_obs(data_dir, "d4_ap19", ["Group"], need_umap=True)
    umap = d["X_umap"]
    groups = d["Group"]
    n_cells = int(len(groups))

    present_set = set(groups.tolist())
    present_sorted = sorted(present_set)  # 58 present types in 2025 preprint alphabetical order
    absent_sorted = sorted(set(tc.CLUSTER_CMAP.keys()) - present_set)  # GPi Shell, SN GATA3-PVALB GABA
    # Match exact Figure S4A numbering: 58 = SN GATA3-PVALB GABA, 59 = GPi Shell GABA-Glut
    if "SN GATA3-PVALB GABA" in absent_sorted and "GPi Shell" in absent_sorted:
        absent_ordered = ["SN GATA3-PVALB GABA", "GPi Shell"]
    else:
        absent_ordered = absent_sorted
    ordered_60 = present_sorted + absent_ordered

    # Panel S4B: 36x36 Subclass correlation matrix
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    sn_means, _, matched = tc.compute_hmba_snrna_means_log1p_1e4(
        data_dir, all_genes, level="Subclass"
    )
    sn_means.index = [tc.FINAL_TO_PREPRINT_SUBCLASS.get(s, s) for s in sn_means.index]
    sn_means = sn_means.groupby(level=0).mean()
    mf_means = compute_merfish_subclass_means_1e4(
        data_dir, matched, all_genes, [str(s["key"]) for s in tc.MERFISH_SAMPLES]
    )
    present_sub = [s for s in SUBCLASS_ORDER_PREPRINT if s in sn_means.index and s in mf_means.index]
    X_mf = mf_means.loc[present_sub].to_numpy(dtype=np.float64)
    X_sn = sn_means.loc[present_sub].to_numpy(dtype=np.float64)
    X_mf_c = X_mf - X_mf.mean(axis=1, keepdims=True)
    X_sn_c = X_sn - X_sn.mean(axis=1, keepdims=True)
    corr = (X_mf_c @ X_sn_c.T) / np.maximum(
        np.linalg.norm(X_mf_c, axis=1, keepdims=True) @ np.linalg.norm(X_sn_c, axis=1, keepdims=True).T,
        1e-12,
    )
    disp_sub = [tc.PREPRINT_TO_FINAL_SUBCLASS.get(s, s) for s in present_sub]
    corr_df = pd.DataFrame(corr, index=disp_sub, columns=disp_sub)

    # Combined 2-row figure (S4A on top with 3-column numbered legend, S4B below)
    fig = plt.figure(figsize=(11.5, 17.8), dpi=300, facecolor="white")

    # S4A UMAP
    ax_u = fig.add_axes([0.05, 0.67, 0.88, 0.29])
    colors = np.array([tc.CLUSTER_CMAP.get(g, "#888888") for g in groups], dtype=object)
    perm = rng.permutation(n_cells)
    ax_u.scatter(umap[perm, 0], umap[perm, 1], c=colors[perm], s=0.14, alpha=0.85, linewidths=0, rasterized=True)
    ax_u.set_aspect("equal", adjustable="datalim")

    # Compute cluster medians and solve deterministic non-overlapping label positions
    anchor_list = []
    label_nums = []
    for idx_num, raw_g in enumerate(present_sorted):
        m = groups == raw_g
        if int(m.sum()) > 0:
            cx, cy = np.median(umap[m], axis=0)
            anchor_list.append([cx, cy])
            label_nums.append(idx_num)
    anchors = np.asarray(anchor_list, dtype=np.float64)
    xmin, xmax = ax_u.get_xlim()
    ymin, ymax = ax_u.get_ylim()
    dx, dy = xmax - xmin, ymax - ymin
    # Expand axis limits slightly to accommodate outward-repelled interneuron labels with zero clipping
    ax_u.set_xlim(xmin - 0.06 * dx, xmax + 0.10 * dx)
    ax_u.set_ylim(ymin - 0.05 * dy, ymax + 0.07 * dy)
    solved_pos = resolve_nonoverlapping_labels(
        anchors, (xmin, xmax), (ymin, ymax), box_w_frac=0.029, box_h_frac=0.038, n_iter=600
    )
    disp_thresh = 0.022 * max(dx, dy)
    for (cx, cy), (lx, ly), idx_num in zip(anchors, solved_pos, label_nums):
        dist = float(np.hypot(lx - cx, ly - cy))
        if dist > disp_thresh:
            ax_u.plot([cx, lx], [cy, ly], color="#555555", lw=0.45, alpha=0.75, zorder=4)
        txt = ax_u.text(
            lx,
            ly,
            str(idx_num),
            fontsize=6.5,
            ha="center",
            va="center",
            color="k",
            fontweight="semibold",
            zorder=6,
        )
        txt.set_path_effects([pe.withStroke(linewidth=1.6, foreground="white")])

    ax_u.axis("off")
    ax_u.set_title(f"MERFISH clustering of {n_cells:,} cells", fontsize=14, loc="left", pad=6)
    fig.text(0.015, 0.985, "A", fontsize=17, fontweight="bold", va="top")

    # UMAP arrows
    xmin, xmax = ax_u.get_xlim()
    ymin, ymax = ax_u.get_ylim()
    dx, dy = xmax - xmin, ymax - ymin
    x0, y0 = xmin + 0.02 * dx, ymin + 0.03 * dy
    ax_u.annotate("", xy=(x0 + 0.12 * dx, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax_u.annotate("", xy=(x0, y0 + 0.15 * dy), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax_u.text(x0 + 0.06 * dx, y0 - 0.03 * dy, "UMAP1", ha="center", va="top", fontsize=8.5)
    ax_u.text(x0 - 0.02 * dx, y0 + 0.075 * dy, "UMAP2", ha="right", va="center", rotation=90, fontsize=8.5)

    # S4A 3-column 60-cell-type legend
    ax_leg = fig.add_axes([0.04, 0.44, 0.92, 0.22])
    ax_leg.set_xlim(0, 30)
    ax_leg.set_ylim(0, 21.5)
    ax_leg.axis("off")
    ax_leg.text(0.0, 20.8, "60 cell types", fontsize=12.5, va="center", ha="left")
    for idx_num, raw_g in enumerate(ordered_60):
        col_i = idx_num // 20
        row_i = idx_num % 20
        cx = col_i * 10.2 + 0.5
        cy = 19.4 - row_i * 0.95
        ax_leg.scatter([cx], [cy], s=60, color=tc.CLUSTER_CMAP[raw_g], edgecolors="none")
        tag = f"{idx_num} - {tc.to_final_group(raw_g)}"
        if idx_num >= len(present_sorted):
            tag += " (not shown)"
        ax_leg.text(cx + 0.5, cy, tag, fontsize=7.6, va="center", ha="left")

    # S4B correlation matrix
    fig.text(0.015, 0.425, "B", fontsize=17, fontweight="bold", va="top")
    ax_b = fig.add_axes([0.20, 0.09, 0.66, 0.32])
    sns.heatmap(
        corr_df,
        cmap="RdBu_r",
        vmin=0.0,
        vmax=0.7,
        linewidths=0.4,
        linecolor="white",
        square=True,
        xticklabels=disp_sub,
        yticklabels=disp_sub,
        cbar_kws={"label": "Pearson correlation coefficient", "shrink": 0.92},
        ax=ax_b,
    )
    ax_b.set_xlabel("Cell types (snRNA-seq)", fontsize=12, labelpad=6)
    ax_b.set_ylabel("Cell types (MERFISH+)", fontsize=12, labelpad=6)
    ax_b.tick_params(axis="x", labelsize=7.5, rotation=90)
    ax_b.tick_params(axis="y", labelsize=7.5, rotation=0)

    tc.save_figure(out_dir, "figs4ab", fig)

    diag = np.diag(corr)
    metrics = {
        "figs4a_n_cells": n_cells,
        "figs4a_n_cell_types_total": len(ordered_60),
        "figs4a_n_cell_types_present": len(present_sorted),
        "figs4a_not_shown_types": [f"{len(present_sorted) + i} - {tc.to_final_group(g)}" for i, g in enumerate(absent_ordered)],
        "figs4b_n_subclasses": len(present_sub),
        "figs4b_n_shared_genes": len(matched),
        "figs4b_colorbar_vmin": 0.0,
        "figs4b_colorbar_vmax": 0.7,
        "figs4b_median_diagonal_r": round(float(np.median(diag)), 4),
        "figs4b_mean_diagonal_r": round(float(np.mean(diag)), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
