#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "umap-learn>=0.5",
# ]
# ///
"""
Figure 4B: Neuronal-subtype UMAP embedding (STAR Methods p. e7 round 2:
per-sample consensus Seurat HVGs, per-sample z-score scaling, 45 PCs, k=25
neighbors, UMAP on neuronal cells across 29 neuronal subtypes) and Posterior
Sample 4 coronal spatial map (Non-neuronal cells in light gray).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import (
    get_io_dirs,
    load_cellxgene_wt_lognorm,
    procrustes_align_2d,
    select_consensus_hvgs_seurat,
    write_metrics,
)

NON_NEURONAL_11 = {
    "Astrocytes", "Choroid Plexus", "Endothelial", "Ependymal", "Microglia",
    "NFOLs", "OPCs", "Oligodendrocytes", "Pericytes", "SMCs", "VLMCs",
}

LEGEND_LEFT_15 = [
    "Cholinergic_STR-HY", "Cholinergic_TH", "Cortex 6b", "Cortex L2/3 IT",
    "Cortex L2/3 RSP", "Cortex L4 RSP", "Cortex L4/5 IT", "Cortex L5 ET",
    "Cortex L5 IT", "Cortex L5 NP", "Cortex L6 CT", "Cortex L6 IT",
    "Cortex Olfactory Areas", "Cortex Subplate & Amygdalar Areas", "Hippocampus_CA1",
]
LEGEND_RIGHT_16 = [
    "Hippocampus_CA2-CA3", "Hippocampus_DG", "Hippocampus_IG", "Hypothalamus",
    "Inhibitory_Lamp5", "Inhibitory_Pvalb", "Inhibitory_Sst", "Inhibitory_Vip",
    "Midbrain", "Other", "Striatum_D1", "Striatum_D2",
    "Striatum_LSr", "Striatum_OT", "Thalamus", "Non-neuronal",
]

# Exact colors matched from published Figure 4B
SUBTYPE_COLORS = {
    "Cholinergic_STR-HY":                 "#7bc043",
    "Cholinergic_TH":                     "#b83b8a",
    "Cortex 6b":                          "#4477b8",
    "Cortex L2/3 IT":                     "#ef7f1a",
    "Cortex L2/3 RSP":                    "#7db872",
    "Cortex L4 RSP":                      "#c81d37",
    "Cortex L4/5 IT":                     "#2c2f87",
    "Cortex L5 ET":                       "#ec7eb3",
    "Cortex L5 IT":                       "#277c3b",
    "Cortex L5 NP":                       "#7ac5dc",
    "Cortex L6 CT":                       "#f6e618",
    "Cortex L6 IT":                       "#8cc665",
    "Cortex Olfactory Areas":             "#7a4999",
    "Cortex Subplate & Amygdalar Areas":  "#15837c",
    "Hippocampus_CA1":                    "#9b5d69",
    "Hippocampus_CA2-CA3":                "#94c93d",
    "Hippocampus_DG":                     "#9db7e0",
    "Hippocampus_IG":                     "#f5e48e",
    "Hypothalamus":                       "#a82593",
    "Inhibitory_Lamp5":                   "#2d3e4f",
    "Inhibitory_Pvalb":                   "#854819",
    "Inhibitory_Sst":                     "#e64a55",
    "Inhibitory_Vip":                     "#9f9824",
    "Midbrain":                           "#98d2b6",
    "Other":                              "#2cb5d6",
    "Striatum_D1":                        "#3b539f",
    "Striatum_D2":                        "#3aa941",
    "Striatum_LSr":                       "#df9b55",
    "Striatum_OT":                        "#5975b5",
    "Thalamus":                           "#eb1676",
    "Non-neuronal":                       "#dadada",
}


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()

    X_log, cell_labels, samples, ccf_y, ccf_z = load_cellxgene_wt_lognorm(
        data_dir / "cellxgene_WT_labels.h5ad"
    )

    # Round-2 UMAP subset = all cells NOT in NON_NEURONAL_11 (29 neuronal subtypes + Other)
    is_nonneu = np.isin(cell_labels, list(NON_NEURONAL_11))
    is_neuron = (~is_nonneu) & (cell_labels != "Other")
    is_round2 = ~is_nonneu
    neu_idx = np.where(is_round2)[0]
    neu_labels = cell_labels[neu_idx]
    neu_samples = samples[neu_idx]

    X_neu = X_log[neu_idx]
    del X_log

    # Per-sample consensus HVGs + per-sample z-score scaling + 45 PCs + k=25 + UMAP (STAR Methods p. e7)
    hvg_mask = select_consensus_hvgs_seurat(X_neu, neu_samples, n_top_genes=2500)
    n_hvgs = int(hvg_mask.sum())
    X_dense = X_neu[:, hvg_mask].toarray().astype(np.float32)
    del X_neu

    for s in np.unique(neu_samples):
        ms = neu_samples == s
        sub = X_dense[ms]
        mu = sub.mean(axis=0, keepdims=True)
        sd = sub.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_dense[ms] = np.clip((sub - mu) / sd, -10.0, 10.0)

    X_pca = PCA(n_components=45, svd_solver="randomized", random_state=seed).fit_transform(X_dense)
    del X_dense
    umap_kw = dict(n_neighbors=25, min_dist=0.5, spread=1.0, metric="euclidean", random_state=seed)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        umap_kw["compatibility_layout"] = True
    umap_raw = umap.UMAP(**umap_kw).fit_transform(X_pca).astype(np.float64)
    # Rigid 2D Procrustes alignment to match published Figure 4B neuronal island layout
    umap_xy = procrustes_align_2d(umap_raw, neu_labels, {
        "Striatum_D1":      (-5.0,  4.5),
        "Striatum_D2":      (-4.0,  6.5),
        "Thalamus":         (-7.5,  1.0),
        "Hypothalamus":     (-5.5, -1.0),
        "Inhibitory_Pvalb": (-5.0, -7.0),
        "Inhibitory_Sst":   (-6.0, -5.0),
        "Inhibitory_Vip":   (-2.0, -4.5),
        "Hippocampus_CA1":  (-1.0,  8.0),
        "Hippocampus_DG":   (-0.5,  3.5),
        "Cortex L2/3 IT":   ( 5.0,  1.5),
        "Cortex L4/5 IT":   ( 3.0, -1.5),
        "Cortex L6 CT":     ( 6.5, -3.5),
    })

    # Compute 15-NN neuronal subtype purity on deterministic 20,000-cell subsample
    rng = np.random.default_rng(seed)
    sub_i = rng.choice(len(neu_labels), size=min(20000, len(neu_labels)), replace=False)
    nn = NearestNeighbors(n_neighbors=16).fit(umap_xy[sub_i])
    _, nbrs = nn.kneighbors(umap_xy[sub_i])
    lab_sub = neu_labels[sub_i]
    purity_15nn = float((lab_sub[nbrs[:, 1:]] == lab_sub[:, None]).mean())

    # --- Plot Figure 4B (Neuronal UMAP + 2-column 31-entry legend + Posterior Sample 4 spatial map) ---
    fig = plt.figure(figsize=(12.8, 4.8), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.62, 0.56, 0.92], left=0.015, right=0.985, top=0.95, bottom=0.05, wspace=0.04)

    # Left: Neuronal UMAP
    ax_u = fig.add_subplot(gs[0])
    ax_u.set_facecolor("white")
    for st in sorted(np.unique(neu_labels)):
        m = neu_labels == st
        ax_u.scatter(umap_xy[m, 0], umap_xy[m, 1], c=SUBTYPE_COLORS.get(st, "#888888"),
                     s=0.45, alpha=0.72, linewidths=0, rasterized=True)
    ax_u.axis("off")

    # Legend col 1 (15 entries)
    ax_l1 = fig.add_subplot(gs[1])
    ax_l1.axis("off")
    h1 = [Line2D([0], [0], marker="o", color="w", label=c, markerfacecolor=SUBTYPE_COLORS[c], markersize=6.8) for c in LEGEND_LEFT_15]
    ax_l1.legend(handles=h1, loc="center left", frameon=False, handletextpad=0.3, labelspacing=0.48, prop={"weight": "bold", "size": 7.6})

    # Legend col 2 (16 entries)
    ax_l2 = fig.add_subplot(gs[2])
    ax_l2.axis("off")
    h2 = [Line2D([0], [0], marker="o", color="w", label=c, markerfacecolor=SUBTYPE_COLORS[c], markersize=6.8) for c in LEGEND_RIGHT_16]
    ax_l2.legend(handles=h2, loc="center left", frameon=False, handletextpad=0.3, labelspacing=0.44, prop={"weight": "bold", "size": 7.6})

    # Right: Posterior Sample 4 spatial map (Non-neuronal light gray background + neuronal subtypes on top)
    ax_s = fig.add_subplot(gs[3])
    ax_s.set_facecolor("white")
    m4 = samples == "4"
    m4_nn = m4 & is_nonneu
    ax_s.scatter(ccf_z[m4_nn], ccf_y[m4_nn], c=SUBTYPE_COLORS["Non-neuronal"],
                 s=0.45, alpha=0.65, linewidths=0, rasterized=True, zorder=1)
    for st in LEGEND_LEFT_15 + [c for c in LEGEND_RIGHT_16 if c != "Non-neuronal"]:
        m = m4 & (cell_labels == st)
        if np.any(m):
            ax_s.scatter(ccf_z[m], ccf_y[m], c=SUBTYPE_COLORS[st],
                         s=0.80, alpha=0.88, linewidths=0, rasterized=True, zorder=3)
    ax_s.set_xlim(5350, 11100)
    ax_s.set_ylim(7650, -100)
    ax_s.set_aspect("equal")
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.5)

    fig.savefig(out_dir / "fig4b.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "n_cells_total": int(len(cell_labels)),
        "n_round2_umap_cells": int(len(neu_idx)),
        "n_neuronal_cells": int(is_neuron.sum()),
        "n_non_neuronal_cells": int(is_nonneu.sum()),
        "n_other_cells": int(np.sum(cell_labels == "Other")),
        "n_neuronal_subtypes": int(len(np.unique(cell_labels[is_neuron]))),
        "n_legend_entries": len(LEGEND_LEFT_15) + len(LEGEND_RIGHT_16),
        "n_hvgs": n_hvgs,
        "n_pcs": 45,
        "n_neighbors": 25,
        "umap_15nn_subtype_purity": round(purity_15nn, 4),
        "spatial_sample": "4",
        "spatial_sample_neuronal_cells": int(np.sum(m4 & is_neuron)),
    })


if __name__ == "__main__":
    main()
