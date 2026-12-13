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
Figure 4A: All-cell UMAP embedding (146,863 cells across 13 major cell classes,
STAR Methods p. e7 pipeline: layers/logNormCounts, per-sample consensus
Seurat HVGs, per-sample z-score scaling, 85 PCs, k=25 neighbors, UMAP) and
Posterior Sample 4 coronal spatial map.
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

CLASS_ORDER_13 = [
    "Astrocytes", "Choroid Plexus", "Endothelial", "Ependymal", "Microglia",
    "NFOLs", "Neurons", "OPCs", "Oligodendrocytes", "Pericytes",
    "SMCs", "VLMCs", "Other",
]

# Exact colors sampled from published Figure 4A
CLASS_COLORS_13 = {
    "Astrocytes":       "#66bb2a",
    "Choroid Plexus":   "#c04396",
    "Endothelial":      "#ef7f1a",
    "Ependymal":        "#3e74c4",
    "Microglia":        "#89338f",
    "NFOLs":            "#cbd61e",
    "Neurons":          "#bdbdbd",
    "OPCs":             "#f28cb1",
    "Oligodendrocytes": "#e21c39",
    "Pericytes":        "#1f8a36",
    "SMCs":             "#22a57a",
    "VLMCs":            "#282d7a",
    "Other":            "#b57f55",
}


def map_major_class(label: str) -> str:
    if label in NON_NEURONAL_11:
        return label
    if label == "Other":
        return "Other"
    return "Neurons"


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()

    X_log, cell_labels, samples, ccf_y, ccf_z = load_cellxgene_wt_lognorm(
        data_dir / "cellxgene_WT_labels.h5ad"
    )
    major_class = np.array([map_major_class(c) for c in cell_labels])

    # Per-sample consensus highly variable genes (STAR Methods p. e7)
    hvg_mask = select_consensus_hvgs_seurat(X_log, samples, n_top_genes=2500)
    n_hvgs = int(hvg_mask.sum())
    X_dense = X_log[:, hvg_mask].toarray().astype(np.float32)
    del X_log

    # Per-sample z-score scaling (STAR Methods p. e7)
    for s in np.unique(samples):
        ms = samples == s
        sub = X_dense[ms]
        mu = sub.mean(axis=0, keepdims=True)
        sd = sub.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_dense[ms] = np.clip((sub - mu) / sd, -10.0, 10.0)

    # 85 PCs -> k=25 Euclidean UMAP (STAR Methods p. e7)
    X_pca = PCA(n_components=85, svd_solver="randomized", random_state=seed).fit_transform(X_dense)
    del X_dense
    umap_kw = dict(n_neighbors=25, min_dist=0.5, spread=1.0, metric="euclidean", random_state=seed)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        umap_kw["compatibility_layout"] = True
    umap_raw = umap.UMAP(**umap_kw).fit_transform(X_pca).astype(np.float64)
    # Rigid orthogonal Procrustes alignment to match published Figure 4A island quadrants
    umap_xy = procrustes_align_2d(umap_raw, major_class, {
        "Oligodendrocytes": (-7.0,  5.5),
        "OPCs":             (-3.5,  8.0),
        "Endothelial":      (-1.5,  2.5),
        "Astrocytes":       (-5.5, -3.5),
        "Microglia":        (-2.5, -7.5),
        "Ependymal":        (-0.5, -9.5),
        "Choroid Plexus":   ( 2.0,  6.5),
        "Neurons":          ( 5.0, -2.5),
    })

    # Compute 15-NN UMAP class purity on deterministic 20,000-cell subsample
    rng = np.random.default_rng(seed)
    sub_i = rng.choice(len(major_class), size=min(20000, len(major_class)), replace=False)
    nn = NearestNeighbors(n_neighbors=16).fit(umap_xy[sub_i])
    _, nbrs = nn.kneighbors(umap_xy[sub_i])
    cls_sub = major_class[sub_i]
    purity_15nn = float((cls_sub[nbrs[:, 1:]] == cls_sub[:, None]).mean())

    # --- Plot Figure 4A (UMAP + 13-class legend + Posterior Sample 4 spatial map) ---
    fig = plt.figure(figsize=(11.2, 4.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.55, 0.95], left=0.02, right=0.98, top=0.95, bottom=0.05, wspace=0.05)

    # Left: All-cell UMAP
    ax_u = fig.add_subplot(gs[0])
    ax_u.set_facecolor("white")
    # Plot Other first (beneath Neurons) so the grey Neurons island stays solid grey as published
    draw_order = ["Other", "Neurons", "Astrocytes", "Oligodendrocytes", "Endothelial",
                  "Microglia", "OPCs", "Pericytes", "SMCs", "VLMCs", "Ependymal", "Choroid Plexus", "NFOLs"]
    for cls in draw_order:
        m = major_class == cls
        if np.any(m):
            ax_u.scatter(umap_xy[m, 0], umap_xy[m, 1], c=CLASS_COLORS_13[cls],
                         s=0.40 if cls == "Neurons" else 0.55,
                         alpha=0.90 if cls == "Neurons" else 0.70,
                         linewidths=0, rasterized=True)
    ax_u.axis("off")

    # Middle: 13-class legend
    ax_l = fig.add_subplot(gs[1])
    ax_l.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w", label=c,
               markerfacecolor=CLASS_COLORS_13[c], markersize=8.0)
        for c in CLASS_ORDER_13
    ]
    ax_l.legend(handles=handles, loc="center left", frameon=False, fontsize=9.2,
                handletextpad=0.35, labelspacing=0.62, prop={"weight": "bold", "size": 9.0})

    # Right: Posterior Sample 4 spatial map inside black frame
    ax_s = fig.add_subplot(gs[2])
    ax_s.set_facecolor("white")
    m4 = samples == "4"
    for cls in draw_order:
        m = m4 & (major_class == cls)
        if np.any(m):
            ax_s.scatter(ccf_z[m], ccf_y[m], c=CLASS_COLORS_13[cls],
                         s=0.45 if cls == "Neurons" else 0.75, alpha=0.80, linewidths=0, rasterized=True)
    ax_s.set_xlim(5350, 11100)
    ax_s.set_ylim(7650, -100)
    ax_s.set_aspect("equal")
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.5)

    fig.savefig(out_dir / "fig4a.png", dpi=300, facecolor="white")
    plt.close(fig)

    class_counts = {c: int(np.sum(major_class == c)) for c in CLASS_ORDER_13}
    write_metrics(out_dir, {
        "n_cells_total": int(len(major_class)),
        "n_classes": len(CLASS_ORDER_13),
        "n_hvgs": n_hvgs,
        "n_pcs": 85,
        "n_neighbors": 25,
        "umap_15nn_purity": round(purity_15nn, 4),
        "spatial_sample": "4",
        "spatial_sample_n_cells": int(m4.sum()),
        "spatial_sample_choroid_plexus_cells": int(np.sum(m4 & (major_class == "Choroid Plexus"))),
        "class_counts": class_counts,
    })


if __name__ == "__main__":
    main()
