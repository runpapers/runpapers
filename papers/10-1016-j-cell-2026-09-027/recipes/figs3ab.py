#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "harmonypy>=0.0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "umap-learn>=0.5.5",
# ]
# ///
"""Reproduce Figure S3A-B: Integrated UMAP of MERFISH+ and Stereo-seq colored by modality and 12 major classes."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import harmonypy as hm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import umap


TWELVE_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN GABA-Glut",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "M Dopa",
    "OPC-Oligo",
    "Vascular",
]

# Exact published Figure S3B palette (Scanpy tab20-style alphabetical class palette)
S3B_PALETTE = {
    "Astro-Epen": "#1f77b4",
    "CN CGE GABA": "#ff7f0e",
    "CN GABA-Glut": "#279e68",
    "CN LGE GABA": "#d62728",
    "CN MGE GABA": "#aa40fc",
    "Cx GABA": "#8c564b",
    "F M GABA": "#e377c2",
    "F M Glut": "#b5bd61",
    "Immune": "#17becf",
    "M Dopa": "#aec7e8",
    "OPC-Oligo": "#ffbb78",
    "Vascular": "#98df8a",
}


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    # 1. Annotate Stereo-seq #4 AP19 cells against Allen HMBA snRNA-seq across shared genes
    _, ss_cls, X_ss_all, shared_genes, _ = tc.annotate_stereoseq_classes_from_hmba(
        data_dir, ss_sample_key="d4_ap19", min_ngenes=138, allowed_classes=TWELVE_CLASSES
    )

    # 2. Load MERFISH+ #4 AP19 raw counts on the same shared genes and normalize_total(1e4)+log1p
    mf_all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    g_idx = np.array([mf_all_genes.index(g) for g in shared_genes], dtype=np.int64)
    mf_fp = data_dir / str(tc.MERFISH_BY_KEY["d4_ap19"]["filename"])
    with h5py.File(mf_fp, "r") as f:
        mf_cls_all = tc.read_h5_col(f["obs"], "Class")
        n_mf = len(mf_cls_all)
        n_sub = 30000
        mf_sel = rng.choice(n_mf, size=min(n_sub, n_mf), replace=False)
        mf_sel.sort()
        X_mf_raw = f["obsm"]["X_raw"][mf_sel][:, g_idx].astype(np.float64)
    rs = X_mf_raw.sum(axis=1, keepdims=True)
    nz = rs[:, 0] > 0
    X_mf_log = np.zeros_like(X_mf_raw)
    X_mf_log[nz] = np.log1p(X_mf_raw[nz] * (1e4 / rs[nz]))
    mf_cls = mf_cls_all[mf_sel]

    ss_sel = rng.choice(len(ss_cls), size=min(n_sub, len(ss_cls)), replace=False)
    ss_sel.sort()
    X_ss_log = X_ss_all[ss_sel].astype(np.float64)
    ss_cls_sub = ss_cls[ss_sel]

    # 3. Joint z-score per modality + PCA + Harmony integration (CPU deterministic substitute for scVI)
    X_mf_z = (X_mf_log - X_mf_log.mean(axis=0)) / np.maximum(X_mf_log.std(axis=0), 1e-6)
    X_ss_z = (X_ss_log - X_ss_log.mean(axis=0)) / np.maximum(X_ss_log.std(axis=0), 1e-6)
    X_joint = np.vstack([X_mf_z, X_ss_z])
    np.clip(X_joint, -10.0, 10.0, out=X_joint)

    modality = np.array(["MERFISH+"] * len(mf_cls) + ["Stereo-seq"] * len(ss_cls_sub), dtype=object)
    classes = np.concatenate([mf_cls, ss_cls_sub])

    pca = PCA(n_components=30, svd_solver="randomized", random_state=0)
    Z_pca = pca.fit_transform(X_joint)

    meta = pd.DataFrame({"modality": modality})
    ho = hm.run_harmony(Z_pca, meta, "modality", max_iter_harmony=20, random_state=0)
    Z_corr = ho.Z_corr
    if Z_corr.shape[0] != len(modality):
        Z_corr = Z_corr.T

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1)
    emb = reducer.fit_transform(Z_corr)

    # Quantitative integration diagnostics
    nn = NearestNeighbors(n_neighbors=16, n_jobs=1).fit(Z_corr)
    nbrs = nn.kneighbors(Z_corr, return_distance=False)[:, 1:]
    mod_bin = (modality == "Stereo-seq").astype(np.int32)
    cross_mod_frac = float(np.mean(mod_bin[nbrs] != mod_bin[:, None]))
    sil_idx = rng.choice(len(classes), size=min(10000, len(classes)), replace=False)
    sil_cls = float(silhouette_score(Z_corr[sil_idx], classes[sil_idx]))

    # Plot S3A (modality) and S3B (12 classes) side-by-side
    fig = plt.figure(figsize=(14.0, 5.6), dpi=300, facecolor="white")
    perm = rng.permutation(len(modality))

    # Panel S3A
    ax_a = fig.add_axes([0.03, 0.08, 0.36, 0.80])
    mod_colors = np.where(modality == "MERFISH+", "#1f77b4", "#ff7f0e")
    ax_a.scatter(emb[perm, 0], emb[perm, 1], c=mod_colors[perm], s=0.25, alpha=0.65, linewidths=0, rasterized=True)
    ax_a.set_aspect("equal", adjustable="datalim")
    ax_a.axis("off")
    ax_a.set_title("Stereo-seq / MERFISH+ integration", fontsize=13.5, loc="left", pad=8)
    fig.text(0.01, 0.96, "A", fontsize=17, fontweight="bold", va="top")

    ax_la = fig.add_axes([0.39, 0.35, 0.11, 0.25])
    ax_la.set_xlim(0, 10)
    ax_la.set_ylim(0, 3)
    ax_la.axis("off")
    for li, (mlbl, mcol) in enumerate([("MERFISH+", "#1f77b4"), ("Stereo-seq", "#ff7f0e")]):
        ax_la.scatter([1.2], [2.0 - li * 1.0], s=140, color=mcol)
        ax_la.text(2.6, 2.0 - li * 1.0, mlbl, va="center", ha="left", fontsize=11)

    # Panel S3B
    ax_b = fig.add_axes([0.52, 0.08, 0.33, 0.80])
    cls_colors = np.array([S3B_PALETTE.get(c, "#888888") for c in classes], dtype=object)
    ax_b.scatter(emb[perm, 0], emb[perm, 1], c=cls_colors[perm], s=0.25, alpha=0.70, linewidths=0, rasterized=True)
    ax_b.set_aspect("equal", adjustable="datalim")
    ax_b.axis("off")
    ax_b.set_title("Integrated cell types (Class level)", fontsize=13.5, loc="left", pad=8)
    fig.text(0.50, 0.96, "B", fontsize=17, fontweight="bold", va="top")

    ax_lb = fig.add_axes([0.855, 0.08, 0.14, 0.82])
    ax_lb.set_xlim(0, 10)
    ax_lb.set_ylim(0, 12.6)
    ax_lb.axis("off")
    for li, c in enumerate(TWELVE_CLASSES):
        y0 = 11.8 - li * 1.0
        ax_lb.scatter([1.0], [y0], s=110, color=S3B_PALETTE[c])
        ax_lb.text(2.2, y0, c, va="center", ha="left", fontsize=9.8)

    tc.save_figure(out_dir, "figs3ab", fig)

    metrics = {
        "n_classes": len(TWELVE_CLASSES),
        "n_shared_genes": len(shared_genes),
        "n_cells_merfish_integrated": int(len(mf_cls)),
        "n_cells_stereoseq_integrated": int(len(ss_cls_sub)),
        "integration_method": "Harmony_CPU_cleanroom_substitute_for_scVI",
        "cross_modality_knn15_mixing_frac": round(cross_mod_frac, 4),
        "class_silhouette_score": round(sil_cls, 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
