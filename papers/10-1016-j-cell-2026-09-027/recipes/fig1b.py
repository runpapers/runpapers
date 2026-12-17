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
#   "scipy>=1.12",
#   "umap-learn>=0.5.5",
# ]
# ///
"""Reproduce Figure 1B: Donor #4 AP19 Stereo-seq spatial map and UMAP (~0.29M cells, 10 classes)."""

from __future__ import annotations

import os
for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
import umap


TEN_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "OPC-Oligo",
    "Vascular",
]

LEGEND_DISPLAY = {
    "Astro-Epen": "Astro-Epen",
    "CN CGE GABA": "CN CGE GABA",
    "CN LGE GABA": "CN LGE GABA",
    "CN MGE GABA": "CN MGE GABA",
    "Cx GABA": "Cx GABA",
    "F M GABA": "FM GABA",
    "F M Glut": "FM Glut",
    "Immune": "Immune",
    "OPC-Oligo": "OPC Oligo",
    "Vascular": "Vascular",
}


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    # Dryad Donor3_AP19_Stereoseq_adata.h5ad is verified Donor #4 (Case 2724) AP19 (913,599 cells).
    # Select NGenes >= 138 (~0.29M high-complexity cells) and map to the 10 HMBA major classes.
    keep_idx, pred_cls, X_log1p, shared_genes, _ = tc.annotate_stereoseq_classes_from_hmba(
        data_dir, ss_sample_key="d4_ap19", min_ngenes=138, allowed_classes=TEN_CLASSES
    )
    ss_fp = data_dir / str(tc.STEREOSEQ_BY_KEY["d4_ap19"]["filename"])
    with h5py.File(ss_fp, "r") as f:
        n_total = len(f["obs"]["_index"])
        xy_all = f["obsm"]["spatial"][:].astype(np.float64)
        sm_all = tc.read_h5_col(f["obs"], "SpatialModule_annotation")
    tissue_mask_all = tc.stereoseq_ap19_tissue_mask(data_dir, xy_all, sm_all)
    in_tissue = tissue_mask_all[keep_idx]
    xy_k = xy_all[keep_idx][in_tissue]
    pred_cls_crop = pred_cls[in_tissue]
    n_kept = len(keep_idx)
    n_kept_crop = int(in_tissue.sum())

    # Deterministic whole-transcriptome top-2,000 HVG PCA + Euclidean UMAP following STAR Methods
    # ("Clustering and annotation": n_neighbors=15, min_dist=0.1, single-threaded for cross-CPU determinism).
    crop_global_idx = keep_idx[in_tissue]
    n_umap = min(50000, n_kept_crop)
    u_local_sel = np.sort(rng.choice(n_kept_crop, size=n_umap, replace=False))
    u_global_sel = crop_global_idx[u_local_sel]

    with h5py.File(ss_fp, "r") as f:
        n_genes_total = len(tc.read_h5_col(f["var"], "Gene"))
        grp = f["layers"]["log1p_count"]
        indptr = grp["indptr"][:]
        indices_ds = grp["indices"]
        data_ds = grp["data"]

        # Stream contiguous 40,000-row blocks to extract CSR submatrix for u_global_sel
        row_chunks = []
        col_chunks = []
        dat_chunks = []
        g_to_local = {int(g): li for li, g in enumerate(u_global_sel)}
        for b0 in range(0, n_total, 40000):
            b1 = min(n_total, b0 + 40000)
            i0 = int(np.searchsorted(u_global_sel, b0, side="left"))
            i1 = int(np.searchsorted(u_global_sel, b1, side="left"))
            if i0 == i1:
                continue
            r_blk = u_global_sel[i0:i1]
            p_min = int(indptr[r_blk[0]])
            p_max = int(indptr[r_blk[-1] + 1])
            idx_blk = indices_ds[p_min:p_max]
            dat_blk = data_ds[p_min:p_max]
            for orig_r in r_blk:
                a = int(indptr[orig_r]) - p_min
                b = int(indptr[orig_r + 1]) - p_min
                if a == b:
                    continue
                li = g_to_local[int(orig_r)]
                row_chunks.append(np.full(b - a, li, dtype=np.int32))
                col_chunks.append(idx_blk[a:b].astype(np.int32))
                dat_chunks.append(dat_blk[a:b].astype(np.float32))

    X_csr = sparse.csr_matrix(
        (np.concatenate(dat_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
        shape=(n_umap, n_genes_total),
        dtype=np.float32,
    )
    del row_chunks, col_chunks, dat_chunks

    # Select top 2,000 highly variable genes across all 72,143 Stereo-seq genes (normalized dispersion)
    n_f = float(n_umap)
    g_nnz = np.diff(X_csr.tocsc().indptr)
    g_mean = np.asarray(X_csr.sum(axis=0)).ravel().astype(np.float64) / n_f
    g_sq = np.asarray(X_csr.multiply(X_csr).sum(axis=0)).ravel().astype(np.float64) / n_f
    g_var = np.maximum(g_sq - g_mean * g_mean, 0.0)
    disp = np.where(g_nnz >= 30, g_var / np.maximum(g_mean, 1e-6), -1.0)
    hvg_idx = np.argsort(-disp, kind="mergesort")[:2000]
    hvg_idx = np.sort(hvg_idx)

    X_hvg = X_csr[:, hvg_idx].toarray().astype(np.float64)
    del X_csr
    mu = X_hvg.mean(axis=0, keepdims=True)
    sd = X_hvg.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    X_hvg = np.clip((X_hvg - mu) / sd, -10.0, 10.0)

    # Exact deterministic 30-PC eigendecomposition via 2,000x2,000 covariance matrix + deterministic sign flip
    cov = (X_hvg.T @ X_hvg) / max(n_umap - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    top_v = eigvecs[:, -30:][:, ::-1]
    for j in range(top_v.shape[1]):
        k_max = int(np.argmax(np.abs(top_v[:, j])))
        if top_v[k_max, j] < 0:
            top_v[:, j] = -top_v[:, j]
    X_pcs = X_hvg @ top_v
    del X_hvg

    init_xy = (
        X_pcs[:, :2] / np.maximum(X_pcs[:, :2].std(axis=0, keepdims=True), 1e-8) * 1e-4
    ).astype(np.float32)
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        init=init_xy,
        random_state=0,
        n_jobs=1,
    )
    emb = reducer.fit_transform(X_pcs)

    fig = plt.figure(figsize=(13.2, 4.8), dpi=300, facecolor="white")

    # Left: Stereo-seq spatial map (Cell 31: rot 0, invert_yaxis, dashed box (10500, 15000, 20000, 7000))
    ax_s = fig.add_axes([0.032, 0.12, 0.43, 0.74])
    dominate = ["Astro-Epen", "OPC-Oligo", "CN LGE GABA"]
    minor = [c for c in TEN_CLASSES if c not in dominate]

    m_minor = np.isin(pred_cls_crop, minor)
    col_minor = np.array([tc.CLASS_CMAP[c] for c in pred_cls_crop[m_minor]], dtype=object)
    pm = rng.permutation(len(col_minor))
    ax_s.scatter(xy_k[m_minor][pm, 0], xy_k[m_minor][pm, 1], c=col_minor[pm], s=0.35, linewidths=0, rasterized=True, zorder=2)

    m_dom = np.isin(pred_cls_crop, dominate)
    col_dom = np.array([tc.CLASS_CMAP[c] for c in pred_cls_crop[m_dom]], dtype=object)
    pd_perm = rng.permutation(len(col_dom))
    ax_s.scatter(xy_k[m_dom][pd_perm, 0], xy_k[m_dom][pd_perm, 1], c=col_dom[pd_perm], s=0.18, alpha=0.85, linewidths=0, rasterized=True, zorder=3)

    # Exact zoom rectangle from StereoSeq_MERFISH_mutliscale_spatialmap_mainFig1.ipynb Cell 31
    rect = patches.Rectangle((10500.0, 15000.0), 20000.0, 7000.0, fill=False, edgecolor="k", ls="--", lw=1.8, zorder=6)
    ax_s.add_patch(rect)

    xmin, ymin = xy_k.min(axis=0)
    xmax, ymax = xy_k.max(axis=0)
    # Stereo-seq bin1 pixel = 0.5 um, so 1 cm = 20,000 units (matches Cell 31 scalebar width=20000)
    sb_x = xmax - 21000.0
    sb_y = ymax + 2500.0
    ax_s.plot([sb_x, sb_x + 20000.0], [sb_y, sb_y], color="k", lw=2.4, zorder=8)
    ax_s.text(sb_x + 10000.0, sb_y - 600.0, "1 cm", ha="center", va="bottom", fontsize=11)

    ax_s.set_xlim(xmin - 800, xmax + 800)
    ax_s.set_ylim(ymax + 4500, ymin - 800)
    ax_s.set_aspect("equal", adjustable="box")
    ax_s.axis("off")
    fig.text(0.008, 0.94, "B", fontsize=17, fontweight="bold", va="top")
    fig.text(0.044, 0.94, "Stereo-seq", fontsize=16, va="top", ha="left")

    # Middle: Stereo-seq UMAP
    ax_u = fig.add_axes([0.47, 0.08, 0.34, 0.78])
    u_cls = pred_cls_crop[u_local_sel]
    u_cols = np.array([tc.CLASS_CMAP[c] for c in u_cls], dtype=object)
    pu = rng.permutation(len(u_cols))
    ax_u.scatter(emb[pu, 0], emb[pu, 1], c=u_cols[pu], s=0.35, alpha=0.80, linewidths=0, rasterized=True)
    ax_u.set_aspect("equal", adjustable="datalim")
    ax_u.axis("off")
    ax_u.set_title(f"Stereo-seq clustering of {n_kept / 1e6:.2f} Million cells", fontsize=13.5, pad=6)

    uxmin, uxmax = ax_u.get_xlim()
    uymin, uymax = ax_u.get_ylim()
    udx, udy = uxmax - uxmin, uymax - uymin
    ux0, uy0 = uxmin + 0.04 * udx, uymin + 0.04 * udy
    ax_u.annotate("", xy=(ux0 + 0.22 * udx, uy0), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3))
    ax_u.annotate("", xy=(ux0, uy0 + 0.22 * udy), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.3))
    ax_u.text(ux0 + 0.11 * udx, uy0 - 0.03 * udy, "UMAP1", ha="center", va="top", fontsize=9)
    ax_u.text(ux0 - 0.03 * udx, uy0 + 0.11 * udy, "UMAP2", ha="right", va="center", rotation=90, fontsize=9)

    # Right: 10-class legend
    ax_l = fig.add_axes([0.82, 0.10, 0.17, 0.76])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10.5)
    ax_l.axis("off")
    for i, c in enumerate(TEN_CLASSES):
        y0 = 9.6 - i * 0.98
        ax_l.scatter([1.0], [y0], s=130, color=tc.CLASS_CMAP[c], edgecolors="none")
        ax_l.text(2.2, y0, LEGEND_DISPLAY[c], ha="left", va="center", fontsize=10.5)

    tc.save_figure(out_dir, "fig1b", fig)

    # Deterministic non-circular UMAP island/cluster separation geometry checks
    from scipy.spatial import cKDTree
    u_tree = cKDTree(emb)
    _, u_nn = u_tree.query(emb, k=16, workers=1)
    u_nbr_cls = u_cls[u_nn[:, 1:]]
    u_same = (u_nbr_cls == u_cls[:, None]).mean(axis=1)
    astro_m = u_cls == "Astro-Epen"
    lge_m = u_cls == "CN LGE GABA"
    oligo_m = u_cls == "OPC-Oligo"
    astro_knn_purity = float(u_same[astro_m].mean()) if np.any(astro_m) else 0.0
    lge_knn_purity = float(u_same[lge_m].mean()) if np.any(lge_m) else 0.0
    oligo_knn_purity = float(u_same[oligo_m].mean()) if np.any(oligo_m) else 0.0
    astro_c = emb[astro_m].mean(axis=0)
    oligo_c = emb[oligo_m].mean(axis=0)
    lge_c = emb[lge_m].mean(axis=0)
    emb_span = float(np.hypot(*(emb.max(axis=0) - emb.min(axis=0))))
    astro_to_oligo_norm = float(np.linalg.norm(astro_c - oligo_c)) / max(emb_span, 1e-8)
    lge_to_oligo_norm = float(np.linalg.norm(lge_c - oligo_c)) / max(emb_span, 1e-8)

    vc = pd.Series(pred_cls).value_counts()
    metrics: dict[str, object] = {
        "n_cells_captured_total": int(n_total),
        "n_cells_captured_millions": round(n_total / 1e6, 4),
        "n_cells_clustered": int(n_kept),
        "n_cells_clustered_millions": round(n_kept / 1e6, 4),
        "n_cells_cropped_in_tissue": n_kept_crop,
        "n_hvg_umap": 2000,
        "umap_n_neighbors": 15,
        "umap_min_dist": 0.1,
        "umap_astro_epen_knn15_purity": round(astro_knn_purity, 4),
        "umap_cn_lge_gaba_knn15_purity": round(lge_knn_purity, 4),
        "umap_opc_oligo_knn15_purity": round(oligo_knn_purity, 4),
        "umap_astro_to_oligo_centroid_norm_dist": round(astro_to_oligo_norm, 4),
        "umap_lge_to_oligo_centroid_norm_dist": round(lge_to_oligo_norm, 4),
        "umap_distinct_major_class_domains": bool(
            (astro_knn_purity > 0.35) and (oligo_knn_purity > 0.60) and (astro_to_oligo_norm > 0.12)
        ),
        "n_major_classes_shown": len(TEN_CLASSES),
        "n_shared_genes_for_mapping": len(shared_genes),
        "umap_embedding_l2_checksum": round(float(np.linalg.norm(emb.astype(np.float64))), 6),
        "donor_verified": "Donor #4 (Case 2724) AP19 (Dryad filename typo Donor3_AP19_Stereoseq_adata.h5ad)",
    }
    for c in TEN_CLASSES:
        metrics[f"count_{c.lower().replace(' ', '_').replace('-', '_')}"] = int(vc.get(c, 0))
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
