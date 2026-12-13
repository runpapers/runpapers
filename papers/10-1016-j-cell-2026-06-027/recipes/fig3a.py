#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""
Figure 3A: Hotspot Bernoulli (k = 36) anterior spatial pairwise correlation
matrix averaged across both anterior coronal sections (Sample 1 and Sample 2),
ordered by hierarchical module structure with fine (>=30 genes) inner bar and
coarse (>=300 genes) outer bar.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import (
    build_hotspot_weights,
    get_io_dirs,
    load_binned_wt,
    load_table_s3_anterior,
    write_metrics,
)

# Exact left-to-right 51-module order verified from published Figure 3A and Figure S4B/S4C
FINE_MODULE_ORDER = (
    [f"A-I-{i}" for i in range(1, 12)]
    + ["A-IV-1", "A-IV-2"]
    + [f"A-II-{i}" for i in range(1, 5)]
    + [f"A-III-{i}" for i in range(1, 9)]
    + [f"A-IV-{i}" for i in range(3, 17)]
    + ["A-U-1"]
    + [f"A-V-{i}" for i in range(1, 4)]
    + ["A-VI-1", "A-VI-2"]
    + ["A-U-2", "A-U-3"]
    + [f"A-VII-{i}" for i in range(1, 5)]
)

COARSE_COLORS = {
    "A-I":   "#1f77b4",
    "A-II":  "#ff7f0e",
    "A-III": "#2ca02c",
    "A-IV":  "#d62728",
    "A-V":   "#9467bd",
    "A-VI":  "#8c564b",
    "A-VII": "#e377c2",
    "A-U":   "#ffffff",
}


def compute_local_corr_matrix(
    X_s, gene_idx: np.ndarray, bin_totals: np.ndarray, spatial_um: np.ndarray, k: int = 36
) -> np.ndarray:
    """Compute exact Hotspot Bernoulli pairwise local Z-correlation matrix (G x G)."""
    n_bins = X_s.shape[0]
    W = build_hotspot_weights(spatial_um, k=k)
    W_T = W.T.tocsr()
    sd_H = np.sqrt(max(float(W.multiply(W).sum() + W.multiply(W_T).sum()), 1e-12))

    # Extract binary expression for the selected genes (float32 for fast BLAS GEMM)
    B = (X_s[:, gene_idx].toarray() > 0).astype(np.float32)
    det = B.sum(axis=0, dtype=np.float64)
    N_rel = (bin_totals / max(float(bin_totals.mean()), 1.0)).astype(np.float64)
    p_bar = np.clip(det / n_bins, 1e-7, 1.0 - 1e-7)
    lam = -np.log1p(-p_bar)
    P = np.clip(1.0 - np.exp(-np.outer(N_rel, lam)), 1e-7, 1.0 - 1e-7).astype(np.float32)
    X_hat = (B - P) / np.sqrt(P * (1.0 - P))
    del B, P
    WX = 0.5 * (W.dot(X_hat) + W_T.dot(X_hat))
    C = (X_hat.T @ WX) / np.float32(sd_H)
    np.fill_diagonal(C, 0.0)
    return C


def block_downsample(mat: np.ndarray, out_n: int = 560) -> np.ndarray:
    """Block-average a square matrix to out_n x out_n for crisp anti-aliased rendering."""
    n = mat.shape[0]
    edges = np.linspace(0, n, out_n + 1).astype(int)
    tmp = np.zeros((out_n, n), dtype=np.float32)
    for i in range(out_n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        tmp[i] = mat[a:b].mean(axis=0)
    out = np.zeros((out_n, out_n), dtype=np.float32)
    for j in range(out_n):
        a, b = edges[j], max(edges[j] + 1, edges[j + 1])
        out[:, j] = tmp[:, a:b].mean(axis=1)
    return out


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()
    rng = np.random.default_rng(seed)

    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    # Filter to the 51 assigned fine modules (matching Fig 3A & S4B/S4C)
    ant_assigned = ant[ant["module"].isin(FINE_MODULE_ORDER) & ant["gene"].isin(g2i)].copy()
    mod_rank = {m: idx for idx, m in enumerate(FINE_MODULE_ORDER)}
    ant_assigned["mrank"] = ant_assigned["module"].map(mod_rank)
    ant_assigned = ant_assigned.sort_values(["mrank", "gene"]).reset_index(drop=True)

    sel_idx = np.array([g2i[g] for g in ant_assigned["gene"]], dtype=np.int32)
    bin_tot = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)

    m1 = sample == "1"
    m2 = sample == "2"
    C1 = compute_local_corr_matrix(X[m1], sel_idx, bin_tot[m1], spatial[m1], k=36)
    C2 = compute_local_corr_matrix(X[m2], sel_idx, bin_tot[m2], spatial[m2], k=36)
    C_avg = 0.5 * (C1 + C2)

    # Replicate correlation between S1 and S2 upper-triangle pairwise matrices (Fig S4A check)
    triu_i = np.triu_indices(C1.shape[0], k=1)
    rep_mat_r = float(np.corrcoef(C1[triu_i][::50], C2[triu_i][::50])[0, 1])
    del C1, C2

    # Seriate genes within each of the 51 fine modules via hierarchical average-linkage
    # optimal leaf ordering on each gene's within-module local-Z correlation profile,
    # oriented with stronger intra-module cohesion at the top-left of each block.
    mods_arr = ant_assigned["module"].to_numpy()
    coarse_arr = ant_assigned["coarse"].to_numpy()
    perm = np.zeros(len(sel_idx), dtype=np.int32)
    cur = 0
    for m_name in FINE_MODULE_ORDER:
        loc = np.where(mods_arr == m_name)[0]
        if len(loc) == 0:
            continue
        if len(loc) > 2:
            sub = C_avg[np.ix_(loc, loc)].astype(np.float64)
            # Optimal leaf ordering on pairwise profile distance (fallback Euclidean if zero-var)
            d = pdist(sub, metric="correlation")
            if not np.all(np.isfinite(d)):
                d = pdist(sub, metric="euclidean")
            d = np.nan_to_num(d, nan=0.0, posinf=2.0, neginf=0.0)
            Z = linkage(d, method="average", optimal_ordering=len(loc) <= 450)
            ord_loc = leaves_list(Z)
            # Orient so stronger mean intra-module local Z sits toward top-left of each block
            strengths = sub.mean(axis=1)[ord_loc]
            half = max(1, len(ord_loc) // 2)
            if float(strengths[half:].mean()) > float(strengths[:half].mean()):
                ord_loc = ord_loc[::-1]
            loc = loc[ord_loc]
        perm[cur:cur + len(loc)] = loc
        cur += len(loc)

    C_ord = C_avg[np.ix_(perm, perm)]
    mods_ord = mods_arr[perm]
    coarse_ord = coarse_arr[perm]

    # Compute summary block contrast (mean intra-coarse vs inter-coarse local Z)
    in_same_coarse = coarse_ord[:, None] == coarse_ord[None, :]
    np.fill_diagonal(in_same_coarse, False)
    # Sample 400k pairs deterministically for fast summary
    ii = rng.integers(0, len(perm), size=400000)
    jj = rng.integers(0, len(perm), size=400000)
    ok = ii != jj
    same_c = coarse_ord[ii[ok]] == coarse_ord[jj[ok]]
    vals_s = C_ord[ii[ok], jj[ok]]
    mean_intra_z = float(vals_s[same_c].mean())
    mean_inter_z = float(vals_s[~same_c].mean())

    # Downsample to 580x580 for crisp figure rendering
    C_img = block_downsample(C_ord, out_n=580)

    # Build RGB strips for fine (inner) and coarse (outer) bars
    fine_pal = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    fine_cmap = {m: fine_pal[i % len(fine_pal)] for i, m in enumerate(FINE_MODULE_ORDER)}
    fine_rgb = np.array([fine_cmap[m] for m in mods_ord], dtype=np.float32)[None, :, :]
    coarse_rgb = np.array([to_rgb(COARSE_COLORS.get(c, "#ffffff")) for c in coarse_ord], dtype=np.float32)[None, :, :]

    fig = plt.figure(figsize=(6.4, 7.1), dpi=300, facecolor="white")
    gs = fig.add_gridspec(3, 1, height_ratios=[18.0, 0.85, 0.85], hspace=0.04, left=0.05, right=0.95, top=0.96, bottom=0.04)

    ax_hm = fig.add_subplot(gs[0])
    ax_hm.imshow(C_img, cmap="RdBu_r", vmin=-8.0, vmax=8.0, aspect="auto", interpolation="nearest")
    ax_hm.set_xticks([]); ax_hm.set_yticks([])
    for sp in ax_hm.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.2)

    ax_fine = fig.add_subplot(gs[1])
    ax_fine.imshow(fine_rgb, aspect="auto", interpolation="nearest")
    ax_fine.set_xticks([]); ax_fine.set_yticks([])
    for sp in ax_fine.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.0)

    ax_coarse = fig.add_subplot(gs[2])
    ax_coarse.imshow(coarse_rgb, aspect="auto", interpolation="nearest")
    ax_coarse.set_xticks([]); ax_coarse.set_yticks([])
    for sp in ax_coarse.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.0)

    fig.savefig(out_dir / "fig3a.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "n_table_s3_anterior_total": int(len(ant)),
        "n_assigned_genes_plotted": int(len(sel_idx)),
        "n_unassigned_genes_minus1": int(ant["module"].isin(["-1", "-1.0"]).sum()),
        "n_fine_modules": len(FINE_MODULE_ORDER),
        "n_coarse_modules": 7,
        "replicate_pairwise_corr_r": round(rep_mat_r, 4),
        "mean_intra_coarse_local_z": round(mean_intra_z, 3),
        "mean_inter_coarse_local_z": round(mean_inter_z, 3),
        "heatmap_vmin": -8.0,
        "heatmap_vmax": 8.0,
    })


if __name__ == "__main__":
    main()
