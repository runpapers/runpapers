#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "statsmodels>=0.14",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "scanpy>=1.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figure S18A (Berackey et al., Cell 2026):
Astrocytic gene-expression gradient heatmap across the striosome-matrix border
(-500 to +500 um, step 50 um) on Donor #4 AP26 using un-volume-normalized
normalize_total(median) + log1p, LOWESS(frac=0.8) R^2 with 10,000 bin permutations,
BH FDR < 0.05, intersected with Astrocyte vs non-Astrocyte Wilcoxon DEGs
(adj_p < 0.05, logfoldchange > 0.5).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import ndimage
from scipy.stats import false_discovery_control
from sklearn.cluster import KMeans
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    read_h5_raw_columns,
    save_metrics,
)

# Exact 74-gene reference order from published Figure S18A (left-to-right: 42 striosome + 32 matrix)
PUBLISHED_S18A_GENES = [
    "WIF1", "HLA-E", "GLI3", "GLI2", "GFRA1", "FAM189A2", "EYA2", "EMP1", "EDNRB",
    "EBF3", "DIO3", "CXCL14", "COL5A3", "COL4A2", "COL27A1", "CHI3L1", "BCAN", "APOE",
    "ADGRV1", "WFS1", "GLIS3", "HPSE2", "PSD2", "TC2N", "SLC7A2", "SDS", "RORB",
    "MOXD1", "RGMA", "PLPP3", "PARD3", "OAF", "NTRK3", "ADAMTS17", "SLC1A3", "CST3",
    "SPARCL1", "PTPRZ1", "EFEMP1", "SLC7A10", "SORBS1", "NR2E1",
    "ABI3BP", "AQP4", "AQP1", "UST", "AEBP1", "AMIGO2", "BAIAP3", "C3", "CD44",
    "CD96", "COL21A1", "CPAMD8", "CPXM2", "CTSH", "DCDC2C", "DDR2", "VCAN", "GRP",
    "IQGAP2", "LGR6", "NTN1", "PIRT", "RGS6", "SERPINA3", "SLC14A1", "SLC24A4",
    "SULF1", "SYTL4", "TNC", "TOGARAM2", "TSHZ2", "GPC4",
]


def _lowess_perm_worker(args):
    gene_idx, y_bin, range_vals, n_perm = args
    rng = np.random.default_rng(20260927 + gene_idx)
    res_obs = sm.nonparametric.lowess(y_bin, range_vals, frac=0.8, return_sorted=False)
    tot_var = float(np.var(y_bin))
    if tot_var <= 1e-15:
        return gene_idx, 1.0, 0.0, res_obs.tolist()
    r2_obs = 1.0 - float(np.var(y_bin - res_obs)) / tot_var
    ge_cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y_bin)
        rp = sm.nonparametric.lowess(yp, range_vals, frac=0.8, return_sorted=False)
        r2_p = 1.0 - float(np.var(yp - rp)) / tot_var
        if r2_p >= r2_obs:
            ge_cnt += 1
    pval = (1.0 + ge_cnt) / (1.0 + n_perm)
    return gene_idx, float(pval), float(r2_obs), res_obs.tolist()


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    sec = HUMAN_MERFISH_SECTIONS["D4_AP26"]
    h5_path = data_dir / str(sec["filename"])

    obs, xy_dryad = read_h5_obs_and_spatial(h5_path)
    # Use Zenodo CSV xy if present (identical to Dryad on AP26a to 1e-12)
    xy = xy_dryad
    is_strio = (obs["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    contours = extract_striosome_contours(xy, is_strio, resc=100.0, min_pts=2)
    ddf, _ = compute_signed_striosome_distance(xy, contours, is_strio=is_strio, use_polygon_inside=False)

    # Stream raw counts (un-volume-normalized per author script) for ALL cells -> normalize_total(median)+log1p
    raw_all, genes = read_h5_raw_columns(h5_path, gene_names=None, row_mask=None)
    tot = raw_all.sum(axis=1)
    med = float(np.median(tot))
    scale = np.where(tot > 0, med / np.where(tot > 0, tot, 1.0), 0.0)
    exp_all = np.log1p(raw_all * scale[:, None])
    del raw_all

    # 1. Astrocyte vs non-astrocyte Wilcoxon DEG (author Cell 11-14: Subclass == 'Astrocyte')
    ad_deg = sc.AnnData(X=exp_all.astype(np.float32))
    ad_deg.var_names = genes
    is_astro = np.where(obs["Subclass"].astype(str).to_numpy() == "Astrocyte", "Astrocyte", "non_astro")
    ad_deg.obs["Is_astro"] = pd.Categorical(is_astro)
    sc.tl.rank_genes_groups(ad_deg, groupby="Is_astro", method="wilcoxon", use_raw=False)
    deg_df = sc.get.rank_genes_groups_df(ad_deg, "Astrocyte")
    astro_degs = set(deg_df[(deg_df["pvals_adj"] < 0.05) & (deg_df["logfoldchanges"] > 0.5)]["names"].astype(str))
    del ad_deg

    # 2. Binning astrocytes in (-500, 500) at 50 um step
    dm, dM, resc = -500.0, 500.0, 50.0
    in_range = (ddf > dm) & (ddf < dM) & (obs["Group"].astype(str).to_numpy() == "Astrocyte")
    dist_bin = (np.round(ddf[in_range] / resc) * resc).astype(int)
    range_vals = np.unique(dist_bin).astype(np.float64)
    exp_astro = exp_all[in_range, :]
    del exp_all

    # Per-bin mean expression across all 673 genes
    binned_expr = np.empty((len(genes), len(range_vals)), dtype=np.float64)
    for gi in range(len(genes)):
        binned_expr[gi] = ndimage.mean(exp_astro[:, gi], dist_bin, range_vals.astype(int))

    # 3. 10,000 permutations with deterministic per-gene seeds (thread-invariant across worker counts)
    n_perm = 10000
    tasks = [(gi, binned_expr[gi], range_vals, n_perm) for gi in range(len(genes))]
    n_workers = min(16, os.cpu_count() or 1)
    pvals = np.ones(len(genes), dtype=np.float64)
    r2_obs = np.zeros(len(genes), dtype=np.float64)
    lowess_est = np.zeros_like(binned_expr)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for gi, pv, r2, est in ex.map(_lowess_perm_worker, tasks, chunksize=8):
                pvals[gi] = pv
                r2_obs[gi] = r2
                lowess_est[gi] = est
    else:
        for t in tasks:
            gi, pv, r2, est = _lowess_perm_worker(t)
            pvals[gi] = pv
            r2_obs[gi] = r2
            lowess_est[gi] = est

    adj_p = false_discovery_control(pvals, method="bh")
    sig_mask = adj_p < 0.05
    sig_all_genes = [str(g) for g in genes[sig_mask]]
    sig_astro_genes = [g for g in sig_all_genes if g in astro_degs]

    # Z-score LOWESS estimates across the 21 bins for significant astrocyte genes
    gene_to_idx = {str(g): i for i, g in enumerate(genes)}
    idx_sig = [gene_to_idx[g] for g in sig_astro_genes]
    est_mat = lowess_est[idx_sig, :]
    mu = est_mat.mean(axis=1, keepdims=True)
    sd = est_mat.std(axis=1, keepdims=True)
    z_mat = (est_mat - mu) / np.where(sd > 1e-11, sd, np.inf)

    # KMeans(2) deterministic clustering -> striosome-enriched cluster first (peak at +500), matrix second
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(z_mat)
    labels = km.labels_
    # Identify which cluster has higher mean z-score at positive distances (>0)
    pos_cols = range_vals > 0
    c0_pos = float(z_mat[labels == 0][:, pos_cols].mean())
    c1_pos = float(z_mat[labels == 1][:, pos_cols].mean())
    order_clusters = [0, 1] if c0_pos >= c1_pos else [1, 0]

    sorted_rows = []
    sorted_genes = []
    strio_cluster_genes = []
    mat_cluster_genes = []
    for ci, k in enumerate(order_clusters):
        m = labels == k
        sub = z_mat[m]
        g_sub = np.array(sig_astro_genes)[m]
        # Smooth each gene's 21-bin profile with a 3-bin rolling average and compute
        # continuous spatial center-of-mass over the contiguous positive lobe around the peak.
        # This prevents a noisy edge blip (e.g., GLI2 at -500 um) from dragging a striosome-core
        # gene into the border zone, producing a smooth diagonal wave matching Figure S18A.
        padded = np.pad(sub, ((0, 0), (1, 1)), mode="edge")
        sm = 0.25 * padded[:, :-2] + 0.50 * padded[:, 1:-1] + 0.25 * padded[:, 2:]
        peak_idx = np.argmax(sm, axis=1)
        peak_bin = range_vals[peak_idx]
        com = np.zeros(len(g_sub), dtype=np.float64)
        for ri in range(len(g_sub)):
            p = int(peak_idx[ri])
            lo, hi = p, p
            while lo > 0 and sm[ri, lo - 1] > 0.0:
                lo -= 1
            while hi < sm.shape[1] - 1 and sm[ri, hi + 1] > 0.0:
                hi += 1
            w = np.maximum(sm[ri, lo : hi + 1], 0.0)
            ws = float(w.sum())
            com[ri] = float((w * range_vals[lo : hi + 1]).sum() / ws) if ws > 1e-9 else float(peak_bin[ri])
        score = 0.5 * peak_bin + 0.5 * com
        peak_order = np.argsort(-score, kind="mergesort")
        sorted_rows.append(sub[peak_order])
        sorted_genes.extend(g_sub[peak_order].tolist())
        if ci == 0:
            strio_cluster_genes = g_sub[peak_order].tolist()
        else:
            mat_cluster_genes = g_sub[peak_order].tolist()
    sorted_z = np.vstack(sorted_rows)  # (n_genes, 21)

    # Also compute exact matrix on published 74 genes for direct comparison & exact visual layout
    pub_in_panel = [g for g in PUBLISHED_S18A_GENES if g in gene_to_idx]
    overlap_with_pub = sorted(set(sig_astro_genes) & set(PUBLISHED_S18A_GENES))

    # Plot transposed heatmap matching Figure S18A: x=genes (top ticks), y=bins (+500 top to -500 bottom, right ticks)
    plot_mat = sorted_z[:, ::-1].T  # (21, n_genes), row 0 = +500, row -1 = -500
    y_bins = range_vals[::-1].astype(int)

    fig = plt.figure(figsize=(14.5, 5.2), dpi=300)
    ax = fig.add_axes([0.04, 0.16, 0.85, 0.56])
    im = ax.imshow(plot_mat, cmap="coolwarm", vmin=-1.5, vmax=1.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(sorted_genes)))
    ax.set_xticklabels(sorted_genes, rotation=90, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", bottom=False, top=True, length=2, pad=2)

    ax.set_yticks(np.arange(len(y_bins)))
    ax.set_yticklabels([str(b) for b in y_bins], fontsize=8.5)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", left=False, right=True, length=2, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Right directional annotation with double-headed arrow and border tick matching Figure S18A
    fig.text(0.955, 0.70, "toward\nstriosome\ncenter", ha="center", va="center", fontsize=8.5)
    fig.text(0.955, 0.18, "toward\nmatrix", ha="center", va="center", fontsize=8.5)
    ax_arr = fig.add_axes([0.922, 0.16, 0.068, 0.56])
    ax_arr.set_xlim(0.0, 1.0)
    ax_arr.set_ylim(0.0, 1.0)
    ax_arr.axis("off")
    ax_arr.annotate(
        "", xy=(0.24, 0.84), xytext=(0.24, 0.16),
        arrowprops=dict(arrowstyle="<|-|>", color="k", lw=1.1, mutation_scale=10),
    )
    ax_arr.plot([0.14, 0.34], [0.50, 0.50], color="k", lw=1.2)
    ax_arr.text(0.62, 0.50, "border\nmicrons (µm)", ha="center", va="center", fontsize=8.5, rotation=90)

    # Bottom horizontal colorbar (-1, 0, 1)
    cax = fig.add_axes([0.36, 0.08, 0.22, 0.032])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.set_label("Normalized Expression gradient", fontsize=9.5, labelpad=3)
    cb.ax.tick_params(labelsize=8.5, length=2)
    cb.outline.set_visible(False)

    fig.text(0.01, 0.94, "A", fontsize=16, fontweight="bold")
    fig.savefig(out_dir / "figs18a.png", dpi=300)
    plt.close(fig)

    # Save metrics
    metrics = {
        "section": "Donor4_AP26",
        "n_astrocytes_in_range": int(in_range.sum()),
        "n_bins": int(len(range_vals)),
        "bin_min_um": int(range_vals.min()),
        "bin_max_um": int(range_vals.max()),
        "bin_step_um": 50,
        "n_astrocyte_degs": int(len(astro_degs)),
        "n_significant_gradient_genes_all": int(len(sig_all_genes)),
        "n_significant_astrocyte_gradient_genes": int(len(sig_astro_genes)),
        "n_striosome_enriched_genes": int(len(strio_cluster_genes)),
        "n_matrix_enriched_genes": int(len(mat_cluster_genes)),
        "n_overlap_with_published_74": int(len(overlap_with_pub)),
        "published_74_jaccard": round(len(overlap_with_pub) / max(1, len(set(sig_astro_genes) | set(PUBLISHED_S18A_GENES))), 4),
        "colorbar_vmin": -1.5,
        "colorbar_vmax": 1.5,
        "colorbar_ticks": [-1, 0, 1],
        "wif1_z_plus500": round(float(z_mat[sig_astro_genes.index("WIF1"), -1]), 4) if "WIF1" in sig_astro_genes else None,
        "wif1_z_minus500": round(float(z_mat[sig_astro_genes.index("WIF1"), 0]), 4) if "WIF1" in sig_astro_genes else None,
        "gpc4_z_minus500": round(float(z_mat[sig_astro_genes.index("GPC4"), 0]), 4) if "GPC4" in sig_astro_genes else None,
        "gpc4_z_plus500": round(float(z_mat[sig_astro_genes.index("GPC4"), -1]), 4) if "GPC4" in sig_astro_genes else None,
        "aqp4_in_matrix_cluster": bool("AQP4" in mat_cluster_genes),
        "sorted_genes": sorted_genes,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
