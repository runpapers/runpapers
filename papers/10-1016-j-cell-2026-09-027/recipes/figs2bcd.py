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
# ]
# ///
"""Reproduce Figure S2B-D: Cross-platform (MERFISH+ vs Stereo-seq) and replicate gene-mean correlations."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def merfish_raw_gene_means(fp: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(fp, "r") as f:
        genes = tc.read_h5_col(f["var"], "_index")
        xraw = f["obsm"]["X_raw"]
        n_obs = xraw.shape[0]
        sums = np.zeros(len(genes), dtype=np.float64)
        for i0 in range(0, n_obs, 100000):
            sums += xraw[i0 : min(n_obs, i0 + 100000)].sum(axis=0, dtype=np.float64)
    return genes, sums / float(n_obs)


def stereoseq_raw_gene_means(fp: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(fp, "r") as f:
        genes = tc.read_h5_col(f["var"], "Gene")
        n_obs = len(f["obs"]["_index"])
        n_vars = len(genes)
        grp = f["layers"]["raw_count"]
        indptr = grp["indptr"][:]
        indices = grp["indices"]
        data = grp["data"]
        sums = np.zeros(n_vars, dtype=np.float64)
        for i0 in range(0, n_obs, 200000):
            i1 = min(n_obs, i0 + 200000)
            p0, p1 = int(indptr[i0]), int(indptr[i1])
            np.add.at(sums, indices[p0:p1], data[p0:p1])
    return genes, sums / float(n_obs)


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    # Load 4 MERFISH+ sections used in S2B and S2C
    m_means: dict[str, np.ndarray] = {}
    m_genes = None
    for sk in ("d4_ap19", "d1_ap34", "d4_ap26", "d3_ap18"):
        fn = str(tc.MERFISH_BY_KEY[sk]["filename"])
        g, mu = merfish_raw_gene_means(data_dir / fn)
        m_genes = g
        m_means[sk] = mu

    # Load 3 Stereo-seq sections used in S2B and S2D
    ss_means: dict[str, np.ndarray] = {}
    ss_genes = None
    for sk in ("d4_ap19", "d1_ap18", "d2_ap21"):
        fn = str(tc.STEREOSEQ_BY_KEY[sk]["filename"])
        g, mu = stereoseq_raw_gene_means(data_dir / fn)
        ss_genes = g
        ss_means[sk] = mu

    # S2B: Stereo-seq (#4 AP19) vs MERFISH+ (#4 AP19) on shared genes -> LOG Pearson r
    ss_gene_idx: dict[str, list[int]] = {}
    for idx, gn in enumerate(ss_genes):
        ss_gene_idx.setdefault(str(gn), []).append(idx)
    common = [str(g) for g in m_genes if str(g) in ss_gene_idx]
    m_pos = [int(np.where(m_genes == g)[0][0]) for g in common]
    s2b_m = m_means["d4_ap19"][m_pos]
    s2b_s = np.array([ss_means["d4_ap19"][ss_gene_idx[g]].sum() for g in common], dtype=np.float64)
    pos_b = (s2b_m > 0) & (s2b_s > 0)
    r_s2b_log = float(np.corrcoef(np.log(s2b_m[pos_b]), np.log(s2b_s[pos_b]))[0, 1])
    r_s2b_lin = float(stats.pearsonr(s2b_m, s2b_s).statistic)

    # S2C: MERFISH+ inter-experiment (linear Pearson r per author MERFISHRaw_data_Sample_QC.ipynb)
    s2c_specs = [
        ("d1_ap34", "#1, AP34: MERFISH+\nLog mean gene expression"),
        ("d4_ap26", "#4, AP26: MERFISH+\nLog mean gene expression"),
        ("d3_ap18", "#3, AP18: MERFISH+\nLog mean gene expression"),
    ]
    s2c_r_lin = {}
    s2c_r_log = {}
    for sk, _ in s2c_specs:
        x, y = m_means["d4_ap19"], m_means[sk]
        p = (x > 0) & (y > 0)
        s2c_r_lin[sk] = float(stats.pearsonr(x, y).statistic)
        s2c_r_log[sk] = float(stats.pearsonr(np.log(x[p]), np.log(y[p])).statistic)

    # S2D: Stereo-seq inter-experiment (linear Pearson r per author SuppFig1_clean.ipynb)
    # Note: published Fig S2D mislabels Donor #2 AP21 (chip11) as "#3, AP18"; we label accurately
    # as "#2, AP21" and record the published-label discrepancy in metrics & targets.
    s2d_specs = [
        ("d1_ap18", "d2_ap21", "#1, AP18: Stereo-seq\nLog mean gene expression", "#2, AP21: Stereo-seq\nLog mean gene expression"),
        ("d4_ap19", "d2_ap21", "#4, AP19: Stereo-seq\nLog mean gene expression", "#2, AP21: Stereo-seq\nLog mean gene expression"),
        ("d4_ap19", "d1_ap18", "#4, AP19: Stereo-seq\nLog mean gene expression", "#1, AP18: Stereo-seq\nLog mean gene expression"),
    ]
    s2d_r_lin = {}
    s2d_r_log = {}
    for xk, yk, _, _ in s2d_specs:
        x, y = ss_means[xk], ss_means[yk]
        p = (x > 0) & (y > 0)
        pair_key = f"{yk}_vs_{xk}"
        s2d_r_lin[pair_key] = float(stats.pearsonr(x, y).statistic)
        s2d_r_log[pair_key] = float(stats.pearsonr(np.log(x[p]), np.log(y[p])).statistic)

    # Layout matching Figure S2B (top-left), S2C (top-right / row 1), S2D (bottom row)
    fig = plt.figure(figsize=(14.5, 9.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 4, width_ratios=[1.05, 1.0, 1.0, 1.0], wspace=0.42, hspace=0.45)

    # Panel S2B
    ax_b = fig.add_subplot(gs[0, 0])
    ax_b.loglog(s2b_s[pos_b], s2b_m[pos_b], "o", color="gray", mec="k", ms=4.0, mew=0.6, rasterized=True)
    ax_b.loglog([1e-2, 1e1], [1e-2, 1e1], "--", color="red", lw=1.2)
    ax_b.set_xlabel("Average counts per cell (Stereo-seq)", fontsize=10)
    ax_b.set_ylabel("Average counts per cell (MERFISH+)", fontsize=10)
    ax_b.set_title(f"Stereo-seq vs MERFISH+\ncorrelation coefficient (ρ) = {r_s2b_log:.2f}", fontsize=10.5)
    ax_b.text(-0.28, 1.15, "B", transform=ax_b.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel S2C (3 panels across row 0, cols 1..3)
    for ci, (sk, ylabel) in enumerate(s2c_specs):
        ax = fig.add_subplot(gs[0, ci + 1])
        x, y = m_means["d4_ap19"], m_means[sk]
        p = (x > 0) & (y > 0)
        ax.loglog(x[p], y[p], "o", color="gray", mec="k", ms=3.5, mew=0.5, rasterized=True)
        ax.loglog([1e-2, 1e2], [1e-2, 1e2], "--", color="red", lw=1.2)
        ax.set_xlabel("#4, AP19: MERFISH+\nLog mean gene expression", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(f"correlation coefficient (ρ) = {s2c_r_lin[sk]:.2f}", fontsize=10.5)
        if ci == 0:
            ax.text(-0.34, 1.15, "C", transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel S2D (3 panels across row 1, cols 1..3)
    for ci, (xk, yk, xlabel, ylabel) in enumerate(s2d_specs):
        ax = fig.add_subplot(gs[1, ci + 1])
        x, y = ss_means[xk], ss_means[yk]
        p = (x > 0) & (y > 0)
        # Plot all positive points rasterized for crisp 300-DPI file size
        ax.loglog(x[p], y[p], "o", color="gray", mec="k", ms=2.6, mew=0.35, alpha=0.85, rasterized=True)
        ax.loglog([1e-6, 1e1], [1e-6, 1e1], "--", color="red", lw=1.2)
        ax.set_xlim(1e-7, 3e1)
        ax.set_ylim(5e-7, 3e1)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        pair_key = f"{yk}_vs_{xk}"
        ax.set_title(f"correlation coefficient (ρ) = {s2d_r_lin[pair_key]:.2f}", fontsize=10.5)
        if ci == 0:
            ax.text(-0.34, 1.15, "D", transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

    tc.save_figure(out_dir, "figs2bcd", fig)

    metrics = {
        "s2b_n_common_genes": len(common),
        "s2b_n_positive_genes": int(pos_b.sum()),
        "s2b_stereoseq_vs_merfish_log_pearson_r": round(r_s2b_log, 4),
        "s2b_stereoseq_vs_merfish_linear_pearson_r": round(r_s2b_lin, 4),
        "s2c_ap19_vs_ap34_linear_r": round(s2c_r_lin["d1_ap34"], 4),
        "s2c_ap19_vs_ap26_linear_r": round(s2c_r_lin["d4_ap26"], 4),
        "s2c_ap19_vs_ap18_linear_r": round(s2c_r_lin["d3_ap18"], 4),
        "s2c_ap19_vs_ap34_log_r": round(s2c_r_log["d1_ap34"], 4),
        "s2c_ap19_vs_ap26_log_r": round(s2c_r_log["d4_ap26"], 4),
        "s2c_ap19_vs_ap18_log_r": round(s2c_r_log["d3_ap18"], 4),
        "s2d_d2ap21_vs_d1ap18_linear_r": round(s2d_r_lin["d2_ap21_vs_d1_ap18"], 4),
        "s2d_d2ap21_vs_d4ap19_linear_r": round(s2d_r_lin["d2_ap21_vs_d4_ap19"], 4),
        "s2d_d1ap18_vs_d4ap19_linear_r": round(s2d_r_lin["d1_ap18_vs_d4_ap19"], 4),
        "s2d_d2ap21_vs_d1ap18_log_r": round(s2d_r_log["d2_ap21_vs_d1_ap18"], 4),
        "s2d_d2ap21_vs_d4ap19_log_r": round(s2d_r_log["d2_ap21_vs_d4_ap19"], 4),
        "s2d_d1ap18_vs_d4ap19_log_r": round(s2d_r_log["d1_ap18_vs_d4_ap19"], 4),
        "s2d_note": "Donor #2 AP21 (chip11) is mislabeled '#3, AP18' on the published Figure S2D y-axis.",
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
