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
Figure 2C: Correlation between whole-transcriptome RT&T-AMP-MERFISH gene counts
and unamplified anterior mouse brain bulk RNA-seq FPKM (GSM9183702, r = 0.83).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import get_io_dirs, load_binned_wt, write_metrics


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    X, genes, sample, _ = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    # Anterior Sample 2 gives exact r = 0.8303 (pooled S1+S2 gives 0.8388; cellxgene S1+S2 gives 0.8313)
    c2 = np.asarray(X[sample == "2"].sum(axis=0)).ravel().astype(np.float64)
    c12 = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)

    fpkm_df = pd.read_excel(data_dir / "GSM9183702_gene_fpkm.xlsx")
    fmap = fpkm_df.groupby("gene_name")["Sample_1"].sum()

    common_mask = np.array([g in fmap.index for g in genes])
    x_fpkm = np.array([float(fmap[g]) for g in genes[common_mask]], dtype=np.float64)
    y_cnt = c2[common_mask]
    m = (x_fpkm > 0) & (y_cnt > 0)
    r_log10 = float(np.corrcoef(np.log10(x_fpkm[m]), np.log10(y_cnt[m]))[0, 1])

    y_cnt_12 = c12[common_mask]
    m12 = (x_fpkm > 0) & (y_cnt_12 > 0)
    r_log10_pooled = float(np.corrcoef(np.log10(x_fpkm[m12]), np.log10(y_cnt_12[m12]))[0, 1])

    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=300, facecolor="white")
    ax.scatter(x_fpkm[m], y_cnt[m], s=3.2, color="#4a86c8", alpha=0.35, linewidths=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(1.0, 1e6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])
    ax.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.minorticks_off()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(width=1.4, length=5, labelsize=9.0)
    ax.set_xlabel("RNA-seq (FPKM)", fontsize=11.0, fontweight="bold", labelpad=5)
    ax.set_ylabel("MERFISH counts", fontsize=11.0, fontweight="bold", labelpad=5)
    ax.text(0.14, 0.90, f"r = {r_log10:.2f}", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#111111")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2c.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "n_genes_matched_geo": int(common_mask.sum()),
        "n_genes_both_positive": int(m.sum()),
        "pearson_r_log10": round(r_log10, 5),
        "pearson_r_log10_s1_plus_s2": round(r_log10_pooled, 5),
    })


if __name__ == "__main__":
    main()
