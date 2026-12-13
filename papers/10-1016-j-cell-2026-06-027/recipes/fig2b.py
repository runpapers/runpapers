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
"""
Figure 2B: Replicate reproducibility of whole-transcriptome RT&T-AMP-MERFISH
gene counts (~23,000 genes) across adjacent anterior mouse brain slices
(Sample 1 vs Sample 2, log10 counts Pearson r = 0.97).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import get_io_dirs, load_binned_wt, write_metrics


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    X, genes, sample, _ = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")

    c1 = np.asarray(X[sample == "1"].sum(axis=0)).ravel().astype(np.float64)
    c2 = np.asarray(X[sample == "2"].sum(axis=0)).ravel().astype(np.float64)
    m = (c1 > 0) & (c2 > 0)
    r_log10 = float(np.corrcoef(np.log10(c1[m]), np.log10(c2[m]))[0, 1])
    r_plus1 = float(np.corrcoef(np.log10(c1 + 1.0), np.log10(c2 + 1.0))[0, 1])

    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=300, facecolor="white")
    ax.scatter(c1[m], c2[m], s=3.2, color="#4a86c8", alpha=0.35, linewidths=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 1e6)
    ax.set_ylim(1.0, 1e6)
    ticks = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.minorticks_off()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(width=1.4, length=5, labelsize=9.5)
    ax.set_xlabel("MERFISH counts\n(replicate 1)", fontsize=11.0, fontweight="bold", labelpad=5)
    ax.set_ylabel("MERFISH counts\n(replicate 2)", fontsize=11.0, fontweight="bold", labelpad=5)
    ax.text(0.14, 0.90, f"r = {r_log10:.2f}", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#111111")
    ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2b.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "n_genes_total": int(len(genes)),
        "n_genes_both_positive": int(m.sum()),
        "pearson_r_log10": round(r_log10, 5),
        "pearson_r_log10_plus1": round(r_plus1, 5),
        "sample1_total_counts": float(c1.sum()),
        "sample2_total_counts": float(c2.sum()),
    })


if __name__ == "__main__":
    main()
