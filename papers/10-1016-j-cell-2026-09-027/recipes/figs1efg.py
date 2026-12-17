#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure S1E-G: Stereo-seq UMI count, gene count, and mitochondrial % QC violins."""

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
import pandas as pd
import seaborn as sns


S1_SS_ORDER = [
    ("d4_ap19", "#4, AP19", "#e67e22"),
    ("d1_ap18", "#1, AP18", "#2c7fb8"),
    ("d2_ap21", "#2, AP21", "#2ca02c"),
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    metrics: dict[str, object] = {"n_stereoseq_samples": len(S1_SS_ORDER)}
    plot_rows = []
    total_cells = 0

    for sk, lbl, _ in S1_SS_ORDER:
        info = tc.STEREOSEQ_BY_KEY[sk]
        fp = data_dir / str(info["filename"])
        with h5py.File(fp, "r") as f:
            umi = tc.read_h5_col(f["obs"], "TotalUMI").astype(np.float64)
            ng = tc.read_h5_col(f["obs"], "NGenes").astype(np.float64)
            mito = tc.read_h5_col(f["obs"], "mito").astype(np.float64)

        # Convert fraction [0,1] to percentage [0,100] if needed
        if float(np.nanmax(mito)) <= 1.05:
            mito_pct = mito * 100.0
        else:
            mito_pct = mito

        n = len(umi)
        total_cells += n
        metrics[f"{sk}_n_cells"] = int(n)
        metrics[f"{sk}_umi_median"] = round(float(np.median(umi)), 2)
        metrics[f"{sk}_umi_p99"] = round(float(np.percentile(umi, 99)), 2)
        metrics[f"{sk}_umi_max"] = round(float(np.max(umi)), 2)
        metrics[f"{sk}_gene_median"] = round(float(np.median(ng)), 2)
        metrics[f"{sk}_gene_p99"] = round(float(np.percentile(ng, 99)), 2)
        metrics[f"{sk}_gene_max"] = round(float(np.max(ng)), 2)
        metrics[f"{sk}_mito_pct_median"] = round(float(np.median(mito_pct)), 3)
        metrics[f"{sk}_mito_pct_p99"] = round(float(np.percentile(mito_pct, 99)), 3)
        metrics[f"{sk}_mito_pct_max"] = round(float(np.max(mito_pct)), 3)

        if n > 120000:
            idx = rng.choice(n, size=120000, replace=False)
            idx[0] = int(np.argmin(umi))
            idx[1] = int(np.argmax(umi))
            idx[2] = int(np.argmin(ng))
            idx[3] = int(np.argmax(ng))
            idx[4] = int(np.argmin(mito_pct))
            idx[5] = int(np.argmax(mito_pct))
        else:
            idx = np.arange(n)

        plot_rows.append(
            pd.DataFrame(
                {
                    "sample": lbl,
                    "umi": umi[idx],
                    "genes": ng[idx],
                    "mito_pct": mito_pct[idx],
                }
            )
        )

    metrics["total_stereoseq_cells"] = int(total_cells)
    df = pd.concat(plot_rows, ignore_index=True)
    order = [lbl for _, lbl, _ in S1_SS_ORDER]
    palette = {lbl: col for _, lbl, col in S1_SS_ORDER}

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=300, facecolor="white")
    specs = [
        (axes[0], "umi", "Total UMI count", "E", [0, 250, 500, 750, 1000, 1250]),
        (axes[1], "genes", "Gene count", "F", [0, 200, 400, 600]),
        (axes[2], "mito_pct", "Mitochondrial percentage", "G", [0, 10, 20, 30]),
    ]
    for ax, col, ylabel, tag, yticks in specs:
        sns.violinplot(
            data=df,
            x="sample",
            y=col,
            hue="sample",
            order=order,
            palette=palette,
            inner=None,
            cut=0,
            density_norm="width",
            linewidth=1.1,
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Stereo-seq samples", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_yticks(yticks)
        ax.tick_params(axis="x", labelsize=10.5)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.3)
        ax.spines["bottom"].set_linewidth(1.3)
        ax.text(-0.22, 1.04, tag, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    fig.tight_layout(w_pad=2.2)
    tc.save_figure(out_dir, "figs1efg", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
