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
"""Reproduce Figure S1A-B: MERFISH+ total transcript count and detected gene count QC violins."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Exact x-axis order & palette matching published Figure S1A-B
S1_ORDER = [
    ("d3_ap18", "#3, AP18", "#8c564b"),
    ("d4_ap19", "#4, AP19", "#d62728"),
    ("d1_ap18", "#1, AP18", "#ff7f0e"),
    ("d4_ap26", "#4, AP26", "#2ca02c"),
    ("d3_ap34", "#3, AP34", "#9467bd"),
    ("d1_ap34", "#1, AP34", "#1f77b4"),
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    metrics: dict[str, object] = {"n_merfish_samples": len(S1_ORDER)}
    plot_rows = []
    total_cells = 0

    for sk, lbl, _ in S1_ORDER:
        d = tc.load_merfish_obs(data_dir, sk, ["total_counts", "n_genes_by_counts"])
        tc_arr = d["total_counts"].astype(np.float64)
        ng_arr = d["n_genes_by_counts"].astype(np.float64)
        n = len(tc_arr)
        total_cells += n

        metrics[f"{sk}_n_cells"] = int(n)
        metrics[f"{sk}_total_count_median"] = round(float(np.median(tc_arr)), 2)
        metrics[f"{sk}_total_count_p99"] = round(float(np.percentile(tc_arr, 99)), 2)
        metrics[f"{sk}_total_count_max"] = round(float(np.max(tc_arr)), 2)
        metrics[f"{sk}_gene_count_median"] = round(float(np.median(ng_arr)), 2)
        metrics[f"{sk}_gene_count_p99"] = round(float(np.percentile(ng_arr, 99)), 2)
        metrics[f"{sk}_gene_count_max"] = round(float(np.max(ng_arr)), 2)

        # Deterministic subsample for fast exact-shape KDE violin rendering while preserving extremes
        if n > 100000:
            idx = rng.choice(n, size=100000, replace=False)
            # Keep exact min and max so violin endpoints match full distribution
            idx[0] = int(np.argmin(tc_arr))
            idx[1] = int(np.argmax(tc_arr))
            idx[2] = int(np.argmin(ng_arr))
            idx[3] = int(np.argmax(ng_arr))
        else:
            idx = np.arange(n)

        plot_rows.append(
            pd.DataFrame(
                {
                    "sample": lbl,
                    "total_counts": tc_arr[idx],
                    "gene_count": ng_arr[idx],
                }
            )
        )

    metrics["total_merfish_cells"] = int(total_cells)
    df = pd.concat(plot_rows, ignore_index=True)
    order = [lbl for _, lbl, _ in S1_ORDER]
    palette = {lbl: col for _, lbl, col in S1_ORDER}

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), dpi=300, facecolor="white")

    for ax, col, ylabel, panel_tag, yticks in [
        (axes[0], "total_counts", "Total count", "A", [0, 2000, 4000, 6000, 8000]),
        (axes[1], "gene_count", "Gene count", "B", [0, 200, 400, 600]),
    ]:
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
        ax.set_xlabel("MERFISH+ samples", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_yticks(yticks)
        ax.tick_params(axis="x", rotation=90, labelsize=10.5)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.3)
        ax.spines["bottom"].set_linewidth(1.3)
        ax.text(-0.22, 1.04, panel_tag, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    fig.tight_layout(w_pad=2.4)
    tc.save_figure(out_dir, "figs1ab", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
