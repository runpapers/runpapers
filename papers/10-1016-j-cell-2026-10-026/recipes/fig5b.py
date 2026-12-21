#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "scikit-learn>=1.4",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 5B: Elastic-net predicted versus chronological age across four caudate cell types with k=5 scaled-t GAM curves."""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _track3_ageclock import (
    DISPLAY_NAME,
    get_dirs,
    get_n_workers,
    run_age_clock_one_ct,
    stream_cah_donor_pseudobulk,
    write_metrics,
)

PLOT_CTS = ["astrocyte", "OPC", "microglia", "SPN_D1"]


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_workers = get_n_workers()
    gtf_path = data_dir / "gencode.v43.annotation.gtf.gz"

    # Compute the 4 plotted CaH cell types plus SPN_D1_matrix (for Table S15 MAE target parity)
    target_cts = PLOT_CTS + ["SPN_D1_matrix"]
    counts_by_ct, donors_by_ct, ages_by_ct, gene_df = stream_cah_donor_pseudobulk(
        data_dir, target_cell_types=target_cts, gtf_path=gtf_path
    )

    results = {}
    for ct in target_cts:
        results[ct] = run_age_clock_one_ct(
            counts_by_ct[ct],
            donors_by_ct[ct],
            ages_by_ct[ct],
            gene_df,
            ct=ct,
            n_mc=200,
            n_workers=n_workers,
            fit_all_donor_final=False,
        )

    # Render 1x4 square panels matching Figure 5B
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.19, wspace=0.26)

    ticks = [20, 40, 60, 80, 100]
    for ax, ct in zip(axes, PLOT_CTS):
        r = results[ct]
        ax.set_facecolor("white")
        ax.grid(True, which="major", color="#E5E5E5", linewidth=0.7, zorder=0)
        ax.grid(True, which="minor", color="#F2F2F2", linewidth=0.4, zorder=0)
        ax.set_axisbelow(True)

        # Diagonal y = x reference line
        ax.plot([16, 104], [16, 104], linestyle=(0, (6, 5)), color="black", linewidth=1.3, zorder=1)

        # Error bars (+/- 1 SD across held-out MC repeats) + black points
        ax.errorbar(
            r["ages_yr"],
            r["pred_mean_yr"],
            yerr=r["pred_sd_yr"],
            fmt="none",
            ecolor="#7F7F7F",
            elinewidth=1.0,
            alpha=0.65,
            capsize=0,
            zorder=2,
        )
        ax.scatter(
            r["ages_yr"],
            r["pred_mean_yr"],
            s=16,
            color="black",
            alpha=0.85,
            edgecolors="none",
            zorder=3,
        )

        # Smooth red k=5 scaled-t GAM curve
        ax.plot(r["gam_grid_yr"], r["gam_curve_yr"], color="#E60000", linewidth=2.0, zorder=4)

        ax.set_title(DISPLAY_NAME[ct], loc="left", fontsize=11.5, pad=6, color="black")
        ax.set_xlim(16, 104)
        ax.set_ylim(16, 104)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticks([30, 50, 70, 90], minor=True)
        ax.set_yticks([30, 50, 70, 90], minor=True)
        ax.tick_params(axis="both", which="major", labelsize=12.5, length=3.5, width=0.8, colors="#333333")
        ax.tick_params(axis="both", which="minor", length=0)
        ax.set_aspect("equal", adjustable="box")
        for spn in ax.spines.values():
            spn.set_color("#333333")
            spn.set_linewidth(0.8)

    fig.text(0.525, 0.04, "Chronological age", ha="center", va="center", fontsize=14, color="black")
    fig.text(0.018, 0.53, "Predicted age (MC mean)", ha="center", va="center", rotation=90, fontsize=14, color="black")

    fig.text(0.008, 0.985, "B", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig5b.png", dpi=300)
    fig.savefig(out_dir / "fig5b.pdf")
    plt.close(fig)

    metrics = {
        "mae_cah_astrocyte": results["astrocyte"]["mae_yr"],
        "mae_cah_opc": results["OPC"]["mae_yr"],
        "mae_cah_microglia": results["microglia"]["mae_yr"],
        "mae_cah_spn_d1": results["SPN_D1"]["mae_yr"],
        "mae_cah_spn_d1_matrix": results["SPN_D1_matrix"]["mae_yr"],
        "r_cah_astrocyte": results["astrocyte"]["pearson_r"],
        "r_cah_opc": results["OPC"]["pearson_r"],
        "r_cah_microglia": results["microglia"]["pearson_r"],
        "r_cah_spn_d1": results["SPN_D1"]["pearson_r"],
        "r_cah_spn_d1_matrix": results["SPN_D1_matrix"]["pearson_r"],
        "gam_astrocyte_age30": results["astrocyte"]["gam_pred_fn_yr"](30.0),
        "gam_astrocyte_age80": results["astrocyte"]["gam_pred_fn_yr"](80.0),
        "gam_opc_age30": results["OPC"]["gam_pred_fn_yr"](30.0),
        "gam_microglia_age30": results["microglia"]["gam_pred_fn_yr"](30.0),
        "gam_spn_d1_age30": results["SPN_D1"]["gam_pred_fn_yr"](30.0),
        "gam_spn_d1_age80": results["SPN_D1"]["gam_pred_fn_yr"](80.0),
        "n_donors_astrocyte": results["astrocyte"]["n_donors"],
        "n_donors_opc": results["OPC"]["n_donors"],
        "n_donors_microglia": results["microglia"]["n_donors"],
        "n_donors_spn_d1": results["SPN_D1"]["n_donors"],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
