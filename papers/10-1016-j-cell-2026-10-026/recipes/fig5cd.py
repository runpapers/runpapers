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
"""Reproduce Figure 5C-5D: 10x10 caudate GAM-residual age correlation and elastic-net gene Jaccard overlap heatmaps."""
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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from _track3_ageclock import (
    CAH_10_ORDER,
    DISPLAY_NAME,
    get_dirs,
    get_n_workers,
    run_age_clock_one_ct,
    stream_cah_donor_pseudobulk,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_workers = get_n_workers()
    gtf_path = data_dir / "gencode.v43.annotation.gtf.gz"

    counts_by_ct, donors_by_ct, ages_by_ct, gene_df = stream_cah_donor_pseudobulk(
        data_dir, target_cell_types=CAH_10_ORDER, gtf_path=gtf_path
    )

    results = {}
    for ct in CAH_10_ORDER:
        results[ct] = run_age_clock_one_ct(
            counts_by_ct[ct],
            donors_by_ct[ct],
            ages_by_ct[ct],
            gene_df,
            ct=ct,
            n_mc=200,
            n_workers=n_workers,
            fit_all_donor_final=True,
        )

    # 10x10 pairwise Pearson correlation of bias-corrected GAM residuals
    resid_df = pd.DataFrame({ct: results[ct]["resid_corr"] for ct in CAH_10_ORDER})
    corr_mat = resid_df.corr(method="pearson").loc[CAH_10_ORDER, CAH_10_ORDER].to_numpy(dtype=np.float64)

    # 10x10 pairwise Jaccard index of all-donor selected genes
    n_ct = len(CAH_10_ORDER)
    jacc_mat = np.ones((n_ct, n_ct), dtype=np.float64)
    for i, c1 in enumerate(CAH_10_ORDER):
        s1 = results[c1]["selected_genes"]
        for j, c2 in enumerate(CAH_10_ORDER):
            if i == j:
                jacc_mat[i, j] = 1.0
            else:
                s2 = results[c2]["selected_genes"]
                union_n = len(s1 | s2)
                jacc_mat[i, j] = len(s1 & s2) / union_n if union_n > 0 else 0.0

    labels = [DISPLAY_NAME[ct] for ct in CAH_10_ORDER]

    # Exact ComplexHeatmap colormaps from donor_age_prediction_residuals.R
    cmap_5c = LinearSegmentedColormap.from_list("resid_bwr", ["#3b4cc0", "#ffffff", "#b40426"], N=256)
    cmap_5d = LinearSegmentedColormap.from_list("jaccard_blues", ["#f7fbff", "#6baed6", "#08306b"], N=256)

    fig = plt.figure(figsize=(16.2, 6.4), dpi=300, facecolor="white")
    ax_c = fig.add_axes([0.025, 0.25, 0.305, 0.68])
    cax_c = fig.add_axes([0.435, 0.50, 0.011, 0.14])
    ax_d = fig.add_axes([0.505, 0.25, 0.305, 0.68])
    cax_d = fig.add_axes([0.905, 0.50, 0.011, 0.14])

    def draw_hm(ax, cax, mat, cmap, vmin, vmax, cbar_title, cbar_ticks):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
        for i in range(n_ct):
            for j in range(n_ct):
                val = mat[i, j]
                txt_col = "white" if abs(val) >= 0.80 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, color=txt_col)
        ax.set_xticks(np.arange(n_ct))
        ax.set_xticklabels(labels, rotation=90, ha="center", va="top", fontsize=10.5)
        ax.yaxis.tick_right()
        ax.set_yticks(np.arange(n_ct))
        ax.set_yticklabels(labels, fontsize=10.5)
        ax.tick_params(axis="both", length=0, pad=5)
        for spn in ax.spines.values():
            spn.set_visible(False)
        cb = fig.colorbar(im, cax=cax, ticks=cbar_ticks)
        cb.ax.set_yticklabels([f"{t:g}" for t in cbar_ticks], fontsize=9.5)
        cb.outline.set_visible(False)
        cb.ax.set_title(cbar_title, loc="left", fontsize=10.0, fontweight="bold", pad=8)

    draw_hm(ax_c, cax_c, corr_mat, cmap_5c, -1.0, 1.0, "Residual age\ncorrelation", [-1, -0.5, 0, 0.5, 1])
    draw_hm(ax_d, cax_d, jacc_mat, cmap_5d, 0.0, 1.0, "Gene overlap\n(Jaccard index)", [0, 0.5, 1])

    fig.text(0.008, 0.985, "C", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.492, 0.985, "D", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig5cd.png", dpi=300)
    fig.savefig(out_dir / "fig5cd.pdf")
    plt.close(fig)

    idx_map = {ct: i for i, ct in enumerate(CAH_10_ORDER)}
    triu = np.triu_indices(n_ct, k=1)
    off_corr = corr_mat[triu]
    off_jacc = jacc_mat[triu]

    short_key = {
        "SPN_D2_striosome": "spn_d2s",
        "SPN_D1_matrix": "spn_d1m",
        "SPN_D2_matrix": "spn_d2m",
        "SPN_D1_striosome": "spn_d1s",
        "GABA_PTHLH-PVALB": "pthlh",
        "GABA_TAC3-PLPP4": "tac3",
        "astrocyte": "astro",
        "oligodendrocyte": "oligo",
        "microglia": "microglia",
        "OPC": "opc",
    }
    # Preserve existing metric names for the 8 previously targeted pairs; emit all 45 off-diagonal pairs
    legacy_pair_names = {
        (idx_map["SPN_D1_matrix"], idx_map["SPN_D2_matrix"]): "resid_corr_spn_d1m_d2m",
        (idx_map["SPN_D1_matrix"], idx_map["SPN_D1_striosome"]): "resid_corr_spn_d1m_d1s",
        (idx_map["SPN_D2_striosome"], idx_map["SPN_D1_striosome"]): "resid_corr_spn_d2s_d1s",
        (idx_map["GABA_PTHLH-PVALB"], idx_map["GABA_TAC3-PLPP4"]): "resid_corr_pthlh_tac3",
        (idx_map["SPN_D1_matrix"], idx_map["astrocyte"]): "resid_corr_astro_spn_d1m",
        (idx_map["microglia"], idx_map["OPC"]): "resid_corr_microglia_opc",
        (idx_map["astrocyte"], idx_map["oligodendrocyte"]): "resid_corr_astro_oligo",
        (idx_map["SPN_D2_matrix"], idx_map["oligodendrocyte"]): "resid_corr_oligo_spn_d2m",
    }

    metrics: dict[str, object] = {
        "n_cah_cell_types": n_ct,
        "all_offdiag_resid_corr_positive": bool(np.all(off_corr > 0.0)),
        "resid_corr_min_offdiag": float(np.min(off_corr)),
        "resid_corr_max_offdiag": float(np.max(off_corr)),
        "resid_corr_median_offdiag": float(np.median(off_corr)),
    }
    for i in range(n_ct):
        for j in range(i + 1, n_ct):
            key = legacy_pair_names.get((i, j), f"resid_corr_{short_key[CAH_10_ORDER[i]]}_{short_key[CAH_10_ORDER[j]]}")
            metrics[key] = round(float(corr_mat[i, j]), 4)

    for ct in CAH_10_ORDER:
        metrics[f"n_selected_genes_{short_key[ct]}"] = int(len(results[ct]["selected_genes"]))

    metrics.update({
        "jaccard_spn_d1m_d2m": round(float(jacc_mat[idx_map["SPN_D1_matrix"], idx_map["SPN_D2_matrix"]]), 4),
        "jaccard_spn_d2s_d2m": round(float(jacc_mat[idx_map["SPN_D2_striosome"], idx_map["SPN_D2_matrix"]]), 4),
        "jaccard_spn_d2s_d1m": round(float(jacc_mat[idx_map["SPN_D2_striosome"], idx_map["SPN_D1_matrix"]]), 4),
        "jaccard_spn_d2s_d1s": round(float(jacc_mat[idx_map["SPN_D2_striosome"], idx_map["SPN_D1_striosome"]]), 4),
        "jaccard_spn_d1m_d1s": round(float(jacc_mat[idx_map["SPN_D1_matrix"], idx_map["SPN_D1_striosome"]]), 4),
        "jaccard_spn_d2m_d1s": round(float(jacc_mat[idx_map["SPN_D2_matrix"], idx_map["SPN_D1_striosome"]]), 4),
        "jaccard_median_offdiag": round(float(np.median(off_jacc)), 4),
        "jaccard_astro_spn_d1m": round(float(jacc_mat[idx_map["astrocyte"], idx_map["SPN_D1_matrix"]]), 4),
        "n_offdiag_jaccard_lt_0_10": int(np.sum(off_jacc < 0.10)),
    })
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
