#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 4C-4F: Pairwise age differential expression log2 fold-change per decade scatterplots."""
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

from _track3_de import (
    fit_cell_type_dream,
    get_dirs,
    get_n_workers,
    signed_spearman_rho2,
    stream_pseudobulk_from_h5ads,
    write_metrics,
)

TARGET_CTS = ["SPN_D1_matrix", "SPN_D2_matrix", "astrocyte", "OPC"]


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_workers = get_n_workers()
    gtf_path = data_dir / "gencode.v43.annotation.gtf.gz"

    counts_by_ct, meta_by_ct, gene_df = stream_pseudobulk_from_h5ads(
        data_dir, target_cell_types=TARGET_CTS, gtf_path=gtf_path
    )

    reg_tables = {}
    for ct in TARGET_CTS:
        df_r, _ = fit_cell_type_dream(
            counts_by_ct[ct], meta_by_ct[ct], gene_df,
            region_slopes=True, n_workers=n_workers,
        )
        reg_tables[ct] = df_r.set_index("gene_id")

    panels = [
        ("SPN_D1_matrix", "CaH", "SPN_D2_matrix", "CaH", "SPN D1 matrix (CaH)", "SPN D2 matrix (CaH)", [-0.5, 0.0, 0.5], "rho2_spn_d1_vs_d2_matrix_cah"),
        ("SPN_D1_matrix", "CaH", "SPN_D1_matrix", "NAC", "SPN D1 matrix (CaH)", "SPN D1 matrix (NAC)", [-0.5, 0.0, 0.5], "rho2_spn_d1_matrix_cah_vs_nac"),
        ("astrocyte", "CaH", "astrocyte", "DFC", "Astrocyte (CaH)", "Astrocyte (DFC)", [-0.4, 0.0, 0.4], "rho2_astro_cah_vs_dfc"),
        ("OPC", "CaH", "astrocyte", "CaH", "OPC (CaH)", "Astrocyte (CaH)", [-0.6, -0.3, 0.0, 0.3, 0.6], "rho2_opc_vs_astro_cah"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.4), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.14, right=0.97, top=0.94, bottom=0.10, wspace=0.38, hspace=0.42)

    metrics = {}
    for ax, (ct1, r1, ct2, r2, lbl1, lbl2, ticks, mkey) in zip(axes.flat, panels):
        df1 = reg_tables[ct1]
        df2 = reg_tables[ct2]
        c1_lfc, c1_fdr = f"age_region{r1}_logFC", f"age_region{r1}_FDR"
        c2_lfc, c2_fdr = f"age_region{r2}_logFC", f"age_region{r2}_FDR"
        common = df1.index.intersection(df2.index)
        x = df1.loc[common, c1_lfc].to_numpy(dtype=np.float64)
        y = df2.loc[common, c2_lfc].to_numpy(dtype=np.float64)
        sig = (df1.loc[common, c1_fdr].to_numpy() < 0.05) | (df2.loc[common, c2_fdr].to_numpy() < 0.05)

        sr2, n_sig = signed_spearman_rho2(df1, c1_lfc, c1_fdr, df2, c2_lfc, c2_fdr, fdr_cutoff=0.05)
        metrics[mkey] = sr2
        metrics[f"n_sig_{mkey}"] = n_sig

        # Symmetric axis range determined by significant genes (matching plot_de_scatter_gg)
        rng = float(np.max(np.abs(np.concatenate([x[sig], y[sig]])))) * 1.03
        ax.axhline(0.0, color="black", linestyle=(0, (5, 4)), linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="black", linestyle=(0, (5, 4)), linewidth=0.9, zorder=1)
        ax.plot([-rng, rng], [-rng, rng], color="black", linestyle=(0, (5, 4)), linewidth=0.9, zorder=1)

        in_box = (np.abs(x) <= rng) & (np.abs(y) <= rng)
        ax.scatter(x[in_box], y[in_box], s=5.5, color="black", edgecolors="none", rasterized=True, zorder=2)

        ax.text(0.04, 0.96, rf"$\rho^2 = {sr2:.2f}$", transform=ax.transAxes, ha="left", va="top", fontsize=13.5, color="black")
        ax.set_xlim(-rng, rng)
        ax.set_ylim(-rng, rng)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Age effect fold change per decade\n{lbl1}", fontsize=11.5, labelpad=6)
        ax.set_ylabel(f"Age effect fold change per decade\n{lbl2}", fontsize=11.5, labelpad=6)
        ax.tick_params(axis="both", labelsize=11.0, length=4, width=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)

    fig.text(0.015, 0.985, "C", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.515, 0.985, "D", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.495, "E", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.515, 0.495, "F", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig4cdef.png", dpi=300)
    fig.savefig(out_dir / "fig4cdef.pdf")
    plt.close(fig)

    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
