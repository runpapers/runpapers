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
"""Reproduce Figure 4A-4B: Microglia sex and age pseudobulk mixed-effects differential expression volcano plots.

Note: Although the published Figure 4A-4B caption names astrocytes, both the authors' plotting script
(volanco_plots.R: ct <- "microglia") and the published dot coordinates (top chrY LINC00278 at
log2FC ~ -7.7, -log10(FDR) ~ 190; XIST at +5.2, ~116; age DE top ESR1 at +0.50, ~14.3 spanning
log2FC -0.55 to +0.75) match microglia 1:1.
"""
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
from matplotlib.lines import Line2D
import numpy as np

from _track3_de import (
    fit_cell_type_dream,
    get_dirs,
    get_n_workers,
    stream_pseudobulk_from_h5ads,
    write_metrics,
)


def _chr_group(chrom: str) -> str:
    if chrom == "chrX":
        return "X"
    if chrom == "chrY":
        return "Y"
    return "autosome"


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_workers = get_n_workers()
    gtf_path = data_dir / "gencode.v43.annotation.gtf.gz"

    counts_by_ct, meta_by_ct, gene_df = stream_pseudobulk_from_h5ads(
        data_dir, target_cell_types=["microglia"], gtf_path=gtf_path
    )
    de_df, info = fit_cell_type_dream(
        counts_by_ct["microglia"], meta_by_ct["microglia"], gene_df,
        region_slopes=False, n_workers=n_workers,
    )

    # Drop mitochondrial genes (matching modify_chromosome_labels in volanco_plots.R)
    sub = de_df[de_df["chr"] != "chrM"].copy()
    sub["chr_group"] = sub["chr"].map(_chr_group)

    fdr_cut = 0.05
    lfc_cut = float(np.log2(1.05))
    colors = {"autosome": "#000000", "X": "#6495ED", "Y": "#FF6347"}

    def plot_volcano(ax, df_v, lfc_col: str, fdr_col: str, xlabel: str, ylim_top: float, yticks: list[int], xticks: list[float]):
        fdr_vals = df_v[fdr_col].to_numpy(dtype=np.float64)
        pos_fdr = fdr_vals[fdr_vals > 0]
        floor_p = float(pos_fdr.min()) if len(pos_fdr) else 1e-300
        y_all = -np.log10(np.maximum(fdr_vals, floor_p))
        x_all = df_v[lfc_col].to_numpy(dtype=np.float64)
        cg = df_v["chr_group"].to_numpy()
        is_sig = fdr_vals < fdr_cut

        # Exact volanco_plots.R draw order: non-sig first, then sig; within each: autosome -> Y -> X
        for sig_flag in (False, True):
            for grp in ("autosome", "Y", "X"):
                m = (is_sig == sig_flag) & (cg == grp)
                if np.any(m):
                    ax.scatter(
                        x_all[m], y_all[m],
                        s=8.5, color=colors[grp], edgecolors="none",
                        alpha=0.9, rasterized=True,
                        zorder=2 if not sig_flag else (3 if grp == "autosome" else 4),
                    )

        ax.axhline(-np.log10(fdr_cut), color="black", linestyle=(0, (5, 4)), linewidth=1.0, zorder=5)
        ax.axvline(-lfc_cut, color="black", linestyle=(0, (5, 4)), linewidth=1.0, zorder=5)
        ax.axvline(lfc_cut, color="black", linestyle=(0, (5, 4)), linewidth=1.0, zorder=5)

        rng = float(np.max(np.abs(x_all))) * 1.05
        ax.set_xlim(-rng, rng)
        ax.set_ylim(-0.04 * ylim_top, ylim_top * 1.02)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.set_xlabel(xlabel, fontsize=13.5, labelpad=6)
        ax.set_ylabel(r"Adjusted $p$ value, $-\log_{10}$", fontsize=13.5, labelpad=6)
        ax.tick_params(axis="both", labelsize=12.0, length=4, width=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)

        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[g], markersize=6.5, label=g)
            for g in ("autosome", "X", "Y")
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=3,
            frameon=False,
            handletextpad=0.3,
            columnspacing=1.3,
            fontsize=11.5,
        )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.16, wspace=0.28)

    plot_volcano(
        ax_a, sub,
        lfc_col="sex_female_vs_male_logFC",
        fdr_col="sex_female_vs_male_FDR",
        xlabel=r"Sex DE $\log_2$ fold change",
        ylim_top=200.0,
        yticks=[0, 50, 100, 150, 200],
        xticks=[-5, 0, 5],
    )
    age_max_plot = float(-np.log10(max(float(np.min(sub["age_FDR"].to_numpy(dtype=np.float64))), 1e-300)))
    plot_volcano(
        ax_b, sub,
        lfc_col="age_logFC",
        fdr_col="age_FDR",
        xlabel=r"Age DE $\log_2$ fold change",
        ylim_top=max(15.0, age_max_plot * 1.03),
        yticks=[0, 5, 10, 15],
        xticks=[-0.4, 0.0, 0.4],
    )

    fig.text(0.012, 0.975, "A", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.505, 0.975, "B", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig4ab.png", dpi=300)
    fig.savefig(out_dir / "fig4ab.pdf")
    plt.close(fig)

    # Metrics
    sex_fdr = sub["sex_female_vs_male_FDR"].to_numpy(dtype=np.float64)
    age_fdr = sub["age_FDR"].to_numpy(dtype=np.float64)
    top_sex_idx = int(np.argmin(sex_fdr))
    top_sex_chr = str(sub.iloc[top_sex_idx]["chr_group"])
    sex_max_y = float(-np.log10(max(float(sex_fdr[top_sex_idx]), 1e-300)))
    age_max_y = float(-np.log10(max(float(np.min(age_fdr)), 1e-300)))

    age_sig = sub[sub["age_FDR"] < fdr_cut]
    frac_age_auto = float((age_sig["chr_group"] == "autosome").mean()) if len(age_sig) else 0.0

    # Check XIST sign (female-enriched chrX sits at log2FC > 0) and top chrY sign (log2FC < 0)
    xist_rows = sub[sub["gene_symbol"] == "XIST"]
    xist_lfc = float(xist_rows.iloc[0]["sex_female_vs_male_logFC"]) if len(xist_rows) else float("nan")
    y_rows = sub[sub["chr_group"] == "Y"]
    top_y_lfc = float(y_rows.loc[y_rows["sex_female_vs_male_FDR"].idxmin(), "sex_female_vs_male_logFC"]) if len(y_rows) else float("nan")

    metrics = {
        "cell_type_plotted": "microglia",
        "n_samples_microglia": info["n_samples"],
        "n_donors_microglia": info["n_donors"],
        "n_genes_plotted": int(len(sub)),
        "sex_de_top_chr_is_xy": bool(top_sex_chr in ("X", "Y")),
        "sex_de_max_neg_log10_padj": sex_max_y,
        "sex_de_n_fdr_lt_0_05": int((sex_fdr < fdr_cut).sum()),
        "sex_de_xist_log2fc": xist_lfc,
        "sex_de_top_chry_log2fc": top_y_lfc,
        "age_de_max_neg_log10_padj": age_max_y,
        "age_de_n_fdr_lt_0_05": int(len(age_sig)),
        "age_de_autosomal_fraction": frac_age_auto,
        "age_de_predominantly_autosomal": bool(frac_age_auto > 0.90),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
