#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure 4J, 4K, 4M: Human snRNA-seq expression of SEMA3E (4J), SEMA5A (4K),
and PENK / TAC1 (4M) across GPe Neurons, GPi Neurons, STRd D1 Matrix, and STRd D2 Matrix.

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

from _track2_common import (
    get_dirs,
    load_hmba_snrna_genes,
    log2_cpm1_to_ln_cp10k1,
    write_metrics,
)

GPE_GROUPS = [
    "GPe MEIS2-SOX6 GABA",
    "GPe SOX6-CTXND1 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
]
GPI_GROUPS = [
    "GPi Core GABA",
    "GPi Shell GABA-Glut",
]
D1_GROUP = "STRd D1 Matrix SPN"
D2_GROUP = "STRd D2 Matrix SPN"


def main() -> None:
    data_dir, out_dir = get_dirs()
    target_genes = ["SEMA3E", "SEMA5A", "PENK", "TAC1"]
    target_groups = GPE_GROUPS + GPI_GROUPS + [D1_GROUP, D2_GROUP]

    expr_log2, groups, found = load_hmba_snrna_genes(data_dir, target_genes, target_groups=target_groups)
    assert found == target_genes, f"Missing genes: {set(target_genes) - set(found)}"
    # Convert ABC Atlas log2(CPM+1) to standard Scanpy ln(1 + CP10K)
    expr = log2_cpm1_to_ln_cp10k1(expr_log2)

    g_to_cat = {g: "GPe Neurons" for g in GPE_GROUPS}
    for g in GPI_GROUPS:
        g_to_cat[g] = "GPi Neurons"
    g_to_cat[D1_GROUP] = "STRd D1 Matrix"
    g_to_cat[D2_GROUP] = "STRd D2 Matrix"

    cats = np.array([g_to_cat[g] for g in groups], dtype=object)
    df = pd.DataFrame(
        {
            "cat": cats,
            "SEMA3E": expr[:, 0],
            "SEMA5A": expr[:, 1],
            "PENK": expr[:, 2],
            "TAC1": expr[:, 3],
        }
    )

    order_jk = ["GPe Neurons", "GPi Neurons", "STRd D1 Matrix", "STRd D2 Matrix"]
    labels_jk = ["GPe\nNeurons", "GPi\nNeurons", "STRd D1\nMatrix", "STRd D2\nMatrix"]
    order_m = ["STRd D2 Matrix", "STRd D1 Matrix", "GPe Neurons", "GPi Neurons"]
    labels_m = ["D2 Matrix\nSPN", "D1 Matrix\nSPN", "GPe\nneurons", "GPi\nneurons"]

    # Summary statistics
    stats_jk = {}
    stats_m = {}
    for c in order_jk:
        sub = df[df["cat"] == c]
        n = int(len(sub))
        stats_jk[c] = {
            "n": n,
            "SEMA3E_mean": float(sub["SEMA3E"].mean()),
            "SEMA3E_ci95": float(1.96 * sub["SEMA3E"].std(ddof=1) / np.sqrt(max(n, 1))),
            "SEMA5A_mean": float(sub["SEMA5A"].mean()),
            "SEMA5A_ci95": float(1.96 * sub["SEMA5A"].std(ddof=1) / np.sqrt(max(n, 1))),
        }
        stats_m[c] = {
            "n": n,
            "PENK_median": float(sub["PENK"].median()),
            "PENK_q75": float(sub["PENK"].quantile(0.75)),
            "PENK_mean": float(sub["PENK"].mean()),
            "TAC1_median": float(sub["TAC1"].median()),
            "TAC1_q75": float(sub["TAC1"].quantile(0.75)),
            "TAC1_mean": float(sub["TAC1"].mean()),
        }

    # Also compute GPe 2-subtype and GPi Core-only sensitivity checks
    m_gpe2 = np.isin(groups, GPE_GROUPS[:2])
    m_gpi_core = groups == "GPi Core GABA"
    sens = {
        "GPe_2_SEMA3E_mean": float(expr[m_gpe2, 0].mean()),
        "GPe_2_SEMA5A_mean": float(expr[m_gpe2, 1].mean()),
        "GPi_Core_SEMA3E_mean": float(expr[m_gpi_core, 0].mean()),
        "GPi_Core_SEMA5A_mean": float(expr[m_gpi_core, 1].mean()),
    }

    # Render composite Figure 4J, 4K, 4M
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig = plt.figure(figsize=(11.5, 4.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.55], wspace=0.45, left=0.09, right=0.98, top=0.80, bottom=0.14)

    # Panel J: SEMA3E horizontal barplot (x-axis on top)
    ax_j = fig.add_subplot(gs[0])
    y_pos = np.arange(len(order_jk))
    means_j = [stats_jk[c]["SEMA3E_mean"] for c in order_jk]
    cis_j = [stats_jk[c]["SEMA3E_ci95"] for c in order_jk]
    ax_j.barh(y_pos, means_j, xerr=cis_j, height=0.72, color="#7f7f7f", edgecolor="k", lw=1.6, error_kw=dict(ecolor="k", lw=1.6, capsize=4))
    ax_j.set_yticks(y_pos)
    ax_j.set_yticklabels(labels_jk, fontsize=9.5)
    ax_j.invert_yaxis()
    ax_j.xaxis.tick_top()
    ax_j.set_xticks([0.0, 0.5])
    ax_j.set_xlim(0.0, 0.58)
    ax_j.spines[["bottom", "right"]].set_visible(False)
    ax_j.spines["top"].set_linewidth(1.2)
    ax_j.spines["left"].set_linewidth(1.2)
    ax_j.set_ylabel("Cell types", fontsize=10)
    ax_j.set_title("SEMA3E expression\nin snRNA-seq data", fontsize=10, pad=18)
    ax_j.text(-0.55, 1.24, "J", transform=ax_j.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel K: SEMA5A horizontal barplot (x-axis on top)
    ax_k = fig.add_subplot(gs[1])
    means_k = [stats_jk[c]["SEMA5A_mean"] for c in order_jk]
    cis_k = [stats_jk[c]["SEMA5A_ci95"] for c in order_jk]
    ax_k.barh(y_pos, means_k, xerr=cis_k, height=0.72, color="#7f7f7f", edgecolor="k", lw=1.6, error_kw=dict(ecolor="k", lw=1.6, capsize=4))
    ax_k.set_yticks(y_pos)
    ax_k.set_yticklabels(labels_jk, fontsize=9.5)
    ax_k.invert_yaxis()
    ax_k.xaxis.tick_top()
    ax_k.set_xticks([0, 1])
    ax_k.set_xlim(0.0, max(1.22, max(means_k) * 1.15))
    ax_k.spines[["bottom", "right"]].set_visible(False)
    ax_k.spines["top"].set_linewidth(1.2)
    ax_k.spines["left"].set_linewidth(1.2)
    ax_k.set_ylabel("Cell types", fontsize=10)
    ax_k.set_title("SEMA5A expression\nin snRNA-seq data", fontsize=10, pad=18)
    ax_k.text(-0.55, 1.24, "K", transform=ax_k.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel M: PENK & TAC1 boxen plots stacked
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], hspace=0.52)
    for row_i, gene in enumerate(["PENK", "TAC1"]):
        ax_m = fig.add_subplot(gs_m[row_i])
        sns.boxenplot(
            data=df,
            x="cat",
            y=gene,
            order=order_m,
            color="#3274a1",
            width=0.5,
            flier_kws=dict(marker="o", s=6, facecolor="none", edgecolor="#666666", alpha=0.6),
            ax=ax_m,
        )
        ax_m.set_xticklabels(labels_m, fontsize=8.5)
        ax_m.set_xlabel("")
        ax_m.set_ylabel(f"{gene} expression\n(log1p normalized)", fontsize=8.5)
        ax_m.set_ylim(-0.05, 5.1)
        ax_m.set_yticks([0, 2, 4])
        ax_m.spines[["top", "right"]].set_visible(False)
        if row_i == 0:
            ax_m.set_title("PENK & TAC1 snRNA-seq (Allen, human data)", fontsize=9.5, pad=10)
            ax_m.text(-0.26, 1.32, "M", transform=ax_m.transAxes, fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig4jkm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "fig4jk_means_ln_cp10k1": stats_jk,
        "fig4m_quantiles_ln_cp10k1": stats_m,
        "sensitivity_subsets": sens,
        "fig4j_gpe_over_gpi_ratio": stats_jk["GPe Neurons"]["SEMA3E_mean"] / max(stats_jk["GPi Neurons"]["SEMA3E_mean"], 1e-9),
        "fig4k_gpi_over_gpe_ratio": stats_jk["GPi Neurons"]["SEMA5A_mean"] / max(stats_jk["GPe Neurons"]["SEMA5A_mean"], 1e-9),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
