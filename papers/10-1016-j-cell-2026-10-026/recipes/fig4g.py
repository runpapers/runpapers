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
"""Reproduce Figure 4G: 22x22 pairwise age-DE signed Spearman rho-squared heatmap across CaH and DFC contexts."""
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
from matplotlib.colors import Normalize
import numpy as np

from _track3_de import (
    CELLTYPES_18,
    cie_lab_d65_diverging_cmap,
    fit_cell_type_dream,
    get_dirs,
    get_n_workers,
    signed_spearman_rho2,
    stream_pseudobulk_from_h5ads,
    write_metrics,
)

# Exact 22 contexts in published Figure 4G row/column order
CONTEXTS_22: list[tuple[str, str, str]] = [
    ("SPN_D1_matrix", "CaH", "SPN D1 matrix CaH"),
    ("SPN_D2_matrix", "CaH", "SPN D2 matrix CaH"),
    ("SPN_D1_striosome", "CaH", "SPN D1 striosome CaH"),
    ("SPN_D2_striosome", "CaH", "SPN D2 striosome CaH"),
    ("glut_L4_IT", "DFC", "glut L4 IT DFC"),
    ("glut_L5_IT", "DFC", "glut L5 IT DFC"),
    ("glut_L23_IT", "DFC", "glut L23 IT DFC"),
    ("glut_L6_IT", "DFC", "glut L6 IT DFC"),
    ("GABA_VIP", "DFC", "GABA VIP DFC"),
    ("GABA_LAMP5", "DFC", "GABA LAMP5 DFC"),
    ("GABA_TAC3-PLPP4", "CaH", "GABA TAC3-PLPP4 CaH"),
    ("GABA_PTHLH-PVALB", "CaH", "GABA PTHLH-PVALB CaH"),
    ("GABA_PVALB", "DFC", "GABA PVALB DFC"),
    ("GABA_SST", "DFC", "GABA SST DFC"),
    ("microglia", "CaH", "microglia CaH"),
    ("microglia", "DFC", "microglia DFC"),
    ("oligodendrocyte", "CaH", "oligodendrocyte CaH"),
    ("oligodendrocyte", "DFC", "oligodendrocyte DFC"),
    ("OPC", "CaH", "OPC CaH"),
    ("OPC", "DFC", "OPC DFC"),
    ("astrocyte", "CaH", "astrocyte CaH"),
    ("astrocyte", "DFC", "astrocyte DFC"),
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_workers = get_n_workers()
    gtf_path = data_dir / "gencode.v43.annotation.gtf.gz"

    counts_by_ct, meta_by_ct, gene_df = stream_pseudobulk_from_h5ads(
        data_dir, target_cell_types=CELLTYPES_18, gtf_path=gtf_path
    )

    # Fit region-specific age slopes per cell type
    reg_tables = {}
    for ct in CELLTYPES_18:
        df_r, _ = fit_cell_type_dream(
            counts_by_ct[ct], meta_by_ct[ct], gene_df,
            region_slopes=True, n_workers=n_workers,
        )
        reg_tables[ct] = df_r.set_index("gene_id")

    n_ctx = len(CONTEXTS_22)
    mat = np.ones((n_ctx, n_ctx), dtype=np.float64)
    for i in range(n_ctx):
        ct1, r1, _ = CONTEXTS_22[i]
        df1 = reg_tables[ct1]
        c1_lfc, c1_fdr = f"age_region{r1}_logFC", f"age_region{r1}_FDR"
        for j in range(i + 1, n_ctx):
            ct2, r2, _ = CONTEXTS_22[j]
            df2 = reg_tables[ct2]
            c2_lfc, c2_fdr = f"age_region{r2}_logFC", f"age_region{r2}_FDR"
            sr2, _ = signed_spearman_rho2(df1, c1_lfc, c1_fdr, df2, c2_lfc, c2_fdr, fdr_cutoff=0.05)
            mat[i, j] = sr2
            mat[j, i] = sr2

    labels = [lbl for _, _, lbl in CONTEXTS_22]
    cmap_full = cie_lab_d65_diverging_cmap(neg_hex="#4682B4", mid_hex="#FFFFFF", pos_hex="#FF8C00", n_bins=512)

    fig = plt.figure(figsize=(9.2, 9.6), dpi=300, facecolor="white")
    ax = fig.add_axes([0.05, 0.28, 0.64, 0.64])
    im = ax.imshow(mat, cmap=cmap_full, vmin=-1.0, vmax=1.0, aspect="equal", interpolation="nearest")

    # Crisp light-gray cell borders matching ComplexHeatmap rect_gp = gpar(col="grey85", lwd=1)
    ax.set_xticks(np.arange(-0.5, n_ctx, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_ctx, 1.0), minor=True)
    ax.grid(which="minor", color="#D9D9D9", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(np.arange(n_ctx))
    ax.set_xticklabels(labels, rotation=90, ha="center", va="top", fontsize=10.5)
    ax.yaxis.tick_right()
    ax.set_yticks(np.arange(n_ctx))
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.tick_params(which="major", length=0, pad=5)
    for spn in ax.spines.values():
        spn.set_color("#D9D9D9")
        spn.set_linewidth(0.8)

    # Bottom-right colorbar from 0 to 1 using the positive half of the CIE Lab D65 ramp (matching Figure 4G)
    pos_colors = cmap_full(np.linspace(0.5, 1.0, 256))
    from matplotlib.colors import ListedColormap
    cmap_pos = ListedColormap(pos_colors)
    cax = fig.add_axes([0.74, 0.05, 0.015, 0.16])
    sm = plt.cm.ScalarMappable(cmap=cmap_pos, norm=Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=9.5)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#999999")
    fig.text(0.735, 0.228, "Spearman $\\rho^2$\nof age DE $\\log_2$ FC", ha="left", va="bottom", fontsize=10.5, color="black")

    fig.text(0.015, 0.985, "G", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig4g.png", dpi=300)
    fig.savefig(out_dir / "fig4g.pdf")
    plt.close(fig)

    idx = {(ct, r): i for i, (ct, r, _) in enumerate(CONTEXTS_22)}
    metrics = {
        "n_celltype_region_contexts": n_ctx,
        "rho2_spn_d1m_vs_d2m_cah": float(mat[idx[("SPN_D1_matrix", "CaH")], idx[("SPN_D2_matrix", "CaH")]]),
        "rho2_spn_d1m_vs_d1s_cah": float(mat[idx[("SPN_D1_matrix", "CaH")], idx[("SPN_D1_striosome", "CaH")]]),
        "rho2_spn_d1m_vs_d2s_cah": float(mat[idx[("SPN_D1_matrix", "CaH")], idx[("SPN_D2_striosome", "CaH")]]),
        "rho2_glut_l23_vs_l6_dfc": float(mat[idx[("glut_L23_IT", "DFC")], idx[("glut_L6_IT", "DFC")]]),
        "rho2_microglia_cah_vs_dfc": float(mat[idx[("microglia", "CaH")], idx[("microglia", "DFC")]]),
        "rho2_oligo_cah_vs_dfc": float(mat[idx[("oligodendrocyte", "CaH")], idx[("oligodendrocyte", "DFC")]]),
        "rho2_opc_cah_vs_dfc": float(mat[idx[("OPC", "CaH")], idx[("OPC", "DFC")]]),
        "rho2_astro_cah_vs_dfc": float(mat[idx[("astrocyte", "CaH")], idx[("astrocyte", "DFC")]]),
        "rho2_opc_vs_astro_cah": float(mat[idx[("OPC", "CaH")], idx[("astrocyte", "CaH")]]),
        "rho2_spn_d1m_vs_microglia_cah": float(mat[idx[("SPN_D1_matrix", "CaH")], idx[("microglia", "CaH")]]),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
