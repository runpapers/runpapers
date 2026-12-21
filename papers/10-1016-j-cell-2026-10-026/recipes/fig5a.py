#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 5A: 150-donor x 56-gene caudate D1 matrix SPN aging heatmap across 7 biological pathway blocks."""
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
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats

from _track3_ageclock import get_dirs, stream_cah_donor_pseudobulk, write_metrics

PATHWAY_BLOCKS: list[tuple[str, list[str]]] = [
    ("Synaptic signaling/function", ["PTPRT", "SYT6", "ASTN2", "SERPINE2", "NOG", "HOMER1", "CSMD2", "KCNQ3"]),
    ("Dendrite/spine-associated\ngenes", ["ENC1", "TAGLN3", "DAB1", "EGR2", "RELN", "DCLK1", "RTN4", "LYPLA2"]),
    ("cAMP/G-protein signaling", ["PKIA", "RGS2", "GAREM1", "NRG1", "SH3RF3", "DNAJC27", "DUSP6", "SH3RF2"]),
    ("Ion transport and membrane\nsignaling", ["PID1", "PLCL2", "GRID2", "TRPM3", "GRM3", "FKBP1B", "ANO3", "ATP1B3"]),
    ("Cilium/axoneme-associated\ngenes", ["DNAI7", "DZIP1L", "DNMBP", "WDR19", "TBC1D14", "TTC29", "BBS1", "SEPTIN6"]),
    ("DNA repair", ["EP400", "SWI5", "SLF2", "SPIRE1", "RTEL1", "CUL4A", "NEK11", "MRNIP"]),
    ("Immune/interferon-associated\ngenes", ["PTGDR", "SERPING1", "MARCHF8", "BTN3A3", "UNC13D", "MICA", "RSAD2", "NR1H3"]),
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    counts_by_ct, donors_by_ct, ages_by_ct, gene_df = stream_cah_donor_pseudobulk(
        data_dir, target_cell_types=["SPN_D1_matrix"], gtf_path=None
    )

    counts = counts_by_ct["SPN_D1_matrix"]
    donors = donors_by_ct["SPN_D1_matrix"]
    ages = ages_by_ct["SPN_D1_matrix"]

    # Sort donors strictly by (age, donor_internal_id)
    order = sorted(range(len(donors)), key=lambda i: (ages[i], donors[i]))
    counts = counts[:, order]
    donors = [donors[i] for i in order]
    ages = ages[order]
    n_donors = len(donors)

    # Donor-level TPM across all expressed genes
    col_sums = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
    tpm_all = counts / col_sums * 1e6

    # Map gene symbols to rows (if duplicate symbol, sum counts/TPM cleanly)
    sym_to_rows: dict[str, list[int]] = {}
    for idx, sym in enumerate(gene_df["gene_symbol"].astype(str).tolist()):
        sym_to_rows.setdefault(sym, []).append(idx)

    all_genes = [g for _, glist in PATHWAY_BLOCKS for g in glist]
    n_genes = len(all_genes)
    tpm_56 = np.zeros((n_genes, n_donors), dtype=np.float64)
    for r, sym in enumerate(all_genes):
        rows = sym_to_rows.get(sym)
        if not rows:
            raise KeyError(f"Gene {sym} not found in CaH var gene_symbol")
        tpm_56[r, :] = tpm_all[rows, :].sum(axis=0)

    # Per-gene 10th-90th percentile normalization clipped to [0, 1]
    p10 = np.quantile(tpm_56, 0.10, axis=1, keepdims=True)
    p90 = np.quantile(tpm_56, 0.90, axis=1, keepdims=True)
    denom = np.where((p90 - p10) == 0.0, 1.0, p90 - p10)
    scaled = np.clip((tpm_56 - p10) / denom, 0.0, 1.0)

    # Spearman age correlations per gene
    rhos = np.array([float(stats.spearmanr(ages, tpm_56[r, :]).statistic) for r in range(n_genes)])
    n_down_neg = int(np.sum(rhos[:32] < 0.0))
    n_up_pos = int(np.sum(rhos[32:] > 0.0))

    # Decade grouping: 20s (<30), 30s..80s, 90+ (>=90)
    dec_code = np.minimum((ages // 10).astype(int), 9)
    decade_bins = [2, 3, 4, 5, 6, 7, 8, 9]
    decade_slices = []
    decade_counts = []
    for d in decade_bins:
        idx = np.where(dec_code == d)[0]
        if len(idx) > 0:
            decade_slices.append((d, int(idx[0]), int(idx[-1]) + 1))
            decade_counts.append(len(idx))

    # Plot 7 pathway blocks x 8 decade strips with crisp white gaps
    fig = plt.figure(figsize=(13.5, 8.2), dpi=300, facecolor="white")
    # Reserve left strip for colorbar, main grid for heatmap, right space for gene + pathway labels
    gs = gridspec.GridSpec(
        nrows=len(PATHWAY_BLOCKS),
        ncols=len(decade_slices),
        width_ratios=[e - s for _, s, e in decade_slices],
        height_ratios=[len(gl) for _, gl in PATHWAY_BLOCKS],
        left=0.085,
        right=0.71,
        top=0.92,
        bottom=0.09,
        wspace=0.04,
        hspace=0.08,
    )

    cmap = plt.get_cmap("viridis")
    im_ref = None
    for b_idx, (block_label, glist) in enumerate(PATHWAY_BLOCKS):
        r0 = b_idx * 8
        r1 = r0 + len(glist)
        for d_idx, (dec_val, c0, c1) in enumerate(decade_slices):
            ax = fig.add_subplot(gs[b_idx, d_idx])
            sub = scaled[r0:r1, c0:c1]
            im_ref = ax.imshow(sub, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_visible(False)

            # Bottom decade tick labels (leave 20s unlabelled matching Figure 5A)
            if b_idx == len(PATHWAY_BLOCKS) - 1 and dec_val >= 3:
                lbl = "90+" if dec_val == 9 else f"{dec_val * 10}s"
                ax.set_xlabel(lbl, fontsize=11, labelpad=6, color="black")

            # Right gene labels and pathway block annotations on rightmost strip
            if d_idx == len(decade_slices) - 1:
                ax.yaxis.tick_right()
                ax.set_yticks(np.arange(len(glist)))
                ax.set_yticklabels(glist, fontsize=8.2, color="black")
                ax.tick_params(axis="y", length=0, pad=3)
                bbox = ax.get_position()
                fig.text(
                    0.795,
                    0.5 * (bbox.y0 + bbox.y1),
                    block_label,
                    ha="left",
                    va="center",
                    fontsize=11.0,
                    color="black",
                )

    # Top title above heatmap
    fig.text(0.085, 0.945, "Caudate D1 matrix SPNs", fontsize=13.5, ha="left", va="bottom", color="black")
    fig.text(0.398, 0.025, "Donors ordered by age", fontsize=12.5, ha="center", va="bottom", color="black")

    # Vertical colorbar on top-left matching Figure 5A
    cax = fig.add_axes([0.045, 0.74, 0.011, 0.18])
    cbar = fig.colorbar(im_ref, cax=cax, ticks=[0, 1])
    cbar.ax.set_yticklabels(["0", "1"], fontsize=10)
    cbar.outline.set_linewidth(0.6)

    fig.text(0.012, 0.985, "A", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.savefig(out_dir / "fig5a.png", dpi=300)
    fig.savefig(out_dir / "fig5a.pdf")
    plt.close(fig)

    metrics = {
        "n_donors": n_donors,
        "n_genes": n_genes,
        "n_pathway_blocks": len(PATHWAY_BLOCKS),
        "n_down_blocks_negative_age_corr": n_down_neg,
        "n_up_blocks_positive_age_corr": n_up_pos,
        "decade_counts_20s_to_90plus": decade_counts,
        "median_rho_down_blocks": float(np.median(rhos[:32])),
        "median_rho_up_blocks": float(np.median(rhos[32:])),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
