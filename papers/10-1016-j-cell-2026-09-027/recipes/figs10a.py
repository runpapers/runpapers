#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S10A: Paired MERFISH+ vs snRNA-seq log1p z-score marker heatmap across
7 immune/immune-related subtypes (ImAstro, ImOligo, Microglia, Monocyte, T cell, B cell, BAM).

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
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np

from _track2_common import (
    SIX_SECTION_ORDER,
    get_dirs,
    load_hmba_snrna_genes,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    log2_cpm1_to_ln_cp10k1,
    write_metrics,
)

# Exact 51 marker genes top-to-bottom from published Figure S10A
S10A_GENES = [
    # ImAstro (7)
    "AQP4", "SPARCL1", "SORBS1", "PSD2", "RGMA", "GLIS3", "NTRK3",
    # ImOligo (9)
    "MAP7", "SYNJ2", "MOG", "MOBP", "CDK18", "MBP", "NCAM1", "SOX10", "BCAS1",
    # Microglia (5)
    "DOCK8", "C3", "RBM6", "ADAM28", "SYNDIG1",
    # Monocyte (5)
    "DOCK5", "ADAMTS9", "SULF2", "MYH11", "SVIL",
    # T cell (10)
    "ATP2A3", "CD44", "IGF2", "HLA-E", "BCL11B", "LCK", "IQGAP2", "CD96", "PTK2B", "RASGRP1",
    # B cell (9)
    "COL19A1", "APBB1IP", "ADGRL4", "NPFFR2", "RELN", "SLC6A3", "DLK1", "TMEM44", "BAIAP3",
    # BAM (6)
    "RBM47", "SIGLEC1", "DAB2", "WLS", "CD163", "NRP2",
]

# (display_name, merfish_group, hmba_group, header_color)
SUBTYPE_SPECS = [
    ("ImAstro", "ImAstro", "ImAstro", "#0000FF"),
    ("ImOligo", "ImOligo", "ImOligo", "#808000"),
    ("Microglia", "Microglia", "Microglia", "#B02169"),
    ("Monocyte", "Monocyte", "Monocyte", "#e6194B"),
    ("T cell", "T cells", "T cell", "#835019"),
    ("B cell", "B cells", "B cell", "#59691F"),
    ("BAM", "BAM", "BAM", "#000075"),
]


def row_zscore(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (mat - mu) / sd


def main() -> None:
    data_dir, out_dir = get_dirs()
    n_g = len(S10A_GENES)
    n_st = len(SUBTYPE_SPECS)

    # 1. Accumulate MERFISH+ means across all 6 Dryad sections for the 7 target subtypes
    mer_groups = [s[1] for s in SUBTYPE_SPECS]
    mer_g_idx = {g: i for i, g in enumerate(mer_groups)}
    mer_sums = np.zeros((n_g, n_st), dtype=np.float64)
    mer_cnts = np.zeros(n_st, dtype=np.int64)

    for sec in SIX_SECTION_ORDER:
        obs, _ = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)
        grp = obs["Group"].astype(str).to_numpy()
        keep_m = np.isin(grp, mer_groups)
        ridx = np.nonzero(keep_m)[0]
        if len(ridx) == 0:
            continue
        X = load_merfish_gene_matrix(data_dir, sec, S10A_GENES, row_indices=ridx, use_raw=False)
        sub_g = grp[ridx]
        for gname, gi in mer_g_idx.items():
            mg = sub_g == gname
            if np.any(mg):
                mer_sums[:, gi] += X[mg].sum(axis=0)
                mer_cnts[gi] += int(np.sum(mg))

    mer_means = mer_sums / np.maximum(mer_cnts[None, :], 1)
    mer_z = row_zscore(mer_means)

    # 2. Stream HMBA human snRNA-seq means for the 7 target subtypes (ln(1+CP10K))
    hmba_groups = [s[2] for s in SUBTYPE_SPECS]
    expr_log2, groups_h, found_h = load_hmba_snrna_genes(data_dir, S10A_GENES, target_groups=hmba_groups)
    expr_ln = log2_cpm1_to_ln_cp10k1(expr_log2)
    fmap = {g: i for i, g in enumerate(found_h)}

    sn_means = np.zeros((n_g, n_st), dtype=np.float64)
    sn_cnts = np.zeros(n_st, dtype=np.int64)
    for gi, (_, _, hname, _) in enumerate(SUBTYPE_SPECS):
        mh = groups_h == hname
        sn_cnts[gi] = int(np.sum(mh))
        if np.any(mh):
            for row_i, gene in enumerate(S10A_GENES):
                if gene in fmap:
                    sn_means[row_i, gi] = float(expr_ln[mh, fmap[gene]].mean())

    sn_z = row_zscore(sn_means)

    # Interleave 14 columns: [MERFISH+_0, snRNA_0, MERFISH+_1, snRNA_1, ...]
    mat_14 = np.zeros((n_g, 2 * n_st), dtype=np.float64)
    for i in range(n_st):
        mat_14[:, 2 * i] = mer_z[:, i]
        mat_14[:, 2 * i + 1] = sn_z[:, i]

    # Per-subtype MERFISH+ vs snRNA-seq correlation across the 51 genes
    corrs = {}
    for i, (dname, _, _, _) in enumerate(SUBTYPE_SPECS):
        corrs[dname] = float(np.corrcoef(mer_z[:, i], sn_z[:, i])[0, 1])

    # Render Figure S10A matching published layout
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(6.8, 10.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.045, 0.955], width_ratios=[0.74, 0.26], hspace=0.0, wspace=0.06, left=0.22, right=0.97, top=0.92, bottom=0.03)

    # Top color bar header
    ax_top = fig.add_subplot(gs[0, 0])
    for i, (_, _, _, col) in enumerate(SUBTYPE_SPECS):
        ax_top.add_patch(patches.Rectangle((2 * i, 0), 1, 1, facecolor=col, edgecolor="white", lw=1.2))
        ax_top.add_patch(patches.Rectangle((2 * i + 1, 0), 1, 1, facecolor=col, edgecolor="white", lw=1.2))
    for i in range(n_st + 1):
        ax_top.axvline(2 * i, color="k", lw=2.0)
    ax_top.set_xlim(0, 2 * n_st)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    # Pointer lines for MERFISH+ and snRNA-seq on first pair
    ax_top.annotate(
        "MERFISH+",
        xy=(0.5, 1.0),
        xytext=(-1.6, 2.0),
        ha="center",
        va="bottom",
        fontsize=10.5,
        arrowprops=dict(arrowstyle="-", color="k", lw=2.6),
    )
    ax_top.annotate(
        "snRNA-seq",
        xy=(1.5, 1.0),
        xytext=(2.9, 2.0),
        ha="center",
        va="bottom",
        fontsize=10.5,
        arrowprops=dict(arrowstyle="-", color="k", lw=2.6),
    )
    ax_top.text(-0.42, 2.35, "A", transform=ax_top.transAxes, fontsize=16, fontweight="bold", va="bottom")

    # Main 51 x 14 heatmap
    ax_hm = fig.add_subplot(gs[1, 0])
    im = ax_hm.imshow(mat_14, cmap="coolwarm", vmin=-1.5, vmax=1.5, aspect="auto", interpolation="nearest")
    ax_hm.set_yticks(np.arange(n_g))
    ax_hm.set_yticklabels(S10A_GENES, fontsize=8.5, style="italic")
    ax_hm.set_xticks([])
    ax_hm.tick_params(axis="y", length=2, pad=2)
    for i in range(n_st):
        ax_hm.axvline(2 * i + 0.5, color="white", lw=1.1)
    for i in range(n_st + 1):
        ax_hm.axvline(2 * i - 0.5, color="k", lw=1.8)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    # Right column: colorbar (middle) + Immune subtypes legend (bottom)
    ax_leg = fig.add_subplot(gs[1, 1])
    ax_leg.axis("off")
    pos_r = ax_leg.get_position()
    cax = fig.add_axes([pos_r.x0 + 0.02, pos_r.y0 + 0.28 * pos_r.height, 0.022, 0.22 * pos_r.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    cb.set_label("log1p z-score", fontsize=10, labelpad=6)
    cb.ax.tick_params(labelsize=8.5)
    cb.outline.set_visible(False)

    leg_handles = [patches.Patch(facecolor=col, edgecolor="none", label=dname) for dname, _, _, col in SUBTYPE_SPECS]
    ax_leg.legend(
        handles=leg_handles,
        title="Immune subtypes",
        loc="lower left",
        bbox_to_anchor=(-0.05, 0.0),
        frameon=False,
        fontsize=9.5,
        title_fontsize=10,
        handlelength=1.1,
        handleheight=1.1,
    )

    fig.savefig(out_dir / "figs10a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_genes": n_g,
        "n_subtypes": n_st,
        "merfish_cell_counts": {SUBTYPE_SPECS[i][0]: int(mer_cnts[i]) for i in range(n_st)},
        "snrna_cell_counts": {SUBTYPE_SPECS[i][0]: int(sn_cnts[i]) for i in range(n_st)},
        "merfish_vs_snrna_pearson_r_by_subtype": corrs,
        "mean_merfish_vs_snrna_r": float(np.mean(list(corrs.values()))),
        "overall_matrix_pearson_r": float(np.corrcoef(mer_z.ravel(), sn_z.ravel())[0, 1]),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
