# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 5B: IN subtype marker dotplot and cell-count barplot."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROW_ORDER = [
    "IN_NFIA/ST18",
    "IN_PAX6/ST18",
    "IN_CALB2/FBN2",
    "IN_CALB2/SPOCK1",
    "IN_PBX3/GRIA1",
    "IN_LMO1/RIC3",
]

MARKERS = [
    "GAD2",
    "DLX2",
    "LHX6",
    "SST",
    "NFIA",
    "ST18",
    "PAX6",
    "SP8",
    "PROX1",
    "FBN2",
    "CALB2",
    "SPOCK1",
    "PBX3",
    "TSHZ1",
    "LMO1",
    "RIC3",
]


def normalize_total_exclude_highly_expressed(X: sparse.csr_matrix) -> sparse.csr_matrix:
    """Match scanpy.pp.normalize_total(exclude_highly_expressed=True) + log1p."""
    X = X.tocsr().astype(np.float64, copy=True)
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    # Identify genes > 5% of total counts in any cell (Scanpy default max_fraction=0.05)
    indptr = X.indptr
    row_idx = np.repeat(np.arange(X.shape[0]), np.diff(indptr))
    denom = np.where(row_sums[row_idx] > 0, row_sums[row_idx], 1.0)
    hi_nz = (X.data / denom) > 0.05
    hi_genes = np.zeros(X.shape[1], dtype=bool)
    if np.any(hi_nz):
        hi_genes[X.indices[hi_nz]] = True
    if np.any(hi_genes):
        non_hi_mask = ~hi_genes[X.indices]
        eff_sums = np.bincount(row_idx[non_hi_mask], weights=X.data[non_hi_mask], minlength=X.shape[0])
    else:
        eff_sums = row_sums
    pos = eff_sums > 0
    target_sum = float(np.median(eff_sums[pos])) if np.any(pos) else 1e4
    scale = np.where(eff_sums > 0, target_sum / eff_sums, 0.0)
    X.data *= np.repeat(scale, np.diff(indptr))
    np.log1p(X.data, out=X.data)
    return X


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad")
    sub = adata[adata.obs["batch"].astype(str) == "HM2D"].copy()
    X_log = normalize_total_exclude_highly_expressed(sub.X)

    gene_idx = [sub.var_names.get_loc(g) for g in MARKERS]
    M = X_log[:, gene_idx].toarray()
    subtypes = sub.obs["subtype"].astype(str).values

    mean_mat = np.zeros((len(ROW_ORDER), len(MARKERS)), dtype=np.float64)
    frac_mat = np.zeros((len(ROW_ORDER), len(MARKERS)), dtype=np.float64)
    counts = {}

    for i, st in enumerate(ROW_ORDER):
        m = subtypes == st
        counts[st] = int(m.sum())
        mean_mat[i] = M[m].mean(axis=0)
        frac_mat[i] = (M[m] > 0).mean(axis=0)

    # standard_scale='var': min-max scale each gene across subtypes (Scanpy dotplot)
    gmin = mean_mat.min(axis=0, keepdims=True)
    gmax = mean_mat.max(axis=0, keepdims=True)
    denom = np.where((gmax - gmin) > 0, gmax - gmin, 1.0)
    scaled_mat = (mean_mat - gmin) / denom

    rows = []
    for i, st in enumerate(ROW_ORDER):
        for j, g in enumerate(MARKERS):
            rows.append(
                {
                    "subtype": st,
                    "gene": g,
                    "n_cells": counts[st],
                    "mean_log_expr": float(mean_mat[i, j]),
                    "scaled_expr": float(scaled_mat[i, j]),
                    "frac_expressing": float(frac_mat[i, j]),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "dotplot_stats.csv", index=False)

    # Check marker peak specificity and MGE marker absence
    expected_peaks = {
        "NFIA": "IN_NFIA/ST18",
        "PAX6": "IN_PAX6/ST18",
        "FBN2": "IN_CALB2/FBN2",
        "SPOCK1": "IN_CALB2/SPOCK1",
        "PBX3": "IN_PBX3/GRIA1",
        "LMO1": "IN_LMO1/RIC3",
        "RIC3": "IN_LMO1/RIC3",
    }
    peak_matches = {}
    for g, exp_st in expected_peaks.items():
        j = MARKERS.index(g)
        obs_st = ROW_ORDER[int(np.argmax(mean_mat[:, j]))]
        peak_matches[g] = (obs_st == exp_st)
    mge_max_frac = float(max(frac_mat[:, MARKERS.index("LHX6")].max(), frac_mat[:, MARKERS.index("SST")].max()))

    # Plot Figure 5B matching published layout
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 0.75,
        }
    )
    fig = plt.figure(figsize=(10.5, 3.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[16, 2.8, 2.8], wspace=0.04)
    ax_dot = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1], sharey=ax_dot)
    ax_leg = fig.add_subplot(gs[0, 2])
    ax_leg.axis("off")

    cmap = plt.get_cmap("Reds")
    norm = Normalize(vmin=0.0, vmax=1.0)
    dot_max = 0.6  # Scanpy dot_max=0.6 from refmap3_SCVI_IN.ipynb
    max_area = 260.0

    xs, ys, sizes, cols = [], [], [], []
    for i in range(len(ROW_ORDER)):
        for j in range(len(MARKERS)):
            frac_clamped = min(frac_mat[i, j], dot_max) / dot_max
            area = max(frac_clamped * max_area, 0.0)
            if frac_mat[i, j] > 0.001:
                xs.append(j)
                ys.append(i)
                sizes.append(area)
                cols.append(cmap(norm(scaled_mat[i, j])))

    ax_dot.scatter(xs, ys, s=sizes, c=cols, edgecolors="black", linewidths=0.6, zorder=3)
    ax_dot.set_xlim(-0.7, len(MARKERS) - 0.3)
    ax_dot.set_ylim(len(ROW_ORDER) - 0.5, -0.5)
    ax_dot.set_xticks(range(len(MARKERS)))
    ax_dot.set_xticklabels(MARKERS, rotation=90, fontstyle="italic", fontsize=9.5)
    ax_dot.set_yticks(range(len(ROW_ORDER)))
    ax_dot.set_yticklabels(ROW_ORDER, fontsize=9.5)

    # Barplot of cell counts
    bar_vals = [counts[st] for st in ROW_ORDER]
    ax_bar.barh(
        range(len(ROW_ORDER)),
        bar_vals,
        height=0.62,
        color="#de6b5c",
        edgecolor="black",
        linewidth=0.6,
    )
    ax_bar.set_xlim(0, max(bar_vals) * 1.48)
    ax_bar.set_xticks([])
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    for spine in ["top", "right", "bottom"]:
        ax_bar.spines[spine].set_visible(False)
    for i, v in enumerate(bar_vals):
        ax_bar.text(v + max(bar_vals) * 0.05, i, f"{v:,}", va="center", ha="left", fontsize=9)

    # Legends on right panel
    ax_leg.set_xlim(-0.05, 1.15)
    ax_leg.set_ylim(0, 1)
    ax_leg.text(0.55, 0.89, "Expression\n(%)", ha="center", va="center", fontsize=9)
    pct_ticks = [20, 40, 60, 80, 100]
    lx = np.linspace(0.08, 0.98, len(pct_ticks))
    for x0, pct in zip(lx, pct_ticks):
        s_leg = (pct / 100.0) * (max_area * 0.72)
        ax_leg.scatter([x0], [0.68], s=[s_leg], color="#999999", edgecolors="black", linewidths=0.7, clip_on=False)
        ax_leg.text(x0, 0.52, str(pct), ha="center", va="top", rotation=45, fontsize=8)

    ax_leg.text(0.55, 0.30, "Mean\nexpression", ha="center", va="center", fontsize=9)
    cax = fig.add_axes([0.815, 0.20, 0.12, 0.05])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=8.5, length=2)

    fig.subplots_adjust(left=0.14, right=0.96, top=0.95, bottom=0.26)
    fig.savefig(out_dir / "fig5b.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5b.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "n_in_nfia_st18": counts["IN_NFIA/ST18"],
        "n_in_pax6_st18": counts["IN_PAX6/ST18"],
        "n_in_calb2_fbn2": counts["IN_CALB2/FBN2"],
        "n_in_calb2_spock1": counts["IN_CALB2/SPOCK1"],
        "n_in_pbx3_gria1": counts["IN_PBX3/GRIA1"],
        "n_in_lmo1_ric3": counts["IN_LMO1/RIC3"],
        "n_cells_total": int(sum(counts.values())),
        "n_marker_genes": len(MARKERS),
        "marker_peak_subtypes_match": bool(all(peak_matches.values())),
        "mge_markers_max_frac": mge_max_frac,
        "mge_markers_absent": bool(mge_max_frac < 0.10),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
