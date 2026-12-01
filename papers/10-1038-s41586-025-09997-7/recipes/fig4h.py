# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 4H: Violin plots of lineage-dependent RG-Astro genes under NR2E1 and ARX KD."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import gaussian_kde

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import DONORS_8

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENES_6 = ["SYNE2", "SGK3", "MOXD1", "TENM1", "NTRK2", "NHS"]
EARLY_GENES = ["SYNE2", "SGK3", "MOXD1", "TENM1"]
LATE_GENES = ["NTRK2", "NHS"]

CONDITIONS = [
    ("non-targeting", "NT", "#e64b35"),
    ("NR2E1", "NR2E1", "#4dbbd5"),
    ("ARX", "ARX", "#00a087"),
]


def draw_seurat_violin(ax: plt.Axes, values: np.ndarray, pos: float, color: str, width: float = 0.80) -> None:
    """Render a Seurat-style bounded KDE violin plot on [0, max(values)]."""
    if len(values) < 2 or float(np.max(values)) <= 0.0:
        ax.hlines(0.0, pos - width / 2, pos + width / 2, color="#222222", lw=0.9)
        return
    y_max = float(np.max(values))
    y_grid = np.linspace(0.0, y_max, 180)
    if float(np.std(values)) < 1e-8:
        ax.hlines(float(values[0]), pos - width / 2, pos + width / 2, color="#222222", lw=0.9)
        return
    kde = gaussian_kde(values, bw_method=0.28)
    dens = kde(y_grid)
    if float(dens.max()) > 0:
        dens = dens / float(dens.max()) * (width / 2.0)
    ax.fill_betweenx(
        y_grid,
        pos - dens,
        pos + dens,
        facecolor=color,
        edgecolor="#222222",
        linewidth=0.85,
        alpha=0.72,
    )


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc_names = set(
        clones.obs.loc[
            (clones.obs["species"].astype(str) == "human")
            & (clones.obs["batch"].astype(str).isin(DONORS_8))
        ].index.astype(str)
    )

    adata = ad.read_h5ad(DATA_DIR / "GSE284197_merged.h5ad", backed="r")
    m_obs = adata.obs[["species", "supervised_name", "individual", "unique_clone", "Gene_target"]].copy()
    var_names = [str(v) for v in adata.var_names]

    cond_keys = [k for k, _, _ in CONDITIONS]
    rg_mask = (
        (m_obs["species"].astype(str) == "human")
        & (m_obs["supervised_name"].astype(str) == "RG-Astro")
        & (m_obs["individual"].astype(str).isin(DONORS_8))
        & (m_obs["unique_clone"].astype(str).isin(hc_names))
        & (m_obs["Gene_target"].astype(str).isin(cond_keys))
    ).to_numpy()
    rg_idx = np.where(rg_mask)[0]
    targets = m_obs.iloc[rg_idx]["Gene_target"].astype(str).to_numpy()

    gene_idx = [var_names.index(g) for g in GENES_6]
    x_sub = adata.X[rg_idx, :]
    if sp.issparse(x_sub):
        row_sums = np.asarray(x_sub.sum(axis=1)).ravel().astype(np.float64)
        x_6 = x_sub[:, gene_idx].toarray().astype(np.float64)
    else:
        row_sums = np.asarray(x_sub.sum(axis=1), dtype=np.float64)
        x_6 = np.asarray(x_sub[:, gene_idx], dtype=np.float64)
    adata.file.close()

    # Seurat LogNormalize
    x_log = np.log1p(x_6 / np.maximum(row_sums[:, None], 1.0) * 1e4)

    summary_rows = []
    mean_expr: dict[tuple[str, str], float] = {}

    fig, axes = plt.subplots(1, len(GENES_6), figsize=(13.0, 1.95), dpi=300)
    for gi, (ax, gene) in enumerate(zip(axes, GENES_6)):
        g_vals = x_log[:, gi]
        for ci, (ckey, clbl, col) in enumerate(CONDITIONS):
            vals = g_vals[targets == ckey]
            mean_expr[(gene, clbl)] = float(np.mean(vals))
            summary_rows.append({
                "gene": gene,
                "condition": clbl,
                "n_cells": int(len(vals)),
                "mean_log_expr": round(float(np.mean(vals)), 4),
                "median_log_expr": round(float(np.median(vals)), 4),
                "pct_expressing": round(float(np.mean(vals > 0) * 100.0), 2),
            })
            draw_seurat_violin(ax, vals, float(ci), col)

        ax.set_title(gene, fontsize=9.2, pad=5)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([lbl for _, lbl, _ in CONDITIONS], rotation=45, ha="right", fontsize=8.0)
        ax.set_xlim(-0.55, 2.55)
        raw_max = float(np.max(g_vals))
        top_tick = max(2, int(np.floor(raw_max)))
        ax.set_ylim(-0.08, max(raw_max * 1.04, top_tick + 0.25))
        ax.set_yticks(np.arange(0, top_tick + 1, 1))
        ax.tick_params(axis="y", labelsize=8.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "rg_violin_summary.csv", index=False)

    fig.subplots_adjust(left=0.035, right=0.99, top=0.82, bottom=0.28, wspace=0.45)
    fig.savefig(OUT_DIR / "fig4h.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4h.pdf")
    plt.close(fig)

    early_ok = all(mean_expr[(g, "ARX")] > mean_expr[(g, "NR2E1")] for g in EARLY_GENES)
    late_ok = all(mean_expr[(g, "NR2E1")] > mean_expr[(g, "ARX")] for g in LATE_GENES)

    metrics = {
        "n_genes_plotted": len(GENES_6),
        "n_conditions": len(CONDITIONS),
        "early_genes_arx_gt_nr2e1": bool(early_ok),
        "late_genes_nr2e1_gt_arx": bool(late_ok),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
