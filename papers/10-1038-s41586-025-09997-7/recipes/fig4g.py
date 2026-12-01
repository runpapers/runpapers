# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 4G: Exact df=3 rank smoothing-spline RG gene heatmap along clonal pseudotime."""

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
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import DONORS_8, compute_clonal_pseudotime

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 29-gene order from published Figure 4G and lineage_pseudotime_monocles.Rmd L247-250
GENES_29 = [
    "FABP7", "CLU", "PTN", "SGK3", "LINGO2", "GLI3", "NEDD4L", "TENM4", "LRRC7", "MOXD1", "TENM1",
    "SYNE2", "HMGA2", "BMP7", "NEUROD2", "NEUROD6", "HES6", "SOX4", "ASCL1", "DLX2", "EGFR",
    "GSX2", "OLIG2", "NHS", "LUZP2", "NTRK2", "DCLK1", "ID3", "PDGFA",
]


def smooth_spline_df3_rank(y_mat: np.ndarray, *, df: float = 3.0, n_basis: int = 35, n_grid: int = 200) -> np.ndarray:
    """Exact penalized cubic smoothing spline over rank index 1..N with trace(S) = df.

    Matches R's smooth.spline(x, df=3)$y via generalized eigendecomposition of the
    integrated second-derivative curvature penalty against the cubic B-spline Gram matrix.
    """
    n_obs, _ = y_mat.shape
    t_obs = np.linspace(0.0, 1.0, n_obs)
    inner = np.linspace(0.0, 1.0, n_basis - 2)[1:-1]
    knots = np.concatenate([[0.0] * 4, inner, [1.0] * 4])
    n_k = len(knots) - 4

    basis = BSpline.design_matrix(t_obs, knots, 3).toarray()
    t_quad = np.linspace(0.0, 1.0, 400)
    b2 = BSpline(knots, np.eye(n_k), 3).derivative(2)(t_quad)
    omega = (b2.T @ b2) / len(t_quad)
    btb = basis.T @ basis

    eigvals, eigvecs = eigh(omega, btb)
    eigvals = np.maximum(eigvals, 0.0)
    eigvals[:2] = 0.0  # Constant and linear modes have zero second derivative

    log_lam = brentq(
        lambda lv: float(np.sum(1.0 / (1.0 + np.exp(lv) * eigvals))) - df,
        -30.0,
        40.0,
    )
    shrink = 1.0 / (1.0 + np.exp(log_lam) * eigvals)
    coef = eigvecs @ (shrink[:, None] * (eigvecs.T @ (basis.T @ y_mat)))

    t_out = np.linspace(0.0, 1.0, n_grid)
    basis_out = BSpline.design_matrix(t_out, knots, 3).toarray()
    fitted = (basis_out @ coef).T
    sd = np.maximum(fitted.std(axis=1, ddof=1, keepdims=True), 1e-12)
    return (fitted - fitted.mean(axis=1, keepdims=True)) / sd


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    pt_all, _, _ = compute_clonal_pseudotime(
        np.asarray(hc.obsm["X_umap"], dtype=np.float64),
        hc.obs["Clonal cluster"].astype(str).to_numpy(),
        seed=1234,
    )
    pt_lookup = pd.Series(pt_all, index=hc.obs_names.astype(str)).to_dict()

    adata = ad.read_h5ad(DATA_DIR / "GSE284197_merged.h5ad", backed="r")
    m_obs = adata.obs[["species", "class", "supervised_name", "individual", "unique_clone"]].copy()
    var_names = [str(v) for v in adata.var_names]

    # Methods p. 738: subset cells in the Radial Glia class from multicellular clones (8 human donors)
    rg_mask = (
        (m_obs["species"].astype(str) == "human")
        & (m_obs["class"].astype(str) == "Radial Glia")
        & (m_obs["individual"].astype(str).isin(DONORS_8))
        & (m_obs["unique_clone"].astype(str).isin(pt_lookup))
    ).to_numpy()
    rg_idx = np.where(rg_mask)[0]
    rg_pt = m_obs.iloc[rg_idx]["unique_clone"].astype(str).map(pt_lookup).to_numpy(dtype=np.float64)

    gene_idx = [var_names.index(g) for g in GENES_29]
    x_sub = adata.X[rg_idx, :]
    if sp.issparse(x_sub):
        row_sums = np.asarray(x_sub.sum(axis=1)).ravel().astype(np.float64)
        x_29 = x_sub[:, gene_idx].toarray().astype(np.float64)
    else:
        row_sums = np.asarray(x_sub.sum(axis=1), dtype=np.float64)
        x_29 = np.asarray(x_sub[:, gene_idx], dtype=np.float64)
    adata.file.close()

    # Seurat LogNormalize
    x_log = np.log1p(x_29 / np.maximum(row_sums[:, None], 1.0) * 1e4)

    order = np.argsort(rg_pt, kind="mergesort")
    x_ord = x_log[order]
    pt_ord = rg_pt[order]

    n_grid = 200
    mat = smooth_spline_df3_rank(x_ord, df=3.0, n_grid=n_grid)

    summary_rows = []
    for i, gene in enumerate(GENES_29):
        z = mat[i]
        rho = float(spearmanr(pt_ord, x_ord[:, i]).statistic)
        summary_rows.append({
            "gene": gene,
            "early_z_mean": round(float(z[: n_grid // 4].mean()), 4),
            "late_z_mean": round(float(z[3 * n_grid // 4 :].mean()), 4),
            "spearman_rho": round(rho, 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "rg_pseudotime_genes.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.2, 6.8), dpi=300)
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="Spectral_r",
        vmin=-2.0,
        vmax=2.0,
        interpolation="bilinear",
    )
    ax.set_yticks(np.arange(len(GENES_29)))
    ax.set_yticklabels(GENES_29, fontsize=8.0)
    ax.yaxis.tick_right()
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.annotate(
        "",
        xy=(0.82, -0.025),
        xytext=(0.0, -0.025),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 1.1},
        clip_on=False,
    )
    ax.text(0.0, -0.055, "Pseudotime", transform=ax.transAxes, ha="left", va="top", fontsize=9)

    cax = fig.add_axes([0.82, 0.44, 0.045, 0.14])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.set_title("Z score", fontsize=8.2, pad=6)

    fig.subplots_adjust(left=0.05, right=0.63, top=0.98, bottom=0.08)
    fig.savefig(OUT_DIR / "fig4g.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4g.pdf")
    plt.close(fig)

    by_gene = summary_df.set_index("gene")
    metrics = {
        "n_genes_plotted": len(GENES_29),
        "n_rg_cells": int(len(rg_idx)),
        "gli3_early_gt_late": bool(by_gene.loc["GLI3", "early_z_mean"] > by_gene.loc["GLI3", "late_z_mean"]),
        "egfr_late_gt_early": bool(by_gene.loc["EGFR", "late_z_mean"] > by_gene.loc["EGFR", "early_z_mean"]),
        "pdgfa_late_gt_early": bool(by_gene.loc["PDGFA", "late_z_mean"] > by_gene.loc["PDGFA", "early_z_mean"]),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
