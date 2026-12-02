# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figures 1B-D of Joung, Ma, Tay et al. (Cell 2023): 671,453-cell TF Atlas UMAPs.

Panel B: Louvain clusters (0-8) on the 671,453-cell UMAP.
Panel C: Marker expression (FBN2, TTN, LIN28A, POU5F1) on the UMAP.
Panel D: Diffusion pseudotime on the UMAP.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"
    markers = ["FBN2", "TTN", "LIN28A", "POU5F1"]

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)

        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            obs = adata.obs.copy()
            umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
            raw_var_names = list(map(str, adata.raw.var_names))
        finally:
            adata.file.close()

        marker_expr: dict[str, np.ndarray] = {}
        with h5py.File(tmp_h5, "r") as hf:
            louvain_colors = [
                c.decode("utf-8") if isinstance(c, bytes) else str(c)
                for c in hf["uns"]["louvain_colors"][()]
            ]
            raw_x = hf["raw"]["X"]
            for gene in markers:
                gi = raw_var_names.index(gene)
                marker_expr[gene] = np.asarray(raw_x[:, gi], dtype=np.float32)

    n_cells = int(len(obs))
    n_tf_isoforms = int(obs["TF"].nunique())
    louvain = obs["louvain"].astype(str).to_numpy()
    clusters = sorted(obs["louvain"].astype(str).unique(), key=lambda x: int(x))
    n_louvain_clusters = len(clusters)
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)

    diff_mask = np.isin(louvain, ["6", "7", "8"])
    stem_mask = ~diff_mask
    differentiated_clusters_6_8_cells = int(diff_mask.sum())

    ratios_lin: dict[str, float] = {}
    ratios_log: dict[str, float] = {}
    for gene in markers:
        vals_log = marker_expr[gene].astype(np.float64)
        vals_lin = np.expm1(vals_log)
        ratios_lin[gene] = float(vals_lin[diff_mask].mean() / max(vals_lin[stem_mask].mean(), 1e-12))
        ratios_log[gene] = float(vals_log[diff_mask].mean() / max(vals_log[stem_mask].mean(), 1e-12))

    dpt_diff_vs_stem_ratio = float(dpt[diff_mask].mean() / max(dpt[stem_mask].mean(), 1e-12))

    # --- Plot matching Figures 1B-D layout ---
    # Standard Reds colormap with full-range scaling for broadly expressed pluripotency markers
    # (LIN28A, POU5F1) preserves the smooth stem-to-differentiated gradient without saturation.
    expr_cmap = plt.get_cmap("Reds")
    dpt_cmap = LinearSegmentedColormap.from_list(
        "paper_reds", ["#fff7f3", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
    )
    rng = np.random.default_rng(42)
    shuffle_idx = rng.permutation(n_cells)

    fig = plt.figure(figsize=(15.5, 4.9), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.22, 1.12], wspace=0.20, left=0.04, right=0.96, top=0.88, bottom=0.10)

    # Panel B: Louvain clusters
    gs_b = gs[0].subgridspec(1, 2, width_ratios=[1.0, 0.14], wspace=0.04)
    ax_b = fig.add_subplot(gs_b[0])
    color_map = {c: louvain_colors[i % len(louvain_colors)] for i, c in enumerate(clusters)}
    code_arr = np.array([int(c) for c in louvain], dtype=np.int32)
    rgb_lut = np.array([matplotlib.colors.to_rgb(color_map[c]) for c in clusters], dtype=np.float32)
    ax_b.scatter(
        umap[shuffle_idx, 0],
        umap[shuffle_idx, 1],
        c=rgb_lut[code_arr[shuffle_idx]],
        s=0.18,
        alpha=0.85,
        edgecolors="none",
        rasterized=True,
    )
    for c in clusters:
        cm = louvain == c
        cx = float(np.median(umap[cm, 0]))
        cy = float(np.median(umap[cm, 1]))
        ax_b.text(
            cx,
            cy,
            c,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111111",
            bbox={"boxstyle": "circle,pad=0.22", "facecolor": "white", "alpha": 0.45, "edgecolor": "none"},
        )
    ax_b.set_title("Louvain clusters", fontsize=11, pad=6)
    ax_b.set_xlabel("UMAP 1", fontsize=10)
    ax_b.set_ylabel("UMAP 2", fontsize=10)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.text(-0.08, 1.07, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top")

    ax_bleg = fig.add_subplot(gs_b[1])
    ax_bleg.set_xlim(0, 1)
    ax_bleg.set_ylim(-0.6, len(clusters) - 0.4)
    ax_bleg.invert_yaxis()
    ax_bleg.axis("off")
    for i, c in enumerate(clusters):
        ax_bleg.scatter([0.45], [i], s=210, color=color_map[c], edgecolors="none")
        ax_bleg.text(0.45, i, c, ha="center", va="center", fontsize=8.5, color="#111111", fontweight="bold")

    # Panel C: 2x2 gene expression UMAPs (FBN2, TTN / LIN28A, POU5F1)
    gs_c = gs[1].subgridspec(2, 3, width_ratios=[1.0, 1.0, 0.08], wspace=0.06, hspace=0.06)
    c_positions = [(0, 0, "FBN2"), (0, 1, "TTN"), (1, 0, "LIN28A"), (1, 1, "POU5F1")]
    for idx_m, (r_i, c_i, gene) in enumerate(c_positions):
        ax = fig.add_subplot(gs_c[r_i, c_i])
        vals = marker_expr[gene]
        if gene in ("LIN28A", "POU5F1"):
            # Broadly expressed stem markers: unclipped max matches Scanpy default Reds gradient
            vmin = float(np.percentile(vals, 5.0))
            vmax = float(vals.max())
        else:
            vmin = 0.0
            vmax = float(np.percentile(vals, 99.8))
        if vmax <= vmin:
            vmax = float(vals.max()) or 1.0
        ax.scatter(
            umap[shuffle_idx, 0],
            umap[shuffle_idx, 1],
            c=vals[shuffle_idx],
            cmap=expr_cmap,
            vmin=vmin,
            vmax=vmax,
            s=0.14,
            alpha=0.85,
            edgecolors="none",
            rasterized=True,
        )
        ax.text(0.05, 0.94, gene, transform=ax.transAxes, fontsize=10, fontstyle="italic", va="top", ha="left")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx_m == 0:
            ax.text(-0.16, 1.15, "C", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")
            ax.text(1.03, 1.10, "gene expression", transform=ax.transAxes, fontsize=11, ha="center", va="bottom")
    cax_c = fig.add_subplot(gs_c[:, 2])
    sm_c = matplotlib.cm.ScalarMappable(cmap=expr_cmap, norm=matplotlib.colors.Normalize(0, 1))
    cb_c = fig.colorbar(sm_c, cax=cax_c)
    cb_c.set_ticks([0.0, 1.0])
    cb_c.set_ticklabels(["low", "high"])
    cb_c.ax.tick_params(labelsize=9, length=0)

    # Panel D: Diffusion pseudotime
    gs_d = gs[2].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.05)
    ax_d = fig.add_subplot(gs_d[0])
    dpt_order = np.argsort(dpt)
    dpt_vmax = float(np.percentile(dpt, 99.7))
    dpt_vmin = float(np.percentile(dpt, 1.0))
    ax_d.scatter(
        umap[dpt_order, 0],
        umap[dpt_order, 1],
        c=dpt[dpt_order],
        cmap=dpt_cmap,
        vmin=dpt_vmin,
        vmax=dpt_vmax,
        s=0.18,
        edgecolors="none",
        rasterized=True,
    )
    ax_d.set_title("diffusion pseudotime", fontsize=11, pad=6)
    ax_d.set_xlabel("UMAP 1", fontsize=10)
    ax_d.set_ylabel("UMAP 2", fontsize=10)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.text(-0.08, 1.07, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")
    cax_d = fig.add_subplot(gs_d[1])
    sm_d = matplotlib.cm.ScalarMappable(cmap=dpt_cmap, norm=matplotlib.colors.Normalize(0, 1))
    cb_d = fig.colorbar(sm_d, cax=cax_d)
    cb_d.set_ticks([0.0, 1.0])
    cb_d.set_ticklabels(["low", "high"])
    cb_d.ax.tick_params(labelsize=9, length=0)

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "n_cells": n_cells,
        "n_tf_isoforms": n_tf_isoforms,
        "n_louvain_clusters": n_louvain_clusters,
        "differentiated_clusters_6_8_cells": differentiated_clusters_6_8_cells,
        "fbn2_higher_in_diff": bool(ratios_lin["FBN2"] > 1.5),
        "ttn_higher_in_diff": bool(ratios_lin["TTN"] > 1.5),
        "lin28a_lower_in_diff": bool(ratios_lin["LIN28A"] < 1.0),
        "pou5f1_lower_in_diff": bool(ratios_lin["POU5F1"] < 1.0),
        "dpt_higher_in_diff": bool(dpt_diff_vs_stem_ratio > 2.0),
        "fbn2_diff_vs_stem_ratio": round(ratios_lin["FBN2"], 4),
        "ttn_diff_vs_stem_ratio": round(ratios_lin["TTN"], 4),
        "lin28a_diff_vs_stem_ratio": round(ratios_lin["LIN28A"], 4),
        "pou5f1_diff_vs_stem_ratio": round(ratios_lin["POU5F1"], 4),
        "dpt_diff_vs_stem_ratio": round(dpt_diff_vs_stem_ratio, 4),
        "log1p_ratios": {k: round(v, 4) for k, v in ratios_log.items()},
        "louvain_counts": {c: int((louvain == c).sum()) for c in clusters},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
