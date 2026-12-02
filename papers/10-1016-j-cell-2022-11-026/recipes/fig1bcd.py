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
from matplotlib.colors import LinearSegmentedColormap, PowerNorm


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def add_compact_colorbar(
    fig: plt.Figure,
    x0: float,
    y0: float,
    width: float,
    height: float,
    cmap,
) -> None:
    """Place a compact mid-height vertical low..high colorbar matching Figure 1C-D."""
    cax = fig.add_axes([x0, y0, width, height])
    cax.imshow(np.linspace(0.0, 1.0, 256)[:, None], origin="lower", aspect="auto", cmap=cmap, interpolation="bicubic")
    cax.set_xticks([])
    cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.text(0.5, -0.05, "low", transform=cax.transAxes, ha="center", va="top", rotation=90, fontsize=10)
    cax.text(0.5, 1.05, "high", transform=cax.transAxes, ha="center", va="bottom", rotation=90, fontsize=10)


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

    # --- Plot matching Figures 1B-D layout & contrast ---
    luminous_reds = LinearSegmentedColormap.from_list(
        "paper_luminous_reds",
        [
            (0.00, "#fff8f5"),
            (0.20, "#fee5d9"),
            (0.45, "#fcae91"),
            (0.72, "#fb6a4a"),
            (0.90, "#de2d26"),
            (1.00, "#a50f15"),
        ],
    )
    rng = np.random.default_rng(42)
    shuffle_idx = rng.permutation(n_cells)

    fig = plt.figure(figsize=(15.4, 4.85), dpi=250)
    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1.12, 1.12, 1.05],
        wspace=0.22,
        left=0.04, right=0.955, top=0.88, bottom=0.10,
    )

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
        s=0.16,
        alpha=0.88,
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
    ax_b.text(-0.09, 1.08, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top")

    ax_bleg = fig.add_subplot(gs_b[1])
    ax_bleg.set_xlim(0, 1)
    ax_bleg.set_ylim(-0.6, len(clusters) - 0.4)
    ax_bleg.invert_yaxis()
    ax_bleg.axis("off")
    for i, c in enumerate(clusters):
        ax_bleg.scatter([0.45], [i], s=210, color=color_map[c], edgecolors="none")
        ax_bleg.text(0.45, i, c, ha="center", va="center", fontsize=8.5, color="#111111", fontweight="bold")

    # Panel C: 2x2 gene expression UMAPs (FBN2, TTN / LIN28A, POU5F1) on uncentered linear CP10K (expm1(raw/X)):
    # - FBN2 & TTN: shuffled pale-cream background + top 1.2% ascending overlay (vmax = p99.85 / p99.9)
    #   keeps the stem-cell core pale cream while differentiated tendrils 6-8 pop in razor-sharp crimson.
    # - LIN28A & POU5F1: ascending draw order on linear CP10K brings out the cluster-2 crimson peak fading
    #   smoothly across clusters 1, 3, 0 to pale cream in cluster 4 and tendrils 6-8.
    gs_c = gs[1].subgridspec(2, 2, wspace=0.055, hspace=0.055)
    c_positions = [(0, 0, "FBN2"), (0, 1, "TTN"), (1, 0, "LIN28A"), (1, 1, "POU5F1")]
    c_axes = []
    for idx_m, (r_i, c_i, gene) in enumerate(c_positions):
        ax = fig.add_subplot(gs_c[r_i, c_i])
        c_axes.append(ax)
        vals_lin = np.expm1(marker_expr[gene].astype(np.float64))
        ord_i = np.argsort(vals_lin, kind="mergesort")
        if gene in ("FBN2", "TTN"):
            vmax = float(np.percentile(vals_lin, 99.85 if gene == "FBN2" else 99.9))
            ax.scatter(
                umap[shuffle_idx, 0],
                umap[shuffle_idx, 1],
                c=vals_lin[shuffle_idx],
                cmap=luminous_reds,
                vmin=0.0,
                vmax=vmax,
                s=0.12,
                alpha=0.85,
                edgecolors="none",
                rasterized=True,
            )
            top_idx = ord_i[-int(0.012 * n_cells) :]
            ax.scatter(
                umap[top_idx, 0],
                umap[top_idx, 1],
                c=vals_lin[top_idx],
                cmap=luminous_reds,
                vmin=0.0,
                vmax=vmax,
                s=0.14,
                alpha=1.0,
                edgecolors="none",
                rasterized=True,
            )
        elif gene == "LIN28A":
            vmin = float(np.percentile(vals_lin, 35.0))
            vmax = float(np.percentile(vals_lin, 99.6))
            lin_norm = PowerNorm(gamma=1.35, vmin=vmin, vmax=vmax)
            ax.scatter(
                umap[ord_i, 0],
                umap[ord_i, 1],
                c=vals_lin[ord_i],
                cmap=luminous_reds,
                norm=lin_norm,
                s=0.13,
                alpha=0.95,
                edgecolors="none",
                rasterized=True,
            )
        else:  # POU5F1
            vmin = 0.0
            vmax = float(np.percentile(vals_lin, 99.6))
            ax.scatter(
                umap[ord_i, 0],
                umap[ord_i, 1],
                c=vals_lin[ord_i],
                cmap=luminous_reds,
                vmin=vmin,
                vmax=vmax,
                s=0.13,
                alpha=0.95,
                edgecolors="none",
                rasterized=True,
            )
        ax.text(0.05, 0.94, gene, transform=ax.transAxes, fontsize=10, fontstyle="italic", va="top", ha="left")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx_m == 0:
            ax.text(-0.18, 1.16, "C", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")
            ax.text(1.03, 1.09, "gene expression", transform=ax.transAxes, fontsize=11, ha="center", va="bottom")

    pos_top = c_axes[1].get_position()
    pos_bot = c_axes[3].get_position()
    c_h = (pos_top.y1 - pos_bot.y0) * 0.42
    c_y0 = pos_bot.y0 + 0.5 * ((pos_top.y1 - pos_bot.y0) - c_h)
    add_compact_colorbar(fig, pos_top.x1 + 0.011, c_y0, 0.010, c_h, luminous_reds)

    # Panel D: Diffusion pseudotime (ascending draw order, pure pale-cream stem core including cluster 4 -> smooth crimson tendrils)
    ax_d = fig.add_subplot(gs[2])
    dpt_order = np.argsort(dpt, kind="mergesort")
    dpt_vmin = float(np.percentile(dpt[stem_mask], 97.0))
    dpt_vmax = float(np.percentile(dpt, 99.6))
    dpt_norm = PowerNorm(gamma=0.80, vmin=dpt_vmin, vmax=dpt_vmax)
    ax_d.scatter(
        umap[dpt_order, 0],
        umap[dpt_order, 1],
        c=dpt[dpt_order],
        cmap=luminous_reds,
        norm=dpt_norm,
        s=0.16,
        alpha=1.0,
        edgecolors="none",
        rasterized=True,
    )
    ax_d.set_title("diffusion pseudotime", fontsize=11, pad=6)
    ax_d.set_xlabel("UMAP 1", fontsize=10)
    ax_d.set_ylabel("UMAP 2", fontsize=10)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.text(-0.09, 1.08, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")
    pos_d = ax_d.get_position()
    d_h = pos_d.height * 0.42
    d_y0 = pos_d.y0 + 0.5 * (pos_d.height - d_h)
    add_compact_colorbar(fig, pos_d.x1 + 0.011, d_y0, 0.010, d_h, luminous_reds)

    fig.savefig(out_dir / "plot.png", dpi=250)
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
