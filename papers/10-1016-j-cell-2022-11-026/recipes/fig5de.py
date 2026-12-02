# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Figure 5D-E: scRNA-seq UMAPs of iNPs differentiated by RFX4-DS, EB, and DS protocols."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLORS = {
    "1": "#2d563d",
    "2": "#a0d7c9",
    "6": "#66cef6",
    "8": "#f2dce4",
    "7": "#588198",
    "5": "#69b4ce",
    "4": "#7673ae",
    "3": "#2eaa57",
    "0": "#deeab1",
    "9": "#cbebf6",
    "12": "#bb4a94",
    "11": "#ef5276",
    "10": "#f8bfaf",
}

CLUSTER_LABELS = {
    "1": "NP 1",
    "2": "NP 2",
    "6": "NP 3",
    "8": "NP 4",
    "7": "NP 5",
    "5": "NP 6",
    "4": "NP 7",
    "3": "NP 8",
    "0": "NP 9",
    "9": "NP 10",
    "12": "NP 11",
    "11": "CN",
    "10": "CNC",
}


def main() -> None:
    gz_path = DATA_DIR / "GSE216463_200209_TFv2d6.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d6.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        batch = adata.obs["batch"].astype(str).to_numpy()
        adata.file.close()

    n_total = int(len(louvain))
    n_rfx4_ds = int(np.isin(batch, ["0", "3"]).sum())
    n_eb = int(np.isin(batch, ["1", "4"]).sum())
    n_ds = int(np.isin(batch, ["2", "5"]).sum())
    n_cn = int((louvain == "11").sum())
    n_cnc = int((louvain == "10").sum())
    n_clusters = int(len(np.unique(louvain)))

    # Save summary table
    ct = pd.crosstab(pd.Series(batch, name="batch"), pd.Series(louvain, name="louvain"))
    ct.to_csv(OUT_DIR / "fig5de_cluster_batch_counts.csv")

    fig = plt.figure(figsize=(7.6, 8.0), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1.0], hspace=0.28, wspace=0.08)

    # Panel D: Louvain clusters UMAP (spans top-left 2 columns; legend in top-right)
    ax_d = fig.add_subplot(gs[0, :2])
    rng = np.random.default_rng(int(os.environ.get("RP_SEED", "0")))
    order = rng.permutation(n_total)
    colors_arr = np.array([CLUSTER_COLORS[c] for c in louvain])
    ax_d.scatter(
        umap[order, 0],
        umap[order, 1],
        c=colors_arr[order],
        s=0.6,
        alpha=0.8,
        linewidths=0,
        rasterized=True,
    )
    for cl, col in CLUSTER_COLORS.items():
        mask = louvain == cl
        cx, cy = np.median(umap[mask, 0]), np.median(umap[mask, 1])
        ax_d.text(
            cx,
            cy,
            cl,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#111111",
            bbox=dict(boxstyle="circle,pad=0.18", facecolor=col, edgecolor="none", alpha=0.75),
        )
    ax_d.set_title("Louvain clusters", fontsize=11, pad=6)
    ax_d.set_xlabel("UMAP 1", fontsize=10)
    ax_d.set_ylabel("UMAP 2", fontsize=10)
    ax_d.set_xticks([])
    ax_d.set_yticks([])

    # Legend panel for D
    ax_leg = fig.add_subplot(gs[0, 2])
    ax_leg.axis("off")
    np_col1 = ["1", "2", "6", "8", "7", "5"]
    np_col2 = ["4", "3", "0", "9", "12"]
    ax_leg.text(0.0, 0.96, "neural progenitors", fontsize=9.5, fontweight="bold", va="top")
    for idx, cl in enumerate(np_col1):
        y = 0.86 - idx * 0.115
        ax_leg.scatter([0.08], [y], s=210, color=CLUSTER_COLORS[cl], edgecolors="none")
        ax_leg.text(0.08, y, cl, ha="center", va="center", fontsize=7.5, color="#111111")
        ax_leg.text(0.20, y, CLUSTER_LABELS[cl], ha="left", va="center", fontsize=8.5)
    for idx, cl in enumerate(np_col2):
        y = 0.86 - idx * 0.115
        ax_leg.scatter([0.58], [y], s=210, color=CLUSTER_COLORS[cl], edgecolors="none")
        ax_leg.text(0.58, y, cl, ha="center", va="center", fontsize=7.5, color="#111111")
        ax_leg.text(0.70, y, CLUSTER_LABELS[cl], ha="left", va="center", fontsize=8.5)
    ax_leg.text(0.0, 0.16, "neurons", fontsize=9.5, fontweight="bold", va="top")
    ax_leg.scatter([0.08], [0.05], s=210, color=CLUSTER_COLORS["11"], edgecolors="none")
    ax_leg.text(0.08, 0.05, "11", ha="center", va="center", fontsize=7.5, color="#111111")
    ax_leg.text(0.20, 0.05, "CN", ha="left", va="center", fontsize=8.5)
    ax_leg.text(0.50, 0.16, "other", fontsize=9.5, fontweight="bold", va="top")
    ax_leg.scatter([0.58], [0.05], s=210, color=CLUSTER_COLORS["10"], edgecolors="none")
    ax_leg.text(0.58, 0.05, "10", ha="center", va="center", fontsize=7.5, color="#111111")
    ax_leg.text(0.70, 0.05, "CNC", ha="left", va="center", fontsize=8.5)
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(-0.05, 1.0)

    # Panel E: 3 protocol batch replicate UMAPs
    protocols = [
        ("RFX4 + dual SMAD", "0", "3"),
        ("embryoid body", "1", "4"),
        ("dual SMAD", "2", "5"),
    ]
    for pi, (title, b1, b2) in enumerate(protocols):
        ax = fig.add_subplot(gs[1, pi])
        bg = ~np.isin(batch, [b1, b2])
        ax.scatter(
            umap[bg, 0],
            umap[bg, 1],
            c="#e5e5e5",
            s=0.4,
            alpha=0.5,
            linewidths=0,
            rasterized=True,
        )
        fg_idx = np.where(~bg)[0]
        fg_order = rng.permutation(fg_idx)
        fg_col = np.where(batch[fg_order] == b1, "#2b7bba", "#b54549")
        ax.scatter(
            umap[fg_order, 0],
            umap[fg_order, 1],
            c=fg_col,
            s=0.6,
            alpha=0.65,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(title, fontsize=10, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        if pi == 0:
            handles = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#2b7bba", markersize=7, label="S1"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#b54549", markersize=7, label="S2"),
            ]
            ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.3)

    fig.savefig(OUT_DIR / "fig5de.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_total_cells": n_total,
        "n_rfx4_ds_cells": n_rfx4_ds,
        "n_eb_cells": n_eb,
        "n_ds_cells": n_ds,
        "n_louvain_clusters": n_clusters,
        "n_cn_cells": n_cn,
        "n_cnc_cells": n_cnc,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
