# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "rdata>=1.0",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6A: WNN UMAP of joint SHARE-seq chromatin accessibility and expression profiles."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import extract_metadata, extract_wnn_umap, parse_shareseq_rds

CLUSTER_ORDER = [
    "0",
    "1.0",
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "2.0",
    "2.1",
    "2.2",
    "2.3",
    "3.0",
    "3.1",
    "3.2",
    "3.3",
    "4",
    "5",
    "6.0",
    "6.1",
    "7.0",
    "7.1",
    "8.0",
    "8.1",
    "9.0",
    "9.1",
    "10",
    "11",
    "12",
]

# Palette matched to published Figure 6A legend
CLUSTER_COLORS = {
    "0": "#c4b6a6",
    "1.0": "#bde2f4",
    "1.1": "#9bd8c0",
    "1.2": "#2ca25f",
    "1.3": "#3d7a74",
    "1.4": "#e6d8e3",
    "2.0": "#d4e6a5",
    "2.1": "#f5c77e",
    "2.2": "#6b9e78",
    "2.3": "#5aa6cc",
    "3.0": "#9e5ca6",
    "3.1": "#587d96",
    "3.2": "#5cc4f5",
    "3.3": "#7c72b5",
    "4": "#636363",
    "5": "#f7dcd5",
    "6.0": "#c23b8c",
    "6.1": "#f4a593",
    "7.0": "#7c587c",
    "7.1": "#e73c68",
    "8.0": "#eb9dc2",
    "8.1": "#c29b7a",
    "9.0": "#2c5e3b",
    "9.1": "#e5a034",
    "10": "#9e9ea6",
    "11": "#6b7eb5",
    "12": "#9c877c",
}


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    umap = extract_wnn_umap(root_attrs)
    del root_attrs

    summary_rows = []
    for cl in CLUSTER_ORDER:
        m = (meta["cluster_label"] == cl).values
        summary_rows.append(
            {
                "cluster": cl,
                "n_cells": int(m.sum()),
                "frac_day4": float((meta.loc[m, "timept"] == "day 4").mean()) if m.any() else 0.0,
                "frac_day7": float((meta.loc[m, "timept"] == "day 7").mean()) if m.any() else 0.0,
                "umap1_median": float(np.median(umap[m, 0])) if m.any() else 0.0,
                "umap2_median": float(np.median(umap[m, 1])) if m.any() else 0.0,
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "fig6a_slm_cluster_summary.csv", index=False)

    # Plot Figure 6A matching published WNN UMAP aesthetic
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(5.8, 5.1), dpi=300)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(meta))
    colors = np.array([CLUSTER_COLORS.get(c, "#999999") for c in meta["cluster_label"].values])
    ax.scatter(
        umap[order, 0],
        umap[order, 1],
        c=colors[order],
        s=0.8,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )

    # Cluster median labels
    for _, row in df_sum.iterrows():
        ax.text(
            row["umap1_median"],
            row["umap2_median"],
            row["cluster"],
            fontsize=7.5,
            ha="center",
            va="center",
            color="#111111",
            bbox={"boxstyle": "circle,pad=0.15", "facecolor": "white", "alpha": 0.55, "edgecolor": "none"},
        )

    ax.set_xlabel("WNN UMAP 1", fontsize=10)
    ax.set_ylabel("WNN UMAP 2", fontsize=10)
    ax.set_title("SLM clusters", fontsize=10.5, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])

    # Two-column circle legend to the right matching published Figure 6A
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CLUSTER_COLORS[cl], markersize=8, label=cl)
        for cl in CLUSTER_ORDER
    ]
    ax.legend(
        handles=handles,
        ncol=2,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=7.5,
        handletextpad=0.25,
        columnspacing=0.6,
    )

    fig.tight_layout()
    fig.savefig(out_dir / "fig6a.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6a.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "n_cells": int(len(meta)),
        "n_tfs": int(meta["TF"].nunique()),
        "n_slm_clusters": int(meta["cluster_label"].nunique()),
        "n_timepoints": int(meta["timept"].nunique()),
        "n_day4_cells": int((meta["timept"] == "day 4").sum()),
        "n_day7_cells": int((meta["timept"] == "day 7").sum()),
        "mean_rna_umi_per_cell": float(meta["nCount_RNA"].mean()),
        "mean_atac_umi_per_cell": float(meta["nCount_ATAC"].mean()),
        "cluster0_n_cells": int((meta["cluster_label"] == "0").sum()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
