# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Reproduce Figure 3C: UMAP of 129,003 lineage-resolved human Day 7 cells by supervised cell type."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
SEED = int(os.environ.get("RP_SEED", "0"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact Scanpy default_20 / vega_20_scanpy color mapping matching published Figure 3C
CELLTYPE_COLORS = {
    "EN": "#1f77b4",
    "EN_ImN": "#ff7f0e",
    "IN": "#279e68",
    "IPC_EN": "#d62728",
    "IPC_IN": "#8c6bb1",
    "MG": "#8c564b",
    "OPC-Oligo": "#e377c2",
    "RG-Astro": "#b5bd61",
    "RG_DIV": "#17becf",
    "Technical": "#aec7e8",
    "Vasc": "#ffbb78",
}

SINGLE_CONDITIONS = ["ARX", "NR2E1", "SOX2", "ZNF219", "NEUROD2", "non-targeting"]


def main() -> None:
    adata = ad.read_h5ad(DATA_DIR / "GSE284197_merged.h5ad", backed="r")
    obs = adata.obs[["species", "individual", "supervised_name", "Gene_target"]].copy()
    human_mask = (obs["species"].astype(str) == "human").to_numpy()
    umap = np.asarray(adata.obsm["X_umap"][human_mask], dtype=np.float32)
    adata.file.close()

    obs = obs.loc[human_mask].reset_index(drop=True)
    obs["supervised_name"] = obs["supervised_name"].astype(str)
    obs["Gene_target"] = obs["Gene_target"].astype(str)
    obs["individual"] = obs["individual"].astype(str)

    n_human_cells = int(len(obs))
    n_human_individuals = int(obs["individual"].nunique())
    ct_counts = obs["supervised_name"].value_counts()
    n_supervised_cell_types = int(len(ct_counts))

    cond_counts = obs["Gene_target"].value_counts().reindex(SINGLE_CONDITIONS, fill_value=0)
    median_cells_per_tf = float(np.median(cond_counts.to_numpy(dtype=float)))

    # Save summary table
    summary_df = pd.DataFrame({
        "supervised_name": ct_counts.index,
        "n_cells": ct_counts.values,
        "fraction": ct_counts.values / n_human_cells,
    })
    summary_df.to_csv(OUT_DIR / "celltype_counts.csv", index=False)

    # Randomized plotting order for faithful overplotting density
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_human_cells)
    xy = umap[order]
    labels = obs["supervised_name"].to_numpy()[order]
    colors = np.array([CELLTYPE_COLORS[lbl] for lbl in labels])

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=colors,
        s=0.45,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")

    # Place legend groups in the whitespace matching Figure 3C layout
    def add_group_legend(items: list[str], x0: float, y0: float, dy: float = 0.055) -> None:
        for i, name in enumerate(items):
            y = y0 - i * dy
            ax.scatter(
                [x0],
                [y],
                transform=ax.transAxes,
                color=CELLTYPE_COLORS[name],
                s=42,
                clip_on=False,
            )
            ax.text(
                x0 + 0.03,
                y,
                name,
                transform=ax.transAxes,
                va="center",
                ha="left",
                fontsize=10.0,
                color="#222222",
            )

    add_group_legend(["Technical", "Vasc", "MG"], 0.02, 0.94, dy=0.062)
    add_group_legend(["IPC_IN", "IN"], 0.77, 0.92, dy=0.062)
    add_group_legend(["RG-Astro", "RG_DIV", "OPC-Oligo"], 0.50, 0.16, dy=0.062)
    add_group_legend(["IPC_EN", "EN_ImN", "EN"], 0.77, 0.16, dy=0.062)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "fig3c.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3c.pdf")
    plt.close(fig)

    metrics = {
        "n_human_cells": n_human_cells,
        "n_human_individuals": n_human_individuals,
        "median_cells_per_tf": round(median_cells_per_tf, 1),
        "n_supervised_cell_types": n_supervised_cell_types,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
