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
"""Reproduce Figure 3F: UMAPs showing cell fate distributions across 5 scLiTr clonal clusters."""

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
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTERS = [
    ("RG-biased", "RG-biased"),
    ("EN-biased", "EN-biased"),
    ("EN/IN-biased", "EN/IN-biased"),
    ("IN-biased", "IN-biased"),
    ("Oligo-biased", "Oligodendrocyte-biased"),
]


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc_obs = clones.obs[clones.obs["species"].astype(str) == "human"].copy()
    clone_to_cluster = hc_obs["Clonal cluster"].astype(str).to_dict()

    adata = ad.read_h5ad(DATA_DIR / "GSE284197_merged.h5ad", backed="r")
    m_obs = adata.obs[["species", "unique_clone", "Gene_target"]].copy()
    human_mask = (m_obs["species"].astype(str) == "human").to_numpy()
    umap = np.asarray(adata.obsm["X_umap"][human_mask], dtype=np.float32)
    adata.file.close()

    m_obs = m_obs.loc[human_mask].reset_index(drop=True)
    m_obs["clonal_cluster"] = m_obs["unique_clone"].astype(str).map(clone_to_cluster)

    mapped_clones = int(m_obs.loc[m_obs["clonal_cluster"].notna(), "unique_clone"].nunique())
    nt_clones = hc_obs[
        (hc_obs["Gene_target"].astype(str) == "non-targeting")
        & (hc_obs["batch"].astype(str) != "GW17#187-M")
    ]
    nt_mean_cells = float(nt_clones["n_cells"].mean())

    summary_rows = []
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 2.3), dpi=300)
    for ax, (cl_key, title) in zip(axes, CLUSTERS):
        fg = (m_obs["clonal_cluster"] == cl_key).to_numpy()
        n_clones_k = int((hc_obs["Clonal cluster"].astype(str) == cl_key).sum())
        summary_rows.append({
            "clonal_cluster": cl_key,
            "n_human_clones": n_clones_k,
            "n_mapped_human_cells": int(fg.sum()),
        })
        ax.scatter(
            umap[:, 0],
            umap[:, 1],
            c="#cccccc",
            s=0.35,
            linewidths=0,
            rasterized=True,
        )
        ax.scatter(
            umap[fg, 0],
            umap[fg, 1],
            c="#000000",
            s=1.4,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(title, fontsize=9.5, pad=4)
        ax.axis("off")

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "clonal_cluster_umap_summary.csv", index=False)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.05)
    fig.savefig(OUT_DIR / "fig3f.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3f.pdf")
    plt.close(fig)

    metrics = {
        "n_clonal_clusters": len(CLUSTERS),
        "n_human_clones_mapped": mapped_clones,
        "nt_mean_cells_per_clone": round(nt_mean_cells, 3),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
