# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
# ]
# ///
"""Reproduce Figure 5A: Integrated human and rhesus macaque IN subtype UMAP."""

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

SUBTYPE_ORDER = [
    "IN_CALB2/FBN2",
    "IN_CALB2/SPOCK1",
    "IN_LMO1/RIC3",
    "IN_NFIA/ST18",
    "IN_PAX6/ST18",
    "IN_PBX3/GRIA1",
]

SUBTYPE_COLORS = {
    "IN_CALB2/FBN2": "#0073b1",
    "IN_CALB2/SPOCK1": "#ee7e31",
    "IN_LMO1/RIC3": "#1b9b50",
    "IN_NFIA/ST18": "#db2331",
    "IN_PAX6/ST18": "#81669d",
    "IN_PBX3/GRIA1": "#89564c",
}


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad", backed="r")
    obs = adata.obs.copy()
    umap = np.asarray(adata.obsm["X_umap"], dtype=np.float64)
    adata.file.close()

    mask = (obs["batch"].astype(str) == "HM2D").values
    obs = obs.loc[mask].copy()
    umap = umap[mask]

    subtypes = obs["subtype"].astype(str)
    species = obs["species"].astype(str)
    counts = subtypes.value_counts().reindex(SUBTYPE_ORDER, fill_value=0)
    sp_counts = species.value_counts()

    table = pd.DataFrame(
        {
            "subtype": SUBTYPE_ORDER,
            "n_cells": [int(counts[s]) for s in SUBTYPE_ORDER],
            "n_human": [int(((subtypes == s) & (species == "human")).sum()) for s in SUBTYPE_ORDER],
            "n_macaque": [int(((subtypes == s) & (species == "macaque")).sum()) for s in SUBTYPE_ORDER],
        }
    )
    table["fraction"] = table["n_cells"] / table["n_cells"].sum()
    table.to_csv(out_dir / "subtype_counts.csv", index=False)

    # Shuffle plotting order deterministically so overlapping subtypes mix cleanly
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(obs))
    xy = umap[order]
    colors = [SUBTYPE_COLORS[s] for s in subtypes.values[order]]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.linewidth": 0.8,
        }
    )
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=1.6, alpha=0.85, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=SUBTYPE_COLORS[s],
            markersize=7.5,
            label=s,
        )
        for s in SUBTYPE_ORDER
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        handletextpad=0.35,
        labelspacing=0.45,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig5a.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5a.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "n_subtypes": int(subtypes.nunique()),
        "n_species": int(species.nunique()),
        "n_cells_total": int(len(obs)),
        "n_cells_human": int(sp_counts.get("human", 0)),
        "n_cells_macaque": int(sp_counts.get("macaque", 0)),
        "umap1_min": float(umap[:, 0].min()),
        "umap1_max": float(umap[:, 0].max()),
        "umap2_min": float(umap[:, 1].min()),
        "umap2_max": float(umap[:, 1].max()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
