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
"""Reproduce Figure 4B-D: Human clone UMAPs colored by pseudotime, clonal cluster, and individual."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import (
    CLUSTER_COLORS,
    CLUSTER_DISPLAY,
    CLUSTER_ORDER,
    DONORS_8,
    compute_clonal_pseudotime,
)

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
SEED = int(os.environ.get("RP_SEED", "0"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# RColorBrewer Set3 8-color palette matching lineage_pseudotime_monocles.Rmd line 89
DONOR_COLORS = {
    "GW16#161-F": "#8dd3c7",
    "GW17#136-F": "#ffffb3",
    "GW18#183-M": "#bebada",
    "GW19#139-M": "#fb8072",
    "GW19#153-F": "#80b1d3",
    "GW21#143-F": "#fdb462",
    "GW21#154-F": "#b3de69",
    "GW22#147-M": "#fccde5",
}


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    umap_all = np.asarray(hc.obsm["X_umap"], dtype=np.float64)
    cl_all = hc.obs["Clonal cluster"].astype(str).to_numpy()

    pt_all, _, _ = compute_clonal_pseudotime(umap_all, cl_all, seed=1234)

    obs = hc.obs.copy()
    obs["batch"] = obs["batch"].astype(str)
    obs["Clonal cluster"] = obs["Clonal cluster"].astype(str)
    obs["pseudotime"] = pt_all

    # Filter to the 8 human individuals (excluding GW17#187-M) per lineage_pseudotime_monocles.Rmd L84
    mask8 = obs["batch"].isin(DONORS_8).to_numpy()
    obs8 = obs.loc[mask8].copy()
    xy = umap_all[mask8]
    pt = pt_all[mask8]

    out_table = pd.DataFrame({
        "unique_clone": obs8.index.astype(str),
        "batch": obs8["batch"].values,
        "stage": obs8["stage"].astype(str).values,
        "Gene_target": obs8["Gene_target"].astype(str).values,
        "clonal_cluster": obs8["Clonal cluster"].values,
        "umap1": xy[:, 0],
        "umap2": xy[:, 1],
        "pseudotime": pt,
    })
    out_table.to_csv(OUT_DIR / "human_clones_pseudotime.csv", index=False)

    med_by_cluster = obs8.groupby("Clonal cluster")["pseudotime"].median().to_dict()
    fate_order_ok = bool(
        med_by_cluster["RG-biased"]
        <= med_by_cluster["EN-biased"]
        < med_by_cluster["EN/IN-biased"]
        < med_by_cluster["IN-biased"]
        < med_by_cluster["Oligo-biased"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 3.35), dpi=300)

    # Panel 4B: Pseudotime
    sc_pt = axes[0].scatter(
        xy[:, 0],
        xy[:, 1],
        c=pt,
        cmap="viridis",
        vmin=0.0,
        vmax=min(10.5, float(np.percentile(pt, 98))),
        s=4.5,
        linewidths=0,
        rasterized=True,
    )
    axes[0].set_title("Pseudotime", loc="left", fontsize=9.5, pad=6)
    axes[0].axis("off")
    cbar = fig.colorbar(sc_pt, ax=axes[0], fraction=0.045, pad=0.03, shrink=0.55)
    cbar.set_ticks([0, 2.5, 5.0, 7.5, 10.0])
    cbar.ax.tick_params(labelsize=8)

    # Panel 4C: Clonal cluster
    rng = np.random.default_rng(SEED)
    ord_c = rng.permutation(len(xy))
    cl_cols = np.array([CLUSTER_COLORS[c] for c in obs8["Clonal cluster"].to_numpy()[ord_c]])
    axes[1].scatter(
        xy[ord_c, 0],
        xy[ord_c, 1],
        c=cl_cols,
        s=4.5,
        linewidths=0,
        rasterized=True,
    )
    axes[1].set_title("Clonal cluster", loc="left", fontsize=9.5, pad=6)
    axes[1].axis("off")
    cl_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLUSTER_COLORS[k], markersize=6.5, label=CLUSTER_DISPLAY[k])
        for k in CLUSTER_ORDER
    ]
    axes[1].legend(
        handles=cl_handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.45),
        frameon=False,
        fontsize=8.2,
        handletextpad=0.3,
    )

    # Panel 4D: Individual (randomized plotting order per dittoDimPlot order="randomize")
    ord_d = rng.permutation(len(xy))
    donor_cols = np.array([DONOR_COLORS[b] for b in obs8["batch"].to_numpy()[ord_d]])
    axes[2].scatter(
        xy[ord_d, 0],
        xy[ord_d, 1],
        c=donor_cols,
        s=4.5,
        linewidths=0,
        rasterized=True,
    )
    axes[2].set_title("Individual", loc="left", fontsize=9.5, pad=6)
    axes[2].axis("off")
    donor_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DONOR_COLORS[d], markersize=6.5, label=d.replace("#", " "))
        for d in DONORS_8
    ]
    axes[2].legend(
        handles=donor_handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.48),
        frameon=False,
        fontsize=8.0,
        handletextpad=0.3,
    )

    fig.subplots_adjust(left=0.02, right=0.87, top=0.88, bottom=0.04, wspace=0.58)
    fig.savefig(OUT_DIR / "fig4bcd.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4bcd.pdf")
    plt.close(fig)

    metrics = {
        "n_individuals": int(obs8["batch"].nunique()),
        "n_clonal_clusters": int(obs8["Clonal cluster"].nunique()),
        "max_pseudotime": round(float(pt.max()), 3),
        "fate_order_en_to_oligo": fate_order_ok,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
