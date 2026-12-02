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
"""Figure 5I: Louvain cluster UMAP of 26,111 cells spontaneously differentiated from RFX4-DS-iNPs."""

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

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_INFO = [
    # (louvain_id, display_label, broad_group, color)
    ("13", "RG P", "radial glia", "#e4cfe6"),
    ("2", "RG 1", "radial glia", "#2d563d"),
    ("7", "RG 2", "radial glia", "#66cef6"),
    ("12", "RG 3", "radial glia", "#ecafcf"),
    ("8", "RG 4", "radial glia", "#deeab1"),
    ("16", "RG 5", "radial glia", "#afb2b7"),
    ("0", "CN 1", "neurons", "#588198"),
    ("1", "CN 2", "neurons", "#d4e6f6"),
    ("3", "CN 3", "neurons", "#69b4ce"),
    ("4", "CN 4", "neurons", "#a0d7c9"),
    ("5", "CN 5", "neurons", "#2eaa57"),
    ("6", "CN 6", "neurons", "#f5c785"),
    ("10", "CN 7", "neurons", "#f8bfaf"),
    ("11", "CN 8", "neurons", "#bb4a94"),
    ("14", "CN 9", "neurons", "#9e6bab"),
    ("15", "CN 10", "neurons", "#ef5276"),
    ("9", "MNG", "other", "#7673ae"),
]


def main() -> None:
    gz_path = DATA_DIR / "GSE216457_191108_TFv2d56.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d56.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        adata.file.close()

    color_map = {cid: col for cid, _, _, col in CLUSTER_INFO}
    label_map = {cid: lbl for cid, lbl, _, _ in CLUSTER_INFO}
    group_map = {cid: grp for cid, _, grp, _ in CLUSTER_INFO}

    n_total = int(len(louvain))
    counts = pd.Series(louvain).value_counts()
    pd.DataFrame(
        [
            {
                "louvain": cid,
                "label": lbl,
                "group": grp,
                "n_cells": int(counts.get(cid, 0)),
            }
            for cid, lbl, grp, _ in CLUSTER_INFO
        ]
    ).to_csv(OUT_DIR / "fig5i_cluster_counts.csv", index=False)

    fig = plt.figure(figsize=(6.8, 4.6), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.06)
    ax = fig.add_subplot(gs[0, 0])

    rng = np.random.default_rng(int(os.environ.get("RP_SEED", "0")))
    order = rng.permutation(n_total)
    colors_arr = np.array([color_map[c] for c in louvain])
    ax.scatter(
        umap[order, 0],
        umap[order, 1],
        c=colors_arr[order],
        s=0.7,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    for cid, _, _, col in CLUSTER_INFO:
        mask = louvain == cid
        cx, cy = np.median(umap[mask, 0]), np.median(umap[mask, 1])
        ax.text(
            cx,
            cy,
            cid,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#111111",
            bbox=dict(boxstyle="circle,pad=0.18", facecolor=col, edgecolor="none", alpha=0.75),
        )
    ax.set_title("Louvain clusters", fontsize=11, pad=6)
    ax.set_xlabel("UMAP 1", fontsize=10)
    ax.set_ylabel("UMAP 2", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    # Custom legend matching published layout
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    ax_leg.text(0.0, 0.98, "radial glia", fontsize=9.5, fontweight="bold", va="top")
    rg_left = [("13", "RG P"), ("2", "RG 1"), ("7", "RG 2")]
    rg_right = [("12", "RG 3"), ("8", "RG 4"), ("16", "RG 5")]
    for i, (cid, lbl) in enumerate(rg_left):
        y = 0.89 - i * 0.085
        ax_leg.scatter([0.08], [y], s=210, color=color_map[cid], edgecolors="none")
        ax_leg.text(0.08, y, cid, ha="center", va="center", fontsize=7.5)
        ax_leg.text(0.19, y, lbl, ha="left", va="center", fontsize=8.5)
    for i, (cid, lbl) in enumerate(rg_right):
        y = 0.89 - i * 0.085
        ax_leg.scatter([0.56], [y], s=210, color=color_map[cid], edgecolors="none")
        ax_leg.text(0.56, y, cid, ha="center", va="center", fontsize=7.5)
        ax_leg.text(0.67, y, lbl, ha="left", va="center", fontsize=8.5)

    ax_leg.text(0.0, 0.63, "neurons", fontsize=9.5, fontweight="bold", va="top")
    cn_left = [("0", "CN 1"), ("1", "CN 2"), ("3", "CN 3"), ("4", "CN 4"), ("5", "CN 5")]
    cn_right = [("6", "CN 6"), ("10", "CN 7"), ("11", "CN 8"), ("14", "CN 9"), ("15", "CN 10")]
    for i, (cid, lbl) in enumerate(cn_left):
        y = 0.54 - i * 0.085
        ax_leg.scatter([0.08], [y], s=210, color=color_map[cid], edgecolors="none")
        ax_leg.text(0.08, y, cid, ha="center", va="center", fontsize=7.5)
        ax_leg.text(0.19, y, lbl, ha="left", va="center", fontsize=8.5)
    for i, (cid, lbl) in enumerate(cn_right):
        y = 0.54 - i * 0.085
        ax_leg.scatter([0.56], [y], s=210, color=color_map[cid], edgecolors="none")
        ax_leg.text(0.56, y, cid, ha="center", va="center", fontsize=7.5)
        ax_leg.text(0.67, y, lbl, ha="left", va="center", fontsize=8.5)

    ax_leg.text(0.0, 0.11, "other", fontsize=9.5, fontweight="bold", va="top")
    ax_leg.scatter([0.08], [0.03], s=210, color=color_map["9"], edgecolors="none")
    ax_leg.text(0.08, 0.03, "9", ha="center", va="center", fontsize=7.5)
    ax_leg.text(0.19, 0.03, "MNG", ha="left", va="center", fontsize=8.5)

    fig.savefig(OUT_DIR / "fig5i.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    n_rg = int(sum(counts.get(cid, 0) for cid, _, grp, _ in CLUSTER_INFO if grp == "radial glia"))
    n_cn = int(sum(counts.get(cid, 0) for cid, _, grp, _ in CLUSTER_INFO if grp == "neurons"))
    n_mng = int(counts.get("9", 0))
    metrics = {
        "n_total_cells": n_total,
        "n_louvain_clusters": len(CLUSTER_INFO),
        "n_rg_cells": n_rg,
        "n_cn_cells": n_cn,
        "n_mng_cells": n_mng,
        "rg_p_cells": int(counts.get("13", 0)),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
