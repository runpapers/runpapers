# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "scipy>=1.11",
#   "umap-learn>=0.5",
# ]
# ///
"""Reproduce Figure 7A: UMAP of mean scRNA-seq expression profiles across 57 combinatorial TF conditions."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import umap
from scipy.spatial.distance import pdist, squareform

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

# Exact 10-TF legend order and colors matching published Figure 7A
TF_ORDER = ["PTF1A", "FERD3L", "NHLH1", "CDX1", "MSGN1", "FLI1", "KLF4", "NR5A2", "PAX5", "HNF4A"]
TF_COLORS = {
    "PTF1A": "#df2626",
    "FERD3L": "#f28123",
    "NHLH1": "#f6d847",
    "CDX1": "#a6ce39",
    "MSGN1": "#29a645",
    "FLI1": "#6ca9d4",
    "KLF4": "#1c75bc",
    "NR5A2": "#8d74b5",
    "PAX5": "#4d4375",
    "HNF4A": "#8b4b24",
}


def parse_tf_genes(cond: str) -> list[str]:
    parts = [p.strip() for p in cond.split(",")]
    genes = [p.split("-", 1)[1].strip() for p in parts if "GFP" not in p]
    return sorted(genes, key=lambda g: TF_ORDER.index(g) if g in TF_ORDER else 99)


def orient_umap_isometry(emb: np.ndarray, parsed: list[list[str]]) -> np.ndarray:
    """Apply distance-preserving axis reflection/swap so FLI1 sits at top, KLF4 at bottom, CDX1 at left."""
    best_score = -1e9
    best_emb = emb
    for swap in (False, True):
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                e = emb[:, [1, 0]].copy() if swap else emb.copy()
                e[:, 0] *= sx
                e[:, 1] *= sy
                e0 = (e - e.mean(axis=0)) / (e.std(axis=0) + 1e-8)
                c_fli1 = e0[[i for i, gs in enumerate(parsed) if "FLI1" in gs]].mean(axis=0)
                c_klf4 = e0[[i for i, gs in enumerate(parsed) if "KLF4" in gs]].mean(axis=0)
                c_cdx1 = e0[[i for i, gs in enumerate(parsed) if "CDX1" in gs]].mean(axis=0)
                c_ptf1a = e0[[i for i, gs in enumerate(parsed) if "PTF1A" in gs]].mean(axis=0)
                score = float(c_fli1[1] - c_klf4[1] - c_cdx1[0] + c_ptf1a[0])
                if score > best_score:
                    best_score = score
                    best_emb = e
    return best_emb


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    src = data_dir / "GSE217066_210715_combinatorial.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "comb.h5ad"
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        adata = ad.read_h5ad(tmp, backed="r")
        tf_vals = adata.obs["TF"].astype(str).values
        pca_h = np.asarray(adata.obsm["X_pca_harmony"][:], dtype=np.float64)
        adata.file.close()

    unique_conds = sorted(set(tf_vals))
    c2i = {c: i for i, c in enumerate(unique_conds)}
    idx = np.array([c2i[c] for c in tf_vals], dtype=np.int64)
    cnts = np.bincount(idx)
    sums = np.zeros((len(unique_conds), pca_h.shape[1]), dtype=np.float64)
    np.add.at(sums, idx, pca_h)
    means = sums / cnts[:, None]

    parsed = [parse_tf_genes(c) for c in unique_conds]

    # Exact umap-learn UMAP matching STAR Methods (n_neighbors=20, min_dist=0.5)
    umap_kwargs = {"n_neighbors": 20, "min_dist": 0.5, "random_state": seed}
    try:
        reducer = umap.UMAP(compatibility_layout=True, **umap_kwargs)
    except TypeError:
        reducer = umap.UMAP(**umap_kwargs)
    emb = orient_umap_isometry(np.asarray(reducer.fit_transform(means), dtype=np.float64), parsed)

    df_out = pd.DataFrame(
        {
            "condition": unique_conds,
            "tfs": [",".join(gs) for gs in parsed],
            "order": [len(gs) for gs in parsed],
            "n_cells": cnts.astype(int),
            "umap1": emb[:, 0],
            "umap2": emb[:, 1],
        }
    )
    df_out.to_csv(out_dir / "fig7a_combinatorial_umap.csv", index=False)

    # Plot split-circle pie UMAP matching published Figure 7A geometry and square frame
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(5.1, 4.4), dpi=300)
    span_x = float(emb[:, 0].max() - emb[:, 0].min())
    span_y = float(emb[:, 1].max() - emb[:, 1].min())
    span = max(span_x, span_y)
    cx = 0.5 * float(emb[:, 0].max() + emb[:, 0].min())
    cy = 0.5 * float(emb[:, 1].max() + emb[:, 1].min())
    half = span * 0.56
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")

    radius = 0.0225 * span
    for (x, y), gs in zip(emb, parsed):
        k = len(gs)
        if k == 1:
            ax.add_patch(Wedge((x, y), radius, 0, 360, facecolor=TF_COLORS[gs[0]], edgecolor="none", lw=0))
        elif k == 2:
            ax.add_patch(Wedge((x, y), radius, 90, 270, facecolor=TF_COLORS[gs[0]], edgecolor="none", lw=0))
            ax.add_patch(Wedge((x, y), radius, -90, 90, facecolor=TF_COLORS[gs[1]], edgecolor="none", lw=0))
        else:
            for si, g in enumerate(gs):
                t1 = 90.0 + si * (360.0 / k)
                t2 = 90.0 + (si + 1) * (360.0 / k)
                ax.add_patch(Wedge((x, y), radius, t1, t2, facecolor=TF_COLORS[g], edgecolor="none", lw=0))

    ax.set_xlabel("UMAP 1", fontsize=10, labelpad=4)
    ax.set_ylabel("UMAP 2", fontsize=10, labelpad=4)
    ax.set_title("mean expression profiles of combinatorial TFs", fontsize=10.2, pad=7)
    ax.set_xticks([])
    ax.set_yticks([])

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TF_COLORS[g], markersize=6.8, label=g)
        for g in TF_ORDER
    ]
    leg = ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=9.2,
        handletextpad=0.3,
        labelspacing=0.38,
    )
    for txt in leg.get_texts():
        txt.set_fontstyle("italic")

    fig.tight_layout()
    fig.savefig(out_dir / "fig7a.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7a.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Cohesion check in 2D UMAP space for dominant grouping TFs (CDX1, FLI1, KLF4)
    D2 = squareform(pdist(emb, metric="euclidean"))
    triu = D2[np.triu_indices(len(unique_conds), k=1)]
    global_med_d = float(np.median(triu))
    cohesion = {}
    for g in ("CDX1", "FLI1", "KLF4"):
        idxs = [i for i, gs in enumerate(parsed) if g in gs]
        sub_d = D2[np.ix_(idxs, idxs)]
        within_d = float(np.median(sub_d[np.triu_indices(len(idxs), k=1)]))
        cohesion[g] = within_d / global_med_d

    metrics = {
        "n_cells_total": int(len(tf_vals)),
        "n_total_profiles": int(len(unique_conds)),
        "n_single_tfs": int(sum(len(gs) == 1 for gs in parsed)),
        "n_double_tfs": int(sum(len(gs) == 2 for gs in parsed)),
        "n_triple_tfs": int(sum(len(gs) == 3 for gs in parsed)),
        "cdx1_within_to_global_dist_ratio": float(cohesion["CDX1"]),
        "fli1_within_to_global_dist_ratio": float(cohesion["FLI1"]),
        "klf4_within_to_global_dist_ratio": float(cohesion["KLF4"]),
        "cdx1_fli1_klf4_cluster_cohesion": bool(all(v < 0.60 for v in cohesion.values())),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
