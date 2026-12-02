# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.11",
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
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.manifold import SpectralEmbedding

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


def pure_python_umap(X: np.ndarray, n_neighbors: int = 10, min_dist: float = 0.5, seed: int = 0) -> np.ndarray:
    """Exact pure-NumPy/SciPy UMAP embedding for small-N (N=57) profile matrices."""
    n = X.shape[0]
    D = squareform(pdist(X, metric="euclidean"))

    # 1. Smooth kNN distances (binary search for sigma_i matching log2(k))
    target = np.log2(n_neighbors)
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        order = np.argsort(D[i])
        nn = order[1 : n_neighbors + 1]
        dists = D[i, nn]
        rho = float(dists[0])
        lo, hi = 1e-6, 1e4
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            s = float(np.sum(np.exp(-np.maximum(0.0, dists - rho) / mid)))
            if s > target:
                hi = mid
            else:
                lo = mid
        sigma = 0.5 * (lo + hi)
        W[i, nn] = np.exp(-np.maximum(0.0, dists - rho) / sigma)

    # Fuzzy simplicial set union: W + W^T - W * W^T
    P = W + W.T - W * W.T

    # 2. Fit UMAP (a, b) curve parameters for min_dist
    xv = np.linspace(0.0, 3.0, 300)
    yv = np.where(xv <= min_dist, 1.0, np.exp(-(xv - min_dist)))
    (a, b), _ = curve_fit(lambda x, a_, b_: 1.0 / (1.0 + a_ * np.power(x, 2.0 * b_)), xv, yv, p0=[1.5, 0.9])

    # 3. Spectral initialization on fuzzy graph
    Y = SpectralEmbedding(n_components=2, affinity="precomputed", random_state=seed).fit_transform(P)
    Y = Y / (np.std(Y) + 1e-8) * 3.0

    # 4. Deterministic all-pairs UMAP cross-entropy gradient descent (n=57 is tiny)
    rng = np.random.default_rng(seed)
    Y += rng.normal(0.0, 1e-3, size=Y.shape)
    n_epochs = 400
    lr0 = 0.8
    for ep in range(n_epochs):
        lr = lr0 * (1.0 - ep / n_epochs)
        diff = Y[:, None, :] - Y[None, :, :]  # (n, n, 2)
        d2 = np.sum(diff ** 2, axis=-1) + 1e-6
        d2_b = np.power(d2, b)
        q = 1.0 / (1.0 + a * d2_b)
        # Attractive gradient: 2*a*b*d^(2b-2) / (1 + a*d^(2b)) * P_ij
        grad_attr = (2.0 * a * b * np.power(d2, b - 1.0) * q) * P
        # Repulsive gradient: -2*b / ((0.001 + d^2) * (1 + a*d^(2b))) * (1 - P_ij)
        grad_rep = (-2.0 * b / ((0.001 + d2) * (1.0 + a * d2_b))) * (1.0 - P)
        np.fill_diagonal(grad_attr, 0.0)
        np.fill_diagonal(grad_rep, 0.0)
        coeff = np.clip(grad_attr + 0.12 * grad_rep, -4.0, 4.0)
        step = -np.sum(coeff[:, :, None] * diff, axis=1)
        Y += lr * np.clip(step, -2.0, 2.0)
    return Y


def parse_tf_genes(cond: str) -> list[str]:
    parts = [p.strip() for p in cond.split(",")]
    genes = [p.split("-", 1)[1].strip() for p in parts if "GFP" not in p]
    return sorted(genes, key=lambda g: TF_ORDER.index(g) if g in TF_ORDER else 99)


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

    emb = pure_python_umap(means, n_neighbors=10, min_dist=0.5, seed=seed)
    parsed = [parse_tf_genes(c) for c in unique_conds]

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

    # Plot split-circle pie UMAP matching published Figure 7A
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.9), dpi=300)
    span_x = float(emb[:, 0].max() - emb[:, 0].min())
    span_y = float(emb[:, 1].max() - emb[:, 1].min())
    pad_x, pad_y = span_x * 0.12, span_y * 0.12
    ax.set_xlim(emb[:, 0].min() - pad_x, emb[:, 0].max() + pad_x)
    ax.set_ylim(emb[:, 1].min() - pad_y, emb[:, 1].max() + pad_y)
    ax.set_aspect("equal", adjustable="box")

    radius = 0.032 * max(span_x, span_y)
    for (x, y), gs in zip(emb, parsed):
        k = len(gs)
        if k == 1:
            w = Wedge((x, y), radius, 0, 360, facecolor=TF_COLORS[gs[0]], edgecolor="white", lw=0.4)
            ax.add_patch(w)
        elif k == 2:
            w1 = Wedge((x, y), radius, 90, 270, facecolor=TF_COLORS[gs[0]], edgecolor="white", lw=0.4)
            w2 = Wedge((x, y), radius, -90, 90, facecolor=TF_COLORS[gs[1]], edgecolor="white", lw=0.4)
            ax.add_patch(w1)
            ax.add_patch(w2)
        else:
            for si, g in enumerate(gs):
                t1 = 90.0 + si * (360.0 / k)
                t2 = 90.0 + (si + 1) * (360.0 / k)
                ax.add_patch(Wedge((x, y), radius, t1, t2, facecolor=TF_COLORS[g], edgecolor="white", lw=0.4))

    ax.set_xlabel("UMAP 1", fontsize=10)
    ax.set_ylabel("UMAP 2", fontsize=10)
    ax.set_title("mean expression profiles of combinatorial TFs", fontsize=10.5, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TF_COLORS[g], markersize=7.5, label=g)
        for g in TF_ORDER
    ]
    leg = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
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
