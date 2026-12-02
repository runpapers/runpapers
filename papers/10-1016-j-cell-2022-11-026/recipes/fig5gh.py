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
"""Figure 5G-H: Intra-batch and inter-batch Euclidean distance boxplots across iNP protocols."""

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


def exact_pdist(mat: np.ndarray) -> np.ndarray:
    """Exact pairwise upper-triangle Euclidean distances via float32 BLAS GEMM."""
    sq = np.sum(mat * mat, axis=1, keepdims=True)
    d2 = sq + sq.T - 2.0 * (mat @ mat.T)
    np.maximum(d2, 0.0, out=d2)
    iu = np.triu_indices(mat.shape[0], k=1)
    return np.sqrt(d2[iu])


def exact_cdist(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
    """Exact pairwise cross-batch Euclidean distances via float32 BLAS GEMM."""
    sq_a = np.sum(mat_a * mat_a, axis=1, keepdims=True)
    sq_b = np.sum(mat_b * mat_b, axis=1, keepdims=True)
    d2 = sq_a + sq_b.T - 2.0 * (mat_a @ mat_b.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2.ravel())


def summarize_quantiles(arr: np.ndarray) -> dict[str, float]:
    p5, q1, med, q3, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
    return {
        "whislo": float(p5),
        "q1": float(q1),
        "med": float(med),
        "q3": float(q3),
        "whishi": float(p95),
    }


def main() -> None:
    gz_path = DATA_DIR / "GSE216463_200209_TFv2d6.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d6.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path)
        X = np.asarray(adata.X, dtype=np.float32)
        batch = adata.obs["batch"].astype(str).to_numpy()
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        n_hvgs = int(X.shape[1])

    # Exclude spontaneously differentiated neuron cluster (CN = louvain '11')
    keep = louvain != "11"
    n_non_cn = int(keep.sum())

    protocols = [
        ("RFX4-DS", "0", "3"),
        ("EB", "1", "4"),
        ("DS", "2", "5"),
    ]
    intra_stats = []
    inter_stats = []
    rows = []

    for label, b1, b2 in protocols:
        m1 = X[keep & (batch == b1)]
        m2 = X[keep & (batch == b2)]
        d_intra = np.concatenate([exact_pdist(m1), exact_pdist(m2)])
        s_in = summarize_quantiles(d_intra)
        del d_intra
        d_inter = exact_cdist(m1, m2)
        s_it = summarize_quantiles(d_inter)
        del d_inter
        intra_stats.append({**s_in, "label": label})
        inter_stats.append({**s_it, "label": label})
        rows.append({"protocol": label, "comparison": "intra-batch", "n_s1": len(m1), "n_s2": len(m2), **s_in})
        rows.append({"protocol": label, "comparison": "inter-batch", "n_s1": len(m1), "n_s2": len(m2), **s_it})

    pd.DataFrame(rows).to_csv(OUT_DIR / "fig5gh_euclidean_distances.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.3), dpi=200, sharey=True)
    for ax, title, stats in [
        (axes[0], "intra-batch", intra_stats),
        (axes[1], "inter-batch", inter_stats),
    ]:
        ax.bxp(
            stats,
            showfliers=False,
            widths=0.48,
            boxprops=dict(color="black", linewidth=1.2),
            whiskerprops=dict(color="black", linewidth=1.2),
            capprops=dict(color="black", linewidth=1.2),
            medianprops=dict(color="#d62728", linewidth=1.4),
        )
        ax.set_title(title, fontsize=11, pad=6)
        ax.set_ylim(40, 86)
        ax.set_yticks([40, 50, 60, 70, 80])
        ax.set_xticklabels([s["label"] for s in stats], rotation=45, ha="right", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel("Euclidean\ndistance", fontsize=10)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig5gh.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    in_map = {s["label"]: s for s in intra_stats}
    it_map = {s["label"]: s for s in inter_stats}
    metrics = {
        "n_hvgs": n_hvgs,
        "n_non_cn_cells": n_non_cn,
        "intra_rfx4_ds_median": round(in_map["RFX4-DS"]["med"], 2),
        "intra_eb_median": round(in_map["EB"]["med"], 2),
        "intra_ds_median": round(in_map["DS"]["med"], 2),
        "inter_rfx4_ds_median": round(it_map["RFX4-DS"]["med"], 2),
        "inter_eb_median": round(it_map["EB"]["med"], 2),
        "inter_ds_median": round(it_map["DS"]["med"], 2),
        "intra_eb_p95": round(in_map["EB"]["whishi"], 2),
        "inter_eb_p95": round(it_map["EB"]["whishi"], 2),
        "rfx4_ds_lowest_intra_and_inter": bool(
            in_map["RFX4-DS"]["med"] < in_map["DS"]["med"] < in_map["EB"]["med"]
            and it_map["RFX4-DS"]["med"] < it_map["DS"]["med"] < it_map["EB"]["med"]
        ),
        "eb_inter_gt_intra": bool(it_map["EB"]["med"] > in_map["EB"]["med"]),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
