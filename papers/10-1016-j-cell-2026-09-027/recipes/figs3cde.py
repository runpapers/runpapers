#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure S3C-E: Three 12x12 Class-level Pearson correlation matrices (MERFISH+, Stereo-seq, snRNA-seq)."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


TWELVE_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN GABA-Glut",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "M Dopa",
    "OPC-Oligo",
    "Vascular",
]


def pearson_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    An = np.linalg.norm(Ac, axis=1, keepdims=True)
    Bn = np.linalg.norm(Bc, axis=1, keepdims=True)
    return (Ac @ Bc.T) / np.maximum(An @ Bn.T, 1e-12)


def compute_merfish_class_means_1e4(data_dir: Path, shared_genes: list[str], all_genes: list[str]) -> pd.DataFrame:
    gene_idx = np.array([all_genes.index(g) for g in shared_genes], dtype=np.int64)
    n_g = len(shared_genes)
    c2i = {c: i for i, c in enumerate(TWELVE_CLASSES)}
    sums = np.zeros((len(TWELVE_CLASSES), n_g), dtype=np.float64)
    counts = np.zeros(len(TWELVE_CLASSES), dtype=np.int64)

    for s in tc.MERFISH_SAMPLES:
        fp = data_dir / str(s["filename"])
        with h5py.File(fp, "r") as f:
            cls = tc.read_h5_col(f["obs"], "Class")
            cids = np.array([c2i.get(str(c), -1) for c in cls], dtype=np.int32)
            xraw = f["obsm"]["X_raw"]
            n_obs = xraw.shape[0]
            for i0 in range(0, n_obs, 80000):
                i1 = min(n_obs, i0 + 80000)
                mat = xraw[i0:i1][:, gene_idx].astype(np.float64)
                rs = mat.sum(axis=1, keepdims=True)
                nz = rs[:, 0] > 0
                mat[nz] = np.log1p(mat[nz] * (1e4 / rs[nz]))
                cc = cids[i0:i1]
                for cid in np.unique(cc):
                    if cid < 0:
                        continue
                    m = cc == cid
                    sums[cid] += mat[m].sum(axis=0)
                    counts[cid] += int(m.sum())

    means = np.divide(sums, np.maximum(counts[:, None], 1))
    return pd.DataFrame(means, index=TWELVE_CLASSES, columns=shared_genes)


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    # 1. Classify Stereo-seq #4 AP19 cells & get HMBA snRNA-seq Class means on shared genes
    _, ss_cls, X_ss_log1p, shared_genes, sn_means = tc.annotate_stereoseq_classes_from_hmba(
        data_dir, ss_sample_key="d4_ap19", min_ngenes=138, allowed_classes=TWELVE_CLASSES
    )

    # Stereo-seq class means
    ss_means_arr = np.zeros((len(TWELVE_CLASSES), len(shared_genes)), dtype=np.float64)
    for ci, c in enumerate(TWELVE_CLASSES):
        m = ss_cls == c
        if np.any(m):
            ss_means_arr[ci] = X_ss_log1p[m].mean(axis=0, dtype=np.float64)
    ss_means = pd.DataFrame(ss_means_arr, index=TWELVE_CLASSES, columns=shared_genes)

    # MERFISH+ class means across all 6 sections
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    mf_means = compute_merfish_class_means_1e4(data_dir, shared_genes, all_genes)
    sn_aligned = sn_means.loc[TWELVE_CLASSES, shared_genes]

    # Three 12x12 correlation matrices
    C_mf_ss = pearson_matrix(mf_means.to_numpy(), ss_means.to_numpy())
    C_mf_sn = pearson_matrix(mf_means.to_numpy(), sn_aligned.to_numpy())
    C_ss_sn = pearson_matrix(ss_means.to_numpy(), sn_aligned.to_numpy())

    pd.DataFrame(C_mf_ss, index=TWELVE_CLASSES, columns=TWELVE_CLASSES).to_csv(out_dir / "figs3c_merfish_vs_stereoseq.csv")
    pd.DataFrame(C_mf_sn, index=TWELVE_CLASSES, columns=TWELVE_CLASSES).to_csv(out_dir / "figs3d_merfish_vs_snrna.csv")
    pd.DataFrame(C_ss_sn, index=TWELVE_CLASSES, columns=TWELVE_CLASSES).to_csv(out_dir / "figs3e_stereoseq_vs_snrna.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300, facecolor="white")
    specs = [
        (axes[0], C_mf_ss, "Class (Stereo-seq)", "Class (MERFISH+)", "C"),
        (axes[1], C_mf_sn, "Class (reference snRNA-seq)", "Class (MERFISH+)", "D"),
        (axes[2], C_ss_sn, "Class (reference snRNA-seq)", "Class (Stereo-seq)", "E"),
    ]
    for ax, mat, xlabel, ylabel, tag in specs:
        sns.heatmap(
            mat,
            cmap="RdBu_r",
            vmin=0.0,
            vmax=0.7,
            linewidths=0.6,
            linecolor="white",
            square=True,
            xticklabels=TWELVE_CLASSES,
            yticklabels=TWELVE_CLASSES,
            cbar_kws={"label": "Correlation coefficient", "shrink": 0.85},
            ax=ax,
        )
        ax.set_xlabel(xlabel, fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=11, labelpad=6)
        ax.tick_params(axis="x", labelsize=8.5, rotation=90)
        ax.tick_params(axis="y", labelsize=8.5, rotation=0)
        ax.text(-0.32, 1.06, tag, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    fig.tight_layout(w_pad=2.5)
    tc.save_figure(out_dir, "figs3cde", fig)

    off = ~np.eye(len(TWELVE_CLASSES), dtype=bool)
    metrics = {
        "n_classes": len(TWELVE_CLASSES),
        "n_shared_genes": len(shared_genes),
        "colorbar_vmin": 0.0,
        "colorbar_vmax": 0.7,
        "s3c_merfish_vs_stereoseq_median_diag_r": round(float(np.median(np.diag(C_mf_ss))), 4),
        "s3c_merfish_vs_stereoseq_mean_diag_r": round(float(np.mean(np.diag(C_mf_ss))), 4),
        "s3c_merfish_vs_stereoseq_mean_offdiag_r": round(float(np.mean(C_mf_ss[off])), 4),
        "s3d_merfish_vs_snrna_median_diag_r": round(float(np.median(np.diag(C_mf_sn))), 4),
        "s3d_merfish_vs_snrna_mean_diag_r": round(float(np.mean(np.diag(C_mf_sn))), 4),
        "s3d_merfish_vs_snrna_mean_offdiag_r": round(float(np.mean(C_mf_sn[off])), 4),
        "s3d_merfish_vs_snrna_diag_minus_offdiag": round(float(np.mean(np.diag(C_mf_sn)) - np.mean(C_mf_sn[off])), 4),
        "s3e_stereoseq_vs_snrna_median_diag_r": round(float(np.median(np.diag(C_ss_sn))), 4),
        "s3e_stereoseq_vs_snrna_mean_diag_r": round(float(np.mean(np.diag(C_ss_sn))), 4),
        "s3e_stereoseq_vs_snrna_mean_offdiag_r": round(float(np.mean(C_ss_sn[off])), 4),
        "s3e_stereoseq_vs_snrna_diag_minus_offdiag": round(float(np.mean(np.diag(C_ss_sn)) - np.mean(C_ss_sn[off])), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
