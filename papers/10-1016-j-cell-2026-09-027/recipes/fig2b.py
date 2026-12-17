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
"""Reproduce Figure 2B: 36x36 Subclass Pearson correlation matrix (MERFISH+ vs Allen HMBA snRNA-seq)."""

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


# Exact 36-subclass order matching published Figure 2B (alphabetical in 2025 preprint names,
# displayed with 2026 published names).
SUBCLASS_ORDER_PREPRINT = [
    "ACx MEIS2 GABA",
    "Astrocyte",
    "CN Cholinergic GABA",
    "CN GABA-Glut",
    "CN LAMP5-CXCL14 GABA",
    "CN LAMP5-LHX6 GABA",
    "CN LHX8 GABA",
    "CN MEIS2 GABA",
    "CN ONECUT1 GABA",
    "CN ST18 GABA",
    "CN VIP GABA",
    "COP",
    "Endo",
    "Ependymal",
    "F GABA",
    "F Glut",
    "F M GATA3 GABA",
    "F M Glut",
    "Lymphocyte",
    "M Dopa",
    "Macrophage",
    "Microglia",
    "Monocyte",
    "OPC",
    "OT Granular GABA",
    "Oligodendrocyte",
    "Pericyte",
    "SMC",
    "SN PAX7 GABA",
    "STR D1 MSN",
    "STR D2 MSN",
    "STR Hybrid MSN",
    "STR RSPO2 GABA",
    "STR SST GABA",
    "STR SST-CHODL GABA",
    "VLMC",
]


def compute_merfish_subclass_means_1e4(
    data_dir: Path,
    matched_genes: list[str],
    all_genes: list[str],
    sample_keys: list[str],
) -> pd.DataFrame:
    gene_idx = np.array([all_genes.index(g) for g in matched_genes], dtype=np.int64)
    n_g = len(matched_genes)
    lbl_to_id = {lb: i for i, lb in enumerate(SUBCLASS_ORDER_PREPRINT)}
    sums = np.zeros((len(SUBCLASS_ORDER_PREPRINT), n_g), dtype=np.float64)
    counts = np.zeros(len(SUBCLASS_ORDER_PREPRINT), dtype=np.int64)

    for sk in sample_keys:
        fp = data_dir / str(tc.MERFISH_BY_KEY[sk]["filename"])
        with h5py.File(fp, "r") as f:
            subs = tc.read_h5_col(f["obs"], "Subclass")
            lbl_ids = np.array([lbl_to_id.get(str(s), -1) for s in subs], dtype=np.int32)
            xraw = f["obsm"]["X_raw"]
            n_obs = xraw.shape[0]
            for i0 in range(0, n_obs, 80000):
                i1 = min(n_obs, i0 + 80000)
                mat = xraw[i0:i1][:, gene_idx].astype(np.float64)
                rs = mat.sum(axis=1, keepdims=True)
                nz = rs[:, 0] > 0
                mat[nz] = np.log1p(mat[nz] * (1e4 / rs[nz]))
                c_lbl = lbl_ids[i0:i1]
                for lid in np.unique(c_lbl):
                    if lid < 0:
                        continue
                    m = c_lbl == lid
                    sums[lid] += mat[m].sum(axis=0)
                    counts[lid] += int(m.sum())

    means = np.divide(sums, np.maximum(counts[:, None], 1))
    return pd.DataFrame(means, index=SUBCLASS_ORDER_PREPRINT, columns=matched_genes)


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")

    # Stream Allen HMBA human snRNA-seq Subclass means on shared genes (normalize_total 1e4 + log1p)
    sn_means, sn_counts, matched = tc.compute_hmba_snrna_means_log1p_1e4(
        data_dir, all_genes, level="Subclass"
    )
    # Map HMBA final Subclass names to preprint keys so index aligns 1:1
    sn_means.index = [tc.FINAL_TO_PREPRINT_SUBCLASS.get(s, s) for s in sn_means.index]
    sn_means = sn_means.groupby(level=0).mean()

    sample_keys = [str(s["key"]) for s in tc.MERFISH_SAMPLES]
    mf_means = compute_merfish_subclass_means_1e4(data_dir, matched, all_genes, sample_keys)

    # Align both matrices to SUBCLASS_ORDER_PREPRINT
    present = [s for s in SUBCLASS_ORDER_PREPRINT if s in sn_means.index and s in mf_means.index]
    X_mf = mf_means.loc[present].to_numpy(dtype=np.float64)
    X_sn = sn_means.loc[present].to_numpy(dtype=np.float64)

    # Row-wise Pearson correlation matrix (MERFISH+ rows x snRNA-seq cols)
    X_mf_c = X_mf - X_mf.mean(axis=1, keepdims=True)
    X_sn_c = X_sn - X_sn.mean(axis=1, keepdims=True)
    mf_norm = np.linalg.norm(X_mf_c, axis=1, keepdims=True)
    sn_norm = np.linalg.norm(X_sn_c, axis=1, keepdims=True)
    corr = (X_mf_c @ X_sn_c.T) / np.maximum(mf_norm @ sn_norm.T, 1e-12)

    disp_labels = [tc.PREPRINT_TO_FINAL_SUBCLASS.get(s, s) for s in present]
    corr_df = pd.DataFrame(corr, index=disp_labels, columns=disp_labels)
    corr_df.to_csv(out_dir / "fig2b_subclass_correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=300, facecolor="white")
    sns.heatmap(
        corr_df,
        cmap="RdBu_r",
        vmin=0.0,
        vmax=0.7,
        linewidths=0.45,
        linecolor="white",
        square=True,
        xticklabels=disp_labels,
        yticklabels=disp_labels,
        cbar_kws={"label": "Pearson correlation coefficient", "shrink": 0.92},
        ax=ax,
    )
    ax.set_xlabel("Cell types (snRNA-seq)", fontsize=13, labelpad=8)
    ax.set_ylabel("Cell types (MERFISH+)", fontsize=13, labelpad=8)
    ax.tick_params(axis="x", labelsize=8.5, rotation=90)
    ax.tick_params(axis="y", labelsize=8.5, rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Pearson correlation coefficient", fontsize=12)

    tc.save_figure(out_dir, "fig2b", fig)

    diag = np.diag(corr)
    off_mask = ~np.eye(len(present), dtype=bool)
    off_diag = corr[off_mask]
    top1_hits = int(np.sum(np.argmax(corr, axis=1) == np.arange(len(present))))

    metrics: dict[str, object] = {
        "n_subclasses": len(present),
        "n_shared_genes": len(matched),
        "colorbar_vmin": 0.0,
        "colorbar_vmax": 0.7,
        "median_diagonal_r": round(float(np.median(diag)), 4),
        "mean_diagonal_r": round(float(np.mean(diag)), 4),
        "mean_off_diagonal_r": round(float(np.mean(off_diag)), 4),
        "top1_diagonal_match_count": top1_hits,
        "top1_diagonal_match_frac": round(float(top1_hits / len(present)), 4),
    }
    for lb, val in zip(disp_labels, diag):
        key = "diag_" + lb.lower().replace(" ", "_").replace("-", "_")
        metrics[key] = round(float(val), 4)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
