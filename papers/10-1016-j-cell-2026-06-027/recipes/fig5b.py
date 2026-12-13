#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure 5B: ISO-run ~23,000 gene MERFISH counts vs unamplified bulk RNA-seq FPKM (r = 0.82)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, read_xlsx_sheet, sum_h5ad_csr_by_sample, write_metrics


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    # Stream Sample 5 raw gene counts from binned_ISO_ccf.h5ad directly via h5py CSR (<300 MB RAM)
    iso_path = data_path(data_dir, "binned_iso")
    iso_b = ad.read_h5ad(iso_path, backed="r")
    vnames = iso_b.var_names.astype(str).values
    b_samp = iso_b.obs["sample"].values
    n_vars = iso_b.shape[1]
    iso_b.file.close()
    s5_sum = sum_h5ad_csr_by_sample(iso_path, b_samp, n_vars, target_samples=[5])[5]

    # Load bulk RNA-seq FPKM (GSM9183702_gene_fpkm.xlsx)
    rows_fpkm = read_xlsx_sheet(data_path(data_dir, "bulk_gene_fpkm"), "gene_fpkm")
    hdr = rows_fpkm[0]
    ig_n, ig_v = hdr.index("gene_name"), hdr.index("Sample_1")
    fpkm_map: dict[str, float] = {}
    for r in rows_fpkm[1:]:
        if len(r) > max(ig_n, ig_v) and r[ig_n] and r[ig_v] is not None and str(r[ig_n]) not in fpkm_map:
            fpkm_map[str(r[ig_n])] = float(r[ig_v])

    gene_rows = []
    for i, g in enumerate(vnames):
        if g.startswith("ENSMUST") or g.startswith("Blank"):
            continue
        if g in fpkm_map and s5_sum[i] > 0 and fpkm_map[g] > 0:
            gene_rows.append({"gene": g, "fpkm": fpkm_map[g], "merfish_counts": s5_sum[i]})
    df = pd.DataFrame(gene_rows)
    df.to_csv(out_dir / "fig5b_gene_correlation.csv", index=False)

    r_val, p_val = pearsonr(np.log10(df["fpkm"].values), np.log10(df["merfish_counts"].values))

    fig, ax = plt.subplots(figsize=(4.1, 4.2), dpi=300)
    ax.scatter(df["fpkm"].values, df["merfish_counts"].values, s=4.5, c="#1f77b4", alpha=0.45, linewidths=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(0.5, 1.2e6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])
    ax.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.minorticks_off()
    ax.tick_params(axis="both", labelsize=9.5, width=1.6, length=5)
    ax.set_xlabel("RNA-seq (FPKM)", fontsize=14, labelpad=4)
    ax.set_ylabel("MERFISH counts", fontsize=14, labelpad=4)
    ax.text(0.06, 0.92, f"r = {r_val:.2f}", transform=ax.transAxes, fontsize=13.5, va="top", ha="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(2.2)
    ax.spines["bottom"].set_linewidth(2.2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5b.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "fig5b",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sample": 5,
        "source_matrix": "binned_ISO_ccf.h5ad",
        "n_genes_compared": int(len(df)),
        "pearson_r_log10": round(float(r_val), 4),
        "pearson_r_rounded": round(float(r_val), 2),
        "p_value": float(p_val),
        "max_merfish_counts": float(df["merfish_counts"].max()),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
