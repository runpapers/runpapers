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
"""Reproduce Figure 5C: Isoform replicate reproducibility (r=0.96), bulk Salmon TPM (r=0.69), and probe-count stratification."""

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
from _trackb_de_lr_iso import (
    data_path,
    get_dirs,
    load_iso_codebook_and_probes,
    sum_h5ad_csr_by_sample,
    write_metrics,
)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    iso_path = data_path(data_dir, "binned_iso")
    iso_b = ad.read_h5ad(iso_path, backed="r")
    vnames = iso_b.var_names.astype(str).values
    b_samp = iso_b.obs["sample"].values
    n_vars = iso_b.shape[1]
    iso_b.file.close()
    sums = sum_h5ad_csr_by_sample(iso_path, b_samp, n_vars, target_samples=[5, 6])

    iso_idx = np.where([v.startswith("ENSMUST") for v in vnames])[0]
    iso_ids = vnames[iso_idx]
    s5_iso = sums[5][iso_idx]
    s6_iso = sums[6][iso_idx]

    # Left: Replicate 1 (Sample 5) vs Replicate 2 (Sample 6)
    ok_rep = (s5_iso > 0) & (s6_iso > 0)
    r_rep, _ = pearsonr(np.log10(s5_iso[ok_rep]), np.log10(s6_iso[ok_rep]))

    # Middle & Right: Sample 5 vs Salmon bulk TPM (GSM9797113) stratified by probe count (mmc3)
    tpm_df = pd.read_csv(data_path(data_dir, "bulk_tx_tpm"))
    tpm_df["ensmust"] = tpm_df["Name"].astype(str).str.split("|").str[0].str.split(".").str[0]
    tpm_map = dict(zip(tpm_df["ensmust"], tpm_df["TPM"].astype(float)))
    _, _, probe_cnt = load_iso_codebook_and_probes(data_path(data_dir, "mmc2"), data_path(data_dir, "mmc3"))

    tpm_vals = np.array([tpm_map.get(e, 0.0) for e in iso_ids], dtype=np.float64)
    n_probes = np.array([probe_cnt.get(e, 0) for e in iso_ids], dtype=np.int32)
    ok_bulk = (s5_iso > 0) & (tpm_vals > 0)
    r_bulk_all, _ = pearsonr(np.log10(tpm_vals[ok_bulk]), np.log10(s5_iso[ok_bulk]))

    r_by_probe: dict[int, float] = {}
    n_by_probe: dict[int, int] = {}
    for p_cnt in (6, 5, 4):
        ok_p = ok_bulk & (n_probes == p_cnt)
        r_p, _ = pearsonr(np.log10(tpm_vals[ok_p]), np.log10(s5_iso[ok_p]))
        r_by_probe[p_cnt] = float(r_p)
        n_by_probe[p_cnt] = int(ok_p.sum())

    pd.DataFrame(
        {
            "isoform_id": iso_ids,
            "merfish_s5": s5_iso,
            "merfish_s6": s6_iso,
            "bulk_tpm": tpm_vals,
            "n_probes": n_probes,
        }
    ).to_csv(out_dir / "fig5c_isoform_validation.csv", index=False)

    # Render 3-panel Figure 5C
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.65), gridspec_kw={"width_ratios": [1.2, 1.2, 0.65]}, dpi=300)

    # Panel 1: replicate scatter
    ax = axes[0]
    ax.scatter(s5_iso[ok_rep], s6_iso[ok_rep], s=3.5, c="#1f77b4", alpha=0.42, linewidths=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e0, 1.2e6)
    ax.set_ylim(1e0, 1.2e6)
    ax.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.minorticks_off()
    ax.tick_params(labelsize=7.5, width=1.4, length=4)
    ax.set_xlabel("MERFISH counts\n(replicate 1)", fontsize=11.5)
    ax.set_ylabel("MERFISH counts\n(replicate 2)", fontsize=11.5)
    ax.text(0.06, 0.94, f"r = {r_rep:.2f}", transform=ax.transAxes, fontsize=11, va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    # Panel 2: bulk TPM scatter
    ax = axes[1]
    ax.scatter(tpm_vals[ok_bulk], s5_iso[ok_bulk], s=3.5, c="#1f77b4", alpha=0.42, linewidths=0, rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(0.5, 1.2e6)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])
    ax.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax.minorticks_off()
    ax.tick_params(labelsize=7.5, width=1.4, length=4)
    ax.set_xlabel("RNA-seq (TPM)", fontsize=11.5)
    ax.set_ylabel("MERFISH counts", fontsize=11.5)
    ax.text(0.06, 0.94, f"r = {r_bulk_all:.2f}", transform=ax.transAxes, fontsize=11, va="top")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    # Panel 3: bar plot by probe count
    ax = axes[2]
    xs = np.arange(3)
    vals = [r_by_probe[6], r_by_probe[5], r_by_probe[4]]
    ax.bar(xs, vals, width=0.95, color="#8cb4dc", edgecolor="black", linewidth=0.9)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.85, 2.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(xs)
    ax.set_xticklabels(["6 probes", "5 probes", "4 probes"], rotation=45, ha="right", fontsize=10)
    ax.tick_params(axis="y", labelsize=10, width=1.1, length=5)
    ax.tick_params(axis="x", width=1.1, length=5)
    ax.set_ylabel("Pearson correlation", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig5c.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "fig5c",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_isoforms_replicate": int(ok_rep.sum()),
        "replicate_pearson_r_log10": round(float(r_rep), 4),
        "n_isoforms_bulk": int(ok_bulk.sum()),
        "bulk_pearson_r_all": round(float(r_bulk_all), 4),
        "bulk_pearson_r_6probes": round(r_by_probe[6], 4),
        "bulk_pearson_r_5probes": round(r_by_probe[5], 4),
        "bulk_pearson_r_4probes": round(r_by_probe[4], 4),
        "n_isoforms_6probes": n_by_probe[6],
        "n_isoforms_5probes": n_by_probe[5],
        "n_isoforms_4probes": n_by_probe[4],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
