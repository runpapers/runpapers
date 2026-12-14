#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""
Figure S4A: De novo raw-count Hotspot Bernoulli (k = 36) pairwise spatial
correlation matrices for anterior Replicate 1 (top), Replicate 2 (middle), and
their difference matrix Replicate 1 - Replicate 2 (bottom) on [-8, +8] RdBu_r
scale, ordered consistently by the averaged-matrix hierarchical module order.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_hotspot_denovo import (
    FINE_MODULE_ORDER,
    block_downsample,
    run_anterior_denovo_hotspot,
    seriate_module_blocks,
)
from _wt_spatial import (
    get_io_dirs,
    load_binned_wt,
    load_table_s3_anterior,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")

    res = run_anterior_denovo_hotspot(X, genes, sample, spatial, ant, k=36, fdr_thresh=0.01, z_thresh=2.0)
    ant_assigned = res["ant_assigned"]
    C1 = res["C1_s3"]
    C2 = res["C2_s3"]
    C_avg = res["C_avg_s3"]
    dn_metrics = res["denovo_metrics"]

    # Replicate correlation & difference diagnostics on upper triangle
    triu_i = np.triu_indices(C1.shape[0], k=1)
    v1 = C1[triu_i][::50].astype(np.float64)
    v2 = C2[triu_i][::50].astype(np.float64)
    diff_s = v1 - v2
    rep_mat_r = float(np.corrcoef(v1, v2)[0, 1])
    mean_abs_diff = float(np.mean(np.abs(diff_s)))
    median_abs_diff = float(np.median(np.abs(diff_s)))
    p95_abs_diff = float(np.percentile(np.abs(diff_s), 95))
    frac_pairs_lt_minus4 = float(np.mean(C_avg[triu_i] < -4.0))

    mods_arr = ant_assigned["module"].to_numpy()
    perm = seriate_module_blocks(C_avg, mods_arr, FINE_MODULE_ORDER)
    del C_avg

    C1_img = block_downsample(C1[np.ix_(perm, perm)], out_n=520)
    C2_img = block_downsample(C2[np.ix_(perm, perm)], out_n=520)
    Cdiff_img = C1_img - C2_img
    del C1, C2

    # --- Render 3 stacked heatmaps matching published Figure S4A ---
    fig = plt.figure(figsize=(4.4, 11.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        3, 2, width_ratios=[18.0, 0.9], height_ratios=[1.0, 1.0, 1.0],
        hspace=0.14, wspace=0.05, left=0.14, right=0.88, top=0.975, bottom=0.025,
    )

    panels = [
        ("Replicate 1", C1_img),
        ("Replicate 2", C2_img),
        ("Difference",  Cdiff_img),
    ]
    for row_i, (lbl, img) in enumerate(panels):
        ax = fig.add_subplot(gs[row_i, 0])
        cax = fig.add_subplot(gs[row_i, 1])
        im = ax.imshow(img, cmap="RdBu_r", vmin=-8.0, vmax=8.0, aspect="equal", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(lbl, fontsize=11.5, fontweight="medium", labelpad=6, color="#111111")
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(1.0)
        cb = fig.colorbar(im, cax=cax, ticks=[-8, 0, 8])
        cb.ax.tick_params(labelsize=9.0, length=3.0, width=0.8)
        cb.outline.set_linewidth(0.8)

    fig.savefig(out_dir / "figs4a.png", dpi=300, facecolor="white")
    plt.close(fig)

    out_metrics = {
        "n_assigned_genes": int(len(ant_assigned)),
        "replicate_pairwise_corr_r": round(rep_mat_r, 4),
        "mean_abs_diff_local_z": round(mean_abs_diff, 4),
        "median_abs_diff_local_z": round(median_abs_diff, 4),
        "p95_abs_diff_local_z": round(p95_abs_diff, 4),
        "frac_pairs_lt_minus4": round(frac_pairs_lt_minus4, 4),
        "heatmap_vmin": -8.0,
        "heatmap_vmax": 8.0,
    }
    out_metrics.update(dn_metrics)
    write_metrics(out_dir, out_metrics)


if __name__ == "__main__":
    main()
