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
Figure 3A: De novo raw-count Hotspot Bernoulli (k = 36) anterior spatial pairwise
correlation matrix averaged across both anterior coronal sections (Sample 1 and
Sample 2), ordered by hierarchical module structure with fine (>=30 genes) inner
bar and coarse (>=300 genes) outer bar, plus full de novo raw-count clustering
concordance audit against Table S3 (mmc4.xlsx).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_hotspot_denovo import (
    COARSE_COLORS,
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
    data_dir, out_dir, seed = get_io_dirs()
    rng = np.random.default_rng(seed)

    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")

    # 100% de novo raw-count Bernoulli Hotspot (autocorrelation FDR<0.01, C1/C2, bottom-up UPGMA)
    res = run_anterior_denovo_hotspot(X, genes, sample, spatial, ant, k=36, fdr_thresh=0.01, z_thresh=2.0)
    ant_assigned = res["ant_assigned"]
    C1 = res["C1_s3"]
    C2 = res["C2_s3"]
    C_avg = res["C_avg_s3"]
    dn_metrics = res["denovo_metrics"]

    # Replicate correlation between S1 and S2 upper-triangle pairwise matrices
    triu_i = np.triu_indices(C1.shape[0], k=1)
    rep_mat_r = float(np.corrcoef(C1[triu_i][::50], C2[triu_i][::50])[0, 1])
    frac_pairs_lt_minus4 = float(np.mean(C_avg[triu_i] < -4.0))
    del C1, C2

    mods_arr = ant_assigned["module"].to_numpy()
    coarse_arr = ant_assigned["coarse"].to_numpy()
    perm = seriate_module_blocks(C_avg, mods_arr, FINE_MODULE_ORDER)

    C_ord = C_avg[np.ix_(perm, perm)]
    mods_ord = mods_arr[perm]
    coarse_ord = coarse_arr[perm]

    # Deterministic block contrast (mean intra-coarse vs inter-coarse local Z)
    ii = rng.integers(0, len(perm), size=400000)
    jj = rng.integers(0, len(perm), size=400000)
    ok = ii != jj
    same_c = coarse_ord[ii[ok]] == coarse_ord[jj[ok]]
    vals_s = C_ord[ii[ok], jj[ok]]
    mean_intra_z = float(vals_s[same_c].mean())
    mean_inter_z = float(vals_s[~same_c].mean())

    # Downsample to 580x580 for crisp figure rendering
    C_img = block_downsample(C_ord, out_n=580)

    # Build RGB strips for fine (inner) and coarse (outer) bars
    fine_pal = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    fine_cmap = {m: fine_pal[i % len(fine_pal)] for i, m in enumerate(FINE_MODULE_ORDER)}
    fine_rgb = np.array([fine_cmap[m] for m in mods_ord], dtype=np.float32)[None, :, :]
    coarse_rgb = np.array([to_rgb(COARSE_COLORS.get(c, "#ffffff")) for c in coarse_ord], dtype=np.float32)[None, :, :]

    fig = plt.figure(figsize=(6.4, 7.1), dpi=300, facecolor="white")
    gs = fig.add_gridspec(3, 1, height_ratios=[18.0, 0.85, 0.85], hspace=0.04, left=0.05, right=0.95, top=0.96, bottom=0.04)

    ax_hm = fig.add_subplot(gs[0])
    ax_hm.imshow(C_img, cmap="RdBu_r", vmin=-8.0, vmax=8.0, aspect="auto", interpolation="nearest")
    ax_hm.set_xticks([]); ax_hm.set_yticks([])
    for sp in ax_hm.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.2)

    ax_fine = fig.add_subplot(gs[1])
    ax_fine.imshow(fine_rgb, aspect="auto", interpolation="nearest")
    ax_fine.set_xticks([]); ax_fine.set_yticks([])
    for sp in ax_fine.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.0)

    ax_coarse = fig.add_subplot(gs[2])
    ax_coarse.imshow(coarse_rgb, aspect="auto", interpolation="nearest")
    ax_coarse.set_xticks([]); ax_coarse.set_yticks([])
    for sp in ax_coarse.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.0)

    fig.savefig(out_dir / "fig3a.png", dpi=300, facecolor="white")
    plt.close(fig)

    out_metrics = {
        "n_table_s3_anterior_total": int(len(ant)),
        "n_assigned_genes_plotted": int(len(ant_assigned)),
        "n_unassigned_genes_minus1": int(ant["module"].isin(["-1", "-1.0"]).sum()),
        "n_fine_modules": len(FINE_MODULE_ORDER),
        "n_coarse_modules": 7,
        "replicate_pairwise_corr_r": round(rep_mat_r, 4),
        "mean_intra_coarse_local_z": round(mean_intra_z, 3),
        "mean_inter_coarse_local_z": round(mean_inter_z, 3),
        "frac_pairs_lt_minus4": round(frac_pairs_lt_minus4, 4),
        "heatmap_vmin": -8.0,
        "heatmap_vmax": 8.0,
    }
    out_metrics.update(dn_metrics)
    write_metrics(out_dir, out_metrics)


if __name__ == "__main__":
    main()
