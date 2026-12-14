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
Figure S4B: All 51 high-resolution (>=30 genes) anterior Hotspot spatial gene
modules displayed side-by-side for Replicate 1 (Sample 1) and Replicate 2
(Sample 2), computed directly from raw counts in binned_WT_ccf.h5ad, with
quantitative replicate spatial correlation verifying A-I-1 as the artifact module.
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
    build_knn_smoother,
    compute_module_scores_batch,
)
from _wt_spatial import (
    ANTERIOR_AP,
    build_ccf_region_slice,
    draw_ccf_contours,
    get_io_dirs,
    load_binned_wt,
    load_structure_graph,
    load_table_s3_anterior,
    rasterize_25um_grid,
    read_nrrd_uint32,
    write_metrics,
)

# Exact 4-row layout matching published Figure S4B (13 + 13 + 13 + 12 = 51 modules)
S4B_ROWS: list[list[str]] = [
    FINE_MODULE_ORDER[0:13],   # A-I-1..A-I-11, A-IV-1, A-IV-2
    FINE_MODULE_ORDER[13:26],  # A-II-1..A-II-4, A-III-1..A-III-8, A-IV-3
    FINE_MODULE_ORDER[26:39],  # A-IV-4..A-IV-16
    FINE_MODULE_ORDER[39:51],  # A-U-1, A-V-1..3, A-VI-1..2, A-U-2, A-U-3, A-VII-1..4
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    mod_gene_idx: dict[str, list[int]] = {
        m: [g2i[g] for g in ant[ant["module"] == m]["gene"] if g in g2i]
        for m in FINE_MODULE_ORDER
    }

    m1 = sample == "1"
    m2 = sample == "2"
    X1_csc = X[m1].tocsc()
    X2_csc = X[m2].tocsc()
    sp1, sp2 = spatial[m1], spatial[m2]
    bt1 = np.asarray(X[m1].sum(axis=1)).ravel().astype(np.float64)
    bt2 = np.asarray(X[m2].sum(axis=1)).ravel().astype(np.float64)

    S1 = build_knn_smoother(sp1, k=36)
    S2 = build_knn_smoother(sp2, k=36)
    scores1 = compute_module_scores_batch(X1_csc, bt1, S1, mod_gene_idx)
    scores2 = compute_module_scores_batch(X2_csc, bt2, S2, mod_gene_idx)

    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR"})
    ccf_mask = (reg166[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 224)

    # Pre-rasterize both slices for all 51 modules and compute spatial replicate correlation r
    grids1: dict[str, np.ndarray] = {}
    grids2: dict[str, np.ndarray] = {}
    rep_spatial_r: dict[str, float] = {}
    extent = (218.0, 405.0, 306.0, 24.0)
    for m in FINE_MODULE_ORDER:
        g1, mk1, extent = rasterize_25um_grid(sp1, scores1[m], smooth_sigma=1.1)
        g2, mk2, _ = rasterize_25um_grid(sp2, scores2[m], smooth_sigma=1.1)
        e1 = mk1 & ccf_mask
        e2 = mk2 & ccf_mask
        grids1[m] = np.where(e1, g1, np.nan)
        grids2[m] = np.where(e2, g2, np.nan)
        both = e1 & e2
        r_val = float(np.corrcoef(g1[both], g2[both])[0, 1]) if int(both.sum()) > 10 else 0.0
        rep_spatial_r[m] = round(r_val, 4)

    # --- Render 4 double-rows x 13 cols matching published Figure S4B ---
    fig = plt.figure(figsize=(14.5, 11.2), dpi=300, facecolor="white")
    fig.suptitle("Resolution: >= 30 genes per module", fontsize=13.0, fontweight="medium", y=0.985, color="#111111")

    outer_gs = fig.add_gridspec(4, 1, hspace=0.22, left=0.04, right=0.99, top=0.945, bottom=0.015)

    for block_i, row_mods in enumerate(S4B_ROWS):
        sub_gs = outer_gs[block_i].subgridspec(2, 13, hspace=0.04, wspace=0.04)
        for col_i in range(13):
            if col_i >= len(row_mods):
                continue
            m = row_mods[col_i]
            for rep_i, g_arr in enumerate((grids1[m], grids2[m])):
                ax = fig.add_subplot(sub_gs[rep_i, col_i])
                vals = g_arr[np.isfinite(g_arr)]
                vmin = float(np.percentile(vals, 10))
                vmax = float(np.percentile(vals, 99.0))
                ax.set_facecolor("white")
                ax.imshow(g_arr, cmap="plasma", vmin=vmin, vmax=vmax, extent=extent, origin="upper", interpolation="nearest", zorder=2)
                draw_ccf_contours(ax, reg166, color="#29b6f6", lw=0.35, smooth_sigma=0.75, ml_min=224, zorder=8)
                ax.set_xlim(222, 404)
                ax.set_ylim(304, 24)
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp_obj in ax.spines.values():
                    sp_obj.set_visible(False)
                if rep_i == 0:
                    ax.set_title(m, fontsize=7.6, pad=2.5, fontweight="normal", color="#111111")
                if col_i == 0:
                    ax.set_ylabel(f"Replicate {rep_i + 1}", fontsize=7.6, labelpad=4, color="#222222")

    fig.savefig(out_dir / "figs4b.png", dpi=300, facecolor="white")
    plt.close(fig)

    other_rs = [v for k, v in rep_spatial_r.items() if k != "A-I-1"]
    sorted_by_r = sorted(rep_spatial_r.items(), key=lambda kv: kv[1])
    write_metrics(out_dir, {
        "n_fine_modules": len(FINE_MODULE_ORDER),
        "a_i_1_rep_spatial_r": rep_spatial_r["A-I-1"],
        "lowest_rep_spatial_r_module": sorted_by_r[0][0],
        "lowest_rep_spatial_r_value": sorted_by_r[0][1],
        "median_other50_rep_spatial_r": round(float(np.median(other_rs)), 4),
        "min_other50_rep_spatial_r": round(float(np.min(other_rs)), 4),
        "max_other50_rep_spatial_r": round(float(np.max(other_rs)), 4),
        "n_other50_r_gt_0p5": int(sum(v > 0.5 for v in other_rs)),
        "per_module_rep_spatial_r": rep_spatial_r,
    })


if __name__ == "__main__":
    main()
