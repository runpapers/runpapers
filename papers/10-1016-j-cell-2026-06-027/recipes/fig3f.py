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
Figure 3F: The rostral lateral septal nucleus (LSr) Hotspot spatial module
(A-U-2, 181 genes in Table S3 vs 207 printed in text) alongside individual
marker spatial maps (Glp1r, Rasd1, Trpc4, and summed Zic1-Zic5).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import (
    ANTERIOR_AP,
    build_ccf_region_slice,
    compute_hotspot_module_score,
    draw_ccf_contours,
    get_io_dirs,
    load_binned_wt,
    load_structure_graph,
    load_table_s3_anterior,
    rasterize_25um_grid,
    read_nrrd_uint32,
    write_metrics,
)

ZIC_GENES = ["Zic1", "Zic2", "Zic3", "Zic4", "Zic5"]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    lsr_genes = sorted([g for g in ant[ant["module"] == "A-U-2"]["gene"] if g in g2i])
    lsr_idx = [g2i[g] for g in lsr_genes]

    m1 = sample == "1"
    X1 = X[m1]
    sp1 = spatial[m1]
    btot1 = np.asarray(X1.sum(axis=1)).ravel().astype(np.float64)

    lsr_score = compute_hotspot_module_score(X1, lsr_idx, btot1, sp1, k=36)
    glp1r = X1[:, g2i["Glp1r"]].toarray().ravel().astype(np.float64)
    rasd1 = X1[:, g2i["Rasd1"]].toarray().ravel().astype(np.float64)
    trpc4 = X1[:, g2i["Trpc4"]].toarray().ravel().astype(np.float64)
    zic_present = [g for g in ZIC_GENES if g in g2i]
    zic_sum = np.asarray(X1[:, [g2i[g] for g in zic_present]].sum(axis=1)).ravel().astype(np.float64)

    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR"})
    ccf_mask = (reg166[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 224)

    panels = [
        ("LSr",       lsr_score, 1.2, True,  10.0, 99.3),
        ("Glp1r",     glp1r,     0.9, False,  0.0, 99.6),
        ("Rasd1",     rasd1,     0.9, False,  0.0, 99.2),
        ("Trpc4",     trpc4,     0.9, False,  0.0, 99.2),
        ("Zic1-Zic5", zic_sum,   1.3, False,  0.0, 99.2),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(12.2, 4.0), dpi=300, facecolor="white")
    for ax, (title, vec, sig, show_ccf, p_lo, p_hi) in zip(axes, panels):
        grid, mask, extent = rasterize_25um_grid(sp1, vec, smooth_sigma=sig)
        eff_mask = mask & ccf_mask
        grid_clipped = np.where(eff_mask, grid, np.nan)
        vals = grid[eff_mask]
        vmin = float(np.percentile(vals, p_lo)) if p_lo > 0 else 0.0
        vmax = max(float(np.percentile(vals, p_hi)), 1e-4)

        ax.set_facecolor("white")
        ax.imshow(grid_clipped, cmap="plasma", vmin=vmin, vmax=vmax, extent=extent, origin="upper", interpolation="nearest", zorder=2)
        if show_ccf:
            draw_ccf_contours(ax, reg166, color="#29b6f6", lw=0.65, smooth_sigma=0.75, ml_min=224, zorder=8)
        ax.set_xlim(222, 404)
        ax.set_ylim(304, 24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=13.5, fontweight="medium", y=-0.16, color="#111111")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.16, wspace=0.05)
    fig.savefig(out_dir / "fig3f.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "module": "A-U-2",
        "n_lsr_genes_table_s3": len(lsr_genes),
        "n_lsr_genes_printed_text": 207,
        "glp1r_in_module": bool("Glp1r" in lsr_genes),
        "rasd1_in_module": bool("Rasd1" in lsr_genes),
        "trpc4_in_module": bool("Trpc4" in lsr_genes),
        "zic_genes_present": zic_present,
        "zic_in_module": [g for g in zic_present if g in lsr_genes],
        "glp1r_total_counts": float(glp1r.sum()),
        "rasd1_total_counts": float(rasd1.sum()),
        "trpc4_total_counts": float(trpc4.sum()),
        "zic_sum_total_counts": float(zic_sum.sum()),
    })


if __name__ == "__main__":
    main()
