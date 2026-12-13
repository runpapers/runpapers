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
Figure 3E: The indusium griseum (IG) Hotspot spatial module (A-U-3, 34 genes)
with magenta zoom box [5525, 3225, 6000, 4250] um and 25-um pixel-grid zoom
heatmaps of the module score (Zoom) and marker genes Scgn and Cabp7.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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

# Exact calibrated magenta zoom box around IG on Replicate 1 (Sample 1, 21x40 25-um pixels, zero empty medial margin)
ZOOM_X0_UM, ZOOM_Y0_UM = 5575.0, 3275.0
ZOOM_X1_UM, ZOOM_Y1_UM = 6100.0, 4275.0


def build_zoom_grid(sp_um: np.ndarray, vals: np.ndarray) -> np.ndarray:
    gx0, gy0 = int(np.floor(ZOOM_X0_UM / 25.0)), int(np.floor(ZOOM_Y0_UM / 25.0))
    gw = int(np.floor(ZOOM_X1_UM / 25.0)) - gx0
    gh = int(np.floor(ZOOM_Y1_UM / 25.0)) - gy0
    zm = (
        (sp_um[:, 0] >= ZOOM_X0_UM) & (sp_um[:, 0] < ZOOM_X1_UM)
        & (sp_um[:, 1] >= ZOOM_Y0_UM) & (sp_um[:, 1] < ZOOM_Y1_UM)
    )
    grid = np.zeros((gh, gw), dtype=np.float64)
    ix = np.clip(np.floor(sp_um[zm, 0] / 25.0).astype(int) - gx0, 0, gw - 1)
    iy = np.clip(np.floor(sp_um[zm, 1] / 25.0).astype(int) - gy0, 0, gh - 1)
    np.add.at(grid, (iy, ix), vals[zm])
    return grid


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    ig_genes = sorted([g for g in ant[ant["module"] == "A-U-3"]["gene"] if g in g2i])
    ig_idx = [g2i[g] for g in ig_genes]

    m1 = sample == "1"
    X1 = X[m1]
    sp1 = spatial[m1]
    btot1 = np.asarray(X1.sum(axis=1)).ravel().astype(np.float64)

    ig_score = compute_hotspot_module_score(X1, ig_idx, btot1, sp1, k=36)
    scgn_cnt = X1[:, g2i["Scgn"]].toarray().ravel().astype(np.float64)
    cabp7_cnt = X1[:, g2i["Cabp7"]].toarray().ravel().astype(np.float64)

    grid_ig, mask_ig, ext_ig = rasterize_25um_grid(sp1, ig_score, smooth_sigma=1.0)
    z_score_grid = build_zoom_grid(sp1, np.maximum(ig_score, 0.0))
    z_scgn = build_zoom_grid(sp1, scgn_cnt)
    z_cabp7 = build_zoom_grid(sp1, cabp7_cnt)

    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR", "IG"})
    ccf_mask = (reg166[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 223)
    eff_mask = mask_ig & ccf_mask
    grid_ig_clipped = np.where(eff_mask, grid_ig, np.nan)

    fig, axes = plt.subplots(4, 1, figsize=(3.2, 10.6), dpi=300, facecolor="white",
                             gridspec_kw={"height_ratios": [1.35, 1.0, 1.0, 1.0], "hspace": 0.14})

    # Top panel: Whole anterior hemisphere IG module + magenta zoom box
    ax = axes[0]
    vals = grid_ig[eff_mask]
    ax.imshow(grid_ig_clipped, cmap="plasma", vmin=float(np.percentile(vals, 10)), vmax=float(np.percentile(vals, 99.6)),
              extent=ext_ig, origin="upper", interpolation="nearest", zorder=2)
    draw_ccf_contours(ax, reg166, color="#29b6f6", lw=0.65, smooth_sigma=0.75, ml_min=223, zorder=8)
    ax.add_patch(Rectangle(
        (ZOOM_X0_UM / 25.0, ZOOM_Y0_UM / 25.0),
        (ZOOM_X1_UM - ZOOM_X0_UM) / 25.0, (ZOOM_Y1_UM - ZOOM_Y0_UM) / 25.0,
        fill=False, edgecolor="#ff00ff", lw=3.0, zorder=12
    ))
    ax.text(388, 294, "IG", fontsize=15.0, fontweight="medium", color="#111111", ha="right", va="bottom")
    ax.set_xlim(218, 404)
    ax.set_ylim(304, 24)
    ax.set_aspect("equal")
    ax.axis("off")

    # Zoomed module score, Scgn, and Cabp7 25-um pixel grids
    for ax_z, arr, lbl, p_hi in [
        (axes[1], z_score_grid, "Zoom", 99.5),
        (axes[2], z_scgn,       "Scgn", 99.0),
        (axes[3], z_cabp7,      "Cabp7", 99.0),
    ]:
        pos = arr[arr > 0]
        vmax = float(np.percentile(pos, p_hi)) if len(pos) > 3 else max(float(arr.max()), 1.0)
        ax_z.imshow(arr, cmap="plasma", vmin=0.0, vmax=vmax, origin="upper", interpolation="nearest", aspect="equal")
        ax_z.set_xticks([]); ax_z.set_yticks([])
        for sp in ax_z.spines.values():
            sp.set_visible(False)
        ax_z.set_ylabel(lbl, fontsize=14.0, fontweight="medium", rotation=90, labelpad=8, color="#111111")

    fig.subplots_adjust(left=0.22, right=0.95, top=0.98, bottom=0.02)
    fig.savefig(out_dir / "fig3e.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "module": "A-U-3",
        "n_ig_module_genes": len(ig_genes),
        "scgn_in_module": bool("Scgn" in ig_genes),
        "cabp7_in_module": bool("Cabp7" in ig_genes),
        "zoom_box_um": [ZOOM_X0_UM, ZOOM_Y0_UM, ZOOM_X1_UM, ZOOM_Y1_UM],
        "zoom_grid_shape_rows_cols": list(z_scgn.shape),
        "scgn_total_in_zoom": int(z_scgn.sum()),
        "cabp7_total_in_zoom": int(z_cabp7.sum()),
    })


if __name__ == "__main__":
    main()
