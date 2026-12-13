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
Figure 3D: Five fine-resolution anterior Hotspot spatial gene modules aligned
with small anatomical structures (SSp-m4 = A-IV-12, CLA/EP = A-IV-2,
PIR = A-IV-16, OT = A-I-2, VL = A-VI-1; verified from Figure S4C).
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

SMALL_STRUCT_SPECS = [
    ("A-IV-12", "SSp-m4", True),
    ("A-IV-2",  "CLA/EP", False),
    ("A-IV-16", "PIR",    False),
    ("A-I-2",   "OT",     False),
    ("A-VI-1",  "VL",     False),
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    m1 = sample == "1"
    X1 = X[m1]
    sp1 = spatial[m1]
    btot1 = np.asarray(X1.sum(axis=1)).ravel().astype(np.float64)

    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg_base = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR"})
    # Layer contours for SSp-m4 panel
    sl166 = vol[ANTERIOR_AP]
    reg_layers = reg_base.copy()
    for vid in np.unique(sl166):
        v = nodes.get(int(vid))
        if not v or "Isocortex" not in v["path"]:
            continue
        acr = v["acronym"]
        if acr.endswith("1"): reg_layers[sl166 == vid] = 900001
        elif acr.endswith("2/3"): reg_layers[sl166 == vid] = 900002
        elif acr.endswith("4"): reg_layers[sl166 == vid] = 900003
        elif acr.endswith("5"): reg_layers[sl166 == vid] = 900004
        elif acr.endswith("6a"): reg_layers[sl166 == vid] = 900005
        elif acr.endswith("6b"): reg_layers[sl166 == vid] = 900006
    ccf_mask = (reg_base[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 224)

    fig, axes = plt.subplots(1, 5, figsize=(12.2, 4.0), dpi=300, facecolor="white")
    stats_out = {}

    for ax, (mod, label, show_layers) in zip(axes, SMALL_STRUCT_SPECS):
        gidx = [g2i[g] for g in ant[ant["module"] == mod]["gene"] if g in g2i]
        score = compute_hotspot_module_score(X1, gidx, btot1, sp1, k=36)
        grid, mask, extent = rasterize_25um_grid(sp1, score, smooth_sigma=1.2)
        eff_mask = mask & ccf_mask
        grid_clipped = np.where(eff_mask, grid, np.nan)
        vals = grid[eff_mask]
        vmin = float(np.percentile(vals, 10))
        vmax = float(np.percentile(vals, 99.4))

        ax.set_facecolor("white")
        ax.imshow(grid_clipped, cmap="plasma", vmin=vmin, vmax=vmax, extent=extent, origin="upper", interpolation="nearest", zorder=2)
        draw_ccf_contours(ax, reg_layers if show_layers else reg_base, color="#29b6f6", lw=0.65, smooth_sigma=0.75, ml_min=224, zorder=8)
        ax.set_xlim(222, 404)
        ax.set_ylim(304, 24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(label, fontsize=13.5, fontweight="medium", y=-0.16, color="#111111")
        stats_out[label] = {"module": mod, "n_genes": len(gidx), "score_p994": round(vmax, 4), "score_max": round(float(np.nanmax(vals)), 4)}

    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.16, wspace=0.05)
    fig.savefig(out_dir / "fig3d.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "ccf_ap_index": ANTERIOR_AP,
        "n_genes_ssp_m4": stats_out["SSp-m4"]["n_genes"],
        "n_genes_cla_ep": stats_out["CLA/EP"]["n_genes"],
        "n_genes_pir": stats_out["PIR"]["n_genes"],
        "n_genes_ot": stats_out["OT"]["n_genes"],
        "n_genes_vl": stats_out["VL"]["n_genes"],
        "modules": stats_out,
    })


if __name__ == "__main__":
    main()
