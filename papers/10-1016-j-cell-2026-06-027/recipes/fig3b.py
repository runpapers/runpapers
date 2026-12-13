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
Figure 3B: Four coarse-resolution anterior Hotspot spatial gene modules
(Striatum = A-I, Cortex = A-II, Fiber tract = A-V, Ventricles = A-VI)
on an anterior coronal mouse brain section with black Allen CCFv3 outlines.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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

COARSE_SPECS = [
    ("A-I",  "Striatum",    LinearSegmentedColormap.from_list("c_str", ["#f7fbff", "#6baed6", "#1b6ca8"])),
    ("A-II", "Cortex",      LinearSegmentedColormap.from_list("c_ctx", ["#fffaf3", "#fdae6b", "#e66101"])),
    ("A-V",  "Fiber\ntract", LinearSegmentedColormap.from_list("c_ft",  ["#fcfbfd", "#9e9ac8", "#6a3d9a"])),
    ("A-VI", "Ventricles",  LinearSegmentedColormap.from_list("c_vl",  ["#fffaf8", "#d9b3a8", "#6d291d"])),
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
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR"})
    ccf_mask = (reg166[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 224)

    fig, axes = plt.subplots(1, 4, figsize=(10.0, 4.75), dpi=300, facecolor="white")
    stats_out = {}

    for ax, (cm, label, cmap) in zip(axes, COARSE_SPECS):
        glist = [g for g in ant[ant["coarse"] == cm]["gene"] if g in g2i]
        gidx = [g2i[g] for g in glist]
        score = compute_hotspot_module_score(X1, gidx, btot1, sp1, k=36)
        grid, mask, extent = rasterize_25um_grid(sp1, score, smooth_sigma=1.2)
        eff_mask = mask & ccf_mask
        grid_clipped = np.where(eff_mask, grid, np.nan)
        vals = grid[eff_mask]
        vmin = float(np.percentile(vals, 15))
        vmax = float(np.percentile(vals, 99.0))

        ax.set_facecolor("white")
        ax.imshow(grid_clipped, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper", interpolation="nearest", zorder=2)
        draw_ccf_contours(ax, reg166, color="#1a1a1a", lw=0.72, smooth_sigma=0.75, ml_min=224, zorder=8)
        ax.set_xlim(222, 404)
        ax.set_ylim(304, 24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(label, fontsize=13.0, fontweight="medium", y=-0.18, color="#111111")
        stats_out[cm] = {
            "label": label.replace("\n", " "),
            "n_genes": len(gidx),
            "score_p99": round(vmax, 4),
            "score_max": round(float(np.nanmax(vals)), 4),
        }

    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.18, wspace=0.06)

    # Draw Figure 3A-to-3B top module brackets connecting each coarse module's exact span
    # along the Figure 3A horizontal bar down to the 4 anterior coronal brain maps
    fine_order_3a = (
        [f"A-I-{i}" for i in range(1, 12)]
        + ["A-IV-1", "A-IV-2"]
        + [f"A-II-{i}" for i in range(1, 5)]
        + [f"A-III-{i}" for i in range(1, 9)]
        + [f"A-IV-{i}" for i in range(3, 17)]
        + ["A-U-1"]
        + [f"A-V-{i}" for i in range(1, 4)]
        + ["A-VI-1", "A-VI-2"]
        + ["A-U-2", "A-U-3"]
        + [f"A-VII-{i}" for i in range(1, 5)]
    )
    ant_ok = ant[ant["module"].isin(fine_order_3a) & ant["gene"].isin(g2i)]
    mod_counts = ant_ok["module"].value_counts().to_dict()
    total_3a = float(sum(mod_counts.get(m, 0) for m in fine_order_3a))
    # Compute exact fractional [x0, x1] intervals along the 3A bar for each coarse module
    coarse_spans: dict[str, tuple[float, float]] = {}
    cum = 0.0
    for m in fine_order_3a:
        w = mod_counts.get(m, 0) / max(total_3a, 1.0)
        cm = "-".join(m.split("-")[:2])
        if cm not in coarse_spans:
            coarse_spans[cm] = (cum, cum + w)
        else:
            coarse_spans[cm] = (coarse_spans[cm][0], cum + w)
        cum += w

    ax_top = fig.add_axes([0.02, 0.845, 0.96, 0.135])
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylim(0.0, 1.0)
    ax_top.axis("off")

    # Map each subplot's horizontal center into ax_top [0, 1] coordinates
    for ax_sub, (cm, _, _) in zip(axes, COARSE_SPECS):
        bb = ax_sub.get_position()
        x_dst = ((0.5 * (bb.x0 + bb.x1)) - 0.02) / 0.96
        s0, s1 = coarse_spans[cm]
        # Inset slightly inside edges so adjacent brackets never collide
        x0 = s0 + 0.004
        x1 = s1 - 0.004
        xm = 0.5 * (x0 + x1)
        # Bracket U-bar at top
        ax_top.plot([x0, x0, x1, x1], [0.92, 0.68, 0.68, 0.92], color="#111111", lw=1.7, solid_capstyle="butt")
        # Stepped/angled connector from bracket midpoint down to panel top center
        ax_top.plot([xm, xm, x_dst, x_dst], [0.68, 0.44, 0.24, 0.02], color="#111111", lw=1.7, solid_capstyle="butt")

    fig.savefig(out_dir / "fig3b.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "ccf_ap_index": ANTERIOR_AP,
        "n_genes_a_i": stats_out["A-I"]["n_genes"],
        "n_genes_a_ii": stats_out["A-II"]["n_genes"],
        "n_genes_a_v": stats_out["A-V"]["n_genes"],
        "n_genes_a_vi": stats_out["A-VI"]["n_genes"],
        "modules": stats_out,
    })


if __name__ == "__main__":
    main()
