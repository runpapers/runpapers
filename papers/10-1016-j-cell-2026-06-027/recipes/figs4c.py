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
Figure S4C: Hierarchical spatial map overview of anterior Hotspot gene modules
computed directly from raw counts in binned_WT_ccf.h5ad (Replicate 1):
  - Top bar: coarse (>=300 genes) and fine (>=30 genes) color legend (I..VII)
  - Middle box: all 7 low-resolution modules (A-I..A-VII) + unassigned (A-U)
  - Bottom box: all 51 high-resolution modules arranged hierarchically beneath
    their parent coarse modules.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_hotspot_denovo import (
    COARSE_COLORS,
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

COARSE_LIST = ["A-I", "A-II", "A-III", "A-IV", "A-V", "A-VI", "A-VII", "A-U"]

COARSE_CMAPS = {
    "A-I":   LinearSegmentedColormap.from_list("c1", ["#f7fbff", "#6baed6", "#1f77b4"]),
    "A-II":  LinearSegmentedColormap.from_list("c2", ["#fffaf3", "#fdae6b", "#e66101"]),
    "A-III": LinearSegmentedColormap.from_list("c3", ["#f7fcf5", "#74c476", "#238b45"]),
    "A-IV":  LinearSegmentedColormap.from_list("c4", ["#fff5f0", "#fb6a4a", "#cb181d"]),
    "A-V":   LinearSegmentedColormap.from_list("c5", ["#fcfbfd", "#9e9ac8", "#6a3d9a"]),
    "A-VI":  LinearSegmentedColormap.from_list("c6", ["#fffaf8", "#c49c94", "#6d291d"]),
    "A-VII": LinearSegmentedColormap.from_list("c7", ["#fff7fb", "#f768a1", "#c51b8a"]),
    "A-U":   LinearSegmentedColormap.from_list("cu", ["#ffffff", "#f0f0f0", "#bdbdbd"]),
}

# Exact 10-column hierarchical column layout matching published Figure S4C:
# A-I (2 cols: 1-8, 9-11), A-II (1-4), A-III (1-8), A-IV (2 cols: 1-8, 9-16),
# A-V (1-3), A-VI (1-2), A-VII (1-4), A-U (1-3)
S4C_FINE_COLS: list[list[str]] = [
    [f"A-I-{i}" for i in range(1, 9)],
    [f"A-I-{i}" for i in range(9, 12)],
    [f"A-II-{i}" for i in range(1, 5)],
    [f"A-III-{i}" for i in range(1, 9)],
    [f"A-IV-{i}" for i in range(1, 9)],
    [f"A-IV-{i}" for i in range(9, 17)],
    [f"A-V-{i}" for i in range(1, 4)],
    [f"A-VI-{i}" for i in range(1, 3)],
    [f"A-VII-{i}" for i in range(1, 5)],
    [f"A-U-{i}" for i in range(1, 4)],
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    X, genes, sample, spatial = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    ant = load_table_s3_anterior(data_dir / "1-s2.0-S0092867426007476-mmc4.xlsx")
    g2i = {g: i for i, g in enumerate(genes)}

    m1 = sample == "1"
    X1_csc = X[m1].tocsc()
    sp1 = spatial[m1]
    bt1 = np.asarray(X[m1].sum(axis=1)).ravel().astype(np.float64)
    S1 = build_knn_smoother(sp1, k=36)

    # Batch-compute scores for all 8 coarse + 51 fine modules
    all_mod_idx: dict[str, list[int]] = {}
    for cm in COARSE_LIST:
        all_mod_idx[cm] = [g2i[g] for g in ant[ant["coarse"] == cm]["gene"] if g in g2i]
    for fm in FINE_MODULE_ORDER:
        all_mod_idx[fm] = [g2i[g] for g in ant[ant["module"] == fm]["gene"] if g in g2i]
    scores = compute_module_scores_batch(X1_csc, bt1, S1, all_mod_idx)

    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP, keep_extra={"CLA", "EP", "OT", "PIR"})
    ccf_mask = (reg166[24:306, 218:405] > 0) & (np.arange(218, 405)[None, :] >= 224)

    # --- Render hierarchical Figure S4C ---
    fig = plt.figure(figsize=(10.2, 13.8), dpi=300, facecolor="white")

    # 1. Top color-bar legend (300 coarse strip + 30 fine strip with Roman numerals)
    ant_ok = ant[ant["module"].isin(FINE_MODULE_ORDER) & ant["gene"].isin(g2i)]
    mod_counts = ant_ok["module"].value_counts().to_dict()
    fine_pal = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    fine_cmap = {m: fine_pal[i % len(fine_pal)] for i, m in enumerate(FINE_MODULE_ORDER)}
    # Order bar left-to-right by coarse I..VII to match S4C header
    bar_order = (
        [f"A-I-{i}" for i in range(1, 12)]
        + [f"A-II-{i}" for i in range(1, 5)]
        + [f"A-III-{i}" for i in range(1, 9)]
        + [f"A-IV-{i}" for i in range(1, 17)]
        + ["A-U-1"]
        + [f"A-V-{i}" for i in range(1, 4)]
        + ["A-VI-1", "A-VI-2"]
        + ["A-U-2", "A-U-3"]
        + [f"A-VII-{i}" for i in range(1, 5)]
    )
    bar_c, bar_f = [], []
    spans_c: dict[str, list[int]] = {}
    cur = 0
    for m in bar_order:
        cnt = int(mod_counts.get(m, 0))
        cm = "-".join(m.split("-")[:2])
        if cm != "A-U":
            spans_c.setdefault(cm, [cur, cur])[1] = cur + cnt
        bar_c.extend([to_rgb(COARSE_COLORS[cm])] * cnt)
        bar_f.extend([fine_cmap[m]] * cnt)
        cur += cnt
    bar_c_arr = np.array(bar_c, dtype=np.float32)[None, :, :]
    bar_f_arr = np.array(bar_f, dtype=np.float32)[None, :, :]

    ax_cstrip = fig.add_axes([0.07, 0.945, 0.89, 0.014])
    ax_cstrip.imshow(bar_c_arr, aspect="auto", interpolation="nearest")
    ax_cstrip.set_xticks([]); ax_cstrip.set_yticks([])
    ax_cstrip.set_ylabel("300", rotation=0, fontsize=8.5, labelpad=14, va="center")
    for roman, cm in [("I", "A-I"), ("II", "A-II"), ("III", "A-III"), ("IV", "A-IV"), ("V", "A-V"), ("VI", "A-VI"), ("VII", "A-VII")]:
        x0, x1 = spans_c[cm]
        ax_cstrip.text(0.5 * (x0 + x1), -0.9, roman, ha="center", va="bottom", fontsize=8.5, color="#111111")

    ax_fstrip = fig.add_axes([0.07, 0.928, 0.89, 0.014])
    ax_fstrip.imshow(bar_f_arr, aspect="auto", interpolation="nearest")
    ax_fstrip.set_xticks([]); ax_fstrip.set_yticks([])
    ax_fstrip.set_ylabel("30", rotation=0, fontsize=8.5, labelpad=14, va="center")

    # 2. Middle box: Resolution >= 300 genes per module (8 coarse maps A-I..A-VII + A-U)
    fig.add_artist(Rectangle((0.035, 0.785), 0.93, 0.130, fill=False, edgecolor="#333333", lw=1.0, transform=fig.transFigure))
    fig.text(0.50, 0.903, "Resolution: >= 300 genes per module", ha="center", va="top", fontsize=11.0, fontweight="medium", color="#111111")

    gs_coarse = fig.add_gridspec(1, 8, left=0.05, right=0.95, top=0.875, bottom=0.793, wspace=0.08)
    coarse_counts = {}
    for ci, cm in enumerate(COARSE_LIST):
        ax = fig.add_subplot(gs_coarse[0, ci])
        ax.set_facecolor("white")
        if cm != "A-U":
            grid, mk, ext = rasterize_25um_grid(sp1, scores[cm], smooth_sigma=1.2)
            eff = mk & ccf_mask
            gc = np.where(eff, grid, np.nan)
            vals = grid[eff]
            ax.imshow(gc, cmap=COARSE_CMAPS[cm], vmin=float(np.percentile(vals, 15)), vmax=float(np.percentile(vals, 99.0)),
                      extent=ext, origin="upper", interpolation="nearest", zorder=2)
        draw_ccf_contours(ax, reg166, color="#1a1a1a", lw=0.45, smooth_sigma=0.75, ml_min=224, zorder=8)
        ax.set_xlim(222, 404)
        ax.set_ylim(304, 24)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(cm, fontsize=8.5, pad=3, color="#111111")
        coarse_counts[cm] = len(all_mod_idx[cm])

    # 3. Bottom box: Resolution >= 30 genes per module (10 columns x up to 8 rows = 51 modules)
    fig.add_artist(Rectangle((0.035, 0.015), 0.93, 0.760, fill=False, edgecolor="#333333", lw=1.0, transform=fig.transFigure))
    fig.text(0.50, 0.766, "Resolution: >= 30 genes per module", ha="center", va="top", fontsize=11.0, fontweight="medium", color="#111111")

    # 10 columns x 8 rows with generous visual gap between coarse groups
    col_x_centers = [0.085, 0.165, 0.265, 0.365, 0.465, 0.545, 0.655, 0.745, 0.835, 0.915]
    col_w = 0.074
    row_h = 0.080
    top_y = 0.732
    y_step = 0.089

    for col_i, mod_col in enumerate(S4C_FINE_COLS):
        xc = col_x_centers[col_i]
        for row_i, fm in enumerate(mod_col):
            yb = top_y - (row_i + 1) * y_step + 0.008
            ax = fig.add_axes([xc - col_w / 2, yb, col_w, row_h])
            grid, mk, ext = rasterize_25um_grid(sp1, scores[fm], smooth_sigma=1.1)
            eff = mk & ccf_mask
            gc = np.where(eff, grid, np.nan)
            vals = grid[eff]
            ax.set_facecolor("white")
            ax.imshow(gc, cmap="plasma", vmin=float(np.percentile(vals, 10)), vmax=float(np.percentile(vals, 99.0)),
                      extent=ext, origin="upper", interpolation="nearest", zorder=2)
            draw_ccf_contours(ax, reg166, color="#29b6f6", lw=0.36, smooth_sigma=0.75, ml_min=224, zorder=8)
            ax.set_xlim(222, 404)
            ax.set_ylim(304, 24)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(fm, fontsize=7.5, pad=2.0, color="#111111")

    fig.savefig(out_dir / "figs4c.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "n_coarse_modules": 7,
        "n_unassigned_fine_modules_a_u": 3,
        "n_fine_modules": len(FINE_MODULE_ORDER),
        "coarse_gene_counts": coarse_counts,
        "total_assigned_genes": int(sum(len(all_mod_idx[m]) for m in FINE_MODULE_ORDER)),
    })


if __name__ == "__main__":
    main()
