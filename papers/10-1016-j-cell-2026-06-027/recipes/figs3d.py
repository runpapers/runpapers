#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""
Reproduce Supplemental Figure S3D of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

Plots all registered anterior Sample 2 cell positions in Allen CCFv3 coordinates
colored by de novo low-resolution Leiden cluster membership, overlaid with crisp
black Allen CCFv3 anatomical region boundaries (AP = 166, all leaf subregions).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _s3_ccf_allen_ish import (
    ANTERIOR_AP_25,
    cluster_anterior_de_novo_leiden,
    draw_ccf_contours,
    get_io_dirs,
    load_anterior_sample_cells_raw,
    load_structure_graph,
    read_nrrd_uint32,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()

    cells = load_anterior_sample_cells_raw(data_dir / "cellxgene_WT_labels.h5ad", sample_id="2")
    cl = cluster_anterior_de_novo_leiden(cells["X_raw"], cells["genes"], resolution=0.25, seed=seed)
    mem = cl["membership"]

    annot_vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, sorted_ids = load_structure_graph(data_dir / "structure_graph_1.json")
    sl_full = annot_vol[ANTERIOR_AP_25]

    # Validate fraction of cells landing inside non-zero CCFv3 AP=166 tissue
    cz_vx = cells["ccf_z"] / 25.0
    cy_vx = cells["ccf_y"] / 25.0
    iz = np.clip(np.floor(cz_vx).astype(int), 0, sl_full.shape[1] - 1)
    iy = np.clip(np.floor(cy_vx).astype(int), 0, sl_full.shape[0] - 1)
    in_tissue = sl_full[iy, iz] > 0
    frac_in_tissue = float(in_tissue.mean())

    # Assign colors matching Figure S3A/S3D: green=CTX, orange=STR, blue=fiber, plus muted/distinct others
    other_palette = ["#d62728", "#8c564b", "#7f7f7f", "#e377c2", "#bcbd22", "#17becf", "#9467bd"]
    color_map: dict[int, str] = {
        cl["ctx_cluster"]: "#2ca02c",
        cl["str_cluster"]: "#f58220",
        cl["fiber_cluster"]: "#1f77b4",
    }
    oi = 0
    for cid in range(cl["n_clusters"]):
        if cid not in color_map:
            color_map[cid] = other_palette[oi % len(other_palette)]
            oi += 1

    # Shuffle draw order so overlapping cell classes do not create z-order artifacts
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(mem))
    cell_colors = np.array([color_map[int(c)] for c in mem])

    fig, ax = plt.subplots(figsize=(3.6, 6.2), facecolor="white")
    ax.set_facecolor("white")
    ax.scatter(
        cz_vx[order],
        cy_vx[order],
        c=cell_colors[order],
        s=1.8,
        linewidths=0,
        alpha=0.98,
        rasterized=True,
        zorder=2,
    )

    # Overlay crisp black Allen CCFv3 all-leaf region borders (matches cortical layers & subregions)
    draw_ccf_contours(ax, sl_full, color="#111111", lw=0.6, smooth_sigma=0.55, ml_min=228, zorder=10)

    ys_t, xs_t = np.where(sl_full[:, 228:] > 0)
    x0 = 228 + int(xs_t.min()) - 4
    x1 = 228 + int(xs_t.max()) + 10
    y0 = int(ys_t.min()) - 10
    y1 = int(ys_t.max()) + 10
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(out_dir / "figs3d.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Region count summary
    n_leaf_regs = int(len(np.unique(sl_full[:, 224:])) - (1 if 0 in sl_full[:, 224:] else 0))
    pd.DataFrame({
        "cell_index": np.arange(len(mem)),
        "leiden_cluster": mem,
        "ccf_z_um": cells["ccf_z"],
        "ccf_y_um": cells["ccf_y"],
        "in_ccf_ap166_tissue": in_tissue,
    }).head(500).to_csv(out_dir / "figs3d_sample_cells.csv", index=False)

    write_metrics(
        out_dir,
        {
            "sample": "2",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "n_cells_plotted": int(len(mem)),
            "n_leiden_clusters": int(cl["n_clusters"]),
            "n_ccf_leaf_regions_ap166": n_leaf_regs,
            "frac_cells_in_ccf_ap166_tissue": round(frac_in_tissue, 4),
        },
    )


if __name__ == "__main__":
    main()
