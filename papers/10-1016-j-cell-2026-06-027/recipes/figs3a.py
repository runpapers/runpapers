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
Reproduce Supplemental Figure S3A of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

Performs de novo low-resolution Leiden clustering (~8-10 clusters per STAR Methods p. e6)
strictly on raw single-cell RT&T-AMP-MERFISH counts of anterior coronal Sample 2
(cellxgene_WT_labels.h5ad), selects the three unsupervised clusters matching isocortex
(CTX, green), striatum (STR, orange), and fiber tracts (fiber, blue) by canonical
marker genes, and pairs them with the corresponding Allen CCFv3 annotation regions
(annotation_25.nrrd, AP = 166).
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
    BG_DARK,
    build_s3_ccf_masks,
    cluster_anterior_de_novo_leiden,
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

    annot_vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, sorted_ids = load_structure_graph(data_dir / "structure_graph_1.json")
    masks = build_s3_ccf_masks(annot_vol, nodes, ap_idx=ANTERIOR_AP_25, ml_min=228)

    mem = cl["membership"]
    m_ctx = mem == cl["ctx_cluster"]
    m_str = mem == cl["str_cluster"]
    m_fib = mem == cl["fiber_cluster"]

    # Validate unsupervised cluster purity against CCF anatomical annotations
    true_ccf = sorted_ids[cells["annot"]]
    ctx_ccf_set = {nid for nid, v in nodes.items() if "CTX" in v["path"]}
    str_ccf_set = {nid for nid, v in nodes.items() if ("STR" in v["path"] or "PALv" in v["path"])}
    fib_ccf_set = {nid for nid, v in nodes.items() if "fiber tracts" in v["path"]}

    ctx_ccf_purity = float(np.isin(true_ccf[m_ctx], list(ctx_ccf_set)).mean())
    str_ccf_purity = float(np.isin(true_ccf[m_str], list(str_ccf_set)).mean())
    # Oligodendrocytes also reside in deep cortex/striatum; check label purity via cell_label
    labs = cells["cell_label"]
    ctx_lab_purity = float(np.char.startswith(labs[m_ctx].astype(str), "Cortex").mean())
    str_lab_purity = float(np.char.startswith(labs[m_str].astype(str), "Striatum").mean())
    fib_lab_purity = float(np.isin(labs[m_fib], ["Oligodendrocytes", "NFOLs"]).mean())

    # Figure: 2 vertical panels (top: cells in microscope space, bottom: CCF annotation)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(3.2, 6.4), facecolor="white", gridspec_kw={"hspace": 0.06}
    )

    # Top panel: selected de novo clusters in microscope display coords (u=-global_y, v=global_x)
    ax_top.set_facecolor(BG_DARK)
    u = -cells["global_y"]
    v = cells["global_x"]
    # Plot fiber, striatum, cortex in clean order
    for m_sel, col in [(m_fib, "#2171b5"), (m_str, "#ef7c12"), (m_ctx, "#239623")]:
        ax_top.scatter(u[m_sel], v[m_sel], c=col, s=0.85, linewidths=0, rasterized=True)
    pad_u = 0.06 * (u.max() - u.min())
    pad_v = 0.06 * (v.max() - v.min())
    ax_top.set_xlim(u.min() - pad_u, u.max() + pad_u)
    ax_top.set_ylim(v.max() + pad_v, v.min() - pad_v)
    ax_top.set_aspect("equal")
    ax_top.text(0.95, 0.96, "cells", color="white", fontsize=11, ha="right", va="top",
                transform=ax_top.transAxes)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    for sp in ax_top.spines.values():
        sp.set_visible(False)

    # Bottom panel: Allen CCFv3 AP=166 annotation regions (CTX + medial septum/olfactory wall green, STR orange, fiber blue; ventricles dark)
    sl = masks["slice"]
    bg_rgb = np.array([25, 18, 11], dtype=np.uint8)
    annot_img = np.broadcast_to(bg_rgb, sl.shape + (3,)).copy()
    green_tissue = masks["tissue"] & (~masks["vs"]) & (~masks["str"]) & (~masks["fiber"])
    annot_img[green_tissue] = [35, 150, 35]
    annot_img[masks["str"]] = [239, 124, 18]
    annot_img[masks["fiber"]] = [33, 113, 181]

    # Crop right-hemisphere tissue and pad horizontally to match top panel aspect ratio
    ys, xs = np.where(masks["tissue"])
    y0, y1 = max(0, int(ys.min()) - 14), min(sl.shape[0], int(ys.max()) + 14)
    x0, x1 = max(0, int(xs.min()) - 8), min(sl.shape[1], int(xs.max()) + 16)
    crop = annot_img[y0:y1, x0:x1]
    target_ratio = (u.max() - u.min() + 2 * pad_u) / (v.max() - v.min() + 2 * pad_v)
    ch, cw = crop.shape[:2]
    want_w = max(cw, int(round(ch * target_ratio)))
    if want_w > cw:
        pad_l = (want_w - cw) // 2
        pad_r = want_w - cw - pad_l
        canvas = np.broadcast_to(bg_rgb, (ch, want_w, 3)).copy()
        canvas[:, pad_l : pad_l + cw] = crop
        crop = canvas
    ax_bot.set_facecolor(BG_DARK)
    ax_bot.imshow(crop, interpolation="nearest")
    ax_bot.text(0.95, 0.96, "annotation", color="white", fontsize=11, ha="right", va="top",
                transform=ax_bot.transAxes)
    ax_bot.set_xticks([])
    ax_bot.set_yticks([])
    for sp in ax_bot.spines.values():
        sp.set_visible(False)

    fig.subplots_adjust(left=0.04, right=0.96, top=0.98, bottom=0.02, hspace=0.06)
    fig.savefig(out_dir / "figs3a.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Save summary table
    rows = []
    for cid in range(cl["n_clusters"]):
        mc = mem == cid
        role = (
            "CTX" if cid == cl["ctx_cluster"]
            else "STR" if cid == cl["str_cluster"]
            else "fiber" if cid == cl["fiber_cluster"]
            else "other"
        )
        rows.append({
            "cluster_id": int(cid),
            "role": role,
            "n_cells": int(mc.sum()),
            "top_cell_label": str(pd.Series(labs[mc]).value_counts().index[0]),
        })
    pd.DataFrame(rows).to_csv(out_dir / "figs3a_clusters.csv", index=False)

    write_metrics(
        out_dir,
        {
            "sample": "2",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "n_cells_total": int(len(mem)),
            "n_leiden_clusters": int(cl["n_clusters"]),
            "leiden_resolution": 0.25,
            "n_ctx_cells": int(m_ctx.sum()),
            "n_str_cells": int(m_str.sum()),
            "n_fiber_cells": int(m_fib.sum()),
            "ctx_ccf_purity": round(ctx_ccf_purity, 4),
            "str_ccf_purity": round(str_ccf_purity, 4),
            "ctx_label_purity": round(ctx_lab_purity, 4),
            "str_label_purity": round(str_lab_purity, 4),
            "fiber_oligo_purity": round(fib_lab_purity, 4),
            "annot_ctx_voxels": int(masks["ctx"].sum()),
            "annot_str_voxels": int(masks["str"].sum()),
            "annot_fiber_voxels": int(masks["fiber"].sum()),
        },
    )


if __name__ == "__main__":
    main()
