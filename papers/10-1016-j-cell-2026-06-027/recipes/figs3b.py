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
#   "pyarrow>=15.0",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""
Reproduce Supplemental Figure S3B of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

Renders the 2x4 multichannel registration grid for anterior Sample 2:
  - Fixed (top row, microscope space): Channel 1 polyT proxy (total decoded raw RNA
    barcode density from raw_barcodes_ccf_WT_samples.parquet; raw poly-T fluorescence
    microscopy mosaic is not deposited) and Channels 2-4 Gaussian-smoothed 2D histograms
    of the de novo Leiden CTX, STR, and fiber-tract cell clusters.
  - Moving (bottom row, Allen CCFv3 AP = 166): Channel 1 Allen Reference Atlas Nissl
    (ara_nissl_25.nrrd) and Channels 2-4 Nissl masked by Allen CCFv3 CTX, STR, and
    fiber-tract anatomical annotations.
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
    rasterize_cells_microscope,
    read_nrrd_float32,
    read_nrrd_uint32,
    render_polyt_proxy_microscope,
    tint_channel_rgb,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()

    cells = load_anterior_sample_cells_raw(data_dir / "cellxgene_WT_labels.h5ad", sample_id="2")
    cl = cluster_anterior_de_novo_leiden(cells["X_raw"], cells["genes"], resolution=0.25, seed=seed)
    mem = cl["membership"]
    m_ctx = mem == cl["ctx_cluster"]
    m_str = mem == cl["str_cluster"]
    m_fib = mem == cl["fiber_cluster"]

    # Fixed channels in microscope display space (u=-global_y, v=global_x)
    polyt_raw, bounds = render_polyt_proxy_microscope(
        data_dir / "raw_barcodes_ccf_WT_samples.parquet", sample_id=2, bin_um=25.0, pad_um=200.0
    )
    polyt_disp = np.sqrt(np.maximum(polyt_raw, 0.0))
    fixed_ctx = rasterize_cells_microscope(cells["global_x"][m_ctx], cells["global_y"][m_ctx], bounds, smooth_sigma=1.4)
    fixed_str = rasterize_cells_microscope(cells["global_x"][m_str], cells["global_y"][m_str], bounds, smooth_sigma=1.4)
    fixed_fib = rasterize_cells_microscope(cells["global_x"][m_fib], cells["global_y"][m_fib], bounds, smooth_sigma=1.4)

    # Moving channels from Allen CCFv3 AP = 166 right hemisphere
    annot_vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nissl_vol = read_nrrd_float32(data_dir / "ara_nissl_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    masks = build_s3_ccf_masks(annot_vol, nodes, ap_idx=ANTERIOR_AP_25, ml_min=228)

    nissl_rh = np.maximum(nissl_vol[ANTERIOR_AP_25, :, 228:].astype(np.float64), 0.0)
    ys, xs = np.where(masks["tissue"])
    y0, y1 = max(0, int(ys.min()) - 14), min(nissl_rh.shape[0], int(ys.max()) + 14)
    x0, x1 = max(0, int(xs.min()) - 10), min(nissl_rh.shape[1], int(xs.max()) + 20)

    def pad_to_fixed_aspect(arr2d: np.ndarray) -> np.ndarray:
        fh, fw = polyt_raw.shape
        ch, cw = arr2d.shape
        want_w = max(cw, int(round(ch * (fw / fh))))
        if want_w <= cw:
            return arr2d
        pad_l = (want_w - cw) // 2
        out = np.zeros((ch, want_w), dtype=arr2d.dtype)
        out[:, pad_l : pad_l + cw] = arr2d
        return out

    mov_nissl = pad_to_fixed_aspect(nissl_rh[y0:y1, x0:x1])
    mov_ctx = pad_to_fixed_aspect((nissl_rh * masks["ctx"])[y0:y1, x0:x1])
    mov_str = pad_to_fixed_aspect((nissl_rh * masks["str"])[y0:y1, x0:x1])
    mov_fib = pad_to_fixed_aspect((nissl_rh * masks["fiber"])[y0:y1, x0:x1])

    # Color specifications matching printed S3B
    c_gray = (0.95, 0.95, 0.95)
    c_green = (38 / 255.0, 175 / 255.0, 38 / 255.0)
    c_orange = (245 / 255.0, 132 / 255.0, 22 / 255.0)
    c_blue = (42 / 255.0, 130 / 255.0, 210 / 255.0)

    panels_fixed = [
        ("polyT", tint_channel_rgb(polyt_disp, c_gray, p_hi=98.5)),
        ("cells CTX", tint_channel_rgb(fixed_ctx, c_green, p_hi=99.0)),
        ("cells STR", tint_channel_rgb(fixed_str, c_orange, p_hi=99.0)),
        ("cells fiber", tint_channel_rgb(fixed_fib, c_blue, p_hi=99.0)),
    ]
    panels_moving = [
        ("nissl", tint_channel_rgb(mov_nissl, c_gray, p_hi=99.2)),
        ("annot CTX", tint_channel_rgb(mov_ctx, c_green, p_hi=99.0)),
        ("annot STR", tint_channel_rgb(mov_str, c_orange, p_hi=99.0)),
        ("annot fiber", tint_channel_rgb(mov_fib, c_blue, p_hi=99.0)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.8), facecolor="white")
    fig.suptitle("Channel", fontsize=14, y=0.985)

    for col_idx in range(4):
        ax_f = axes[0, col_idx]
        lbl_f, img_f = panels_fixed[col_idx]
        ax_f.set_facecolor(BG_DARK)
        ax_f.imshow(img_f, interpolation="bilinear")
        ax_f.set_title(str(col_idx + 1), fontsize=13, pad=4)
        ax_f.text(0.95, 0.96, lbl_f, color="white", fontsize=10.5, ha="right", va="top",
                  transform=ax_f.transAxes)
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_visible(False)

        ax_m = axes[1, col_idx]
        lbl_m, img_m = panels_moving[col_idx]
        ax_m.set_facecolor(BG_DARK)
        ax_m.imshow(img_m, interpolation="bilinear")
        ax_m.text(0.95, 0.96, lbl_m, color="white", fontsize=10.5, ha="right", va="top",
                  transform=ax_m.transAxes)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(False)

    axes[0, 0].set_ylabel("Fixed", fontsize=13, labelpad=6)
    axes[1, 0].set_ylabel("Moving", fontsize=13, labelpad=6)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.02, wspace=0.04, hspace=0.05)
    fig.savefig(out_dir / "figs3b.png", dpi=300, facecolor="white")
    plt.close(fig)

    chan_rows = [
        {"channel": 1, "fixed_name": "polyT_barcode_density_proxy", "moving_name": "ara_nissl_AP166",
         "fixed_nonzero_px": int((polyt_raw > 0).sum()), "moving_nonzero_px": int((mov_nissl > 0).sum())},
        {"channel": 2, "fixed_name": "cells_CTX", "moving_name": "annot_CTX",
         "fixed_nonzero_px": int((fixed_ctx > 0.05).sum()), "moving_nonzero_px": int((mov_ctx > 0).sum())},
        {"channel": 3, "fixed_name": "cells_STR", "moving_name": "annot_STR",
         "fixed_nonzero_px": int((fixed_str > 0.05).sum()), "moving_nonzero_px": int((mov_str > 0).sum())},
        {"channel": 4, "fixed_name": "cells_fiber", "moving_name": "annot_fiber",
         "fixed_nonzero_px": int((fixed_fib > 0.05).sum()), "moving_nonzero_px": int((mov_fib > 0).sum())},
    ]
    pd.DataFrame(chan_rows).to_csv(out_dir / "figs3b_channels.csv", index=False)

    write_metrics(
        out_dir,
        {
            "sample": "2",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "n_channels": 4,
            "n_barcodes_polyt_proxy": int(bounds["n_barcodes"]),
            "fixed_grid_shape": [int(bounds["h"]), int(bounds["w"])],
            "moving_grid_shape": [int(mov_nissl.shape[0]), int(mov_nissl.shape[1])],
            "n_ctx_cells": int(m_ctx.sum()),
            "n_str_cells": int(m_str.sum()),
            "n_fiber_cells": int(m_fib.sum()),
            "nissl_nonzero_voxels": int((mov_nissl > 0).sum()),
            "polyt_proxy_note": "Raw poly-T fluorescence mosaic is not deposited; Channel 1 Fixed renders total decoded RNA barcode density at 25 um in microscope space.",
        },
    )


if __name__ == "__main__":
    main()
