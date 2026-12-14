#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pyarrow>=15.0",
#   "scipy>=1.12",
# ]
# ///
"""
Reproduce Supplemental Figure S3C of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

Fits a smooth 2D thin-plate-spline inverse warp mapping microscope coordinates of
anterior Sample 2 back to Allen CCFv3 (AP = 166) on the deposited registered cells,
warps the Allen Reference Atlas Nissl image (ara_nissl_25.nrrd) into microscope space,
and renders the two-color composite overlay (green = polyT total-barcode-density proxy,
magenta = warped Nissl; overlap = white).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _s3_ccf_allen_ish import (
    ANTERIOR_AP_25,
    BG_DARK,
    fit_and_warp_nissl_to_microscope,
    get_io_dirs,
    load_anterior_sample_cells_raw,
    read_nrrd_float32,
    render_polyt_proxy_microscope,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()

    cells = load_anterior_sample_cells_raw(data_dir / "cellxgene_WT_labels.h5ad", sample_id="2")
    polyt_raw, bounds = render_polyt_proxy_microscope(
        data_dir / "raw_barcodes_ccf_WT_samples.parquet", sample_id=2, bin_um=25.0, pad_um=200.0
    )
    nissl_vol = read_nrrd_float32(data_dir / "ara_nissl_25.nrrd")
    nissl_sl = nissl_vol[ANTERIOR_AP_25]

    warped_nissl, heldout_rmse_um = fit_and_warp_nissl_to_microscope(
        cells["global_x"],
        cells["global_y"],
        cells["ccf_z"],
        cells["ccf_y"],
        nissl_sl,
        polyt_raw,
        bounds,
        seed=seed,
    )

    # Normalize both channels for green (polyT) + magenta (warped Nissl) additive overlay
    polyt_sqrt = np.sqrt(np.maximum(polyt_raw, 0.0))
    p_pos = polyt_sqrt[polyt_sqrt > 0]
    p_hi = float(np.percentile(p_pos, 98.5)) if len(p_pos) else 1.0
    g_ch = np.clip(polyt_sqrt / max(p_hi, 1e-9), 0.0, 1.0)

    n_pos = warped_nissl[warped_nissl > 0]
    n_hi = float(np.percentile(n_pos, 97.5)) if len(n_pos) else 1.0
    m_ch = np.clip(warped_nissl / max(n_hi, 1e-9), 0.0, 1.0)

    # Quantitative alignment across union support
    sup = (polyt_raw > 0) | (warped_nissl > 0)
    pix_r = float(np.corrcoef(g_ch[sup], m_ch[sup])[0, 1])
    tissue_iou = float(((polyt_raw > 0) & (warped_nissl > 0)).sum() / max(int(sup.sum()), 1))

    bg = np.array([25 / 255.0, 18 / 255.0, 11 / 255.0], dtype=np.float32)
    rgb = np.zeros(polyt_raw.shape + (3,), dtype=np.float32)
    rgb[..., 0] = np.clip(bg[0] + m_ch * (1.0 - bg[0]), 0.0, 1.0)
    rgb[..., 1] = np.clip(bg[1] + g_ch * (1.0 - bg[1]), 0.0, 1.0)
    rgb[..., 2] = np.clip(bg[2] + m_ch * (1.0 - bg[2]), 0.0, 1.0)

    fig, ax = plt.subplots(figsize=(4.4, 5.8), facecolor="white")
    ax.set_facecolor(BG_DARK)
    ax.imshow(rgb, interpolation="bilinear")
    ax.text(0.95, 0.96, "polyT", color="#22ee22", fontsize=12.5, ha="right", va="top",
            transform=ax.transAxes)
    ax.text(0.95, 0.91, "nissl", color="#ee33ee", fontsize=12.5, ha="right", va="top",
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(out_dir / "figs3c.png", dpi=300, facecolor="white")
    plt.close(fig)

    pd.DataFrame([
        {
            "sample": "2",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "heldout_warp_rmse_um": round(heldout_rmse_um, 4),
            "pixel_pearson_r_polyt_vs_warped_nissl": round(pix_r, 4),
            "tissue_support_iou": round(tissue_iou, 4),
        }
    ]).to_csv(out_dir / "figs3c_warp_summary.csv", index=False)

    write_metrics(
        out_dir,
        {
            "sample": "2",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "n_cells_warp": int(len(cells["global_x"])),
            "n_barcodes_polyt_proxy": int(bounds["n_barcodes"]),
            "heldout_warp_rmse_um": round(heldout_rmse_um, 4),
            "pixel_pearson_r_polyt_vs_warped_nissl": round(pix_r, 4),
            "tissue_support_iou": round(tissue_iou, 4),
            "polyt_proxy_note": "Raw poly-T fluorescence mosaic is not deposited; green channel renders total decoded RNA barcode density at 25 um in microscope space.",
        },
    )


if __name__ == "__main__":
    main()
