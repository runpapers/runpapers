#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pillow>=10.0",
#   "pyarrow>=15.0",
#   "scipy>=1.12",
# ]
# ///
"""
Reproduce Supplemental Figure S3E of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

2x2 comparison of RT&T-AMP-MERFISH and Allen Brain Atlas ISH for Mef2c on the anterior
coronal hemisphere (CCFv3 AP = 166 at 25 um / AP = 21 at 200 um):
  - Top-left: CCF-registered high-resolution RT&T-AMP-MERFISH Mef2c molecules.
  - Top-right: 200-um-binned RT&T-AMP-MERFISH count image matched to Allen Grid Energy.
  - Bottom-left: Matching anterior Allen Brain Atlas Mef2c coronal ISH SectionImage.
  - Bottom-right: Matching anterior slice of Allen ISH Mef2c 200-um Grid Energy volume.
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
    ANTERIOR_AP_200,
    BG_DARK,
    S3E_MEF2C_ENERGY_ZIP,
    S3E_MEF2C_IMAGE,
    compute_spatial_corr_200um,
    get_io_dirs,
    load_allen_ish_rh_cropped,
    load_binned_wt_200um_rh,
    read_allen_grid_energy_zip,
    stream_sample_molecules_ccf,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    # 1. High-resolution RT&T-AMP-MERFISH Mef2c molecules (Sample 1, anterior CCFv3)
    mol_gene, mol_z, mol_y = stream_sample_molecules_ccf(
        data_dir / "raw_barcodes_ccf_WT_samples.parquet", ["Mef2c"], sample_id=1
    )
    n_mol = int(len(mol_gene))

    # 2. 200-um-binned MERFISH counts for Mef2c (Sample 1, exact +100 um centering)
    G_merf, sup_rh, _ = load_binned_wt_200um_rh(
        data_dir / "binned_WT_ccf.h5ad", target_genes=["Mef2c"], sample_id="1"
    )
    merf_200 = G_merf[0]

    # 3. Allen ISH Grid Energy 200-um volume (dataset 79567505, AP=21 right hemisphere)
    mef2c_zip = data_dir / S3E_MEF2C_ENERGY_ZIP
    if not mef2c_zip.exists():
        mef2c_zip = data_dir / "Mef2c_ds79567505_energy.zip"
    vol_energy = read_allen_grid_energy_zip(mef2c_zip)
    allen_200 = vol_energy[ANTERIOR_AP_200, :, 29:]

    r_sm1, merf_sm, allen_sm = compute_spatial_corr_200um(merf_200, allen_200, sup_rh, sigma=1.0)
    r_raw, _, _ = compute_spatial_corr_200um(merf_200, allen_200, sup_rh, sigma=0.0)

    # 4. High-res Allen ISH Mef2c SectionImage (79584897, anterior AP=166)
    ish_rgb = load_allen_ish_rh_cropped(data_dir / S3E_MEF2C_IMAGE[3])

    # Crop 200-um grid tightly to right hemisphere box matching printed S3E aspect
    dv0, dv1 = 2, 39
    ml0, ml1 = 0, 23
    m_disp = np.maximum(merf_sm[dv0:dv1, ml0:ml1], 0.0)
    a_disp = np.maximum(allen_sm[dv0:dv1, ml0:ml1], 0.0)
    m_hi = float(np.percentile(m_disp[m_disp > 0], 99.0)) if np.any(m_disp > 0) else 1.0
    a_hi = float(np.percentile(a_disp[a_disp > 0], 99.0)) if np.any(a_disp > 0) else 1.0

    # Render 2x2 layout matching figs3e-published.png
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 8.2), facecolor="white")

    # Top-left: RT&T-AMP high-res molecules
    ax = axes[0, 0]
    ax.set_facecolor("white")
    ax.scatter(mol_z, mol_y, c="#2b7bba", s=0.45, alpha=0.45, linewidths=0, rasterized=True)
    ax.set_xlim(224, 404)
    ax.set_ylim(304, 24)
    ax.set_aspect("equal")
    ax.text(0.96, 0.99, "RT&T-AMP", color="#111111", fontsize=13.5, fontweight="bold",
            ha="right", va="top", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Top-right: 200-um MERFISH Counts
    ax = axes[0, 1]
    ax.set_facecolor(BG_DARK)
    ax.imshow(m_disp, cmap="gray", vmin=0.0, vmax=m_hi, interpolation="nearest", aspect="equal")
    ax.text(0.95, 0.96, "Counts", color="white", fontsize=13.5, fontweight="bold",
            ha="right", va="top", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Bottom-left: Allen ISH SectionImage
    ax = axes[1, 0]
    ax.set_facecolor("white")
    ax.imshow(ish_rgb)
    ax.text(0.96, 0.99, "Allen ISH", color="#111111", fontsize=13.5, fontweight="bold",
            ha="right", va="top", transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Bottom-right: Allen ISH Grid Energy 200-um
    ax = axes[1, 1]
    ax.set_facecolor(BG_DARK)
    ax.imshow(a_disp, cmap="gray", vmin=0.0, vmax=a_hi, interpolation="nearest", aspect="equal")
    ax.text(0.95, 0.96, "Grid\nEnergy", color="white", fontsize=13.5, fontweight="bold",
            ha="right", va="top", transform=ax.transAxes, linespacing=1.05)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02, wspace=0.06, hspace=0.06)
    fig.savefig(out_dir / "figs3e.png", dpi=300, facecolor="white")
    plt.close(fig)

    pd.DataFrame([
        {
            "gene": "Mef2c",
            "allen_dataset_id": S3E_MEF2C_IMAGE[1],
            "allen_section_image_id": S3E_MEF2C_IMAGE[2],
            "ccf_ap_200um": ANTERIOR_AP_200,
            "n_merfish_molecules_sample1": n_mol,
            "n_200um_support_pixels": int(sup_rh.sum()),
            "pearson_r_smoothed_sigma1": round(r_sm1, 4),
            "pearson_r_unsmoothed": round(r_raw, 4),
        }
    ]).to_csv(out_dir / "figs3e_mef2c_summary.csv", index=False)

    write_metrics(
        out_dir,
        {
            "gene": "Mef2c",
            "sample": "1",
            "allen_dataset_id": S3E_MEF2C_IMAGE[1],
            "allen_section_image_id": S3E_MEF2C_IMAGE[2],
            "ccf_ap_index_200um": ANTERIOR_AP_200,
            "n_merfish_molecules": n_mol,
            "n_200um_support_pixels": int(sup_rh.sum()),
            "mef2c_pearson_r_sigma1": round(r_sm1, 4),
            "mef2c_pearson_r_raw": round(r_raw, 4),
            "merfish_total_counts_200um": float(merf_200[sup_rh].sum()),
            "allen_mean_energy_200um": round(float(np.maximum(allen_200[sup_rh], 0.0).mean()), 4),
        },
    )


if __name__ == "__main__":
    main()
