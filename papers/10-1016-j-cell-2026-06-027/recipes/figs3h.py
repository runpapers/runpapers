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
Reproduce Supplemental Figure S3H of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

High-resolution side-by-side comparison of CCF-registered RT&T-AMP-MERFISH raw decoded
RNA molecules (Sample 1, overlaid with thin Allen CCFv3 AP = 166 contours) and matching
anterior Allen Brain Atlas coronal ISH SectionImages across all 12 genes shown in
Supplemental Figure S3H:
  Row 1: Fxyd7, Rarres2, Cd24a, Nts, Col5a1, Ric8b
  Row 2: Stard8, Gfra1, Tshz1, Igsf11, Tox3, Cntnap1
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
    S3H_IMAGE_SPECS,
    build_ccf_coarse_slice,
    draw_ccf_contours,
    get_io_dirs,
    load_allen_ish_rh_cropped,
    load_structure_graph,
    read_nrrd_uint32,
    stream_sample_molecules_ccf,
    write_metrics,
)


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    gene_names = [spec[0] for spec in S3H_IMAGE_SPECS]
    mol_gene, mol_z, mol_y = stream_sample_molecules_ccf(
        data_dir / "raw_barcodes_ccf_WT_samples.parquet", gene_names, sample_id=1
    )

    annot_vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_coarse_slice(annot_vol, nodes, ap_idx=ANTERIOR_AP_25)

    # 2 rows x 6 gene pairs (each pair has RT&T-AMP on left, Allen ISH on right)
    fig = plt.figure(figsize=(16.8, 5.8), facecolor="white")
    outer = fig.add_gridspec(2, 6, left=0.01, right=0.99, top=0.90, bottom=0.02, wspace=0.14, hspace=0.26)

    stats_rows = []
    mol_counts_dict: dict[str, int] = {}

    for idx, (gene, dsid, imgid, jpg_name) in enumerate(S3H_IMAGE_SPECS):
        r_idx = idx // 6
        c_idx = idx % 6
        inner = outer[r_idx, c_idx].subgridspec(1, 2, wspace=0.04)
        ax_m = fig.add_subplot(inner[0, 0])
        ax_a = fig.add_subplot(inner[0, 1])

        # Left: RT&T-AMP raw molecules + thin CCFv3 gray contours
        mg = mol_gene == gene
        xp, yp = mol_z[mg], mol_y[mg]
        n_mol = int(mg.sum())
        mol_counts_dict[gene] = n_mol

        if n_mol < 3000:
            dot_s, dot_a = 1.60, 0.72
        elif n_mol < 10000:
            dot_s, dot_a = 1.05, 0.58
        elif n_mol < 25000:
            dot_s, dot_a = 0.65, 0.48
        else:
            dot_s, dot_a = 0.42, 0.40

        ax_m.set_facecolor("white")
        ax_m.scatter(xp, yp, c="#1f77b4", s=dot_s, alpha=dot_a, linewidths=0, rasterized=True, zorder=3)
        draw_ccf_contours(ax_m, reg166, color="#555555", lw=0.45, smooth_sigma=0.70, ml_min=228, zorder=6)
        ax_m.set_xlim(226, 404)
        ax_m.set_ylim(304, 24)
        ax_m.set_aspect("equal")
        ax_m.set_title("RT&T-AMP", fontsize=8.8, pad=2.5, color="#111111")
        ax_m.set_xticks([]); ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(False)

        # Right: Allen ISH coronal SectionImage (anterior AP=166 right hemisphere)
        ish_rgb = load_allen_ish_rh_cropped(data_dir / jpg_name)
        ax_a.set_facecolor("white")
        ax_a.imshow(ish_rgb)
        ax_a.set_title("Allen", fontsize=8.8, pad=2.5, color="#111111")
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for sp in ax_a.spines.values():
            sp.set_visible(False)

        # Centered gene title at uniform row-top height aligned to ax_m
        pos_l = ax_m.get_position()
        pos_r = ax_a.get_position()
        cx = 0.5 * (pos_l.x0 + pos_r.x1)
        ty = pos_l.y1 + 0.036
        fig.text(cx, ty, gene, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#111111")

        stats_rows.append({
            "gene": gene,
            "n_molecules_sample1": n_mol,
            "allen_dataset_id": dsid,
            "allen_section_image_id": imgid,
            "allen_image_filename": jpg_name,
            "allen_cropped_height": int(ish_rgb.shape[0]),
            "allen_cropped_width": int(ish_rgb.shape[1]),
        })

    fig.savefig(out_dir / "figs3h.png", dpi=300, facecolor="white")
    plt.close(fig)

    pd.DataFrame(stats_rows).to_csv(out_dir / "figs3h_genes.csv", index=False)

    write_metrics(
        out_dir,
        {
            "sample": "1",
            "ccf_ap_index_25um": ANTERIOR_AP_25,
            "n_genes": len(S3H_IMAGE_SPECS),
            "n_molecules_total": int(len(mol_gene)),
            "genes": gene_names,
            "molecules_per_gene": mol_counts_dict,
        },
    )


if __name__ == "__main__":
    main()
