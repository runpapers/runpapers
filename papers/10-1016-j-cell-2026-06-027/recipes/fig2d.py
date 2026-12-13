#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pyarrow>=15",
#   "scipy>=1.12",
# ]
# ///
"""
Figure 2D: Molecule-level spatial maps of 14 representative marker genes for
major brain cell classes across anterior Replicate 1 (Sample 1, AP = 166) from
raw_barcodes_ccf_WT_samples.parquet overlaid with gray Allen CCFv3 contours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import (
    ANTERIOR_AP,
    build_ccf_region_slice,
    draw_ccf_contours,
    get_io_dirs,
    load_structure_graph,
    read_nrrd_uint32,
    write_metrics,
)

# Exact 2x7 gene order and publication colors matched from Figure 2D
MARKER_SPECS: list[tuple[str, str]] = [
    ("Slc17a6", "#3949ab"),
    ("Slc17a7", "#2e3d9e"),
    ("Slc17a8", "#3949ab"),
    ("Lamp5",   "#e52521"),
    ("Gja1",    "#c64d9e"),
    ("Igf2",    "#7b3278"),
    ("Flt1",    "#9b4f96"),
    ("Slc32a1", "#177a35"),
    ("Sst",     "#177a35"),
    ("Pvalb",   "#177a35"),
    ("Vip",     "#177a35"),
    ("Gad2",    "#177a35"),
    ("Ctss",    "#b85c52"),
    ("Sox10",   "#f39c12"),
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    marker_names = [g for g, _ in MARKER_SPECS]
    gene_set = pa.array(marker_names)

    # Stream ONLY Sample 1 molecules for the 14 markers via row-group min/max pushdown
    pf = pq.ParquetFile(data_dir / "raw_barcodes_ccf_WT_samples.parquet")
    samp_col_idx = pf.schema_arrow.get_field_index("sample")
    cols = ["gene", "ccf_z", "ccf_y", "sample"]
    g_parts, z_parts, y_parts = [], [], []
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(samp_col_idx).statistics
        if st is not None and st.has_min_max and not (st.min <= 1 <= st.max):
            continue
        tbl = pf.read_row_group(rg, columns=cols)
        mask = pc.and_(pc.equal(tbl["sample"], 1), pc.is_in(tbl["gene"], value_set=gene_set))
        sub = tbl.filter(mask)
        if sub.num_rows > 0:
            g_parts.append(sub["gene"].to_numpy().astype(str))
            z_parts.append(sub["ccf_z"].to_numpy().astype(np.float32))
            y_parts.append(sub["ccf_y"].to_numpy().astype(np.float32))

    mol_gene = np.concatenate(g_parts)
    mol_z = np.concatenate(z_parts)
    mol_y = np.concatenate(y_parts)

    # raw_barcodes_ccf_WT_samples stores ccf_z/ccf_y in 10-um voxels (median ~750); convert to 25-um voxels
    scale = 2.5 if float(np.nanmedian(mol_z)) < 2000.0 else 25.0
    x_vx_all = mol_z / scale
    y_vx_all = mol_y / scale

    # Allen CCFv3 AP = 166 gray contours
    vol = read_nrrd_uint32(data_dir / "annotation_25.nrrd")
    nodes, _ = load_structure_graph(data_dir / "structure_graph_1.json")
    reg166 = build_ccf_region_slice(vol, nodes, ap_idx=ANTERIOR_AP)

    fig, axes = plt.subplots(2, 7, figsize=(15.5, 6.2), dpi=300, facecolor="white")
    marker_stats = {}

    for idx, (gene, hex_col) in enumerate(MARKER_SPECS):
        ax = axes[idx // 7, idx % 7]
        ax.set_facecolor("white")
        mg = mol_gene == gene
        xp = x_vx_all[mg]
        yp = y_vx_all[mg]
        n_mol = int(mg.sum())

        # Scale dot size and opacity smoothly to match published density across sparse and dense markers
        if n_mol < 3000:
            dot_s, dot_a = 1.65, 0.55
        elif n_mol < 10000:
            dot_s, dot_a = 1.15, 0.45
        elif n_mol < 25000:
            dot_s, dot_a = 0.72, 0.42
        else:
            dot_s, dot_a = 0.50, 0.38

        ax.scatter(xp, yp, c=hex_col, s=dot_s, alpha=dot_a, linewidths=0, rasterized=True, zorder=3)
        draw_ccf_contours(ax, reg166, color="#7f7f7f", lw=0.48, smooth_sigma=0.75, ml_min=224, zorder=6)

        ax.set_xlim(222, 402)
        ax.set_ylim(304, 24)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#333333")
            sp.set_linewidth(0.9)
        ax.set_title(gene, fontsize=11.0, fontweight="bold", pad=4, color="#111111")
        marker_stats[gene] = {"n_molecules": n_mol}

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.03, wspace=0.12, hspace=0.18)
    fig.savefig(out_dir / "fig2d.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": "1",
        "ccf_ap_index": ANTERIOR_AP,
        "n_markers": len(MARKER_SPECS),
        "n_molecules_total": int(len(mol_gene)),
        "markers": marker_stats,
    })


if __name__ == "__main__":
    main()
