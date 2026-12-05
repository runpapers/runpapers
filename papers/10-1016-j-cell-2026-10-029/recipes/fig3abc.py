# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "lz4>=4.3",
#   "matplotlib>=3.8",
#   "networkx>=3.2",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "zstandard>=0.22",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 3A-C: D2 Matrix 6-zone UMAP, donor s5 spatial maps, and 50%-HDR D1 overlap of D2."""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import ZONE_COLORS, add_corner_arrows, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import compute_contour_overlap_matrix, orient_umap_2d


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3abc")

    # 1. Load D2 Matrix metadata + stored UMAP (no matrices needed!) and D1 Matrix obs
    sd2 = read_seurat_qs(data_dir / "STR_D2_Matrix_SPN.qs", load_layers=set(), load_reductions=True, skip_misc=True)
    md2 = sd2.meta_data.copy()
    md2["z"] = md2["D2_Matrix_Zone"].astype(int)
    u2_raw = sd2.reductions["umap"][0]
    u2 = orient_umap_2d(u2_raw, md2["z"].to_numpy(), pos_right=1, pos_top=2)

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()

    # 2. Panel 3C: 50%-HDR bivariate Gaussian KDE overlap of D2 zones by matching D1 zones (19 donors)
    zone_strs = [str(z) for z in range(1, 7)]
    _, per_donor = compute_contour_overlap_matrix(
        d1_obs=d1_obs,
        pop_meta=md2,
        pop_zones=md2["z"].astype(str).to_numpy(),
        pop_zone_order=zone_strs,
        grid_n=80,
    )
    diag_by_zone = {z: [] for z in range(1, 7)}
    for donor, mat in sorted(per_donor.items()):
        for z in range(1, 7):
            v = mat[z - 1, z - 1]
            if np.isfinite(v):
                diag_by_zone[z].append(float(v))
    med_by_zone = {z: float(np.median(diag_by_zone[z])) for z in range(1, 7)}
    overall_med = float(np.median(list(med_by_zone.values())))

    # 3. Plot composite Figure 3A, 3B, 3C
    fig = plt.figure(figsize=(12.4, 5.2), dpi=250)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.75], height_ratios=[1.12, 1.0], wspace=0.14, hspace=0.22)

    # Panel A: D2 Matrix UMAP (top-left)
    ax_a = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(u2))
    z_arr = md2["z"].to_numpy()
    cols_u = [ZONE_COLORS[int(z)] for z in z_arr[perm]]
    ax_a.scatter(u2[perm, 0], u2[perm, 1], s=0.45, c=cols_u, alpha=0.82, linewidths=0, rasterized=True)
    ax_a.set_title("D2 Matrix", fontsize=11, pad=3)
    ax_a.axis("off")
    add_corner_arrows(ax_a, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    ax_a.text(-0.10, 1.08, "A", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel B: Donor s5 6-zone individual maps (top-right, 1 x 6 row)
    gs_b = gs[0, 1].subgridspec(1, 6, wspace=0.03)
    s5 = md2[(md2["donor"].astype(str) == "s5") & md2["Spatially_Placed"].astype(bool)]
    x5 = s5["x_position"].to_numpy(float)
    y5 = s5["y_position"].to_numpy(float)
    z5 = s5["z"].to_numpy()
    for zi, z in enumerate(range(1, 7)):
        ax_b = fig.add_subplot(gs_b[0, zi])
        oth = z5 != z
        cur = z5 == z
        ax_b.scatter(x5[oth], y5[oth], s=1.0, c="#D8D8D8", alpha=0.75, linewidths=0, rasterized=True)
        ax_b.scatter(x5[cur], y5[cur], s=2.2, c=ZONE_COLORS[z], alpha=0.92, linewidths=0, rasterized=True)
        ax_b.set_aspect("equal")
        ax_b.axis("off")
        if zi == 0:
            add_corner_arrows(ax_b, xlabel="M-L", ylabel="D-V", origin=(-0.04, 0.02), length=0.22, fontsize=7.5)
            ax_b.text(-0.14, 1.08, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel C: D1 overlap of D2 (%) scatter + black diamond medians (bottom-left)
    ax_c = fig.add_subplot(gs[1, 0])
    for z in range(1, 7):
        vals = np.array(diag_by_zone[z], dtype=float)
        jit = rng.normal(0.0, 0.06, size=len(vals))
        ax_c.scatter(np.full(len(vals), z) + jit, vals, s=18, c="#A0A0A0", alpha=0.72, linewidths=0, zorder=3)
        ax_c.scatter([z], [med_by_zone[z]], s=46, marker="D", c="#111111", edgecolors="white", linewidths=0.5, zorder=5)
    ax_c.set_xlim(0.3, 6.7)
    ax_c.set_ylim(0, 105)
    ax_c.set_xticks(range(1, 7))
    ax_c.set_yticks([25, 50, 75, 100])
    ax_c.set_xlabel("Zone", fontsize=10.5)
    ax_c.set_ylabel("D1 overlap of D2 (%)", fontsize=10.5)
    ax_c.text(-0.26, 1.08, "C", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="top")

    # Compact summary panel on bottom-right removed -> tighten figure aspect nicely!
    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.11)
    fig.savefig(out_dir / "fig3abc.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_d2_matrix_nuclei": int(len(md2)),
            "n_d2_matrix_zones": int(md2["z"].nunique()),
            "n_donors_overlap": int(len(per_donor)),
            "rep_donor_3b": "s5",
            "median_overlap_by_zone_pct": {str(z): round(med_by_zone[z], 2) for z in range(1, 7)},
            "overall_median_d1_overlap_of_d2_pct": round(overall_med, 2),
            "all_six_zones_median_overlap_gt_70": bool(all(v > 70.0 for v in med_by_zone.values())),
        },
    )


if __name__ == "__main__":
    main()
