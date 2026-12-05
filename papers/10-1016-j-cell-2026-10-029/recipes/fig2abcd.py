# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 2A-D: D1 matrix SPN UMAP and spatial zone architecture across all 19 human donors."""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    DONORS_2C_ORDER,
    ZONE_COLORS,
    add_corner_arrows,
    add_scalebar,
    align_donor_d1_axes,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
)


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig2abcd")

    # Stream metadata & UMAP only from backed h5ad (zero expression matrix loaded)
    adata = ad.read_h5ad(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad",
        backed="r",
    )
    obs = adata.obs[["donor", "D1_Matrix_Zone", "Spatially_Placed", "x_position", "y_position"]].copy()
    umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    adata.file.close()

    obs["z"] = obs["D1_Matrix_Zone"].astype(int)
    sp_obs = obs[obs["Spatially_Placed"].astype(bool)].copy()

    fig = plt.figure(figsize=(13.5, 6.2), dpi=250)
    # Top row: 2A (UMAP), 2B (s5), 2C (9x2 18 donors)
    # Bottom left: 2D (s5 6-zone split 2x3)
    gs_main = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.85, 2.35], height_ratios=[1.0, 1.0], wspace=0.10, hspace=0.14)

    # Panel A: UMAP (flip UMAP2 to match published orientation: Z2/Z3 top, Z5/Z6 bottom)
    ax_a = fig.add_subplot(gs_main[0, 0])
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(obs))
    u_x = umap[perm, 0]
    u_y = -umap[perm, 1]
    u_c = [ZONE_COLORS[z] for z in obs["z"].to_numpy()[perm]]
    ax_a.scatter(u_x, u_y, s=0.35, c=u_c, alpha=0.85, linewidths=0, rasterized=True)
    ax_a.set_title("D1 Matrix", fontsize=11, pad=4)
    ax_a.set_aspect("equal", adjustable="datalim")
    ax_a.axis("off")
    add_corner_arrows(ax_a, xlabel="UMAP1", ylabel="UMAP2", origin=(0.02, 0.02), length=0.15, fontsize=7.5)
    leg_a = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.5,
                      markerfacecolor=ZONE_COLORS[z], markeredgecolor="none", label=str(z))
        for z in range(1, 7)
    ]
    ax_a.legend(handles=leg_a, loc="center left", bbox_to_anchor=(0.94, 0.50), frameon=False, fontsize=9.5, handletextpad=0.15, labelspacing=0.3)
    ax_a.text(-0.04, 1.06, "A", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel B: Donor s5 spatial map with D-V and C-P dashed double arrows + 1 cm scalebar
    ax_b = fig.add_subplot(gs_main[0, 1])
    s5 = sp_obs[sp_obs["donor"] == "s5"]
    for z in range(1, 7):
        sz = s5[s5["z"] == z]
        ax_b.scatter(sz["x_position"], sz["y_position"], s=1.8, c=ZONE_COLORS[z], alpha=0.88, linewidths=0, rasterized=True)
    # Compute exact s5 Z1->Z4 and Z2+ axes for dashed double arrows
    xy5 = s5[["x_position", "y_position"]].to_numpy(float)
    z5 = s5["z"].to_numpy()
    keep5, _, _, _, L5 = align_donor_d1_axes(xy5, z5)
    c1 = xy5[keep5 & (z5 == 1)].mean(axis=0)
    c4 = xy5[keep5 & (z5 == 4)].mean(axis=0)
    c2 = xy5[keep5 & (z5 == 2)].mean(axis=0)
    mid5 = 0.5 * (c1 + c4)
    u_dv = (c4 - c1) / np.linalg.norm(c4 - c1)
    u_cp = np.array([-u_dv[1], u_dv[0]])
    if np.dot(c2 - c1, u_cp) < 0:
        u_cp = -u_cp
    # Draw V <-> D and C <-> P dashed arrows
    p_d = mid5 - u_dv * (0.78 * L5)
    p_v = mid5 + u_dv * (0.78 * L5)
    p_c = mid5 + u_cp * (0.68 * L5)
    p_p = mid5 - u_cp * (0.68 * L5)
    for p0, p1, l0, l1 in [(p_v, p_d, "V", "D"), (p_p, p_c, "P", "C")]:
        ax_b.annotate(
            "", xy=p1, xytext=p0,
            arrowprops=dict(arrowstyle="<|-|>", color="#444444", ls="--", lw=1.2, mutation_scale=10),
            zorder=8,
        )
        d_vec = p1 - p0
        d_u = d_vec / np.linalg.norm(d_vec)
        ax_b.text(p0[0] - d_u[0] * 1400, p0[1] - d_u[1] * 1400, l0, ha="center", va="center", fontsize=10, color="#222222")
        ax_b.text(p1[0] + d_u[0] * 1400, p1[1] + d_u[1] * 1400, l1, ha="center", va="center", fontsize=10, color="#222222")

    ax_b.set_aspect("equal")
    ax_b.margins(0.10)
    ax_b.axis("off")
    add_scalebar(ax_b, 10000.0, "1 cm", loc=(0.55, 0.01), lw=2.0, fontsize=9)
    add_corner_arrows(ax_b, xlabel="M-L", ylabel="D-V", origin=(0.01, 0.01), length=0.14, fontsize=7.5)
    ax_b.text(-0.04, 1.06, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel C: 9 x 2 montage of all 18 remaining donors (s12..s26 top; s29..s38 bottom)
    gs_c = gs_main[0, 2].subgridspec(2, 9, wspace=0.04, hspace=0.04)
    for idx, donor in enumerate(DONORS_2C_ORDER):
        ax_c = fig.add_subplot(gs_c[idx // 9, idx % 9])
        sd = sp_obs[sp_obs["donor"] == donor]
        for z in range(1, 7):
            sz = sd[sd["z"] == z]
            ax_c.scatter(sz["x_position"], sz["y_position"], s=0.65, c=ZONE_COLORS[z], alpha=0.88, linewidths=0, rasterized=True)
        ax_c.set_aspect("equal")
        ax_c.margins(0.04)
        ax_c.axis("off")
        if idx == 0:
            ax_c.text(-0.22, 1.08, "C", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="top")
        if idx == 9:
            add_corner_arrows(ax_c, xlabel="M-L", ylabel="D-V", origin=(-0.15, -0.02), length=0.35, fontsize=6.5)

    # Panel D: Donor s5 6-zone split (2 x 3) in bottom-left
    gs_d = gs_main[1, :2].subgridspec(2, 3, wspace=0.04, hspace=0.04)
    for z in range(1, 7):
        ax_d = fig.add_subplot(gs_d[(z - 1) // 3, (z - 1) % 3])
        other = s5[s5["z"] != z]
        active = s5[s5["z"] == z]
        ax_d.scatter(other["x_position"], other["y_position"], s=1.0, c="#DCDCDC", alpha=0.75, linewidths=0, rasterized=True)
        ax_d.scatter(active["x_position"], active["y_position"], s=2.2, c=ZONE_COLORS[z], alpha=0.92, linewidths=0, rasterized=True)
        ax_d.set_aspect("equal")
        ax_d.margins(0.04)
        ax_d.axis("off")
        if z == 1:
            ax_d.text(-0.14, 1.05, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")
        if z == 4:
            add_corner_arrows(ax_d, xlabel="M-L", ylabel="D-V", origin=(-0.06, 0.0), length=0.22, fontsize=7.5)

    # Leave gs_main[1, 2] blank or trim figure cleanly to Panels A-D only!
    # Actually place 2D directly under 2A+2B, and let 2C span full width of top-right:
    fig.subplots_adjust(left=0.03, right=0.99, top=0.94, bottom=0.05)
    fig.savefig(out_dir / "fig2abcd.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_d1_matrix_nuclei": int(len(obs)),
            "n_d1_matrix_spatial": int(len(sp_obs)),
            "n_donors": int(obs["donor"].nunique()),
            "n_zones": int(obs["z"].nunique()),
            "rep_donor_2b_2d": "s5",
            "donors_2c_top_row": DONORS_2C_ORDER[:9],
            "donors_2c_bottom_row": DONORS_2C_ORDER[9:],
            "zone_counts": {str(k): int(v) for k, v in obs["z"].value_counts().sort_index().items()},
        },
    )


if __name__ == "__main__":
    main()
