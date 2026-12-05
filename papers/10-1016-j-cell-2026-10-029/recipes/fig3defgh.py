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
"""Figure 3D-H: D1 Striosome & D1D2 eSPN 4-zone UMAPs, 3-donor maps, and 4x6 D1-Matrix overlap."""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import add_corner_arrows, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import (
    DCVP_COLORS,
    DCVP_ORDER,
    cluster_4zones_unsupervised,
    compute_contour_overlap_matrix,
    orient_umap_2d,
)

DONORS_3E = ["s5", "s23", "s37"]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3defgh")

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()

    def rotate_umap_dcvp(u_in: np.ndarray, lbl: np.ndarray, target_vd_deg: float) -> np.ndarray:
        """Rotate UMAP so V->D points at target_vd_deg and C sits above P (matches published 3D/3G)."""
        u = np.asarray(u_in[:, :2], dtype=np.float64).copy()
        c_d = u[lbl == "D"].mean(axis=0)
        c_v = u[lbl == "V"].mean(axis=0)
        v_vd = c_d - c_v
        ang = float(np.radians(target_vd_deg) - np.arctan2(v_vd[1], v_vd[0]))
        ca, sa = np.cos(ang), np.sin(ang)
        ur = (u - u.mean(axis=0)) @ np.array([[ca, -sa], [sa, ca]]).T
        if float(ur[lbl == "C", 1].mean()) < float(ur[lbl == "P", 1].mean()):
            ur[:, 1] = -ur[:, 1]
        return ur

    # Load D1 Striosome & D1D2 eSPN metadata + stored harmony/umap (STAR Methods: filter non-spatial clusters -> 4 zones)
    sd_s1 = read_seurat_qs(data_dir / "STRd_D1_Striosome_SPN.qs", load_layers=set(), load_reductions=True, skip_misc=True)
    md_s1_full = sd_s1.meta_data.copy()
    z_s1_full, keep_s1 = cluster_4zones_unsupervised(
        sd_s1.reductions["harmony"][0], sd_s1.reductions["umap"][0], md_s1_full["Spatial_NN_Zone"],
        filter_nonspatial=True,
    )
    md_s1 = md_s1_full[keep_s1].copy()
    z_s1 = z_s1_full[keep_s1]
    u_s1 = rotate_umap_dcvp(sd_s1.reductions["umap"][0][keep_s1], z_s1, target_vd_deg=-30.0)

    sd_ep = read_seurat_qs(data_dir / "STR_D1D2_eSPN.qs", load_layers=set(), load_reductions=True, skip_misc=True)
    md_ep_full = sd_ep.meta_data.copy()
    z_ep_full, keep_ep = cluster_4zones_unsupervised(
        sd_ep.reductions["harmony"][0], sd_ep.reductions["umap"][0], md_ep_full["Spatial_NN_Zone"],
        filter_nonspatial=True,
    )
    md_ep = md_ep_full[keep_ep].copy()
    z_ep = z_ep_full[keep_ep]
    u_ep = rotate_umap_dcvp(sd_ep.reductions["umap"][0][keep_ep], z_ep, target_vd_deg=-15.0)

    # Compute 4x6 50%-HDR coverage of each D1 Matrix Zone Contour (1..6) by each cluster (D, C, V, P)
    ov_s1, _ = compute_contour_overlap_matrix(d1_obs, md_s1, z_s1, DCVP_ORDER, grid_n=80, normalize_by="d1_zone")
    ov_ep, _ = compute_contour_overlap_matrix(d1_obs, md_ep, z_ep, DCVP_ORDER, grid_n=80, normalize_by="d1_zone")

    # Plot composite Figure 3D-H
    red_cmap = mcolors.LinearSegmentedColormap.from_list("pub_red", ["#FFFFFF", "#FEE0D2", "#FC9272", "#DE2D26", "#B30000"])
    fig = plt.figure(figsize=(12.6, 6.2), dpi=250)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.55, 0.85], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.26)
    rng = np.random.default_rng(13)

    # Panel D: D1 Striosome UMAP
    ax_d = fig.add_subplot(gs[0, 0])
    p1 = rng.permutation(len(u_s1))
    ax_d.scatter(u_s1[p1, 0], u_s1[p1, 1], s=0.9, c=[DCVP_COLORS[z] for z in z_s1[p1]], alpha=0.85, linewidths=0, rasterized=True)
    ax_d.set_title("D1 Striosome", fontsize=11, pad=3)
    ax_d.axis("off")
    add_corner_arrows(ax_d, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    ax_d.text(-0.10, 1.08, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel E: 3 representative donors (s5, s23, s37)
    gs_e = gs[0, 1].subgridspec(1, 3, wspace=0.05)
    d1_sp = d1_obs[d1_obs["Spatially_Placed"].astype(bool)]
    s1_sp = md_s1["Spatially_Placed"].astype(bool).to_numpy()
    for di, dn in enumerate(DONORS_3E):
        ax_e = fig.add_subplot(gs_e[0, di])
        bg = d1_sp[d1_sp["donor"].astype(str) == dn]
        ax_e.scatter(bg["x_position"], bg["y_position"], s=1.0, c="#D8D8D8", alpha=0.72, linewidths=0, rasterized=True)
        dm = s1_sp & (md_s1["donor"].astype(str).to_numpy() == dn)
        xy = md_s1.loc[dm, ["x_position", "y_position"]].to_numpy(float)
        zl = z_s1[dm]
        ax_e.scatter(xy[:, 0], xy[:, 1], s=2.6, c=[DCVP_COLORS[z] for z in zl], alpha=0.92, linewidths=0, rasterized=True)
        ax_e.set_aspect("equal")
        ax_e.axis("off")
        if di == 0:
            add_corner_arrows(ax_e, xlabel="M-L", ylabel="D-V", origin=(-0.06, 0.02), length=0.22, fontsize=7.5)
            ax_e.text(-0.14, 1.08, "E", transform=ax_e.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel F: D1 Striosome 4x6 overlap heatmap
    ax_f = fig.add_subplot(gs[0, 2])
    im_f = ax_f.imshow(ov_s1, cmap=red_cmap, vmin=0, vmax=100, aspect="equal", interpolation="nearest")
    ax_f.set_xticks(range(6))
    ax_f.set_xticklabels([str(z) for z in range(1, 7)], fontsize=9.0)
    ax_f.set_yticks(range(4))
    ax_f.set_yticklabels(DCVP_ORDER, fontsize=9.5)
    ax_f.set_xlabel("D1 Matrix\nZone Contours", fontsize=9.5)
    ax_f.set_ylabel("D1 Strio Clusters", fontsize=9.5)
    for r in range(5):
        ax_f.axhline(r - 0.5, color="#888888", lw=0.4)
    for c in range(7):
        ax_f.axvline(c - 0.5, color="#888888", lw=0.4)
    ax_f.tick_params(length=0)
    cb_f = fig.colorbar(im_f, ax=ax_f, fraction=0.06, pad=0.04, aspect=10)
    cb_f.set_ticks([25, 50, 75, 100])
    cb_f.set_label("Percentage", fontsize=8.5)
    cb_f.ax.yaxis.set_label_position("left")
    cb_f.ax.tick_params(labelsize=8.0, length=2)
    ax_f.text(-0.34, 1.12, "F", transform=ax_f.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel G: D1D2 eSPN UMAP (bottom-left)
    ax_g = fig.add_subplot(gs[1, 0])
    p2 = rng.permutation(len(u_ep))
    ax_g.scatter(u_ep[p2, 0], u_ep[p2, 1], s=1.2, c=[DCVP_COLORS[z] for z in z_ep[p2]], alpha=0.86, linewidths=0, rasterized=True)
    ax_g.set_title("D1D2 eSPN", fontsize=11, pad=3)
    ax_g.axis("off")
    add_corner_arrows(ax_g, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    ax_g.text(-0.10, 1.08, "G", transform=ax_g.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel H: D1D2 Hybrid Clusters 4x6 overlap heatmap (bottom-middle, matching printed y-axis label!)
    ax_h = fig.add_subplot(gs[1, 1])
    im_h = ax_h.imshow(ov_ep, cmap=red_cmap, vmin=0, vmax=100, aspect="equal", interpolation="nearest")
    ax_h.set_xticks(range(6))
    ax_h.set_xticklabels([str(z) for z in range(1, 7)], fontsize=9.0)
    ax_h.set_yticks(range(4))
    ax_h.set_yticklabels(DCVP_ORDER, fontsize=9.5)
    ax_h.set_xlabel("D1 Matrix\nZone Contours", fontsize=9.5)
    ax_h.set_ylabel("D1D2 Hybrid Clusters", fontsize=9.5)
    for r in range(5):
        ax_h.axhline(r - 0.5, color="#888888", lw=0.4)
    for c in range(7):
        ax_h.axvline(c - 0.5, color="#888888", lw=0.4)
    ax_h.tick_params(length=0)
    cb_h = fig.colorbar(im_h, ax=ax_h, fraction=0.05, pad=0.03, aspect=10)
    cb_h.set_ticks([25, 50, 75, 100])
    cb_h.set_label("Percentage", fontsize=8.5)
    cb_h.ax.yaxis.set_label_position("left")
    cb_h.ax.tick_params(labelsize=8.0, length=2)
    ax_h.text(-0.30, 1.12, "H", transform=ax_h.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.10)
    fig.savefig(out_dir / "fig3defgh.png", dpi=250)
    plt.close(fig)

    def check_diag(mat: np.ndarray) -> tuple[bool, dict[str, int]]:
        peaks = {DCVP_ORDER[i]: int(np.nanargmax(mat[i]) + 1) for i in range(4)}
        ok = (peaks["D"] == 1) and (peaks["C"] in (2, 3)) and (peaks["V"] == 4) and (peaks["P"] in (5, 6))
        return bool(ok), peaks

    ok_s1, pk_s1 = check_diag(ov_s1)
    ok_ep, pk_ep = check_diag(ov_ep)

    save_metrics(
        out_dir,
        {
            "n_d1_strio_nuclei": int(len(md_s1)),
            "n_d1_strio_zones": 4,
            "n_d1d2_espn_nuclei": int(len(md_ep)),
            "n_d1d2_espn_zones": 4,
            "donors_3e": DONORS_3E,
            "d1_strio_overlap_4x6": np.round(ov_s1, 2).tolist(),
            "d1d2_espn_overlap_4x6": np.round(ov_ep, 2).tolist(),
            "d1_strio_peak_zones": pk_s1,
            "d1d2_espn_peak_zones": pk_ep,
            "d1_strio_overlap_diagonal_match": ok_s1,
            "d1d2_espn_overlap_diagonal_match": ok_ep,
        },
    )


if __name__ == "__main__":
    main()
