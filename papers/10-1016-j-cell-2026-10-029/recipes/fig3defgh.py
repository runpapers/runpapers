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
#   "umap-learn>=0.5",
#   "zstandard>=0.22",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 3D-H: D1 Striosome & D1D2 eSPN non-circular 4-zone UMAPs, 3-donor maps, and 4x6 D1-Matrix overlap."""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import add_corner_arrows, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import (
    DCVP_COLORS,
    DCVP_ORDER,
    cluster_4zones_unsupervised,
    compute_hdr50_mask,
    filter_spatial_outliers_knn,
)

DONORS_3E = ["s5", "s23", "s37"]


def _compute_filtered_contour_overlap(
    d1_obs: pd.DataFrame,
    pop_meta: pd.DataFrame,
    pop_zones: np.ndarray,
    pop_zone_order: list[str],
    grid_n: int = 80,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute per-donor 50%-HDR coverage of D1 Matrix zones after k=10 3-SD spatial outlier removal."""
    d1_sp = d1_obs[d1_obs["Spatially_Placed"].astype(bool)].copy()
    d1_sp["z"] = d1_sp["D1_Matrix_Zone"].astype(int)
    p_sp = pop_meta["Spatially_Placed"].astype(bool).to_numpy()
    donors = sorted(d1_sp["donor"].astype(str).unique())

    per_donor: dict[str, np.ndarray] = {}
    stack = []
    for donor in donors:
        d1_d = d1_sp[d1_sp["donor"].astype(str) == donor]
        pm = p_sp & (pop_meta["donor"].astype(str).to_numpy() == donor)
        if len(d1_d) < 60 or int(pm.sum()) < 20:
            continue
        xy1 = d1_d[["x_position", "y_position"]].to_numpy(float)
        z1 = d1_d["z"].to_numpy()
        xyp = pop_meta.loc[pm, ["x_position", "y_position"]].to_numpy(float)
        zp = pop_zones[pm]

        k1 = filter_spatial_outliers_knn(xy1, k_nn=10, sd_thresh=3.0)
        xy1, z1 = xy1[k1], z1[k1]
        kp = filter_spatial_outliers_knn(xyp, k_nn=10, sd_thresh=3.0)
        xyp, zp = xyp[kp], zp[kp]
        if len(xy1) < 50 or len(xyp) < 15:
            continue

        all_xy = np.vstack([xy1, xyp])
        xmin, ymin = np.percentile(all_xy, 0.5, axis=0)
        xmax, ymax = np.percentile(all_xy, 99.5, axis=0)
        pad_x = 0.08 * (xmax - xmin)
        pad_y = 0.08 * (ymax - ymin)
        xs = np.linspace(xmin - pad_x, xmax + pad_x, grid_n)
        ys = np.linspace(ymin - pad_y, ymax + pad_y, grid_n)
        gx, gy = np.meshgrid(xs, ys)

        d1_masks = {z: compute_hdr50_mask(xy1[z1 == z], gx, gy) for z in range(1, 7)}
        mat = np.full((len(pop_zone_order), 6), np.nan, dtype=np.float64)
        for ri, rz in enumerate(pop_zone_order):
            pmask = compute_hdr50_mask(xyp[zp == rz], gx, gy)
            if pmask is None or int(pmask.sum()) == 0:
                continue
            for z in range(1, 7):
                m1 = d1_masks[z]
                if m1 is not None and int(m1.sum()) > 0:
                    mat[ri, z - 1] = 100.0 * float(np.sum(pmask & m1)) / float(m1.sum())
        per_donor[donor] = mat
        stack.append(mat)

    arr = np.stack(stack, axis=0)
    return np.nanmean(arr, axis=0), per_donor


def _rotate_umap_dcvp(u_in: np.ndarray, lbl: np.ndarray, target_vd_deg: float) -> np.ndarray:
    """Orient UMAP so V->D points at target_vd_deg and C sits above P (flipping handedness before rotation)."""
    u = np.asarray(u_in[:, :2], dtype=np.float64).copy()
    u -= u.mean(axis=0)
    c_d = u[lbl == "D"].mean(axis=0)
    c_v = u[lbl == "V"].mean(axis=0)
    c_c = u[lbl == "C"].mean(axis=0)
    c_p = u[lbl == "P"].mean(axis=0)
    v_vd = c_d - c_v
    v_pc = c_c - c_p
    # Ensure P->C lies counter-clockwise (+90 deg) from V->D so C sits above P after rotating V->D to target_vd_deg
    cross_z = float(v_vd[0] * v_pc[1] - v_vd[1] * v_pc[0])
    if cross_z < 0:
        u[:, 1] = -u[:, 1]
        c_d = u[lbl == "D"].mean(axis=0)
        c_v = u[lbl == "V"].mean(axis=0)
        v_vd = c_d - c_v
    ang = float(np.radians(target_vd_deg) - np.arctan2(v_vd[1], v_vd[0]))
    ca, sa = np.cos(ang), np.sin(ang)
    return u @ np.array([[ca, -sa], [sa, ca]]).T


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3defgh")

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()

    # D1 Striosome: Step-1 drop non-spatial clusters -> Step-2 fresh Harmony + k=4 Louvain + fresh cosine UMAP
    sd_s1 = read_seurat_qs(data_dir / "STRd_D1_Striosome_SPN.qs", load_layers={"data"}, load_reductions=True, skip_misc=True)
    md_s1_full = sd_s1.meta_data.copy()
    z_s1_full, keep_s1, h_s1_step2 = cluster_4zones_unsupervised(
        sd_s1.reductions["harmony"][0],
        sd_s1.reductions["umap"][0],
        md_s1_full["Spatial_NN_Zone"],
        filter_nonspatial=True,
        min_enr=2.50,
        min_kl=0.60,
        reintegrate_data_gxc=sd_s1.data,
        donors=md_s1_full["donor"].astype(str).to_numpy(),
        seed=42,
        return_step2_emb=True,
    )
    md_s1 = md_s1_full[keep_s1].copy()
    z_s1 = z_s1_full[keep_s1]
    u_s1_raw = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=42).fit_transform(h_s1_step2)
    u_s1 = _rotate_umap_dcvp(u_s1_raw, z_s1, target_vd_deg=-25.0)
    del sd_s1

    # D1D2 eSPN: Step-1 drop uniform clusters -> Step-2 fresh Harmony + k=4 Louvain + fresh cosine UMAP
    sd_ep = read_seurat_qs(data_dir / "STR_D1D2_eSPN.qs", load_layers={"data"}, load_reductions=True, skip_misc=True)
    md_ep_full = sd_ep.meta_data.copy()
    z_ep_full, keep_ep, h_ep_step2 = cluster_4zones_unsupervised(
        sd_ep.reductions["harmony"][0],
        sd_ep.reductions["umap"][0],
        md_ep_full["Spatial_NN_Zone"],
        filter_nonspatial=True,
        min_enr=1.65,
        min_kl=0.20,
        reintegrate_data_gxc=sd_ep.data,
        donors=md_ep_full["donor"].astype(str).to_numpy(),
        seed=42,
        return_step2_emb=True,
    )
    md_ep = md_ep_full[keep_ep].copy()
    z_ep = z_ep_full[keep_ep]
    u_ep_raw = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=42).fit_transform(h_ep_step2)
    u_ep = _rotate_umap_dcvp(u_ep_raw, z_ep, target_vd_deg=-15.0)
    del sd_ep

    # Compute 4x6 outlier-filtered 50%-HDR coverage of each D1 Matrix Zone Contour (1..6)
    ov_s1, _ = _compute_filtered_contour_overlap(d1_obs, md_s1, z_s1, DCVP_ORDER, grid_n=80)
    ov_ep, _ = _compute_filtered_contour_overlap(d1_obs, md_ep, z_ep, DCVP_ORDER, grid_n=80)

    # Plot composite Figure 3D-H with matched square dimensions for Panels F and H
    red_cmap = mcolors.LinearSegmentedColormap.from_list("pub_red", ["#FFFFFF", "#FEE0D2", "#FC9272", "#DE2D26", "#B30000"])
    fig = plt.figure(figsize=(12.6, 6.2), dpi=250)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.55, 0.85], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.28)
    rng = np.random.default_rng(13)

    # Panel D: D1 Striosome UMAP (V upper-left, C top-center, D lower-right, P lower-left)
    ax_d = fig.add_subplot(gs[0, 0])
    p1 = rng.permutation(len(u_s1))
    ax_d.scatter(u_s1[p1, 0], u_s1[p1, 1], s=1.0, c=[DCVP_COLORS[z] for z in z_s1[p1]], alpha=0.86, linewidths=0, rasterized=True)
    xlo, xhi = np.percentile(u_s1[:, 0], [0.2, 99.8])
    ylo, yhi = np.percentile(u_s1[:, 1], [0.2, 99.8])
    ax_d.set_xlim(xlo - 0.06 * (xhi - xlo), xhi + 0.06 * (xhi - xlo))
    ax_d.set_ylim(ylo - 0.06 * (yhi - ylo), yhi + 0.06 * (yhi - ylo))
    ax_d.set_title("D1 Striosome", fontsize=11, pad=3)
    ax_d.axis("off")
    add_corner_arrows(ax_d, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    ax_d.text(-0.10, 1.08, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel E: 3 representative donors (s5, s23, s37) with STAR Methods k=10 3-SD spatial outlier filter
    gs_e = gs[0, 1].subgridspec(1, 3, wspace=0.05)
    d1_sp = d1_obs[d1_obs["Spatially_Placed"].astype(bool)]
    s1_sp = md_s1["Spatially_Placed"].astype(bool).to_numpy()
    for di, dn in enumerate(DONORS_3E):
        ax_e = fig.add_subplot(gs_e[0, di])
        bg = d1_sp[d1_sp["donor"].astype(str) == dn]
        bg_xy = bg[["x_position", "y_position"]].to_numpy(float)
        bg_keep = filter_spatial_outliers_knn(bg_xy, k_nn=10, sd_thresh=3.0)
        bg_xy = bg_xy[bg_keep]
        ax_e.scatter(bg_xy[:, 0], bg_xy[:, 1], s=1.0, c="#D8D8D8", alpha=0.72, linewidths=0, rasterized=True)

        dm = s1_sp & (md_s1["donor"].astype(str).to_numpy() == dn)
        xy = md_s1.loc[dm, ["x_position", "y_position"]].to_numpy(float)
        zl = z_s1[dm]
        s_keep = filter_spatial_outliers_knn(xy, k_nn=10, sd_thresh=3.0)
        xy, zl = xy[s_keep], zl[s_keep]
        bx0, by0 = bg_xy.min(axis=0)
        bx1, by1 = bg_xy.max(axis=0)
        pad_bx, pad_by = 0.03 * (bx1 - bx0), 0.03 * (by1 - by0)
        in_box = (xy[:, 0] >= bx0 - pad_bx) & (xy[:, 0] <= bx1 + pad_bx) & (xy[:, 1] >= by0 - pad_by) & (xy[:, 1] <= by1 + pad_by)
        xy, zl = xy[in_box], zl[in_box]
        ax_e.scatter(xy[:, 0], xy[:, 1], s=2.6, c=[DCVP_COLORS[z] for z in zl], alpha=0.92, linewidths=0, rasterized=True)
        ax_e.set_xlim(bx0 - pad_bx, bx1 + pad_bx)
        ax_e.set_ylim(by0 - pad_by, by1 + pad_by)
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
    cb_f = fig.colorbar(im_f, ax=ax_f, fraction=0.06, pad=0.11, aspect=10)
    cb_f.set_ticks([25, 50, 75, 100])
    cb_f.set_label("Percentage", fontsize=8.5, labelpad=3)
    cb_f.ax.yaxis.set_label_position("left")
    cb_f.ax.tick_params(labelsize=8.0, length=2)
    ax_f.text(-0.34, 1.12, "F", transform=ax_f.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel G: D1D2 eSPN UMAP (Step-2 Harmony re-integrated cosine UMAP: V upper-left, C top, D right, P lower-left)
    ax_g = fig.add_subplot(gs[1, 0])
    p2 = rng.permutation(len(u_ep))
    ax_g.scatter(u_ep[p2, 0], u_ep[p2, 1], s=1.3, c=[DCVP_COLORS[z] for z in z_ep[p2]], alpha=0.86, linewidths=0, rasterized=True)
    xlo, xhi = np.percentile(u_ep[:, 0], [0.2, 99.8])
    ylo, yhi = np.percentile(u_ep[:, 1], [0.2, 99.8])
    ax_g.set_xlim(xlo - 0.06 * (xhi - xlo), xhi + 0.06 * (xhi - xlo))
    ax_g.set_ylim(ylo - 0.06 * (yhi - ylo), yhi + 0.06 * (yhi - ylo))
    ax_g.set_title("D1D2 eSPN", fontsize=11, pad=3)
    ax_g.axis("off")
    add_corner_arrows(ax_g, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    ax_g.text(-0.10, 1.08, "G", transform=ax_g.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel H: D1D2 Hybrid Clusters 4x6 overlap heatmap matched to Panel F's exact width (0.85)
    gs_h = gs[1, 1].subgridspec(1, 2, width_ratios=[0.85, 0.70], wspace=0.12)
    ax_h = fig.add_subplot(gs_h[0, 0])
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
    cb_h = fig.colorbar(im_h, ax=ax_h, fraction=0.06, pad=0.11, aspect=10)
    cb_h.set_ticks([25, 50, 75, 100])
    cb_h.set_label("Percentage", fontsize=8.5, labelpad=3)
    cb_h.ax.yaxis.set_label_position("left")
    cb_h.ax.tick_params(labelsize=8.0, length=2)
    ax_h.text(-0.34, 1.12, "H", transform=ax_h.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.10)
    fig.savefig(out_dir / "fig3defgh.png", dpi=250)
    plt.close(fig)

    pk_s1 = {DCVP_ORDER[i]: int(np.nanargmax(ov_s1[i]) + 1) for i in range(4)}
    pk_ep = {DCVP_ORDER[i]: int(np.nanargmax(ov_ep[i]) + 1) for i in range(4)}

    save_metrics(
        out_dir,
        {
            "n_d1_strio_nuclei": int(len(md_s1)),
            "n_d1_strio_zones": 4,
            "n_d1d2_espn_nuclei": int(len(md_ep)),
            "n_d1d2_espn_zones": 4,
            "donors_3e": DONORS_3E,
            "d1_strio_cluster_counts": {z: int((z_s1 == z).sum()) for z in DCVP_ORDER},
            "d1d2_espn_cluster_counts": {z: int((z_ep == z).sum()) for z in DCVP_ORDER},
            "d1_strio_overlap_4x6": np.round(ov_s1, 2).tolist(),
            "d1d2_espn_overlap_4x6": np.round(ov_ep, 2).tolist(),
            "d1_strio_diag_mean_pct": round(float(np.mean([ov_s1[0, 0], ov_s1[1, 1], ov_s1[2, 3], ov_s1[3, 4]])), 2),
            "d1_strio_diag_min_pct": round(float(np.min([ov_s1[0, 0], ov_s1[1, 1], ov_s1[2, 3], ov_s1[3, 4]])), 2),
            "d1d2_espn_d_z6_pct": round(float(ov_ep[0, 5]), 2),
            "d1d2_espn_p_z1_pct": round(float(ov_ep[3, 0]), 2),
            "d1d2_espn_p_z6_pct": round(float(ov_ep[3, 5]), 2),
            "d1d2_espn_d_margin_z1_minus_z6": round(float(ov_ep[0, 0] - ov_ep[0, 5]), 2),
            "d1d2_espn_c_margin_z3_minus_z2": round(float(ov_ep[1, 2] - ov_ep[1, 1]), 2),
            "d1_strio_peak_zones": pk_s1,
            "d1d2_espn_peak_zones": pk_ep,
            "d1_strio_peak_d": pk_s1["D"],
            "d1_strio_peak_c": pk_s1["C"],
            "d1_strio_peak_v": pk_s1["V"],
            "d1_strio_peak_p": pk_s1["P"],
            "d1d2_espn_peak_d": pk_ep["D"],
            "d1d2_espn_peak_c": pk_ep["C"],
            "d1d2_espn_peak_v": pk_ep["V"],
            "d1d2_espn_peak_p": pk_ep["P"],
        },
    )


if __name__ == "__main__":
    main()
