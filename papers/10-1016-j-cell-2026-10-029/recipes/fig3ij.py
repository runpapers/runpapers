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
"""Figure 3I-J: 19-donor standardized aligned centroids and 4x20 zonal marker heatmaps for D1/D2 Striosome & D1D2 eSPN."""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import align_donor_d1_axes, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import (
    DCVP_COLORS,
    DCVP_ORDER,
    cluster_4zones_unsupervised,
    extract_gene_lognorm_from_qs,
    filter_spatial_outliers_knn,
)

# (display_name, qs_filename, min_enr, min_kl, reintegrate_harmony, marker_specs)
POP_SPECS = [
    (
        "D1 Striosome",
        "STRd_D1_Striosome_SPN.qs",
        2.50,
        0.60,
        True,
        [
            ("ENSG00000287976", "D"), ("SAMD5", "D"), ("LINC01967", "D"), ("ENSG00000227681", "D"), ("CHRM3", "D"),
            ("ENSG00000251199", "C"), ("LINC02462", "C"), ("FBXL7", "C"), ("CPNE8", "C"), ("HS3ST4", "C"),
            ("TIMP2", "V"), ("PLCXD3", "V"), ("ENSG00000289899", "V"), ("INSYN2B", "V"), ("DNAH14", "V"),
            ("RXFP2", "P"), ("SYNPO2", "P"), ("ENSG00000289158", "P"), ("MIR31HG", "P"), ("ENSG00000285798", "P"),
        ],
    ),
    (
        "D2 Striosome",
        "STRd_D2_Striosome_SPN.qs",
        2.20,
        0.35,
        False,
        [
            ("SAMD5", "D"), ("ENSG00000287976", "D"), ("ENSG00000227681", "D"), ("TESPA1", "D"), ("SASH1", "D"),
            ("ENSG00000251199", "C"), ("SPRY4-AS1", "C"), ("CALCRL", "C"), ("SPRY4", "C"), ("LINC01844", "C"),
            ("HS3ST1", "V"), ("ENSG00000287373", "V"), ("FER1L6-AS2", "V"), ("ENSG00000283384", "V"), ("NIBAN1", "V"),
            ("LRRK1", "P"), ("KCTD4", "P"), ("CBLN4", "P"), ("SLC5A8", "P"), ("PALMD", "P"),
        ],
    ),
    (
        "D1D2 eSPN",
        "STR_D1D2_eSPN.qs",
        1.65,
        0.20,
        True,
        [
            ("GLI3", "D"), ("ENSG00000227098", "D"), ("TBL1XR1-AS1", "D"), ("ENSG00000230552", "D"), ("LINC02882", "D"),
            ("CA10", "C"), ("LMNTD1", "C"), ("SAMD5", "C"), ("ENSG00000285971", "C"), ("LAMA3", "C"),
            ("CARTPT", "V"), ("PDE1A", "V"), ("TMEM132D", "V"), ("DCHS2", "V"), ("NDST4", "V"),
            ("ENSG00000240521", "P"), ("ENSG00000285557", "P"), ("RSPO3", "P"), ("NPFFR2", "P"), ("TESPA1", "P"),
        ],
    ),
]


def _build_standardized_d1_frames(
    d1_obs: pd.DataFrame,
) -> tuple[dict[str, dict], float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-donor D1-Matrix axes standardized by each donor's own (std_dv, std_cp) and s5 KDE contour."""
    sp_mask = d1_obs["Spatially_Placed"].astype(bool).to_numpy()
    obs_sp = d1_obs[sp_mask].copy()
    obs_sp["z"] = obs_sp["D1_Matrix_Zone"].astype(int)

    donor_frames: dict[str, dict] = {}
    tilt_rad = float(np.radians(52.0))
    s5_pts = np.zeros((0, 2))

    for donor, grp in obs_sp.groupby("donor", observed=False):
        xy = grp[["x_position", "y_position"]].to_numpy(float)
        z = grp["z"].to_numpy()
        keep, _, _, _, _ = align_donor_d1_axes(xy, z)
        xy_k = xy[keep]
        z_k = z[keep]
        cents = {zv: xy_k[z_k == zv].mean(axis=0) for zv in range(1, 7)}
        v = cents[4] - cents[1]
        u_dv = v / max(float(np.linalg.norm(v)), 1e-6)
        u_cp = np.array([-u_dv[1], u_dv[0]])
        if np.dot(cents[2] - cents[1], u_cp) < 0:
            u_cp = -u_cp
        origin = xy_k.mean(axis=0)
        dv_all = (xy_k - origin) @ u_dv
        cp_all = (xy_k - origin) @ u_cp
        sd_dv = max(float(np.std(dv_all)), 1e-6)
        sd_cp = max(float(np.std(cp_all)), 1e-6)
        donor_frames[str(donor)] = {
            "origin": origin,
            "u_dv": u_dv,
            "u_cp": u_cp,
            "sd_dv": sd_dv,
            "sd_cp": sd_cp,
        }
        if str(donor) == "s5":
            cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
            dv_s = dv_all / sd_dv
            cp_s = cp_all / sd_cp
            xp_5 = (-dv_s) * cos_t - cp_s * sin_t
            yp_5 = (-dv_s) * sin_t + cp_s * cos_t
            s5_pts = np.column_stack([xp_5, yp_5])

    # Compute smooth outer tissue density contour on donor s5 in standardized coordinates
    gx_1d = np.linspace(-2.5, 2.5, 140)
    gy_1d = np.linspace(-2.5, 2.5, 140)
    gx, gy = np.meshgrid(gx_1d, gy_1d)
    kde = gaussian_kde(s5_pts.T, bw_method="scott")
    kde.set_bandwidth(kde.factor * 0.85)
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    flat = dens.ravel()
    order = np.argsort(-flat)
    csum = np.cumsum(flat[order]) / float(flat.sum())
    thr = float(flat[order[min(int(np.searchsorted(csum, 0.96)), len(flat) - 1)]])
    return donor_frames, tilt_rad, (gx, gy, dens / max(thr, 1e-12))


def _project_centroids_std(
    meta: pd.DataFrame,
    zone_labels: np.ndarray,
    donor_frames: dict[str, dict],
    tilt_rad: float,
    valid_zones: list[str] = DCVP_ORDER,
) -> pd.DataFrame:
    """Compute per-donor zone centroids in the standardized D1-Matrix (D-V, C-P) frame."""
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    sp_mask = meta["Spatially_Placed"].astype(bool).to_numpy()
    rows = []
    for donor, frame in donor_frames.items():
        dm = sp_mask & (meta["donor"].astype(str).to_numpy() == donor)
        if not np.any(dm):
            continue
        xy_raw = meta.loc[dm, ["x_position", "y_position"]].to_numpy(float)
        zl_raw = zone_labels[dm]
        keep_xy = filter_spatial_outliers_knn(xy_raw, k_nn=10, sd_thresh=3.0)
        xy = xy_raw[keep_xy]
        zl = zl_raw[keep_xy]
        org, u_dv, u_cp = frame["origin"], frame["u_dv"], frame["u_cp"]
        sd_dv, sd_cp = frame["sd_dv"], frame["sd_cp"]
        for zv in valid_zones:
            zm = zl == zv
            if int(zm.sum()) < 3:
                continue
            c = xy[zm].mean(axis=0)
            dv_c = float(np.dot(c - org, u_dv) / sd_dv)
            cp_c = float(np.dot(c - org, u_cp) / sd_cp)
            xp = (-dv_c) * cos_t - cp_c * sin_t
            yp = (-dv_c) * sin_t + cp_c * cos_t
            rows.append({"donor": donor, "zone": zv, "xp": xp, "yp": yp, "dv": dv_c, "cp": cp_c})
    return pd.DataFrame(rows)


def _draw_standardized_contour_and_axes(
    ax: plt.Axes,
    kde_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    tilt_rad: float,
) -> None:
    """Draw outer s5 D1-Matrix anatomical density contour (largest loop) and dashed D-V / C-P crosshairs."""
    gx, gy, norm_dens = kde_grid
    cs = ax.contour(gx, gy, norm_dens, levels=[1.0], colors=["none"])
    segs = cs.allsegs[0] if cs.allsegs else []
    for coll in list(ax.collections):
        coll.remove()
    if segs:
        main_seg = max(segs, key=len)
        ax.plot(main_seg[:, 0], main_seg[:, 1], color="#8C8C8C", lw=1.35, zorder=1)
    arm_val = 2.42
    lim = 2.60
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    ax.annotate(
        "",
        xy=(arm_val * cos_t, arm_val * sin_t),
        xytext=(-arm_val * cos_t, -arm_val * sin_t),
        arrowprops=dict(arrowstyle="<|-|>", color="#555555", ls="--", lw=1.2, mutation_scale=9),
        zorder=2,
    )
    ax.annotate(
        "",
        xy=(-arm_val * sin_t, arm_val * cos_t),
        xytext=(arm_val * sin_t, -arm_val * cos_t),
        arrowprops=dict(arrowstyle="<|-|>", color="#555555", ls="--", lw=1.2, mutation_scale=9),
        zorder=2,
    )
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3ij")

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()
    donor_frames, tilt_rad, kde_grid = _build_standardized_d1_frames(d1_obs)

    cent_dfs = {}
    hm_mats = {}
    hm_genes = {}
    diag_fracs = {}
    donors_aligned_counts = {}

    for pop_name, qs_fn, min_enr, min_kl, do_reint, gene_specs in POP_SPECS:
        sd = read_seurat_qs(data_dir / qs_fn, load_layers={"data"}, load_reductions=True, skip_misc=True)
        md_full = sd.meta_data.copy()
        zl_full, keep = cluster_4zones_unsupervised(
            sd.reductions["harmony"][0],
            sd.reductions["umap"][0],
            md_full["Spatial_NN_Zone"],
            filter_nonspatial=True,
            min_enr=min_enr,
            min_kl=min_kl,
            reintegrate_data_gxc=sd.data if do_reint else None,
            donors=md_full["donor"].astype(str).to_numpy() if do_reint else None,
            seed=42,
        )
        md = md_full[keep].copy()
        zl = zl_full[keep]
        cdf = _project_centroids_std(md, zl, donor_frames, tilt_rad, DCVP_ORDER)
        cent_dfs[pop_name] = cdf
        donors_aligned_counts[pop_name] = int(cdf["donor"].nunique())

        genes = [g for g, _ in gene_specs]
        E_all, found = extract_gene_lognorm_from_qs(sd, genes)
        E = E_all[keep]
        mat = np.zeros((4, len(found)), dtype=np.float64)
        for zi, zname in enumerate(DCVP_ORDER):
            zm = zl == zname
            if np.any(zm):
                mat[zi] = E[zm].mean(axis=0)
        mu = mat.mean(axis=0, keepdims=True)
        sd_v = np.maximum(mat.std(axis=0, ddof=1, keepdims=True), 1e-8)
        mat_z = (mat - mu) / sd_v
        hm_mats[pop_name] = mat_z
        hm_genes[pop_name] = found

        exp_map = dict(gene_specs)
        hits = sum(1 for gi, g in enumerate(found) if DCVP_ORDER[int(np.argmax(mat_z[:, gi]))] == exp_map[g])
        diag_fracs[pop_name] = round(hits / max(len(found), 1), 4)
        del sd

    # Plot composite Figure 3I-J
    bwr_cmap = mcolors.LinearSegmentedColormap.from_list("pub_bwr", ["#2B3B96", "#8B95C9", "#F7F7F7", "#E68A8A", "#C82828"])
    fig = plt.figure(figsize=(13.2, 6.2), dpi=250)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.18, 0.72], wspace=0.08, hspace=0.22)

    # Row 0: Panel I (3 standardized aligned centroid plots)
    for idx, (pop_name, *_rest) in enumerate(POP_SPECS):
        ax_i = fig.add_subplot(gs[0, idx])
        _draw_standardized_contour_and_axes(ax_i, kde_grid, tilt_rad)
        cdf = cent_dfs[pop_name]
        for zname in DCVP_ORDER:
            sub = cdf[cdf["zone"] == zname]
            ax_i.scatter(sub["xp"], sub["yp"], s=18, c=DCVP_COLORS[zname], alpha=0.92, edgecolors="white", linewidths=0.25, zorder=4)
        ax_i.set_title(pop_name, fontsize=11, pad=4)
        if idx == 0:
            ax_i.text(-0.08, 1.08, "I", transform=ax_i.transAxes, fontsize=14, fontweight="bold", va="top")
        if idx == 2:
            leg_h = [
                mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.5,
                              markerfacecolor=DCVP_COLORS[z], markeredgecolor="none", label=z)
                for z in DCVP_ORDER
            ]
            ax_i.legend(handles=leg_h, loc="center left", bbox_to_anchor=(0.94, 0.56), frameon=False, fontsize=10, handletextpad=0.3)

    # Row 1: Panel J (3 side-by-side 4 x 20 heatmaps)
    im_last = None
    for idx, (pop_name, *_rest) in enumerate(POP_SPECS):
        ax_j = fig.add_subplot(gs[1, idx])
        im_last = ax_j.imshow(hm_mats[pop_name], cmap=bwr_cmap, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
        ax_j.set_title(pop_name, fontsize=10.5, pad=4)
        ax_j.set_xticks(range(len(hm_genes[pop_name])))
        ax_j.set_xticklabels(hm_genes[pop_name], rotation=90, fontsize=7.6, style="italic")
        if idx == 0:
            ax_j.set_yticks(range(4))
            ax_j.set_yticklabels(DCVP_ORDER, fontsize=9.5)
            ax_j.text(-0.14, 1.18, "J", transform=ax_j.transAxes, fontsize=14, fontweight="bold", va="top")
        else:
            ax_j.set_yticks([])
        ax_j.tick_params(length=0)
        for sp_n in ["top", "bottom", "left", "right"]:
            ax_j.spines[sp_n].set_visible(False)

    cax = fig.add_axes([0.945, 0.14, 0.012, 0.22])
    cb = fig.colorbar(im_last, cax=cax)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_label("Scaled Exp. (Z)", fontsize=8.5)
    cb.ax.yaxis.set_label_position("left")
    cb.ax.tick_params(labelsize=8.0, length=2)

    fig.subplots_adjust(left=0.05, right=0.925, top=0.92, bottom=0.25)
    fig.savefig(out_dir / "fig3ij.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_spn_populations": 3,
            "n_donors_aligned": int(min(donors_aligned_counts.values())),
            "donors_aligned_by_pop": donors_aligned_counts,
            "d1_strio_marker_diagonal_frac": diag_fracs["D1 Striosome"],
            "d2_strio_marker_diagonal_frac": diag_fracs["D2 Striosome"],
            "d1d2_espn_marker_diagonal_frac": diag_fracs["D1D2 eSPN"],
        },
    )


if __name__ == "__main__":
    main()
