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
"""Figure 3K-M: GM Astrocyte 4-zone UMAP, 19-donor aligned centroids, and 4x16 marker heatmap."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import add_corner_arrows, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import (
    DCVP_COLORS,
    DCVP_ORDER,
    cluster_4zones_unsupervised,
    draw_s5_contour_and_axes,
    extract_gene_lognorm_from_qs,
    get_d1_ref_axes_by_donor,
    orient_umap_2d,
    project_centroids_to_s5_frame,
)

ASTRO_MARKERS = [
    ("DACH1", "D"), ("CDKN2B-AS1", "D"), ("AKR1C1", "D"), ("RNF43", "D"),
    ("ENSG00000259275", "C"), ("NR2F2", "C"), ("ENSG00000275443", "C"), ("ADGRL2", "C"),
    ("FMO2", "V"), ("ENSG00000253444", "V"), ("GMPR", "V"), ("SEMA3D", "V"),
    ("HS3ST3A1", "P"), ("HS3ST3B1", "P"), ("ENSG00000256732", "P"), ("LINC00943", "P"),
]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3klm")

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()
    donor_frames, tilt_rad, s5_hull = get_d1_ref_axes_by_donor(d1_obs)

    sd = read_seurat_qs(data_dir / "Astrocyte_GM.qs", load_layers={"data"}, load_reductions=True, skip_misc=True)
    md = sd.meta_data.copy()
    zl, _ = cluster_4zones_unsupervised(
        sd.reductions["harmony"][0], sd.reductions["umap"][0], md["Spatial_NN_Zone"],
        use_n_pcs=10, filter_nonspatial=False,
    )
    # Rotate stored Astrocyte UMAP so P (purple) points right (+x) and D (coral) points up (+y), matching Fig 3K
    u_raw = np.asarray(sd.reductions["umap"][0][:, :2], dtype=np.float64)
    c_p = u_raw[zl == "P"].mean(axis=0)
    c_all = u_raw.mean(axis=0)
    ang_p = float(np.arctan2(c_p[1] - c_all[1], c_p[0] - c_all[0]))
    ca, sa = np.cos(-ang_p), np.sin(-ang_p)
    u_ast = (u_raw - c_all) @ np.array([[ca, -sa], [sa, ca]]).T
    if float(u_ast[zl == "D", 1].mean()) < float(u_ast[zl == "V", 1].mean()):
        u_ast[:, 1] = -u_ast[:, 1]
    cdf = project_centroids_to_s5_frame(md, zl, donor_frames, tilt_rad, DCVP_ORDER)

    genes = [g for g, _ in ASTRO_MARKERS]
    E, found = extract_gene_lognorm_from_qs(sd, genes)
    mat = np.zeros((4, len(found)), dtype=np.float64)
    for zi, zname in enumerate(DCVP_ORDER):
        zm = zl == zname
        if np.any(zm):
            mat[zi] = E[zm].mean(axis=0)
    mu = mat.mean(axis=0, keepdims=True)
    sd_v = np.maximum(mat.std(axis=0, ddof=1, keepdims=True), 1e-8)
    mat_z = (mat - mu) / sd_v

    exp_map = dict(ASTRO_MARKERS)
    hits = sum(1 for gi, g in enumerate(found) if DCVP_ORDER[int(np.argmax(mat_z[:, gi]))] == exp_map[g])
    diag_frac = round(hits / max(len(found), 1), 4)

    # Plot composite Figure 3K, 3L, 3M
    bwr_cmap = mcolors.LinearSegmentedColormap.from_list("pub_bwr", ["#2B3B96", "#8B95C9", "#F7F7F7", "#E68A8A", "#C82828"])
    fig = plt.figure(figsize=(12.6, 3.6), dpi=250)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.95, 1.55], wspace=0.22)
    rng = np.random.default_rng(19)

    # Panel K: Astrocyte UMAP (clip extreme 0.15% outlier points for tight framing)
    ax_k = fig.add_subplot(gs[0, 0])
    perm = rng.permutation(len(u_ast))
    ax_k.scatter(u_ast[perm, 0], u_ast[perm, 1], s=0.45, c=[DCVP_COLORS[z] for z in zl[perm]], alpha=0.82, linewidths=0, rasterized=True)
    xlo, xhi = np.percentile(u_ast[:, 0], [0.15, 99.85])
    ylo, yhi = np.percentile(u_ast[:, 1], [0.15, 99.85])
    ax_k.set_xlim(xlo - 0.06 * (xhi - xlo), xhi + 0.06 * (xhi - xlo))
    ax_k.set_ylim(ylo - 0.06 * (yhi - ylo), yhi + 0.06 * (yhi - ylo))
    ax_k.set_title("Astrocyte", fontsize=11, pad=4)
    ax_k.axis("off")
    add_corner_arrows(ax_k, xlabel="UMAP1", ylabel="UMAP2", origin=(-0.02, 0.02), length=0.18, fontsize=7.5)
    leg_h = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.5,
                      markerfacecolor=DCVP_COLORS[z], markeredgecolor="none", label=z)
        for z in DCVP_ORDER
    ]
    ax_k.legend(handles=leg_h, loc="center left", bbox_to_anchor=(0.96, 0.50), frameon=False, fontsize=9.8, handletextpad=0.3)
    ax_k.text(-0.08, 1.08, "K", transform=ax_k.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel L: Astrocyte 19-donor aligned centroids
    ax_l = fig.add_subplot(gs[0, 1])
    draw_s5_contour_and_axes(ax_l, s5_hull, tilt_rad, arm=0.78)
    for zname in DCVP_ORDER:
        sub = cdf[cdf["zone"] == zname]
        ax_l.scatter(sub["xp"], sub["yp"], s=14, c=DCVP_COLORS[zname], alpha=0.92, edgecolors="white", linewidths=0.25, zorder=4)
    ax_l.set_title("Astrocyte", fontsize=11, pad=4)
    ax_l.text(-0.08, 1.08, "L", transform=ax_l.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel M: 4 x 16 marker heatmap
    ax_m = fig.add_subplot(gs[0, 2])
    im = ax_m.imshow(mat_z, cmap=bwr_cmap, vmin=-2.0, vmax=2.0, aspect="auto", interpolation="nearest")
    ax_m.set_title("Astrocyte", fontsize=11, pad=4)
    ax_m.set_yticks(range(4))
    ax_m.set_yticklabels(DCVP_ORDER, fontsize=9.5)
    ax_m.set_xticks(range(len(found)))
    ax_m.set_xticklabels(found, rotation=90, fontsize=8.4, style="italic")
    ax_m.tick_params(length=0)
    for sp_n in ["top", "bottom", "left", "right"]:
        ax_m.spines[sp_n].set_visible(False)
    cb = fig.colorbar(im, ax=ax_m, fraction=0.04, pad=0.03, aspect=12)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_label("Scaled Exp. (Z)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8.0, length=2)
    ax_m.text(-0.14, 1.12, "M", transform=ax_m.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.04, right=0.93, top=0.88, bottom=0.38)
    fig.savefig(out_dir / "fig3klm.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_astro_nuclei": int(len(md)),
            "n_astro_zones": 4,
            "n_donors_aligned": int(cdf["donor"].nunique()),
            "n_astro_markers": len(found),
            "astro_marker_diagonal_frac": diag_frac,
            "cluster_counts": {z: int((zl == z).sum()) for z in DCVP_ORDER},
        },
    )


if __name__ == "__main__":
    main()
