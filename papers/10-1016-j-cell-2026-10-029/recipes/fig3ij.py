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
"""Figure 3I-J: 19-donor L-normalized aligned centroids and 4x20 zonal marker heatmaps for D1/D2 Striosome & D1D2 eSPN."""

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
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs
from _track2_utils import (
    DCVP_COLORS,
    DCVP_ORDER,
    cluster_4zones_unsupervised,
    draw_s5_contour_and_axes,
    extract_gene_lognorm_from_qs,
    get_d1_ref_axes_by_donor,
    project_centroids_to_s5_frame,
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
        False,
        [
            ("GLI3", "D"), ("ENSG00000227098", "D"), ("TBL1XR1-AS1", "D"), ("ENSG00000230552", "D"), ("LINC02882", "D"),
            ("CA10", "C"), ("LMNTD1", "C"), ("SAMD5", "C"), ("ENSG00000285971", "C"), ("LAMA3", "C"),
            ("CARTPT", "V"), ("PDE1A", "V"), ("TMEM132D", "V"), ("DCHS2", "V"), ("NDST4", "V"),
            ("ENSG00000240521", "P"), ("ENSG00000285557", "P"), ("RSPO3", "P"), ("NPFFR2", "P"), ("TESPA1", "P"),
        ],
    ),
]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3ij")

    hd1 = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    d1_obs = hd1.obs.copy()
    hd1.file.close()
    donor_frames, tilt_rad, s5_hull = get_d1_ref_axes_by_donor(d1_obs)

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
        cdf = project_centroids_to_s5_frame(md, zl, donor_frames, tilt_rad, DCVP_ORDER)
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
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.72], wspace=0.08, hspace=0.22)

    # Row 0: Panel I (3 L-normalized aligned centroid plots)
    for idx, (pop_name, *_rest) in enumerate(POP_SPECS):
        ax_i = fig.add_subplot(gs[0, idx])
        draw_s5_contour_and_axes(ax_i, s5_hull, tilt_rad)
        cdf = cent_dfs[pop_name]
        for zname in DCVP_ORDER:
            sub = cdf[cdf["zone"] == zname]
            ax_i.scatter(sub["xp"], sub["yp"], s=16, c=DCVP_COLORS[zname], alpha=0.92, edgecolors="white", linewidths=0.25, zorder=4)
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
