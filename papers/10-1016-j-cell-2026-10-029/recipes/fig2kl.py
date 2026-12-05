# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 2K-L: Spatial spline heatmap along D-V and C-P axes and 9 multi-zone maps."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    add_corner_arrows,
    add_scalebar,
    align_donor_d1_axes,
    get_data_dir,
    get_expr_cmap,
    get_out_dir,
    read_table_s2,
    save_metrics,
    setup_pub_style,
    stream_h5ad_log1p_genes,
)

SPATIAL_2L: list[str] = [
    "TESPA1", "ENSG00000251199", "DGKK",
    "GLI3", "S100Z", "CPNE8",
    "KIAA2012", "FAM163A", "ENSG00000237626",
]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig2kl")

    t2 = read_table_s2(data_dir)
    deg_genes = t2["gene"].astype(str).tolist()
    all_genes = list(dict.fromkeys(deg_genes + SPATIAL_2L))

    obs, expr, found_genes, _ = stream_h5ad_log1p_genes(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad",
        all_genes,
    )
    g2i = {g: i for i, g in enumerate(found_genes)}
    deg_idx = np.array([g2i[g] for g in deg_genes if g in g2i], dtype=np.int64)

    obs["z"] = obs["D1_Matrix_Zone"].astype(int)
    sp_mask = obs["Spatially_Placed"].astype(bool).to_numpy()

    # Align every donor onto DV (Z1=-0.5 dorsal -> Z4=+0.5 ventral) and CP (Z2>0 caudate, Z6<0 putamen)
    dv_all = np.full(len(obs), np.nan)
    cp_all = np.full(len(obs), np.nan)
    keep_all = np.zeros(len(obs), dtype=bool)
    for donor, grp in obs[sp_mask].groupby("donor", observed=False):
        idx = obs.index.get_indexer(grp.index)
        xy = grp[["x_position", "y_position"]].to_numpy(float)
        z = grp["z"].to_numpy()
        keep, dv, cp, _, _ = align_donor_d1_axes(xy, z)
        # Orient axis V -> D (left=ventral=-0.5, right=dorsal=+0.5) and P -> C (left=putamen=-0.5, right=caudate=+0.5)
        dv_all[idx] = -dv  # now V is negative, D is positive!
        cp_all[idx] = cp   # P is negative, C is positive!
        keep_all[idx] = keep

    valid = sp_mask & keep_all & np.isfinite(dv_all) & np.isfinite(cp_all)
    dv_v = dv_all[valid]
    cp_v = cp_all[valid]
    E_deg = expr[valid][:, deg_idx]

    n_bins = 45
    dv_edges = np.quantile(dv_v, np.linspace(0.01, 0.99, n_bins + 1))
    cp_edges = np.quantile(cp_v, np.linspace(0.01, 0.99, n_bins + 1))
    dv_bin = np.clip(np.digitize(dv_v, dv_edges) - 1, 0, n_bins - 1)
    cp_bin = np.clip(np.digitize(cp_v, cp_edges) - 1, 0, n_bins - 1)

    mat_dv = np.zeros((len(deg_idx), n_bins), dtype=float)
    mat_cp = np.zeros((len(deg_idx), n_bins), dtype=float)
    for b in range(n_bins):
        md = dv_bin == b
        mc = cp_bin == b
        if np.any(md):
            mat_dv[:, b] = E_deg[md].mean(axis=0)
        if np.any(mc):
            mat_cp[:, b] = E_deg[mc].mean(axis=0)

    # Lightly smooth along each spatial axis and row-z-score each axis independently (crisp bin structure matching 2K)
    mat_dv_s = gaussian_filter1d(mat_dv, sigma=0.45, axis=1, mode="nearest")
    mat_cp_s = gaussian_filter1d(mat_cp, sigma=0.45, axis=1, mode="nearest")

    mat_dv_z = (mat_dv_s - mat_dv_s.mean(axis=1, keepdims=True)) / np.maximum(mat_dv_s.std(axis=1, keepdims=True), 1e-8)
    mat_cp_z = (mat_cp_s - mat_cp_s.mean(axis=1, keepdims=True)) / np.maximum(mat_cp_s.std(axis=1, keepdims=True), 1e-8)

    # Order genes: Dorsal-enriched (right-peaking in V->D) on top, Ventral-enriched (left-peaking) on bottom,
    # sub-sorted by weighted center-of-mass along V->D!
    bin_coords = np.linspace(-1.0, 1.0, n_bins)
    dv_dir = (mat_dv_z @ bin_coords) / n_bins
    # Dorsal-high (dv_dir > 0) first, ordered by descending peak / CP gradient; Ventral-high below
    cp_dir = (mat_cp_z @ bin_coords) / n_bins
    is_ventral = dv_dir < 0
    order = np.lexsort((cp_dir, -dv_dir, is_ventral))
    mat_dv_z = mat_dv_z[order]
    mat_cp_z = mat_cp_z[order]

    # Plot composite Figure 2K-L
    fig = plt.figure(figsize=(11.2, 6.2), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.85], wspace=0.18)

    # Panel K: two side-by-side heatmaps (V<->D and P<->C)
    gs_k = gs[0, 0].subgridspec(1, 2, wspace=0.04)
    ax_kd = fig.add_subplot(gs_k[0, 0])
    ax_kc = fig.add_subplot(gs_k[0, 1])

    im1 = ax_kd.imshow(mat_dv_z, cmap="RdBu_r", vmin=-2.4, vmax=2.4, aspect="auto", interpolation="nearest")
    ax_kc.imshow(mat_cp_z, cmap="RdBu_r", vmin=-2.4, vmax=2.4, aspect="auto", interpolation="nearest")
    for ax in (ax_kd, ax_kc):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_n in ["top", "bottom", "left", "right"]:
            ax.spines[sp_n].set_visible(False)
    ax_kd.set_ylabel("Zonal DE Genes", fontsize=11, labelpad=6)
    ax_kd.text(0.0, -0.02, "V", transform=ax_kd.transAxes, ha="left", va="top", fontsize=10.5)
    ax_kd.text(1.0, -0.02, "D", transform=ax_kd.transAxes, ha="right", va="top", fontsize=10.5)
    ax_kd.annotate("", xy=(0.86, -0.038), xytext=(0.14, -0.038), xycoords="axes fraction",
                   arrowprops=dict(arrowstyle="<|-|>", color="black", lw=0.9, mutation_scale=7))

    ax_kc.text(0.0, -0.02, "P", transform=ax_kc.transAxes, ha="left", va="top", fontsize=10.5)
    ax_kc.text(1.0, -0.02, "C", transform=ax_kc.transAxes, ha="right", va="top", fontsize=10.5)
    ax_kc.annotate("", xy=(0.86, -0.038), xytext=(0.14, -0.038), xycoords="axes fraction",
                   arrowprops=dict(arrowstyle="<|-|>", color="black", lw=0.9, mutation_scale=7))

    cax = fig.add_axes([0.11, 0.055, 0.17, 0.022])
    cb = fig.colorbar(im1, cax=cax, orientation="horizontal")
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label("Scaled Expression", fontsize=8.5, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    ax_kd.text(-0.22, 1.04, "K", transform=ax_kd.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel L: 3 x 3 spatial expression maps on donor s5
    gs_l = gs[0, 1].subgridspec(3, 3, wspace=0.20, hspace=0.14)
    s5_idx = np.where(sp_mask & (obs["donor"].values == "s5"))[0]
    x5 = obs["x_position"].to_numpy(float)[s5_idx]
    y5 = obs["y_position"].to_numpy(float)[s5_idx]
    expr_cmap = get_expr_cmap()

    for idx, gene in enumerate(SPATIAL_2L):
        ax_l = fig.add_subplot(gs_l[idx // 3, idx % 3])
        vals = expr[s5_idx, g2i[gene]]
        zero = vals <= 0
        pos = ~zero
        ax_l.scatter(x5[zero], y5[zero], s=1.3, c="#D6D6D6", alpha=0.8, linewidths=0, rasterized=True)
        if np.any(pos):
            vmax = max(float(np.percentile(vals[pos], 99.0)), 1e-3)
            ord_p = np.argsort(vals[pos])
            sc = ax_l.scatter(
                x5[pos][ord_p], y5[pos][ord_p],
                s=2.0, c=vals[pos][ord_p], cmap=expr_cmap, vmin=0.0, vmax=vmax,
                alpha=0.92, linewidths=0, rasterized=True,
            )
            icax = ax_l.inset_axes([0.95, 0.25, 0.06, 0.45])
            cb_l = fig.colorbar(sc, cax=icax)
            cb_l.set_ticks([0.0, vmax])
            cb_l.set_ticklabels(["0", "Max"])
            cb_l.ax.tick_params(labelsize=7.5, length=0)
            cb_l.outline.set_visible(False)
        ax_l.set_title(gene, fontsize=9.5, style="italic", pad=2)
        ax_l.set_aspect("equal")
        ax_l.axis("off")
        if idx == 0:
            ax_l.text(-0.20, 1.12, "L", transform=ax_l.transAxes, fontsize=14, fontweight="bold", va="top")
        if idx == 6:
            add_corner_arrows(ax_l, xlabel="M-L", ylabel="D-V", origin=(-0.06, 0.0), length=0.22, fontsize=7)
        if idx == 8:
            add_scalebar(ax_l, 10000.0, "1 cm", loc=(0.48, -0.05), lw=1.8, fontsize=9)

    fig.subplots_adjust(left=0.05, right=0.96, top=0.93, bottom=0.14)
    fig.savefig(out_dir / "fig2kl.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_zonal_degs_heatmap": int(len(deg_idx)),
            "n_spatial_markers": len(SPATIAL_2L),
            "n_dorsal_enriched_degs": int(np.sum(~is_ventral)),
            "n_ventral_enriched_degs": int(np.sum(is_ventral)),
            "n_spatial_bins_per_axis": n_bins,
            "rep_donor_2l": "s5",
        },
    )


if __name__ == "__main__":
    main()
