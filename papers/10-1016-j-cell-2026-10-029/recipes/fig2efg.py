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
"""Figure 2E-G: Aligned zone centroids, 17-gene discrete marker heatmap, and spatial maps."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    ZONE_COLORS,
    add_corner_arrows,
    align_donor_d1_axes,
    get_data_dir,
    get_expr_cmap,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    stream_h5ad_log1p_genes,
)

MARKERS_2F: list[tuple[str, int]] = [
    ("WLS", 1),
    ("KEL", 1),
    ("STRIT1", 1),
    ("LINC00958", 1),
    ("ENSG00000259255", 2),
    ("ENSG00000258426", 2),
    ("HTR2A", 3),
    ("AMIGO2", 3),
    ("ENSG00000258181", 3),
    ("ENSG00000287925", 4),
    ("TIMP2", 4),
    ("COL21A1", 4),
    ("BAIAP3", 4),
    ("SLC5A8", 5),
    ("ENSG00000287922", 5),
    ("RXFP2", 6),  # Note: block 5-6 in Table S2; listed in Z6 group in Fig 2F
    ("LINC02045", 6),
]

SPATIAL_2G: list[str] = [
    "KEL", "ENSG00000259255", "HTR2A",
    "TIMP2", "RXFP2", "LINC02045",
]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig2efg")

    genes_needed = [g for g, _ in MARKERS_2F]
    obs, expr, found_genes, _ = stream_h5ad_log1p_genes(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad",
        genes_needed,
    )
    assert found_genes == genes_needed, f"Missing markers: {set(genes_needed) - set(found_genes)}"
    obs["z"] = obs["D1_Matrix_Zone"].astype(int)
    sp_mask = obs["Spatially_Placed"].astype(bool).to_numpy()

    # 1. Figure 2E: 19-donor k=10 outlier-filtered centroids tilted to donor s5's exact anatomical D-V angle (~60 deg)
    s5_df = obs[sp_mask & (obs["donor"].values == "s5")]
    s5_xy = s5_df[["x_position", "y_position"]].to_numpy(float)
    s5_z = s5_df["z"].to_numpy()
    s5_keep, _, _, _, _ = align_donor_d1_axes(s5_xy, s5_z)
    s5_c1 = s5_xy[s5_keep][s5_z[s5_keep] == 1].mean(axis=0)
    s5_c4 = s5_xy[s5_keep][s5_z[s5_keep] == 4].mean(axis=0)
    dv_tilt_rad = float(np.arctan2(s5_c1[1] - s5_c4[1], s5_c1[0] - s5_c4[0]))  # ~60.0 deg matching Fig 2B/2E
    cos_t, sin_t = float(np.cos(dv_tilt_rad)), float(np.sin(dv_tilt_rad))

    cent_rows = []
    for donor, grp in obs[sp_mask].groupby("donor", observed=False):
        xy = grp[["x_position", "y_position"]].to_numpy(float)
        z = grp["z"].to_numpy()
        _, _, _, cents, _ = align_donor_d1_axes(xy, z)
        for zv, (dv_c, cp_c) in cents.items():
            # -dv_c points from Z4 (ventral) toward Z1 (dorsal) along dv_tilt_rad (~60 deg);
            # +cp_c points +90 deg CCW (toward Z2 caudate, ~150 deg)
            xp = (-dv_c) * cos_t - cp_c * sin_t
            yp = (-dv_c) * sin_t + cp_c * cos_t
            cent_rows.append({"donor": donor, "zone": zv, "xp": xp, "yp": yp, "dv": dv_c, "cp": cp_c})
    cdf = pd.DataFrame(cent_rows)

    # 2. Figure 2F: Mean log-norm expression per zone (17 x 6), row-z-scored across 6 zones
    zones_all = obs["z"].to_numpy()
    mat_mean = np.zeros((len(genes_needed), 6), dtype=float)
    for zi in range(1, 7):
        mat_mean[:, zi - 1] = expr[zones_all == zi].mean(axis=0)
    row_mu = mat_mean.mean(axis=1, keepdims=True)
    row_sd = np.maximum(mat_mean.std(axis=1, ddof=1, keepdims=True), 1e-8)
    mat_z = (mat_mean - row_mu) / row_sd

    peak_zones = {g: int(np.argmax(mat_z[i]) + 1) for i, g in enumerate(genes_needed)}
    diag_hits = sum(
        1 for i, (g, exp_z) in enumerate(MARKERS_2F)
        if peak_zones[g] == exp_z or (g == "RXFP2" and peak_zones[g] in (5, 6))
    )

    # 3. Plot composite Figure 2E, 2F, 2G
    fig = plt.figure(figsize=(12.8, 4.8), dpi=250)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 0.80, 2.20], wspace=0.38)

    # Panel E
    ax_e = fig.add_subplot(gs[0, 0])
    # Dashed anatomical axis crosshairs tilted to exact donor s5 D-V (~60 deg) and perpendicular C-P (~150 deg)
    arm = 0.78
    ax_e.annotate("", xy=(arm * cos_t, arm * sin_t), xytext=(-arm * cos_t, -arm * sin_t),
                  arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.3, mutation_scale=10))
    ax_e.annotate("", xy=(-arm * sin_t, arm * cos_t), xytext=(arm * sin_t, -arm * cos_t),
                  arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.3, mutation_scale=10))
    # Subtle reference contour from donor s5's aligned convex hull in the exact same RMS-scaled frame
    from scipy.spatial import ConvexHull
    s5_k = s5_xy[s5_keep]
    s5_org = s5_k.mean(axis=0)
    s5_scale = max(float(np.sqrt(np.mean(np.sum((s5_k - s5_org) ** 2, axis=1)))) * 2.0, 1e-6)
    s5_pts_n = (s5_k - s5_org) / s5_scale
    hull = ConvexHull(s5_pts_n)
    hv = np.append(hull.vertices, hull.vertices[0])
    ax_e.plot(s5_pts_n[hv, 0], s5_pts_n[hv, 1], color="#CCCCCC", lw=1.2, zorder=1)
    for zv in range(1, 7):
        sub_c = cdf[cdf["zone"] == zv]
        ax_e.scatter(sub_c["xp"], sub_c["yp"], s=14, c=ZONE_COLORS[zv], alpha=0.9, edgecolors="white", linewidths=0.25, zorder=4)
    ax_e.set_xlim(-0.88, 0.88)
    ax_e.set_ylim(-0.92, 0.98)
    ax_e.set_aspect("equal")
    ax_e.axis("off")
    ax_e.text(-0.04, 1.04, "E", transform=ax_e.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel F: 17 x 6 heatmap
    ax_f = fig.add_subplot(gs[0, 1])
    im = ax_f.imshow(mat_z, cmap="RdBu_r", vmin=-2.3, vmax=2.3, aspect="auto", interpolation="nearest")
    ax_f.set_xticks(range(6))
    ax_f.set_xticklabels([str(z) for z in range(1, 7)], fontsize=9.5)
    ax_f.xaxis.tick_top()
    ax_f.xaxis.set_label_position("top")
    ax_f.set_xlabel("Zones", fontsize=10.5, labelpad=4)
    ax_f.set_yticks(range(len(genes_needed)))
    ax_f.set_yticklabels(genes_needed, fontsize=8.0, style="italic")
    ax_f.yaxis.tick_right()
    ax_f.tick_params(length=0)
    for sp_name in ["top", "bottom", "left", "right"]:
        ax_f.spines[sp_name].set_visible(False)
    cbar = fig.colorbar(im, ax=ax_f, orientation="horizontal", fraction=0.055, pad=0.05, aspect=14)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    cbar.ax.tick_params(labelsize=8, length=2)
    cbar.set_label("Scaled Expression (Z)", fontsize=8.5, labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    ax_f.text(-0.34, 1.12, "F", transform=ax_f.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel G: 2 x 3 spatial expression maps on donor s5
    gs_g = gs[0, 2].subgridspec(2, 3, wspace=0.22, hspace=0.14)
    s5_idx = np.where(sp_mask & (obs["donor"].values == "s5"))[0]
    x5 = obs["x_position"].to_numpy(float)[s5_idx]
    y5 = obs["y_position"].to_numpy(float)[s5_idx]
    expr_cmap = get_expr_cmap()
    g2col = {g: i for i, g in enumerate(genes_needed)}

    for idx, gene in enumerate(SPATIAL_2G):
        ax_g = fig.add_subplot(gs_g[idx // 3, idx % 3])
        vals = expr[s5_idx, g2col[gene]]
        zero = vals <= 0
        pos = ~zero
        ax_g.scatter(x5[zero], y5[zero], s=1.4, c="#D6D6D6", alpha=0.8, linewidths=0, rasterized=True)
        if np.any(pos):
            vmax = float(np.percentile(vals[pos], 99.0))
            vmax = max(vmax, 1e-3)
            order = np.argsort(vals[pos])
            sc = ax_g.scatter(
                x5[pos][order], y5[pos][order],
                s=2.2, c=vals[pos][order], cmap=expr_cmap, vmin=0.0, vmax=vmax,
                alpha=0.92, linewidths=0, rasterized=True,
            )
            cax = ax_g.inset_axes([0.96, 0.28, 0.06, 0.42])
            cb = fig.colorbar(sc, cax=cax)
            cb.set_ticks([0.0, vmax])
            cb.set_ticklabels(["0", "Max"])
            cb.ax.tick_params(labelsize=7.5, length=0)
            cb.outline.set_visible(False)
        ax_g.set_title(gene, fontsize=9.5, style="italic", pad=2)
        ax_g.set_aspect("equal")
        ax_g.axis("off")
        if idx == 0:
            ax_g.text(-0.18, 1.12, "G", transform=ax_g.transAxes, fontsize=14, fontweight="bold", va="top")
        if idx == 3:
            add_corner_arrows(ax_g, xlabel="M-L", ylabel="D-V", origin=(-0.05, 0.0), length=0.22, fontsize=7)

    fig.subplots_adjust(left=0.03, right=0.96, top=0.90, bottom=0.10)
    fig.savefig(out_dir / "fig2efg.png", dpi=250)
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "n_donors_aligned": int(cdf["donor"].nunique()),
            "n_heatmap_markers": len(genes_needed),
            "peak_zones_2f": peak_zones,
            "rxfp2_z5_z6_zscores": [round(float(mat_z[g2col["RXFP2"], 4]), 3), round(float(mat_z[g2col["RXFP2"], 5]), 3)],
            "rxfp2_peak_in_zones_5_or_6": bool(peak_zones["RXFP2"] in (5, 6)),
            "diagonal_marker_specificity_frac": round(diag_hits / len(MARKERS_2F), 4),
            "rxfp2_note": "In Table S2, RXFP2 is assigned to 2-zone discrete block 5-6 (log2FC=4.982, padj=4.54e-30); both heatmap Z5/Z6 values and spatial map 2G show strong co-enrichment in zones 5 and 6.",
        },
    )


if __name__ == "__main__":
    main()
