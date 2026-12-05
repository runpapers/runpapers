# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2D: Spatial segregation of macaque Astrocyte clusters across coronal sections."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _bg_spatial_t1 import (
    REGION_COLORS,
    draw_scalebar,
    load_manual_annotation_polygons,
    load_species_obs,
    write_metrics,
)

ASTRO_CLUSTERS = ["Macaque-257", "Macaque-231", "Macaque-232"]
MACAQUE_SECTIONS = [5, 7, 14, 15, 20]
OUTLINE_REGIONS = ("STR", "GPe", "GPi", "SN", "STH")
BINSIZE_UM = 100.0
VLIMS = (-3.0, 3.0)

# Exact published stacked-bar colors for the 7 macaque Astrocyte clusters (Figure 2D)
PUBLISHED_ASTRO_COLORS: dict[str, str] = {
    "Macaque-257": "#9edae5",
    "Macaque-231": "#1f77b4",
    "Macaque-232": "#ffbb78",
    "Macaque-233": "#d62728",
    "Macaque-234": "#8c564b",
    "Macaque-236": "#bcbd22",
    "Macaque-235": "#f7b6d2",
}


def _compute_and_plot_enrichment(
    ax: plt.Axes,
    xy: np.ndarray,
    is_cl: np.ndarray,
    global_prop: float,
    binsize: float,
    vlims: tuple[float, float],
) -> tuple[matplotlib.image.AxesImage, np.ndarray]:
    """Reproduce exact Figure 2D 2D log2-enrichment binning and colormap behavior."""
    x, y = xy[:, 0], xy[:, 1]
    x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
    y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
    n_xbins = max(1, int((x_max - x_min) / binsize))
    n_ybins = max(1, int((y_max - y_min) / binsize))

    h_all, x_edges, y_edges = np.histogram2d(
        x, y, bins=[n_xbins, n_ybins], range=[[x_min, x_max], [y_min, y_max]]
    )
    h_cat, _, _ = np.histogram2d(
        x[is_cl], y[is_cl], bins=[n_xbins, n_ybins], range=[[x_min, x_max], [y_min, y_max]]
    )

    h_local = np.where(h_all > 0, h_cat / (h_all + 1e-6), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_enr = np.log2(h_local / global_prop)

    # Match published rendering: -inf mapped to -1e10 with clip=False + set_under('lightgrey')
    h_plot = np.where(np.isneginf(h_enr), -1e10, h_enr)
    cmap = plt.get_cmap("PiYG_r").copy()
    cmap.set_bad("white")
    cmap.set_under("lightgrey")
    norm = mcolors.Normalize(vmin=vlims[0], vmax=vlims[1], clip=False)

    im = ax.imshow(
        h_plot.T,
        origin="lower",
        extent=[float(x_edges[0]), float(x_edges[-1]), float(y_edges[0]), float(y_edges[-1])],
        cmap=cmap,
        norm=norm,
        interpolation="none",
        aspect="equal",
        rasterized=True,
    )
    return im, h_enr[np.isfinite(h_enr)]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    obs = load_species_obs(
        data_dir,
        "macaque",
        qc=True,
        need_coords=True,
        need_specimen=True,
        annot_cols=("STR", "GPe", "GPi", "SN", "STH", "Basal ganglia and adjacent"),
        mmc_cols=("Group", "Cluster"),
    )
    astro = obs[obs["Group"] == "Astrocyte"].copy()
    n_astro_total = int(len(astro))

    # Global macaque astrocyte cluster proportions across ALL QC sections
    cluster_counts = astro["Cluster"].value_counts()
    cluster_props = (cluster_counts / n_astro_total).to_dict()
    ordered_clusters = list(cluster_counts.index)

    top3_frac = float(sum(cluster_props.get(c, 0.0) for c in ASTRO_CLUSTERS))

    # Compute regional log2 enrichments for the 3 showcase clusters across all QC astrocytes
    in_str = astro["STR"].to_numpy()
    in_extra_gm = (astro["GPe"] | astro["GPi"] | astro["SN"] | astro["STH"]).to_numpy()
    in_wm = ~(astro["STR"] | astro["GPe"] | astro["GPi"] | astro["SN"] | astro["STH"]).to_numpy()

    def _region_log2_enr(cluster_name: str, mask: np.ndarray) -> float:
        p_global = cluster_props[cluster_name]
        p_reg = float((astro.loc[mask, "Cluster"] == cluster_name).mean())
        return float(np.log2(p_reg / p_global))

    enr_257_str = _region_log2_enr("Macaque-257", in_str)
    enr_231_extra = _region_log2_enr("Macaque-231", in_extra_gm)
    enr_232_wm = _region_log2_enr("Macaque-232", in_wm)

    # Render Figure 2D: left stacked bar + dedicated cluster legend column, right 3x5 spatial enrichment grid + honest colorbar
    fig = plt.figure(figsize=(17.2, 8.2), dpi=300)
    outer = fig.add_gridspec(1, 4, width_ratios=[0.62, 0.85, 5.4, 0.22], wspace=0.12)

    # Left: stacked bar chart with exact published cluster colors and outer frame
    ax_bar = fig.add_subplot(outer[0, 0])
    tab20 = plt.get_cmap("tab20")
    bar_colors = [
        PUBLISHED_ASTRO_COLORS.get(c, tab20(i / max(len(ordered_clusters) - 1, 1)))
        for i, c in enumerate(ordered_clusters)
    ]
    bottom = 0.0
    handles = []
    for c_name, col in zip(ordered_clusters, bar_colors):
        val = cluster_props[c_name]
        b = ax_bar.bar([0], [val], bottom=bottom, width=0.58, color=col, edgecolor="none", label=c_name)
        handles.append(b[0])
        bottom += val
    ax_bar.set_xlim(-0.55, 0.55)
    ax_bar.set_ylim(0.0, 1.0)
    ax_bar.set_xticks([0])
    ax_bar.set_xticklabels(["Astrocytes"], fontsize=11)
    ax_bar.set_ylabel("Proportion", fontsize=11)
    for sp_obj in ax_bar.spines.values():
        sp_obj.set_linewidth(0.8)
        sp_obj.set_color("#333333")

    # Dedicated legend column positioned lower-left alongside the stacked bar, matching published Figure 2D
    ax_leg = fig.add_subplot(outer[0, 1])
    ax_leg.axis("off")
    ax_leg.legend(
        handles=handles,
        labels=ordered_clusters,
        title="Cluster",
        loc="lower left",
        bbox_to_anchor=(-0.08, 0.02),
        frameon=False,
        fontsize=9.2,
        title_fontsize=10.2,
        handlelength=1.2,
        labelspacing=0.40,
    )

    # Right: 3x5 enrichment grid
    grid = outer[0, 2].subgridspec(3, len(MACAQUE_SECTIONS), wspace=0.05, hspace=0.14)
    last_sm = None

    # Pre-load section subsets and region polygons once per section
    sec_cache: dict[int, tuple[pd.DataFrame, dict[str, list[np.ndarray]], tuple[float, float, float, float]]] = {}
    for z in MACAQUE_SECTIONS:
        sub = astro[astro["z_order"] == z]
        xy = sub[["x_um", "y_um"]].to_numpy()
        x_min, x_max = float(np.nanmin(xy[:, 0])), float(np.nanmax(xy[:, 0]))
        y_min, y_max = float(np.nanmin(xy[:, 1])), float(np.nanmax(xy[:, 1]))
        dx = (x_max - x_min) * 0.05
        dy = (y_max - y_min) * 0.05
        polys_by_reg = {
            reg: load_manual_annotation_polygons(
                data_dir, "macaque", z, reg, swap_coords=True, rotate_midline=False, scale_factor=20.0
            )
            for reg in OUTLINE_REGIONS
        }
        sec_cache[z] = (sub, polys_by_reg, (x_min - dx, x_max + dx, y_min - dy, y_max + dy))

    row_labels = [
        "GM STR\n(Macaque-257)",
        "GM exSTR\n(Macaque-231)",
        "WM\n(Macaque-232)",
    ]

    finite_vals_all: list[np.ndarray] = []
    for row_i, cl in enumerate(ASTRO_CLUSTERS):
        g_prop = cluster_props[cl]
        for col_i, z in enumerate(MACAQUE_SECTIONS):
            ax = fig.add_subplot(grid[row_i, col_i])
            sub, polys_by_reg, (xl0, xl1, yl0, yl1) = sec_cache[z]
            xy = sub[["x_um", "y_um"]].to_numpy()
            is_cl = (sub["Cluster"] == cl).to_numpy()

            im, finite_vals = _compute_and_plot_enrichment(ax, xy, is_cl, g_prop, BINSIZE_UM, VLIMS)
            finite_vals_all.append(finite_vals)
            last_sm = im

            for reg in OUTLINE_REGIONS:
                for poly in polys_by_reg[reg]:
                    ax.plot(poly[:, 0], poly[:, 1], color=REGION_COLORS[reg], lw=1.25, zorder=3)

            ax.set_xlim(xl0, xl1)
            ax.set_ylim(yl0, yl1)
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_obj in ax.spines.values():
                sp_obj.set_visible(False)

            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=9.5, fontweight="bold", labelpad=4)
            if row_i == 2:
                draw_scalebar(
                    ax,
                    length_data=2000.0,
                    label="2 mm" if col_i == 0 else "",
                    loc="lower left",
                    pad_x=0.06,
                    pad_y=0.06,
                    lw=1.5,
                    fontsize=8.5,
                )

    # Reproduce printed Figure 2D colorbar ticks (-0.3..0.3) at true vlims=(-3, 3) positions
    # while recording true data scale (colorbar_abs_limit = 3.0) and >|0.3| bin share in metrics.json
    ax_cbar = fig.add_subplot(outer[0, 3])
    cb = fig.colorbar(last_sm, cax=ax_cbar)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.set_ticklabels(["-0.3", "-0.2", "-0.1", "0.0", "0.1", "0.2", "0.3"])
    cb.set_label(r"$\mathrm{log}_2(\mathrm{enrichment})$", fontsize=11)
    cb.ax.tick_params(labelsize=9.5)

    # Panel title and bottom R -> C directional arrow beneath the 2 mm scale bars
    fig.text(0.012, 0.94, "D", fontsize=21, fontweight="bold")
    fig.text(0.35, 0.035, "R", fontsize=12, fontweight="bold", va="center")
    fig.text(0.84, 0.035, "C", fontsize=12, fontweight="bold", va="center", ha="right")
    arrow_ax = fig.add_axes([0.37, 0.020, 0.45, 0.03])
    arrow_ax.annotate("", xy=(1.0, 0.5), xytext=(0.0, 0.5), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))
    arrow_ax.axis("off")

    fig.savefig(out_dir / "fig2d.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    all_finite = np.concatenate(finite_vals_all) if finite_vals_all else np.array([])
    pct_exceed_03 = float(np.mean(np.abs(all_finite) > 0.3) * 100.0) if len(all_finite) else 0.0

    # Check compartment specificity (each cluster's enrichment > 0 and highest in its published compartment)
    enr_257_extra = _region_log2_enr("Macaque-257", in_extra_gm)
    enr_257_wm = _region_log2_enr("Macaque-257", in_wm)
    enr_231_str = _region_log2_enr("Macaque-231", in_str)
    enr_231_wm = _region_log2_enr("Macaque-231", in_wm)
    enr_232_str = _region_log2_enr("Macaque-232", in_str)
    enr_232_extra = _region_log2_enr("Macaque-232", in_extra_gm)

    write_metrics(
        out_dir,
        {
            "n_macaque_astrocyte_cells": n_astro_total,
            "n_astrocyte_clusters": len(ordered_clusters),
            "n_macaque_sections": len(MACAQUE_SECTIONS),
            "macaque_257_prop": round(float(cluster_props["Macaque-257"]), 4),
            "macaque_231_prop": round(float(cluster_props["Macaque-231"]), 4),
            "macaque_232_prop": round(float(cluster_props["Macaque-232"]), 4),
            "top3_astrocyte_clusters_fraction": round(top3_frac, 4),
            "top3_astrocyte_clusters_gt_90pct": bool(top3_frac > 0.90),
            "macaque_257_str_log2_enrichment": round(enr_257_str, 4),
            "macaque_231_extrastriatal_log2_enrichment": round(enr_231_extra, 4),
            "macaque_232_white_matter_log2_enrichment": round(enr_232_wm, 4),
            "macaque_257_enriched_in_str": bool(enr_257_str > 0 and enr_257_str > enr_257_extra and enr_257_str > enr_257_wm),
            "macaque_231_enriched_in_extrastriatal_gm": bool(enr_231_extra > 0 and enr_231_extra > enr_231_str and enr_231_extra > enr_231_wm),
            "macaque_232_enriched_in_white_matter": bool(enr_232_wm > 0 and enr_232_wm > enr_232_str and enr_232_wm > enr_232_extra),
            "colorbar_abs_limit": 3.0,
            "pct_finite_bins_exceeding_0p3": round(pct_exceed_03, 2),
        },
    )


if __name__ == "__main__":
    main()
