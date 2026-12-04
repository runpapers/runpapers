# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 7A: rostral-to-caudal globus pallidus coronal montages across primates."""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _bg_spatial_t3 import (
    ALL_GP_GROUPS,
    GROUP_COLORS,
    SPECIES_ORDER,
    SPECIES_TITLE,
    draw_scalebar,
    get_paths,
    load_hemisphere_outline,
    load_region_polygons,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

GP_PLANES = {
    "marmoset": [20, 21, 22, 23, 24, 25, 26, 27],
    "macaque": [14, 15, 18, 19, 20],
    "human": [10, 11, 12, 13],
}

LABELED_PLANES = {
    "marmoset": {22, 23, 25},
    "macaque": {15, 19},
    "human": {12},
}

# Dashed vertical divider positions (between section index k and k+1, 0-based)
DIVIDER_AFTER = {
    "marmoset": 0,  # between z20 and z21
    "macaque": 1,   # between z15 (CX.44) and z18 (CX.45)
    "human": 0,     # between z10 (CX.17) and z11 (CX.19)
}


def _plot_gp_row(
    fig: plt.Figure,
    outer_spec,
    obs: object,
    data_dir,
    species: str,
) -> None:
    planes = GP_PLANES[species]
    invert_y = species != "marmoset"
    n = len(planes)
    sub = gridspec.GridSpecFromSubplotSpec(1, n, subplot_spec=outer_spec, wspace=0.04)

    # Compute common bounding box around background neurons on these sections for equal physical scale
    axes = []
    centers = {}
    spans_x, spans_y = [], []
    for z in planes:
        bg = obs[(obs["z_order"] == z) & (obs["Neighborhood"] != "Nonneuron")]
        x = bg["x_um"].to_numpy()
        y = bg["y_um"].to_numpy()
        spans_x.append(float(x.max() - x.min()))
        spans_y.append(float(y.max() - y.min()))
        centers[z] = (float(0.5 * (x.min() + x.max())), float(0.5 * (y.min() + y.max())))
    half_x = 0.52 * max(spans_x)
    half_y = 0.52 * max(spans_y)

    for i, z in enumerate(planes):
        ax = fig.add_subplot(sub[0, i])
        axes.append(ax)
        cx, cy = centers[z]
        bg = obs[(obs["z_order"] == z) & (obs["Neighborhood"] != "Nonneuron")]
        gp = bg[bg["Group"].isin(ALL_GP_GROUPS) & (bg["GPe"] | bg["GPi"])]

        bg_xy = bg[["x_um", "y_um"]].to_numpy()
        if len(bg_xy) > 20000:
            bg_xy = bg_xy[:: max(1, len(bg_xy) // 20000)]
        ax.scatter(bg_xy[:, 0] - cx, bg_xy[:, 1] - cy, c="#dcdcdc", s=0.18, alpha=0.45, linewidths=0, rasterized=True)

        gp_cols = [GROUP_COLORS[g] for g in gp["Group"].astype(str)]
        ax.scatter(
            gp["x_um"].to_numpy() - cx,
            gp["y_um"].to_numpy() - cy,
            c=gp_cols,
            s=1.8 if species != "human" else 2.4,
            alpha=0.92,
            linewidths=0,
            rasterized=True,
        )

        sec_key = str(bg["brain_section_barcode"].iloc[0]) if species == "marmoset" else f"zpos-{z}"
        for poly in load_region_polygons(data_dir, species, sec_key, "GPi"):
            p_cl = np.vstack([poly, poly[0]])
            ax.plot(p_cl[:, 0] - cx, p_cl[:, 1] - cy, color="#1f8a2c", linewidth=0.75)
        for poly in load_region_polygons(data_dir, species, sec_key, "GPe"):
            p_cl = np.vstack([poly, poly[0]])
            ax.plot(p_cl[:, 0] - cx, p_cl[:, 1] - cy, color="#f2a21b", linewidth=0.75)

        ax.set_xlim(-half_x, half_x)
        ax.set_ylim((half_y, -half_y) if invert_y else (-half_y, half_y))
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        if z in LABELED_PLANES[species]:
            ax.text(0.5, 0.01, f"z{z}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)

        if i == 0:
            ax.text(0.04, 0.96, SPECIES_TITLE[species], transform=ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold")
            draw_scalebar(ax, 2000.0, "2 mm", loc="lower left", pad_frac=(0.14, 0.08), lw=1.2, fontsize=7.0)

        # Draw vertical dashed slab-break line after the specified section
        if i == DIVIDER_AFTER[species]:
            ax.plot([1.02, 1.02], [0.05, 0.95], transform=ax.transAxes, color="black", linestyle="--", linewidth=0.9, clip_on=False)

    # Outer bounding box around the species row
    p0 = axes[0].get_position()
    p1 = axes[-1].get_position()
    rect = plt.Rectangle(
        (p0.x0 - 0.005, min(p0.y0, p1.y0) - 0.03),
        (p1.x1 - p0.x0) + 0.010,
        max(p0.height, p1.height) + 0.04,
        fill=False,
        edgecolor="#333333",
        linewidth=0.75,
        transform=fig.transFigure,
        clip_on=False,
    )
    fig.patches.append(rect)


def _draw_marmoset_hemisphere_inset(fig: plt.Figure, bbox, obs: object, data_dir) -> None:
    planes = GP_PLANES["marmoset"]
    n = len(planes)
    w_tot = bbox.width
    h_tot = bbox.height * 0.62
    y_base = bbox.y0 + bbox.height * 0.24
    panel_w = w_tot / n

    for i, z in enumerate(planes):
        ax = fig.add_axes([bbox.x0 + i * panel_w, y_base, panel_w * 0.96, h_tot])
        sub = obs[(obs["z_order"] == z) & (obs["Neighborhood"] != "Nonneuron")]
        bc = str(sub["brain_section_barcode"].iloc[0])
        out = load_hemisphere_outline(data_dir, "marmoset", bc)
        center = out.mean(axis=0) if out is not None else sub[["x_um", "y_um"]].to_numpy().mean(axis=0)

        bg_xy = sub[["x_um", "y_um"]].to_numpy() - center
        if len(bg_xy) > 2500:
            bg_xy = bg_xy[:: max(1, len(bg_xy) // 2500)]
        ax.scatter(bg_xy[:, 0], bg_xy[:, 1], c="#d4d4d4", s=0.1, linewidths=0, rasterized=True)

        gp = sub[sub["Group"].isin(ALL_GP_GROUPS) & (sub["GPe"] | sub["GPi"])]
        gp_cols = [GROUP_COLORS[g] for g in gp["Group"].astype(str)]
        ax.scatter(gp["x_um"].to_numpy() - center[0], gp["y_um"].to_numpy() - center[1], c=gp_cols, s=0.5, linewidths=0, rasterized=True)

        if out is not None:
            oc = out - center
            ax.plot(oc[:, 0], oc[:, 1], color="#777777", linewidth=0.55)
        ax.set_xlim(-6500, 6500)
        ax.set_ylim(-6500, 6500)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_side in ax.spines.values():
            sp_side.set_linewidth(0.55)
            sp_side.set_edgecolor("#444444")
        if i == 0:
            ax.plot([1.02, 1.02], [-0.12, 1.12], transform=ax.transAxes, color="black", linestyle="--", linewidth=0.8, clip_on=False)

    # R -> C arrow below inset
    ax_arr = fig.add_axes([bbox.x0, bbox.y0, bbox.width, bbox.height * 0.22])
    ax_arr.axis("off")
    ax_arr.text(0.02, 0.5, "R", ha="left", va="center", fontsize=10, fontweight="bold")
    ax_arr.text(0.98, 0.5, "C", ha="right", va="center", fontsize=10, fontweight="bold")
    ax_arr.annotate("", xy=(0.90, 0.5), xytext=(0.10, 0.5), arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "black"})


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    obs_by_sp = {sp: load_species_obs(data_dir, sp, need_annot=True) for sp in SPECIES_ORDER}

    fig = plt.figure(figsize=(13.2, 3.8), dpi=220)
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.04, right=0.98, top=0.95, bottom=0.54, width_ratios=[3.6, 1.05], wspace=0.06)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.02, right=0.98, top=0.45, bottom=0.06, width_ratios=[1.52, 1.0], wspace=0.05)

    _plot_gp_row(fig, gs_top[0, 0], obs_by_sp["marmoset"], data_dir, "marmoset")
    _plot_gp_row(fig, gs_bot[0, 0], obs_by_sp["macaque"], data_dir, "macaque")
    _plot_gp_row(fig, gs_bot[0, 1], obs_by_sp["human"], data_dir, "human")

    # Right top box: GP Group legend + marmoset hemisphere inset
    right_sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[0, 1], height_ratios=[0.95, 1.05], hspace=0.08)
    ax_leg = fig.add_subplot(right_sub[0, 0])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=6.0, markerfacecolor=GROUP_COLORS[g], markeredgecolor="none", label=g)
        for g in ALL_GP_GROUPS
    ]
    ax_leg.legend(handles=handles, loc="center left", frameon=True, edgecolor="#bbbbbb", fontsize=7.5, handletextpad=0.4, labelspacing=0.25)

    inset_holder = fig.add_subplot(right_sub[1, 0])
    inset_bbox = inset_holder.get_position()
    inset_holder.remove()
    _draw_marmoset_hemisphere_inset(fig, inset_bbox, obs_by_sp["marmoset"], data_dir)

    fig.text(0.01, 0.96, "A", fontsize=12, fontweight="bold", va="top")
    fig.savefig(out_dir / "fig7a.png", dpi=220)
    plt.close(fig)

    # Quantitative metrics
    gp_counts = {}
    core_gt_shell = []
    shell_frac_by_z = {}
    for sp in SPECIES_ORDER:
        obs = obs_by_sp[sp]
        gpi = obs[(obs["GPi"] | obs["GPe"]) & obs["Group"].isin(["GPi Core GABA", "GPi Shell GABA-Glut"])]
        n_core = int((gpi["Group"] == "GPi Core GABA").sum())
        n_shell = int((gpi["Group"] == "GPi Shell GABA-Glut").sum())
        gp_counts[sp] = {"n_gpi_core": n_core, "n_gpi_shell": n_shell}
        core_gt_shell.append(n_core > n_shell)
        per_z = {}
        for z in GP_PLANES[sp]:
            sub = gpi[gpi["z_order"] == z]
            if len(sub) > 0:
                per_z[f"z{z}"] = float((sub["Group"] == "GPi Shell GABA-Glut").mean())
        shell_frac_by_z[sp] = per_z

    rostral_bias_ok = (
        shell_frac_by_z["marmoset"]["z21"] > shell_frac_by_z["marmoset"]["z25"]
        and shell_frac_by_z["macaque"]["z15"] > shell_frac_by_z["macaque"]["z19"]
    )

    metrics = {
        "marmoset_gp_sections": len(GP_PLANES["marmoset"]),
        "macaque_gp_sections": len(GP_PLANES["macaque"]),
        "human_gp_sections": len(GP_PLANES["human"]),
        "gpi_core_more_abundant_than_shell": bool(all(core_gt_shell)),
        "gpi_shell_rostral_bias_nhp": bool(rostral_bias_ok),
        "gpi_counts": gp_counts,
        "gpi_shell_fraction_by_z": shell_frac_by_z,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
