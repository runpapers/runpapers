# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 6A-B: subthalamic nucleus montages, dominant clusters, and 80% KDE contours."""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from _bg_spatial_t3 import (
    GROUP_COLORS,
    SPECIES_ORDER,
    SPECIES_TITLE,
    compute_kde_80_contour,
    compute_sth_axes,
    draw_scalebar,
    get_paths,
    load_hemisphere_outline,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

STH_PLANES = {
    "marmoset": [29, 30, 31, 32],
    "macaque": [18, 19, 20, 21, 22],
    "human": [14, 15],
}

STH_CLUSTERS = {
    "marmoset": [
        ("Marmoset-1469", "#a6d96a"),
        ("Marmoset-1470", "#1b7837"),
    ],
    "macaque": [
        ("Macaque-473", "#d6524c"),
        ("Macaque-474", "#b8e1ee"),
        ("Macaque-471", "#4a64a8"),
    ],
    "human": [
        ("Human-395", "#7b1f7b"),
        ("Human-549", "#df9ed0"),
    ],
}


def _draw_6a_montage(
    fig: plt.Figure,
    bbox,
    obs: object,
    data_dir,
    species: str,
    planes: list[int],
) -> None:
    invert_y = species != "marmoset"
    n = len(planes)
    # Compute shared species frame across all QC neuronal planes centered by each plane's
    # hemisphere/slab outline.mean(axis=0) + species zoom_radius (matching plot_section_montage).
    zoom_radius_um = {"marmoset": 3000.0, "macaque": 10000.0, "human": 20000.0}[species]
    neurons = obs[obs["Neighborhood"] != "Nonneuron"]
    all_pts = []
    for _, sub_z in neurons.groupby("z_order", sort=False):
        sec_key_z = str(sub_z["brain_section_barcode"].iloc[0]) if species == "marmoset" else str(sub_z["brain_slab_label"].iloc[0])
        out_z = load_hemisphere_outline(data_dir, species, sec_key_z)
        c_z = out_z.mean(axis=0) if out_z is not None else sub_z[["x_um", "y_um"]].to_numpy().mean(axis=0)
        all_pts.append(sub_z[["x_um", "y_um"]].to_numpy() - c_z)

    sec_cache = []
    for z in planes:
        sub = neurons[neurons["z_order"] == z]
        sec_key = str(sub["brain_section_barcode"].iloc[0]) if species == "marmoset" else str(sub["brain_slab_label"].iloc[0])
        outline = load_hemisphere_outline(data_dir, species, sec_key)
        center = outline.mean(axis=0) if outline is not None else sub[["x_um", "y_um"]].to_numpy().mean(axis=0)
        out_c = (outline - center) if outline is not None else None
        xy = sub[["x_um", "y_um"]].to_numpy() - center
        is_sth = (sub["Group"] == "STH PVALB-PITX2 Glut").to_numpy()
        sec_cache.append((z, xy, is_sth, out_c))

    stacked = np.vstack(all_pts)
    x0 = float(stacked[:, 0].min()) - zoom_radius_um
    x1 = float(stacked[:, 0].max()) + zoom_radius_um
    y0 = float(stacked[:, 1].min()) - zoom_radius_um
    y1 = float(stacked[:, 1].max()) + zoom_radius_um
    span = max(x1 - x0, y1 - y0)
    cx_box = 0.5 * (x0 + x1)
    cy_box = 0.5 * (y0 + y1)
    half = 0.5 * span
    xlim = (cx_box - half, cx_box + half)
    ylim = (cy_box + half, cy_box - half) if invert_y else (cy_box - half, cy_box + half)

    # Place staggered overlapping square coronal frames inside bbox (matching Figure 6A)
    w_tot = bbox.width
    h_tot = bbox.height
    stagger_y = h_tot * (0.12 if n == 2 else 0.045)
    panel_h = h_tot - stagger_y * max(n - 1, 1)
    fig_w, fig_h = fig.get_size_inches()
    panel_w_sq = panel_h * (fig_h / fig_w)
    if n == 2:
        overlap = panel_w_sq * 0.22
        panel_w = panel_w_sq
    else:
        overlap = 0.012
        panel_w = min(panel_w_sq, (w_tot + overlap * (n - 1)) / n)

    # Draw right-to-left so rostral sections sit cleanly in front like Figure 6A
    axes_list = []
    for i in range(n - 1, -1, -1):
        left = bbox.x0 + i * (panel_w - overlap)
        bottom = bbox.y0 + i * stagger_y
        ax = fig.add_axes([left, bottom, panel_w, panel_h], zorder=n - i)
        z, xy, is_sth, out_c = sec_cache[i]
        bg = xy[~is_sth]
        if len(bg) > 12000:
            bg = bg[:: max(1, len(bg) // 12000)]
        ax.scatter(bg[:, 0], bg[:, 1], c="#d4d4d4", s=0.18, alpha=0.55, linewidths=0, rasterized=True)
        fg = xy[is_sth]
        ax.scatter(
            fg[:, 0],
            fg[:, 1],
            c=GROUP_COLORS["STH PVALB-PITX2 Glut"],
            s=1.2,
            alpha=0.95,
            linewidths=0,
            rasterized=True,
        )
        if out_c is not None:
            ax.plot(out_c[:, 0], out_c[:, 1], color="#7a7a7a", linewidth=0.75)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_side in ax.spines.values():
            sp_side.set_linewidth(0.65)
            sp_side.set_edgecolor("#333333")
        axes_list.append((i, ax))

    # Add 1 cm scale bar on the first (rostral-most) panel
    first_ax = dict(axes_list)[0]
    draw_scalebar(
        first_ax,
        10000.0,
        "1 cm",
        loc="lower left",
        pad_frac=(0.08, 0.14),
        lw=1.2,
        fontsize=6.5,
    )


def _draw_6b_species_strip(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    obs: object,
    species: str,
    planes: list[int],
    clusters: list[tuple[str, str]],
) -> None:
    invert_y = species != "marmoset"
    sth_all = obs[(obs["Group"] == "STH PVALB-PITX2 Glut") & (obs["STH"]) & (obs["z_order"].isin(planes))]

    # Shared bounding box across sections for equal physical scale
    spans_x, spans_y = [], []
    centers = {}
    for z in planes:
        sub = sth_all[sth_all["z_order"] == z]
        x = sub["x_um"].to_numpy()
        y = sub["y_um"].to_numpy()
        spans_x.append(float(x.max() - x.min()))
        spans_y.append(float(y.max() - y.min()))
        centers[z] = (float(0.5 * (x.min() + x.max())), float(0.5 * (y.min() + y.max())))

    pad_x = max(spans_x) * 0.25
    pad_y = max(spans_y) * 0.30
    half_x = 0.5 * max(spans_x) + pad_x
    half_y = 0.5 * max(spans_y) + pad_y
    step_x = 2.0 * half_x * 0.92

    cl_dict = dict(clusters)
    for idx, z in enumerate(planes):
        cx, cy = centers[z]
        x_off = idx * step_x

        # Local background non-STH cells within zoomed box
        sec_all = obs[obs["z_order"] == z]
        in_box = (
            (sec_all["x_um"] >= cx - half_x)
            & (sec_all["x_um"] <= cx + half_x)
            & (sec_all["y_um"] >= cy - half_y)
            & (sec_all["y_um"] <= cy + half_y)
        )
        loc_all = sec_all[in_box]
        is_sth_dom = (loc_all["Group"] == "STH PVALB-PITX2 Glut") & loc_all["STH"] & loc_all["Cluster"].isin(cl_dict)
        bg = loc_all[~is_sth_dom]
        bg_x = bg["x_um"].to_numpy() - cx + x_off
        bg_y = bg["y_um"].to_numpy() - cy
        if len(bg_x) > 4000:
            bg_x = bg_x[:: max(1, len(bg_x) // 4000)]
            bg_y = bg_y[:: max(1, len(bg_y) // 4000)]

        for ax in (ax_top, ax_bot):
            ax.scatter(bg_x, bg_y, c="#dcdcdc", s=0.45, alpha=0.55, linewidths=0, rasterized=True)

        # Top and bottom rows: deterministically interleaved scatter of dominant clusters
        sub_sth = loc_all[is_sth_dom]
        if len(sub_sth) > 0:
            sx_all = sub_sth["x_um"].to_numpy() - cx + x_off
            sy_all = sub_sth["y_um"].to_numpy() - cy
            cols_all = np.array([cl_dict[c] for c in sub_sth["Cluster"].astype(str)], dtype=object)
            perm = np.random.default_rng(0).permutation(len(sub_sth))
            s_top = 1.35 if species == "human" else 1.85
            ax_top.scatter(sx_all[perm], sy_all[perm], c=cols_all[perm], s=s_top, alpha=0.92, linewidths=0, rasterized=True)
            ax_bot.scatter(sx_all[perm], sy_all[perm], c=cols_all[perm], s=0.85, alpha=0.55, linewidths=0, rasterized=True)

        for cname, col in clusters:
            m = (sub_sth["Cluster"] == cname).to_numpy()
            if not m.any():
                continue
            sx = sub_sth["x_um"].to_numpy()[m] - cx + x_off
            sy = sub_sth["y_um"].to_numpy()[m] - cy

            # Bottom row: 80% 2D Gaussian KDE contour
            kde_res = compute_kde_80_contour(sx, sy)
            if kde_res is not None:
                gx, gy, zz, thresh = kde_res
                zmax = float(zz.max())
                if zmax > thresh:
                    ax_bot.contourf(gx, gy, zz, levels=[thresh, zmax * 1.05], colors=[col], alpha=0.32, zorder=3)
                    ax_bot.contour(gx, gy, zz, levels=[thresh], colors=[col], linewidths=1.1, zorder=4)

        label_y = -half_y * 0.80 if invert_y else half_y * 0.80
        for ax in (ax_top, ax_bot):
            ax.text(x_off - half_x * 0.48, label_y, f"z{z}", fontsize=8.0, ha="left", va="top" if invert_y else "bottom")

    x_lo = -half_x * 1.05
    x_hi = (len(planes) - 1) * step_x + half_x * 1.05
    for ax in (ax_top, ax_bot):
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim((half_y, -half_y) if invert_y else (-half_y, half_y))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_side in ax.spines.values():
            sp_side.set_linewidth(0.75)
            sp_side.set_edgecolor("#333333")
        draw_scalebar(
            ax,
            1000.0,
            "",
            loc="lower left" if species != "human" else "lower right",
            pad_frac=(0.12 if species == "marmoset" else 0.14, 0.08),
            lw=3.0,
        )

    if species == "marmoset":
        # Add D/L compass arrow in bottom-left matching Figure 6B
        ax_top.annotate(
            "",
            xy=(0.025, 0.34),
            xytext=(0.025, 0.08),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "black"},
        )
        ax_top.annotate(
            "",
            xy=(0.085, 0.08),
            xytext=(0.025, 0.08),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "black"},
        )
        ax_top.text(0.025, 0.36, "D", transform=ax_top.transAxes, ha="center", va="bottom", fontsize=7.5)
        ax_top.text(0.095, 0.08, "L", transform=ax_top.transAxes, ha="left", va="center", fontsize=7.5)


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    obs_by_sp = {sp: load_species_obs(data_dir, sp, need_annot=True) for sp in SPECIES_ORDER}

    fig = plt.figure(figsize=(13.2, 4.9), dpi=220)
    # Top row placeholders for 6A montages + legend
    gs_top = gridspec.GridSpec(
        1, 4, figure=fig, left=0.04, right=0.98, top=0.95, bottom=0.67, width_ratios=[1.15, 1.45, 0.72, 0.65], wspace=0.14
    )
    for idx, sp in enumerate(SPECIES_ORDER):
        holder = fig.add_subplot(gs_top[0, idx])
        bbox = holder.get_position()
        holder.remove()
        _draw_6a_montage(fig, bbox, obs_by_sp[sp], data_dir, sp, STH_PLANES[sp])

    fig.text(0.01, 0.95, "A", fontsize=12, fontweight="bold", va="top")

    ax_leg_a = fig.add_subplot(gs_top[0, 3])
    ax_leg_a.axis("off")
    handles_a = [
        Line2D([0], [0], marker="o", linestyle="", markersize=6.5, markerfacecolor=GROUP_COLORS["STH PVALB-PITX2 Glut"], markeredgecolor="none", label="STH PVALB-\nPITX2 Glut"),
        Line2D([0], [0], marker="o", linestyle="", markersize=6.5, markerfacecolor="#d4d4d4", markeredgecolor="none", label="Other neurons"),
    ]
    ax_leg_a.legend(handles=handles_a, title="Group", title_fontsize=8.5, loc="center left", frameon=False, fontsize=8.0)

    # Bottom rows for 6B (scatter + 80% KDE contours)
    gs_bot = gridspec.GridSpec(
        2, 3, figure=fig, left=0.03, right=0.98, top=0.58, bottom=0.10, width_ratios=[1.25, 1.55, 0.62], wspace=0.06, hspace=0.10
    )
    fig.text(0.01, 0.63, "B", fontsize=12, fontweight="bold", va="top")

    cluster_major_means = {}
    cohen_d = {}
    plane_counts = {}

    for idx, sp in enumerate(SPECIES_ORDER):
        ax_top = fig.add_subplot(gs_bot[0, idx])
        ax_bot = fig.add_subplot(gs_bot[1, idx])
        planes = STH_PLANES[sp]
        _draw_6b_species_strip(ax_top, ax_bot, obs_by_sp[sp], sp, planes, STH_CLUSTERS[sp])
        ax_top.set_title(SPECIES_TITLE[sp], fontsize=9.0, fontweight="bold", loc="left", pad=6)

        # Compute quantitative VM-to-DL major-axis cluster positions and overlap
        sth = obs_by_sp[sp]
        sth = sth[(sth["Group"] == "STH PVALB-PITX2 Glut") & (sth["STH"]) & (sth["z_order"].isin(planes))].copy()
        plane_counts[sp] = int(sth["z_order"].nunique())
        maj, _ = compute_sth_axes(sth, sp)
        sth["maj"] = maj

        sp_means = {}
        for cname, _ in STH_CLUSTERS[sp]:
            vals = sth.loc[sth["Cluster"] == cname, "maj"].to_numpy()
            sp_means[cname] = float(vals.mean())
        cluster_major_means[sp] = sp_means

        # Standardized VM-to-DL separation (Cohen's d) between the two dominant clusters
        dom_pair = {
            "marmoset": ("Marmoset-1469", "Marmoset-1470"),
            "macaque": ("Macaque-474", "Macaque-471"),
            "human": ("Human-395", "Human-549"),
        }[sp]
        v1 = sth.loc[sth["Cluster"] == dom_pair[0], "maj"].to_numpy()
        v2 = sth.loc[sth["Cluster"] == dom_pair[1], "maj"].to_numpy()
        pooled_sd = float(np.sqrt(0.5 * (np.var(v1, ddof=1) + np.var(v2, ddof=1))))
        cohen_d[sp] = float((v2.mean() - v1.mean()) / pooled_sd)

    # Bottom cluster legends aligned under each species column
    leg_positions = [(0.03, 0.34, "marmoset"), (0.37, 0.42, "macaque"), (0.79, 0.20, "human")]
    for x0, w, sp in leg_positions:
        lax = fig.add_axes([x0, 0.01, w, 0.07])
        lax.axis("off")
        hs = [
            Line2D([0], [0], marker="o", linestyle="", markersize=6.0, markerfacecolor=col, markeredgecolor="none", label=cname)
            for cname, col in STH_CLUSTERS[sp]
        ]
        lax.legend(handles=hs, loc="center", frameon=False, ncol=len(hs), fontsize=8.0, handletextpad=0.3, columnspacing=0.9)

    fig.savefig(out_dir / "fig6ab.png", dpi=220)
    plt.close(fig)

    vm_dl_ok = (
        cluster_major_means["marmoset"]["Marmoset-1469"] < cluster_major_means["marmoset"]["Marmoset-1470"]
        and cluster_major_means["macaque"]["Macaque-473"] < cluster_major_means["macaque"]["Macaque-474"] < cluster_major_means["macaque"]["Macaque-471"]
        and cluster_major_means["human"]["Human-395"] < cluster_major_means["human"]["Human-549"]
    )
    hum_overlap_ok = cohen_d["human"] < cohen_d["marmoset"] and cohen_d["human"] < cohen_d["macaque"]

    metrics = {
        "marmoset_sth_planes": plane_counts["marmoset"],
        "macaque_sth_planes": plane_counts["macaque"],
        "human_sth_planes": plane_counts["human"],
        "vm_dl_cluster_order_conserved": bool(vm_dl_ok),
        "human_greater_overlap_than_nhp": bool(hum_overlap_ok),
        "dominant_cluster_cohen_d": cohen_d,
        "cluster_major_axis_means_um": cluster_major_means,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
