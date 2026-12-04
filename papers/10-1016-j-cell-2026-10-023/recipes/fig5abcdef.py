# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 5A-F: rostral and caudal striatal PCg contours and cell-type insets."""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _bg_spatial_t3 import (
    FIG5_INSET_GROUPS,
    FIG5_SECTIONS,
    GROUP_COLORS,
    HUMAN_Z16_ROTATE_DEG,
    SPECIES_ORDER,
    SPECIES_TITLE,
    STRD_GROUPS,
    STRV_GROUPS,
    compute_spn_pcg_bundle,
    draw_scalebar,
    get_paths,
    rotate_xy_display,
    save_metrics,
    setup_mpl,
)


def _plot_inset(
    ax: plt.Axes,
    obs_sec,
    xlim_box: tuple[float, float],
    ylim_box: tuple[float, float],
    *,
    invert_y: bool,
    rotate_deg: float = 0.0,
    origin: tuple[float, float] | None = None,
    show_box: bool = True,
) -> None:
    x = obs_sec["x_spn"].to_numpy(dtype=np.float64)
    y = obs_sec["y_spn"].to_numpy(dtype=np.float64)
    if rotate_deg != 0.0 and origin is not None:
        x, y = rotate_xy_display(x, y, rotate_deg, origin, y_inverted=invert_y)

    highlight_names = {g for g, _ in FIG5_INSET_GROUPS}
    groups = obs_sec["Group"].astype(str).to_numpy()
    is_hi = np.isin(groups, list(highlight_names))

    # Subsample dense background for fast, crisp inset rendering
    bg_idx = np.flatnonzero(~is_hi)
    if len(bg_idx) > 25000:
        bg_idx = bg_idx[:: max(1, len(bg_idx) // 25000)]
    ax.scatter(x[bg_idx], y[bg_idx], c="#dcdcdc", s=0.15, alpha=0.55, linewidths=0, rasterized=True)

    hi_idx = np.flatnonzero(is_hi)
    if len(hi_idx) > 40000:
        hi_idx = hi_idx[:: max(1, len(hi_idx) // 40000)]
    hi_cols = [GROUP_COLORS[g] for g in groups[hi_idx]]
    ax.scatter(x[hi_idx], y[hi_idx], c=hi_cols, s=0.35, alpha=0.85, linewidths=0, rasterized=True)

    if show_box:
        bx = np.array([xlim_box[0], xlim_box[1], xlim_box[1], xlim_box[0], xlim_box[0]])
        by = np.array([ylim_box[0], ylim_box[0], ylim_box[1], ylim_box[1], ylim_box[0]])
        if rotate_deg != 0.0 and origin is not None:
            bx, by = rotate_xy_display(bx, by, rotate_deg, origin, y_inverted=invert_y)
        ax.plot(bx, by, color="#e6b800", linewidth=1.0, zorder=5)

    ax.set_aspect("equal")
    if invert_y:
        ax.invert_yaxis()
    ax.axis("off")


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    bundles = {sp: compute_spn_pcg_bundle(data_dir, sp) for sp in SPECIES_ORDER}

    fig = plt.figure(figsize=(12.2, 7.6), dpi=220)
    outer = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        width_ratios=[0.62, 1.0, 1.0, 1.0],
        height_ratios=[1.0, 0.14, 1.0],
        wspace=0.10,
        hspace=0.14,
    )

    # Left column: shared Group legend
    leg_ax = fig.add_subplot(outer[:, 0])
    leg_ax.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=5.5,
            markerfacecolor=GROUP_COLORS[g],
            markeredgecolor="none",
            label=short_label,
        )
        for g, short_label in FIG5_INSET_GROUPS
    ]
    leg_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=8.0, handletextpad=0.4)

    panel_labels = {
        ("rostral", "marmoset"): "A",
        ("rostral", "macaque"): "B",
        ("rostral", "human"): "C",
        ("caudal", "marmoset"): "D",
        ("caudal", "macaque"): "E",
        ("caudal", "human"): "F",
    }

    strv_lower_flags = []
    section_stats = {}

    for col_idx, sp in enumerate(SPECIES_ORDER, start=1):
        b = bundles[sp]
        spn = b["spn"]
        obs_all = b["obs_all"]
        levels = b["levels"]
        norm = b["norm"]
        invert_y = sp != "marmoset"

        for row_name, row_idx in (("rostral", 0), ("caudal", 2)):
            p = FIG5_SECTIONS[row_name][sp]
            # Figure 5E displays the complete 4-block macaque caudal section (z=15, posterior_alt)
            z = 15 if (sp == "macaque" and row_name == "caudal") else p["z"]
            gx, gy, z_grid = b["grids"][z]
            obs_sec = obs_all[obs_all["z_order"] == z]
            spn_sec = spn[spn["z_order"] == z]

            mean_strd = float(spn_sec.loc[spn_sec["Group"].isin(STRD_GROUPS), "PCg"].mean())
            mean_strv = float(spn_sec.loc[spn_sec["Group"].isin(STRV_GROUPS), "PCg"].mean())
            strv_lower_flags.append(mean_strv < mean_strd)
            section_stats[f"{sp}_{row_name}_z{z}"] = {
                "n_spn": int(len(spn_sec)),
                "mean_pcg_strd": mean_strd,
                "mean_pcg_strv": mean_strv,
            }

            sub = gridspec.GridSpecFromSubplotSpec(
                1, 2, subplot_spec=outer[row_idx, col_idx], width_ratios=[0.42, 1.0], wspace=0.02
            )
            ax_in = fig.add_subplot(sub[0, 0])
            ax_main = fig.add_subplot(sub[0, 1])

            rot_deg = HUMAN_Z16_ROTATE_DEG if (sp == "human" and row_name == "caudal") else 0.0
            origin = (float(np.nanmean(gx)), float(np.nanmean(gy)))

            # Inset cell-type map
            _plot_inset(
                ax_in,
                obs_sec,
                p["xlim"],
                p["ylim"],
                invert_y=invert_y,
                rotate_deg=rot_deg,
                origin=origin,
                show_box=(not (sp == "human" and row_name == "caudal")),
            )

            # Main 12-level PCg contour plot
            gx_p, gy_p = (
                rotate_xy_display(gx, gy, rot_deg, origin, y_inverted=invert_y)
                if rot_deg != 0.0
                else (gx, gy)
            )
            ax_main.contourf(gx_p, gy_p, z_grid, levels=levels, norm=norm, cmap="viridis", extend="both")
            ax_main.contour(gx_p, gy_p, z_grid, levels=levels, colors="white", linewidths=0.55)
            ax_main.set_aspect("equal")
            if invert_y:
                ax_main.invert_yaxis()
            ax_main.axis("off")

            draw_scalebar(
                ax_main,
                2000.0,
                "2 mm" if row_name == "rostral" else "",
                loc="lower right",
                pad_frac=(0.05, 0.04),
                lw=2.2,
                fontsize=7.5,
            )

            label = panel_labels[(row_name, sp)]
            ax_in.text(
                -0.06,
                1.04,
                label,
                transform=ax_in.transAxes,
                fontsize=11,
                fontweight="bold",
                va="top",
                ha="left",
            )
            if row_name == "rostral":
                ax_main.set_title(SPECIES_TITLE[sp], fontsize=10, fontweight="bold", pad=4)
            elif sp == "human":
                ax_main.text(
                    0.5,
                    1.02,
                    f"z={z} (rotated {int(rot_deg)} deg CCW)",
                    transform=ax_main.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color="#444444",
                )

        # Middle row: species PCg contour bin colorbar
        cax_holder = fig.add_subplot(outer[1, col_idx])
        cax_holder.axis("off")
        cax = cax_holder.inset_axes([0.16, 0.45, 0.72, 0.42])
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
        sm.set_array([])
        tick_idx = np.linspace(0, len(levels) - 1, 7).round().astype(int)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", boundaries=levels, ticks=levels[tick_idx])
        cb.ax.set_xticklabels([f"{v:.1f}" for v in levels[tick_idx]], fontsize=6.5, rotation=-90)
        cb.set_label("PCg contour bin", fontsize=7.5, labelpad=3)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.03)
    fig.savefig(out_dir / "fig5abcdef.png", dpi=220)
    plt.close(fig)

    metrics = {
        "marmoset_pcg_contour_min": float(bundles["marmoset"]["levels"][0]),
        "marmoset_pcg_contour_max": float(bundles["marmoset"]["levels"][-1]),
        "macaque_pcg_contour_min": float(bundles["macaque"]["levels"][0]),
        "macaque_pcg_contour_max": float(bundles["macaque"]["levels"][-1]),
        "human_pcg_contour_min": float(bundles["human"]["levels"][0]),
        "human_pcg_contour_max": float(bundles["human"]["levels"][-1]),
        "marmoset_n_spn_genes": int(bundles["marmoset"]["n_genes"]),
        "macaque_n_spn_genes": int(bundles["macaque"]["n_genes"]),
        "human_n_spn_genes": int(bundles["human"]["n_genes"]),
        "strv_lower_than_strd_all_six_sections": bool(all(strv_lower_flags)),
        "sections": section_stats,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
