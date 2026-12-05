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
"""Reproduce Figure 5J-L: caudal AStr STRv D2 SPN clusters, D1/D2 histograms, and Subclass proportions."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _bg_spatial_t3 import (
    FIG5_ASTR_CLUSTERS,
    FIG5_SECTIONS,
    HUMAN_Z16_ROTATE_DEG,
    SPECIES_ORDER,
    SPECIES_TITLE,
    compute_2d_proportion_hist,
    compute_spn_pcg_bundle,
    draw_scalebar,
    get_paths,
    rotate_xy_display,
    save_metrics,
    setup_mpl,
)


def _add_bottom_bin_strip(ax: plt.Axes, viridis_cols: np.ndarray) -> None:
    strip = ax.inset_axes([0.0, -0.14, 1.0, 0.09])
    for k in range(12):
        strip.axvspan(k - 0.5, k + 0.5, color=viridis_cols[k], linewidth=0)
    strip.set_xlim(-0.5, 11.5)
    strip.set_ylim(0, 1)
    strip.set_xticks([])
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set_visible(False)


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    bundles = {sp: compute_spn_pcg_bundle(data_dir, sp) for sp in SPECIES_ORDER}
    hist_binsize = {"marmoset": 100.0, "macaque": 200.0, "human": 400.0}
    # Author figure_5.ipynb uses posterior_alt (z23/z15/z16) for top spatial maps (Cells 21-22)
    # and posterior (z24/z16/z16) for bottom contour-bin summary plots (Cell 24).
    posterior_bin_z = {"marmoset": 24, "macaque": 16, "human": 16}
    panel_letters = {"marmoset": "J", "macaque": "K", "human": "L"}
    viridis_cols = plt.get_cmap("viridis")(np.linspace(0.0, 1.0, 12))

    piyg = plt.get_cmap("PiYG")
    col_d1 = piyg(0.90)
    col_d2 = piyg(0.10)

    piyg_r = plt.get_cmap("PiYG_r").copy()
    piyg_r.set_bad("#d3d3d3")
    piyg_r.set_under("#000000")

    fig = plt.figure(figsize=(13.2, 5.2), dpi=220)
    outer = gridspec.GridSpec(1, 3, figure=fig, wspace=0.16)

    cluster_peak_bins = {}
    all_clusters_low = []
    d2_enriched_low = []
    bin1_d2_frac = {}

    for idx, sp in enumerate(SPECIES_ORDER):
        b = bundles[sp]
        spn = b["spn"]
        p = FIG5_SECTIONS["caudal"][sp]
        z = p["z"]
        sec = spn[spn["z_order"] == z].copy()
        cluster_colors = FIG5_ASTR_CLUSTERS[sp]
        invert_y = sp != "marmoset"
        rot_deg = HUMAN_Z16_ROTATE_DEG if sp == "human" else 0.0

        gx, gy, z_grid = b["grids"][z]
        origin = (float(np.nanmean(gx)), float(np.nanmean(gy)))

        sub = gridspec.GridSpecFromSubplotSpec(
            3,
            2,
            subplot_spec=outer[0, idx],
            height_ratios=[1.35, 0.56, 0.48],
            wspace=0.14,
            hspace=0.46,
        )
        ax_cl = fig.add_subplot(sub[0, 0])
        ax_hi = fig.add_subplot(sub[0, 1])
        ax_ln = fig.add_subplot(sub[1, 0])
        ax_br = fig.add_subplot(sub[1, 1])
        ax_lg1 = fig.add_subplot(sub[2, 0])
        ax_lg2 = fig.add_subplot(sub[2, 1])
        ax_lg1.axis("off")
        ax_lg2.axis("off")

        x = sec["x_spn"].to_numpy(dtype=np.float64)
        y = sec["y_spn"].to_numpy(dtype=np.float64)
        clusters = sec["Cluster"].astype(str).to_numpy()
        is_fg = np.isin(clusters, list(cluster_colors.keys()))

        # Compute display coordinates (rotated CCW for human z=16 to match Figure 5F/5L)
        if rot_deg != 0.0:
            xp, yp = rotate_xy_display(x, y, rot_deg, origin, y_inverted=invert_y)
            gxp, gyp = rotate_xy_display(gx, gy, rot_deg, origin, y_inverted=invert_y)
        else:
            xp, yp = x, y
            gxp, gyp = gx, gy

        # Top-left: AStr clusters in single DataFrame-row-order scatter + black dashed PCg contours
        ax_cl.scatter(xp[~is_fg], yp[~is_fg], c="#d4d4d4", s=0.55, alpha=0.50, linewidths=0, rasterized=True)
        fg_cols = [cluster_colors[c] for c in clusters[is_fg]]
        ax_cl.scatter(xp[is_fg], yp[is_fg], c=fg_cols, s=1.4, alpha=0.95, linewidths=0, rasterized=True)
        ax_cl.contour(gxp, gyp, z_grid, levels=b["levels"], colors="black", linestyles="dashed", linewidths=0.55)

        if rot_deg == 0.0:
            ax_cl.set_xlim(p["xlim"])
            ax_cl.set_ylim(p["ylim"])
        else:
            # Fit tightly to rotated human z16 caudate-tail section
            pad_x = (xp.max() - xp.min()) * 0.08
            pad_y = (yp.max() - yp.min()) * 0.08
            ax_cl.set_xlim(xp.min() - pad_x, xp.max() + pad_x)
            ax_cl.set_ylim(yp.max() + pad_y, yp.min() - pad_y)
        ax_cl.set_aspect("equal")
        ax_cl.axis("off")
        draw_scalebar(ax_cl, 2000.0, "", loc="lower right", pad_frac=(0.04, 0.03), lw=2.0)
        ax_cl.text(
            -0.08,
            1.06,
            panel_letters[sp],
            transform=ax_cl.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
            ha="left",
        )
        ax_cl.set_title(f"{SPECIES_TITLE[sp]} (z{z})", fontsize=8.5, fontweight="bold", pad=2)

        # Top-right: 2D D2 SPN proportion histogram + contours
        is_d2 = (sec["Subclass"] == "STR D2 SPN").to_numpy()
        prop, xe, ye = compute_2d_proportion_hist(x, y, is_d2, hist_binsize[sp])
        prop_plot = np.where(prop == 0.0, -1e-6, prop)
        norm_hi = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=False)
        ax_hi.set_facecolor("#d3d3d3")

        if rot_deg == 0.0:
            im = ax_hi.imshow(
                prop_plot.T,
                origin="lower",
                extent=(xe[0], xe[-1], ye[0], ye[-1]),
                cmap=piyg_r,
                norm=norm_hi,
                interpolation="none",
            )
            ax_hi.contour(gxp, gyp, z_grid, levels=b["levels"], colors="black", linestyles="dashed", linewidths=0.55)
            ax_hi.set_xlim(p["xlim"])
            ax_hi.set_ylim(p["ylim"])
        else:
            # Render exact rotated bin quadrilaterals via pcolormesh matching published Figure 5L
            xe_grid, ye_grid = np.meshgrid(xe, ye)
            xe_r, ye_r = rotate_xy_display(xe_grid, ye_grid, rot_deg, origin, y_inverted=invert_y)
            im = ax_hi.pcolormesh(xe_r, ye_r, prop_plot.T, cmap=piyg_r, norm=norm_hi, shading="flat", rasterized=True)
            ax_hi.contour(gxp, gyp, z_grid, levels=b["levels"], colors="black", linestyles="dashed", linewidths=0.55)
            ax_hi.set_xlim(ax_cl.get_xlim())
            ax_hi.set_ylim(ax_cl.get_ylim())

        ax_hi.set_aspect("equal")
        ax_hi.set_xticks([])
        ax_hi.set_yticks([])
        for s in ax_hi.spines.values():
            s.set_visible(False)

        # Compact horizontal D1/D2 colorbar below histogram
        cax = ax_hi.inset_axes([0.18, -0.09, 0.64, 0.065])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.5])
        cb.set_ticklabels([""])
        cax.text(-0.04, 0.5, "More\nD1", transform=cax.transAxes, ha="right", va="center", fontsize=6.5)
        cax.text(1.04, 0.5, "More\nD2", transform=cax.transAxes, ha="left", va="center", fontsize=6.5)

        # Bottom-left: Cluster fraction per contour bin line plots (posterior section matching Cell 24)
        z_bin = posterior_bin_z[sp]
        sec_bin = spn[spn["z_order"] == z_bin].copy()
        xs = np.arange(12)
        for cname, col in cluster_colors.items():
            csub = sec_bin[(sec_bin["Cluster"].astype(str) == cname) & (sec_bin["contour_bin"] >= 0)]
            cnts = np.bincount(csub["contour_bin"].to_numpy(dtype=int), minlength=12).astype(np.float64)
            frac = cnts / cnts.sum() if cnts.sum() > 0 else np.zeros(12)
            ax_ln.plot(xs, frac, color=col, marker="o", markersize=2.6, linewidth=1.3)
            pbin = int(np.argmax(frac)) + 1
            cluster_peak_bins[cname] = pbin
            all_clusters_low.append(pbin <= 5)

        ax_ln.set_xlim(-0.6, 11.6)
        ax_ln.set_ylim(0.0, 1.05)
        ax_ln.set_xticks([])
        ax_ln.set_yticks([0, 1])
        if idx > 0:
            ax_ln.set_yticklabels([])
        ax_ln.set_title("Cluster fraction\nper contour bin", fontsize=7.5, pad=3)
        _add_bottom_bin_strip(ax_ln, viridis_cols)

        # Bottom-right: STR D1 SPN vs STR D2 SPN Subclass stacked barplot per contour bin
        valid = sec_bin[sec_bin["contour_bin"] >= 0]
        d1_cnt = np.bincount(
            valid.loc[valid["Subclass"] == "STR D1 SPN", "contour_bin"].to_numpy(dtype=int), minlength=12
        ).astype(np.float64)
        d2_cnt = np.bincount(
            valid.loc[valid["Subclass"] == "STR D2 SPN", "contour_bin"].to_numpy(dtype=int), minlength=12
        ).astype(np.float64)
        tot = d1_cnt + d2_cnt
        occ = tot > 0
        d1_fr = np.where(occ, d1_cnt / np.maximum(tot, 1.0), 0.0)
        d2_fr = np.where(occ, d2_cnt / np.maximum(tot, 1.0), 0.0)

        ax_br.bar(xs[occ], d1_fr[occ], width=0.88, color=col_d1, edgecolor="none")
        ax_br.bar(xs[occ], d2_fr[occ], bottom=d1_fr[occ], width=0.88, color=col_d2, edgecolor="none")
        ax_br.set_xlim(-0.6, 11.6)
        ax_br.set_ylim(0.0, 1.05)
        ax_br.set_xticks([])
        ax_br.set_yticks([0, 1])
        ax_br.set_yticklabels([])
        ax_br.set_title("Subclass proportions\nper contour bin", fontsize=7.5, pad=3)
        _add_bottom_bin_strip(ax_br, viridis_cols)

        # Record lowest occupied bin D2 fraction
        first_occ = int(np.flatnonzero(occ)[0])
        bin1_d2_frac[sp] = float(d2_fr[first_occ])
        low_bins = [k for k in range(3) if occ[k]]
        d2_enriched_low.append(bool(np.mean(d2_fr[low_bins]) > 0.65))

        # Legends
        cl_handles = [
            Line2D([0], [0], marker="o", linestyle="", markersize=4.8, markerfacecolor=col, markeredgecolor="none", label=cname)
            for cname, col in cluster_colors.items()
        ]
        ax_lg1.legend(handles=cl_handles, loc="upper center", frameon=False, fontsize=7.2, handletextpad=0.3, labelspacing=0.25)

        sc_handles = [
            Line2D([0], [0], marker="o", linestyle="", markersize=5.0, markerfacecolor=col_d1, markeredgecolor="none", label="STR D1 SPN"),
            Line2D([0], [0], marker="o", linestyle="", markersize=5.0, markerfacecolor=col_d2, markeredgecolor="none", label="STR D2 SPN"),
        ]
        ax_lg2.legend(handles=sc_handles, loc="upper center", frameon=False, fontsize=7.2, handletextpad=0.3, labelspacing=0.35)

    fig.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.02)
    fig.savefig(out_dir / "fig5jkl.png", dpi=220)
    plt.close(fig)

    metrics = {
        "astr_clusters_peak_low_pcg_all_species": bool(all(all_clusters_low)),
        "astr_lowest_bins_d2_enriched_all_species": bool(all(d2_enriched_low)),
        "bin1_d2_majority_all_species": bool(all(bin1_d2_frac[sp] > 0.80 for sp in SPECIES_ORDER)),
        "marmoset_bin1_d2_fraction": bin1_d2_frac["marmoset"],
        "macaque_bin1_d2_fraction": bin1_d2_frac["macaque"],
        "human_bin1_d2_fraction": bin1_d2_frac["human"],
        "spatial_z_planes": {sp: int(FIG5_SECTIONS["caudal"][sp]["z"]) for sp in SPECIES_ORDER},
        "binplot_z_planes": posterior_bin_z,
        "cluster_peak_bins_1based": cluster_peak_bins,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
