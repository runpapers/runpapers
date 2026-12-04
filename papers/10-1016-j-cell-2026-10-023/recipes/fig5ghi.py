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
"""Reproduce Figure 5G-I: rostral NACsmd STRv D1 SPN clusters and PCg contour bin profiles."""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _bg_spatial_t3 import (
    FIG5_NACSMD_CLUSTERS,
    FIG5_SECTIONS,
    SPECIES_ORDER,
    SPECIES_TITLE,
    compute_spn_pcg_bundle,
    draw_scalebar,
    get_paths,
    save_metrics,
    setup_mpl,
)


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    bundles = {sp: compute_spn_pcg_bundle(data_dir, sp) for sp in SPECIES_ORDER}

    fig = plt.figure(figsize=(12.4, 3.6), dpi=220)
    outer = gridspec.GridSpec(1, 3, figure=fig, wspace=0.28)
    panel_letters = {"marmoset": "G", "macaque": "H", "human": "I"}
    viridis_cols = plt.get_cmap("viridis")(np.linspace(0.0, 1.0, 12))

    peak_bins = {}
    peak_fracs = {}
    all_low_flags = []

    for idx, sp in enumerate(SPECIES_ORDER):
        b = bundles[sp]
        spn = b["spn"]
        p = FIG5_SECTIONS["rostral"][sp]
        z = p["z"]
        sec = spn[spn["z_order"] == z].copy()
        cluster_colors = FIG5_NACSMD_CLUSTERS[sp]
        invert_y = sp != "marmoset"

        sub = gridspec.GridSpecFromSubplotSpec(
            2,
            2,
            subplot_spec=outer[0, idx],
            width_ratios=[1.45, 0.55],
            height_ratios=[1.0, 0.24],
            wspace=0.08,
            hspace=0.05,
        )
        ax_sp = fig.add_subplot(sub[0, 0])
        ax_line = fig.add_subplot(sub[0, 1])
        ax_leg = fig.add_subplot(sub[1, :])
        ax_leg.axis("off")

        # Spatial scatter + black contour lines
        x = sec["x_spn"].to_numpy(dtype=np.float64)
        y = sec["y_spn"].to_numpy(dtype=np.float64)
        clusters = sec["Cluster"].astype(str).to_numpy()
        is_fg = np.isin(clusters, list(cluster_colors.keys()))

        ax_sp.scatter(x[~is_fg], y[~is_fg], c="#d4d4d4", s=0.7, alpha=0.55, linewidths=0, rasterized=True)
        for cname, col in cluster_colors.items():
            m = clusters == cname
            ax_sp.scatter(x[m], y[m], c=col, s=2.2, alpha=0.95, linewidths=0, rasterized=True)

        gx, gy, z_grid = b["grids"][z]
        ax_sp.contour(
            gx,
            gy,
            z_grid,
            levels=b["levels"],
            colors="black",
            linestyles="dashed",
            linewidths=0.65,
            alpha=0.85,
        )
        ax_sp.set_xlim(p["xlim"])
        ax_sp.set_ylim(p["ylim"])
        ax_sp.set_aspect("equal")
        ax_sp.axis("off")

        draw_scalebar(
            ax_sp,
            2000.0,
            "",
            loc="lower right",
            pad_frac=(0.04, 0.04),
            lw=2.2,
        )
        ax_sp.text(
            -0.06,
            1.04,
            panel_letters[sp],
            transform=ax_sp.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
            ha="left",
        )
        ax_sp.set_title(f"{SPECIES_TITLE[sp]} (z{z})", fontsize=8.5, fontweight="bold", pad=2)

        # Verticalized cluster fraction per contour bin plot (bin 0 low PCg at top -> bin 11 high PCg at bottom)
        bin_idx = np.arange(12)
        for cname, col in cluster_colors.items():
            csub = sec[(sec["Cluster"].astype(str) == cname) & (sec["contour_bin"] >= 0)]
            counts = np.bincount(csub["contour_bin"].to_numpy(dtype=int), minlength=12).astype(np.float64)
            total = counts.sum()
            frac = counts / total if total > 0 else np.zeros(12)
            ax_line.plot(frac, bin_idx, color=col, marker="o", markersize=3.2, linewidth=1.6)
            pbin = int(np.argmax(frac)) + 1
            pfrac = float(np.max(frac))
            peak_bins[cname] = pbin
            peak_fracs[cname] = pfrac
            all_low_flags.append(pbin <= 5)

        ax_line.set_xlim(0.0, 1.05)
        ax_line.set_ylim(11.6, -0.6)
        ax_line.set_xticks([0.0, 0.5, 1.0])
        ax_line.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=7.5, rotation=-90)
        ax_line.set_yticks([])
        ax_line.yaxis.set_label_position("right")
        ax_line.set_ylabel("Cluster fraction\nper contour bin", fontsize=7.5, rotation=-90, labelpad=22)

        # Vertical viridis contour-bin strip along left edge of line plot
        strip = ax_line.inset_axes([-0.14, 0.0, 0.10, 1.0], sharey=ax_line)
        for k in range(12):
            strip.axhspan(k - 0.5, k + 0.5, color=viridis_cols[k], linewidth=0)
        strip.set_xticks([])
        strip.set_yticks([])
        strip.set_xlim(0, 1)
        for s in strip.spines.values():
            s.set_visible(False)

        # Cluster legend beneath each species panel
        handles = [
            Line2D([0], [0], marker="o", linestyle="", markersize=5.5, markerfacecolor=col, markeredgecolor="none", label=cname)
            for cname, col in cluster_colors.items()
        ]
        ax_leg.legend(handles=handles, loc="center", frameon=False, fontsize=8.0, ncol=1, handletextpad=0.3)

    fig.subplots_adjust(left=0.025, right=0.945, top=0.90, bottom=0.04)
    fig.savefig(out_dir / "fig5ghi.png", dpi=220)
    plt.close(fig)

    metrics = {
        "nacsmd_clusters_peak_low_pcg_all_species": bool(all(all_low_flags)),
        "human_215_peaks_bin2": bool(peak_bins["Human-215"] == 2),
        "marmoset_95_peak_bin_fraction": float(peak_fracs["Marmoset-95"]),
        "macaque_9_peak_bin_fraction": float(peak_fracs["Macaque-9"]),
        "macaque_10_peak_bin_fraction": float(peak_fracs["Macaque-10"]),
        "human_215_peak_bin_fraction": float(peak_fracs["Human-215"]),
        "human_216_peak_bin_fraction": float(peak_fracs["Human-216"]),
        "cluster_peak_bins_1based": peak_bins,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
