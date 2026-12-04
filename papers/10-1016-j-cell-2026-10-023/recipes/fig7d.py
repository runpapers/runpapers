# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 7D: GPe prototypic vs arkypallidal proportions, 2D spatial histograms, and marker dot plot."""

from __future__ import annotations

import math

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from _bg_spatial_t3 import (
    ALL_GP_GROUPS,
    GPE_GROUPS,
    GROUP_COLORS,
    SPECIES_FILES,
    SPECIES_ORDER,
    SPECIES_TITLE,
    compute_2d_proportion_hist,
    extract_h5ad_expression,
    get_paths,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

# Exact z-planes and 2D spatial histogram bin sizes (um) verified against author figure_7.ipynb
# Note: Human uses 900 um (exact 12x16 grid matching published figure; caption '800' is an upstream typo).
FIG7D_CONFIG = {
    "marmoset": {"z": 22, "binsize": 200.0},
    "macaque": {"z": 15, "binsize": 350.0},
    "human": {"z": 12, "binsize": 900.0},
}

DOT_GENES = ["FOXP2", "MEIS2", "LHX6"]


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    gpe_cols = [GROUP_COLORS["GPe MEIS2-SOX6 GABA"], GROUP_COLORS["GPe SOX6-CTXND1 GABA"]]
    gpe_cmap = mcolors.LinearSegmentedColormap.from_list("gpe_div", [gpe_cols[0], "white", gpe_cols[1]])
    gpe_cmap.set_bad("#d3d3d3")
    gpe_cmap.set_under("#000000")

    gpe_sox6_pct = {}
    grid_shapes = {}
    dot_means = {}
    dot_fracs = {}
    hist_cache = {}

    for sp in SPECIES_ORDER:
        obs = load_species_obs(data_dir, sp, need_annot=True, need_grid=True)
        cfg = FIG7D_CONFIG[sp]

        # Stacked bar proportion across all GPe neurons (GPe == True & Group in GPE_GROUPS)
        gpe_all = obs[obs["GPe"] & obs["Group"].isin(GPE_GROUPS)].copy().reset_index(drop=True)
        n_sox6 = int((gpe_all["Group"] == "GPe SOX6-CTXND1 GABA").sum())
        n_meis2 = int((gpe_all["Group"] == "GPe MEIS2-SOX6 GABA").sum())
        gpe_sox6_pct[sp] = 100.0 * n_sox6 / max(n_sox6 + n_meis2, 1)

        # 2D spatial proportion histogram of GPe SOX6-CTXND1 GABA among GP neurons on target section
        gp_sec = obs[
            (obs["z_order"] == cfg["z"])
            & obs["Group"].isin(ALL_GP_GROUPS)
            & (obs["GPe"] | obs["GPi"])
        ]
        is_sox6 = (gp_sec["Group"] == "GPe SOX6-CTXND1 GABA").to_numpy()
        prop, xe, ye = compute_2d_proportion_hist(
            gp_sec["x_grid"].to_numpy(),
            gp_sec["y_grid"].to_numpy(),
            is_sox6,
            cfg["binsize"],
        )
        grid_shapes[sp] = [int(prop.shape[0]), int(prop.shape[1])]
        hist_cache[sp] = (prop, xe, ye, n_meis2 / max(n_sox6 + n_meis2, 1), n_sox6 / max(n_sox6 + n_meis2, 1))

        # Spatial marker dot plot (FOXP2, MEIS2, LHX6 across GPe Groups)
        ln_path = data_dir / SPECIES_FILES[sp]["ln"]
        mat, found = extract_h5ad_expression(ln_path, gpe_all["cell_label"], genes=DOT_GENES, clean_only=True)
        g_idx = {g: i for i, g in enumerate(found)}
        for grp in GPE_GROUPS:
            m = (gpe_all["Group"] == grp).to_numpy()
            for g in DOT_GENES:
                if g in g_idx and m.any():
                    vals = mat[m, g_idx[g]]
                    dot_means[(sp, grp, g)] = float(vals.mean())
                    dot_fracs[(sp, grp, g)] = float((vals > 0.0).mean())
                else:
                    dot_means[(sp, grp, g)] = float("nan")
                    dot_fracs[(sp, grp, g)] = float("nan")

    # Render Figure 7D
    fig = plt.figure(figsize=(13.6, 3.3), dpi=220)
    outer = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.15, 0.92, 1.02], wspace=0.18)
    norm_hi = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=False)

    for idx, sp in enumerate(SPECIES_ORDER):
        prop, xe, ye, f_meis2, f_sox6 = hist_cache[sp]
        sub = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[0, idx], width_ratios=[0.22, 1.0], height_ratios=[1.0, 0.14], wspace=0.14, hspace=0.10
        )
        ax_bar = fig.add_subplot(sub[0, 0])
        ax_hi = fig.add_subplot(sub[0, 1])
        ax_cb = fig.add_subplot(sub[1, 1])

        ax_bar.bar([0], [f_meis2], width=0.85, color=gpe_cols[0], edgecolor="black", linewidth=0.5)
        ax_bar.bar([0], [f_sox6], bottom=[f_meis2], width=0.85, color=gpe_cols[1], edgecolor="black", linewidth=0.5)
        ax_bar.set_ylim(0.0, 1.02)
        ax_bar.set_xlim(-0.6, 0.6)
        ax_bar.set_xticks([0])
        ax_bar.set_xticklabels([""])
        ax_bar.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_bar.tick_params(axis="y", labelsize=7.5)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        if idx == 0:
            ax_bar.set_ylabel("Proportion", fontsize=9.0)

        prop_plot = np.where(prop == 0.0, -1e-6, prop)
        im = ax_hi.imshow(
            prop_plot.T,
            origin="lower",
            extent=(xe[0], xe[-1], ye[0], ye[-1]),
            cmap=gpe_cmap,
            norm=norm_hi,
            interpolation="none",
        )
        ax_hi.set_aspect("equal", adjustable="box")
        ax_hi.axis("off")
        ax_hi.text(
            0.97,
            0.96,
            SPECIES_TITLE[sp],
            transform=ax_hi.transAxes,
            ha="right",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.2},
        )

        cb = fig.colorbar(im, cax=ax_cb, orientation="horizontal", ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.tick_params(labelsize=6.8, pad=1)
        ax_cb.set_xlabel("<- More GPe MEIS2-SOX6   More GPe SOX6-CTXND1 ->", fontsize=6.4, labelpad=2)

    # Far right: Spatial expression dot plot (FOXP2, MEIS2, LHX6)
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 3], height_ratios=[1.0, 0.30], hspace=0.22)
    ax_dot = fig.add_subplot(gs_r[0, 0])
    valid_vals = [v for v in dot_means.values() if not math.isnan(v)]
    dot_vmax = max(valid_vals) if valid_vals else 3.0
    dot_norm = mcolors.Normalize(vmin=0.0, vmax=dot_vmax)
    dot_cmap = plt.get_cmap("Reds")
    max_s = 135.0

    def _xpos(gi: int, si: int) -> float:
        return gi * 4.0 + si

    for gi in range(2):
        for si in range(3):
            ax_dot.axvline(_xpos(gi, si), color="#e2e2e2", linewidth=0.55, zorder=0)
    ax_dot.axvline(3.0, color="#a8a8a8", linewidth=0.9, zorder=1)

    for r_i, g in enumerate(DOT_GENES):
        y = len(DOT_GENES) - 1 - r_i
        for gi, grp in enumerate(GPE_GROUPS):
            for si, sp in enumerate(SPECIES_ORDER):
                mv = dot_means[(sp, grp, g)]
                fv = dot_fracs[(sp, grp, g)]
                if math.isnan(mv):
                    continue
                ax_dot.scatter(
                    _xpos(gi, si),
                    y,
                    s=max(fv * max_s, 1.5),
                    color=dot_cmap(dot_norm(mv)),
                    edgecolors="#666666",
                    linewidths=0.45,
                    zorder=3,
                )

    ax_dot.set_xlim(-0.6, 6.6)
    ax_dot.set_ylim(-0.6, len(DOT_GENES) - 0.4)
    ax_dot.set_yticks([len(DOT_GENES) - 1 - i for i in range(len(DOT_GENES))])
    ax_dot.set_yticklabels(DOT_GENES, fontsize=8.5)
    ax_dot.set_xticks([1.0, 5.0])
    ax_dot.set_xticklabels(["GPe MEIS2-SOX6", "GPe SOX6-CTXND1"], fontsize=8.2)
    ax_dot.xaxis.tick_top()
    for tick, grp in zip(ax_dot.get_xticklabels(), GPE_GROUPS):
        tick.set_color(GROUP_COLORS[grp])
    ax_dot.tick_params(length=0)
    ax_dot.set_frame_on(False)
    ax_dot.set_title("Spatial Expression", fontsize=10.5, pad=16)

    for gi in range(2):
        for si, lbl in enumerate(("Mm", "Mc", "Hs")):
            ax_dot.text(_xpos(gi, si), -0.85, lbl, ha="center", va="top", fontsize=6.5, color="#444444")

    ax_dleg = fig.add_subplot(gs_r[1, 0])
    ax_dleg.axis("off")
    cax_d = ax_dleg.inset_axes([0.02, 0.42, 0.42, 0.24])
    sm_d = plt.cm.ScalarMappable(cmap=dot_cmap, norm=dot_norm)
    sm_d.set_array([])
    cb_d = fig.colorbar(sm_d, cax=cax_d, orientation="horizontal")
    cb_d.set_label("Mean log1p batch normalized", fontsize=6.6, labelpad=2)
    cb_d.ax.tick_params(labelsize=6.6)

    ax_dleg.text(0.75, 0.96, "Fraction expressing", transform=ax_dleg.transAxes, ha="center", va="top", fontsize=7.3)
    for xl, fr, lbl in zip(np.linspace(0.54, 0.96, 4), (0.25, 0.50, 0.75, 1.0), ("25%", "50%", "75%", "100%")):
        ax_dleg.scatter(xl, 0.52, s=fr * max_s, color="#8c8c8c", edgecolors="#555555", linewidths=0.4, transform=ax_dleg.transAxes, clip_on=False)
        ax_dleg.text(xl, 0.14, lbl, transform=ax_dleg.transAxes, ha="center", va="top", fontsize=6.6)

    fig.text(0.008, 0.96, "D", fontsize=12, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.14)
    fig.savefig(out_dir / "fig7d.png", dpi=220)
    plt.close(fig)

    markers_ok = (
        all(dot_means[(sp, "GPe SOX6-CTXND1 GABA", "LHX6")] > dot_means[(sp, "GPe MEIS2-SOX6 GABA", "LHX6")] for sp in SPECIES_ORDER)
        and all(dot_means[(sp, "GPe MEIS2-SOX6 GABA", g)] > dot_means[(sp, "GPe SOX6-CTXND1 GABA", g)] for g in ("FOXP2", "MEIS2") for sp in ("macaque", "human"))
    )

    metrics = {
        "marmoset_gpe_sox6_pct": gpe_sox6_pct["marmoset"],
        "macaque_gpe_sox6_pct": gpe_sox6_pct["macaque"],
        "human_gpe_sox6_pct": gpe_sox6_pct["human"],
        "gpe_marker_genes_concordant": bool(markers_ok),
        "hist_grid_shapes": grid_shapes,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
