# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 7B: GPi Core-Shell coronal maps and concentric radial contrast histograms."""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from _bg_spatial_t3 import (
    ALL_GP_GROUPS,
    GPE_GROUPS,
    GPI_GROUPS,
    GROUP_COLORS,
    SPECIES_ORDER,
    SPECIES_TITLE,
    draw_scalebar,
    get_paths,
    load_region_polygons,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

# Exact z-planes, row layout, and radial bin widths (um) verified against author figure_7.ipynb
# Note: Human uses 350 um (caption '600' is an upstream typo proven in pre-flight pixel forensics).
FIG7B_CONFIG = {
    "marmoset": {"rows": {0: 22, 1: 23, 2: 25}, "radial_z": 22, "bin_size": 100.0},
    "macaque": {"rows": {1: 15, 2: 19}, "radial_z": 15, "bin_size": 200.0},
    "human": {"rows": {2: 12}, "radial_z": 12, "bin_size": 350.0},
}


def _compute_radial_contrast(gp_sec, bin_size: float) -> dict:
    coords = gp_sec[["x_um", "y_um"]].to_numpy(dtype=np.float64)
    labels = gp_sec["Group"].astype(str).to_numpy()
    is_core = labels == "GPi Core GABA"
    is_shell = labels == "GPi Shell GABA-Glut"
    is_target = is_core | is_shell

    t_coords = coords[is_target]
    t_core = is_core[is_target]
    center = t_coords[t_core].mean(axis=0)
    dists = np.linalg.norm(t_coords - center, axis=1)

    n_bins = int(np.ceil(dists.max() / bin_size))
    edges = np.arange(0.0, (n_bins + 1) * bin_size, bin_size)
    n_bins = len(edges) - 1

    ring_contrast = np.full(n_bins, np.nan, dtype=np.float64)
    ring_n = np.zeros(n_bins, dtype=int)
    for k in range(n_bins):
        in_ring = (dists >= edges[k]) & (dists < edges[k + 1])
        cnt = int(in_ring.sum())
        ring_n[k] = cnt
        if cnt > 0:
            f_core = float(t_core[in_ring].mean())
            ring_contrast[k] = (1.0 - f_core) - f_core

    cell_bin = np.clip(np.digitize(dists, edges) - 1, 0, n_bins - 1)
    cell_contrast = ring_contrast[cell_bin]
    return {
        "coords_all": coords,
        "coords_target": t_coords,
        "center": center,
        "cell_contrast": cell_contrast,
        "ring_contrast": ring_contrast,
        "ring_n": ring_n,
        "n_core": int(t_core.sum()),
        "n_shell": int((~t_core).sum()),
    }


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    obs_by_sp = {sp: load_species_obs(data_dir, sp, need_annot=True) for sp in SPECIES_ORDER}

    fig = plt.figure(figsize=(10.6, 6.8), dpi=220)
    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        width_ratios=[1.0, 1.15, 1.05, 1.30],
        wspace=0.14,
        hspace=0.10,
    )

    radial_summary = {}

    for col_idx, sp in enumerate(SPECIES_ORDER):
        cfg = FIG7B_CONFIG[sp]
        obs = obs_by_sp[sp]
        invert_y = sp != "marmoset"
        row_map = cfg["rows"]

        for row_idx in range(3):
            if row_idx not in row_map:
                if row_idx == 0:
                    ax_h = fig.add_subplot(gs[row_idx, col_idx])
                    ax_h.axis("off")
                    ax_h.text(0.5, 0.85, SPECIES_TITLE[sp], transform=ax_h.transAxes, ha="center", va="top", fontsize=9.5, fontweight="bold")
                continue

            z = row_map[row_idx]
            ax = fig.add_subplot(gs[row_idx, col_idx])
            sec = obs[(obs["z_order"] == z) & (obs["Neighborhood"] != "Nonneuron")]
            gpe = sec[sec["Group"].isin(GPE_GROUPS) & sec["GPe"]]
            gpi = sec[sec["Group"].isin(GPI_GROUPS) & (sec["GPi"] | sec["GPe"])]

            gpe_cols = [GROUP_COLORS[g] for g in gpe["Group"].astype(str)]
            gpi_cols = [GROUP_COLORS[g] for g in gpi["Group"].astype(str)]
            ax.scatter(gpe["x_um"], gpe["y_um"], c=gpe_cols, s=2.2, alpha=0.48, linewidths=0, rasterized=True)
            ax.scatter(gpi["x_um"], gpi["y_um"], c=gpi_cols, s=7.0 if sp != "human" else 9.0, alpha=0.95, linewidths=0, rasterized=True)

            sec_key = str(sec["brain_section_barcode"].iloc[0]) if sp == "marmoset" else f"zpos-{z}"
            for poly in load_region_polygons(data_dir, sp, sec_key, "GPi"):
                p_cl = np.vstack([poly, poly[0]])
                ax.plot(p_cl[:, 0], p_cl[:, 1], color="#1f8a2c", linewidth=0.8)
            for poly in load_region_polygons(data_dir, sp, sec_key, "GPe"):
                p_cl = np.vstack([poly, poly[0]])
                ax.plot(p_cl[:, 0], p_cl[:, 1], color="#f2a21b", linewidth=0.8)

            ax.set_aspect("equal", adjustable="box")
            if invert_y:
                ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])

            is_boxed = z == cfg["radial_z"]
            for side in ax.spines.values():
                side.set_visible(is_boxed)
                side.set_linewidth(0.9)
                side.set_edgecolor("#222222")

            ax.text(0.95, 0.94, f"z{z}", transform=ax.transAxes, ha="right", va="top", fontsize=9.0)
            if row_idx == 0 and col_idx == 0:
                ax.text(0.05, 0.94, SPECIES_TITLE[sp], transform=ax.transAxes, ha="left", va="top", fontsize=9.0, fontweight="bold")
            if row_idx == 2:
                xlim_fix, ylim_fix = ax.get_xlim(), ax.get_ylim()
                ax.set_autoscale_on(False)
                pad_x = 0.10 if sp == "human" else 0.06
                draw_scalebar(ax, 1000.0, "1 mm", loc="lower left", pad_frac=(pad_x, -0.07), lw=1.4, fontsize=7.5)
                ax.set_xlim(xlim_fix)
                ax.set_ylim(ylim_fix)

        # Right column: concentric radial Shell - Core contrast map
        ax_r = fig.add_subplot(gs[col_idx, 3])
        gp_sec = obs[
            (obs["z_order"] == cfg["radial_z"])
            & (obs["Group"].isin(ALL_GP_GROUPS))
            & (obs["GPi"] | obs["GPe"])
        ]
        rad = _compute_radial_contrast(gp_sec, cfg["bin_size"])

        ax_r.scatter(
            rad["coords_all"][:, 0],
            rad["coords_all"][:, 1],
            c="#d4d4d4",
            s=1.2,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )
        sc = ax_r.scatter(
            rad["coords_target"][:, 0],
            rad["coords_target"][:, 1],
            c=rad["cell_contrast"],
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            s=5.5 if sp != "human" else 7.5,
            linewidths=0,
            rasterized=True,
        )
        ax_r.scatter(rad["center"][0], rad["center"][1], c="black", marker="x", s=38, linewidths=1.5, zorder=5)
        ax_r.set_aspect("equal", adjustable="box")
        if invert_y:
            ax_r.invert_yaxis()
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        for side in ax_r.spines.values():
            side.set_linewidth(0.85)
            side.set_edgecolor("#222222")

        cb = fig.colorbar(sc, ax=ax_r, shrink=0.72, pad=0.05, ticks=[-1, 0, 1])
        cb.set_label("Shell - Core fraction", rotation=270, labelpad=12, fontsize=8.0)
        cb.ax.tick_params(labelsize=7.5)

        # Summarize inner vs outer radial contrast across populated rings (n >= 5)
        pop = rad["ring_n"] >= 5
        pop_vals = rad["ring_contrast"][pop]
        radial_summary[sp] = {
            "z_plane": cfg["radial_z"],
            "bin_size_um": cfg["bin_size"],
            "n_core": rad["n_core"],
            "n_shell": rad["n_shell"],
            "inner_contrast": float(pop_vals[: max(1, len(pop_vals) // 3)].mean()),
            "outer_max_contrast": float(pop_vals.max()),
            "overall_core_fraction": float(rad["n_core"] / (rad["n_core"] + rad["n_shell"])),
        }

    fig.text(0.01, 0.96, "B", fontsize=12, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.04, right=0.95, top=0.94, bottom=0.11)
    fig.savefig(out_dir / "fig7b.png", dpi=220)
    plt.close(fig)

    nhp_ring_ok = (
        radial_summary["marmoset"]["inner_contrast"] < 0.0
        and radial_summary["marmoset"]["outer_max_contrast"] > 0.0
        and radial_summary["macaque"]["inner_contrast"] < 0.0
        and radial_summary["macaque"]["outer_max_contrast"] > 0.0
    )
    hum_core_ok = (
        radial_summary["human"]["overall_core_fraction"] > 0.80
        and radial_summary["human"]["inner_contrast"] < -0.5
    )

    metrics = {
        "nhp_radial_shell_ring_contrast_positive": bool(nhp_ring_ok),
        "human_z12_core_dominant": bool(hum_core_ok),
        "radial_summary": radial_summary,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
