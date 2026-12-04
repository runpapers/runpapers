# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "contourpy>=1.2",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figure 4B-C: Dorsal SPN Group PCg maps and R-C gradient value/direction correlations."""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

Z_SINGLE_4B = {"marmoset": 12, "macaque": 8, "human": 6}
Z_RANGES_4C = {
    "marmoset": list(range(3, 26)),
    "macaque": list(range(4, 10)),
    "human": [5, 6, 7, 8],
}
SHORT_GROUP_TITLES = {
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
}


def fit_global_gradient(xy: np.ndarray, values: np.ndarray) -> np.ndarray:
    """2D linear least-squares gradient of scalar values over cell positions."""
    Xc = xy - xy.mean(axis=0, keepdims=True)
    yc = values - values.mean()
    grad, _, _, _ = np.linalg.lstsq(Xc, yc, rcond=None)
    return grad.astype(np.float64)


def angle_to_x_axis(vec: np.ndarray) -> float:
    """Unsigned angle in radians between 2D vector and positive x-axis [1, 0]."""
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return 0.0
    cos_val = float(np.clip(vec[0] / norm, -1.0, 1.0))
    return float(np.arccos(cos_val))


def mean_pairwise_pearson(df_sp: pd.DataFrame, value_col: str) -> float:
    """Mean Pearson r across all 6 pairs of the 4 dorsal SPN Groups over z sections."""
    piv = df_sp.pivot(index="z", columns="group", values=value_col)
    corrs = []
    for g1, g2 in itertools.combinations(t2.DORSAL_SPN_GROUPS, 2):
        sub = piv[[g1, g2]].dropna()
        if len(sub) >= 2:
            corrs.append(float(np.corrcoef(sub[g1].to_numpy(), sub[g2].to_numpy())[0, 1]))
    return float(np.mean(corrs))


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    colors = t2.load_group_colors(data_dir)
    species_order = ["marmoset", "macaque", "human"]
    species_titles = {"marmoset": "Marmoset", "macaque": "Macaque", "human": "Human"}

    metrics: dict[str, object] = {"n_dorsal_spn_groups": len(t2.DORSAL_SPN_GROUPS)}
    single_plane_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    grad_records = []

    for sp in species_order:
        # Figure 4 uses slab_plane_coordinates (x_slab_um, y_slab_um, y-inverted) in all 3 species
        spn, kept_genes, loadings, _ = t2.compute_spn_pcg(
            data_dir, sp, use_rotated_marmoset=False, min_raw_mean=0.25, n_pcs=10
        )
        pc1_load = loadings[:, 1]
        metrics[f"top1_pos_gene_{sp}"] = str(kept_genes[int(np.argmax(pc1_load))])
        metrics[f"top1_neg_gene_{sp}"] = str(kept_genes[int(np.argmin(pc1_load))])

        # Cache single plane for Panel 4B
        z_single = Z_SINGLE_4B[sp]
        sec_single = spn[spn["slab_z_order"] == z_single]
        single_plane_cache[sp] = {}
        for g in t2.DORSAL_SPN_GROUPS:
            gsub = sec_single[sec_single["Group"] == g]
            single_plane_cache[sp][g] = (gsub[["x_um", "y_um"]].to_numpy(), gsub["PC_1"].to_numpy())

        # Compute per-section mean PCg and gradient angle across all 4 dorsal SPN Groups for Panel 4C
        for g in t2.DORSAL_SPN_GROUPS:
            for z in Z_RANGES_4C[sp]:
                gsub = spn[(spn["Group"] == g) & (spn["slab_z_order"] == z)]
                if len(gsub) < 5:
                    continue
                xy = gsub[["x_um", "y_um"]].to_numpy()
                pcg = gsub["PC_1"].to_numpy()
                gvec = fit_global_gradient(xy, pcg)
                theta = angle_to_x_axis(gvec)
                grad_records.append(
                    {
                        "species": sp,
                        "group": g,
                        "z": int(z),
                        "n_cells": len(gsub),
                        "mean_pcg": float(pcg.mean()),
                        "grad_x": float(gvec[0]),
                        "grad_y": float(gvec[1]),
                        "theta_rad": theta,
                    }
                )

    grad_df = pd.DataFrame(grad_records)
    grad_df.to_csv(out_dir / "fig4c_gradient_directions.csv", index=False)

    for sp in species_order:
        sub = grad_df[grad_df["species"] == sp]
        r_pcg = mean_pairwise_pearson(sub, "mean_pcg")
        r_ang = mean_pairwise_pearson(sub, "theta_rad")
        metrics[f"fig4c_mean_r_pcg_{sp}"] = round(r_pcg, 4)
        metrics[f"fig4c_mean_r_angle_{sp}"] = round(r_ang, 4)

    # Render Figure 4B (top: 3 species x 2x2 dorsal SPN Groups) and 4C (bottom: 3 species quiver+line plots)
    fig = plt.figure(figsize=(13.8, 6.8), dpi=300)
    outer = fig.add_gridspec(2, 3, height_ratios=[1.65, 1.0], wspace=0.22, hspace=0.24)

    cmap_pc = plt.get_cmap("managua")
    norm_pc = Normalize(vmin=-5.0, vmax=5.0)
    pt_s = {"marmoset": 1.1, "macaque": 0.45, "human": 0.4}

    # Global mean angle rotated to vertical (pi/2) per STAR Methods p. 7349.e8
    global_mean_theta = float(grad_df["theta_rad"].mean())
    angle_offset = (np.pi / 2.0) - global_mean_theta

    for col_i, sp in enumerate(species_order):
        # Panel 4B: 2x2 subgrid
        sub_gs = outer[0, col_i].subgridspec(2, 2, wspace=0.06, hspace=0.14)
        # Share axis bounds across all 4 groups for this species so scale bars & silhouettes align identically
        all_xy = np.vstack([single_plane_cache[sp][g][0] for g in t2.DORSAL_SPN_GROUPS])
        xmin, ymin = all_xy.min(axis=0)
        xmax, ymax = all_xy.max(axis=0)
        pad_x = 0.04 * (xmax - xmin)
        pad_y = 0.04 * (ymax - ymin)

        for gi, g in enumerate(t2.DORSAL_SPN_GROUPS):
            ax_b = fig.add_subplot(sub_gs[gi // 2, gi % 2])
            xy, pcg = single_plane_cache[sp][g]
            ax_b.scatter(xy[:, 0], xy[:, 1], c=pcg, cmap=cmap_pc, norm=norm_pc, s=pt_s[sp], lw=0, rasterized=True)
            ax_b.set_xlim(xmin - pad_x, xmax + pad_x)
            ax_b.set_ylim(ymax + pad_y, ymin - pad_y)
            ax_b.set_aspect("equal")
            ax_b.axis("off")
            ax_b.set_title(SHORT_GROUP_TITLES[g], fontsize=8.8, color=colors[g], pad=2)
            t2.add_scale_bar(
                ax_b,
                2000.0,
                label="2 mm" if gi == 3 else "",
                x_frac=0.04,
                y_frac=0.05,
                lw=1.4,
                fontsize=8.2,
                show_label=(gi == 3),
            )
            if gi == 0:
                ax_b.text(1.03, 1.24, species_titles[sp], transform=ax_b.transAxes, ha="center", va="bottom", fontsize=10.5, fontweight="bold")

        # Panel 4C: R-C mean PCg + overlaid gradient-direction arrows
        ax_c = fig.add_subplot(outer[1, col_i])
        sub_c = grad_df[grad_df["species"] == sp]
        for g in t2.DORSAL_SPN_GROUPS:
            gdf = sub_c[sub_c["group"] == g].sort_values("z")
            x = gdf["z"].to_numpy(dtype=float)
            y = gdf["mean_pcg"].to_numpy(dtype=float)
            th = gdf["theta_rad"].to_numpy(dtype=float)
            dx = np.cos(th + angle_offset)
            dy = np.sin(th + angle_offset)
            ax_c.plot(x, y, color=colors[g], linewidth=1.1, zorder=2)
            ax_c.quiver(
                x,
                y,
                dx,
                dy,
                angles="uv",
                scale_units="inches",
                scale=2.7,
                color=colors[g],
                width=0.0045,
                headwidth=3.8,
                headlength=4.5,
                alpha=0.9,
                zorder=3,
            )
        ax_c.set_ylim(-3.0, 4.4)
        ax_c.set_yticks([-2, 0, 2, 4])
        ax_c.tick_params(labelsize=8.8)
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.spines["left"].set_linewidth(1.1)
        ax_c.spines["bottom"].set_linewidth(1.1)
        ax_c.set_xlabel("Rostral-caudal slice position", fontsize=9.5)
        if col_i == 0:
            ax_c.set_ylabel(r"mean PC$_{\mathrm{g}}$", fontsize=9.8)
        if sp == "macaque":
            ax_c.set_xticks([4, 5, 6, 7, 8, 9])
            # Inline Group legend matching published Figure 4C middle
            ax_c.text(0.03, 0.94, "STRd D1 Striosome", transform=ax_c.transAxes, color=colors["STRd D1 Striosome SPN"], fontsize=8.5, va="top")
            ax_c.text(0.03, 0.80, "STRd D2 Striosome", transform=ax_c.transAxes, color=colors["STRd D2 Striosome SPN"], fontsize=8.5, va="top")
            ax_c.text(0.55, 0.94, "STRd D1 Matrix", transform=ax_c.transAxes, color=colors["STRd D1 Matrix SPN"], fontsize=8.5, va="top")
            ax_c.text(0.55, 0.80, "STRd D2 Matrix", transform=ax_c.transAxes, color=colors["STRd D2 Matrix SPN"], fontsize=8.5, va="top")
        elif sp == "human":
            ax_c.set_xticks([5, 6, 7, 8])

    # PCg colorbar for Panel 4B positioned beside Marmoset 2x2 block
    cax = fig.add_axes([0.332, 0.425, 0.0085, 0.145])
    cb = fig.colorbar(ScalarMappable(norm=norm_pc, cmap=cmap_pc), cax=cax)
    cb.set_ticks([-5, 0, 5])
    cb.ax.tick_params(labelsize=8.2)
    cb.set_label(r"PC$_{\mathrm{g}}$", fontsize=9.5, rotation=0, labelpad=10, va="center")

    fig.text(0.01, 0.975, "B", fontsize=14, fontweight="bold", va="top")
    fig.text(0.01, 0.365, "C", fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.06, right=0.985, top=0.895, bottom=0.085)
    fig.savefig(out_dir / "fig4bc.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
