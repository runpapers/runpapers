# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "opencv-python-headless>=4.10",
# ]
# ///
"""Reproduce Figure 3A-B: Ten striatal neuronal Groups and de novo compartment polygon masks."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

# Exact rostral showcase planes matching published Figure 3A-B
ROSTRAL_Z_3AB = {"marmoset": 12, "macaque": 8, "human": 8}

# Zoom boxes in Figure 3B corresponding to Figure 3D (x0, y0, x1, y1 in microns)
ZOOM_BOXES_3D = {
    "marmoset": (7100.0, 6950.0, 9900.0, 9750.0),
    "macaque": (44300.0, 26700.0, 49500.0, 31900.0),
    "human": (25800.0, 72500.0, 32600.0, 79300.0),
}


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    colors = t2.load_group_colors(data_dir)
    species_order = ["marmoset", "macaque", "human"]
    species_titles = {"marmoset": "Marmoset", "macaque": "Macaque", "human": "Human"}

    metrics: dict[str, object] = {
        "n_striatal_neuronal_groups": len(t2.FIG3A_GROUPS),
        "n_compartment_types": 3,
    }
    summary_rows = []
    section_cache: dict[tuple[str, str], dict] = {}

    # Load human z=8 manual STR polygon (for unimaged dorsal caudate cap backdrop)
    hum_z8_str_polys = t2.load_geojson_layer_polygons(
        data_dir / "H22.30.001_slab-CX.17_set-03_zpos-8_manual_annotations_v20250617.geojson",
        layer_name="STR",
    )

    for sp in species_order:
        meta = t2.SPECIES_META[sp]
        df = t2.load_species_metadata(data_dir, sp, use_rotated_marmoset=True, include_str=True)
        n_strio_all = int(df["Group"].isin(t2.STRIOSOME_GROUPS).sum())
        metrics[f"n_striosome_spns_{sp}"] = n_strio_all

        for plane_kind, z_val in [("rostral", ROSTRAL_Z_3AB[sp]), ("caudal", meta["caudal_z"])]:
            sub = df[(df["slab_z_order"] == z_val) & (df["STR"].astype(bool))].copy()
            g10 = sub[sub["Group"].isin(t2.FIG3A_GROUPS)].copy()
            # Shuffle draw order deterministically so overlapping Matrix/Striosome cells mix cleanly
            perm = rng.permutation(len(g10))
            g10 = g10.iloc[perm]

            strio_xy = sub[sub["Group"].isin(t2.STRIOSOME_GROUPS)][["x_um", "y_um"]].to_numpy()
            icj_xy = sub[sub["Group"].isin(t2.ICJ_GROUPS)][["x_um", "y_um"]].to_numpy()
            nudap_xy = sub[sub["Group"].isin(t2.NUDAP_GROUPS)][["x_um", "y_um"]].to_numpy()

            strio_polys = t2.build_compartment_polygons(strio_xy, meta["strio_eps_um"], meta["bin_um"])
            icj_polys = t2.build_compartment_polygons(icj_xy, meta["icj_eps_um"], meta["bin_um"])
            nudap_polys = t2.build_compartment_polygons(nudap_xy, meta["nudap_eps_um"], meta["bin_um"])

            section_cache[(sp, plane_kind)] = {
                "z": z_val,
                "str_xy": sub[["x_um", "y_um"]].to_numpy(),
                "g10_xy": g10[["x_um", "y_um"]].to_numpy(),
                "g10_colors": g10["Group"].map(colors).to_numpy(),
                "strio_polys": strio_polys,
                "icj_polys": icj_polys,
                "nudap_polys": nudap_polys,
            }
            summary_rows.append(
                {
                    "species": sp,
                    "plane": plane_kind,
                    "z_order": z_val,
                    "n_str_cells": len(sub),
                    "n_10group_cells": len(g10),
                    "n_striosome_polys": len(strio_polys),
                    "n_icj_polys": len(icj_polys),
                    "n_nudap_polys": len(nudap_polys),
                }
            )

    pd.DataFrame(summary_rows).to_csv(out_dir / "fig3ab_section_summary.csv", index=False)

    # Render Figure 3A (left) + legend (middle) + Figure 3B (right) matching published layout
    fig = plt.figure(figsize=(15.5, 4.8), dpi=300)
    gs = fig.add_gridspec(2, 7, width_ratios=[1.0, 1.05, 1.15, 0.92, 1.0, 1.05, 1.15], wspace=0.06, hspace=0.08)

    pt_size = {"marmoset": 0.45, "macaque": 0.28, "human": 0.22}

    for col_i, sp in enumerate(species_order):
        for row_i, plane_kind in enumerate(["rostral", "caudal"]):
            entry = section_cache[(sp, plane_kind)]
            invert_y = sp != "marmoset"

            # Panel A: 10 striatal neuronal Groups
            ax_a = fig.add_subplot(gs[row_i, col_i])
            if sp == "human" and plane_kind == "rostral" and hum_z8_str_polys:
                t2.plot_polygons(ax_a, hum_z8_str_polys, facecolor="#d9d9d9", edgecolor="none", alpha=0.8, zorder=1)
            ax_a.scatter(
                entry["g10_xy"][:, 0],
                entry["g10_xy"][:, 1],
                c=entry["g10_colors"],
                s=pt_size[sp],
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            ax_a.set_aspect("equal")
            if invert_y:
                ax_a.invert_yaxis()
            ax_a.axis("off")
            if row_i == 0:
                ax_a.set_title(species_titles[sp], fontsize=10, fontweight="bold", pad=3)
                t2.add_scale_bar(
                    ax_a,
                    2000.0,
                    label="2 mm" if col_i == 0 else "",
                    x_frac=0.72,
                    y_frac=0.06,
                    lw=2.8,
                    fontsize=8.5,
                    show_label=(col_i == 0),
                )
            if row_i == 1 and col_i == 0:
                t2.add_dl_compass(ax_a, x0=0.02, y0=0.06, length=0.14, fontsize=8.5)

            # Panel B: De novo compartment polygon masks
            ax_b = fig.add_subplot(gs[row_i, col_i + 4])
            if sp == "human" and plane_kind == "rostral" and hum_z8_str_polys:
                t2.plot_polygons(ax_b, hum_z8_str_polys, facecolor="#d9d9d9", edgecolor="none", alpha=0.8, zorder=1)
            ax_b.scatter(
                entry["str_xy"][:, 0],
                entry["str_xy"][:, 1],
                c="#dddddd",
                s=pt_size[sp] * 0.65,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            t2.plot_polygons(ax_b, entry["nudap_polys"], facecolor="#e377c2", edgecolor="#c51b8a", linewidth=0.5, alpha=0.72, zorder=3)
            t2.plot_polygons(ax_b, entry["icj_polys"], facecolor="#ff9f1c", edgecolor="#d95f02", linewidth=0.55, alpha=0.85, zorder=4)
            t2.plot_polygons(ax_b, entry["strio_polys"], facecolor="#ef5350", edgecolor="#c62828", linewidth=0.55, alpha=0.80, zorder=5)

            ax_b.set_aspect("equal")
            if invert_y:
                ax_b.invert_yaxis()
            ax_b.axis("off")

            if row_i == 0:
                bx0, by0, bx1, by1 = ZOOM_BOXES_3D[sp]
                rect = Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="black", linewidth=1.0, zorder=10)
                ax_b.add_patch(rect)
                ax_b.set_title(species_titles[sp], fontsize=10, fontweight="bold", pad=3)
                t2.add_scale_bar(
                    ax_b,
                    2000.0,
                    label="2 mm" if col_i == 0 else "",
                    x_frac=0.72,
                    y_frac=0.06,
                    lw=2.8,
                    fontsize=8.5,
                    show_label=(col_i == 0),
                )
            if row_i == 1 and col_i == 0:
                t2.add_dl_compass(ax_b, x0=0.02, y0=0.06, length=0.14, fontsize=8.5)

    # Center legend column for Panel A (top) and Panel B (bottom)
    ax_leg_a = fig.add_subplot(gs[0, 3])
    ax_leg_a.axis("off")
    handles_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[g], markersize=7.5, label=t2.FIG3A_SHORT_LABELS[g])
        for g in t2.FIG3A_GROUPS
    ]
    ax_leg_a.legend(handles=handles_a, loc="center left", frameon=False, fontsize=8.0, handletextpad=0.3, labelspacing=0.35)

    ax_leg_b = fig.add_subplot(gs[1, 3])
    ax_leg_b.axis("off")
    handles_b = [
        Patch(facecolor="#ef5350", edgecolor="#c62828", linewidth=0.9, label="Striosome"),
        Patch(facecolor="#ff9f1c", edgecolor="#d95f02", linewidth=0.9, label="ICj"),
        Patch(facecolor="#e377c2", edgecolor="#c51b8a", linewidth=0.9, label="NUDAP"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#cccccc", markersize=7.5, label="Matrix & STRv"),
    ]
    ax_leg_b.legend(handles=handles_b, loc="center left", frameon=False, fontsize=8.5, handletextpad=0.5, labelspacing=0.5)

    fig.text(0.01, 0.96, "A", fontsize=14, fontweight="bold", va="top")
    fig.text(0.54, 0.96, "B", fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.02, right=0.99, top=0.92, bottom=0.03)
    fig.savefig(out_dir / "fig3ab.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
