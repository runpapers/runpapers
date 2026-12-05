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
"""Reproduce Figure 3E: OT ICj Granule cells inside ICj/ICjM masks vs scattered exo-compartment cells."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

# Ventral striatum / olfactory tubercle crop windows matching Figure 3E (x0, y0, x1, y1 in microns)
VENTRAL_BOXES_3E = {
    "marmoset": (4400.0, 4200.0, 8900.0, 7250.0),
    "macaque": (38200.0, 31500.0, 46800.0, 36500.0),
    "human": (7800.0, 77500.0, 24200.0, 90200.0),
}


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    species_order = ["marmoset", "macaque", "human"]
    exo_stats = {}
    view_cache = {}
    rows = []

    for sp in species_order:
        meta = t2.SPECIES_META[sp]
        df = t2.load_species_metadata(data_dir, sp, use_rotated_marmoset=True, include_str=True)
        icj_all = df[df["Group"] == "OT ICj Granule"].copy()
        tot_icj = len(icj_all)
        in_icj = 0
        rostral_polys = []

        for z_val, grp in icj_all.groupby("slab_z_order"):
            xy = grp[["x_um", "y_um"]].to_numpy()
            polys = t2.build_section_compartment_polygons(grp, meta["icj_eps_um"], meta["bin_um"])
            if int(z_val) == meta["rostral_z"]:
                rostral_polys = polys
            if not polys:
                continue
            inside, _ = t2.classify_points_vs_polygons(xy, polys, compute_distance=False)
            in_icj += int(inside.sum())

        exo_n = tot_icj - in_icj
        exo_pct = 100.0 * exo_n / float(tot_icj) if tot_icj > 0 else 0.0
        exo_stats[sp] = {
            "total_icj_cells": tot_icj,
            "inside_icj_cells": in_icj,
            "exo_icj_cells": exo_n,
            "exo_icj_pct": round(exo_pct, 2),
        }
        rows.append({"species": sp, **exo_stats[sp], "icj_eps_um": meta["icj_eps_um"], "bin_um": meta["bin_um"]})

        # Prepare rostral ventral view
        sec = df[df["slab_z_order"] == meta["rostral_z"]]
        bx0, by0, bx1, by1 = VENTRAL_BOXES_3E[sp]
        in_box = (sec["x_um"] >= bx0) & (sec["x_um"] <= bx1) & (sec["y_um"] >= by0) & (sec["y_um"] <= by1)
        sub_box = sec.loc[in_box]
        bg_box = sub_box[sub_box["STR"].astype(bool) & (sub_box["Group"] != "OT ICj Granule")]
        icj_box = sub_box[sub_box["Group"] == "OT ICj Granule"]
        view_cache[sp] = {
            "bg_xy": bg_box[["x_um", "y_um"]].to_numpy(),
            "icj_xy": icj_box[["x_um", "y_um"]].to_numpy(),
            "polys": rostral_polys,
            "box": (bx0, by0, bx1, by1),
        }

    pd.DataFrame(rows).to_csv(out_dir / "fig3e_icj_exo_summary.csv", index=False)

    metrics = {
        "human_exo_icj_highest": (
            exo_stats["human"]["exo_icj_pct"] > exo_stats["marmoset"]["exo_icj_pct"]
            and exo_stats["human"]["exo_icj_pct"] > exo_stats["macaque"]["exo_icj_pct"]
        ),
        "exo_icj_pct_marmoset": exo_stats["marmoset"]["exo_icj_pct"],
        "exo_icj_pct_macaque": exo_stats["macaque"]["exo_icj_pct"],
        "exo_icj_pct_human": exo_stats["human"]["exo_icj_pct"],
        "n_icj_marmoset": exo_stats["marmoset"]["total_icj_cells"],
        "n_icj_macaque": exo_stats["macaque"]["total_icj_cells"],
        "n_icj_human": exo_stats["human"]["total_icj_cells"],
    }

    # Render Figure 3E matching published 2-column layout (Marmoset/Macaque left, Human right)
    fig = plt.figure(figsize=(8.6, 5.6), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.38], height_ratios=[1.0, 1.0], wspace=0.08, hspace=0.22)

    ax_marm = fig.add_subplot(gs[0, 0])
    ax_mac = fig.add_subplot(gs[1, 0])
    ax_hum = fig.add_subplot(gs[:, 1])

    for ax, sp, title, pt_s in [
        (ax_marm, "marmoset", "Marmoset", 1.5),
        (ax_mac, "macaque", "Macaque", 1.1),
        (ax_hum, "human", "Human", 1.1),
    ]:
        vc = view_cache[sp]
        bx0, by0, bx1, by1 = vc["box"]
        ax.scatter(vc["bg_xy"][:, 0], vc["bg_xy"][:, 1], c="#d8d8d8", s=0.45, linewidths=0, rasterized=True, zorder=1)
        ax.scatter(vc["icj_xy"][:, 0], vc["icj_xy"][:, 1], c="#f07800", s=pt_s, linewidths=0, rasterized=True, zorder=3)
        t2.plot_polygons(ax, vc["polys"], facecolor="none", edgecolor="black", linewidth=1.15, zorder=4, smooth=True)
        ax.set_xlim(bx0, bx1)
        if sp != "marmoset":
            ax.set_ylim(by1, by0)
        else:
            ax.set_ylim(by0, by1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=10.5, pad=4)
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
            spine.set_edgecolor("black")

    # Anatomical callouts matching published Figure 3E
    ax_marm.annotate("ICjM", xy=(5200, 6500), xytext=(6000, 6500), fontsize=9.5, va="center",
                     arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_mac.annotate("ICjM", xy=(40100, 32600), xytext=(41400, 32600), fontsize=9.5, va="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_hum.annotate("ICjM", xy=(8950, 82200), xytext=(9500, 79000), fontsize=9.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_hum.annotate("granule\ncells", xy=(13600, 83500), xytext=(17500, 79500), fontsize=9.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_hum.annotate("", xy=(19000, 83200), xytext=(17500, 80300),
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_hum.annotate("ICjs", xy=(12500, 88200), xytext=(9200, 89450), fontsize=9.5, va="center",
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))
    ax_hum.annotate("", xy=(17400, 88600), xytext=(10500, 89450),
                    arrowprops=dict(arrowstyle="-", color="black", lw=1.0))

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#f07800", markersize=9.5, label="OT ICj Granule"),
        Line2D([0], [0], color="black", lw=1.6, label="ICj compartment"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.01), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.015, 0.97, "E", fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.11)
    fig.savefig(out_dir / "fig3e.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
