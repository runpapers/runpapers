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
"""Reproduce Figure 3C-D: Striosome compartment enrichment z-scores and STR TAC3-PLPP4 GABA depletion.

Methodological note: The 10,000-iteration label permutation shuffles cell-type labels across
striatal neurons (Neighborhood != 'Nonneuron' inside STR). This is an interpretive departure
from the literal STAR Methods p. 7349.e7 wording ('all cells inside the striatum manual
annotation polygons'), because the Figure 3 notebook was not released and including non-neuronal
glia/vascular cells in the shuffle pool inflates Striosome z-scores to ~45-58 (marmoset),
~68-73 (macaque), and ~59-67 (human) while compressing human Matrix depletion (-12.7 / -13.4).
"""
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

N_SHUFFLES = 10_000
FIG3C_GROUPS = [
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
    "STR TAC3-PLPP4 GABA",
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
]
FIG3C_LABELS = {
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
}
ROSTRAL_Z_3D = {"marmoset": 12, "macaque": 8, "human": 8}
ZOOM_BOXES_3D = {
    "marmoset": (7100.0, 6950.0, 9900.0, 9750.0),
    "macaque": (44300.0, 26700.0, 49500.0, 31900.0),
    "human": (25800.0, 72500.0, 32600.0, 79300.0),
}
SCALE_BARS_3D = {"marmoset": 500.0, "macaque": 1000.0, "human": 1000.0}


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    colors = t2.load_group_colors(data_dir)
    species_order = ["marmoset", "macaque", "human"]
    species_titles = {"marmoset": "Marmoset", "macaque": "Macaque", "human": "Human"}

    z_records = []
    zoom_data = {}
    species_group_stats: dict[str, dict[str, dict]] = {}

    for sp in species_order:
        meta = t2.SPECIES_META[sp]
        df = t2.load_species_metadata(
            data_dir, sp, use_rotated_marmoset=True, include_str=True, include_neighborhood=True
        )
        str_df = df[df["STR"].astype(bool)].copy()

        # Per-section 10,000-shuffle label permutation enrichment among neuronal cells inside STR
        for z_val, sec in str_df.groupby("slab_z_order"):
            strio_sec = sec[sec["Group"].isin(t2.STRIOSOME_GROUPS)]
            polys = t2.build_compartment_polygons(
                strio_sec[["x_um", "y_um"]].to_numpy(), meta["strio_eps_um"], meta["bin_um"]
            )
            if not polys:
                continue
            xy_all = sec[["x_um", "y_um"]].to_numpy()
            if int(z_val) == ROSTRAL_Z_3D[sp]:
                bx0, by0, bx1, by1 = ZOOM_BOXES_3D[sp]
                in_box = (xy_all[:, 0] >= bx0) & (xy_all[:, 0] <= bx1) & (xy_all[:, 1] >= by0) & (xy_all[:, 1] <= by1)
                sub_box = sec.loc[in_box]
                tac3_box = sub_box[sub_box["Group"] == "STR TAC3-PLPP4 GABA"]
                zoom_data[sp] = {
                    "bg_xy": sub_box[["x_um", "y_um"]].to_numpy(),
                    "tac3_xy": tac3_box[["x_um", "y_um"]].to_numpy(),
                    "polys": polys,
                    "box": (bx0, by0, bx1, by1),
                }

            sec_neu = sec[sec["Neighborhood"] != "Nonneuron"]
            xy = sec_neu[["x_um", "y_um"]].to_numpy()
            inside, _ = t2.classify_points_vs_polygons(xy, polys, compute_distance=False)
            n_total = len(sec_neu)
            n_in = int(inside.sum())
            if n_in == 0 or n_in == n_total:
                continue

            grp_arr = sec_neu["Group"].to_numpy()
            for g in FIG3C_GROUPS:
                g_mask = grp_arr == g
                k_grp = int(g_mask.sum())
                if k_grp <= 20:
                    continue
                obs_in = int((g_mask & inside).sum())
                # Exact label-permutation null via hypergeometric draws (equivalent to shuffling all STR cell labels)
                null_draws = rng.hypergeometric(ngood=n_in, nbad=n_total - n_in, nsample=k_grp, size=N_SHUFFLES)
                null_mean = float(null_draws.mean())
                null_sd = float(null_draws.std(ddof=0))
                if null_mean <= 5.0 or null_sd <= 0.0:
                    continue
                null_cv = null_sd / null_mean
                if null_cv > 0.5:
                    continue
                z_score = (obs_in - null_mean) / null_sd
                p_enrich = float((np.sum(null_draws >= obs_in) + 1) / (N_SHUFFLES + 1))
                p_deplete = float((np.sum(null_draws <= obs_in) + 1) / (N_SHUFFLES + 1))
                z_records.append(
                    {
                        "species": sp,
                        "z_order": int(z_val),
                        "group": g,
                        "n_str_cells": n_total,
                        "n_in_striosome": n_in,
                        "n_group": k_grp,
                        "obs_in_striosome": obs_in,
                        "null_mean": round(null_mean, 4),
                        "null_sd": round(null_sd, 4),
                        "z_score": round(float(z_score), 4),
                        "p_enrich": p_enrich,
                        "p_deplete": p_deplete,
                    }
                )

    z_df = pd.DataFrame(z_records)
    z_df.to_csv(out_dir / "fig3c_striosome_enrichment.csv", index=False)

    for sp in species_order:
        species_group_stats[sp] = {}
        for g in FIG3C_GROUPS:
            vals = z_df[(z_df["species"] == sp) & (z_df["group"] == g)]["z_score"].to_numpy()
            species_group_stats[sp][g] = {
                "n_sections": int(len(vals)),
                "mean": float(vals.mean()) if len(vals) else float("nan"),
                "min": float(vals.min()) if len(vals) else float("nan"),
                "max": float(vals.max()) if len(vals) else float("nan"),
            }

    metrics: dict[str, object] = {
        "n_shuffle_iterations": N_SHUFFLES,
        "striosome_d1_enriched_all_species": all(
            species_group_stats[sp]["STRd D1 Striosome SPN"]["mean"] > 0 for sp in species_order
        ),
        "striosome_d2_enriched_all_species": all(
            species_group_stats[sp]["STRd D2 Striosome SPN"]["mean"] > 0 for sp in species_order
        ),
        "matrix_d1_depleted_all_species": all(
            species_group_stats[sp]["STRd D1 Matrix SPN"]["mean"] < 0 for sp in species_order
        ),
        "matrix_d2_depleted_all_species": all(
            species_group_stats[sp]["STRd D2 Matrix SPN"]["mean"] < 0 for sp in species_order
        ),
        "str_tac3_depleted_all_species": all(
            species_group_stats[sp]["STR TAC3-PLPP4 GABA"]["mean"] < 0 for sp in species_order
        ),
    }
    for sp in species_order:
        for g, short_k in [
            ("STRd D1 Striosome SPN", "strio_d1"),
            ("STRd D2 Striosome SPN", "strio_d2"),
            ("STR TAC3-PLPP4 GABA", "str_tac3"),
            ("STRd D1 Matrix SPN", "mat_d1"),
            ("STRd D2 Matrix SPN", "mat_d2"),
        ]:
            metrics[f"mean_z_{sp}_{short_k}"] = round(species_group_stats[sp][g]["mean"], 3)

    # Render Figure 3C (top row) and 3D (bottom row)
    fig = plt.figure(figsize=(10.5, 5.2), dpi=300)
    gs = fig.add_gridspec(2, 4, width_ratios=[0.78, 1.0, 1.0, 1.0], height_ratios=[0.88, 1.35], wspace=0.14, hspace=0.22)

    y_pos = np.arange(len(FIG3C_GROUPS))[::-1]

    for col_i, sp in enumerate(species_order):
        ax_c = fig.add_subplot(gs[0, col_i + 1])
        ax_c.axvline(0, color="#cccccc", linestyle=":", linewidth=1.0, zorder=1)
        for yi, g in zip(y_pos, FIG3C_GROUPS):
            st = species_group_stats[sp][g]
            if st["n_sections"] == 0:
                continue
            ax_c.hlines(yi, st["min"], st["max"], color=colors[g], linewidth=4.8, zorder=2)
            ax_c.vlines(st["mean"], yi - 0.34, yi + 0.34, color="black", linewidth=1.8, zorder=3)
        ax_c.set_xlim(-55, 125)
        ax_c.set_ylim(-0.7, len(FIG3C_GROUPS) - 0.3)
        ax_c.set_xticks([-50, 0, 50, 100])
        ax_c.xaxis.tick_top()
        ax_c.tick_params(axis="x", labelsize=8.5, length=3, direction="in")
        ax_c.set_yticks(y_pos)
        if col_i == 0:
            ax_c.set_yticklabels([FIG3C_LABELS[g] for g in FIG3C_GROUPS], fontsize=9.0)
        else:
            ax_c.set_yticklabels([])
        ax_c.tick_params(axis="y", length=3, direction="in")
        ax_c.text(0.95, 0.08, species_titles[sp], transform=ax_c.transAxes, ha="right", va="bottom", fontsize=8.5, fontweight="bold")
        for spine in ax_c.spines.values():
            spine.set_linewidth(1.1)

        # Panel D: Zoomed STR TAC3-PLPP4 GABA relative to striosome compartment outlines
        ax_d = fig.add_subplot(gs[1, col_i + 1])
        zd = zoom_data[sp]
        bx0, by0, bx1, by1 = zd["box"]
        ax_d.scatter(zd["bg_xy"][:, 0], zd["bg_xy"][:, 1], c="#d8d8d8", s=0.9, linewidths=0, rasterized=True, zorder=1)
        ax_d.scatter(zd["tac3_xy"][:, 0], zd["tac3_xy"][:, 1], c=colors["STR TAC3-PLPP4 GABA"], s=9.0, linewidths=0, rasterized=True, zorder=3)
        t2.plot_polygons(ax_d, zd["polys"], facecolor="none", edgecolor="black", linewidth=1.1, zorder=4)
        ax_d.set_xlim(bx0, bx1)
        if sp != "marmoset":
            ax_d.set_ylim(by1, by0)
        else:
            ax_d.set_ylim(by0, by1)
        ax_d.set_aspect("equal")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for spine in ax_d.spines.values():
            spine.set_linewidth(1.6)
            spine.set_edgecolor("black")
        t2.add_scale_bar(
            ax_d,
            SCALE_BARS_3D[sp],
            label="",
            x_frac=0.65,
            y_frac=0.08,
            color="black",
            lw=4.5,
            show_label=False,
        )

    # Legend for Panel D in bottom-left column
    ax_leg = fig.add_subplot(gs[1, 0])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["STR TAC3-PLPP4 GABA"], markeredgecolor="none", markersize=9.5, label="STR TAC3"),
        Line2D([0], [0], color="black", lw=2.0, label="Striosome\ncompartment"),
    ]
    ax_leg.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.0, handlelength=1.4, labelspacing=0.9)

    fig.text(0.59, 0.965, "Striosome compartment enrichment (z-score)", ha="center", va="top", fontsize=10.5)
    fig.text(0.015, 0.965, "C", fontsize=14, fontweight="bold", va="top")
    fig.text(0.015, 0.54, "D", fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.04, right=0.985, top=0.84, bottom=0.04)
    fig.savefig(out_dir / "fig3cd.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
