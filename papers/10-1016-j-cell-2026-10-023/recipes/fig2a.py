# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2A: Dorsal vs ventral spatial segregation of striatal cholinergic Groups."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _bg_spatial_t1 import (
    GROUP_COLORS,
    REGION_COLORS,
    draw_scalebar,
    load_manual_annotation_polygons,
    load_species_obs,
    write_metrics,
)

SPECIES_CONFIG = [
    ("Marmoset", "marmoset", 12, True, 1.0, False, 0.45, 0.36, 30),
    ("Macaque", "macaque", 8, False, 20.0, True, 0.16, 0.28, 22),
    ("Human", "human", 8, False, 20.0, True, 0.12, 0.22, 18),
]
STR_CHOL_GROUPS = ("STRd Cholinergic GABA", "STR Cholinergic GABA")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), dpi=300)
    plt.subplots_adjust(wspace=0.06, left=0.04, right=0.84, top=0.88, bottom=0.08)

    dorsal_shifts: dict[str, float] = {}
    counts_metrics: dict[str, int] = {}

    for idx, (label, sp, z_plane, rot_mid, scale_f, inv_y, bg_s, bg_a, fg_s) in enumerate(SPECIES_CONFIG):
        ax = axes[idx]
        sec = load_species_obs(
            data_dir,
            sp,
            qc=True,
            need_coords=True,
            need_specimen=True,
            mmc_cols=("Group",),
            z_filter=(z_plane,),
        )

        # Background tissue cells rendered cleanly so surrounding BG silhouette matches published Figure 2A
        ax.scatter(
            sec["x_um"],
            sec["y_um"],
            c="#c2c2c2",
            s=bg_s,
            alpha=bg_a,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )

        # STR outline
        key = str(sec["brain_section_barcode"].iloc[0]) if sp == "marmoset" else str(z_plane)
        str_polys = load_manual_annotation_polygons(
            data_dir, sp, key, "STR", swap_coords=True, rotate_midline=rot_mid, scale_factor=scale_f
        )
        for poly in str_polys:
            ax.plot(poly[:, 0], poly[:, 1], color=REGION_COLORS["STR"], lw=2.0, zorder=2)

        # Foreground cholinergic Groups
        med_y: dict[str, float] = {}
        for grp in STR_CHOL_GROUPS:
            fg = sec[sec["Group"] == grp]
            counts_metrics[f"{sp}_{grp.split()[0].lower()}_chol_n"] = int(len(fg))
            med_y[grp] = float(fg["y_um"].median())
            ax.scatter(
                fg["x_um"],
                fg["y_um"],
                c=GROUP_COLORS[grp],
                s=fg_s,
                edgecolors="white",
                linewidths=0.45,
                rasterized=True,
                zorder=4,
            )

        # Positive shift = STRd Cholinergic GABA is strictly dorsal to STR Cholinergic GABA
        # (Marmoset: +y is dorsal; Macaque/Human: inverted y, so -y is dorsal)
        if inv_y:
            shift = med_y["STR Cholinergic GABA"] - med_y["STRd Cholinergic GABA"]
        else:
            shift = med_y["STRd Cholinergic GABA"] - med_y["STR Cholinergic GABA"]
        dorsal_shifts[sp] = float(shift)

        if inv_y:
            ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title(label, fontsize=12, fontweight="bold", pad=4)
        draw_scalebar(
            ax,
            length_data=2000.0,
            label="2 mm",
            loc="lower left",
            pad_x=0.08,
            pad_y=0.06,
            lw=1.5,
            fontsize=9.0,
        )
        del sec
        gc.collect()

    # Legend matching published Figure 2A (including GPin-BF Cholinergic GABA for Figure 2B continuity)
    legend_groups = [
        "STRd Cholinergic GABA",
        "STR Cholinergic GABA",
        "GPin-BF Cholinergic GABA",
    ]
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GROUP_COLORS[g], markeredgecolor="#444444", markeredgewidth=0.4, markersize=8.0, label=g)
        for g in legend_groups
    ]
    fig.legend(
        handles=handles,
        title="Group",
        loc="center left",
        bbox_to_anchor=(0.845, 0.52),
        frameon=False,
        fontsize=9.0,
        title_fontsize=10.0,
    )
    fig.text(0.012, 0.92, "A", fontsize=20, fontweight="bold")
    fig.savefig(out_dir / "fig2a.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "marmoset_strd_chol_dorsal_shift_um": round(dorsal_shifts["marmoset"], 2),
        "macaque_strd_chol_dorsal_shift_um": round(dorsal_shifts["macaque"], 2),
        "human_strd_chol_dorsal_shift_um": round(dorsal_shifts["human"], 2),
        "marmoset_strd_chol_dorsal_to_str_chol": bool(dorsal_shifts["marmoset"] > 0.0),
        "macaque_strd_chol_dorsal_to_str_chol": bool(dorsal_shifts["macaque"] > 0.0),
        "human_strd_chol_dorsal_to_str_chol": bool(dorsal_shifts["human"] > 0.0),
        "all_three_species_dorsal_bias": bool(all(v > 0.0 for v in dorsal_shifts.values())),
    }
    metrics.update(counts_metrics)
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
