# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2B: Laminar localization of GPin-BF Cholinergic GABA cells in marmoset."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from _bg_spatial_t1 import (
    GROUP_COLORS,
    REGION_COLORS,
    draw_scalebar,
    load_manual_annotation_polygons,
    load_species_obs,
    write_metrics,
)

MARMOSET_Z_PLANES = [21, 22, 23, 25]
ZOOM_BOXES: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {
    21: ((2200.0, 5700.0), (-10000.0, -7000.0)),
    22: ((2200.0, 5700.0), (-12000.0, -9000.0)),
    23: ((2200.0, 5700.0), (-12000.0, -8800.0)),
    25: ((3000.0, 6500.0), (-11000.0, -7800.0)),
}
TARGET_GROUP = "GPin-BF Cholinergic GABA"
OUTLINE_REGIONS = ("STR", "GPe", "GPi")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    obs = load_species_obs(
        data_dir,
        "marmoset",
        qc=True,
        need_coords=True,
        need_specimen=True,
        mmc_cols=("Group",),
        z_filter=MARMOSET_Z_PLANES,
    )

    fig, axes = plt.subplots(1, len(MARMOSET_Z_PLANES), figsize=(14.8, 5.0), dpi=300)
    plt.subplots_adjust(wspace=0.06, left=0.04, right=0.96, top=0.72, bottom=0.10)

    total_zoom_gpin = 0
    total_zoom_cells = 0
    total_outside_gpin = 0
    total_outside_cells = 0
    per_section_zoom_counts: list[int] = []

    for idx, z in enumerate(MARMOSET_Z_PLANES):
        ax = axes[idx]
        sec = obs[obs["z_order"] == z]
        barcode = str(sec["brain_section_barcode"].iloc[0])
        (zx0, zx1), (zy0, zy1) = ZOOM_BOXES[z]

        in_zoom = (
            (sec["x_um"] >= zx0)
            & (sec["x_um"] <= zx1)
            & (sec["y_um"] >= zy0)
            & (sec["y_um"] <= zy1)
        )
        fg_all = sec[sec["Group"] == TARGET_GROUP]
        fg_zoom = sec[in_zoom & (sec["Group"] == TARGET_GROUP)]

        total_zoom_gpin += int(len(fg_zoom))
        total_zoom_cells += int(in_zoom.sum())
        total_outside_gpin += int(len(fg_all) - len(fg_zoom))
        total_outside_cells += int(len(sec) - int(in_zoom.sum()))
        per_section_zoom_counts.append(int(len(fg_zoom)))

        # Main zoomed panel
        sec_zoom = sec[in_zoom]
        ax.scatter(
            sec_zoom["x_um"],
            sec_zoom["y_um"],
            c="#d0d0d0",
            s=1.0,
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        for region in OUTLINE_REGIONS:
            polys = load_manual_annotation_polygons(
                data_dir, "marmoset", barcode, region, swap_coords=True, rotate_midline=True, scale_factor=1.0
            )
            for poly in polys:
                ring = np.vstack([poly, poly[:1]]) if not np.allclose(poly[0], poly[-1]) else poly
                ax.plot(ring[:, 0], ring[:, 1], color=REGION_COLORS[region], lw=1.5, zorder=2)

        ax.scatter(
            fg_zoom["x_um"],
            fg_zoom["y_um"],
            c=GROUP_COLORS[TARGET_GROUP],
            s=22,
            edgecolors="white",
            linewidths=0.35,
            rasterized=True,
            zorder=4,
        )

        ax.set_xlim(zx0, zx1)
        ax.set_ylim(zy0, zy1)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        draw_scalebar(
            ax,
            length_data=1000.0,
            label="1 mm",
            loc="lower left",
            pad_x=0.07,
            pad_y=0.07,
            lw=1.6,
            fontsize=9.0,
        )

        # Label GPe and GPi inside the first panel matching published Figure 2B
        if idx == 0:
            if gpe_polys := load_manual_annotation_polygons(
                data_dir, "marmoset", barcode, "GPe", swap_coords=True, rotate_midline=True, scale_factor=1.0
            ):
                ax.text(zx0 + 0.78 * (zx1 - zx0), zy0 + 0.62 * (zy1 - zy0), "GPe", color="#111111", fontsize=11.0, ha="center", va="center", zorder=5)
            if gpi_polys := load_manual_annotation_polygons(
                data_dir, "marmoset", barcode, "GPi", swap_coords=True, rotate_midline=True, scale_factor=1.0
            ):
                c_gpi = gpi_polys[0].mean(axis=0)
                ax.text(c_gpi[0], c_gpi[1] - 250.0, "GPi", color="#111111", fontsize=11.0, ha="center", va="center", zorder=5)

        # Position complete-section inset cleanly above upper-right of the zoomed scatter cloud
        ax_ins = inset_axes(
            ax,
            width="42%",
            height="46%",
            loc="upper right",
            bbox_to_anchor=(0.02, 0.30, 1.0, 1.0),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        ax_ins.scatter(
            sec["x_um"],
            sec["y_um"],
            c="#cccccc",
            s=0.15,
            alpha=0.4,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        for region in OUTLINE_REGIONS:
            polys = load_manual_annotation_polygons(
                data_dir, "marmoset", barcode, region, swap_coords=True, rotate_midline=True, scale_factor=1.0
            )
            for poly in polys:
                ring = np.vstack([poly, poly[:1]]) if not np.allclose(poly[0], poly[-1]) else poly
                ax_ins.plot(ring[:, 0], ring[:, 1], color=REGION_COLORS[region], lw=0.75, zorder=2)

        rect = Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            linewidth=0.95,
            edgecolor="black",
            facecolor="none",
            linestyle="--",
            zorder=4,
        )
        ax_ins.add_patch(rect)
        ax_ins.set_aspect("equal", adjustable="box")
        draw_scalebar(ax_ins, length_data=1000.0, label="", loc="lower left", pad_x=0.08, pad_y=0.08, lw=0.9)
        ax_ins.set_xticks([])
        ax_ins.set_yticks([])
        for sp_name in ax_ins.spines.values():
            sp_name.set_linewidth(0.85)
            sp_name.set_color("#222222")
        ax_ins.set_facecolor("white")

    # Panel label, species label, and R -> C arrow
    fig.text(0.012, 0.94, "B", fontsize=20, fontweight="bold")
    fig.text(0.045, 0.94, "Marmoset — GPin-BF Cholinergic GABA", fontsize=12, fontweight="bold", color="#222222")
    fig.text(0.045, 0.04, "R", fontsize=11, fontweight="bold", va="center")
    fig.text(0.955, 0.04, "C", fontsize=11, fontweight="bold", va="center", ha="right")
    arrow_ax = fig.add_axes([0.065, 0.025, 0.87, 0.03])
    arrow_ax.annotate("", xy=(1.0, 0.5), xytext=(0.0, 0.5), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    arrow_ax.axis("off")

    fig.savefig(out_dir / "fig2b.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    zoom_frac = total_zoom_gpin / max(total_zoom_cells, 1)
    outside_frac = total_outside_gpin / max(total_outside_cells, 1)
    enrich_ratio = zoom_frac / max(outside_frac, 1e-12)

    write_metrics(
        out_dir,
        {
            "n_marmoset_sections": len(MARMOSET_Z_PLANES),
            "gpin_bf_chol_zoom_count": total_zoom_gpin,
            "gpin_bf_chol_total_4sections": total_zoom_gpin + total_outside_gpin,
            "gpin_bf_chol_zoom_enrichment_ratio": round(float(enrich_ratio), 3),
            "gpin_bf_chol_gp_lamina_enriched": bool(zoom_frac > outside_frac),
            "gpin_bf_chol_present_in_all_4_sections": bool(all(c > 0 for c in per_section_zoom_counts)),
        },
    )


if __name__ == "__main__":
    main()
