#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S10D-G: Spatial distribution and 3 mm insets in #4, AP19 and #4, AP26
for ImOligo (S10D), Microglia (S10E), ImAstro (S10F), and Monocyte (S10G).

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np

from _track2_common import (
    MERFISH_SECTIONS,
    add_scalebar,
    get_dirs,
    load_zenodo_contours,
    load_zenodo_csv,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

# Zoom boxes in transformed coordinates matching published Figure S10D-J
# #4, AP19 has invert_x=True, invert_y=True: x in [1000, 12000] puts larger x on left (NAc core/shell)
AP19_ZOOM = (1000.0, 12000.0, -2000.0, 9000.0)
# #4, AP26 has invert_x=False, invert_y=True: x in [-10000, 1500], y in [-1000, 10500] covers GPi, AC, GPe
AP26_ZOOM = (-10000.0, 1500.0, -1000.0, 10500.0)


def render_immune_spatial_rows(
    row_specs: list[tuple[str, str, str, str, float, float]],
    data_dir: Path,
    out_path: Path,
) -> dict:
    """Render rows of (#4 AP19 overview, #4 AP26 overview, #4 AP19 zoom, #4 AP26 zoom)."""
    xy_by_sec, grp_by_sec, cnt_by_sec = {}, {}, {}
    for sec in ("#4, AP19", "#4, AP26"):
        dfz = load_zenodo_csv(data_dir, sec, usecols=["x", "y", "Group_name"])
        xy_by_sec[sec] = transform_xy(dfz[["x", "y"]].to_numpy(dtype=np.float64), sec)
        grp_by_sec[sec] = dfz["Group_name"].astype(str).to_numpy()
        cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)

    n_rows = len(row_specs)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(11.5, 3.0 * n_rows), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(n_rows, 4, width_ratios=[1.05, 0.95, 1.05, 1.05], hspace=0.28, wspace=0.14, left=0.04, right=0.98, top=0.94, bottom=0.04)

    zooms = {"#4, AP19": AP19_ZOOM, "#4, AP26": AP26_ZOOM}
    counts_out = {}

    for r, (plet, grp_name, disp_name, color, s_ov, s_zm) in enumerate(row_specs):
        counts_out[disp_name] = {}
        # Columns 0 & 1: Overviews (#4, AP19 and #4, AP26)
        ov_axes = []
        for ci, sec in enumerate(("#4, AP19", "#4, AP26")):
            ax = fig.add_subplot(gs[r, ci])
            ov_axes.append(ax)
            xy = xy_by_sec[sec]
            grp = grp_by_sec[sec]
            cnt = cnt_by_sec[sec]
            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)

            m = grp == grp_name
            counts_out[disp_name][sec] = int(np.sum(m))
            ax.scatter(xy[m, 0], xy[m, 1], c=color, s=s_ov, alpha=0.9, linewidths=0, rasterized=True, zorder=2)
            plot_contours(ax, cnt, lw=0.55, color="k")

            x0, x1, y0, y1 = zooms[sec]
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.4, edgecolor="k", facecolor="none", zorder=15)
            ax.add_patch(rect)

            ax.set_xlim(xmin - 600, xmax + 600)
            ax.set_ylim(ymax + 3200, ymin - 800)
            if MERFISH_SECTIONS[sec]["invert_x"]:
                ax.invert_xaxis()
            ax.set_aspect("equal")
            ax.axis("off")

            sb_x = (xmax - 10500.0) if MERFISH_SECTIONS[sec]["invert_x"] else (xmin + 500.0)
            add_scalebar(ax, sb_x, ymax + 2200, 10000.0, label="1 cm" if (r == 0 and ci == 0) else "", lw=2.0, fontsize=8.5, text_dy=-450)

        # Panel letter + colored dot & subtype name above column 0
        ov_axes[0].text(-0.14, 1.18, plet, transform=ov_axes[0].transAxes, fontsize=14, fontweight="bold", va="top")
        leg_h = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=10, label=disp_name)]
        ov_axes[0].legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.68, 1.00), frameon=False, fontsize=11, handletextpad=0.3)

        # Columns 2 & 3: Zoomed insets
        for ci, sec in enumerate(("#4, AP19", "#4, AP26")):
            ax = fig.add_subplot(gs[r, 2 + ci])
            xy = xy_by_sec[sec]
            grp = grp_by_sec[sec]
            cnt = cnt_by_sec[sec]
            x0, x1, y0, y1 = zooms[sec]
            in_box = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
            m = in_box & (grp == grp_name)
            counts_out[disp_name][f"{sec}_zoom"] = int(np.sum(m))
            ax.scatter(xy[m, 0], xy[m, 1], c=color, s=s_zm, alpha=0.92, linewidths=0, rasterized=True, zorder=2)
            plot_contours(ax, cnt, lw=0.7, color="k", xlim=(x0, x1), ylim=(y0, y1))

            ax.set_xlim(x0, x1)
            ax.set_ylim(y1 + 1200, y0)
            if MERFISH_SECTIONS[sec]["invert_x"]:
                ax.invert_xaxis()
            ax.set_aspect("equal")
            ax.axis("off")

            sb_x = (x1 - 3000.0) if MERFISH_SECTIONS[sec]["invert_x"] else x0
            add_scalebar(ax, sb_x, y1 + 750, 3000.0, label="3 mm" if (r == 0 and ci == 0) else "", lw=2.0, fontsize=8.5, text_dy=-260)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return counts_out


def main() -> None:
    data_dir, out_dir = get_dirs()
    row_specs = [
        ("D", "ImOligo", "ImOligo", "#808000", 0.14, 0.35),
        ("E", "Microglia", "Microglia", "#B02169", 0.25, 0.70),
        ("F", "ImAstro", "ImAstro", "#0000FF", 0.22, 0.65),
        ("G", "Monocyte", "Monocyte", "#e6194B", 1.2, 4.5),
    ]
    counts = render_immune_spatial_rows(row_specs, data_dir, out_dir / "figs10defg.png")
    im_o = counts["ImOligo"]["#4, AP26"]
    mic = counts["Microglia"]["#4, AP26"]
    im_a = counts["ImAstro"]["#4, AP26"]
    mon = counts["Monocyte"]["#4, AP26"]
    write_metrics(
        out_dir,
        {
            "cell_counts": counts,
            "n_subtypes_shown": 4,
            "imoligo_most_abundant_of_4": bool(im_o > im_a and im_o > mic and im_o > mon),
            "monocyte_sparsest_of_4": bool(mon < mic and mon < im_a and mon < im_o and mon > 0),
        },
    )


if __name__ == "__main__":
    main()
