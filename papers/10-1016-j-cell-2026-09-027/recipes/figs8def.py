#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S8D-F: Spatial distributions across all 6 human MERFISH+ sections for
COP and OPC (S8D), Astrocyte and Ependymal (S8E), and Endo, SMC, Pericyte, VLMC (S8F).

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
import matplotlib.gridspec as gridspec
import numpy as np

from _track2_common import (
    CLUSTER_CMAP,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    extract_region_contours_from_obs,
    get_dirs,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    load_zenodo_csv,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

CONTOUR_REGIONS = (
    "Caudate",
    "Putamen",
    "NAC_shell",
    "NAC_core",
    "GPe",
    "GPi",
    "White_matter",
    "BNST",
    "Thalamus",
    "anterior_commissure",
    "Olfactory_area",
    "IsCj",
    "Ependymal_zone",
    "Surrounding layers",
)


def plot_subtype_strip(
    fig,
    gs_slot,
    subtype: str,
    color: str,
    xy_by_sec: dict,
    grp_by_sec: dict,
    cnt_by_sec: dict,
    show_sec_titles: bool = False,
    panel_letter: str = "",
) -> None:
    gs_sub = gridspec.GridSpecFromSubplotSpec(
        1, 6, subplot_spec=gs_slot, width_ratios=[0.95, 0.85, 1.0, 0.95, 0.85, 1.1], wspace=0.05
    )
    rng = np.random.default_rng(0)
    axes = []
    for i, sec in enumerate(SIX_SECTION_ORDER):
        ax = fig.add_subplot(gs_sub[i])
        axes.append(ax)
        xy = xy_by_sec[sec]
        grp = grp_by_sec[sec]
        cnt = cnt_by_sec[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        # Subsample background cells slightly for fast crisp 300-DPI rendering
        bg_idx = rng.choice(len(xy), size=min(len(xy), 120000), replace=False)
        ax.scatter(xy[bg_idx, 0], xy[bg_idx, 1], c="#f2f2f2", s=0.06, linewidths=0, rasterized=True, zorder=1)

        m = grp == subtype
        if np.any(m):
            pt_size = 0.25 if np.sum(m) < 25000 else 0.12
            ax.scatter(xy[m, 0], xy[m, 1], c=color, s=pt_size, alpha=0.85, linewidths=0, rasterized=True, zorder=2)

        plot_contours(ax, cnt, lw=0.45, color="k")
        ax.set_xlim(xmin - 600, xmax + 600)
        ax.set_ylim(ymax + 3500, ymin - 800)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")

        if show_sec_titles:
            ax.set_title(sec, fontsize=7.5, pad=2)
        sb_x = 0.5 * (xmin + xmax) - 5000.0
        add_scalebar(
            ax,
            sb_x,
            ymax + 2400,
            10000.0,
            label="1 cm" if i == 0 else "",
            lw=1.8,
            fontsize=7,
            text_dy=-500,
        )

    # Colored dot + subtype title centered above the 6-section strip
    pos_l = axes[0].get_position()
    pos_r = axes[-1].get_position()
    cx = 0.5 * (pos_l.x0 + pos_r.x1)
    cy = max(pos_l.y1, pos_r.y1) + 0.008
    leg_h = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=9, label=subtype)]
    fig.legend(
        handles=leg_h,
        loc="lower center",
        bbox_to_anchor=(cx, cy - 0.003),
        frameon=False,
        fontsize=10.5,
        handletextpad=0.25,
    )
    if panel_letter:
        axes[0].text(-0.18, 1.18, panel_letter, transform=axes[0].transAxes, fontsize=13, fontweight="bold", va="top")


def main() -> None:
    data_dir, out_dir = get_dirs()

    xy_by_sec, grp_by_sec, cnt_by_sec = {}, {}, {}
    counts_by_subtype: dict[str, dict[str, int]] = {}
    subtypes = ["COP", "OPC", "Astrocyte", "Ependymal", "Endo", "SMC", "Pericyte", "VLMC"]
    for st in subtypes:
        counts_by_subtype[st] = {}

    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=True)
        xy_by_sec[sec] = transform_xy(xy_raw, sec)
        grp = obs["Group"].astype(str).to_numpy()
        grp_by_sec[sec] = grp
        if MERFISH_SECTIONS[sec]["in_zenodo"]:
            cnt_raw = load_zenodo_contours(data_dir, sec)
            cnt_by_sec[sec] = transform_contours(cnt_raw, sec)
        else:
            reg = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
            cnt_raw = extract_region_contours_from_obs(xy_raw, reg, CONTOUR_REGIONS, grid_step=140.0, min_area_px=35.0)
            cnt_by_sec[sec] = transform_contours(cnt_raw, sec)
        for st in subtypes:
            counts_by_subtype[st][sec] = int(np.sum(grp == st))

    # Render Figure S8D-F (4 rows x 2 strips of 6 sections)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(18.5, 11.2), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(4, 2, hspace=0.34, wspace=0.06, left=0.025, right=0.985, top=0.93, bottom=0.03)

    strip_specs = [
        (0, 0, "COP", CLUSTER_CMAP["COP"], True, "D"),
        (0, 1, "OPC", CLUSTER_CMAP["OPC"], False, ""),
        (1, 0, "Astrocyte", "#e6a40a", False, "E"),
        (1, 1, "Ependymal", "#8F6B04", False, ""),
        (2, 0, "Endo", "#009dff", False, "F"),
        (2, 1, "SMC", "#b2f705", False, ""),
        (3, 0, "Pericyte", "#f032e6", False, ""),
        (3, 1, "VLMC", "#f7810b", False, ""),
    ]
    for r, c, st, col, show_t, plet in strip_specs:
        plot_subtype_strip(
            fig, gs[r, c], st, col, xy_by_sec, grp_by_sec, cnt_by_sec, show_sec_titles=show_t, panel_letter=plet
        )

    fig.savefig(out_dir / "figs8def.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    totals = {st: int(sum(counts_by_subtype[st].values())) for st in subtypes}
    # Check Ependymal enrichment in #4, AP19 Ependymal_zone
    metrics = {
        "n_sections": 6,
        "subtype_counts_by_section": counts_by_subtype,
        "subtype_totals": totals,
        "ependymal_ap19_count": counts_by_subtype["Ependymal"]["#4, AP19"],
        "ependymal_ap19_share_pct": 100.0 * counts_by_subtype["Ependymal"]["#4, AP19"] / max(totals["Ependymal"], 1),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
