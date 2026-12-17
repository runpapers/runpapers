#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "opencv-python-headless>=4.9",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 2D-E: 60-cell-type spatial maps across 4 A-P sections and #1 AP34 putamen SPN zoom."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


FOUR_SECTIONS = ["d3_ap18", "d4_ap19", "d4_ap26", "d1_ap34"]
CONTOUR_KEYS = [
    "Caudate",
    "Putamen",
    "NAC_shell",
    "NAC_core",
    "Gpi",
    "Gpe",
    "Internal_Capsule",
    "BNST",
    "anterior_commissure",
    "Thalamus",
    "whitematter(Olfactory area)",
    "IsCj",
]
# Exact zoom box in transformed #1 AP34 coordinates from Figure_Main_MSN_Spatialmap_mainFig2.ipynb Cell 32:
# patches.Rectangle([4000, 8000], 7000, -7000) -> x in [4000, 11000], y in [1000, 8000]
ZOOM_XMIN, ZOOM_XMAX = 4000.0, 11000.0
ZOOM_YMIN, ZOOM_YMAX = 1000.0, 8000.0


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(15.5, 9.4), dpi=300, facecolor="white")

    metrics: dict[str, object] = {
        "n_sections_2d": len(FOUR_SECTIONS),
        "zoom_box_um": [ZOOM_XMIN, ZOOM_YMIN, ZOOM_XMAX, ZOOM_YMAX],
    }

    ap34_cache = {}
    # Top row: Figure 2D (4 A-P sections)
    widths = [0.21, 0.23, 0.21, 0.25]
    x_starts = [0.02, 0.24, 0.48, 0.70]

    for idx, sk in enumerate(FOUR_SECTIONS):
        info = tc.MERFISH_BY_KEY[sk]
        d = tc.load_merfish_obs(
            data_dir,
            sk,
            ["Group", "MatrixStriosome_annotation", "GlobalSpatialModule_annotation"],
            need_spatial=True,
        )
        # Use Zenodo CSV (x, y) when overlaying Zenodo contours so frame matches 1:1
        z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
        raw_xy = z_xy if z_xy is not None else d["X_spatial"]

        rot_deg = float(info["rot_deg"])
        rev = bool(info["reverse_coord"])
        xy = tc.transform_xy(raw_xy, rot_deg, rev)
        cnt = tc.transform_contours(z_cnt, rot_deg, rev) if z_cnt is not None else {}

        groups = d["Group"]
        n = len(groups)
        ax = fig.add_axes([x_starts[idx], 0.45, widths[idx], 0.48])

        # Exact author layered Z-order and dot-size hierarchy
        # (NeuronaCellsSpatialMap_proportion_SuppFig3.ipynb Cell 16-17 & Figure_Main_MSN_Spatialmap_mainFig2.ipynb Cell 25):
        # tiny glia underneath, GP neurons prominent (GPi Core/Shell largest), and SPN subtypes
        # layered in exact curated order (D1 Matrix, D1 Striosome, and STRv D1 on top) so NAc (red),
        # Pu/Ca (royal blue + cyan), and GPi (orange) pop vividly matching published Figure 2D.
        curated_layers: list[tuple[str, float, float]] = [
            ("Oligo OPALIN", 0.04, 2.0),
            ("ImOligo", 0.06, 2.0),
            ("Oligo PLEKHG1", 0.14, 2.0),
            ("COP", 0.14, 2.0),
            ("OPC", 0.14, 2.0),
            ("Astrocyte", 0.08, 2.1),
            ("Ependymal", 0.10, 2.1),
            ("ImAstro", 0.08, 2.1),
            ("B cells", 0.10, 2.1),
            ("BAM", 0.10, 2.1),
            ("Endo", 0.08, 2.1),
            ("VLMC", 0.25, 2.1),
            ("Pericyte", 0.15, 2.1),
            ("SMC", 0.25, 2.1),
            ("Microglia", 0.25, 2.1),
            ("Monocyte", 0.20, 2.1),
            ("T cells", 0.20, 2.1),
            ("GPe MEIS2-SOX6 GABA", 0.85, 3.0),
            ("GPe SOX6-CTXND1 GABA", 0.85, 3.0),
            ("GPe-NDB-SI LHX6-LHX8-GBX1 GABA", 0.85, 3.0),
            ("GPin-BF Cholinergic GABA", 0.85, 3.0),
            ("GPi Core", 1.80, 3.2),
            ("GPi Shell", 1.80, 3.2),
            ("STR D1D2 Hybrid MSN", 0.65, 4.0),
            ("STRd D2 StrioMat Hybrid MSN", 0.65, 4.0),
            ("STRv D1 NUDAP MSN", 0.65, 4.0),
            ("STRd D2 Striosome MSN", 0.35, 4.1),
            ("STRd D2 Matrix MSN", 0.55, 4.2),
            ("STRd D1 Striosome MSN", 0.80, 4.3),
            ("STRd D1 Matrix MSN", 1.00, 4.4),
            ("STRv D2 MSN", 0.55, 4.5),
            ("STRv D1 MSN", 1.15, 4.6),
        ]
        curated_names = {nm for nm, _, _ in curated_layers}
        # Remaining non-SPN/non-GP neuronal clusters underneath curated foreground layers
        rem_mask = ~np.isin(groups, list(curated_names))
        if np.any(rem_mask):
            sub_xy = xy[rem_mask]
            sub_col = np.array([tc.CLUSTER_CMAP.get(g, "#888888") for g in groups[rem_mask]], dtype=object)
            p_l = rng.permutation(len(sub_col))
            ax.scatter(
                sub_xy[p_l, 0], sub_xy[p_l, 1], c=sub_col[p_l],
                s=0.45, linewidths=0, rasterized=True, zorder=2.5,
            )
        for grp_nm, pt_sz, zord in curated_layers:
            mask_l = groups == grp_nm
            if not np.any(mask_l):
                continue
            sub_xy = xy[mask_l]
            ax.scatter(
                sub_xy[:, 0], sub_xy[:, 1], c=tc.CLUSTER_CMAP.get(grp_nm, "#888888"),
                s=pt_sz, linewidths=0, rasterized=True, zorder=zord,
            )
        tc.plot_contours(ax, cnt, lw=0.75, color="k", keys=CONTOUR_KEYS, zorder=6)

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        ax.set_xlim(xmin - 400, xmax + 400)
        ax.set_ylim(ymin - 400, ymax + 2600)

        if bool(info["invert_x"]):
            ax.invert_xaxis()
        if bool(info["invert_y"]):
            ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title(str(info["label"]), fontsize=12, pad=4)

        # Region labels matching Figure 2D
        gsm = d["GlobalSpatialModule_annotation"]
        region_tags = [("Caudate", "Ca"), ("Putamen", "Pu"), ("GPe", "GPe"), ("GPi", "GPi")]
        if sk in ("d3_ap18", "d4_ap19"):
            m_nac = (gsm == "NAC_shell") | (gsm == "NAC_core")
            if np.any(m_nac):
                cx, cy = np.median(xy[m_nac], axis=0)
                ax.text(cx, cy, "NAc", color="white", fontsize=11, fontweight="bold", ha="center", va="center", zorder=8)
        for col_name, short_lbl in region_tags:
            m_r = gsm == col_name
            if int(m_r.sum()) > 5000:
                cx, cy = np.median(xy[m_r], axis=0)
                ax.text(cx, cy, short_lbl, color="white", fontsize=11, fontweight="bold", ha="center", va="center", zorder=8)

        if sk == "d1_ap34":
            # Dashed white zoom box in Putamen matching Figure 2D
            rect = patches.Rectangle(
                (ZOOM_XMIN, ZOOM_YMIN),
                ZOOM_XMAX - ZOOM_XMIN,
                ZOOM_YMAX - ZOOM_YMIN,
                fill=False,
                edgecolor="white",
                linestyle="--",
                linewidth=2.0,
                zorder=9,
            )
            ax.add_patch(rect)
            # 1 cm = 10,000 um scale bar cleanly below section
            sb_x = xmax - 10200
            sb_y = ymax + 2200
            ax.plot([sb_x, sb_x + 10000], [sb_y, sb_y], color="k", lw=2.5, zorder=10, clip_on=False)
            ax.text(sb_x + 5000, sb_y - 350, "1 cm", ha="center", va="bottom", fontsize=11, clip_on=False)

            ap34_cache = {
                "xy": xy,
                "groups": groups,
                "ms": d["MatrixStriosome_annotation"],
                "cnt": cnt,
            }

        metrics[f"fig2d_{sk}_n_cells"] = int(n)
        metrics[f"fig2d_{sk}_n_groups"] = int(len(set(groups.tolist())))

    fig.text(0.02, 0.96, "D", fontsize=17, fontweight="bold", va="top")
    fig.text(0.46, 0.96, "All cell types", fontsize=15, ha="center", va="top")

    # Bottom row: Figure 2E enlarged putamen zoom (#1 AP34)
    xy34 = ap34_cache["xy"]
    grp34 = ap34_cache["groups"]
    ms34 = ap34_cache["ms"]

    # Regenerate striosome contours on #1 AP34 via cv2.findContours (100 um grid)
    strio_cnt = tc.extract_contours_from_mask_points(
        xy34, ms34, ["Striosome"], grid_step=100.0, min_area_px=12.0, dilate_px=2
    )

    in_box = (
        (xy34[:, 0] >= ZOOM_XMIN)
        & (xy34[:, 0] <= ZOOM_XMAX)
        & (xy34[:, 1] >= ZOOM_YMIN)
        & (xy34[:, 1] <= ZOOM_YMAX)
    )
    xy_z = xy34[in_box]
    grp_z = grp34[in_box]
    metrics["fig2e_zoom_total_cells"] = int(in_box.sum())

    e_specs = [
        ("D1 SPN", ["STRd D1 Striosome MSN", "STRd D1 Matrix MSN"], [0.16, 0.08, 0.30, 0.32]),
        ("D2 SPN", ["STRd D2 Striosome MSN", "STRd D2 Matrix MSN"], [0.54, 0.08, 0.30, 0.32]),
    ]
    fig.text(0.11, 0.42, "E", fontsize=17, fontweight="bold", va="top")

    for title, pair, pos in e_specs:
        ax = fig.add_axes(pos)
        # Light gray background cells
        ax.scatter(xy_z[:, 0], xy_z[:, 1], c="#e8e8e8", s=0.6, linewidths=0, rasterized=True, zorder=1)
        # Overlay SPN pair (striosome then matrix, or shuffled together)
        mask_pair = np.isin(grp_z, pair)
        sub_xy = xy_z[mask_pair]
        sub_grp = grp_z[mask_pair]
        sub_col = np.array([tc.CLUSTER_CMAP[g] for g in sub_grp], dtype=object)
        p2 = rng.permutation(len(sub_grp))
        ax.scatter(sub_xy[p2, 0], sub_xy[p2, 1], c=sub_col[p2], s=3.2, linewidths=0, rasterized=True, zorder=3)

        # Striosome contours clipped inside zoom box
        for poly in strio_cnt.get("Striosome", []):
            ax.plot(poly[:, 0], poly[:, 1], color="#333333", lw=0.8, zorder=5)

        ax.set_xlim(ZOOM_XMIN, ZOOM_XMAX)
        ax.set_ylim(ZOOM_YMAX, ZOOM_YMIN)  # invert_y=True
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_linestyle("--")
            spine.set_linewidth(1.2)
            spine.set_edgecolor("k")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=13, pad=6)

        # Legend below axis
        for li, g in enumerate(pair):
            short_g = tc.to_short_group(g)
            metrics[f"fig2e_zoom_{short_g.lower().replace(' ', '_')}_count"] = int((grp_z == g).sum())
            ly = -0.11 - li * 0.09
            ax.scatter([0.12], [ly], transform=ax.transAxes, s=90, color=tc.CLUSTER_CMAP[g], clip_on=False)
            ax.text(0.19, ly, short_g, transform=ax.transAxes, fontsize=10.5, va="center", ha="left")

        if title == "D2 SPN":
            # 2.5 mm = 2500 um scale bar cleanly below D2 SPN panel
            sb_x0 = ZOOM_XMAX - 2500.0
            sb_y0 = ZOOM_YMAX + 750.0
            ax.plot([sb_x0, ZOOM_XMAX], [sb_y0, sb_y0], color="k", lw=2.2, clip_on=False)
            ax.text((sb_x0 + ZOOM_XMAX) / 2.0, sb_y0 - 150.0, "2.5 mm", ha="center", va="bottom", fontsize=10, clip_on=False)

    tc.save_figure(out_dir, "fig2de", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
