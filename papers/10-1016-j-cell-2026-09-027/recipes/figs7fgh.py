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
"""Reproduce Figure S7F, S7G, and S7H: GP marker spatial maps (3 posterior sections) and #3 AP34 GPi/GPe zooms."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


POST_KEYS = ["d4_ap26", "d3_ap34", "d1_ap34"]
S7F_GENES = ["RAB3B", "CHRNA2", "GFRA1", "CBLN1"]
CONTOUR_KEYS = [
    "Caudate", "Putamen", "Gpi", "Gpe", "Internal_Capsule", "BNST", "anterior_commissure", "Thalamus",
]


def region_bbox_from_points(xy: np.ndarray, mask: np.ndarray, pad_frac: float = 0.25, min_pad: float = 900.0):
    pts = xy[mask]
    # Use 2nd-98th percentile to exclude isolated boundary outliers so zoom frames the main nucleus tightly
    xmin, ymin = np.percentile(pts, 2.0, axis=0)
    xmax, ymax = np.percentile(pts, 98.0, axis=0)
    dx = max((xmax - xmin) * pad_frac, min_pad)
    dy = max((ymax - ymin) * pad_frac, min_pad)
    return (float(xmin - dx), float(ymin - dy), float(xmax + dx), float(ymax + dy))


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    # Load 3 posterior sections (#4 AP26, #3 AP34, #1 AP34)
    sec_cache = {}
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap26")
    g_indices = {g: all_genes.index(g) for g in S7F_GENES}

    for sk in POST_KEYS:
        info = tc.MERFISH_BY_KEY[sk]
        fp = data_dir / str(info["filename"])
        with h5py.File(fp, "r") as f:
            grps = tc.read_h5_col(f["obs"], "Group")
            gsm = tc.read_h5_col(f["obs"], "GlobalSpatialModule_annotation")
            xy_h5 = f["obsm"]["X_spatial"][:].astype(np.float64)
            expr = {g: f["X"][:, gi].astype(np.float64) for g, gi in g_indices.items()}

        z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
        rot_deg = float(info["rot_deg"])
        rev = bool(info["reverse_coord"])
        xy = tc.transform_xy(z_xy if z_xy is not None else xy_h5, rot_deg, rev)
        if z_cnt is not None:
            cnt = tc.transform_contours(z_cnt, rot_deg, rev)
            use_keys = CONTOUR_KEYS
        else:
            target_r = [r for r in ["Putamen", "GPe", "GPi", "White_matter", "Surrounding layers"] if np.any(gsm == r)]
            cnt = tc.extract_contours_from_mask_points(xy, gsm, target_r, grid_step=140.0, min_area_px=15.0, dilate_px=2)
            use_keys = target_r

        sec_cache[sk] = {
            "xy": xy,
            "groups": grps,
            "gsm": gsm,
            "expr": expr,
            "cnt": cnt,
            "use_keys": use_keys,
            "info": info,
        }

    fig = plt.figure(figsize=(16.5, 13.8), dpi=300, facecolor="white")

    # =========================================================================
    # Panel S7F (top 2x2 grid of genes, each showing #4 AP26, #3 AP34, #1 AP34)
    # =========================================================================
    fig.text(0.01, 0.985, "F", fontsize=18, fontweight="bold", va="top")

    gene_positions = [
        ("RAB3B", 0.025, 0.69),
        ("CHRNA2", 0.515, 0.69),
        ("GFRA1", 0.025, 0.40),
        ("CBLN1", 0.515, 0.40),
    ]
    metrics: dict[str, object] = {
        "s7f_genes": S7F_GENES,
        "s7f_sections": [str(tc.MERFISH_BY_KEY[sk]["label"]) for sk in POST_KEYS],
    }

    for g, bx, by in gene_positions:
        fig.text(bx + 0.21, by + 0.265, g, fontsize=13.5, style="italic", ha="center", va="center")
        for si, (sk, sub_w, x_off) in enumerate([
            ("d4_ap26", 0.13, 0.0),
            ("d3_ap34", 0.135, 0.135),
            ("d1_ap34", 0.145, 0.278),
        ]):
            sd = sec_cache[sk]
            xy = sd["xy"]
            vals = sd["expr"][g]
            # Exact SuppFig4 ISH rendering (Gene_expressionMap_allMERFISH_samples_ISH_scheme_SuppFig4.ipynb):
            # expN = clip((exp - p1) / (p99 - p1), 0, 1), tiny pale-lavender background s=0.03 for low/zero cells,
            # and dynamic dot size s = szmin + (expN^1.8)*(szmax - szmin) in coolwarm/red for expressing cells.
            p1, p99 = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
            denom = max(p99 - p1, 1e-6)
            exp_n = np.clip((vals - p1) / denom, 0.0, 1.0)
            szmin, szmax = 0.02, 0.34

            ax = fig.add_axes([bx + x_off, by, sub_w, 0.24])
            # Pale-lavender tissue background (low/zero cells) matching published Figure S7F
            ax.scatter(
                xy[:, 0], xy[:, 1], c="#d6d8ec",
                s=0.028, linewidths=0, rasterized=True, zorder=1,
            )
            pos = np.where(exp_n > 0.20)[0]
            if len(pos) > 0:
                pos_order = pos[np.argsort(exp_n[pos], kind="mergesort")]
                e_pos = exp_n[pos_order]
                sz = szmin + (e_pos ** 1.8) * (szmax - szmin)
                ax.scatter(
                    xy[pos_order, 0], xy[pos_order, 1], c=e_pos, cmap="coolwarm",
                    vmin=0.0, vmax=1.0, s=sz, linewidths=0, rasterized=True, zorder=3,
                )
            tc.plot_contours(ax, sd["cnt"], lw=0.55, color="k", keys=sd["use_keys"], zorder=6)

            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)
            dx, dy = xmax - xmin, ymax - ymin
            ax.set_xlim(xmin - 0.03 * dx, xmax + 0.03 * dx)
            ax.set_ylim(ymax + 0.12 * dy, ymin - 0.03 * dy)
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")

            # 1 cm scale bar
            sx0 = xmin + 0.05 * dx
            sy = ymax + 0.07 * dy
            ax.plot([sx0, sx0 + 10000.0], [sy, sy], color="k", lw=2.0, clip_on=False)
            if g == "RAB3B":
                ax.set_title(str(sd["info"]["label"]), fontsize=10, pad=2)
                if si == 0:
                    ax.text(sx0 + 5000.0, sy - 0.02 * dy, "1 cm", ha="center", va="bottom", fontsize=9, clip_on=False)

            gsm = sd["gsm"]
            for reg_k in ("GPe", "GPi", "Putamen"):
                mr = gsm == reg_k
                if np.any(mr):
                    metrics[f"s7f_{g.lower()}_{sk}_{reg_k.lower()}_mean"] = round(float(vals[mr].mean()), 4)

        # Colorbar at top-right of each gene block
        ax_cb = fig.add_axes([bx + 0.435, by + 0.15, 0.010, 0.10])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="coolwarm"), cax=ax_cb)
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=8.5)

    # =========================================================================
    # Panels S7G (bottom-left) & S7H (bottom-right): #3 AP34 GPi and GPe spatial maps + 3 mm zooms
    # =========================================================================
    sd34 = sec_cache["d3_ap34"]
    xy34 = sd34["xy"]
    grp34 = sd34["groups"]
    gsm34 = sd34["gsm"]
    cnt34 = sd34["cnt"]
    keys34 = sd34["use_keys"]

    xmin34, ymin34 = xy34.min(axis=0)
    xmax34, ymax34 = xy34.max(axis=0)
    dx34, dy34 = xmax34 - xmin34, ymax34 - ymin34

    # --- Panel S7G: GPi Shell & GPi Core ---
    fig.text(0.01, 0.34, "G", fontsize=18, fontweight="bold", va="top")
    ax_gleg = fig.add_axes([0.10, 0.31, 0.30, 0.035])
    ax_gleg.set_xlim(0, 10)
    ax_gleg.set_ylim(0, 2)
    ax_gleg.axis("off")
    for li, gname in enumerate(["GPi Shell", "GPi Core"]):
        ax_gleg.scatter([1.0 + li * 4.5], [1.0], s=120, color=tc.CLUSTER_CMAP[gname])
        ax_gleg.text(1.7 + li * 4.5, 1.0, gname, va="center", ha="left", fontsize=11)

    gpi_bb = region_bbox_from_points(xy34, gsm34 == "GPi", pad_frac=0.22, min_pad=1200.0)
    ax_g1 = fig.add_axes([0.025, 0.05, 0.21, 0.25])
    ax_g1.scatter(xy34[::5, 0], xy34[::5, 1], c="#f0f0f0", s=0.05, linewidths=0, rasterized=True, zorder=1)
    for gname in ["GPi Core", "GPi Shell"]:
        m = grp34 == gname
        ax_g1.scatter(xy34[m, 0], xy34[m, 1], c=tc.CLUSTER_CMAP[gname], s=3.0 if gname == "GPi Shell" else 2.2, linewidths=0, rasterized=True, zorder=4 if gname == "GPi Shell" else 3)
        metrics[f"s7g_d3_ap34_{gname.lower().replace(' ', '_')}_count"] = int(m.sum())
    tc.plot_contours(ax_g1, cnt34, lw=0.8, color="k", keys=keys34, zorder=6)
    ax_g1.add_patch(patches.Rectangle((gpi_bb[0], gpi_bb[1]), gpi_bb[2] - gpi_bb[0], gpi_bb[3] - gpi_bb[1], fill=False, edgecolor="k", lw=1.8, zorder=8))
    ax_g1.set_xlim(xmin34 - 0.03 * dx34, xmax34 + 0.03 * dx34)
    ax_g1.set_ylim(ymax34 + 0.14 * dy34, ymin34 - 0.03 * dy34)
    ax_g1.plot([xmin34 + 500, xmin34 + 10500], [ymax34 + 0.09 * dy34, ymax34 + 0.09 * dy34], color="k", lw=2.2)
    ax_g1.text(xmin34 + 5500, ymax34 + 0.06 * dy34, "1 cm", ha="center", va="bottom", fontsize=10)
    ax_g1.set_aspect("equal", adjustable="box")
    ax_g1.axis("off")

    ax_g2 = fig.add_axes([0.255, 0.05, 0.21, 0.25])
    in_gpi = (xy34[:, 0] >= gpi_bb[0]) & (xy34[:, 0] <= gpi_bb[2]) & (xy34[:, 1] >= gpi_bb[1]) & (xy34[:, 1] <= gpi_bb[3])
    ax_g2.scatter(xy34[in_gpi][::4, 0], xy34[in_gpi][::4, 1], c="#f2f2f2", s=0.4, linewidths=0, rasterized=True, zorder=1)
    for gname in ["GPi Core", "GPi Shell"]:
        m = in_gpi & (grp34 == gname)
        ax_g2.scatter(xy34[m, 0], xy34[m, 1], c=tc.CLUSTER_CMAP[gname], s=14.0, linewidths=0, rasterized=True, zorder=4 if gname == "GPi Shell" else 3)
    tc.plot_contours(ax_g2, cnt34, lw=1.0, color="k", keys=keys34, zorder=6)
    ax_g2.set_xlim(gpi_bb[0], gpi_bb[2])
    ax_g2.set_ylim(gpi_bb[3], gpi_bb[1])
    sb_y = gpi_bb[3] + 0.07 * (gpi_bb[3] - gpi_bb[1])
    ax_g2.plot([gpi_bb[0] + 400, gpi_bb[0] + 3400], [sb_y, sb_y], color="k", lw=2.2, clip_on=False)
    ax_g2.text(gpi_bb[0] + 1900, sb_y - 0.02 * (gpi_bb[3] - gpi_bb[1]), "3 mm", ha="center", va="bottom", fontsize=10, clip_on=False)
    ax_g2.set_aspect("equal", adjustable="box")
    ax_g2.axis("off")

    # --- Panel S7H: CN LHX6-GBX1, GPe MEIS2-SOX6, GPe SOX6-CTXND1 ---
    fig.text(0.505, 0.34, "H", fontsize=18, fontweight="bold", va="top")
    h_groups = [
        ("GPe-NDB-SI LHX6-LHX8-GBX1 GABA", "CN LHX6-GBX1"),
        ("GPe MEIS2-SOX6 GABA", "GPe MEIS2-SOX6"),
        ("GPe SOX6-CTXND1 GABA", "GPe SOX6-CTXND1"),
    ]
    ax_hleg = fig.add_axes([0.55, 0.305, 0.41, 0.045])
    ax_hleg.set_xlim(0, 12)
    ax_hleg.set_ylim(0, 2)
    ax_hleg.axis("off")
    for li, (raw_g, disp_g) in enumerate(h_groups):
        ax_hleg.scatter([0.4 + li * 4.0], [1.0], s=120, color=tc.CLUSTER_CMAP[raw_g])
        ax_hleg.text(1.0 + li * 4.0, 1.0, disp_g, va="center", ha="left", fontsize=10)

    # Tight ~7.5 mm dorsal-central GPe zoom square matching published Figure S7H and its 3 mm scalebar ratio
    gpe_pts = xy34[gsm34 == "GPe"]
    gpe_x2, gpe_y2 = np.percentile(gpe_pts, 2.0, axis=0)
    gpe_x98, gpe_y98 = np.percentile(gpe_pts, 98.0, axis=0)
    zoom_w = 7600.0
    gx0 = float(gpe_x2 + 0.08 * (gpe_x98 - gpe_x2))
    gy0 = float(gpe_y2 - 300.0)
    gpe_bb = (gx0, gy0, gx0 + zoom_w, gy0 + zoom_w)
    raw_h_list = [g for g, _ in h_groups]
    ax_h1 = fig.add_axes([0.525, 0.05, 0.21, 0.25])
    ax_h1.scatter(xy34[::5, 0], xy34[::5, 1], c="#f0f0f0", s=0.05, linewidths=0, rasterized=True, zorder=1)
    mh = np.isin(grp34, raw_h_list)
    sub_xy = xy34[mh]
    sub_col = np.array([tc.CLUSTER_CMAP[g] for g in grp34[mh]], dtype=object)
    ph = rng.permutation(len(sub_col))
    ax_h1.scatter(sub_xy[ph, 0], sub_xy[ph, 1], c=sub_col[ph], s=1.6, linewidths=0, rasterized=True, zorder=3)
    tc.plot_contours(ax_h1, cnt34, lw=0.8, color="k", keys=keys34, zorder=6)
    ax_h1.add_patch(patches.Rectangle((gpe_bb[0], gpe_bb[1]), gpe_bb[2] - gpe_bb[0], gpe_bb[3] - gpe_bb[1], fill=False, edgecolor="k", lw=1.8, zorder=8))
    ax_h1.set_xlim(xmin34 - 0.03 * dx34, xmax34 + 0.03 * dx34)
    ax_h1.set_ylim(ymax34 + 0.14 * dy34, ymin34 - 0.03 * dy34)
    ax_h1.plot([xmin34 + 500, xmin34 + 10500], [ymax34 + 0.09 * dy34, ymax34 + 0.09 * dy34], color="k", lw=2.2)
    ax_h1.text(xmin34 + 5500, ymax34 + 0.06 * dy34, "1 cm", ha="center", va="bottom", fontsize=10)
    ax_h1.set_aspect("equal", adjustable="box")
    ax_h1.axis("off")

    ax_h2 = fig.add_axes([0.755, 0.05, 0.21, 0.25])
    in_gpe = (xy34[:, 0] >= gpe_bb[0]) & (xy34[:, 0] <= gpe_bb[2]) & (xy34[:, 1] >= gpe_bb[1]) & (xy34[:, 1] <= gpe_bb[3])
    ax_h2.scatter(xy34[in_gpe][::4, 0], xy34[in_gpe][::4, 1], c="#f2f2f2", s=0.4, linewidths=0, rasterized=True, zorder=1)
    mh2 = in_gpe & np.isin(grp34, raw_h_list)
    sub_xy2 = xy34[mh2]
    sub_col2 = np.array([tc.CLUSTER_CMAP[g] for g in grp34[mh2]], dtype=object)
    ph2 = rng.permutation(len(sub_col2))
    ax_h2.scatter(sub_xy2[ph2, 0], sub_xy2[ph2, 1], c=sub_col2[ph2], s=11.0, linewidths=0, rasterized=True, zorder=3)
    tc.plot_contours(ax_h2, cnt34, lw=1.0, color="k", keys=keys34, zorder=6)
    ax_h2.set_xlim(gpe_bb[0], gpe_bb[2])
    ax_h2.set_ylim(gpe_bb[3], gpe_bb[1])
    sb_y2 = gpe_bb[3] + 0.07 * (gpe_bb[3] - gpe_bb[1])
    ax_h2.plot([gpe_bb[0] + 400, gpe_bb[0] + 3400], [sb_y2, sb_y2], color="k", lw=2.2, clip_on=False)
    ax_h2.text(gpe_bb[0] + 1900, sb_y2 - 0.02 * (gpe_bb[3] - gpe_bb[1]), "3 mm", ha="center", va="bottom", fontsize=10, clip_on=False)
    ax_h2.set_aspect("equal", adjustable="box")
    ax_h2.axis("off")

    for raw_g, disp_g in h_groups:
        metrics[f"s7h_d3_ap34_{disp_g.lower().replace(' ', '_').replace('-', '_')}_count"] = int((grp34 == raw_g).sum())

    tc.save_figure(out_dir, "figs7fgh", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
