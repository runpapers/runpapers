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
"""Reproduce Figure S6C: Spatial distributions of D1+ and D2+ SPNs across all 6 human MERFISH+ sections."""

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
import matplotlib.pyplot as plt
import numpy as np


D1_TYPES = ["STRd D1 Striosome MSN", "STRd D1 Matrix MSN", "STRv D1 MSN"]
D2_TYPES = ["STRd D2 Striosome MSN", "STRd D2 Matrix MSN", "STRv D2 MSN"]
CONTOUR_KEYS = [
    "Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe",
    "Internal_Capsule", "BNST", "anterior_commissure", "Thalamus",
    "whitematter(Olfactory area)", "IsCj",
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(16.5, 9.2), dpi=300, facecolor="white")
    fig.text(0.01, 0.97, "C", fontsize=18, fontweight="bold", va="top")

    # Top row legend (D1 SPNs) & bottom row legend (D2 SPNs)
    for row_i, (grp_list, ly) in enumerate([(D1_TYPES, 0.93), (D2_TYPES, 0.45)]):
        ax_l = fig.add_axes([0.16, ly, 0.68, 0.045])
        ax_l.set_xlim(0, 12)
        ax_l.set_ylim(0, 2)
        ax_l.axis("off")
        for gi, g in enumerate(grp_list):
            cx = 0.6 + gi * 4.0
            ax_l.scatter([cx], [1.0], s=130, color=tc.CLUSTER_CMAP[g], edgecolors="none")
            ax_l.text(cx + 0.35, 1.0, tc.to_final_group(g), ha="left", va="center", fontsize=11)

    metrics: dict[str, object] = {"n_sections": len(tc.MERFISH_SAMPLES)}

    for si, s in enumerate(tc.MERFISH_SAMPLES):
        sk = str(s["key"])
        lbl = str(s["label"])
        d = tc.load_merfish_obs(
            data_dir,
            sk,
            ["Group", "GlobalSpatialModule_annotation", "MatrixStriosome_annotation"],
            need_spatial=True,
        )
        z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
        rot_deg = float(s["rot_deg"])
        rev = bool(s["reverse_coord"])
        xy = tc.transform_xy(z_xy if z_xy is not None else d["X_spatial"], rot_deg, rev)
        gsm = d["GlobalSpatialModule_annotation"]
        if z_cnt is not None:
            cnt = tc.transform_contours(z_cnt, rot_deg, rev)
            use_keys = CONTOUR_KEYS
        else:
            target_r = [r for r in ["Caudate", "Putamen", "NAC_shell", "NAC_core", "GPe", "GPi", "White_matter"] if np.any(gsm == r)]
            cnt = tc.extract_contours_from_mask_points(xy, gsm, target_r, grid_step=140.0, min_area_px=15.0, dilate_px=2)
            use_keys = target_r

        # Internal striosome black contours inside Caudate and Putamen across all 6 sections
        in_dstr = np.isin(gsm, ["Caudate", "Putamen"])
        ms_dstr = np.where(in_dstr, d["MatrixStriosome_annotation"], "")
        strio_cnt = tc.extract_contours_from_mask_points(
            xy, ms_dstr, ["Striosome"], grid_step=120.0, min_area_px=10.0, dilate_px=2
        )

        grps = d["Group"]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        dx, dy = xmax - xmin, ymax - ymin

        for row_i, (grp_list, y_bot) in enumerate([(D1_TYPES, 0.51), (D2_TYPES, 0.04)]):
            ax = fig.add_axes([0.02 + si * 0.161, y_bot, 0.152, 0.39])
            ax.scatter(xy[::5, 0], xy[::5, 1], c="#ebebeb", s=0.04, linewidths=0, rasterized=True, zorder=1)
            m = np.isin(grps, grp_list)
            sub_xy = xy[m]
            sub_col = np.array([tc.CLUSTER_CMAP[g] for g in grps[m]], dtype=object)
            p = rng.permutation(len(sub_col))
            ax.scatter(sub_xy[p, 0], sub_xy[p, 1], c=sub_col[p], s=0.95, linewidths=0, rasterized=True, zorder=3)
            tc.plot_contours(ax, strio_cnt, lw=0.45, color="k", keys=["Striosome"], zorder=5)
            tc.plot_contours(ax, cnt, lw=0.55, color="k", keys=use_keys, zorder=6)

            ax.set_xlim(xmin - 0.03 * dx, xmax + 0.03 * dx)
            ax.set_ylim(ymin - 0.03 * dy, ymax + 0.14 * dy)
            if bool(s["invert_x"]):
                ax.invert_xaxis()
            if bool(s["invert_y"]):
                ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")

            # 1 cm scale bar below each section
            if bool(s["invert_x"]):
                sx0 = xmax - 0.05 * dx
                sx1 = sx0 - 10000.0
            else:
                sx0 = xmin + 0.05 * dx
                sx1 = sx0 + 10000.0
            sy = ymax + 0.08 * dy
            ax.plot([sx0, sx1], [sy, sy], color="k", lw=2.0, clip_on=False)
            if si == 0:
                ax.text((sx0 + sx1) / 2.0, sy - 0.02 * dy, "1 cm", ha="center", va="bottom", fontsize=9.5, clip_on=False)

            if row_i == 0:
                fig.text(0.02 + si * 0.161 + 0.076, 0.495, lbl, ha="center", va="center", fontsize=11)

        metrics[f"{sk}_d1_spn_count"] = int(np.isin(grps, D1_TYPES).sum())
        metrics[f"{sk}_d2_spn_count"] = int(np.isin(grps, D2_TYPES).sum())
        metrics[f"{sk}_d2_to_d1_ratio"] = round(
            float(np.isin(grps, D2_TYPES).sum()) / max(float(np.isin(grps, D1_TYPES).sum()), 1.0), 4
        )

    tc.save_figure(out_dir, "figs6c", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
