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
"""Reproduce Figure S2A: Comparative spatial maps of 6 major classes in adjacent #4 AP19 MERFISH+ vs Stereo-seq."""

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
import matplotlib.pyplot as plt
import numpy as np


SIX_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN LGE GABA",
    "Immune",
    "OPC-Oligo",
    "CN MGE GABA",
]
TEN_CLASSES = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "OPC-Oligo",
    "Vascular",
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    # Load MERFISH+ Donor #4 AP19 using exact Zenodo spatial orientation (-45 deg, reverse_coord, invert_x, invert_y)
    info = tc.MERFISH_BY_KEY["d4_ap19"]
    dm = tc.load_merfish_obs(data_dir, "d4_ap19", ["Class"], need_spatial=True)
    z_xy, _ = tc.load_zenodo_csv_xy_and_contours(data_dir, "d4_ap19")
    m_xy = tc.transform_xy(z_xy if z_xy is not None else dm["X_spatial"], float(info["rot_deg"]), bool(info["reverse_coord"]))
    m_cls = dm["Class"]

    # Load & classify Stereo-seq Donor #4 AP19, crop to outer AP19 tissue contour, then rot -40 deg
    # (matching Broad_celltype_MERFISH_Stereo_seq_spatialMaps_SuppFig1.ipynb).
    keep_idx, s_cls_full, _, _, _ = tc.annotate_stereoseq_classes_from_hmba(
        data_dir, ss_sample_key="d4_ap19", min_ngenes=138, allowed_classes=TEN_CLASSES
    )
    ss_fp = data_dir / str(tc.STEREOSEQ_BY_KEY["d4_ap19"]["filename"])
    with h5py.File(ss_fp, "r") as f:
        s_xy_all = f["obsm"]["spatial"][:].astype(np.float64)
        s_sm_all = tc.read_h5_col(f["obs"], "SpatialModule_annotation")
    tissue_mask_all = tc.stereoseq_ap19_tissue_mask(data_dir, s_xy_all, s_sm_all)
    in_tissue = tissue_mask_all[keep_idx]
    s_xy_raw = s_xy_all[keep_idx][in_tissue]
    s_cls = s_cls_full[in_tissue]
    s_xy = tc.rotate_xy(s_xy_raw, -40.0)

    fig = plt.figure(figsize=(16.5, 7.6), dpi=300, facecolor="white")
    fig.text(0.01, 0.96, "A", fontsize=17, fontweight="bold", va="top")
    fig.text(0.26, 0.95, "MERFISH spatial map", fontsize=14, ha="center", va="top")
    fig.text(0.75, 0.95, "Stereo-seq spatial map", fontsize=14, ha="center", va="top")

    # Vertical dashed divider
    div_ax = fig.add_axes([0.495, 0.04, 0.01, 0.90])
    div_ax.plot([0.5, 0.5], [0, 1], ls="--", color="gray", lw=2.0)
    div_ax.set_xlim(0, 1)
    div_ax.set_ylim(0, 1)
    div_ax.axis("off")

    metrics: dict[str, object] = {
        "n_classes_compared": len(SIX_CLASSES),
        "merfish_n_cells": int(len(m_cls)),
        "stereoseq_n_cells": int(len(s_cls_full)),
        "stereoseq_n_cells_cropped": int(len(s_cls)),
    }

    # Plot 2x3 grid on left (MERFISH+) and 2x3 grid on right (Stereo-seq)
    pt_sz_m = {"Astro-Epen": 0.12, "CN CGE GABA": 1.2, "CN LGE GABA": 0.12, "Immune": 0.35, "OPC-Oligo": 0.08, "CN MGE GABA": 0.9}
    pt_sz_s = {"Astro-Epen": 0.25, "CN CGE GABA": 1.2, "CN LGE GABA": 0.25, "Immune": 0.45, "OPC-Oligo": 0.20, "CN MGE GABA": 1.0}

    for side_i, (xy, cls_arr, x_base, pt_map, inv_x, inv_y, sb_len) in enumerate([
        (m_xy, m_cls, 0.02, pt_sz_m, True, True, 10000.0),
        (s_xy, s_cls, 0.515, pt_sz_s, False, False, 20000.0),
    ]):
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        dx = xmax - xmin
        dy = ymax - ymin
        for idx, c in enumerate(SIX_CLASSES):
            row = idx // 3
            col = idx % 3
            ax = fig.add_axes([x_base + col * 0.156, 0.49 - row * 0.43, 0.15, 0.39])
            m = cls_arr == c
            if side_i == 0:
                ax.scatter(xy[::4, 0], xy[::4, 1], c="#c8c8c8", s=0.05, linewidths=0, rasterized=True, zorder=1)
            else:
                # Render non-class background grey cells visibly inside the cropped Stereo-seq contour
                bg_xy = xy[~m]
                ax.scatter(bg_xy[::2, 0], bg_xy[::2, 1], c="#d8d8d8", s=0.14, linewidths=0, rasterized=True, zorder=1)
            ax.scatter(xy[m, 0], xy[m, 1], c=tc.CLASS_CMAP[c], s=pt_map[c], linewidths=0, rasterized=True, zorder=3)
            ax.set_xlim(xmin - 0.03 * dx, xmax + 0.03 * dx)
            ax.set_ylim(ymin - 0.06 * dy, ymax + 0.14 * dy)
            if inv_x:
                ax.invert_xaxis()
            if inv_y:
                ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")

            # Legend circle + class label at top-left of each subplot
            ax.scatter([0.08], [0.96], transform=ax.transAxes, s=85, color=tc.CLASS_CMAP[c], clip_on=False)
            ax.text(0.16, 0.96, c, transform=ax.transAxes, fontsize=9.5, va="center", ha="left")

            tag = "merfish" if side_i == 0 else "stereoseq"
            metrics[f"{tag}_{c.lower().replace(' ', '_').replace('-', '_')}_pct"] = round(
                100.0 * float(m.sum()) / float(len(cls_arr)), 3
            )

            # 1 cm scale bar on bottom-right panel of each side
            if idx == 5:
                if inv_x:
                    sx0 = xmin + 0.05 * dx
                    sx1 = sx0 + sb_len
                else:
                    sx1 = xmax - 0.05 * dx
                    sx0 = sx1 - sb_len
                sy = ymax + 0.09 * dy if inv_y else ymin - 0.02 * dy
                ax.plot([sx0, sx1], [sy, sy], color="k", lw=2.2, clip_on=False)
                ax.text((sx0 + sx1) / 2.0, sy, "1 cm", ha="center", va="bottom", fontsize=9, clip_on=False)

    tc.save_figure(out_dir, "figs2a", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
