#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S17G-I (Berackey et al., Cell 2026):
Enlarged Oligo OPALIN spatial distributions across the striosome-matrix border
for #3 AP18 (G), #4 AP19 (H), and #4 AP26 (I) (1.5 mm scale bars).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    extract_striosome_contours,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    load_zenodo_palette,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

S17_ZOOMS = [
    {"key": "D3_AP18", "title": "#3, AP18", "letter": "G", "zoom_frac": (0.45, 0.02, 0.36, 0.28)},
    {"key": "D4_AP19", "title": "#4, AP19", "letter": "H", "zoom_frac": (0.50, 0.42, 0.33, 0.30)},
    {"key": "D4_AP26", "title": "#4, AP26", "letter": "I", "zoom_xywh": (-100.0, -1200.0, 10000.0, 7000.0)},
]


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    palette = load_zenodo_palette(data_dir)
    oligo_col = palette.get("Oligo OPALIN", "#d205cf")

    fig = plt.figure(figsize=(14.5, 4.8), dpi=300)
    sec_metrics = {}

    for col, spec in enumerate(S17_ZOOMS):
        key = spec["key"]
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, xy_d = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        xy_raw = load_zenodo_csv_xy(data_dir, key)
        if xy_raw is None:
            xy_raw = xy_d
        cnt_raw = load_zenodo_contours(data_dir, key)
        xy, cnt = transform_xy_and_contours(xy_raw, cnt_raw, float(meta["rot_deg"]), bool(meta["reverse_coord"]))

        is_strio = (obs["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
        is_oligo = (obs["Group"].astype(str) == "Oligo OPALIN").to_numpy()
        scnts = extract_striosome_contours(xy, is_strio, resc=100.0, min_pts=4)

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        if "zoom_xywh" in spec:
            bx, by, bw, bh = spec["zoom_xywh"]
        else:
            fx, fy, fw, fh = spec["zoom_frac"]
            bx = (xmax - (fx + fw) * (xmax - xmin)) if bool(meta["invert_x"]) else (xmin + fx * (xmax - xmin))
            by = ymin + fy * (ymax - ymin)
            bw = fw * (xmax - xmin)
            bh = fh * (ymax - ymin)

        in_b = (xy[:, 0] >= bx) & (xy[:, 0] <= bx + bw) & (xy[:, 1] >= by) & (xy[:, 1] <= by + bh)

        ax = fig.add_axes([0.04 + col * 0.325, 0.12, 0.28, 0.74])
        ax.scatter(xy[in_b, 0], xy[in_b, 1], s=0.06, c="#ececec", linewidths=0, rasterized=True)
        # Pale blue shading inside striosomes
        m_st = in_b & is_strio
        ax.scatter(xy[m_st, 0], xy[m_st, 1], s=0.15, c="#7b8df5", alpha=0.22, linewidths=0, rasterized=True)
        # Oligo OPALIN foreground
        m_ol = in_b & is_oligo
        ax.scatter(xy[m_ol, 0], xy[m_ol, 1], s=0.65, c=oligo_col, linewidths=0, rasterized=True)

        if cnt:
            for lbl in ("Caudate", "Putamen", "Internal_Capsule", "Gpe"):
                if lbl in cnt:
                    arrs = cnt[lbl] if isinstance(cnt[lbl], list) else [cnt[lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        mb = (a[:, 0] >= bx) & (a[:, 0] <= bx + bw) & (a[:, 1] >= by) & (a[:, 1] <= by + bh)
                        if np.any(mb):
                            ax.scatter(a[mb, 0], a[mb, 1], s=0.35, c="k", linewidths=0)
        for c in scnts:
            cc = np.vstack([c, c[0]])
            mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
            if np.any(mb):
                ax.plot(cc[:, 0], cc[:, 1], c="k", lw=0.75)

        # 1.5 mm = 1500 um scale bar cleanly below the clipped zoom frame
        sb_x0 = (bx + 400.0) if bool(meta["invert_x"]) else (bx + bw - 1900.0)
        ax.plot([sb_x0, sb_x0 + 1500.0], [by + bh + 350.0, by + bh + 350.0], c="k", lw=2.2, clip_on=False)
        ax.text(sb_x0 + 750.0, by + bh + 520.0, "1.5 mm", ha="center", va="top", fontsize=8.5, clip_on=False)

        ax.set_xlim(bx, bx + bw)
        ax.set_ylim(by + bh, by)
        if bool(meta["invert_x"]):
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.scatter([], [], c=oligo_col, s=55, label=f"Oligo OPALIN ({spec['title']})")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.5, handletextpad=0.3)
        fig.text(0.015 + col * 0.325, 0.90, spec["letter"], fontsize=15, fontweight="bold")

        n_ol_in = int((m_ol & is_strio).sum())
        n_ol_out = int((m_ol & ~is_strio).sum())
        n_st_tot = int(m_st.sum())
        n_mat_tot = int((in_b & ~is_strio).sum())
        frac_in = n_ol_in / max(n_st_tot, 1)
        frac_out = n_ol_out / max(n_mat_tot, 1)
        sec_metrics[key] = {
            "label": spec["title"],
            "zoom_total_cells": int(in_b.sum()),
            "zoom_oligo_opalin_cells": int(m_ol.sum()),
            "zoom_oligo_opalin_in_striosome": n_ol_in,
            "zoom_oligo_opalin_outside_striosome": n_ol_out,
            "zoom_oligo_opalin_depleted_in_striosome": bool(frac_out > frac_in),
            "zoom_striosome_cells": n_st_tot,
            "zoom_box_xywh": [round(float(bx), 1), round(float(by), 1), round(float(bw), 1), round(float(bh), 1)],
        }

    fig.savefig(out_dir / "figs17ghi.png", dpi=300)
    plt.close(fig)
    all_dep = all(v["zoom_oligo_opalin_depleted_in_striosome"] for v in sec_metrics.values())
    save_metrics(out_dir, {"sections": sec_metrics, "n_sections_shown": 3, "all_3_sections_oligo_opalin_enriched_outside_striosome": bool(all_dep)})


if __name__ == "__main__":
    main()
