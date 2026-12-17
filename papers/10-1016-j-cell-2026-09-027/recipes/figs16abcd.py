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
"""Reproduce Figures S16A-D (Berackey et al., Cell 2026):
  - S16A: Spatial distributions of STR TAC3-PLPP4 GABA (orange) and VIP GABA (green)
          across all 6 human MERFISH+ sections over Striosome compartments (1 cm bars).
  - S16B: Enlarged views of boxed regions showing STR TAC3-PLPP4 GABA (1 mm bars).
  - S16C: Enlarged views of boxed regions showing VIP GABA (1 mm bars).
  - S16D: Stacked barplot of relative proportions of all 13 striatal interneuron subtypes
          across ALL and each of the 6 human MERFISH+ sections.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    INTERNEURON_COLORS_13,
    STRIATAL_INTERNEURONS_13,
    extract_region_contours,
    extract_striosome_contours,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

TAC3_COL = "#f58231"
VIP_COL = "#5CB338"
STRIO_SHADE = "#7b8df5"

# Zoom box specs matching Figure S16A-C for each of the 6 human sections
# D1_AP34 targets dorsal Caudate at top-left (matching Striosome_focused_figures_mainFig6 Cell 19 & Fig S16A)
S16_ZOOM_FRACS = {
    "D3_AP18": (0.48, 0.44, 0.30, 0.25),
    "D1_AP18": (0.04, 0.14, 0.36, 0.20),
    "D4_AP19": (0.50, 0.44, 0.34, 0.30),
    "D4_AP26": (0.46, 0.44, 0.36, 0.24),
    "D3_AP34": (0.40, 0.14, 0.34, 0.26),
    "D1_AP34": (0.02, 0.05, 0.38, 0.19),
}


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    sec_info = []
    pooled_counts = {ct: 0 for ct in STRIATAL_INTERNEURONS_13}
    per_sec_pcts = {}

    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, xy_d = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        xy_raw = load_zenodo_csv_xy(data_dir, key)
        if xy_raw is None:
            xy_raw = xy_d
        cnt_raw = load_zenodo_contours(data_dir, key)
        xy, cnt = transform_xy_and_contours(xy_raw, cnt_raw, float(meta["rot_deg"]), bool(meta["reverse_coord"]))
        mod = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
        if cnt is None:
            # Generate external tissue & major region contours for #1 AP18 and #3 AP34 (absent from Zenodo 4-sec contours)
            cnt = extract_region_contours(
                xy, mod, ("Caudate", "Putamen", "NAC_shell", "NAC_core", "GPi", "GPe"),
                resc=140.0, min_pts=8, min_area=250000.0, morph_close_px=3,
            )

        is_strio = (obs["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
        scnts = extract_striosome_contours(xy, is_strio, resc=100.0, min_pts=4)
        grp = obs["Group"].astype(str).to_numpy()
        in_str = np.isin(mod, ["Caudate", "Putamen", "NAC_shell", "NAC_core"])

        # Interneuron counts inside striatum (matches digitized Fig S16D to ~0.1%)
        in_mask = in_str & np.isin(grp, STRIATAL_INTERNEURONS_13)
        vc = pd.Series(grp[in_mask]).value_counts()
        tot_in = int(in_mask.sum())
        sec_pct = {}
        for ct in STRIATAL_INTERNEURONS_13:
            c_n = int(vc.get(ct, 0))
            pooled_counts[ct] += c_n
            sec_pct[ct] = round(100.0 * c_n / max(1, tot_in), 3)
        per_sec_pcts[str(meta["label"])] = sec_pct

        sec_info.append({
            "key": key,
            "meta": meta,
            "xy": xy,
            "cnt": cnt,
            "is_strio": is_strio,
            "scnts": scnts,
            "is_tac3": grp == "STR TAC3-PLPP4 GABA",
            "is_vip": grp == "VIP GABA",
        })

    tot_all = sum(pooled_counts.values())
    all_pct = {ct: round(100.0 * pooled_counts[ct] / max(1, tot_all), 3) for ct in STRIATAL_INTERNEURONS_13}

    # --- Render composite S16A-C (left 76%) + S16D (right 22%) ---
    fig = plt.figure(figsize=(17.5, 9.6), dpi=300)
    fig.text(0.01, 0.955, "A", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.50, "B", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.25, "C", fontsize=16, fontweight="bold")
    fig.text(0.785, 0.955, "D", fontsize=16, fontweight="bold")

    # Top legend for A-C
    ax_leg = fig.add_axes([0.18, 0.93, 0.45, 0.045])
    ax_leg.add_patch(patches.Rectangle((0.0, 0.2), 0.06, 0.6, facecolor=STRIO_SHADE, alpha=0.65))
    ax_leg.text(0.08, 0.5, "Striosome", va="center", fontsize=10)
    ax_leg.scatter([0.36], [0.5], c=VIP_COL, s=65)
    ax_leg.text(0.40, 0.5, "VIP GABA", va="center", fontsize=10)
    ax_leg.scatter([0.66], [0.5], c=TAC3_COL, s=65)
    ax_leg.text(0.70, 0.5, "STR TAC3-PLPP4 GABA", va="center", fontsize=10)
    ax_leg.set_xlim(-0.02, 1.15); ax_leg.set_ylim(0, 1); ax_leg.axis("off")

    for i, info in enumerate(sec_info):
        key = info["key"]
        meta = info["meta"]
        xy = info["xy"]
        xmin, ymin = xy.min(axis=0); xmax, ymax = xy.max(axis=0)
        fx, fy, fw, fh = S16_ZOOM_FRACS[key]
        bx = (xmax - (fx + fw) * (xmax - xmin)) if bool(meta["invert_x"]) else (xmin + fx * (xmax - xmin))
        by = ymin + fy * (ymax - ymin)
        bw = fw * (xmax - xmin)
        bh = fh * (ymax - ymin)

        # Row A: whole section
        ax_a = fig.add_axes([0.02 + i * 0.124, 0.56, 0.118, 0.34])
        ax_a.scatter(xy[::6, 0], xy[::6, 1], s=0.04, c="#e5e5e5", linewidths=0, rasterized=True)
        ax_a.scatter(xy[info["is_strio"]][::3, 0], xy[info["is_strio"]][::3, 1], s=0.08, c=STRIO_SHADE, alpha=0.35, linewidths=0, rasterized=True)
        ax_a.scatter(xy[info["is_tac3"], 0], xy[info["is_tac3"], 1], s=0.8, c=TAC3_COL, linewidths=0, rasterized=True)
        ax_a.scatter(xy[info["is_vip"], 0], xy[info["is_vip"], 1], s=1.0, c=VIP_COL, linewidths=0, rasterized=True)
        if info["cnt"]:
            for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe", "GPi", "GPe"):
                if lbl in info["cnt"]:
                    arrs = info["cnt"][lbl] if isinstance(info["cnt"][lbl], list) else [info["cnt"][lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        ax_a.plot(a[:, 0], a[:, 1], c="#444444", lw=0.35)
        for c in info["scnts"]:
            cc = np.vstack([c, c[0]])
            ax_a.plot(cc[:, 0], cc[:, 1], c="#444444", lw=0.25)
        ax_a.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.3))
        sb_x = (xmax - 10500.0) if bool(meta["invert_x"]) else (xmin + 500.0)
        ax_a.plot([sb_x, sb_x + 10000.0], [ymax + 2000.0, ymax + 2000.0], c="k", lw=2.0)
        if i == 0:
            ax_a.text(sb_x + 5000.0, ymax + 1000.0, "1 cm", ha="center", va="bottom", fontsize=8)
        ax_a.set_ylim(ymax + 2800.0, ymin - 500.0)
        if bool(meta["invert_x"]):
            ax_a.invert_xaxis()
        ax_a.set_aspect("equal")
        ax_a.set_title(str(meta["label"]), fontsize=9.5, pad=3)
        ax_a.axis("off")

        # Row B (TAC3 zoom) and Row C (VIP zoom)
        in_b = (xy[:, 0] >= bx) & (xy[:, 0] <= bx + bw) & (xy[:, 1] >= by) & (xy[:, 1] <= by + bh)
        for y_bot, fg_mask, fg_col, fg_sz, show_bar in [
            (0.28, info["is_tac3"], TAC3_COL, 3.2, False),
            (0.04, info["is_vip"], VIP_COL, 5.0, True),
        ]:
            ax_z = fig.add_axes([0.025 + i * 0.123, y_bot, 0.114, 0.21])
            ax_z.scatter(xy[in_b, 0], xy[in_b, 1], s=0.06, c="#ececec", linewidths=0, rasterized=True)
            ax_z.scatter(xy[in_b & info["is_strio"], 0], xy[in_b & info["is_strio"], 1],
                         s=0.14, c=STRIO_SHADE, alpha=0.30, linewidths=0, rasterized=True)
            ax_z.scatter(xy[in_b & fg_mask, 0], xy[in_b & fg_mask, 1], s=fg_sz, c=fg_col, linewidths=0, rasterized=True)
            for c in info["scnts"]:
                cc = np.vstack([c, c[0]])
                mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
                if np.any(mb):
                    ax_z.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.6)
            if show_bar:
                sb_x0 = (bx + bw - 1300.0) if bool(meta["invert_x"]) else (bx + 300.0)
                ax_z.plot([sb_x0, sb_x0 + 1000.0], [by + bh + 350.0, by + bh + 350.0], c="k", lw=2.0, clip_on=False)
                if i == 0:
                    ax_z.text(sb_x0 + 500.0, by + bh + 700.0, "1 mm", ha="center", va="top", fontsize=8, clip_on=False)
            ax_z.set_xlim(bx + bw, bx) if bool(meta["invert_x"]) else ax_z.set_xlim(bx, bx + bw)
            ax_z.set_ylim(by + bh, by)
            ax_z.set_aspect("equal")
            ax_z.axis("off")

    # Panel S16D: Stacked barplot (ALL + 6 sections) + top legend
    ax_d = fig.add_axes([0.815, 0.12, 0.17, 0.40])
    x_labels = ["ALL"] + [str(HUMAN_MERFISH_SECTIONS[k]["label"]) for k in HUMAN_ORDER_6]
    bar_dicts = [all_pct] + [per_sec_pcts[str(HUMAN_MERFISH_SECTIONS[k]["label"])] for k in HUMAN_ORDER_6]
    x_pos = np.arange(len(x_labels))
    bottom = np.zeros(len(x_labels), dtype=np.float64)
    for ct in STRIATAL_INTERNEURONS_13:
        vals = np.array([d[ct] for d in bar_dicts], dtype=np.float64)
        ax_d.bar(x_pos, vals, bottom=bottom, width=0.95, color=INTERNEURON_COLORS_13[ct], edgecolor="none")
        bottom += vals
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(x_labels, rotation=90, fontsize=8.5)
    ax_d.set_ylabel("Percent (%)", fontsize=10)
    ax_d.set_ylim(0, 102)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    ax_ld = fig.add_axes([0.80, 0.55, 0.195, 0.38])
    ax_ld.text(0.0, 1.03, "Striatal interneurons", fontsize=10.5, fontweight="bold", transform=ax_ld.transAxes)
    for idx_ct, ct in enumerate(reversed(STRIATAL_INTERNEURONS_13)):
        yy = 13 - idx_ct
        ax_ld.add_patch(patches.Rectangle((0.0, yy - 0.35), 0.10, 0.72, facecolor=INTERNEURON_COLORS_13[ct]))
        ax_ld.text(0.14, yy, ct, va="center", fontsize=7.6)
    ax_ld.set_xlim(-0.02, 1.6); ax_ld.set_ylim(0.2, 13.8); ax_ld.axis("off")

    fig.savefig(out_dir / "figs16abcd.png", dpi=300)
    plt.close(fig)

    metrics = {
        "n_striatal_interneurons_pooled": int(tot_all),
        "ALL_pct": all_pct,
        "per_section_pct": per_sec_pcts,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
