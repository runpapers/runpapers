#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 2I-K: GP neuronal proportions and GPi/GPe spatial maps with zooms."""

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
import pandas as pd


GP_STACK_ORDER = [
    "GPe MEIS2-SOX6 GABA",
    "GPe SOX6-CTXND1 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "GPin-BF Cholinergic GABA",
    "GPi Core",
    "GPi Shell",
]

POSTERIOR_KEYS = ["d4_ap26", "d3_ap34", "d1_ap34"]
CONTOUR_KEYS = [
    "Caudate",
    "Putamen",
    "Gpi",
    "Gpe",
    "Internal_Capsule",
    "BNST",
    "anterior_commissure",
    "Thalamus",
]


def slug(s: str) -> str:
    return s.lower().replace("#", "d").replace(", ", "_").replace(" ", "_").replace("-", "_")


def region_bbox_from_contours(cnt: dict, key: str, pad_frac: float = 0.25, min_pad: float = 800.0):
    v = cnt.get(key)
    if v is None:
        return None
    pts = np.vstack(v) if isinstance(v, list) else v
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    dx = max((xmax - xmin) * pad_frac, min_pad)
    dy = max((ymax - ymin) * pad_frac, min_pad)
    return (float(xmin - dx), float(ymin - dy), float(xmax + dx), float(ymax + dy))


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    # Panel 2I: GP proportions across ALL (3 posterior sections or all 6 — check both!)
    counts_by_bar: dict[str, pd.Series] = {}
    all_post = pd.Series(0, index=GP_STACK_ORDER, dtype=np.int64)
    all_6sec = pd.Series(0, index=GP_STACK_ORDER, dtype=np.int64)

    for s in tc.MERFISH_SAMPLES:
        sk = str(s["key"])
        d = tc.load_merfish_obs(data_dir, sk, ["Group"])
        grp = pd.Series(d["Group"])
        vc = grp[grp.isin(GP_STACK_ORDER)].value_counts().reindex(GP_STACK_ORDER, fill_value=0)
        all_6sec += vc
        if sk in POSTERIOR_KEYS:
            counts_by_bar[str(s["label"])] = vc
            all_post += vc

    bar_labels = ["ALL", "#4, AP26", "#3, AP34", "#1, AP34"]
    # Published Fig 2I ALL matches pooling across ALL 6 sections (we also emit ALL_3post for transparency)
    pct_df = pd.DataFrame(index=GP_STACK_ORDER, columns=bar_labels, dtype=np.float64)
    pct_df["ALL"] = 100.0 * all_6sec / all_6sec.sum()
    for lbl in bar_labels[1:]:
        vc = counts_by_bar[lbl]
        pct_df[lbl] = 100.0 * vc / vc.sum()
    pct_df.to_csv(out_dir / "fig2i_gp_proportions.csv")

    # Load spatial data for #4 AP26 and #1 AP34 (including total_counts for low-count GPi Core QC in 2J)
    sec_data = {}
    for sk in ("d4_ap26", "d1_ap34"):
        info = tc.MERFISH_BY_KEY[sk]
        d = tc.load_merfish_obs(data_dir, sk, ["Group", "total_counts", "GlobalSpatialModule_annotation"], need_spatial=True)
        z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
        raw_xy = z_xy if z_xy is not None else d["X_spatial"]
        xy = tc.transform_xy(raw_xy, float(info["rot_deg"]), bool(info["reverse_coord"]))
        cnt = tc.transform_contours(z_cnt, float(info["rot_deg"]), bool(info["reverse_coord"])) if z_cnt is not None else {}
        sec_data[sk] = {
            "xy": xy,
            "groups": d["Group"],
            "total_counts": d["total_counts"].astype(np.float64),
            "modules": d["GlobalSpatialModule_annotation"].astype(str),
            "cnt": cnt,
            "info": info,
        }

    fig = plt.figure(figsize=(16.5, 5.2), dpi=300, facecolor="white")

    # Panel 2I (left)
    fig.text(0.01, 0.96, "I", fontsize=16, fontweight="bold", va="top")
    ax_ileg = fig.add_axes([0.04, 0.56, 0.17, 0.34])
    ax_ileg.set_xlim(0, 10)
    ax_ileg.set_ylim(0, 7.2)
    ax_ileg.axis("off")
    ax_ileg.text(4.5, 6.7, "GP cell proportions", ha="center", va="center", fontsize=12.5)
    for idx, grp in enumerate(reversed(GP_STACK_ORDER)):
        y0 = 5.4 - idx * 0.92
        ax_ileg.add_patch(patches.Rectangle((0.3, y0 - 0.3), 1.0, 0.6, color=tc.CLUSTER_CMAP[grp]))
        ax_ileg.text(1.6, y0, tc.to_short_group(grp), ha="left", va="center", fontsize=9.5)

    ax_i = fig.add_axes([0.055, 0.16, 0.13, 0.38])
    x = np.arange(len(bar_labels))
    bottom = np.zeros(len(bar_labels), dtype=np.float64)
    for grp in GP_STACK_ORDER:
        vals = pct_df.loc[grp, bar_labels].to_numpy(dtype=np.float64)
        ax_i.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLUSTER_CMAP[grp], edgecolor="none")
        bottom += vals
    ax_i.set_xticks(x)
    ax_i.set_xticklabels(bar_labels, rotation=45, ha="right", fontsize=9)
    ax_i.set_ylabel("Percent (%)", fontsize=10.5)
    ax_i.set_ylim(0, 103)
    ax_i.set_yticks([0, 20, 40, 60, 80, 100])
    ax_i.spines["top"].set_visible(False)
    ax_i.spines["right"].set_visible(False)

    # Panel 2J (middle): GPi Shell & GPi Core in #4 AP26 and #1 AP34 + zooms
    fig.text(0.215, 0.96, "J", fontsize=16, fontweight="bold", va="top")
    ax_jleg = fig.add_axes([0.23, 0.80, 0.14, 0.14])
    ax_jleg.set_xlim(0, 10)
    ax_jleg.set_ylim(0, 2.5)
    ax_jleg.axis("off")
    for li, grp in enumerate(["GPi Shell", "GPi Core"]):
        y0 = 1.8 - li * 1.1
        ax_jleg.scatter([1.0], [y0], s=120, color=tc.CLUSTER_CMAP[grp])
        ax_jleg.text(1.9, y0, grp, ha="left", va="center", fontsize=10.5)

    j_groups = ["GPi Core", "GPi Shell"]
    j_boxes = {}
    for sk, pos in [("d4_ap26", [0.22, 0.10, 0.105, 0.66]), ("d1_ap34", [0.33, 0.10, 0.12, 0.78])]:
        sd = sec_data[sk]
        xy = sd["xy"]
        grps = sd["groups"]
        ax = fig.add_axes(pos)
        ax.scatter(xy[::6, 0], xy[::6, 1], c="#eeeeee", s=0.04, linewidths=0, rasterized=True, zorder=1)
        for g in j_groups:
            m = grps == g
            if g == "GPi Core":
                # Exclude ultra-low-count misclassified background dots (median tc=24 outside GPi vs 763 inside GPi)
                # and retain pallidal/adjacent GPi Core cells matching published Figure 2J (#1 AP34)
                m = m & (sd["total_counts"] >= 100.0) & np.isin(sd["modules"], ["GPi", "GPe", "Surrounding layers", "BNST"])
            ax.scatter(
                xy[m, 0],
                xy[m, 1],
                c=tc.CLUSTER_CMAP[g],
                s=1.8 if g == "GPi Shell" else 1.1,
                alpha=0.88,
                linewidths=0,
                rasterized=True,
                zorder=4 if g == "GPi Shell" else 3,
            )
        tc.plot_contours(ax, sd["cnt"], lw=0.65, color="k", keys=CONTOUR_KEYS, zorder=6)

        bb = region_bbox_from_contours(sd["cnt"], "Gpi", pad_frac=0.22, min_pad=1000.0)
        j_boxes[sk] = bb
        if bb is not None:
            rect = patches.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, edgecolor="k", ls="--", lw=1.6, zorder=8)
            ax.add_patch(rect)

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        ax.set_xlim(xmin - 300, xmax + 300)
        ax.set_ylim(ymax + 2000, ymin - 300)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        if sk == "d1_ap34":
            sb_x = xmax - 10200
            sb_y = ymax + 2200
            ax.plot([sb_x, sb_x + 10000], [sb_y, sb_y], color="k", lw=2.0, clip_on=False)
            ax.text(sb_x + 5000, sb_y - 300, "1 cm", ha="center", va="bottom", fontsize=9, clip_on=False)

    # Panel 2J zooms (top: #4 AP26 0.5 cm bar; bottom: #1 AP34 1 cm bar)
    for sk, pos, sb_len, sb_lbl in [
        ("d4_ap26", [0.46, 0.52, 0.11, 0.36], 5000.0, "0.5 cm"),
        ("d1_ap34", [0.46, 0.10, 0.11, 0.36], 10000.0, "1 cm"),
    ]:
        sd = sec_data[sk]
        bb = j_boxes[sk]
        xy, grps = sd["xy"], sd["groups"]
        ax = fig.add_axes(pos)
        if bb is not None:
            in_b = (xy[:, 0] >= bb[0]) & (xy[:, 0] <= bb[2]) & (xy[:, 1] >= bb[1]) & (xy[:, 1] <= bb[3])
            ax.scatter(xy[in_b][::4, 0], xy[in_b][::4, 1], c="#f0f0f0", s=0.3, linewidths=0, rasterized=True, zorder=1)
            for g in j_groups:
                m = in_b & (grps == g)
                ax.scatter(xy[m, 0], xy[m, 1], c=tc.CLUSTER_CMAP[g], s=9.0, linewidths=0, rasterized=True, zorder=4 if g == "GPi Shell" else 3)
            tc.plot_contours(ax, sd["cnt"], lw=0.85, color="k", keys=CONTOUR_KEYS, zorder=6)
            ax.set_xlim(bb[0], bb[2])
            ax.set_ylim(bb[3], bb[1])
            bh = bb[3] - bb[1]
            ax.plot([bb[2] - sb_len, bb[2]], [bb[3] + 0.11 * bh, bb[3] + 0.11 * bh], color="k", lw=2.0, clip_on=False)
            ax.text(bb[2] - sb_len / 2.0, bb[3] + 0.085 * bh, sb_lbl, ha="center", va="bottom", fontsize=9, clip_on=False)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

    # Panel 2K (right): GPe SOX6-CTXND1 & CN LHX6-GBX1 in #4 AP26 & #1 AP34 + zooms
    fig.text(0.585, 0.96, "K", fontsize=16, fontweight="bold", va="top")
    ax_kleg = fig.add_axes([0.60, 0.80, 0.16, 0.14])
    ax_kleg.set_xlim(0, 10)
    ax_kleg.set_ylim(0, 2.5)
    ax_kleg.axis("off")
    for li, (raw_g, disp_g) in enumerate([("GPe SOX6-CTXND1 GABA", "GPe SOX6-CTXND1"), ("GPe-NDB-SI LHX6-LHX8-GBX1 GABA", "CN LHX6-GBX1")]):
        y0 = 1.8 - li * 1.1
        ax_kleg.scatter([0.8], [y0], s=120, color=tc.CLUSTER_CMAP[raw_g])
        ax_kleg.text(1.7, y0, disp_g, ha="left", va="center", fontsize=10)

    k_groups = ["GPe SOX6-CTXND1 GABA", "GPe-NDB-SI LHX6-LHX8-GBX1 GABA"]
    k_boxes = {}
    for sk, pos in [("d4_ap26", [0.59, 0.10, 0.095, 0.66]), ("d1_ap34", [0.69, 0.10, 0.11, 0.76])]:
        sd = sec_data[sk]
        xy, grps = sd["xy"], sd["groups"]
        ax = fig.add_axes(pos)
        ax.scatter(xy[::6, 0], xy[::6, 1], c="#eeeeee", s=0.04, linewidths=0, rasterized=True, zorder=1)
        m_k = np.isin(grps, k_groups)
        sub_xy = xy[m_k]
        sub_col = np.array([tc.CLUSTER_CMAP[g] for g in grps[m_k]], dtype=object)
        p = rng.permutation(len(sub_col))
        ax.scatter(sub_xy[p, 0], sub_xy[p, 1], c=sub_col[p], s=1.4, linewidths=0, rasterized=True, zorder=3)
        tc.plot_contours(ax, sd["cnt"], lw=0.65, color="k", keys=CONTOUR_KEYS, zorder=6)

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        if sk == "d1_ap34":
            # Tight external globus pallidus box registered to Figure 2K published overview & zoom
            bb = (-7200.0, -100.0, 4200.0, 18700.0)
        else:
            bb = region_bbox_from_contours(sd["cnt"], "Gpe", pad_frac=0.14, min_pad=800.0)
            if bb is not None:
                bb = (bb[0], max(bb[1], ymin), bb[2], min(bb[3], ymax))
        k_boxes[sk] = bb
        if bb is not None:
            rect = patches.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, edgecolor="k", ls="--", lw=1.6, zorder=8)
            ax.add_patch(rect)

        ax.set_xlim(xmin - 300, xmax + 300)
        ax.set_ylim(ymax + 4400, ymin - 300)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        if sk == "d1_ap34":
            sb_x = xmax - 10200
            sb_y = ymax + 3900
            ax.plot([sb_x, sb_x + 10000], [sb_y, sb_y], color="k", lw=2.0, clip_on=False)
            ax.text(sb_x + 5000, sb_y - 450, "1 cm", ha="center", va="bottom", fontsize=9, clip_on=False)

    for sk, pos, sb_len, sb_lbl in [
        ("d4_ap26", [0.808, 0.14, 0.085, 0.72], 5000.0, "0.5 cm"),
        ("d1_ap34", [0.902, 0.14, 0.088, 0.72], 10000.0, "1 cm"),
    ]:
        sd = sec_data[sk]
        bb = k_boxes[sk]
        xy, grps = sd["xy"], sd["groups"]
        ax = fig.add_axes(pos)
        if bb is not None:
            in_b = (xy[:, 0] >= bb[0]) & (xy[:, 0] <= bb[2]) & (xy[:, 1] >= bb[1]) & (xy[:, 1] <= bb[3])
            ax.scatter(xy[in_b][::4, 0], xy[in_b][::4, 1], c="#f0f0f0", s=0.3, linewidths=0, rasterized=True, zorder=1)
            m_k = in_b & np.isin(grps, k_groups)
            sub_xy = xy[m_k]
            sub_col = np.array([tc.CLUSTER_CMAP[g] for g in grps[m_k]], dtype=object)
            p = rng.permutation(len(sub_col))
            ax.scatter(sub_xy[p, 0], sub_xy[p, 1], c=sub_col[p], s=4.8, linewidths=0, rasterized=True, zorder=3)
            tc.plot_contours(ax, sd["cnt"], lw=0.85, color="k", keys=CONTOUR_KEYS, zorder=6)
            ax.set_xlim(bb[0], bb[2])
            ax.set_ylim(bb[3], bb[1])
            bh = bb[3] - bb[1]
            ax.plot([bb[2] - sb_len, bb[2]], [bb[3] + 0.105 * bh, bb[3] + 0.105 * bh], color="k", lw=2.0, clip_on=False)
            ax.text(bb[2] - sb_len / 2.0, bb[3] + 0.085 * bh, sb_lbl, ha="center", va="bottom", fontsize=9, clip_on=False)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

    tc.save_figure(out_dir, "fig2ijk", fig)

    metrics: dict[str, object] = {
        "n_gp_neuronal_subtypes": len(GP_STACK_ORDER),
        "total_gp_cells_all6": int(all_6sec.sum()),
        "total_gp_cells_3post": int(all_post.sum()),
    }
    for bar in bar_labels:
        bs = slug(bar)
        for grp in GP_STACK_ORDER:
            metrics[f"pct_{bs}_{slug(tc.to_short_group(grp))}"] = round(float(pct_df.loc[grp, bar]), 3)
    for grp in GP_STACK_ORDER:
        metrics[f"pct_all3post_{slug(tc.to_short_group(grp))}"] = round(
            float(100.0 * all_post[grp] / all_post.sum()), 3
        )
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
