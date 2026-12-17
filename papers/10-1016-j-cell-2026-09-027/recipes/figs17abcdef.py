#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S17A-F (Berackey et al., Cell 2026):
Replicate human striosome-border analyses across #3 AP18 (A, D), #4 AP19 (B, E),
and #4 AP26 (C, F): signed distance maps (-500 to +500 um) with zoom boxes and
min-max [0,1] cell-type border heatmaps (21 bins, -500 to +500 um, step 50 um;
true Z-scores also emitted in metrics.json).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    compute_border_binned_matrix,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

# Exact published row orders from Figures S17D, S17E, S17F
S17_SPECS = [
    {
        "key": "D3_AP18",
        "title": "#3, AP18",
        "map_letter": "A",
        "hm_letter": "D",
        "rows": [
            "STRd D2 Matrix MSN", "ImOligo", "Oligo OPALIN", "OPC",
            "Astrocyte", "ImAstro", "Pericyte", "Endo",
            "STRd D1 Striosome MSN", "STRd D2 Striosome MSN",
        ],
        # Zoom box in top-right Caudate (matching Fig S17A/G)
        "zoom_frac": (0.45, 0.02, 0.36, 0.28),
    },
    {
        "key": "D4_AP19",
        "title": "#4, AP19",
        "map_letter": "B",
        "hm_letter": "E",
        "rows": [
            "STRd D2 Matrix MSN", "ImOligo", "Oligo OPALIN", "Astrocyte",
            "Pericyte", "Endo", "STRd D1 Striosome MSN", "STRd D2 Striosome MSN",
        ],
        # Zoom box in Putamen (matching Fig S17B/H)
        "zoom_frac": (0.50, 0.42, 0.33, 0.30),
    },
    {
        "key": "D4_AP26",
        "title": "#4, AP26",
        "map_letter": "C",
        "hm_letter": "F",
        "rows": [
            "STRd D1 Matrix MSN", "STRd D2 Matrix MSN", "Oligo PLEKHG1", "ImOligo",
            "Oligo OPALIN", "Astrocyte", "Endo",
            "STRd D1 Striosome MSN", "STRd D2 Striosome MSN",
        ],
        # Exact author zoom box (-100, -1200, 10000, 7000) in Putamen (matching Fig S17C/I)
        "zoom_xywh": (-100.0, -1200.0, 10000.0, 7000.0),
    },
]


def display_label(raw: str) -> str:
    return raw.replace(" MSN", " SPN")


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    fig = plt.figure(figsize=(15.5, 9.8), dpi=300)
    all_metrics = {}

    for col, spec in enumerate(S17_SPECS):
        key = spec["key"]
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, xy_d = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        xy_raw = load_zenodo_csv_xy(data_dir, key)
        if xy_raw is None:
            xy_raw = xy_d
        cnt_raw = load_zenodo_contours(data_dir, key)
        xy, cnt = transform_xy_and_contours(xy_raw, cnt_raw, float(meta["rot_deg"]), bool(meta["reverse_coord"]))

        is_strio = (obs["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
        scnts = extract_striosome_contours(xy, is_strio, resc=100.0, min_pts=4)
        ddf, _ = compute_signed_striosome_distance(xy, scnts, is_strio=is_strio, use_polygon_inside=False)

        # Top row: Signed distance map (A, B, C)
        x0 = 0.03 + col * 0.325
        ax_m = fig.add_axes([x0 + 0.04, 0.55, 0.25, 0.38])
        step = 4
        ax_m.scatter(xy[::step, 0], xy[::step, 1], s=0.05, c="#e4e4e4", linewidths=0, rasterized=True)
        in_d = ddf >= -500.0
        ax_m.scatter(xy[in_d, 0], xy[in_d, 1], s=0.10, c=ddf[in_d], cmap="viridis", vmin=-500.0, vmax=500.0, linewidths=0, rasterized=True)
        if cnt:
            for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe", "Internal_Capsule", "BNST"):
                if lbl in cnt:
                    arrs = cnt[lbl] if isinstance(cnt[lbl], list) else [cnt[lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        ax_m.plot(a[:, 0], a[:, 1], c="k", lw=0.45)
        for c in scnts:
            cc = np.vstack([c, c[0]])
            ax_m.plot(cc[:, 0], cc[:, 1], c="k", lw=0.35)

        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        if "zoom_xywh" in spec:
            bx, by, bw, bh = spec["zoom_xywh"]
        else:
            fx, fy, fw, fh = spec["zoom_frac"]
            if bool(meta["invert_x"]):
                bx = xmax - (fx + fw) * (xmax - xmin)
            else:
                bx = xmin + fx * (xmax - xmin)
            by = ymin + fy * (ymax - ymin)
            bw = fw * (xmax - xmin)
            bh = fh * (ymax - ymin)
        ax_m.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.4, ls="--"))

        # Scale bar 10 mm
        sb_x = (xmax - 10500.0) if bool(meta["invert_x"]) else (xmin + 500.0)
        ax_m.plot([sb_x, sb_x + 10000.0], [ymax + 1800.0, ymax + 1800.0], c="k", lw=2.0)
        ax_m.text(sb_x + 5000.0, ymax + 1100.0, "10 mm", ha="center", va="bottom", fontsize=8)
        ax_m.set_ylim(ymax + 2600.0, ymin - 500.0)
        if bool(meta["invert_x"]):
            ax_m.invert_xaxis()
        ax_m.set_aspect("equal")
        ax_m.axis("off")
        ax_m.set_title(spec["title"], fontsize=11, pad=4)
        fig.text(x0, 0.94, spec["map_letter"], fontsize=15, fontweight="bold")

        cax = fig.add_axes([x0 + 0.032, 0.72, 0.010, 0.17])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=-500.0, vmax=500.0), cmap="viridis"),
                          cax=cax, ticks=[-500, -250, 0, 250, 500])
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.set_label("Distance from border (µm)", fontsize=6.5, labelpad=1)
        cax.yaxis.set_label_position("left")

        # Bottom row: Border heatmap (D, E, F)
        rows = spec["rows"]
        bins, frac, mm, zs = compute_border_binned_matrix(
            ddf, obs["Group"].astype(str).to_numpy(), rows, dm=-500.0, dM=500.0, bin_size=50.0
        )
        ax_h = fig.add_axes([x0 + 0.095, 0.14, 0.195, 0.30])
        im = ax_h.imshow(mm, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
        ax_h.set_yticks(np.arange(len(rows)))
        ax_h.set_yticklabels([display_label(r) for r in rows], fontsize=7.5)
        ax_h.set_xticks(np.arange(len(bins)))
        ax_h.set_xticklabels([str(b) for b in bins], rotation=90, fontsize=6.5)
        ax_h.set_title(f"Cell type distribution relative to the\nstrio-mat border - {spec['title']}", fontsize=8.5, pad=4)
        ax_h.set_xlabel("toward matrix ← border (µm) → striosome center", fontsize=6.8, labelpad=3)
        for sp in ax_h.spines.values():
            sp.set_visible(False)
        cax_h = fig.add_axes([x0 + 0.296, 0.19, 0.008, 0.20])
        cb_h = fig.colorbar(im, cax=cax_h, ticks=[0.0, 0.5, 1.0])
        cb_h.ax.tick_params(labelsize=7, length=2)
        cb_h.set_label("Z-scored cell type fraction", fontsize=7, labelpad=4)
        cax_h.yaxis.set_label_position("right")
        cb_h.outline.set_visible(False)
        fig.text(x0, 0.47, spec["hm_letter"], fontsize=15, fontweight="bold")

        sec_rows = {}
        for i, r in enumerate(rows):
            sec_rows[display_label(r)] = {
                "peak_bin_um": int(bins[int(np.argmax(mm[i]))]),
                "min_bin_um": int(bins[int(np.argmin(mm[i]))]),
                "raw_frac_min": round(float(frac[i].min()), 5),
                "raw_frac_max": round(float(frac[i].max()), 5),
                "minmax_row": [round(float(v), 4) for v in mm[i]],
                "true_zscore_row": [round(float(v), 4) for v in zs[i]],
            }
        all_metrics[key] = {
            "label": spec["title"],
            "n_bins": int(len(bins)),
            "bins_um": [int(b) for b in bins],
            "n_rows": int(len(rows)),
            "n_striosome_contours": int(len(scnts)),
            "true_zscore_min": round(float(zs.min()), 4),
            "true_zscore_max": round(float(zs.max()), 4),
            "zoom_box_xywh": [round(float(bx), 1), round(float(by), 1), round(float(bw), 1), round(float(bh), 1)],
            "rows": sec_rows,
        }

    fig.savefig(out_dir / "figs17abcdef.png", dpi=300)
    plt.close(fig)
    save_metrics(out_dir, {"sections": all_metrics})


if __name__ == "__main__":
    main()
