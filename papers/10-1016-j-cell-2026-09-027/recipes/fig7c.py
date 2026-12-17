#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "opencv-python-headless",
#   "pandas>=2.2,<3",
#   "scikit-learn",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure 7C (8 regional marker genes in 2x2 regional boxes across Human Stereo-seq #1 AP18 and #4 AP19)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import numpy as np

from _spatial_common import (
    STEREO_DISPLAY_ROTATIONS,
    extract_binary_contours,
    gaussian_spatial_smooth,
    read_h5_cat_or_str,
    rotate_xy,
    save_metrics,
    stereoseq_normalize_rows,
    subcluster_chip5_nac,
)

MARKER_GENES = ["ZNF385B", "ROBO2", "TAC1", "EGR1", "SCG2", "CALY", "DNAJB1", "HSPA6"]
REGION_GROUPS = [
    ("Enriched in Putamen", ["ZNF385B", "ROBO2"]),
    ("Enriched in Caudate", ["TAC1", "EGR1"]),
    ("Enriched in NAc-shell", ["SCG2", "CALY"]),
    ("Enriched in NAc-core", ["DNAJB1", "HSPA6"]),
]


def load_smoothed_section(h5_path: Path, rot_deg: float, split_nac: bool, downsample: int = 5):
    with h5py.File(h5_path, "r") as f:
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        mods = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        var_genes = read_h5_cat_or_str(f["var"], "Gene")

        gene_to_cols = {}
        for g in MARKER_GENES:
            cols = np.where(var_genes == g)[0].tolist()
            if cols:
                gene_to_cols[g] = cols
        flat_cols = sorted({c for cs in gene_to_cols.values() for c in cs})
        col_pos = {c: i for i, c in enumerate(flat_cols)}

        sub_idx = np.arange(0, len(xy), downsample, dtype=np.int64)
        mat, _ = stereoseq_normalize_rows(f, flat_cols, row_indices=sub_idx)

    if split_nac:
        mods = subcluster_chip5_nac(h5_path, seed=42)

    g_mat = np.zeros((len(sub_idx), len(MARKER_GENES)), dtype=np.float64)
    for gi, g in enumerate(MARKER_GENES):
        if g in gene_to_cols:
            loc = [col_pos[c] for c in gene_to_cols[g]]
            g_mat[:, gi] = mat[:, loc].sum(axis=1)

    xy_sub = xy[sub_idx]
    smoothed = gaussian_spatial_smooth(xy_sub, g_mat, radius=500.0, sigma=200.0)
    xy_rot_full = rotate_xy(xy, rot_deg)
    xy_rot_sub = xy_rot_full[sub_idx]

    contour_mods = ["Caudate", "Putamen", "ependymal_zone"] + (["NAc_core", "NAc_shell"] if split_nac else ["NAC"])
    contours = []
    for mod in contour_mods:
        mask = mods == mod
        if mask.sum() < 500:
            continue
        contours.extend(
            extract_binary_contours(
                xy_rot_full,
                mask,
                scale=100.0,
                close_k=30,
                erode_k=5,
                keep_all=(mod == "ependymal_zone"),
            )
        )
    return xy_rot_sub, mods[sub_idx], smoothed, contours


def draw_coolwarm_stereo(ax, xy_sub: np.ndarray, vals: np.ndarray, contours: list[np.ndarray]):
    """Render soft light-blue coolwarm expression map with size-weighted red puncta matching author Cell 179/181."""
    p2, p99 = float(np.percentile(vals, 2)), float(np.percentile(vals, 99))
    norm = np.clip((vals - p2) / max(p99 - p2, 1e-8), 0.0, 1.0)
    # Soften coolwarm low floor slightly (0.14..1.0) + small low-value dots so background renders airy soft blue like published 7C
    cval = 0.14 + 0.86 * norm
    order = np.argsort(norm)
    sz = 0.08 + 0.72 * (norm[order] ** 1.3)
    sc = ax.scatter(
        xy_sub[order, 0],
        xy_sub[order, 1],
        c=cval[order],
        s=sz,
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        linewidths=0,
        alpha=0.88,
        rasterized=True,
    )
    for cnt in contours:
        ax.plot(cnt[:, 0], cnt[:, 1], color="black", linewidth=0.55, alpha=0.9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sc, p2, p99


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sec_specs = [
        ("Donor1_AP18", "#1, AP18", data_dir / "Donor1_AP18_Stereoseq_adata.h5ad", STEREO_DISPLAY_ROTATIONS["Donor1_AP18"], False),
        ("Donor4_AP19", "#4, AP19", data_dir / "Donor3_AP19_Stereoseq_adata.h5ad", STEREO_DISPLAY_ROTATIONS["Donor4_AP19"], True),
    ]
    loaded = {}
    for sid, label, path, rot_deg, split_nac in sec_specs:
        loaded[sid] = (label, *load_smoothed_section(path, rot_deg, split_nac, downsample=5))

    gene_to_idx = {g: i for i, g in enumerate(MARKER_GENES)}

    # Exact 2x2 grouped region-box layout matching fig7c-published.png
    fig = plt.figure(figsize=(11.8, 10.6), dpi=300)
    outer = gridspec.GridSpec(2, 2, wspace=0.07, hspace=0.08, left=0.04, right=0.89, top=0.95, bottom=0.04, figure=fig)

    gene_stats = {"Donor1_AP18": {}, "Donor4_AP19": {}}
    sc_ref = None
    last_ax_d4 = None
    for gi_box, (box_title, gpair) in enumerate(REGION_GROUPS):
        br, bc = divmod(gi_box, 2)
        sub_gs = gridspec.GridSpecFromSubplotSpec(
            4, 2, height_ratios=[0.13, 0.10, 1.0, 0.88], hspace=0.04, wspace=0.04, subplot_spec=outer[br, bc]
        )

        # Header title bar across both genes in this region box
        ax_hdr = fig.add_subplot(sub_gs[0, :])
        ax_hdr.set_xlim(0, 1)
        ax_hdr.set_ylim(0, 1)
        ax_hdr.text(0.5, 0.52, box_title, ha="center", va="center", fontsize=11.5, fontweight="bold")
        ax_hdr.set_xticks([])
        ax_hdr.set_yticks([])
        for sp in ax_hdr.spines.values():
            sp.set_visible(False)

        box_axes = [ax_hdr]
        for col_i, g in enumerate(gpair):
            col_idx = gene_to_idx[g]
            ax_g = fig.add_subplot(sub_gs[1, col_i])
            ax_g.text(0.5, 0.45, g, ha="center", va="center", fontsize=11.0, style="italic", fontweight="bold")
            ax_g.set_xticks([])
            ax_g.set_yticks([])
            for sp in ax_g.spines.values():
                sp.set_visible(False)
            box_axes.append(ax_g)

            for row_i, sid in enumerate(["Donor1_AP18", "Donor4_AP19"]):
                _, xy_sub, mods_sub, sm_mat, contours = loaded[sid]
                ax = fig.add_subplot(sub_gs[row_i + 2, col_i])
                vals = sm_mat[:, col_idx]
                sc_ref, p2, p99 = draw_coolwarm_stereo(ax, xy_sub, vals, contours)
                box_axes.append(ax)
                if gi_box == 3 and col_i == 1 and row_i == 1:
                    last_ax_d4 = (ax, xy_sub)

                mod_means = {}
                for m in np.unique(mods_sub):
                    mm = mods_sub == m
                    if mm.sum() >= 50:
                        mod_means[str(m)] = round(float(vals[mm].mean()), 5)
                peak_mod = max(mod_means, key=mod_means.get) if mod_means else ""
                gene_stats[sid][g] = {
                    "p2": round(p2, 5),
                    "p99": round(p99, 5),
                    "peak_module": peak_mod,
                    "module_means": mod_means,
                }

        # Draw crisp black bounding box + header separator + vertical gene divider in figure coordinates
        fig.canvas.draw()
        bboxes = [a.get_position() for a in box_axes]
        x0 = min(b.x0 for b in bboxes) - 0.004
        x1 = max(b.x1 for b in bboxes) + 0.004
        y0 = min(b.y0 for b in bboxes) - 0.004
        y1 = max(b.y1 for b in bboxes) + 0.004
        hdr_y = ax_hdr.get_position().y0 - 0.002
        mid_x = 0.5 * (x0 + x1)
        fig.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, fill=False, edgecolor="black", linewidth=1.0))
        fig.lines.append(plt.Line2D([x0, x1], [hdr_y, hdr_y], transform=fig.transFigure, color="black", linewidth=0.9))
        fig.lines.append(plt.Line2D([mid_x, mid_x], [y0, hdr_y], transform=fig.transFigure, color="black", linewidth=0.8))

    # 1 cm scale bar on bottom-right (#4 AP19 HSPA6)
    if last_ax_d4 is not None:
        ax_s, xy_s = last_ax_d4
        xmin, xmax = float(xy_s[:, 0].min()), float(xy_s[:, 0].max())
        ymin, ymax = float(xy_s[:, 1].min()), float(xy_s[:, 1].max())
        bar_len = 20_000.0 if 20_000.0 <= 0.65 * (xmax - xmin) else 10_000.0
        bx0 = xmax - bar_len - 0.02 * (xmax - xmin)
        by0 = ymin + 0.02 * (ymax - ymin)
        ax_s.plot([bx0, bx0 + bar_len], [by0, by0], color="black", linewidth=2.0)
        ax_s.text(bx0 + bar_len / 2.0, by0 + 0.03 * (ymax - ymin), "1 cm", ha="center", va="bottom", fontsize=8.0)

    fig.text(0.012, 0.975, "C", fontsize=17, fontweight="bold", va="top")

    # Shared colorbar on the far right matching fig7c-published.png
    cax = fig.add_axes([0.915, 0.38, 0.018, 0.24])
    sm_cb = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm_cb, cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=10.0)

    fig.savefig(out_dir / "fig7c.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "recipe": "fig7c",
            "genes": MARKER_GENES,
            "sections": ["Donor1_AP18", "Donor4_AP19"],
            "smoothing_radius_px": 500.0,
            "smoothing_sigma_px": 200.0,
            "gene_stats": gene_stats,
        },
    )


if __name__ == "__main__":
    main()
