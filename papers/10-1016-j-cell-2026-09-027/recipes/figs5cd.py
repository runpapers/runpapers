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
"""Reproduce Figure S5C-D: Cross-platform MERFISH+ vs Stereo-seq spatial expression of SPN & GPe markers."""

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
import matplotlib.pyplot as plt
import numpy as np


S5C_GENES = ["TESPA1", "LOXHD1", "WFS1"]
S5D_GENES = ["RAB3B", "SYT2", "GRM1"]
CONTOUR_KEYS = [
    "Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe",
    "Internal_Capsule", "BNST", "anterior_commissure", "Thalamus",
]


def load_merfish_genes_norm(data_dir: Path, sk: str, genes: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    info = tc.MERFISH_BY_KEY[sk]
    fp = data_dir / str(info["filename"])
    with h5py.File(fp, "r") as f:
        var_g = list(tc.read_h5_col(f["var"], "_index"))
        X_ds = f["X"]
        expr = {}
        for g in genes:
            gi = var_g.index(g)
            expr[g] = X_ds[:, gi].astype(np.float64)
        xy_h5 = f["obsm"]["X_spatial"][:].astype(np.float64)
        gsm = tc.read_h5_col(f["obs"], "GlobalSpatialModule_annotation")
    z_xy, z_cnt = tc.load_zenodo_csv_xy_and_contours(data_dir, sk)
    xy = tc.transform_xy(z_xy if z_xy is not None else xy_h5, float(info["rot_deg"]), bool(info["reverse_coord"]))
    cnt = tc.transform_contours(z_cnt, float(info["rot_deg"]), bool(info["reverse_coord"])) if z_cnt is not None else {}
    return xy, expr, {"cnt": cnt, "info": info, "gsm": gsm}


def load_stereoseq_genes_expr(
    data_dir: Path,
    sk: str,
    genes: list[str],
    rot_deg: float = 0.0,
    crop_ap19: bool = False,
):
    fp = data_dir / str(tc.STEREOSEQ_BY_KEY[sk]["filename"])
    with h5py.File(fp, "r") as f:
        ss_genes = tc.read_h5_col(f["var"], "Gene")
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        sm = tc.read_h5_col(f["obs"], "SpatialModule_annotation")
        n_obs = len(sm)

        g_to_cols = {}
        for g in genes:
            g_to_cols[g] = np.where(ss_genes == g)[0]
        target_cols = {}
        for gi, g in enumerate(genes):
            for c in g_to_cols[g]:
                target_cols[int(c)] = gi

        grp = f["layers"]["log1p_count"]
        indptr = grp["indptr"][:]
        indices_ds = grp["indices"]
        data_ds = grp["data"]
        mat = np.zeros((n_obs, len(genes)), dtype=np.float32)
        lut = np.full(len(ss_genes), -1, dtype=np.int32)
        for c, gi in target_cols.items():
            lut[c] = gi

        for i0 in range(0, n_obs, 200000):
            i1 = min(n_obs, i0 + 200000)
            p0, p1 = int(indptr[i0]), int(indptr[i1])
            local_ip = indptr[i0 : i1 + 1] - p0
            idx_c = indices_ds[p0:p1]
            dat_c = data_ds[p0:p1]
            mapped = lut[idx_c]
            keep = mapped >= 0
            if np.any(keep):
                r_ids = np.repeat(np.arange(i1 - i0, dtype=np.int32), np.diff(local_ip))[keep]
                np.add.at(mat[i0:i1], (r_ids, mapped[keep]), dat_c[keep])

    if crop_ap19:
        in_tissue = tc.stereoseq_ap19_tissue_mask(data_dir, xy, sm)
        xy = xy[in_tissue]
        sm = sm[in_tissue]
        mat = mat[in_tissue]

    xy_rot = tc.rotate_xy(xy, rot_deg)
    cnt = tc.extract_contours_from_mask_points(
        xy_rot, sm, sorted(set(sm.tolist())), grid_step=300.0, min_area_px=20.0, dilate_px=2
    )
    expr = {g: mat[:, i].astype(np.float64) for i, g in enumerate(genes)}
    return xy_rot, expr, {"cnt": cnt, "sm": sm, "n_obs_total": n_obs}


def plot_gene_map(ax, xy, vals, cnt, inv_x, inv_y, is_ss=False, gpe_star=None, sb_len=None, title=""):
    # Sort ascending so high-expressing cells plot on top (preventing blue zeros from hiding red signal)
    p99 = float(np.percentile(vals[vals > 0], 98)) if np.any(vals > 0) else 1.0
    if p99 <= 0:
        p99 = 1.0
    v_norm = np.clip(vals / p99, 0.0, 1.0)
    order = np.argsort(v_norm, kind="mergesort")
    if is_ss:
        # Subsample zeros so rendering is crisp and high-expressing spots stand out like published Stereo-seq maps
        zeros = order[v_norm[order] == 0]
        pos = order[v_norm[order] > 0]
        ax.scatter(xy[zeros[::6], 0], xy[zeros[::6], 1], c="#3b4cc0", s=0.18, alpha=0.55, linewidths=0, rasterized=True, zorder=1)
        ax.scatter(xy[pos, 0], xy[pos, 1], c=v_norm[pos], cmap="coolwarm", vmin=0.0, vmax=1.0, s=1.4, linewidths=0, rasterized=True, zorder=3)
    else:
        ax.scatter(xy[order, 0], xy[order, 1], c=v_norm[order], cmap="coolwarm", vmin=0.0, vmax=1.0, s=0.12, linewidths=0, rasterized=True, zorder=2)

    tc.plot_contours(ax, cnt, lw=0.65, color="k", keys=None if is_ss else CONTOUR_KEYS, zorder=6)

    if gpe_star is not None:
        ax.text(gpe_star[0], gpe_star[1], "*", color="white", fontsize=22, fontweight="bold", ha="center", va="center", zorder=9)

    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    dx, dy = xmax - xmin, ymax - ymin
    ax.set_xlim(xmin - 0.03 * dx, xmax + 0.03 * dx)
    if inv_y:
        ax.set_ylim(ymin - 0.03 * dy, ymax + 0.19 * dy)
    else:
        ax.set_ylim(ymin - 0.16 * dy, ymax + 0.03 * dy)
    if inv_x:
        ax.invert_xaxis()
    if inv_y:
        ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, style="italic", pad=4)

    if sb_len is not None:
        if inv_x:
            sx0 = xmin + 0.04 * dx
            sx1 = sx0 + sb_len
        else:
            sx1 = xmax - 0.04 * dx
            sx0 = sx1 - sb_len
        if inv_y:
            sy = ymax + 0.145 * dy
            ty = sy - 0.015 * dy
        else:
            sy = ymin - 0.105 * dy
            ty = sy + 0.015 * dy
        ax.plot([sx0, sx1], [sy, sy], color="k", lw=2.2, clip_on=False)
        ax.text((sx0 + sx1) / 2.0, ty, "1 cm", ha="center", va="bottom", fontsize=9, clip_on=False)


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    # S5C: #4 AP19 MERFISH+ and #4 AP19 Stereo-seq (cropped to outer AP19 tissue contour)
    m_c_xy, m_c_expr, m_c_meta = load_merfish_genes_norm(data_dir, "d4_ap19", S5C_GENES)
    s_c_xy, s_c_expr, s_c_meta = load_stereoseq_genes_expr(
        data_dir, "d4_ap19", S5C_GENES, rot_deg=-40.0, crop_ap19=True
    )

    # S5D: #1 AP34 MERFISH+ and #2 AP21 Stereo-seq (chip11, includes GPe at top-center)
    m_d_xy, m_d_expr, m_d_meta = load_merfish_genes_norm(data_dir, "d1_ap34", S5D_GENES)
    s_d_xy, s_d_expr, s_d_meta = load_stereoseq_genes_expr(data_dir, "d2_ap21", S5D_GENES, rot_deg=170.0)

    m_gpe = m_d_meta["gsm"] == "GPe"
    m_gpe_star = tuple(np.median(m_d_xy[m_gpe], axis=0)) if np.any(m_gpe) else None
    s_gpe = s_d_meta["sm"] == "Gpe"
    s_gpe_star = tuple(np.median(s_d_xy[s_gpe], axis=0)) if np.any(s_gpe) else None

    fig = plt.figure(figsize=(16.5, 9.6), dpi=300, facecolor="white")

    # Left half: Panel S5C (2 rows x 3 cols)
    fig.text(0.01, 0.97, "C", fontsize=17, fontweight="bold", va="top")
    fig.text(0.025, 0.72, "MERFISH+", fontsize=13, rotation=90, va="center", ha="center")
    fig.text(0.025, 0.27, "Stereo-seq", fontsize=13, rotation=90, va="center", ha="center")

    for ci, g in enumerate(S5C_GENES):
        ax1 = fig.add_axes([0.052 + ci * 0.132, 0.52, 0.128, 0.40])
        plot_gene_map(
            ax1, m_c_xy, m_c_expr[g], m_c_meta["cnt"],
            bool(m_c_meta["info"]["invert_x"]), bool(m_c_meta["info"]["invert_y"]),
            is_ss=False, sb_len=10000.0 if ci == 2 else None, title=g,
        )
        ax2 = fig.add_axes([0.052 + ci * 0.132, 0.06, 0.128, 0.40])
        plot_gene_map(
            ax2, s_c_xy, s_c_expr[g], s_c_meta["cnt"],
            False, False, is_ss=True, sb_len=20000.0 if ci == 2 else None, title=g,
        )

    # Colorbar at top-right of panel C (matching published Figure S5C)
    ax_cbc = fig.add_axes([0.452, 0.76, 0.011, 0.16])
    cbc = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="coolwarm"), cax=ax_cbc)
    cbc.set_ticks([0.0, 1.0])
    cbc.set_ticklabels(["Low", "High"])
    cbc.ax.tick_params(labelsize=9.5)

    # Right half: Panel S5D (2 rows x 3 cols)
    fig.text(0.512, 0.97, "D", fontsize=17, fontweight="bold", va="top")
    fig.text(0.527, 0.72, "MERFISH+", fontsize=13, rotation=90, va="center", ha="center")
    fig.text(0.527, 0.27, "Stereo-seq", fontsize=13, rotation=90, va="center", ha="center")

    for ci, g in enumerate(S5D_GENES):
        ax1 = fig.add_axes([0.555 + ci * 0.132, 0.52, 0.128, 0.40])
        plot_gene_map(
            ax1, m_d_xy, m_d_expr[g], m_d_meta["cnt"],
            bool(m_d_meta["info"]["invert_x"]), bool(m_d_meta["info"]["invert_y"]),
            is_ss=False, gpe_star=m_gpe_star, sb_len=10000.0 if ci == 2 else None, title=g,
        )
        ax2 = fig.add_axes([0.555 + ci * 0.132, 0.06, 0.128, 0.40])
        plot_gene_map(
            ax2, s_d_xy, s_d_expr[g], s_d_meta["cnt"],
            False, True, is_ss=True, gpe_star=s_gpe_star, sb_len=20000.0 if ci == 2 else None, title=g,
        )

    # Colorbar at top-right of panel D
    ax_cb = fig.add_axes([0.955, 0.76, 0.011, 0.16])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap="coolwarm"), cax=ax_cb)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=9.5)

    tc.save_figure(out_dir, "figs5cd", fig)

    # Quantitative regional enrichment metrics confirming published S5C & S5D patterns
    m_c_gsm = m_c_meta["gsm"]
    s_c_sm = s_c_meta["sm"]
    metrics: dict[str, object] = {
        "s5c_genes": S5C_GENES,
        "s5d_genes": S5D_GENES,
        "s5c_merfish_n_cells": int(len(m_c_xy)),
        "s5c_stereoseq_n_cells": int(s_c_meta["n_obs_total"]),
        "s5c_stereoseq_n_cells_cropped": int(len(s_c_xy)),
        "s5d_merfish_n_cells": int(len(m_d_xy)),
        "s5d_stereoseq_n_cells": int(s_d_meta["n_obs_total"]),
    }
    for g in S5C_GENES:
        m_str = np.isin(m_c_gsm, ["Caudate", "Putamen"])
        m_nac = np.isin(m_c_gsm, ["NAC_shell", "NAC_core"])
        m_wm = m_c_gsm == "White_matter"
        metrics[f"s5c_merfish_{g.lower()}_dorsal_str_mean"] = round(float(m_c_expr[g][m_str].mean()), 4)
        metrics[f"s5c_merfish_{g.lower()}_nac_mean"] = round(float(m_c_expr[g][m_nac].mean()), 4)
        metrics[f"s5c_merfish_{g.lower()}_wm_mean"] = round(float(m_c_expr[g][m_wm].mean()), 4)
        s_str = np.isin(s_c_sm, ["Caudate", "Putamen"])
        s_nac = s_c_sm == "NAC"
        metrics[f"s5c_stereoseq_{g.lower()}_dorsal_str_mean"] = round(float(s_c_expr[g][s_str].mean()), 5)
        metrics[f"s5c_stereoseq_{g.lower()}_nac_mean"] = round(float(s_c_expr[g][s_nac].mean()), 5)
    for g in S5D_GENES:
        metrics[f"s5d_merfish_{g.lower()}_gpe_mean"] = round(float(m_d_expr[g][m_gpe].mean()), 4)
        metrics[f"s5d_merfish_{g.lower()}_wm_mean"] = round(float(m_d_expr[g][m_d_meta["gsm"] == "White_matter"].mean()), 4)
        metrics[f"s5d_stereoseq_{g.lower()}_gpe_mean"] = round(float(s_d_expr[g][s_gpe].mean()), 5)
        metrics[f"s5d_stereoseq_{g.lower()}_wm_mean"] = round(float(s_d_expr[g][s_d_meta["sm"] == "White_matter"].mean()), 5)

    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
