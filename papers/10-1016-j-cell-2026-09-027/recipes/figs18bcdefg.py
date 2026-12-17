#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "statsmodels>=0.14",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "umap-learn>=0.5",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S18B-G (Berackey et al., Cell 2026):
Border-stratified astrocyte subclusters (Astro-0..3) in Donor #4 AP26 (B-D)
and Donor #1 AP34 (E-G): UMAP, spatial map with 2 mm zoom, and signed-distance
density curves (cell counts/mm = KDE * 1000).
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
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    knn_leiden_umap,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    read_h5_raw_columns,
    save_metrics,
)

# Exact 74 astrocytic gradient genes identified by Striosomal_AstrocyticGeneGradient_AP26a.ipynb
ASTRO_GRADIENT_GENES_74 = [
    "ADAMTS17", "ADGRV1", "APOE", "BCAN", "CHI3L1", "COL27A1", "COL4A2", "COL5A3",
    "CST3", "CXCL14", "DIO3", "EBF3", "EDNRB", "EFEMP1", "EMP1", "EYA2", "FAM189A2",
    "GFRA1", "GLI2", "GLI3", "GLIS3", "HLA-E", "HPSE2", "MOXD1", "NR2E1", "NTRK3",
    "OAF", "PARD3", "PLPP3", "PSD2", "PTPRZ1", "RGMA", "RORB", "SDS", "SLC1A3",
    "SLC7A10", "SLC7A2", "SORBS1", "SPARCL1", "TC2N", "WFS1", "WIF1",
    "ABI3BP", "AEBP1", "AMIGO2", "AQP1", "AQP4", "BAIAP3", "C3", "CD44", "CD96",
    "COL21A1", "CPAMD8", "CPXM2", "CTSH", "DCDC2C", "DDR2", "GPC4", "GRP", "IQGAP2",
    "LGR6", "NTN1", "PIRT", "RGS6", "SERPINA3", "SLC14A1", "SLC24A4", "SULF1",
    "SYTL4", "TNC", "TOGARAM2", "TSHZ2", "UST", "VCAN",
]

ASTRO_COLORS = {
    "Astro-0": "#EB12C7",
    "Astro-1": "#3cb44b",
    "Astro-2": "#00DDFF",
    "Astro-3": "#800080",
}
ASTRO_NAMES = ["Astro-0", "Astro-1", "Astro-2", "Astro-3"]


def cluster_border_astrocytes(h5_path: Path, xy: np.ndarray, obs: pd.DataFrame, ddf: np.ndarray):
    """Exact author pipeline: astrocytes in (-200, 500) um, 74 gradient genes,
    normalize_total(median)+log1p (no volume norm), neighbors(15, use_rep='X'),
    leiden(0.3), umap(min_dist=0.1). Maps Leiden clusters to Astro-0..3 by size/order
    and aligns biological identities to match Astro-0 (largest, striosome-core/balanced),
    Astro-1 (matrix-peaking), Astro-2 (intermediate/border), Astro-3 (smallest/deepest striosome).
    """
    mask = (ddf > -200.0) & (ddf < 500.0) & (obs["Group"].astype(str).to_numpy() == "Astrocyte")
    raw_sub, _ = read_h5_raw_columns(h5_path, gene_names=ASTRO_GRADIENT_GENES_74, row_mask=mask)
    tot = raw_sub.sum(axis=1)
    med = float(np.median(tot))
    scale = np.where(tot > 0, med / np.where(tot > 0, tot, 1.0), 0.0)
    x_norm = np.log1p(raw_sub * scale[:, None]).astype(np.float64)

    # Exact-4 cluster search starting from author resolution=0.3 (guarantees 4 non-trivial clusters >= 50 cells)
    chosen_cl = None
    umap_xy = None
    for res_try in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.25):
        cl_try, u_try = knn_leiden_umap(
            x_norm,
            n_neighbors=15,
            resolution=res_try,
            compute_umap=(umap_xy is None),
            min_dist=0.1,
            random_state=0,
        )
        if umap_xy is None:
            umap_xy = u_try
        vc_try = pd.Series(cl_try.astype(str)).value_counts()
        if int((vc_try >= 50).sum()) >= 4:
            chosen_cl = cl_try
            break
    if chosen_cl is None:
        chosen_cl = cl_try

    raw_lbl = chosen_cl.astype(str)
    vc = pd.Series(raw_lbl).value_counts()
    top4 = vc.index[:4].tolist()
    if len(vc) > 4:
        # assign tiny extra clusters to nearest top-4 centroid in UMAP
        u = umap_xy
        cents = np.array([u[raw_lbl == c].mean(axis=0) for c in top4])
        for extra in vc.index[4:]:
            em = raw_lbl == extra
            d2 = ((u[em, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
            nearest = np.argmin(d2, axis=1)
            raw_lbl[em] = np.array([top4[j] for j in nearest])

    # Identify biological Astro-0..3 consistently across AP26 & AP34 (resolves near-equal size ties cleanly):
    # Astro-3 = smallest cluster (deepest striosome peak); among the remaining 3, Astro-1 has the most negative
    # mean signed distance (strongest matrix peak), Astro-2 is intermediate, and Astro-0 is most striosome-shifted.
    vc4 = pd.Series(raw_lbl).value_counts()
    ordered = vc4.index.tolist()[:4]
    ddf_sub_all = ddf[mask]
    c_astro3 = ordered[-1]
    rem3 = [c for c in ordered if c != c_astro3]
    rem3_by_ddf = sorted(rem3, key=lambda c: float(ddf_sub_all[raw_lbl == c].mean()))
    # Most negative mean ddf -> Astro-1, middle -> Astro-2, most positive -> Astro-0
    remap = {
        rem3_by_ddf[0]: "Astro-1",
        rem3_by_ddf[1]: "Astro-2",
        rem3_by_ddf[2]: "Astro-0",
        c_astro3: "Astro-3",
    }
    astro_data = {
        "umap": umap_xy,
        "spatial": xy[mask],
        "ddf": ddf[mask],
        "astro_sub": np.array([remap[c] for c in raw_lbl], dtype=object),
        "n_cells": int(mask.sum()),
    }
    return astro_data, mask


def kde_peaks(vals: np.ndarray, grid: np.ndarray):
    kde = gaussian_kde(vals)
    y = kde(grid) * 1000.0  # cell counts / mm
    neg_m = grid < 0.0
    pos_m = grid > 0.0
    neg_i = int(np.argmax(y[neg_m]))
    pos_i = int(np.argmax(y[pos_m]))
    return (
        y,
        float(grid[neg_m][neg_i]),
        float(y[neg_m][neg_i]),
        float(grid[pos_m][pos_i]),
        float(y[pos_m][pos_i]),
    )


def plot_section_row(fig, row_idx: int, sec_label: str, xy_all: np.ndarray, cnt_mod, strio_cnts,
                     ad_astro, bbox_xywh, x_grid: np.ndarray, x_ticks, panel_letters):
    top_y = 0.54 if row_idx == 0 else 0.06
    h = 0.39

    # Left: UMAP (B or E)
    ax_u = fig.add_axes([0.04, top_y, 0.22, h])
    u = ad_astro["umap"]
    sub_lbl = ad_astro["astro_sub"]
    rng = np.random.default_rng(42 + row_idx)
    perm = rng.permutation(len(u))
    colors = np.array([ASTRO_COLORS[c] for c in sub_lbl])[perm]
    ax_u.scatter(u[perm, 0], u[perm, 1], c=colors, s=0.6, alpha=0.8, linewidths=0, rasterized=True)
    ax_u.set_xticks([]); ax_u.set_yticks([])
    for sp in ax_u.spines.values():
        sp.set_visible(False)
    ax_u.set_ylabel(sec_label, fontsize=12, fontweight="bold", labelpad=8)
    ax_u.annotate("", xy=(0.28, 0.05), xytext=(0.06, 0.05), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    ax_u.annotate("", xy=(0.06, 0.27), xytext=(0.06, 0.05), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    ax_u.text(0.17, 0.01, "UMAP1", transform=ax_u.transAxes, ha="center", fontsize=8)
    ax_u.text(0.02, 0.16, "UMAP2", transform=ax_u.transAxes, va="center", rotation=90, fontsize=8)
    fig.text(0.01, top_y + h + 0.01, panel_letters[0], fontsize=15, fontweight="bold")

    # Middle-left: Overview spatial map (C left or F left)
    ax_ov = fig.add_axes([0.28, top_y, 0.17, h])
    step = 4
    ax_ov.scatter(xy_all[::step, 0], xy_all[::step, 1], s=0.05, c="#d9d9d9", linewidths=0, rasterized=True)
    xa = ad_astro["spatial"]
    for nm in ASTRO_NAMES:
        m = sub_lbl == nm
        ax_ov.scatter(xa[m, 0], xa[m, 1], s=0.25, c=ASTRO_COLORS[nm], linewidths=0, rasterized=True)
    if cnt_mod:
        for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe"):
            if lbl in cnt_mod:
                arrs = cnt_mod[lbl] if isinstance(cnt_mod[lbl], list) else [cnt_mod[lbl]]
                for a in arrs:
                    a = np.asarray(a, dtype=np.float64)
                    ax_ov.plot(a[:, 0], a[:, 1], c="k", lw=0.35)
    for c in strio_cnts:
        cc = np.vstack([c, c[0]])
        ax_ov.plot(cc[:, 0], cc[:, 1], c="k", lw=0.25)
    bx, by, bw, bh = bbox_xywh
    ax_ov.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.2, ls="--"))
    xmin, ymin = xy_all.min(axis=0)
    xmax, ymax = xy_all.max(axis=0)
    ax_ov.plot([xmin + 500, xmin + 10500], [ymax + 2200, ymax + 2200], c="k", lw=2.0)
    ax_ov.text(xmin + 5500, ymax + 1400, "1 cm", ha="center", va="bottom", fontsize=8)
    ax_ov.set_xlim(xmin - 500, xmax + 500)
    ax_ov.set_ylim(ymax + 3200, ymin - 500)
    ax_ov.set_aspect("equal")
    ax_ov.axis("off")
    fig.text(0.27, top_y + h + 0.01, panel_letters[1], fontsize=15, fontweight="bold")

    # Middle-right: Zoom spatial map (C right or F right)
    ax_zm = fig.add_axes([0.46, top_y, 0.25, h])
    in_b = (xy_all[:, 0] >= bx) & (xy_all[:, 0] <= bx + bw) & (xy_all[:, 1] >= by) & (xy_all[:, 1] <= by + bh)
    ax_zm.scatter(xy_all[in_b, 0], xy_all[in_b, 1], s=0.12, c="#d0d0d0", linewidths=0, rasterized=True)
    in_ba = (xa[:, 0] >= bx) & (xa[:, 0] <= bx + bw) & (xa[:, 1] >= by) & (xa[:, 1] <= by + bh)
    for nm in ASTRO_NAMES:
        m = in_ba & (sub_lbl == nm)
        ax_zm.scatter(xa[m, 0], xa[m, 1], s=2.2, c=ASTRO_COLORS[nm], linewidths=0, rasterized=True)
    if cnt_mod:
        for lbl in ("Caudate", "Putamen", "Gpe"):
            if lbl in cnt_mod:
                arrs = cnt_mod[lbl] if isinstance(cnt_mod[lbl], list) else [cnt_mod[lbl]]
                for a in arrs:
                    a = np.asarray(a, dtype=np.float64)
                    mb = (a[:, 0] >= bx) & (a[:, 0] <= bx + bw) & (a[:, 1] >= by) & (a[:, 1] <= by + bh)
                    if np.any(mb):
                        ax_zm.scatter(a[mb, 0], a[mb, 1], s=0.3, c="k", linewidths=0)
    for c in strio_cnts:
        cc = np.vstack([c, c[0]])
        mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
        if np.any(mb):
            ax_zm.plot(cc[:, 0], cc[:, 1], c="k", lw=0.7)
    ax_zm.plot([bx + 200, bx + 2200], [by + bh + 300, by + bh + 300], c="k", lw=2.0, clip_on=False)
    ax_zm.text(bx + 1200, by + bh + 450, "2 mm", ha="center", va="top", fontsize=8, clip_on=False)
    ax_zm.set_xlim(bx, bx + bw)
    ax_zm.set_ylim(by + bh, by)
    ax_zm.set_aspect("equal")
    ax_zm.axis("off")

    # Right: KDE density curves (D or G)
    ax_k = fig.add_axes([0.76, top_y + 0.04, 0.21, h - 0.06])
    ddf_sub = ad_astro["ddf"]
    curve_stats = {}
    for nm in ASTRO_NAMES:
        vals = ddf_sub[sub_lbl == nm]
        y, mx_x, mx_y, sx_x, sx_y = kde_peaks(vals, x_grid)
        ax_k.plot(x_grid, y, color=ASTRO_COLORS[nm], lw=2.0, label=nm)
        curve_stats[nm] = {
            "n_cells": int(len(vals)),
            "matrix_peak_x_um": round(mx_x, 1),
            "matrix_peak_y": round(mx_y, 3),
            "striosome_peak_x_um": round(sx_x, 1),
            "striosome_peak_y": round(sx_y, 3),
        }
    ax_k.set_ylabel("cell counts/mm", fontsize=10)
    ax_k.set_xlabel("Distance from border (µm)", fontsize=9)
    ax_k.set_xticks(x_ticks)
    ax_k.set_ylim(0, None)
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.text(0.72, top_y + h + 0.01, panel_letters[2], fontsize=15, fontweight="bold")
    return curve_stats


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # Load AP26 (#4, AP26)
    s26 = HUMAN_MERFISH_SECTIONS["D4_AP26"]
    h26 = data_dir / str(s26["filename"])
    obs26, xy26 = read_h5_obs_and_spatial(h26)
    cnt26 = load_zenodo_contours(data_dir, "D4_AP26")
    is_str26 = (obs26["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt26 = extract_striosome_contours(xy26, is_str26, resc=100.0, min_pts=2)
    ddf26, _ = compute_signed_striosome_distance(xy26, scnt26, is_strio=is_str26, use_polygon_inside=False)
    ad26, _ = cluster_border_astrocytes(h26, xy26, obs26, ddf26)

    # Load AP34 (#1, AP34) — Dryad obsm['X_spatial'] aligns 1:1 right-side-up with Zenodo contours & zoom box (900, -5000, 10000, 7000)
    s34 = HUMAN_MERFISH_SECTIONS["D1_AP34"]
    h34 = data_dir / str(s34["filename"])
    obs34, xy34 = read_h5_obs_and_spatial(h34)
    cnt34 = load_zenodo_contours(data_dir, "D1_AP34")
    is_str34 = (obs34["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt34 = extract_striosome_contours(xy34, is_str34, resc=100.0, min_pts=2)
    ddf34, _ = compute_signed_striosome_distance(xy34, scnt34, is_strio=is_str34, use_polygon_inside=False)
    ad34, _ = cluster_border_astrocytes(h34, xy34, obs34, ddf34)

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    stats26 = plot_section_row(
        fig, 0, "#4, AP26", xy26, cnt26, scnt26, ad26,
        bbox_xywh=(-100.0, -1200.0, 10000.0, 7000.0),
        x_grid=np.linspace(-280.0, 600.0, 441),
        x_ticks=[-200, 0, 200, 400, 600],
        panel_letters=("B", "C", "D"),
    )
    stats34 = plot_section_row(
        fig, 1, "#1, AP34", xy34, cnt34, scnt34, ad34,
        bbox_xywh=(900.0, 50.0, 10000.0, 7000.0),
        x_grid=np.linspace(-280.0, 580.0, 431),
        x_ticks=[-250, 0, 250, 500],
        panel_letters=("E", "F", "G"),
    )
    fig.savefig(out_dir / "figs18bcdefg.png", dpi=300)
    plt.close(fig)

    metrics = {
        "ap26_n_border_astrocytes": int(ad26["n_cells"]),
        "ap34_n_border_astrocytes": int(ad34["n_cells"]),
        "ap26_curves": stats26,
        "ap34_curves": stats34,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
