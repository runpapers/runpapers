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
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "umap-learn>=0.5",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures 6E-G (Berackey et al., Cell 2026):
Human striosome-matrix border organization:
  - 6E: Signed distance map for #4 AP19 (left) and #1 AP34 (right, with zoom box),
        matching author mainFig6 Cell 36 scatter clipping (vmin=-50, vmax=500, mask < -100)
        and colorbar range (-200..500 um).
  - 6F: 12-row cell-type fraction heatmap (-200 to +500 um, step 50 um) with Astro-0..3
        border subclusters, using author min-max [0,1] scaling under the 'Z-scored cell type fraction'
        label (true Z-scores also emitted in metrics.json as documented discrepancy).
  - 6G: Enlarged #1 AP34 Putamen zoom (2 mm) showing Oligo OPALIN (left) and Astro-0..3 (right).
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    SHORT_NAME_2026,
    compute_border_binned_matrix,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    knn_leiden_umap,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    load_zenodo_palette,
    read_h5_obs_and_spatial,
    read_h5_raw_columns,
    save_metrics,
    transform_xy_and_contours,
)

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

FIG6F_ROWS = [
    "STRd D1 Matrix MSN",
    "STRd D2 Matrix MSN",
    "Oligo PLEKHG1",
    "ImOligo",
    "Oligo OPALIN",
    "Astro-1",
    "Astro-2",
    "Astro-3",
    "Astro-0",
    "Endo",
    "STRd D1 Striosome MSN",
    "STRd D2 Striosome MSN",
]

# Published Figure 6G Astro-0..3 palette (gold, green, purple, cyan)
FIG6G_ASTRO_COLORS = {
    "Astro-0": "#e6a40a",
    "Astro-1": "#3cb44b",
    "Astro-2": "#800080",
    "Astro-3": "#00ddff",
}


def subcluster_astro_border(h5_path: Path, obs: pd.DataFrame, ddf: np.ndarray) -> np.ndarray:
    mask = (ddf > -200.0) & (ddf < 500.0) & (obs["Group"].astype(str).to_numpy() == "Astrocyte")
    raw_sub, _ = read_h5_raw_columns(h5_path, gene_names=ASTRO_GRADIENT_GENES_74, row_mask=mask)
    tot = raw_sub.sum(axis=1)
    med = float(np.median(tot))
    scale = np.where(tot > 0, med / np.where(tot > 0, tot, 1.0), 0.0)
    x_norm = np.log1p(raw_sub * scale[:, None]).astype(np.float64)

    chosen_cl = None
    for res_try in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.25):
        cl_try, _ = knn_leiden_umap(x_norm, n_neighbors=15, resolution=res_try, compute_umap=False, random_state=0)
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
        cents = np.array([x_norm[raw_lbl == c].mean(axis=0) for c in top4])
        for extra in vc.index[4:]:
            em = raw_lbl == extra
            d2 = ((x_norm[em, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
            raw_lbl[em] = np.array([top4[j] for j in np.argmin(d2, axis=1)])
    vc4 = pd.Series(raw_lbl).value_counts()
    ordered = vc4.index.tolist()[:4]
    ddf_sub_all = ddf[mask]
    c_astro3 = ordered[-1]
    rem3 = [c for c in ordered if c != c_astro3]
    rem3_by_ddf = sorted(rem3, key=lambda c: float(ddf_sub_all[raw_lbl == c].mean()))
    remap = {
        rem3_by_ddf[0]: "Astro-1",
        rem3_by_ddf[1]: "Astro-2",
        rem3_by_ddf[2]: "Astro-0",
        c_astro3: "Astro-3",
    }
    out = obs["Group"].astype(str).to_numpy().copy()
    out[mask] = np.array([remap[c] for c in raw_lbl])
    return out


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    palette = load_zenodo_palette(data_dir)

    # 1. Load #4 AP19 (left of 6E) using Zenodo CSV xy + contours + author orientation
    s19 = HUMAN_MERFISH_SECTIONS["D4_AP19"]
    obs19, _ = read_h5_obs_and_spatial(data_dir / str(s19["filename"]))
    xy19_raw = load_zenodo_csv_xy(data_dir, "D4_AP19")
    cnt19_raw = load_zenodo_contours(data_dir, "D4_AP19")
    xy19, cnt19 = transform_xy_and_contours(xy19_raw, cnt19_raw, float(s19["rot_deg"]), bool(s19["reverse_coord"]))
    is_str19 = (obs19["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt19 = extract_striosome_contours(xy19, is_str19, resc=100.0, min_pts=4)
    ddf19, _ = compute_signed_striosome_distance(xy19, scnt19, is_strio=is_str19, use_polygon_inside=False)

    # 2. Load #1 AP34 (right of 6E & zoom 6G) using Dryad X_spatial (aligns 1:1 right-side-up with Zenodo contours)
    s34 = HUMAN_MERFISH_SECTIONS["D1_AP34"]
    h34 = data_dir / str(s34["filename"])
    obs34, xy34 = read_h5_obs_and_spatial(h34)
    cnt34 = load_zenodo_contours(data_dir, "D1_AP34")
    is_str34 = (obs34["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt34 = extract_striosome_contours(xy34, is_str34, resc=100.0, min_pts=2)
    ddf34, _ = compute_signed_striosome_distance(xy34, scnt34, is_strio=is_str34, use_polygon_inside=False)
    lbl34_astro = subcluster_astro_border(h34, obs34, ddf34)

    # 3. Load #4 AP26 (for exact 12-row Fig 6F heatmap per Striosome_celltype_organization_AP26a.ipynb Cell 54)
    s26 = HUMAN_MERFISH_SECTIONS["D4_AP26"]
    h26 = data_dir / str(s26["filename"])
    obs26, xy26 = read_h5_obs_and_spatial(h26)
    is_str26 = (obs26["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt26 = extract_striosome_contours(xy26, is_str26, resc=100.0, min_pts=2)
    ddf26, _ = compute_signed_striosome_distance(xy26, scnt26, is_strio=is_str26, use_polygon_inside=False)
    lbl26_astro = subcluster_astro_border(h26, obs26, ddf26)

    bins26, frac26, mm26, zs26 = compute_border_binned_matrix(ddf26, lbl26_astro, FIG6F_ROWS, dm=-200.0, dM=500.0, bin_size=50.0)
    # Also compute AP34 12-row heatmap for comparison in metrics
    bins34, frac34, mm34, zs34 = compute_border_binned_matrix(ddf34, lbl34_astro, FIG6F_ROWS, dm=-200.0, dM=500.0, bin_size=50.0)

    # --- Render composite 6E | 6F | 6G ---
    fig = plt.figure(figsize=(17.0, 4.8), dpi=300)

    # Panel 6E left (#4 AP19)
    ax_e1 = fig.add_axes([0.04, 0.08, 0.16, 0.80])
    step = 4
    ax_e1.scatter(xy19[::step, 0], xy19[::step, 1], s=0.04, c="#e0e0e0", linewidths=0, rasterized=True)
    m19 = ddf19 >= -100.0
    ax_e1.scatter(xy19[m19, 0], xy19[m19, 1], s=0.08, c=ddf19[m19], cmap="viridis", vmin=-50.0, vmax=500.0, linewidths=0, rasterized=True)
    if cnt19:
        for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe", "Internal_Capsule"):
            if lbl in cnt19:
                arrs = cnt19[lbl] if isinstance(cnt19[lbl], list) else [cnt19[lbl]]
                for a in arrs:
                    a = np.asarray(a, dtype=np.float64)
                    ax_e1.plot(a[:, 0], a[:, 1], c="#444444", lw=0.35)
    ax_e1.invert_xaxis()
    ax_e1.invert_yaxis()
    ax_e1.set_aspect("equal")
    ax_e1.axis("off")

    # Panel 6E colorbar (matches author mainFig6 Cell 36: -200 to 500 ticks)
    cax_e = fig.add_axes([0.032, 0.56, 0.011, 0.30])
    cb_e = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=-200.0, vmax=500.0), cmap="viridis"),
                        cax=cax_e, ticks=[-200, -100, 0, 100, 200, 300, 400, 500])
    cb_e.ax.tick_params(labelsize=7, length=2)
    cb_e.set_label("Distance from border (µm)", fontsize=7.5, labelpad=2)
    cax_e.yaxis.set_label_position("left")

    # Panel 6E right (#1 AP34 with zoom box (900, 50, 10000, 7000))
    ax_e2 = fig.add_axes([0.20, 0.08, 0.16, 0.84])
    ax_e2.scatter(xy34[::step, 0], xy34[::step, 1], s=0.04, c="#e0e0e0", linewidths=0, rasterized=True)
    m34 = ddf34 >= -100.0
    ax_e2.scatter(xy34[m34, 0], xy34[m34, 1], s=0.08, c=ddf34[m34], cmap="viridis", vmin=-50.0, vmax=500.0, linewidths=0, rasterized=True)
    if cnt34:
        for lbl in ("Caudate", "Putamen", "Gpi", "Gpe", "BNST"):
            if lbl in cnt34:
                arrs = cnt34[lbl] if isinstance(cnt34[lbl], list) else [cnt34[lbl]]
                for a in arrs:
                    a = np.asarray(a, dtype=np.float64)
                    ax_e2.plot(a[:, 0], a[:, 1], c="#444444", lw=0.4)
    bx, by, bw, bh = 900.0, 50.0, 10000.0, 7000.0
    ax_e2.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.2))
    x34min, y34min = xy34.min(axis=0)
    x34max, y34max = xy34.max(axis=0)
    ax_e2.plot([x34min + 1000, x34min + 11000], [y34max + 2200, y34max + 2200], c="k", lw=2.0)
    ax_e2.text(x34min + 6000, y34max + 1400, "10 mm", ha="center", va="bottom", fontsize=8)
    ax_e2.set_ylim(y34max + 3000, y34min - 500)
    ax_e2.set_aspect("equal")
    ax_e2.axis("off")
    fig.text(0.01, 0.93, "E", fontsize=15, fontweight="bold")

    # Panel 6F: 12-row border heatmap
    ax_f = fig.add_axes([0.455, 0.24, 0.195, 0.60])
    im_f = ax_f.imshow(mm26, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    row_labels = [SHORT_NAME_2026.get(r, r) for r in FIG6F_ROWS]
    ax_f.set_yticks(np.arange(len(row_labels)))
    ax_f.set_yticklabels(row_labels, fontsize=8.5)
    ax_f.set_xticks(np.arange(len(bins26)))
    ax_f.set_xticklabels([str(b) for b in bins26], rotation=90, fontsize=7.5)
    ax_f.set_title("Cell type distribution relative to the\nstrio-mat border in Human", fontsize=9.5, pad=6)
    ax_f.set_xlabel("toward matrix  ←  border (µm)  →  toward striosome center", fontsize=7.5, labelpad=4)
    for sp in ax_f.spines.values():
        sp.set_visible(False)
    cax_f = fig.add_axes([0.658, 0.34, 0.009, 0.38])
    cb_f = fig.colorbar(im_f, cax=cax_f, ticks=[0.0, 0.5, 1.0])
    cb_f.set_label("Z-scored cell type fraction", fontsize=8, labelpad=4)
    cb_f.ax.tick_params(labelsize=7.5)
    cax_f.yaxis.set_label_position("right")
    cb_f.outline.set_visible(False)
    fig.text(0.375, 0.93, "F", fontsize=15, fontweight="bold")

    # Panel 6G: #1 AP34 Putamen zoom (left: Oligo OPALIN, right: Astro-0..3)
    # Filter foreground points to the border distance band [-200, +500] um per Striosome_celltype_organization_AP34a.ipynb
    in_b = (xy34[:, 0] >= bx) & (xy34[:, 0] <= bx + bw) & (xy34[:, 1] >= by) & (xy34[:, 1] <= by + bh)
    in_band = in_b & (ddf34 >= -200.0) & (ddf34 <= 500.0)
    grp34 = obs34["Group"].astype(str).to_numpy()
    oligo_col = palette.get("Oligo OPALIN", "#d205cf")

    ax_g1 = fig.add_axes([0.708, 0.14, 0.138, 0.70])
    ax_g1.scatter(xy34[in_b, 0], xy34[in_b, 1], s=0.08, c="#d8d8d8", linewidths=0, rasterized=True)
    m_ol = in_band & (grp34 == "Oligo OPALIN")
    ax_g1.scatter(xy34[m_ol, 0], xy34[m_ol, 1], s=0.55, c=oligo_col, alpha=0.82, linewidths=0, rasterized=True, zorder=3)
    for c in scnt34:
        cc = np.vstack([c, c[0]])
        mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
        if np.any(mb):
            ax_g1.plot(cc[:, 0], cc[:, 1], c="k", lw=0.65, zorder=4)
    ax_g1.plot([bx + 7400, bx + 9400], [by + bh + 350, by + bh + 350], c="k", lw=2.0, clip_on=False)
    ax_g1.set_xlim(bx, bx + bw)
    ax_g1.set_ylim(by + bh, by)
    ax_g1.set_aspect("equal")
    ax_g1.axis("off")
    ax_g1.scatter([], [], c=oligo_col, s=45, label="Oligo OPALIN")
    ax_g1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.2, handletextpad=0.3)

    ax_g2 = fig.add_axes([0.854, 0.14, 0.138, 0.70])
    ax_g2.scatter(xy34[in_b, 0], xy34[in_b, 1], s=0.08, c="#d8d8d8", linewidths=0, rasterized=True)
    # Shuffle Astro-0..3 foreground points together so dominant Astro-0 (orange, core +500 um) is never hidden
    m_any_astro = in_band & np.isin(lbl34_astro, ["Astro-0", "Astro-1", "Astro-2", "Astro-3"])
    a_idx = np.flatnonzero(m_any_astro)
    rng_g = np.random.default_rng(0)
    a_perm = a_idx[rng_g.permutation(len(a_idx))]
    a_cols = [FIG6G_ASTRO_COLORS[lbl34_astro[k]] for k in a_perm]
    ax_g2.scatter(xy34[a_perm, 0], xy34[a_perm, 1], s=2.2, c=a_cols, alpha=0.90, linewidths=0, rasterized=True, zorder=3)
    for nm in ("Astro-0", "Astro-1", "Astro-2", "Astro-3"):
        ax_g2.scatter([], [], s=40, c=FIG6G_ASTRO_COLORS[nm], label=nm)
    for c in scnt34:
        cc = np.vstack([c, c[0]])
        mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
        if np.any(mb):
            ax_g2.plot(cc[:, 0], cc[:, 1], c="k", lw=0.65, zorder=4)
    ax_g2.plot([bx + 7400, bx + 9400], [by + bh + 350, by + bh + 350], c="k", lw=2.0, clip_on=False)
    ax_g2.text(bx + 8400, by + bh + 520, "2 mm", ha="center", va="top", fontsize=8, clip_on=False)
    ax_g2.set_xlim(bx, bx + bw)
    ax_g2.set_ylim(by + bh, by)
    ax_g2.set_aspect("equal")
    ax_g2.axis("off")
    ax_g2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18),
                 fontsize=7.5, markerscale=1.0, handletextpad=0.2, columnspacing=0.6)
    fig.text(0.69, 0.93, "G", fontsize=15, fontweight="bold")

    fig.savefig(out_dir / "fig6efg.png", dpi=300)
    plt.close(fig)

    # Metrics: emit every heatmap row peak bin, min-max matrix, AND true z-score matrix (discrepancy audit)
    row_peaks_ap26 = {}
    row_peaks_ap34 = {}
    for i, r in enumerate(FIG6F_ROWS):
        short = SHORT_NAME_2026.get(r, r)
        row_peaks_ap26[short] = {
            "peak_bin_um": int(bins26[int(np.argmax(mm26[i]))]),
            "min_bin_um": int(bins26[int(np.argmin(mm26[i]))]),
            "raw_frac_min": round(float(frac26[i].min()), 5),
            "raw_frac_max": round(float(frac26[i].max()), 5),
            "minmax_row": [round(float(v), 4) for v in mm26[i]],
            "true_zscore_row": [round(float(v), 4) for v in zs26[i]],
        }
        row_peaks_ap34[short] = {
            "peak_bin_um": int(bins34[int(np.argmax(mm34[i]))]),
            "minmax_row": [round(float(v), 4) for v in mm34[i]],
        }

    metrics = {
        "n_bins": int(len(bins26)),
        "bins_um": [int(b) for b in bins26],
        "n_rows": int(len(FIG6F_ROWS)),
        "fig6e_scatter_clip_um": [-50, 500],
        "fig6e_colorbar_um": [-200, 500],
        "fig6f_scaling_used": "min_max_0_to_1_matching_author_notebook",
        "fig6f_true_zscore_min": round(float(zs26.min()), 4),
        "fig6f_true_zscore_max": round(float(zs26.max()), 4),
        "ap34_zoom_oligo_opalin_cells": int(m_ol.sum()),
        "ap34_striosome_contours": int(len(scnt34)),
        "ap19_striosome_contours": int(len(scnt19)),
        "rows_ap26": row_peaks_ap26,
        "rows_ap34": row_peaks_ap34,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
