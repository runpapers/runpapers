#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.8",
#   "umap-learn>=0.5",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures 6K-M (Berackey et al., Cell 2026):
Marmoset striosome-matrix border organization:
  - 6K: Signed distance maps (-120 to +120 um) on anterior (CJ23.56.004.CX.42.20.07)
        and posterior (CJ23.56.004.CX.43.06.06) Marmoset Xenium sections (2 mm scale bar).
  - 6L: 7-row cell-type border heatmap (-120 to +120 um, step 30 um, min-max [0,1]
        scaling matching paper; true Z-scores also emitted in metrics.json).
  - 6M: Enlarged CX.42.20.07 zoom (500 um) showing border-enriched Oligo OPALIN
        and Astrocyte populations.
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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    SHORT_NAME_2026,
    compute_border_binned_matrix,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    knn_leiden_umap,
    save_metrics,
)

MARMOSET_ANT_SEC = "CJ23.56.004.CX.42.20.07"
MARMOSET_POST_SEC = "CJ23.56.004.CX.43.06.06"

SPN_GROUPS = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
    "STR D2 SMYD2-HTR7 SPN",
]

FIG6L_ROWS = [
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "Oligo OPALIN",
    "Astrocyte",
    "Endo",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
]


def segment_spn_striosome_matrix(xy_um: np.ndarray, groups: np.ndarray, is_str: np.ndarray, k: int = 50, res: float = 0.22):
    ref_mask = is_str & np.isin(groups, SPN_GROUPS)
    qry_mask = is_str.copy()

    ref_xy = xy_um[ref_mask]
    qry_xy = xy_um[qry_mask]
    ref_g = groups[ref_mask]
    uniq_g = sorted(SPN_GROUPS)
    g2i = {g: i for i, g in enumerate(uniq_g)}
    ref_gid = np.array([g2i[g] for g in ref_g], dtype=np.int32)

    tree = cKDTree(ref_xy)
    dists, idx = tree.query(qry_xy, k=min(k, len(ref_xy)), workers=1)
    r0 = 2.0 * np.quantile(dists, max(0.1, 5.0 / k), axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))

    comp = np.zeros((len(qry_xy), len(uniq_g)), dtype=np.float64)
    nbr_gid = ref_gid[idx]
    for gi in range(len(uniq_g)):
        comp[:, gi] = np.where(nbr_gid == gi, w, 0.0).sum(axis=1)
    norms = np.linalg.norm(comp, axis=1, keepdims=True)
    comp = comp / np.where(norms > 1e-12, norms, 1.0)

    cl_int, _ = knn_leiden_umap(comp, n_neighbors=20, resolution=res, compute_umap=False, random_state=0)
    cl = cl_int.astype(str)

    i_d1s, i_d2s = g2i["STRd D1 Striosome SPN"], g2i["STRd D2 Striosome SPN"]
    i_d1m, i_d2m = g2i["STRd D1 Matrix SPN"], g2i["STRd D2 Matrix SPN"]
    i_v1, i_v2 = g2i["STRv D1 SPN"], g2i["STRv D2 SPN"]

    comp_lbl = np.full(len(qry_xy), "Other", dtype=object)
    for c in np.unique(cl):
        m = cl == c
        mu = comp[m].mean(axis=0)
        strio_w = mu[i_d1s] + mu[i_d2s]
        mat_w = mu[i_d1m] + mu[i_d2m]
        strv_w = mu[i_v1] + mu[i_v2]
        if strv_w > max(strio_w, mat_w) * 1.05:
            comp_lbl[m] = "STRv"
        elif strio_w >= mat_w * 0.65:
            comp_lbl[m] = "Striosome"
        else:
            comp_lbl[m] = "Matrix"

    full_lbl = np.full(len(xy_um), "Non_STR", dtype=object)
    full_lbl[qry_mask] = comp_lbl
    return full_lbl


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xm = xm[xm["brain_section_label"].isin([MARMOSET_ANT_SEC, MARMOSET_POST_SEC]) & xm["qc_pass"]].copy()
    xr = pd.read_csv(data_dir / "marmoset_xenium_rotated_coordinates.csv", usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR", "GPe", "GPi"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    df = xm.merge(xr, on="cell_label").merge(xa, on="cell_label").merge(xc, on="cell_label")

    sec_res = {}
    for sec_id in (MARMOSET_ANT_SEC, MARMOSET_POST_SEC):
        sub = df[df["brain_section_label"] == sec_id].copy()
        # Keep dorsal up (no y-inversion: +y_rotated_mm is dorsal!)
        xy_um = sub[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64) * 1000.0
        grps = sub["Group"].astype(str).to_numpy()
        is_str = sub["STR"].to_numpy(dtype=bool)

        comp = segment_spn_striosome_matrix(xy_um, grps, is_str, k=50, res=0.22)
        is_strio = comp == "Striosome"
        scnts = extract_striosome_contours(xy_um, is_strio, resc=35.0, min_pts=4, min_area=18000.0)
        ddf, _ = compute_signed_striosome_distance(xy_um, scnts, is_strio=is_strio, use_polygon_inside=False)
        sec_res[sec_id] = {"xy": xy_um, "grps": grps, "is_strio": is_strio, "scnts": scnts, "ddf": ddf}

    ddf_pool = np.concatenate([sec_res[MARMOSET_ANT_SEC]["ddf"], sec_res[MARMOSET_POST_SEC]["ddf"]])
    grp_pool = np.concatenate([sec_res[MARMOSET_ANT_SEC]["grps"], sec_res[MARMOSET_POST_SEC]["grps"]])
    bins, frac, mm_mat, zs_mat = compute_border_binned_matrix(
        ddf_pool, grp_pool, FIG6L_ROWS, dm=-120.0, dM=120.0, bin_size=30.0
    )

    # --- Render composite 6K | 6L | 6M ---
    fig = plt.figure(figsize=(17.0, 4.8), dpi=300)
    ant = sec_res[MARMOSET_ANT_SEC]
    post = sec_res[MARMOSET_POST_SEC]

    xy_a = ant["xy"]
    xmin_a, ymin_a = xy_a.min(axis=0)
    xmax_a, ymax_a = xy_a.max(axis=0)
    # Tightly zoomed ~1.5 mm box over top arched striosome in dorsal caudate matching Fig 6K/6M
    bx = 1650.0
    by = -9000.0
    bw = 1550.0
    bh = 1250.0

    ax_k1 = fig.add_axes([0.06, 0.08, 0.145, 0.78])
    ax_k1.scatter(xy_a[:, 0], xy_a[:, 1], s=0.10, c="#e2e2e2", linewidths=0, rasterized=True)
    m_a = ant["ddf"] >= -120.0
    ax_k1.scatter(xy_a[m_a, 0], xy_a[m_a, 1], s=0.25, c=ant["ddf"][m_a], cmap="viridis", vmin=-120.0, vmax=120.0, linewidths=0, rasterized=True)
    for c in ant["scnts"]:
        cc = np.vstack([c, c[0]])
        ax_k1.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.45)
    ax_k1.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.3))
    ax_k1.set_aspect("equal")
    ax_k1.axis("off")

    cax_k = fig.add_axes([0.032, 0.56, 0.011, 0.30])
    cb_k = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=-120.0, vmax=120.0), cmap="viridis"),
        cax=cax_k, ticks=[-120, -80, -40, 0, 40, 80, 120],
    )
    cb_k.ax.tick_params(labelsize=7, length=2)
    cb_k.set_label("Distance from border (µm)", fontsize=7.5, labelpad=2)
    cax_k.yaxis.set_label_position("left")

    xy_p = post["xy"]
    ax_k2 = fig.add_axes([0.215, 0.08, 0.145, 0.80])
    ax_k2.scatter(xy_p[:, 0], xy_p[:, 1], s=0.10, c="#e2e2e2", linewidths=0, rasterized=True)
    m_p = post["ddf"] >= -120.0
    ax_k2.scatter(xy_p[m_p, 0], xy_p[m_p, 1], s=0.25, c=post["ddf"][m_p], cmap="viridis", vmin=-120.0, vmax=120.0, linewidths=0, rasterized=True)
    for c in post["scnts"]:
        cc = np.vstack([c, c[0]])
        ax_k2.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.45)
    xpmin, ypmin = xy_p.min(axis=0)
    xpmax, ypmax = xy_p.max(axis=0)
    ax_k2.plot([xpmin + 1000, xpmin + 3000], [ypmin - 600, ypmin - 600], c="k", lw=2.0)
    ax_k2.text(xpmin + 2000, ypmin - 350, "2 mm", ha="center", va="bottom", fontsize=8)
    ax_k2.set_ylim(ypmin - 1000, ypmax + 300)
    ax_k2.set_aspect("equal")
    ax_k2.axis("off")
    fig.text(0.01, 0.93, "K", fontsize=15, fontweight="bold")

    # Panel 6L: 7-row Marmoset border heatmap
    ax_l = fig.add_axes([0.455, 0.24, 0.195, 0.60])
    im_l = ax_l.imshow(mm_mat, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    row_labels = [SHORT_NAME_2026.get(r, r) for r in FIG6L_ROWS]
    ax_l.set_yticks(np.arange(len(row_labels)))
    ax_l.set_yticklabels(row_labels, fontsize=9)
    ax_l.set_xticks(np.arange(len(bins)))
    ax_l.set_xticklabels([str(b) for b in bins], rotation=90, fontsize=8.5)
    ax_l.set_title("Cell type distribution relative to the\nstrio-mat border in Marmoset", fontsize=9.5, pad=6)
    ax_l.set_xlabel("toward matrix  ←  border (µm)  →  toward striosome center", fontsize=7.5, labelpad=4)
    for sp in ax_l.spines.values():
        sp.set_visible(False)
    cax_l = fig.add_axes([0.658, 0.34, 0.009, 0.38])
    cb_l = fig.colorbar(im_l, cax=cax_l, ticks=[0.0, 0.5, 1.0])
    cb_l.set_label("Z-scored cell type fraction", fontsize=8, labelpad=4)
    cb_l.ax.tick_params(labelsize=7.5)
    cax_l.yaxis.set_label_position("right")
    cb_l.outline.set_visible(False)
    fig.text(0.375, 0.93, "L", fontsize=15, fontweight="bold")

    # Panel 6M: Zooms (Oligo OPALIN left, Astrocyte right, 500 um scale bar) filtered to [-120, +120] um border band
    in_b = (xy_a[:, 0] >= bx) & (xy_a[:, 0] <= bx + bw) & (xy_a[:, 1] >= by) & (xy_a[:, 1] <= by + bh)
    near_b = in_b & (ant["ddf"] >= -120.0) & (ant["ddf"] <= 120.0)
    oligo_m = near_b & (ant["grps"] == "Oligo OPALIN")
    astro_m = near_b & (ant["grps"] == "Astrocyte")

    for j_idx, (mask_ct, col_ct, title_ct) in enumerate([
        (oligo_m, "#d205cf", "Oligo OPALIN"),
        (astro_m, "#e6a40a", "Astrocyte"),
    ]):
        ax_m = fig.add_axes([0.708 + j_idx * 0.145, 0.14, 0.138, 0.70])
        ax_m.scatter(xy_a[in_b, 0], xy_a[in_b, 1], s=0.18, c="#d4d4d4", linewidths=0, rasterized=True)
        ax_m.scatter(xy_a[mask_ct, 0], xy_a[mask_ct, 1], s=5.0, c=col_ct, linewidths=0, rasterized=True)
        for c in ant["scnts"]:
            cc = np.vstack([c, c[0]])
            mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
            if np.any(mb):
                ax_m.plot(cc[:, 0], cc[:, 1], c="k", lw=0.85)
        ax_m.plot([bx + bw - 600, bx + bw - 100], [by - 90, by - 90], c="k", lw=2.0, clip_on=False)
        if j_idx == 1:
            ax_m.text(bx + bw - 350, by - 140, "500 µm", ha="center", va="top", fontsize=8, clip_on=False)
        ax_m.set_xlim(bx, bx + bw)
        ax_m.set_ylim(by, by + bh)
        ax_m.set_aspect("equal")
        ax_m.axis("off")
        ax_m.scatter([], [], c=col_ct, s=45, label=title_ct)
        ax_m.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.2, handletextpad=0.3)
    fig.text(0.69, 0.93, "M", fontsize=15, fontweight="bold")

    fig.savefig(out_dir / "fig6klm.png", dpi=300)
    plt.close(fig)

    rows_out = {}
    for i, r in enumerate(FIG6L_ROWS):
        short = SHORT_NAME_2026.get(r, r)
        rows_out[short] = {
            "peak_bin_um": int(bins[int(np.argmax(mm_mat[i]))]),
            "min_bin_um": int(bins[int(np.argmin(mm_mat[i]))]),
            "raw_frac_min": round(float(frac[i].min()), 5),
            "raw_frac_max": round(float(frac[i].max()), 5),
            "minmax_row": [round(float(v), 4) for v in mm_mat[i]],
            "true_zscore_row": [round(float(v), 4) for v in zs_mat[i]],
        }

    metrics = {
        "anterior_section": MARMOSET_ANT_SEC,
        "posterior_section": MARMOSET_POST_SEC,
        "n_bins": int(len(bins)),
        "bins_um": [int(b) for b in bins],
        "n_rows": int(len(FIG6L_ROWS)),
        "anterior_striosome_contours": int(len(ant["scnts"])),
        "posterior_striosome_contours": int(len(post["scnts"])),
        "zoom_oligo_opalin_cells": int(oligo_m.sum()),
        "zoom_astrocyte_cells": int(astro_m.sum()),
        "fig6l_true_zscore_min": round(float(zs_mat.min()), 4),
        "fig6l_true_zscore_max": round(float(zs_mat.max()), 4),
        "rows": rows_out,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
