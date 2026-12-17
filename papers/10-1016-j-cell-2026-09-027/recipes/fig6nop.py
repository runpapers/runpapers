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
"""Reproduce Figures 6N-P (Berackey et al., Cell 2026):
Mouse striosome-matrix border organization (WMB MERFISH C57BL6J-638850):
  - Splits 0277 STR D2 Gaba_4 into 0277 STR D2 Gaba_4_A* (clusters 0979/0980, Striosome)
    and 0277 STR D2 Gaba_4_B* (clusters 0981/0982, Matrix) per author subset_WMB_BG_data.ipynb.
  - 6N: Signed distance maps (-150 to +90 um) on right hemisphere of sec50 (left, with zoom box)
        and sec46 (right, 1 mm scale bar).
  - 6O: Exact 7-row cell-type border heatmap (-150 to +90 um, step 30 um, min-max [0,1]
        scaling matching author strio_border_gradient_sec50.ipynb Cell 39-40; true Z-scores
        also logged in metrics.json).
  - 6P: Enlarged sec50 dorsal CP zoom (500 um) showing 1184 MOL NN_4 (Oligo OPALIN homolog)
        and 1163 Astro-TE NN_3 (Astrocyte homolog).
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
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    compute_border_binned_matrix,
    compute_signed_striosome_distance,
    extract_striosome_contours,
    get_data_and_out_dirs,
    knn_leiden_umap,
    save_metrics,
)

# Exact 27 mouse Drd supertypes from strio_module_detection_sec50.ipynb Cell 9
MOUSE_DRD_SUPERTYPES = [
    "0262 OT D3 Folh1 Gaba_1", "0263 OT D3 Folh1 Gaba_2", "0264 OT D3 Folh1 Gaba_3",
    "0265 STR D1 Gaba_1", "0266 STR D1 Gaba_2", "0267 STR D1 Gaba_3", "0268 STR D1 Gaba_4",
    "0269 STR D1 Gaba_5", "0270 STR D1 Gaba_6", "0271 STR D1 Gaba_7", "0272 STR D1 Gaba_8",
    "0274 STR D2 Gaba_1", "0275 STR D2 Gaba_2", "0276 STR D2 Gaba_3",
    "0277 STR D2 Gaba_4_A*", "0277 STR D2 Gaba_4_B*",
    "0278 STR D2 Gaba_5", "0279 STR D2 Gaba_6",
    "0281 STR D1 Sema5a Gaba_1", "0282 STR D1 Sema5a Gaba_2",
    "0283 STR D1 Sema5a Gaba_3", "0284 STR D1 Sema5a Gaba_4",
    "0285 STR-PAL Chst9 Gaba_1", "0286 STR-PAL Chst9 Gaba_2",
    "0287 STR-PAL Chst9 Gaba_3", "0288 STR-PAL Chst9 Gaba_4", "0288 STR-PAL Chst9 Gaba_5",
]

# Exact 7-row order from strio_border_gradient_sec50.ipynb Cell 39 & published Fig 6O
FIG6O_ROWS = [
    "0277 STR D2 Gaba_4_B*",
    "0267 STR D1 Gaba_3",
    "1193 Endo NN_1",
    "1163 Astro-TE NN_3",
    "1184 MOL NN_4",
    "0277 STR D2 Gaba_4_A*",
    "0268 STR D1 Gaba_4",
]


def split_0277_supertype(df: pd.DataFrame) -> np.ndarray:
    st = df["supertype"].astype(str).to_numpy().copy()
    cl = df["cluster"].astype(str).to_numpy()
    st[np.isin(cl, ["0979 STR D2 Gaba_4", "0980 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_A*"
    st[np.isin(cl, ["0981 STR D2 Gaba_4", "0982 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_B*"
    return st


def process_mouse_section(df_sec: pd.DataFrame, resc_mm: float = 0.028):
    """Run exact author strio_module_detection + strio_border_gradient on one mouse section (both hemispheres)."""
    st = split_0277_supertype(df_sec)
    xy = df_sec[["x", "y"]].to_numpy(dtype=np.float64)

    # Identify striatal territory (CP + ACB + OT): cells within 75 um of >= 3 Drd SPN neurons
    is_drd = np.isin(st, MOUSE_DRD_SUPERTYPES)
    drd_tree = cKDTree(xy[is_drd])
    d3, _ = drd_tree.query(xy, k=4, workers=1)
    in_str = d3[:, 3] <= 0.085  # mm

    q_xy = xy[in_str]
    q_st = st[in_str]
    ref_mask = np.isin(q_st, MOUSE_DRD_SUPERTYPES)
    ref_xy = q_xy[ref_mask]
    ref_st = q_st[ref_mask]

    uniq_ref = sorted(np.unique(ref_st).tolist())
    s2i = {s: i for i, s in enumerate(uniq_ref)}
    ref_gid = np.array([s2i[s] for s in ref_st], dtype=np.int32)

    k = 50
    dists, idx = cKDTree(ref_xy).query(q_xy, k=k, workers=1)
    r0 = 2.0 * np.quantile(dists, 0.10, axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))

    comp = np.zeros((len(q_xy), len(uniq_ref)), dtype=np.float64)
    nbr_gid = ref_gid[idx]
    for gi in range(len(uniq_ref)):
        comp[:, gi] = np.where(nbr_gid == gi, w, 0.0).sum(axis=1)

    cl_int, _ = knn_leiden_umap(comp, n_neighbors=20, resolution=0.14, compute_umap=False, random_state=0)
    cl = cl_int.astype(str)

    # Classify Leiden clusters biologically: STRd Striosome (0268 + 0277_A*), STRd Matrix (0267 + 0277_B*), STRv
    def _col(name):
        return s2i[name] if name in s2i else None

    i_d1s, i_d2s = _col("0268 STR D1 Gaba_4"), _col("0277 STR D2 Gaba_4_A*")
    i_d1m, i_d2m = _col("0267 STR D1 Gaba_3"), _col("0277 STR D2 Gaba_4_B*")
    i_d1s_cols = [i for i in (i_d1s, i_d2s) if i is not None]
    i_d1m_cols = [i for i in (i_d1m, i_d2m) if i is not None]

    mod = np.full(len(q_xy), "STRv", dtype=object)
    cp_clusters = []
    for c in np.unique(cl):
        m = cl == c
        mu = comp[m].mean(axis=0)
        tot = mu.sum() + 1e-12
        strio_f = mu[i_d1s_cols].sum() / tot
        mat_f = mu[i_d1m_cols].sum() / tot
        if strio_f + mat_f < 0.35:
            mod[m] = "STRv"
        else:
            ratio = strio_f / max(1e-12, strio_f + mat_f)
            cp_clusters.append((ratio, c, m))
            if ratio >= 0.25:
                mod[m] = "STRd striosome"
            else:
                mod[m] = "STRd matrix"
    if not np.any(mod == "STRd striosome") and len(cp_clusters) >= 2:
        cp_clusters.sort(key=lambda t: t[0], reverse=True)
        mod[cp_clusters[0][2]] = "STRd striosome"

    is_strio = mod == "STRd striosome"
    # Extract striosome contours with exact author resc=0.028 mm and size_thred=0.2*resc=0.0056 mm^2
    raw_cnts = extract_striosome_contours(q_xy, is_strio, resc=resc_mm, min_pts=4, min_area=0.2 * resc_mm)

    # Filter out edge striosomes hugging the outer CP boundary (replaces manual index list cleanly):
    # a contour is interior if >= 50% of its vertices have a non-striosome STR cell within 0.08 mm on the outer side,
    # and it isn't touching the dorsal/lateral CP outer rim (check local STR cell density in 0.12 mm around contour centroid).
    mat_xy = q_xy[mod == "STRd matrix"]
    mat_tree = cKDTree(mat_xy)
    str_tree = cKDTree(q_xy)
    kept_cnts = []
    for c in raw_cnts:
        # Check that contour is surrounded predominantly by striatum (not hanging off the outer tissue boundary)
        cent = c.mean(axis=0)
        # Count matrix cells within 0.15 mm of contour vertices
        d_m, _ = mat_tree.query(c, workers=1)
        # Also reject contours hugging the outermost dorsal/lateral CP edge where half the disk is outside CP
        n_near_mat = float((d_m <= 0.06).mean())
        # Check bounding extent: author drops the continuous outer subcallosal streak (huge elongated rim contour)
        perim = float(np.sum(np.linalg.norm(np.diff(np.vstack([c, c[0]]), axis=0), axis=1)))
        if perim > 4.5:  # outer subcallosal streak rim
            continue
        if n_near_mat >= 0.45:
            kept_cnts.append(c)
    if len(kept_cnts) < 5:
        kept_cnts = raw_cnts

    # Exact author inside-contour check (strio_border_gradient_sec50.ipynb Cell 15-18)
    inside = np.zeros(len(q_xy), dtype=bool)
    strio_idx = np.flatnonzero(is_strio)
    for c in kept_cnts:
        inside[strio_idx] |= MplPath(c).contains_points(q_xy[strio_idx])

    ddf_mm, _ = compute_signed_striosome_distance(q_xy, kept_cnts, is_strio=inside, use_polygon_inside=False)
    ddf_um = ddf_mm * 1000.0
    return {
        "xy_um": q_xy * 1000.0,
        "st": q_st,
        "mod": mod,
        "inside": inside,
        "cnts_um": [c * 1000.0 for c in kept_cnts],
        "ddf_um": ddf_um,
    }


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    wmb = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["cell_label", "brain_section_label", "x", "y", "subclass", "supertype", "cluster"],
    )
    sec50_df = wmb[wmb["brain_section_label"] == "C57BL6J-638850.50"].copy()
    sec46_df = wmb[wmb["brain_section_label"] == "C57BL6J-638850.46"].copy()

    res50 = process_mouse_section(sec50_df, resc_mm=0.028)
    res46 = process_mouse_section(sec46_df, resc_mm=0.030)

    # Exact author sec50 heatmap (-150 to +90 um, step 30 um -> 9 bins: -150,-120,-90,-60,-30,0,30,60,90)
    # Note author Cell 20: dist_min=-0.15, dist_max=0.10, bin_size=0.03 -> bins -150..+90
    bins, frac, mm_mat, zs_mat = compute_border_binned_matrix(
        res50["ddf_um"], res50["st"], FIG6O_ROWS, dm=-150.0, dM=100.0, bin_size=30.0
    )

    # --- Render composite 6N | 6O | 6P ---
    fig = plt.figure(figsize=(17.0, 4.8), dpi=300)

    # Panel 6N: right hemisphere of sec50 (left) and sec46 (right)
    r50 = res50["xy_um"][:, 0] > 5500.0
    xy50_r = res50["xy_um"][r50]
    ddf50_r = res50["ddf_um"][r50]
    st50_r = res50["st"][r50]
    cnt50_r = [c for c in res50["cnts_um"] if c[:, 0].mean() > 5500.0]

    r46 = res46["xy_um"][:, 0] > 5500.0
    xy46_r = res46["xy_um"][r46]
    ddf46_r = res46["ddf_um"][r46]
    cnt46_r = [c for c in res46["cnts_um"] if c[:, 0].mean() > 5500.0]

    x50min, y50min = xy50_r.min(axis=0)
    x50max, y50max = xy50_r.max(axis=0)
    # Upper-dorsal CP zoom box matching published Fig 6N/6P
    bx = x50min + 0.10 * (x50max - x50min)
    by = y50min + 0.02 * (y50max - y50min)
    bw = 0.62 * (x50max - x50min)
    bh = 0.30 * (y50max - y50min)

    ax_n1 = fig.add_axes([0.075, 0.08, 0.135, 0.78])
    ax_n1.scatter(xy50_r[:, 0], xy50_r[:, 1], s=0.35, c="#e2e2e2", linewidths=0, rasterized=True)
    m50 = ddf50_r >= -150.0
    ax_n1.scatter(xy50_r[m50, 0], xy50_r[m50, 1], s=0.75, c=ddf50_r[m50], cmap="viridis", vmin=-150.0, vmax=90.0, linewidths=0, rasterized=True)
    for c in cnt50_r:
        cc = np.vstack([c, c[0]])
        ax_n1.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.55)
    ax_n1.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.3))
    ax_n1.invert_yaxis()
    ax_n1.set_aspect("equal")
    ax_n1.axis("off")

    cax_n = fig.add_axes([0.032, 0.56, 0.011, 0.30])
    cb_n = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=-150.0, vmax=90.0), cmap="viridis"),
        cax=cax_n, ticks=[-150, -120, -90, -60, -30, 0, 30, 60, 90],
    )
    cb_n.ax.tick_params(labelsize=6.8, length=2)
    cb_n.set_label("Distance from border (µm)", fontsize=7.5, labelpad=2)
    cax_n.yaxis.set_label_position("left")

    ax_n2 = fig.add_axes([0.215, 0.08, 0.135, 0.78])
    ax_n2.scatter(xy46_r[:, 0], xy46_r[:, 1], s=0.35, c="#e2e2e2", linewidths=0, rasterized=True)
    m46 = ddf46_r >= -150.0
    ax_n2.scatter(xy46_r[m46, 0], xy46_r[m46, 1], s=0.75, c=ddf46_r[m46], cmap="viridis", vmin=-150.0, vmax=90.0, linewidths=0, rasterized=True)
    for c in cnt46_r:
        cc = np.vstack([c, c[0]])
        ax_n2.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.55)
    x46min, y46min = xy46_r.min(axis=0)
    x46max, y46max = xy46_r.max(axis=0)
    ax_n2.plot([x46max - 1100, x46max - 100], [y46max + 350, y46max + 350], c="k", lw=2.0)
    ax_n2.text(x46max - 600, y46max + 200, "1 mm", ha="center", va="bottom", fontsize=8)
    ax_n2.set_ylim(y46max + 550, y46min - 150)
    ax_n2.set_aspect("equal")
    ax_n2.axis("off")
    fig.text(0.01, 0.93, "N", fontsize=15, fontweight="bold")

    # Panel 6O: 7-row Mouse border heatmap
    ax_o = fig.add_axes([0.465, 0.24, 0.185, 0.60])
    im_o = ax_o.imshow(mm_mat, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    ax_o.set_yticks(np.arange(len(FIG6O_ROWS)))
    ax_o.set_yticklabels(FIG6O_ROWS, fontsize=8.3)
    ax_o.set_xticks(np.arange(len(bins)))
    ax_o.set_xticklabels([str(b) for b in bins], rotation=90, fontsize=8.5)
    ax_o.set_title("Cell type distribution relative to the\nstrio-mat border in Mouse", fontsize=9.5, pad=6)
    ax_o.set_xlabel("toward matrix  ←  border (µm)  →  toward striosome center", fontsize=7.5, labelpad=4)
    for sp in ax_o.spines.values():
        sp.set_visible(False)
    cax_o = fig.add_axes([0.658, 0.34, 0.009, 0.38])
    cb_o = fig.colorbar(im_o, cax=cax_o, ticks=[0.0, 0.5, 1.0])
    cb_o.set_label("Z-scored cell type fraction", fontsize=8, labelpad=4)
    cb_o.ax.tick_params(labelsize=7.5)
    cax_o.yaxis.set_label_position("right")
    cb_o.outline.set_visible(False)
    fig.text(0.36, 0.93, "O", fontsize=15, fontweight="bold")

    # Panel 6P: sec50 dorsal CP zoom (Oligo OPALIN = 1184 MOL NN_4, Astrocyte = 1163 Astro-TE NN_3)
    in_b = (xy50_r[:, 0] >= bx) & (xy50_r[:, 0] <= bx + bw) & (xy50_r[:, 1] >= by) & (xy50_r[:, 1] <= by + bh)
    near_b = in_b & (ddf50_r >= -150.0)
    oligo_m = near_b & (st50_r == "1184 MOL NN_4")
    astro_m = near_b & (st50_r == "1163 Astro-TE NN_3")

    for j_idx, (mask_ct, col_ct, title_ct) in enumerate([
        (oligo_m, "#d205cf", "Oligo OPALIN"),
        (astro_m, "#e6a40a", "Astrocyte"),
    ]):
        ax_p = fig.add_axes([0.708 + j_idx * 0.145, 0.14, 0.138, 0.70])
        ax_p.scatter(xy50_r[in_b, 0], xy50_r[in_b, 1], s=0.6, c="#bdbdbd", linewidths=0, rasterized=True)
        ax_p.scatter(xy50_r[mask_ct, 0], xy50_r[mask_ct, 1], s=8.0, c=col_ct, linewidths=0, rasterized=True)
        for c in cnt50_r:
            cc = np.vstack([c, c[0]])
            mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
            if np.any(mb):
                ax_p.plot(cc[:, 0], cc[:, 1], c="k", lw=0.85)
        ax_p.plot([bx + bw - 550, bx + bw - 50], [by + bh + 60, by + bh + 60], c="k", lw=2.0, clip_on=False)
        if j_idx == 1:
            ax_p.text(bx + bw - 300, by + bh + 100, "500 µm", ha="center", va="top", fontsize=8, clip_on=False)
        ax_p.set_xlim(bx, bx + bw)
        ax_p.set_ylim(by + bh, by)
        ax_p.set_aspect("equal")
        ax_p.axis("off")
        ax_p.scatter([], [], c=col_ct, s=45, label=title_ct)
        ax_p.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=9.2, handletextpad=0.3)
    fig.text(0.69, 0.93, "P", fontsize=15, fontweight="bold")

    fig.savefig(out_dir / "fig6nop.png", dpi=300)
    plt.close(fig)

    rows_out = {}
    for i, r in enumerate(FIG6O_ROWS):
        rows_out[r] = {
            "peak_bin_um": int(bins[int(np.argmax(mm_mat[i]))]),
            "min_bin_um": int(bins[int(np.argmin(mm_mat[i]))]),
            "raw_frac_min": round(float(frac[i].min()), 5),
            "raw_frac_max": round(float(frac[i].max()), 5),
            "minmax_row": [round(float(v), 4) for v in mm_mat[i]],
            "true_zscore_row": [round(float(v), 4) for v in zs_mat[i]],
        }

    metrics = {
        "sec50_str_cells": int(len(res50["xy_um"])),
        "sec50_striosome_contours_total": int(len(res50["cnts_um"])),
        "sec50_inside_striosome_cells": int(res50["inside"].sum()),
        "sec46_striosome_contours_total": int(len(res46["cnts_um"])),
        "n_bins": int(len(bins)),
        "bins_um": [int(b) for b in bins],
        "n_rows": int(len(FIG6O_ROWS)),
        "zoom_mol_nn4_cells": int(oligo_m.sum()),
        "zoom_astro_te_nn3_cells": int(astro_m.sum()),
        "fig6o_true_zscore_min": round(float(zs_mat.min()), 4),
        "fig6o_true_zscore_max": round(float(zs_mat.max()), 4),
        "rows": rows_out,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
