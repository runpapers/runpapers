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
#   "umap-learn>=0.5",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures 6B-D (Berackey et al., Cell 2026):
Four-species spatial distributions of STR TAC3-PLPP4 GABA (orange) and VIP GABA (green)
interneurons over Striosome compartments across Human (#4 AP19), Macaque (CX.43.Plane.09),
Marmoset (CX.42.20.07), and Mouse (C57BL6J-638850.50 right hemisphere):
  - 6B: Whole-section maps (2 mm scale bars) with zoom boxes.
  - 6C: Enlarged STR TAC3-PLPP4 zooms (1 mm Human/Macaque, 0.5 mm Marmoset/Mouse).
  - 6D: Enlarged VIP zooms (1 mm Human/Macaque, 0.5 mm Marmoset/Mouse).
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
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    extract_striosome_contours,
    get_data_and_out_dirs,
    knn_leiden_umap,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

TAC3_COL = "#f58231"
VIP_COL = "#5CB338"
STRIO_SHADE = "#7b8df5"

SPN_NHP = [
    "STRd D1 Matrix SPN", "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN", "STRd D2 Striosome SPN",
    "STRv D1 SPN", "STRv D2 SPN",
    "STR D1D2 eSPN", "STRv D1 NUDAP eSPN", "STR D2 SMYD2-HTR7 SPN",
]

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


def segment_nhp(xy_um: np.ndarray, grps: np.ndarray, is_str: np.ndarray, res: float = 0.22) -> np.ndarray:
    ref_m = is_str & np.isin(grps, SPN_NHP)
    q_xy = xy_um[is_str]
    uniq = sorted(SPN_NHP)
    g2i = {g: i for i, g in enumerate(uniq)}
    ref_gid = np.array([g2i[g] for g in grps[ref_m]], dtype=np.int32)
    dists, idx = cKDTree(xy_um[ref_m]).query(q_xy, k=50, workers=1)
    r0 = 2.0 * np.quantile(dists, 0.10, axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))
    comp = np.zeros((len(q_xy), len(uniq)), dtype=np.float64)
    nbr = ref_gid[idx]
    for gi in range(len(uniq)):
        comp[:, gi] = np.where(nbr == gi, w, 0.0).sum(axis=1)
    norms = np.linalg.norm(comp, axis=1, keepdims=True)
    comp = comp / np.where(norms > 1e-12, norms, 1.0)
    cl_int, _ = knn_leiden_umap(comp, n_neighbors=20, resolution=res, compute_umap=False, random_state=0)
    cl = cl_int.astype(str)
    i_d1s, i_d2s = g2i["STRd D1 Striosome SPN"], g2i["STRd D2 Striosome SPN"]
    i_d1m, i_d2m = g2i["STRd D1 Matrix SPN"], g2i["STRd D2 Matrix SPN"]
    i_v1, i_v2 = g2i["STRv D1 SPN"], g2i["STRv D2 SPN"]
    out_q = np.full(len(q_xy), "Matrix", dtype=object)
    for c in np.unique(cl):
        m = cl == c
        mu = comp[m].mean(axis=0)
        sw = mu[i_d1s] + mu[i_d2s]
        mw = mu[i_d1m] + mu[i_d2m]
        vw = mu[i_v1] + mu[i_v2]
        if vw > max(sw, mw) * 1.05:
            out_q[m] = "STRv"
        elif sw >= mw * 0.70:
            out_q[m] = "Striosome"
        else:
            out_q[m] = "Matrix"
    full = np.full(len(xy_um), "Other", dtype=object)
    full[is_str] = out_q
    return full


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    species_panels = []

    # 1. Human (#4 AP19)
    s19 = HUMAN_MERFISH_SECTIONS["D4_AP19"]
    obs19, _ = read_h5_obs_and_spatial(data_dir / str(s19["filename"]))
    xy19_raw = load_zenodo_csv_xy(data_dir, "D4_AP19")
    cnt19_raw = load_zenodo_contours(data_dir, "D4_AP19")
    xy19, cnt19 = transform_xy_and_contours(xy19_raw, cnt19_raw, float(s19["rot_deg"]), bool(s19["reverse_coord"]))
    is_str19 = (obs19["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnt19 = extract_striosome_contours(xy19, is_str19, resc=100.0, min_pts=4)
    g19 = obs19["Group"].astype(str).to_numpy()
    xmin, ymin = xy19.min(axis=0); xmax, ymax = xy19.max(axis=0)
    # Putamen zoom box matching Fig 6B-D (Human)
    bx19 = xmax - 0.86 * (xmax - xmin)
    by19 = ymin + 0.44 * (ymax - ymin)
    bw19, bh19 = 0.34 * (xmax - xmin), 0.31 * (ymax - ymin)
    species_panels.append({
        "name": "Human",
        "xy": xy19,
        "is_strio": is_str19,
        "is_tac3": g19 == "STR TAC3-PLPP4 GABA",
        "is_vip": g19 == "VIP GABA",
        "scnts": scnt19,
        "reg_cnts": cnt19,
        "bbox": (bx19, by19, bw19, bh19),
        "inv_x": True,
        "inv_y": True,
        "zoom_bar_um": 1000.0,
        "zoom_bar_lbl": "1 mm",
    })

    # 2. Macaque (CX.43.Plane.09)
    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
    ms = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label", "x_slab_mm", "y_slab_mm"])
    ms = ms[ms["slab_plane_label"] == "QM23.50.001.CX.43.Plane.09"].copy()
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = ms.merge(mm, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"]].copy()
    xy_m = mdf[["x_slab_mm", "y_slab_mm"]].to_numpy(dtype=np.float64) * 1000.0
    g_m = mdf["Group"].astype(str).to_numpy()
    comp_m = segment_nhp(xy_m, g_m, mdf["STR"].to_numpy(dtype=bool), res=0.22)
    is_str_m = comp_m == "Striosome"
    scnt_m = extract_striosome_contours(xy_m, is_str_m, resc=55.0, min_pts=4, min_area=55000.0)
    xmin, ymin = xy_m.min(axis=0); xmax, ymax = xy_m.max(axis=0)
    species_panels.append({
        "name": "Macaque",
        "xy": xy_m,
        "is_strio": is_str_m,
        "is_tac3": g_m == "STR TAC3-PLPP4 GABA",
        "is_vip": g_m == "VIP GABA",
        "scnts": scnt_m,
        "reg_cnts": None,
        "bbox": (xmin + 0.14 * (xmax - xmin), ymin + 0.18 * (ymax - ymin), 0.42 * (xmax - xmin), 0.36 * (ymax - ymin)),
        "inv_x": False,
        "inv_y": True,
        "zoom_bar_um": 1000.0,
        "zoom_bar_lbl": "1 mm",
    })

    # 3. Marmoset (CX.42.20.07)
    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xm = xm[(xm["brain_section_label"] == "CJ23.56.004.CX.42.20.07") & xm["qc_pass"]].copy()
    xr = pd.read_csv(data_dir / "marmoset_xenium_rotated_coordinates.csv", usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xr, on="cell_label").merge(xa, on="cell_label").merge(xc, on="cell_label")
    xy_x = xdf[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64) * 1000.0
    g_x = xdf["Group"].astype(str).to_numpy()
    comp_x = segment_nhp(xy_x, g_x, xdf["STR"].to_numpy(dtype=bool), res=0.22)
    is_str_x = comp_x == "Striosome"
    scnt_x = extract_striosome_contours(xy_x, is_str_x, resc=35.0, min_pts=4, min_area=18000.0)
    xmin, ymin = xy_x.min(axis=0); xmax, ymax = xy_x.max(axis=0)
    species_panels.append({
        "name": "Marmoset",
        "xy": xy_x,
        "is_strio": is_str_x,
        "is_tac3": g_x == "STR TAC3-PLPP4 GABA",
        "is_vip": g_x == "VIP GABA",
        "scnts": scnt_x,
        "reg_cnts": None,
        "bbox": (xmin + 0.44 * (xmax - xmin), ymin + 0.35 * (ymax - ymin), 0.36 * (xmax - xmin), 0.25 * (ymax - ymin)),
        "inv_x": False,
        "inv_y": False,
        "zoom_bar_um": 500.0,
        "zoom_bar_lbl": "0.5 mm",
    })

    # 4. Mouse (C57BL6J-638850.50 right hemisphere)
    wmb = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["brain_section_label", "x", "y", "subclass", "supertype", "cluster"],
    )
    s50 = wmb[wmb["brain_section_label"] == "C57BL6J-638850.50"].copy()
    st = s50["supertype"].astype(str).to_numpy().copy()
    cl = s50["cluster"].astype(str).to_numpy()
    st[np.isin(cl, ["0979 STR D2 Gaba_4", "0980 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_A*"
    st[np.isin(cl, ["0981 STR D2 Gaba_4", "0982 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_B*"
    xy_mu = s50[["x", "y"]].to_numpy(dtype=np.float64)
    is_drd = np.isin(st, MOUSE_DRD_SUPERTYPES)
    d3, _ = cKDTree(xy_mu[is_drd]).query(xy_mu, k=4, workers=1)
    in_str = d3[:, 3] <= 0.085
    q_xy_all = xy_mu[in_str]
    q_st_all = st[in_str]
    q_sc_all = s50["subclass"].astype(str).to_numpy()[in_str]
    ref_m = np.isin(q_st_all, MOUSE_DRD_SUPERTYPES)
    uniq = sorted(np.unique(q_st_all[ref_m]).tolist())
    s2i = {s: i for i, s in enumerate(uniq)}
    ref_gid = np.array([s2i[s] for s in q_st_all[ref_m]], dtype=np.int32)
    dists, idx = cKDTree(q_xy_all[ref_m]).query(q_xy_all, k=50, workers=1)
    r0 = 2.0 * np.quantile(dists, 0.10, axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))
    comp = np.zeros((len(q_xy_all), len(uniq)), dtype=np.float64)
    nbr = ref_gid[idx]
    for gi in range(len(uniq)):
        comp[:, gi] = np.where(nbr == gi, w, 0.0).sum(axis=1)
    cl_int, _ = knn_leiden_umap(comp, n_neighbors=20, resolution=0.14, compute_umap=False, random_state=0)
    cl_l = cl_int.astype(str)
    s_cols = [s2i[s] for s in ("0268 STR D1 Gaba_4", "0277 STR D2 Gaba_4_A*") if s in s2i]
    m_cols = [s2i[s] for s in ("0267 STR D1 Gaba_3", "0277 STR D2 Gaba_4_B*") if s in s2i]
    is_str_all = np.zeros(len(q_xy_all), dtype=bool)
    cp_clusters = []
    for c in np.unique(cl_l):
        m = cl_l == c
        mu = comp[m].mean(axis=0)
        tot = mu.sum() + 1e-12
        sf, mf = mu[s_cols].sum() / tot, mu[m_cols].sum() / tot
        if sf + mf >= 0.35:
            ratio = sf / max(1e-12, sf + mf)
            cp_clusters.append((ratio, c, m))
            if ratio >= 0.25:
                is_str_all[m] = True
    if not np.any(is_str_all) and len(cp_clusters) >= 2:
        cp_clusters.sort(key=lambda t: t[0], reverse=True)
        is_str_all[cp_clusters[0][2]] = True
    # Subset to right hemisphere for display matching Fig 6B-D
    rh = q_xy_all[:, 0] > 5.5
    q_xy = q_xy_all[rh]
    q_sc = q_sc_all[rh]
    is_str_mu = is_str_all[rh]
    q_xy_um = q_xy * 1000.0
    scnt_mu = extract_striosome_contours(q_xy_um, is_str_mu, resc=28.0, min_pts=4, min_area=5600.0)
    xmin, ymin = q_xy_um.min(axis=0); xmax, ymax = q_xy_um.max(axis=0)
    species_panels.append({
        "name": "Mouse",
        "xy": q_xy_um,
        "is_strio": is_str_mu,
        "is_tac3": q_sc == "055 STR Lhx8 Gaba",
        "is_vip": q_sc == "046 Vip Gaba",
        "scnts": scnt_mu,
        "reg_cnts": None,
        "bbox": (xmin + 0.14 * (xmax - xmin), ymin + 0.06 * (ymax - ymin), 0.65 * (xmax - xmin), 0.36 * (ymax - ymin)),
        "inv_x": False,
        "inv_y": True,
        "zoom_bar_um": 500.0,
        "zoom_bar_lbl": "0.5 mm",
    })

    # --- Render composite 6B (top) + 6C (middle) + 6D (bottom) ---
    fig = plt.figure(figsize=(13.5, 10.2), dpi=300)
    # Row B: whole sections (4 cols)
    fig.text(0.01, 0.955, "B", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.52, "C", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.25, "D", fontsize=16, fontweight="bold")

    # Legend top-left (positioned cleanly clear of Human title)
    ax_leg = fig.add_axes([0.025, 0.82, 0.17, 0.10])
    ax_leg.scatter([0], [2], c=TAC3_COL, s=60)
    ax_leg.text(0.14, 2, "STR TAC3-PLPP4 GABA", va="center", fontsize=8.5)
    ax_leg.scatter([0], [1], c=VIP_COL, s=60)
    ax_leg.text(0.14, 1, "VIP GABA", va="center", fontsize=8.5)
    ax_leg.add_patch(patches.Rectangle((-0.05, -0.25), 0.11, 0.5, facecolor=STRIO_SHADE, alpha=0.65))
    ax_leg.text(0.14, 0, "Striosome", va="center", fontsize=8.5)
    ax_leg.set_xlim(-0.15, 2.2); ax_leg.set_ylim(-0.6, 2.6); ax_leg.axis("off")

    sp_metrics = {}
    b_widths = [0.28, 0.23, 0.17, 0.14]
    b_lefts = [0.11, 0.41, 0.65, 0.84]
    for si, p in enumerate(species_panels):
        xy = p["xy"]
        bx, by, bw, bh = p["bbox"]
        ax_b = fig.add_axes([b_lefts[si], 0.58, b_widths[si], 0.35])
        step = 4 if len(xy) > 200000 else 1
        ax_b.scatter(xy[::step, 0], xy[::step, 1], s=0.05, c="#e2e2e2", linewidths=0, rasterized=True)
        ax_b.scatter(xy[p["is_strio"]][::max(1, step // 2), 0], xy[p["is_strio"]][::max(1, step // 2), 1],
                     s=0.10, c=STRIO_SHADE, alpha=0.35, linewidths=0, rasterized=True)
        ax_b.scatter(xy[p["is_tac3"], 0], xy[p["is_tac3"], 1], s=2.2 if si < 2 else 3.5, c=TAC3_COL, linewidths=0, rasterized=True)
        ax_b.scatter(xy[p["is_vip"], 0], xy[p["is_vip"], 1], s=3.0 if si < 2 else 4.5, c=VIP_COL, linewidths=0, rasterized=True)
        if p["reg_cnts"]:
            for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core"):
                if lbl in p["reg_cnts"]:
                    arrs = p["reg_cnts"][lbl] if isinstance(p["reg_cnts"][lbl], list) else [p["reg_cnts"][lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        ax_b.plot(a[:, 0], a[:, 1], c="#444444", lw=0.35)
        for c in p["scnts"]:
            cc = np.vstack([c, c[0]])
            ax_b.plot(cc[:, 0], cc[:, 1], c="#444444", lw=0.35)
        ax_b.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="k", lw=1.4))
        xmin, ymin = xy.min(axis=0); xmax, ymax = xy.max(axis=0)
        # 2 mm scale bar
        sb_y = (ymax + 0.06 * (ymax - ymin)) if p["inv_y"] else (ymin - 0.06 * (ymax - ymin))
        sb_x = (xmin + 0.05 * (xmax - xmin)) if not p["inv_x"] else (xmax - 0.05 * (xmax - xmin) - 2000.0)
        ax_b.plot([sb_x, sb_x + 2000.0], [sb_y, sb_y], c="k", lw=2.2)
        ax_b.text(sb_x + 1000.0, sb_y, "2 mm", ha="center", va="bottom", fontsize=8.5)
        if p["inv_x"]:
            ax_b.invert_xaxis()
        if p["inv_y"]:
            ax_b.invert_yaxis()
        ax_b.set_aspect("equal")
        ax_b.set_title(p["name"], fontsize=11, fontweight="bold", pad=4)
        ax_b.axis("off")

        # Zooms C (TAC3) and D (VIP)
        in_b = (xy[:, 0] >= bx) & (xy[:, 0] <= bx + bw) & (xy[:, 1] >= by) & (xy[:, 1] <= by + bh)
        for row_k, (y_bot, mask_fg, col_fg, sz_fg) in enumerate([
            (0.30, p["is_tac3"], TAC3_COL, 6.5 if si < 2 else 8.0),
            (0.04, p["is_vip"], VIP_COL, 10.0 if si < 2 else 14.0),
        ]):
            ax_z = fig.add_axes([0.05 + si * 0.235, y_bot, 0.215, 0.23])
            bg_sz = 0.14 if si < 2 else 1.8
            st_sz = 0.28 if si < 2 else 3.4
            bg_col = "#e5e5e5" if si < 2 else "#dcdcdc"
            ax_z.scatter(xy[in_b, 0], xy[in_b, 1], s=bg_sz, c=bg_col, linewidths=0, rasterized=True)
            m_st = in_b & p["is_strio"]
            ax_z.scatter(xy[m_st, 0], xy[m_st, 1], s=st_sz, c=STRIO_SHADE, alpha=0.40 if si < 2 else 0.45, linewidths=0, rasterized=True)
            m_fg = in_b & mask_fg
            ax_z.scatter(xy[m_fg, 0], xy[m_fg, 1], s=sz_fg, c=col_fg, linewidths=0, rasterized=True)
            for c in p["scnts"]:
                cc = np.vstack([c, c[0]])
                mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
                if np.any(mb):
                    ax_z.plot(cc[:, 0], cc[:, 1], c="#333333", lw=0.65)
            bar_w = p["zoom_bar_um"]
            sb_x0 = (bx + 0.06 * bw) if p["inv_x"] else (bx + bw - 0.06 * bw - bar_w)
            sb_y0 = (by + bh + 0.045 * bh) if p["inv_y"] else (by - 0.045 * bh)
            sb_ty = (by + bh + 0.075 * bh) if p["inv_y"] else (by - 0.075 * bh)
            ax_z.plot([sb_x0, sb_x0 + bar_w], [sb_y0, sb_y0], c="k", lw=2.2, clip_on=False)
            ax_z.text(sb_x0 + bar_w * 0.5, sb_ty, p["zoom_bar_lbl"], ha="center", va="top", fontsize=8, clip_on=False)
            ax_z.set_xlim(bx + bw, bx) if p["inv_x"] else ax_z.set_xlim(bx, bx + bw)
            ax_z.set_ylim(by + bh, by) if p["inv_y"] else ax_z.set_ylim(by, by + bh)
            ax_z.set_aspect("equal")
            ax_z.axis("off")

        n_t_mat = int((in_b & p["is_tac3"] & ~p["is_strio"]).sum())
        n_t_str = int((in_b & p["is_tac3"] & p["is_strio"]).sum())
        n_v_mat = int((in_b & p["is_vip"] & ~p["is_strio"]).sum())
        n_v_str = int((in_b & p["is_vip"] & p["is_strio"]).sum())
        sp_metrics[p["name"]] = {
            "n_tac3_total": int(p["is_tac3"].sum()),
            "n_tac3_in_zoom": int((in_b & p["is_tac3"]).sum()),
            "n_tac3_zoom_in_matrix": n_t_mat,
            "n_tac3_zoom_in_striosome": n_t_str,
            "tac3_zoom_majority_matrix": bool(n_t_mat > n_t_str),
            "n_vip_total": int(p["is_vip"].sum()),
            "n_vip_in_zoom": int((in_b & p["is_vip"]).sum()),
            "n_vip_zoom_in_striosome": n_v_str,
            "vip_zoom_majority_striosome": bool(n_v_str >= n_v_mat) if (n_v_str + n_v_mat) > 0 else False,
            "n_striosome_contours": int(len(p["scnts"])),
            "has_striosome_contours": bool(len(p["scnts"]) > 0),
        }

    fig.savefig(out_dir / "fig6bcd.png", dpi=300)
    plt.close(fig)
    save_metrics(out_dir, {"species": sp_metrics})


if __name__ == "__main__":
    main()
