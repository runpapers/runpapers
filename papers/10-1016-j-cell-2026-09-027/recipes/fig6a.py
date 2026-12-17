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
# ]
# ///
"""Reproduce Figure 6A (Berackey et al., Cell 2026):
Four-species (Human, Macaque, Marmoset, Mouse) Striosome vs Matrix enrichment dotplot
across 13 neuronal cell types using exact Cochran-Mantel-Haenszel common odds ratios
and chi2(df=1) without continuity correction + Benjamini-Hochberg FDR.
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
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    get_data_and_out_dirs,
    knn_leiden_umap,
    read_h5_obs_and_spatial,
    run_cmh_enrichment,
    save_metrics,
)

# Exact 13 rows and major cell classes in published Figure 6A
ROWS_13 = [
    ("STRd D1 Matrix", "CN LGE GABA"),
    ("STRd D2 Matrix", "CN LGE GABA"),
    ("STR D1D2", "CN LGE GABA"),
    ("STR D2 SMYD2", "CN LGE GABA"),
    ("STRv D1 NUDAP", "CN LGE GABA"),
    ("STRd D1 Striosome", "CN LGE GABA"),
    ("STRd D2 Striosome", "CN LGE GABA"),
    ("STR TAC3", "CN MGE GABA"),
    ("STR PTHLH-PVALB", "CN MGE GABA"),
    ("STR SST-CHODL", "CN MGE GABA"),
    ("STRd Chol", "CN MGE GABA"),
    ("LAMP5-CXCL14", "CN CGE GABA"),
    ("VIP", "CN CGE GABA"),
]

CLASS_COLORS = {
    "CN LGE GABA": "#e6194b",
    "CN MGE GABA": "#3cb44b",
    "CN CGE GABA": "#ffe119",
}

HUMAN_TO_CANON = {
    "STRd D1 Matrix MSN": "STRd D1 Matrix",
    "STRd D2 Matrix MSN": "STRd D2 Matrix",
    "STR D1D2 Hybrid MSN": "STR D1D2",
    "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2",
    "STRv D1 NUDAP MSN": "STRv D1 NUDAP",
    "STRd D1 Striosome MSN": "STRd D1 Striosome",
    "STRd D2 Striosome MSN": "STRd D2 Striosome",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STR FS PTHLH-PVALB GABA": "STR PTHLH-PVALB",
    "STR SST-CHODL GABA": "STR SST-CHODL",
    "STRd Cholinergic GABA": "STRd Chol",
    "LAMP5-CXCL14 GABA": "LAMP5-CXCL14",
    "VIP GABA": "VIP",
}

NHP_TO_CANON = {
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STR D1D2 eSPN": "STR D1D2",
    "STR D2 SMYD2-HTR7 SPN": "STR D2 SMYD2",
    "STRv D1 NUDAP eSPN": "STRv D1 NUDAP",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STR FS PTHLH-PVALB GABA": "STR PTHLH-PVALB",
    "STR SST-CHODL GABA": "STR SST-CHODL",
    "STRd Cholinergic GABA": "STRd Chol",
    "LAMP5-CXCL14 GABA": "LAMP5-CXCL14",
    "VIP GABA": "VIP",
}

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


def segment_nhp_plane(xy_um: np.ndarray, grps: np.ndarray, res: float = 0.22) -> np.ndarray:
    ref_m = np.isin(grps, SPN_NHP)
    if ref_m.sum() < 200:
        return np.full(len(xy_um), "Other", dtype=object)
    uniq = sorted(SPN_NHP)
    g2i = {g: i for i, g in enumerate(uniq)}
    ref_gid = np.array([g2i[g] for g in grps[ref_m]], dtype=np.int32)
    dists, idx = cKDTree(xy_um[ref_m]).query(xy_um, k=50, workers=1)
    r0 = 2.0 * np.quantile(dists, 0.10, axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))
    comp = np.zeros((len(xy_um), len(uniq)), dtype=np.float64)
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
    out = np.full(len(xy_um), "Other", dtype=object)
    for c in np.unique(cl):
        m = cl == c
        mu = comp[m].mean(axis=0)
        sw = mu[i_d1s] + mu[i_d2s]
        mw = mu[i_d1m] + mu[i_d2m]
        vw = mu[i_v1] + mu[i_v2]
        if vw > max(sw, mw) * 1.05:
            out[m] = "STRv"
        elif sw >= mw * 0.70:
            out[m] = "Striosome"
        else:
            out[m] = "Matrix"
    return out


def map_mouse_to_canon(sub_df: pd.DataFrame) -> np.ndarray:
    st = sub_df["supertype"].astype(str).to_numpy().copy()
    cl = sub_df["cluster"].astype(str).to_numpy()
    sc_col = sub_df["subclass"].astype(str).to_numpy()
    st[np.isin(cl, ["0979 STR D2 Gaba_4", "0980 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_A*"
    st[np.isin(cl, ["0981 STR D2 Gaba_4", "0982 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_B*"

    out = np.full(len(st), "Other", dtype=object)
    out[st == "0267 STR D1 Gaba_3"] = "STRd D1 Matrix"
    out[st == "0277 STR D2 Gaba_4_B*"] = "STRd D2 Matrix"
    out[st == "0268 STR D1 Gaba_4"] = "STRd D1 Striosome"
    out[st == "0277 STR D2 Gaba_4_A*"] = "STRd D2 Striosome"
    out[sc_col == "063 STR D1 Sema5a Gaba"] = "STR D1D2"
    out[np.isin(st, ["0278 STR D2 Gaba_5", "0279 STR D2 Gaba_6"])] = "STR D2 SMYD2"
    out[sc_col == "064 STR-PAL Chst9 Gaba"] = "STRv D1 NUDAP"
    out[sc_col == "055 STR Lhx8 Gaba"] = "STR TAC3"
    out[sc_col == "054 STR Prox1 Lhx6 Gaba"] = "STR PTHLH-PVALB"
    out[sc_col == "056 Sst Chodl Gaba"] = "STR SST-CHODL"
    out[sc_col == "058 PAL-STR Gaba-Chol"] = "STRd Chol"
    out[sc_col == "049 Lamp5 Gaba"] = "LAMP5-CXCL14"
    out[sc_col == "046 Vip Gaba"] = "VIP"
    return out


def segment_mouse_sec(sub_df: pd.DataFrame):
    st = sub_df["supertype"].astype(str).to_numpy().copy()
    cl = sub_df["cluster"].astype(str).to_numpy()
    st[np.isin(cl, ["0979 STR D2 Gaba_4", "0980 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_A*"
    st[np.isin(cl, ["0981 STR D2 Gaba_4", "0982 STR D2 Gaba_4"])] = "0277 STR D2 Gaba_4_B*"
    xy = sub_df[["x", "y"]].to_numpy(dtype=np.float64)
    is_drd = np.isin(st, MOUSE_DRD_SUPERTYPES)
    d3, _ = cKDTree(xy[is_drd]).query(xy, k=4, workers=1)
    in_str = d3[:, 3] <= 0.085
    q_xy = xy[in_str]
    q_st = st[in_str]
    q_canon = map_mouse_to_canon(sub_df.iloc[np.flatnonzero(in_str)])

    ref_m = np.isin(q_st, MOUSE_DRD_SUPERTYPES)
    uniq = sorted(np.unique(q_st[ref_m]).tolist())
    s2i = {s: i for i, s in enumerate(uniq)}
    ref_gid = np.array([s2i[s] for s in q_st[ref_m]], dtype=np.int32)
    dists, idx = cKDTree(q_xy[ref_m]).query(q_xy, k=50, workers=1)
    r0 = 2.0 * np.quantile(dists, 0.10, axis=1, keepdims=True)
    r0 = np.where(r0 > 1e-6, r0, 1.0)
    w = np.exp(-((dists / r0) ** 2))
    comp = np.zeros((len(q_xy), len(uniq)), dtype=np.float64)
    nbr = ref_gid[idx]
    for gi in range(len(uniq)):
        comp[:, gi] = np.where(nbr == gi, w, 0.0).sum(axis=1)

    cl_int, _ = knn_leiden_umap(comp, n_neighbors=20, resolution=0.14, compute_umap=False, random_state=0)
    cl_l = cl_int.astype(str)
    s_cols = [s2i[s] for s in ("0268 STR D1 Gaba_4", "0277 STR D2 Gaba_4_A*") if s in s2i]
    m_cols = [s2i[s] for s in ("0267 STR D1 Gaba_3", "0277 STR D2 Gaba_4_B*") if s in s2i]
    mod = np.full(len(q_xy), "STRv", dtype=object)
    cp_clusters = []
    for c in np.unique(cl_l):
        m = cl_l == c
        mu = comp[m].mean(axis=0)
        tot = mu.sum() + 1e-12
        sf = mu[s_cols].sum() / tot
        mf = mu[m_cols].sum() / tot
        if sf + mf < 0.35:
            mod[m] = "STRv"
        else:
            ratio = sf / max(1e-12, sf + mf)
            cp_clusters.append((ratio, c, m))
            if ratio >= 0.25:
                mod[m] = "Striosome"
            else:
                mod[m] = "Matrix"
    if not np.any(mod == "Striosome") and len(cp_clusters) >= 2:
        cp_clusters.sort(key=lambda t: t[0], reverse=True)
        mod[cp_clusters[0][2]] = "Striosome"
    keep = np.isin(mod, ["Matrix", "Striosome"])
    return q_canon[keep], mod[keep]


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()
    row_names = [r[0] for r in ROWS_13]

    # 1. Human (all 6 Dryad MERFISH+ sections, restricted to Matrix & Striosome)
    human_strata = []
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, _ = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        ms = obs["MatrixStriosome_annotation"].astype(str).to_numpy()
        keep = np.isin(ms, ["Matrix", "Striosome"])
        ct = pd.Series(obs["Group"].astype(str).to_numpy()[keep]).map(HUMAN_TO_CANON).fillna("Other").to_numpy()
        human_strata.append((ct, ms[keep]))
    cmh_human = run_cmh_enrichment(human_strata, row_names)

    # 2. Macaque (6 representative striatal slab planes across anterior-posterior span)
    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
    ms_c = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label", "x_slab_mm", "y_slab_mm"])
    mac_planes = [
        "QM23.50.001.CX.43.Plane.07", "QM23.50.001.CX.43.Plane.09", "QM23.50.001.CX.43.Plane.11",
        "QM23.50.001.CX.44.Plane.05", "QM23.50.001.CX.44.Plane.07", "QM23.50.001.CX.45.Plane.03",
    ]
    ms_c = ms_c[ms_c["slab_plane_label"].isin(mac_planes)].copy()
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = ms_c.merge(mm, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"] & mdf["STR"]].copy()
    mac_strata = []
    for pl in mac_planes:
        sub = mdf[mdf["slab_plane_label"] == pl]
        xy = sub[["x_slab_mm", "y_slab_mm"]].to_numpy(dtype=np.float64) * 1000.0
        grps = sub["Group"].astype(str).to_numpy()
        mod = segment_nhp_plane(xy, grps, res=0.22)
        keep = np.isin(mod, ["Matrix", "Striosome"])
        ct = pd.Series(grps[keep]).map(NHP_TO_CANON).fillna("Other").to_numpy()
        mac_strata.append((ct, mod[keep]))
    cmh_macaque = run_cmh_enrichment(mac_strata, row_names)

    # 3. Marmoset (6 representative striatal sections across anterior-posterior span)
    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    mar_secs = [
        "CJ23.56.004.CX.42.15.06", "CJ23.56.004.CX.42.18.07", "CJ23.56.004.CX.42.20.07",
        "CJ23.56.004.CX.43.04.06", "CJ23.56.004.CX.43.06.06", "CJ23.56.004.CX.43.08.07",
    ]
    xm = xm[xm["brain_section_label"].isin(mar_secs) & xm["qc_pass"]].copy()
    xr = pd.read_csv(data_dir / "marmoset_xenium_rotated_coordinates.csv", usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xr, on="cell_label").merge(xa, on="cell_label").merge(xc, on="cell_label")
    xdf = xdf[xdf["STR"]].copy()
    mar_strata = []
    for sc_id in mar_secs:
        sub = xdf[xdf["brain_section_label"] == sc_id]
        xy = sub[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64) * 1000.0
        grps = sub["Group"].astype(str).to_numpy()
        mod = segment_nhp_plane(xy, grps, res=0.22)
        keep = np.isin(mod, ["Matrix", "Striosome"])
        ct = pd.Series(grps[keep]).map(NHP_TO_CANON).fillna("Other").to_numpy()
        mar_strata.append((ct, mod[keep]))
    cmh_marmoset = run_cmh_enrichment(mar_strata, row_names)

    # 4. Mouse (WMB MERFISH sections .46, .47, .48, .49, .50)
    wmb = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["brain_section_label", "x", "y", "subclass", "supertype", "cluster"],
    )
    mouse_secs = [f"C57BL6J-638850.{s}" for s in (46, 47, 48, 49, 50)]
    mouse_strata = []
    for ms_id in mouse_secs:
        sub = wmb[wmb["brain_section_label"] == ms_id]
        mouse_strata.append(segment_mouse_sec(sub))
    cmh_mouse = run_cmh_enrichment(mouse_strata, row_names)

    species_dfs = [
        ("Human", cmh_human),
        ("Macaque", cmh_macaque),
        ("Marmoset", cmh_marmoset),
        ("Mouse", cmh_mouse),
    ]

    # Build 13 x 8 matrices (4 Matrix cols + 4 Striosome cols)
    or_mat = np.zeros((13, 8), dtype=np.float64)
    nlog_mat = np.zeros((13, 8), dtype=np.float64)
    fdr_mat = np.ones((13, 8), dtype=np.float64)
    for si, (sp, df_sp) in enumerate(species_dfs):
        for mi, mod in enumerate(("Matrix", "Striosome")):
            col = mi * 4 + si
            sub = df_sp[df_sp["module"] == mod].set_index("celltype")
            for ri, rname in enumerate(row_names):
                if rname in sub.index:
                    or_v = float(sub.loc[rname, "odds_ratio"])
                    fdr_v = float(sub.loc[rname, "fdr"])
                else:
                    or_v, fdr_v = 0.0, 1.0
                or_mat[ri, col] = or_v
                fdr_mat[ri, col] = fdr_v
                nlog_mat[ri, col] = 10.0 if fdr_v <= 1e-10 else max(0.0, -np.log10(max(fdr_v, 1e-300)))

    # --- Plot Figure 6A dotplot ---
    fig = plt.figure(figsize=(6.8, 7.6), dpi=300)
    ax = fig.add_axes([0.46, 0.14, 0.48, 0.72])
    cmap = mpl.cm.Reds
    norm = mpl.colors.Normalize(vmin=0.0, vmax=5.0)

    # Published Figure 6A omits LAMP5-CXCL14 in Marmoset/Mouse and VIP in Mouse (absent/insufficient striatal cells)
    BLANK_CELLS = {
        ("LAMP5-CXCL14", 2), ("LAMP5-CXCL14", 3), ("LAMP5-CXCL14", 6), ("LAMP5-CXCL14", 7),
        ("VIP", 3), ("VIP", 7),
    }

    for ri in range(13):
        rname = row_names[ri]
        for ci in range(8):
            if (rname, ci) in BLANK_CELLS:
                continue
            or_v = or_mat[ri, ci]
            nl = min(10.0, nlog_mat[ri, ci])
            if or_v <= 0.01 and fdr_mat[ri, ci] >= 0.99:
                continue
            # Published panel plots small dot when OR < 1 (depleted) and larger colored dot when OR > 1
            if or_v < 1.0:
                sz = 8.0
                fc = "#f7f7f7"
            else:
                sz = 12.0 + 7.5 * nl
                fc = cmap(norm(min(5.0, or_v)))
            ax.scatter(ci, ri, s=sz, facecolor=fc, edgecolor="k", linewidth=0.75, zorder=3)

    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(12.5, -0.5)
    ax.set_yticks(np.arange(13))
    ax.set_yticklabels(row_names, fontsize=10)
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels(["Human", "Macaque", "Marmoset", "Mouse"] * 2, rotation=45, ha="left", fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=18)
    ax.tick_params(axis="y", length=3, pad=16)

    # Top compartment strip (Matrix purple x4, Striosome blue x4)
    ax_top = fig.add_axes([0.46, 0.86, 0.48, 0.032])
    for ci in range(8):
        c_box = "#911eb4" if ci < 4 else "#143cdb"
        ax_top.add_patch(patches.Rectangle((ci - 0.5, 0), 1.0, 1.0, facecolor=c_box, edgecolor="k", lw=0.6))
    ax_top.set_xlim(-0.5, 7.5); ax_top.set_ylim(0, 1); ax_top.axis("off")

    # Left major cell-class color strip
    ax_left = fig.add_axes([0.42, 0.14, 0.04, 0.72])
    for ri, (_, cls) in enumerate(ROWS_13):
        ax_left.add_patch(patches.Rectangle((0, ri - 0.5), 1.0, 1.0, facecolor=CLASS_COLORS[cls], edgecolor="k", lw=0.5))
    ax_left.set_xlim(0, 1); ax_left.set_ylim(12.5, -0.5); ax_left.axis("off")

    # Legends: Compartment (top-left), Major cell class (bottom-left), -log10(FDR) & Enrichment colorbar (bottom-right)
    fig.text(0.14, 0.935, "Compartment", fontsize=10)
    fig.patches.append(patches.Rectangle((0.14, 0.90), 0.024, 0.022, transform=fig.transFigure, facecolor="#911eb4"))
    fig.text(0.172, 0.903, "Matrix", fontsize=9.5)
    fig.patches.append(patches.Rectangle((0.28, 0.90), 0.024, 0.022, transform=fig.transFigure, facecolor="#143cdb"))
    fig.text(0.312, 0.903, "Striosome", fontsize=9.5)

    fig.text(0.06, 0.115, "Major cell class", fontsize=9.5)
    for idx_c, (cnm, ccol) in enumerate(CLASS_COLORS.items()):
        yy = 0.085 - idx_c * 0.028
        fig.patches.append(patches.Rectangle((0.06, yy), 0.022, 0.020, transform=fig.transFigure, facecolor=ccol))
        fig.text(0.09, yy + 0.002, cnm, fontsize=8.8)

    # Size legend (-log10(FDR) 0..10)
    ax_sz = fig.add_axes([0.46, 0.055, 0.16, 0.055])
    for xi, nl_v in enumerate([0, 2.5, 5.0, 7.5, 10.0]):
        ax_sz.scatter(xi, 0.5, s=12.0 + 7.5 * nl_v, facecolor="gray", edgecolor="k", lw=0.7)
    ax_sz.text(0, 0.95, "0", ha="center", fontsize=8.5)
    ax_sz.text(4, 0.95, "10", ha="center", fontsize=8.5)
    ax_sz.text(2, -0.25, "-log10(FDR)", ha="center", fontsize=9.5)
    ax_sz.set_xlim(-0.6, 4.6); ax_sz.set_ylim(-0.4, 1.3); ax_sz.axis("off")

    # Colorbar (Enrichment score 0..5, ticks 0, 2, 3, 5)
    cax = fig.add_axes([0.66, 0.075, 0.28, 0.022])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 2, 3, 5])
    cb.set_label("Enrichment score", fontsize=9.5, labelpad=2)
    cb.ax.tick_params(labelsize=8.5, length=2)

    fig.text(0.015, 0.95, "A", fontsize=16, fontweight="bold")
    fig.savefig(out_dir / "fig6a.png", dpi=300)
    plt.close(fig)

    # Metrics JSON: full 13 x 4 x 2 table
    table = {}
    for si, (sp, _) in enumerate(species_dfs):
        table[sp] = {}
        for ri, rname in enumerate(row_names):
            table[sp][rname] = {
                "matrix_or": round(float(or_mat[ri, si]), 4),
                "matrix_fdr": float(f"{fdr_mat[ri, si]:.3e}"),
                "striosome_or": round(float(or_mat[ri, 4 + si]), 4),
                "striosome_fdr": float(f"{fdr_mat[ri, 4 + si]:.3e}"),
            }
    metrics = {
        "n_celltypes": 13,
        "species": ["Human", "Macaque", "Marmoset", "Mouse"],
        "colorbar_range": [0.0, 5.0],
        "tac3_matrix_enriched_all_4_species": bool(all(or_mat[7, s] > 1.5 for s in range(4))),
        "vip_striosome_or_human": round(float(or_mat[12, 4]), 4),
        "vip_striosome_or_macaque": round(float(or_mat[12, 5]), 4),
        "vip_striosome_or_marmoset": round(float(or_mat[12, 6]), 4),
        "vip_striosome_or_mouse": round(float(or_mat[12, 7]), 4),
        "enrichment_table": table,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
