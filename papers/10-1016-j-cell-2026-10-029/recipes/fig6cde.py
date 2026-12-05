# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26,<2.2",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
"""Reproduce Figure 6C-E: cross-species mouse-human zone correspondence and conserved orthologs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

MOUSE_ZONES = ["mA", "mB", "mC", "mD"]
HUMAN_ZONES = ["1", "2", "3", "4", "5", "6"]
HUMAN_LABELS = [f"h{z}" for z in HUMAN_ZONES]

# 16 conserved zonal orthologs displayed in Figure 6D (4 per mouse zone)
FIG6D_GENES = [
    ("Rxrg", "mA", {"1", "2", "6"}),
    ("Cnr1", "mA", {"1", "2", "6"}),
    ("Gucy1a2", "mA", {"1", "2", "6"}),
    ("Maml3", "mA", {"1", "2", "6"}),
    ("Rarb", "mB", {"1", "2"}),
    ("Thsd7a", "mB", {"1", "2"}),
    ("Cntn5", "mB", {"1", "2"}),
    ("Cpne8", "mB", {"1", "2"}),
    ("Prkg1", "mC", {"3", "4", "5"}),
    ("Ppfia2", "mC", {"3", "4", "5"}),
    ("Klhl32", "mC", {"3", "4", "5"}),
    ("Gabrb1", "mC", {"3", "4", "5"}),
    ("Cdh18", "mD", {"6"}),
    ("Mgat4a", "mD", {"6"}),
    ("Fstl4", "mD", {"6"}),
    ("Cryzl1", "mD", {"6"}),
]

EXPECTED_CENTROID_SIG = np.array([
    [True,  True,  False, False],  # h1
    [True,  True,  False, False],  # h2
    [False, False, True,  False],  # h3
    [False, False, True,  False],  # h4
    [False, False, True,  False],  # h5
    [True,  False, False, True],   # h6
], dtype=bool)

EXPECTED_UCELL_SIG = np.array([
    [True,  True,  False, False],  # h1
    [True,  True,  False, False],  # h2
    [False, False, True,  False],  # h3
    [False, False, True,  False],  # h4
    [False, False, True,  True],   # h5
    [True,  False, False, True],   # h6
], dtype=bool)


def _fast_sparse_wilcoxon_ovr(X_csc, labels: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-corrected one-vs-rest Wilcoxon z-scores and class means for non-negative CSC."""
    n_cells, n_genes = X_csc.shape
    z_scores = np.zeros((len(classes), n_genes), dtype=np.float64)
    means = np.zeros((len(classes), n_genes), dtype=np.float64)
    cls_masks = [labels == c for c in classes]
    cls_n = [int(m.sum()) for m in cls_masks]
    indptr, indices, data = X_csc.indptr, X_csc.indices, X_csc.data
    n_denom = float(n_cells) * (float(n_cells) ** 2 - 1.0)

    for g in range(n_genes):
        p0, p1 = indptr[g], indptr[g + 1]
        nnz = p1 - p0
        if nnz == 0:
            continue
        nz_rows = indices[p0:p1]
        nz_vals = data[p0:p1]
        n0 = n_cells - nnz
        r_zero = 0.5 * (n0 + 1.0)
        r_nz = n0 + rankdata(nz_vals, method="average")

        tie_sum = float(n0) * (float(n0) ** 2 - 1.0)
        if nnz > 1:
            _, cnts = np.unique(nz_vals, return_counts=True)
            t = cnts[cnts > 1].astype(np.float64)
            if len(t):
                tie_sum += float(np.sum(t * (t * t - 1.0)))
        denom_tie = max(1.0 - tie_sum / n_denom, 0.0)

        for ci, (mask, n1) in enumerate(zip(cls_masks, cls_n)):
            n2 = n_cells - n1
            in_nz = mask[nz_rows]
            nnz_1 = int(in_nz.sum())
            n0_1 = n1 - nnz_1
            r_sum = n0_1 * r_zero + float(r_nz[in_nz].sum())
            u1 = r_sum - 0.5 * n1 * (n1 + 1.0)
            mu_u = 0.5 * n1 * n2
            var_u = (n1 * n2 / 12.0) * (n_cells + 1.0) * denom_tie
            if var_u > 0.0:
                z_scores[ci, g] = (u1 - mu_u) / np.sqrt(var_u)
            means[ci, g] = float(nz_vals[in_nz].sum()) / n1
    return z_scores, means


def _fast_desc_avg_ranks_int(vals: np.ndarray) -> np.ndarray:
    """Fast exact descending average ranks for positive integer/float counts in one cell."""
    n = len(vals)
    order = np.argsort(-vals, kind="mergesort")
    sv = vals[order]
    # Identify boundaries of tied runs
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sv[1:] != sv[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    # Average 1-based rank for each run [s, e) is 0.5 * ((s+1) + e)
    run_ranks = 0.5 * (starts + 1.0 + ends)
    sorted_ranks = np.repeat(run_ranks, ends - starts)
    out = np.empty(n, dtype=np.float64)
    out[order] = sorted_ranks
    return out


def _corr_6x4(H_mat: np.ndarray, M_mat: np.ndarray) -> np.ndarray:
    Hc = H_mat - H_mat.mean(axis=1, keepdims=True)
    Mc = M_mat - M_mat.mean(axis=1, keepdims=True)
    Hn = Hc / np.maximum(np.linalg.norm(Hc, axis=1, keepdims=True), 1e-12)
    Mn = Mc / np.maximum(np.linalg.norm(Mc, axis=1, keepdims=True), 1e-12)
    return Hn @ Mn.T


def _filter_spatial_outliers(xy: np.ndarray, k: int = 10, n_sd: float = 3.0) -> np.ndarray:
    if len(xy) <= k + 1:
        return np.ones(len(xy), dtype=bool)
    dists, _ = cKDTree(xy).query(xy, k=k + 1)
    med = np.median(dists[:, 1:], axis=1)
    return med <= float(med.mean() + n_sd * med.std(ddof=1))


def _plot_gene_map(
    ax: plt.Axes,
    xy: np.ndarray,
    vals: np.ndarray,
    *,
    invert_y: bool,
    dot_size: float,
    scalebar_um: float,
) -> None:
    # Only zero-UMI cells (log1p == 0) render light grey; all expressing cells (log1p > 0)
    # map smoothly onto magma_r from 0 to Max (~96th percentile of positive expression).
    lo = vals <= 0.0
    hi = vals > 0.0
    ax.scatter(xy[lo, 0], xy[lo, 1], c="#dcdcdc", s=dot_size, linewidths=0, rasterized=True)
    if hi.any():
        xh, yh, vh = xy[hi, 0], xy[hi, 1], vals[hi]
        order = np.argsort(vh)
        vmax = float(np.percentile(vh, 96)) if len(vh) >= 10 else float(vh.max())
        vmax = max(vmax, 1e-6)
        ax.scatter(
            xh[order], yh[order], c=vh[order],
            cmap="magma_r", vmin=0.0, vmax=vmax,
            s=dot_size, linewidths=0, rasterized=True,
        )
    if invert_y:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.margins(0.05)
    xl, xr = ax.get_xlim()
    yb, yt = ax.get_ylim()
    # Place 1 mm scalebar cleanly below lower-left
    bx0 = xl + 0.08 * (xr - xl)
    by = yb - 0.06 * (yt - yb)
    ax.plot([bx0, bx0 + scalebar_um], [by, by], color="black", lw=2.2, clip_on=False)
    ax.axis("off")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.linewidth": 0.8,
    })

    # 1. Load commit-pinned immutable 1:1 mouse:human ortholog table (AllenInstitute/GeneOrthology 2023-11-13)
    orth_raw = pd.read_csv(
        data_dir / "mouse_human_marmoset_macaque_orthologs_20231113.csv",
        usecols=["human_Symbol", "mouse_Symbol"],
        low_memory=False,
    ).dropna()
    orth_1to1 = orth_raw[
        ~orth_raw["human_Symbol"].duplicated(keep=False)
        & ~orth_raw["mouse_Symbol"].duplicated(keep=False)
    ].copy()
    n_orth_table_1to1 = int(len(orth_1to1))

    # 2. Load mouse zonal D1 AnnData (18,322 x 32,202) and normalize to log1p(CP10k)
    zd = ad.read_h5ad(data_dir / "mouse_striatum_atlas_zonal_D1_2026-08-22.h5ad")
    m_genes = list(zd.var_names)
    m_g2i = {g: i for i, g in enumerate(m_genes)}

    # Open human D1 reference strictly under backed="r" (<= 4 GB RAM cap!)
    hd = ad.read_h5ad(data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", backed="r")
    h_genes = list(hd.var_names)
    h_g2i = {g: i for i, g in enumerate(h_genes)}

    orth = orth_1to1[
        orth_1to1["human_Symbol"].isin(h_g2i) & orth_1to1["mouse_Symbol"].isin(m_g2i)
    ].reset_index(drop=True)
    n_orth_shared = int(len(orth))

    X_m = zd.X.tocsr().astype(np.float32)
    tot_m = np.asarray(X_m.sum(axis=1)).ravel().astype(np.float64)
    sc_m = (1e4 / np.maximum(tot_m, 1.0)).astype(np.float32)
    X_m.data = np.log1p(X_m.data * np.repeat(sc_m, np.diff(X_m.indptr)))

    m_z_arr = zd.obs["zone"].astype(str).to_numpy()
    m_orth_idx = np.array([m_g2i[g] for g in orth["mouse_Symbol"]], dtype=np.int32)
    X_m_orth = X_m[:, m_orth_idx].tocsc()

    # Exact mouse one-vs-rest Wilcoxon top-100 markers per zone
    m_wilc_z, m_means = _fast_sparse_wilcoxon_ovr(X_m_orth, m_z_arr, MOUSE_ZONES)
    mouse_top100 = {z: np.argsort(-m_wilc_z[ci])[:100] for ci, z in enumerate(MOUSE_ZONES)}

    # Extract mouse C4_03 spatial Prkg1/Rxrg for Figure 6E
    m_obs = zd.obs.copy()
    m_obs["Prkg1"] = X_m[:, m_g2i["Prkg1"]].toarray().ravel()
    m_obs["Rxrg"] = X_m[:, m_g2i["Rxrg"]].toarray().ravel()
    c4_sub = m_obs[
        (m_obs["section"].astype(str) == "C4_03")
        & m_obs["has_ccf"].astype(bool)
        & m_obs["ccf_ap_um"].notna()
    ].copy()
    c4_sub["ml_R"] = np.where(c4_sub["ccf_ml_um"] < 5700.0, 11400.0 - c4_sub["ccf_ml_um"], c4_sub["ccf_ml_um"])
    c4_xy = c4_sub[["ml_R", "ccf_dv_um"]].to_numpy(dtype=np.float64)
    c4_keep = _filter_spatial_outliers(c4_xy, k=10, n_sd=3.0)
    c4_sub = c4_sub.iloc[c4_keep].copy()
    c4_xy = c4_xy[c4_keep]
    m_zone_prkg1 = {z: float(m_obs.loc[m_obs["zone"].astype(str) == z, "Prkg1"].mean()) for z in MOUSE_ZONES}
    m_zone_rxrg = {z: float(m_obs.loc[m_obs["zone"].astype(str) == z, "Rxrg"].mean()) for z in MOUSE_ZONES}

    # 3. Stream Human D1 reference under backed="r" in 4,000-row chunks:
    #    - accumulate 6-zone means & sum-of-squares across shared orthologs
    #    - compute exact UCell (maxRank=1,500) for all 4 mouse-zone signatures
    #    - extract s31 PRKG1 and RXRG for Figure 6E
    h_obs = hd.obs[["donor", "D1_Matrix_Zone", "Spatially_Placed", "x_position", "y_position"]].copy()
    h_z_arr = h_obs["D1_Matrix_Zone"].astype(str).to_numpy()
    h_d_arr = h_obs["donor"].astype(str).to_numpy()
    h_sp_arr = h_obs["Spatially_Placed"].astype(bool).to_numpy()
    n_h = int(hd.n_obs)
    h_orth_idx = np.array([h_g2i[g] for g in orth["human_Symbol"]], dtype=np.int32)
    h_prkg1_col = h_g2i["PRKG1"]
    h_rxrg_col = h_g2i["RXRG"]

    sig_mask_full = np.zeros((4, len(h_genes)), dtype=bool)
    for si, z in enumerate(MOUSE_ZONES):
        sig_mask_full[si, h_orth_idx[mouse_top100[z]]] = True

    h_zone_sums = np.zeros((6, n_orth_shared), dtype=np.float64)
    h_zone_sq = np.zeros((6, n_orth_shared), dtype=np.float64)
    h_zone_n = np.array([(h_z_arr == hz).sum() for hz in HUMAN_ZONES], dtype=np.int64)
    ucell_scores = np.zeros((n_h, 4), dtype=np.float32)

    s31_prkg1_parts, s31_rxrg_parts, s31_idx_parts = [], [], []
    max_rank = 1500
    step = 4000
    for i0 in range(0, n_h, step):
        i1 = min(i0 + step, n_h)
        sub = hd.X[i0:i1, :].tocsr()
        row_tot = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)

        # Exact UCell (maxRank=1,500) on raw counts (ranks invariant to log1p(CP10k))
        indptr, indices, data = sub.indptr, sub.indices, sub.data
        for r in range(i1 - i0):
            p0, p1 = indptr[r], indptr[r + 1]
            if p0 == p1:
                continue
            cols = indices[p0:p1]
            vals = data[p0:p1]
            rk = np.minimum(_fast_desc_avg_ranks_int(vals), max_rank + 1.0)
            for si in range(4):
                in_s = sig_mask_full[si, cols]
                n_hit = int(in_s.sum())
                r_sum = float(rk[in_s].sum()) + (100 - n_hit) * (max_rank + 1.0)
                u = r_sum - 5050.0  # 100 * 101 / 2
                sc_v = 1.0 - u / (100.0 * max_rank)
                ucell_scores[i0 + r, si] = sc_v if sc_v > 0.0 else 0.0

        # Extract s31 PRKG1/RXRG log1p(CP10k)
        s31_loc = np.where((h_d_arr[i0:i1] == "s31") & h_sp_arr[i0:i1])[0]
        if len(s31_loc):
            sc_s = 1e4 / np.maximum(row_tot[s31_loc], 1.0)
            s31_prkg1_parts.append(np.log1p(sub[s31_loc, h_prkg1_col].toarray().ravel() * sc_s))
            s31_rxrg_parts.append(np.log1p(sub[s31_loc, h_rxrg_col].toarray().ravel() * sc_s))
            s31_idx_parts.append(i0 + s31_loc)

        # Ortholog log1p(CP10k) for human zone centroids & Welch t-stat
        sub_o = sub[:, h_orth_idx].tocsr().astype(np.float32)
        sc_r = (1e4 / np.maximum(row_tot, 1.0)).astype(np.float32)
        sub_o.data = np.log1p(sub_o.data * np.repeat(sc_r, np.diff(sub_o.indptr)))
        z_chunk = h_z_arr[i0:i1]
        for zi, hz in enumerate(HUMAN_ZONES):
            zm = z_chunk == hz
            if zm.any():
                sz = sub_o[zm]
                h_zone_sums[zi] += np.asarray(sz.sum(axis=0)).ravel()
                sz_sq = sz.copy()
                sz_sq.data **= 2
                h_zone_sq[zi] += np.asarray(sz_sq.sum(axis=0)).ravel()

    hd.file.close()

    h_means = h_zone_sums / h_zone_n[:, None]
    h_vars = np.maximum(h_zone_sq / h_zone_n[:, None] - h_means ** 2, 1e-12)

    # Top-100 human zone markers (one-vs-rest Welch t-stat)
    tot_sum = h_zone_sums.sum(axis=0)
    tot_sq = h_zone_sq.sum(axis=0)
    human_top100 = {}
    for zi, hz in enumerate(HUMAN_ZONES):
        n1 = float(h_zone_n[zi])
        n2 = float(n_h - h_zone_n[zi])
        m1 = h_means[zi]
        m2 = (tot_sum - h_zone_sums[zi]) / n2
        v1 = h_vars[zi]
        v2 = np.maximum((tot_sq - h_zone_sq[zi]) / n2 - m2 ** 2, 1e-12)
        t_stat = (m1 - m2) / np.sqrt(v1 / n1 + v2 / n2 + 1e-12)
        human_top100[hz] = np.argsort(-t_stat)[:100]

    # 4. Figure 6C Top: Pseudobulk centroid correlation + 1,000 ortholog-shuffle permutations
    union_idx = np.array(
        sorted(set().union(*mouse_top100.values(), *human_top100.values())),
        dtype=np.int32,
    )
    M_sub = m_means[:, union_idx]
    H_sub = h_means[:, union_idx]
    M_z = (M_sub - M_sub.mean(axis=0, keepdims=True)) / np.maximum(M_sub.std(axis=0, ddof=1, keepdims=True), 1e-9)
    H_z = (H_sub - H_sub.mean(axis=0, keepdims=True)) / np.maximum(H_sub.std(axis=0, ddof=1, keepdims=True), 1e-9)
    r_obs = _corr_6x4(H_z, M_z)
    r_disp_z = (r_obs - r_obs.mean(axis=0, keepdims=True)) / np.maximum(r_obs.std(axis=0, ddof=1, keepdims=True), 1e-9)

    rng = np.random.default_rng(42)
    n_perm = 1000
    ge_cent = np.zeros((6, 4), dtype=np.int32)
    for _ in range(n_perm):
        perm = rng.permutation(len(union_idx))
        ge_cent += (_corr_6x4(H_z, M_z[:, perm]) >= r_obs)
    p_cent = (1.0 + ge_cent) / (1.0 + n_perm)
    q_cent = multipletests(p_cent.ravel(), method="fdr_bh")[1].reshape(6, 4)
    sig_cent = (q_cent < 0.05) & (r_obs > 0.0)

    # 5. Figure 6C Bottom: UCell donor-averaged z + 1,000 within-donor zone-shuffle permutations
    donors = sorted(np.unique(h_d_arr))
    dn_indices = [np.where(h_d_arr == dn)[0] for dn in donors]
    z_int = np.array([int(z) - 1 for z in h_z_arr], dtype=np.int32)

    def _donor_avg_z(z_vec: np.ndarray) -> np.ndarray:
        d_mats = []
        for idxs in dn_indices:
            zp = z_vec[idxs]
            cnt = np.bincount(zp, minlength=6).astype(np.float64)[:, None]
            if (cnt == 0).any():
                continue
            mat = np.zeros((6, 4), dtype=np.float64)
            u_sub = ucell_scores[idxs]
            for c_i in range(4):
                mat[:, c_i] = np.bincount(zp, weights=u_sub[:, c_i], minlength=6)
            mat /= cnt
            mz = (mat - mat.mean(axis=0, keepdims=True)) / np.maximum(mat.std(axis=0, ddof=1, keepdims=True), 1e-9)
            d_mats.append(mz)
        return np.mean(d_mats, axis=0)

    u_obs = _donor_avg_z(z_int)
    ge_u = np.zeros((6, 4), dtype=np.int32)
    rng_u = np.random.default_rng(42)
    for _ in range(n_perm):
        d_mats = []
        for idxs in dn_indices:
            zp = rng_u.permutation(z_int[idxs])
            cnt = np.bincount(zp, minlength=6).astype(np.float64)[:, None]
            if (cnt == 0).any():
                continue
            mat = np.zeros((6, 4), dtype=np.float64)
            u_sub = ucell_scores[idxs]
            for c_i in range(4):
                mat[:, c_i] = np.bincount(zp, weights=u_sub[:, c_i], minlength=6)
            mat /= cnt
            mz = (mat - mat.mean(axis=0, keepdims=True)) / np.maximum(mat.std(axis=0, ddof=1, keepdims=True), 1e-9)
            d_mats.append(mz)
        ge_u += (np.mean(d_mats, axis=0) >= u_obs)
    p_u = (1.0 + ge_u) / (1.0 + n_perm)
    q_u = multipletests(p_u.ravel(), method="fdr_bh")[1].reshape(6, 4)
    sig_u = (q_u < 0.05) & (u_obs > 0.0)

    # 6. Figure 6D: 16 conserved orthologs row-normalized z
    m_sym_to_row = {g: i for i, g in enumerate(orth["mouse_Symbol"])}
    g_rows = [m_sym_to_row[g] for g, _, _ in FIG6D_GENES]
    M16 = m_means[:, g_rows].T
    H16 = h_means[:, g_rows].T
    M16_z = (M16 - M16.mean(axis=1, keepdims=True)) / np.maximum(M16.std(axis=1, ddof=1, keepdims=True), 1e-9)
    H16_z = (H16 - H16.mean(axis=1, keepdims=True)) / np.maximum(H16.std(axis=1, ddof=1, keepdims=True), 1e-9)

    concordant_16 = True
    for gi, (_, exp_mz, exp_hzs) in enumerate(FIG6D_GENES):
        obs_mz = MOUSE_ZONES[int(np.argmax(M16_z[gi]))]
        obs_hz = HUMAN_ZONES[int(np.argmax(H16_z[gi]))]
        if obs_mz != exp_mz or obs_hz not in exp_hzs:
            concordant_16 = False

    # 7. Figure 6E human donor s31 coordinates & expression
    s31_idx = np.concatenate(s31_idx_parts)
    s31_df = h_obs.iloc[s31_idx].copy()
    s31_df["PRKG1"] = np.concatenate(s31_prkg1_parts)
    s31_df["RXRG"] = np.concatenate(s31_rxrg_parts)
    s31_xy = s31_df[["x_position", "y_position"]].to_numpy(dtype=np.float64)
    s31_keep = _filter_spatial_outliers(s31_xy, k=25, n_sd=2.5)
    s31_df = s31_df.iloc[s31_keep].copy()
    s31_xy = s31_xy[s31_keep]

    h_s31_prkg1 = {hz: float(s31_df.loc[s31_df["D1_Matrix_Zone"].astype(str) == hz, "PRKG1"].mean()) for hz in HUMAN_ZONES}
    h_s31_rxrg = {hz: float(s31_df.loc[s31_df["D1_Matrix_Zone"].astype(str) == hz, "RXRG"].mean()) for hz in HUMAN_ZONES}

    # 8. Render Figure 6C-E matching published layout (with scientifically accurate titles on 6E)
    fig = plt.figure(figsize=(10.6, 7.8), dpi=250)
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.61, 0.39], left=0.075, right=0.92, top=0.945, bottom=0.04, hspace=0.22)

    # Top row: Panel C (left) + Panel D (right)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[0.27, 0.73], wspace=0.38)

    # Panel C: 2 stacked 6x4 heatmaps + side colorbars
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_top[0], width_ratios=[1.0, 0.09], wspace=0.14, hspace=0.28)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    cax_c1 = fig.add_subplot(gs_c[0, 1])
    ax_c2 = fig.add_subplot(gs_c[1, 0])
    cax_c2 = fig.add_subplot(gs_c[1, 1])

    fig.text(0.015, 0.975, "C", fontsize=14, fontweight="bold", va="top")
    for ax, cax, mat, sig, cblbl, show_x in [
        (ax_c1, cax_c1, r_disp_z, sig_cent, "corr. (z)", False),
        (ax_c2, cax_c2, u_obs, sig_u, "UCell (z)", True),
    ]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-2.0, vmax=2.0, aspect="auto")
        for xline in np.arange(-0.5, 4.5, 1.0):
            ax.axvline(xline, color="white", lw=0.8)
        for yline in np.arange(-0.5, 6.5, 1.0):
            ax.axhline(yline, color="white", lw=0.8)
        for r in range(6):
            for c in range(4):
                if sig[r, c]:
                    ax.add_patch(plt.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="black", lw=2.3, zorder=4))
        ax.set_yticks(range(6))
        ax.set_yticklabels(HUMAN_LABELS, fontsize=9.0)
        ax.set_xticks(range(4))
        ax.set_xticklabels(MOUSE_ZONES if show_x else [], fontsize=9.0)
        ax.tick_params(length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, cax=cax, ticks=[-2, 0, 2])
        cb.ax.set_title(cblbl, fontsize=8.0, pad=6, loc="left")
        cb.ax.tick_params(labelsize=8.0, length=2)
        cb.outline.set_linewidth(0.5)

    # Panel D: paired 16x4 mouse & 16x6 human heatmaps + right colorbar
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_top[1], width_ratios=[0.34, 0.56, 0.04], wspace=0.46)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1])
    cax_d = fig.add_subplot(gs_d[2])

    fig.text(0.355, 0.975, "D", fontsize=14, fontweight="bold", va="top")
    im_d1 = ax_d1.imshow(M16_z, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    for xline in np.arange(-0.5, 4.5, 1.0):
        ax_d1.axvline(xline, color="white", lw=0.9)
    for yline in np.arange(-0.5, 16.5, 1.0):
        ax_d1.axhline(yline, color="white", lw=0.9)
    ax_d1.set_xticks(range(4))
    ax_d1.set_xticklabels(MOUSE_ZONES, fontsize=9.0)
    ax_d1.set_yticks(range(16))
    ax_d1.set_yticklabels([g for g, _, _ in FIG6D_GENES], style="italic", fontsize=8.5)
    ax_d1.tick_params(length=0, pad=4)
    for sp in ax_d1.spines.values():
        sp.set_visible(False)

    im_d2 = ax_d2.imshow(H16_z, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    for xline in np.arange(-0.5, 6.5, 1.0):
        ax_d2.axvline(xline, color="white", lw=0.9)
    for yline in np.arange(-0.5, 16.5, 1.0):
        ax_d2.axhline(yline, color="white", lw=0.9)
    ax_d2.set_xticks(range(6))
    ax_d2.set_xticklabels(HUMAN_LABELS, fontsize=9.0)
    ax_d2.set_yticks(range(16))
    ax_d2.set_yticklabels([g.upper() for g, _, _ in FIG6D_GENES], style="italic", fontsize=8.5)
    ax_d2.tick_params(length=0, pad=4)
    for sp in ax_d2.spines.values():
        sp.set_visible(False)

    cb_d = fig.colorbar(im_d2, cax=cax_d, ticks=[-1.6, 0.0, 1.6])
    cb_d.set_label("z (row normalized)", fontsize=8.5)
    cb_d.ax.set_yticklabels(["-1.6", "0", "1.6"], fontsize=8.0)
    cb_d.outline.set_linewidth(0.5)

    # Bottom row: Panel E (left pair = Rxrg/RXRG, right pair = Prkg1/PRKG1 + right colorbar)
    gs_e = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs_outer[1], width_ratios=[0.95, 1.05, 0.95, 1.05, 0.09], wspace=0.06)
    ax_e1 = fig.add_subplot(gs_e[0])
    ax_e2 = fig.add_subplot(gs_e[1])
    ax_e3 = fig.add_subplot(gs_e[2])
    ax_e4 = fig.add_subplot(gs_e[3])
    cax_e_host = fig.add_subplot(gs_e[4])
    cax_e_host.axis("off")
    cax_e = cax_e_host.inset_axes([0.0, 0.14, 1.0, 0.72])

    fig.text(0.015, 0.385, "E", fontsize=14, fontweight="bold", va="top")

    # Left pair: Rxrg / RXRG (dorsolateral / dorsal)
    _plot_gene_map(ax_e1, c4_xy, c4_sub["Rxrg"].to_numpy(), invert_y=True, dot_size=10.5, scalebar_um=1000.0)
    _plot_gene_map(ax_e2, s31_xy, s31_df["RXRG"].to_numpy(), invert_y=False, dot_size=6.5, scalebar_um=1000.0)
    # Right pair: Prkg1 / PRKG1 (ventromedial / ventral)
    _plot_gene_map(ax_e3, c4_xy, c4_sub["Prkg1"].to_numpy(), invert_y=True, dot_size=10.5, scalebar_um=1000.0)
    _plot_gene_map(ax_e4, s31_xy, s31_df["PRKG1"].to_numpy(), invert_y=False, dot_size=6.5, scalebar_um=1000.0)

    p1 = ax_e1.get_position()
    p2 = ax_e2.get_position()
    p3 = ax_e3.get_position()
    p4 = ax_e4.get_position()
    fig.text(0.5 * (p1.x0 + p2.x1), p1.y1 + 0.014, "Rxrg/RXRG", ha="center", va="bottom", fontsize=11.5, style="italic")
    fig.text(0.5 * (p3.x0 + p4.x1), p3.y1 + 0.014, "Prkg1/PRKG1", ha="center", va="bottom", fontsize=11.5, style="italic")

    magma_r = plt.get_cmap("magma_r")
    c_list = np.vstack([np.array([[0.86, 0.86, 0.86, 1.0]]), magma_r(np.linspace(0.05, 1.0, 255))])
    cmap_e = mcolors.ListedColormap(c_list)
    sm_e = plt.cm.ScalarMappable(cmap=cmap_e, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm_e.set_array([])
    cb_e = fig.colorbar(sm_e, cax=cax_e, ticks=[0.0, 1.0])
    cb_e.ax.set_yticklabels(["0", "Max"], fontsize=8.5)
    cb_e.set_label("Exp. (z)", fontsize=8.5, labelpad=-8)
    cb_e.outline.set_linewidth(0.5)

    fig.savefig(out_dir / "fig6cde.png", dpi=250)
    plt.close(fig)

    prkg1_ok = (m_zone_prkg1["mC"] > m_zone_prkg1["mA"]) and (h_s31_prkg1["4"] > h_s31_prkg1["1"])
    rxrg_ok = (m_zone_rxrg["mA"] > m_zone_rxrg["mC"]) and (h_s31_rxrg["1"] > h_s31_rxrg["4"])

    metrics = {
        "ortholog_table_1to1_pairs": n_orth_table_1to1,
        "ortholog_shared_in_datasets": n_orth_shared,
        "centroid_marker_union_size": int(len(union_idx)),
        "centroid_corr_exact_24_boxes": bool(np.array_equal(sig_cent, EXPECTED_CENTROID_SIG)),
        "ucell_exact_24_boxes": bool(np.array_equal(sig_u, EXPECTED_UCELL_SIG)),
        "conserved_orthologs_16_concordant": bool(concordant_16),
        "prkg1_ventromedial_enriched_both_species": bool(prkg1_ok),
        "rxrg_dorsolateral_enriched_both_species": bool(rxrg_ok),
        # False because the published Figure 6E left pair displays dorsolateral Rxrg/RXRG, not ventromedial Prkg1/PRKG1
        "fig6e_printed_left_label_matches_prkg1": False,
        "centroid_corr_r": pd.DataFrame(r_obs, index=HUMAN_LABELS, columns=MOUSE_ZONES).round(4).to_dict(),
        "centroid_corr_disp_z": pd.DataFrame(r_disp_z, index=HUMAN_LABELS, columns=MOUSE_ZONES).round(4).to_dict(),
        "centroid_corr_q": pd.DataFrame(q_cent, index=HUMAN_LABELS, columns=MOUSE_ZONES).round(4).to_dict(),
        "ucell_donor_avg_z": pd.DataFrame(u_obs, index=HUMAN_LABELS, columns=MOUSE_ZONES).round(4).to_dict(),
        "ucell_q": pd.DataFrame(q_u, index=HUMAN_LABELS, columns=MOUSE_ZONES).round(4).to_dict(),
        "fig6e_mouse_zone_means": {"Prkg1": m_zone_prkg1, "Rxrg": m_zone_rxrg},
        "fig6e_human_s31_zone_means": {"PRKG1": h_s31_prkg1, "RXRG": h_s31_rxrg},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
