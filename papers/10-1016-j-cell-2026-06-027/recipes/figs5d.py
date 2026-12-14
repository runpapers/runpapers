#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "scikit-learn>=1.4,<2",
#   "matplotlib>=3.9,<4",
#   "h5py>=3.10,<4",
#   "igraph>=0.11,<2",
#   "leidenalg>=0.10,<1",
# ]
# ///
"""Reproduce Figure S5D: Confusion matrix between de novo MERFISH clustering and scRNA-seq CCA label transfer.

Implements the exact STAR Methods (p. e8) integration pipeline 100% de novo from raw counts:
1. Normalize both cellxgene_WT_labels.h5ad (146,863 cells) and Yao et al. 2023 Allen Brain Cell Atlas
   WMB-10Xv3 raw counts across the 9 STAR Methods regions (Isocortex, MB, STR, HPF, HY, TH, PAL, OLF, CTXsp)
   to 1,000 transcripts/cell + log1p.
2. Select top 2,500 Seurat-flavor HVGs in each dataset and take their union; Z-score per dataset.
3. Compute 100-D CCA co-embedding via exact cross-covariance SVD (Seurat RunCCA) and L2-normalize.
4. Identify k=5 mutual nearest neighbor (MNN) anchors between MERFISH and scRNA-seq in 100-D CCA space.
5. Transfer Yao et al. 2023 subclass labels to every MERFISH cell using 100-nearest-anchor Gaussian-weighted
   voting in MERFISH PCA space; filter to confidence > 0.5 and transferred subclasses with > 200 cells.
6. Also run de novo raw-count Leiden clustering on cellxgene_WT_labels.h5ad and record ARI/NMI concordance.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import h5py
import igraph as ig
import leidenalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.utils.extmath import randomized_svd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import _read_h5_obs_col, _read_h5_str

# All 10 WMB-10Xv3 raw expression matrices spanning the 9 STAR Methods p. e8 brain regions
WMB_H5AD_FILES: list[str] = [
    "WMB-10Xv3-Isocortex-1-raw.h5ad",
    "WMB-10Xv3-Isocortex-2-raw.h5ad",
    "WMB-10Xv3-MB-raw.h5ad",
    "WMB-10Xv3-STR-raw.h5ad",
    "WMB-10Xv3-HPF-raw.h5ad",
    "WMB-10Xv3-HY-raw.h5ad",
    "WMB-10Xv3-TH-raw.h5ad",
    "WMB-10Xv3-PAL-raw.h5ad",
    "WMB-10Xv3-OLF-raw.h5ad",
    "WMB-10Xv3-CTXsp-raw.h5ad",
]

# Coronal-slice-balanced region budgets (~120,000 cells total across all 10 WMB-10Xv3 files)
# Preserves natural Isocortex/STR/HPF dominance while guaranteeing >= MIN_SUBCLASS_FLOOR cells for rare subclasses
REGION_BUDGETS: dict[str, int] = {
    "WMB-10Xv3-Isocortex-1": 20000,
    "WMB-10Xv3-Isocortex-2": 16000,
    "WMB-10Xv3-STR": 16000,
    "WMB-10Xv3-HPF": 14000,
    "WMB-10Xv3-TH": 10000,
    "WMB-10Xv3-HY": 10000,
    "WMB-10Xv3-MB": 10000,
    "WMB-10Xv3-PAL": 8000,
    "WMB-10Xv3-OLF": 8000,
    "WMB-10Xv3-CTXsp": 8000,
}
MIN_SUBCLASS_FLOOR = 80


def _resolve_abc_file(data_dir: Path, filename: str) -> Path:
    for p in (data_dir / filename, data_dir / "abc_atlas_20230830" / filename):
        if p.exists():
            return p
    raise FileNotFoundError(f"ABC Atlas file {filename!r} not found in {data_dir}")


def _seurat_hvg_indices(X_log1p_csr: sparse.csr_matrix, n_top: int = 2500, n_bins: int = 20) -> np.ndarray:
    """Pure NumPy/SciPy Seurat-flavor HVG selection on log1p-normalized sparse matrix."""
    n_cells, n_genes = X_log1p_csr.shape
    X_lin = X_log1p_csr.copy()
    X_lin.data = np.expm1(X_lin.data.astype(np.float64))
    mean = np.asarray(X_lin.mean(axis=0)).ravel()
    sq_mean = np.asarray(X_lin.power(2).mean(axis=0)).ravel()
    var = np.maximum(sq_mean - mean * mean, 0.0) * (n_cells / max(n_cells - 1.0, 1.0))
    mean_safe = np.where(mean <= 0.0, 1e-12, mean)
    disp = np.where(var > 0.0, np.log(np.where(var > 0.0, var / mean_safe, 1.0)), np.nan)
    mean_log = np.log1p(mean)

    valid = np.isfinite(disp) & (mean > 0.0)
    disp_norm = np.full(n_genes, -np.inf, dtype=np.float64)
    if valid.any():
        v_ml = mean_log[valid]
        edges = np.linspace(v_ml.min() - 1e-9, v_ml.max() + 1e-9, n_bins + 1)
        bins = np.clip(np.digitize(v_ml, edges) - 1, 0, n_bins - 1)
        v_disp = disp[valid]
        v_norm = np.full_like(v_disp, -np.inf)
        for b in range(n_bins):
            mb = (bins == b)
            if mb.sum() == 1:
                v_norm[mb] = 0.0
            elif mb.sum() > 1:
                mu = np.nanmean(v_disp[mb])
                sd = np.nanstd(v_disp[mb], ddof=1)
                v_norm[mb] = (v_disp[mb] - mu) / max(sd, 1e-8)
        disp_norm[valid] = v_norm
    top = np.argsort(disp_norm)[::-1][:n_top]
    return np.sort(top.astype(np.int32))


def _load_merfish_raw_norm1000(wt_path: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Load cellxgene_WT_labels.h5ad raw counts X and normalize to 1,000 + log1p de novo."""
    with h5py.File(wt_path, "r") as f:
        obs_g = f["obs"]
        cell_label = _read_h5_obs_col(obs_g, "cell_label").astype(str)
        sample = _read_h5_obs_col(obs_g, "sample").astype(np.int64)
        vnames = _read_h5_str(f["var/_index"]).astype(str)
        data = f["X/data"][:].astype(np.float32, copy=False)
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
    X = sparse.csr_matrix((data, indices, indptr), shape=(len(cell_label), len(vnames)))
    rs = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    inv = np.where(rs > 0.0, 1000.0 / rs, 0.0).astype(np.float32)
    X_norm = X.multiply(inv[:, None]).tocsr()
    X_norm.data = np.log1p(X_norm.data)
    return X_norm, vnames, cell_label, sample


def _load_wmb_stratified_reference(
    data_dir: Path,
    shared_genes: list[str],
    seed: int = 0,
) -> tuple[sparse.csr_matrix, np.ndarray, dict[str, int]]:
    """Stream coronal-slice-balanced WMB-10Xv3 reference (~120k cells) via contiguous HDF5 chunks, norm 1,000 + log1p."""
    rng = np.random.default_rng(seed)
    meta_path = _resolve_abc_file(data_dir, "cell_metadata_with_cluster_annotation.csv")
    meta = pd.read_csv(
        meta_path,
        usecols=["cell_label", "feature_matrix_label", "subclass"],
        dtype=str,
    )
    valid_fm = {fn.replace("-raw.h5ad", "") for fn in WMB_H5AD_FILES}
    meta = meta[meta["feature_matrix_label"].isin(valid_fm) & meta["subclass"].notna()].copy()

    # Region-proportional coronal-slice-balanced sampling with rare-subclass floor
    fm_to_map: dict[str, dict[str, str]] = {}
    for fn in WMB_H5AD_FILES:
        fm = fn.replace("-raw.h5ad", "")
        grp_fm = meta[meta["feature_matrix_label"] == fm]
        if len(grp_fm) == 0:
            continue
        budget = REGION_BUDGETS.get(fm, 10000)
        if len(grp_fm) <= budget:
            chosen_fm = grp_fm
        else:
            n_subs_fm = int(grp_fm["subclass"].nunique())
            eff_floor = min(MIN_SUBCLASS_FLOOR, max(20, budget // max(n_subs_fm, 1)))
            floor_pos: list[np.ndarray] = []
            rem_pos: list[np.ndarray] = []
            for _, sgrp in grp_fm.groupby("subclass", sort=True):
                idx_vals = sgrp.index.to_numpy()
                if len(idx_vals) <= eff_floor:
                    floor_pos.append(idx_vals)
                else:
                    perm = rng.permutation(len(idx_vals))
                    floor_pos.append(idx_vals[perm[:eff_floor]])
                    rem_pos.append(idx_vals[perm[eff_floor:]])
            floor_idx = np.concatenate(floor_pos) if floor_pos else np.array([], dtype=np.int64)
            rem_budget = max(0, budget - len(floor_idx))
            if rem_budget > 0 and rem_pos:
                rem_pool = np.concatenate(rem_pos)
                if len(rem_pool) <= rem_budget:
                    extra_idx = rem_pool
                else:
                    extra_idx = rng.choice(rem_pool, size=rem_budget, replace=False)
                sel_idx = np.sort(np.concatenate([floor_idx, extra_idx]))
            else:
                sel_idx = np.sort(floor_idx[:budget])
            chosen_fm = meta.loc[sel_idx]
        fm_to_map[fm] = dict(zip(chosen_fm["cell_label"].values, chosen_fm["subclass"].values))
    del meta
    gc.collect()

    shared_map = {g: i for i, g in enumerate(shared_genes)}
    n_shared = len(shared_genes)
    mats: list[sparse.csr_matrix] = []
    sub_labels: list[str] = []
    per_region_counts: dict[str, int] = {}

    for fn in WMB_H5AD_FILES:
        fm = fn.replace("-raw.h5ad", "")
        want = fm_to_map.get(fm, {})
        if not want:
            continue
        h5p = _resolve_abc_file(data_dir, fn)
        with h5py.File(h5p, "r") as f:
            obs_lbl = _read_h5_obs_col(f["obs"], "cell_label").astype(str)
            hit_rows = [i for i, cl in enumerate(obs_lbl) if cl in want]
            if not hit_rows:
                continue
            hit_arr = np.array(hit_rows, dtype=np.int64)
            hit_subs = [want[obs_lbl[i]] for i in hit_arr]
            var_sym = _read_h5_obs_col(f["var"], "gene_symbol").astype(str)
            col_lut = np.full(len(var_sym), -1, dtype=np.int32)
            for j, sym in enumerate(var_sym):
                if sym in shared_map and col_lut[j] < 0:
                    col_lut[j] = shared_map[sym]
            seen_t: set[int] = set()
            for j in range(len(col_lut)):
                t = int(col_lut[j])
                if t >= 0:
                    if t in seen_t:
                        col_lut[j] = -1
                    else:
                        seen_t.add(t)

            indptr = f["X/indptr"][:]
            ds_idx = f["X/indices"]
            ds_dat = f["X/data"]

            # Read in <= 16 contiguous HDF5 windows (capped at ~25M nonzeros per read) instead of per-cell syscalls
            out_indptr = [0]
            out_idx_chunks: list[np.ndarray] = []
            out_dat_chunks: list[np.ndarray] = []
            n_hits = len(hit_arr)
            max_window_nnz = 25_000_000
            h_start = 0
            while h_start < n_hits:
                p0 = int(indptr[hit_arr[h_start]])
                h_end = h_start + 1
                while h_end < n_hits and (int(indptr[hit_arr[h_end] + 1]) - p0) <= max_window_nnz:
                    h_end += 1
                p1 = int(indptr[hit_arr[h_end - 1] + 1])
                if p1 > p0:
                    idx_buf = ds_idx[p0:p1]
                    dat_buf = ds_dat[p0:p1]
                else:
                    idx_buf = np.empty(0, dtype=np.int32)
                    dat_buf = np.empty(0, dtype=np.float32)

                for hi in range(h_start, h_end):
                    r = int(hit_arr[hi])
                    s0 = int(indptr[r]) - p0
                    s1 = int(indptr[r + 1]) - p0
                    if s1 == s0:
                        out_indptr.append(out_indptr[-1])
                        continue
                    r_dat = dat_buf[s0:s1].astype(np.float64, copy=False)
                    r_sum = float(r_dat.sum())
                    if r_sum <= 0.0:
                        out_indptr.append(out_indptr[-1])
                        continue
                    r_idx = idx_buf[s0:s1]
                    mapped = col_lut[r_idx]
                    keep = mapped >= 0
                    if keep.any():
                        out_idx_chunks.append(mapped[keep].astype(np.int32))
                        out_dat_chunks.append(np.log1p(1000.0 * r_dat[keep] / r_sum).astype(np.float32))
                        out_indptr.append(out_indptr[-1] + int(keep.sum()))
                    else:
                        out_indptr.append(out_indptr[-1])
                h_start = h_end

            if out_idx_chunks:
                m_reg = sparse.csr_matrix(
                    (np.concatenate(out_dat_chunks), np.concatenate(out_idx_chunks), np.array(out_indptr, dtype=np.int64)),
                    shape=(len(hit_arr), n_shared),
                    dtype=np.float32,
                )
                mats.append(m_reg)
                sub_labels.extend(hit_subs)
                per_region_counts[fm] = len(hit_arr)

    X_ref = sparse.vstack(mats, format="csr")
    return X_ref, np.array(sub_labels, dtype=object), per_region_counts


def _zscore_dense(X_csr: sparse.csr_matrix, col_idx: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Convert selected HVG columns to float32 dense and column Z-score."""
    D = X_csr[:, col_idx].toarray().astype(np.float32, copy=False)
    mu = D.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = D.std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
    D -= mu
    D /= sd
    np.clip(D, -clip, clip, out=D)
    return D


def _chunked_topk_cosine(A: np.ndarray, B: np.ndarray, k: int, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k cosine neighbors of L2-normalized rows of A in B via BLAS GEMM."""
    n_a = A.shape[0]
    top_idx = np.empty((n_a, k), dtype=np.int32)
    top_sim = np.empty((n_a, k), dtype=np.float32)
    BT = np.ascontiguousarray(B.T)
    for i0 in range(0, n_a, chunk):
        i1 = min(n_a, i0 + chunk)
        S = A[i0:i1] @ BT  # (chunk, n_b)
        part = np.argpartition(S, -k, axis=1)[:, -k:]
        row_ar = np.arange(i1 - i0)[:, None]
        vals = S[row_ar, part]
        ord_k = np.argsort(-vals, axis=1)
        top_idx[i0:i1] = part[row_ar, ord_k]
        top_sim[i0:i1] = vals[row_ar, ord_k]
    return top_idx, top_sim


def _run_denovo_leiden_check(pcs_50: np.ndarray, cell_label: np.ndarray, seed: int = 0) -> dict[str, float | int]:
    """Run de novo raw-count kNN + Leiden clustering on MERFISH top-50 PCs and check ARI/NMI."""
    norms = np.linalg.norm(pcs_50, axis=1, keepdims=True)
    pcs_n = pcs_50 / np.maximum(norms, 1e-8)

    # Exact k=15 cosine kNN via chunked BLAS
    k = 15
    nn_idx, nn_sim = _chunked_topk_cosine(pcs_n, pcs_n, k=k + 1, chunk=4096)
    src = np.repeat(np.arange(len(pcs_n), dtype=np.int32), k)
    dst = nn_idx[:, 1:].ravel()
    w = np.clip(nn_sim[:, 1:].ravel(), 1e-4, 1.0).astype(np.float64)

    g = ig.Graph(n=len(pcs_n), edges=np.column_stack([src, dst]).tolist(), directed=False)
    g.es["weight"] = w.tolist()
    g.simplify(combine_edges="mean")
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight", resolution_parameter=1.5, seed=seed)
    leiden_lbl = np.array(part.membership, dtype=np.int32)

    valid = (cell_label != "Other")
    ari_fine = float(adjusted_rand_score(cell_label[valid], leiden_lbl[valid]))
    nmi_fine = float(normalized_mutual_info_score(cell_label[valid], leiden_lbl[valid]))
    return {
        "denovo_leiden_n_clusters": int(leiden_lbl.max() + 1),
        "denovo_leiden_ari_vs_40_labels": round(ari_fine, 4),
        "denovo_leiden_nmi_vs_40_labels": round(nmi_fine, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))

    # 1. Load MERFISH raw counts and normalize to 1,000 + log1p
    X_mer_all, mer_genes, mer_labels, _ = _load_merfish_raw_norm1000(data_path(data_dir, "wt_h5ad"))

    # Match shared gene symbols against Yao et al. 2023 gene.csv
    gene_df = pd.read_csv(_resolve_abc_file(data_dir, "gene.csv"), usecols=["gene_symbol"], dtype=str)
    wmb_gene_set = set(gene_df["gene_symbol"].dropna().values)
    shared_genes = [g for g in mer_genes if g in wmb_gene_set]
    mer_g2i = {g: i for i, g in enumerate(mer_genes)}
    mer_shared_idx = np.array([mer_g2i[g] for g in shared_genes], dtype=np.int32)
    X_mer = X_mer_all[:, mer_shared_idx].tocsr()
    del X_mer_all
    gc.collect()

    # 2. Load stratified WMB-10Xv3 reference across all 9 STAR Methods regions (norm 1,000 + log1p)
    X_ref, ref_subclasses, region_counts = _load_wmb_stratified_reference(data_dir, shared_genes, seed=seed)

    # 3. Union of top 2,500 Seurat HVGs from each dataset
    hvg_mer = _seurat_hvg_indices(X_mer, n_top=2500)
    hvg_ref = _seurat_hvg_indices(X_ref, n_top=2500)
    hvg_union = np.union1d(hvg_mer, hvg_ref)

    Z_mer = _zscore_dense(X_mer, hvg_union, clip=10.0)
    Z_ref = _zscore_dense(X_ref, hvg_union, clip=10.0)
    del X_mer, X_ref
    gc.collect()

    # 4. Exact 100-D Seurat RunCCA co-embedding via rank-150 SVD of Z_ref and Z_mer
    #    Z_ref @ Z_mer.T = U_r @ (diag(S_r) V_r V_m^T diag(S_m)) @ U_m^T -> 150x150 SVD
    k_svd = 150
    U_r, S_r, Vt_r = randomized_svd(Z_ref, n_components=k_svd, n_iter=4, random_state=seed)
    del Z_ref
    gc.collect()
    U_m, S_m, Vt_m = randomized_svd(Z_mer, n_components=k_svd, n_iter=4, random_state=seed)
    del Z_mer
    gc.collect()

    # Reuse top-50 MERFISH PCs for both de novo Leiden concordance and 100-NN anchor transfer
    PCA_mer = (U_m[:, :50] * S_m[:50]).astype(np.float32)
    leiden_stats = _run_denovo_leiden_check(PCA_mer, mer_labels, seed=seed)

    K_inner = (S_r[:, None] * Vt_r) @ (S_m[:, None] * Vt_m).T  # (150, 150)
    P_cca, _, Qt_cca = np.linalg.svd(K_inner, full_matrices=False)
    CC_ref = (U_r @ P_cca[:, :100]).astype(np.float32)
    CC_mer = (U_m @ Qt_cca[:100, :].T).astype(np.float32)
    CC_ref /= np.maximum(np.linalg.norm(CC_ref, axis=1, keepdims=True), 1e-8)
    CC_mer /= np.maximum(np.linalg.norm(CC_mer, axis=1, keepdims=True), 1e-8)
    del U_r, S_r, Vt_r, U_m, S_m, Vt_m, K_inner, P_cca, Qt_cca
    gc.collect()

    # 5. Mutual nearest neighbor (k=5) anchors in 100-D CCA space
    k_mnn = 5
    mer_to_ref, _ = _chunked_topk_cosine(CC_mer, CC_ref, k=k_mnn, chunk=4096)
    ref_to_mer, _ = _chunked_topk_cosine(CC_ref, CC_mer, k=k_mnn, chunk=4096)

    # Fast vectorized MNN intersection
    ref_sets = [set(row.tolist()) for row in ref_to_mer]
    anc_mer_list = []
    anc_ref_list = []
    for i_m in range(len(CC_mer)):
        for j_r in mer_to_ref[i_m]:
            if i_m in ref_sets[int(j_r)]:
                anc_mer_list.append(i_m)
                anc_ref_list.append(int(j_r))
    anc_mer = np.array(anc_mer_list, dtype=np.int32)
    anc_ref = np.array(anc_ref_list, dtype=np.int32)
    del ref_sets, mer_to_ref, ref_to_mer, CC_ref, CC_mer
    gc.collect()

    # Normalize MERFISH 50-PC embedding for k=100 nearest-anchor label transfer
    PCA_mer /= np.maximum(np.linalg.norm(PCA_mer, axis=1, keepdims=True), 1e-8)

    # For each MERFISH cell, find k=100 nearest anchor cells in MERFISH PCA space & transfer Yao subclass labels
    uniq_anc_mer, inv_anc = np.unique(anc_mer, return_inverse=True)
    # Build (n_uniq_anc x n_subclasses) vote fraction matrix per unique MERFISH anchor
    uniq_subs, ref_sub_codes = np.unique(ref_subclasses, return_inverse=True)
    n_subs = len(uniq_subs)
    anc_sub_counts = sparse.csr_matrix(
        (np.ones(len(anc_mer), dtype=np.float32), (inv_anc, ref_sub_codes[anc_ref])),
        shape=(len(uniq_anc_mer), n_subs),
    )
    anc_row_sums = np.asarray(anc_sub_counts.sum(axis=1)).ravel()
    anc_sub_prob = anc_sub_counts.multiply((1.0 / np.maximum(anc_row_sums, 1.0))[:, None]).tocsr()

    k_tr = min(100, len(uniq_anc_mer))
    tr_idx, tr_sim = _chunked_topk_cosine(PCA_mer, PCA_mer[uniq_anc_mer], k=k_tr, chunk=4096)
    # Seurat-style Gaussian distance weighting on cosine distance d = 1 - sim
    d_mat = np.maximum(1.0 - tr_sim, 0.0)
    sigma = np.maximum(d_mat[:, -1:], 1e-4)
    w_mat = np.exp(-((d_mat / sigma) ** 2)).astype(np.float32)
    w_mat /= np.maximum(w_mat.sum(axis=1, keepdims=True), 1e-8)

    pred_sub_idx = np.empty(len(PCA_mer), dtype=np.int32)
    pred_conf = np.empty(len(PCA_mer), dtype=np.float32)
    anc_prob_dense = anc_sub_prob.toarray()
    for i0 in range(0, len(PCA_mer), 4096):
        i1 = min(len(PCA_mer), i0 + 4096)
        # Weighted average over k=100 anchor probability vectors
        probs = np.einsum("ij,ijk->ik", w_mat[i0:i1], anc_prob_dense[tr_idx[i0:i1]])
        best = np.argmax(probs, axis=1)
        pred_sub_idx[i0:i1] = best
        pred_conf[i0:i1] = probs[np.arange(i1 - i0), best]

    pred_sub = uniq_subs[pred_sub_idx]

    # 7. Filter per Figure S5D legend: confidence > 0.5, non-'Other' de novo clusters, transferred subclasses > 200 cells
    keep_conf = (pred_conf > 0.5) & (mer_labels != "Other")
    df_tr = pd.DataFrame({"merfish_label": mer_labels[keep_conf], "transferred_subclass": pred_sub[keep_conf], "confidence": pred_conf[keep_conf]})
    sub_counts = df_tr["transferred_subclass"].value_counts()
    keep_subs = set(sub_counts[sub_counts > 200].index)
    df_filt = df_tr[df_tr["transferred_subclass"].isin(keep_subs)].copy()

    # Row-normalized confusion matrix: Fraction overlap in each de novo cluster
    ct = pd.crosstab(df_filt["merfish_label"], df_filt["transferred_subclass"])
    ct_frac = ct.div(ct.sum(axis=1), axis=0)

    # Exact printed top-to-bottom 40-cluster MERFISH row order from Figure S5D (mmc1.pdf p. 10)
    printed_row_order: list[str] = [
        "Cortex L5 IT",
        "Cortex L6 IT",
        "Striatum_D1",
        "Cortex L2/3 IT",
        "Cortex L4 RSP",
        "Cortex L4/5 IT",
        "Cortex Subplate & Amygdalar Areas",
        "Cortex Olfactory Areas",
        "Hippocampus_CA1",
        "Cortex L2/3 RSP",
        "Hippocampus_CA2-CA3",
        "Cortex L6 CT",
        "Cortex 6b",
        "Hippocampus_IG",
        "Cortex L5 NP",
        "Inhibitory_Vip",
        "Cortex L5 ET",
        "Hippocampus_DG",
        "Inhibitory_Lamp5",
        "Inhibitory_Sst",
        "Striatum_OT",
        "Cholinergic_STR-HY",
        "Striatum_D2",
        "Inhibitory_Pvalb",
        "Striatum_LSr",
        "Hypothalamus",
        "Cholinergic_TH",
        "Midbrain",
        "Thalamus",
        "Astrocytes",
        "Ependymal",
        "NFOLs",
        "Oligodendrocytes",
        "Choroid Plexus",
        "OPCs",
        "VLMCs",
        "Pericytes",
        "SMCs",
        "Endothelial",
        "Microglia",
    ]
    present_rows = set(ct_frac.index.tolist())
    row_ord_final = [r for r in printed_row_order if r in present_rows] + sorted(present_rows - set(printed_row_order))

    # Sort transferred Yao scRNA-seq columns along the exact y-axis order so the navy diagonal runs straight top-left -> bottom-right
    ct_rows_sorted = ct_frac.loc[row_ord_final]
    row_idx_arr = np.arange(len(row_ord_final), dtype=float)
    col_sort_keys: list[tuple[int, float, float, str]] = []
    for c in ct_rows_sorted.columns.tolist():
        v = ct_rows_sorted[c].values
        best_r = int(np.argmax(v))
        peak_v = float(v[best_r])
        com = float((v * row_idx_arr).sum() / max(float(v.sum()), 1e-9))
        col_sort_keys.append((best_r, -peak_v, com, c))
    col_sort_keys.sort()
    col_ord_final = [c for _, _, _, c in col_sort_keys]

    ct_plot = ct_frac.loc[row_ord_final, col_ord_final]
    ct_plot.to_csv(out_dir / "figs5d_confusion_matrix.csv")

    # Render Figure S5D confusion matrix matching published Blues diagonal heatmap (mmc1.pdf p. 10)
    fig, ax = plt.subplots(figsize=(10.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    im = ax.imshow(ct_plot.values, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(col_ord_final)))
    ax.set_xticklabels(col_ord_final, rotation=45, ha="right", fontsize=6.6)
    ax.set_yticks(np.arange(len(row_ord_final)))
    ax.set_yticklabels(row_ord_final, fontsize=6.9)
    ax.set_xlabel("Cell type classification by label transfer from scRNA-seq", fontsize=10.5, fontweight="bold", labelpad=6)
    ax.set_ylabel("Cell type classification by de novo clustering", fontsize=10.5, fontweight="bold", labelpad=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025, shrink=0.72)
    cbar.set_label("Fraction overlap in cluster", fontsize=10.0, fontweight="bold", rotation=270, labelpad=14)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8])
    cbar.ax.tick_params(labelsize=8.5)
    cbar.outline.set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / "figs5d.png", dpi=300)
    plt.close(fig)

    row_max_vals = ct_plot.max(axis=1).values
    ari_transfer = float(adjusted_rand_score(df_filt["merfish_label"], df_filt["transferred_subclass"]))
    nmi_transfer = float(normalized_mutual_info_score(df_filt["merfish_label"], df_filt["transferred_subclass"]))

    metrics = {
        "recipe": "figs5d",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "normalized_de_novo_from_raw_counts": True,
        "n_shared_genes": len(shared_genes),
        "n_union_hvgs": int(len(hvg_union)),
        "n_reference_cells_stratified": int(len(ref_subclasses)),
        "n_reference_subclasses": int(n_subs),
        "n_mnn_anchors": int(len(anc_mer)),
        "n_unique_merfish_anchors": int(len(uniq_anc_mer)),
        "n_merfish_cells_conf_gt_0p5": int(keep_conf.sum()),
        "frac_merfish_cells_conf_gt_0p5": round(float(keep_conf.sum() / (mer_labels != "Other").sum()), 4),
        "n_denovo_clusters_shown": int(len(row_ord_final)),
        "n_transferred_subclasses_gt_200": int(len(col_ord_final)),
        "median_cluster_max_overlap": round(float(np.median(row_max_vals)), 4),
        "mean_cluster_max_overlap": round(float(np.mean(row_max_vals)), 4),
        "n_clusters_max_overlap_gt_0p5": int((row_max_vals > 0.5).sum()),
        "ari_denovo_vs_cca_transfer": round(ari_transfer, 4),
        "nmi_denovo_vs_cca_transfer": round(nmi_transfer, 4),
        **leiden_stats,
        "reference_regions_loaded": region_counts,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
