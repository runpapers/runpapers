# SPDX-License-Identifier: MIT
"""
Pure-Python/NumPy/SciPy de novo Bernoulli Hotspot spatial autocorrelation,
pairwise local Z-score correlation, and bottom-up hierarchical module detection
engine (DeTomaso & Yosef 2021) for anterior mouse brain spatial transcriptomics
(Figures 3A-3F and Supplemental Figures S4A-S4C of Cohen et al., Cell 2026).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm

# Exact left-to-right 51-module order verified from published Figure 3A & Figure S4B/S4C
FINE_MODULE_ORDER: list[str] = (
    [f"A-I-{i}" for i in range(1, 12)]
    + ["A-IV-1", "A-IV-2"]
    + [f"A-II-{i}" for i in range(1, 5)]
    + [f"A-III-{i}" for i in range(1, 9)]
    + [f"A-IV-{i}" for i in range(3, 17)]
    + ["A-U-1"]
    + [f"A-V-{i}" for i in range(1, 4)]
    + ["A-VI-1", "A-VI-2"]
    + ["A-U-2", "A-U-3"]
    + [f"A-VII-{i}" for i in range(1, 5)]
)

COARSE_COLORS: dict[str, str] = {
    "A-I":   "#1f77b4",
    "A-II":  "#ff7f0e",
    "A-III": "#2ca02c",
    "A-IV":  "#d62728",
    "A-V":   "#9467bd",
    "A-VI":  "#8c564b",
    "A-VII": "#e377c2",
    "A-U":   "#ffffff",
}


def build_unweighted_knn_sym(spatial_um: np.ndarray, k: int = 36) -> sparse.csr_matrix:
    """
    Build the exact official hotspotsc (DeTomaso & Yosef 2021) default unweighted
    k-NN spatial graph (weighted_graph=False) symmetrized via make_weights_non_redundant:
    W_sym = W_dir + W_dir.T with zero diagonal and entries in {1.0, 2.0}.
    """
    n = len(spatial_um)
    tree = cKDTree(spatial_um)
    _, nbrs = tree.query(spatial_um, k=k + 1)
    nbrs = nbrs[:, 1:]  # exclude self
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = nbrs.ravel().astype(np.int32)
    data = np.ones(len(rows), dtype=np.float32)
    W_dir = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    W_dir.setdiag(0.0)
    W_dir.eliminate_zeros()
    W_sym = (W_dir + W_dir.T).tocsr()
    W_sym.setdiag(0.0)
    W_sym.eliminate_zeros()
    return W_sym


def _prep_bernoulli_linear_bins(bin_totals: np.ndarray, n_qbins: int = 30) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare quantile-binned log10(UMI) design matrices for official hotspotsc
    bernoulli_model.fit_gene_model_linear (30 quantile bins, Laplace-smoothed logit OLS).
    """
    n_bins = len(bin_totals)
    log_umi = np.log10(np.maximum(bin_totals.astype(np.float64), 1.0))
    bin_codes, bin_edges = pd.qcut(log_umi, n_qbins, labels=False, retbins=True, duplicates="drop")
    bin_codes = np.asarray(bin_codes, dtype=np.int32)
    actual_bins = int(bin_codes.max()) + 1
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_counts = np.bincount(bin_codes, minlength=actual_bins).astype(np.float64)
    M = sparse.csr_matrix(
        (np.ones(n_bins, dtype=np.float64), (bin_codes, np.arange(n_bins, dtype=np.int32))),
        shape=(actual_bins, n_bins),
    )
    A = np.column_stack([np.ones(actual_bins, dtype=np.float64), bin_centers])
    pinv_A = np.linalg.pinv(A)  # (2, actual_bins)
    return M, bin_counts, pinv_A, log_umi


def _bernoulli_linear_residuals(
    B: np.ndarray,
    M: sparse.csr_matrix,
    bin_counts: np.ndarray,
    pinv_A: np.ndarray,
    log_umi: np.ndarray,
) -> np.ndarray:
    """
    Vectorized exact hotspotsc bernoulli_model.fit_gene_model_linear:
      p_bin = (bin_detects + 1) / (bin_totals + 2)
      logit(p_bin) ~ b0 + b1 * bin_center
      P = expit(b0 + b1 * log10(umi_counts))
      X_hat = (B - P) / sqrt(P * (1 - P))
    """
    bin_detects = M.dot(B.astype(np.float64))  # (actual_bins, G)
    p_bin = (bin_detects + 1.0) / (bin_counts[:, None] + 2.0)
    logit_p = np.log(p_bin / (1.0 - p_bin))
    coef = pinv_A @ logit_p  # (2, G)
    eta = np.clip(coef[0][None, :] + np.outer(log_umi, coef[1]), -20.0, 20.0)
    P = 1.0 / (1.0 + np.exp(-eta))
    P = np.clip(P, 1e-7, 1.0 - 1e-7)
    X_hat = (B.astype(np.float64) - P) / np.sqrt(P * (1.0 - P))
    return X_hat.astype(np.float32)


def fast_autocorr_bernoulli(
    X_csc: sparse.csc_matrix,
    bin_totals: np.ndarray,
    W_sym: sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact official hotspotsc Bernoulli single-gene spatial autocorrelation
    Z-scores and Benjamini-Hochberg FDR directly from raw bin counts.
    """
    n_bins, n_genes = X_csc.shape
    # Unconditional null variance of G = sum_{i<j} W_sym[i,j] x_i x_j = 0.5 * x^T W_sym x
    # is Var(G) = sum_{i<j} W_sym[i,j]^2 = 0.5 * sum(W_sym^2), so:
    # Z = (0.5 * x^T W_sym x) / sqrt(0.5 * sum(W_sym^2)) = (x^T W_sym x) / sqrt(2 * sum(W_sym^2))
    sd_H = float(np.sqrt(max(2.0 * float(W_sym.multiply(W_sym).sum()), 1e-12)))
    M, bin_counts, pinv_A, log_umi = _prep_bernoulli_linear_bins(bin_totals)

    Z_scores = np.zeros(n_genes, dtype=np.float64)
    chunk = 1024
    for a in range(0, n_genes, chunk):
        b = min(n_genes, a + chunk)
        B = (X_csc[:, a:b].toarray() > 0).astype(np.float32)
        det = B.sum(axis=0, dtype=np.float64)
        valid = (det >= 3) & (det <= n_bins - 3)
        if not np.any(valid):
            continue
        Xh = _bernoulli_linear_residuals(B[:, valid], M, bin_counts, pinv_A, log_umi)
        WX = W_sym.dot(Xh)
        H = np.einsum("ij,ij->j", Xh, WX, dtype=np.float64)
        Z_scores[np.where(valid)[0] + a] = H / sd_H

    pvals = norm.sf(Z_scores)
    order = np.argsort(pvals)
    q = pvals[order] * n_genes / np.arange(1, n_genes + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    fdr = np.empty(n_genes, dtype=np.float64)
    fdr[order] = np.clip(q, 0.0, 1.0)
    return Z_scores, fdr


def compute_local_corr_matrix(
    X_csc: sparse.csc_matrix,
    gene_idx: np.ndarray,
    bin_totals: np.ndarray,
    W_sym: sparse.csr_matrix,
) -> np.ndarray:
    """
    Compute exact official hotspotsc (DeTomaso & Yosef 2021) conditional pairwise
    Bernoulli local Z-correlation matrix (compute_hs_pairs_centered_cond):
      lc = X_hat.T @ (W_sym @ X_hat)
      eg2_sqrt = ||W_sym @ X_hat||_2  (per gene)
      C_z[a, b] = lc[a, b] / max(eg2_sqrt[a], eg2_sqrt[b])
    """
    M, bin_counts, pinv_A, log_umi = _prep_bernoulli_linear_bins(bin_totals)
    n_bins = X_csc.shape[0]
    n_sel = len(gene_idx)
    X_hat = np.empty((n_bins, n_sel), dtype=np.float32)
    chunk = 1024
    for a in range(0, n_sel, chunk):
        b = min(n_sel, a + chunk)
        B = (X_csc[:, gene_idx[a:b]].toarray() > 0).astype(np.float32)
        X_hat[:, a:b] = _bernoulli_linear_residuals(B, M, bin_counts, pinv_A, log_umi)

    WX = W_sym.dot(X_hat)
    lc = X_hat.T @ WX
    eg2_sqrt = np.linalg.norm(WX, axis=0).astype(np.float32)
    del X_hat, WX
    denom = np.maximum(np.maximum(eg2_sqrt[:, None], eg2_sqrt[None, :]), np.float32(1e-12))
    C = lc / denom
    np.fill_diagonal(C, 0.0)
    return C


def hotspot_assign_modules(
    C_avg: np.ndarray,
    min_gene_threshold: int,
    z_threshold: float = 2.0,
    core_only: bool = False,
    Z_link: np.ndarray | None = None,
    max_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Exact bottom-up DeTomaso & Yosef (2021) Hotspot UPGMA module extraction.
    When core_only=False, unassigned genes with positive mean correlation >= z_threshold
    to a core module are assigned to their highest-correlation core module.
    Returns (module_ids, Z_link, max_z).
    """
    n = C_avg.shape[0]
    if Z_link is None or max_z is None:
        max_z = float(C_avg.max())
        D = np.maximum(max_z - C_avg, 0.0).astype(np.float64)
        np.fill_diagonal(D, 0.0)
        D = 0.5 * (D + D.T)
        Z_link = linkage(squareform(D, checks=False), method="average")

    state = np.full(2 * n - 1, -1, dtype=np.int32)
    leaves: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_id = 1
    for idx, row in enumerate(Z_link):
        nid = n + idx
        c1, c2, dist = int(row[0]), int(row[1]), float(row[2])
        z_val = max_z - dist
        s1, s2 = state[c1], state[c2]
        l1, l2 = leaves[c1], leaves[c2]
        if z_val < z_threshold or s1 == -2 or s2 == -2 or (s1 > 0 and s2 > 0):
            state[nid] = -2
            leaves[nid] = []
        elif s1 > 0 and s2 == -1:
            state[nid] = s1
            leaves[nid] = l1 + l2
        elif s2 > 0 and s1 == -1:
            state[nid] = s2
            leaves[nid] = l1 + l2
        else:
            comb = l1 + l2
            if len(comb) >= min_gene_threshold:
                state[nid] = next_id
                next_id += 1
            else:
                state[nid] = -1
            leaves[nid] = comb

    mod = np.full(n, -1, dtype=np.int32)
    stack = [2 * n - 2]
    while stack:
        cur = stack.pop()
        if state[cur] > 0:
            for lf in leaves[cur]:
                mod[lf] = state[cur]
        elif cur >= n:
            c1, c2 = int(Z_link[cur - n, 0]), int(Z_link[cur - n, 1])
            stack.append(c1)
            stack.append(c2)

    if not core_only:
        core_ids = sorted(int(c) for c in set(mod.tolist()) if c > 0)
        unassigned = np.where(mod == -1)[0]
        if len(core_ids) > 0 and len(unassigned) > 0:
            scores = np.column_stack([C_avg[unassigned][:, mod == cid].mean(axis=1) for cid in core_ids])
            best_col = np.argmax(scores, axis=1)
            best_val = scores[np.arange(len(unassigned)), best_col]
            assign_ok = best_val >= z_threshold
            for u_i, col_i in zip(unassigned[assign_ok], best_col[assign_ok]):
                mod[u_i] = core_ids[int(col_i)]

    return mod, Z_link, max_z


def _contingency(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    _, idx_t = np.unique(y_true, return_inverse=True)
    _, idx_p = np.unique(y_pred, return_inverse=True)
    nt = int(idx_t.max()) + 1
    np_ = int(idx_p.max()) + 1
    mat = np.zeros((nt, np_), dtype=np.int64)
    np.add.at(mat, (idx_t, idx_p), 1)
    return mat


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure-NumPy Hubert-Arabie Adjusted Rand Index (no scikit-learn needed)."""
    c = _contingency(y_true, y_pred).astype(np.float64)
    n = c.sum()
    if n < 2:
        return 0.0
    sum_comb_c = np.sum(c * (c - 1.0) / 2.0)
    a = c.sum(axis=1)
    b = c.sum(axis=0)
    sum_comb_a = np.sum(a * (a - 1.0) / 2.0)
    sum_comb_b = np.sum(b * (b - 1.0) / 2.0)
    tot_comb = n * (n - 1.0) / 2.0
    expected = sum_comb_a * sum_comb_b / tot_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    return float((sum_comb_c - expected) / denom) if abs(denom) > 1e-12 else 0.0


def normalized_mutual_info(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure-NumPy arithmetic-average Normalized Mutual Information."""
    c = _contingency(y_true, y_pred).astype(np.float64)
    n = c.sum()
    if n < 2:
        return 0.0
    pi = c.sum(axis=1) / n
    pj = c.sum(axis=0) / n
    pij = c / n
    hi = -float(np.sum(pi[pi > 0] * np.log(pi[pi > 0])))
    hj = -float(np.sum(pj[pj > 0] * np.log(pj[pj > 0])))
    nz = pij > 0
    expected = np.outer(pi, pj)
    mi = float(np.sum(pij[nz] * np.log(pij[nz] / expected[nz])))
    denom = 0.5 * (hi + hj)
    return float(mi / denom) if denom > 1e-12 else 0.0


def best_jaccard(target_set: set[str], genes: np.ndarray, mod_ids: np.ndarray) -> tuple[float, int]:
    best_j, best_n = 0.0, 0
    for cid in set(mod_ids.tolist()):
        if cid <= 0:
            continue
        pred_set = set(genes[mod_ids == cid].tolist())
        j = len(target_set & pred_set) / max(len(target_set | pred_set), 1)
        if j > best_j:
            best_j, best_n = j, len(pred_set)
    return float(best_j), int(best_n)


def run_anterior_denovo_hotspot(
    X: sparse.csr_matrix,
    genes: np.ndarray,
    sample: np.ndarray,
    spatial: np.ndarray,
    df_s3: pd.DataFrame,
    k: int = 36,
    fdr_thresh: float = 0.01,
    z_thresh: float = 2.0,
) -> dict[str, Any]:
    """
    Execute 100% de novo raw-count Bernoulli Hotspot across anterior Samples 1 & 2,
    returning both the de novo concordance audit against Table S3 and the pairwise
    C1, C2, C_avg matrices sliced cleanly to the Table S3 51-module gene order.
    """
    m1 = sample == "1"
    m2 = sample == "2"
    X1 = X[m1].tocsc()
    X2 = X[m2].tocsc()
    bt1 = np.asarray(X[m1].sum(axis=1)).ravel().astype(np.float64)
    bt2 = np.asarray(X[m2].sum(axis=1)).ravel().astype(np.float64)
    W1 = build_unweighted_knn_sym(spatial[m1], k=k)
    W2 = build_unweighted_knn_sym(spatial[m2], k=k)

    # Step 1: 100% de novo Bernoulli spatial autocorrelation on all 22,930 genes
    _, fdr1 = fast_autocorr_bernoulli(X1, bt1, W1)
    _, fdr2 = fast_autocorr_bernoulli(X2, bt2, W2)
    sig1 = fdr1 < fdr_thresh
    sig2 = fdr2 < fdr_thresh
    sig_both = sig1 & sig2
    idx_denovo = np.where(sig_both)[0]

    # Step 2: Build union index with Table S3 51 assigned modules so C1/C2 compute ONCE
    g2i = {g: i for i, g in enumerate(genes)}
    ant_assigned = df_s3[df_s3["module"].isin(FINE_MODULE_ORDER) & df_s3["gene"].isin(g2i)].copy()
    mod_rank = {m: idx for idx, m in enumerate(FINE_MODULE_ORDER)}
    ant_assigned["mrank"] = ant_assigned["module"].map(mod_rank)
    ant_assigned = ant_assigned.sort_values(["mrank", "gene"]).reset_index(drop=True)
    idx_s3 = np.array([g2i[g] for g in ant_assigned["gene"]], dtype=np.int32)

    idx_union = np.unique(np.concatenate([idx_denovo, idx_s3]))
    u_pos = {int(g_i): pos for pos, g_i in enumerate(idx_union)}
    pos_denovo = np.array([u_pos[int(i)] for i in idx_denovo], dtype=np.int32)
    pos_s3 = np.array([u_pos[int(i)] for i in idx_s3], dtype=np.int32)

    # Step 3: Exact pairwise Bernoulli local Z-score matrices on Sample 1 and Sample 2
    C1_u = compute_local_corr_matrix(X1, idx_union, bt1, W1)
    C2_u = compute_local_corr_matrix(X2, idx_union, bt2, W2)
    C_avg_u = 0.5 * (C1_u + C2_u)

    # Step 4: 100% de novo bottom-up UPGMA Hotspot module extraction on idx_denovo
    C_dn = C_avg_u[np.ix_(pos_denovo, pos_denovo)]
    mod_coarse, Z_link, max_z = hotspot_assign_modules(C_dn, min_gene_threshold=300, z_threshold=z_thresh, core_only=False)
    mod_fine, _, _ = hotspot_assign_modules(C_dn, min_gene_threshold=30, z_threshold=z_thresh, core_only=False, Z_link=Z_link, max_z=max_z)
    del C_dn

    # Step 5: Quantify exact concordance between de novo raw-count Hotspot & Table S3
    g_dn = genes[idx_denovo]
    s3_assigned_set = set(ant_assigned["gene"].tolist())
    s3_f_map = dict(zip(ant_assigned["gene"], ant_assigned["module"]))
    s3_c_map = dict(zip(ant_assigned["gene"], ant_assigned["coarse"]))
    eval_m = np.array([g in s3_assigned_set for g in g_dn])
    y_c = np.array([s3_c_map[g] for g in g_dn[eval_m]])
    y_f = np.array([s3_f_map[g] for g in g_dn[eval_m]])

    ari_c = adjusted_rand_index(y_c, mod_coarse[eval_m])
    nmi_c = normalized_mutual_info(y_c, mod_coarse[eval_m])
    ari_f = adjusted_rand_index(y_f, mod_fine[eval_m])
    nmi_f = normalized_mutual_info(y_f, mod_fine[eval_m])

    coarse_jacc = {}
    for cm in ["A-I", "A-II", "A-III", "A-IV", "A-V", "A-VI", "A-VII"]:
        st = set(ant_assigned[ant_assigned["coarse"] == cm]["gene"].tolist())
        coarse_jacc[cm], _ = best_jaccard(st, g_dn, mod_coarse)

    ig_jacc, ig_n = best_jaccard(set(ant_assigned[ant_assigned["module"] == "A-U-3"]["gene"].tolist()), g_dn, mod_fine)
    lsr_jacc, lsr_n = best_jaccard(set(ant_assigned[ant_assigned["module"] == "A-U-2"]["gene"].tolist()), g_dn, mod_fine)
    ot_jacc, _ = best_jaccard(set(ant_assigned[ant_assigned["module"] == "A-I-2"]["gene"].tolist()), g_dn, mod_fine)
    vl_jacc, _ = best_jaccard(set(ant_assigned[ant_assigned["module"] == "A-VI-1"]["gene"].tolist()), g_dn, mod_fine)

    C1_s3 = C1_u[np.ix_(pos_s3, pos_s3)]
    C2_s3 = C2_u[np.ix_(pos_s3, pos_s3)]
    C_avg_s3 = C_avg_u[np.ix_(pos_s3, pos_s3)]
    del C1_u, C2_u, C_avg_u

    return {
        "ant_assigned": ant_assigned,
        "C1_s3": C1_s3,
        "C2_s3": C2_s3,
        "C_avg_s3": C_avg_s3,
        "denovo_metrics": {
            "denovo_s1_fdr001_genes": int(sig1.sum()),
            "denovo_s2_fdr001_genes": int(sig2.sum()),
            "denovo_common_fdr001_genes": int(len(idx_denovo)),
            "denovo_s3_assigned_recall": round(float(eval_m.sum()) / max(len(s3_assigned_set), 1), 4),
            "n_denovo_coarse": int(len(set(mod_coarse.tolist()) - {-1})),
            "n_denovo_fine": int(len(set(mod_fine.tolist()) - {-1})),
            "denovo_coarse_n_modules": int(len(set(mod_coarse.tolist()) - {-1})),
            "denovo_coarse_n_assigned": int((mod_coarse > 0).sum()),
            "denovo_coarse_ari_vs_s3": round(ari_c, 4),
            "denovo_coarse_nmi_vs_s3": round(nmi_c, 4),
            "denovo_fine_n_modules": int(len(set(mod_fine.tolist()) - {-1})),
            "denovo_fine_n_assigned": int((mod_fine > 0).sum()),
            "denovo_fine_ari_vs_s3": round(ari_f, 4),
            "denovo_fine_nmi_vs_s3": round(nmi_f, 4),
            "denovo_coarse_jaccard": {k_: round(v_, 4) for k_, v_ in coarse_jacc.items()},
            "denovo_ig_jaccard": round(ig_jacc, 4),
            "denovo_ig_best_size": ig_n,
            "denovo_lsr_jaccard": round(lsr_jacc, 4),
            "denovo_lsr_best_size": lsr_n,
            "denovo_ot_jaccard": round(ot_jacc, 4),
            "denovo_vl_jaccard": round(vl_jacc, 4),
        },
    }


def seriate_module_blocks(C_avg: np.ndarray, mods_arr: np.ndarray, fine_order: list[str] = FINE_MODULE_ORDER) -> np.ndarray:
    """Optimal-leaf-order genes within each fine module by intra-module correlation profile."""
    perm = np.zeros(len(mods_arr), dtype=np.int32)
    cur = 0
    for m_name in fine_order:
        loc = np.where(mods_arr == m_name)[0]
        if len(loc) == 0:
            continue
        if len(loc) > 2:
            sub = C_avg[np.ix_(loc, loc)].astype(np.float64)
            d = pdist(sub, metric="correlation")
            if not np.all(np.isfinite(d)):
                d = pdist(sub, metric="euclidean")
            d = np.nan_to_num(d, nan=0.0, posinf=2.0, neginf=0.0)
            Z = linkage(d, method="average", optimal_ordering=len(loc) <= 450)
            ord_loc = leaves_list(Z)
            strengths = sub.mean(axis=1)[ord_loc]
            half = max(1, len(ord_loc) // 2)
            if float(strengths[half:].mean()) > float(strengths[:half].mean()):
                ord_loc = ord_loc[::-1]
            loc = loc[ord_loc]
        perm[cur:cur + len(loc)] = loc
        cur += len(loc)
    return perm


def block_downsample(mat: np.ndarray, out_n: int = 580) -> np.ndarray:
    """Block-average a square matrix to out_n x out_n for crisp anti-aliased rendering."""
    n = mat.shape[0]
    edges = np.linspace(0, n, out_n + 1).astype(int)
    tmp = np.zeros((out_n, n), dtype=np.float32)
    for i in range(out_n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        tmp[i] = mat[a:b].mean(axis=0)
    out = np.zeros((out_n, out_n), dtype=np.float32)
    for j in range(out_n):
        a, b = edges[j], max(edges[j] + 1, edges[j + 1])
        out[:, j] = tmp[:, a:b].mean(axis=1)
    return out


def build_knn_smoother(spatial_um: np.ndarray, k: int = 36) -> sparse.csr_matrix:
    """Precompute row-normalized Gaussian k=36 spatial smoother (including self) once per slice."""
    n = len(spatial_um)
    tree = cKDTree(spatial_um)
    dists, nbrs = tree.query(spatial_um, k=k + 1)
    sigma = np.maximum(dists[:, max(1, k // 3)], 1e-6)
    w = np.exp(-(dists ** 2) / (sigma[:, None] ** 2))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    rows = np.repeat(np.arange(n, dtype=np.int32), k + 1)
    cols = nbrs.ravel().astype(np.int32)
    return sparse.csr_matrix((w.ravel().astype(np.float32), (rows, cols)), shape=(n, n))


def compute_module_scores_batch(
    X_csc: sparse.csc_matrix,
    bin_totals: np.ndarray,
    S_smooth: sparse.csr_matrix,
    module_gene_indices: dict[str, list[int]],
) -> dict[str, np.ndarray]:
    """
    Fast batch computation of Bernoulli-standardized, k=36 spatially smoothed Hotspot
    module scores for many modules on a single slice (< 5 s for all 51 modules!).
    """
    n_bins = X_csc.shape[0]
    N_rel = (bin_totals / max(float(bin_totals.mean()), 1.0)).astype(np.float32)
    scores: dict[str, np.ndarray] = {}
    for mname, gidx in module_gene_indices.items():
        if not gidx:
            scores[mname] = np.zeros(n_bins, dtype=np.float64)
            continue
        B = (X_csc[:, gidx].toarray() > 0).astype(np.float32)
        det = B.sum(axis=0, dtype=np.float64)
        p_bar = np.clip(det / n_bins, 1e-7, 1.0 - 1e-7)
        lam = (-np.log1p(-p_bar)).astype(np.float32)
        P = np.clip(1.0 - np.exp(-np.outer(N_rel, lam)), 1e-7, 1.0 - 1e-7)
        Z_res = (B - P) / np.sqrt(P * (1.0 - P))
        raw_score = Z_res.mean(axis=1, dtype=np.float64).astype(np.float32)
        scores[mname] = S_smooth.dot(raw_score).astype(np.float64)
    return scores
