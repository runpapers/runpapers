"""Shared combinatorial TF prediction helpers combining Table S6A-S6D with Cao et al. S3 Loom CelliD cross-validation.

Loads published double-TF (365 clusters, 66,430 pairs; Table S6A-S6B) and triple-TF (151 clusters,
562,475 combinations; Table S6C-S6D) scores from 1-s2.0-S0092867422014702-mmc7.xlsx alongside
GSE217460_210322_TFAtlas_differentiated.h5ad.gz (28,825 cells x 4,806 HVGs), Cao et al. 2020
cell-type-specific TF annotations (GSE156793_S8_DE_gene_cells.csv.gz), and an independent de novo
stratified CelliD::RunMCA + RunCellHGT cross-validation on GSE156793_S3_gene_count.loom.gz.
"""

from __future__ import annotations

import gzip
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import openpyxl
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import hypergeom, spearmanr


def load_table_s6_clusters(
    data_dir: Path, sheet_name: str
) -> tuple[dict[str, int], dict[int, set[str]], dict[int, list[str]], dict[str, list[int]], int, int]:
    """Load 1-based Table S6A (365 clusters) or Table S6C (151 clusters) ORF-to-cluster assignments."""
    mmc7 = data_dir / "1-s2.0-S0092867422014702-mmc7.xlsx"
    df = pd.read_excel(mmc7, sheet_name=sheet_name)
    orf_to_cl: dict[str, int] = {}
    cl_to_genes: dict[int, set[str]] = defaultdict(set)
    cl_to_orfs: dict[int, list[str]] = defaultdict(list)
    gene_to_cls: dict[str, set[int]] = defaultdict(set)
    for _, row in df.iterrows():
        orf = str(row["TF ORF"]).strip()
        cl = int(row["Cluster"])
        orf_to_cl[orf] = cl
        g = orf.split("-", 1)[1].strip() if "-" in orf else orf
        cl_to_genes[cl].add(g)
        cl_to_orfs[cl].append(orf)
        gene_to_cls[g].add(cl)
    g2cl_sorted = {g: sorted(cs) for g, cs in gene_to_cls.items()}
    return orf_to_cl, dict(cl_to_genes), dict(cl_to_orfs), g2cl_sorted, len(orf_to_cl), len(cl_to_genes)


def load_table_s6_scores(
    data_dir: Path, sheet_name: str, target_cts: list[str]
) -> dict[str, list[tuple[tuple[int, ...], float]]]:
    """Load top exported cluster-combination scores from Table S6B (top 10%) or Table S6D (top 1%)."""
    mmc7 = data_dir / "1-s2.0-S0092867422014702-mmc7.xlsx"
    wb = openpyxl.load_workbook(mmc7, read_only=True)
    ws = wb[sheet_name]
    it = ws.iter_rows(values_only=True)
    r0 = next(it)
    next(it)  # header row ("Clusters", "Score")
    ct_cols = {str(r0[i]).strip(): i for i in range(0, len(r0), 2) if r0[i] is not None}
    out: dict[str, list[tuple[tuple[int, ...], float]]] = {ct: [] for ct in target_cts}
    for row in it:
        for ct in target_cts:
            col = ct_cols[ct]
            if col + 1 < len(row) and row[col] is not None and row[col + 1] is not None:
                tup = tuple(sorted(int(x) for x in str(row[col]).split(";")))
                out[ct].append((tup, float(row[col + 1])))
    wb.close()
    return out


def compute_s6_level_ranges(
    rows: list[tuple[tuple[int, ...], float]], n_total_combos: int
) -> list[dict[str, float | int]]:
    """Compute exact discrete score levels and [percentile_lo, percentile_hi] over n_total_combos."""
    cnt = Counter(round(sc, 6) for _, sc in rows)
    levels_desc = sorted(cnt.keys(), reverse=True)
    cum = 0
    out = []
    for lv in levels_desc:
        c = cnt[lv]
        p_hi = 100.0 * (n_total_combos - cum) / float(n_total_combos)
        cum += c
        p_lo = 100.0 * (n_total_combos - cum) / float(n_total_combos)
        out.append(
            {
                "score": float(lv),
                "count": int(c),
                "percentile_lo": float(p_lo),
                "percentile_hi": float(p_hi),
            }
        )
    return out


def load_tf_atlas_differentiated(
    data_dir: Path, out_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load per-TF mean HVG expression, Harmony PCA, cell counts, TF names, and 4,806 HVGs."""
    src = data_dir / "GSE217460_210322_TFAtlas_differentiated.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "tfatlas_diff.h5ad"
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        adata = ad.read_h5ad(tmp, backed="r")
        tfs = adata.obs["TF"].astype(str).values
        hvgs = adata.var_names.astype(str).tolist()
        X_mat = np.asarray(adata.X[:], dtype=np.float32)
        pca_h = np.asarray(adata.obsm["X_pca_harmony"][:], dtype=np.float64)
        adata.file.close()

    unique_tfs = sorted(set(tfs))
    tf_to_i = {t: i for i, t in enumerate(unique_tfs)}
    idx = np.array([tf_to_i[t] for t in tfs], dtype=np.int64)
    cnts = np.bincount(idx)

    sums_X = np.zeros((len(unique_tfs), X_mat.shape[1]), dtype=np.float64)
    np.add.at(sums_X, idx, X_mat)
    means_X = (sums_X / cnts[:, None]).astype(np.float32)

    sums_pca = np.zeros((len(unique_tfs), pca_h.shape[1]), dtype=np.float64)
    np.add.at(sums_pca, idx, pca_h)
    means_pca = sums_pca / cnts[:, None]
    return means_X, means_pca, cnts, unique_tfs, hvgs


def build_s6_cluster_profiles(
    means_X: np.ndarray,
    cnts: np.ndarray,
    unique_tfs: list[str],
    orf_to_cl: dict[str, int],
    n_clusters: int,
    eb_prior_cells: float = 2.0,
) -> tuple[np.ndarray, list[set[str]]]:
    """Compute cell-weighted cluster mean HVG profiles on exact 1-based Table S6A/S6C clusters."""
    cl_prof = np.zeros((n_clusters, means_X.shape[1]), dtype=np.float32)
    cl_genes: list[set[str]] = [set() for _ in range(n_clusters)]
    cl_w = np.zeros(n_clusters, dtype=np.float64)
    for ti, orf in enumerate(unique_tfs):
        if orf not in orf_to_cl:
            continue
        ci = orf_to_cl[orf] - 1
        w = float(cnts[ti])
        cl_prof[ci] += (means_X[ti] * w).astype(np.float32)
        cl_w[ci] += w
        g = orf.split("-", 1)[1].strip() if "-" in orf else orf
        cl_genes[ci].add(g)
    for ci in range(n_clusters):
        if cl_w[ci] > 0:
            shrink = (cl_w[ci] / (cl_w[ci] + eb_prior_cells)) if eb_prior_cells > 0.0 else 1.0
            cl_prof[ci] = (cl_prof[ci] / cl_w[ci] * shrink).astype(np.float32)
    return cl_prof, cl_genes


def ward_cluster_orfs(
    means_pca: np.ndarray,
    means_X: np.ndarray,
    cnts: np.ndarray,
    unique_tfs: list[str],
    n_clusters: int,
    eb_prior_cells: float = 2.0,
) -> tuple[np.ndarray, list[set[str]], list[dict[str, int]], dict[str, list[int]], np.ndarray]:
    """Ward hierarchical clustering using (1 - Pearson r) on Harmony PCA TF mean profiles."""
    Z = linkage(pdist(means_pca, metric="correlation"), method="ward")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1

    cl_prof = np.zeros((n_clusters, means_X.shape[1]), dtype=np.float32)
    cl_genes: list[set[str]] = [set() for _ in range(n_clusters)]
    cl_gene_cnts: list[dict[str, int]] = [{} for _ in range(n_clusters)]
    gene_to_clusters: dict[str, set[int]] = {}
    for ci in range(n_clusters):
        m = labels == ci
        w = cnts[m].astype(np.float64)
        n_c = float(w.sum())
        shrink = (n_c / (n_c + eb_prior_cells)) if eb_prior_cells > 0.0 else 1.0
        cl_prof[ci] = (((means_X[m] * w[:, None]).sum(axis=0) / n_c) * shrink).astype(np.float32)
        for ti in np.where(m)[0]:
            orf = unique_tfs[ti]
            g = orf.split("-", 1)[1].strip() if "-" in orf else orf
            cl_genes[ci].add(g)
            cl_gene_cnts[ci][g] = cl_gene_cnts[ci].get(g, 0) + int(cnts[ti])
            gene_to_clusters.setdefault(g, set()).add(ci)

    g2cl_sorted = {g: sorted(cs) for g, cs in gene_to_clusters.items()}
    return cl_prof, cl_genes, cl_gene_cnts, g2cl_sorted, labels


def run_mca_exact(X: np.ndarray, nmcs: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CelliD::RunMCA (MCAStep1 + SVD + MCAStep2) on (G, N) log-normalized expression matrix."""
    X = np.asarray(X, dtype=np.float32)
    rmin = X.min(axis=1)
    rmax = X.max(axis=1)
    rng = rmax - rmin
    valid = rng > 1e-8
    Xv = X[valid]
    X_pos = (Xv - rmin[valid][:, None]) / rng[valid][:, None]
    G, N = X_pos.shape
    mean_g = X_pos.mean(axis=1, dtype=np.float64)
    ok2 = (mean_g > 1e-12) & (mean_g < 1.0 - 1e-12)
    if not np.all(ok2):
        idx_v = np.where(valid)[0]
        valid[idx_v[~ok2]] = False
        X_pos = X_pos[ok2]
        mean_g = mean_g[ok2]
        G, N = X_pos.shape

    scale = 1.0 / np.sqrt(float(N) * float(G) * mean_g * (1.0 - mean_g))
    blk = 4096
    rng_svd = np.random.default_rng(seed)
    q_dim = min(nmcs + 20, G - 1, N - 1)
    Q, _ = np.linalg.qr(rng_svd.standard_normal((G, q_dim), dtype=np.float32))
    scale32 = scale.astype(np.float32)
    mean32 = mean_g.astype(np.float32)

    def matmul_AT(W: np.ndarray) -> np.ndarray:
        Ws = W * scale32[:, None]
        mproj = mean32 @ Ws
        out = np.empty((N, W.shape[1]), dtype=np.float32)
        for st in range(0, N, blk):
            out[st : st + blk] = X_pos[:, st : st + blk].T @ Ws - mproj[None, :]
        return out

    def matmul_A(Z_in: np.ndarray) -> np.ndarray:
        zsum = Z_in.sum(axis=0, dtype=np.float64).astype(np.float32)
        out = np.zeros((G, Z_in.shape[1]), dtype=np.float32)
        for st in range(0, N, blk):
            out += X_pos[:, st : st + blk] @ Z_in[st : st + blk]
        out -= np.outer(mean32, zsum)
        out *= scale32[:, None]
        return out

    for _ in range(7):
        Q, _ = np.linalg.qr(matmul_A(matmul_AT(Q)))
    B_small = matmul_AT(Q).T.astype(np.float64)
    Ub, svals_all, _ = np.linalg.svd(B_small, full_matrices=False)
    U = Q.astype(np.float64) @ Ub[:, :nmcs]
    svals = np.maximum(svals_all[:nmcs], 1e-15)

    Us = (U * scale[:, None]).astype(np.float32)
    mproj = (mean_g @ (U * scale[:, None])).astype(np.float64)
    V = np.empty((N, nmcs), dtype=np.float64)
    for st in range(0, N, blk):
        V[st : st + blk] = (X_pos[:, st : st + blk].T @ Us).astype(np.float64) - mproj[None, :]
    V /= svals[None, :]

    sqrt_N = np.sqrt(float(N))
    cells_coords = sqrt_N * V
    XV = np.zeros((G, nmcs), dtype=np.float64)
    Vf32 = V.astype(np.float32)
    for st in range(0, N, blk):
        XV += (X_pos[:, st : st + blk] @ Vf32[st : st + blk]).astype(np.float64)
    feats_coords = XV / (mean_g[:, None] * sqrt_N)
    return cells_coords, feats_coords, valid


def load_cao2020_signatures_and_spec_tfs(
    data_dir: Path,
    out_dir: Path,
    hvg_names: list[str],
    tf_genes_all: set[str],
    target_cts: list[str],
    n_features: int = 200,
    max_cells_per_ct: int = 400,
    min_nnz: int = 3,
    max_spec_tfs: int = 100,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, set[str]], dict[str, dict[str, float]], dict[str, int]]:
    """Extract stratified CelliD::RunMCA signatures from Cao S3 Loom and specific TFs from Cao S8."""
    loom_gz = data_dir / "GSE156793_S3_gene_count.loom.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        loom_path = Path(td) / "cao_s3.loom"
        with gzip.open(loom_gz, "rb") as fin, open(loom_path, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=32 * 1024 * 1024)

        with h5py.File(loom_path, "r") as f:
            ct_all = np.array(
                [x.decode() if isinstance(x, bytes) else str(x) for x in f["col_attrs"]["Main_cluster_name"][:]]
            )
            gene_names = np.array(
                [x.decode() if isinstance(x, bytes) else str(x) for x in f["row_attrs"]["gene_short_name"][:]]
            )
            mat = f["matrix"]
            _, n_cells_loom = mat.shape
            _, chunk_c = mat.chunks

            cts = sorted(set(ct_all))
            ct_to_id = {c: i for i, c in enumerate(cts)}
            ct_ids = np.array([ct_to_id[c] for c in ct_all], dtype=np.int16)

            rng = np.random.default_rng(seed)
            sel_chunks: set[int] = set()
            sel_list: list[np.ndarray] = []
            for cid in range(len(cts)):
                pos = np.where(ct_ids == cid)[0]
                if len(pos) <= max_cells_per_ct:
                    sel_list.append(pos)
                    sel_chunks.update(int(x) for x in np.unique(pos // chunk_c))
                else:
                    chs, inv, cnts_ch = np.unique(pos // chunk_c, return_inverse=True, return_counts=True)
                    good = np.where(cnts_ch >= 2)[0]
                    if len(good) >= 10 and cnts_ch[good].sum() >= max_cells_per_ct:
                        avg_c = float(cnts_ch[good].mean())
                        n_ch_need = min(len(good), max(12, int(np.ceil(max_cells_per_ct / max(avg_c, 1.0) * 1.4))))
                        pick_idx = good[np.linspace(0, len(good) - 1, n_ch_need, dtype=int)]
                    else:
                        perm = rng.permutation(len(chs))
                        pick_idx = perm[np.argsort(-cnts_ch[perm], kind="mergesort")]
                    picked = []
                    for oi in pick_idx:
                        ch = int(chs[oi])
                        picked.extend(pos[inv == oi].tolist())
                        sel_chunks.add(ch)
                        if len(picked) >= max_cells_per_ct:
                            break
                    if len(picked) < max_cells_per_ct:
                        rem = np.setdiff1d(np.arange(len(chs)), pick_idx)
                        rem_ord = rem[np.argsort(-cnts_ch[rem])]
                        for oi in rem_ord:
                            ch = int(chs[oi])
                            picked.extend(pos[inv == oi].tolist())
                            sel_chunks.add(ch)
                            if len(picked) >= max_cells_per_ct:
                                break
                    sel_list.append(np.array(picked[:max_cells_per_ct], dtype=np.int64))

            sel_cells = np.sort(np.unique(np.concatenate(sel_list)))
            runs: list[list[int]] = []
            for ch in sorted(sel_chunks):
                if runs and ch == runs[-1][1] + 1:
                    runs[-1][1] = ch
                else:
                    runs.append([ch, ch])

            seen_g: set[str] = set()
            keep_g: list[int] = []
            for gi, gn in enumerate(gene_names):
                if gn and gn not in seen_g:
                    seen_g.add(gn)
                    keep_g.append(gi)
            keep_g_arr = np.array(keep_g, dtype=np.int32)

            X_cao = np.empty((len(keep_g_arr), len(sel_cells)), dtype=np.float32)
            out_pos = 0
            out_ct: list[str] = []
            for c0_ch, c1_ch in runs:
                c0 = c0_ch * chunk_c
                c1 = min((c1_ch + 1) * chunk_c, n_cells_loom)
                lo = int(np.searchsorted(sel_cells, c0, side="left"))
                hi = int(np.searchsorted(sel_cells, c1, side="left"))
                if lo == hi:
                    continue
                rel = sel_cells[lo:hi] - c0
                sub = mat[:, c0:c1][:, rel][keep_g_arr, :]
                lib = np.maximum(sub.sum(axis=0, keepdims=True), 1.0)
                X_cao[:, out_pos : out_pos + len(rel)] = np.log1p(sub / lib * 1e4)
                out_ct.extend(ct_all[sel_cells[lo:hi]].tolist())
                out_pos += len(rel)
            cao_genes = gene_names[keep_g_arr]
            cao_cts = np.array(out_ct)

    nnz_mask = (X_cao > 0).sum(axis=1) >= min_nnz
    cao_c, cao_f, cao_valid = run_mca_exact(X_cao[nnz_mask], nmcs=50, seed=seed)
    cao_genes_v = cao_genes[nnz_mask][cao_valid]
    del X_cao

    hvg_to_idx = {g: i for i, g in enumerate(hvg_names)}
    F_norm2 = np.sum(cao_f * cao_f, axis=1)
    signatures: dict[str, np.ndarray] = {}
    sig_sizes: dict[str, int] = {}
    for ct in target_cts:
        cent = cao_c[cao_cts == ct].mean(axis=0)
        d2 = F_norm2 - 2.0 * (cao_f @ cent)
        top_genes = cao_genes_v[np.argsort(d2)[:n_features]].tolist()
        hvg_idxs = sorted({hvg_to_idx[g] for g in top_genes if g in hvg_to_idx})
        signatures[ct] = np.array(hvg_idxs, dtype=np.int32)
        sig_sizes[ct] = len(hvg_idxs)

    df_s8 = pd.read_csv(data_dir / "GSE156793_S8_DE_gene_cells.csv.gz")
    df_s8["gene_short_name"] = df_s8["gene_short_name"].astype(str).str.strip().str.strip("'\"")
    s8_tfs = df_s8[(df_s8["qval"] < 0.05) & (df_s8["gene_short_name"].isin(tf_genes_all))]

    ct_spec_tfs: dict[str, set[str]] = {}
    ct_spec_fc: dict[str, dict[str, float]] = {}
    for ct in target_cts:
        sub = (
            s8_tfs[s8_tfs["max.cluster"] == ct]
            .sort_values("fold.change", ascending=False)
            .drop_duplicates("gene_short_name")
            .head(max_spec_tfs)
        )
        names = sub["gene_short_name"].tolist()
        fcs = sub["fold.change"].astype(float).tolist()
        ct_spec_tfs[ct] = set(names)
        ct_spec_fc[ct] = dict(zip(names, fcs))

    return signatures, ct_spec_tfs, ct_spec_fc, sig_sizes


def hgt_score(k: int, n_univ: int, n_sig: int, n_top: int = 200) -> float:
    """Exact CelliD::RunCellHGT score: -log10(P(X >= k)) with p.adjust=FALSE."""
    if k <= 0 or n_sig <= 0:
        return 0.0
    p = float(hypergeom.sf(k - 1, n_univ, n_sig, n_top))
    return float(-np.log10(max(p, 1e-300)))


def score_double_combinations(
    cl_prof: np.ndarray,
    cl_genes: list[set[str]],
    signatures: dict[str, np.ndarray],
    ct_spec_tfs: dict[str, set[str]],
    target_cts: list[str],
    n_top: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score all C(n_cl, 2) double combinations against target_cts CelliD signatures."""
    n_cl, n_genes = cl_prof.shape
    pairs_i, pairs_j = np.triu_indices(n_cl, k=1)
    n_pairs = len(pairs_i)
    n_ct = len(target_cts)

    sig_mat = np.zeros((n_genes, n_ct), dtype=np.int8)
    for j, ct in enumerate(target_cts):
        if len(signatures[ct]) > 0:
            sig_mat[signatures[ct], j] = 1
    sig_mean_mat = sig_mat.astype(np.float32) / np.maximum(sig_mat.sum(axis=0, keepdims=True), 1.0)

    overlaps = np.zeros((n_pairs, n_ct), dtype=np.int16)
    tie_expr = np.zeros((n_pairs, n_ct), dtype=np.float32)
    chunk = 4096
    for s in range(0, n_pairs, chunk):
        e = min(s + chunk, n_pairs)
        comb = 0.5 * (cl_prof[pairs_i[s:e]] + cl_prof[pairs_j[s:e]])
        top_idx = np.argpartition(comb, n_genes - n_top, axis=1)[:, -n_top:]
        overlaps[s:e] = sig_mat[top_idx].sum(axis=1)
        tie_expr[s:e] = comb @ sig_mean_mat

    cl_has_spec = np.zeros((n_cl, n_ct), dtype=bool)
    for ci, gs in enumerate(cl_genes):
        for j, ct in enumerate(target_cts):
            if gs & ct_spec_tfs[ct]:
                cl_has_spec[ci, j] = True
    has_spec = cl_has_spec[pairs_i] | cl_has_spec[pairs_j]
    return pairs_i, pairs_j, overlaps, tie_expr, has_spec


def score_triple_combinations(
    cl_prof: np.ndarray,
    cl_genes: list[set[str]],
    signatures: dict[str, np.ndarray],
    ct_spec_tfs: dict[str, set[str]],
    target_cts: list[str],
    n_top: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score all C(n_cl, 3) triple combinations against target_cts CelliD signatures."""
    n_cl, n_genes = cl_prof.shape
    n_ct = len(target_cts)

    triples = np.array(
        [(i, j, k) for i in range(n_cl) for j in range(i + 1, n_cl) for k in range(j + 1, n_cl)],
        dtype=np.int16,
    )
    n_triples = len(triples)

    sig_mat = np.zeros((n_genes, n_ct), dtype=np.int8)
    for j, ct in enumerate(target_cts):
        if len(signatures[ct]) > 0:
            sig_mat[signatures[ct], j] = 1
    sig_mean_mat = sig_mat.astype(np.float32) / np.maximum(sig_mat.sum(axis=0, keepdims=True), 1.0)

    overlaps = np.zeros((n_triples, n_ct), dtype=np.int16)
    tie_expr = np.zeros((n_triples, n_ct), dtype=np.float32)
    chunk = 16384
    for s in range(0, n_triples, chunk):
        e = min(s + chunk, n_triples)
        ti = triples[s:e]
        comb = (cl_prof[ti[:, 0]] + cl_prof[ti[:, 1]] + cl_prof[ti[:, 2]]) / 3.0
        top_idx = np.argpartition(comb, n_genes - n_top, axis=1)[:, -n_top:]
        overlaps[s:e] = sig_mat[top_idx].sum(axis=1)
        tie_expr[s:e] = comb @ sig_mean_mat

    cl_has_spec = np.zeros((n_cl, n_ct), dtype=bool)
    for ci, gs in enumerate(cl_genes):
        for j, ct in enumerate(target_cts):
            if gs & ct_spec_tfs[ct]:
                cl_has_spec[ci, j] = True
    has_spec = cl_has_spec[triples[:, 0]] | cl_has_spec[triples[:, 1]] | cl_has_spec[triples[:, 2]]
    return triples, overlaps, tie_expr, has_spec


def double_s3_spearman_vs_s6b(
    s6b_rows: list[tuple[tuple[int, ...], float]],
    overlaps_col: np.ndarray,
    n_cl: int,
) -> float:
    """Independent Spearman correlation between de novo S3 Loom CelliD overlaps and Table S6B scores."""
    pub_vals = []
    denovo_vals = []
    for (a1, b1), psc in s6b_rows:
        a, b = a1 - 1, b1 - 1
        pidx = a * n_cl - a * (a + 1) // 2 + (b - a - 1)
        pub_vals.append(psc)
        denovo_vals.append(int(overlaps_col[pidx]))
    rho, _ = spearmanr(pub_vals, denovo_vals)
    return float(rho) if np.isfinite(rho) else 0.0
