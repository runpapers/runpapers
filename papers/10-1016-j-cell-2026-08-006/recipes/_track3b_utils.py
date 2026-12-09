"""Shared clean-room MIT utilities for Visium HD spatial transcriptomics deconvolution, clustering, and ROI recipes."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import openpyxl
import pandas as pd
from scipy import ndimage, sparse
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import gammaln

from _rds_reader import load_seurat_v5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def get_env_paths() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "42"))
    return data_dir, out_dir, seed


def write_outputs(
    out_dir: Path,
    recipe_id: str,
    panel: str,
    script_path: Path,
    helper_paths: Iterable[Path],
    metrics: dict,
    elapsed_s: float,
    figures: list[str],
) -> None:
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    code_hashes: dict[str, str] = {}
    script_sha = sha256_file(script_path)
    code_hashes[f"recipes/{script_path.name}"] = script_sha
    for hp in helper_paths:
        code_hashes[f"recipes/{hp.name}"] = sha256_file(hp)
    res = {
        "recipe": recipe_id,
        "panel": panel,
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(float(elapsed_s), 2),
        "peak_rss_mb": peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": figures,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


def load_score_gene_sets(xlsx_path: Path) -> dict[str, list[str]]:
    """Read openxlsx-generated score_gene_sets.xlsx ('genes' sheet) safely via reset_dimensions()."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["genes"]
    ws.reset_dimensions()
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    name_i = hdr.index("name")
    gene_i = hdr.index("gene")
    gene_sets: dict[str, list[str]] = {}
    for row in rows[1:]:
        if row is None or len(row) <= max(name_i, gene_i):
            continue
        nm = str(row[name_i]).strip() if row[name_i] is not None else ""
        gn = str(row[gene_i]).strip() if row[gene_i] is not None else ""
        if nm and gn and gn.lower() != "nan":
            gene_sets.setdefault(nm, []).append(gn)
    return {k: list(dict.fromkeys(v)) for k, v in gene_sets.items()}


def load_data_s3_markers(
    mmc4_path: Path,
    sheet_name: str,
    lfc_min: float = 2.0,
    fdr_max: float = 0.05,
) -> list[str]:
    """Load upregulated marker genes (DESeq2_log2FC > lfc_min & DESeq2_FDR < fdr_max) from Data S3."""
    wb = openpyxl.load_workbook(mmc4_path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    gi = hdr.index("gene")
    li = hdr.index("DESeq2_log2FC")
    fi = hdr.index("DESeq2_FDR")
    genes: list[str] = []
    for row in rows[1:]:
        if row is None or len(row) <= max(gi, li, fi):
            continue
        g, lfc, fdr = row[gi], row[li], row[fi]
        if g is None or lfc is None or fdr is None:
            continue
        try:
            if float(lfc) > lfc_min and float(fdr) < fdr_max:
                genes.append(str(g).strip())
        except (TypeError, ValueError):
            continue
    return list(dict.fromkeys(genes))


def load_visium_hd_h5ad(path: Path) -> tuple[sparse.csc_matrix, pd.DataFrame, np.ndarray]:
    """Load 8-um Visium HD .h5ad filtered to in_tissue == 1 & nCount > 25, returning CSC (spots x genes)."""
    with h5py.File(path, "r") as f:
        obs_names = f["obs"]["_index"][:].astype(str)
        in_tissue = f["obs"]["in_tissue"][:]
        if in_tissue.dtype.kind in ("S", "U", "O"):
            in_mask = np.isin(in_tissue.astype(str), ["1", "True", "true"])
        else:
            in_mask = in_tissue.astype(int) == 1
        array_row = f["obs"]["array_row"][:].astype(np.int32)
        array_col = f["obs"]["array_col"][:].astype(np.int32)
        var_names = f["var"]["_index"][:].astype(str)
        Xg = f["X"]
        X = sparse.csr_matrix(
            (Xg["data"][:], Xg["indices"][:], Xg["indptr"][:]),
            shape=tuple(Xg.attrs["shape"]),
        )
    n_umi = np.asarray(X.sum(axis=1)).ravel()
    keep = in_mask & (n_umi > 25)
    X_csc = X[keep].tocsc()
    obs = pd.DataFrame({
        "barcode": obs_names[keep],
        "x": array_row[keep],
        "y": array_col[keep],
        "nUMI": n_umi[keep],
    })
    return X_csc, obs, var_names


def compute_spatial_score(
    X_csc: sparse.csc_matrix,
    var_names: np.ndarray,
    gene_list: list[str],
) -> tuple[np.ndarray, int]:
    """Compute mean(log1p(counts[found_genes])) per Visium HD bin (found-only denominator)."""
    gmap = {g: i for i, g in enumerate(var_names)}
    found = [gmap[g] for g in gene_list if g in gmap]
    sub = X_csc[:, found].copy()
    sub.data = np.log1p(sub.data)
    return np.asarray(sub.sum(axis=1)).ravel().astype(np.float32) / max(float(len(found)), 1.0), len(found)


def get_spatial_gene_log1p(X_csc: sparse.csc_matrix, var_names: np.ndarray, gene: str) -> np.ndarray:
    idx = np.where(var_names == gene)[0]
    if len(idx) == 0:
        return np.zeros(X_csc.shape[0], dtype=np.float32)
    vec = np.asarray(X_csc[:, idx[0]].todense()).ravel().astype(np.float32)
    return np.log1p(vec)


def make_roi_grid(
    x: np.ndarray,
    y: np.ndarray,
    vals: np.ndarray,
    bounds: tuple[int, int, int, int],
) -> np.ndarray:
    x0, x1, y0, y1 = bounds
    m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    xs = x[m] - x0
    ys = y[m] - y0
    img = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)
    img[ys, xs] = vals[m]
    return img


def cluster_points(
    xy: np.ndarray,
    radius: float = 4.0,
    weights: np.ndarray | None = None,
) -> list[tuple[float, float, int]]:
    """Connected-component clustering of nearby spatial pixels into cell-level centers."""
    n = len(xy)
    if n == 0:
        return []
    visited = np.zeros(n, dtype=bool)
    out: list[tuple[float, float, int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            d = np.hypot(xy[:, 0] - xy[u, 0], xy[:, 1] - xy[u, 1])
            for v in np.where((d <= radius) & (~visited))[0]:
                visited[v] = True
                stack.append(int(v))
        pts = xy[comp]
        if weights is not None:
            w = np.maximum(weights[comp], 1e-9)
            cx = float(np.sum(pts[:, 0] * w) / np.sum(w))
            cy = float(np.sum(pts[:, 1] * w) / np.sum(w))
        else:
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
        out.append((cx, cy, len(comp)))
    return out


def greedy_peak_nms(
    xy: np.ndarray,
    scores: np.ndarray,
    *,
    centroid_radius: float = 2.0,
    suppress_radius: float = 3.3,
    min_px: int = 1,
    exclude_centers: list[tuple[float, float, int]] | None = None,
    exclude_dist: float = 4.2,
) -> list[tuple[float, float, int]]:
    """Greedy score-ordered peak non-maximum suppression for soma-scale spatial circles."""
    n = len(xy)
    if n == 0:
        return []
    order = np.argsort(-scores)
    suppressed = np.zeros(n, dtype=bool)
    out: list[tuple[float, float, int]] = []
    excl = exclude_centers or []

    for i in order:
        if suppressed[i]:
            continue
        px, py = float(xy[i, 0]), float(xy[i, 1])
        d_c = np.hypot(xy[:, 0] - px, xy[:, 1] - py)
        in_c = (d_c <= centroid_radius) & (~suppressed)
        n_c = int(in_c.sum())
        if n_c < min_px:
            suppressed[i] = True
            continue
        w = np.maximum(scores[in_c], 1e-9)
        cx = float(np.sum(xy[in_c, 0] * w) / np.sum(w))
        cy = float(np.sum(xy[in_c, 1] * w) / np.sum(w))
        d_s = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        suppressed[d_s <= suppress_radius] = True
        if any(np.hypot(cx - ex, cy - ey) < exclude_dist for ex, ey, _ in excl):
            continue
        out.append((cx, cy, n_c))
    return out


# ==============================================================================
# Clean-Room Pure-Python Uncollapsed Subtype RCTD (Exact Parity with spacexr)
# ==============================================================================

_INT_SUBTYPES = {
    "CHAT Int",
    "D1/3 granular Int",
    "PTHLH Int",
    "SST/NPY Int",
    "TAC3 Int",
}

RCTD_7_CLASSES = ["MSN", "Astrocyte", "Microglia", "Int", "Oligo", "OPC", "Ependymal"]
RCTD_6_PLOT_CLASSES = ["MSN", "Astrocyte", "Microglia", "Int", "Oligo", "OPC"]


def compute_uncollapsed_gse327450_ref_means(
    allcells_rds_path: Path,
    msn_rds_path: Path,
    min_cells: int = 25,
    min_umi: float = 100.0,
    spatial_genes_by_key: dict[str, Iterable[str]] | None = None,
) -> tuple[pd.DataFrame | dict[str, pd.DataFrame], list[str], list[str]]:
    """Build 6-donor 19-class uncollapsed GSE327450 reference profiles for pure-Python RCTD.

    Re-attaches fine-grained MSN subtype annotations (including De-repressed MSN) from
    GSE327450_MSN.rds onto GSE327450_Allcells.rds across all 6 donors (PN and HD). When
    spatial_genes_by_key is provided, intersects reference and spatial genes and drops
    MT-/RPL/RPS before computing per-cell UMI normalization (matching run_rctd.R lines
    104-123 and 207-239) from a single load of GSE327450_Allcells.rds.
    """
    msn_obj = load_seurat_v5(msn_rds_path, layers=(), load_umap=False, load_meta=True)
    msn_meta = msn_obj["meta"]
    msn_cells = msn_obj["cells"] if msn_obj["cells"] else msn_meta.index.astype(str).tolist()
    msn_sub_map = dict(zip(msn_cells, msn_meta["Celltype"].astype(str).tolist()))
    del msn_meta, msn_obj
    gc.collect()

    rds = load_seurat_v5(allcells_rds_path, layers=("counts",), load_umap=False, load_meta=True)
    meta = rds["meta"]
    cells = rds["cells"] if rds["cells"] else meta.index.astype(str).tolist()
    genes = np.asarray(rds["features"], dtype=str)
    counts = rds["layers"]["counts"]  # (genes x cells) CSC

    raw_ct = meta["Celltype"].astype(str).to_numpy()
    mapped_ct = np.array(
        [msn_sub_map.get(bc, "MSN") if ct == "MSN" else ct for bc, ct in zip(cells, raw_ct)],
        dtype=object,
    )

    # Filter kept classes (> min_cells) on valid annotated nuclei before min_umi check (run_rctd.R:104-123)
    valid_ct_mask = ~np.isin(mapped_ct, ["nan", "NA", "None", "", "MSN"])
    unique_cts, ct_counts = np.unique(mapped_ct[valid_ct_mask], return_counts=True)
    kept_classes = [str(c) for c, n in zip(unique_cts, ct_counts) if int(n) > min_cells]
    msn_cols = [c for c in kept_classes if "MSN" in c]
    int_cols = [c for c in kept_classes if c in _INT_SUBTYPES or c == "Int"]

    def _build_from_sub(c_mat: sparse.csc_matrix, g_arr: np.ndarray) -> pd.DataFrame:
        cell_umi = np.asarray(c_mat.sum(axis=0)).ravel().astype(np.float64)
        inv_umi = np.where(cell_umi >= min_umi, 1.0 / np.maximum(cell_umi, 1.0), 0.0)
        prof: dict[str, np.ndarray] = {}
        for ct in kept_classes:
            col_idx = np.where((mapped_ct == ct) & (cell_umi >= min_umi))[0]
            w_vec = inv_umi[col_idx] / float(len(col_idx))
            prof[ct] = np.asarray(c_mat[:, col_idx] @ w_vec).ravel()
        return pd.DataFrame(prof, index=g_arr)

    if spatial_genes_by_key is not None:
        out_dfs: dict[str, pd.DataFrame] = {}
        for key, sp_genes in spatial_genes_by_key.items():
            sp_set = set(sp_genes)
            keep_g_idx = [
                i for i, g in enumerate(genes)
                if g in sp_set and not (g.startswith("MT-") or g.startswith("RPL") or g.startswith("RPS"))
            ]
            c_sub = counts[keep_g_idx, :]
            out_dfs[key] = _build_from_sub(c_sub, genes[keep_g_idx])
        del counts, meta, rds
        gc.collect()
        return out_dfs, msn_cols, int_cols

    df = _build_from_sub(counts, genes)
    del counts, meta, rds
    gc.collect()
    return df, msn_cols, int_cols


def compute_allcells_7class_means(allcells_rds_path: Path) -> pd.DataFrame:
    """Extract 7-class collapsed cell-type gene proportions from GSE327450_Allcells.rds."""
    rds = load_seurat_v5(allcells_rds_path, layers=("counts",), load_umap=False, load_meta=True)
    meta = rds["meta"]
    genes = np.asarray(rds["features"], dtype=str)
    counts = rds["layers"]["counts"]

    raw_ct = meta["Celltype"].astype(str).to_numpy()
    mapped_ct = np.where(np.isin(raw_ct, list(_INT_SUBTYPES)), "Int", raw_ct)

    cell_umi = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
    inv_umi = np.where(cell_umi > 0.0, 1.0 / np.maximum(cell_umi, 1.0), 0.0)

    prof = {}
    for ct in RCTD_7_CLASSES:
        idx = np.where(mapped_ct == ct)[0]
        if len(idx) == 0:
            raise RuntimeError(f"Expected cell type {ct!r} missing from GSE327450_Allcells.rds")
        w_vec = inv_umi[idx] / float(len(idx))
        prof[ct] = np.asarray(counts[:, idx] @ w_vec).ravel()
    del counts, meta, rds
    gc.collect()
    return pd.DataFrame(prof, index=genes)


def _build_pln_table(sigma: float, k_max: int = 100, n_grid: int = 512):
    """Exact uncentered Poisson-Lognormal quadrature table (matches spacexr Q_mat_1.rds)."""
    gh_x, gh_w = np.polynomial.hermite.hermgauss(64)
    eps = math.sqrt(2.0) * sigma * gh_x
    log_w = np.log(gh_w / math.sqrt(math.pi))
    exp_eps = np.exp(eps)
    log_x_grid = np.linspace(math.log(1e-4), math.log(1600.0), n_grid)
    x_grid = np.exp(log_x_grid)
    lgamma_y = gammaln(np.arange(k_max + 1, dtype=np.float64) + 1.0)
    q0 = np.empty((k_max + 1, n_grid), dtype=np.float32)
    d1 = np.empty((k_max + 1, n_grid), dtype=np.float32)
    d2 = np.empty((k_max + 1, n_grid), dtype=np.float32)
    lam = x_grid[:, None] * exp_eps[None, :]
    log_lam = log_x_grid[:, None] + eps[None, :]
    for y in range(k_max + 1):
        lp = y * log_lam - lam - lgamma_y[y] + log_w[None, :]
        m = lp.max(axis=1, keepdims=True)
        p = np.exp(lp - m)
        s = p.sum(axis=1, keepdims=True)
        post = p / s
        q0[y] = (m[:, 0] + np.log(s[:, 0])).astype(np.float32)
        ez = post @ exp_eps
        varz = np.maximum(post @ (exp_eps ** 2) - ez ** 2, 0.0)
        d1[y] = (y / x_grid - ez).astype(np.float32)
        d2[y] = (-y / (x_grid ** 2) + varz).astype(np.float32)
    return log_x_grid.astype(np.float32), q0, d1, d2


def _get_de_genes_rctd(
    ct_means_df: pd.DataFrame,
    bulk_counts: dict[str, float],
    fc_thresh: float,
    expr_thresh: float,
    min_obs: int = 3,
) -> list[str]:
    genes = [g for g in ct_means_df.index if not g.startswith("mt-") and bulk_counts.get(g, 0.0) >= min_obs]
    M = ct_means_df.loc[genes].to_numpy(dtype=np.float64)
    K = M.shape[1]
    eps = 1e-9
    keep = np.zeros(len(genes), dtype=bool)
    sum_all = M.sum(axis=1)
    for k in range(K):
        other_mean = (sum_all - M[:, k]) / float(K - 1)
        lfc = np.log(M[:, k] + eps) - np.log(other_mean + eps)
        keep |= (lfc > fc_thresh) & (M[:, k] > expr_thresh)
    return [genes[i] for i in range(len(genes)) if keep[i]]


def _fit_bulk_rctd(S_bulk: np.ndarray, b_bulk: np.ndarray) -> np.ndarray:
    K = S_bulk.shape[1]
    log_b = np.log(b_bulk)

    def obj_and_grad(w: np.ndarray):
        pred = np.maximum(S_bulk @ w, 1e-4)
        diff = np.log(pred) - log_b
        return float(np.sum(diff * diff)), 2.0 * (S_bulk.T @ (diff / pred))

    res = minimize(
        obj_and_grad,
        np.full(K, 1.0 / K),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * K,
        options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 500},
    )
    return res.x


def _solve_qp_batch_cd(H: np.ndarray, g: np.ndarray, lb: np.ndarray, n_cd: int = 20) -> np.ndarray:
    d = np.maximum(np.zeros_like(g), lb)
    diag = np.diagonal(H, axis1=1, axis2=2)
    inv_diag = 1.0 / np.maximum(diag, 1e-12)
    r = np.einsum("bij,bj->bi", H, d) + g
    K = g.shape[1]
    for _ in range(n_cd):
        for k in range(K):
            old_dk = d[:, k].copy()
            new_dk = np.maximum(lb[:, k], old_dk - r[:, k] * inv_diag[:, k])
            delta = new_dk - old_dk
            d[:, k] = new_dk
            r += H[:, :, k] * delta[:, None]
    return d


def _solve_pixels_rctd(
    S_reg: np.ndarray,
    Y_csr: sparse.csr_matrix,
    nUMI_arr: np.ndarray,
    log_x_grid: np.ndarray,
    D1: np.ndarray,
    D2: np.ndarray,
    n_iter: int = 15,
    batch_size: int = 4096,
) -> np.ndarray:
    N, G = Y_csr.shape
    K = S_reg.shape[1]
    W_out = np.empty((N, K), dtype=np.float32)
    S32 = S_reg.astype(np.float32)
    ST32 = np.ascontiguousarray(S32.T)
    triu_i, triu_j = np.triu_indices(K)
    S_triu = np.ascontiguousarray(S32[:, triu_i] * S32[:, triu_j])

    lx_min = float(log_x_grid[0])
    n_grid = len(log_x_grid)
    inv_dlx = np.float32((n_grid - 1) / (float(log_x_grid[-1]) - lx_min))
    D1_0, D2_0 = D1[0], D2[0]
    dD1_0 = np.diff(D1_0, append=D1_0[-1])
    dD2_0 = np.diff(D2_0, append=D2_0[-1])
    dD1 = np.diff(D1, axis=1, append=D1[:, -1:])
    dD2 = np.diff(D2, axis=1, append=D2[:, -1:])

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        B = end - start
        Y_sub = Y_csr[start:end].tocoo()
        nz_r, nz_c = Y_sub.row, Y_sub.col
        nz_y = np.minimum(Y_sub.data.astype(np.int32), 100)
        nU_b = nUMI_arr[start:end].astype(np.float64)
        W = np.full((B, K), 1.0 / K, dtype=np.float64)
        H = np.empty((B, K, K), dtype=np.float64)

        for _ in range(n_iter):
            U32 = (W * nU_b[:, None]).astype(np.float32)
            pred = U32 @ ST32
            thresh = np.maximum(1e-4, nU_b * 1e-7).astype(np.float32)[:, None]
            pred = np.clip(pred, thresh, np.float32(1599.9))
            pos = (np.log(pred) - lx_min) * inv_dlx
            idx = np.clip(pos.astype(np.int32), 0, n_grid - 2)
            frac = pos - idx
            d1 = D1_0[idx] + frac * dD1_0[idx]
            d2 = D2_0[idx] + frac * dD2_0[idx]
            if len(nz_y) > 0:
                idx_nz = idx[nz_r, nz_c]
                fr_nz = frac[nz_r, nz_c]
                d1[nz_r, nz_c] = D1[nz_y, idx_nz] + fr_nz * dD1[nz_y, idx_nz]
                d2[nz_r, nz_c] = D2[nz_y, idx_nz] + fr_nz * dD2[nz_y, idx_nz]

            grad = (-(d1 @ S32)).astype(np.float64) * nU_b[:, None]
            H_triu = ((-d2) @ S_triu).astype(np.float64) * (nU_b ** 2)[:, None]
            H[:, triu_i, triu_j] = H_triu
            H[:, triu_j, triu_i] = H_triu

            eigvals, eigvecs = np.linalg.eigh(H)
            eigvals_psd = np.maximum(eigvals, 0.001)
            H_psd = np.einsum("bik,bk,bjk->bij", eigvecs, eigvals_psd, eigvecs)

            norm_fac = eigvals_psd[:, -1]
            H_norm = H_psd / norm_fac[:, None, None]
            H_norm[:, np.arange(K), np.arange(K)] += 1e-7
            g_norm = grad / norm_fac[:, None]

            d_step = _solve_qp_batch_cd(H_norm, g_norm, -W, n_cd=20)
            W = np.maximum(W + 0.3 * d_step, 0.0)
        W_out[start:end] = W.astype(np.float32)
    return W_out


def run_pure_python_rctd_uncollapsed(
    X_csc: sparse.csc_matrix,
    obs: pd.DataFrame,
    var_names: np.ndarray,
    ref_df: pd.DataFrame,
    msn_cols: list[str],
    int_cols: list[str],
    seed: int = 42,
    sigma_tables: dict | None = None,
    fixed_sigma: float | None = None,
    n_iter: int = 15,
) -> dict:
    """Run uncollapsed-subtype pure-Python RCTD followed by pan-MSN/pan-Int weight summation.

    Matches run_spatialsetup_HDproject.R:125-178: solves non-negative IRWLS weights across
    all uncollapsed neuronal subtypes and glia, forms capped pan-class columns
    MSN = pmin(sum(W_msn), 1) and Int = pmin(sum(W_int), 1), assigns each bin by argmax
    (ties='first'), and maps winning subtypes to their pan class. When fixed_sigma is
    supplied (e.g., full-slice R spacexr::choose_sigma_c value), uses that noise parameter
    directly; otherwise selects sigma by profile negative log-likelihood on UMI >= 75 spots.
    """
    t0 = time.perf_counter()
    if fixed_sigma is not None:
        sigma = float(fixed_sigma)
        if sigma_tables is None or sigma not in sigma_tables:
            sigma_tables = {sigma: _build_pln_table(sigma)}
    elif sigma_tables is None:
        cand_sigmas = [0.15, 0.18, 0.21, 0.23, 0.25, 0.28, 0.32, 0.36, 0.40, 0.45, 0.60, 0.80, 1.00]
        sigma_tables = {s: _build_pln_table(s) for s in cand_sigmas}

    ct_names = list(ref_df.columns)
    sp_gmap = {g: i for i, g in enumerate(var_names)}
    common_genes = [
        g for g in ref_df.index
        if g in sp_gmap and not (g.startswith("MT-") or g.startswith("RPL") or g.startswith("RPS"))
    ]
    X_comm = X_csc[:, [sp_gmap[g] for g in common_genes]].tocsr()
    nUMI_comm = np.asarray(X_comm.sum(axis=1)).ravel()
    keep15 = nUMI_comm >= 15
    X_comm = X_comm[keep15]
    nUMI_comm = nUMI_comm[keep15]
    x_kept = obs["x"].to_numpy()[keep15]
    y_kept = obs["y"].to_numpy()[keep15]

    bulk_vec = np.asarray(X_comm.sum(axis=0)).ravel()
    bulk_map = dict(zip(common_genes, bulk_vec))
    comm_idx_map = {g: i for i, g in enumerate(common_genes)}
    total_nUMI = float(nUMI_comm.sum())

    ct_df_comm = ref_df.loc[common_genes]
    gene_list_reg = _get_de_genes_rctd(ct_df_comm, bulk_map, fc_thresh=0.75, expr_thresh=2e-4, min_obs=3)
    gene_list_bulk = _get_de_genes_rctd(ct_df_comm, bulk_map, fc_thresh=0.5, expr_thresh=1.25e-4, min_obs=3)

    g_bulk_fit = [g for g in gene_list_bulk if bulk_map[g] >= 10]
    props = _fit_bulk_rctd(
        ct_df_comm.loc[g_bulk_fit].to_numpy(dtype=np.float64) * total_nUMI,
        np.array([bulk_map[g] for g in g_bulk_fit], dtype=np.float64),
    )
    props_norm = props / props.sum()
    S_info_bulk = ct_df_comm.loc[gene_list_bulk].to_numpy(dtype=np.float64)
    scale_vec = np.array([bulk_map[g] / total_nUMI for g in gene_list_bulk], dtype=np.float64) / np.maximum(
        S_info_bulk @ props_norm, 1e-12
    )
    renorm_df = pd.DataFrame(S_info_bulk * scale_vec[:, None], index=gene_list_bulk, columns=ct_names)

    S_reg = renorm_df.loc[gene_list_reg].to_numpy(dtype=np.float64)
    Y_reg = X_comm[:, [comm_idx_map[g] for g in gene_list_reg]].tocsr()

    if fixed_sigma is None:
        # Profile negative log-likelihood selection on UMI >= 75 spots (no per-spot scaling bias)
        rng = np.random.default_rng(seed)
        hi_idx = np.where(nUMI_comm >= 75)[0]
        fit_idx = rng.choice(hi_idx, size=min(1000, len(hi_idx)), replace=False)
        Y_fit = np.minimum(Y_reg[fit_idx].toarray().astype(np.int32), 100)
        nU_fit = nUMI_comm[fit_idx]
        best_s, best_nll = 0.25, np.inf
        for s_cand, (lxg_c, q0_c, d1_c, d2_c) in sigma_tables.items():
            W_fit = _solve_pixels_rctd(S_reg, Y_reg[fit_idx], nU_fit, lxg_c, d1_c, d2_c, n_iter=20, batch_size=1000)
            pred_fit = np.clip((W_fit * nU_fit[:, None]) @ S_reg.T, 1e-4, 1599.9)
            lp = np.log(pred_fit)
            pos = (lp - float(lxg_c[0])) * ((len(lxg_c) - 1) / (float(lxg_c[-1]) - float(lxg_c[0])))
            idx = np.clip(pos.astype(np.int32), 0, len(lxg_c) - 2)
            fr = pos - idx
            nll = -float(np.sum((1.0 - fr) * q0_c[Y_fit, idx] + fr * q0_c[Y_fit, idx + 1]))
            if nll < best_nll:
                best_nll, best_s = nll, float(s_cand)
        sigma = best_s

    lxg, _, d1, d2 = sigma_tables[sigma]
    W_all = _solve_pixels_rctd(S_reg, Y_reg, nUMI_comm, lxg, d1, d2, n_iter=n_iter, batch_size=4096)

    # Form W_pan matching run_spatialsetup_HDproject.R:125-178
    msn_idx = [i for i, c in enumerate(ct_names) if c in msn_cols]
    int_idx = [i for i, c in enumerate(ct_names) if c in int_cols]
    w_msn_pan = np.minimum(W_all[:, msn_idx].sum(axis=1, keepdims=True), 1.0)
    w_int_pan = np.minimum(W_all[:, int_idx].sum(axis=1, keepdims=True), 1.0)
    W_pan = np.hstack([W_all, w_msn_pan, w_int_pan])
    pan_names = ct_names + ["__MSN_PAN__", "__INT_PAN__"]

    best_idx = np.argmax(W_pan, axis=1)
    msn_set = set(msn_cols) | {"__MSN_PAN__"}
    int_set = set(int_cols) | {"__INT_PAN__"}
    mapped_labels = [
        "MSN" if nm in msn_set else ("Int" if nm in int_set else nm)
        for nm in pan_names
    ]
    first_type = np.array([mapped_labels[i] for i in best_idx])

    m6 = np.isin(first_type, RCTD_6_PLOT_CLASSES)
    vc6 = pd.Series(first_type[m6]).value_counts()
    pct6 = {c: round(float(100.0 * vc6.get(c, 0) / max(int(m6.sum()), 1)), 2) for c in RCTD_6_PLOT_CLASSES}
    return {
        "x": x_kept,
        "y": y_kept,
        "first_type": first_type,
        "pct6": pct6,
        "sigma": float(sigma),
        "n_spots": int(len(x_kept)),
        "n_genes_reg": int(len(gene_list_reg)),
        "n_ref_classes": int(len(ct_names)),
        "common_genes": common_genes,
        "keep15_mask": keep15,
        "solve_seconds": round(time.perf_counter() - t0, 2),
    }


def run_pure_python_rctd_7class(
    X_csc: sparse.csc_matrix,
    obs: pd.DataFrame,
    var_names: np.ndarray,
    ref_7class_df: pd.DataFrame,
    seed: int = 42,
    sigma_tables: dict | None = None,
) -> dict:
    """Wrapper invoking the exact same solver on a 7-class collapsed reference."""
    return run_pure_python_rctd_uncollapsed(
        X_csc,
        obs,
        var_names,
        ref_7class_df,
        msn_cols=["MSN"],
        int_cols=["Int"],
        seed=seed,
        sigma_tables=sigma_tables,
    )


# ==============================================================================
# Clean-Room Area-Domain 16-um Convex-Hull PCF g(r) (Baddeley 2022 + Jones-Foster 1996)
# ==============================================================================

def _poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    return float(
        0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))
    )


def _clip_convex_poly_batch(
    hull_poly: np.ndarray,
    normals: np.ndarray,
    c_base: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
) -> np.ndarray:
    dots = dx_arr[:, None] * normals[None, :, 0] + dy_arr[:, None] * normals[None, :, 1]
    areas = np.empty(len(dx_arr), dtype=np.float64)
    for i in range(len(dx_arr)):
        d_i = dots[i]
        active = np.where(d_i > 0)[0]
        pts = hull_poly
        for k in active:
            if len(pts) < 3:
                pts = np.empty((0, 2))
                break
            nx, ny = normals[k, 0], normals[k, 1]
            c_lim = c_base[k] + d_i[k]
            vals = pts[:, 0] * nx + pts[:, 1] * ny - c_lim
            if np.all(vals >= 0):
                continue
            if np.all(vals <= 0):
                pts = np.empty((0, 2))
                break
            out_pts = []
            L = len(pts)
            for j in range(L):
                p1, v1 = pts[j], vals[j]
                p2, v2 = pts[(j + 1) % L], vals[(j + 1) % L]
                if v1 >= 0:
                    out_pts.append(p1)
                    if v2 < 0:
                        out_pts.append(p1 + (v1 / (v1 - v2)) * (p2 - p1))
                elif v2 >= 0:
                    out_pts.append(p1 + (v1 / (v1 - v2)) * (p2 - p1))
            pts = np.array(out_pts) if out_pts else np.empty((0, 2))
        areas[i] = _poly_area(pts) if len(pts) >= 3 else 0.0
    return areas


def _kde_grey_matter_mask(
    msn_xy: np.ndarray,
    query_xy: np.ndarray,
    pad: float = 80.0,
    n_grid: int = 256,
    sigma_um: float = 48.0,
    frac_thresh: float = 0.005,
) -> np.ndarray:
    """Reproduce .msn_tissue_window() grey-matter Gaussian KDE density mask (sigma=48 um, >0.5% peak)."""
    xmin = float(msn_xy[:, 0].min()) - pad
    xmax = float(msn_xy[:, 0].max()) + pad
    ymin = float(msn_xy[:, 1].min()) - pad
    ymax = float(msn_xy[:, 1].max()) + pad
    hist, xedges, yedges = np.histogram2d(
        msn_xy[:, 0], msn_xy[:, 1], bins=n_grid, range=[[xmin, xmax], [ymin, ymax]]
    )
    dx = (xmax - xmin) / float(n_grid)
    dy = (ymax - ymin) / float(n_grid)
    dens = ndimage.gaussian_filter(hist, sigma=(sigma_um / dx, sigma_um / dy))
    thresh = frac_thresh * float(dens.max())

    ix = np.clip(np.floor((query_xy[:, 0] - xmin) / dx).astype(np.int64), 0, n_grid - 1)
    iy = np.clip(np.floor((query_xy[:, 1] - ymin) / dy).astype(np.int64), 0, n_grid - 1)
    return dens[ix, iy] > thresh


def compute_pcf_16um(
    obs_hd: pd.DataFrame,
    r_max_um: float = 500.0,
    n_r: int = 250,
    n_perm: int = 499,
    seed: int = 42,
) -> dict:
    """16-um max-score tile collapse + grey-matter KDE mask + single-estimator area-domain PCF g(r).

    Implements Baddeley et al. (2022) area-domain estimator (divisor='a', R_MAX_UM=500, stoyan=0.15)
    with Jones & Foster (1996) nonnegative linear boundary correction applied identically to both
    HOX-high MSNs, non-HOX MSNs, and the 499-permutation random-labeling null (also returning the
    convolution-corrected non-HOX MSN curve for sensitivity auditing).
    """
    px_df = pd.DataFrame({
        "x": obs_hd["x"].to_numpy(dtype=np.float64) * 8.0,
        "y": obs_hd["y"].to_numpy(dtype=np.float64) * 8.0,
        "MSN": obs_hd["MSN_gene_score"].to_numpy(dtype=np.float64),
        "HOX": obs_hd["HOX_gene_score"].to_numpy(dtype=np.float64),
    })
    px_df["tx"] = np.floor(px_df["x"] / 16.0).astype(np.int64)
    px_df["ty"] = np.floor(px_df["y"] / 16.0).astype(np.int64)
    tiles = px_df.groupby(["tx", "ty"], as_index=False).agg(
        x=("x", "mean"), y=("y", "mean"), MSN=("MSN", "max"), HOX=("HOX", "max")
    )

    all_xy = tiles[["x", "y"]].to_numpy(dtype=np.float64)
    msn_raw_mask = tiles["MSN"].to_numpy() >= 0.03
    msn_raw_xy = all_xy[msn_raw_mask]

    # Grey-matter KDE density mask (sigma = 48 um, > 0.5% of peak)
    in_gm_all = _kde_grey_matter_mask(msn_raw_xy, all_xy, pad=80.0, n_grid=256, sigma_um=48.0, frac_thresh=0.005)
    msn_mask = msn_raw_mask & in_gm_all
    hox_mask = msn_mask & (tiles["HOX"].to_numpy() >= 0.03)
    oth_mask = msn_mask & (~hox_mask)
    hox_xy = all_xy[hox_mask]
    oth_xy = all_xy[oth_mask]

    # Reference window = convex hull of all collapsed tissue tiles
    hull = ConvexHull(all_xy)
    hull_poly = all_xy[hull.vertices]
    W_area = _poly_area(hull_poly)
    edges = np.roll(hull_poly, -1, axis=0) - hull_poly
    normals = np.column_stack([-edges[:, 1], edges[:, 0]])
    c_base = np.sum(normals * hull_poly, axis=1)

    r_seq = np.linspace(0.0, r_max_um, n_r)

    def _eval_area_from_pairs(
        n: int,
        A_ij: np.ndarray,
        w_ij: np.ndarray,
        H_a: float,
        *,
        use_jones_foster: bool,
    ) -> np.ndarray:
        norm_fac = (n * (n - 1)) / (W_area ** 2)
        g = np.zeros(len(r_seq), dtype=np.float64)
        for k, r in enumerate(r_seq):
            a = math.pi * (r ** 2)
            q = min(a / H_a, 1.0)
            v = (A_ij - a) / H_a
            m = np.abs(v) < 1.0
            if not np.any(m):
                continue
            vm = v[m]
            wm = w_ij[m]
            K_v = 0.75 * (1.0 - vm ** 2) / H_a
            a0 = 0.5 + 0.75 * (q - (q ** 3) / 3.0)
            f_conv = float(np.sum(wm * K_v)) / (a0 * norm_fac)
            if use_jones_foster and q < 1.0 and f_conv > 1e-12:
                a1 = (3.0 / 16.0) * ((1.0 - q ** 2) ** 2)
                a2 = 0.75 * ((1.0 + q ** 3) / 3.0 - (1.0 + q ** 5) / 5.0)
                denom_jf = max(a0 * a2 - a1 * a1, 1e-12)
                B_v = ((a2 - a1 * vm) / denom_jf) * K_v
                f_bdry = float(np.sum(wm * B_v)) / norm_fac
                ratio = max(min(f_bdry / f_conv - 1.0, 20.0), -20.0)
                g[k] = f_conv * math.exp(ratio)
            else:
                g[k] = f_conv
        return g

    def _pair_areas_and_weights(xy: np.ndarray, r_pair_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=r_pair_max, output_type="ndarray")
        diff = xy[pairs[:, 1]] - xy[pairs[:, 0]]
        dists = np.hypot(diff[:, 0], diff[:, 1])
        A_ij = math.pi * (dists ** 2)
        ov_areas = _clip_convex_poly_batch(hull_poly, normals, c_base, diff[:, 0], diff[:, 1])
        w_ij = 2.0 / np.maximum(ov_areas, 1e-12)
        return pairs, A_ij, w_ij

    n_hox = len(hox_xy)
    n_oth = len(oth_xy)
    stoyan = 0.15
    H_a_hox = math.pi * r_max_um * (stoyan / math.sqrt(n_hox / W_area))
    H_a_oth = math.pi * r_max_um * (stoyan / math.sqrt(n_oth / W_area))

    r_pair_max_hox = math.sqrt((math.pi * (r_max_um ** 2) + H_a_hox) / math.pi)
    _, A_hox, w_hox = _pair_areas_and_weights(hox_xy, r_pair_max_hox)
    g_hox = _eval_area_from_pairs(n_hox, A_hox, w_hox, H_a_hox, use_jones_foster=True)

    # Precompute non-HOX MSN pairs once at max(H_a_oth, H_a_hox) for both g_other and 499-perm null
    # Apply the exact same Jones-Foster estimator to both HOX-high and non-HOX MSNs (plus convolution sensitivity)
    r_pair_max_oth = math.sqrt((math.pi * (r_max_um ** 2) + max(H_a_oth, H_a_hox)) / math.pi)
    pairs_oth, A_o, w_o = _pair_areas_and_weights(oth_xy, r_pair_max_oth)
    g_oth = _eval_area_from_pairs(n_oth, A_o, w_o, H_a_oth, use_jones_foster=True)
    g_oth_conv = _eval_area_from_pairs(n_oth, A_o, w_o, H_a_oth, use_jones_foster=False)

    # 499-permutation random-labeling null: draw n_hox tiles from non-HOX MSN pool (oth_xy)
    # using the exact same area-domain Jones-Foster estimator across all r_seq
    rng = np.random.default_rng(seed)
    p_i, p_j = pairs_oth[:, 0], pairs_oth[:, 1]
    norm_hox = (n_hox * (n_hox - 1)) / (W_area ** 2)

    a_seq = math.pi * (r_seq ** 2)
    q_seq = np.minimum(a_seq / H_a_hox, 1.0)
    a0_seq = 0.5 + 0.75 * (q_seq - (q_seq ** 3) / 3.0)
    a1_seq = (3.0 / 16.0) * ((1.0 - q_seq ** 2) ** 2)
    a2_seq = 0.75 * ((1.0 + q_seq ** 3) / 3.0 - (1.0 + q_seq ** 5) / 5.0)
    denom_jf_seq = np.maximum(a0_seq * a2_seq - a1_seq ** 2, 1e-12)
    q_lt1 = q_seq < 1.0

    perm_g = np.zeros((n_perm, len(r_seq)), dtype=np.float64)
    sel_mask = np.zeros(n_oth, dtype=bool)
    for b in range(n_perm):
        sel_mask[:] = False
        sel_mask[rng.choice(n_oth, size=n_hox, replace=False)] = True
        ok = sel_mask[p_i] & sel_mask[p_j]
        if not np.any(ok):
            continue
        A_s = A_o[ok]
        w_s = w_o[ok]
        V = (A_s[None, :] - a_seq[:, None]) / H_a_hox
        M = np.abs(V) < 1.0
        K = np.where(M, 0.75 * (1.0 - V * V) / H_a_hox, 0.0)
        WK = K * w_s[None, :]
        f_conv = WK.sum(axis=1) / (a0_seq * norm_hox)
        f_bdry = (((a2_seq[:, None] - a1_seq[:, None] * V) / denom_jf_seq[:, None]) * WK).sum(axis=1) / norm_hox
        use_jf = q_lt1 & (f_conv > 1e-12)
        ratio = np.clip(f_bdry / np.maximum(f_conv, 1e-12) - 1.0, -20.0, 20.0)
        perm_g[b] = np.where(use_jf, f_conv * np.exp(ratio), f_conv)

    null_med = np.median(perm_g, axis=0)
    null_p05 = np.percentile(perm_g, 5, axis=0)
    null_p95 = np.percentile(perm_g, 95, axis=0)

    return {
        "r_um": r_seq,
        "g_hox": g_hox,
        "g_other": g_oth,
        "g_other_convolution": g_oth_conv,
        "null_median": null_med,
        "null_p05": null_p05,
        "null_p95": null_p95,
        "n_tiles_all": int(len(tiles)),
        "n_tiles_msn": int(msn_mask.sum()),
        "n_tiles_hox": int(n_hox),
        "n_tiles_other": int(n_oth),
        "hull_area_um2": round(W_area, 1),
        "H_a_hox_um2": round(H_a_hox, 1),
        "H_a_other_um2": round(H_a_oth, 1),
    }
