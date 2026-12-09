"""Shared clean-room MIT utilities for Wave 1a Track 3B BigPurple Visium HD spatial recipes."""

from __future__ import annotations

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
from scipy import sparse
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
    """Exact mean(log1p(counts[genes])) per Visium HD bin, returning (score_array, n_genes_matched)."""
    gmap = {g: i for i, g in enumerate(var_names)}
    found = [gmap[g] for g in gene_list if g in gmap]
    sub = X_csc[:, found].copy()
    sub.data = np.log1p(sub.data)
    return np.asarray(sub.sum(axis=1)).ravel().astype(np.float32) / float(len(found)), len(found)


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


# ==============================================================================
# Clean-Room Pure-Python Symmetric 7-Class RCTD (Exact Parity with spacexr)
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


def compute_allcells_7class_means(allcells_rds_path: Path) -> pd.DataFrame:
    """Extract normalized cell-type gene proportions from GSE327450_Allcells.rds.

    Drops unannotated literal 'nan' vascular/endothelial nuclei and symmetrically
    collapses the 5 split Interneuron subtypes into a single 'Int' class to match
    the already-collapsed 'MSN' class in the GEO deposit.
    """
    rds = load_seurat_v5(allcells_rds_path, layers=("counts",), load_umap=False, load_meta=True)
    meta = rds["meta"]
    genes = np.asarray(rds["features"], dtype=str)
    counts = rds["layers"]["counts"]  # (genes x cells) CSC

    raw_ct = meta["Celltype"].astype(str).to_numpy()
    mapped_ct = np.where(np.isin(raw_ct, list(_INT_SUBTYPES)), "Int", raw_ct)

    # Normalize each cell by its total UMI (matching spacexr::get_cell_type_info)
    cell_umi = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
    inv_umi = np.where(cell_umi > 0, 1.0 / np.maximum(cell_umi, 1.0), 0.0)
    # Scale columns of CSC matrix directly in-place on a copy of data
    norm_counts = counts.astype(np.float64, copy=True)
    col_nnz = np.diff(norm_counts.indptr)
    norm_counts.data *= np.repeat(inv_umi, col_nnz)

    prof = {}
    for ct in RCTD_7_CLASSES:
        idx = np.where(mapped_ct == ct)[0]
        if len(idx) == 0:
            raise RuntimeError(f"Expected cell type {ct!r} missing from GSE327450_Allcells.rds")
        prof[ct] = np.asarray(norm_counts[:, idx].mean(axis=1)).ravel()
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
    S_outer = np.ascontiguousarray((S32[:, :, None] * S32[:, None, :]).reshape(G, K * K))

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
            H = ((-d2) @ S_outer).astype(np.float64).reshape(B, K, K) * (nU_b ** 2)[:, None, None]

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


def run_pure_python_rctd_7class(
    X_csc: sparse.csc_matrix,
    obs: pd.DataFrame,
    var_names: np.ndarray,
    ref_7class_df: pd.DataFrame,
    seed: int = 42,
    sigma_tables: dict | None = None,
) -> dict:
    """Run exact symmetric 7-class pure-Python RCTD on a Visium HD slice."""
    t0 = time.perf_counter()
    if sigma_tables is None:
        cand_sigmas = [0.15, 0.21, 0.29, 0.35, 0.45, 0.60, 0.80, 1.00]
        sigma_tables = {s: _build_pln_table(s) for s in cand_sigmas}

    ct_names = list(ref_7class_df.columns)
    sp_gmap = {g: i for i, g in enumerate(var_names)}
    common_genes = [
        g for g in ref_7class_df.index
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

    ct_df_comm = ref_7class_df.loc[common_genes]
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

    # choose_sigma_c
    rng = np.random.default_rng(seed)
    hi_idx = np.where(nUMI_comm > 75)[0]
    fit_idx = rng.choice(hi_idx, size=min(1000, len(hi_idx)), replace=False)
    Y_fit = np.minimum(Y_reg[fit_idx].toarray().astype(np.int32), 100)
    nU_fit = nUMI_comm[fit_idx]
    sigma = 1.0
    for _ in range(6):
        lxg, _, d1, d2 = sigma_tables[sigma]
        W_fit = _solve_pixels_rctd(S_reg, Y_reg[fit_idx], nU_fit, lxg, d1, d2, n_iter=20, batch_size=1000)
        pred_fit = np.clip((W_fit * nU_fit[:, None]) @ S_reg.T, 1e-4, 1599.9)
        best_s, best_nll = sigma, np.inf
        for s_cand, (lxg_c, q0_c, _, _) in sigma_tables.items():
            s_best = np.inf
            for mf in (0.8, 0.9, 1.0, 1.1, 1.2):
                lp = np.log(np.clip(pred_fit * mf, 1e-4, 1599.9))
                pos = (lp - float(lxg_c[0])) * ((len(lxg_c) - 1) / (float(lxg_c[-1]) - float(lxg_c[0])))
                idx = np.clip(pos.astype(np.int32), 0, len(lxg_c) - 2)
                fr = pos - idx
                nll = -float(np.sum((1.0 - fr) * q0_c[Y_fit, idx] + fr * q0_c[Y_fit, idx + 1]))
                if nll < s_best:
                    s_best = nll
            if s_best < best_nll:
                best_nll, best_s = s_best, s_cand
        if abs(best_s - sigma) < 1e-6:
            break
        sigma = best_s

    lxg, _, d1, d2 = sigma_tables[sigma]
    W_all = _solve_pixels_rctd(S_reg, Y_reg, nUMI_comm, lxg, d1, d2, n_iter=15, batch_size=4096)
    first_idx = np.argmax(W_all, axis=1)
    first_type = np.array([ct_names[i] for i in first_idx])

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
        "solve_seconds": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# Clean-Room Pure-Python 16-um Convex-Hull Pair-Correlation Function g(r)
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


def compute_pcf_16um(
    obs_hd: pd.DataFrame,
    r_max_um: float = 310.0,
    n_r: int = 156,
    n_perm: int = 499,
    seed: int = 42,
) -> dict:
    """16-um max-score tile collapse + exact convex-hull Epanechnikov PCF g(r) (pre-3.3 finite-at-zero)."""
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
    msn_mask = tiles["MSN"].to_numpy() >= 0.03
    hox_mask = msn_mask & (tiles["HOX"].to_numpy() >= 0.03)
    oth_mask = msn_mask & (~hox_mask)
    hox_xy = all_xy[hox_mask]
    oth_xy = all_xy[oth_mask]
    msn_xy = all_xy[msn_mask]

    hull = ConvexHull(all_xy)
    hull_poly = all_xy[hull.vertices]
    W_area = _poly_area(hull_poly)
    edges = np.roll(hull_poly, -1, axis=0) - hull_poly
    normals = np.column_stack([-edges[:, 1], edges[:, 0]])
    c_base = np.sum(normals * hull_poly, axis=1)

    r_seq = np.linspace(0.0, r_max_um, n_r)

    def _eval_pcf(xy: np.ndarray, stoyan: float = 0.15) -> tuple[np.ndarray, float]:
        n = len(xy)
        lam = n / W_area
        h = stoyan / math.sqrt(lam)
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=float(r_seq[-1]) + h, output_type="ndarray")
        diff = xy[pairs[:, 1]] - xy[pairs[:, 0]]
        dists = np.hypot(diff[:, 0], diff[:, 1])
        ov_areas = _clip_convex_poly_batch(hull_poly, normals, c_base, diff[:, 0], diff[:, 1])
        # Pre-3.3 spatstat finite-at-zero convention (divisor="d", zerocor="none")
        w_pair = 2.0 / (np.maximum(ov_areas, 1e-12) * np.maximum(dists, 1e-12))
        norm_factor = (n * (n - 1)) / (W_area ** 2)
        g = np.zeros(len(r_seq), dtype=np.float64)
        for k, r in enumerate(r_seq):
            u = (r - dists) / h
            m = np.abs(u) < 1.0
            if np.any(m):
                kern = 0.75 * (1.0 - u[m] ** 2) / h
                g[k] = float(np.sum(w_pair[m] * kern)) / (2.0 * math.pi * norm_factor)
        return g, h / math.sqrt(5.0)

    g_hox, bw_hox = _eval_pcf(hox_xy)
    g_oth, bw_oth = _eval_pcf(oth_xy)

    # 499-permutation random-labeling null among all MSN-high tiles (112 drawn from 4,851)
    rng = np.random.default_rng(seed)
    n_hox = len(hox_xy)
    n_msn = len(msn_xy)
    h_hox = 0.15 / math.sqrt(n_hox / W_area)
    tree_msn = cKDTree(msn_xy)
    pairs_msn = tree_msn.query_pairs(r=float(r_seq[-1]) + h_hox, output_type="ndarray")
    diff_m = msn_xy[pairs_msn[:, 1]] - msn_xy[pairs_msn[:, 0]]
    dists_m = np.hypot(diff_m[:, 0], diff_m[:, 1])
    ov_m = _clip_convex_poly_batch(hull_poly, normals, c_base, diff_m[:, 0], diff_m[:, 1])
    w_m = 2.0 / (np.maximum(ov_m, 1e-12) * np.maximum(dists_m, 1e-12))
    p_i, p_j = pairs_msn[:, 0], pairs_msn[:, 1]
    norm_hox = (n_hox * (n_hox - 1)) / (W_area ** 2)

    perm_g = np.zeros((n_perm, len(r_seq)), dtype=np.float64)
    # Precompute kernel weights at each r_seq bin for fast vectorized null evaluation
    r_idx_bins = []
    for k, r in enumerate(r_seq):
        u = (r - dists_m) / h_hox
        m = np.abs(u) < 1.0
        r_idx_bins.append((np.where(m)[0], (0.75 * (1.0 - u[m] ** 2) / h_hox) * w_m[m]))

    sel_mask = np.zeros(n_msn, dtype=bool)
    for b in range(n_perm):
        sel_mask[:] = False
        sel_mask[rng.choice(n_msn, size=n_hox, replace=False)] = True
        pair_ok = sel_mask[p_i] & sel_mask[p_j]
        for k, (idx_k, kw_k) in enumerate(r_idx_bins):
            if len(idx_k) > 0:
                perm_g[b, k] = float(np.sum(kw_k[pair_ok[idx_k]])) / (2.0 * math.pi * norm_hox)

    return {
        "r_um": r_seq,
        "g_hox": g_hox,
        "g_other": g_oth,
        "null_median": np.median(perm_g, axis=0),
        "null_p95": np.percentile(perm_g, 95, axis=0),
        "null_p05": np.percentile(perm_g, 5, axis=0),
        "n_tiles_all": int(len(tiles)),
        "n_tiles_msn": int(n_msn),
        "n_tiles_hox": int(n_hox),
        "n_tiles_other": int(len(oth_xy)),
        "hull_area_um2": round(W_area, 1),
        "bw_hox_um": round(bw_hox, 4),
        "bw_other_um": round(bw_oth, 4),
    }
