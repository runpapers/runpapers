# SPDX-License-Identifier: MIT
"""Shared pure-Python utilities for Figure 7 population striatal aging recipes.

Implements memory-bounded HDF5 streaming pseudobulk aggregation, exact lossless
inversion of Scanpy-normalized population matrices (D2 Matrix double-logged and
D2 Striosome single-logged `layers/counts`), Robinson-Oshlack TMM normalization,
limma-voom precision weights, Woodbury Cholesky REML linear mixed modeling for
crossed `(1|donor_id) + (1|village)` designs, Smyth (2004) empirical Bayes
variance moderation (`squeezeVar`), and TRADE univariate transcriptome-wide
impact (TWI) estimation.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
from typing import Iterable

import anndata as ad
import h5py
import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import linalg, optimize, sparse, special, stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests

ZONE6_COLORS: dict[str, str] = {
    "1": "#D62728",
    "2": "#FF7F0E",
    "3": "#B5B526",
    "4": "#1F77B4",
    "5": "#2CA02C",
    "6": "#17BECF",
}


def setup_pub_style() -> None:
    """Configure clean sans-serif publication styling."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def get_data_dir() -> Path:
    for key in ("RP_DATA_DIR", "RUNPAPERS_DATA"):
        val = os.environ.get(key)
        if val:
            return Path(val)
    return Path.home() / ".cache" / "runpapers" / "data" / "10-1016-j-cell-2026-10-029"


def get_out_dir(recipe_id: str) -> Path:
    for key in ("RP_OUT_DIR", "RUNPAPERS_OUT"):
        val = os.environ.get(key)
        if val:
            out = Path(val)
            out.mkdir(parents=True, exist_ok=True)
            return out
    out = Path(__file__).resolve().parent.parent / "out" / recipe_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_metrics(out_dir: Path, metrics: dict) -> Path:
    p = out_dir / "metrics.json"
    p.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return p


def _n_workers(default: int = 8) -> int:
    for key in ("RP_WORKERS", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(key)
        if v and v.isdigit():
            return max(1, min(16, int(v)))
    return max(1, min(default, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# Streaming HDF5 pseudobulk aggregation with exact raw-count detection/inversion
# ---------------------------------------------------------------------------


def _detect_matrix_mode(h5f: h5py.File) -> tuple[str, str, float]:
    """Return ``(matrix_path, transform_mode, T1_constant)``.

    transform_mode is one of:
      - ``"raw"``: exact integer UMI counts directly in ``matrix_path``
      - ``"single_log1p"``: ``log1p(raw * T1 / n_counts)`` in ``layers/counts``
      - ``"double_log1p"``: ``log1p(T2 * log1p(raw * T1 / n_counts) / sum_y1)`` in ``layers/counts``
    """
    sample_x = h5f["X"]["data"][:20000]
    if np.all(sample_x == np.floor(sample_x)) and float(sample_x.max()) > 50.0:
        return "X", "raw", 1.0

    if "layers" in h5f and "counts" in h5f["layers"]:
        grp = h5f["layers"]["counts"]
        s_c = grp["data"][:20000]
        if np.all(s_c == np.floor(s_c)) and float(s_c.max()) > 50.0:
            return "layers/counts", "raw", 1.0
        # Inspect row 0 to distinguish single vs double normalize_total + log1p
        p0, p1 = int(grp["indptr"][0]), int(grp["indptr"][1])
        r0 = grp["data"][p0:p1]
        er0 = np.expm1(r0)
        u0 = np.sort(np.unique(np.round(er0, 8)))
        ratio_single = float(u0[1] / u0[0]) if len(u0) >= 2 else 0.0
        if abs(ratio_single - 2.0) < 1e-3:
            T1 = float(er0.sum())
            return "layers/counts", "single_log1p", T1
        # Double normalize_total + log1p: solve expm1(a * u0[1]) / expm1(a * u0[0]) = 2
        a0 = float(
            optimize.brentq(
                lambda a: np.expm1(a * u0[1]) / np.expm1(a * u0[0]) - 2.0,
                0.05,
                5.0,
            )
        )
        T1 = float(np.expm1(a0 * er0).sum())
        return "layers/counts", "double_log1p", T1

    raise RuntimeError("Could not locate raw or invertible count matrix in h5ad")


def _invert_double_chunk(args: tuple) -> tuple[int, np.ndarray]:
    """Worker to invert one double-logged CSR chunk and aggregate into pseudobulk."""
    h5_path, s, e, n_vars, n_groups, codes_chunk, nc_chunk, T1 = args
    with h5py.File(h5_path, "r") as f:
        grp = f["layers"]["counts"]
        indptr = grp["indptr"][s : e + 1]
        p0, p1 = int(indptr[0]), int(indptr[-1])
        ci = grp["indices"][p0:p1]
        cd = grp["data"][p0:p1]
    cp = indptr - p0
    m = e - s
    er = np.expm1(cd)
    row_lens = np.diff(cp)
    row_ids = np.repeat(np.arange(m, dtype=np.int32), row_lens)
    a_vec = np.ones(m, dtype=np.float64)
    for _ in range(6):
        a_rep = a_vec[row_ids]
        e_term = np.exp(np.clip(a_rep * er, -50.0, 30.0))
        f_val = np.bincount(row_ids, weights=e_term - 1.0, minlength=m) - T1
        df_val = np.bincount(row_ids, weights=e_term * er, minlength=m)
        a_vec = np.clip(a_vec - f_val / np.maximum(df_val, 1e-12), 0.05, 5.0)
    raw = np.expm1(a_vec[row_ids] * er) * np.repeat(nc_chunk / T1, row_lens)
    raw = np.rint(raw).astype(np.float32)
    Xc = sparse.csr_matrix((raw, ci, cp), shape=(m, n_vars))
    G = sparse.csr_matrix(
        (np.ones(m, dtype=np.float32), (codes_chunk, np.arange(m))),
        shape=(n_groups, m),
    )
    return s, (G @ Xc).toarray().astype(np.float64)


def _read_obs_var(h5ad_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read only obs DataFrame and var_names from an .h5ad without loading X or layers."""
    with h5py.File(h5ad_path, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        var = ad.io.read_elem(f["var"])
    return obs, var.index.astype(str).to_numpy()


def stream_population_pseudobulk(
    h5ad_path: Path,
    zone_col: str | None = None,
    chunk_size: int = 10000,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """Stream-aggregate raw counts from a population aging .h5ad into (donor, zone) pseudobulk.

    Returns ``(pb_counts, dz_meta, donor_meta, gene_names, info)``.
    """
    obs, gene_names = _read_obs_var(h5ad_path)
    n_obs, n_vars = len(obs), len(gene_names)

    if zone_col is None:
        if "zone" in obs.columns:
            zone_col = "zone"
        else:
            mcols = sorted(c for c in obs.columns if c.startswith("merge_step_") and "prob" not in c)
            zone_col = mcols[-1]
    obs["zone_str"] = obs[zone_col].astype(str)
    obs["dz_key"] = obs["donor_id"].astype(str) + "__" + obs["zone_str"]
    cats = pd.Categorical(obs["dz_key"])
    codes = cats.codes.astype(np.int32)
    labels = list(cats.categories)
    n_groups = len(labels)
    nc = obs["n_counts"].to_numpy(dtype=np.float64)

    with h5py.File(h5ad_path, "r") as f:
        mat_path, mode, T1 = _detect_matrix_mode(f)

    pb_counts = np.zeros((n_groups, n_vars), dtype=np.float64)
    if mode == "double_log1p":
        tasks = [
            (
                str(h5ad_path),
                s,
                min(s + chunk_size, n_obs),
                n_vars,
                n_groups,
                codes[s : min(s + chunk_size, n_obs)],
                nc[s : min(s + chunk_size, n_obs)],
                T1,
            )
            for s in range(0, n_obs, chunk_size)
        ]
        n_w = min(_n_workers(8), 8, len(tasks))
        if n_w > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
                for _, part in ex.map(_invert_double_chunk, tasks):
                    pb_counts += part
        else:
            for t in tasks:
                _, part = _invert_double_chunk(t)
                pb_counts += part
    else:
        with h5py.File(h5ad_path, "r") as f:
            grp = f["X"] if mat_path == "X" else f["layers"]["counts"]
            indptr = grp["indptr"][:]
            idx_ds = grp["indices"]
            dat_ds = grp["data"]
            for s in range(0, n_obs, chunk_size):
                e = min(s + chunk_size, n_obs)
                m = e - s
                p0, p1 = int(indptr[s]), int(indptr[e])
                cp = indptr[s : e + 1] - p0
                ci = idx_ds[p0:p1]
                cd = dat_ds[p0:p1]
                if mode == "single_log1p":
                    row_lens = np.diff(cp)
                    raw = np.rint(np.expm1(cd) * np.repeat(nc[s:e] / T1, row_lens)).astype(np.float32)
                else:
                    raw = cd.astype(np.float32, copy=False)
                Xc = sparse.csr_matrix((raw, ci, cp), shape=(m, n_vars))
                G = sparse.csr_matrix(
                    (np.ones(m, dtype=np.float32), (codes[s:e], np.arange(m))),
                    shape=(n_groups, m),
                )
                pb_counts += (G @ Xc).toarray()

    dz_meta = (
        obs.groupby("dz_key", observed=True)
        .agg(
            donor_id=("donor_id", "first"),
            zone=("zone_str", "first"),
            n_cells=("zone_str", "size"),
            age=("age", "first"),
            imputed_sex=("imputed_sex", "first"),
            biobank=("biobank", "first"),
            village=("village", lambda s: s.value_counts().index[0]),
            single_cell_assay=("single_cell_assay", lambda s: s.value_counts().index[0]),
            PC1=("PC1", "first"),
            PC2=("PC2", "first"),
            PC3=("PC3", "first"),
            PC4=("PC4", "first"),
            PC5=("PC5", "first"),
            pct_intronic=("pct_intronic", "mean"),
            pct_mt=("pct_mt", "mean"),
            frac_contamination=("frac_contamination", "mean"),
            mean_n_counts=("n_counts", "mean"),
        )
        .loc[labels]
        .reset_index()
    )
    donor_meta = (
        obs.groupby("donor_id", observed=True)
        .agg(
            n_cells=("zone_str", "size"),
            age=("age", "first"),
            imputed_sex=("imputed_sex", "first"),
            biobank=("biobank", "first"),
            pct_intronic=("pct_intronic", "mean"),
            pct_mt=("pct_mt", "mean"),
            frac_contamination=("frac_contamination", "mean"),
            mean_n_counts=("n_counts", "mean"),
        )
    )
    info = {
        "n_obs": int(n_obs),
        "n_vars": int(n_vars),
        "zone_col": zone_col,
        "matrix_path": mat_path,
        "transform_mode": mode,
        "T1_constant": round(float(T1), 4),
    }
    return pb_counts, dz_meta, donor_meta, gene_names, info


def stream_cell_zone_gene_means(
    h5ad_path: Path,
    genes: Iterable[str],
    zone_col: str | None = None,
    chunk_size: int = 10000,
) -> tuple[pd.DataFrame, int, int]:
    """Stream exact cell-level mean log1p(CP10k) per zone for a list of genes."""
    genes_list = list(genes)
    obs, gene_names = _read_obs_var(h5ad_path)
    n_obs = len(obs)
    g2i = {g: i for i, g in enumerate(gene_names)}

    if zone_col is None:
        if "zone" in obs.columns:
            zone_col = "zone"
        elif "D1_Matrix_Zone" in obs.columns:
            zone_col = "D1_Matrix_Zone"
        else:
            mcols = sorted(c for c in obs.columns if c.startswith("merge_step_") and "prob" not in c)
            zone_col = mcols[-1]
    zones_s = obs[zone_col].astype(str).to_numpy()
    zones_u = sorted(np.unique(zones_s))
    z2i = {z: i for i, z in enumerate(zones_u)}
    z_codes = np.array([z2i[z] for z in zones_s], dtype=np.int32)
    z_counts = np.bincount(z_codes, minlength=len(zones_u)).astype(np.float64)

    g_idx = np.array([g2i[g] for g in genes_list], dtype=np.int64)
    g_map_local = np.full(len(g2i), -1, dtype=np.int32)
    for loc_i, col_i in enumerate(g_idx):
        g_map_local[col_i] = loc_i

    sums = np.zeros((len(zones_u), len(genes_list)), dtype=np.float64)
    with h5py.File(h5ad_path, "r") as f:
        grp = f["X"]
        indptr = grp["indptr"][:]
        idx_ds = grp["indices"]
        dat_ds = grp["data"]
        for s in range(0, n_obs, chunk_size):
            e = min(s + chunk_size, n_obs)
            m = e - s
            p0, p1 = int(indptr[s]), int(indptr[e])
            cp = indptr[s : e + 1] - p0
            ci = idx_ds[p0:p1]
            cd = dat_ds[p0:p1].astype(np.float64, copy=False)
            row_lens = np.diff(cp)
            row_ids = np.repeat(np.arange(m, dtype=np.int32), row_lens)
            lib = np.bincount(row_ids, weights=cd, minlength=m)
            lib[lib == 0] = 1.0
            loc = g_map_local[ci]
            hit = loc >= 0
            if np.any(hit):
                r_h = row_ids[hit]
                g_h = loc[hit]
                vals = np.log1p(cd[hit] / lib[r_h] * 1e4)
                np.add.at(sums, (z_codes[s + r_h], g_h), vals)

    means = sums / np.maximum(z_counts[:, None], 1.0)
    df = pd.DataFrame(means.T, index=genes_list, columns=zones_u)
    n_donors = int(obs["donor_id"].nunique()) if "donor_id" in obs.columns else int(obs["donor"].nunique())
    return df, int(n_obs), n_donors


# ---------------------------------------------------------------------------
# TMM normalization, limma-voom, Woodbury REML dream, squeezeVar, TRADE TWI
# ---------------------------------------------------------------------------


def calc_norm_factors_tmm(counts: np.ndarray) -> np.ndarray:
    C = np.asarray(counts, dtype=np.float64)
    lib = C.sum(axis=1)
    nz = C.sum(axis=0) > 0
    Cn = C[:, nz]
    f75 = np.quantile(Cn / np.maximum(lib[:, None], 1.0), 0.75, axis=1)
    ref_i = int(np.argmin(np.abs(f75 - f75.mean())))
    ref = Cn[ref_i]
    lib_ref = lib[ref_i]
    factors = np.ones(C.shape[0], dtype=np.float64)
    for i in range(C.shape[0]):
        if i == ref_i:
            continue
        obs = Cn[i]
        lib_i = lib[i]
        mask = (obs > 0) & (ref > 0)
        if mask.sum() < 10:
            continue
        logR = np.log2((obs[mask] / lib_i) / (ref[mask] / lib_ref))
        absE = 0.5 * (np.log2(obs[mask] / lib_i) + np.log2(ref[mask] / lib_ref))
        v = (lib_i - obs[mask]) / (lib_i * obs[mask]) + (lib_ref - ref[mask]) / (lib_ref * ref[mask])
        n = len(logR)
        loL = int(np.floor(n * 0.30)) + 1
        hiL = n + 1 - loL
        loS = int(np.floor(n * 0.05)) + 1
        hiS = n + 1 - loS
        rM = stats.rankdata(logR)
        rA = stats.rankdata(absE)
        keep = (
            (rM >= loL) & (rM <= hiL) & (rA >= loS) & (rA <= hiS)
            & np.isfinite(logR) & np.isfinite(absE) & (v > 0)
        )
        if keep.sum() < 5:
            continue
        w = 1.0 / v[keep]
        factors[i] = 2.0 ** (np.sum(w * logR[keep]) / np.sum(w))
    factors /= np.exp(np.mean(np.log(factors)))
    return factors


def voom_logcpm_and_weights(
    counts: np.ndarray,
    X_design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = counts.sum(axis=1)
    nf = calc_norm_factors_tmm(counts)
    eff_lib = lib * nf
    y = np.log2((counts + 0.5) / (eff_lib[:, None] + 1.0) * 1e6)
    N, _ = y.shape
    p = int(np.linalg.matrix_rank(X_design))
    df_res = N - p
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    fitted = X_design @ beta
    resid = y - fitted
    s_g = np.sqrt(np.sum(resid ** 2, axis=0) / df_res)
    sx = y.mean(axis=0) + np.mean(np.log2(eff_lib + 1.0)) - np.log2(1e6)
    sy = np.sqrt(np.maximum(s_g, 1e-8))
    ord_x = np.argsort(sx)
    sm = lowess(sy[ord_x], sx[ord_x], frac=0.5, return_sorted=True)
    ux, u_idx = np.unique(sm[:, 0], return_index=True)
    uy = sm[u_idx, 1]
    fitted_count = fitted + np.log2(eff_lib[:, None] + 1.0) - np.log2(1e6)
    pred_sy = np.interp(fitted_count, ux, uy)
    weights = 1.0 / np.maximum(pred_sy, 1e-4) ** 4
    return y, weights, eff_lib


def voom_dream_weights(
    counts: np.ndarray,
    X_design: np.ndarray,
    Z_d: np.ndarray,
    Z_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mixed-model residual precision weights (voomWithDreamWeights) accounting for donor & village."""
    lib = counts.sum(axis=1)
    nf = calc_norm_factors_tmm(counts)
    eff_lib = lib * nf
    y = np.log2((counts + 0.5) / (eff_lib[:, None] + 1.0) * 1e6)
    X_full = np.hstack([X_design, Z_d[:, 1:], Z_v[:, 1:]])
    N, _ = y.shape
    p_full = int(np.linalg.matrix_rank(X_full))
    df_res = max(1, N - p_full)
    beta, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    fitted = X_full @ beta
    resid = y - fitted
    s_g = np.sqrt(np.sum(resid ** 2, axis=0) / df_res)
    sx = y.mean(axis=0) + np.mean(np.log2(eff_lib + 1.0)) - np.log2(1e6)
    sy = np.sqrt(np.maximum(s_g, 1e-8))
    ord_x = np.argsort(sx)
    sm = lowess(sy[ord_x], sx[ord_x], frac=0.5, return_sorted=True)
    ux, u_idx = np.unique(sm[:, 0], return_index=True)
    uy = sm[u_idx, 1]
    fitted_count = fitted + np.log2(eff_lib[:, None] + 1.0) - np.log2(1e6)
    pred_sy = np.interp(fitted_count, ux, uy)
    weights = 1.0 / np.maximum(pred_sy, 1e-4) ** 4
    return y, weights, eff_lib


def edger_logcpm(
    counts: np.ndarray,
    prior_count: float = 2.0,
) -> np.ndarray:
    """Exact edgeR::cpm(log=TRUE, prior.count=prior_count) with TMM effective library sizes."""
    lib = counts.sum(axis=1)
    nf = calc_norm_factors_tmm(counts)
    eff_lib = lib * nf
    scaled_prior = prior_count * eff_lib / float(eff_lib.mean())
    return np.log2((counts + scaled_prior[:, None]) / (eff_lib[:, None] + 2.0 * scaled_prior[:, None]) * 1e6)


def squeeze_var(s2: np.ndarray, df: float | np.ndarray) -> tuple[np.ndarray, float, float]:
    s2 = np.maximum(np.asarray(s2, dtype=np.float64), 1e-12)
    df_arr = np.full_like(s2, float(df)) if np.ndim(df) == 0 else np.asarray(df, dtype=np.float64)
    z = np.log(s2)
    e = z - special.digamma(df_arr / 2.0) + np.log(df_arr / 2.0)
    emean = float(np.mean(e))
    evar = float(np.mean((e - emean) ** 2) - np.mean(special.polygamma(1, df_arr / 2.0)))
    if evar <= 1e-6:
        d0 = 1e6
        s02 = float(np.exp(emean))
    else:
        x_sol = float(optimize.brentq(lambda x: float(special.polygamma(1, x) - evar), 1e-4, 1e4))
        d0 = 2.0 * x_sol
        s02 = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    s2_post = (d0 * s02 + df_arr * s2) / (d0 + df_arr)
    return s2_post, d0, s02


def build_dream_design(
    pb_counts: np.ndarray,
    dz_meta: pd.DataFrame,
    donor_meta: pd.DataFrame,
    gene_names: np.ndarray,
    *,
    donor_subset: set[str] | None = None,
    use_dz_tech: bool = True,
    min_cpm: float = 0.5,
    min_prop: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str], np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Filter to all-zone donors and expressed genes, and build dream X, Z_d, Z_v."""
    meta = dz_meta.copy()
    meta["zone_str"] = meta["zone"].astype(str)
    n_z = meta["zone_str"].nunique()
    dz_cnt = meta.groupby("donor_id", observed=True)["zone_str"].nunique()
    keep_d = set(dz_cnt[dz_cnt == n_z].index)
    if donor_subset is not None:
        keep_d &= donor_subset
    km = meta["donor_id"].isin(keep_d).to_numpy()
    counts = pb_counts[km]
    meta = meta.loc[km].reset_index(drop=True)
    zones = sorted(meta["zone_str"].unique())

    lib = counts.sum(axis=1)
    cpm = counts / np.maximum(lib[:, None], 1.0) * 1e6
    g_keep = (cpm >= min_cpm).mean(axis=0) >= min_prop
    counts_f = counts[:, g_keep]
    genes_f = gene_names[g_keep]

    N = len(meta)
    cols: list[np.ndarray] = []
    age_idx: list[int] = []
    for z in zones:
        cols.append((meta["zone_str"] == z).to_numpy(dtype=np.float64))
    for pc in ("PC1", "PC2", "PC3", "PC4", "PC5"):
        v = meta[pc].to_numpy(dtype=np.float64)
        cols.append((v - v.mean()) / (v.std() + 1e-12))
    for tc in ("pct_intronic", "pct_mt", "frac_contamination"):
        v = (
            meta[tc].to_numpy(dtype=np.float64)
            if use_dz_tech
            else meta["donor_id"].map(donor_meta[tc]).to_numpy(dtype=np.float64)
        )
        cols.append((v - v.mean()) / (v.std() + 1e-12))
    logumi = (
        np.log10(lib + 1.0)
        if use_dz_tech
        else np.log10(meta["donor_id"].map(donor_meta["mean_n_counts"]).to_numpy(dtype=np.float64) + 1.0)
    )
    cols.append((logumi - logumi.mean()) / (logumi.std() + 1e-12))
    for sv in sorted(meta["imputed_sex"].unique())[1:]:
        cols.append((meta["imputed_sex"] == sv).to_numpy(dtype=np.float64))
    for av in sorted(meta["single_cell_assay"].unique())[1:]:
        cols.append((meta["single_cell_assay"] == av).to_numpy(dtype=np.float64))
    for bv in sorted(meta["biobank"].unique())[1:]:
        cols.append((meta["biobank"] == bv).to_numpy(dtype=np.float64))
    age_dec = meta["age"].to_numpy(dtype=np.float64) / 10.0
    for z in zones:
        age_idx.append(len(cols))
        cols.append((meta["zone_str"] == z).to_numpy(dtype=np.float64) * age_dec)

    X = np.column_stack(cols)
    donors = sorted(meta["donor_id"].unique())
    Z_d = np.zeros((N, len(donors)), dtype=np.float64)
    Z_d[np.arange(N), pd.Categorical(meta["donor_id"], categories=donors).codes] = 1.0
    villages = sorted(meta["village"].unique())
    Z_v = np.zeros((N, len(villages)), dtype=np.float64)
    Z_v[np.arange(N), pd.Categorical(meta["village"], categories=villages).codes] = 1.0
    return counts_f, genes_f, meta, zones, X, age_idx, Z_d, Z_v


def _fit_reml_chunk(args: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Y_chunk, W_chunk, X, Z_d, Z_v, age_idx = args
    N, Gc = Y_chunk.shape
    p = X.shape[1]
    qd, qv = Z_d.shape[1], Z_v.shape[1]
    Z = np.hstack([Z_d, Z_v])
    q = qd + qv
    k_age = len(age_idx)
    c_mean = np.zeros(p, dtype=np.float64)
    c_mean[age_idx] = 1.0 / k_age

    betas = np.zeros((Gc, k_age), dtype=np.float64)
    ses = np.zeros((Gc, k_age), dtype=np.float64)
    m_b = np.zeros(Gc, dtype=np.float64)
    m_s = np.zeros(Gc, dtype=np.float64)
    s2s = np.zeros(Gc, dtype=np.float64)
    thetas = np.zeros((Gc, 2), dtype=np.float64)
    eye_p = np.eye(p, dtype=np.float64)

    for g in range(Gc):
        y = Y_chunk[:, g]
        w = W_chunk[:, g]
        Xw = X * w[:, None]
        Zw = Z * w[:, None]
        XtWX = X.T @ Xw
        XtWy = Xw.T @ y
        ZtWX = Z.T @ Xw
        ZtWZ = Z.T @ Zw
        ZtWy = Zw.T @ y
        yWy = float(np.dot(y * w, y))

        def eval_reml(t1: float, t2: float):
            d_inv = np.empty(q, dtype=np.float64)
            d_inv[:qd] = 1.0 / t1
            d_inv[qd:] = 1.0 / t2
            M = ZtWZ.copy()
            M[np.diag_indices(q)] += d_inv
            L = linalg.cholesky(M, lower=True, check_finite=False)
            A = linalg.solve_triangular(L, ZtWX, lower=True, check_finite=False)
            b_vec = linalg.solve_triangular(L, ZtWy, lower=True, check_finite=False)
            XtViX = XtWX - A.T @ A
            XtViX[np.diag_indices(p)] += 1e-9
            XtViy = XtWy - A.T @ b_vec
            Lx = linalg.cholesky(XtViX, lower=True, check_finite=False)
            beta = linalg.cho_solve((Lx, True), XtViy, check_finite=False)
            rss = max(1e-12, yWy - float(np.dot(b_vec, b_vec)) - float(np.dot(XtViy, beta)))
            nll = 0.5 * (
                2.0 * np.sum(np.log(np.diag(L)))
                + qd * np.log(t1)
                + qv * np.log(t2)
                + 2.0 * np.sum(np.log(np.diag(Lx)))
                + (N - p) * np.log(rss)
            )
            return nll, Lx, beta, rss

        def neg_reml(lt):
            try:
                return eval_reml(float(np.exp(np.clip(lt[0], -12.0, 6.0))), float(np.exp(np.clip(lt[1], -12.0, 6.0))))[0]
            except linalg.LinAlgError:
                return 1e12

        best_th = np.array([-2.0, -3.0])
        best_val = neg_reml(best_th)
        for l1 in (-6.0, -2.0, 0.0):
            for l2 in (-6.0, -2.0):
                val = neg_reml((l1, l2))
                if val < best_val:
                    best_val = val
                    best_th = np.array([l1, l2])
        res = optimize.minimize(
            neg_reml, best_th, method="L-BFGS-B", bounds=[(-12.0, 6.0), (-12.0, 6.0)],
            options={"maxiter": 20, "ftol": 1e-5},
        )
        t1, t2 = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
        try:
            _, Lx, beta, rss = eval_reml(t1, t2)
        except linalg.LinAlgError:
            t1, t2 = 1e-5, 1e-5
            _, Lx, beta, rss = eval_reml(t1, t2)
        cov_u = linalg.cho_solve((Lx, True), eye_p, check_finite=False)
        betas[g] = beta[age_idx]
        ses[g] = np.sqrt(np.maximum(np.diag(cov_u)[age_idx], 1e-12))
        m_b[g] = float(np.dot(c_mean, beta))
        m_s[g] = float(np.sqrt(max(float(c_mean @ cov_u @ c_mean), 1e-12)))
        s2s[g] = rss / (N - p)
        thetas[g] = (t1, t2)
    return betas, ses, m_b, m_s, s2s, thetas


def fit_dream_reml(
    y: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    Z_d: np.ndarray,
    Z_v: np.ndarray,
    age_idx: list[int],
) -> dict:
    N, G = y.shape
    p = X.shape[1]
    n_w = _n_workers(16)
    chunks = [c for c in np.array_split(np.arange(G), max(1, n_w * 4)) if len(c) > 0]
    tasks = [(y[:, c], w[:, c], X, Z_d, Z_v, age_idx) for c in chunks]
    bl, sl, mbl, msl, s2l, thl = [], [], [], [], [], []
    if n_w > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            for b, s, mb, ms, s2, th in ex.map(_fit_reml_chunk, tasks):
                bl.append(b); sl.append(s); mbl.append(mb); msl.append(ms); s2l.append(s2); thl.append(th)
    else:
        for t in tasks:
            b, s, mb, ms, s2, th = _fit_reml_chunk(t)
            bl.append(b); sl.append(s); mbl.append(mb); msl.append(ms); s2l.append(s2); thl.append(th)

    betas = np.vstack(bl)
    se_u = np.vstack(sl)
    m_b = np.concatenate(mbl)
    m_su = np.concatenate(msl)
    s2 = np.concatenate(s2l)
    thetas = np.vstack(thl)
    df = np.full(G, float(N - p), dtype=np.float64)
    s2_post, d0, s02 = squeeze_var(s2, df)
    se_mod = se_u * np.sqrt(s2_post)[:, None]
    m_se_mod = m_su * np.sqrt(s2_post)
    df_tot = df + d0
    pvals = 2.0 * stats.t.sf(np.abs(betas / se_mod), df=df_tot[:, None])
    padj = np.column_stack([multipletests(pvals[:, j], method="fdr_bh")[1] for j in range(pvals.shape[1])])
    m_pvals = 2.0 * stats.t.sf(np.abs(m_b / m_se_mod), df=df_tot)
    m_padj = multipletests(m_pvals, method="fdr_bh")[1]
    return {
        "betas": betas,
        "se_mod": se_mod,
        "pvals": pvals,
        "padj": padj,
        "m_beta": m_b,
        "m_se_mod": m_se_mod,
        "m_padj": m_padj,
        "d0": float(d0),
        "s02": float(s02),
        "thetas": thetas,
    }


def trade_twi(
    betahat: np.ndarray,
    sebetahat: np.ndarray,
    n_grid: int = 25,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> float:
    """TRADE univariate transcriptome-wide impact via zero-centered normal mixture EM."""
    b = np.asarray(betahat, dtype=np.float64)
    se = np.asarray(sebetahat, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
    b, se = b[ok], se[ok]
    se2 = se ** 2
    s_min = max(1e-4, float(np.min(se)) / 10.0)
    s_max = max(float(np.max(np.abs(b))) * 2.0, s_min * 100.0)
    sigmas = np.concatenate([[0.0], np.geomspace(s_min, s_max, n_grid - 1)])
    sig2 = sigmas ** 2
    tot_var = se2[:, None] + sig2[None, :]
    logL = -0.5 * (np.log(2.0 * np.pi * tot_var) + (b[:, None] ** 2) / tot_var)
    logL_max = logL.max(axis=1, keepdims=True)
    L = np.exp(logL - logL_max)
    pi = np.full(n_grid, 0.5 / (n_grid - 1), dtype=np.float64)
    pi[0] = 0.5
    prev_ll = -np.inf
    for _ in range(max_iter):
        denom = np.maximum(L @ pi, 1e-300)
        ll = float(np.sum(np.log(denom) + logL_max[:, 0]))
        pi = np.maximum(((L * pi[None, :]) / denom[:, None]).mean(axis=0), 1e-12)
        pi /= pi.sum()
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    return float(np.sum(pi * sig2))
