# SPDX-License-Identifier: MIT
"""Shared pure-Python streaming pseudobulk, elastic-net aging clock, and scaled-t GAM helpers for Figure 5."""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MOST_SPECIFIC_TO_CANON = {
    "STR_D1_matrix_SPN": "SPN_D1_matrix",
    "STR_D1_striosome_SPN": "SPN_D1_striosome",
    "STR_D2_matrix_SPN": "SPN_D2_matrix",
    "STR_D2_striosome_SPN": "SPN_D2_striosome",
    "TAC3-PLPP4_GABA": "GABA_TAC3-PLPP4",
    "FS_PTHLH-PVALB_GABA": "GABA_PTHLH-PVALB",
    "astrocyte": "astrocyte",
    "OPC": "OPC",
    "oligodendrocyte": "oligodendrocyte",
    "microglia": "microglia",
}

CAH_10_ORDER = [
    "SPN_D2_striosome",
    "SPN_D1_matrix",
    "SPN_D2_matrix",
    "SPN_D1_striosome",
    "GABA_PTHLH-PVALB",
    "GABA_TAC3-PLPP4",
    "astrocyte",
    "oligodendrocyte",
    "microglia",
    "OPC",
]

DISPLAY_NAME = {
    "SPN_D2_striosome": "SPN D2 striosome",
    "SPN_D1_matrix": "SPN D1 matrix",
    "SPN_D2_matrix": "SPN D2 matrix",
    "SPN_D1_striosome": "SPN D1 striosome",
    "SPN_D1": "SPN D1",
    "GABA_PTHLH-PVALB": "GABA PTHLH-PVALB",
    "GABA_TAC3-PLPP4": "GABA TAC3-PLPP4",
    "astrocyte": "astrocyte",
    "oligodendrocyte": "oligodendrocyte",
    "microglia": "microglia",
    "OPC": "OPC",
}


def get_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def get_n_workers(default_cap: int = 16) -> int:
    raw = os.environ.get("RP_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK") or str(os.cpu_count() or 1)
    try:
        n = int(raw)
    except ValueError:
        n = 1
    return max(1, min(n, default_cap))


def write_metrics(out_dir: Path, metrics: dict) -> None:
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (np.floating, float)):
            clean[k] = float(v)
        elif isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            clean[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            clean[k] = bool(v)
        else:
            clean[k] = v
    (out_dir / "metrics.json").write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n")


def is_true_flag(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool)
    return series.astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(dtype=bool)


def load_gencode_v43_chr(gtf_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Parse GENCODE v43 gzipped GTF to map Ensembl gene_id (version-stripped) and gene_name to chromosome."""
    gid_re = re.compile(r'gene_id "([^"]+)"')
    gname_re = re.compile(r'gene_name "([^"]+)"')
    gid_to_chr: dict[str, str] = {}
    sym_to_chr: dict[str, str] = {}
    with gzip.open(gtf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            attrs = parts[8]
            mg = gid_re.search(attrs)
            if mg:
                gid_base = mg.group(1).split(".")[0]
                if gid_base not in gid_to_chr:
                    gid_to_chr[gid_base] = chrom
            mn = gname_re.search(attrs)
            if mn:
                sym = mn.group(1)
                if sym not in sym_to_chr:
                    sym_to_chr[sym] = chrom
    return gid_to_chr, sym_to_chr


def stream_cah_donor_pseudobulk(
    data_dir: Path,
    target_cell_types: Iterable[str],
    gtf_path: Path | None = None,
    chunk_rows: int = 10000,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, np.ndarray], pd.DataFrame]:
    """Stream the 16 CaH .h5ad files via h5py CSR chunks and collapse raw integer UMI counts per (donor, cell_type)."""
    import h5py
    from anndata.io import read_elem

    target_set = set(target_cell_types)
    need_spn_d1_pool = "SPN_D1" in target_set
    ms_wanted = {k: v for k, v in MOST_SPECIFIC_TO_CANON.items() if v in target_set}

    h5ads = sorted(data_dir.glob("*_CaH*.h5ad"), key=lambda p: p.name)
    if len(h5ads) != 16:
        raise RuntimeError(f"Expected 16 CaH .h5ad files in {data_dir}, found {len(h5ads)}")

    # Pass 1: Build deterministic unified Ensembl gene universe across the 16 CaH files
    gene_id_to_sym: dict[str, str] = {}
    for p in h5ads:
        with h5py.File(p, "r") as f:
            v = read_elem(f["var"])
            gids = v.index.astype(str).tolist()
            gsyms = v["gene_symbol"].astype(str).tolist() if "gene_symbol" in v.columns else gids
            for gid, gsym in zip(gids, gsyms):
                if gid not in gene_id_to_sym:
                    gene_id_to_sym[gid] = gsym

    all_gids = sorted(gene_id_to_sym.keys())
    gid_to_idx = {g: i for i, g in enumerate(all_gids)}
    n_genes = len(all_gids)

    gene_df = pd.DataFrame({
        "gene_id": all_gids,
        "gene_symbol": [gene_id_to_sym[g] for g in all_gids],
    })
    if gtf_path is not None:
        gid_to_chr, sym_to_chr = load_gencode_v43_chr(gtf_path)
        gene_df["chr"] = [
            gid_to_chr.get(g.split(".")[0], sym_to_chr.get(gene_id_to_sym[g], "UNMAPPED"))
            for g in all_gids
        ]

    # Pass 2: Chunked CSR streaming per file
    pb_counts: dict[tuple[str, str], np.ndarray] = {}
    donor_age: dict[str, float] = {}
    checked_integers = False

    for p in h5ads:
        with h5py.File(p, "r") as f:
            obs = read_elem(f["obs"])
            v = read_elem(f["var"])

            reg = obs["brain_region_abbreviation"].astype(str).to_numpy()
            keep = (
                (reg == "CaH")
                & (~is_true_flag(obs["ctp_outlier_donor"]))
                & (~is_true_flag(obs["ctp_outlier_sample"]))
                & (~is_true_flag(obs["gex_outlier_donor"]))
                & (~is_true_flag(obs["gex_outlier_donor_cell_type"]))
                & (obs["n_nuclei_donor_village_exclude"].astype(str).to_numpy() == "NA")
            )
            ms = obs["annotation_most_specific"].astype(str).to_numpy()
            sc = obs["annotation_sub_class"].astype(str).to_numpy()
            in_ms = np.isin(ms, list(ms_wanted.keys()))
            in_d1 = (sc == "STR_D1_SPN") if need_spn_d1_pool else np.zeros(len(obs), dtype=bool)
            active = keep & (in_ms | in_d1)
            if not np.any(active):
                continue

            file_gids = v.index.astype(str).tolist()
            col_map = np.array([gid_to_idx[g] for g in file_gids], dtype=np.int32)
            donors_arr = obs["donor_internal_id"].astype(str).to_numpy()
            ages_arr = obs["age"].to_numpy(dtype=np.float64)

            # Record donor ages
            act_rows = np.where(active)[0]
            for r in act_rows:
                d_id = donors_arr[r]
                if d_id not in donor_age:
                    donor_age[d_id] = float(ages_arr[r])

            # Build per-cell target keys for active rows
            # Map each active row to 1 or 2 (donor, ct) buckets
            x_grp = f["X"]
            indptr = x_grp["indptr"][:]
            data_ds = x_grp["data"]
            indices_ds = x_grp["indices"]
            n_obs = len(obs)

            for r0 in range(0, n_obs, chunk_rows):
                r1 = min(r0 + chunk_rows, n_obs)
                chunk_active = np.where(active[r0:r1])[0]
                if len(chunk_active) == 0:
                    continue
                p0 = int(indptr[r0])
                p1 = int(indptr[r1])
                c_data = data_ds[p0:p1]
                c_indices = indices_ds[p0:p1]
                if not checked_integers and len(c_data) > 0:
                    sample_vals = c_data[: min(len(c_data), 10000)]
                    if not np.all(sample_vals == np.floor(sample_vals)):
                        raise ValueError(f"Non-integer counts detected in {p.name}")
                    checked_integers = True

                local_indptr = indptr[r0 : r1 + 1] - p0
                for lr in chunk_active:
                    gr = r0 + int(lr)
                    a0 = int(local_indptr[lr])
                    a1 = int(local_indptr[lr + 1])
                    if a0 == a1:
                        continue
                    cols = col_map[c_indices[a0:a1]]
                    vals = np.rint(c_data[a0:a1]).astype(np.int64)
                    d_id = donors_arr[gr]
                    if in_ms[gr]:
                        ct = ms_wanted[ms[gr]]
                        key = (d_id, ct)
                        buf = pb_counts.get(key)
                        if buf is None:
                            buf = np.zeros(n_genes, dtype=np.int64)
                            pb_counts[key] = buf
                        buf[cols] += vals
                    if in_d1[gr]:
                        key = (d_id, "SPN_D1")
                        buf = pb_counts.get(key)
                        if buf is None:
                            buf = np.zeros(n_genes, dtype=np.int64)
                            pb_counts[key] = buf
                        buf[cols] += vals

    counts_by_ct: dict[str, np.ndarray] = {}
    donors_by_ct: dict[str, list[str]] = {}
    ages_by_ct: dict[str, np.ndarray] = {}
    for ct in sorted(target_set):
        dons = sorted(d for (d, c) in pb_counts.keys() if c == ct)
        mat = np.zeros((n_genes, len(dons)), dtype=np.float64)
        for j, d in enumerate(dons):
            mat[:, j] = pb_counts[(d, ct)]
        counts_by_ct[ct] = mat
        donors_by_ct[ct] = dons
        ages_by_ct[ct] = np.array([donor_age[d] for d in dons], dtype=np.float64)

    return counts_by_ct, donors_by_ct, ages_by_ct, gene_df


def calc_tmm_norm_factors(counts: np.ndarray) -> np.ndarray:
    """Exact Robinson-Oshlack edgeR::calcNormFactors(method='TMM')."""
    from scipy import stats

    counts = np.asarray(counts, dtype=np.float64)
    lib_sizes = counts.sum(axis=0)
    keep = counts.sum(axis=1) > 0
    Y = counts[keep, :]
    n_samp = Y.shape[1]
    f75 = np.quantile(Y / lib_sizes[None, :], 0.75, axis=0)
    if np.median(f75) < 1e-20:
        ref_col = int(np.argmax(np.sqrt(Y).sum(axis=0)))
    else:
        ref_col = int(np.argmin(np.abs(f75 - np.mean(f75))))
    ref, n_ref = Y[:, ref_col], lib_sizes[ref_col]
    f = np.ones(n_samp, dtype=np.float64)
    for j in range(n_samp):
        if j == ref_col:
            continue
        obs, n_obs = Y[:, j], lib_sizes[j]
        fin = (obs > 0) & (ref > 0)
        if fin.sum() < 10:
            continue
        o_f, r_f = obs[fin], ref[fin]
        logR = np.log2((o_f / n_obs) / (r_f / n_ref))
        absE = 0.5 * (np.log2(o_f / n_obs) + np.log2(r_f / n_ref))
        v = (n_obs - o_f) / (n_obs * o_f) + (n_ref - r_f) / (n_ref * r_f)
        ok = np.isfinite(logR) & np.isfinite(absE) & (absE > -1e10)
        logR, absE, v = logR[ok], absE[ok], v[ok]
        n_ok = len(logR)
        if n_ok < 10:
            continue
        lo_m = int(np.floor(n_ok * 0.30)) + 1
        hi_m = n_ok + 1 - lo_m
        lo_a = int(np.floor(n_ok * 0.05)) + 1
        hi_a = n_ok + 1 - lo_a
        r_m = stats.rankdata(logR, method="average")
        r_a = stats.rankdata(absE, method="average")
        kt = (r_m >= lo_m) & (r_m <= hi_m) & (r_a >= lo_a) & (r_a <= hi_a)
        if kt.sum() < 5:
            continue
        f[j] = 2.0 ** (np.sum(logR[kt] / v[kt]) / np.sum(1.0 / v[kt]))
    f /= np.exp(np.mean(np.log(f)))
    return f


def edger_logcpm(
    counts: np.ndarray,
    lib_sizes: np.ndarray | None = None,
    norm_factors: np.ndarray | None = None,
    prior_count: float = 1.0,
) -> np.ndarray:
    """Exact edgeR::cpm(dge, log=TRUE, prior.count=1) with optional pre-computed lib.size and TMM norm.factors."""
    lib = counts.sum(axis=0).astype(np.float64) if lib_sizes is None else np.asarray(lib_sizes, dtype=np.float64)
    nf = calc_tmm_norm_factors(counts) if norm_factors is None else np.asarray(norm_factors, dtype=np.float64)
    eff_lib = lib * nf
    mean_lib = eff_lib.mean()
    scaled_prior = prior_count * eff_lib / mean_lib
    adj_lib = eff_lib + 2.0 * scaled_prior
    return np.log2((counts + scaled_prior[None, :]) / adj_lib[None, :] * 1e6)


def _apportion_round(counts: np.ndarray, total_target: int) -> np.ndarray:
    raw = counts / counts.sum() * total_target
    fl = np.floor(raw).astype(int)
    rem = total_target - int(fl.sum())
    if rem > 0:
        order = np.argsort(-(raw - fl), kind="mergesort")
        fl[order[:rem]] += 1
    return fl


def make_stratified_split(
    ages: np.ndarray,
    rng: np.random.Generator,
    test_frac: float = 0.2,
    n_bins: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(ages)
    n_test = max(1, int(round(n * test_frac)))
    qs = np.quantile(ages, np.linspace(0.0, 1.0, n_bins + 1))
    qs[0] -= 1e-6
    qs[-1] += 1e-6
    bins = np.digitize(ages, qs[1:-1])
    bin_counts = np.array([(bins == b).sum() for b in range(n_bins)], dtype=float)
    n_per_bin = _apportion_round(bin_counts, n_test)
    test_idx = []
    for b in range(n_bins):
        members = np.where(bins == b)[0]
        k = min(int(n_per_bin[b]), len(members))
        if k > 0:
            test_idx.append(rng.choice(members, size=k, replace=False))
    test_arr = np.concatenate(test_idx)
    mask = np.zeros(n, dtype=bool)
    mask[test_arr] = True
    return np.where(~mask)[0], np.where(mask)[0]


def fit_enet_mae_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rng: np.random.Generator,
    l1_ratio: float = 0.5,
    n_folds: int = 10,
    n_alphas: int = 100,
    eps: float = 1e-2,
    max_iter: int = 500,
    tol: float = 1e-3,
    center_folds: bool = True,
    fold_avg_cvm: bool = True,
) -> tuple[float, np.ndarray]:
    import warnings
    from sklearn.linear_model import enet_path

    n = X_tr.shape[0]
    x_mean = X_tr.mean(axis=0) if center_folds else np.zeros(X_tr.shape[1], dtype=np.float64)
    Xc = np.asfortranarray(X_tr - x_mean if center_folds else X_tr)
    y_mean = float(y_tr.mean())
    yc = y_tr - y_mean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alphas, coefs_full, _ = enet_path(
            Xc, yc, l1_ratio=l1_ratio, alphas=n_alphas, eps=eps, max_iter=max_iter, tol=tol, copy_X=False
        )
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_folds)
        mae_folds = np.zeros((n_folds, len(alphas)), dtype=np.float64)
        mae_sum = np.zeros(len(alphas), dtype=np.float64)
        for f_idx in range(n_folds):
            val_i = folds[f_idx]
            tr_i = np.setdiff1d(perm, val_i, assume_unique=True)
            yf_mean = float(y_tr[tr_i].mean())
            if center_folds:
                xf_mean = X_tr[tr_i].mean(axis=0)
                Xf = np.asfortranarray(X_tr[tr_i] - xf_mean)
                _, coefs_f, _ = enet_path(
                    Xf, y_tr[tr_i] - yf_mean,
                    l1_ratio=l1_ratio, alphas=alphas, max_iter=max_iter, tol=tol, copy_X=False,
                )
                preds = yf_mean + (X_tr[val_i] - xf_mean) @ coefs_f
            else:
                Xf = np.asfortranarray(X_tr[tr_i])
                _, coefs_f, _ = enet_path(
                    Xf, y_tr[tr_i] - yf_mean,
                    l1_ratio=l1_ratio, alphas=alphas, max_iter=max_iter, tol=tol, copy_X=False,
                )
                preds = yf_mean + X_tr[val_i] @ coefs_f
            ae = np.abs(preds - y_tr[val_i, None])
            mae_folds[f_idx] = ae.mean(axis=0)
            mae_sum += ae.sum(axis=0)
    cvm = mae_folds.mean(axis=0) if fold_avg_cvm else (mae_sum / n)
    best_k = int(np.argmin(cvm))
    beta = coefs_full[:, best_k]
    intercept = float(y_mean - (x_mean if center_folds else X_tr.mean(axis=0)) @ beta)
    return intercept, beta


def fit_scaled_t_cr_gam(x: np.ndarray, y: np.ndarray, k: int = 5) -> dict:
    """Pure-Python natural cubic regression spline (k=5, bs='cr') with scaled Student-t likelihood (REML)."""
    from scipy import interpolate, optimize, special

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    knots = np.quantile(x, np.linspace(0.0, 1.0, k))
    B = np.zeros((len(x), k), dtype=np.float64)
    grid = np.linspace(knots[0], knots[-1], 200)
    B2_grid = np.zeros((len(grid), k), dtype=np.float64)
    splines = []
    for j in range(k):
        ej = np.zeros(k)
        ej[j] = 1.0
        cs = interpolate.CubicSpline(knots, ej, bc_type="natural")
        splines.append(cs)
        B[:, j] = cs(x)
        B2_grid[:, j] = cs(grid, 2)
    dt = grid[1] - grid[0]
    w_trap = np.ones(len(grid))
    w_trap[0] = w_trap[-1] = 0.5
    S = (B2_grid.T * (w_trap * dt)) @ B2_grid
    eigS = np.linalg.eigvalsh(S)
    pos_eig = eigS[eigS > 1e-10]
    r_S = len(pos_eig)
    logdet_S_pos = float(np.sum(np.log(pos_eig)))

    def eval_pred(x_new: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_new, dtype=np.float64)
        Bn = np.column_stack([cs(x_arr) for cs in splines])
        return Bn @ gamma

    gamma_init, *_ = np.linalg.lstsq(B, y, rcond=None)
    sig0 = float(np.std(y - B @ gamma_init))

    def inner_map(lam: float, sigma: float, nu: float, g0: np.ndarray):
        def neg_post(g: np.ndarray) -> float:
            r = (y - B @ g) / sigma
            nll = 0.5 * (nu + 1.0) * np.sum(np.log1p((r * r) / nu))
            return float(nll + 0.5 * lam * (g @ S @ g))

        def grad(g: np.ndarray) -> np.ndarray:
            r = (y - B @ g) / sigma
            w = (nu + 1.0) / (nu + r * r)
            return -(B.T @ (w * r)) / sigma + lam * (S @ g)

        res = optimize.minimize(neg_post, g0, jac=grad, method="BFGS", options={"gtol": 1e-9})
        g = res.x
        r = (y - B @ g) / sigma
        denom = nu + r * r
        h_diag = ((nu + 1.0) / (sigma * sigma)) * (nu - r * r) / (denom * denom)
        H = (B.T * h_diag) @ B + lam * S
        return g, H

    g_cache = [gamma_init]

    def neg_reml(theta: np.ndarray) -> float:
        log_lam = float(np.clip(theta[0], -10.0, 15.0))
        log_sig = float(np.clip(theta[1], -6.0, 4.0))
        log_nu_m2 = float(np.clip(theta[2], -3.0, 6.0))
        lam = np.exp(log_lam)
        sigma = np.exp(log_sig)
        nu = 2.0 + np.exp(log_nu_m2)
        g, H = inner_map(lam, sigma, nu, g_cache[0])
        sign, logdet_H = np.linalg.slogdet(H)
        if sign <= 0:
            return 1e12
        r = (y - B @ g) / sigma
        ll = (
            len(y) * (special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu) - log_sig)
            - 0.5 * (nu + 1.0) * np.sum(np.log1p((r * r) / nu))
        )
        pen = 0.5 * lam * float(g @ S @ g)
        nreml = -ll + pen + 0.5 * logdet_H - 0.5 * (r_S * log_lam + logdet_S_pos)
        if np.isfinite(nreml):
            g_cache[0] = g
            return float(nreml)
        return 1e12

    opt = optimize.minimize(
        neg_reml,
        np.array([np.log(10.0), np.log(max(sig0, 0.1)), np.log(8.0)]),
        method="Nelder-Mead",
        options={"maxiter": 400},
    )
    lam_h = float(np.exp(np.clip(opt.x[0], -10.0, 15.0)))
    sig_h = float(np.exp(np.clip(opt.x[1], -6.0, 4.0)))
    nu_h = float(2.0 + np.exp(np.clip(opt.x[2], -3.0, 6.0)))
    gamma_hat, _ = inner_map(lam_h, sig_h, nu_h, g_cache[0])
    return {
        "gamma": gamma_hat,
        "lam": lam_h,
        "sigma": sig_h,
        "nu": nu_h,
        "predict": lambda x_new: eval_pred(x_new, gamma_hat),
    }


_MC_COUNTS = None
_MC_LIB = None
_MC_NF = None
_MC_AGES = None
_MC_BASE_SEED = 42


def _init_mc_worker(
    counts: np.ndarray,
    lib_sizes: np.ndarray,
    norm_factors: np.ndarray,
    ages_dec: np.ndarray,
    base_seed: int,
) -> None:
    global _MC_COUNTS, _MC_LIB, _MC_NF, _MC_AGES, _MC_BASE_SEED
    _MC_COUNTS = counts
    _MC_LIB = lib_sizes
    _MC_NF = norm_factors
    _MC_AGES = ages_dec
    _MC_BASE_SEED = int(base_seed)


def _run_one_mc_iter(mc_i: int) -> tuple[int, np.ndarray, np.ndarray]:
    counts = _MC_COUNTS
    lib = _MC_LIB
    nf = _MC_NF
    ages_dec = _MC_AGES
    rng = np.random.default_rng(_MC_BASE_SEED + int(mc_i))
    tr_idx, te_idx = make_stratified_split(ages_dec, rng, test_frac=0.2, n_bins=5)
    # Match author donor_age_prediction.R + age_model_fit_core.R:
    # compute edgeR::cpm(log=TRUE, prior.count=1) separately on dge_train and dge_test
    # retaining the TMM norm.factors computed in filter_top_expressed_genes().
    lcpm_tr = edger_logcpm(counts[:, tr_idx], lib_sizes=lib[tr_idx], norm_factors=nf[tr_idx], prior_count=1.0)
    lcpm_te = edger_logcpm(counts[:, te_idx], lib_sizes=lib[te_idx], norm_factors=nf[te_idx], prior_count=1.0)
    X_tr_raw = lcpm_tr.T
    X_te_raw = lcpm_te.T
    mu = X_tr_raw.mean(axis=0)
    sd = X_tr_raw.std(axis=0, ddof=1)
    valid = sd > 1e-8
    X_tr = (X_tr_raw[:, valid] - mu[valid]) / sd[valid]
    X_te = (X_te_raw[:, valid] - mu[valid]) / sd[valid]
    intercept, beta = fit_enet_mae_cv(
        X_tr, ages_dec[tr_idx], rng,
        l1_ratio=0.5, n_folds=10, n_alphas=100, eps=1e-2, max_iter=500, tol=1e-3,
        center_folds=True, fold_avg_cvm=True,
    )
    y_hat = intercept + X_te @ beta
    return int(mc_i), te_idx, y_hat


def run_age_clock_one_ct(
    counts: np.ndarray,
    donors: list[str],
    ages_yr: np.ndarray,
    gene_df: pd.DataFrame,
    ct: str,
    n_mc: int = 200,
    n_workers: int = 1,
    fit_all_donor_final: bool = True,
) -> dict:
    """Run autosomal filtering, 200x stratified 80/20 elastic-net CV, k=5 scaled-t GAM, and optional all-donor final fit."""
    from scipy import stats

    base_seed = int(os.environ.get("RP_SEED", "42"))
    auto_mask = gene_df["chr"].isin([f"chr{i}" for i in range(1, 23)]).to_numpy()
    C_don = counts[auto_mask, :].astype(np.float64, copy=True)
    g_auto = gene_df.loc[auto_mask].reset_index(drop=True)

    # Sample library-size filter (> mean - 1.96 * sd on log10 lib_size)
    lib = C_don.sum(axis=0)
    l10 = np.log10(np.maximum(lib, 1.0))
    keep_s = l10 > (l10.mean() - 1.96 * l10.std(ddof=1))
    C_don = C_don[:, keep_s]
    donors_f = [donors[i] for i in range(len(donors)) if keep_s[i]]
    ages_f = ages_yr[keep_s].astype(np.float64)
    ages_dec = ages_f / 10.0

    # filter_top_expressed_genes(0.75): keep.lib.sizes=FALSE, calcNormFactors()
    tot_g = C_don.sum(axis=1)
    top75 = np.argsort(-tot_g, kind="mergesort")[: int(np.floor(0.75 * C_don.shape[0]))]
    top75.sort()
    C_don = C_don[top75, :]
    g_auto = g_auto.iloc[top75].reset_index(drop=True)
    lib2 = C_don.sum(axis=0)
    nf2 = calc_tmm_norm_factors(C_don)

    # plot_logCPM_density_quantiles: CPM >= 1 in >= max(1, floor(0.10 * n_donors)), keep.lib.sizes=FALSE, retain nf2
    cpm = C_don / (lib2 * nf2)[None, :] * 1e6
    keep_cpm = (cpm >= 1.0).sum(axis=1) >= max(1, int(np.floor(0.10 * C_don.shape[1])))
    C_don = C_don[keep_cpm, :]
    g_auto = g_auto.iloc[keep_cpm].reset_index(drop=True)
    lib_final = C_don.sum(axis=0)

    # Worker-count-independent accumulation in deterministic (n_mc, n_donors) matrix
    n_don = len(donors_f)
    preds_mat = np.full((n_mc, n_don), np.nan, dtype=np.float64)
    if n_workers <= 1:
        _init_mc_worker(C_don, lib_final, nf2, ages_dec, base_seed)
        for mc_i in range(n_mc):
            idx_i, te_idx, y_hat = _run_one_mc_iter(mc_i)
            preds_mat[idx_i, te_idx] = y_hat
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_mc_worker,
            initargs=(C_don, lib_final, nf2, ages_dec, base_seed),
        ) as ex:
            for idx_i, te_idx, y_hat in ex.map(_run_one_mc_iter, range(n_mc), chunksize=max(1, n_mc // (n_workers * 2))):
                preds_mat[idx_i, te_idx] = y_hat

    pred_mean = np.nanmean(preds_mat, axis=0)
    pred_sd = np.nanstd(preds_mat, axis=0, ddof=1)

    gam = fit_scaled_t_cr_gam(ages_dec, pred_mean, k=5)
    gam_pred = gam["predict"](ages_dec)
    resid_corr = pred_mean - gam_pred

    # Smooth curve grid in years
    age_grid_dec = np.linspace(float(ages_dec.min()), float(ages_dec.max()), 120)
    gam_curve_yr = gam["predict"](age_grid_dec) * 10.0

    selected_genes: set[str] = set()
    if fit_all_donor_final:
        logcpm_all = edger_logcpm(C_don, lib_sizes=lib_final, norm_factors=nf2, prior_count=1.0)
        X_all = logcpm_all.T
        mu = X_all.mean(axis=0)
        sd = X_all.std(axis=0, ddof=1)
        valid = sd > 1e-8
        X_z = (X_all[:, valid] - mu[valid]) / sd[valid]
        _, beta_all = fit_enet_mae_cv(
            X_z, ages_dec, np.random.default_rng(base_seed),
            l1_ratio=0.5, n_folds=10, n_alphas=100, eps=1e-2, max_iter=2000, tol=1e-4,
            center_folds=True, fold_avg_cvm=True,
        )
        selected_genes = set(g_auto.loc[valid, "gene_id"].to_numpy()[np.abs(beta_all) > 1e-10])

    return {
        "ct": ct,
        "donors": donors_f,
        "ages_yr": ages_f,
        "pred_mean_yr": pred_mean * 10.0,
        "pred_sd_yr": pred_sd * 10.0,
        "gam_grid_yr": age_grid_dec * 10.0,
        "gam_curve_yr": gam_curve_yr,
        "gam_pred_fn_yr": lambda a_yr, _g=gam: float(_g["predict"](np.array([a_yr / 10.0]))[0] * 10.0),
        "gam_nu": float(gam["nu"]),
        "resid_corr": pd.Series(resid_corr, index=donors_f, dtype=np.float64),
        "selected_genes": selected_genes,
        "n_donors": n_don,
        "n_genes": len(g_auto),
        "pearson_r": float(stats.pearsonr(ages_dec, pred_mean).statistic),
        "mae_yr": float(np.mean(np.abs(pred_mean - ages_dec)) * 10.0),
        "medae_yr": float(np.median(np.abs(pred_mean - ages_dec)) * 10.0),
    }
