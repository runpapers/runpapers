# SPDX-License-Identifier: MIT
"""Shared pure-Python utilities and Laplace beta-binomial GLMM solver for Figure 3 recipes."""

from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import json
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import optimize, special, stats

REGION_ORDER: list[str] = ["CaH", "Pu", "NAC", "ic", "DFC"]

# Exact region swatch palette matching published Figure 3C
REGION_COLORS: dict[str, str] = {
    "CaH": "#50A8A8",
    "Pu": "#93B4F2",
    "NAC": "#FFCD57",
    "ic": "#B7B7B7",
    "DFC": "#F2A7F2",
}

REGION_PAIRS_10: list[tuple[str, str]] = [
    ("CaH", "Pu"),
    ("CaH", "NAC"),
    ("CaH", "ic"),
    ("CaH", "DFC"),
    ("Pu", "NAC"),
    ("Pu", "ic"),
    ("Pu", "DFC"),
    ("NAC", "ic"),
    ("NAC", "DFC"),
    ("ic", "DFC"),
]


def get_data_dir() -> Path:
    env = os.environ.get("RP_DATA_DIR")
    if not env:
        raise RuntimeError("RP_DATA_DIR environment variable must be set")
    return Path(env)


def get_out_dir(recipe_id: str) -> Path:
    env = os.environ.get("RP_OUT_DIR")
    out = Path(env) if env else Path(__file__).resolve().parent.parent / "out" / recipe_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_seed(default: int = 42) -> int:
    raw = os.environ.get("RP_SEED")
    return int(raw) if raw else default


def save_metrics(out_dir: Path, metrics: dict) -> Path:
    p = out_dir / "metrics.json"
    p.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return p


def setup_pub_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.title_fontsize": 9.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _is_true_flag(s: pd.Series) -> np.ndarray:
    if s.dtype == bool:
        return s.to_numpy(dtype=bool)
    return s.astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(dtype=bool)


def _is_meta_excluded(s: pd.Series) -> np.ndarray:
    return (~s.astype(str).isin(["NA", "nan", "None", "", "False", "false"])).to_numpy(dtype=bool)


def load_core_opc_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream obs metadata across all 68 village h5ad files and aggregate core-cohort OPC counts.

    Reads only ``f['obs']`` via ``h5py`` + ``anndata.io.read_elem`` so peak RAM stays under 2 GB.
    Returns ``(sample_df, donor_df)``:
      * ``sample_df``: donor x village x region table (N = 569) for beta-binomial GLMM fitting.
      * ``donor_df``: donor x region table (N = 515) for donor-level scatter, Spearman, and boxplots.
    """
    h5ads = sorted(data_dir.glob("*.h5ad"))
    if not h5ads:
        raise FileNotFoundError(f"No .h5ad files found in {data_dir}")

    # Accumulate counts per (donor_internal_id, village, region)
    agg: dict[tuple[str, str, str], list] = {}
    # Record layout: [age, sex_int, n_total, n_opc, n_opc_sub_non_na, n_opc0, n_opc1]
    for p in h5ads:
        with h5py.File(p, "r") as f:
            obs = read_elem(f["obs"])

        keep = (
            (~_is_meta_excluded(obs["metadata_exclusion_donor"]))
            & (~_is_true_flag(obs["ctp_outlier_donor"]))
            & (~_is_true_flag(obs["ctp_outlier_sample"]))
            & (~_is_true_flag(obs["n_nuclei_donor_village_exclude"]))
        )
        if not keep.any():
            continue

        sub = obs.loc[
            keep,
            [
                "donor_internal_id",
                "village",
                "brain_region_abbreviation",
                "age",
                "sex",
                "annotation_sub_class",
                "sub_cluster",
            ],
        ].copy()

        reg = sub["brain_region_abbreviation"].astype(str).replace({"NACc": "NAC", "NACs": "NAC"})
        don = sub["donor_internal_id"].astype(str)
        vil = sub["village"].astype(str)
        is_opc = (sub["annotation_sub_class"].astype(str) == "OPC").to_numpy(dtype=np.int64)
        sc = sub["sub_cluster"].astype(str)
        is_opc_sub = (is_opc == 1) & (~sc.isin(["NA", "nan", "None", ""])).to_numpy()
        is_opc0 = ((is_opc == 1) & (sc == "OPC_0").to_numpy()).astype(np.int64)
        is_opc1 = ((is_opc == 1) & (sc == "OPC_1").to_numpy()).astype(np.int64)

        df_tmp = pd.DataFrame(
            {
                "donor_internal_id": don.to_numpy(),
                "village": vil.to_numpy(),
                "region": reg.to_numpy(),
                "age": sub["age"].to_numpy(dtype=np.float64),
                "sex": sub["sex"].to_numpy(dtype=np.int64),
                "n_total": np.ones(len(sub), dtype=np.int64),
                "n_opc": is_opc,
                "n_opc_sub": is_opc_sub.astype(np.int64),
                "n_opc0": is_opc0,
                "n_opc1": is_opc1,
            }
        )
        grouped = df_tmp.groupby(["donor_internal_id", "village", "region"], sort=False, as_index=False).agg(
            age=("age", "first"),
            sex=("sex", "first"),
            n_total=("n_total", "sum"),
            n_opc=("n_opc", "sum"),
            n_opc_sub=("n_opc_sub", "sum"),
            n_opc0=("n_opc0", "sum"),
            n_opc1=("n_opc1", "sum"),
        )
        for r in grouped.itertuples(index=False):
            key = (r.donor_internal_id, r.village, r.region)
            if key not in agg:
                agg[key] = [
                    float(r.age),
                    int(r.sex),
                    int(r.n_total),
                    int(r.n_opc),
                    int(r.n_opc_sub),
                    int(r.n_opc0),
                    int(r.n_opc1),
                ]
            else:
                cur = agg[key]
                cur[2] += int(r.n_total)
                cur[3] += int(r.n_opc)
                cur[4] += int(r.n_opc_sub)
                cur[5] += int(r.n_opc0)
                cur[6] += int(r.n_opc1)

    rows = []
    for (don, vil, reg), vals in sorted(agg.items()):
        rows.append(
            {
                "donor_internal_id": don,
                "village": vil,
                "region": reg,
                "age": vals[0],
                "age_decades": vals[0] / 10.0,
                "sex": vals[1],
                "sex_m": 1.0 if vals[1] == 1 else 0.0,
                "n_total": vals[2],
                "n_opc": vals[3],
                "n_opc_sub": vals[4],
                "n_opc0": vals[5],
                "n_opc1": vals[6],
            }
        )
    sample_df = pd.DataFrame(rows)
    sample_df["opc_frac"] = sample_df["n_opc"] / sample_df["n_total"]
    sample_df["opc0_frac"] = sample_df["n_opc0"] / sample_df["n_total"]
    sample_df["opc1_frac"] = sample_df["n_opc1"] / sample_df["n_total"]

    donor_df = (
        sample_df.groupby(["donor_internal_id", "region"], sort=True, as_index=False)
        .agg(
            age=("age", "first"),
            age_decades=("age_decades", "first"),
            sex=("sex", "first"),
            sex_m=("sex_m", "first"),
            n_total=("n_total", "sum"),
            n_opc=("n_opc", "sum"),
            n_opc_sub=("n_opc_sub", "sum"),
            n_opc0=("n_opc0", "sum"),
            n_opc1=("n_opc1", "sum"),
        )
    )
    donor_df["opc_frac"] = donor_df["n_opc"] / donor_df["n_total"]
    donor_df["opc0_frac"] = donor_df["n_opc0"] / donor_df["n_total"]
    donor_df["opc1_frac"] = donor_df["n_opc1"] / donor_df["n_total"]
    donor_df["opc0_of_opc_sub"] = donor_df["n_opc0"] / np.maximum(donor_df["n_opc_sub"], 1)
    donor_df["opc1_of_opc_sub"] = donor_df["n_opc1"] / np.maximum(donor_df["n_opc_sub"], 1)
    donor_df["opc0_of_opc_all"] = donor_df["n_opc0"] / np.maximum(donor_df["n_opc"], 1)
    donor_df["opc1_of_opc_all"] = donor_df["n_opc1"] / np.maximum(donor_df["n_opc"], 1)
    return sample_df, donor_df


def _bb_loglik_grad_hess(k: np.ndarray, n: np.ndarray, eta: np.ndarray, phi: float):
    mu = np.clip(special.expit(eta), 1e-12, 1.0 - 1e-12)
    a = mu * phi
    b = (1.0 - mu) * phi
    m = n - k
    ll = (
        special.gammaln(k + a)
        + special.gammaln(m + b)
        - special.gammaln(n + phi)
        - special.gammaln(a)
        - special.gammaln(b)
        + special.gammaln(phi)
    )
    d1_mu = phi * (special.digamma(k + a) - special.digamma(m + b) - special.digamma(a) + special.digamma(b))
    d2_mu = (phi ** 2) * (
        special.polygamma(1, k + a)
        + special.polygamma(1, m + b)
        - special.polygamma(1, a)
        - special.polygamma(1, b)
    )
    dmu = mu * (1.0 - mu)
    d2mu = dmu * (1.0 - 2.0 * mu)
    g = d1_mu * dmu
    h = d2_mu * (dmu ** 2) + d1_mu * d2mu
    w = np.maximum(-h, 1e-10)
    return ll, g, w


def build_region_design(df: pd.DataFrame, regions: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Build design matrix [Intercept, age_decades, sex_m, region dummies (ref = CaH)]."""
    if regions is None:
        regions = sorted(df["region"].unique().tolist())
    # Ensure CaH is reference when present
    if "CaH" in regions:
        regions = ["CaH"] + [r for r in regions if r != "CaH"]
    cols = [
        np.ones(len(df), dtype=np.float64),
        df["age_decades"].to_numpy(dtype=np.float64),
        df["sex_m"].to_numpy(dtype=np.float64),
    ]
    names = ["Intercept", "age_decades", "sex_m"]
    reg_arr = df["region"].astype(str).to_numpy()
    for r in regions[1:]:
        cols.append((reg_arr == r).astype(np.float64))
        names.append(f"region_{r}")
    return np.column_stack(cols), names


def fit_betabinomial_glmm_laplace(
    k: np.ndarray,
    n: np.ndarray,
    X: np.ndarray,
    group_ids: list[np.ndarray],
    col_names: list[str] | None = None,
) -> dict:
    """Fit Beta-Binomial GLMM via exact Laplace approximation (matching glmmTMB)."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    N, p = X.shape

    Z_blocks, n_levels = [], []
    for g in group_ids:
        _, inv = np.unique(g, return_inverse=True)
        nl = int(inv.max()) + 1
        Zg = np.zeros((N, nl), dtype=np.float64)
        Zg[np.arange(N), inv] = 1.0
        Z_blocks.append(Zg)
        n_levels.append(nl)
    Z = np.hstack(Z_blocks)
    q = Z.shape[1]
    n_re = len(n_levels)

    y_prop = np.clip((k + 0.5) / (n + 1.0), 1e-5, 1.0 - 1e-5)
    beta0, *_ = np.linalg.lstsq(X, special.logit(y_prop), rcond=None)
    theta0 = np.concatenate([beta0, [np.log(200.0)], np.full(n_re, np.log(0.25))])
    bounds = [(None, None)] * p + [(-2.0, 14.0)] + [(-7.0, 3.0)] * n_re

    b_cache = [np.zeros(q, dtype=np.float64)]

    def inner_mode(beta, phi, sigmas, b_init):
        inv_var = np.concatenate([np.full(nl, 1.0 / (s * s)) for nl, s in zip(n_levels, sigmas)])
        b = b_init.copy()
        Xb = X @ beta
        for _ in range(30):
            eta = Xb + Z @ b
            _, g, w = _bb_loglik_grad_hess(k, n, eta, phi)
            grad_b = Z.T @ g - inv_var * b
            H = (Z.T * w) @ Z
            H[np.diag_indices(q)] += inv_var
            step = np.linalg.solve(H, grad_b)
            mx = np.max(np.abs(step))
            if mx > 3.0:
                step *= 3.0 / mx
            b += step
            if mx < 1e-11:
                break
        eta = Xb + Z @ b
        ll, _, w = _bb_loglik_grad_hess(k, n, eta, phi)
        H = (Z.T * w) @ Z
        H[np.diag_indices(q)] += inv_var
        return b, eta, ll, H, inv_var

    def neg_laplace_ll(theta):
        beta = theta[:p]
        phi = np.exp(theta[p])
        sigmas = np.exp(theta[p + 1 :])
        try:
            b, _, ll, H, inv_var = inner_mode(beta, phi, sigmas, b_cache[0])
            sign, logdet_H = np.linalg.slogdet(H)
            if sign <= 0:
                return 1e12
            logdet_D = np.sum([2.0 * nl * ls for nl, ls in zip(n_levels, theta[p + 1 :])])
            nll = -np.sum(ll) + 0.5 * np.sum(inv_var * b * b) + 0.5 * logdet_H + 0.5 * logdet_D
            if np.isfinite(nll):
                b_cache[0] = b
                return float(nll)
            return 1e12
        except np.linalg.LinAlgError:
            return 1e12

    res = optimize.minimize(
        neg_laplace_ll,
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 400},
    )
    theta_hat = res.x
    beta_hat = theta_hat[:p]
    phi_hat = float(np.exp(theta_hat[p]))
    sigmas_hat = np.exp(theta_hat[p + 1 :])

    # Active-set Hessian covariance matching TMB::sdreport
    active = list(range(p))
    if -1.5 < theta_hat[p] < 13.5:
        active.append(p)
    for r_i in range(n_re):
        if -6.5 < theta_hat[p + 1 + r_i] < 2.5:
            active.append(p + 1 + r_i)

    m_act = len(active)
    eps = 1e-4
    H_act = np.zeros((m_act, m_act), dtype=np.float64)
    f0 = neg_laplace_ll(theta_hat)
    for a_i, idx_i in enumerate(active):
        ei = np.zeros(len(theta_hat))
        ei[idx_i] = eps
        fp = neg_laplace_ll(theta_hat + ei)
        fm = neg_laplace_ll(theta_hat - ei)
        H_act[a_i, a_i] = (fp - 2.0 * f0 + fm) / (eps * eps)
        for a_j in range(a_i + 1, m_act):
            idx_j = active[a_j]
            ej = np.zeros(len(theta_hat))
            ej[idx_j] = eps
            fpp = neg_laplace_ll(theta_hat + ei + ej)
            fpm = neg_laplace_ll(theta_hat + ei - ej)
            fmp = neg_laplace_ll(theta_hat - ei + ej)
            fmm = neg_laplace_ll(theta_hat - ei - ej)
            H_act[a_i, a_j] = H_act[a_j, a_i] = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)

    eigvals, eigvecs = np.linalg.eigh(H_act)
    eigvals_safe = np.maximum(eigvals, 1e-8)
    cov_act = (eigvecs / eigvals_safe) @ eigvecs.T
    cov_beta = cov_act[:p, :p]
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 1e-16))
    z_beta = beta_hat / se_beta
    p_beta = 2.0 * stats.norm.sf(np.abs(z_beta))

    return {
        "beta": beta_hat,
        "se": se_beta,
        "z": z_beta,
        "p": p_beta,
        "cov_beta": cov_beta,
        "phi": phi_hat,
        "sigmas": sigmas_hat,
        "nll": float(res.fun),
        "success": bool(res.success),
        "col_names": col_names or [f"x{i}" for i in range(p)],
    }


def predict_population_curve(
    fit: dict,
    region: str,
    age_grid_years: np.ndarray,
    sex_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Population-level (re.form=NA) response-scale prediction and symmetric delta-method 95% CI."""
    names = fit["col_names"]
    p = len(names)
    X_new = np.zeros((len(age_grid_years), p), dtype=np.float64)
    X_new[:, names.index("Intercept")] = 1.0
    X_new[:, names.index("age_decades")] = age_grid_years / 10.0
    if "sex_m" in names:
        X_new[:, names.index("sex_m")] = sex_m
    reg_col = f"region_{region}"
    if reg_col in names:
        X_new[:, names.index(reg_col)] = 1.0

    eta = X_new @ fit["beta"]
    mu = special.expit(eta)
    var_eta = np.einsum("ij,jk,ik->i", X_new, fit["cov_beta"], X_new)
    se_mu = mu * (1.0 - mu) * np.sqrt(np.maximum(var_eta, 0.0))
    lo = mu - 1.96 * se_mu
    hi = mu + 1.96 * se_mu
    return mu, lo, hi


def compute_emmeans_pct_decline(fit: dict, regions: Iterable[str], age_lo: float = 30.0, age_hi: float = 80.0) -> tuple[float, float, float]:
    """Compute emmeans-style equal-weight marginal mean over sex and regions at age_lo and age_hi."""
    names = fit["col_names"]
    p = len(names)
    regs = list(regions)
    preds = {age_lo: [], age_hi: []}
    for age_yr in (age_lo, age_hi):
        for r in regs:
            for sex_m in (0.0, 1.0):
                x = np.zeros(p, dtype=np.float64)
                x[names.index("Intercept")] = 1.0
                x[names.index("age_decades")] = age_yr / 10.0
                if "sex_m" in names:
                    x[names.index("sex_m")] = sex_m
                rc = f"region_{r}"
                if rc in names:
                    x[names.index(rc)] = 1.0
                preds[age_yr].append(float(special.expit(x @ fit["beta"])))
    m_lo = float(np.mean(preds[age_lo]))
    m_hi = float(np.mean(preds[age_hi]))
    pct = 100.0 * (m_lo - m_hi) / m_lo
    return m_lo, m_hi, pct
