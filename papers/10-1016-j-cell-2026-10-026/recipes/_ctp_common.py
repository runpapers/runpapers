# SPDX-License-Identifier: MIT
"""Shared helpers for Main Figures 1 and 2 cell-type proportion recipes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Sequence

# Pin single-threaded BLAS/OpenMP/Numba before numerical imports for determinism.
for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

REGION_ORDER = ["CaH", "Pu", "NAC", "ic", "DFC"]
STRIATAL_REGIONS = ["CaH", "Pu", "NAC"]

REGION_LABELS = {
    "CaH": "Caudate",
    "Pu": "Putamen",
    "NAC": "Nucleus accumbens",
    "ic": "Internal capsule",
    "DFC": "Dorsolateral prefrontal cortex",
}

REGION_LABELS_LOWER = {
    "CaH": "caudate",
    "Pu": "putamen",
    "NAC": "nucleus accumbens",
    "ic": "internal capsule",
    "DFC": "dorsolateral prefrontal cortex",
}

# Exact published RGB hex palettes sampled directly from 300-DPI reference panels.
REGION_COLORS_SOLID = {
    "CaH": "#0ca5a0",
    "Pu": "#6495ed",
    "NAC": "#ffb90f",
    "ic": "#999999",
    "DFC": "#ee82ee",
}

REGION_COLORS_BOX = {
    "CaH": "#50a9a9",
    "Pu": "#92b5f2",
    "NAC": "#ffce57",
    "ic": "#b7b7b7",
    "DFC": "#f3a7f3",
}

# Figure 1E bottom-to-top stacked bar palette (RColorBrewer Set3, 7 classes).
SET3_CLASSES = [
    "SPN",
    "Interneuron",
    "Oligodendrocyte",
    "Astrocyte",
    "OPC",
    "Microglia",
    "Vascular",
]

SET3_COLORS = {
    "SPN": "#8dd3c7",
    "Interneuron": "#ffffb3",
    "Oligodendrocyte": "#bebada",
    "Astrocyte": "#fb8072",
    "OPC": "#80b1d3",
    "Microglia": "#fdb462",
    "Vascular": "#b3de69",
}

D1_SPEC = ("STR_D1_matrix_SPN", "STR_D1_striosome_SPN")
D2_SPEC = ("STR_D2_matrix_SPN", "STR_D2_striosome_SPN")
STR_INTERNEURON_SUBS = (
    "FS_PTHLH-PVALB_GABA",
    "TAC3-PLPP4_GABA",
    "SST-CHODL_GABA",
    "cholinergic_GABA",
)


def get_dirs() -> tuple[Path, Path, int]:
    """Return (data_dir, out_dir, seed) from standard RunPapers env vars."""
    data_dir = Path(os.environ["RP_DATA_DIR"]).resolve()
    out_dir = Path(os.environ["RP_OUT_DIR"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "0"))
    return data_dir, out_dir, seed


def _decode_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8")
    if arr.dtype.kind == "O":
        return np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr],
            dtype=object,
        )
    return arr


def read_h5_obs_column(obs_group: h5py.Group, col: str) -> np.ndarray:
    """Read a single AnnData obs column (categorical or flat dataset) directly via h5py."""
    obj = obs_group[col]
    if isinstance(obj, h5py.Group):
        cats = _decode_array(obj["categories"][:])
        codes = obj["codes"][:]
        if cats.dtype.kind in ("U", "O"):
            cats_obj = cats.astype(object)
            out = np.empty(len(codes), dtype=object)
            valid = codes >= 0
            out[valid] = cats_obj[codes[valid]]
            out[~valid] = "NA"
            return out
        out = np.empty(len(codes), dtype=float)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        out[~valid] = np.nan
        return out
    arr = obj[:]
    if arr.dtype.kind in ("S", "O"):
        return _decode_array(arr).astype(object)
    return arr


def _file_matches_regions(filename: str, regions: set[str] | None) -> bool:
    if regions is None:
        return True
    for r in regions:
        if r == "NAC":
            if "_NAC" in filename:
                return True
        elif f"_{r}." in filename or f"_{r}_" in filename:
            return True
    return False


def load_h5ad_obs(
    data_dir: Path,
    columns: Sequence[str],
    regions: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Stream selected obs columns from .h5ad files in data_dir without loading X."""
    reg_set = set(regions) if regions is not None else None
    h5_files = sorted(
        p for p in Path(data_dir).glob("*.h5ad") if _file_matches_regions(p.name, reg_set)
    )
    if not h5_files:
        raise FileNotFoundError(f"No matching .h5ad files found in {data_dir} for regions={regions}")

    frames: list[pd.DataFrame] = []
    req_cols = list(dict.fromkeys(columns))
    for fp in h5_files:
        with h5py.File(fp, "r") as f:
            obs_g = f["obs"]
            data = {c: read_h5_obs_column(obs_g, c) for c in req_cols}
        frames.append(pd.DataFrame(data))

    df = pd.concat(frames, ignore_index=True)

    # Normalize canonical string columns so string flags are never cast with astype(bool).
    str_cols = {
        "donor_internal_id",
        "brain_region_abbreviation",
        "village",
        "single_cell_assay",
        "annotation_class",
        "annotation_sub_class",
        "annotation_most_specific",
        "sub_cluster",
        "metadata_exclusion_donor",
        "n_nuclei_donor_village_exclude",
        "in_global_umap",
    }
    for c in req_cols:
        if c in str_cols:
            df[c] = df[c].astype(str)
        elif c in ("ctp_outlier_donor", "ctp_outlier_sample"):
            df[c] = df[c].astype(bool)

    if "brain_region_abbreviation" in df.columns:
        df["region"] = df["brain_region_abbreviation"].replace({"NACc": "NAC", "NACs": "NAC"})
    return df


def core_ctp_filter(df: pd.DataFrame, drop_na_most_specific: bool = True) -> pd.DataFrame:
    """Apply Burger et al. core CTP donor/sample exclusion filters."""
    mask = (
        (df["metadata_exclusion_donor"] == "NA")
        & (~df["ctp_outlier_donor"].astype(bool))
        & (~df["ctp_outlier_sample"].astype(bool))
    )
    if drop_na_most_specific and "annotation_most_specific" in df.columns:
        mask &= df["annotation_most_specific"] != "NA"
    return df.loc[mask].copy()


def bh_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment matching R p.adjust(method='BH')."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = adj
    return out


def format_r_rho(rho: float) -> str:
    """Format Spearman rho matching R format(rho, digits=3)."""
    return f"\u03c1 = {rho:.3g}"


def format_r_p(p: float, prefix: str = "p = ") -> str:
    """Format p-value matching R ctp_correlations.R plot_metric_correlation()."""
    if p < 1e-16:
        return "p < 1e-16"
    if p < 1e-4:
        # Match R format(p, scientific=TRUE, digits=2), e.g., 5.3e-11, 8e-10, 2.3e-05
        s = f"{p:.2g}"
        if "e" not in s:
            s = f"{p:.1e}"
        return f"{prefix}{s}"
    return f"{prefix}{p:.3g}"


def format_bracket_p(p: float) -> str:
    """Format Wilcoxon bracket p-values matching Figures 2D and 2E (2 decimals in sci notation)."""
    if p >= 0.05:
        return "NS"
    return f"p = {p:.2e}"


def read_table_s4(data_dir: Path) -> pd.DataFrame:
    """Read visible 'Table S4' sheet (498 cross-region correlation tests)."""
    fp = Path(data_dir) / "table_s4_cross_region_correlations.xlsx"
    return pd.read_excel(fp, sheet_name="Table S4", engine="openpyxl")


def read_table_s5(data_dir: Path) -> pd.DataFrame:
    """Read strictly rows 2-55 (54 primary tests) of 'Table S5'."""
    fp = Path(data_dir) / "table_s5_beta_binomial_regression.xlsx"
    df = pd.read_excel(fp, sheet_name="Table S5", engine="openpyxl")
    return df.iloc[:54].copy()


def _bb_loglik_grad_hess(
    k: np.ndarray,
    n: np.ndarray,
    eta: np.ndarray,
    phi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beta-binomial log-likelihood, gradient, and negative Hessian wrt linear predictor eta."""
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
    d1_mu = phi * (
        special.digamma(k + a)
        - special.digamma(m + b)
        - special.digamma(a)
        + special.digamma(b)
    )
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


def fit_betabinomial_glmm_laplace(
    k: np.ndarray,
    n: np.ndarray,
    X: np.ndarray,
    group_ids: Sequence[np.ndarray],
) -> dict:
    """Fit a Beta-Binomial GLMM via Laplace approximation and active-set Wald covariance."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n_obs, p = X.shape

    z_blocks, n_levels = [], []
    for grp in group_ids:
        _, inv = np.unique(grp, return_inverse=True)
        nl = int(inv.max()) + 1
        zg = np.zeros((n_obs, nl), dtype=np.float64)
        zg[np.arange(n_obs), inv] = 1.0
        z_blocks.append(zg)
        n_levels.append(nl)
    Z = np.hstack(z_blocks)
    q = Z.shape[1]
    n_re = len(n_levels)

    y_prop = np.clip((k + 0.5) / (n + 1.0), 1e-5, 1.0 - 1e-5)
    beta0, *_ = np.linalg.lstsq(X, special.logit(y_prop), rcond=None)
    theta0 = np.concatenate([beta0, [np.log(200.0)], np.full(n_re, np.log(0.25))])
    bounds = [(None, None)] * p + [(-2.0, 14.0)] + [(-7.0, 3.0)] * n_re

    b_cache = [np.zeros(q, dtype=np.float64)]

    def inner_mode(beta: np.ndarray, phi: float, sigmas: np.ndarray, b_init: np.ndarray):
        inv_var = np.concatenate(
            [np.full(nl, 1.0 / (s * s)) for nl, s in zip(n_levels, sigmas)]
        )
        b = b_init.copy()
        xb = X @ beta
        for _ in range(30):
            eta = xb + Z @ b
            _, g, w = _bb_loglik_grad_hess(k, n, eta, phi)
            grad_b = Z.T @ g - inv_var * b
            H = (Z.T * w) @ Z
            H[np.diag_indices(q)] += inv_var
            step = np.linalg.solve(H, grad_b)
            mx = float(np.max(np.abs(step)))
            if mx > 3.0:
                step *= 3.0 / mx
            b += step
            if mx < 1e-11:
                break
        eta = xb + Z @ b
        ll, _, w = _bb_loglik_grad_hess(k, n, eta, phi)
        H = (Z.T * w) @ Z
        H[np.diag_indices(q)] += inv_var
        return b, eta, ll, H, inv_var

    def neg_laplace_ll(theta: np.ndarray) -> float:
        beta = theta[:p]
        phi = float(np.exp(theta[p]))
        sigmas = np.exp(theta[p + 1 :])
        try:
            b, _, ll, H, inv_var = inner_mode(beta, phi, sigmas, b_cache[0])
            sign, logdet_h = np.linalg.slogdet(H)
            if sign <= 0:
                return 1e12
            logdet_d = float(np.sum([2.0 * nl * ls for nl, ls in zip(n_levels, theta[p + 1 :])]))
            nll = -float(np.sum(ll)) + 0.5 * float(np.sum(inv_var * b * b)) + 0.5 * logdet_h + 0.5 * logdet_d
            if np.isfinite(nll):
                b_cache[0] = b
                return nll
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

    active = list(range(p))
    if -1.5 < theta_hat[p] < 13.5:
        active.append(p)
    for r_i in range(n_re):
        if -6.5 < theta_hat[p + 1 + r_i] < 2.5:
            active.append(p + 1 + r_i)

    m_act = len(active)
    eps = 1e-4
    h_act = np.zeros((m_act, m_act), dtype=np.float64)
    f0 = neg_laplace_ll(theta_hat)
    for a_i, idx_i in enumerate(active):
        ei = np.zeros(len(theta_hat))
        ei[idx_i] = eps
        fp = neg_laplace_ll(theta_hat + ei)
        fm = neg_laplace_ll(theta_hat - ei)
        h_act[a_i, a_i] = (fp - 2.0 * f0 + fm) / (eps * eps)
        for a_j in range(a_i + 1, m_act):
            idx_j = active[a_j]
            ej = np.zeros(len(theta_hat))
            ej[idx_j] = eps
            fpp = neg_laplace_ll(theta_hat + ei + ej)
            fpm = neg_laplace_ll(theta_hat + ei - ej)
            fmp = neg_laplace_ll(theta_hat - ei + ej)
            fmm = neg_laplace_ll(theta_hat - ei - ej)
            h_act[a_i, a_j] = h_act[a_j, a_i] = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)

    eigvals, eigvecs = np.linalg.eigh(h_act)
    cov_act = (eigvecs / np.maximum(eigvals, 1e-8)) @ eigvecs.T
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
    }


def predict_glmm_response(
    beta: np.ndarray,
    cov_beta: np.ndarray,
    X_new: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute response-scale predictions and delta-method 95% CIs (re.form = NA)."""
    eta = X_new @ beta
    mu = special.expit(eta)
    var_eta = np.einsum("ij,jk,ik->i", X_new, cov_beta, X_new)
    se_eta = np.sqrt(np.maximum(var_eta, 0.0))
    se_mu = mu * (1.0 - mu) * se_eta
    lo = np.clip(mu - 1.96 * se_mu, 0.0, 1.0)
    hi = np.clip(mu + 1.96 * se_mu, 0.0, 1.0)
    return mu, se_mu, lo, hi


def configure_matplotlib() -> None:
    """Apply clean publication sans-serif defaults matching ggplot2 figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
        }
    )


def style_theme_bw(ax: plt.Axes, grid_x: bool = True, grid_y: bool = True) -> None:
    """Apply ggplot2 theme_bw styling with subtle major/minor light-gray gridlines."""
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.grid(False)
    if grid_x and grid_y:
        ax.grid(True, which="major", color="#ebebeb", linewidth=0.8)
        ax.grid(True, which="minor", color="#f5f5f5", linewidth=0.5)
    elif grid_y:
        ax.grid(True, axis="y", which="major", color="#ebebeb", linewidth=0.8)
        ax.grid(True, axis="y", which="minor", color="#f5f5f5", linewidth=0.5)
    elif grid_x:
        ax.grid(True, axis="x", which="major", color="#ebebeb", linewidth=0.8)


def save_outputs(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    metrics: dict,
    dpi: int = 300,
) -> None:
    """Save 300-DPI PNG, vector PDF, and metrics.json cleanly."""
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=True)
        fh.write("\n")
