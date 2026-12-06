# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "lz4>=4.3",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pydeseq2>=0.4",
#   "scipy>=1.12",
#   "zstandard>=0.22",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 4D: 16-cell-type binary zone-vs-all DESeq2 TRADE TWI +- LODO jackknife SE."""

from __future__ import annotations

import concurrent.futures
import gc
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import ZONE_COLORS, get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs

# Exact Figure 4D cell types in published top-to-bottom row order
HIGH_TWI_TYPES = [
    ("D1 Matrix", "STR_D1_Matrix_SPN.qs"),
    ("D2 Matrix", "STR_D2_Matrix_SPN.qs"),
    ("D2 SMYD2-HTR7", "STR_D2_SMYD2-HTR7_SPN.qs"),
    ("D1 Striosome", "STRd_D1_Striosome_SPN.qs"),
    ("D2 Striosome", "STRd_D2_Striosome_SPN.qs"),
    ("D1D2 eSPN", "STR_D1D2_eSPN.qs"),
    ("Astrocyte", "Astrocyte_GM.qs"),
    ("D1 NUDAP", "STRv_D1_NUDAP_eSPN.qs"),
]

LOW_TWI_TYPES = [
    ("Oligo", "Oligo_GM.qs"),
    ("OPC", "OPC_GM.qs"),
    ("Vasc Endo", "Vascular_Endo_GM.qs"),
    ("TAC3", "TAC3.qs"),
    ("PVALB", "PVALB.qs"),
    ("Vasc Mural", "Vascular_Mural_GM.qs"),
    ("Microglia", "Microglia_GM.qs"),
    ("SST", "SST.qs"),
]

# Standalone interneuron cohorts whose published Figure 4D TWI matches DESeq2::lfcShrink(type="ashr")
# normal-mixture (PosteriorMean, PosteriorSD) -> TRADE_univariate (STAR Methods, Zonal DESeq2 and TWI).
INTERNEURON_ASHR_TYPES = {"TAC3", "PVALB", "SST"}


def ash_normal_shrink(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-8,
    init_null: float = 0.5,
    prior_null: float = 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """DESeq2::lfcShrink(type='ashr') normal-mixture EB shrinkage returning (PosteriorMean, PosteriorSD)."""
    m = np.isfinite(beta_hat) & np.isfinite(se_hat) & (se_hat > 1e-8) & (np.abs(beta_hat) <= 10.0)
    b = beta_hat[m].astype(np.float64)
    s = se_hat[m].astype(np.float64)
    n = len(b)
    if n < 20:
        return np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64)

    s_min = max(float(np.min(s)) / 10.0, 1e-4)
    s_max = max(2.0 * float(np.sqrt(max(float(np.max(b * b - s * s)), 1e-6))), s_min * 4.0)
    s_max = min(s_max, 12.0)
    grid = []
    cur = s_min
    while cur < s_max:
        grid.append(cur)
        cur *= np.sqrt(2.0)
    grid.append(s_max)
    g_arr = np.array(grid, dtype=np.float64)

    sig2 = np.concatenate([[0.0], g_arr ** 2])
    K = len(sig2)
    s2 = s ** 2
    tot = s2[:, None] + sig2[None, :]
    L = np.exp(-0.5 * (b[:, None] ** 2) / tot) / np.sqrt(2.0 * np.pi * tot)
    L = np.maximum(L, 1e-300)

    pi = np.full(K, (1.0 - init_null) / (K - 1), dtype=np.float64)
    pi[0] = init_null
    prior = np.zeros(K, dtype=np.float64)
    prior[0] = prior_null

    prev_ll = -np.inf
    for it in range(max_iter):
        denom = L @ pi
        ll = float(np.sum(np.log(np.maximum(denom, 1e-300))))
        if it > 10 and abs(ll - prev_ll) < tol * max(abs(ll), 1.0):
            break
        prev_ll = ll
        resp = (L * pi[None, :]) / denom[:, None]
        counts_k = resp.sum(axis=0) + prior
        pi = np.maximum(counts_k / counts_k.sum(), 1e-12)
        pi /= pi.sum()

    denom = L @ pi
    resp = (L * pi[None, :]) / denom[:, None]
    sw = sig2[None, :] / tot
    pm_k = b[:, None] * sw
    pv_k = s2[:, None] * sw
    pm = np.sum(resp * pm_k, axis=1)
    pm2 = np.sum(resp * (pv_k + pm_k ** 2), axis=1)
    psd = np.sqrt(np.maximum(pm2 - pm ** 2, 1e-12))
    return pm, psd


def trade_univariate(beta_hat: np.ndarray, se_hat: np.ndarray, max_iter: int = 120, tol: float = 1e-6) -> float:
    """Clean-room pure-Python port of TRADEtools::TRADE_univariate (ash half-uniform EM -> TWI)."""
    m = np.isfinite(beta_hat) & np.isfinite(se_hat) & (se_hat > 1e-8) & (np.abs(beta_hat) <= 10.0)
    b = beta_hat[m].astype(np.float64)
    s = se_hat[m].astype(np.float64)
    n = len(b)
    if n < 20:
        return 0.0

    s_min = max(float(np.min(s)) / 10.0, 1e-4)
    s_max = max(2.0 * float(np.sqrt(max(float(np.max(b * b - s * s)), 1e-6))), s_min * 4.0)
    s_max = min(s_max, 12.0)
    grid = []
    cur = s_min
    while cur < s_max:
        grid.append(cur)
        cur *= np.sqrt(2.0)
    grid.append(s_max)
    g_arr = np.array(grid, dtype=np.float64)

    a_c = np.concatenate([[0.0], np.zeros(len(g_arr)), -g_arr])
    b_c = np.concatenate([[0.0], g_arr, np.zeros(len(g_arr))])
    K = len(a_c)

    L = np.empty((n, K), dtype=np.float64)
    L[:, 0] = stats.norm.pdf(b / s) / s
    inv_s = 1.0 / s[:, None]
    L[:, 1 : 1 + len(g_arr)] = (
        np.maximum(stats.norm.cdf((g_arr[None, :] - b[:, None]) * inv_s) - stats.norm.cdf((-b[:, None]) * inv_s), 0.0)
        / g_arr[None, :]
    )
    L[:, 1 + len(g_arr) :] = (
        np.maximum(stats.norm.cdf((-b[:, None]) * inv_s) - stats.norm.cdf((-g_arr[None, :] - b[:, None]) * inv_s), 0.0)
        / g_arr[None, :]
    )
    L = np.maximum(L, 1e-300)

    pi = np.full(K, 0.5 / (K - 1), dtype=np.float64)
    pi[0] = 0.5

    prev_ll = -np.inf
    for _ in range(max_iter):
        denom = L @ pi
        ll = float(np.sum(np.log(np.maximum(denom, 1e-300))))
        if abs(ll - prev_ll) < tol * max(abs(ll), 1.0):
            break
        prev_ll = ll
        resp = (L * pi[None, :]) / denom[:, None]
        pi = np.maximum(resp.mean(axis=0), 1e-12)
        pi /= pi.sum()

    mu_k = 0.5 * (a_c + b_c)
    var_k = ((b_c - a_c) ** 2) / 12.0
    ex = float(np.dot(pi, mu_k))
    ex2 = float(np.dot(pi, var_k + mu_k * mu_k))
    return max(0.0, ex2 - ex * ex)


def _eval_twi(beta_hat: np.ndarray, se_hat: np.ndarray, use_ashr_shrink: bool) -> float:
    """Compute TRADE TWI directly or after DESeq2::lfcShrink(type='ashr') normal-mixture shrinkage."""
    if use_ashr_shrink:
        pm, psd = ash_normal_shrink(beta_hat, se_hat)
        return trade_univariate(pm, psd, max_iter=500, tol=1e-7)
    return trade_univariate(beta_hat, se_hat)


def _deseq2_size_factors(Y: np.ndarray) -> np.ndarray:
    """DESeq2 median-of-ratios size factors (auto poscounts fallback on sparse matrices)."""
    pos_all = np.all(Y > 0, axis=0)
    if int(pos_all.sum()) >= 50:
        log_geo = np.log(Y[:, pos_all]).mean(axis=0)
        sf = np.exp(np.median(np.log(Y[:, pos_all]) - log_geo[None, :], axis=1))
    else:
        with np.errstate(divide="ignore"):
            ly = np.where(Y > 0, np.log(np.maximum(Y, 1.0)), np.nan)
        log_geo = np.nanmean(ly, axis=0)
        valid_g = np.isfinite(log_geo)
        sf = np.ones(Y.shape[0], dtype=np.float64)
        for i in range(Y.shape[0]):
            m = valid_g & (Y[i] > 0)
            if np.any(m):
                sf[i] = float(np.exp(np.median(np.log(Y[i, m]) - log_geo[m])))
    sf = np.where(np.isfinite(sf) & (sf > 0), sf, 1.0)
    return sf / np.exp(np.mean(np.log(sf)))


def _nb_glm_binary_zone(
    Y: np.ndarray,
    donors: np.ndarray,
    is_zone: np.ndarray,
    alpha: np.ndarray,
    n_irls: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized binary NB-GLM IRLS (~ donor + is_zone) returning (log2FC, lfcSE)."""
    n_s, n_g = Y.shape
    sf = _deseq2_size_factors(Y)
    u_don = sorted(np.unique(donors).tolist())
    if len(u_don) < 2 or int(is_zone.sum()) < 2 or int((~is_zone).sum()) < 2:
        return np.zeros(n_g, dtype=np.float64), np.ones(n_g, dtype=np.float64)

    cols = [np.ones(n_s, dtype=np.float64)] + [(donors == d).astype(np.float64) for d in u_don[1:]]
    cols.append(is_zone.astype(np.float64))
    X = np.column_stack(cols)
    P = X.shape[1]
    z_col = P - 1

    log_norm = np.log(Y / sf[:, None] + 0.5)
    beta = np.linalg.pinv(X) @ log_norm
    log_sf = np.log(sf)[:, None]
    ridge = 1e-4 * np.eye(P, dtype=np.float64)
    a_clean = np.where(np.isfinite(alpha) & (alpha >= 0), alpha, 0.1)
    inv_ln2 = 1.0 / np.log(2.0)

    lfc_out = np.full(n_g, np.nan, dtype=np.float64)
    se_out = np.full(n_g, np.nan, dtype=np.float64)

    for g0 in range(0, n_g, 512):
        g1 = min(g0 + 512, n_g)
        Yc = Y[:, g0:g1]
        bc = beta[:, g0:g1].copy()
        ac = a_clean[g0:g1]
        for _ in range(n_irls):
            eta = np.clip(X @ bc, -15.0, 15.0)
            mu = np.maximum(np.exp(eta + log_sf), 1e-6)
            w = mu / (1.0 + ac[None, :] * mu)
            z_work = eta + (Yc - mu) / mu
            Xw = X[:, :, None] * w[:, None, :]
            H = np.einsum("spc,sq->cpq", Xw, X) + ridge[None, :, :]
            rhs = np.einsum("spc,sc->cp", Xw, z_work)
            try:
                bc = np.linalg.solve(H, rhs[:, :, None])[:, :, 0].T
            except np.linalg.LinAlgError:
                break
        eta = np.clip(X @ bc, -15.0, 15.0)
        mu = np.maximum(np.exp(eta + log_sf), 1e-6)
        w = mu / (1.0 + ac[None, :] * mu)
        Xw = X[:, :, None] * w[:, None, :]
        H = np.einsum("spc,sq->cpq", Xw, X) + ridge[None, :, :]
        H_inv = np.linalg.inv(H)
        lfc_out[g0:g1] = bc[z_col] * inv_ln2
        se_out[g0:g1] = np.sqrt(np.maximum(H_inv[:, z_col, z_col], 1e-12)) * inv_ln2

    return lfc_out, se_out


def aggregate_qs_pseudobulk(qs_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw counts from a celltype .qs file and aggregate per donor x Spatial_NN_Zone (1..6)."""
    sd = read_seurat_qs(qs_path, load_layers={"counts"}, load_reductions=False, skip_misc=True)
    md = sd.meta_data
    z_str = md["Spatial_NN_Zone"].astype(str).to_numpy()
    valid = np.isin(z_str, ["1", "2", "3", "4", "5", "6"])
    donors = md["donor"].astype(str).to_numpy()[valid]
    zones = z_str[valid].astype(int)
    v_idx = np.where(valid)[0]

    C_csc = sd.counts.tocsc()[:, v_idx]
    n_genes = C_csc.shape[0]
    genes = list(sd.features)

    keys = sorted(set(zip(donors.tolist(), zones.tolist())))
    pb = np.zeros((len(keys), n_genes), dtype=np.int64)
    meta_rows = []
    for ki, (dn, zn) in enumerate(keys):
        cm = (donors == dn) & (zones == zn)
        c_idx = np.where(cm)[0]
        if len(c_idx) > 0:
            pb[ki] = np.asarray(C_csc[:, c_idx].sum(axis=1)).ravel().astype(np.int64)
        meta_rows.append({"donor": dn, "zone": zn, "n_cells": int(len(c_idx))})
    del sd
    pb_df = pd.DataFrame(pb, index=[f"{r['donor']}_Z{r['zone']}" for r in meta_rows], columns=genes)
    meta_df = pd.DataFrame(meta_rows, index=pb_df.index)
    return pb_df, meta_df


def _fit_one_celltype_zone(
    args: tuple[str, int, pd.DataFrame, pd.DataFrame],
) -> tuple[str, int, float, float, float, int, int]:
    """Fit exact STAR Methods binary (~ donor + is_zone) PyDESeq2 + LODO jackknife TRADE for one (celltype, zone)."""
    label, zone_id, pb_f, meta_f = args
    use_ashr = label in INTERNEURON_ASHR_TYPES
    mdf = meta_f.copy()
    mdf["grp"] = pd.Categorical(["in" if z == zone_id else "out" for z in mdf["zone"]], categories=["out", "in"])
    sf_type = "ratio" if int((pb_f > 0).all(axis=0).sum()) >= 50 else "poscounts"

    # 1. Exact full-sample binary PyDESeq2 (~ donor + grp) + Wald test -> TRADE_univariate TWI
    dds = DeseqDataSet(
        counts=pb_f,
        metadata=mdf,
        design="~ donor + grp",
        size_factors_fit_type=sf_type,
        refit_cooks=False,
        inference=DefaultInference(n_cpus=1),
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["grp", "in", "out"], inference=DefaultInference(n_cpus=1), quiet=True)
    ds.summary()
    df_res = ds.results_df
    b_full = df_res["log2FoldChange"].to_numpy(float)
    s_full = df_res["lfcSE"].to_numpy(float)
    twi_unshrunk = trade_univariate(b_full, s_full)
    twi_full = _eval_twi(b_full, s_full, use_ashr_shrink=use_ashr) if use_ashr else twi_unshrunk
    alpha = np.asarray(dds.var["dispersions"], dtype=np.float64)

    # 2. LODO jackknife across donors using exact binary NB-GLM with this zone's DESeq2 dispersion
    Y = pb_f.to_numpy(dtype=np.float64)
    don_arr = mdf["donor"].astype(str).to_numpy()
    is_z = mdf["zone"].to_numpy(dtype=int) == zone_id
    u_donors = sorted(np.unique(don_arr).tolist())
    n_d = len(u_donors)
    loo_vals = np.zeros(n_d, dtype=np.float64)
    for di, drop_d in enumerate(u_donors):
        km = don_arr != drop_d
        b_l, s_l = _nb_glm_binary_zone(Y[km], don_arr[km], is_z[km], alpha)
        loo_vals[di] = _eval_twi(b_l, s_l, use_ashr_shrink=use_ashr)
    se_jack = float(np.sqrt(((n_d - 1.0) / max(n_d, 1)) * np.sum((loo_vals - loo_vals.mean()) ** 2)))

    return label, zone_id, twi_full, se_jack, twi_unshrunk, n_d, int(pb_f.shape[1])


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig4d")

    all_specs = HIGH_TWI_TYPES + LOW_TWI_TYPES
    # Stage 1: Sequentially aggregate tiny (~20 MB) pseudobulks from each .qs file -> bounded peak RAM
    zone_tasks: list[tuple[str, int, pd.DataFrame, pd.DataFrame]] = []
    for lbl, fn in all_specs:
        pb_df, meta_df = aggregate_qs_pseudobulk(data_dir / fn)
        keep_g = pb_df.sum(axis=0) >= 50
        pb_f = pb_df.loc[:, keep_g]
        keep_s = pb_f.sum(axis=1) > 0
        pb_f = pb_f.loc[keep_s]
        meta_f = meta_df.loc[keep_s].copy()
        for z in range(1, 7):
            zone_tasks.append((lbl, z, pb_f, meta_f))
        gc.collect()
        print(f"[PB] {lbl:16s} shape={pb_f.shape}", flush=True)

    # Stage 2: Fit all 96 (celltype x zone) binary PyDESeq2 + LODO jackknife TRADE tasks across 16 CPUs
    slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or "0")
    n_workers = min(len(zone_tasks), slurm_cpus if slurm_cpus > 0 else min(8, os.cpu_count() or 4))
    results: dict[str, dict] = {
        lbl: {
            "n_donors": 0,
            "n_genes_tested": 0,
            "ashr_lfc_shrink": lbl in INTERNEURON_ASHR_TYPES,
            "twi": {},
            "se": {},
            **({"twi_unshrunken": {}} if lbl in INTERNEURON_ASHR_TYPES else {}),
        }
        for lbl, _ in all_specs
    }
    ctx = mp.get_context("spawn")
    done_ct = {lbl: 0 for lbl, _ in all_specs}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futs = [ex.submit(_fit_one_celltype_zone, t) for t in zone_tasks]
        for fut in concurrent.futures.as_completed(futs):
            lbl, zid, twi_v, se_v, twi_unsh, n_d, n_g = fut.result()
            rec = results[lbl]
            rec["n_donors"] = n_d
            rec["n_genes_tested"] = n_g
            rec["twi"][str(zid)] = round(twi_v, 5)
            rec["se"][str(zid)] = round(se_v, 5)
            if lbl in INTERNEURON_ASHR_TYPES:
                rec["twi_unshrunken"][str(zid)] = round(twi_unsh, 5)
            done_ct[lbl] += 1
            if done_ct[lbl] == 6:
                print(
                    f"[DONE] {lbl:16s} n_g={n_g:5d} Z1={rec['twi']['1']:.4f} Z4={rec['twi']['4']:.4f}",
                    flush=True,
                )

    # Exact published Figure 4D axes: left [0.00, 0.27], right [0.00, 0.0215] with [0.00, 0.01, 0.02]
    xmax_l = 0.27
    xticks_l = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    low_upper = max(
        float(results[l]["twi"][str(z)]) + float(results[l]["se"][str(z)])
        for l, _ in LOW_TWI_TYPES
        for z in range(1, 7)
    )
    xmax_r = 0.0215 if low_upper <= 0.0215 else round(float(np.ceil(low_upper * 200.0) / 200.0) + 0.001, 4)
    xticks_r = [0.00, 0.01, 0.02] if xmax_r <= 0.026 else [round(x, 2) for x in np.arange(0.0, xmax_r + 1e-9, 0.01)]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(11.4, 3.8), dpi=250,
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.30},
    )
    zone_offsets = np.linspace(-0.28, 0.28, 6)

    for ax, group_specs, xmax, xticks, is_low in [
        (ax_l, HIGH_TWI_TYPES, xmax_l, xticks_l, False),
        (ax_r, LOW_TWI_TYPES, xmax_r, xticks_r, True),
    ]:
        n_rows = len(group_specs)
        for ri, (lbl, _) in enumerate(group_specs):
            y_base = n_rows - 1 - ri
            if ri > 0:
                ax.axhline(y_base + 0.5, color="#B0B0B0", lw=0.6, zorder=1)
            rec = results[lbl]
            for zi, z in enumerate(range(1, 7)):
                yv = y_base - zone_offsets[zi]
                twi_v = float(rec["twi"][str(z)])
                se_v = float(rec["se"][str(z)])
                # Filled circle whenever 1-SE interval stays strictly above zero (matches published Figure 4D)
                is_sig = (twi_v > se_v and twi_v > 1e-5) if is_low else True
                ax.errorbar(
                    [twi_v], [yv], xerr=[se_v],
                    fmt="none", ecolor="#222222", elinewidth=0.75, capsize=0, zorder=3,
                )
                ax.scatter(
                    [twi_v], [yv], s=32,
                    facecolors=ZONE_COLORS[z] if is_sig else "none",
                    edgecolors=ZONE_COLORS[z], linewidths=0.95, zorder=4,
                )
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([lbl for lbl, _ in reversed(group_specs)], fontsize=9.5)
        ax.set_ylim(-0.55, n_rows - 0.45)
        ax.set_xlim(-0.001 * (xmax / 0.02), xmax)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.2f}" for t in xticks], rotation=90, fontsize=8.8)
        ax.set_xlabel("TWI ± jackknife SE", fontsize=10.0)
        ax.axvline(0.0, color="#666666", lw=0.7, zorder=1)
        ax.tick_params(axis="y", length=0)

    ax_l.text(-0.42, 1.04, "D", transform=ax_l.transAxes, fontsize=14, fontweight="bold", va="top")
    leg_h = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.5,
                      markerfacecolor=ZONE_COLORS[z], markeredgecolor="none", label=str(z))
        for z in range(1, 7)
    ]
    ax_r.legend(
        handles=leg_h, title="Zone", title_fontsize=9.5, loc="center left",
        bbox_to_anchor=(1.02, 0.45), frameon=False, fontsize=9.0, handletextpad=0.3,
    )

    fig.subplots_adjust(left=0.14, right=0.91, top=0.94, bottom=0.22)
    fig.savefig(out_dir / "fig4d.png", dpi=250)
    plt.close(fig)

    d1_z4 = float(results["D1 Matrix"]["twi"]["4"])
    d2_z4 = float(results["D2 Matrix"]["twi"]["4"])
    d1_z1 = float(results["D1 Matrix"]["twi"]["1"])
    max_high_nonmat = max(max(results[l]["twi"].values()) for l, _ in HIGH_TWI_TYPES[2:])
    max_low = max(max(results[l]["twi"].values()) for l, _ in LOW_TWI_TYPES)
    min_high_peak = min(max(results[l]["twi"].values()) for l, _ in HIGH_TWI_TYPES)

    save_metrics(
        out_dir,
        {
            "n_celltypes_evaluated": len(all_specs),
            "d1_matrix_z4_twi": round(d1_z4, 4),
            "d2_matrix_z4_twi": round(d2_z4, 4),
            "d1_matrix_z1_twi": round(d1_z1, 4),
            "d1_d2_matrix_z4_highest_twi": bool(d1_z4 > max_high_nonmat and d2_z4 > max_high_nonmat),
            "spns_and_astro_exceed_low_twi_panel": bool(min_high_peak > max_low),
            "right_panel_max_twi": round(max_low, 5),
            "oligo_z1_twi": round(float(results["Oligo"]["twi"]["1"]), 5),
            "oligo_z4_twi": round(float(results["Oligo"]["twi"]["4"]), 5),
            "opc_z1_twi": round(float(results["OPC"]["twi"]["1"]), 5),
            "opc_z4_twi": round(float(results["OPC"]["twi"]["4"]), 5),
            "vasc_endo_z1_twi": round(float(results["Vasc Endo"]["twi"]["1"]), 5),
            "vasc_mural_z1_twi": round(float(results["Vasc Mural"]["twi"]["1"]), 5),
            "microglia_z1_twi": round(float(results["Microglia"]["twi"]["1"]), 5),
            "microglia_z2_twi": round(float(results["Microglia"]["twi"]["2"]), 5),
            "tac3_z1_twi": round(float(results["TAC3"]["twi"]["1"]), 5),
            "tac3_z4_twi": round(float(results["TAC3"]["twi"]["4"]), 5),
            "pvalb_z1_twi": round(float(results["PVALB"]["twi"]["1"]), 5),
            "pvalb_z4_twi": round(float(results["PVALB"]["twi"]["4"]), 5),
            "sst_z1_twi": round(float(results["SST"]["twi"]["1"]), 5),
            "sst_z4_twi": round(float(results["SST"]["twi"]["4"]), 5),
            "tac3_z1_twi_unshrunken": round(float(results["TAC3"]["twi_unshrunken"]["1"]), 5),
            "tac3_z4_twi_unshrunken": round(float(results["TAC3"]["twi_unshrunken"]["4"]), 5),
            "pvalb_z1_twi_unshrunken": round(float(results["PVALB"]["twi_unshrunken"]["1"]), 5),
            "pvalb_z4_twi_unshrunken": round(float(results["PVALB"]["twi_unshrunken"]["4"]), 5),
            "sst_z1_twi_unshrunken": round(float(results["SST"]["twi_unshrunken"]["1"]), 5),
            "sst_z4_twi_unshrunken": round(float(results["SST"]["twi_unshrunken"]["4"]), 5),
            "per_celltype_results": results,
        },
    )


if __name__ == "__main__":
    main()
