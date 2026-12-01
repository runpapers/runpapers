# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 5G-H: ARX, LMO1 dKD 3-contrast Milo DA graphs and beeswarm plots."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

BEESWARM_SUBTYPES = [
    "IN_NFIA/ST18",
    "IN_LMO1/RIC3",
    "IN_CALB2/FBN2",
    "IN_PAX6/ST18",
    "IN_PBX3/GRIA1",
]


def build_milo_nhoods(
    X_latent: np.ndarray,
    k: int = 30,
    prop: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric kNN graph and refined Milo neighbourhoods on X_scANVI[:, :10]."""
    n = X_latent.shape[0]
    tree = cKDTree(X_latent)
    _, knn_idx = tree.query(X_latent, k=min(k + 1, n))
    adj = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), knn_idx.shape[1])
    cols = knn_idx.ravel()
    adj[rows, cols] = True
    adj = adj | adj.T
    np.fill_diagonal(adj, True)

    rng = np.random.default_rng(seed)
    n_init = max(1, int(round(n * prop)))
    init_cells = rng.choice(n, size=n_init, replace=False)

    snapped = []
    seen = set()
    for c in init_cells:
        nbrs = np.where(adj[c])[0]
        med = np.median(X_latent[nbrs], axis=0, keepdims=True)
        dists = cdist(X_latent[nbrs], med, metric="euclidean").ravel()
        best = int(nbrs[int(np.argmin(dists))])
        if best not in seen:
            seen.add(best)
            snapped.append(best)

    index_cells = np.array(snapped, dtype=int)
    nhoods = adj[index_cells, :].T.astype(np.float64)
    overlap = nhoods.T @ nhoods
    return index_cells, nhoods, overlap


def calc_tmm_factors(Y: np.ndarray) -> np.ndarray:
    """Robinson & Oshlack (2010) TMM normalization factors (edgeR default)."""
    lib = Y.sum(axis=0).astype(np.float64)
    s = Y.shape[1]
    if s <= 1 or np.any(lib <= 0):
        return np.ones(s, dtype=np.float64)
    q75 = np.percentile(Y / lib[None, :], 75, axis=0)
    ref = int(np.argmax(lib)) if np.all(q75 == 0) else int(np.argmin(np.abs(q75 - np.mean(q75))))
    f = np.ones(s, dtype=np.float64)
    yr, nr = Y[:, ref], lib[ref]
    for j in range(s):
        if j == ref:
            continue
        yj, nj = Y[:, j], lib[j]
        pos = (yj > 0) & (yr > 0)
        if np.sum(pos) < 3:
            continue
        p_j, p_r = yj[pos] / nj, yr[pos] / nr
        M = np.log2(p_j / p_r)
        A = 0.5 * np.log2(p_j * p_r)
        v = (nj - yj[pos]) / (nj * yj[pos]) + (nr - yr[pos]) / (nr * yr[pos])
        n_pos = len(M)
        lo_m, hi_m = int(np.floor(n_pos * 0.30)), int(np.ceil(n_pos * 0.70))
        lo_a, hi_a = int(np.floor(n_pos * 0.05)), int(np.ceil(n_pos * 0.95))
        rm = np.argsort(np.argsort(M))
        ra = np.argsort(np.argsort(A))
        keep = (rm >= lo_m) & (rm < hi_m) & (ra >= lo_a) & (ra < hi_a) & np.isfinite(v) & (v > 0)
        if np.sum(keep) < 2:
            keep = np.isfinite(v) & (v > 0)
        w = 1.0 / v[keep]
        f[j] = 2.0 ** (np.sum(w * M[keep]) / np.sum(w))
    return f / np.exp(np.mean(np.log(f)))


def nb_deviance(y: np.ndarray, mu: np.ndarray, phi: float) -> float:
    mu = np.clip(mu, 1e-10, 1e12)
    t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    if phi > 1e-10:
        inv_phi = 1.0 / phi
        t2 = (y + inv_phi) * np.log((1.0 + phi * y) / (1.0 + phi * mu))
    else:
        t2 = y - mu
    return float(2.0 * np.sum(np.maximum(t1 - t2, 0.0)))


def fit_nb_glm(
    y: np.ndarray,
    D: np.ndarray,
    offset: np.ndarray,
    phi: float,
    ridge: float = 1e-6,
    max_iter: int = 40,
) -> tuple[np.ndarray, np.ndarray, float]:
    p = D.shape[1]
    y_mean = max(float(np.mean(y / np.exp(offset))), 1e-4)
    beta, *_ = np.linalg.lstsq(D, np.full(len(y), np.log(y_mean)), rcond=None)
    eye = np.eye(p) * ridge
    eta = np.clip(offset + D @ beta, -15.0, 15.0)
    mu = np.exp(eta)
    dev = nb_deviance(y, mu, phi)
    for _ in range(max_iter):
        w = mu / (1.0 + phi * mu)
        z = (y - mu) / mu
        XtW = D.T * w[None, :]
        H = XtW @ D + eye
        g = XtW @ z
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        alpha = 1.0
        improved = False
        for _ in range(12):
            b_new = beta + alpha * step
            eta_new = np.clip(offset + D @ b_new, -15.0, 15.0)
            mu_new = np.exp(eta_new)
            dev_new = nb_deviance(y, mu_new, phi)
            if dev_new <= dev + 1e-9:
                beta, eta, mu, dev = b_new, eta_new, mu_new, dev_new
                improved = True
                break
            alpha *= 0.5
        if not improved or np.linalg.norm(alpha * step) < 1e-7:
            break
    return beta, mu, dev


def estimate_common_dispersion(Y: np.ndarray, D: np.ndarray, offset: np.ndarray) -> float:
    H, _ = Y.shape
    p = D.shape[1]
    mus = np.zeros_like(Y, dtype=np.float64)
    for h in range(H):
        _, mus[h], _ = fit_nb_glm(Y[h], D, offset, phi=0.05)

    def neg_cr_apl(log_phi: float) -> float:
        phi = float(np.exp(log_phi))
        r = 1.0 / phi
        total = 0.0
        for h in range(H):
            y = Y[h]
            mu = np.clip(mus[h], 1e-8, 1e10)
            ll = np.sum(
                special.gammaln(y + r)
                - special.gammaln(r)
                - special.gammaln(y + 1.0)
                + r * np.log(r / (r + mu))
                + y * np.log(mu / (r + mu))
            )
            w = mu / (1.0 + phi * mu)
            info = (D.T * w[None, :]) @ D + np.eye(p) * 1e-8
            sign, logdet = np.linalg.slogdet(info)
            total += ll + (-0.5 * logdet if sign > 0 else 0.0)
        return -float(total)

    res = optimize.minimize_scalar(neg_cr_apl, bounds=(-5.0, 2.0), method="bounded")
    return float(np.exp(res.x))


def squeeze_var_ql(s2: np.ndarray, df_res: int) -> tuple[np.ndarray, float, float]:
    pos = s2[np.isfinite(s2) & (s2 > 1e-8)]
    if len(pos) < 5 or df_res <= 0:
        return np.maximum(s2, 1e-4), 0.0, float(np.median(pos)) if len(pos) else 1.0
    z = np.log(pos)
    e = z - special.digamma(df_res / 2.0) + np.log(df_res / 2.0)
    var_e = float(np.var(e, ddof=1)) - float(special.polygamma(1, df_res / 2.0))
    if var_e <= 1e-6:
        d0 = 1e4
    else:
        def f_trig(x: float) -> float:
            return float(special.polygamma(1, x) - var_e)

        lo, hi = 1e-3, 1e4
        d0 = 2.0 * optimize.brentq(f_trig, lo, hi) if f_trig(lo) * f_trig(hi) < 0 else 10.0
    s0_sq = float(np.exp(np.mean(e) + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    s2_post = (d0 * s0_sq + df_res * np.maximum(s2, 0.0)) / (d0 + df_res)
    return s2_post, float(d0), s0_sq


def weighted_bh_fdr(pvals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    w = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    order = np.argsort(p)
    p_s, w_s = p[order], w[order]
    w_cum = np.cumsum(w_s)
    q_s = np.minimum(1.0, p_s * w_cum[-1] / w_cum)
    q_s = np.minimum.accumulate(q_s[::-1])[::-1]
    q = np.empty_like(q_s)
    q[order] = np.clip(q_s, 0.0, 1.0)
    return q


def test_contrast(
    Y: np.ndarray,
    D_full: np.ndarray,
    contrast_vec: np.ndarray,
    offset: np.ndarray,
    phi: float,
    eff_lib: np.ndarray,
    overlap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run edgeR-style QL F-test for a linear contrast on design ~ 0 + perturbation."""
    H, S = Y.shape
    df_res = max(S - D_full.shape[1], 1)

    # Null design matrix: project D_full onto orthogonal complement of contrast_vec
    c = contrast_vec.astype(np.float64).reshape(-1, 1)
    _, _, Vt = np.linalg.svd(c.T, full_matrices=True)
    null_basis = Vt[1:].T  # (P, P-1)
    D_null = D_full @ null_basis

    prior_lib = 0.125 * eff_lib / np.mean(eff_lib)
    logfc = np.zeros(H, dtype=np.float64)
    lr_stat = np.zeros(H, dtype=np.float64)
    s2 = np.zeros(H, dtype=np.float64)

    for h in range(H):
        y = Y[h]
        _, _, dev_full = fit_nb_glm(y, D_full, offset, phi=phi)
        _, _, dev_null = fit_nb_glm(y, D_null, offset, phi=phi)
        lr_stat[h] = max(dev_null - dev_full, 0.0)
        s2[h] = dev_full / df_res
        beta_sh, _, _ = fit_nb_glm(y + prior_lib, D_full, offset, phi=phi)
        logfc[h] = float((contrast_vec @ beta_sh) / np.log(2.0))

    s2_post, d0, _ = squeeze_var_ql(s2, df_res)
    f_stat = lr_stat / np.maximum(s2_post, 1e-8)
    pvals = stats.f.sf(f_stat, 1.0, df_res + d0)

    # graph-overlap SpatialFDR weighting matching composition2_milo.Rmd line 502
    nhood_sizes = np.maximum(np.diag(overlap), 1.0)
    # Weight each neighbourhood inversely by overlap multiplicity
    weights = 1.0 / np.maximum(np.sum(overlap / nhood_sizes[:, None], axis=1), 1.0)
    spatial_fdr = weighted_bh_fdr(pvals, weights)
    return logfc, f_stat, pvals, spatial_fdr


def beeswarm_offsets(vals: np.ndarray, width: float = 0.34, n_bins: int = 24) -> np.ndarray:
    """Deterministic quasirandom-style beeswarm vertical offsets."""
    n = len(vals)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < 1e-9:
        return np.linspace(-width / 2.0, width / 2.0, n)
    bins = np.floor((vals - lo) / (hi - lo + 1e-9) * n_bins).astype(int)
    offsets = np.zeros(n, dtype=np.float64)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        k = len(idx)
        if k > 1:
            # Spread symmetrically around 0, sorted by value
            order = idx[np.argsort(vals[idx])]
            spread = np.linspace(-width * min(1.0, k / 7.0), width * min(1.0, k / 7.0), k)
            # Interleave center-out so dense clusters bulge nicely
            seq = np.zeros(k)
            mid = k // 2
            seq[0] = 0.0 if k % 2 == 1 else spread[mid]
            offsets[order] = spread
    return offsets


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad", backed="r")
    obs = adata.obs.copy()
    X_scanvi = np.asarray(adata.obsm["X_scANVI"], dtype=np.float64)
    X_umap = np.asarray(adata.obsm["X_umap"], dtype=np.float64)
    adata.file.close()

    # Human INs (both HM2D and LMO1 batches), matching composition2_milo.Rmd lines 462-478
    is_h = (obs["species"].astype(str) != "macaque").values
    idx_all = np.where(is_h)[0]
    h_obs = obs.iloc[idx_all]
    nt_pool = idx_all[(h_obs["Gene_target"].astype(str) == "non-targeting").values]
    arx_pool = idx_all[(h_obs["Gene_target"].astype(str) == "ARX").values]
    dkd_pool = idx_all[(h_obs["Gene_target"].astype(str) == "ARX,LMO1").values]

    rng = np.random.default_rng(seed + 505)
    sel_nt = rng.choice(nt_pool, size=500, replace=False)
    sel_arx = rng.choice(arx_pool, size=500, replace=False)
    sel_dkd = rng.choice(dkd_pool, size=400, replace=False)
    sel = np.concatenate([sel_nt, sel_arx, sel_dkd])

    df_cells = obs.iloc[sel].copy().reset_index(drop=True)
    df_cells["cond"] = (
        ["NT"] * 500 + ["ARX"] * 500 + ["dKD"] * 400
    )
    X_lat = X_scanvi[sel, :10]
    XY = X_umap[sel]

    index_cells, nhoods, overlap = build_milo_nhoods(X_lat, k=30, prop=0.1, seed=seed + 505)
    H = len(index_cells)

    df_cells["sample"] = (
        df_cells["individual"].astype(str)
        + "-"
        + df_cells["Gene_target"].astype(str)
        + "-"
        + df_cells["batch_name"].astype(str)
        + "-"
        + df_cells["stage"].astype(str)
    )
    samples = sorted(df_cells["sample"].unique().tolist())
    sample_idx = {s: i for i, s in enumerate(samples)}
    S = len(samples)
    Y = np.zeros((H, S), dtype=np.float64)
    for c_i, s_name in enumerate(df_cells["sample"].values):
        Y[:, sample_idx[s_name]] += nhoods[c_i, :]

    design_df = (
        df_cells[["sample", "cond"]]
        .drop_duplicates(subset=["sample"])
        .set_index("sample")
        .reindex(samples)
    )
    # Design ~ 0 + perturbation (columns: NT, ARX, dKD)
    D_full = np.column_stack(
        [
            (design_df["cond"] == "NT").astype(float).values,
            (design_df["cond"] == "ARX").astype(float).values,
            (design_df["cond"] == "dKD").astype(float).values,
        ]
    )

    tmm = calc_tmm_factors(Y)
    eff_lib = np.maximum(Y.sum(axis=0) * tmm, 1.0)
    offset = np.log(eff_lib)
    phi = estimate_common_dispersion(Y, D_full, offset)

    # Majority subtype annotation per neighbourhood
    st_vals = df_cells["subtype"].astype(str).values
    maj_st, maj_frac = [], []
    for h in range(H):
        members = st_vals[nhoods[:, h] > 0]
        vc = pd.Series(members).value_counts()
        maj_st.append(str(vc.index[0]))
        maj_frac.append(float(vc.iloc[0] / len(members)))

    contrasts = [
        ("ARX_vs_NT", "ARX versus NT", np.array([-1.0, 1.0, 0.0])),
        ("dKD_vs_ARX", "dKD versus ARX", np.array([0.0, -1.0, 1.0])),
        ("dKD_vs_NT", "dKD versus NT", np.array([-1.0, 0.0, 1.0])),
    ]
    da_tables = {}
    all_rows = []
    for key, title, cvec in contrasts:
        lfc, f_stat, pvals, sfdr = test_contrast(Y, D_full, cvec, offset, phi, eff_lib, overlap)
        df_c = pd.DataFrame(
            {
                "contrast": key,
                "nhood_id": np.arange(H),
                "index_cell": index_cells,
                "nhood_size": np.diag(overlap).astype(int),
                "umap1": XY[index_cells, 0],
                "umap2": XY[index_cells, 1],
                "logFC": lfc,
                "F": f_stat,
                "PValue": pvals,
                "SpatialFDR": sfdr,
                "subtype": maj_st,
                "subtype_fraction": maj_frac,
            }
        )
        da_tables[key] = df_c
        all_rows.append(df_c)
    pd.concat(all_rows, ignore_index=True).to_csv(out_dir / "milo_dkd_3contrasts.csv", index=False)

    # Plot Figure 5G (left 4 columns: UMAP + 3 Milo graphs) and 5H (right column: 2 stacked beeswarms)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
            "axes.linewidth": 0.75,
        }
    )
    cmap = LinearSegmentedColormap.from_list("milo_div", ["#709AE1", "#FFFFFF", "#FD7446"])
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)

    fig = plt.figure(figsize=(14.4, 3.8), dpi=300)
    gs_left = fig.add_gridspec(1, 4, left=0.01, right=0.67, top=0.88, bottom=0.12, wspace=0.08)
    gs_bee = fig.add_gridspec(2, 1, left=0.775, right=0.99, top=0.88, bottom=0.14, hspace=0.40)

    # 5G left: downsampled UMAP colored by condition (NT, ARX, dKD)
    ax_u = fig.add_subplot(gs_left[0, 0])
    cond_colors = [("NT", "#75a3d0"), ("ARX", "#f39c57"), ("dKD", "#5fb869")]
    for cname, col in cond_colors:
        m = (df_cells["cond"] == cname).values
        ax_u.scatter(XY[m, 0], XY[m, 1], s=7.5, c=col, alpha=0.68, linewidths=0, label=cname, rasterized=True)
    ax_u.set_xticks([])
    ax_u.set_yticks([])
    for sp in ax_u.spines.values():
        sp.set_visible(False)
    ax_u.legend(
        frameon=False,
        loc="lower right",
        markerscale=2.0,
        handletextpad=0.25,
        labelspacing=0.35,
        fontsize=8.5,
    )
    ax_u.set_title("Downsampled INs", fontsize=9.5, pad=4)

    # Precompute graph edges once (shared across all 3 contrasts)
    ux = XY[index_cells, 0]
    uy = XY[index_cells, 1]
    segs, widths = [], []
    for i in range(H):
        for j in range(i + 1, H):
            ov = float(overlap[i, j])
            if ov > 0:
                segs.append([(ux[i], uy[i]), (ux[j], uy[j])])
                widths.append(0.12 + 0.025 * min(ov, 50.0))
    sizes = np.clip(np.diag(overlap), 20, 120) * 0.88
    xlim_u, ylim_u = ax_u.get_xlim(), ax_u.get_ylim()

    for ci, (key, title, _) in enumerate(contrasts):
        ax_g = fig.add_subplot(gs_left[0, ci + 1])
        da = da_tables[key]
        if segs:
            ax_g.add_collection(LineCollection(segs, colors="#b8b8b8", linewidths=widths, alpha=0.38, zorder=1))
        sig = da["SpatialFDR"].values < 0.05
        lfc = np.clip(da["logFC"].values, -6.0, 6.0)
        ns = ~sig
        if np.any(ns):
            ax_g.scatter(ux[ns], uy[ns], s=sizes[ns], c="#ffffff", edgecolors="#333333", linewidths=0.55, zorder=2)
        if np.any(sig):
            ax_g.scatter(ux[sig], uy[sig], s=sizes[sig], c=cmap(norm(lfc[sig])), edgecolors="#222222", linewidths=0.6, zorder=3)
        ax_g.set_xlim(xlim_u)
        ax_g.set_ylim(ylim_u)
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_visible(False)
        ax_g.set_title(title, fontsize=9.5, pad=4)

    # 5H right: two stacked beeswarm plots (ARX versus NT on top, dKD versus ARX on bottom)
    for bi, (key, title) in enumerate([("ARX_vs_NT", "ARX versus NT"), ("dKD_vs_ARX", "dKD versus ARX")]):
        ax_b = fig.add_subplot(gs_bee[bi, 0])
        da = da_tables[key]
        for yi, st in enumerate(BEESWARM_SUBTYPES):
            sub_st = da[da["subtype"] == st]
            if len(sub_st) == 0:
                continue
            vals = np.clip(sub_st["logFC"].values, -6.0, 6.0)
            sig = sub_st["SpatialFDR"].values < 0.05
            y_off = beeswarm_offsets(vals, width=0.32)
            # Non-significant grey, significant colored by logFC
            if np.any(~sig):
                ax_b.scatter(vals[~sig], yi + y_off[~sig], s=18, c="#6e6e6e", alpha=0.85, linewidths=0, zorder=2)
            if np.any(sig):
                ax_b.scatter(vals[sig], yi + y_off[sig], s=20, c=cmap(norm(vals[sig])), alpha=0.95, linewidths=0, zorder=3)
        ax_b.set_xlim(-6.5, 6.5)
        ax_b.set_xticks([-6, -3, 0, 3, 6])
        if bi == 0:
            ax_b.set_xticklabels([])
        else:
            ax_b.set_xlabel("logFC", fontsize=9.5)
        ax_b.set_ylim(-0.6, len(BEESWARM_SUBTYPES) - 0.4)
        ax_b.set_yticks(range(len(BEESWARM_SUBTYPES)))
        ax_b.set_yticklabels(BEESWARM_SUBTYPES, fontsize=8.5)
        ax_b.set_title(title, loc="left", fontsize=9.5, pad=3)
        for sp in ax_b.spines.values():
            sp.set_linewidth(0.75)

    fig.savefig(out_dir / "fig5gh.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5gh.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Metrics for targets
    da_arx = da_tables["ARX_vs_NT"]
    da_dkd = da_tables["dKD_vs_ARX"]
    da_dkd_nt = da_tables["dKD_vs_NT"]

    arx_lmo1 = da_arx[da_arx["subtype"] == "IN_LMO1/RIC3"]
    dkd_lmo1 = da_dkd[da_dkd["subtype"] == "IN_LMO1/RIC3"]
    dkd_pbx3 = da_dkd[da_dkd["subtype"] == "IN_PBX3/GRIA1"]

    arx_lmo1_med = float(arx_lmo1["logFC"].median()) if len(arx_lmo1) else float("nan")
    arx_lmo1_n_sig_pos = int(((arx_lmo1["SpatialFDR"] < 0.05) & (arx_lmo1["logFC"] > 0)).sum())
    dkd_lmo1_sig = dkd_lmo1[dkd_lmo1["SpatialFDR"] < 0.05]
    dkd_lmo1_n_sig_neg = int((dkd_lmo1_sig["logFC"] < -2.0).sum())
    dkd_lmo1_n_sig_pos = int((dkd_lmo1_sig["logFC"] > 1.0).sum())
    dkd_pbx3_med = float(dkd_pbx3["logFC"].median()) if len(dkd_pbx3) else float("nan")

    metrics = {
        "n_cells_downsampled": int(len(df_cells)),
        "n_nhoods": int(H),
        "arx_vs_nt_n_sig": int((da_arx["SpatialFDR"] < 0.05).sum()),
        "dkd_vs_arx_n_sig": int((da_dkd["SpatialFDR"] < 0.05).sum()),
        "dkd_vs_nt_n_sig": int((da_dkd_nt["SpatialFDR"] < 0.05).sum()),
        "arx_vs_nt_lmo1_ric3_median_logfc": arx_lmo1_med,
        "arx_vs_nt_lmo1_ric3_n_sig_pos": arx_lmo1_n_sig_pos,
        "dkd_vs_arx_lmo1_ric3_min_logfc": float(dkd_lmo1["logFC"].min()) if len(dkd_lmo1) else float("nan"),
        "dkd_vs_arx_lmo1_ric3_max_logfc": float(dkd_lmo1["logFC"].max()) if len(dkd_lmo1) else float("nan"),
        "dkd_vs_arx_lmo1_ric3_n_sig_neg_lt_m2": dkd_lmo1_n_sig_neg,
        "dkd_vs_arx_lmo1_ric3_n_sig_pos_gt_1": dkd_lmo1_n_sig_pos,
        "dkd_vs_arx_pbx3_median_logfc": dkd_pbx3_med,
        "arx_vs_nt_lmo1_ric3_enriched": bool(arx_lmo1_med > 2.0 and arx_lmo1_n_sig_pos >= 5),
        "dkd_vs_arx_lmo1_ric3_bimodal_rescue": bool(dkd_lmo1_n_sig_neg >= 1 and dkd_lmo1_n_sig_pos >= 1),
        "dkd_vs_arx_pbx3_enriched": bool(dkd_pbx3_med > 1.0),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
