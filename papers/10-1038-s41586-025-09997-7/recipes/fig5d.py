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
"""Reproduce Figure 5D: Human and macaque ARX KD downsampled UMAPs and Milo DA neighbourhood graphs."""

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
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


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
    # Symmetric binary adjacency with self-loops (matching miloR::buildGraph)
    adj = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), knn_idx.shape[1])
    cols = knn_idx.ravel()
    adj[rows, cols] = True
    adj = adj | adj.T
    np.fill_diagonal(adj, True)

    rng = np.random.default_rng(seed)
    n_init = max(1, int(round(n * prop)))
    init_cells = rng.choice(n, size=n_init, replace=False)

    # Refined sampling: snap each seed to cell nearest the coordinate median of its kNN neighbourhood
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
    # nhoods: (N, H) binary matrix
    nhoods = adj[index_cells, :].T.astype(np.float64)
    overlap = nhoods.T @ nhoods  # (H, H)
    return index_cells, nhoods, overlap


def calc_tmm_factors(Y: np.ndarray) -> np.ndarray:
    """Robinson & Oshlack (2010) TMM normalization factors (edgeR default)."""
    lib = Y.sum(axis=0).astype(np.float64)
    s = Y.shape[1]
    if s <= 1 or np.any(lib <= 0):
        return np.ones(s, dtype=np.float64)
    # Reference column: closest 75th percentile of normalized counts to mean
    q75 = np.percentile(Y / lib[None, :], 75, axis=0)
    if np.all(q75 == 0):
        ref = int(np.argmax(lib))
    else:
        ref = int(np.argmin(np.abs(q75 - np.mean(q75))))
    f = np.ones(s, dtype=np.float64)
    yr = Y[:, ref]
    nr = lib[ref]
    for j in range(s):
        if j == ref:
            continue
        yj = Y[:, j]
        nj = lib[j]
        pos = (yj > 0) & (yr > 0)
        if np.sum(pos) < 3:
            continue
        p_j = yj[pos] / nj
        p_r = yr[pos] / nr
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
    f = f / np.exp(np.mean(np.log(f)))
    return f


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
    """Fit NB GLM (log link) via damped IRLS."""
    p = D.shape[1]
    y_mean = max(float(np.mean(y / np.exp(offset))), 1e-4)
    beta = np.zeros(p, dtype=np.float64)
    # Initialize intercept/mean
    eta0 = np.full(len(y), np.log(y_mean))
    beta, *_ = np.linalg.lstsq(D, eta0, rcond=None)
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
        # Backtracking line search to guarantee deviance decrease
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
    """Estimate common NB dispersion via Cox-Reid adjusted profile log-likelihood."""
    # Pre-fit Poisson means for fast dispersion optimization
    H, S = Y.shape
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
            cr = -0.5 * logdet if sign > 0 else 0.0
            total += ll + cr
        return -float(total)

    res = optimize.minimize_scalar(neg_cr_apl, bounds=(-5.0, 2.0), method="bounded")
    return float(np.exp(res.x))


def squeeze_var_ql(s2: np.ndarray, df_res: int) -> tuple[np.ndarray, float, float]:
    """Empirical Bayes QL dispersion moderation (Smyth 2004 / edgeR::glmQLFit)."""
    pos = s2[np.isfinite(s2) & (s2 > 1e-8)]
    if len(pos) < 5 or df_res <= 0:
        return np.maximum(s2, 1e-4), 0.0, float(np.median(pos)) if len(pos) else 1.0
    z = np.log(pos)
    e = z - special.digamma(df_res / 2.0) + np.log(df_res / 2.0)
    var_e = float(np.var(e, ddof=1)) - float(special.polygamma(1, df_res / 2.0))
    if var_e <= 1e-6:
        d0 = 1e4
    else:
        # Solve trigamma(d0/2) = var_e
        def f_trig(x: float) -> float:
            return float(special.polygamma(1, x) - var_e)

        lo, hi = 1e-3, 1e4
        if f_trig(lo) * f_trig(hi) < 0:
            x_star = optimize.brentq(f_trig, lo, hi)
            d0 = 2.0 * x_star
        else:
            d0 = 10.0
    s0_sq = float(np.exp(np.mean(e) + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    s2_post = (d0 * s0_sq + df_res * np.maximum(s2, 0.0)) / (d0 + df_res)
    return s2_post, float(d0), s0_sq


def weighted_bh_fdr(pvals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted Benjamini-Hochberg SpatialFDR (miloR::graphSpatialFDR)."""
    p = np.asarray(pvals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    order = np.argsort(p)
    p_s = p[order]
    w_s = w[order]
    w_cum = np.cumsum(w_s)
    total_w = w_cum[-1]
    q_s = np.minimum(1.0, p_s * total_w / w_cum)
    q_s = np.minimum.accumulate(q_s[::-1])[::-1]
    q = np.empty_like(q_s)
    q[order] = np.clip(q_s, 0.0, 1.0)
    return q


def run_milo_species(
    obs: pd.DataFrame,
    X_scanvi: np.ndarray,
    X_umap: np.ndarray,
    species: str,
    seed: int,
    n_nt: int = 500,
    n_pert: int = 400,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run Milo DA for ARX KD vs NT in human or macaque HM2D INs."""
    mask = (obs["batch"].astype(str) == "HM2D") & (obs["species"].astype(str) == species)
    idx_all = np.where(mask.values)[0]
    sub_obs = obs.iloc[idx_all]
    nt_pool = idx_all[(sub_obs["Gene_target"].astype(str) == "non-targeting").values]
    arx_pool = idx_all[(sub_obs["Gene_target"].astype(str) == "ARX").values]

    rng = np.random.default_rng(seed)
    sel_nt = rng.choice(nt_pool, size=n_nt, replace=False)
    sel_arx = rng.choice(arx_pool, size=n_pert, replace=False)
    sel = np.concatenate([sel_nt, sel_arx])

    df_cells = obs.iloc[sel].copy().reset_index(drop=True)
    df_cells["pert_label"] = np.where(df_cells["Gene_target"].astype(str) == "non-targeting", "NT", "Perturbed")
    X_lat = X_scanvi[sel, :10]
    XY = X_umap[sel]

    index_cells, nhoods, overlap = build_milo_nhoods(X_lat, k=30, prop=0.1, seed=seed)
    H = len(index_cells)

    # Sample definitions matching composition2_milo.Rmd lines 326 & 399
    if species == "human":
        df_cells["sample"] = (
            df_cells["individual"].astype(str)
            + "-"
            + df_cells["Gene_target"].astype(str)
            + "-"
            + df_cells["batch_name"].astype(str)
            + "-"
            + df_cells["stage"].astype(str)
        )
        covars = ["batch_name", "stage"]
    else:
        df_cells["sample"] = (
            df_cells["individual"].astype(str)
            + "-"
            + df_cells["Gene_target"].astype(str)
            + "-"
            + df_cells["batch_name"].astype(str)
        )
        covars = ["batch_name"]

    samples = sorted(df_cells["sample"].unique().tolist())
    sample_idx = {s: i for i, s in enumerate(samples)}
    S = len(samples)
    Y = np.zeros((H, S), dtype=np.float64)
    for c_i, s_name in enumerate(df_cells["sample"].values):
        Y[:, sample_idx[s_name]] += nhoods[c_i, :]

    design_df = (
        df_cells[["sample", "pert_label"] + covars]
        .drop_duplicates(subset=["sample"])
        .set_index("sample")
        .reindex(samples)
    )
    # Build full-rank design matrix: intercept + covariates + Perturbed indicator (last col)
    cols_list = [np.ones((S, 1), dtype=np.float64)]
    for col in covars:
        dums = pd.get_dummies(design_df[col].astype(str), drop_first=True, dtype=float)
        if dums.shape[1] > 0:
            cols_list.append(dums.values)
    pert_vec = (design_df["pert_label"] == "Perturbed").astype(float).values[:, None]

    # Prune any collinear covariate columns while keeping intercept and pert_vec
    D_cov = np.hstack(cols_list)
    kept = [0]
    for j in range(1, D_cov.shape[1]):
        cand = D_cov[:, kept + [j]]
        if np.linalg.matrix_rank(cand) > len(kept):
            kept.append(j)
    D_null = D_cov[:, kept]
    D_full = np.hstack([D_null, pert_vec])
    if np.linalg.matrix_rank(D_full) <= D_null.shape[1]:
        # Fallback to intercept + perturbation if covariates fully explain perturbation
        D_null = np.ones((S, 1), dtype=np.float64)
        D_full = np.hstack([D_null, pert_vec])

    tmm = calc_tmm_factors(Y)
    eff_lib = np.maximum(Y.sum(axis=0) * tmm, 1.0)
    offset = np.log(eff_lib)
    phi = estimate_common_dispersion(Y, D_full, offset)

    # Prior count for finite shrunk logFC (edgeR default prior.count = 0.125)
    prior_lib = 0.125 * eff_lib / np.mean(eff_lib)
    df_res = max(S - D_full.shape[1], 1)

    logfc = np.zeros(H, dtype=np.float64)
    lr_stat = np.zeros(H, dtype=np.float64)
    s2 = np.zeros(H, dtype=np.float64)

    for h in range(H):
        y = Y[h]
        _, _, dev_full = fit_nb_glm(y, D_full, offset, phi=phi)
        _, _, dev_null = fit_nb_glm(y, D_null, offset, phi=phi)
        lr_stat[h] = max(dev_null - dev_full, 0.0)
        s2[h] = dev_full / df_res
        # Shrunk log2FC with edgeR-style prior count
        beta_shrunk, _, _ = fit_nb_glm(y + prior_lib, D_full, offset, phi=phi)
        logfc[h] = float(beta_shrunk[-1] / np.log(2.0))

    s2_post, d0, _ = squeeze_var_ql(s2, df_res)
    f_stat = lr_stat / np.maximum(s2_post, 1e-8)
    pvals = stats.f.sf(f_stat, 1.0, df_res + d0)

    # k-distance SpatialFDR weighting in X_scANVI[:, :10]
    nhood_dists = cdist(X_lat[index_cells], X_lat[index_cells], metric="euclidean")
    k_eff = min(30, H - 1)
    kth_dist = np.partition(nhood_dists, k_eff, axis=1)[:, k_eff]
    weights = 1.0 / np.maximum(kth_dist, 1e-6)
    spatial_fdr = weighted_bh_fdr(pvals, weights)

    # Majority subtype annotation per neighbourhood
    st_vals = df_cells["subtype"].astype(str).values
    maj_st = []
    maj_frac = []
    for h in range(H):
        members = st_vals[nhoods[:, h] > 0]
        vc = pd.Series(members).value_counts()
        maj_st.append(str(vc.index[0]))
        maj_frac.append(float(vc.iloc[0] / len(members)))

    da_df = pd.DataFrame(
        {
            "species": species,
            "nhood_id": np.arange(H),
            "index_cell": index_cells,
            "nhood_size": np.diag(overlap).astype(int),
            "umap1": XY[index_cells, 0],
            "umap2": XY[index_cells, 1],
            "logFC": logfc,
            "F": f_stat,
            "PValue": pvals,
            "SpatialFDR": spatial_fdr,
            "subtype": maj_st,
            "subtype_fraction": maj_frac,
        }
    )
    return df_cells, da_df, XY, index_cells, overlap


def plot_milo_row(
    ax_umap: plt.Axes,
    ax_graph: plt.Axes,
    df_cells: pd.DataFrame,
    XY: np.ndarray,
    da_df: pd.DataFrame,
    overlap: np.ndarray,
    cmap: LinearSegmentedColormap,
    norm: TwoSlopeNorm,
    alpha: float = 0.05,
    species_label: str = "",
) -> None:
    """Plot left downsampled UMAP and right Milo neighbourhood DA graph."""
    pert = df_cells["pert_label"].values
    nt_m = pert == "NT"
    pt_m = pert == "Perturbed"
    ax_umap.scatter(XY[nt_m, 0], XY[nt_m, 1], s=11, c="#75a3d0", alpha=0.72, linewidths=0, label="NT", rasterized=True)
    ax_umap.scatter(XY[pt_m, 0], XY[pt_m, 1], s=11, c="#f39c57", alpha=0.72, linewidths=0, label="Perturbed", rasterized=True)
    ax_umap.set_ylabel("UMAP2", fontsize=9.5)
    ax_umap.spines["top"].set_visible(False)
    ax_umap.spines["right"].set_visible(False)
    ax_umap.text(
        0.03,
        0.96,
        species_label,
        transform=ax_umap.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        fontweight="bold",
    )

    # Neighbourhood graph edges (overlap > 0)
    ux = da_df["umap1"].values
    uy = da_df["umap2"].values
    segs, widths = [], []
    H = len(da_df)
    for i in range(H):
        for j in range(i + 1, H):
            ov = float(overlap[i, j])
            if ov > 0:
                segs.append([(ux[i], uy[i]), (ux[j], uy[j])])
                widths.append(0.15 + 0.035 * min(ov, 50.0))
    if segs:
        lc = LineCollection(segs, colors="#b5b5b5", linewidths=widths, alpha=0.45, zorder=1)
        ax_graph.add_collection(lc)

    # Neighbourhood nodes: color by logFC if SpatialFDR < alpha, else white
    sig = da_df["SpatialFDR"].values < alpha
    lfc = np.clip(da_df["logFC"].values, -6.0, 6.0)
    sizes = np.clip(da_df["nhood_size"].values, 20, 120) * 1.15
    # Draw non-significant first, then significant on top
    ns = ~sig
    if np.any(ns):
        ax_graph.scatter(
            ux[ns],
            uy[ns],
            s=sizes[ns],
            c="#ffffff",
            edgecolors="#333333",
            linewidths=0.6,
            zorder=2,
        )
    if np.any(sig):
        ax_graph.scatter(
            ux[sig],
            uy[sig],
            s=sizes[sig],
            c=cmap(norm(lfc[sig])),
            edgecolors="#222222",
            linewidths=0.65,
            zorder=3,
        )
    ax_graph.set_xlim(ax_umap.get_xlim())
    ax_graph.set_ylim(ax_umap.get_ylim())
    ax_graph.set_xticks([])
    ax_graph.set_yticks([])
    for sp in ax_graph.spines.values():
        sp.set_visible(False)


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

    h_cells, h_da, h_xy, _, h_ov = run_milo_species(obs, X_scanvi, X_umap, "human", seed=seed + 101)
    q_cells, q_da, q_xy, _, q_ov = run_milo_species(obs, X_scanvi, X_umap, "macaque", seed=seed + 202)

    pd.concat([h_da, q_da], ignore_index=True).to_csv(out_dir / "milo_arx_kd_da.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 0.75,
        }
    )
    cmap = LinearSegmentedColormap.from_list("milo_div", ["#709AE1", "#FFFFFF", "#FD7446"])
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)

    fig = plt.figure(figsize=(9.5, 5.4), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.05, 0.88], wspace=0.14, hspace=0.22)

    ax_hu = fig.add_subplot(gs[0, 0])
    ax_hg = fig.add_subplot(gs[0, 1])
    ax_qu = fig.add_subplot(gs[1, 0])
    ax_qg = fig.add_subplot(gs[1, 1])
    ax_leg = fig.add_subplot(gs[:, 2])
    ax_leg.axis("off")

    plot_milo_row(ax_hu, ax_hg, h_cells, h_xy, h_da, h_ov, cmap, norm, alpha=0.05, species_label="Human 2D")
    plot_milo_row(ax_qu, ax_qg, q_cells, q_xy, q_da, q_ov, cmap, norm, alpha=0.05, species_label="Macaque 2D")
    ax_hu.set_title("ARX KD", loc="left", fontsize=10.5, pad=6)
    ax_hg.set_title("Milo DA graph (FDR = 0.05)", loc="left", fontsize=9.5, pad=6)
    ax_qu.set_xlabel("UMAP1", fontsize=9.5)

    # Legends on right column
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.text(0.05, 0.88, "Neighbourhood\nsize", ha="left", va="top", fontsize=9)
    for i, sz in enumerate([40, 50, 60, 70, 80, 90]):
        y = 0.74 - i * 0.048
        ax_leg.scatter([0.12], [y], s=[sz * 1.15], facecolor="white", edgecolor="#333333", linewidths=0.7)
        ax_leg.text(0.24, y, str(sz), va="center", ha="left", fontsize=8.5)

    ax_leg.text(0.05, 0.40, "Overlap size", ha="left", va="top", fontsize=9)
    for i, ov_val in enumerate([10, 20, 30, 40, 50]):
        y = 0.32 - i * 0.042
        ax_leg.plot([0.07, 0.19], [y, y], color="#b5b5b5", lw=0.4 + 0.05 * ov_val)
        ax_leg.text(0.24, y, str(ov_val), va="center", ha="left", fontsize=8.5)

    ax_leg.text(0.56, 0.38, "Perturbation", ha="left", va="top", fontsize=9)
    ax_leg.scatter([0.60], [0.29], s=22, color="#75a3d0", linewidths=0)
    ax_leg.text(0.68, 0.29, "NT", va="center", ha="left", fontsize=8.5)
    ax_leg.scatter([0.60], [0.23], s=22, color="#f39c57", linewidths=0)
    ax_leg.text(0.68, 0.23, "Perturbed", va="center", ha="left", fontsize=8.5)

    cax = fig.add_axes([0.855, 0.56, 0.022, 0.20])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([-6, -3, 0, 3, 6])
    cb.ax.set_title("logFC", fontsize=9, pad=5)
    cb.ax.tick_params(labelsize=8.5)

    fig.savefig(out_dir / "fig5d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    def summarize(da: pd.DataFrame) -> dict[str, float | int | bool]:
        lmo1 = da[da["subtype"] == "IN_LMO1/RIC3"]
        phys = da[da["subtype"] != "IN_LMO1/RIC3"]
        n_lmo1_sig_pos = int(((lmo1["SpatialFDR"] < 0.05) & (lmo1["logFC"] > 0)).sum())
        n_phys_sig_neg = int(((phys["SpatialFDR"] < 0.05) & (phys["logFC"] < 0)).sum())
        return {
            "n_nhoods": int(len(da)),
            "n_sig": int((da["SpatialFDR"] < 0.05).sum()),
            "lmo1_mean_logfc": float(lmo1["logFC"].mean()) if len(lmo1) else float("nan"),
            "phys_mean_logfc": float(phys["logFC"].mean()) if len(phys) else float("nan"),
            "n_lmo1_sig_pos": n_lmo1_sig_pos,
            "n_phys_sig_neg": n_phys_sig_neg,
        }

    hs = summarize(h_da)
    qs = summarize(q_da)

    metrics = {
        "human_n_cells_downsampled": int(len(h_cells)),
        "macaque_n_cells_downsampled": int(len(q_cells)),
        "human_n_nhoods": hs["n_nhoods"],
        "human_n_sig_fdr05": hs["n_sig"],
        "human_lmo1_ric3_mean_logfc": hs["lmo1_mean_logfc"],
        "human_phys_mean_logfc": hs["phys_mean_logfc"],
        "human_lmo1_ric3_n_sig_pos": hs["n_lmo1_sig_pos"],
        "human_phys_n_sig_neg": hs["n_phys_sig_neg"],
        "macaque_n_nhoods": qs["n_nhoods"],
        "macaque_n_sig_fdr05": qs["n_sig"],
        "macaque_lmo1_ric3_mean_logfc": qs["lmo1_mean_logfc"],
        "macaque_phys_mean_logfc": qs["phys_mean_logfc"],
        "macaque_lmo1_ric3_n_sig_pos": qs["n_lmo1_sig_pos"],
        "macaque_phys_n_sig_neg": qs["n_phys_sig_neg"],
        "human_lmo1_ric3_enriched_sig": bool(hs["lmo1_mean_logfc"] > 2.0 and hs["n_lmo1_sig_pos"] >= 1),
        "macaque_lmo1_ric3_enriched_sig": bool(qs["lmo1_mean_logfc"] > 2.0 and qs["n_lmo1_sig_pos"] >= 1),
        "physiological_subtypes_depleted_both_species": bool(
            hs["phys_mean_logfc"] < -0.5
            and qs["phys_mean_logfc"] < -0.5
            and hs["n_phys_sig_neg"] >= 1
            and qs["n_phys_sig_neg"] >= 1
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
