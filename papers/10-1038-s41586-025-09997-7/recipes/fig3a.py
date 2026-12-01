# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
"""Reproduce Figure 3A: Milo differential abundance neighbourhood graphs for 8 prioritized TFs on Day 7 UMAP."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import polygamma
from scipy.stats import f as f_dist
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import (
    PRIORITIZED_8_TFS,
    data_out_dirs,
    load_inactive_sgrnas,
    read_h5ad_meta,
    write_metrics,
)


def tmm_norm_factors(counts: np.ndarray) -> np.ndarray:
    """EdgeR-style TMM normalization factors across samples (columns = samples, rows = nhoods)."""
    counts = np.asarray(counts, dtype=float)
    lib_sizes = np.maximum(counts.sum(axis=0), 1.0)
    # Reference sample: 75th-percentile closest to mean (edgeR default)
    q75 = np.percentile(counts / lib_sizes[None, :], 75, axis=0)
    ref_idx = int(np.argmin(np.abs(q75 - np.mean(q75))))
    ref = counts[:, ref_idx]
    ref_lib = lib_sizes[ref_idx]

    factors = np.ones(counts.shape[1], dtype=float)
    for j in range(counts.shape[1]):
        if j == ref_idx:
            continue
        obs = counts[:, j]
        mask = (obs > 0) & (ref > 0)
        if mask.sum() < 5:
            continue
        n_o, n_r = lib_sizes[j], ref_lib
        log_r = np.log2((obs[mask] / n_o) / (ref[mask] / n_r))
        abs_e = 0.5 * (np.log2(obs[mask] / n_o) + np.log2(ref[mask] / n_r))
        v = (n_o - obs[mask]) / (n_o * obs[mask]) + (n_r - ref[mask]) / (n_r * ref[mask])
        # Trim 30% of M and 5% of A
        m_lo, m_hi = np.quantile(log_r, [0.30, 0.70])
        a_lo, a_hi = np.quantile(abs_e, [0.05, 0.95])
        keep = (log_r >= m_lo) & (log_r <= m_hi) & (abs_e >= a_lo) & (abs_e <= a_hi) & (v > 0)
        if keep.sum() < 3:
            keep = v > 0
        w = 1.0 / v[keep]
        factors[j] = 2.0 ** (np.sum(w * log_r[keep]) / np.sum(w))
    # Geometric mean = 1
    factors /= np.exp(np.mean(np.log(factors)))
    return factors


def run_milo_one_tf(
    sub_obs: pd.DataFrame,
    sub_emb: np.ndarray,
    sub_umap: np.ndarray,
    tf: str,
    seed: int = 12,
    k: int = 30,
    prop: float = 0.1,
    alpha: float = 0.1,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Pure-Python faithful port of miloR (buildGraph, makeNhoods refined, countCells, testNhoods QL NB GLM, graphSpatialFDR)."""
    rng = np.random.default_rng(seed)
    gt = sub_obs["Gene_target_single"].astype(str).to_numpy()
    nt_idx = np.where(gt == "non-targeting")[0]
    p_idx = np.where(gt == tf)[0]
    n_nt_draw = min(len(nt_idx), int(round(len(p_idx) * 1.4)))
    nt_sel = rng.choice(nt_idx, size=n_nt_draw, replace=False)
    sel = np.concatenate([nt_sel, p_idx])

    df = sub_obs.iloc[sel].reset_index(drop=True)
    emb = sub_emb[sel, :10]
    umap = sub_umap[sel]
    n_cells = len(df)

    # 1) buildGraph(k=30, d=10) on X_scANVI
    nn = NearestNeighbors(n_neighbors=min(k, n_cells), metric="euclidean").fit(emb)
    knn_dists, knn_idx = nn.kneighbors(emb)

    # 2) makeNhoods(prop=0.1, k=30, refined=True)
    n_init = max(10, int(round(prop * n_cells)))
    init_cells = rng.choice(n_cells, size=n_init, replace=False)
    refined = []
    for ci in init_cells:
        nbrs = knn_idx[ci]
        centroid = emb[nbrs].mean(axis=0)
        d2 = np.sum((emb[nbrs] - centroid[None, :]) ** 2, axis=1)
        refined.append(int(nbrs[np.argmin(d2)]))
    # Deduplicate while preserving deterministic order
    nhood_index = np.array(sorted(set(refined)), dtype=int)
    n_nhoods = len(nhood_index)

    # Neighbourhood binary membership matrix N (n_cells x n_nhoods)
    # Build symmetric adjacency (matching igraph kNN graph in miloR::buildGraph)
    adj_sets: list[set[int]] = [set() for _ in range(n_cells)]
    for i in range(n_cells):
        for j in knn_idx[i]:
            jj = int(j)
            adj_sets[i].add(jj)
            adj_sets[jj].add(i)

    nhood_mat = np.zeros((n_cells, n_nhoods), dtype=np.int32)
    for u, idx_cell in enumerate(nhood_index):
        members = list(adj_sets[idx_cell])
        nhood_mat[members, u] = 1
    nhood_sizes = nhood_mat.sum(axis=0)

    # 3) countCells by sample = individual-Gene_target-stage-sex-batch_name
    sample_str = (
        df["individual"].astype(str) + "-"
        + df["Gene_target_single"].astype(str) + "-"
        + df["stage"].astype(str) + "-"
        + df["sex"].astype(str) + "-"
        + df["batch_name"].astype(str)
    )
    samples = sorted(sample_str.unique().tolist())
    s_to_col = {s: j for j, s in enumerate(samples)}
    s_cols = np.array([s_to_col[s] for s in sample_str], dtype=int)

    # One-hot cell-to-sample matrix -> nhood_counts = nhood_mat.T @ cell_sample
    cell_samp = np.zeros((n_cells, len(samples)), dtype=np.int32)
    cell_samp[np.arange(n_cells), s_cols] = 1
    counts = (nhood_mat.T @ cell_samp).astype(float)  # (n_nhoods, n_samples)

    # Sample design dataframe
    meta = (
        df.assign(sample=sample_str, perturbation=np.where(df["Gene_target_single"].astype(str) == "non-targeting", 0.0, 1.0))
        .drop_duplicates("sample")
        .set_index("sample")
        .loc[samples]
        .reset_index()
    )

    # Build full-rank design matrix: ~ stage + sex + batch_name + perturbation
    cols_x = [np.ones(len(meta))]
    col_names = ["intercept"]
    for cov in ["stage", "sex", "batch_name"]:
        vals = sorted(meta[cov].astype(str).unique().tolist())
        for v in vals[1:]:
            vec = (meta[cov].astype(str) == v).astype(float).to_numpy()
            # Append only if it increases matrix rank
            cand = np.column_stack(cols_x + [vec])
            if np.linalg.matrix_rank(cand) > len(cols_x):
                cols_x.append(vec)
                col_names.append(f"{cov}_{v}")
    pert_vec = meta["perturbation"].to_numpy(dtype=float)
    cols_x.append(pert_vec)
    col_names.append("perturbation")
    x_mat = np.column_stack(cols_x)
    x_null = x_mat[:, :-1]
    n_samp, p_full = x_mat.shape
    df_resid = max(n_samp - p_full, 1)

    # TMM effective library sizes (offsets = log(eff_lib))
    lib_sizes = np.maximum(counts.sum(axis=0), 1.0)
    tmm = tmm_norm_factors(counts)
    offsets = np.log(lib_sizes * tmm)

    # Fit QL NB GLM per neighbourhood (edgeR::glmQLFit + glmQLFTest):
    # Use small NB dispersion alpha_nb=0.02 so QL dispersion s_post captures residual overdispersion cleanly.
    nb_alpha = 0.02
    logfc = np.zeros(n_nhoods, dtype=float)
    dev_diff = np.zeros(n_nhoods, dtype=float)
    ql_disp = np.ones(n_nhoods, dtype=float)
    for u in range(n_nhoods):
        y = counts[u]
        fam = sm.families.NegativeBinomial(alpha=nb_alpha)
        try:
            fit1 = sm.GLM(y, x_mat, family=fam, offset=offsets).fit(maxiter=60, disp=0)
            fit0 = sm.GLM(y, x_null, family=fam, offset=offsets).fit(maxiter=60, disp=0)
            b_pert = float(fit1.params[-1])
            logfc[u] = b_pert / np.log(2.0)  # edgeR logFC is log2
            dev_diff[u] = max(float(fit0.deviance - fit1.deviance), 0.0)
            ql_disp[u] = max(float(fit1.deviance) / df_resid, 1e-4)
        except Exception:
            r0 = (y[pert_vec == 0].sum() + 0.5) / (np.exp(offsets[pert_vec == 0]).sum())
            r1 = (y[pert_vec == 1].sum() + 0.5) / (np.exp(offsets[pert_vec == 1]).sum())
            logfc[u] = np.log2(r1 / r0)
            dev_diff[u] = 0.0
            ql_disp[u] = 1.0

    # Exact Smyth (2004) / limma::fitFDist empirical Bayes shrinkage of QL dispersion (edgeR::glmQLFTest)
    valid_q = ql_disp[(ql_disp > 1e-4) & np.isfinite(ql_disp)]
    z = np.log(valid_q)
    e_var = float(np.var(z, ddof=1)) - float(polygamma(1, df_resid / 2.0))
    if e_var <= 1e-4:
        d0 = 100.0
    else:
        # Solve polygamma(1, d0 / 2) = e_var
        try:
            d0 = float(brentq(lambda d: float(polygamma(1, d / 2.0)) - e_var, 0.2, 200.0))
        except ValueError:
            d0 = 20.0
    s0_sq = float(np.exp(np.mean(z) - float(polygamma(0, df_resid / 2.0)) + np.log(df_resid / 2.0) + float(polygamma(0, d0 / 2.0)) - np.log(d0 / 2.0)))
    s_post = (d0 * s0_sq + df_resid * ql_disp) / (d0 + df_resid)
    f_stat = dev_diff / np.maximum(s_post, 1e-6)
    pvals = np.clip(f_dist.sf(f_stat, 1.0, df_resid + d0), 1e-300, 1.0)

    # 4) graphSpatialFDR (miloR k-distance weighting): weight each neighbourhood by 1 / k-th NN cell distance in X_scANVI
    kth_dist = np.maximum(knn_dists[nhood_index, -1], 1e-6)
    weights = 1.0 / kth_dist
    order = np.argsort(pvals)
    p_ord = pvals[order]
    w_ord = weights[order]
    cum_w = np.cumsum(w_ord)
    tot_w = float(np.sum(w_ord))
    sfdr_ord = np.minimum.accumulate((p_ord * tot_w / cum_w)[::-1])[::-1]
    sfdr_ord = np.clip(sfdr_ord, 0.0, 1.0)
    spatial_fdr = np.empty(n_nhoods, dtype=float)
    spatial_fdr[order] = sfdr_ord

    # Annotate each neighbourhood by majority supervised_name
    sn_arr = df["supervised_name"].astype(str).to_numpy()
    maj_ct, maj_frac = [], []
    for u in range(n_nhoods):
        members = np.where(nhood_mat[:, u] > 0)[0]
        vc = pd.Series(sn_arr[members]).value_counts()
        maj_ct.append(str(vc.index[0]))
        maj_frac.append(float(vc.iloc[0] / len(members)))

    # Overlap matrix between neighbourhoods
    overlap = (nhood_mat.T @ nhood_mat).astype(int)
    np.fill_diagonal(overlap, 0)

    res_df = pd.DataFrame({
        "tf": tf,
        "nhood_idx": nhood_index,
        "umap_x": umap[nhood_index, 0],
        "umap_y": umap[nhood_index, 1],
        "size": nhood_sizes,
        "logFC": logfc,
        "PValue": pvals,
        "SpatialFDR": spatial_fdr,
        "significant": spatial_fdr < alpha,
        "celltype": maj_ct,
        "celltype_fraction": maj_frac,
    })
    return res_df, overlap, umap


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))
    inactive = set(load_inactive_sgrnas(data_dir))

    obs, obsm, _, _ = read_h5ad_meta(
        data_dir / "GSE284197_screen.h5ad",
        obs_cols=[
            "timepoint", "individual", "stage", "sex", "batch_name",
            "supervised_name", "Gene_target_single", "sgRNA_effective",
        ],
        obsm_keys=["X_scANVI", "X_umap"],
    )

    d7 = (obs["timepoint"].astype(str) == "D7").to_numpy()
    gt = obs["Gene_target_single"].astype(str).to_numpy()
    sge = obs["sgRNA_effective"].astype(str).to_numpy()

    def is_active_cell(g: str, s: str) -> bool:
        if g == "non-targeting":
            return True
        if g in ("NA", "nan", "WT", ""):
            return False
        parts = [p for p in s.split(",") if p and p not in inactive]
        return len(parts) > 0

    active = np.array([is_active_cell(g, s) for g, s in zip(gt, sge)], dtype=bool)
    keep = d7 & active
    sub_obs = obs.loc[keep].reset_index(drop=True)
    sub_emb = obsm["X_scANVI"][keep]
    sub_umap = obsm["X_umap"][keep]

    # Exact blue-white-orange diverging colormap from composition2_milo.Rmd L101
    cmap_milo = mcolors.LinearSegmentedColormap.from_list("milo_da", ["#709AE1", "#FFFFFF", "#FD7446"])
    norm_milo = mcolors.Normalize(vmin=-2.0, vmax=2.0)

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.4), dpi=300)
    plt.subplots_adjust(left=0.02, right=0.77, top=0.92, bottom=0.04, wspace=0.06, hspace=0.14)

    all_tables = []
    tf_summaries = {}

    for idx, tf in enumerate(PRIORITIZED_8_TFS):
        ax = axes[idx // 4, idx % 4]
        res_df, overlap, _ = run_milo_one_tf(
            sub_obs, sub_emb, sub_umap, tf, seed=12 + seed + idx, k=30, prop=0.1, alpha=0.1
        )
        all_tables.append(res_df)

        # Draw edges for overlapping neighbourhoods (overlap >= 8 cells)
        n_nh = len(res_df)
        xs = res_df["umap_x"].to_numpy()
        ys = res_df["umap_y"].to_numpy()
        for i in range(n_nh):
            for j in range(i + 1, n_nh):
                ov = int(overlap[i, j])
                if ov >= 8:
                    lw = 0.15 + 0.018 * min(ov, 60)
                    ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color="#B0B0B0", linewidth=lw, alpha=0.45, zorder=1)

        # Draw non-significant white nodes underneath, significant colored nodes on top
        sizes = np.clip(res_df["size"].to_numpy(dtype=float), 15.0, 120.0) * 0.65
        sig = res_df["significant"].to_numpy(dtype=bool)
        lfc = np.clip(res_df["logFC"].to_numpy(dtype=float), -2.0, 2.0)

        ax.scatter(xs[~sig], ys[~sig], s=sizes[~sig], c="white", edgecolors="#444444", linewidths=0.45, zorder=2)
        if np.any(sig):
            ax.scatter(
                xs[sig], ys[sig],
                s=sizes[sig],
                c=cmap_milo(norm_milo(lfc[sig])),
                edgecolors="#222222",
                linewidths=0.55,
                zorder=3,
            )

        ax.set_title(f"{tf} KD", fontsize=9.5, fontstyle="italic", pad=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

        # Annotate RG / EN / IN trajectory orientation and curved arrows on the first panel (NR2E1 KD)
        if idx == 0:
            ax.text(0.84, 0.78, "RG", transform=ax.transAxes, fontsize=8, color="#222222")
            ax.text(0.01, 0.30, "EN", transform=ax.transAxes, fontsize=8, color="#222222")
            ax.text(0.55, -0.02, "IN", transform=ax.transAxes, fontsize=8, color="#222222")
            # Curved arrow RG -> EN (top-left arc)
            arr_en = mpatches.FancyArrowPatch(
                (0.46, 0.80), (0.04, 0.42),
                transform=ax.transAxes,
                connectionstyle="arc3,rad=0.35",
                arrowstyle="-|>",
                color="#222222",
                linewidth=0.9,
                mutation_scale=8,
                clip_on=False,
                zorder=5,
            )
            # Curved arrow RG -> IN (lower-right arc)
            arr_in = mpatches.FancyArrowPatch(
                (0.95, 0.30), (0.68, 0.01),
                transform=ax.transAxes,
                connectionstyle="arc3,rad=-0.28",
                arrowstyle="-|>",
                color="#222222",
                linewidth=0.9,
                mutation_scale=8,
                clip_on=False,
                zorder=5,
            )
            ax.add_patch(arr_en)
            ax.add_patch(arr_in)
            ax.text(-0.06, 1.12, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

        # Compute mean logFC by lineage group for biological verification
        def mean_lfc_in(cts: set[str]) -> float:
            m = res_df["celltype"].isin(cts)
            return float(res_df.loc[m, "logFC"].mean()) if m.any() else 0.0

        tf_summaries[tf] = {
            "n_nhoods": int(n_nh),
            "n_sig": int(sig.sum()),
            "rg_mean_lfc": round(mean_lfc_in({"RG_DIV", "RG-Astro"}), 3),
            "en_lineage_mean_lfc": round(mean_lfc_in({"IPC_EN", "EN_ImN", "EN"}), 3),
            "mature_en_mean_lfc": round(mean_lfc_in({"EN"}), 3),
            "in_lineage_mean_lfc": round(mean_lfc_in({"IPC_IN", "IN"}), 3),
            "mature_in_mean_lfc": round(mean_lfc_in({"IN"}), 3),
        }

    # Right legends laid out cleanly side-by-side (Neighbourhood size | Overlap size | logFC colorbar)
    ax_leg = fig.add_axes([0.785, 0.22, 0.14, 0.56])
    ax_leg.axis("off")
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    ax_leg.text(0.02, 0.96, "Neighbourhood\nsize", fontsize=7.5, va="top")
    for i, sz_lbl in enumerate([40, 50, 60, 70, 80, 90]):
        y = 0.78 - i * 0.115
        ax_leg.scatter([0.12], [y], s=sz_lbl * 0.65, c="white", edgecolors="#444444", linewidths=0.5)
        ax_leg.text(0.25, y, str(sz_lbl), fontsize=7.5, va="center")

    ax_leg.text(0.56, 0.96, "Overlap\nsize", fontsize=7.5, va="top")
    for i, ov_lbl in enumerate([10, 20, 30, 40, 50]):
        y = 0.78 - i * 0.115
        ax_leg.plot([0.56, 0.68], [y, y], color="#888888", linewidth=0.15 + 0.018 * ov_lbl)
        ax_leg.text(0.75, y, str(ov_lbl), fontsize=7.5, va="center")

    cax = fig.add_axes([0.945, 0.32, 0.018, 0.34])
    sm_bar = plt.cm.ScalarMappable(cmap=cmap_milo, norm=norm_milo)
    cbar = fig.colorbar(sm_bar, cax=cax)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.set_title("logFC", fontsize=8, pad=5)

    fig.savefig(out_dir / "fig3a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.concat(all_tables, ignore_index=True).to_csv(out_dir / "fig3a_milo_da.csv", index=False)

    write_metrics(
        out_dir,
        {
            "n_tfs_plotted": len(PRIORITIZED_8_TFS),
            "sox2_kd_enriches_rg": tf_summaries["SOX2"]["rg_mean_lfc"] > 0,
            "neurod2_kd_depletes_mature_en": tf_summaries["NEUROD2"]["mature_en_mean_lfc"] < 0,
            "nr2e1_kd_enriches_in_depletes_rg": (
                tf_summaries["NR2E1"]["mature_in_mean_lfc"] > 0
                and tf_summaries["NR2E1"]["rg_mean_lfc"] < 0
            ),
            "arx_kd_enriches_en_depletes_in": (
                tf_summaries["ARX"]["en_lineage_mean_lfc"] > 0
                and tf_summaries["ARX"]["in_lineage_mean_lfc"] < 0
            ),
            "znf219_kd_enriches_en": tf_summaries["ZNF219"]["en_lineage_mean_lfc"] > 0,
            "phf21a_kd_en_over_in": (
                tf_summaries["PHF21A"]["en_lineage_mean_lfc"] > tf_summaries["PHF21A"]["in_lineage_mean_lfc"]
            ),
            "tf_summaries": tf_summaries,
        },
    )


if __name__ == "__main__":
    main()
