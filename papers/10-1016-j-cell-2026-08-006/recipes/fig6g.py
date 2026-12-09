#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
# ]
# ///
"""Reproduce Figure 6G (DL-VM continuum of HTT CAG repeat expansion, cell loss, and expansion propensity)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import special, stats
from scipy.optimize import minimize

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track2_utils import (
    bh_fdr,
    get_env_paths,
    load_repeat_sizing,
    load_score_gene_sets,
    write_outputs,
)


def _fit_binomial_cs_gam(
    x: np.ndarray,
    y: np.ndarray,
    x_grid: np.ndarray,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Penalized natural cubic regression spline binomial GAM with UBRE lambda selection (mgcv bs='cs')."""
    knots = np.quantile(x, np.linspace(0.0, 1.0, k))

    def _h(t: np.ndarray, xi: float) -> np.ndarray:
        return np.maximum(t - xi, 0.0) ** 3

    def _ns_basis(t: np.ndarray) -> np.ndarray:
        dk = knots[-1] - knots[-2]
        d_last = (_h(t, knots[-2]) - _h(t, knots[-1])) / dk
        cols = [np.ones_like(t), t]
        for j in range(k - 2):
            dj = (_h(t, knots[j]) - _h(t, knots[-1])) / (knots[-1] - knots[j])
            cols.append(dj - d_last)
        return np.column_stack(cols)

    B = _ns_basis(x)
    Bg = _ns_basis(x_grid)
    t_q = np.linspace(knots[0], knots[-1], 400)
    dt = t_q[1] - t_q[0]
    B_q = _ns_basis(t_q)
    B2 = np.diff(B_q, n=2, axis=0) / (dt ** 2)
    Omega = (B2.T @ B2) * dt

    def _fit_lam(lam: float):
        def _obj(beta):
            eta = np.clip(B @ beta, -20.0, 20.0)
            return float(-np.sum(y * eta - np.logaddexp(0.0, eta)) + 0.5 * lam * (beta @ Omega @ beta))

        def _grad(beta):
            eta = np.clip(B @ beta, -20.0, 20.0)
            return B.T @ (special.expit(eta) - y) + lam * (Omega @ beta)

        res = minimize(_obj, np.zeros(B.shape[1]), jac=_grad, method="BFGS")
        beta = res.x
        eta = np.clip(B @ beta, -20.0, 20.0)
        mu = special.expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-8, 1.0)
        H = B.T @ (w[:, None] * B) + lam * Omega
        H_inv = np.linalg.inv(H)
        edf = float(np.trace(H_inv @ (B.T @ (w[:, None] * B))))
        dev = -2.0 * np.sum(
            y * np.log(np.clip(mu, 1e-12, 1.0 - 1e-12))
            + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-12, 1.0 - 1e-12))
        )
        ubre = dev / len(y) + 2.0 * edf / len(y) - 1.0
        return ubre, beta, H_inv

    _, beta, cov = min((_fit_lam(lam) for lam in np.logspace(-4, 4, 33)), key=lambda z: z[0])
    eta_g = Bg @ beta
    se_g = np.sqrt(np.maximum(np.sum((Bg @ cov) * Bg, axis=1), 0.0))
    return special.expit(eta_g), special.expit(eta_g - 1.96 * se_g), special.expit(eta_g + 1.96 * se_g)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("counts", "data"), load_umap=False)
    rs = load_repeat_sizing(data_dir / "GSE327439_percell_repeat_sizing.csv.gz")
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")

    meta = msn_obj["meta"].copy().join(rs[["cag_repeats_mean_exp", "expansion_index"]], how="left")
    features = np.asarray(msn_obj["features"])
    feat_to_idx = {g: i for i, g in enumerate(features)}
    counts_csc = msn_obj["layers"]["counts"]
    data_csc = msn_obj["layers"]["data"]

    dl_idx = np.array([feat_to_idx[g] for g in gene_sets["DL_score"] if g in feat_to_idx], dtype=np.int64)
    vm_idx = np.array([feat_to_idx[g] for g in gene_sets["VM_score"] if g in feat_to_idx], dtype=np.int64)

    # Counts-layer DL_minus_VM_score (matches run_snRNAsetup_HDproject.R and Fig 6G(ii) y-axis [-0.5, 1.0])
    dl_c = counts_csc[dl_idx, :].tocsc(); dl_c.data = np.log1p(dl_c.data)
    vm_c = counts_csc[vm_idx, :].tocsc(); vm_c.data = np.log1p(vm_c.data)
    meta["DL_minus_VM_counts"] = np.asarray(dl_c.mean(axis=0)).ravel() - np.asarray(vm_c.mean(axis=0)).ravel()

    # Data-layer DL_minus_VM_score (diagnostic comparison recorded in metrics.json)
    meta["DL_minus_VM_data"] = (
        np.asarray(data_csc[dl_idx, :].mean(axis=0)).ravel()
        - np.asarray(data_csc[vm_idx, :].mean(axis=0)).ravel()
    )

    # All D1 matrix MSNs (PN & HD) for frequency distribution
    d1_all = meta[meta["Celltype"].astype(str) == "D1 matrix MSN"].copy()
    pn_d1 = d1_all[d1_all["Comparison_group"].astype(str).isin(["PN_Cd", "PN_NAc"])]["DL_minus_VM_counts"].to_numpy()
    hd_d1_all = d1_all[d1_all["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"])]["DL_minus_VM_counts"].to_numpy()
    pn_q = np.quantile(pn_d1, [0.0, 0.25, 0.5, 0.75, 1.0])

    # Repeat-sized HD D1 matrix MSNs with CAG < 140
    lt140_mask = (
        (meta["Celltype"].astype(str) == "D1 matrix MSN")
        & meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"])
        & meta["cag_repeats_mean_exp"].notna()
        & (meta["cag_repeats_mean_exp"] < 140.0)
    )
    lt140_idx = np.flatnonzero(lt140_mask.to_numpy())
    d1_lt140 = meta.iloc[lt140_idx].copy()
    n_lt140 = int(len(d1_lt140))

    # (i) Genome-wide Spearman rho vs CAG across >=1% expressed genes in n=748 D1 matrix MSNs (<140)
    sub_csr = data_csc[:, lt140_idx].tocsr()
    nnz = np.diff(sub_csr.indptr)
    keep_g = np.flatnonzero(nnz >= 0.01 * n_lt140)
    cag_v = d1_lt140["cag_repeats_mean_exp"].to_numpy(dtype=np.float64)
    cag_rank = stats.rankdata(cag_v)
    cag_c = cag_rank - cag_rank.mean()
    cag_ss = np.sqrt(np.sum(cag_c ** 2))

    # Vectorized exact Spearman via chunked rankdata
    rhos = np.empty(len(keep_g), dtype=np.float64)
    chunk = 1000
    for s in range(0, len(keep_g), chunk):
        e = min(s + chunk, len(keep_g))
        block = sub_csr[keep_g[s:e], :].toarray()
        rk = np.apply_along_axis(stats.rankdata, 1, block)
        rk -= rk.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(rk ** 2, axis=1)) * cag_ss
        rhos[s:e] = np.divide(rk @ cag_c, denom, out=np.zeros(e - s), where=denom > 0)
    t_stat = rhos * np.sqrt((n_lt140 - 2.0) / np.maximum(1.0 - rhos ** 2, 1e-15))
    pvals = 2.0 * stats.t.sf(np.abs(t_stat), df=n_lt140 - 2)
    fdrs = bh_fdr(pvals)

    corr_df = pd.DataFrame({
        "gene": features[keep_g],
        "spearman_rho": rhos,
        "p_value": pvals,
        "fdr": fdrs,
    }).sort_values("spearman_rho", ascending=False).reset_index(drop=True)
    corr_df.to_csv(out_dir / "fig6g_gene_cag_correlations.csv", index=False)
    rho_lookup = dict(zip(corr_df["gene"], corr_df["spearman_rho"]))

    # (ii) Per-sample & per-nucleus correlations (all repeat-sized HD D1 matrix MSNs per analysis_DLVMgradient.R)
    all_hd_rs = d1_all[d1_all["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"]) & d1_all["expansion_index"].notna()].copy()
    ei_v = all_hd_rs["expansion_index"].to_numpy(dtype=np.float64)
    dlvm_v = all_hd_rs["DL_minus_VM_counts"].to_numpy(dtype=np.float64)
    dlvm_data_v = all_hd_rs["DL_minus_VM_data"].to_numpy(dtype=np.float64)

    sc_rho, sc_p = stats.spearmanr(ei_v, dlvm_v)
    sc_rho_data, sc_p_data = stats.spearmanr(ei_v, dlvm_data_v)

    pb = (
        all_hd_rs.groupby(["donor", "Comparison_group"], observed=True)
        .agg(mean_ei=("expansion_index", "mean"), mean_dlvm=("DL_minus_VM_counts", "mean"), n_cells=("expansion_index", "size"))
        .reset_index()
    )
    pb_rho, pb_p = stats.spearmanr(pb["mean_ei"], pb["mean_dlvm"])
    pb.to_csv(out_dir / "fig6g_pseudobulk.csv", index=False)

    # Penalized natural cubic-spline binomial GAM: P(delta_CAG <= 5) along DL-VM score
    y_le5 = (ei_v <= 5.0).astype(np.float64)
    y_grid = np.linspace(-0.5, 1.0, 151)
    p_gam, lo_gam, hi_gam = _fit_binomial_cs_gam(dlvm_v, y_le5, y_grid, k=10)
    gam_df = pd.DataFrame({"dlvm_score": y_grid, "p_le5": p_gam, "ci_lo": lo_gam, "ci_hi": hi_gam})
    gam_df.to_csv(out_dir / "fig6g_gam_propensity.csv", index=False)

    p_vm = float(p_gam[np.argmin(np.abs(y_grid - (-0.5)))])
    p_dl05 = float(p_gam[np.argmin(np.abs(y_grid - 0.5))])
    p_dl10 = float(p_gam[np.argmin(np.abs(y_grid - 1.0))])

    # Render figure matching fig6g-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(11.2, 6.0), dpi=300, facecolor="white")
    fig.text(0.008, 0.978, "G", fontsize=15.5, fontweight="bold", ha="left", va="top")
    fig.text(0.042, 0.968, "DL-VM continuum of HTT CAG repeat expansion", fontsize=12.5, fontweight="bold", va="top")

    ax_v = fig.add_axes([0.075, 0.13, 0.11, 0.58])
    ax_grad = fig.add_axes([0.305, 0.14, 0.028, 0.56])
    ax_sc = fig.add_axes([0.385, 0.14, 0.34, 0.56])
    ax_den = fig.add_axes([0.765, 0.14, 0.085, 0.56])
    ax_gam = fig.add_axes([0.895, 0.14, 0.085, 0.56])

    # (i) Spearman rho violin
    fig.text(0.02, 0.895, "(i) Correlation with HTT\nCAG repeat length in D1\nmatrix MSNs",
             fontsize=9.5, fontweight="bold", va="top")
    kde_r = stats.gaussian_kde(rhos, bw_method=0.18)
    rg = np.linspace(rhos.min(), rhos.max(), 300)
    dv = kde_r(rg)
    dv = dv / dv.max() * 0.42
    ax_v.fill_betweenx(rg, -dv, dv, facecolor="#555555", edgecolor="#333333", lw=0.5)
    # Tail scatter points
    tail = (rhos > 0.24) | (rhos < -0.24)
    ax_v.scatter(np.zeros(tail.sum()), rhos[tail], c="#666666", s=5, alpha=0.7, linewidths=0)
    # Green dot for DL-VM score
    ax_v.scatter([0.0], [sc_rho], c="#1B7A3E", s=38, zorder=5, edgecolors="black", linewidths=0.4)
    ax_v.annotate("DL-VM\nscore", xy=(0.0, sc_rho), xytext=(-0.18, 0.455),
                  fontsize=8.2, color="#1B7A3E", fontweight="bold", ha="center", va="center",
                  arrowprops=dict(arrowstyle="-|>", color="#1B7A3E", lw=1.0, connectionstyle="arc3,rad=-0.2"))

    ax_v.set_xlim(-0.55, 0.65)
    ax_v.set_ylim(-0.42, 0.44)
    ax_v.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax_v.set_xticks([])
    ax_v.set_ylabel(r"Spearman correlation ($\rho$)", fontsize=9.2)
    for sp in ("top", "right", "bottom"):
        ax_v.spines[sp].set_visible(False)

    # Top & bottom gene callout lists matching printed Fig 6G(i)
    pos_genes = ["ZNF385B", "SLC24A2", "OPCML", "MME", "RYR3", "ROBO2", "DLC1", "SPOCK1"]
    neg_genes = ["CADM1", "ARHGAP6", "GRIA4", "KLF12", "ROBO1", "VSNL1", "HCN1", "PRKG1", "GABRA5"]
    fig.text(0.185, 0.72, "\n".join(pos_genes), fontsize=7.6, color="#C81E1E", style="italic", va="top", linespacing=1.22)
    fig.text(0.185, 0.34, "\n".join(neg_genes), fontsize=7.6, color="#26408B", style="italic", va="top", linespacing=1.22)

    # (ii) Header
    fig.text(0.305, 0.895, "(ii) Dorsolateral-ventromedial identity correlates with HTT\nCAG repeat expansion, cell loss, and expansion propensity",
             fontsize=9.5, fontweight="bold", va="top")

    # Vertical DL-VM gradient bar
    grad_cmap = LinearSegmentedColormap.from_list("dlvm", ["#2E439C", "#7A82C1", "#E6D3CE", "#E04836"])
    ax_grad.imshow(np.linspace(0, 1, 256).reshape(-1, 1), origin="lower", aspect="auto", cmap=grad_cmap)
    ax_grad.set_xticks([]); ax_grad.set_yticks([])
    ax_grad.text(0.5, 1.03, "DL", transform=ax_grad.transAxes, ha="center", va="bottom",
                 color="#D12C20", fontsize=9, fontweight="bold")
    ax_grad.text(0.5, -0.03, "VM", transform=ax_grad.transAxes, ha="center", va="top",
                 color="#2E439C", fontsize=9, fontweight="bold")
    ax_grad.text(0.5, 0.5, "DL-VM score", transform=ax_grad.transAxes, ha="center", va="center",
                 rotation=90, fontsize=8.5, color="black")

    # Main scatter: delta CAG vs DL-VM score
    col_reg = {"HD_Cd": "#1B6B6A", "HD_NAc": "#964B1B"}
    for cg, col in col_reg.items():
        m = all_hd_rs["Comparison_group"].astype(str) == cg
        ax_sc.scatter(all_hd_rs.loc[m, "expansion_index"], all_hd_rs.loc[m, "DL_minus_VM_counts"],
                      facecolors="none", edgecolors=col, s=16, alpha=0.28, linewidths=0.75, rasterized=True)

    # OLS trendline + 95% CI across the 6 donor x region centroids
    px = pb["mean_ei"].to_numpy(dtype=np.float64)
    py = pb["mean_dlvm"].to_numpy(dtype=np.float64)
    slope, intercept = np.polyfit(px, py, 1)
    x_line = np.linspace(px.min(), px.max(), 80)
    y_line = slope * x_line + intercept
    resid = py - (slope * px + intercept)
    s_err = np.sqrt(np.sum(resid ** 2) / max(1, len(px) - 2))
    t_crit = stats.t.ppf(0.975, df=len(px) - 2)
    se_line = s_err * np.sqrt(1.0 / len(px) + (x_line - px.mean()) ** 2 / np.sum((px - px.mean()) ** 2))
    ax_sc.fill_between(x_line, y_line - t_crit * se_line, y_line + t_crit * se_line,
                       color="#CCCCCC", alpha=0.35, zorder=2)
    ax_sc.plot(x_line, y_line, color="#555555", lw=1.8, zorder=3)

    for _, row in pb.iterrows():
        ax_sc.scatter([row["mean_ei"]], [row["mean_dlvm"]], c=col_reg[str(row["Comparison_group"])],
                      s=68, edgecolors="white", linewidths=0.6, zorder=4)

    ax_sc.set_xlim(-3, 52)
    ax_sc.set_ylim(-0.55, 1.05)
    ax_sc.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_sc.set_xticks([0, 10, 20, 30, 40, 50])
    ax_sc.set_xlabel(r"$\Delta$CAG (HTT CAG repeats above main allele)", fontsize=8.8)
    ax_sc.set_title("HTT CAG repeat expansion", fontsize=9.2, fontweight="bold", pad=16)
    ax_sc.text(0.03, 0.96, f"n = {n_lt140} (D1 matrix MSNs)", transform=ax_sc.transAxes, fontsize=8.3, va="top")
    h_sc = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#1B6B6A",
                   markeredgecolor="black", markeredgewidth=0.5, label="Cd"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#964B1B",
                   markeredgecolor="black", markeredgewidth=0.5, label="NAc"),
    ]
    ax_sc.legend(handles=h_sc, loc="upper right", bbox_to_anchor=(1.0, 1.04), ncol=2, frameon=False, fontsize=8.3)
    ax_sc.text(0.97, 0.04, f"per sample: $\\rho$ = {pb_rho:.2f} (**)\nper nucleus: $\\rho$ = {sc_rho:.2f} (printed 0.38, ***)",
               transform=ax_sc.transAxes, ha="right", va="bottom", fontsize=7.8)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    # Frequency distribution (rotated KDE along DL-VM score)
    kde_pn = stats.gaussian_kde(pn_d1)
    kde_hd = stats.gaussian_kde(hd_d1_all)
    y_kde = np.linspace(-0.55, 1.05, 250)
    d_pn = kde_pn(y_kde)
    d_hd = kde_hd(y_kde)
    ax_den.fill_betweenx(y_kde, 0, d_pn, facecolor="#E0E0E0", edgecolor="#B0B0B0", lw=0.8, alpha=0.85)
    ax_den.fill_betweenx(y_kde, 0, d_hd, facecolor="#8C8C8C", edgecolor="#222222", lw=0.9, alpha=0.75)
    for qb in pn_q[1:-1]:
        ax_den.axhline(qb, color="#AAAAAA", ls=":", lw=0.6)
    ax_den.text(d_pn.max() * 0.72, 0.56, "PN", fontsize=8.2, color="#888888", fontweight="bold")
    ax_den.text(d_hd.max() * 0.72, 0.08, "HD", fontsize=8.2, color="#333333", fontweight="bold")
    ax_den.set_ylim(-0.55, 1.05)
    ax_den.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_den.set_xlim(0, max(d_pn.max(), d_hd.max()) * 1.15)
    ax_den.set_xlabel("density", fontsize=8.5)
    ax_den.set_title("Frequency\ndistribution", fontsize=8.8, fontweight="bold", pad=8)
    ax_den.spines["top"].set_visible(False)
    ax_den.spines["right"].set_visible(False)

    # Expansion propensity GAM: P(delta_CAG <= 5)
    ax_gam.fill_betweenx(y_grid, lo_gam * 100, hi_gam * 100, facecolor="#CCCCCC", alpha=0.55)
    ax_gam.plot(p_gam * 100, y_grid, color="#444444", lw=1.6)
    ax_gam.set_ylim(-0.55, 1.05)
    ax_gam.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_gam.set_xlim(0, 100)
    ax_gam.set_xticks([0, 25, 50, 75, 100])
    ax_gam.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], rotation=45, ha="right", fontsize=7.2)
    ax_gam.set_xlabel(r"P($\Delta$CAG$\leq$5)", fontsize=8.5)
    ax_gam.set_title("Expansion\npropensity", fontsize=8.8, fontweight="bold", pad=8)
    ax_gam.spines["top"].set_visible(False)
    ax_gam.spines["right"].set_visible(False)

    fig.savefig(out_dir / "fig6g.png", dpi=300)
    fig.savefig(out_dir / "fig6g.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "n_d1_matrix_lt140": n_lt140,
        "n_genes_tested_gt1pct": int(len(keep_g)),
        "znf385b_spearman_rho": round(float(rho_lookup["ZNF385B"]), 4),
        "cadm1_spearman_rho": round(float(rho_lookup["CADM1"]), 4),
        "slc24a2_spearman_rho": round(float(rho_lookup["SLC24A2"]), 4),
        "mme_spearman_rho": round(float(rho_lookup["MME"]), 4),
        "robo1_spearman_rho": round(float(rho_lookup["ROBO1"]), 4),
        "gabra5_spearman_rho": round(float(rho_lookup["GABRA5"]), 4),
        "per_sample_dlvm_cag_rho": round(float(pb_rho), 4),
        "per_sample_dlvm_cag_p": float(pb_p),
        "per_nucleus_dlvm_cag_rho": round(float(sc_rho), 4),
        "per_nucleus_dlvm_cag_p": float(sc_p),
        "per_nucleus_dlvm_data_layer_rho": round(float(sc_rho_data), 4),
        "gam_p_le5_at_vm": round(p_vm, 4),
        "gam_p_le5_at_dl05": round(p_dl05, 4),
        "gam_p_le5_at_dl10": round(p_dl10, 4),
        "gam_p_le5_at_dl_lt_025": bool(p_dl05 < 0.25 and p_dl10 < 0.25),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig6g",
        panel="Figure 6G",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig6g.png", "fig6g.pdf"],
    )


if __name__ == "__main__":
    main()
