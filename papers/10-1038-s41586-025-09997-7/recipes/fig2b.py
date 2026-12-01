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
# ]
# ///
"""Reproduce Figure 2B: DCATS summed |estimated coefficient| vs DEG count pie-scatter across 7 EN/IN cell types."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import (
    EN_IN_SEVEN_CELLTYPES,
    TARGET_44_TFS,
    data_out_dirs,
    load_inactive_sgrnas,
    load_table_s5,
    read_h5ad_meta,
    write_metrics,
)

DCATS_8_CELLTYPES = [
    "EN", "EN_ImN", "IN", "IPC_EN", "IPC_IN", "OPC-Oligo", "RG-Astro", "RG_DIV",
]

LABELED_TFS = [
    "SOX2", "ARX", "CTCF", "ZNF219", "NEUROD2", "TBR1",
    "PHF21A", "NR2E1", "POU3F1", "VEZF1", "SOX9",
]


def em_deconvolve(counts_row: np.ndarray, sim_mat: np.ndarray, max_iter: int = 1000, tol: float = 1e-8) -> np.ndarray:
    """DCATS multinom_EM count deconvolution using the kNN cell-type confusion matrix."""
    n_tot = float(counts_row.sum())
    if n_tot <= 0:
        return counts_row.copy()
    p = np.ones(len(counts_row), dtype=float) / len(counts_row)
    for _ in range(max_iter):
        denom = np.maximum(p @ sim_mat, 1e-12)
        p_new = p * (sim_mat @ (counts_row / denom))
        p_new = np.maximum(p_new, 1e-12)
        p_new /= p_new.sum()
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
    return np.round(p * n_tot)


def fit_betabin_slope(y: np.ndarray, n: np.ndarray, x: np.ndarray) -> float:
    """Fit DCATS beta-binomial GLM: cbind(y, n - y) ~ condition with constant overdispersion phi."""
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = n > 0
    y, n, x = y[valid], n[valid], x[valid]
    if len(y) < 4 or np.all(y == 0) or np.all(y == n):
        return 0.0

    def nll(params: np.ndarray) -> float:
        b0, b1, lp = params
        mu = np.clip(expit(b0 + b1 * x), 1e-6, 1.0 - 1e-6)
        phi = np.clip(expit(lp), 1e-5, 1.0 - 1e-5)
        m = (1.0 - phi) / phi
        a = mu * m
        b = (1.0 - mu) * m
        ll = (
            gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
            + gammaln(y + a) + gammaln(n - y + b) - gammaln(n + a + b)
            - gammaln(a) - gammaln(b) + gammaln(a + b)
        )
        return float(-np.sum(ll))

    p0 = np.clip((y[x == 0].sum() + 0.5) / (n[x == 0].sum() + 1.0), 1e-4, 1.0 - 1e-4)
    p1 = np.clip((y[x == 1].sum() + 0.5) / (n[x == 1].sum() + 1.0), 1e-4, 1.0 - 1e-4)
    b0_init = float(np.log(p0 / (1.0 - p0)))
    b1_init = float(np.log(p1 / (1.0 - p1)) - b0_init)
    res = minimize(nll, np.array([b0_init, b1_init, -4.0]), method="BFGS")
    return float(res.x[1]) if np.isfinite(res.x[1]) else b1_init


def draw_pie(ax, x: float, y: float, r_x: float, r_y: float, frac_up: float, zorder: int = 3) -> None:
    """Draw a circular pie chart in display coordinates using axis-scaled ellipse wedges."""
    if frac_up >= 0.999:
        e = mpatches.Ellipse((x, y), 2 * r_x, 2 * r_y, facecolor="#FDA683", edgecolor="black", linewidth=0.55, zorder=zorder)
        ax.add_patch(e)
        return
    if frac_up <= 0.001:
        e = mpatches.Ellipse((x, y), 2 * r_x, 2 * r_y, facecolor="#A7C0ED", edgecolor="black", linewidth=0.55, zorder=zorder)
        ax.add_patch(e)
        return
    # Draw two polygon wedges scaled by (r_x, r_y) so pies appear perfectly circular regardless of data aspect ratio
    theta1 = np.linspace(90.0, 90.0 - 360.0 * frac_up, 40) * np.pi / 180.0
    poly_up = np.column_stack([
        np.concatenate([[x], x + r_x * np.cos(theta1), [x]]),
        np.concatenate([[y], y + r_y * np.sin(theta1), [y]]),
    ])
    theta2 = np.linspace(90.0 - 360.0 * frac_up, -270.0, 40) * np.pi / 180.0
    poly_dn = np.column_stack([
        np.concatenate([[x], x + r_x * np.cos(theta2), [x]]),
        np.concatenate([[y], y + r_y * np.sin(theta2), [y]]),
    ])
    ax.add_patch(mpatches.Polygon(poly_up, closed=True, facecolor="#FDA683", edgecolor="black", linewidth=0.45, zorder=zorder))
    ax.add_patch(mpatches.Polygon(poly_dn, closed=True, facecolor="#A7C0ED", edgecolor="black", linewidth=0.45, zorder=zorder))


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    inactive = set(load_inactive_sgrnas(data_dir))
    t5 = load_table_s5(data_dir)
    t5_7 = t5[t5["Cell.Type"].isin(EN_IN_SEVEN_CELLTYPES)].copy()

    obs, obsm, _, _ = read_h5ad_meta(
        data_dir / "GSE284197_screen.h5ad",
        obs_cols=["timepoint", "individual", "supervised_name", "Gene_target_single", "sgRNA_effective"],
        obsm_keys=["X_scANVI"],
    )

    d7 = (obs["timepoint"].astype(str) == "D7").to_numpy()
    ct_ok = obs["supervised_name"].astype(str).isin(DCATS_8_CELLTYPES).to_numpy()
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
    keep = d7 & ct_ok & active
    sub_obs = obs.loc[keep].reset_index(drop=True)
    sub_emb = obsm["X_scANVI"][keep, :10]
    donors = sorted(sub_obs["individual"].astype(str).unique().tolist())

    c2i = {c: i for i, c in enumerate(DCATS_8_CELLTYPES)}
    k_ct = len(DCATS_8_CELLTYPES)
    nt_mask = (sub_obs["Gene_target_single"].astype(str) == "non-targeting").to_numpy()
    x_cond = np.tile([0.0, 1.0], len(donors))

    rows = []
    for tf in TARGET_44_TFS:
        p_mask = (sub_obs["Gene_target_single"].astype(str) == tf).to_numpy()
        if p_mask.sum() < 20:
            continue
        sel = nt_mask | p_mask
        df_s = sub_obs.loc[sel].reset_index(drop=True)
        emb_s = sub_emb[sel]

        # Seurat FindNeighbors k=20 on X_scANVI[:, :10] -> DCATS knn_simMat
        nn = NearestNeighbors(n_neighbors=20, metric="euclidean").fit(emb_s)
        _, nbrs = nn.kneighbors(emb_s)
        lab = np.array([c2i[c] for c in df_s["supervised_name"].astype(str)])
        sim = np.zeros((k_ct, k_ct), dtype=float)
        for i in range(k_ct):
            m = lab == i
            if m.any():
                sim[i] = np.bincount(lab[nbrs[m]].ravel(), minlength=k_ct) / (m.sum() * 20.0)
            else:
                sim[i, i] = 1.0

        # 8 x 8 donor x {NT, Perturbed} count table
        mat = np.zeros((len(donors) * 2, k_ct), dtype=float)
        for di, d in enumerate(donors):
            for ci, cond in enumerate(["non-targeting", tf]):
                m = (df_s["individual"].astype(str) == d) & (df_s["Gene_target_single"].astype(str) == cond)
                vc = df_s.loc[m, "supervised_name"].astype(str).value_counts()
                for c_name, cnt in vc.items():
                    mat[di * 2 + ci, c2i[c_name]] = cnt

        est = np.vstack([em_deconvolve(mat[r], sim) for r in range(mat.shape[0])])
        n_tot = est.sum(axis=1)
        sum_abs_coeff = 0.0
        for c_name in EN_IN_SEVEN_CELLTYPES:
            j = c2i[c_name]
            sum_abs_coeff += abs(fit_betabin_slope(est[:, j], n_tot, x_cond))

        # DEGs from Table S5 across the 7 EN/IN cell types (plus total including Technical for audit)
        deg_7 = t5_7[t5_7["Target.Gene"] == tf]
        deg_all = t5[t5["Target.Gene"] == tf]
        n_deg_7 = int(len(deg_7))
        n_up_7 = int((deg_7["log2FoldChange"] > 0).sum())
        n_dn_7 = int((deg_7["log2FoldChange"] <= 0).sum())
        rows.append({
            "tf": tf,
            "sum_abs_coeff": float(sum_abs_coeff),
            "sum_degs_7ct": n_deg_7,
            "sum_degs_all_table_s5": int(len(deg_all)),
            "up_degs_7ct": n_up_7,
            "down_degs_7ct": n_dn_7,
            "up_pct_7ct": float(100.0 * n_up_7 / n_deg_7) if n_deg_7 > 0 else np.nan,
            "n_perturbed_cells": int(p_mask.sum()),
        })

    res = pd.DataFrame(rows)
    res["product_score"] = res["sum_abs_coeff"] * res["sum_degs_7ct"]
    res["size_rank"] = res["product_score"].rank(method="dense").astype(int)
    res = res.sort_values("product_score", ascending=False).reset_index(drop=True)
    res.to_csv(out_dir / "fig2b_dcats_deg_summary.csv", index=False)

    # Plot scatterpie matching Fig. 2B
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=300)
    x_max = max(4.3, float(res["sum_abs_coeff"].max()) * 1.12)
    y_max = max(265.0, float(res["sum_degs_7ct"].max()) * 1.14)
    ax.set_xlim(0.15, x_max)
    ax.set_ylim(-12.0, y_max)

    # Compute x/y radius scaling so pies render circular on the figure canvas
    fig_w, fig_h = fig.get_size_inches()
    aspect = (x_max - 0.15) / (y_max + 12.0) * (fig_h / fig_w)
    max_rank = float(res["size_rank"].max())

    # Draw smaller pies first, largest on top
    for _, row in res.sort_values("size_rank", ascending=True).iterrows():
        n_d = int(row["sum_degs_7ct"])
        frac_up = float(row["up_degs_7ct"] / n_d) if n_d > 0 else 0.5
        r_y = 3.2 + 7.2 * (float(row["size_rank"]) / max_rank)
        r_x = r_y * aspect
        draw_pie(ax, float(row["sum_abs_coeff"]), float(n_d), r_x, r_y, frac_up, zorder=3)

    # Label key TFs cleanly with small deterministic offsets
    offsets = {
        "SOX2": (-0.28, 8.0),
        "ARX": (0.20, 6.0),
        "CTCF": (0.22, 6.0),
        "ZNF219": (0.22, 6.0),
        "NEUROD2": (0.20, 8.0),
        "TBR1": (-0.18, 14.0),
        "PHF21A": (-0.30, 14.0),
        "NR2E1": (-0.12, 16.0),
        "POU3F1": (0.22, 10.0),
        "VEZF1": (0.20, -10.0),
        "SOX9": (0.22, -10.0),
    }
    by_tf = res.set_index("tf")
    for tf in LABELED_TFS:
        if tf not in by_tf.index:
            continue
        x0 = float(by_tf.loc[tf, "sum_abs_coeff"])
        y0 = float(by_tf.loc[tf, "sum_degs_7ct"])
        dx, dy = offsets.get(tf, (0.12, 8.0))
        ax.text(x0 + dx, y0 + dy, tf, fontsize=8.0, fontstyle="italic", ha="center", va="center", zorder=6)

    ax.set_xlabel("Changes in composition\n(summed |DCATS coefficient|)", fontsize=9)
    ax.set_ylabel("Number of DEGs", fontsize=9)
    ax.set_yticks([0, 100, 200])
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        mpatches.Patch(facecolor="#FDA683", edgecolor="black", linewidth=0.6, label="Upregulated DEGs"),
        mpatches.Patch(facecolor="#A7C0ED", edgecolor="black", linewidth=0.6, label="Downregulated DEGs"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 1.08), frameon=False, fontsize=8.5)
    ax.text(-0.15, 1.08, "b", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig2b.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    rho, p_rho = spearmanr(res["sum_abs_coeff"], res["sum_degs_7ct"])
    write_metrics(
        out_dir,
        {
            "n_tfs_tested": int(len(res)),
            "spearman_rho_comp_vs_deg": round(float(rho), 3),
            "spearman_p_comp_vs_deg": float(p_rho),
            "positive_comp_deg_correlation": bool(rho > 0 and p_rho < 0.05),
            "nr2e1_upregulated_deg_pct": round(float(by_tf.loc["NR2E1", "up_pct_7ct"]), 2),
            "arx_upregulated_deg_pct": round(float(by_tf.loc["ARX", "up_pct_7ct"]), 2),
            "nr2e1_sum_abs_coeff": round(float(by_tf.loc["NR2E1", "sum_abs_coeff"]), 3),
            "arx_sum_abs_coeff": round(float(by_tf.loc["ARX", "sum_abs_coeff"]), 3),
            "sox2_sum_degs": int(by_tf.loc["SOX2", "sum_degs_7ct"]),
            "arx_sum_degs": int(by_tf.loc["ARX", "sum_degs_7ct"]),
            "ctcf_sum_degs": int(by_tf.loc["CTCF", "sum_degs_7ct"]),
            "sox2_sum_degs_all_table_s5": int(by_tf.loc["SOX2", "sum_degs_all_table_s5"]),
        },
    )


if __name__ == "__main__":
    main()
