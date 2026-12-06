# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 7H-I: Age-dependent cross-zonal correlation and between-zone variance compression."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fig7_utils import (
    ZONE6_COLORS,
    edger_logcpm,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    stream_population_pseudobulk,
)

ZONES_6 = ["1", "2", "3", "4", "5", "6"]
MIN_PSEUDOBULK_UMI = 500_000.0


def _ncs_basis(xv: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic regression spline truncated-power basis (linear outside [k_0, k_{K-1}])."""
    xv = np.asarray(xv, dtype=np.float64)
    k = np.asarray(knots, dtype=np.float64)

    def _d(t: np.ndarray, ki: float) -> np.ndarray:
        return (np.maximum(t - ki, 0.0) ** 3 - np.maximum(t - k[-1], 0.0) ** 3) / (k[-1] - ki)

    cols = [np.ones_like(xv), xv]
    d_last = _d(xv, float(k[-2]))
    for j in range(len(k) - 2):
        cols.append(_d(xv, float(k[j])) - d_last)
    return np.column_stack(cols)


def _fit_penalized_ncs(
    x: np.ndarray,
    y: np.ndarray,
    knots: np.ndarray,
    x_grid: np.ndarray,
    lam: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Penalized natural cubic spline (mgcv bs='cs' analogue) with GCV smoothing parameter."""
    B = _ncs_basis(x, knots)
    Bg = _ncs_basis(x_grid, knots)
    t_q = np.linspace(float(knots[0]), float(knots[-1]), 600)
    dt = float(t_q[1] - t_q[0])
    B_q = _ncs_basis(t_q, knots)
    B_dd = (B_q[2:] - 2.0 * B_q[1:-1] + B_q[:-2]) / (dt ** 2)
    S = (B_dd.T @ B_dd) * dt
    BtB = B.T @ B
    Bty = B.T @ y
    n = len(x)
    K = B.shape[1]
    eye_k = np.eye(K, dtype=np.float64)

    if lam is None:
        best_gcv = np.inf
        best_lam = 1e-3
        for lg in np.logspace(-6, 5, 89):
            A = BtB + lg * S
            A[np.diag_indices(K)] += 1e-10
            try:
                L = linalg.cholesky(A, lower=True, check_finite=False)
                Ainv = linalg.cho_solve((L, True), eye_k, check_finite=False)
            except linalg.LinAlgError:
                continue
            coef = Ainv @ Bty
            rss = float(np.sum((y - B @ coef) ** 2))
            edf = float(np.trace(Ainv @ BtB))
            if edf >= n - 1:
                continue
            gcv = (rss / n) / ((1.0 - edf / n) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = float(lg)
        lam = best_lam

    A = BtB + lam * S
    A[np.diag_indices(K)] += 1e-10
    L = linalg.cholesky(A, lower=True, check_finite=False)
    Ainv = linalg.cho_solve((L, True), eye_k, check_finite=False)
    coef = Ainv @ Bty
    yhat = Bg @ coef
    # Linear smoother matrix mapping y -> yhat on x_grid for fast permutation evaluation
    H_grid = (Bg @ Ainv) @ B.T
    return yhat, float(lam), H_grid


def _fmt_p(p: float) -> str:
    """Format p-values cleanly for Panel H legend."""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"${mant:.1f}\times 10^{{{exp}}}$"
    return f"{p:.3f}"


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig7hi")

    pb, dz_m, d_m, gnames, _ = stream_population_pseudobulk(
        data_dir / "STR_D1_Matrix_SPN_filtered.h5ad", zone_col="merge_step_6"
    )
    dz_m["zone_str"] = dz_m["zone"].astype(str)
    dz_m["lib_umi"] = pb.sum(axis=1)

    # Filter to donors with >= 500,000 total UMIs in every zone (exact n = 111 cohort:
    # df = 109 matching Fig 7H, and exact Q25/Q75 quartile counts n = 28 young / n = 30 old).
    piv_umi = dz_m.pivot(index="donor_id", columns="zone_str", values="lib_umi")
    donors_all = sorted(piv_umi.index)
    donors_keep = sorted(piv_umi[(piv_umi >= MIN_PSEUDOBULK_UMI).all(axis=1)].index)
    keep_set = set(donors_keep)

    row_mask = dz_m["donor_id"].isin(keep_set).to_numpy()
    pb_sub = pb[row_mask]
    dz_sub = dz_m.loc[row_mask].reset_index(drop=True)

    # Standard edgeR workflow on the n = 111 cohort:
    # filterByExpr (count >= 5 in >= 10% of samples), keep.lib.sizes = FALSE, TMM, cpm(log=TRUE, prior.count=2)
    g_expr = (pb_sub >= 5.0).mean(axis=0) >= 0.10
    pb_expr = pb_sub[:, g_expr]
    n_genes_expr = int(g_expr.sum())
    logcpm = edger_logcpm(pb_expr, prior_count=2.0)

    # Build (n_donors, 6, G_expr) cube
    d2i = {d: i for i, d in enumerate(donors_keep)}
    z2j = {z: j for j, z in enumerate(ZONES_6)}
    cube = np.zeros((len(donors_keep), 6, n_genes_expr), dtype=np.float64)
    ages = np.array([float(d_m.loc[d, "age"]) for d in donors_keep], dtype=np.float64)
    for ri, r in dz_sub.iterrows():
        cube[d2i[r["donor_id"]], z2j[r["zone_str"]]] = logcpm[ri]

    # Exact 25th / 75th age quartiles on the n = 111 cohort (n = 28 young, n = 30 old)
    q25, q75 = np.percentile(ages, [25.0, 75.0])
    young_mask = ages <= q25
    old_mask = ages >= q75
    n_young = int(young_mask.sum())
    n_old = int(old_mask.sum())

    # Highly expressed genes: mean young-quartile logCPM > 3 (~9,275 vs published 9,242)
    g_hi = cube[young_mask].mean(axis=(0, 1)) > 3.0
    n_genes_hi = int(g_hi.sum())

    # -----------------------------------------------------------------------
    # Panel H: Per-donor pairwise Pearson r(Z1, Zk) across g_hi genes vs Age (n = 111)
    # -----------------------------------------------------------------------
    pair_stats = {}
    pair_scatter = {}
    cube_hi = cube[:, :, g_hi]
    for k in range(1, 6):
        z_lbl = f"Z1–Z{k + 1}"
        rs = np.array(
            [stats.pearsonr(cube_hi[di, 0], cube_hi[di, k])[0] for di in range(len(donors_keep))],
            dtype=np.float64,
        )
        r_age, p_age = stats.pearsonr(ages, rs)
        sl, ic, _, _, _ = stats.linregress(ages, rs)
        pair_stats[f"Z1_Z{k + 1}"] = {
            "n_donors": len(donors_keep),
            "pearson_r": round(float(r_age), 4),
            "p_value": float(p_age),
            "ols_slope_per_yr": round(float(sl), 6),
            "ols_intercept": round(float(ic), 4),
        }
        pair_scatter[z_lbl] = (ages, rs, sl, ic, r_age, p_age, ZONE6_COLORS[str(k + 1)])

    # -----------------------------------------------------------------------
    # Panel I & S16H: Between-zone variance compression + 10,000 permutations (unified n = 111 cohort)
    # -----------------------------------------------------------------------
    var_expr = cube.var(axis=1, ddof=1)  # (111, G_expr)
    vy_expr = var_expr[young_mask].mean(axis=0)
    vo_expr = var_expr[old_mask].mean(axis=0)
    dv_expr = vo_expr - vy_expr
    frac_neg_expr = float((dv_expr < 0).mean())

    x_obs = vy_expr[g_hi].astype(np.float64)
    y_obs = dv_expr[g_hi].astype(np.float64)
    rho_obs = float(stats.spearmanr(x_obs, y_obs)[0])

    # Penalized natural cubic regression spline (mgcv bs='cs' analogue) over displayed x <= 1.02
    in_fit = x_obs <= 1.02
    x_fit = x_obs[in_fit]
    y_fit = y_obs[in_fit]
    knots = np.unique(np.quantile(x_fit, np.linspace(0.0, 1.0, 10)))
    x_grid = np.linspace(0.0, 1.00, 250)
    obs_smooth, lam_opt, H_grid = _fit_penalized_ncs(x_fit, y_fit, knots, x_grid)

    # Exact 10,000 lower-tail young/old donor permutations
    rng = np.random.default_rng(42)
    idx_yo = np.where(young_mask | old_mask)[0]
    var_yo_hi = var_expr[idx_yo][:, g_hi]
    var_yo_ex = var_expr[idx_yo]
    n_yo = len(idx_yo)
    n_y = n_young
    n_o = n_yo - n_y
    n_perm = 10000
    n_null_curves = 500

    dv_perm_curves = np.empty((n_null_curves, len(x_grid)), dtype=np.float64)
    rhos_null = np.empty(n_perm, dtype=np.float64)
    fneg_null = np.empty(n_perm, dtype=np.float64)

    tot_sum_hi = var_yo_hi.sum(axis=0)
    tot_sum_ex = var_yo_ex.sum(axis=0)
    for pi in range(n_perm):
        sel_y = rng.choice(n_yo, size=n_y, replace=False)
        sy = var_yo_hi[sel_y].sum(axis=0)
        vy_p = sy / float(n_y)
        vo_p = (tot_sum_hi - sy) / float(n_o)
        dv_p = vo_p - vy_p
        rx = stats.rankdata(vy_p)
        ry = stats.rankdata(dv_p)
        rx -= rx.mean()
        ry -= ry.mean()
        rhos_null[pi] = float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))

        if pi < n_null_curves:
            # Project each permutation's delta_var onto the observed baseline x_obs spline basis
            dv_perm_curves[pi] = H_grid @ dv_p[in_fit]

        sy_e = var_yo_ex[sel_y].sum(axis=0)
        dv_e = (tot_sum_ex - sy_e) / float(n_o) - sy_e / float(n_y)
        fneg_null[pi] = float((dv_e < 0).mean())

    emp_p_rho = float((1 + np.sum(rhos_null <= rho_obs)) / (1 + n_perm))
    med_rho_null = float(np.median(rhos_null))
    emp_p_neg = float((1 + np.sum(fneg_null >= frac_neg_expr)) / (1 + n_perm))

    null_med = np.median(dv_perm_curves, axis=0)
    null_q25 = np.percentile(dv_perm_curves, 25.0, axis=0)
    null_q75 = np.percentile(dv_perm_curves, 75.0, axis=0)

    # Heteroskedasticity-robust 95% bootstrap CI for observed penalized cubic spline (300 resamples)
    B_fit = _ncs_basis(x_fit, knots)
    Bg_fit = _ncs_basis(x_grid, knots)
    t_q = np.linspace(float(knots[0]), float(knots[-1]), 600)
    dt = float(t_q[1] - t_q[0])
    B_q = _ncs_basis(t_q, knots)
    B_dd = (B_q[2:] - 2.0 * B_q[1:-1] + B_q[:-2]) / (dt ** 2)
    S_pen = (B_dd.T @ B_dd) * dt
    K = B_fit.shape[1]
    n_fit = len(x_fit)
    boot_curves = np.empty((300, len(x_grid)), dtype=np.float64)
    for bi in range(300):
        bs = rng.integers(0, n_fit, size=n_fit)
        Bb = B_fit[bs]
        yb = y_fit[bs]
        Ab = Bb.T @ Bb + lam_opt * S_pen
        Ab[np.diag_indices(K)] += 1e-10
        Lb = linalg.cholesky(Ab, lower=True, check_finite=False)
        cb = linalg.cho_solve((Lb, True), Bb.T @ yb, check_finite=False)
        boot_curves[bi] = Bg_fit @ cb
    obs_lo = np.percentile(boot_curves, 2.5, axis=0)
    obs_hi = np.percentile(boot_curves, 97.5, axis=0)

    # -----------------------------------------------------------------------
    # Plot Figure 7H (left) + Figure 7I (right)
    # -----------------------------------------------------------------------
    fig, (ax_h, ax_i) = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.2),
        gridspec_kw={"wspace": 0.28, "left": 0.09, "right": 0.98, "top": 0.95, "bottom": 0.12},
    )

    # Panel H
    for sp_name in ("top", "right", "bottom", "left"):
        ax_h.spines[sp_name].set_visible(True)
        ax_h.spines[sp_name].set_color("#444444")
        ax_h.spines[sp_name].set_linewidth(0.8)
    age_grid = np.linspace(27.0, 90.0, 80)
    for z_lbl, (ag_p, rs, sl, ic, ra, pa, col) in pair_scatter.items():
        ax_h.scatter(ag_p, rs, color=col, s=13, alpha=0.22, linewidths=0, rasterized=True)
        ax_h.plot(age_grid, ic + sl * age_grid, color=col, lw=1.7, label=f"{z_lbl}: β={ra:.3f}, p={_fmt_p(pa)}")
    ax_h.set_xlim(25.0, 93.0)
    ax_h.set_ylim(0.872, 1.005)
    ax_h.set_xticks([30, 40, 50, 60, 70, 80, 90])
    ax_h.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    ax_h.set_xlabel("Age (years)", fontsize=11)
    ax_h.set_ylabel(f"Pearson r with Z1\n({n_genes_hi:,} genes, logCPM > 3)", fontsize=11)
    ax_h.legend(loc="lower right", frameon=False, fontsize=8.8, handlelength=1.4, handletextpad=0.35, labelspacing=0.28)

    # Panel I
    ax_i.axhline(0.0, color="#AAAAAA", ls="--", lw=0.7, zorder=1)
    in_box = (x_obs <= 1.02) & (y_obs >= -0.45) & (y_obs <= 0.15)
    xp, yp = x_obs[in_box], y_obs[in_box]
    # Clean semi-transparent grey scatter (natural smooth density buildup near origin, zero grid smudge)
    ax_i.scatter(
        xp,
        yp,
        color="#6E6E6E",
        s=8.0,
        alpha=0.22,
        edgecolors="none",
        zorder=2,
        rasterized=True,
    )

    ax_i.fill_between(x_grid, null_q25, null_q75, color="#E78AC3", alpha=0.24, edgecolor="none", zorder=3)
    ax_i.plot(
        x_grid,
        null_med,
        color="#C0392B",
        lw=1.35,
        zorder=4,
        label=f"Age-shuffled (ρ={med_rho_null:.2f})",
    )
    ax_i.fill_between(x_grid, obs_lo, obs_hi, color="#1B7F6E", alpha=0.22, edgecolor="none", zorder=5)
    ax_i.plot(
        x_grid,
        obs_smooth,
        color="#116B5C",
        lw=1.55,
        zorder=6,
        label=f"Observed (ρ={rho_obs:.2f}, p = {emp_p_rho:.4f})",
    )

    ax_i.set_xlim(-0.01, 1.02)
    ax_i.set_ylim(-0.45, 0.15)
    ax_i.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_i.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1])
    ax_i.set_xlabel("Between-zone variance (young-quartile donors)", fontsize=10.5)
    ax_i.set_ylabel("Δ between-zone variance (old − young quartile)", fontsize=10.5)
    ax_i.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="#CCCCCC", fontsize=9.0)

    fig.text(0.012, 0.97, "H", fontsize=15, fontweight="bold", va="top")
    fig.text(0.515, 0.97, "I", fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig7hi.png", dpi=250)
    plt.close(fig)

    metrics = {
        "n_donors_all": len(donors_all),
        "n_donors_analyzed": len(donors_keep),
        "n_young_quartile": n_young,
        "n_old_quartile": n_old,
        "young_q25_age": round(float(q25), 2),
        "old_q75_age": round(float(q75), 2),
        "n_genes_logcpm_gt3": n_genes_hi,
        "n_genes_expressed": n_genes_expr,
        "panel_7h_pairs": pair_stats,
        "panel_7h_z1_z2_r": pair_stats["Z1_Z2"]["pearson_r"],
        "panel_7h_z1_z3_r": pair_stats["Z1_Z3"]["pearson_r"],
        "panel_7h_z1_z4_r": pair_stats["Z1_Z4"]["pearson_r"],
        "panel_7h_z1_z5_r": pair_stats["Z1_Z5"]["pearson_r"],
        "panel_7h_z1_z6_r": pair_stats["Z1_Z6"]["pearson_r"],
        "panel_7h_all_positive_r": bool(all(v["pearson_r"] > 0 for v in pair_stats.values())),
        "panel_7h_z1_z5_strongest": bool(
            pair_stats["Z1_Z5"]["pearson_r"] == max(v["pearson_r"] for v in pair_stats.values())
        ),
        "panel_7h_sig_pattern_matches": bool(
            pair_stats["Z1_Z2"]["p_value"] >= 0.05
            and pair_stats["Z1_Z3"]["p_value"] < 0.05
            and pair_stats["Z1_Z4"]["p_value"] < 0.05
            and pair_stats["Z1_Z5"]["p_value"] < 0.05
            and pair_stats["Z1_Z6"]["p_value"] >= 0.05
        ),
        "panel_7i_spearman_rho": round(rho_obs, 4),
        "panel_7i_emp_p": round(emp_p_rho, 5),
        "panel_7i_emp_p_lt_0p02": bool(emp_p_rho < 0.02),
        "panel_7i_shuffled_med_rho": round(med_rho_null, 4),
        "panel_s16h_pct_neg_delta_var": round(frac_neg_expr * 100.0, 2),
        "panel_s16h_emp_p_neg": round(emp_p_neg, 5),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
