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
from scipy import stats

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
        rs = np.array([stats.pearsonr(cube_hi[di, 0], cube_hi[di, k])[0] for di in range(len(donors_keep))], dtype=np.float64)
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

    # Exact 10,000 lower-tail young/old donor permutations
    rng = np.random.default_rng(42)
    idx_yo = np.where(young_mask | old_mask)[0]
    var_yo_hi = var_expr[idx_yo][:, g_hi]
    var_yo_ex = var_expr[idx_yo]
    n_yo = len(idx_yo)
    n_y = n_young
    n_o = n_yo - n_y
    n_perm = 10000

    bin_edges = np.array([0.0, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30, 0.42, 0.62, 0.82, 1.15])
    bin_centers_ref = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    null_curves = np.full((500, len(bin_centers_ref)), np.nan, dtype=np.float64)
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

        if pi < 500:
            for bi in range(len(bin_centers_ref)):
                bm = (vy_p >= bin_edges[bi]) & (vy_p < bin_edges[bi + 1])
                if bm.sum() >= 5:
                    null_curves[pi, bi] = float(dv_p[bm].mean())
        sy_e = var_yo_ex[sel_y].sum(axis=0)
        dv_e = (tot_sum_ex - sy_e) / float(n_o) - sy_e / float(n_y)
        fneg_null[pi] = float((dv_e < 0).mean())

    emp_p_rho = float((1 + np.sum(rhos_null <= rho_obs)) / (1 + n_perm))
    med_rho_null = float(np.median(rhos_null))
    emp_p_neg = float((1 + np.sum(fneg_null >= frac_neg_expr)) / (1 + n_perm))

    # Bootstrap 95% CI for observed Panel I curve
    boot_curves = np.full((300, len(bin_centers_ref)), np.nan, dtype=np.float64)
    for bi_run in range(300):
        bs = rng.choice(len(x_obs), size=len(x_obs), replace=True)
        xb, yb = x_obs[bs], y_obs[bs]
        for bi in range(len(bin_centers_ref)):
            bm = (xb >= bin_edges[bi]) & (xb < bin_edges[bi + 1])
            if bm.sum() >= 5:
                boot_curves[bi_run, bi] = float(yb[bm].mean())
    valid_b = np.sum(np.isfinite(boot_curves), axis=0) > 20
    obs_x_plot, obs_y_plot, obs_lo_plot, obs_hi_plot = [], [], [], []
    null_med_plot, null_q25_plot, null_q75_plot = [], [], []
    for bi in range(len(bin_centers_ref)):
        bm = (x_obs >= bin_edges[bi]) & (x_obs < bin_edges[bi + 1])
        if valid_b[bi] and bm.sum() >= 5:
            obs_x_plot.append(float(np.median(x_obs[bm])))
            obs_y_plot.append(float(np.mean(y_obs[bm])))
            obs_lo_plot.append(float(np.nanpercentile(boot_curves[:, bi], 2.5)))
            obs_hi_plot.append(float(np.nanpercentile(boot_curves[:, bi], 97.5)))
            null_med_plot.append(float(np.nanmedian(null_curves[:, bi])))
            null_q25_plot.append(float(np.nanpercentile(null_curves[:, bi], 25.0)))
            null_q75_plot.append(float(np.nanpercentile(null_curves[:, bi], 75.0)))

    # -----------------------------------------------------------------------
    # Plot Figure 7H (left) + Figure 7I (right)
    # -----------------------------------------------------------------------
    fig, (ax_h, ax_i) = plt.subplots(
        1, 2, figsize=(11.2, 5.2),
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
        p_txt = f"{pa:.1e}" if pa < 1e-3 else f"{pa:.3f}"
        ax_h.plot(age_grid, ic + sl * age_grid, color=col, lw=1.7, label=f"{z_lbl}: r={ra:.3f}, p={p_txt}")
    ax_h.set_xlim(25.0, 93.0)
    ax_h.set_ylim(0.872, 1.005)
    ax_h.set_xticks([30, 40, 50, 60, 70, 80, 90])
    ax_h.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    ax_h.set_xlabel("Age (years)", fontsize=11)
    ax_h.set_ylabel(f"Pearson r with Z1\n({n_genes_hi:,} genes, logCPM > 3)", fontsize=11)
    ax_h.legend(loc="lower right", frameon=False, fontsize=8.8, handlelength=1.4, handletextpad=0.35, labelspacing=0.28)

    # Panel I
    ax_i.axhline(0.0, color="#AAAAAA", ls="--", lw=0.7, zorder=1)
    in_box = (x_obs <= 1.05) & (y_obs >= -0.45) & (y_obs <= 0.15)
    xp, yp = x_obs[in_box], y_obs[in_box]
    H_d, xe, ye = np.histogram2d(xp, yp, bins=[70, 70], range=[[0.0, 1.05], [-0.45, 0.15]])
    ix = np.clip(np.searchsorted(xe, xp) - 1, 0, 69)
    iy = np.clip(np.searchsorted(ye, yp) - 1, 0, 69)
    dens = np.log1p(H_d[ix, iy])
    ord_d = np.argsort(dens)
    ax_i.scatter(
        xp[ord_d],
        yp[ord_d],
        c=dens[ord_d],
        cmap="Greys",
        vmin=-0.8,
        vmax=float(dens.max()) * 1.05,
        s=7,
        alpha=0.65,
        linewidths=0,
        zorder=2,
        rasterized=True,
    )

    ax_i.fill_between(obs_x_plot, null_q25_plot, null_q75_plot, color="#E78AC3", alpha=0.22, edgecolor="none", zorder=3)
    ax_i.plot(
        obs_x_plot,
        null_med_plot,
        color="#C0392B",
        lw=1.3,
        zorder=4,
        label=f"Age-shuffled (ρ={med_rho_null:.2f})",
    )
    ax_i.fill_between(obs_x_plot, obs_lo_plot, obs_hi_plot, color="#1B7F6E", alpha=0.22, edgecolor="none", zorder=5)
    ax_i.plot(
        obs_x_plot,
        obs_y_plot,
        color="#116B5C",
        lw=1.5,
        zorder=6,
        label=f"Observed (ρ={rho_obs:.2f}, p = {emp_p_rho:.4f})",
    )

    ax_i.set_xlim(0.0, 1.02)
    ax_i.set_ylim(-0.45, 0.15)
    ax_i.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_i.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1])
    ax_i.set_xlabel("Between-zone variance (young-quartile donors)", fontsize=10.5)
    ax_i.set_ylabel("Δ between-zone variance (old − young quartile)", fontsize=10.5)
    ax_i.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.85, edgecolor="#DDDDDD", fontsize=9.0)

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
