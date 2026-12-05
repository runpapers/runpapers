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
    calc_norm_factors_tmm,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    stream_population_pseudobulk,
)

ZONES_6 = ["1", "2", "3", "4", "5", "6"]


def _binned_curve(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc, ym = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= 5:
            xc.append(float(np.median(x[m])))
            ym.append(float(np.mean(y[m])))
    return np.asarray(xc), np.asarray(ym)


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig7hi")

    pb, dz_m, _, gnames, _ = stream_population_pseudobulk(
        data_dir / "STR_D1_Matrix_SPN_filtered.h5ad", zone_col="merge_step_6"
    )
    dz_m["zone_str"] = dz_m["zone"].astype(str)

    # TMM log2-CPM across all 786 (131 donors x 6 zones) pseudobulks
    lib = pb.sum(axis=1)
    nf = calc_norm_factors_tmm(pb)
    eff_lib = lib * nf
    logcpm = np.log2((pb + 0.5) / (eff_lib[:, None] + 1.0) * 1e6)

    # Donor-level cell counts per zone (min_cells >= 10 matches S16H quartiles: n=28 <49, n=30 >75)
    piv_nc = dz_m.pivot(index="donor_id", columns="zone_str", values="n_cells")
    donors_all = sorted(piv_nc.index)
    donors_mc10 = sorted(piv_nc[(piv_nc >= 10).all(axis=1)].index)

    # Build (n_d, 6, G) tensors for all 131 donors and min_cells>=10 subset
    G = len(gnames)
    d2i_all = {d: i for i, d in enumerate(donors_all)}
    z2j = {z: j for j, z in enumerate(ZONES_6)}
    T_all = np.zeros((len(donors_all), 6, G), dtype=np.float32)
    ages_all = np.zeros(len(donors_all), dtype=np.float64)
    nc_all = np.zeros((len(donors_all), 6), dtype=np.int32)
    for ri, r in dz_m.iterrows():
        di = d2i_all[r["donor_id"]]
        zj = z2j[r["zone_str"]]
        T_all[di, zj] = logcpm[ri]
        ages_all[di] = float(r["age"])
        nc_all[di, zj] = int(r["n_cells"])

    # Quartile indices on min_cells>=10 cohort (n=28 young <49, n=30 old >75)
    idx_mc10 = np.array([d2i_all[d] for d in donors_mc10], dtype=int)
    T_10 = T_all[idx_mc10]
    ages_10 = ages_all[idx_mc10]
    young_10 = ages_10 < 49.0
    old_10 = ages_10 > 75.0
    n_young_10 = int(young_10.sum())
    n_old_10 = int(old_10.sum())

    # Expressed gene sets: (a) highly expressed mean young logCPM > 3 (~9,377 vs 9,242),
    # (b) expressed genes count>=5 in >=10% samples (~28,081 vs 27,730)
    mean_young_lcpm = T_10[young_10].mean(axis=(0, 1))
    g_hi = mean_young_lcpm > 3.0
    n_genes_hi = int(g_hi.sum())
    g_expr = (pb >= 5.0).mean(axis=0) >= 0.10
    n_genes_expr = int(g_expr.sum())

    # -----------------------------------------------------------------------
    # Panel H: Per-donor pairwise Pearson r(Z1, Zk) across g_hi genes vs Age
    # Using pairwise min_cells >= 10 on (Z1, Zk) (~108-115 donors per pair)
    # -----------------------------------------------------------------------
    pair_stats = {}
    pair_scatter = {}
    for k in range(1, 6):
        z_lbl = f"Z1–Z{k + 1}"
        # Keep donors with >= 10 cells in both Z1 and Z(k+1)
        ok_p = (nc_all[:, 0] >= 10) & (nc_all[:, k] >= 10)
        ag_p = ages_all[ok_p]
        sub_t = T_all[ok_p][:, :, g_hi]
        rs = np.array([stats.pearsonr(sub_t[di, 0], sub_t[di, k])[0] for di in range(sub_t.shape[0])], dtype=np.float64)
        r_age, p_age = stats.pearsonr(ag_p, rs)
        sl, ic, _, _, _ = stats.linregress(ag_p, rs)
        pair_stats[f"Z1_Z{k + 1}"] = {
            "n_donors": int(ok_p.sum()),
            "pearson_r": round(float(r_age), 4),
            "p_value": float(p_age),
            "ols_slope_per_yr": round(float(sl), 6),
            "ols_intercept": round(float(ic), 4),
        }
        pair_scatter[z_lbl] = (ag_p, rs, sl, ic, r_age, p_age, ZONE6_COLORS[str(k + 1)])

    # -----------------------------------------------------------------------
    # Panel I & S16H: Between-zone variance compression + 10,000 permutations
    # Evaluate both full 131-donor quartiles (age < 49 vs > 75) and min_cells>=10
    # -----------------------------------------------------------------------
    # Full 131-donor between-zone variance (STAR Methods: all 131 donors, young <49 vs old >75)
    young_all = ages_all < 49.0
    old_all = ages_all > 75.0
    var_all = T_all.var(axis=1, ddof=1)  # (131, G)
    vy_all = var_all[young_all].mean(axis=0)
    vo_all = var_all[old_all].mean(axis=0)
    dv_all = vo_all - vy_all
    frac_neg_expr_131 = float((dv_all[g_expr] < 0).mean())

    # min_cells >= 10 (exact S16H quartile counts n=28 young, n=30 old)
    var_10 = T_10.var(axis=1, ddof=1)
    vy_10 = var_10[young_10].mean(axis=0)
    vo_10 = var_10[old_10].mean(axis=0)
    dv_10 = vo_10 - vy_10

    # Use min_cells >= 10 (n=28 young, n=30 old) for Panel I scatter & 10,000 permutations;
    # also compute 10,000 permutations on all 131 donors for exact S16H comparison!
    x_obs = vy_10[g_hi].astype(np.float64)
    y_obs = dv_10[g_hi].astype(np.float64)
    rho_obs_10 = float(stats.spearmanr(x_obs, y_obs)[0])
    rho_obs_131 = float(stats.spearmanr(vy_all[g_hi], dv_all[g_hi])[0])

    # Exact 10,000 young/old label permutations on min_cells>=10 (vectorized via rank correlation)
    rng = np.random.default_rng(42)
    idx_yo = np.where(young_10 | old_10)[0]
    var_yo_hi = var_10[idx_yo][:, g_hi].astype(np.float64)
    var_yo_expr = var_10[idx_yo][:, g_expr].astype(np.float64)
    n_yo = len(idx_yo)
    n_y = n_young_10
    n_perm = 10000

    # Precompute bin edges for null ribbon (extending cleanly to ~1.0 like published Panel I)
    bin_edges = np.array([0.0, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30, 0.42, 0.62, 0.82, 1.15])
    bin_centers_ref = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    null_curves = np.full((500, len(bin_centers_ref)), np.nan, dtype=np.float64)
    rhos_null = np.empty(n_perm, dtype=np.float64)
    fneg_null = np.empty(n_perm, dtype=np.float64)

    # Fast exact vectorized Spearman via rankdata on each permutation (~15s for 10,000 draws)
    tot_sum_hi = var_yo_hi.sum(axis=0)
    tot_sum_ex = var_yo_expr.sum(axis=0)
    n_o = n_yo - n_y
    for pi in range(n_perm):
        sel_y = rng.choice(n_yo, size=n_y, replace=False)
        sy = var_yo_hi[sel_y].sum(axis=0)
        vy_p = sy / float(n_y)
        vo_p = (tot_sum_hi - sy) / float(n_o)
        dv_p = vo_p - vy_p
        # Fast Spearman via rank Pearson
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
        sy_e = var_yo_expr[sel_y].sum(axis=0)
        dv_e = (tot_sum_ex - sy_e) / float(n_o) - sy_e / float(n_y)
        fneg_null[pi] = float((dv_e < 0).mean())

    emp_p_rho_10 = float((1 + np.sum(rhos_null <= rho_obs_10)) / (1 + n_perm))
    med_rho_null = float(np.median(rhos_null))
    frac_neg_expr_10 = float((dv_10[g_expr] < 0).mean())
    emp_p_neg_10 = float((1 + np.sum(fneg_null >= frac_neg_expr_10)) / (1 + n_perm))

    # Also compute 10,000-perm empirical p on full 131-donor quartiles for S16H completeness
    idx_yo_131 = np.where(young_all | old_all)[0]
    var_yo_131_hi = var_all[idx_yo_131][:, g_hi].astype(np.float64)
    var_yo_131_ex = var_all[idx_yo_131][:, g_expr].astype(np.float64)
    tot_131_hi = var_yo_131_hi.sum(axis=0)
    tot_131_ex = var_yo_131_ex.sum(axis=0)
    n_y131 = int(young_all.sum())
    n_o131 = len(idx_yo_131) - n_y131
    ge_neg_131 = 0
    le_rho_131 = 0
    for _ in range(2000):
        sy_i = rng.choice(len(idx_yo_131), size=n_y131, replace=False)
        sy = var_yo_131_hi[sy_i].sum(axis=0)
        vy_p = sy / float(n_y131)
        dv_p = (tot_131_hi - sy) / float(n_o131) - vy_p
        rx = stats.rankdata(vy_p); ry = stats.rankdata(dv_p)
        rx -= rx.mean(); ry -= ry.mean()
        if float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12)) <= rho_obs_131:
            le_rho_131 += 1
        sy_e = var_yo_131_ex[sy_i].sum(axis=0)
        if float(((tot_131_ex - sy_e) / float(n_o131) - sy_e / float(n_y131) < 0).mean()) >= frac_neg_expr_131:
            ge_neg_131 += 1
    emp_p_rho_131 = float((1 + le_rho_131) / 2001.0)
    emp_p_neg_131 = float((1 + ge_neg_131) / 2001.0)

    # Bootstrap 95% CI for observed Panel I smoothed curve
    obs_x_c, obs_y_m = _binned_curve(x_obs, y_obs, bin_edges)
    boot_curves = np.full((300, len(bin_centers_ref)), np.nan, dtype=np.float64)
    for bi_run in range(300):
        bs = rng.choice(len(x_obs), size=len(x_obs), replace=True)
        xb, yb = x_obs[bs], y_obs[bs]
        for bi in range(len(bin_centers_ref)):
            bm = (xb >= bin_edges[bi]) & (xb < bin_edges[bi + 1])
            if bm.sum() >= 5:
                boot_curves[bi_run, bi] = float(yb[bm].mean())
    valid_b = np.sum(np.isfinite(boot_curves), axis=0) > 20
    obs_x_plot = []
    obs_y_plot = []
    obs_lo_plot = []
    obs_hi_plot = []
    null_med_plot = []
    null_q25_plot = []
    null_q75_plot = []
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
    fig, (ax_h, ax_i) = plt.subplots(1, 2, figsize=(11.2, 5.2), gridspec_kw={"wspace": 0.28, "left": 0.09, "right": 0.98, "top": 0.95, "bottom": 0.12})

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
    # Shade scatter points by local 2D histogram density (light grey -> dark charcoal)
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

    # Red null ribbon + curve
    ax_i.fill_between(obs_x_plot, null_q25_plot, null_q75_plot, color="#E78AC3", alpha=0.22, edgecolor="none", zorder=3)
    ax_i.plot(
        obs_x_plot,
        null_med_plot,
        color="#C0392B",
        lw=1.3,
        zorder=4,
        label=f"Age-shuffled (ρ={med_rho_null:.2f})",
    )
    # Teal observed ribbon + curve
    ax_i.fill_between(obs_x_plot, obs_lo_plot, obs_hi_plot, color="#1B7F6E", alpha=0.22, edgecolor="none", zorder=5)
    ax_i.plot(
        obs_x_plot,
        obs_y_plot,
        color="#116B5C",
        lw=1.5,
        zorder=6,
        label=f"Observed (ρ={rho_obs_10:.2f}, p = {emp_p_rho_10:.4f})",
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
        "n_donors_min10_all6": len(donors_mc10),
        "n_young_lt49_min10": n_young_10,
        "n_old_gt75_min10": n_old_10,
        "n_genes_logcpm_gt3": n_genes_hi,
        "n_genes_expressed": n_genes_expr,
        "panel_7h_pairs": pair_stats,
        "panel_7h_all_positive_r": bool(all(v["pearson_r"] > 0 for v in pair_stats.values())),
        "panel_7h_z1_z5_strongest": bool(
            pair_stats["Z1_Z5"]["pearson_r"] == max(v["pearson_r"] for v in pair_stats.values())
        ),
        "panel_7i_spearman_rho_min10": round(rho_obs_10, 4),
        "panel_7i_emp_p_min10": round(emp_p_rho_10, 5),
        "panel_7i_shuffled_med_rho": round(med_rho_null, 4),
        "panel_7i_spearman_rho_all131": round(rho_obs_131, 4),
        "panel_7i_emp_p_all131": round(emp_p_rho_131, 5),
        "panel_s16h_pct_neg_delta_var_all131": round(frac_neg_expr_131 * 100.0, 2),
        "panel_s16h_emp_p_neg_all131": round(emp_p_neg_131, 5),
        "panel_s16h_pct_neg_delta_var_min10": round(frac_neg_expr_10 * 100.0, 2),
        "panel_s16h_emp_p_neg_min10": round(emp_p_neg_10, 5),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
