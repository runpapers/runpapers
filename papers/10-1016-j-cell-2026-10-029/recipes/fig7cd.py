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
"""Figure 7C-D: Dorsal vs ventral aging TWI (1,000 swap permutations) and aging DEG trajectories."""

from __future__ import annotations

import concurrent.futures
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fig7_utils import (
    _n_workers,
    build_dream_design,
    fit_dream_reml,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    squeeze_var,
    stream_population_pseudobulk,
    trade_twi,
    voom_dream_weights,
    voom_logcpm_and_weights,
)


def _build_fig7c_design(
    pb_counts: np.ndarray,
    dz_meta,
    donor_meta,
    gene_names: np.ndarray,
    donor_subset: set[str] | None,
):
    """Build literal STAR Methods dream design for Figure 7C on the n=131 aging cohort:
    donor-averaged pct_intronic & pct_mt, per-(donor,zone) frac_contamination & log10(total UMI)."""
    counts_f, genes_f, meta, zones, X, age_idx, Z_d, Z_v = build_dream_design(
        pb_counts,
        dz_meta,
        donor_meta,
        gene_names,
        donor_subset=donor_subset,
        use_dz_tech=False,
        min_cpm=1.0,
        min_prop=0.10,
    )
    # Column order in build_dream_design:
    # 0..K-1: zone, K..K+4: PC1..5, K+5: pct_intronic, K+6: pct_mt,
    # K+7: frac_contamination, K+8: logumi
    K = len(zones)
    vc = meta["frac_contamination"].to_numpy(dtype=np.float64)
    X[:, K + 7] = (vc - vc.mean()) / (vc.std() + 1e-12)

    keep_d = set(meta["donor_id"].unique())
    km = dz_meta["donor_id"].isin(keep_d).to_numpy()
    lib_all = pb_counts[km].sum(axis=1)
    lu = np.log10(lib_all + 1.0)
    X[:, K + 8] = (lu - lu.mean()) / (lu.std() + 1e-12)
    return counts_f, genes_f, meta, zones, X, age_idx, Z_d, Z_v


def _gls_swap_worker(args: tuple) -> np.ndarray:
    """Sample-weighted covariate- and baseline-preserving mixed-model GLS within-donor swap worker."""
    seeds, yw, X, L_inv, df_r, col_ad, col_av, idx_d, idx_v = args
    out = np.empty(len(seeds), dtype=np.float64)
    p = X.shape[1]
    eye_p = np.eye(p, dtype=np.float64)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        swap = rng.random(len(idx_d)) < 0.5
        Xp = X.copy()
        if np.any(swap):
            ids, ivs = idx_d[swap], idx_v[swap]
            # Swap dorsal/ventral age-interaction columns within swapped donors while keeping
            # each sample's true donor, village covariance, technical covariates, and baseline zone mean.
            t_d = Xp[ids, col_ad].copy()
            Xp[ids, col_ad] = 0.0
            Xp[ids, col_av] = t_d
            t_v = Xp[ivs, col_av].copy()
            Xp[ivs, col_av] = 0.0
            Xp[ivs, col_ad] = t_v
        Xw = L_inv @ Xp
        XtX = Xw.T @ Xw
        XtX[np.diag_indices(p)] += 1e-9
        Lx = linalg.cholesky(XtX, lower=True, check_finite=False)
        cov = linalg.cho_solve((Lx, True), eye_p, check_finite=False)
        B = cov @ (Xw.T @ yw)
        r_white = yw - Xw @ B
        s2 = np.sum(r_white ** 2, axis=0) / df_r
        s2p, _, _ = squeeze_var(s2, df_r)
        twi_d = trade_twi(B[col_ad], np.sqrt(cov[col_ad, col_ad] * s2p), n_grid=25, max_iter=100, tol=1e-6)
        twi_v = trade_twi(B[col_av], np.sqrt(cov[col_av, col_av] * s2p), n_grid=25, max_iter=100, tol=1e-6)
        out[i] = twi_d - twi_v
    return out


def run_gls_swap_perms(
    y: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    Z_d: np.ndarray,
    Z_v: np.ndarray,
    thetas: np.ndarray,
    meta,
    zd: str,
    zv: str,
    col_d: int,
    col_v: int,
    obs_diff: float,
    n_perm: int = 1000,
) -> tuple[float, float, float]:
    """Run n_perm within-donor dorsal/ventral age-interaction swaps using sample-weighted REML GLS covariance."""
    t1_med = float(np.clip(np.median(thetas[:, 0]), 1e-4, 20.0))
    t2_med = float(np.clip(np.median(thetas[:, 1]), 1e-4, 20.0))
    N = X.shape[0]
    p = X.shape[1]
    w_bar = np.median(w, axis=1)
    w_bar = w_bar / float(np.mean(w_bar))
    V = np.diag(1.0 / np.maximum(w_bar, 1e-4)) + t1_med * (Z_d @ Z_d.T) + t2_med * (Z_v @ Z_v.T)
    L = linalg.cholesky(V, lower=True)
    L_inv = linalg.solve_triangular(L, np.eye(N, dtype=np.float64), lower=True)
    yw = L_inv @ y
    Xw = L_inv @ X
    XtViX = Xw.T @ Xw
    XtViX[np.diag_indices(p)] += 1e-9
    XtViX_inv = linalg.inv(XtViX)
    df_r = float(N - np.linalg.matrix_rank(X))

    # Observed weighted-GLS delta for apples-to-apples comparison
    B0 = XtViX_inv @ (Xw.T @ yw)
    r0 = yw - Xw @ B0
    s20 = np.sum(r0 ** 2, axis=0) / df_r
    s2p0, _, _ = squeeze_var(s20, df_r)
    obs_gls = trade_twi(
        B0[col_d], np.sqrt(XtViX_inv[col_d, col_d] * s2p0), n_grid=25, max_iter=100, tol=1e-6
    ) - trade_twi(
        B0[col_v], np.sqrt(XtViX_inv[col_v, col_v] * s2p0), n_grid=25, max_iter=100, tol=1e-6
    )

    donors_u = sorted(meta["donor_id"].unique())
    idx_d = np.array([meta.index[(meta["donor_id"] == d) & (meta["zone_str"] == zd)].values[0] for d in donors_u])
    idx_v = np.array([meta.index[(meta["donor_id"] == d) & (meta["zone_str"] == zv)].values[0] for d in donors_u])

    n_w = _n_workers(12)
    seed_chunks = [sc for sc in np.array_split(np.arange(10000, 10000 + n_perm), max(1, n_w)) if len(sc) > 0]
    tasks = [(sc, yw, X, L_inv, df_r, col_d, col_v, idx_d, idx_v) for sc in seed_chunks]
    if n_w > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
            diffs = np.concatenate(list(ex.map(_gls_swap_worker, tasks)))
    else:
        diffs = np.concatenate([_gls_swap_worker(t) for t in tasks])

    p_gls = float((1 + np.sum(np.abs(diffs) >= abs(obs_gls))) / (1 + n_perm))
    p_reml = float((1 + np.sum(np.abs(diffs) >= abs(obs_diff))) / (1 + n_perm))
    return p_gls, p_reml, float(diffs.std())


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig7cd")

    celltype_specs = [
        ("D1 Matrix", "STR_D1_Matrix_SPN_filtered.h5ad", "merge_step_6", "1", "4"),
        ("D2 Matrix", "STR_D2_Matrix_SPN_filtered.h5ad", "zone", "1", "4"),
        ("D1 Striosome", "STR_D1_Striosome_SPN_filtered.h5ad", "zone", "D", "V"),
        ("D2 Striosome", "STR_D2_Striosome_SPN_filtered.h5ad", "merge_step_4", "1", "4"),
        ("Astrocyte", "Astrocyte_filtered.h5ad", "zone", "D", "V"),
    ]

    twi_records = []
    d1_deg_data = None
    astro_deg_data = None
    aging_cohort_donors: set[str] | None = None

    for label, fn, zcol, zd, zv in celltype_specs:
        pb, dz_m, d_m, gnames, info = stream_population_pseudobulk(data_dir / fn, zone_col=zcol)
        # Fit dream REML LMM on the unified n=131 aging cohort (donor-averaged pct_intronic & pct_mt,
        # per-sample frac_contamination & log10(total UMI), CPM >= 1.0 in >= 10% samples).
        counts_f, genes_f, meta, zones, X, age_idx, Z_d, Z_v = _build_fig7c_design(
            pb, dz_m, d_m, gnames, donor_subset=aging_cohort_donors
        )
        if label == "D1 Matrix":
            aging_cohort_donors = set(meta["donor_id"].unique())
        y, w, _ = voom_logcpm_and_weights(counts_f, X)
        res = fit_dream_reml(y, w, X, Z_d, Z_v, age_idx)

        jd, jv = zones.index(zd), zones.index(zv)
        twi_d = trade_twi(res["betas"][:, jd], res["se_mod"][:, jd], n_grid=30, max_iter=200, tol=1e-7)
        twi_v = trade_twi(res["betas"][:, jv], res["se_mod"][:, jv], n_grid=30, max_iter=200, tol=1e-7)
        delta_twi = twi_d - twi_v

        p_gls, p_reml, null_sd = run_gls_swap_perms(
            y, w, X, Z_d, Z_v, res["thetas"], meta, zd, zv, age_idx[jd], age_idx[jv], delta_twi, n_perm=1000
        )
        twi_records.append(
            {
                "cell_type": label,
                "n_donors": int(meta["donor_id"].nunique()),
                "n_genes": int(len(genes_f)),
                "dorsal_zone": zd,
                "ventral_zone": zv,
                "twi_dorsal": round(twi_d, 6),
                "twi_ventral": round(twi_v, 6),
                "delta_twi": round(delta_twi, 6),
                "perm_p_gls": round(p_gls, 5),
                "perm_p_reml": round(p_reml, 5),
                "perm_null_sd": round(null_sd, 6),
                "sig_star": bool(p_reml < 0.002 and delta_twi > 0),
                "transform_mode": info["transform_mode"],
            }
        )

        if label in ("D1 Matrix", "Astrocyte"):
            # Panel 7D (unchanged): mixed-residual voomWithDreamWeights + per-(donor,zone) QC + CPM >= 0.5
            c_7d, _, _, zones_7d, X_7d, age_7d, Zd_7d, Zv_7d = build_dream_design(
                pb, dz_m, d_m, gnames, use_dz_tech=True, min_cpm=0.5, min_prop=0.10
            )
            y_7d, w_7d, _ = voom_dream_weights(c_7d, X_7d, Zd_7d, Zv_7d)
            res_7d = fit_dream_reml(y_7d, w_7d, X_7d, Zd_7d, Zv_7d, age_7d)
            zone_order = ["1", "2", "3", "4", "5", "6"] if label == "D1 Matrix" else ["D", "C", "V", "P"]
            z_ord_idx = [zones_7d.index(z) for z in zone_order]
            betas_ord = res_7d["betas"][:, z_ord_idx]
            mean_lfc = betas_ord.mean(axis=1)
            min_padj = res_7d["padj"].min(axis=1)
            deg_mask = (min_padj < 0.01) & (np.abs(mean_lfc) > 0.1)
            up_mask = deg_mask & (mean_lfc > 0)
            dn_mask = deg_mask & (mean_lfc < 0)
            payload = {
                "zones": zone_order,
                "betas_up": betas_ord[up_mask],
                "betas_dn": betas_ord[dn_mask],
                "betas_all": betas_ord[deg_mask],
                "n_total": int(deg_mask.sum()),
                "n_up": int(up_mask.sum()),
                "n_down": int(dn_mask.sum()),
            }
            if label == "D1 Matrix":
                d1_deg_data = payload
            else:
                astro_deg_data = payload

    # -----------------------------------------------------------------------
    # Plot Figure 7C (left) + Figure 7D (middle: D1 Matrix, right: Astrocyte)
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12.2, 4.1))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.22, left=0.11, right=0.985, top=0.93, bottom=0.15
    )

    # Panel C: Paired horizontal dot plot
    ax_c = fig.add_subplot(gs[0])
    y_pos = np.arange(len(twi_records))[::-1]
    red_c = "#E32636"
    blue_c = "#2B7BBA"

    for yi, rec in zip(y_pos, twi_records):
        ax_c.scatter(rec["twi_ventral"], yi, color=blue_c, s=38, zorder=4)
        ax_c.scatter(rec["twi_dorsal"], yi, color=red_c, s=38, zorder=4)
        if rec["sig_star"]:
            ax_c.text(rec["twi_dorsal"] + 0.00007, yi, "*", fontsize=14, fontweight="bold", va="center", ha="left")

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([r["cell_type"] for r in twi_records], fontsize=10)
    ax_c.set_ylim(-1.15, len(twi_records) - 0.45)
    xmax_c = max(0.00255, max(r["twi_dorsal"] for r in twi_records) + 0.00032)
    ax_c.set_xlim(0.0, xmax_c)
    ax_c.set_xticks([0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025])
    ax_c.set_xticklabels(["0", "", "0.001", "", "0.002", ""])
    ax_c.xaxis.grid(True, color="#E2E2E2", lw=0.7, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.set_xlabel("Transcriptome-Wide Impact (TWI)", fontsize=10.5)
    ax_c.scatter([], [], color=red_c, s=28, label="Zone 1 / D")
    ax_c.scatter([], [], color=blue_c, s=28, label="Zone 4 / V")
    ax_c.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.01),
        frameon=False,
        fontsize=9.3,
        handletextpad=0.25,
        labelspacing=0.22,
        borderaxespad=0.15,
    )

    # Panel D: D1 Matrix & Astrocyte aging logFC spaghetti plots
    for sub_i, (ax_idx, data_d, xlabel, ylims) in enumerate(
        [
            (1, d1_deg_data, "D1 Matrix zone", (-0.82, 0.72)),
            (2, astro_deg_data, "Astrocyte zone", (-0.62, 0.94)),
        ]
    ):
        ax = fig.add_subplot(gs[ax_idx])
        for sp_name in ("top", "right", "bottom", "left"):
            ax.spines[sp_name].set_visible(True)
            ax.spines[sp_name].set_color("#888888")
            ax.spines[sp_name].set_linewidth(0.7)
        xs = np.arange(len(data_d["zones"]))
        ax.axhline(0.0, color="#CCCCCC", lw=0.8, zorder=1)

        if len(data_d["betas_up"]) > 0:
            ax.plot(xs, data_d["betas_up"].T, color="#F27979", alpha=0.09, lw=0.55, zorder=2, rasterized=True)
            ax.plot(
                xs,
                data_d["betas_up"].mean(axis=0),
                color="#E32636",
                lw=1.7,
                zorder=5,
                label=f"Mean upregulated (n={data_d['n_up']})",
            )
        if len(data_d["betas_dn"]) > 0:
            ax.plot(xs, data_d["betas_dn"].T, color="#6B8FD4", alpha=0.09, lw=0.55, zorder=2, rasterized=True)
            ax.plot(
                xs,
                data_d["betas_dn"].mean(axis=0),
                color="#23489E",
                lw=1.7,
                zorder=5,
                label=f"Mean downregulated (n={data_d['n_down']})",
            )
        if len(data_d["betas_all"]) > 0:
            ax.plot(
                xs,
                np.median(data_d["betas_all"], axis=0),
                color="black",
                ls="--",
                lw=1.1,
                zorder=6,
                label="Median",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(data_d["zones"], fontsize=10)
        ax.set_xlim(-0.2, len(xs) - 0.8)
        ax.set_ylim(*ylims)
        ax.set_xlabel(xlabel, fontsize=10.5)
        if sub_i == 0:
            ax.set_ylabel("Aging per decade logFC", fontsize=10.5)
        ax.legend(loc="upper left", frameon=False, fontsize=9.2, handlelength=1.2, handletextpad=0.35, labelspacing=0.22)

    fig.text(0.012, 0.96, "C", fontsize=15, fontweight="bold", va="top")
    fig.text(0.39, 0.96, "D", fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig7cd.png", dpi=250)
    plt.close(fig)

    d1_rec = next(r for r in twi_records if r["cell_type"] == "D1 Matrix")
    d2_rec = next(r for r in twi_records if r["cell_type"] == "D2 Matrix")
    d1s_rec = next(r for r in twi_records if r["cell_type"] == "D1 Striosome")
    d2s_rec = next(r for r in twi_records if r["cell_type"] == "D2 Striosome")
    ast_rec = next(r for r in twi_records if r["cell_type"] == "Astrocyte")
    metrics = {
        "twi_by_celltype": twi_records,
        "d1_matrix_twi_z1": d1_rec["twi_dorsal"],
        "d1_matrix_twi_z4": d1_rec["twi_ventral"],
        "d1_matrix_dorsal_gt_ventral": bool(d1_rec["twi_dorsal"] > d1_rec["twi_ventral"]),
        "d1_matrix_swap_p": d1_rec["perm_p_reml"],
        "d2_matrix_twi_z1": d2_rec["twi_dorsal"],
        "d2_matrix_twi_z4": d2_rec["twi_ventral"],
        "d2_matrix_dorsal_gt_ventral": bool(d2_rec["twi_dorsal"] > d2_rec["twi_ventral"]),
        "d2_matrix_swap_p": d2_rec["perm_p_reml"],
        "d1_striosome_twi_d": d1s_rec["twi_dorsal"],
        "d1_striosome_twi_v": d1s_rec["twi_ventral"],
        "d1_striosome_swap_p": d1s_rec["perm_p_reml"],
        "d2_striosome_twi_d": d2s_rec["twi_dorsal"],
        "d2_striosome_twi_v": d2s_rec["twi_ventral"],
        "d2_striosome_swap_p": d2s_rec["perm_p_reml"],
        "astrocyte_twi_d": ast_rec["twi_dorsal"],
        "astrocyte_twi_v": ast_rec["twi_ventral"],
        "astrocyte_dorsal_gt_ventral": bool(ast_rec["twi_dorsal"] > ast_rec["twi_ventral"]),
        "astrocyte_swap_p": ast_rec["perm_p_reml"],
        "three_major_celltypes_starred": bool(d1_rec["sig_star"] and d2_rec["sig_star"] and ast_rec["sig_star"]),
        "d1_striosome_not_starred": bool(not d1s_rec["sig_star"]),
        "d1_matrix_deg_total": d1_deg_data["n_total"],
        "d1_matrix_deg_up": d1_deg_data["n_up"],
        "d1_matrix_deg_down": d1_deg_data["n_down"],
        "d1_matrix_pct_down": round(100.0 * d1_deg_data["n_down"] / max(1, d1_deg_data["n_total"]), 1),
        "astrocyte_deg_total": astro_deg_data["n_total"],
        "astrocyte_deg_up": astro_deg_data["n_up"],
        "astrocyte_deg_down": astro_deg_data["n_down"],
        "astrocyte_pct_up": round(100.0 * astro_deg_data["n_up"] / max(1, astro_deg_data["n_total"]), 1),
        "astrocyte_majority_up": bool(astro_deg_data["n_up"] > astro_deg_data["n_down"]),
        "d1_matrix_z4_lowest_abs_mean_dn": bool(
            abs(float(d1_deg_data["betas_dn"].mean(axis=0)[3]))
            == min(abs(float(v)) for v in d1_deg_data["betas_dn"].mean(axis=0))
        ),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
