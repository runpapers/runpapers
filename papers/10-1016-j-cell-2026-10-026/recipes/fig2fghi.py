# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figures 2F-2I (neuronal ratio scatters and TAC3-PLPP4 age decline GLMM)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats

from _ctp_common import (
    D1_SPEC,
    D2_SPEC,
    STRIATAL_REGIONS,
    bh_adjust,
    configure_matplotlib,
    core_ctp_filter,
    fit_betabinomial_glmm_laplace,
    format_r_p,
    format_r_rho,
    get_dirs,
    load_h5ad_obs,
    predict_glmm_response,
    read_table_s4,
    read_table_s5,
    save_outputs,
    style_theme_bw,
)


def _match_s4_ratio_row(s4: pd.DataFrame, token: str) -> int:
    m = (
        s4["Cell type 1"].astype(str).str.contains(token, case=False, regex=False)
        & s4["Cell type 2"].astype(str).str.contains(token, case=False, regex=False)
        & (
            ((s4["Region 1"].astype(str) == "CaH") & (s4["Region 2"].astype(str) == "Pu"))
            | ((s4["Region 1"].astype(str) == "Pu") & (s4["Region 2"].astype(str) == "CaH"))
        )
    )
    idxs = s4.index[m].tolist()
    if len(idxs) != 1:
        raise ValueError(f"Expected 1 Table S4 row matching {token} CaH-Pu, got {len(idxs)}")
    return int(idxs[0])


def _plot_ratio_scatter(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    metric_label: str,
    rho: float,
    padj: float,
) -> None:
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    pad = 0.05 * (hi - lo) if hi > lo else 0.01
    lim_lo = lo - pad
    lim_hi = hi + pad

    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#bdbdbd", linewidth=1.1, zorder=1)
    ax.scatter(x, y, s=11, color="#000000", edgecolors="none", zorder=2)

    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.minorticks_on()
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", labelsize=8.5, length=3.0, width=0.7)
    style_theme_bw(ax, grid_x=True, grid_y=True)

    ax.set_xlabel(f"{metric_label}\n(CaH)", fontsize=10.0, labelpad=4)
    ax.set_ylabel(f"{metric_label}\n(Pu)", fontsize=10.0, labelpad=4)

    ann = f"{format_r_rho(rho)}, {format_r_p(padj)}"
    ax.text(
        0.04,
        0.94,
        ann,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color="#000000",
        zorder=4,
    )


def _add_facet_strip(fig: plt.Figure, ax: plt.Axes, title: str) -> None:
    pos = ax.get_position()
    strip_h = 0.085
    strip_ax = fig.add_axes([pos.x0, pos.y1, pos.width, strip_h])
    strip_ax.set_facecolor("#d9d9d9")
    strip_ax.set_xticks([])
    strip_ax.set_yticks([])
    for sp in strip_ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#333333")
        sp.set_linewidth(0.8)
    strip_ax.text(
        0.5,
        0.5,
        title,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#111111",
        transform=strip_ax.transAxes,
    )


def main() -> None:
    data_dir, out_dir, _seed = get_dirs()
    configure_matplotlib()

    df_raw = load_h5ad_obs(
        data_dir,
        columns=[
            "donor_internal_id",
            "age",
            "sex",
            "village",
            "single_cell_assay",
            "brain_region_abbreviation",
            "annotation_class",
            "annotation_sub_class",
            "annotation_most_specific",
            "metadata_exclusion_donor",
            "ctp_outlier_donor",
            "ctp_outlier_sample",
        ],
        regions=STRIATAL_REGIONS,
    )

    # Core CTP samples (all nuclei for 2I all-SPN GLMM; annotation_most_specific != NA for 2F-2H).
    core_all = core_ctp_filter(df_raw, drop_na_most_specific=False)
    core_all = core_all.loc[core_all["region"].isin(STRIATAL_REGIONS)].copy()
    core_no_na = core_all.loc[core_all["annotation_most_specific"] != "NA"].copy()

    # --- Panels 2F, 2G, 2H (CaH vs Pu, n = 98 shared donors) ---
    grp_dr = ["donor_internal_id", "region"]
    cnt_spec = core_no_na.groupby(grp_dr + ["annotation_most_specific"], observed=True).size().unstack(fill_value=0)
    cnt_sub = core_no_na.groupby(grp_dr + ["annotation_sub_class"], observed=True).size().unstack(fill_value=0)

    d1 = cnt_spec[list(D1_SPEC)].sum(axis=1)
    d2 = cnt_spec[list(D2_SPEC)].sum(axis=1)
    d1d2_ms = d1 + d2

    ratios_df = cnt_spec.index.to_frame(index=False)
    ratios_df["d1_d2"] = (d1 / d2).to_numpy()
    ratios_df["pthlh_spn"] = (cnt_sub["FS_PTHLH-PVALB_GABA"] / d1d2_ms).to_numpy()
    ratios_df["tac3_spn"] = (cnt_sub["TAC3-PLPP4_GABA"] / d1d2_ms).to_numpy()

    s4 = read_table_s4(data_dir)
    raw_p_s4 = s4["p-value"].to_numpy(dtype=np.float64).copy()

    scatter_specs = [
        ("d1_d2", "D1 / D2 SPN ratio", "D1_D2"),
        ("pthlh_spn", "FS PTHLH-PVALB / SPN ratio", "PTHLH-PVALB"),
        ("tac3_spn", "TAC3-PLPP4 / SPN ratio", "TAC3-PLPP4"),
    ]
    scatter_res: dict[str, dict] = {}
    s4_indices: dict[str, int] = {}

    for key, label, token in scatter_specs:
        w = ratios_df.pivot(index="donor_internal_id", columns="region", values=key)
        pair = w[["CaH", "Pu"]].dropna()
        x = pair["CaH"].to_numpy(dtype=np.float64)
        y = pair["Pu"].to_numpy(dtype=np.float64)
        rho, p_raw = stats.spearmanr(x, y)
        idx = _match_s4_ratio_row(s4, token)
        raw_p_s4[idx] = float(p_raw)
        s4_indices[key] = idx
        scatter_res[key] = {"x": x, "y": y, "n": int(len(pair)), "rho": float(rho), "label": label}

    padj_s4 = bh_adjust(raw_p_s4)
    for key, idx in s4_indices.items():
        scatter_res[key]["padj"] = float(padj_s4[idx])

    # --- Panel 2I: TAC3-PLPP4_GABA vs age (Beta-Binomial GLMM across CaH, Pu, NAC) ---
    # Denominator per Table S5 row 34: TAC3-PLPP4_GABA & all SPN (LGE_GABA),
    # modeled at the per-reaction (donor x region x village x assay) unit.
    grp_dvr = ["donor_internal_id", "region", "village", "single_cell_assay"]
    meta = (
        core_all.groupby(grp_dvr, observed=True)
        .agg(age=("age", "first"), sex=("sex", "first"))
        .reset_index()
    )
    cnt_sub_dvr = core_all.groupby(grp_dvr + ["annotation_sub_class"], observed=True).size().unstack(fill_value=0)
    cnt_cls_dvr = core_all.groupby(grp_dvr + ["annotation_class"], observed=True).size().unstack(fill_value=0)
    meta = meta.set_index(grp_dvr)
    meta["n_tac3"] = cnt_sub_dvr["TAC3-PLPP4_GABA"].reindex(meta.index, fill_value=0)
    meta["n_spn"] = cnt_cls_dvr["LGE_GABA"].reindex(meta.index, fill_value=0)
    meta = meta.reset_index()

    meta["age_dec"] = meta["age"].astype(float) / 10.0
    # PLINK sex coding: 1 = Male, 2 = Female
    meta["sex_m"] = (meta["sex"].astype(int) == 1).astype(float)
    meta["reg_nac"] = (meta["region"] == "NAC").astype(float)
    meta["reg_pu"] = (meta["region"] == "Pu").astype(float)

    X = np.column_stack(
        [
            np.ones(len(meta), dtype=np.float64),
            meta["age_dec"].to_numpy(dtype=np.float64),
            meta["sex_m"].to_numpy(dtype=np.float64),
            meta["reg_nac"].to_numpy(dtype=np.float64),
            meta["reg_pu"].to_numpy(dtype=np.float64),
        ]
    )
    k_vec = meta["n_tac3"].to_numpy(dtype=np.float64)
    n_vec = (meta["n_tac3"] + meta["n_spn"]).to_numpy(dtype=np.float64)
    donor_codes = pd.Categorical(meta["donor_internal_id"]).codes
    village_codes = pd.Categorical(meta["village"]).codes

    glmm = fit_betabinomial_glmm_laplace(k=k_vec, n=n_vec, X=X, group_ids=[donor_codes, village_codes])
    beta = glmm["beta"]
    cov_beta = glmm["cov_beta"]
    age_beta = float(beta[1])
    age_se = float(glmm["se"][1])
    age_p_raw = float(glmm["p"][1])
    age_or = float(np.exp(age_beta))

    # Compute Table S5 54-test adjustments (Bonferroni-54 as printed vs true BH-54).
    s5 = read_table_s5(data_dir)
    s5_p_vec = s5["p-value"].to_numpy(dtype=np.float64).copy()
    tac3_s5_mask = (
        (s5["Cell type"].astype(str) == "TAC3-PLPP4_GABA")
        & (s5["Covariate"].astype(str).str.contains("age", case=False))
    )
    tac3_s5_idx = int(s5.index[tac3_s5_mask][0])
    s5_p_vec[tac3_s5_idx] = age_p_raw
    padj_bonf54 = float(min(1.0, 54.0 * age_p_raw))
    padj_true_bh54 = float(bh_adjust(s5_p_vec)[tac3_s5_idx])
    s5_reported_bonf54 = float(s5.loc[tac3_s5_idx, "p-value adjusted"])

    # emmeans-style marginal decline from age 30 to age 80 averaged across 3 regions x 2 sexes.
    def _emmeans_prob(age_yr: float) -> float:
        etas = [
            beta[0] + beta[1] * (age_yr / 10.0) + beta[2] * sv + beta[3] * rn + beta[4] * rp
            for rn, rp in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
            for sv in (0.0, 1.0)
        ]
        # R emmeans averages on the link scale then back-transforms (type="response").
        return float(special.expit(np.mean(etas)))

    em_p30 = _emmeans_prob(30.0)
    em_p80 = _emmeans_prob(80.0)
    pct_decline_30_80 = 100.0 * (em_p30 - em_p80) / em_p30

    # CaH donor-level points for panel 2I scatter (n = 131).
    cah_dr = (
        core_all.loc[core_all["region"] == "CaH"]
        .groupby("donor_internal_id", observed=True)
        .agg(age=("age", "first"))
        .reset_index()
    )
    cah_sub_cnt = (
        core_all.loc[core_all["region"] == "CaH"]
        .groupby(["donor_internal_id", "annotation_sub_class"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    cah_cls_cnt = (
        core_all.loc[core_all["region"] == "CaH"]
        .groupby(["donor_internal_id", "annotation_class"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    cah_dr = cah_dr.set_index("donor_internal_id")
    cah_dr["n_tac3"] = cah_sub_cnt["TAC3-PLPP4_GABA"].reindex(cah_dr.index, fill_value=0)
    cah_dr["n_spn"] = cah_cls_cnt["LGE_GABA"].reindex(cah_dr.index, fill_value=0)
    cah_dr["frac"] = cah_dr["n_tac3"] / (cah_dr["n_tac3"] + cah_dr["n_spn"])
    cah_dr = cah_dr.reset_index()

    cah_ages = cah_dr["age"].to_numpy(dtype=np.float64)
    cah_fracs = cah_dr["frac"].to_numpy(dtype=np.float64)
    cah_rho, cah_p = stats.spearmanr(cah_ages, cah_fracs)

    # Prediction curve for CaH holding sex at mode (Male = 1) per predictions_from_beta_binomial_glmm.R.
    sex_mode = float(meta["sex_m"].mode().iloc[0])
    age_grid = np.linspace(float(cah_ages.min()), float(cah_ages.max()), 100)
    X_pred = np.column_stack(
        [
            np.ones_like(age_grid),
            age_grid / 10.0,
            np.full_like(age_grid, sex_mode),
            np.zeros_like(age_grid),
            np.zeros_like(age_grid),
        ]
    )
    mu_fit, _se_mu, ci_lo, ci_hi = predict_glmm_response(beta, cov_beta, X_pred)

    # --- Render 1x4 composite Figures 2F-2I ---
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.65))
    for col_i, (key, _label, _tok) in enumerate(scatter_specs):
        info = scatter_res[key]
        _plot_ratio_scatter(
            axes[col_i],
            info["x"],
            info["y"],
            info["label"],
            info["rho"],
            info["padj"],
        )

    ax_i = axes[3]
    ax_i.fill_between(age_grid, ci_lo, ci_hi, color="#888888", alpha=0.25, edgecolor="none", zorder=1)
    ax_i.plot(age_grid, mu_fit, color="#0000ff", linewidth=1.8, zorder=2)
    ax_i.scatter(cah_ages, cah_fracs, s=11, color="#000000", edgecolors="none", zorder=3)

    ax_i.set_xlim(24.0, 93.0)
    ax_i.set_xticks([40, 60, 80])
    ax_i.set_ylim(0.014, 0.079)
    ax_i.set_yticks([0.02, 0.04, 0.06])
    ax_i.minorticks_on()
    ax_i.tick_params(which="minor", length=0)
    ax_i.tick_params(which="major", labelsize=8.5, length=3.0, width=0.7)
    style_theme_bw(ax_i, grid_x=True, grid_y=True)
    ax_i.set_xlabel("age", fontsize=10.5, labelpad=4)
    ax_i.set_ylabel("TAC3-PLPP4_GABA abundance", fontsize=10.0, labelpad=4)
    ax_i.text(
        0.04,
        0.96,
        f"\u03c1 = {cah_rho:.2f}, n = {len(cah_dr)}",
        transform=ax_i.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        color="#000000",
        zorder=4,
    )

    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.19, wspace=0.36)
    _add_facet_strip(fig, ax_i, "CaH")

    # Panel letters F, G, H, I aligned cleanly above each panel.
    for letter, ax in zip(("F", "G", "H", "I"), axes):
        pos = ax.get_position()
        fig.text(pos.x0 - 0.045, 0.97, letter, fontsize=17, fontweight="bold", ha="left", va="top")

    metrics = {
        "n_paired_cah_pu": scatter_res["d1_d2"]["n"],
        "d1_d2_cah_pu_rho": round(scatter_res["d1_d2"]["rho"], 6),
        "d1_d2_cah_pu_padj": float(f"{scatter_res['d1_d2']['padj']:.4e}"),
        "pthlh_spn_cah_pu_rho": round(scatter_res["pthlh_spn"]["rho"], 6),
        "pthlh_spn_cah_pu_padj": float(f"{scatter_res['pthlh_spn']['padj']:.4e}"),
        "tac3_spn_cah_pu_rho": round(scatter_res["tac3_spn"]["rho"], 6),
        "tac3_spn_cah_pu_padj": float(f"{scatter_res['tac3_spn']['padj']:.4e}"),
        "tac3_age_cah_n": int(len(cah_dr)),
        "tac3_age_cah_spearman_rho": round(float(cah_rho), 4),
        "tac3_age_cah_spearman_p": float(f"{float(cah_p):.4e}"),
        "tac3_age_glmm_n_samples": int(len(meta)),
        "tac3_age_glmm_beta_per_decade": round(age_beta, 5),
        "tac3_age_glmm_se_per_decade": round(age_se, 5),
        "tac3_age_glmm_or_per_decade": round(age_or, 5),
        "tac3_age_glmm_raw_p": float(f"{age_p_raw:.4e}"),
        "tac3_age_emmeans_p30": round(em_p30, 5),
        "tac3_age_emmeans_p80": round(em_p80, 5),
        "tac3_age_pct_decline_30_to_80": round(pct_decline_30_80, 2),
        "tac3_age_padj_reported_bonf54": float(f"{padj_bonf54:.4e}"),
        "tac3_age_padj_true_bh54": float(f"{padj_true_bh54:.4e}"),
    }

    save_outputs(fig, out_dir, "fig2fghi", metrics)


if __name__ == "__main__":
    main()
