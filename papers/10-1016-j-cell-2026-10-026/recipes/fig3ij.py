# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 3I-3J: Age-associated decline of OPC subcluster 0 (CaH) and subcluster 1 (ic)."""

from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _opc_glmm import (  # noqa: E402
    REGION_ORDER,
    build_region_design,
    fit_betabinomial_glmm_laplace,
    get_data_dir,
    get_out_dir,
    load_core_opc_tables,
    predict_population_curve,
    save_metrics,
    setup_pub_style,
)


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3ij")

    sample_df, donor_df = load_core_opc_tables(data_dir)

    # Fit global >= 1 beta-binomial GLMMs matching Table S5 rows 44 (OPC_0) & 46 (OPC_1)
    def fit_subcluster(col_k: str) -> tuple[dict, float, float, float, float]:
        sub_s = sample_df[sample_df[col_k] >= 1].reset_index(drop=True)
        X, col_names = build_region_design(sub_s, regions=REGION_ORDER)
        fit = fit_betabinomial_glmm_laplace(
            k=sub_s[col_k].to_numpy(),
            n=sub_s["n_total"].to_numpy(),
            X=X,
            group_ids=[
                sub_s["donor_internal_id"].astype(str).to_numpy(),
                sub_s["village"].astype(str).to_numpy(),
            ],
            col_names=col_names,
        )
        ai = col_names.index("age_decades")
        b_age = float(fit["beta"][ai])
        se_age = float(fit["se"][ai])
        p_age = float(fit["p"][ai])
        or_age = float(np.exp(b_age))
        return fit, b_age, se_age, p_age, or_age

    fit0, b0, se0, p0, or0 = fit_subcluster("n_opc0")
    fit1, b1, se1, p1, or1 = fit_subcluster("n_opc1")

    # Plotted scatter samples match the n = 397 subclustered subset (OPC_0 >= 10 & OPC_1 >= 10)
    sub_397 = donor_df[(donor_df["n_opc0"] >= 10) & (donor_df["n_opc1"] >= 10)].copy()
    df_cah = sub_397[sub_397["region"] == "CaH"].sort_values(["age", "donor_internal_id"])
    df_ic = sub_397[sub_397["region"] == "ic"].sort_values(["age", "donor_internal_id"])

    n_cah = int(len(df_cah))
    rho_cah = float(stats.spearmanr(df_cah["age"], df_cah["opc0_frac"]).statistic)
    n_ic = int(len(df_ic))
    rho_ic = float(stats.spearmanr(df_ic["age"], df_ic["opc1_frac"]).statistic)

    metrics = {
        "opc0_cah_n": n_cah,
        "opc0_cah_rho": round(rho_cah, 4),
        "opc0_age_glmm_beta_per_decade": round(b0, 6),
        "opc0_age_glmm_se": round(se0, 6),
        "opc0_age_glmm_or_per_decade": round(or0, 6),
        "opc0_age_glmm_or_ci_low": round(float(np.exp(b0 - 1.96 * se0)), 6),
        "opc0_age_glmm_or_ci_high": round(float(np.exp(b0 + 1.96 * se0)), 6),
        "opc0_age_glmm_p_raw": p0,
        "opc0_age_padj_reported_bonf54": float(min(1.0, p0 * 54.0)),
        "opc0_glmm_n_samples": int((sample_df["n_opc0"] >= 1).sum()),
        "opc1_ic_n": n_ic,
        "opc1_ic_rho": round(rho_ic, 4),
        "opc1_age_glmm_beta_per_decade": round(b1, 6),
        "opc1_age_glmm_se": round(se1, 6),
        "opc1_age_glmm_or_per_decade": round(or1, 6),
        "opc1_age_glmm_or_ci_low": round(float(np.exp(b1 - 1.96 * se1)), 6),
        "opc1_age_glmm_or_ci_high": round(float(np.exp(b1 + 1.96 * se1)), 6),
        "opc1_age_glmm_p_raw": p1,
        "opc1_age_padj_reported_bonf54": float(min(1.0, p1 * 54.0)),
        "opc1_glmm_n_samples": int((sample_df["n_opc1"] >= 1).sum()),
    }

    # Render side-by-side Figure 3I & 3J matching published aspect 2.10
    fig, (ax_i, ax_j) = plt.subplots(1, 2, figsize=(8.6, 4.1))
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.135, top=0.865, wspace=0.38)

    panel_specs = [
        (ax_i, "I", df_cah, "opc0_frac", fit0, "CaH", "OPC sub-cluster 0 abundance\n(CaH)", [0.02, 0.04, 0.06, 0.08], (0.010, 0.082), rho_cah, n_cah),
        (ax_j, "J", df_ic, "opc1_frac", fit1, "ic", "OPC sub-cluster 1 abundance\n(ic)", [0.02, 0.04, 0.06], (0.006, 0.068), rho_ic, n_ic),
    ]

    for ax, _, df_p, ycol, fit_p, reg, ylabel, yticks, ylim, rho_p, n_p in panel_specs:
        ages = df_p["age"].to_numpy(dtype=np.float64)
        ys = df_p[ycol].to_numpy(dtype=np.float64)
        age_grid = np.linspace(27.0, 89.0, 120)
        mu, lo, hi = predict_population_curve(fit_p, region=reg, age_grid_years=age_grid, sex_m=1.0)

        ax.set_facecolor("white")
        ax.grid(True, which="major", color="#EBEBEB", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        ax.fill_between(age_grid, lo, hi, color="#9E9E9E", alpha=0.35, linewidth=0, zorder=2)
        ax.plot(age_grid, mu, color="#0000EE", linewidth=1.65, zorder=3)
        ax.scatter(ages, ys, s=13.5, color="#111111", edgecolors="none", zorder=4)

        ax.text(
            0.025,
            0.96,
            f"\u03c1 = {rho_p:.2f}, n = {n_p}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.4,
            color="#111111",
        )

        ax.set_xlim(23.5, 93.5)
        ax.set_xticks([40, 60, 80])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{t:.2f}" for t in yticks])
        ax.set_xlabel("age", fontsize=10.8, labelpad=4)
        ax.set_ylabel(ylabel, fontsize=10.5, labelpad=5)

        for sp in ax.spines.values():
            sp.set_edgecolor("#4D4D4D")
            sp.set_linewidth(0.7)
        ax.tick_params(colors="#333333", labelsize=9.0)

    fig.text(0.015, 0.965, "I", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.515, 0.965, "J", fontsize=15, fontweight="bold", ha="left", va="top")

    fig.savefig(out_dir / "fig3ij.png", dpi=300)
    fig.savefig(out_dir / "fig3ij.pdf")
    plt.close(fig)
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
