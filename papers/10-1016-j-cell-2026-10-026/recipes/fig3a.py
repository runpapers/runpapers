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
"""Figure 3A: Age-associated decline of OPC abundance across five adult human brain regions."""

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
    compute_emmeans_pct_decline,
    fit_betabinomial_glmm_laplace,
    get_data_dir,
    get_out_dir,
    load_core_opc_tables,
    predict_population_curve,
    save_metrics,
    setup_pub_style,
)

# Per-facet y-axis ticks matching published Figure 3A (sharey=False)
FACET_YTICKS: dict[str, list[float]] = {
    "CaH": [0.025, 0.050, 0.075, 0.100],
    "Pu": [0.05, 0.10],
    "NAC": [0.05, 0.10],
    "ic": [0.025, 0.050, 0.075, 0.100],
    "DFC": [0.02, 0.04, 0.06, 0.08],
}


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3a")

    sample_df, donor_df = load_core_opc_tables(data_dir)

    # Fit 5-region beta-binomial GLMM: cbind(n_opc, n_other) ~ age_decades + sex_m + region + (1|donor) + (1|village)
    X, col_names = build_region_design(sample_df, regions=REGION_ORDER)
    fit = fit_betabinomial_glmm_laplace(
        k=sample_df["n_opc"].to_numpy(),
        n=sample_df["n_total"].to_numpy(),
        X=X,
        group_ids=[
            sample_df["donor_internal_id"].astype(str).to_numpy(),
            sample_df["village"].astype(str).to_numpy(),
        ],
        col_names=col_names,
    )

    age_idx = col_names.index("age_decades")
    beta_age = float(fit["beta"][age_idx])
    se_age = float(fit["se"][age_idx])
    p_age = float(fit["p"][age_idx])
    or_age = float(np.exp(beta_age))
    or_lo = float(np.exp(beta_age - 1.96 * se_age))
    or_hi = float(np.exp(beta_age + 1.96 * se_age))
    padj_bonf54 = float(min(1.0, p_age * 54.0))
    em30, em80, pct_decline = compute_emmeans_pct_decline(fit, REGION_ORDER, age_lo=30.0, age_hi=80.0)

    # Render 1x5 ggplot2-style faceted figure
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.25), sharey=False)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.165, top=0.80, wspace=0.22)

    metrics: dict[str, object] = {
        "opc_age_glmm_beta_per_decade": round(beta_age, 6),
        "opc_age_glmm_se": round(se_age, 6),
        "opc_age_glmm_or_per_decade": round(or_age, 6),
        "opc_age_glmm_or_ci_low": round(or_lo, 6),
        "opc_age_glmm_or_ci_high": round(or_hi, 6),
        "opc_age_glmm_p_raw": p_age,
        "opc_age_glmm_padj_bonf54": padj_bonf54,
        "opc_age_emmeans_30": round(em30, 5),
        "opc_age_emmeans_80": round(em80, 5),
        "opc_age_pct_decline_30_to_80": round(pct_decline, 3),
        "opc_glmm_n_samples": int(len(sample_df)),
        "opc_glmm_n_donors": int(sample_df["donor_internal_id"].nunique()),
    }

    for ax, reg in zip(axes, REGION_ORDER):
        sub = donor_df[donor_df["region"] == reg].sort_values(["age", "donor_internal_id"])
        ages = sub["age"].to_numpy(dtype=np.float64)
        fracs = sub["opc_frac"].to_numpy(dtype=np.float64)
        n_don = int(len(sub))
        rho = float(stats.spearmanr(ages, fracs).statistic)

        metrics[f"opc_{reg.lower()}_n"] = n_don
        metrics[f"opc_{reg.lower()}_rho"] = round(rho, 4)

        age_grid = np.linspace(float(ages.min()), float(ages.max()), 120)
        mu, lo, hi = predict_population_curve(fit, region=reg, age_grid_years=age_grid, sex_m=1.0)

        ax.set_facecolor("white")
        ax.grid(True, which="major", color="#EBEBEB", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

        ax.fill_between(age_grid, lo, hi, color="#9E9E9E", alpha=0.35, linewidth=0, zorder=2)
        ax.plot(age_grid, mu, color="#0000EE", linewidth=1.6, zorder=3)
        ax.scatter(ages, fracs, s=11.5, color="#111111", edgecolors="none", zorder=4)

        # Panel strip header spanning the complete facet width (ggplot2 theme_bw style)
        strip_h = 0.125
        strip = plt.Rectangle(
            (0.0, 1.0),
            1.0,
            strip_h,
            transform=ax.transAxes,
            facecolor="#D9D9D9",
            edgecolor="#4D4D4D",
            linewidth=0.7,
            clip_on=False,
            zorder=5,
        )
        ax.add_patch(strip)
        ax.text(
            0.5,
            1.0 + strip_h / 2.0,
            reg,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#1A1A1A",
            clip_on=False,
            zorder=6,
        )

        # Upper-left Spearman rho and donor count annotation
        ax.text(
            0.03,
            0.945,
            f"\u03c1 = {rho:.2f}, n = {n_don}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            color="#111111",
            zorder=7,
        )

        # Axes limits & ticks
        ax.set_xlim(23.5, 93.5)
        ax.set_xticks([40, 60, 80])
        y_max = max(float(fracs.max()), float(hi.max()))
        y_min = min(float(fracs.min()), float(lo.min()))
        pad_top = 0.16 * (y_max - y_min)
        pad_bot = 0.06 * (y_max - y_min)
        ax.set_ylim(max(0.0, y_min - pad_bot), y_max + pad_top)
        ax.set_yticks(FACET_YTICKS[reg])
        if reg in ("CaH", "ic"):
            ax.set_yticklabels([f"{t:.3f}" for t in FACET_YTICKS[reg]])
        else:
            ax.set_yticklabels([f"{t:.2f}" for t in FACET_YTICKS[reg]])

        for sp in ax.spines.values():
            sp.set_edgecolor("#4D4D4D")
            sp.set_linewidth(0.7)
        ax.tick_params(colors="#333333", labelsize=8.4)

    axes[0].set_ylabel("OPC abundance", fontsize=10.5, labelpad=6)
    axes[2].set_xlabel("age", fontsize=10.5, labelpad=5)
    fig.text(0.012, 0.945, "A", fontsize=14, fontweight="bold", ha="left", va="top")

    fig.savefig(out_dir / "fig3a.png", dpi=300)
    fig.savefig(out_dir / "fig3a.pdf")
    plt.close(fig)
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
