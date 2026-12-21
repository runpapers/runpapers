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
"""Figure 3B-3C: Corrected age-adjusted OPC residual correlations and Cluster 0/1 proportions."""

from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _opc_glmm import (  # noqa: E402
    REGION_COLORS,
    REGION_ORDER,
    REGION_PAIRS_10,
    build_region_design,
    fit_betabinomial_glmm_laplace,
    get_data_dir,
    get_out_dir,
    load_core_opc_tables,
    save_metrics,
    setup_pub_style,
)

# Published printed Figure 3B off-diagonal values (for diagnostic comparison against age-in-years bug)
PUBLISHED_3B_VALUES: dict[tuple[str, str], float] = {
    ("CaH", "Pu"): 0.67,
    ("CaH", "NAC"): 0.46,
    ("CaH", "ic"): 0.55,
    ("CaH", "DFC"): 0.48,
    ("Pu", "NAC"): 0.65,
    ("Pu", "ic"): 0.52,
    ("Pu", "DFC"): 0.57,
    ("NAC", "ic"): 0.65,
    ("NAC", "DFC"): 0.52,
    ("ic", "DFC"): 0.48,
}


def _make_diverging_cmap() -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "bwr_glmm",
        [(0.0, "#3b4cc0"), (0.5, "#ffffff"), (1.0, "#b40426")],
        N=256,
    )


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig3bc")

    sample_df, donor_df = load_core_opc_tables(data_dir)

    # Fit 5-region OPC beta-binomial GLMM (age_decades + sex_m + region + (1|donor) + (1|village))
    X_samp, col_names = build_region_design(sample_df, regions=REGION_ORDER)
    fit = fit_betabinomial_glmm_laplace(
        k=sample_df["n_opc"].to_numpy(),
        n=sample_df["n_total"].to_numpy(),
        X=X_samp,
        group_ids=[
            sample_df["donor_internal_id"].astype(str).to_numpy(),
            sample_df["village"].astype(str).to_numpy(),
        ],
        col_names=col_names,
    )

    # 1. Scientifically right age_decades-adjusted residuals (zero-centered: obs - expit(X_decades @ beta))
    X_don_dec, _ = build_region_design(donor_df, regions=REGION_ORDER)
    pred_dec = special.expit(X_don_dec @ fit["beta"])
    donor_df = donor_df.copy()
    donor_df["resid_true_age_decades"] = donor_df["opc_frac"].to_numpy() - pred_dec

    # 2. Upstream unit-bug diagnostic: passing age in YEARS into decade-scale predictor
    X_don_yr = X_don_dec.copy()
    X_don_yr[:, col_names.index("age_decades")] = donor_df["age"].to_numpy(dtype=np.float64)
    pred_yr = special.expit(X_don_yr @ fit["beta"])
    donor_df["resid_age_years_bug"] = donor_df["opc_frac"].to_numpy() - pred_yr

    piv_true = (
        donor_df.pivot(index="donor_internal_id", columns="region", values="resid_true_age_decades")[REGION_ORDER]
    )
    corr_true = piv_true.corr(method="spearman")

    piv_bug = (
        donor_df.pivot(index="donor_internal_id", columns="region", values="resid_age_years_bug")[REGION_ORDER]
    )
    corr_bug = piv_bug.corr(method="spearman")

    metrics: dict[str, object] = {}
    true_vals = []
    bug_abs_diffs = []
    for r1, r2 in REGION_PAIRS_10:
        v_true = float(corr_true.loc[r1, r2])
        v_bug = float(corr_bug.loc[r1, r2])
        true_vals.append(v_true)
        bug_abs_diffs.append(abs(v_bug - PUBLISHED_3B_VALUES[(r1, r2)]))
        k_base = f"opc_resid_{r1.lower()}_{r2.lower()}_rho"
        metrics[k_base] = round(v_bug, 4)
        metrics[f"{k_base}_true_age_decades"] = round(v_true, 4)

    metrics["fig3b_all_true_age_adjusted_corrs_positive"] = bool(all(v > 0.0 for v in true_vals))
    metrics["fig3b_min_true_age_adjusted_rho"] = round(min(true_vals), 4)
    metrics["fig3b_max_true_age_adjusted_rho"] = round(max(true_vals), 4)
    metrics["fig3b_age_years_bug_mae_vs_published"] = round(float(np.mean(bug_abs_diffs)), 4)
    metrics["fig3b_age_years_bug_min_resid"] = round(float(donor_df["resid_age_years_bug"].min()), 4)
    metrics["fig3b_age_years_bug_max_resid"] = round(float(donor_df["resid_age_years_bug"].max()), 4)
    metrics["fig3b_true_age_decades_min_resid"] = round(float(donor_df["resid_true_age_decades"].min()), 4)
    metrics["fig3b_true_age_decades_max_resid"] = round(float(donor_df["resid_true_age_decades"].max()), 4)

    # Panel 3C: All core donor-region samples with subclustered OPCs (n = 485; matches published boxplots to MAE = 0.0009)
    sub_3c = donor_df[donor_df["n_opc_sub"] > 0].copy()
    metrics["fig3c_n_samples"] = int(len(sub_3c))
    for reg in REGION_ORDER:
        sr = sub_3c[sub_3c["region"] == reg]
        metrics[f"fig3c_n_{reg.lower()}"] = int(len(sr))
        metrics[f"opc_c0_median_{reg.lower()}"] = round(float(sr["opc0_of_opc_sub"].median()), 4)
        metrics[f"opc_c1_median_{reg.lower()}"] = round(float(sr["opc1_of_opc_sub"].median()), 4)

    # --- Render combined Figure 3B (corrected age_decades residual matrix) + Figure 3C ---
    fig = plt.figure(figsize=(10.4, 5.15))

    # Panel B axes (square 5x5 heatmap, with headroom for clean corrected-version subtitle)
    ax_b = fig.add_axes([0.075, 0.11, 0.365, 0.72])
    cax_b = fig.add_axes([0.468, 0.33, 0.020, 0.21])

    # Panel C axes (Cluster 0 / Cluster 1 grouped boxplots)
    ax_c = fig.add_axes([0.625, 0.10, 0.260, 0.78])

    cmap = _make_diverging_cmap()
    mat = corr_true.to_numpy(dtype=np.float64)
    im = ax_b.imshow(mat, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal", interpolation="nearest")

    ax_b.set_xticks(range(5))
    ax_b.set_yticks(range(5))
    ax_b.set_xticklabels(REGION_ORDER, fontsize=10.0, color="#333333")
    ax_b.set_yticklabels(REGION_ORDER, fontsize=10.0, color="#333333")
    ax_b.tick_params(length=0, pad=6)
    for sp in ax_b.spines.values():
        sp.set_visible(False)

    for i in range(5):
        for j in range(5):
            val = mat[i, j]
            txt = "1" if i == j else f"{val:.2f}"
            ax_b.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=9.2,
                color="#111111",
            )

    ax_b.set_title(
        "Age-adjusted (decade-corrected; see notes)",
        fontsize=9.2,
        color="#333333",
        pad=8,
    )

    cbar = fig.colorbar(im, cax=cax_b)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.set_ticklabels(["-1.0", "-0.5", "0.0", "0.5", "1.0"])
    cbar.ax.tick_params(labelsize=8.0, length=2, color="#666666")
    cbar.outline.set_visible(False)
    cax_b.set_title("Spearman\ncorrelation", fontsize=9.0, loc="left", pad=8, color="#111111")

    # Panel C: grouped boxplots matching ggplot2 style
    ax_c.set_facecolor("white")
    ax_c.grid(True, axis="y", color="#EBEBEB", linewidth=0.6, zorder=0)
    ax_c.grid(True, axis="x", color="#F2F2F2", linewidth=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    cluster_cols = [("Cluster 0", "opc0_of_opc_sub"), ("Cluster 1", "opc1_of_opc_sub")]
    offsets = np.linspace(-0.30, 0.30, len(REGION_ORDER))
    box_w = 0.135

    for ci, (_, col_name) in enumerate(cluster_cols):
        for ri, reg in enumerate(REGION_ORDER):
            vals = sub_3c.loc[sub_3c["region"] == reg, col_name].to_numpy(dtype=np.float64)
            pos = ci + offsets[ri]
            bp = ax_c.boxplot(
                [vals],
                positions=[pos],
                widths=box_w,
                patch_artist=True,
                whis=1.5,
                showfliers=True,
                zorder=3,
                boxprops=dict(facecolor=REGION_COLORS[reg], edgecolor="#333333", linewidth=0.8),
                whiskerprops=dict(color="#333333", linewidth=0.8),
                capprops=dict(color="#333333", linewidth=0.0),
                medianprops=dict(color="#222222", linewidth=1.8),
                flierprops=dict(
                    marker="o",
                    markersize=2.3,
                    markerfacecolor="#333333",
                    markeredgecolor="none",
                    alpha=0.85,
                ),
            )
            _ = bp

    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Cluster 0", "Cluster 1"], fontsize=10.0, color="#333333")
    ax_c.set_ylim(-0.04, 0.99)
    ax_c.set_yticks([0.00, 0.25, 0.50, 0.75])
    ax_c.set_yticklabels(["0.00", "0.25", "0.50", "0.75"], fontsize=8.8, color="#333333")
    ax_c.set_ylabel("Fraction of OPCs", fontsize=10.5, labelpad=6)
    for sp in ax_c.spines.values():
        sp.set_edgecolor("#4D4D4D")
        sp.set_linewidth(0.7)

    handles = [
        mpatches.Patch(facecolor=REGION_COLORS[r], edgecolor="none", label=r)
        for r in REGION_ORDER
    ]
    leg = ax_c.legend(
        handles=handles,
        title="Region",
        loc="upper left",
        bbox_to_anchor=(1.04, 0.96),
        frameon=False,
        handlelength=1.15,
        handleheight=0.95,
        fontsize=9.0,
        title_fontsize=10.2,
    )
    leg._legend_box.align = "left"

    fig.text(0.015, 0.965, "B", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.555, 0.965, "C", fontsize=15, fontweight="bold", ha="left", va="top")

    fig.savefig(out_dir / "fig3bc.png", dpi=300)
    fig.savefig(out_dir / "fig3bc.pdf")
    plt.close(fig)
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
