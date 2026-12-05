# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 2I-J: Dorsal-ventral vs caudate-putamen standardized expression slopes."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    align_donor_d1_axes,
    get_data_dir,
    get_out_dir,
    read_table_s2,
    save_metrics,
    setup_pub_style,
    stream_h5ad_log1p_genes,
)


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig2ij")

    t2 = read_table_s2(data_dir)
    deg_genes = t2["gene"].astype(str).tolist()

    obs, expr, found_genes, _ = stream_h5ad_log1p_genes(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad",
        deg_genes,
    )
    obs["z"] = obs["D1_Matrix_Zone"].astype(int)
    sp_mask = obs["Spatially_Placed"].astype(bool).to_numpy()
    donors = sorted(obs["donor"].unique())

    n_d, n_g = len(donors), len(found_genes)
    # 1) Per-donor 45-bin standardized axis beta (2I: [-1, +1] range; V->D positive so dorsal right, ventral left)
    beta_dv = np.full((n_d, n_g), np.nan)
    beta_cp = np.full((n_d, n_g), np.nan)
    # 2) Per-donor single-cell standardized expression slope across [0, 1] spatial span (2J: [0, ~2.8] range)
    slope_dv = np.full((n_d, n_g), np.nan)
    slope_cp = np.full((n_d, n_g), np.nan)

    n_bins = 45
    tx = np.linspace(-1.0, 1.0, n_bins)
    tx_z = (tx - tx.mean()) / tx.std()

    for di, donor in enumerate(donors):
        m = sp_mask & (obs["donor"].values == donor)
        xy = obs.loc[m, ["x_position", "y_position"]].to_numpy(float)
        z = obs.loc[m, "z"].to_numpy()
        E = expr[m]

        keep, dv_c, cp_c, _, _ = align_donor_d1_axes(xy, z)
        dv_k = -dv_c[keep]  # V -> D increasing (ventral negative, dorsal positive, matching Fig 2I)
        cp_k = cp_c[keep]
        E_k = E[keep]

        # Normalized [0, 1] spatial axes per donor (1st-99th percentile span)
        dv01 = (dv_k - np.percentile(dv_k, 1.0)) / max(np.percentile(dv_k, 99.0) - np.percentile(dv_k, 1.0), 1e-6)
        cp01 = (cp_k - np.percentile(cp_k, 1.0)) / max(np.percentile(cp_k, 99.0) - np.percentile(cp_k, 1.0), 1e-6)

        # Panel J: Single-cell z-scored expression OLS against [0, 1] DV and CP axes
        Ez = (E_k - E_k.mean(axis=0)) / np.maximum(E_k.std(axis=0), 1e-8)
        A01 = np.column_stack([np.ones(len(dv01)), dv01, cp01])
        c01, _, _, _ = np.linalg.lstsq(A01, Ez, rcond=None)
        slope_dv[di] = np.abs(c01[1])
        slope_cp[di] = np.abs(c01[2])

        # Panel I: 45-bin spatial profile standardized regression along DV and CP axes
        be_dv = np.quantile(dv01, np.linspace(0.0, 1.0, n_bins + 1))
        be_cp = np.quantile(cp01, np.linspace(0.0, 1.0, n_bins + 1))
        bdv = np.clip(np.digitize(dv01, be_dv) - 1, 0, n_bins - 1)
        bcp = np.clip(np.digitize(cp01, be_cp) - 1, 0, n_bins - 1)
        Mdv = np.array([E_k[bdv == b].mean(axis=0) if np.any(bdv == b) else np.zeros(n_g) for b in range(n_bins)])
        Mcp = np.array([E_k[bcp == b].mean(axis=0) if np.any(bcp == b) else np.zeros(n_g) for b in range(n_bins)])
        Mdv_z = (Mdv - Mdv.mean(axis=0)) / np.maximum(Mdv.std(axis=0), 1e-8)
        Mcp_z = (Mcp - Mcp.mean(axis=0)) / np.maximum(Mcp.std(axis=0), 1e-8)
        beta_dv[di] = (tx_z @ Mdv_z) / n_bins
        beta_cp[di] = (tx_z @ Mcp_z) / n_bins

    med_beta_dv = np.nanmedian(beta_dv, axis=0)
    med_beta_cp = np.nanmedian(beta_cp, axis=0)
    med_slope_dv = np.nanmedian(slope_dv, axis=0)
    med_slope_cp = np.nanmedian(slope_cp, axis=0)

    fig, (ax_i, ax_j) = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=250, gridspec_kw={"width_ratios": [1.35, 0.95], "wspace": 0.34})

    # Panel I: Scatter of D-V Axis beta vs C-P Axis beta
    ax_i.scatter(med_beta_dv, med_beta_cp, s=14, c="#2B2B2B", alpha=0.72, linewidths=0)
    ax_i.set_xlim(-1.08, 1.08)
    ax_i.set_ylim(-1.08, 1.08)
    ax_i.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_i.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_i.set_xticklabels(["-1.0", "", "0.0", "", "1.0"], fontsize=9.5)
    ax_i.set_yticklabels(["-1.0", "", "0.0", "", "1.0"], fontsize=9.5)
    ax_i.set_xlabel("D–V Axis β", fontsize=10.5)
    ax_i.set_ylabel("C–P Axis β", fontsize=10.5)
    ax_i.text(-0.22, 1.06, "I", transform=ax_i.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel J: Violin + inner boxplot + jittered dots
    rng = np.random.default_rng(11)
    s_dv_plot = med_slope_dv
    s_cp_plot = med_slope_cp
    parts = ax_j.violinplot([s_dv_plot, s_cp_plot], positions=[0, 1], widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor("#CCCCCC")
        pc.set_edgecolor("#555555")
        pc.set_linewidth(0.8)
        pc.set_alpha(0.85)

    ax_j.boxplot(
        [s_dv_plot, s_cp_plot], positions=[0, 1], widths=0.14, patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor="#333333", lw=0.8),
        medianprops=dict(color="#111111", lw=1.2),
        whiskerprops=dict(color="#333333", lw=0.8),
        capprops=dict(color="#333333", lw=0.0),
        zorder=4,
    )
    for pos, vals in [(0, s_dv_plot), (1, s_cp_plot)]:
        jit = rng.normal(0, 0.055, size=len(vals))
        ax_j.scatter(np.full(len(vals), pos) + jit, vals, s=5.5, c="#222222", alpha=0.45, linewidths=0, zorder=5)

    ax_j.set_xticks([0, 1])
    ax_j.set_xticklabels(["D–V", "C–P"], fontsize=10.5)
    ax_j.set_ylabel("Median standardized slope", fontsize=10.5)
    ax_j.set_ylim(-0.08, max(float(np.max(s_dv_plot)) * 1.06, 2.5))
    ax_j.set_yticks([0, 1, 2])
    ax_j.text(-0.28, 1.06, "J", transform=ax_j.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.12, right=0.97, top=0.91, bottom=0.16)
    fig.savefig(out_dir / "fig2ij.png", dpi=250)
    plt.close(fig)

    med_dv_abs = float(np.median(np.abs(med_beta_dv)))
    med_cp_abs = float(np.median(np.abs(med_beta_cp)))
    med_sdv = float(np.median(s_dv_plot))
    med_scp = float(np.median(s_cp_plot))
    save_metrics(
        out_dir,
        {
            "n_degs_scored": len(found_genes),
            "median_abs_dv_beta": round(med_dv_abs, 4),
            "median_abs_cp_beta": round(med_cp_abs, 4),
            "dv_to_cp_beta_ratio": round(med_dv_abs / max(med_cp_abs, 1e-9), 3),
            "median_dv_slope_L": round(med_sdv, 4),
            "median_cp_slope_L": round(med_scp, 4),
            "dv_slope_exceeds_cp_slope": bool(med_dv_abs > med_cp_abs and med_sdv > med_scp),
            "dv_to_cp_median_ratio_gt_2": bool((med_dv_abs / max(med_cp_abs, 1e-9)) > 2.0),
        },
    )


if __name__ == "__main__":
    main()
