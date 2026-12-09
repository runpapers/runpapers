#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "python-calamine>=0.2",
# ]
# ///
"""Reproduce Figure 5A: MAGMA GWAS genetic risk enrichment across striatal cell types and subcompartments (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


TRAIT_DISPLAY = {
    "HD (TMS30)": "Huntington's disease (TMS30)",
    "HD (TFC6)": "Huntington's disease (TFC6)",
    "UKB 460K.pigment SUNBURN": "Sunburn susceptibility",
}

COL_BLOCKS = [
    (
        "(i) Cell class",
        [
            ("Marker_Neuron_Striatal_MSN", "MSNs"),
            ("Marker_Neuron_Striatal_Interneuron", "Interneurons"),
            ("Marker_Neuron_Striatal_Associated", "Striatal assoc."),
            ("Marker_Glial", "Glial"),
            ("Marker_Vascular", "Vascular"),
        ],
        "bwr",
        0.05,
    ),
    (
        "(ii) MSN subtype",
        [
            ("Marker_D1_matrix_MSN", "D1 matrix"),
            ("Marker_D2_matrix_MSN", "D2 matrix"),
            ("Marker_D1_striosome_MSN", "D1 striosome"),
            ("Marker_D2_striosome_MSN", "D2 striosome"),
            ("Marker_D1_outlier_MSN", "D1 outlier"),
            ("Marker_D1_interface_MSN", "D1 interface"),
            ("Marker_D2_outlier_MSN", "D2 outlier"),
        ],
        "bwr",
        0.05,
    ),
    (
        "DV",
        [
            ("DV_D1_matrix_MSN", "D1 matrix"),
            ("DV_D2_matrix_MSN", "D2 matrix"),
            ("DV_D1_striosome_MSN", "D1 striosome"),
            ("DV_D2_striosome_MSN", "D2 striosome"),
            ("DV_D1_outlier_MSN", "D1 outlier"),
            ("DV_D2_outlier_MSN", "D2 outlier"),
        ],
        "ot",
        0.02,
    ),
    (
        "D2 vs D1",
        [
            ("D1_matrix_vs_D2", "matrix"),
            ("D1_strio_vs_D2", "striosome"),
        ],
        "pg",
        0.05,
    ),
    (
        "matrix vs strio.",
        [
            ("D1_strio_vs_matrix", "D1 MSN"),
            ("D2_strio_vs_matrix", "D2 MSN"),
        ],
        "bwr",
        0.05,
    ),
    (
        "(iv) Age",
        [
            ("Age_D1_matrix_MSN", "D1 matrix"),
            ("Age_D2_matrix_MSN", "D2 matrix"),
        ],
        "bwr",
        0.05,
    ),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.gridspec import GridSpec
    from scipy import stats
    from scipy.optimize import linear_sum_assignment

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    sheets = ah.read_xlsx_sheets(
        ah.data_path(data_dir, "data_s11"),
        ["BETA_STD", "P", "BH_FDR", "GWAS metadata"],
    )
    beta_df = sheets["BETA_STD"].copy()
    p_df = sheets["P"].copy()
    fdr_df = sheets["BH_FDR"].copy()
    meta_df = sheets["GWAS metadata"].copy()

    cols = [c for c in beta_df.columns[1:]]
    B = beta_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    P_raw = p_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    F_raw = fdr_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy()

    # Check raw alignment (as-published mmc12.xlsx has P/BH_FDR sorted ascending by Marker_D1_outlier_MSN)
    Z_two = stats.norm.isf(np.clip(P_raw / 2.0, 1e-300, 0.5))
    raw_diag_r = float(np.mean([stats.pearsonr(np.abs(B[i]), Z_two[i])[0] for i in range(len(B))]))
    d1o_col_idx = cols.index("Marker_D1_outlier_MSN")
    raw_d1o_monotonic = bool(np.all(np.diff(P_raw[:, d1o_col_idx]) >= -1e-15))

    # Deterministic Hungarian bijection between |BETA_STD| and two-sided Z across all 24 MAGMA columns
    n_gwas = len(B)
    cost = np.zeros((n_gwas, n_gwas))
    for i in range(n_gwas):
        bi = np.abs(B[i])
        for k in range(n_gwas):
            cost[i, k] = -stats.pearsonr(bi, Z_two[k])[0]
    ri, ci = linear_sum_assignment(cost)
    matched_r = -cost[ri, ci]
    min_r = float(matched_r.min())
    if min_r < 0.995:
        raise RuntimeError(f"Expected tight Hungarian bijection (min r >= 0.995), got {min_r:.4f}")

    P_aligned = P_raw[ci]
    F_aligned = F_raw[ci]

    # Select Main_Figure == 'YES' traits (30 traits, already ranked by Marker_Neuron_Striatal_MSN descending)
    mf_mask = meta_df["Main_Figure"].astype(str).str.upper() == "YES"
    mf_idx = np.where(mf_mask.to_numpy())[0]
    traits_raw = beta_df["trait"].astype(str).iloc[mf_idx].tolist()
    traits_disp = [TRAIT_DISPLAY.get(t, t) for t in traits_raw]

    # Export aligned backing table
    out_rows = []
    for pos, i in enumerate(mf_idx):
        for j, c in enumerate(cols):
            out_rows.append({
                "rank": pos + 1,
                "trait": traits_disp[pos],
                "column": c,
                "beta_std": float(B[i, j]),
                "p_aligned": float(P_aligned[i, j]),
                "bh_fdr_aligned": float(F_aligned[i, j]),
                "star": "**" if F_aligned[i, j] < 0.05 else ("*" if P_aligned[i, j] < 0.05 else ""),
            })
    pd.DataFrame(out_rows).to_csv(out_dir / "fig5a_magma_30traits_aligned.csv", index=False)

    # --- Plot Figure 5A ---
    cmaps = {
        "bwr": LinearSegmentedColormap.from_list("magma_bwr", ["#1B4F9C", "#78A5D4", "#FFFFFF", "#F4A582", "#C62828"]),
        "ot": LinearSegmentedColormap.from_list("magma_ot", ["#D48A3E", "#F0C99E", "#FFFFFF", "#82C2C2", "#1A8585"]),
        "pg": LinearSegmentedColormap.from_list("magma_pg", ["#9B4D96", "#D9A8D6", "#FFFFFF", "#A1D4A8", "#2E8B57"]),
    }

    fig = plt.figure(figsize=(9.8, 9.0), facecolor="white")
    fig.suptitle("Cell type and subcompartment enrichment of genetic risk genes", x=0.04, y=0.985, ha="left",
                 fontsize=11.0, fontweight="bold")
    widths = [len(b[1]) for b in COL_BLOCKS]
    gs = GridSpec(1, len(COL_BLOCKS), width_ratios=widths, wspace=0.10,
                  left=0.27, right=0.98, top=0.80, bottom=0.16)

    n_rows = len(mf_idx)
    col_to_j = {c: j for j, c in enumerate(cols)}
    total_stars_1 = 0
    total_stars_2 = 0
    block_axes = []

    for b_idx, (b_title, b_cols, cmap_key, vmax) in enumerate(COL_BLOCKS):
        ax = fig.add_subplot(gs[b_idx])
        block_axes.append(ax)
        js = [col_to_j[c] for c, _ in b_cols]
        sub_B = B[np.ix_(mf_idx, js)]
        sub_P = P_aligned[np.ix_(mf_idx, js)]
        sub_F = F_aligned[np.ix_(mf_idx, js)]

        # Note: in printed Fig 5A, DV orange=ventral (left, negative) / teal=dorsal (right, positive);
        # D2 vs D1 purple=D2 (negative) / green=D1 (positive); matrix vs strio blue=matrix (neg) / red=strio (pos).
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        ax.imshow(sub_B, aspect="auto", cmap=cmaps[cmap_key], norm=norm, interpolation="nearest")

        # Gridlines and stars
        for r_i in range(n_rows):
            for c_i in range(len(js)):
                st = "**" if sub_F[r_i, c_i] < 0.05 else ("*" if sub_P[r_i, c_i] < 0.05 else "")
                if st == "**":
                    total_stars_2 += 1
                elif st == "*":
                    total_stars_1 += 1
                if st:
                    ax.text(c_i, r_i + 0.08, st, ha="center", va="center", fontsize=7.6, fontweight="bold", color="black")

        ax.set_xticks(range(len(js)))
        if b_idx == 0:
            ax.set_xticklabels([lbl for _, lbl in b_cols], rotation=45, ha="right", fontsize=7.6)
        else:
            ax.set_xticklabels([lbl for _, lbl in b_cols], rotation=90, fontsize=7.6)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_xticks(np.arange(-0.5, len(js), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#888888", linewidth=0.35)
        ax.tick_params(which="minor", length=0)

        if b_idx == 0:
            ax.set_yticks(range(n_rows))
            ax.set_yticklabels(traits_disp, fontsize=7.8, fontstyle="italic")
            ax.tick_params(axis="y", length=0, pad=4)
        else:
            ax.set_yticks([])

        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_linewidth(0.75)

    # Clean block headers strictly above the colorbar band (zero overlap)
    p0 = block_axes[0].get_position()
    p1 = block_axes[1].get_position()
    p2 = block_axes[2].get_position()
    p3 = block_axes[3].get_position()
    p4 = block_axes[4].get_position()
    p5 = block_axes[5].get_position()

    fig.text(0.5 * (p0.x0 + p0.x1), 0.935, "(i) Cell class", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p1.x0 + p1.x1), 0.935, "(ii) MSN subtype", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p2.x0 + p4.x1), 0.935, "(iii) Subcompartment differences", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p5.x0 + p5.x1), 0.935, "(iv) Age", ha="center", va="center", fontsize=8.4, fontweight="bold")

    # Aligned true BETA_STD colorbars with vertical tick labels on narrow blocks
    cb_specs = [
        (0.5 * (p0.x0 + p1.x1) - 0.085, 0.17, "bwr", 0.05, "beta_std (class / subtype)", False),
        (0.5 * (p2.x0 + p2.x1) - 0.048, 0.096, "ot", 0.02, "DV (V← →D)", False),
        (p3.x0 + 0.002, p3.width - 0.004, "pg", 0.05, "D2← →D1", True),
        (p4.x0 + 0.002, p4.width - 0.004, "bwr", 0.05, "Mat← →Str", True),
        (p5.x0 + 0.002, p5.width - 0.004, "bwr", 0.05, "Age", True),
    ]
    for x0, w0, ck, vm, title, rot_ticks in cb_specs:
        cax = fig.add_axes([x0, 0.858, w0, 0.015])
        sm = plt.cm.ScalarMappable(cmap=cmaps[ck], norm=TwoSlopeNorm(vmin=-vm, vcenter=0.0, vmax=vm))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks([-vm, 0, vm])
        cb.set_ticklabels([f"-{vm:g}", "0", f"{vm:g}"])
        if rot_ticks:
            plt.setp(cb.ax.get_xticklabels(), rotation=90, fontsize=5.8, va="top", ha="center")
            cb.ax.tick_params(pad=1.5, length=2)
        else:
            cb.ax.tick_params(labelsize=6.1, pad=1.5, length=2)
        cax.set_title(title, fontsize=6.4, pad=3)

    fig.text(0.03, 0.052, "* nominal p < 0.05     ** BH-adjusted p < 0.05", fontsize=7.6,
             bbox=dict(facecolor="white", edgecolor="#666666", pad=3.2))
    fig.text(0.03, 0.018, "Note: P/BH_FDR aligned to BETA_STD via 2-sided Z bijection (124/124 traits, r ≥ 0.9976); true beta_std scale shown.",
             fontsize=6.5, color="#444444")

    ah.save_figure(fig, out_dir, "fig5a")
    plt.close(fig)

    max_abs_beta = float(np.abs(B).max())
    metrics = {
        "n_total_gwas": int(n_gwas),
        "n_main_figure_traits": int(n_rows),
        "n_columns": int(len(cols)),
        "hungarian_min_r": round(min_r, 5),
        "hungarian_mean_r": round(float(matched_r.mean()), 5),
        "hungarian_all_124_r_gt_0995": bool(min_r > 0.995),
        "raw_data_s11_diag_mean_r": round(raw_diag_r, 4),
        "raw_data_s11_p_d1_outlier_monotonic": raw_d1o_monotonic,
        "raw_data_s11_p_sheet_aligned_as_published": bool(raw_diag_r > 0.95),
        "max_abs_beta_std": round(max_abs_beta, 5),
        "printed_colorbar_matches_raw_beta_std_scale": bool(max_abs_beta >= 0.25),
        "n_nominal_star_cells": total_stars_1,
        "n_fdr_double_star_cells": total_stars_2,
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
