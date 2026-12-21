# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
# ]
# ///
"""Reproduce Figures 2D and 2E (regional D1/D2 and striatal interneuron/SPN boxplots)."""
from __future__ import annotations

import math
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

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from _ctp_common import (
    D1_SPEC,
    D2_SPEC,
    REGION_COLORS_BOX,
    STR_INTERNEURON_SUBS,
    STRIATAL_REGIONS,
    configure_matplotlib,
    core_ctp_filter,
    format_bracket_p,
    get_dirs,
    load_h5ad_obs,
    save_outputs,
    style_theme_bw,
)

FACET_TITLES = {
    "FS_PTHLH-PVALB_GABA": "GABA\nPTHLH-PVALB",
    "TAC3-PLPP4_GABA": "GABA\nTAC3-PLPP4",
    "SST-CHODL_GABA": "GABA\nSST-CHODL",
    "cholinergic_GABA": "GABA\ncholinergic",
}

PAIRS = [("CaH", "Pu"), ("CaH", "NAC"), ("Pu", "NAC")]
REG_POS = {"CaH": 0, "Pu": 1, "NAC": 2}


def _drop_z5(series_df: pd.DataFrame, val_col: str) -> pd.DataFrame:
    z = series_df.groupby("region", observed=True)[val_col].transform(
        lambda s: (s - s.mean()) / s.std(ddof=1)
    )
    return series_df.loc[z.abs() <= 5.0].copy()


def _paired_wilcoxon(wide: pd.DataFrame, r1: str, r2: str) -> tuple[float, int]:
    pair = wide[[r1, r2]].dropna()
    res = stats.wilcoxon(
        pair[r1].to_numpy(dtype=np.float64),
        pair[r2].to_numpy(dtype=np.float64),
        method="approx",
        correction=True,
    )
    return float(res.pvalue), int(len(pair))


def _draw_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    fontsize: float = 8.5,
) -> None:
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color="#111111", linewidth=1.0, clip_on=False)
    ax.text(
        0.5 * (x1 + x2),
        y + h * 0.35,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color="#000000",
        clip_on=False,
    )


def _add_facet_strip(fig: plt.Figure, ax: plt.Axes, title: str) -> None:
    pos = ax.get_position()
    strip_h = 0.095
    strip_ax = fig.add_axes([pos.x0, pos.y1, pos.width, strip_h])
    strip_ax.set_facecolor("#e5e5e5")
    strip_ax.set_xticks([])
    strip_ax.set_yticks([])
    for sp in strip_ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#222222")
        sp.set_linewidth(0.85)
    strip_ax.text(
        0.5,
        0.5,
        title,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#111111",
        transform=strip_ax.transAxes,
        linespacing=1.15,
    )


def main() -> None:
    data_dir, out_dir, seed = get_dirs()
    configure_matplotlib()

    df = load_h5ad_obs(
        data_dir,
        columns=[
            "donor_internal_id",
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
    df = core_ctp_filter(df, drop_na_most_specific=True)
    df = df.loc[df["region"].isin(STRIATAL_REGIONS)].copy()

    grp = ["donor_internal_id", "region"]
    cnt_spec = df.groupby(grp + ["annotation_most_specific"], observed=True).size().unstack(fill_value=0)
    cnt_sub = df.groupby(grp + ["annotation_sub_class"], observed=True).size().unstack(fill_value=0)
    cnt_cls = df.groupby(grp + ["annotation_class"], observed=True).size().unstack(fill_value=0)

    # Panel 2D: D1 / D2 matrix+striosome ratio.
    # Unfiltered regional means match main text p.6 (1.23, 1.00, 1.02);
    # within-region |z| <= 5 outlier removal applies to boxplots and paired Wilcoxon tests.
    d1 = cnt_spec[list(D1_SPEC)].sum(axis=1)
    d2 = cnt_spec[list(D2_SPEC)].sum(axis=1)
    d1d2_raw = (d1 / d2).rename("ratio").reset_index()
    d1d2 = _drop_z5(d1d2_raw, "ratio")
    d1d2_wide = d1d2.pivot(index="donor_internal_id", columns="region", values="ratio")

    p_2d: dict[tuple[str, str], float] = {}
    for r1, r2 in PAIRS:
        p_val, _n = _paired_wilcoxon(d1d2_wide, r1, r2)
        p_2d[(r1, r2)] = p_val

    # Panel 2E: Interneuron / all-SPN (LGE_GABA) ratios with within-region |z| <= 5 filter.
    spn_den = cnt_cls["LGE_GABA"]
    e_tables: dict[str, pd.DataFrame] = {}
    p_2e_adj: dict[tuple[str, str, str], float] = {}

    for sub_name in STR_INTERNEURON_SUBS:
        rdf = (cnt_sub[sub_name] / spn_den).rename("ratio").reset_index()
        rdf = _drop_z5(rdf, "ratio")
        e_tables[sub_name] = rdf
        w = rdf.pivot(index="donor_internal_id", columns="region", values="ratio")
        # Per-facet Bonferroni correction across the 3 pairwise region comparisons.
        for r1, r2 in PAIRS:
            p_raw, _n = _paired_wilcoxon(w, r1, r2)
            p_2e_adj[(sub_name, r1, r2)] = min(1.0, 3.0 * p_raw)

    # Build side-by-side composite Figure 2D + 2E.
    fig = plt.figure(figsize=(13.0, 5.2))
    gs_outer = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.15, 2.25],
        wspace=0.22,
        left=0.07,
        right=0.985,
        top=0.86,
        bottom=0.14,
    )

    # --- Panel 2D ---
    ax_d = fig.add_subplot(gs_outer[0, 0])
    rng = np.random.default_rng(seed)

    for reg in STRIATAL_REGIONS:
        vals = d1d2.loc[d1d2["region"] == reg, "ratio"].to_numpy(dtype=np.float64)
        pos = REG_POS[reg]
        ax_d.boxplot(
            [vals],
            positions=[pos],
            widths=0.82,
            patch_artist=True,
            showcaps=False,
            showfliers=False,
            whis=1.5,
            boxprops={
                "facecolor": REGION_COLORS_BOX[reg],
                "edgecolor": "#222222",
                "linewidth": 1.0,
            },
            whiskerprops={"color": "#222222", "linewidth": 1.0},
            medianprops={"color": "#222222", "linewidth": 2.2},
            zorder=2,
        )
        jitter = rng.uniform(-0.20, 0.20, size=len(vals))
        ax_d.scatter(
            pos + jitter,
            vals,
            s=12,
            color="#111111",
            alpha=0.55,
            edgecolors="none",
            zorder=3,
        )

    ax_d.set_xlim(-0.58, 2.58)
    ax_d.set_ylim(0.48, 2.34)
    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels(["caudate", "putamen", "nucleus\naccumbens"], fontsize=11.0, color="#000000")
    ax_d.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax_d.set_yticks([0.75, 1.25, 1.75, 2.25], minor=True)
    ax_d.tick_params(axis="x", length=0, pad=6)
    ax_d.tick_params(axis="y", which="both", length=0, labelsize=10.5, colors="#000000")
    ax_d.set_ylabel("D1 / D2 ratio", fontsize=12.0, labelpad=6)

    ax_d.set_axisbelow(True)
    ax_d.grid(True, axis="y", which="major", color="#e8e8e8", linewidth=0.9)
    ax_d.grid(True, axis="y", which="minor", color="#f3f3f3", linewidth=0.6)
    for sp in ax_d.spines.values():
        sp.set_visible(False)

    _draw_bracket(ax_d, 0.0, 1.0, 2.00, 0.04, format_bracket_p(p_2d[("CaH", "Pu")]), fontsize=9.2)
    _draw_bracket(ax_d, 0.0, 2.0, 2.13, 0.04, format_bracket_p(p_2d[("CaH", "NAC")]), fontsize=9.2)
    _draw_bracket(ax_d, 1.0, 2.0, 2.26, 0.04, format_bracket_p(p_2d[("Pu", "NAC")]), fontsize=9.2)

    # --- Panel 2E (4 facets) ---
    gs_e = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=gs_outer[0, 1], wspace=0.14
    )
    e_axes: list[plt.Axes] = []
    for idx, sub_name in enumerate(STR_INTERNEURON_SUBS):
        ax_e = fig.add_subplot(gs_e[0, idx], sharey=e_axes[0] if e_axes else None)
        e_axes.append(ax_e)
        rdf = e_tables[sub_name]

        for reg in STRIATAL_REGIONS:
            vals = rdf.loc[rdf["region"] == reg, "ratio"].to_numpy(dtype=np.float64)
            pos = REG_POS[reg]
            ax_e.boxplot(
                [vals],
                positions=[pos],
                widths=0.82,
                patch_artist=True,
                showcaps=False,
                whis=1.5,
                flierprops={
                    "marker": "o",
                    "markersize": 2.8,
                    "markerfacecolor": "#222222",
                    "markeredgecolor": "#222222",
                    "alpha": 0.7,
                },
                boxprops={
                    "facecolor": REGION_COLORS_BOX[reg],
                    "edgecolor": "#222222",
                    "linewidth": 0.9,
                },
                whiskerprops={"color": "#222222", "linewidth": 0.9},
                medianprops={"color": "#222222", "linewidth": 2.0},
            )

        ax_e.set_xlim(-0.55, 2.55)
        ax_e.set_ylim(-0.01, 0.215)
        ax_e.set_xticks([])
        ax_e.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax_e.set_yticks([0.025, 0.075, 0.125, 0.175], minor=True)
        ax_e.tick_params(axis="y", which="minor", length=0)
        style_theme_bw(ax_e, grid_x=False, grid_y=True)

        if idx == 0:
            ax_e.set_yticklabels(["0.00", "0.05", "0.10", "0.15", "0.20"], fontsize=9.8)
            ax_e.set_ylabel("Ratio with SPNs", fontsize=12.0, labelpad=6)
        else:
            ax_e.tick_params(axis="y", left=False, labelleft=False)

        _draw_bracket(ax_e, 0.0, 1.0, 0.171, 0.005, format_bracket_p(p_2e_adj[(sub_name, "CaH", "Pu")]), fontsize=8.0)
        _draw_bracket(ax_e, 0.0, 2.0, 0.187, 0.005, format_bracket_p(p_2e_adj[(sub_name, "CaH", "NAC")]), fontsize=8.0)
        _draw_bracket(ax_e, 1.0, 2.0, 0.203, 0.005, format_bracket_p(p_2e_adj[(sub_name, "Pu", "NAC")]), fontsize=8.0)

    # Add gray facet strips after final layout coordinates are computed.
    for idx, sub_name in enumerate(STR_INTERNEURON_SUBS):
        _add_facet_strip(fig, e_axes[idx], FACET_TITLES[sub_name])

    fig.text(0.012, 0.97, "D", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.382, 0.97, "E", fontsize=17, fontweight="bold", ha="left", va="top")

    def _stat(df_in: pd.DataFrame, reg: str, fn: str) -> float:
        s = df_in.loc[df_in["region"] == reg, "ratio"]
        val = float(s.mean() if fn == "mean" else s.median())
        return round(val, 4)

    metrics = {
        "d1_d2_mean_cah": _stat(d1d2_raw, "CaH", "mean"),
        "d1_d2_mean_pu": _stat(d1d2_raw, "Pu", "mean"),
        "d1_d2_mean_nac": _stat(d1d2_raw, "NAC", "mean"),
        "d1_d2_mean_pu_no_z5_outlier": _stat(d1d2, "Pu", "mean"),
        "d1_d2_median_cah": _stat(d1d2, "CaH", "median"),
        "d1_d2_median_pu": _stat(d1d2, "Pu", "median"),
        "d1_d2_median_nac": _stat(d1d2, "NAC", "median"),
        "d1_d2_wilcox_cah_pu_p": float(f"{p_2d[('CaH', 'Pu')]:.4e}"),
        "d1_d2_wilcox_cah_nac_p": float(f"{p_2d[('CaH', 'NAC')]:.4e}"),
        "d1_d2_wilcox_pu_nac_p": round(p_2d[("Pu", "NAC")], 4),
        "d1_d2_wilcox_cah_pu_neg_log10_p": round(-math.log10(p_2d[("CaH", "Pu")]), 4),
        "d1_d2_wilcox_cah_nac_neg_log10_p": round(-math.log10(p_2d[("CaH", "NAC")]), 4),
        "pthlh_spn_median_cah": _stat(e_tables["FS_PTHLH-PVALB_GABA"], "CaH", "median"),
        "pthlh_spn_median_pu": _stat(e_tables["FS_PTHLH-PVALB_GABA"], "Pu", "median"),
        "pthlh_spn_median_nac": _stat(e_tables["FS_PTHLH-PVALB_GABA"], "NAC", "median"),
        "tac3_spn_median_cah": _stat(e_tables["TAC3-PLPP4_GABA"], "CaH", "median"),
        "tac3_spn_median_pu": _stat(e_tables["TAC3-PLPP4_GABA"], "Pu", "median"),
        "tac3_spn_median_nac": _stat(e_tables["TAC3-PLPP4_GABA"], "NAC", "median"),
        "sst_spn_median_cah": _stat(e_tables["SST-CHODL_GABA"], "CaH", "median"),
        "cholinergic_spn_median_cah": _stat(e_tables["cholinergic_GABA"], "CaH", "median"),
        "pthlh_cah_pu_padj": float(f"{p_2e_adj[('FS_PTHLH-PVALB_GABA', 'CaH', 'Pu')]:.4e}"),
        "pthlh_cah_nac_padj": float(f"{p_2e_adj[('FS_PTHLH-PVALB_GABA', 'CaH', 'NAC')]:.4e}"),
        "pthlh_pu_nac_padj": float(f"{p_2e_adj[('FS_PTHLH-PVALB_GABA', 'Pu', 'NAC')]:.4e}"),
        "tac3_cah_pu_padj": float(f"{p_2e_adj[('TAC3-PLPP4_GABA', 'CaH', 'Pu')]:.4e}"),
        "tac3_cah_nac_padj": float(f"{p_2e_adj[('TAC3-PLPP4_GABA', 'CaH', 'NAC')]:.4e}"),
        "sst_cah_nac_padj": float(f"{p_2e_adj[('SST-CHODL_GABA', 'CaH', 'NAC')]:.4e}"),
        "cholinergic_cah_nac_padj": float(f"{p_2e_adj[('cholinergic_GABA', 'CaH', 'NAC')]:.4e}"),
        "pthlh_cah_pu_neg_log10_padj": round(
            -math.log10(p_2e_adj[("FS_PTHLH-PVALB_GABA", "CaH", "Pu")]), 4
        ),
        "tac3_cah_pu_neg_log10_padj": round(
            -math.log10(p_2e_adj[("TAC3-PLPP4_GABA", "CaH", "Pu")]), 4
        ),
    }

    save_outputs(fig, out_dir, "fig2de", metrics)


if __name__ == "__main__":
    main()
