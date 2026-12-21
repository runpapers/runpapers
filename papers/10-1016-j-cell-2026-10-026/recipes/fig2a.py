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
"""Reproduce Figure 2A (regional cell-type proportion boxplots for Glia and Neurons)."""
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

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from _ctp_common import (
    REGION_COLORS_BOX,
    REGION_LABELS_LOWER,
    REGION_ORDER,
    configure_matplotlib,
    core_ctp_filter,
    get_dirs,
    load_h5ad_obs,
    save_outputs,
    style_theme_bw,
)

GLIA_GROUPS = ["Oligodendrocyte", "Astrocyte", "OPC", "Microglia"]
NEURON_GROUPS = ["Projection\nNeurons", "Interneurons"]


def _draw_grouped_boxplots(
    ax: plt.Axes,
    frac_df,
    group_names: list[str],
    group_col_map: dict[str, str],
) -> None:
    n_reg = len(REGION_ORDER)
    box_w = 0.145
    offsets = (np.arange(n_reg) - (n_reg - 1) / 2.0) * (box_w + 0.008)

    for g_idx, g_label in enumerate(group_names):
        col = group_col_map[g_label]
        for r_idx, reg in enumerate(REGION_ORDER):
            vals = frac_df.loc[frac_df["region"] == reg, col].dropna().to_numpy(dtype=float)
            pos = g_idx + offsets[r_idx]
            bp = ax.boxplot(
                [vals],
                positions=[pos],
                widths=box_w,
                patch_artist=True,
                showcaps=False,
                whis=1.5,
                flierprops={
                    "marker": "o",
                    "markersize": 2.4,
                    "markerfacecolor": "#333333",
                    "markeredgecolor": "#333333",
                    "alpha": 0.8,
                },
                boxprops={
                    "facecolor": REGION_COLORS_BOX[reg],
                    "edgecolor": "#333333",
                    "linewidth": 0.9,
                },
                whiskerprops={"color": "#333333", "linewidth": 0.9},
                medianprops={"color": "#222222", "linewidth": 1.8},
            )
            _ = bp

    ax.set_xlim(-0.55, len(group_names) - 0.45)
    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels(group_names, fontsize=10.5, color="#333333")
    ax.set_ylim(-0.045, 0.96)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75])
    ax.set_yticks([0.125, 0.375, 0.625, 0.875], minor=True)
    ax.tick_params(axis="y", which="minor", length=0)
    style_theme_bw(ax, grid_x=False, grid_y=True)


def _add_facet_strip(fig: plt.Figure, ax: plt.Axes, title: str) -> None:
    """Add ggplot2-style gray facet header strip directly above ax."""
    pos = ax.get_position()
    strip_h = 0.088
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
        fontsize=10.5,
        fontweight="bold",
        color="#1a1a1a",
        transform=strip_ax.transAxes,
    )


def main() -> None:
    data_dir, out_dir, _seed = get_dirs()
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
    )
    df = core_ctp_filter(df, drop_na_most_specific=True)

    grp = ["donor_internal_id", "region"]
    tot = df.groupby(grp, observed=True).size().rename("total")
    cnt_cls = df.groupby(grp + ["annotation_class"], observed=True).size().unstack(fill_value=0)
    cnt_sub = df.groupby(grp + ["annotation_sub_class"], observed=True).size().unstack(fill_value=0)

    frac = cnt_cls.index.to_frame(index=False)
    frac["oligo"] = (cnt_cls.get("oligodendrocyte", 0) / tot).to_numpy()
    frac["astro"] = (cnt_cls.get("astrocyte", 0) / tot).to_numpy()
    frac["opc"] = (cnt_sub.get("OPC", 0) / tot).to_numpy()
    frac["microglia"] = (cnt_cls.get("microglia", 0) / tot).to_numpy()
    frac["proj_neuron"] = (
        (cnt_cls.get("LGE_GABA", 0) + cnt_cls.get("DFC_glut", 0)) / tot
    ).to_numpy()
    frac["interneuron"] = (
        (cnt_cls.get("MGE_GABA", 0) + cnt_cls.get("CGE_GABA", 0)) / tot
    ).to_numpy()

    donor_counts = {
        reg: int(frac.loc[frac["region"] == reg, "donor_internal_id"].nunique())
        for reg in REGION_ORDER
    }

    fig = plt.figure(figsize=(11.6, 3.8))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[4, 2],
        wspace=0.04,
        left=0.07,
        right=0.73,
        top=0.84,
        bottom=0.14,
    )
    ax_glia = fig.add_subplot(gs[0, 0])
    ax_neur = fig.add_subplot(gs[0, 1], sharey=ax_glia)

    col_map = {
        "Oligodendrocyte": "oligo",
        "Astrocyte": "astro",
        "OPC": "opc",
        "Microglia": "microglia",
        "Projection\nNeurons": "proj_neuron",
        "Interneurons": "interneuron",
    }

    _draw_grouped_boxplots(ax_glia, frac, GLIA_GROUPS, col_map)
    _draw_grouped_boxplots(ax_neur, frac, NEURON_GROUPS, col_map)

    ax_glia.set_yticklabels(["0.00", "0.25", "0.50", "0.75"], fontsize=10.0)
    ax_glia.set_ylabel("Fraction of nuclei", fontsize=12.0, labelpad=8)
    ax_neur.tick_params(axis="y", left=False, labelleft=False)

    _add_facet_strip(fig, ax_glia, "Glia")
    _add_facet_strip(fig, ax_neur, "Neurons")

    handles = [
        mpatches.Patch(
            facecolor=REGION_COLORS_BOX[r],
            edgecolor="none",
            label=f"{REGION_LABELS_LOWER[r]} (n={donor_counts[r]})",
        )
        for r in REGION_ORDER
    ]
    leg = fig.legend(
        handles=handles,
        title="Region",
        loc="center left",
        bbox_to_anchor=(0.75, 0.50),
        frameon=False,
        fontsize=10.2,
        title_fontsize=12.0,
        handlelength=1.1,
        handleheight=1.1,
        labelspacing=0.85,
    )
    leg._legend_box.align = "left"
    fig.text(0.010, 0.985, "A", fontsize=17, fontweight="bold", ha="left", va="top")

    def _med(col: str, reg: str) -> float:
        return round(float(frac.loc[frac["region"] == reg, col].median()), 4)

    metrics = {
        "n_donors_cah": donor_counts["CaH"],
        "n_donors_pu": donor_counts["Pu"],
        "n_donors_nac": donor_counts["NAC"],
        "n_donors_ic": donor_counts["ic"],
        "n_donors_dfc": donor_counts["DFC"],
        "oligo_median_cah": _med("oligo", "CaH"),
        "oligo_median_pu": _med("oligo", "Pu"),
        "oligo_median_nac": _med("oligo", "NAC"),
        "oligo_median_ic": _med("oligo", "ic"),
        "oligo_median_dfc": _med("oligo", "DFC"),
        "astro_median_cah": _med("astro", "CaH"),
        "astro_median_pu": _med("astro", "Pu"),
        "astro_median_nac": _med("astro", "NAC"),
        "astro_median_ic": _med("astro", "ic"),
        "astro_median_dfc": _med("astro", "DFC"),
        "opc_median_cah": _med("opc", "CaH"),
        "microglia_median_cah": _med("microglia", "CaH"),
        "proj_neuron_median_cah": _med("proj_neuron", "CaH"),
        "proj_neuron_median_pu": _med("proj_neuron", "Pu"),
        "proj_neuron_median_nac": _med("proj_neuron", "NAC"),
        "proj_neuron_median_ic": _med("proj_neuron", "ic"),
        "proj_neuron_median_dfc": _med("proj_neuron", "DFC"),
        "interneuron_median_cah": _med("interneuron", "CaH"),
        "interneuron_median_dfc": _med("interneuron", "DFC"),
    }

    save_outputs(fig, out_dir, "fig2a", metrics)


if __name__ == "__main__":
    main()
