#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S8A-C: Non-neuronal classes across 6 subregions (S8A), OPC-Oligo
subtypes across 6 subregions (S8B), and Vascular / Astro-Epen / Immune subtypes across
ALL + 6 sections (S8C).

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from _track2_common import (
    CLASS_CMAP,
    CLUSTER_CMAP,
    SIX_SECTION_ORDER,
    get_dirs,
    load_merfish_obs_spatial,
    write_metrics,
)

S8_REGIONS = [
    ("Putamen", ["Putamen"], SIX_SECTION_ORDER),
    ("Caudate", ["Caudate"], ["#3, AP18", "#1, AP18", "#4, AP19", "#4, AP26", "#1, AP34"]),
    ("NAc", ["NAC_core", "NAC_shell"], ["#3, AP18", "#1, AP18", "#4, AP19"]),
    ("GPe", ["GPe"], ["#4, AP26", "#3, AP34", "#1, AP34"]),
    ("GPi", ["GPi"], ["#4, AP26", "#3, AP34", "#1, AP34"]),
    ("White matter", ["White_matter"], SIX_SECTION_ORDER),
]


def main() -> None:
    data_dir, out_dir = get_dirs()

    obs_by_sec = {}
    for sec in SIX_SECTION_ORDER:
        obs, _ = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)
        obs_by_sec[sec] = obs
    all_obs = pd.concat([obs_by_sec[s] for s in SIX_SECTION_ORDER], ignore_index=True)

    # S8A & S8B: Per-region abundance-ordered stacks (matching author value_counts order!)
    s8a_data, s8a_order = {}, {}
    s8b_data, s8b_order = {}, {}
    nn_all = all_obs[all_obs["Neighborhood"] == "Nonneuron"]
    ol_all = all_obs[all_obs["Class"] == "OPC-Oligo"]

    for rname, rvals, rsecs in S8_REGIONS:
        sub_nn = nn_all[nn_all["GlobalSpatialModule_annotation"].astype(str).isin(rvals)]
        vc_nn = sub_nn["Class"].value_counts(normalize=True) * 100.0
        order_nn = list(vc_nn.index.astype(str))
        s8a_order[rname] = order_nn
        s8a_data[rname] = {"ALL": {k: float(vc_nn.get(k, 0.0)) for k in order_nn}}
        for s in rsecs:
            sub_s = obs_by_sec[s]
            sub_s = sub_s[(sub_s["Neighborhood"] == "Nonneuron") & (sub_s["GlobalSpatialModule_annotation"].astype(str).isin(rvals))]
            vc_s = sub_s["Class"].value_counts(normalize=True) * 100.0
            s8a_data[rname][s] = {k: float(vc_s.get(k, 0.0)) for k in order_nn}

        sub_ol = ol_all[ol_all["GlobalSpatialModule_annotation"].astype(str).isin(rvals)]
        vc_ol = sub_ol["Group"].value_counts(normalize=True) * 100.0
        order_ol = list(vc_ol.index.astype(str))
        s8b_order[rname] = order_ol
        s8b_data[rname] = {"ALL": {k: float(vc_ol.get(k, 0.0)) for k in order_ol}}
        for s in rsecs:
            sub_s = obs_by_sec[s]
            sub_s = sub_s[(sub_s["Class"] == "OPC-Oligo") & (sub_s["GlobalSpatialModule_annotation"].astype(str).isin(rvals))]
            vc_s = sub_s["Group"].value_counts(normalize=True) * 100.0
            s8b_data[rname][s] = {k: float(vc_s.get(k, 0.0)) for k in order_ol}

    # S8C: Vascular, Astro-Epen, Immune subtypes across ALL + 6 sections
    s8c_specs = [
        ("Vascular subtypes", "Vascular", ["Endo", "Pericyte", "SMC", "VLMC"],
         {"Endo": "#009dff", "Pericyte": "#f032e6", "SMC": "#b2f705", "VLMC": "#f7810b"}),
        ("Astro-Epen subtypes", "Astro-Epen", ["Astrocyte", "ImAstro", "Ependymal"],
         {"Astrocyte": "#e6a40a", "ImAstro": "#0000FF", "Ependymal": "#8F6B04"}),
        ("Immune subtypes", "Immune", ["Microglia", "B cells", "BAM", "Monocyte", "T cells"],
         {"Microglia": "#B02169", "B cells": "#59691F", "BAM": "#000075", "Monocyte": "#e6194B", "T cells": "#835019"}),
    ]
    s8c_data = {}
    for title, cls_name, cats, _ in s8c_specs:
        sub_c = all_obs[all_obs["Class"] == cls_name]
        vc_c = sub_c["Group"].value_counts(normalize=True) * 100.0
        d_c = {"ALL": {k: float(vc_c.get(k, 0.0)) for k in cats}}
        for s in SIX_SECTION_ORDER:
            sub_s = obs_by_sec[s]
            sub_s = sub_s[sub_s["Class"] == cls_name]
            vc_s = sub_s["Group"].value_counts(normalize=True) * 100.0
            d_c[s] = {k: float(vc_s.get(k, 0.0)) for k in cats}
        s8c_data[cls_name] = d_c

    # -----------------------------------------------------------------------
    # Render Figure S8A-C
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(15.5, 9.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.0, 1.0, 1.05], hspace=0.58, left=0.05, right=0.86, top=0.94, bottom=0.09)

    width_ratios = [len(rsecs) + 1 for _, _, rsecs in S8_REGIONS]

    # Row 1: S8A
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[0], width_ratios=width_ratios, wspace=0.28)
    for idx, (rname, _, rsecs) in enumerate(S8_REGIONS):
        ax = fig.add_subplot(gs_a[idx])
        cols = ["ALL"] + rsecs
        x = np.arange(len(cols))
        bot = np.zeros(len(cols))
        for cat in s8a_order[rname]:
            vals = np.array([s8a_data[rname][c][cat] for c in cols])
            ax.bar(x, vals, width=0.98, bottom=bot, color=CLASS_CMAP[cat], edgecolor="none")
            bot += vals
        ax.set_xticks(x)
        ax.set_xticklabels(cols, rotation=90, fontsize=7)
        ax.set_ylim(0, 102)
        ax.set_title(rname, fontsize=8.5, pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Percent (%)", fontsize=8.5)
            ax.text(-0.35, 1.15, "A", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
        if idx == 5:
            leg = [patches.Patch(color=CLASS_CMAP[k], label=k) for k in ["Immune", "Astro-Epen", "Vascular", "OPC-Oligo"]]
            ax.legend(handles=leg, title="Non-neuronal cells", loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=8, title_fontsize=9)

    # Row 2: S8B
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[1], width_ratios=width_ratios, wspace=0.28)
    for idx, (rname, _, rsecs) in enumerate(S8_REGIONS):
        ax = fig.add_subplot(gs_b[idx])
        cols = ["ALL"] + rsecs
        x = np.arange(len(cols))
        bot = np.zeros(len(cols))
        for cat in s8b_order[rname]:
            vals = np.array([s8b_data[rname][c][cat] for c in cols])
            ax.bar(x, vals, width=0.98, bottom=bot, color=CLUSTER_CMAP[cat], edgecolor="none")
            bot += vals
        ax.set_xticks(x)
        ax.set_xticklabels(cols, rotation=90, fontsize=7)
        ax.set_ylim(0, 102)
        ax.set_title(rname, fontsize=8.5, pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Percent (%)", fontsize=8.5)
            ax.text(-0.35, 1.15, "B", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
        if idx == 5:
            leg = [patches.Patch(color=CLUSTER_CMAP[k], label=k) for k in ["COP", "Oligo PLEKHG1", "OPC", "ImOligo", "Oligo OPALIN"]]
            ax.legend(handles=leg, title="OPC-Oligo subtypes", loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=8, title_fontsize=9)

    # Row 3: S8C
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2], wspace=0.72)
    cols_c = ["ALL"] + SIX_SECTION_ORDER
    xc = np.arange(len(cols_c))
    disp_label = {"B cells": "B cell", "T cells": "T cell"}
    for idx, (title, cls_name, cats, cmap_c) in enumerate(s8c_specs):
        ax = fig.add_subplot(gs_c[idx])
        bot = np.zeros(len(cols_c))
        for cat in cats:
            vals = np.array([s8c_data[cls_name][c][cat] for c in cols_c])
            ax.bar(xc, vals, width=0.98, bottom=bot, color=cmap_c[cat], edgecolor="none", label=disp_label.get(cat, cat))
            bot += vals
        ax.set_xticks(xc)
        ax.set_xticklabels(cols_c, rotation=90, fontsize=7.5)
        ax.set_ylim(0, 102)
        ax.set_ylabel("Percent (%)", fontsize=8.5)
        ax.set_title(title, fontsize=9, pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        hc, lc = ax.get_legend_handles_labels()
        ax.legend(hc[::-1], lc[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8, handlelength=1.0)
        if idx == 0:
            ax.text(-0.32, 1.15, "C", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(out_dir / "figs8abc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "figs8a_all_by_region": {r: s8a_data[r]["ALL"] for r, _, _ in S8_REGIONS},
        "figs8a_stack_order_by_region": s8a_order,
        "figs8b_all_by_region": {r: s8b_data[r]["ALL"] for r, _, _ in S8_REGIONS},
        "figs8b_stack_order_by_region": s8b_order,
        "figs8c_all_by_class": {c: s8c_data[c]["ALL"] for _, c, _, _ in s8c_specs},
        "figs8b_wm_plekhg1_pct": s8b_data["White matter"]["ALL"]["Oligo PLEKHG1"],
        "figs8b_putamen_plekhg1_pct": s8b_data["Putamen"]["ALL"]["Oligo PLEKHG1"],
        "figs8b_gpi_bottom_subtype": s8b_order["GPi"][0],
        "figs8b_wm_bottom_subtype": s8b_order["White matter"][0],
        "figs8b_putamen_bottom_subtype": s8b_order["Putamen"][0],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
