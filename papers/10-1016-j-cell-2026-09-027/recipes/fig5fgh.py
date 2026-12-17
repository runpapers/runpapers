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
"""Reproduce Figure 5F-H: Striatal SPN proportions across Pu, Ca, NAc shell, NAc core (5F;
6-section Dryad), NAc spatial organization of STRd D1 Striosome / STRd D1 Matrix / STRv D1
in #3 AP18 & #4 AP19 with zooms (5G), and KIRREL3 / TH cell-level expression proxy in
#3 AP18 & #4 AP19 with zooms (5H; raw subcellular BIL transcript spots are not archived).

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
    CLUSTER_CMAP,
    MERFISH_SECTIONS,
    SHORT_NAME_MAP,
    SIX_SECTION_ORDER,
    add_scalebar,
    get_dirs,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

# Exact bottom-to-top stacking order matching published Figure 5F bars
SPN_STACK_ORDER = [
    "STRd D2 Matrix MSN",
    "STRd D2 Striosome MSN",
    "STRd D1 Matrix MSN",
    "STRd D1 Striosome MSN",
    "STR D1D2 Hybrid MSN",
    "STRd D2 StrioMat Hybrid MSN",
    "STRv D2 MSN",
    "STRv D1 NUDAP MSN",
    "STRv D1 MSN",
]

FIG5F_REGIONS = [
    ("Pu", "Putamen"),
    ("Ca", "Caudate"),
    ("NAc\nshell", "NAC_shell"),
    ("NAc\ncore", "NAC_core"),
]

# Exact author NAc zoom boxes in transformed coordinates (from Global_spatialModule_focused_figures_mainFig5.ipynb)
NAC_ZOOMS = {
    "#3, AP18": (-10000.0, 1000.0, -1000.0, 10000.0),
    "#4, AP19": (1000.0, 12000.0, -2000.0, 9000.0),
}


def main() -> None:
    data_dir, out_dir = get_dirs()

    # 1. Load all 6 Dryad sections for Figure 5F SPN proportions
    obs_by_sec = {}
    xy_by_sec = {}
    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=(sec in ("#3, AP18", "#4, AP19")))
        obs_by_sec[sec] = obs
        if sec in ("#3, AP18", "#4, AP19"):
            xy_by_sec[sec] = transform_xy(xy_raw, sec)

    all_obs = pd.concat([obs_by_sec[s] for s in SIX_SECTION_ORDER], ignore_index=True)
    spn_all = all_obs[all_obs["Group"].astype(str).isin(SPN_STACK_ORDER)]

    props_6sec = {}
    for disp_r, raw_r in FIG5F_REGIONS:
        sub = spn_all[spn_all["GlobalSpatialModule_annotation"].astype(str) == raw_r]
        vc = sub["Group"].astype(str).value_counts(normalize=True) * 100.0
        props_6sec[raw_r] = {SHORT_NAME_MAP[g]: float(vc.get(g, 0.0)) for g in SPN_STACK_ORDER}

    # 2. Load KIRREL3 & TH expression for #3, AP18 and #4, AP19 (Figure 5H cell-level proxy)
    cnt_by_sec = {}
    kt_by_sec = {}
    for sec in ("#3, AP18", "#4, AP19"):
        cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
        kt_by_sec[sec] = load_merfish_gene_matrix(data_dir, sec, ["KIRREL3", "TH"], row_indices=None, use_raw=False)

    # -----------------------------------------------------------------------
    # Render Figure 5F-H composite
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(16.5, 7.2), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 2.35], wspace=0.22, left=0.05, right=0.98, top=0.90, bottom=0.10)

    # --- Panel F: Stacked SPN proportion barplot ---
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.35, 0.95], wspace=0.05)
    ax_f = fig.add_subplot(gs_f[0])
    x = np.arange(len(FIG5F_REGIONS))
    bot = np.zeros(len(FIG5F_REGIONS))
    for g in SPN_STACK_ORDER:
        sname = SHORT_NAME_MAP[g]
        vals = np.array([props_6sec[raw_r][sname] for _, raw_r in FIG5F_REGIONS])
        ax_f.bar(x, vals, width=0.98, bottom=bot, color=CLUSTER_CMAP[g], edgecolor="none", label=sname)
        bot += vals
    ax_f.set_xticks(x)
    ax_f.set_xticklabels([d for d, _ in FIG5F_REGIONS], fontsize=10.5)
    ax_f.set_ylabel("Percent (%)", fontsize=11)
    ax_f.set_ylim(0, 103)
    ax_f.set_title("SPN cell proportions", fontsize=12.5, pad=12)
    ax_f.spines[["top", "right"]].set_visible(False)
    ax_f.text(-0.28, 1.12, "F", transform=ax_f.transAxes, fontsize=16, fontweight="bold", va="top")

    ax_f_leg = fig.add_subplot(gs_f[1])
    ax_f_leg.axis("off")
    handles_f, labels_f = ax_f.get_legend_handles_labels()
    ax_f_leg.legend(handles_f[::-1], labels_f[::-1], loc="center left", frameon=False, fontsize=9.5, handlelength=1.2, handleheight=1.1)

    # --- Right block: Panel G (top) & Panel H (bottom) ---
    gs_gh = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1], hspace=0.24)

    # Panel G: STRd D1 Striosome, STRd D1 Matrix, STRv D1 inside NAc of #3 AP18 & #4 AP19 + zooms
    gs_g = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_gh[0], width_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.10)
    g_targets = [
        ("STRd D1 Striosome MSN", "STRd D1 Striosome", CLUSTER_CMAP["STRd D1 Striosome MSN"]),
        ("STRd D1 Matrix MSN", "STRd D1 Matrix", CLUSTER_CMAP["STRd D1 Matrix MSN"]),
        ("STRv D1 MSN", "STRv D1", CLUSTER_CMAP["STRv D1 MSN"]),
    ]
    g_axes = []
    rng = np.random.default_rng(0)

    for ci, sec in enumerate(("#3, AP18", "#4, AP19")):
        xy = xy_by_sec[sec]
        obs = obs_by_sec[sec]
        grp = obs["Group"].astype(str).to_numpy()
        reg = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
        cnt = cnt_by_sec[sec]
        in_nac = np.isin(reg, ["NAC_core", "NAC_shell"])
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        x0, x1, y0, y1 = NAC_ZOOMS[sec]

        # Overview
        ax = fig.add_subplot(gs_g[ci])
        g_axes.append(ax)
        bg = rng.choice(len(xy), size=min(len(xy), 90000), replace=False)
        ax.scatter(xy[bg, 0], xy[bg, 1], c="#f0f0f0", s=0.08, linewidths=0, rasterized=True, zorder=1)
        for g_full, _, col in g_targets:
            m = in_nac & (grp == g_full)
            ax.scatter(xy[m, 0], xy[m, 1], c=col, s=0.45, alpha=0.9, linewidths=0, rasterized=True, zorder=3)
        plot_contours(ax, cnt, lw=0.55, color="k")
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.6, ls="--", edgecolor="k", facecolor="none", zorder=15))
        ax.set_xlim(xmin - 600, xmax + 600)
        ax.set_ylim(ymax + 2500, ymin - 600)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")

        # Zoom inset (match Figure 5G visual balance: subtle grey background, smaller cyan, vivid red on top)
        axz = fig.add_subplot(gs_g[2 + ci])
        in_box = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        axz.scatter(xy[in_box][::2, 0], xy[in_box][::2, 1], c="#eeeeee", s=0.12, linewidths=0, rasterized=True, zorder=1)
        for g_full, _, col in g_targets:
            m = in_box & in_nac & (grp == g_full)
            sz_g = 0.80 if g_full == "STRd D1 Striosome MSN" else (1.0 if g_full == "STRd D1 Matrix MSN" else 1.45)
            al_g = 0.72 if g_full == "STRd D1 Striosome MSN" else 0.92
            zo_g = 2 if g_full == "STRd D1 Striosome MSN" else (3 if g_full == "STRd D1 Matrix MSN" else 4)
            axz.scatter(xy[m, 0], xy[m, 1], c=col, s=sz_g, alpha=al_g, linewidths=0, rasterized=True, zorder=zo_g)
        plot_contours(axz, cnt, lw=0.75, color="k", xlim=(x0, x1), ylim=(y0, y1))
        axz.set_xlim(x0, x1)
        axz.set_ylim(y1, y0)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            axz.invert_xaxis()
        axz.set_aspect("equal")
        axz.axis("off")

        # Region labels inside zooms
        if sec == "#3, AP18":
            axz.text(0.24, 0.48, "NAc\nshell", transform=axz.transAxes, fontsize=9.5, ha="center", va="center",
                     bbox=dict(facecolor="#bbbbbb", alpha=0.75, edgecolor="none", pad=1.5), zorder=16)
        else:
            axz.text(0.28, 0.68, "NAc\ncore", transform=axz.transAxes, fontsize=9.5, ha="center", va="center",
                     bbox=dict(facecolor="#bbbbbb", alpha=0.75, edgecolor="none", pad=1.5), zorder=16)
            axz.text(0.54, 0.24, "NAc\nshell", transform=axz.transAxes, fontsize=9.5, ha="center", va="center",
                     bbox=dict(facecolor="#bbbbbb", alpha=0.75, edgecolor="none", pad=1.5), zorder=16)

    g_axes[0].text(-0.18, 1.24, "G", transform=g_axes[0].transAxes, fontsize=16, fontweight="bold", va="top")
    leg_g = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=9, label=lbl) for _, lbl, col in g_targets]
    g_axes[0].legend(handles=leg_g, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.00), frameon=False, fontsize=9.5, columnspacing=0.8, handletextpad=0.3)

    # Panel H: KIRREL3 (#FFBF00) & TH (#1227E1) cell-level proxy in #3 AP18 & #4 AP19 + zooms
    gs_h = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_gh[1], width_ratios=[1.0, 1.0, 1.0, 1.0], wspace=0.10)
    h_axes = []
    kt_metrics = {}

    for ci, sec in enumerate(("#3, AP18", "#4, AP19")):
        xy = xy_by_sec[sec]
        cnt = cnt_by_sec[sec]
        kir = kt_by_sec[sec][:, 0]
        th = kt_by_sec[sec][:, 1]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        x0, x1, y0, y1 = NAC_ZOOMS[sec]

        # Highlight cells expressing KIRREL3 (gold) and TH-enriched clusters (blue)
        k_thr = float(np.percentile(kir[kir > 0], 55)) if np.any(kir > 0) else 0.5
        t_thr = float(np.percentile(th[th > 0], 70)) if np.any(th > 0) else 0.5
        m_kir = kir >= k_thr
        m_th = th >= t_thr
        kt_metrics[sec] = {
            "n_kirrel3_pos": int(np.sum(kir > 0)),
            "n_th_pos": int(np.sum(th > 0)),
            "kirrel3_mean_nac": float(kir[obs_by_sec[sec]["GlobalSpatialModule_annotation"].astype(str).isin(["NAC_core", "NAC_shell"]).to_numpy()].mean()),
            "th_mean_nac": float(th[obs_by_sec[sec]["GlobalSpatialModule_annotation"].astype(str).isin(["NAC_core", "NAC_shell"]).to_numpy()].mean()),
        }

        # Overview
        ax = fig.add_subplot(gs_h[ci])
        h_axes.append(ax)
        ax.scatter(xy[m_kir, 0], xy[m_kir, 1], c="#FFBF00", s=0.18, alpha=0.55, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(xy[m_th, 0], xy[m_th, 1], c="#1227E1", s=0.35, alpha=0.80, linewidths=0, rasterized=True, zorder=3)
        plot_contours(ax, cnt, lw=0.55, color="k")
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.6, ls="--", edgecolor="k", facecolor="none", zorder=15))
        ax.set_xlim(xmin - 600, xmax + 600)
        ax.set_ylim(ymax + 2800, ymin - 600)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        if ci == 1:
            sb_x = (xmin + 500.0) if MERFISH_SECTIONS[sec]["invert_x"] else (xmax - 10200.0)
            add_scalebar(ax, sb_x, ymax + 1900, 10000.0, label="1 cm", lw=2.0, fontsize=8.5, text_dy=-450)

        # Zoom inset
        axz = fig.add_subplot(gs_h[2 + ci])
        in_box = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        axz.scatter(xy[in_box & m_kir, 0], xy[in_box & m_kir, 1], c="#FFBF00", s=0.55, alpha=0.60, linewidths=0, rasterized=True, zorder=2)
        axz.scatter(xy[in_box & m_th, 0], xy[in_box & m_th, 1], c="#1227E1", s=1.05, alpha=0.85, linewidths=0, rasterized=True, zorder=3)
        plot_contours(axz, cnt, lw=0.75, color="k", xlim=(x0, x1), ylim=(y0, y1))
        axz.set_xlim(x0, x1)
        axz.set_ylim(y1 + 2200, y0)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            axz.invert_xaxis()
        axz.set_aspect("equal")
        axz.axis("off")
        if ci == 1:
            sb_x = x0 if MERFISH_SECTIONS[sec]["invert_x"] else (x1 - 2500.0)
            add_scalebar(axz, sb_x, y1 + 950, 2500.0, label="2.5 mm", lw=2.0, fontsize=8.5, text_dy=300)

    h_axes[0].text(-0.18, 1.24, "H", transform=h_axes[0].transAxes, fontsize=16, fontweight="bold", va="top")
    leg_h = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFBF00", markersize=9, label="KIRREL3"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1227E1", markersize=9, label="TH"),
    ]
    h_axes[0].legend(handles=leg_h, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.00), frameon=False, fontsize=10, handletextpad=0.3)

    fig.savefig(out_dir / "fig5fgh.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "fig5f_spn_proportions_6sec_pct": props_6sec,
        "fig5f_pu_d2_matrix_pct": props_6sec["Putamen"]["STRd D2 Matrix"],
        "fig5f_pu_d2_striosome_pct": props_6sec["Putamen"]["STRd D2 Striosome"],
        "fig5f_ca_d2_matrix_pct": props_6sec["Caudate"]["STRd D2 Matrix"],
        "fig5f_nac_core_strv_d1_pct": props_6sec["NAC_core"]["STRv D1"],
        "fig5f_nac_core_strv_d2_pct": props_6sec["NAC_core"]["STRv D2"],
        "fig5f_nac_shell_strv_d1_pct": props_6sec["NAC_shell"]["STRv D1"],
        "fig5f_nac_shell_strv_d2_pct": props_6sec["NAC_shell"]["STRv D2"],
        "fig5h_cell_level_proxy": kt_metrics,
        "fig5h_note": "Cell-level Dryad MERFISH+ proxy; raw subcellular transcript spots are not in public Dryad/Zenodo archives.",
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
