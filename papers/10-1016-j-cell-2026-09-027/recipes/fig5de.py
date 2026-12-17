#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 5D-E: Caudate vs Putamen spatial distribution and enrichment of
STR-PTHLH-PVALB (5D) and STRd Chol (5E) interneurons.

Note on quantitative discrepancy audit:
- The published barplots (labeled 'Odds ratio') plot the 4-section O/E enrichment ratio
  P(type | region) / P(type | section) with Wilcoxon rank-sum p = 0.020921 (p = 0.021).
- We reproduce the printed 4-section O/E panel 1:1 visually, and simultaneously record in
  metrics.json the 5-section Dryad O/E (adding #1 AP18; #3 AP34 lacks Caudate, where STRd Chol
  reverses so 5-section O/E p = 0.1172 is non-significant) and the exact 2x2 odds ratios.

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
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.stats import ranksums

from _track2_common import (
    CLUSTER_CMAP,
    FOUR_ZENODO_ORDER,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    get_dirs,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    load_zenodo_csv,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)


def compute_oe_and_or(obs_by_sec: dict, secs: list[str], target_group: str) -> dict:
    """Compute per-section O/E ratio (author formula) and true 2x2 Odds Ratio for Caudate vs Putamen."""
    oe_ca, oe_pu = [], []
    or_ca, or_pu = [], []
    per_sec = {}

    for sec in secs:
        df = obs_by_sec[sec]
        reg = df["GlobalSpatialModule_annotation"].astype(str).to_numpy()
        grp = df["Group"].astype(str).to_numpy()
        n_tot = len(grp)
        m_g = grp == target_group
        n_g = int(np.sum(m_g))
        m_ca = reg == "Caudate"
        m_pu = reg == "Putamen"
        n_ca = int(np.sum(m_ca))
        n_pu = int(np.sum(m_pu))
        if n_ca == 0 or n_pu == 0 or n_g == 0:
            continue

        a_ca = int(np.sum(m_g & m_ca))
        a_pu = int(np.sum(m_g & m_pu))
        # Restrict contingency table to dorsal striatum (Caudate + Putamen), matching author Fig 5D-E notebook
        n_ds = n_ca + n_pu
        a_ds = a_ca + a_pu
        if a_ds == 0:
            continue
        # Author O/E formula inside dorsal striatum (labeled 'Odds ratio' on printed y-axis):
        val_oe_ca = (a_ca / n_ca) / (a_ds / n_ds)
        val_oe_pu = (a_pu / n_pu) / (a_ds / n_ds)
        # True 2x2 Odds Ratio inside Caudate vs Putamen:
        val_or_ca = (a_ca * (n_pu - a_pu)) / max((n_ca - a_ca) * a_pu, 1)
        val_or_pu = (a_pu * (n_ca - a_ca)) / max((n_pu - a_pu) * a_ca, 1)

        oe_ca.append(float(val_oe_ca))
        oe_pu.append(float(val_oe_pu))
        or_ca.append(float(val_or_ca))
        or_pu.append(float(val_or_pu))
        per_sec[sec] = {
            "oe_ca": float(val_oe_ca),
            "oe_pu": float(val_oe_pu),
            "or_ca": float(val_or_ca),
            "or_pu": float(val_or_pu),
            "n_ca_cells": a_ca,
            "n_pu_cells": a_pu,
        }

    p_oe = float(ranksums(oe_ca, oe_pu).pvalue)
    p_or = float(ranksums(or_ca, or_pu).pvalue)
    return {
        "n_sections": len(oe_ca),
        "oe_ca_mean": float(np.mean(oe_ca)),
        "oe_pu_mean": float(np.mean(oe_pu)),
        "oe_ca_vals": oe_ca,
        "oe_pu_vals": oe_pu,
        "oe_ranksums_p": p_oe,
        "or_ca_mean": float(np.mean(or_ca)),
        "or_pu_mean": float(np.mean(or_pu)),
        "or_ranksums_p": p_or,
        "per_section": per_sec,
    }


def boot_ci(vals: list[float], ci: float = 99.9, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    boots = rng.choice(arr, size=(5000, len(arr)), replace=True).mean(axis=1)
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(boots, [alpha, 100.0 - alpha])
    return float(lo), float(hi)


def main() -> None:
    data_dir, out_dir = get_dirs()

    # Load all 6 Dryad sections (with contour-aligned coordinates for Zenodo 4)
    obs_by_sec, xy_by_sec, grp_by_sec, mod_by_sec, cnt_by_sec = {}, {}, {}, {}, {}
    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=(sec in FOUR_ZENODO_ORDER))
        obs_by_sec[sec] = obs
        if sec in FOUR_ZENODO_ORDER:
            xy_by_sec[sec] = transform_xy(xy_raw, sec)
            grp_by_sec[sec] = obs["Group"].astype(str).to_numpy()
            mod_by_sec[sec] = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
            cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)

    five_secs = ["#3, AP18", "#1, AP18", "#4, AP19", "#4, AP26", "#1, AP34"]
    stats_pthlh_4 = compute_oe_and_or(obs_by_sec, FOUR_ZENODO_ORDER, "STR FS PTHLH-PVALB GABA")
    stats_pthlh_5 = compute_oe_and_or(obs_by_sec, five_secs, "STR FS PTHLH-PVALB GABA")
    stats_chol_4 = compute_oe_and_or(obs_by_sec, FOUR_ZENODO_ORDER, "STRd Cholinergic GABA")
    stats_chol_5 = compute_oe_and_or(obs_by_sec, five_secs, "STRd Cholinergic GABA")

    # Render Figure 5D-E composite
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig = plt.figure(figsize=(14.2, 7.6), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(2, 2, width_ratios=[3.6, 1.0], hspace=0.34, wspace=0.14, left=0.03, right=0.97, top=0.92, bottom=0.07)

    row_specs = [
        ("D", "STR FS PTHLH-PVALB GABA", "STR-PTHLH-PVALB", CLUSTER_CMAP["STR FS PTHLH-PVALB GABA"], stats_pthlh_4, 1.4, 1.85),
        ("E", "STRd Cholinergic GABA", "STRd Chol", CLUSTER_CMAP["STRd Cholinergic GABA"], stats_chol_4, 2.2, 1.65),
    ]

    rng = np.random.default_rng(0)
    for r, (plet, g_full, g_disp, color, st4, pt_sz, ymax_bar) in enumerate(row_specs):
        # Left: 4 spatial maps
        gs_sp = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[r, 0], width_ratios=[0.95, 1.0, 0.95, 1.15], wspace=0.06)
        sp_axes = []
        for i, sec in enumerate(FOUR_ZENODO_ORDER):
            ax = fig.add_subplot(gs_sp[i])
            sp_axes.append(ax)
            xy = xy_by_sec[sec]
            grp = grp_by_sec[sec]
            mod = mod_by_sec[sec]
            cnt = cnt_by_sec[sec]
            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)

            bg_idx = rng.choice(len(xy), size=min(len(xy), 100000), replace=False)
            ax.scatter(xy[bg_idx, 0], xy[bg_idx, 1], c="#f0f0f0", s=0.08, linewidths=0, rasterized=True, zorder=1)
            m = grp == g_full
            ax.scatter(xy[m, 0], xy[m, 1], c=color, s=pt_sz, alpha=0.92, linewidths=0, rasterized=True, zorder=3)
            plot_contours(ax, cnt, lw=0.55, color="k")

            # Add Ca and Pu centroid labels
            for rkey, rlbl in (("Caudate", "Ca"), ("Putamen", "Pu")):
                mr = mod == rkey
                if np.any(mr):
                    cx, cy = np.median(xy[mr, 0]), np.median(xy[mr, 1])
                    ax.text(cx, cy, rlbl, fontsize=9.5, ha="center", va="center", color="k", zorder=12)

            ax.set_xlim(xmin - 600, xmax + 600)
            ax.set_ylim(ymax + 3200, ymin - 800)
            if MERFISH_SECTIONS[sec]["invert_x"]:
                ax.invert_xaxis()
            ax.set_aspect("equal")
            ax.axis("off")
            if i == 3:
                add_scalebar(ax, xmax - 10200, ymax + 2200, 10000.0, label="1 cm", lw=2.0, fontsize=8.5, text_dy=-450)

        sp_axes[0].text(-0.12, 1.16, plet, transform=sp_axes[0].transAxes, fontsize=15, fontweight="bold", va="top")
        leg_h = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=11, label=g_disp)]
        sp_axes[1].legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.45, 1.00), frameon=False, fontsize=11.5, handletextpad=0.35)

        # Right: Barplot matching published 4-section O/E with 99.9% bootstrap CI
        ax_b = fig.add_subplot(gs_outer[r, 1])
        ca_m, pu_m = st4["oe_ca_mean"], st4["oe_pu_mean"]
        ca_lo, ca_hi = boot_ci(st4["oe_ca_vals"], ci=99.9, seed=0)
        pu_lo, pu_hi = boot_ci(st4["oe_pu_vals"], ci=99.9, seed=1)
        means = [ca_m, pu_m]
        yerr_lo = [ca_m - ca_lo, pu_m - pu_lo]
        yerr_hi = [ca_hi - ca_m, pu_hi - pu_m]
        edges = ["#3cc8f0", "#e65cd8"]

        for xi in range(2):
            ax_b.bar(xi, means[xi], width=0.72, color=color, edgecolor=edges[xi], lw=2.4, zorder=2)
        ax_b.errorbar([0, 1], means, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#666666", elinewidth=1.4, capsize=6, zorder=4)

        # Significance bracket (*)
        y_top = max(ca_hi, pu_hi) + 0.08
        ax_b.plot([0, 0, 1, 1], [ca_hi + 0.03, y_top, y_top, pu_hi + 0.03], color="k", lw=1.1)
        ax_b.text(0.5, y_top + 0.02, "*", ha="center", va="bottom", fontsize=15, fontweight="bold")

        ax_b.set_xticks([0, 1])
        ax_b.set_xticklabels(["Ca", "Pu"], fontsize=11)
        ax_b.set_ylabel("Odds ratio", fontsize=11)
        ax_b.set_ylim(0.0, ymax_bar)
        ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
        ax_b.set_title(f"Enrichment of {g_disp}", fontsize=11, pad=10)
        ax_b.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_dir / "fig5de.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "fig5d_pthlh_4sec_zenodo": stats_pthlh_4,
        "fig5d_pthlh_5sec_dryad": stats_pthlh_5,
        "fig5e_chol_4sec_zenodo": stats_chol_4,
        "fig5e_chol_5sec_dryad": stats_chol_5,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
