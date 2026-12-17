#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figures S16E-G (Berackey et al., Cell 2026):
  - S16E: Stacked barplot of 13 striatal interneuron subtypes across Human, Macaque, and Marmoset.
  - S16F: Human vs Macaque MGE/CGE striatal interneuron proportion scatter (log-log, +/- SE, Pearson r).
  - S16G: Human vs Marmoset MGE/CGE striatal interneuron proportion scatter (log-log, +/- SE, Pearson r).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    INTERNEURON_COLORS_13,
    STRIATAL_INTERNEURONS_13,
    get_data_and_out_dirs,
    read_h5_obs_and_spatial,
    save_metrics,
)


def per_section_interneuron_stats(section_groups_list):
    """Compute per-section interneuron % matrix -> mean, SE across sections, and pooled %."""
    rows = []
    pooled = {ct: 0 for ct in STRIATAL_INTERNEURONS_13}
    for grps in section_groups_list:
        in_m = np.isin(grps, STRIATAL_INTERNEURONS_13)
        n = int(in_m.sum())
        if n < 20:
            continue
        vc = pd.Series(grps[in_m]).value_counts()
        row = {}
        for ct in STRIATAL_INTERNEURONS_13:
            c = int(vc.get(ct, 0))
            pooled[ct] += c
            row[ct] = 100.0 * c / n
        rows.append(row)
    df = pd.DataFrame(rows)
    tot = sum(pooled.values())
    pooled_pct = {ct: 100.0 * pooled[ct] / max(1, tot) for ct in STRIATAL_INTERNEURONS_13}
    mean_pct = {ct: float(df[ct].mean()) for ct in STRIATAL_INTERNEURONS_13}
    se_pct = {ct: float(df[ct].std(ddof=1) / np.sqrt(len(df))) if len(df) > 1 else 0.0 for ct in STRIATAL_INTERNEURONS_13}
    return pooled_pct, mean_pct, se_pct, len(df), tot


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # 1. Human (6 MERFISH+ sections, striatum = Caudate + Putamen + NAC_shell + NAC_core)
    h_secs = []
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, _ = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        in_str = obs["GlobalSpatialModule_annotation"].astype(str).isin(["Caudate", "Putamen", "NAC_shell", "NAC_core"]).to_numpy()
        h_secs.append(obs["Group"].astype(str).to_numpy()[in_str])
    h_pool, h_mean, h_se, n_h_sec, n_h_tot = per_section_interneuron_stats(h_secs)

    # 2. Macaque (STR == True & qc_pass == True, grouped by slab_plane_label)
    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
    ms = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label"])
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = mm.merge(ms, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"] & mdf["STR"]].copy()
    m_secs = [sub["Group"].astype(str).to_numpy() for _, sub in mdf.groupby("slab_plane_label")]
    m_pool, m_mean, m_se, n_m_sec, n_m_tot = per_section_interneuron_stats(m_secs)

    # 3. Marmoset (STR == True & qc_pass == True, grouped by brain_section_label)
    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xa, on="cell_label").merge(xc, on="cell_label")
    xdf = xdf[xdf["qc_pass"] & xdf["STR"]].copy()
    x_secs = [sub["Group"].astype(str).to_numpy() for _, sub in xdf.groupby("brain_section_label")]
    x_pool, x_mean, x_se, n_x_sec, n_x_tot = per_section_interneuron_stats(x_secs)

    # Correlations (linear Pearson r across the 13 types: pooled and mean-across-sections; plus log10 r)
    hv = np.array([h_pool[ct] for ct in STRIATAL_INTERNEURONS_13])
    mv = np.array([m_pool[ct] for ct in STRIATAL_INTERNEURONS_13])
    xv = np.array([x_pool[ct] for ct in STRIATAL_INTERNEURONS_13])
    hm_v = np.array([h_mean[ct] for ct in STRIATAL_INTERNEURONS_13])
    mm_v = np.array([m_mean[ct] for ct in STRIATAL_INTERNEURONS_13])
    xm_v = np.array([x_mean[ct] for ct in STRIATAL_INTERNEURONS_13])
    r_hm_lin, p_hm_lin = pearsonr(hv, mv)
    r_hx_lin, p_hx_lin = pearsonr(hv, xv)
    r_hm_mean, _ = pearsonr(hm_v, mm_v)
    r_hx_mean, _ = pearsonr(hm_v, xm_v)
    pos_hm = (hv > 0) & (mv > 0)
    pos_hx = (hv > 0) & (xv > 0)
    r_hm_log, _ = pearsonr(np.log10(hv[pos_hm]), np.log10(mv[pos_hm]))
    r_hx_log, _ = pearsonr(np.log10(hv[pos_hx]), np.log10(xv[pos_hx]))

    # --- Render composite S16E | S16F | S16G ---
    fig = plt.figure(figsize=(15.5, 5.2), dpi=300)
    fig.text(0.01, 0.93, "E", fontsize=16, fontweight="bold")
    fig.text(0.45, 0.93, "F", fontsize=16, fontweight="bold")
    fig.text(0.73, 0.93, "G", fontsize=16, fontweight="bold")

    # S16E stacked barplot
    ax_e = fig.add_axes([0.06, 0.18, 0.16, 0.65])
    sp_labels = ["Human", "Macaque", "Marmoset"]
    sp_dicts = [h_pool, m_pool, x_pool]
    xp = np.arange(3)
    bot = np.zeros(3, dtype=np.float64)
    for ct in STRIATAL_INTERNEURONS_13:
        vals = np.array([d[ct] for d in sp_dicts])
        ax_e.bar(xp, vals, bottom=bot, width=0.96, color=INTERNEURON_COLORS_13[ct], edgecolor="none")
        bot += vals
    ax_e.set_xticks(xp)
    ax_e.set_xticklabels(sp_labels, rotation=40, ha="right", fontsize=10)
    ax_e.set_ylabel("Percent (%)", fontsize=10.5)
    ax_e.set_ylim(0, 102)
    ax_e.set_title("Relative abundance of striatal interneurons\nin human and non-human primates", fontsize=10, pad=8)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)

    ax_le = fig.add_axes([0.23, 0.20, 0.21, 0.62])
    for idx_ct, ct in enumerate(reversed(STRIATAL_INTERNEURONS_13)):
        yy = 13 - idx_ct
        ax_le.add_patch(patches.Rectangle((0.0, yy - 0.35), 0.08, 0.72, facecolor=INTERNEURON_COLORS_13[ct]))
        ax_le.text(0.11, yy, ct, va="center", fontsize=7.8)
    ax_le.set_xlim(-0.02, 1.5); ax_le.set_ylim(0.2, 13.8); ax_le.axis("off")

    # S16F (Human vs Macaque) & S16G (Human vs Marmoset)
    for idx_s, (ax_rect, y_pool, y_se, sp_nm, r_val) in enumerate([
        ([0.50, 0.16, 0.20, 0.68], m_pool, m_se, "Macaque", r_hm_lin),
        ([0.78, 0.16, 0.20, 0.68], x_pool, x_se, "Marmoset", r_hx_lin),
    ]):
        ax_s = fig.add_axes(ax_rect)
        xs = np.array([h_pool[ct] for ct in STRIATAL_INTERNEURONS_13])
        ys = np.array([y_pool[ct] for ct in STRIATAL_INTERNEURONS_13])
        xe = np.array([h_se[ct] for ct in STRIATAL_INTERNEURONS_13])
        ye = np.array([y_se[ct] for ct in STRIATAL_INTERNEURONS_13])
        ok = (xs > 0) & (ys > 0)
        lo = min(xs[ok].min(), ys[ok].min()) * 0.5
        hi = max(xs[ok].max(), ys[ok].max()) * 1.4
        ax_s.plot([lo, hi], [lo, hi], "k--", lw=1.3, zorder=1)
        for i_ct, ct in enumerate(STRIATAL_INTERNEURONS_13):
            if not ok[i_ct]:
                continue
            col = INTERNEURON_COLORS_13[ct]
            ax_s.scatter(xs[i_ct], ys[i_ct], s=42, facecolor="k", edgecolor="k", zorder=3)
            ax_s.errorbar(xs[i_ct], ys[i_ct], xerr=min(xe[i_ct], xs[i_ct] * 0.85), yerr=min(ye[i_ct], ys[i_ct] * 0.85),
                          fmt="o", ms=3.5, color=col, ecolor=col, elinewidth=1.4, zorder=4)
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(lo, hi)
        ax_s.set_ylim(lo, hi)
        ax_s.set_xlabel("MGE-CGE proportion in Human", fontsize=9.5)
        ax_s.set_ylabel(f"MGE-CGE proportion in {sp_nm}", fontsize=9.5)
        ax_s.set_title(f"correlation: {r_val:.2f}", loc="right", fontsize=11, pad=6)

    fig.savefig(out_dir / "figs16efg.png", dpi=300)
    plt.close(fig)

    metrics = {
        "n_sections": {"Human": n_h_sec, "Macaque": n_m_sec, "Marmoset": n_x_sec},
        "n_interneurons_pooled": {"Human": n_h_tot, "Macaque": n_m_tot, "Marmoset": n_x_tot},
        "r_human_vs_macaque_linear": round(float(r_hm_lin), 4),
        "r_human_vs_macaque_mean_sec_linear": round(float(r_hm_mean), 4),
        "r_human_vs_macaque_log10": round(float(r_hm_log), 4),
        "r_human_vs_marmoset_linear": round(float(r_hx_lin), 4),
        "r_human_vs_marmoset_mean_sec_linear": round(float(r_hx_mean), 4),
        "r_human_vs_marmoset_log10": round(float(r_hx_log), 4),
        "Human_pct": {ct: round(h_pool[ct], 3) for ct in STRIATAL_INTERNEURONS_13},
        "Macaque_pct": {ct: round(m_pool[ct], 3) for ct in STRIATAL_INTERNEURONS_13},
        "Marmoset_pct": {ct: round(x_pool[ct], 3) for ct in STRIATAL_INTERNEURONS_13},
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
