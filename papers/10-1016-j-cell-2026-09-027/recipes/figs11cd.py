#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure S11C-D: CALB1 RNA expression across 9 striatal SPN subtypes comparing
MERFISH+ vs human snRNA-seq (S11C) and CALB1 spatial expression maps in #4, AP26 and #1, AP34 (S11D).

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
import pandas as pd
import seaborn as sns

from _track2_common import (
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    get_dirs,
    load_hmba_snrna_genes,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    log2_cpm1_to_ln_cp10k1,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

# Exact 9 SPN subtypes in published Figure S11C order: (display_label, merfish_group, hmba_group)
SPN_SPECS = [
    ("STR\nD1D2\neSPN", "STR D1D2 Hybrid MSN", "STR D1D2 eSPN"),
    ("STRd\nD1 Matrix\nSPN", "STRd D1 Matrix MSN", "STRd D1 Matrix SPN"),
    ("STRd\nD1 Striosome\nSPN", "STRd D1 Striosome MSN", "STRd D1 Striosome SPN"),
    ("STRd\nD2 Matrix\nSPN", "STRd D2 Matrix MSN", "STRd D2 Matrix SPN"),
    ("STR D2\nSMYD2\n-HTR7 SPN", "STRd D2 StrioMat Hybrid MSN", "STR D2 SMYD2-HTR7 SPN"),
    ("STRd\nD2 Striosome\nSPN", "STRd D2 Striosome MSN", "STRd D2 Striosome SPN"),
    ("STRv\nD1 SPN", "STRv D1 MSN", "STRv D1 SPN"),
    ("STRv\nD1 NUDAP\neSPN", "STRv D1 NUDAP MSN", "STRv D1 NUDAP eSPN"),
    ("STRv\nD2 SPN", "STRv D2 MSN", "STRv D2 SPN"),
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    mer_map = {m: lbl for lbl, m, _ in SPN_SPECS}
    hmba_map = {h: lbl for lbl, _, h in SPN_SPECS}

    # 1. Load MERFISH+ CALB1 across all 6 sections for the 9 SPN subtypes
    #    plus full-section spatial maps for #4, AP26 and #1, AP34
    mer_rows = []
    sp_xy, sp_val, sp_cnt = {}, {}, {}

    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=True)
        grp = obs["Group"].astype(str).to_numpy()
        if sec in ("#4, AP26", "#1, AP34"):
            vals_all = load_merfish_gene_matrix(data_dir, sec, ["CALB1"], row_indices=None, use_raw=False)[:, 0]
            sp_xy[sec] = transform_xy(xy_raw, sec)
            sp_val[sec] = vals_all
            sp_cnt[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
            m = np.isin(grp, list(mer_map.keys()))
            if np.any(m):
                mer_rows.append(
                    pd.DataFrame({"subtype": [mer_map[g] for g in grp[m]], "expr": vals_all[m], "modality": "MERFISH+"})
                )
        else:
            m = np.isin(grp, list(mer_map.keys()))
            ridx = np.nonzero(m)[0]
            if len(ridx) > 0:
                vals = load_merfish_gene_matrix(data_dir, sec, ["CALB1"], row_indices=ridx, use_raw=False)[:, 0]
                mer_rows.append(
                    pd.DataFrame({"subtype": [mer_map[g] for g in grp[ridx]], "expr": vals, "modality": "MERFISH+"})
                )

    df_mer = pd.concat(mer_rows, ignore_index=True)

    # 2. Load HMBA human snRNA-seq CALB1 (ln(1+CP10K))
    expr_log2, groups_h, _ = load_hmba_snrna_genes(data_dir, ["CALB1"], target_groups=list(hmba_map.keys()))
    expr_ln = log2_cpm1_to_ln_cp10k1(expr_log2)[:, 0]
    df_sn = pd.DataFrame({"subtype": [hmba_map[g] for g in groups_h], "expr": expr_ln, "modality": "snRNA-seq"})
    df_all = pd.concat([df_mer, df_sn], ignore_index=True)

    # Summary stats
    stats = {}
    for lbl, _, _ in SPN_SPECS:
        key = lbl.replace("\n", " ")
        stats[key] = {}
        for mod in ("MERFISH+", "snRNA-seq"):
            sub = df_all[(df_all["subtype"] == lbl) & (df_all["modality"] == mod)]["expr"]
            stats[key][mod] = {
                "n": int(len(sub)),
                "median": float(sub.median()) if len(sub) else None,
                "mean": float(sub.mean()) if len(sub) else None,
                "q75": float(sub.quantile(0.75)) if len(sub) else None,
            }

    # Render Figure S11C-D composite
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(17.0, 4.7), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.32, 1.18], wspace=0.17, left=0.045, right=0.985, top=0.82, bottom=0.20)

    # Panel C: Paired MERFISH+ vs snRNA-seq boxen plot
    ax_c = fig.add_subplot(gs[0])
    spn_order = [lbl for lbl, _, _ in SPN_SPECS]
    sns.boxenplot(
        data=df_all,
        x="subtype",
        y="expr",
        hue="modality",
        order=spn_order,
        hue_order=["MERFISH+", "snRNA-seq"],
        palette={"MERFISH+": "#3274a1", "snRNA-seq": "#e1812c"},
        width=0.78,
        flier_kws=dict(marker="o", s=6, facecolor="none", edgecolor="#666666", alpha=0.6),
        ax=ax_c,
    )
    ax_c.set_title("Striatum SPN", fontsize=11.5, pad=6)
    fig.text(0.36, 0.92, "CALB1 RNA Expression", ha="center", va="bottom", fontsize=12.5, style="italic")
    ax_c.set_xlabel("")
    ax_c.set_ylabel("CALB1 expression\n(log1p Normalized)", fontsize=9.5)
    ax_c.set_ylim(-0.1, 5.1)
    ax_c.set_yticks([0, 2, 4])
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.0, 1.24), frameon=False, fontsize=9.5, title=None)
    ax_c.text(-0.075, 1.26, "C", transform=ax_c.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel D: CALB1 coolwarm spatial maps (#4, AP26 and #1, AP34)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[0.90, 1.05], wspace=0.06)
    d_axes = []
    for i, sec in enumerate(("#4, AP26", "#1, AP34")):
        ax = fig.add_subplot(gs_d[i])
        d_axes.append(ax)
        xy = sp_xy[sec]
        vals = sp_val[sec]
        cnt = sp_cnt[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        hi = float(np.percentile(vals, 99.0))
        en = np.clip(vals / max(hi, 1e-6), 0.0, 1.0)
        order = np.argsort(en, kind="mergesort")
        ax.scatter(
            xy[order, 0], xy[order, 1], c=en[order], cmap="coolwarm", vmin=0.0, vmax=1.0, s=0.14, linewidths=0, rasterized=True, zorder=2
        )
        plot_contours(ax, cnt, lw=0.6, color="k")
        ax.set_xlim(xmin - 500, xmax + 500)
        ax.set_ylim(ymax + 3200, ymin - 800)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(sec, fontsize=9, pad=2)
        sb_x = xmin + 500.0
        add_scalebar(ax, sb_x, ymax + 2200, 10000.0, label="1 cm" if i == 0 else "", lw=2.0, fontsize=8.5, text_dy=-450)

    d_axes[0].text(-0.26, 1.24, "D", transform=d_axes[0].transAxes, fontsize=15, fontweight="bold", va="top")
    pos_d0 = d_axes[0].get_position()
    pos_d1 = d_axes[1].get_position()
    fig.text(0.5 * (pos_d0.x0 + pos_d1.x1), max(pos_d0.y1, pos_d1.y1) + 0.05, "CALB1", ha="center", va="bottom", fontsize=12.5, style="italic")
    cax = fig.add_axes([pos_d0.x0 - 0.022, pos_d0.y0 + 0.72 * pos_d0.height, 0.009, 0.24 * pos_d0.height])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="coolwarm"), cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.8)

    fig.savefig(out_dir / "figs11cd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "figs11c_calb1_stats": stats,
            "figs11d_ap26_n_cells": int(len(sp_val["#4, AP26"])),
            "figs11d_ap34_n_cells": int(len(sp_val["#1, AP34"])),
        },
    )


if __name__ == "__main__":
    main()
