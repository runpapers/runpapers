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
"""Reproduce Figure S11E-F: PVALB RNA expression in GPe and GPi neuron subtypes comparing
MERFISH+ vs human snRNA-seq (S11E) and PVALB spatial expression maps in #4, AP26 and #1, AP34 (S11F).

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

# (label, merfish_group, hmba_group)
GPE_SPECS = [
    ("GPe\nMEIS2-SOX6 GABA", "GPe MEIS2-SOX6 GABA", "GPe MEIS2-SOX6 GABA"),
    ("GPe\nSOX6-CTXND1 GABA", "GPe SOX6-CTXND1 GABA", "GPe SOX6-CTXND1 GABA"),
    ("GPe-NDB-SI\nLHX6-LHX8-GBX1 GABA", "GPe-NDB-SI LHX6-LHX8-GBX1 GABA", "GPe-NDB-SI LHX6-LHX8-GBX1 GABA"),
]
GPI_SPECS = [
    ("GPi Core\nGABA", "GPi Core", "GPi Core GABA"),
    ("GPi Shell\nGABA-Glut", "GPi Shell", "GPi Shell GABA-Glut"),
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    all_specs = GPE_SPECS + GPI_SPECS
    mer_map = {m: lbl for lbl, m, _ in all_specs}
    hmba_map = {h: lbl for lbl, _, h in all_specs}

    # 1. Load MERFISH+ PVALB across all 6 sections for the 5 GPe/GPi subtypes
    #    plus full-section spatial maps for #4, AP26 and #1, AP34
    mer_rows = []
    sp_xy, sp_val, sp_cnt = {}, {}, {}

    for sec in SIX_SECTION_ORDER:
        obs, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=True)
        grp = obs["Group"].astype(str).to_numpy()
        if sec in ("#4, AP26", "#1, AP34"):
            vals_all = load_merfish_gene_matrix(data_dir, sec, ["PVALB"], row_indices=None, use_raw=False)[:, 0]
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
                vals = load_merfish_gene_matrix(data_dir, sec, ["PVALB"], row_indices=ridx, use_raw=False)[:, 0]
                mer_rows.append(
                    pd.DataFrame({"subtype": [mer_map[g] for g in grp[ridx]], "expr": vals, "modality": "MERFISH+"})
                )

    df_mer = pd.concat(mer_rows, ignore_index=True)

    # 2. Load HMBA human snRNA-seq PVALB (ln(1+CP10K))
    expr_log2, groups_h, _ = load_hmba_snrna_genes(data_dir, ["PVALB"], target_groups=list(hmba_map.keys()))
    expr_ln = log2_cpm1_to_ln_cp10k1(expr_log2)[:, 0]
    df_sn = pd.DataFrame({"subtype": [hmba_map[g] for g in groups_h], "expr": expr_ln, "modality": "snRNA-seq"})
    df_all = pd.concat([df_mer, df_sn], ignore_index=True)

    # Summary stats
    stats = {}
    for lbl, _, _ in all_specs:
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

    # Render Figure S11E-F composite
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig = plt.figure(figsize=(16.5, 4.6), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.52, 0.94, 1.38], wspace=0.24, left=0.05, right=0.98, top=0.82, bottom=0.18)

    # Panel E left: GPe neuron
    ax_e1 = fig.add_subplot(gs[0])
    gpe_order = [lbl for lbl, _, _ in GPE_SPECS]
    sns.boxenplot(
        data=df_all[df_all["subtype"].isin(gpe_order)],
        x="subtype",
        y="expr",
        hue="modality",
        order=gpe_order,
        hue_order=["MERFISH+", "snRNA-seq"],
        palette={"MERFISH+": "#3274a1", "snRNA-seq": "#e1812c"},
        width=0.72,
        flier_kws=dict(marker="o", s=6, facecolor="none", edgecolor="#666666", alpha=0.6),
        ax=ax_e1,
    )
    ax_e1.set_title("GPe neuron", fontsize=11, pad=8)
    ax_e1.set_xlabel("")
    ax_e1.set_ylabel("PVALB expression\n(log1p Normalized)", fontsize=9.5)
    ax_e1.set_ylim(-0.1, 4.25)
    ax_e1.set_yticks([0, 1, 2, 3, 4])
    ax_e1.spines[["top", "right"]].set_visible(False)
    ax_e1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.24), frameon=False, fontsize=9, title=None)
    ax_e1.text(-0.14, 1.26, "E", transform=ax_e1.transAxes, fontsize=15, fontweight="bold", va="top")

    # Panel E right: GPi neuron
    ax_e2 = fig.add_subplot(gs[1])
    gpi_order = [lbl for lbl, _, _ in GPI_SPECS]
    sns.boxenplot(
        data=df_all[df_all["subtype"].isin(gpi_order)],
        x="subtype",
        y="expr",
        hue="modality",
        order=gpi_order,
        hue_order=["MERFISH+", "snRNA-seq"],
        palette={"MERFISH+": "#3274a1", "snRNA-seq": "#e1812c"},
        width=0.62,
        flier_kws=dict(marker="o", s=6, facecolor="none", edgecolor="#666666", alpha=0.6),
        ax=ax_e2,
    )
    ax_e2.set_title("GPi neuron", fontsize=11, pad=8)
    ax_e2.set_xlabel("")
    ax_e2.set_ylabel("")
    ax_e2.set_ylim(-0.1, 4.25)
    ax_e2.set_yticks([0, 1, 2, 3, 4])
    ax_e2.spines[["top", "right"]].set_visible(False)
    if ax_e2.get_legend() is not None:
        ax_e2.get_legend().remove()

    fig.text(0.36, 0.93, "PVALB RNA Expression", ha="center", va="bottom", fontsize=12.5, style="italic")

    # Panel F: PVALB coolwarm spatial maps (#4, AP26 and #1, AP34)
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[0.90, 1.05], wspace=0.06)
    f_axes = []
    for i, sec in enumerate(("#4, AP26", "#1, AP34")):
        ax = fig.add_subplot(gs_f[i])
        f_axes.append(ax)
        xy = sp_xy[sec]
        vals = sp_val[sec]
        cnt = sp_cnt[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        # Clip at 99th percentile and sort ascending so PVALB+ cells stand out cleanly
        hi = float(np.percentile(vals, 99.2))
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
        sb_x = xmin + 500.0
        add_scalebar(ax, sb_x, ymax + 2200, 10000.0, label="1 cm" if i == 0 else "", lw=2.0, fontsize=8.5, text_dy=-450)

    f_axes[0].text(-0.26, 1.24, "F", transform=f_axes[0].transAxes, fontsize=15, fontweight="bold", va="top")
    pos_f0 = f_axes[0].get_position()
    pos_f1 = f_axes[1].get_position()
    fig.text(0.5 * (pos_f0.x0 + pos_f1.x1), max(pos_f0.y1, pos_f1.y1) + 0.03, "PVALB", ha="center", va="bottom", fontsize=12.5, style="italic")
    cax = fig.add_axes([pos_f0.x0 - 0.022, pos_f0.y0 + 0.72 * pos_f0.height, 0.009, 0.24 * pos_f0.height])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="coolwarm"), cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.8)

    fig.savefig(out_dir / "figs11ef.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "figs11e_pvalb_stats": stats,
            "figs11f_ap26_n_cells": int(len(sp_val["#4, AP26"])),
            "figs11f_ap34_n_cells": int(len(sp_val["#1, AP34"])),
        },
    )


if __name__ == "__main__":
    main()
