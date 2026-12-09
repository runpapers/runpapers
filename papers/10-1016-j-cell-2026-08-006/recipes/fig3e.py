#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.8",
#   "python-calamine>=0.2",
# ]
# ///
"""Reproduce Figure 3E: Neuronal cell-type-specific regional specialization UpSet (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


TEN_TYPES = [
    ("D1 matrix MSN", "D1 matrix MSN", "#2E8B57"),
    ("D2 matrix MSN", "D2 matrix MSN", "#9B59B6"),
    ("D1 striosome MSN", "D1 strio. MSN", "#229954"),
    ("D2 striosome MSN", "D2 strio. MSN", "#AF7AC5"),
    ("D1 outlier MSN", "D1 outlier MSN", "#C0392B"),
    ("D2 outlier MSN", "D2 outlier MSN", "#D87CB2"),
    ("PTHLH interneuron", "PTHLH int.", "#C48B5C"),
    ("TAC3 interneuron", "TAC3 int.", "#D81B60"),
    ("SST NPY interneuron", "SST/NPY int.", "#9E9D24"),
    ("CHAT interneuron", "CHAT int.", "#5C9CE6"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.gridspec import GridSpec

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    tabs = [t for t, _, _ in TEN_TYPES]
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s7"), tabs)

    d_sets: dict[str, set[str]] = {}
    v_sets: dict[str, set[str]] = {}
    for t in tabs:
        df = sheets[t]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        d_sets[t] = set(df.loc[(fdr < 0.05) & (lfc > 1.0), "gene"].astype(str))
        v_sets[t] = set(df.loc[(fdr < 0.05) & (lfc < -1.0), "gene"].astype(str))

    d_all = set().union(*d_sets.values())
    v_all = set().union(*v_sets.values())
    d_cnt: Counter = Counter()
    v_cnt: Counter = Counter()
    d_genes: dict[tuple, set[str]] = {}
    v_genes: dict[tuple, set[str]] = {}
    for g in d_all:
        k = tuple(i for i, t in enumerate(tabs) if g in d_sets[t])
        d_cnt[k] += 1
        d_genes.setdefault(k, set()).add(g)
    for g in v_all:
        k = tuple(i for i, t in enumerate(tabs) if g in v_sets[t])
        v_cnt[k] += 1
        v_genes.setdefault(k, set()).add(g)

    all_keys = sorted(set(d_cnt) | set(v_cnt), key=lambda k: (-(d_cnt[k] + v_cnt[k]), -d_cnt[k], k))
    # Published Figure 3E restricts intersections to max_degree <= 5, placing D1+D2 striosome MSN in column 19
    top19 = [k for k in all_keys if len(k) <= 5][:19]

    table_rows = []
    for rank, k in enumerate(top19, 1):
        table_rows.append({
            "rank": rank,
            "cell_types": "; ".join(TEN_TYPES[i][1] for i in k),
            "dorsal_Pt_degs": int(d_cnt[k]),
            "ventral_NAc_degs": int(v_cnt[k]),
            "total_degs": int(d_cnt[k] + v_cnt[k]),
        })
    res_df = pd.DataFrame(table_rows)
    res_df.to_csv(out_dir / "fig3e_dorsoventral_upset.csv", index=False)

    # Verify all 24 printed callout genes sit inside their exact bars
    expected_callouts = {
        ((4,), "D"): ["GPR52", "KCNN2", "KCNK9"],
        ((5,), "D"): ["ADORA2A", "RASD2"],
        ((0, 1), "D"): ["CADPS2", "PLCB1", "RXRG"],
        ((4, 5), "D"): ["GRIK1", "PENK", "GFRA1"],
        ((4,), "V"): ["GABRQ", "GRIP2", "CCKBR", "NMBR"],
        ((5,), "V"): ["CRHR2", "CHRM2", "GLRA2", "GABRA5"],
        ((0, 1), "V"): ["PDYN", "NPY2R"],
        ((4, 5), "V"): ["RAB3B", "ITM2C", "ASIC4"],
    }
    callouts_ok = True
    for (k, side), glist in expected_callouts.items():
        pool = d_genes.get(k, set()) if side == "D" else v_genes.get(k, set())
        if not set(glist).issubset(pool):
            callouts_ok = False

    # --- Plot Figure 3E ---
    fig = plt.figure(figsize=(6.8, 5.8), facecolor="white")
    gs = GridSpec(2, 1, height_ratios=[1.48, 1.0], hspace=0.06, left=0.26, right=0.97, top=0.86, bottom=0.05)
    ax_bar = fig.add_subplot(gs[0])
    ax_mat = fig.add_subplot(gs[1], sharex=ax_bar)

    x = np.arange(len(top19))
    d_vals = np.array([d_cnt[k] for k in top19])
    v_vals = np.array([v_cnt[k] for k in top19])

    ax_bar.bar(x, d_vals, width=0.72, color="#2D8C8C", edgecolor="black", linewidth=0.5)
    ax_bar.bar(x, -v_vals, width=0.72, color="#E88D38", edgecolor="black", linewidth=0.5)
    ax_bar.axhline(0, color="black", linewidth=0.9)
    ax_bar.set_ylim(-208, 142)
    ax_bar.set_yticks([-150, -100, -50, 0, 50, 100])
    ax_bar.set_yticklabels(["150", "100", "50", "0", "50", "100"], fontsize=7.8)
    ax_bar.set_ylabel("# of DEGs\n(log₂FC > 1)", fontsize=8.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["bottom"].set_visible(False)
    ax_bar.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bar.set_title("Neuronal cell type-specific regional specialization", fontsize=10.0, fontweight="bold", pad=22)

    # Dorsal/Ventral region labels at left
    ax_bar.text(-0.19, 0.76, "Pt\n(dorsal)", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.8, fontweight="bold", color="#2D8C8C")
    ax_bar.text(-0.19, 0.28, "NAc\n(ventral)", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.8, fontweight="bold", color="#D4741C")

    # Clean non-overlapping gene callouts with orthogonal non-crossing elbow lines
    key_to_x = {k: i for i, k in enumerate(top19)}
    ann_specs = [
        (key_to_x[(4,)], d_cnt[(4,)], 0.7, 132, "GPR52, KCNN2, KCNK9", "left", "angle,angleA=180,angleB=90,rad=6"),
        (key_to_x[(5,)], d_cnt[(5,)], 2.2, 114, "ADORA2A, RASD2", "left", "angle,angleA=180,angleB=90,rad=6"),
        (key_to_x[(0, 1)], d_cnt[(0, 1)], 3.5, 86, "CADPS2, PLCB1, RXRG", "left", "angle,angleA=180,angleB=90,rad=6"),
        (key_to_x[(4, 5)], d_cnt[(4, 5)], 14.5, 74, "GRIK1\nPENK\nGFRA1", "center", "arc3,rad=-0.10"),
        (key_to_x[(4,)], -v_cnt[(4,)], -0.45, -174, "GABRQ\nGRIP2\nCCKBR\nNMBR", "left", "arc3,rad=0.0"),
        (key_to_x[(5,)], -v_cnt[(5,)], 2.6, -158, "CRHR2  CHRM2\nGLRA2  GABRA5", "left", "angle,angleA=180,angleB=-90,rad=6"),
        (key_to_x[(0, 1)], -v_cnt[(0, 1)], 4.5, -104, "PDYN, NPY2R", "left", "angle,angleA=180,angleB=-90,rad=6"),
        (key_to_x[(4, 5)], -v_cnt[(4, 5)], 14.8, -96, "RAB3B\nITM2C\nASIC4", "center", "arc3,rad=0.10"),
    ]
    for xi, yi, tx, ty, txt, ha, rad in ann_specs:
        ax_bar.annotate(
            txt,
            xy=(xi, yi),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=6.5,
            fontstyle="italic",
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.65, connectionstyle=rad, shrinkA=1, shrinkB=2),
        )

    # Bottom dot-only matrix (no vertical connecting lines or extra left circles, matching published Figure 3E)
    n_rows = len(TEN_TYPES)
    for col_i, k in enumerate(top19):
        active = set(k)
        for row_i in range(n_rows):
            y_r = n_rows - 1 - row_i
            if row_i in active:
                ax_mat.scatter([col_i], [y_r], s=56, color="#666666", edgecolor="black", linewidth=0.8, zorder=3)
            else:
                ax_mat.scatter([col_i], [y_r], s=48, color="#D5D5D5", edgecolor="none", zorder=2)

    ax_mat.set_yticks(range(n_rows))
    ax_mat.set_yticklabels([lbl for _, lbl, _ in reversed(TEN_TYPES)], fontsize=8.0)
    ax_mat.set_xlim(-0.7, len(top19) - 0.3)
    ax_mat.set_ylim(-0.6, n_rows - 0.4)
    ax_mat.set_xticks([])
    ax_mat.tick_params(axis="y", pad=6, length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_mat.spines[sp].set_visible(False)

    ah.save_figure(fig, out_dir, "fig3e")
    plt.close(fig)

    metrics = {
        "n_neuron_types": len(TEN_TYPES),
        "n_intersections_plotted": len(top19),
        "n_dorsal_unique_degs": len(d_all),
        "n_ventral_unique_degs": len(v_all),
        "top_intersection_is_d1_outlier": bool(top19[0] == (4,)),
        "d1_outlier_dorsal_degs": int(d_cnt[(4,)]),
        "d1_outlier_ventral_degs": int(v_cnt[(4,)]),
        "d2_outlier_dorsal_degs": int(d_cnt[(5,)]),
        "d2_outlier_ventral_degs": int(v_cnt[(5,)]),
        "all_callout_genes_in_matching_bars": bool(callouts_ok),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
