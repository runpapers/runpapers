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
"""Reproduce Figure 3G: Dorsal putamen and ventral nucleus accumbens expression and regional enrichment of eight feeding and reward peptide receptors across human MSNs from Data S6 and Data S7 (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


GENES_3G = ["GLP2R", "GHSR", "HCRTR2", "NPFFR1", "GIPR", "CALCR", "TRHR", "NPY2R"]

DORSAL_ROWS = [
    ("D1 matrix", "D1 matrix MSN CPM0.1", True),
    ("D2 matrix", "D2 matrix MSN CPM0.1", True),
    ("D1 strio", "D1 striosome MSN", False),
    ("D2 strio", "D2 striosome MSN", False),
    ("D1 outlier", "D1 outlier MSN", False),
    ("D2 outlier", "D2 outlier MSN", False),
]

VENTRAL_ROWS = DORSAL_ROWS + [
    ("D1-$TAFA1$", None, False),
    ("D2-$TAFA1$", None, False),
]


def _stars_from_fdr(lfc: float, fdr: float) -> str:
    if lfc >= 0 or fdr >= 0.05:
        return ""
    if fdr < 1e-3:
        return "***"
    if fdr < 1e-2:
        return "**"
    return "*"


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import FancyBboxPatch, Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    s7_tabs = [
        "D1 matrix MSN CPM0.1",
        "D2 matrix MSN CPM0.1",
        "D1 striosome MSN",
        "D2 striosome MSN",
        "D1 outlier MSN",
        "D2 outlier MSN",
    ]
    s7_sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s7"), s7_tabs)
    s6_sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s6"), ["4", "5"])

    s7_idx = {}
    for t, df in s7_sheets.items():
        d = df.copy()
        d["gene"] = d["gene"].astype(str)
        s7_idx[t] = d.drop_duplicates("gene").set_index("gene")

    vm_flags: dict[tuple[str, str], bool] = {}
    for st_lbl, s6_tab in [("D1 matrix", "4"), ("D2 matrix", "5")]:
        d6 = s6_sheets[s6_tab].copy()
        d6["gene"] = d6["gene"].astype(str)
        d6 = d6.drop_duplicates("gene").set_index("gene")
        for g in GENES_3G:
            if g in d6.index:
                est = float(d6.loc[g, "Estimate"])
                bonf = float(d6.loc[g, "Bonf"])
                vm_flags[(st_lbl, g)] = bool(est < -0.2 and bonf < 0.05)
            else:
                vm_flags[(st_lbl, g)] = False

    # Collect structured data table
    csv_rows = []
    dorsal_mat = np.full((len(DORSAL_ROWS), len(GENES_3G)), np.nan)
    ventral_mat = np.full((len(VENTRAL_ROWS), len(GENES_3G)), np.nan)
    star_mat = [["" for _ in GENES_3G] for _ in VENTRAL_ROWS]
    vm_mat = [[False for _ in GENES_3G] for _ in VENTRAL_ROWS]

    n_matrix_sig = 0
    n_vm_outlined = 0
    for i, (lbl, tab, is_mat) in enumerate(DORSAL_ROWS):
        d = s7_idx[tab]
        d_col = [c for c in d.columns if c.startswith("logCPM_Dorsal")][0]
        v_col = [c for c in d.columns if c.startswith("logCPM_Ventral")][0]
        for j, g in enumerate(GENES_3G):
            if g in d.index:
                dv = float(d.loc[g, d_col])
                vv = float(d.loc[g, v_col])
                lfc = float(d.loc[g, "DESeq2_log2FC"])
                fdr = float(d.loc[g, "DESeq2_FDR"])
                dorsal_mat[i, j] = dv
                ventral_mat[i, j] = vv
                stars = _stars_from_fdr(lfc, fdr) if is_mat else ""
                vm = vm_flags.get((lbl, g), False) if is_mat else False
                if is_mat and stars:
                    n_matrix_sig += 1
                if is_mat and vm:
                    n_vm_outlined += 1
                star_mat[i][j] = stars
                vm_mat[i][j] = vm
                csv_rows.append({
                    "subtype": lbl, "gene": g, "source_tab": tab,
                    "logCPM_dorsal": dv, "logCPM_ventral": vv,
                    "DESeq2_log2FC": lfc, "DESeq2_FDR": fdr,
                    "ventral_sig_stars": stars, "ventromedial_outlined": vm,
                })
    pd.DataFrame(csv_rows).to_csv(out_dir / "fig3g_peptide_receptors.csv", index=False)

    # --- Plot Figure 3G ---
    cmap_lc = LinearSegmentedColormap.from_list("logcpm_crimson", ["#fff5f0", "#fcae91", "#ef442d", "#cb181d", "#a50f15"])
    norm_lc = Normalize(vmin=0.0, vmax=4.5)

    fig = plt.figure(figsize=(6.2, 6.6), facecolor="white")
    ax_d = fig.add_axes([0.27, 0.51, 0.45, 0.28])
    ax_v = fig.add_axes([0.27, 0.11, 0.45, 0.36])

    n_g = len(GENES_3G)
    dot_s = 165.0

    # Top panel: Dorsal Putamen (6 rows)
    n_d = len(DORSAL_ROWS)
    for i in range(n_d):
        y = n_d - 1 - i
        for j in range(n_g):
            val = dorsal_mat[i, j]
            if np.isnan(val):
                ax_d.scatter([j], [y], s=26.0, facecolor="white", edgecolor="#cccccc", linewidth=0.65, zorder=2)
            else:
                col = cmap_lc(norm_lc(np.clip(val, 0.0, 4.5)))
                ax_d.scatter([j], [y], s=dot_s, facecolor=col, edgecolor="#666666", linewidth=0.35, zorder=3)

    ax_d.set_xlim(-0.6, n_g - 0.4)
    ax_d.set_ylim(-0.6, n_d - 0.4)
    ax_d.xaxis.tick_top()
    ax_d.set_xticks(range(n_g))
    ax_d.set_xticklabels(GENES_3G, rotation=90, fontsize=8.5, fontstyle="italic")
    ax_d.set_yticks(range(n_d))
    ax_d.set_yticklabels([lbl for lbl, _, _ in reversed(DORSAL_ROWS)], fontsize=8.4)
    ax_d.tick_params(axis="x", length=3, pad=3)
    ax_d.tick_params(axis="y", length=3, pad=3)
    # Bold teal box framing D1 matrix and D2 matrix (top 2 rows: y = 4, 5)
    ax_d.add_patch(Rectangle((-0.6, n_d - 2.5), n_g + 0.2, 2.1, facecolor="none", edgecolor="#008b8b", linewidth=2.2, clip_on=False, zorder=6))

    # Bottom panel: Ventral NAc (8 rows; last 2 hatched)
    n_v = len(VENTRAL_ROWS)
    for i, (lbl, tab, is_mat) in enumerate(VENTRAL_ROWS):
        y = n_v - 1 - i
        if tab is None:
            ax_v.add_patch(Rectangle((-0.6, y - 0.5), n_g + 0.2, 1.0, facecolor="#f0f0f0", edgecolor="#cccccc", linewidth=0.45, hatch="///", zorder=1))
        else:
            for j in range(n_g):
                val = ventral_mat[i, j]
                if np.isnan(val):
                    ax_v.scatter([j], [y], s=26.0, facecolor="white", edgecolor="#cccccc", linewidth=0.65, zorder=2)
                else:
                    col = cmap_lc(norm_lc(np.clip(val, 0.0, 4.5)))
                    vm = vm_mat[i][j]
                    ec = "#111111" if vm else "#666666"
                    lw = 1.85 if vm else 0.35
                    ax_v.scatter([j], [y], s=dot_s, facecolor=col, edgecolor=ec, linewidth=lw, zorder=4 if vm else 3)
                    st = star_mat[i][j]
                    if st:
                        ax_v.text(j, y - 0.05, st, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111", zorder=5)

    ax_v.text(
        0.5 * (n_g - 1),
        0.5,
        "not in Data S7 (controlled)",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.6},
        zorder=5,
    )
    ax_v.set_xlim(-0.6, n_g - 0.4)
    ax_v.set_ylim(-0.6, n_v - 0.4)
    ax_v.set_xticks([])
    ax_v.set_yticks(range(n_v))
    ax_v.set_yticklabels([lbl for lbl, _, _ in reversed(VENTRAL_ROWS)], fontsize=8.4)
    ax_v.tick_params(axis="y", length=3, pad=3)
    # Bold orange box framing D1 matrix and D2 matrix (top 2 rows: y = 6, 7)
    ax_v.add_patch(Rectangle((-0.6, n_v - 2.5), n_g + 0.2, 2.1, facecolor="none", edgecolor="#e67300", linewidth=2.2, clip_on=False, zorder=6))

    # Left region badges matching print colors
    fig.text(
        0.065,
        0.65,
        "Putamen\n(dorsal)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#008b8b", "edgecolor": "#005f5f", "linewidth": 0.8},
    )
    fig.text(
        0.065,
        0.29,
        "NAc\n(ventral)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e67300", "edgecolor": "#a65100", "linewidth": 0.8},
    )

    # Top-left legends matching fig3g-published.png
    fig.text(0.14, 0.865, "*, **, ***: significance in\nPt–NAc comparison", ha="center", va="center", fontsize=7.2, color="#111111")
    ax_vm_leg = fig.add_axes([0.03, 0.785, 0.22, 0.05])
    ax_vm_leg.axis("off")
    ax_vm_leg.scatter([0.14], [0.5], s=110, facecolor="white", edgecolor="#111111", linewidth=1.8)
    ax_vm_leg.text(0.28, 0.5, ": ventromedial", ha="left", va="center", fontsize=7.6, color="#111111")
    ax_vm_leg.set_xlim(0, 1)
    ax_vm_leg.set_ylim(0, 1)

    # Right colorbar + compact open-data marker key
    cax = fig.add_axes([0.78, 0.49, 0.045, 0.25])
    sm = plt.cm.ScalarMappable(cmap=cmap_lc, norm=norm_lc)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks([0, 1, 2, 3, 4])
    cb.ax.tick_params(labelsize=7.6, length=2.5, pad=2)
    cax.set_title("LogCPM", fontsize=8.4, fontweight="bold", pad=6)

    ax_mk = fig.add_axes([0.745, 0.16, 0.24, 0.22])
    ax_mk.axis("off")
    ax_mk.text(0.02, 0.90, "Marker key", fontsize=7.8, fontweight="bold", color="#222222")
    ax_mk.scatter([0.12], [0.64], s=110, facecolor="#ef442d", edgecolor="#666666", linewidth=0.4)
    ax_mk.text(0.26, 0.64, "Present in Data S7\n(uniform size)", ha="left", va="center", fontsize=6.8, color="#222222")
    ax_mk.scatter([0.12], [0.28], s=26, facecolor="white", edgecolor="#cccccc", linewidth=0.7)
    ax_mk.text(0.26, 0.28, "Omitted (CPM < 1\nin non-matrix tabs)", ha="left", va="center", fontsize=6.8, color="#555555")
    ax_mk.set_xlim(0, 1)
    ax_mk.set_ylim(0, 1)

    fig.text(0.025, 0.968, "G", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(
        0.09,
        0.965,
        "Rare ventral enriched feeding and\nreward-related peptide receptors",
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
    )
    fig.text(
        0.50,
        0.015,
        "Note: Uniform marker size is shown; single-nucleus Percent Exp. and D1/D2-TAFA1 rows\nrequire controlled human matrices (NeMO col-aa012a9).",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig3g")
    plt.close(fig)

    d2o_calcr_v = float(s7_idx["D2 outlier MSN"].loc["CALCR", "logCPM_Ventral_D2_outlier_MSN"])
    d1m_npffr1_v = float(s7_idx["D1 matrix MSN CPM0.1"].loc["NPFFR1", "logCPM_Ventral_D1_matrix_MSN"])
    metrics = {
        "n_matrix_ventral_sig_receptors": int(n_matrix_sig),
        "n_ventromedial_outlined_cells": int(n_vm_outlined),
        "d2_outlier_calcr_ventral_logcpm": round(d2o_calcr_v, 4),
        "d1_matrix_npffr1_ventral_logcpm": round(d1m_npffr1_v, 4),
        "n_open_msn_subtypes_in_3g": len(DORSAL_ROWS),
        "n_printed_ventral_msn_subtypes": len(DORSAL_ROWS),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
