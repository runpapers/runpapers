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
"""Reproduce Figure 5B(i): Species-divergent opioid receptor expression across 12 homologous striatal neuron types (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


RECEPTORS_5BI = ["OPRM1", "OPRD1", "OPRK1", "OPRL1"]

COLS_5BI = [
    ("CHAT int. (D)", "CHAT Int"),
    ("D1.3 granular int. (D)", "D1/3 granular Int"),
    ("SST.NPY int. (D)", "SST/NPY Int"),
    ("PTHLH int. (D)", "PTHLH Int"),
    ("TAC3 int. (D)", "TAC3 / Th Int"),
    ("D2 outlier MSN (D)", "D2 outlier"),
    ("D2 striosome MSN (D)", "D2 striosome"),
    ("D2 matrix MSN (D)", "D2 matrix"),
    ("D1 interface MSN (D)", "D1 interface"),
    ("D1 outlier MSN (D)", "D1 outlier"),
    ("D1 striosome MSN (D)", "D1 striosome"),
    ("D1 matrix MSN (D)", "D1 matrix"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s9"), [t for t, _ in COLS_5BI])
    indexed = {}
    for t, _ in COLS_5BI:
        df = sheets[t].copy()
        df["hs_gene"] = df["gene"].astype(str).str.split().str[0]
        df["DESeq2_log2FC"] = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        df["DESeq2_FDR"] = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        indexed[t] = df.drop_duplicates("hs_gene").set_index("hs_gene")

    lfc_mat = np.full((len(RECEPTORS_5BI), len(COLS_5BI)), np.nan)
    mlogp_mat = np.full((len(RECEPTORS_5BI), len(COLS_5BI)), np.nan)
    rows = []
    for i, g in enumerate(RECEPTORS_5BI):
        for j, (tab, lbl) in enumerate(COLS_5BI):
            d = indexed[tab]
            if g in d.index:
                lv = float(d.loc[g, "DESeq2_log2FC"])
                fv = float(d.loc[g, "DESeq2_FDR"])
                if pd.notna(lv) and pd.notna(fv):
                    ml = -np.log10(max(fv, 1e-150))
                    lfc_mat[i, j] = lv
                    mlogp_mat[i, j] = ml
                    rows.append({"gene": g, "cell_type": lbl, "log2FC": lv, "FDR": fv, "neg_log10_fdr": ml})
    pd.DataFrame(rows).to_csv(out_dir / "fig5bi_opioid_receptors_species.csv", index=False)

    panel_max_ml = float(np.nanmax(mlogp_mat))
    n_visible_dots = int(np.sum(~np.isnan(mlogp_mat) & (mlogp_mat >= 1.301)))

    min_dot_s = 10.0

    def _dot_size(ml_val: float) -> float:
        frac = np.clip((ml_val - 1.3) / (panel_max_ml - 1.3), 0.0, 1.0)
        return float(min_dot_s + 210.0 * frac)

    cmap_bwr = LinearSegmentedColormap.from_list(
        "species_bwr", ["#7281C1", "#B6BFE4", "#FFFFFF", "#F3CCC8", "#E78E86"]
    )
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)

    fig, ax = plt.subplots(figsize=(6.5, 3.15), facecolor="white")
    n_r, n_c = len(RECEPTORS_5BI), len(COLS_5BI)
    for i in range(n_r):
        y = n_r - 1 - i
        for j in range(n_c):
            ml = mlogp_mat[i, j]
            lv = lfc_mat[i, j]
            if np.isnan(ml) or ml < 1.301:
                ax.scatter([j], [y], s=min_dot_s, facecolor="white", edgecolor="#4D4D4D", linewidth=0.50, zorder=2)
            else:
                sz = _dot_size(ml)
                col = cmap_bwr(norm(np.clip(lv, -6.0, 6.0)))
                ax.scatter([j], [y], s=sz, color=col, edgecolor="#4D4D4D", linewidth=0.50, zorder=3)

    ax.set_xlim(-0.6, n_c - 0.4)
    ax.set_ylim(-0.6, n_r - 0.4)
    ax.xaxis.tick_top()
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([lbl for _, lbl in COLS_5BI], rotation=90, fontsize=8.0)
    ax.yaxis.tick_right()
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(list(reversed(RECEPTORS_5BI)), fontsize=8.5, fontstyle="italic")
    ax.tick_params(length=0, pad=4)

    fig.text(0.015, 0.97, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.72, "(i)", fontsize=10.5, va="center", ha="left")
    fig.suptitle("Species divergent opioid receptor expression", x=0.065, y=0.965, ha="left", fontsize=10.2, fontweight="bold")

    # Right legends: colorbar + panel-autoscaled size legend
    sm = plt.cm.ScalarMappable(cmap=cmap_bwr, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.79, 0.56, 0.16, 0.055])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-6, 0, 6])
    cb.ax.tick_params(labelsize=7.0, pad=1)
    cax.set_title("log₂FC (Mouse ← → Human)", fontsize=7.0, pad=3)

    ax_sz = fig.add_axes([0.77, 0.14, 0.21, 0.29])
    ax_sz.axis("off")
    ax_sz.text(0.5, 0.92, "-log₁₀(adj. p)", ha="center", va="center", fontsize=7.4)
    for xk, val, lbl_s in [(0.14, 1.3, "1.3\n(n.s.)"), (0.48, 14.0, "14"), (0.84, panel_max_ml, f"{panel_max_ml:.1f}*")]:
        if val <= 1.3:
            ax_sz.scatter([xk], [0.47], s=min_dot_s, facecolor="white", edgecolor="black", linewidth=0.65, clip_on=False)
        else:
            ax_sz.scatter([xk], [0.47], s=_dot_size(val), color="black", clip_on=False)
        ax_sz.text(xk, 0.02, lbl_s, ha="center", va="top", fontsize=6.6)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(-0.2, 1.0)
    fig.text(
        0.985,
        0.02,
        f"*panel max {panel_max_ml:.1f} (150 legend from Figure 4F)",
        ha="right",
        va="bottom",
        fontsize=6.0,
        color="#444444",
    )

    plt.subplots_adjust(left=0.06, right=0.67, top=0.55, bottom=0.09)
    ah.save_figure(fig, out_dir, "fig5bi")
    plt.close(fig)

    oprm1_d1o = float(indexed["D1 outlier MSN (D)"].loc["OPRM1", "DESeq2_log2FC"])
    oprm1_chat = float(indexed["CHAT int. (D)"].loc["OPRM1", "DESeq2_log2FC"])
    oprm1_sst = float(indexed["SST.NPY int. (D)"].loc["OPRM1", "DESeq2_log2FC"])
    metrics = {
        "n_opioid_receptors": len(RECEPTORS_5BI),
        "n_neuron_types": len(COLS_5BI),
        "oprm1_d1_outlier_lfc": oprm1_d1o,
        "oprm1_chat_lfc": oprm1_chat,
        "oprm1_sst_npy_lfc": oprm1_sst,
        "oprm1_human_enriched_in_d1_outlier_and_mouse_in_chat": bool(
            oprm1_d1o > 0.5 and oprm1_chat < -2.0 and oprm1_sst < -2.0
        ),
        "n_visible_dots": n_visible_dots,
        "max_neg_log10_fdr": round(panel_max_ml, 2),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
