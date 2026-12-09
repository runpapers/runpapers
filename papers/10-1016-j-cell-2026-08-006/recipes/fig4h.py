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
"""Reproduce Figure 4H-left: Species divergent ventral-enriched neuropeptide receptors in matrix MSNs (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# Exact 12 receptors and clean label offsets
RECEPTORS_4H = [
    ("GHSR", (0.38, 0.14), "left"),
    ("NPY2R", (0.05, -0.45), "center"),
    ("GLP2R", (0.20, 0.38), "left"),
    ("NPFFR1", (0.35, 0.06), "left"),
    ("GIPR", (0.35, 0.14), "left"),
    ("CALCR", (-0.15, 0.42), "center"),
    ("TRHR", (-0.15, 0.45), "center"),
    ("HCRTR2", (0.0, 0.44), "center"),
    ("PRLR", (0.25, 0.25), "left"),
    ("NPSR1", (0.15, 0.40), "left"),
    ("NPFFR2", (0.0, 0.42), "center"),
    ("OXTR", (0.0, -0.42), "center"),
]


def main() -> None:
    import numpy as np
    import pandas as pd

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    s7 = ah.read_xlsx_sheets(
        ah.data_path(data_dir, "data_s7"),
        ["D1 matrix MSN CPM0.1", "D2 matrix MSN CPM0.1"],
    )
    d1_01 = s7["D1 matrix MSN CPM0.1"].drop_duplicates("gene").set_index("gene")
    d2_01 = s7["D2 matrix MSN CPM0.1"].drop_duplicates("gene").set_index("gene")

    s10_d1 = ah.read_xlsx_sheet(
        ah.data_path(data_dir, "data_s10"),
        "4 - D1 matrix dorsal-ventral",
    ).drop_duplicates("hs_symbol").set_index("hs_symbol")

    rows = []
    for g, _, _ in RECEPTORS_4H:
        # Human NAc/Pt = average of -DESeq2_log2FC across D1 & D2 matrix MSN CPM0.1
        h1 = -float(pd.to_numeric(d1_01.loc[g, "DESeq2_log2FC"], errors="coerce"))
        h2 = -float(pd.to_numeric(d2_01.loc[g, "DESeq2_log2FC"], errors="coerce"))
        f1 = float(pd.to_numeric(d1_01.loc[g, "DESeq2_FDR"], errors="coerce"))
        f2 = float(pd.to_numeric(d2_01.loc[g, "DESeq2_FDR"], errors="coerce"))
        hs_lfc = 0.5 * (h1 + h2)
        hs_mlogp = -np.log10(max(0.5 * (f1 + f2), 1e-30))

        # Mouse VS/DS = -DESeq2_log2FC_mm from Data S10 sheet 4 (NA -> 0)
        if g in s10_d1.index:
            raw_mm = pd.to_numeric(s10_d1.loc[g, "DESeq2_log2FC_mm"], errors="coerce")
            mm_lfc = 0.0 if pd.isna(raw_mm) else -float(raw_mm)
        else:
            mm_lfc = 0.0

        rows.append({
            "gene": g,
            "mouse_log2fc_VS_vs_DS": mm_lfc,
            "human_log2fc_NAc_vs_Pt": hs_lfc,
            "human_neg_log10_fdr": hs_mlogp,
        })
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "fig4h_neuropeptide_receptors.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.0, 4.7), facecolor="white")
    ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
    ax.axvline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)

    sc = ax.scatter(
        res["mouse_log2fc_VS_vs_DS"],
        res["human_log2fc_NAc_vs_Pt"],
        c=np.clip(res["human_neg_log10_fdr"], 0.0, 16.5),
        cmap="viridis",
        vmin=0.0,
        vmax=16.5,
        s=155,
        edgecolor="black",
        linewidth=0.75,
        zorder=3,
    )

    offset_map = {g: (dx, dy, ha) for g, (dx, dy), ha in RECEPTORS_4H}
    for _, r in res.iterrows():
        g = r["gene"]
        dx, dy, ha = offset_map[g]
        ax.annotate(
            g,
            xy=(r["mouse_log2fc_VS_vs_DS"], r["human_log2fc_NAc_vs_Pt"]),
            xytext=(r["mouse_log2fc_VS_vs_DS"] + dx, r["human_log2fc_NAc_vs_Pt"] + dy),
            ha=ha, va="center", fontsize=7.8, fontstyle="italic",
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.65, shrinkA=1, shrinkB=5),
            zorder=5,
        )

    ax.set_xlim(-1.0, 5.1)
    ax.set_ylim(-1.0, 5.0)
    ax.set_xticks([0, 2, 4])
    ax.set_yticks([0, 2, 4])
    ax.set_xlabel("Log₂FC (Mouse VS / DS)", fontsize=8.8)
    ax.set_ylabel("Log₂FC (Human NAc / Pt)", fontsize=8.8)
    ax.set_title("Species divergent ventral-enriched\nneuropeptide receptors in matrix MSNs", fontsize=9.8, fontweight="bold", pad=10)

    cax = fig.add_axes([0.66, 0.78, 0.22, 0.038])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([5, 10, 15])
    cb.ax.tick_params(labelsize=7.0, pad=1)
    cax.set_title("human ventral\nenrichment (-log₁₀p)", fontsize=7.0, pad=3)

    ah.save_figure(fig, out_dir, "fig4h")
    plt.close(fig)

    top_h = str(res.loc[res["human_log2fc_NAc_vs_Pt"].idxmax(), "gene"])
    top_m = str(res.loc[res["mouse_log2fc_VS_vs_DS"].idxmax(), "gene"])
    metrics = {
        "n_neuropeptide_receptors": int(len(res)),
        "ghsr_human_log2fc": float(res.loc[res["gene"] == "GHSR", "human_log2fc_NAc_vs_Pt"].iloc[0]),
        "trhr_mouse_log2fc": float(res.loc[res["gene"] == "TRHR", "mouse_log2fc_VS_vs_DS"].iloc[0]),
        "ghsr_human_highest_trhr_mouse_highest": bool(top_h == "GHSR" and top_m == "TRHR"),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
