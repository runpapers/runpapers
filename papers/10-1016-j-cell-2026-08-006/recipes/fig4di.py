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
"""Reproduce Figure 4D(i): Species conservation of D1 outlier vs matrix MSN enrichment (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# Exact 19 printed labels and hand-tuned non-overlapping text offsets (dx, dy) in data units
LABELS_4DI = [
    ("KIT", (-1.1, 0.1), "right"),
    ("GRIK1", (0.7, -0.4), "left"),
    ("RXFP1", (0.7, -0.5), "left"),
    ("ADARB2", (-0.5, -0.9), "center"),
    ("CRHR2", (0.6, 0.1), "left"),
    ("TRHDE", (0.7, 0.4), "left"),
    ("GABRQ", (0.6, -0.4), "left"),
    ("KCNH8", (0.9, 0.15), "left"),
    ("SP9", (0.6, 0.1), "left"),
    ("CACNG5", (0.7, -0.4), "left"),
    ("ALK", (0.4, -0.5), "center"),
    ("HTR7", (-0.6, 0.7), "right"),
    ("SEMA5B", (0.8, -0.2), "left"),
    ("TSHZ1", (1.2, 0.0), "left"),
    ("TACR1", (0.7, 0.4), "left"),
    ("COL11A1", (0.9, 0.55), "left"),
    ("OTOF", (2.8, 0.45), "left"),
    ("ANKFN1", (-1.1, 0.35), "right"),
    ("RIPK4", (-0.4, -0.85), "center"),
]


def main() -> None:
    import numpy as np
    import pandas as pd

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    df = ah.read_xlsx_sheet(ah.data_path(data_dir, "data_s10"), "8 - D1 outlier vs matrix")
    # Sheet 8 stores matrix vs outlier (negate for outlier/matrix) and NA -> 0 imputation
    df["lfc_hs"] = -pd.to_numeric(df["DESeq2_log2FC_hs"], errors="coerce").fillna(0.0)
    df["lfc_mm"] = -pd.to_numeric(df["DESeq2_log2FC_mm"], errors="coerce").fillna(0.0)
    df["fdr_hs"] = pd.to_numeric(df["DESeq2_FDR_hs"], errors="coerce").fillna(1.0)
    df["fdr_mm"] = pd.to_numeric(df["DESeq2_FDR_mm"], errors="coerce").fillna(1.0)

    hs_out = (df["lfc_hs"] > 1.0) & (df["fdr_hs"] < 0.05)
    mm_out = (df["lfc_mm"] > 1.0) & (df["fdr_mm"] < 0.05)
    cat = np.where(hs_out & mm_out, "shared",
          np.where(hs_out & ~mm_out, "human_only",
          np.where(~hs_out & mm_out, "mouse_only", "other")))
    df["category"] = cat
    df[["hs_symbol", "mm_symbol", "lfc_hs", "lfc_mm", "fdr_hs", "fdr_mm", "category"]].to_csv(
        out_dir / "fig4di_d1_outlier_vs_matrix.csv", index=False
    )

    # --- Plot Figure 4D(i) ---
    fig, ax = plt.subplots(figsize=(4.8, 4.8), facecolor="white")
    palette = {"other": "#303030", "mouse_only": "#5C6BC0", "human_only": "#E5533C", "shared": "#43A047"}
    alphas = {"other": 0.55, "mouse_only": 0.65, "human_only": 0.72, "shared": 0.78}
    for grp in ("other", "mouse_only", "human_only", "shared"):
        sub = df[df["category"] == grp]
        ax.scatter(
            sub["lfc_mm"], sub["lfc_hs"],
            s=36, color=palette[grp], alpha=alphas[grp],
            edgecolor="black", linewidth=0.45, rasterized=True,
            zorder=2 if grp == "other" else 3,
        )

    ax.axhline(0, color="black", linestyle=":", linewidth=1.6, zorder=5)
    ax.axvline(0, color="black", linestyle=":", linewidth=1.6, zorder=5)

    by_gene = df.drop_duplicates(subset=["hs_symbol"]).set_index("hs_symbol")
    found_labels = 0
    for g, (dx, dy), ha in LABELS_4DI:
        if g in by_gene.index:
            found_labels += 1
            x0 = float(by_gene.loc[g, "lfc_mm"])
            y0 = float(by_gene.loc[g, "lfc_hs"])
            ax.annotate(
                g, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                ha=ha, va="center", fontsize=7.0, fontstyle="italic",
                arrowprops=dict(arrowstyle="-", color="#222222", lw=0.6, shrinkA=1, shrinkB=2.5),
                zorder=6,
            )

    ax.text(7.6, 8.7, "species\nshared", ha="center", va="center", fontsize=8.8, fontweight="bold",
            color="#2E7D32", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#333333", linestyle="--", lw=0.8))
    ax.text(-1.2, 8.5, "Human\nenriched", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#C62828")
    ax.text(8.9, -1.1, "Mouse\nenriched", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#283593")

    ax.set_xlim(-2.0, 10.0)
    ax.set_ylim(-2.0, 10.0)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    ax.set_yticks([-2, 0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Log₂FC (Mouse D1 outlier / matrix)", fontsize=8.8)
    ax.set_ylabel("Log₂FC (Human D1 outlier / matrix)", fontsize=8.8)
    ax.set_title("D1 outlier MSN identity across species", fontsize=9.8, fontweight="bold", pad=8)

    ah.save_figure(fig, out_dir, "fig4di")
    plt.close(fig)

    rxfp1 = by_gene.loc["RXFP1"]
    otof = by_gene.loc["OTOF"]
    metrics = {
        "n_annotated_genes_found": found_labels,
        "n_shared_green": int((df["category"] == "shared").sum()),
        "n_human_only_red": int((df["category"] == "human_only").sum()),
        "n_mouse_only_blue": int((df["category"] == "mouse_only").sum()),
        "rxfp1_human_only_and_otof_shared": bool(
            rxfp1["category"] == "human_only" and otof["category"] == "shared"
        ),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
