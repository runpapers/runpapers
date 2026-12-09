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
"""Reproduce Figure 4I: Species divergent striosomal identity in D1 striosome vs matrix MSNs (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# Exact 22 printed gene labels and non-overlapping offsets
LABELS_4I = [
    ("TH", (-0.30, 0.08), "right"),
    ("CTXN3", (0.35, 0.12), "left"),
    ("BLM", (0.28, 0.14), "left"),
    ("PTPRQ", (-0.28, 0.25), "right"),
    ("SYNPO2", (0.30, 0.05), "left"),
    ("ITGA8", (0.30, -0.22), "left"),
    ("BACH2", (0.05, 0.35), "center"),
    ("GRIK1", (-0.18, -0.35), "center"),
    ("SIDT1", (-0.35, -0.15), "right"),
    ("CACNG5", (0.02, -0.35), "center"),
    ("OPRD1", (0.22, 0.12), "left"),
    ("SEMA5B", (-0.08, -0.36), "center"),
    ("PDYN", (-0.25, 0.42), "right"),
    ("KHDRBS3", (0.05, -0.40), "center"),
    ("TSHZ1", (0.32, 0.0), "left"),
    ("PDLIM3", (0.0, 0.32), "center"),
    ("OPRM1", (-0.05, 0.35), "center"),
    ("CALD1", (0.02, 0.34), "center"),
    ("LUZP2", (0.05, 0.32), "center"),
    ("CA10", (0.08, 0.32), "center"),
    ("CHD7", (-0.12, 0.28), "center"),
    ("FBN2", (0.0, -0.35), "center"),
]


def main() -> None:
    import numpy as np
    import pandas as pd

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    df = ah.read_xlsx_sheet(ah.data_path(data_dir, "data_s10"), "6 - D1 striosome vs matrix")
    df["lfc_hs"] = pd.to_numeric(df["DESeq2_log2FC_hs"], errors="coerce").fillna(0.0)
    df["lfc_mm"] = pd.to_numeric(df["DESeq2_log2FC_mm"], errors="coerce").fillna(0.0)
    df["fdr_hs"] = pd.to_numeric(df["DESeq2_FDR_hs"], errors="coerce").fillna(1.0)
    df["fdr_mm"] = pd.to_numeric(df["DESeq2_FDR_mm"], errors="coerce").fillna(1.0)
    df["mlogp_hs"] = -np.log10(df["fdr_hs"].clip(lower=1e-150))

    hs_s = (df["lfc_hs"] > 1.0) & (df["fdr_hs"] < 0.05)
    mm_s = (df["lfc_mm"] > 1.0) & (df["fdr_mm"] < 0.05)
    df["category"] = np.where(hs_s & mm_s, "shared",
                     np.where(hs_s & ~mm_s, "human_only",
                     np.where(~hs_s & mm_s, "mouse_only", "other")))
    df[["hs_symbol", "mm_symbol", "lfc_mm", "lfc_hs", "fdr_hs", "fdr_mm", "mlogp_hs", "category"]].to_csv(
        out_dir / "fig4i_d1_striosome_vs_matrix.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(5.1, 5.1), facecolor="white")
    palette = {"other": "#363636", "mouse_only": "#5C6BC0", "human_only": "#E5533C", "shared": "#43A047"}
    alphas = {"other": 0.45, "mouse_only": 0.68, "human_only": 0.72, "shared": 0.85}

    def dot_sizes(mlogp: np.ndarray) -> np.ndarray:
        return 14.0 + 230.0 * np.clip(mlogp / 150.0, 0.0, 1.0) ** 0.75

    for grp in ("other", "mouse_only", "human_only", "shared"):
        sub = df[df["category"] == grp]
        ax.scatter(
            sub["lfc_mm"], sub["lfc_hs"],
            s=dot_sizes(sub["mlogp_hs"].to_numpy()),
            color=palette[grp], alpha=alphas[grp],
            edgecolor="black", linewidth=0.5, rasterized=(grp == "other"),
            zorder=2 if grp == "other" else (3 if grp != "shared" else 4),
        )

    ax.axhline(0, color="black", linestyle=":", linewidth=1.6, zorder=5)
    ax.axvline(0, color="black", linestyle=":", linewidth=1.6, zorder=5)

    by_g = df.drop_duplicates("hs_symbol").set_index("hs_symbol")
    n_found = 0
    for g, (dx, dy), ha in LABELS_4I:
        if g in by_g.index:
            n_found += 1
            x0 = float(by_g.loc[g, "lfc_mm"])
            y0 = float(by_g.loc[g, "lfc_hs"])
            ax.annotate(
                g, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                ha=ha, va="center", fontsize=6.9, fontstyle="italic",
                arrowprops=dict(arrowstyle="-", color="#222222", lw=0.6, shrinkA=1, shrinkB=3),
                zorder=7,
            )

    # Top-right size legend cleanly inside axes frame
    ax_sz = fig.add_axes([0.60, 0.76, 0.27, 0.11])
    ax_sz.axis("off")
    ax_sz.text(0.0, 0.65, "human sig.\n(-log₁₀p):", ha="left", va="center", fontsize=6.8)
    for xk, val in [(0.48, 1), (0.65, 50), (0.85, 150)]:
        ax_sz.scatter([xk], [0.68], s=float(dot_sizes(np.array([val]))[0]), color="#9E9E9E", edgecolor="black", linewidth=0.5, clip_on=False)
        ax_sz.text(xk, 0.14, str(val), ha="center", va="top", fontsize=6.6)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)

    ax.set_xlim(-1.0, 4.0)
    ax.set_ylim(-1.0, 4.0)
    ax.set_xticks([-1, 0, 1, 2, 3, 4])
    ax.set_yticks([-1, 0, 1, 2, 3, 4])
    ax.set_xlabel("Log₂FC (Mouse D1 striosome / matrix)", fontsize=8.8)
    ax.set_ylabel("Log₂FC (Human D1 striosome / matrix)", fontsize=8.8)
    ax.set_title("Species divergent striosomal identity", fontsize=9.8, fontweight="bold", pad=12)
    ax.text(0.5, 1.01, "Red: human-only  |  Blue: mouse-only  |  Green: species shared",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0, color="#333333")

    ah.save_figure(fig, out_dir, "fig4i")
    plt.close(fig)

    th_cat = str(by_g.loc["TH", "category"])
    oprm1_cat = str(by_g.loc["OPRM1", "category"])
    metrics = {
        "n_species_shared_striosome_genes": int((df["category"] == "shared").sum()),
        "n_human_only_striosome_genes": int((df["category"] == "human_only").sum()),
        "n_mouse_only_striosome_genes": int((df["category"] == "mouse_only").sum()),
        "n_annotated_genes_found": n_found,
        "th_human_specific_oprm1_mouse_biased": bool(th_cat == "human_only" and oprm1_cat == "mouse_only"),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
