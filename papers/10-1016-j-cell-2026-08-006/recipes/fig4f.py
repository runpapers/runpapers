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
"""Reproduce Figure 4F-left: Species-divergent neurotransmitter receptor expression (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


RECEPTORS_4F = ["CHRM1", "CHRM2", "CHRM3", "CHRM4", "CHRM5", "GRIK1", "GABRQ", "GLRA1", "GRIA3", "GRIN3A"]

COLS_4F = [
    ("D1 matrix MSN (D)", "D1 matrix"),
    ("D1 striosome MSN (D)", "D1 striosome"),
    ("D1 outlier MSN (D)", "D1 outlier"),
    ("D1 interface MSN (D)", "D1 interface"),
    ("D2 matrix MSN (D)", "D2 matrix"),
    ("D2 striosome MSN (D)", "D2 striosome"),
    ("D2 outlier MSN (D)", "D2 outlier"),
    ("TAC3 int. (D)", "TAC3 / Th Int"),
    ("PTHLH int. (D)", "PTHLH Int"),
    ("SST.NPY int. (D)", "SST/NPY Int"),
    ("D1.3 granular int. (D)", "D1/3 granular Int"),
    ("CHAT int. (D)", "CHAT Int"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s9"), [t for t, _ in COLS_4F])
    indexed = {}
    for t, _ in COLS_4F:
        df = sheets[t].copy()
        df["hs_gene"] = df["gene"].astype(str).str.split().str[0]
        df["DESeq2_log2FC"] = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        df["DESeq2_FDR"] = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        indexed[t] = df.drop_duplicates(subset=["hs_gene"]).set_index("hs_gene")

    lfc_mat = np.full((len(RECEPTORS_4F), len(COLS_4F)), np.nan)
    mlogp_mat = np.full((len(RECEPTORS_4F), len(COLS_4F)), np.nan)
    rows = []
    for i, g in enumerate(RECEPTORS_4F):
        for j, (tab, lbl) in enumerate(COLS_4F):
            d = indexed[tab]
            if g in d.index:
                lv = float(d.loc[g, "DESeq2_log2FC"])
                fv = float(d.loc[g, "DESeq2_FDR"])
                if pd.notna(lv) and pd.notna(fv):
                    ml = -np.log10(max(fv, 1e-150))
                    lfc_mat[i, j] = lv
                    mlogp_mat[i, j] = ml
                    rows.append({"gene": g, "cell_type": lbl, "log2FC": lv, "FDR": fv, "neg_log10_fdr": ml})
    pd.DataFrame(rows).to_csv(out_dir / "fig4f_receptors_species.csv", index=False)

    cmap_bwr = LinearSegmentedColormap.from_list("species_bwr", ["#1D4E89", "#6F9BD1", "#FFFFFF", "#F08C7E", "#C62828"])
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)

    fig, ax = plt.subplots(figsize=(5.4, 4.7), facecolor="white")
    n_r, n_c = len(RECEPTORS_4F), len(COLS_4F)
    # Subtle light-gray highlight band behind CHRM5 (row index 4 -> y=5) matching published Figure 4F
    ax.axhspan(n_r - 1 - 4 - 0.48, n_r - 1 - 4 + 0.48, facecolor="#EBEBEB", edgecolor="none", zorder=0)
    for i in range(n_r):
        y = n_r - 1 - i
        for j in range(n_c):
            ml = mlogp_mat[i, j]
            lv = lfc_mat[i, j]
            if np.isnan(ml) or ml < 1.301:
                ax.scatter([j], [y], s=4.0, color="#333333", edgecolor="none", zorder=2)
            else:
                frac = np.clip((ml - 1.3) / (150.0 - 1.3), 0.0, 1.0)
                sz = 4.0 + 206.0 * frac
                col = cmap_bwr(norm(np.clip(lv, -6.0, 6.0)))
                ax.scatter([j], [y], s=sz, color=col, edgecolor="#222222", linewidth=0.55, zorder=3)

    ax.set_xlim(-0.6, n_c - 0.4)
    ax.set_ylim(-0.6, n_r - 0.4)
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([lbl for _, lbl in COLS_4F], rotation=90, fontsize=7.8)
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(list(reversed(RECEPTORS_4F)), fontsize=8.2, fontstyle="italic")
    ax.tick_params(length=0, pad=4)
    ax.set_title("Species divergent neurotransmitter\nreceptor expression", fontsize=9.8, fontweight="bold", pad=10)

    # Bottom-left colorbar + linear-area size legend tightened neatly under y-labels
    sm = plt.cm.ScalarMappable(cmap=cmap_bwr, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.075, 0.195, 0.165, 0.024])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-6, 0, 6])
    cb.ax.tick_params(labelsize=6.8, pad=1)
    cax.set_title("log₂FC (Human/Mouse)", fontsize=6.8, pad=2.5)

    ax_sz = fig.add_axes([0.065, 0.025, 0.185, 0.095])
    ax_sz.axis("off")
    ax_sz.text(0.5, 0.88, "-log₁₀(adj. p)", ha="center", va="center", fontsize=6.8)
    for xk, val, lbl_s in [(0.15, 1.3, "1.3\n(n.s.)"), (0.48, 14.0, "14"), (0.82, 150.0, "150")]:
        sz = 4.0 if val <= 1.3 else 4.0 + 206.0 * ((val - 1.3) / 148.7)
        ax_sz.scatter([xk], [0.46], s=sz, color="black", clip_on=False)
        ax_sz.text(xk, 0.02, lbl_s, ha="center", va="top", fontsize=6.4)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(-0.2, 1.0)

    plt.subplots_adjust(left=0.29, right=0.97, top=0.88, bottom=0.27)
    ah.save_figure(fig, out_dir, "fig4f")
    plt.close(fig)

    chrm5_idx = RECEPTORS_4F.index("CHRM5")
    chrm5_pos = int(np.sum(lfc_mat[chrm5_idx] > 3.0))
    metrics = {
        "n_receptors": len(RECEPTORS_4F),
        "n_neuron_types": len(COLS_4F),
        "chrm5_n_types_lfc_gt_3": chrm5_pos,
        "chrm5_human_enriched_across_11_types": bool(chrm5_pos == 11),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
