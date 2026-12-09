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
"""Reproduce Figure 3F: Regional bias in opioid receptors and signaling (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


OPIOID_GENES = [
    ("PENK", "ligand"), ("PDYN", "ligand"), ("POMC", "ligand"),
    ("OPRM1", "receptor"), ("OPRK1", "receptor"), ("OPRD1", "receptor"),
    ("OPRL1", "receptor"), ("GPR139", "receptor"),
    ("PTN", "enzyme"), ("MME", "enzyme"), ("ECE1", "enzyme"), ("ECE2", "enzyme"),
    ("IDE", "enzyme"), ("ACE", "enzyme"), ("DPP4", "enzyme"), ("RNPEP", "enzyme"),
]

COLS_3F = [
    ("D1 matrix MSN", "D1 matrix"),
    ("D2 matrix MSN", "D2 matrix"),
    ("D1 striosome MSN", "D1 striosome"),
    ("D2 striosome MSN", "D2 striosome"),
    ("D1 outlier MSN", "D1 outlier"),
    ("D2 outlier MSN", "D2 outlier"),
    ("TAC3 interneuron", "TAC3 Int"),
    ("PTHLH interneuron", "PTHLH Int"),
    ("SST NPY interneuron", "SST/NPY Int"),
    ("CHAT interneuron", "CHAT Int"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s7"), [t for t, _ in COLS_3F])
    indexed = {}
    for t, _ in COLS_3F:
        df = sheets[t].copy()
        df["gene"] = df["gene"].astype(str)
        df["DESeq2_log2FC"] = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        df["DESeq2_FDR"] = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        indexed[t] = df.drop_duplicates(subset=["gene"]).set_index("gene")

    rows = []
    lfc_mat = np.full((len(OPIOID_GENES), len(COLS_3F)), np.nan)
    mlogp_mat = np.full((len(OPIOID_GENES), len(COLS_3F)), np.nan)
    for i, (g, grp) in enumerate(OPIOID_GENES):
        for j, (tab, lbl) in enumerate(COLS_3F):
            d = indexed[tab]
            if g in d.index:
                lv = float(d.loc[g, "DESeq2_log2FC"])
                fv = float(d.loc[g, "DESeq2_FDR"])
                if pd.notna(lv) and pd.notna(fv):
                    # Colorbar convention in Figure 3F: teal (-2) = dorsal (Pt), orange (+2) = ventral (NAc)
                    lfc_plot = -lv
                    mlogp = -np.log10(max(fv, 1e-300))
                    lfc_mat[i, j] = lfc_plot
                    mlogp_mat[i, j] = mlogp
                    rows.append({
                        "gene": g, "group": grp, "cell_type": lbl,
                        "DESeq2_log2FC_dorsal_vs_ventral": lv,
                        "plot_log2FC_ventral_vs_dorsal": lfc_plot,
                        "DESeq2_FDR": fv, "neg_log10_fdr": mlogp,
                    })
    pd.DataFrame(rows).to_csv(out_dir / "fig3f_opioid_regional.csv", index=False)

    # --- Plot Figure 3F ---
    cmap_to = LinearSegmentedColormap.from_list("teal_orange", ["#008989", "#7EC8C8", "#FFFFFF", "#F4B07A", "#E0701E"])
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)

    fig, ax = plt.subplots(figsize=(4.1, 6.2), facecolor="white")
    n_r, n_c = len(OPIOID_GENES), len(COLS_3F)

    # Row-group shaded label boxes on left (matching published Figure 3F)
    grp_boxes = [
        (n_r - 3, 3, "#F2F2F2", "black"),   # PENK, PDYN, POMC
        (n_r - 8, 5, "#C8C8C8", "black"),   # OPRM1..GPR139
        (0, 8, "#525252", "white"),         # PTN..RNPEP
    ]
    for y0, h, bg, _ in grp_boxes:
        ax.add_patch(Rectangle((-3.05, y0 - 0.5), 2.45, h, facecolor=bg, edgecolor="none", clip_on=False, zorder=0))

    for i, (g, grp) in enumerate(OPIOID_GENES):
        y = n_r - 1 - i
        tcol = "white" if grp == "enzyme" else "black"
        ax.text(-0.75, y, g, ha="right", va="center", fontsize=8.6, fontstyle="italic", color=tcol)
        for j in range(n_c):
            ml = mlogp_mat[i, j]
            lv = lfc_mat[i, j]
            if np.isnan(ml) or ml < 1.301:
                ax.scatter([j], [y], s=3.5, color="#333333", edgecolor="none", zorder=2)
            else:
                # Linear area scaling from 1.3 (pinpoint) to 10+ so max dots fit crisply inside cells
                frac = np.clip((ml - 1.3) / (10.0 - 1.3), 0.0, 1.0)
                sz = 3.5 + 131.5 * frac
                col = cmap_to(norm(np.clip(lv, -2.0, 2.0)))
                ax.scatter([j], [y], s=sz, color=col, edgecolor="black", linewidth=0.60, zorder=3)

    ax.set_xlim(-0.6, n_c - 0.4)
    ax.set_ylim(-0.6, n_r - 0.4)
    ax.set_xticks(range(n_c))
    ax.set_xticklabels([lbl for _, lbl in COLS_3F], rotation=90, fontsize=8.0)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=4)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Regional bias in opioid\nreceptors and signaling", fontsize=10.2, fontweight="bold", pad=10)

    # Bottom-left legends: colorbar + size legend
    sm = plt.cm.ScalarMappable(cmap=cmap_to, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.11, 0.165, 0.18, 0.022])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-2, 0, 2])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=6.8, pad=1)
    fig.text(0.012, 0.175, "log₂FC", fontsize=7.2, va="center")

    ax_sz = fig.add_axes([0.04, 0.04, 0.25, 0.09])
    ax_sz.axis("off")
    ax_sz.text(0.5, 0.88, "-log₁₀(adj. p)", ha="center", va="center", fontsize=7.4)
    for xk, val, lbl_s in [(0.15, 1.3, "1.3\n(n.s.)"), (0.48, 3.6, "3.6"), (0.82, 10.0, "10")]:
        sz = 3.5 if val <= 1.3 else 3.5 + 131.5 * ((val - 1.3) / 8.7)
        ax_sz.scatter([xk], [0.46], s=sz, color="black", clip_on=False)
        ax_sz.text(xk, 0.02, lbl_s, ha="center", va="top", fontsize=6.6)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(-0.2, 1.0)

    plt.subplots_adjust(left=0.35, right=0.97, top=0.90, bottom=0.22)
    ah.save_figure(fig, out_dir, "fig3f")
    plt.close(fig)

    # Targets check
    oprm1_ok = all(
        indexed[t].loc["OPRM1", "DESeq2_log2FC"] < -0.5 and indexed[t].loc["OPRM1", "DESeq2_FDR"] < 0.05
        for t in ("D1 matrix MSN", "D2 matrix MSN", "D1 striosome MSN", "D2 striosome MSN")
    )
    dorsal_ok = (
        indexed["D2 matrix MSN"].loc["OPRD1", "DESeq2_log2FC"] > 0.5
        and indexed["D2 matrix MSN"].loc["OPRD1", "DESeq2_FDR"] < 0.05
        and indexed["D1 matrix MSN"].loc["MME", "DESeq2_log2FC"] > 1.0
        and indexed["D1 matrix MSN"].loc["PTN", "DESeq2_log2FC"] > 1.0
    )
    metrics = {
        "n_opioid_genes": len(OPIOID_GENES),
        "n_neuron_types": len(COLS_3F),
        "oprm1_d1_matrix_lfc": float(indexed["D1 matrix MSN"].loc["OPRM1", "DESeq2_log2FC"]),
        "mme_d2_matrix_lfc": float(indexed["D2 matrix MSN"].loc["MME", "DESeq2_log2FC"]),
        "ptn_d1_matrix_plot_log2fc": round(float(-indexed["D1 matrix MSN"].loc["PTN", "DESeq2_log2FC"]), 4),
        "oprm1_ventral_in_matrix_and_striosome": bool(oprm1_ok),
        "oprd1_mme_ptn_dorsal_enriched": bool(dorsal_ok),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
