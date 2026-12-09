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
"""Reproduce Figure 4C: Cell type-specificity of species DEGs at log2FC > 4 (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


TWELVE_TABS = [
    ("D1 matrix MSN (D)", "D1 matrix MSN"),
    ("D2 matrix MSN (D)", "D2 matrix MSN"),
    ("D1 striosome MSN (D)", "D1 striosome MSN"),
    ("D2 striosome MSN (D)", "D2 striosome MSN"),
    ("D1 outlier MSN (D)", "D1 outlier MSN"),
    ("D2 outlier MSN (D)", "D2 outlier MSN"),
    ("D1 interface MSN (D)", "D1 interface MSN"),
    ("PTHLH int. (D)", "PTHLH int."),
    ("TAC3 int. (D)", "TAC3 / Th int."),
    ("SST.NPY int. (D)", "SST/NPY int."),
    ("D1.3 granular int. (D)", "D1/3 granular int."),
    ("CHAT int. (D)", "CHAT int."),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    tabs = [t for t, _ in TWELVE_TABS]
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s9"), tabs)

    hs_sets: dict[str, set[str]] = {}
    mm_sets: dict[str, set[str]] = {}
    for t in tabs:
        df = sheets[t]
        hs_gene = df["gene"].astype(str).str.split().str[0]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        hs_sets[t] = set(hs_gene[(fdr < 0.05) & (lfc > 4.0)])
        mm_sets[t] = set(hs_gene[(fdr < 0.05) & (lfc < -4.0)])

    h_cnt: Counter = Counter()
    m_cnt: Counter = Counter()
    h_genes: dict[tuple, set[str]] = {}
    m_genes: dict[tuple, set[str]] = {}
    for g in set().union(*hs_sets.values()):
        k = tuple(i for i, t in enumerate(tabs) if g in hs_sets[t])
        h_cnt[k] += 1
        h_genes.setdefault(k, set()).add(g)
    for g in set().union(*mm_sets.values()):
        k = tuple(i for i, t in enumerate(tabs) if g in mm_sets[t])
        m_cnt[k] += 1
        m_genes.setdefault(k, set()).add(g)

    all_keys = sorted(set(h_cnt) | set(m_cnt), key=lambda k: (-(h_cnt[k] + m_cnt[k]), -h_cnt[k], k))
    top22 = all_keys[:22]

    rows = []
    for rank, k in enumerate(top22, 1):
        rows.append({
            "rank": rank,
            "is_cell_type_specific": len(k) == 1,
            "cell_types": "; ".join(TWELVE_TABS[i][1] for i in k),
            "human_enriched_degs": int(h_cnt[k]),
            "mouse_enriched_degs": int(m_cnt[k]),
            "total_degs": int(h_cnt[k] + m_cnt[k]),
        })
    pd.DataFrame(rows).to_csv(out_dir / "fig4c_species_deg_upset.csv", index=False)

    # --- Plot Figure 4C ---
    fig = plt.figure(figsize=(7.6, 5.2), facecolor="white")
    gs = GridSpec(2, 1, height_ratios=[1.15, 1.05], hspace=0.08, left=0.22, right=0.98, top=0.84, bottom=0.05)
    ax_bar = fig.add_subplot(gs[0])
    ax_mat = fig.add_subplot(gs[1], sharex=ax_bar)

    x = np.arange(len(top22))
    h_vals = np.array([h_cnt[k] for k in top22])
    m_vals = np.array([m_cnt[k] for k in top22])
    colors = ["#D85B9D" if len(k) == 1 else "#B0B0B0" for k in top22]

    ax_bar.bar(x, h_vals, width=0.76, color=colors, edgecolor="black", linewidth=0.5)
    ax_bar.bar(x, -m_vals, width=0.76, color=colors, edgecolor="black", linewidth=0.5)
    ax_bar.axhline(0, color="black", linewidth=0.9)
    ax_bar.set_ylim(-108, 125)
    ax_bar.set_yticks([-100, -50, 0, 50, 100])
    ax_bar.set_yticklabels(["100", "50", "0", "50", "100"], fontsize=7.8)
    ax_bar.set_ylabel("# of DEGs\n(log₂FC > 4)", fontsize=8.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["bottom"].set_visible(False)
    ax_bar.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bar.set_title("Cell type-specificity of species DEGs", fontsize=10.5, fontweight="bold", pad=22)

    ax_bar.text(-0.15, 0.78, "Human\nenriched", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.4, fontweight="bold", color="#B71C1C")
    ax_bar.text(-0.15, 0.24, "Mouse\nenriched", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.4, fontweight="bold", color="#1A237E")
    ax_bar.legend(
        handles=[Patch(facecolor="#D85B9D", edgecolor="black", linewidth=0.5, label="cell type-specific")],
        loc="upper right", frameon=False, fontsize=7.8,
    )

    k2x = {k: i for i, k in enumerate(top22)}
    anns = [
        (k2x[(11,)], h_cnt[(11,)], 3.2, 110, "ADCYAP1\nGNRH1\nGALR1", "center"),
        (k2x[(11,)], -m_cnt[(11,)], 2.0, -96, "Tacr3", "center"),
        (k2x[(8,)], h_cnt[(8,)], 5.6, 78, "TAC3", "center"),
        (k2x[(8,)], -m_cnt[(8,)], 5.2, -88, "Th", "center"),
        (k2x[(4,)], h_cnt[(4,)], 8.4, 86, "TRHDE\nKIT", "center"),
        (k2x[(4,)], -m_cnt[(4,)], 8.0, -76, "Egf", "center"),
        (k2x[(5,)], h_cnt[(5,)], 15.6, 84, "TTN\nSULF2", "center"),
        (k2x[(5,)], -m_cnt[(5,)], 16.0, -64, "Npffr1", "center"),
        (k2x[(2,)], h_cnt[(2,)], 18.6, 66, "PTPRQ\nTH", "center"),
    ]
    for xi, yi, tx, ty, txt, ha in anns:
        ax_bar.annotate(
            txt, xy=(xi, yi), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.8, fontstyle="italic",
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.65, shrinkA=1, shrinkB=2),
        )

    n_r = len(TWELVE_TABS)
    for col_i, k in enumerate(top22):
        active = set(k)
        for row_i in range(n_r):
            yr = n_r - 1 - row_i
            if row_i in active:
                ax_mat.scatter([col_i], [yr], s=52, color="#555555", edgecolor="black", linewidth=0.75, zorder=3)
            else:
                ax_mat.scatter([col_i], [yr], s=44, color="#D8D8D8", edgecolor="none", zorder=2)

    ax_mat.set_yticks(range(n_r))
    ax_mat.set_yticklabels([lbl for _, lbl in reversed(TWELVE_TABS)], fontsize=8.0)
    ax_mat.set_xlim(-0.7, len(top22) - 0.3)
    ax_mat.set_ylim(-0.6, n_r - 0.4)
    ax_mat.set_xticks([])
    ax_mat.tick_params(axis="y", length=0, pad=4)
    for sp in ("top", "right", "bottom", "left"):
        ax_mat.spines[sp].set_visible(False)

    ah.save_figure(fig, out_dir, "fig4c")
    plt.close(fig)

    chat_ok = (
        {"ADCYAP1", "GNRH1", "GALR1"}.issubset(h_genes.get((11,), set()))
        and "TACR3" in m_genes.get((11,), set())
    )
    metrics = {
        "n_bars_displayed": len(top22),
        "all_12_shared_bar_is_first": bool(top22[0] == tuple(range(12))),
        "all_12_shared_human_degs": int(h_cnt[tuple(range(12))]),
        "all_12_shared_mouse_degs": int(m_cnt[tuple(range(12))]),
        "chat_specific_callouts_verified": bool(chat_ok),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
