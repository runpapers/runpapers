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
"""Reproduce Figure 6A: Huntington's disease genetic modifier expression across striatal cell types and subcompartments (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# 7 visual column blocks matching Data S13 (mmc14.xlsx) 1-based data indices 1..28
BLOCKS_6A = [
    ("(i) Cell class", list(range(1, 6)), ["MSNs", "Interneurons", "Striatal\nassoc. neuron", "Glial", "Vascular"], "bwr", 1.5),
    ("(ii) MSN subtype", list(range(6, 15)), ["D1 matrix", "D2 matrix", "D1 striosome", "D2 striosome", "D1 outlier", "D2 outlier", "D1-TAFA1", "D2-TAFA1", "D1 interface"], "bwr", 1.5),
    ("Dorsoventral", list(range(15, 21)), ["D1 matrix", "D2 matrix", "D1 striosome", "D2 striosome", "D1 outlier", "D2 outlier"], "ot", 0.2),
    ("Strio. vs Mat.", list(range(21, 23)), ["D1 MSN", "D2 MSN"], "bwr", 0.2),
    ("D1 vs D2", list(range(23, 25)), ["matrix", "striosome"], "pg", 0.2),
    ("(iv) Species\ndifferences", list(range(25, 27)), ["D1 matrix", "D2 matrix"], "bwr", 2.0),
    ("(v) Age", list(range(27, 29)), ["D1 matrix", "D2 matrix"], "bwr", 2.0),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.gridspec import GridSpec

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    p13 = ah.data_path(data_dir, "data_s13")
    lfc_rows = ah.read_xlsx_raw_rows(p13, "Log2FC")
    p_rows = ah.read_xlsx_raw_rows(p13, "adj-p")

    col_names = lfc_rows[1][1:]
    genes = [str(r[0]) for r in lfc_rows[2:]]
    n_g = len(genes)
    n_c = len(col_names)

    lfc_mat = np.full((n_g, n_c), np.nan)
    adjp_mat = np.full((n_g, n_c), np.nan)
    flat_rows = []
    for i, (rl, rp) in enumerate(zip(lfc_rows[2:], p_rows[2:])):
        for j in range(n_c):
            lv = rl[j + 1]
            pv = rp[j + 1]
            lv_f = float(lv) if lv not in ("", None) else np.nan
            pv_f = float(pv) if pv not in ("", None) else np.nan
            lfc_mat[i, j] = lv_f
            adjp_mat[i, j] = pv_f
            flat_rows.append({"gene": genes[i], "col_idx": j + 1, "column": str(col_names[j]), "log2FC": lv_f, "adj_p": pv_f})
    pd.DataFrame(flat_rows).to_csv(out_dir / "fig6a_hd_modifiers.csv", index=False)

    cmaps = {
        "bwr": LinearSegmentedColormap.from_list("hd_bwr", ["#1B4F9C", "#78A5D4", "#FFFFFF", "#F4A582", "#C62828"]),
        "ot": LinearSegmentedColormap.from_list("hd_ot", ["#D48A3E", "#F0C99E", "#FFFFFF", "#82C2C2", "#1A8585"]),
        "pg": LinearSegmentedColormap.from_list("hd_pg", ["#9B4D96", "#D9A8D6", "#FFFFFF", "#A1D4A8", "#2E8B57"]),
    }

    def dot_size(mlogp: float) -> float:
        if np.isnan(mlogp) or mlogp < 1.301:
            return 16.0
        frac = np.clip((mlogp - 1.3) / (33.0 - 1.3), 0.0, 1.0)
        return 30.0 + 115.0 * (frac ** 0.55)

    fig = plt.figure(figsize=(11.4, 6.8), facecolor="white")
    fig.suptitle("Huntington's disease genetic modifier expression", x=0.04, y=0.975, ha="left",
                 fontsize=11.0, fontweight="bold")
    widths = [len(b[1]) for b in BLOCKS_6A]
    gs = GridSpec(1, len(BLOCKS_6A), width_ratios=widths, wspace=0.10,
                  left=0.11, right=0.98, top=0.75, bottom=0.17)

    block_axes = []
    for b_idx, (b_title, idxs_1based, xlabels, ck, vmax) in enumerate(BLOCKS_6A):
        ax = fig.add_subplot(gs[b_idx])
        block_axes.append(ax)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        for i in range(n_g):
            y = n_g - 1 - i
            for c_pos, col_1 in enumerate(idxs_1based):
                j = col_1 - 1
                lv = lfc_mat[i, j]
                pv = adjp_mat[i, j]
                if np.isnan(lv) or np.isnan(pv):
                    ax.scatter([c_pos], [y], s=14.0, color="#FFFFFF", edgecolor="#999999", linewidth=0.5, zorder=2)
                else:
                    ml = -np.log10(max(pv, 1e-33))
                    sig = pv < 0.05
                    col = cmaps[ck](norm(np.clip(lv, -vmax, vmax)))
                    ax.scatter(
                        [c_pos], [y],
                        s=dot_size(ml),
                        color=col,
                        edgecolor="black" if sig else "#666666",
                        linewidth=1.25 if sig else 0.45,
                        zorder=3 if sig else 2,
                    )

        ax.set_xlim(-0.6, len(idxs_1based) - 0.4)
        ax.set_ylim(-0.6, n_g - 0.4)
        ax.set_xticks(range(len(idxs_1based)))
        ax.set_xticklabels(xlabels, rotation=90, fontsize=7.6)
        ax.tick_params(axis="x", length=0, pad=3)
        if b_idx == 0:
            ax.set_yticks(range(n_g))
            ax.set_yticklabels(list(reversed(genes)), fontsize=8.4, fontstyle="italic")
            ax.tick_params(axis="y", length=0, pad=5)
            ax.set_ylabel("HD genetic modifiers", fontsize=8.8, fontweight="bold", labelpad=6)
        else:
            ax.set_yticks([])

        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_linewidth(0.65)
            ax.spines[sp].set_color("#777777")

    # Clean block headers strictly above the colorbar band (zero overlap)
    p = [a.get_position() for a in block_axes]
    fig.text(0.5 * (p[0].x0 + p[0].x1), 0.915, "(i) Cell class", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p[1].x0 + p[1].x1), 0.915, "(ii) MSN subtype", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p[2].x0 + p[4].x1), 0.915, "(iii) Subcompartment differences", ha="center", va="center", fontsize=8.4, fontweight="bold")
    fig.text(0.5 * (p[5].x0 + p[5].x1), 0.915, "(iv) Species\ndifferences", ha="center", va="center", fontsize=8.0, fontweight="bold")
    fig.text(0.5 * (p[6].x0 + p[6].x1), 0.915, "(v) Age", ha="center", va="center", fontsize=8.4, fontweight="bold")

    # Top legends: colorbars (rotated ticks on narrow panels) + dot size legend
    cb_specs = [
        (0.145, 0.12, "bwr", 1.5, "log₂FC (class/subtype)", False),
        (0.5 * (p[2].x0 + p[2].x1) - 0.045, 0.09, "ot", 0.2, "DV (V← →D)", False),
        (p[3].x0 + 0.002, p[3].width - 0.004, "bwr", 0.2, "Mat← →Str", True),
        (p[4].x0 + 0.002, p[4].width - 0.004, "pg", 0.2, "D2← →D1", True),
        (p[5].x0 + 0.002, p[5].width - 0.004, "bwr", 2.0, "Mm← →Hs", True),
        (p[6].x0 + 0.002, p[6].width - 0.004, "bwr", 2.0, "Age", True),
    ]
    for x0, w0, ck, vm, title, rot_ticks in cb_specs:
        cax = fig.add_axes([x0, 0.820, w0, 0.016])
        sm = plt.cm.ScalarMappable(cmap=cmaps[ck], norm=TwoSlopeNorm(vmin=-vm, vcenter=0.0, vmax=vm))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks([-vm, 0, vm])
        cb.set_ticklabels([f"-{vm:g}", "0", f"{vm:g}"])
        if rot_ticks:
            plt.setp(cb.ax.get_xticklabels(), rotation=90, fontsize=5.8, va="top", ha="center")
            cb.ax.tick_params(pad=1.5, length=2)
        else:
            cb.ax.tick_params(labelsize=6.1, pad=1.5, length=2)
        cax.set_title(title, fontsize=6.4, pad=2.5)

    ax_sz = fig.add_axes([0.30, 0.785, 0.20, 0.085])
    ax_sz.axis("off")
    ax_sz.text(0.0, 0.52, "-log₁₀p:", ha="left", va="center", fontsize=7.4)
    for xk, val, lbl_s, bold in [(0.34, 0.5, "n.s.", False), (0.52, 1.35, "1.3", True), (0.71, 3.0, "3.0", True), (0.91, 33.0, "33", True)]:
        ax_sz.scatter([xk], [0.58], s=dot_size(val), color="#B8B8B8", edgecolor="black" if bold else "#666666",
                      linewidth=1.2 if bold else 0.5, clip_on=False)
        ax_sz.text(xk, 0.06, lbl_s, ha="center", va="top", fontsize=6.6)
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)

    ah.save_figure(fig, out_dir, "fig6a")
    plt.close(fig)

    g2i = {g: i for i, g in enumerate(genes)}
    msh2_ok = (
        lfc_mat[g2i["MSH2"], 0] > 1.0 and adjp_mat[g2i["MSH2"], 0] < 0.05
        and lfc_mat[g2i["MSH2"], 14] > 0.2 and adjp_mat[g2i["MSH2"], 14] < 0.05
        and lfc_mat[g2i["MSH2"], 24] > 2.0 and adjp_mat[g2i["MSH2"], 24] < 0.05
    )
    msh3_ok = (
        lfc_mat[g2i["MSH3"], 0] > 0.5 and adjp_mat[g2i["MSH3"], 0] < 0.05
        and lfc_mat[g2i["MSH3"], 14] > 0.2 and adjp_mat[g2i["MSH3"], 14] < 0.05
        and lfc_mat[g2i["MSH3"], 24] > 1.0 and adjp_mat[g2i["MSH3"], 24] < 0.05
    )
    metrics = {
        "n_hd_modifiers": int(n_g),
        "n_comparison_columns": int(n_c),
        "msh2_msn_lfc": float(lfc_mat[g2i["MSH2"], 0]),
        "msh3_msn_lfc": float(lfc_mat[g2i["MSH3"], 0]),
        "msh2_species_d1_matrix_lfc": float(lfc_mat[g2i["MSH2"], 24]),
        "msh2_msh3_dorsal_and_human_enriched": bool(msh2_ok and msh3_ok),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
