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
"""Reproduce Figure 3D: Paired dorsal putamen versus ventral nucleus accumbens DEG counts across human striatal neuron subtypes from Data S7 (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# (display_label, data_s7_sheet_or_None) in exact printed Figure 3D order
ROWS_3D = [
    ("D2 matrix MSN", "D2 matrix MSN"),
    ("D1 matrix MSN", "D1 matrix MSN"),
    ("D1 striosome MSN", "D1 striosome MSN"),
    ("D2 striosome MSN", "D2 striosome MSN"),
    ("D1 outlier MSN", "D1 outlier MSN"),
    ("D2 outlier MSN", "D2 outlier MSN"),
    ("PTHLH Int.", "PTHLH interneuron"),
    ("TAC3 Int.", "TAC3 interneuron"),
    ("SST/NPY Int.", "SST NPY interneuron"),
    ("CHAT Int.", "CHAT interneuron"),
    ("D1/3 granular Int.", "D1.3 granular int."),
    ("D1-$TAFA1$ MSN", None),
    ("D1 interface MSN", "D1 interface MSN"),
    ("CHAT-$NGFR$", None),
    ("Exc-$SLC17A6$/$TCF7L2$", None),
    ("Inh-$GBX1$/$SHH$", None),
    ("D2-$TAFA1$ MSN", None),
    ("Inh-$NPY$/$PLEKHH2$", None),
    ("Inh-$CCK$", None),
    ("Inh-$CYP26B1$", None),
    ("Inh-$TRDN$", None),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Ellipse, Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    open_tabs = [tab for _, tab in ROWS_3D if tab is not None]
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s7"), open_tabs)

    counts: dict[str, tuple[int, int]] = {}
    out_rows = []
    for lbl, tab in ROWS_3D:
        if tab is None:
            out_rows.append({"subtype": lbl.replace("$", ""), "data_s7_tab": "", "dorsal_pt_degs_lfc1": np.nan, "ventral_nac_degs_lfc1": np.nan})
        else:
            df = sheets[tab]
            fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
            lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
            n_pt = int(((fdr < 0.05) & (lfc > 1.0)).sum())
            n_nac = int(((fdr < 0.05) & (lfc < -1.0)).sum())
            counts[tab] = (n_pt, n_nac)
            out_rows.append({"subtype": lbl.replace("$", ""), "data_s7_tab": tab, "dorsal_pt_degs_lfc1": n_pt, "ventral_nac_degs_lfc1": n_nac})
    pd.DataFrame(out_rows).to_csv(out_dir / "fig3d_dorsoventral_degs.csv", index=False)

    # --- Plot Figure 3D ---
    fig = plt.figure(figsize=(5.4, 7.1), facecolor="white")
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.82])
    n_rows = len(ROWS_3D)
    ax.set_xlim(0.0, 7.8)
    ax.set_ylim(-0.6, n_rows + 3.6)
    ax.axis("off")

    cmap_red = LinearSegmentedColormap.from_list("deg_red", ["#ffffff", "#fbd2d2", "#f67c7c", "#ef0000"])
    norm_red = Normalize(vmin=0.0, vmax=420.0)

    x_lbl = 2.95
    x_hm_l = 3.10
    col_w = 0.78
    x_hm_r = x_hm_l + 2 * col_w
    x_hmp_l = x_hm_r + 0.25
    x_hmp_w = 0.62

    # Column headers above heatmap
    ax.text(x_hm_l + 0.45, n_rows + 2.45, "dorso", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color="#008b8b")
    ax.text(x_hm_l + 0.45, n_rows + 2.45, "ventral", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color="#e67300")
    ax.text(x_hm_l + col_w, n_rows + 1.65, "DEGs (#)", ha="center", va="bottom", fontsize=8.5, color="#111111")

    # Teal (Pt) and Orange (NAc) circular badges (aspect-corrected Ellipse)
    c_y = n_rows + 0.72
    ax.add_patch(Ellipse((x_hm_l + 0.5 * col_w, c_y), 0.36, 0.98, facecolor="#008b8b", edgecolor="#111111", linewidth=0.9, zorder=4))
    ax.add_patch(Ellipse((x_hm_l + 1.5 * col_w, c_y), 0.36, 0.98, facecolor="#e67300", edgecolor="#111111", linewidth=0.9, zorder=4))
    ax.text(x_hm_l - 0.14, c_y + 0.30, "Pt vs. NAc\n($n$ = 18)", ha="right", va="center", fontsize=7.6, color="#222222")

    # Harmonic mean p header
    ax.text(x_hmp_l + 0.5 * x_hmp_w, n_rows + 0.20, "harmonic\nmean $p$", rotation=45, ha="left", va="bottom", fontsize=8.3, color="#111111")

    for idx, (lbl, tab) in enumerate(ROWS_3D):
        y = float(n_rows - 1 - idx)
        ax.text(x_lbl, y, lbl, ha="right", va="center", fontsize=8.2, color="#111111")
        if tab is None:
            for c_i in range(2):
                ax.add_patch(
                    Rectangle(
                        (x_hm_l + c_i * col_w, y - 0.5),
                        col_w,
                        1.0,
                        facecolor="#efefef",
                        edgecolor="#aaaaaa",
                        linewidth=0.5,
                        hatch="///",
                        zorder=2,
                    )
                )
        else:
            n_pt, n_nac = counts[tab]
            for c_i, val in enumerate((n_pt, n_nac)):
                fc = cmap_red(norm_red(min(val, 420)))
                ax.add_patch(
                    Rectangle(
                        (x_hm_l + c_i * col_w, y - 0.5),
                        col_w,
                        1.0,
                        facecolor=fc,
                        edgecolor="#777777",
                        linewidth=0.45,
                        zorder=2,
                    )
                )
                txt_col = "white" if val >= 280 else "#222222"
                ax.text(x_hm_l + (c_i + 0.5) * col_w, y, str(val), ha="center", va="center", fontsize=7.0, color=txt_col, zorder=3)

    # Outer frame around 2-column heatmap
    ax.add_patch(Rectangle((x_hm_l, -0.5), 2 * col_w, n_rows, facecolor="none", edgecolor="#111111", linewidth=1.0, zorder=5))

    # Separate narrow harmonic mean p column (hatched, not in Data S7)
    ax.add_patch(
        Rectangle(
            (x_hmp_l, -0.5),
            x_hmp_w,
            n_rows,
            facecolor="#f0f0f0",
            edgecolor="#555555",
            linewidth=0.9,
            hatch="///",
            zorder=2,
        )
    )
    ax.text(
        x_hmp_l + 0.5 * x_hmp_w,
        0.5 * (n_rows - 1),
        "not in Data S7",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.6,
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.8},
        zorder=4,
    )

    # Colorbar on the right matching print (clear spacing right of harmonic mean p strip)
    cax = fig.add_axes([0.81, 0.44, 0.042, 0.25])
    sm = plt.cm.ScalarMappable(cmap=cmap_red, norm=norm_red)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks([0, 100, 200, 300, 400])
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    cax.set_title("#\n(log₂FC > 1)", fontsize=8.0, fontweight="bold", pad=8)

    fig.text(0.03, 0.968, "D", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.46, 0.965, "Regional differences\nin gene expression", fontsize=11.0, fontweight="bold", va="top", ha="center")
    fig.text(
        0.50,
        0.015,
        "Note: Nine rare subtypes (hatched) and raw nominal p-values for harmonic mean p\nrequire controlled human matrices (NeMO col-aa012a9).",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig3d")
    plt.close(fig)

    metrics = {
        "n_open_neuronal_subtypes": len(counts),
        "n_open_neuronal_subtypes_in_data_s7": len(counts),
        "d2_matrix_pt_lfc1": counts["D2 matrix MSN"][0],
        "d2_matrix_nac_lfc1": counts["D2 matrix MSN"][1],
        "d1_matrix_pt_lfc1": counts["D1 matrix MSN"][0],
        "d1_matrix_nac_lfc1": counts["D1 matrix MSN"][1],
        "d2_outlier_pt_lfc1": counts["D2 outlier MSN"][0],
        "d2_outlier_nac_lfc1": counts["D2 outlier MSN"][1],
        "d2_outlier_dorsal_exceeds_ventral": int(counts["D2 outlier MSN"][0] > counts["D2 outlier MSN"][1]),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
