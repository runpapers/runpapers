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
"""Reproduce Figure 1D(v-vi): Human striatal neuron marker counts (Data S3 logCPM_Yes - logCPM_No > 4) and notable pathways from Data S3 (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# (display_label, data_s3_prefix_or_None, superclass, dot_color_or_None, text_style)
SUBTYPES_1D = [
    ("D1 matrix MSN", "D1 matrix MSN", "MSN", None, "default"),
    ("D2 matrix MSN", "D2 matrix MSN", "MSN", None, "default"),
    ("D1 striosome MSN", "D1 striosome MSN", "MSN", None, "default"),
    ("D2 striosome MSN", "D2 striosome MSN", "MSN", None, "default"),
    ("D1 outlier MSN", "D1 outlier MSN", "MSN", "#52a367", "default"),
    ("D2 outlier MSN", "D2 outlier MSN", "MSN", "#e390b8", "default"),
    ("D1-$TAFA1$ MSN", "D1-TAFA1 MSN", "MSN", None, "default"),
    ("D2-$TAFA1$ MSN", "D2-TAFA1 MSN", "MSN", None, "default"),
    ("D1 interface MSN", "D1 interface MSN", "MSN", "#4e84c4", "default"),
    ("PTHLH int", "PTHLH int", "Interneuron", None, "default"),
    ("TAC3 int.", "TAC3 int.", "Interneuron", None, "default"),
    ("SST/NPY int.", "SST.NPY int.", "Interneuron", None, "default"),
    ("D1/3 granular int.", "D1.3 granular int.", "Interneuron", "#df5745", "default"),
    ("CHAT int.", "CHAT int.", "Interneuron", "#f0d43a", "cholinergic"),
    ("CHAT-$NGFR$", "CHAT-NGFR", "Striatal-associated", "#e69f24", "chat_ngfr"),
    ("Inh-$CYP26B1$", "Inh-CYP26B1", "Striatal-associated", None, "default"),
    ("Inh-$GBX1$/$SHH$", "Inh-GBX1.SHH", "Striatal-associated", None, "default"),
    ("Inh-$NPY$/$PLEKHH2$", "Inh-NPY.PLEKHH2", "Striatal-associated", None, "default"),
    ("Inh-$CCK$", "Inh-CCK", "Striatal-associated", None, "default"),
    ("Inh-$TRDN$", "Inh-TRDN", "Striatal-associated", None, "default"),
    ("Exc-$SLC17A6$/$TCF7L2$", "Exc-SLC17A6.TCF7L2", "Striatal-associated", "#9b6fb0", "glutamatergic"),
    ("Exc-$SLC17A7$/$FAT2$", None, "Striatal-associated", None, "glutamatergic"),
]

# 7 printed pathway callout boxes (16 total verified Up pathways at p.adjust < 0.05)
PATHWAY_BOXES = [
    (
        4,  # row index 4 -> D1 outlier MSN
        "D1 outlier MSN",
        "#52a367",
        [
            ("GO:0001653", "peptide receptor activity\n(GO:0001653)"),
            ("GO:0005267", "potassium channel activity\n(GO:0005267)"),
        ],
    ),
    (
        5,  # row index 5 -> D2 outlier MSN
        "D2 outlier MSN",
        "#e390b8",
        [
            ("GO:0040036", "fibroblast growth factor receptor\nsignaling (GO:0040036)"),
            ("GO:0098960", "postsynaptic neurotrans. receptor\nactivity (GO:0098960)"),
        ],
    ),
    (
        8,  # row index 8 -> D1 interface MSN
        "D1 interface MSN",
        "#4e84c4",
        [
            ("GO:0008328", "ionotropic glutamate receptor\ncomplex (GO:0008328)"),
            ("hsa04512", "ECM organization (hsa04512)"),
            ("hsa04725", "cholinergic synapse (hsa04725)"),
        ],
    ),
    (
        12,  # row index 12 -> D1/3 granular int.
        "D1.3 granular int.",
        "#df5745",
        [
            ("GO:0005604", "basement membrane (GO:0005604)"),
            ("GO:0019838", "growth factor binding (GO:0019838)"),
        ],
    ),
    (
        13,  # row index 13 -> CHAT int.
        "CHAT int.",
        "#f0d43a",
        [
            ("WP5304", "Cholesterol metabolism (WP5304)"),
            ("R-HSA-3295583", "TRP channels (R-HSA-3295583)"),
        ],
    ),
    (
        14,  # row index 14 -> CHAT-NGFR
        "CHAT-NGFR",
        "#e69f24",
        [
            ("WP5304", "Cholesterol metabolism (WP5304)"),
            ("GO:0006694", "steroid biosynthetic process\n(GO:0006694)"),
            ("GO:0008373", "sialyltransferase activity\n(GO:0008373)"),
        ],
    ),
    (
        20,  # row index 20 -> Exc-SLC17A6/TCF7L2
        "Exc-SLC17A6.TCF7L2",
        "#9b6fb0",
        [
            ("GO:0005539", "glycosaminoglycan binding\n(GO:0005539)"),
            ("GO:0007156", "homophilic cell adhesion via plasma\nmem. adhesion (GO:0007156)"),
        ],
    ),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import FancyBboxPatch, Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    deg_tabs = ["pan-MSN DEGs"] + [f"{pfx} DEGs" for _, pfx, _, _, _ in SUBTYPES_1D if pfx is not None]
    pw_tabs = [f"{pfx} Pathways" for _, pfx, _, _ in PATHWAY_BOXES]
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s3"), deg_tabs + pw_tabs)

    def _count_rules(tab_name: str) -> tuple[int, int]:
        df = sheets[tab_name]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        dlog = pd.to_numeric(df["logCPM_Yes"], errors="coerce") - pd.to_numeric(df["logCPM_No"], errors="coerce")
        n_dlog = int(((fdr < 0.05) & (dlog > 4.0)).sum())
        n_deseq = int(((fdr < 0.05) & (lfc > 4.0)).sum())
        return n_dlog, n_deseq

    pan_msn_dlog, pan_msn_deseq = _count_rules("pan-MSN DEGs")
    counts: list[int | None] = []
    deseq_counts: list[int | None] = []
    count_rows = []
    for lbl, pfx, grp, _, _ in SUBTYPES_1D:
        if pfx is None:
            counts.append(None)
            deseq_counts.append(None)
            count_rows.append({
                "subtype": lbl.replace("$", ""),
                "superclass": grp,
                "data_s3_tab": "",
                "n_markers_dlogcpm_gt4": np.nan,
                "n_markers_deseq2_lfc_gt4": np.nan,
            })
        else:
            n_dlog, n_deseq = _count_rules(f"{pfx} DEGs")
            counts.append(n_dlog)
            deseq_counts.append(n_deseq)
            count_rows.append({
                "subtype": lbl.replace("$", ""),
                "superclass": grp,
                "data_s3_tab": f"{pfx} DEGs",
                "n_markers_dlogcpm_gt4": n_dlog,
                "n_markers_deseq2_lfc_gt4": n_deseq,
            })
    pd.DataFrame(count_rows).to_csv(out_dir / "fig1d_marker_counts.csv", index=False)

    pw_rows = []
    n_verified_pw = 0
    for row_idx, pfx, _, items in PATHWAY_BOXES:
        df_pw = sheets[f"{pfx} Pathways"]
        padj_num = pd.to_numeric(df_pw["p.adjust"], errors="coerce")
        for pid, text_lbl in items:
            sub = df_pw[(df_pw["direction"].astype(str) == "Up") & (df_pw["ID"].astype(str) == pid) & (padj_num < 0.05)]
            ok = len(sub) > 0
            if ok:
                n_verified_pw += 1
            best_padj = float(pd.to_numeric(sub["p.adjust"], errors="coerce").min()) if ok else np.nan
            pw_rows.append({
                "subtype": pfx,
                "pathway_id": pid,
                "label": text_lbl.replace("\n", " "),
                "verified_up_padj_lt_005": ok,
                "min_p_adjust": best_padj,
            })
    pd.DataFrame(pw_rows).to_csv(out_dir / "fig1d_notable_pathways.csv", index=False)

    # --- Plot Figure 1D(v-vi) ---
    fig = plt.figure(figsize=(8.6, 8.2), facecolor="white")
    ax = fig.add_axes([0.03, 0.06, 0.94, 0.85])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-0.6, 24.5)
    ax.axis("off")

    n_rows = len(SUBTYPES_1D)
    # Row y coordinates: top row (idx 0) at y = 21, bottom row (idx 21) at y = 0
    def row_y(idx: int) -> float:
        return float(n_rows - 1 - idx)

    # Superclass shaded left strips
    group_specs = [
        ("MSN", 0, 8, "#f2f2f2"),
        ("Interneuron", 9, 13, "#dbdbdb"),
        ("Striatal-associated", 14, 21, "#c5c5c5"),
    ]
    x_strip_l, x_strip_r = 0.08, 3.05
    for gname, i0, i1, bg in group_specs:
        y_top = row_y(i0) + 0.5
        y_bot = row_y(i1) - 0.5
        ax.add_patch(Rectangle((x_strip_l, y_bot), x_strip_r - x_strip_l, y_top - y_bot, facecolor=bg, edgecolor="none", zorder=0))
        ax.text(x_strip_l + 0.19, 0.5 * (y_top + y_bot), gname, rotation=90, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111111")

    # Column (v) heatmap box coordinates
    x_hm_l, x_hm_r = 3.22, 4.18
    cmap_hm = LinearSegmentedColormap.from_list("marker_maroon", ["#ffffff", "#e4b2b2", "#b34444", "#7f1d1d"])
    norm_hm = Normalize(vmin=0.0, vmax=150.0)

    # Colorbar above column (v)
    cax = fig.add_axes([0.335, 0.838, 0.088, 0.015])
    sm = plt.cm.ScalarMappable(cmap=cmap_hm, norm=norm_hm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 50, 100, 150])
    cb.ax.tick_params(labelsize=6.3, length=2, pad=1.5)
    for tl in cb.ax.get_xticklabels():
        tl.set_rotation(40)
        tl.set_ha("right")
    ax.text(0.5 * (x_hm_l + x_hm_r), 23.35, "(v) Marker genes\n(ΔlogCPM > 4, Data S3)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.text(7.15, 23.35, "(vi) Notable pathways\n(log₂FC > 1)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.text(0.5 * (x_strip_l + x_strip_r), 23.35, "(i) Cell types", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Compact neurotransmitter key above left strip
    key_items = [("#1e3446", "GABAergic"), ("#3949ab", "Cholinergic"), ("#a6761d", "Glutamatergic")]
    for k_idx, (kcol, klbl) in enumerate(key_items):
        yk = 22.85 - k_idx * 0.45
        ax.scatter([0.35], [yk], s=26, color=kcol, edgecolor="none", zorder=3)
        ax.text(0.54, yk, klbl, ha="left", va="center", fontsize=7.0, color=kcol)

    # Render each row's label, left colored dot, and heatmap cell
    for idx, (lbl, pfx, _, dot_col, tstyle) in enumerate(SUBTYPES_1D):
        y = row_y(idx)
        # Subtype name
        if tstyle == "cholinergic":
            ax.text(x_strip_r - 0.08, y, lbl, ha="right", va="center", fontsize=7.9, color="#3949ab", fontweight="bold")
        elif tstyle == "glutamatergic":
            ax.text(x_strip_r - 0.08, y, lbl, ha="right", va="center", fontsize=7.7, color="#a6761d")
        elif tstyle == "chat_ngfr":
            ax.text(x_strip_r - 0.49, y, "CHAT-", ha="right", va="center", fontsize=7.9, color="#3949ab", fontweight="bold")
            ax.text(x_strip_r - 0.08, y, "$NGFR$", ha="right", va="center", fontsize=7.9, color="#a6761d")
        else:
            ax.text(x_strip_r - 0.08, y, lbl, ha="right", va="center", fontsize=7.9, color="#111111")

        # Left colored dot matching print
        if dot_col is not None:
            dot_x = x_strip_r - 1.92 if idx != 20 else x_strip_l + 0.42
            ax.scatter([dot_x], [y], s=58, facecolor=dot_col, edgecolor="#222222", linewidth=0.65, zorder=4)

        # Heatmap cell
        val = counts[idx]
        if val is None:
            ax.add_patch(Rectangle((x_hm_l, y - 0.5), x_hm_r - x_hm_l, 1.0, facecolor="#eaeaea", edgecolor="#555555", linewidth=0.5, hatch="///", zorder=2))
            ax.text(
                0.5 * (x_hm_l + x_hm_r),
                y,
                "n/a",
                ha="center",
                va="center",
                fontsize=6.5,
                color="#444444",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
                zorder=3,
            )
        else:
            fc = cmap_hm(norm_hm(min(val, 150)))
            ax.add_patch(Rectangle((x_hm_l, y - 0.5), x_hm_r - x_hm_l, 1.0, facecolor=fc, edgecolor="#444444", linewidth=0.45, zorder=2))
            txt_col = "white" if val >= 95 else "#222222"
            ax.text(0.5 * (x_hm_l + x_hm_r), y, str(val), ha="center", va="center", fontsize=6.8, color=txt_col, zorder=3)

    # Outer border of heatmap and superclass horizontal dividers
    ax.add_patch(Rectangle((x_hm_l, -0.5), x_hm_r - x_hm_l, n_rows, facecolor="none", edgecolor="#111111", linewidth=1.0, zorder=5))
    for div_idx in (8, 13):
        y_div = row_y(div_idx) - 0.5
        ax.plot([x_strip_l, x_hm_r], [y_div, y_div], color="#444444", linewidth=0.9, zorder=6)

    # Column (vi) 7 callout boxes + colored circles + clean bracket leaders
    x_dot_r = 4.52
    x_box_l = 5.10
    x_box_w = 4.78
    # Pre-computed clean non-overlapping vertical layout (top to bottom)
    box_spans = [
        (19.00, 21.45),  # Box 1 (D1 outlier, row y=17)
        (15.70, 18.60),  # Box 2 (D2 outlier, row y=16)
        (12.25, 15.30),  # Box 3 (D1 interface, row y=13)
        (9.75, 11.85),   # Box 4 (D1/3 granular, row y=9)
        (7.25, 9.35),    # Box 5 (CHAT int, row y=8)
        (3.45, 6.85),    # Box 6 (CHAT-NGFR, row y=7)
        (-0.35, 3.05),   # Box 7 (Exc-SLC17A6/TCF7L2, row y=1)
    ]

    for (row_idx, _, dcol, items), (yb, yt) in zip(PATHWAY_BOXES, box_spans):
        yr = row_y(row_idx)
        ym = 0.5 * (yb + yt)
        # Colored dot immediately right of column (v)
        ax.scatter([x_dot_r], [yr], s=86, facecolor=dcol, edgecolor="#222222", linewidth=0.7, zorder=6)
        # Diagonal bracket lines connecting dot to top & bottom corners of box
        x_elbow = x_dot_r + 0.24
        ax.plot([x_dot_r + 0.11, x_elbow, x_box_l], [yr, yr, yt - 0.18], color="#333333", linewidth=0.75, zorder=3)
        ax.plot([x_dot_r + 0.11, x_elbow, x_box_l], [yr, yr, yb + 0.18], color="#333333", linewidth=0.75, zorder=3)
        # Pale-grey callout box
        ax.add_patch(
            FancyBboxPatch(
                (x_box_l, yb),
                x_box_w,
                yt - yb,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor="#ededed",
                edgecolor="#d2d2d2",
                linewidth=0.6,
                zorder=2,
            )
        )
        # Pathway lines centered nicely inside box
        full_txt = "\n".join(lbl for _, lbl in items)
        ax.text(
            x_box_l + 0.14,
            ym,
            full_txt,
            ha="left",
            va="center",
            fontsize=7.35,
            linespacing=1.22,
            color="#111111",
            zorder=4,
        )

    fig.text(0.02, 0.968, "D", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(
        0.055,
        0.963,
        "Molecular markers and gene programs of human striatal neurons — open Data S3 sub-panels (v–vi)",
        fontsize=10.2,
        fontweight="bold",
        va="top",
        ha="left",
    )
    fig.text(
        0.50,
        0.010,
        "Note: Sub-panels (i–iv) and row 22 (Exc-SLC17A7/FAT2) require controlled human matrices (NeMO col-aa012a9).\n"
        "Data S3 ΔlogCPM > 4 (FDR < 0.05) recovers printed row orderings; CHAT-NGFR (74 vs ~87), D2-TAFA1 (0 vs ~9), and TAC3 (131 vs ~112) differ from print.",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig1d")
    plt.close(fig)

    by_pfx = {pfx: val for (_, pfx, _, _, _), val in zip(SUBTYPES_1D, counts) if pfx is not None}
    by_pfx_deseq = {pfx: val for (_, pfx, _, _, _), val in zip(SUBTYPES_1D, deseq_counts) if pfx is not None}
    metrics = {
        "n_open_subtypes_in_data_s3": len(by_pfx),
        "pan_msn_dlogcpm_gt4": pan_msn_dlog,
        "pan_msn_deseq2_lfc_gt4": pan_msn_deseq,
        "canonical_msn_markers_lfc4_sum": int(
            by_pfx["D1 matrix MSN"] + by_pfx["D2 matrix MSN"] + by_pfx["D1 striosome MSN"] + by_pfx["D2 striosome MSN"]
        ),
        "chat_ngfr_exceeds_sst_npy": int(by_pfx["CHAT-NGFR"] > by_pfx["SST.NPY int."]),
        "inh_trdn_exceeds_inh_cyp26b1": int(by_pfx["Inh-TRDN"] > by_pfx["Inh-CYP26B1"]),
        "chat_int_dlogcpm_gt4": int(by_pfx["CHAT int."]),
        "pthlh_int_dlogcpm_gt4": int(by_pfx["PTHLH int"]),
        "tac3_int_dlogcpm_gt4": int(by_pfx["TAC3 int."]),
        "inh_trdn_dlogcpm_gt4": int(by_pfx["Inh-TRDN"]),
        "chat_ngfr_dlogcpm_gt4": int(by_pfx["CHAT-NGFR"]),
        "d2_tafa1_dlogcpm_gt4": int(by_pfx["D2-TAFA1 MSN"]),
        "chat_int_deseq2_lfc_gt4": int(by_pfx_deseq["CHAT int."]),
        "tac3_int_deseq2_lfc_gt4": int(by_pfx_deseq["TAC3 int."]),
        "chat_ngfr_deseq2_lfc_gt4": int(by_pfx_deseq["CHAT-NGFR"]),
        "inh_trdn_deseq2_lfc_gt4": int(by_pfx_deseq["Inh-TRDN"]),
        "n_verified_notable_pathways": int(n_verified_pw),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
