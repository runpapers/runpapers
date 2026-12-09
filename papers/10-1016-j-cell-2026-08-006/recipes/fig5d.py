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
"""Reproduce Figure 5D: Cell type-specific ventral MSN response to chronic clozapine (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


VS_MSN_TABS = [
    ("VS D1 matrix MSN DEGs", "D1 matrix"),
    ("VS D2 matrix MSN DEGs", "D2 matrix"),
    ("VS D1 outlier MSN DEGs", "D1 outlier"),
    ("VS D2 outlier MSN DEGs", "D2 outlier"),
]

PATHWAY_CHECKS = [
    ("VS D1 matrix MSN Pathways", "GO:1990748"),
    ("VS D1 matrix MSN Pathways", "GO:0006749"),
    ("VS D2 matrix MSN Pathways", "GO:0015908"),
    ("VS D2 matrix MSN Pathways", "R-MMU-1592230"),
    ("VS D2 outlier MSN Pathways", "GO:0005758"),
    ("VS D1 matrix MSN Pathways", "WP163"),
    ("VS D1 outlier MSN Pathways", "GO:2001056"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import ConnectionPatch, FancyBboxPatch

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    deg_tabs = [t for t, _ in VS_MSN_TABS]
    path_tabs = sorted({p for p, _ in PATHWAY_CHECKS})
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s12"), deg_tabs + path_tabs)

    # Note: Figure 5D uses FDR < 0.05 without a fold-change cutoff (matches all 12 UpSet bars & Syp)
    up_sets: dict[str, set[str]] = {}
    dn_sets: dict[str, set[str]] = {}
    for t in deg_tabs:
        df = sheets[t]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        up_sets[t] = set(df.loc[(fdr < 0.05) & (lfc > 0), "gene"].astype(str))
        dn_sets[t] = set(df.loc[(fdr < 0.05) & (lfc < 0), "gene"].astype(str))

    u_cnt: Counter = Counter()
    d_cnt: Counter = Counter()
    for g in set().union(*up_sets.values()):
        k = tuple(i for i, t in enumerate(deg_tabs) if g in up_sets[t])
        u_cnt[k] += 1
    for g in set().union(*dn_sets.values()):
        k = tuple(i for i, t in enumerate(deg_tabs) if g in dn_sets[t])
        d_cnt[k] += 1

    # Order matching published Figure 5D (descending by total, singletons/pairs cleanly ordered)
    all_keys = sorted(set(u_cnt) | set(d_cnt), key=lambda k: (-(u_cnt[k] + d_cnt[k]), len(k), k))

    rows = []
    for rank, k in enumerate(all_keys, 1):
        rows.append({
            "rank": rank,
            "subtypes": "; ".join(VS_MSN_TABS[i][1] for i in k),
            "up_degs": int(u_cnt[k]),
            "down_degs": int(d_cnt[k]),
            "total_degs": int(u_cnt[k] + d_cnt[k]),
        })
    pd.DataFrame(rows).to_csv(out_dir / "fig5d_clozapine_msn_upset.csv", index=False)

    # Verify all 7 pathway callouts
    path_ok = True
    for ps, pid in PATHWAY_CHECKS:
        dfp = sheets[ps]
        m = dfp[dfp["ID"].astype(str) == pid]
        if len(m) == 0 or float(pd.to_numeric(m["p.adjust"], errors="coerce").min()) >= 0.05:
            path_ok = False

    # --- Plot Figure 5D ---
    fig = plt.figure(figsize=(5.5, 7.0), facecolor="white")
    gs = GridSpec(2, 1, height_ratios=[1.35, 0.72], hspace=0.06,
                  left=0.24, right=0.96, top=0.90, bottom=0.41)
    ax_bar = fig.add_subplot(gs[0])
    ax_mat = fig.add_subplot(gs[1], sharex=ax_bar)
    # Full-width lower axis for the 5 pathway boxes so diagonal leaders from cols 0..4 fan cleanly with zero text crossing
    ax_box = fig.add_axes([0.04, 0.02, 0.92, 0.34])
    ax_box.set_zorder(5)
    ax_box.patch.set_alpha(0.0)

    x = np.arange(len(all_keys))
    u_vals = np.array([u_cnt[k] for k in all_keys])
    d_vals = np.array([d_cnt[k] for k in all_keys])

    ax_bar.bar(x, u_vals, width=0.78, color="#8E44AD", edgecolor="none")
    ax_bar.bar(x, -d_vals, width=0.78, color="#1A1A1A", edgecolor="none")
    ax_bar.axhline(0, color="black", linewidth=0.8)
    ax_bar.set_ylim(-10, 62)
    ax_bar.set_yticks([-10, 0, 10, 20, 30, 40, 50])
    ax_bar.set_yticklabels(["10", "0", "10", "20", "30", "40", "50"], fontsize=7.8)
    ax_bar.set_ylabel("# of DEGs", fontsize=8.8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["bottom"].set_visible(False)
    ax_bar.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bar.set_title("Cell type-specific MSN\nresponse to chronic clozapine", fontsize=10.2, fontweight="bold", pad=12)

    # Up/Down arrow indicators left of y-axis
    ax_bar.text(-0.19, 0.56, "↑ Up", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#8E44AD")
    ax_bar.text(-0.19, 0.14, "↓ Dn", transform=ax_bar.transAxes, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#1A1A1A")

    k2x = {k: i for i, k in enumerate(all_keys)}
    labels_5d = [
        ((0,), "Slc1a2,\nTxn1", 3),
        ((1,), "Crabp1, C1ql1, Syp", 2),
        ((2,), "Prr7, Kcna5, Syt10", 2),
        ((0, 1), "Fabp5, Prdx1", 2),
        ((3,), "Sod1, Chchd2", 2),
        ((2, 3), "Mrpl17", 4),
        ((0, 1, 3), "Pcsk1n", 4),
    ]
    for k, txt, pad in labels_5d:
        if k in k2x:
            xi = k2x[k]
            yi = u_cnt[k]
            ax_bar.text(xi, yi + pad, txt, ha="left", va="bottom", rotation=42, fontsize=6.9, fontstyle="italic")

    # Dot matrix
    n_r = len(VS_MSN_TABS)
    for col_i, k in enumerate(all_keys):
        active = set(k)
        for row_i in range(n_r):
            yr = n_r - 1 - row_i
            if row_i in active:
                ax_mat.scatter([col_i], [yr], s=95, color="#D4CE6A", edgecolor="black", linewidth=0.9, zorder=3)
            else:
                ax_mat.scatter([col_i], [yr], s=85, color="#CCCCCC", edgecolor="none", zorder=2)
    ax_mat.set_yticks(range(n_r))
    ax_mat.set_yticklabels([lbl for _, lbl in reversed(VS_MSN_TABS)], fontsize=8.4)
    ax_mat.set_xlim(-0.7, len(all_keys) - 0.3)
    ax_mat.set_ylim(-0.6, n_r - 0.4)
    ax_mat.set_xticks([])
    ax_mat.tick_params(axis="y", length=0, pad=5)
    for sp in ("top", "right", "bottom", "left"):
        ax_mat.spines[sp].set_visible(False)

    # 5 Pathway callout boxes below dot matrix (matching published Figure 5D layout & 5 diagonal black leaders)
    ax_box.set_xlim(-0.02, 1.02)
    ax_box.set_ylim(-0.03, 1.02)
    ax_box.axis("off")
    box_specs = [
        (0.00, 0.45, 0.45, 0.44, "cellular detoxification\n(GO:1990748)\nglutathione metabolic\nprocess (GO:0006749)", "D1 matrix"),
        (0.00, 0.00, 0.49, 0.38, "fatty acid transport\n(GO:0015908)\nMitochondrial biogenesis\n(R-MMU-1592230)", "D2 matrix"),
        (0.57, 0.63, 0.43, 0.30, "mitochondrial\nintermembrane\nspace (GO:0005758)", "D2 outlier"),
        (0.55, 0.31, 0.45, 0.25, "cytoplasmic ribo.\nproteins (WP163)", "D1/D2 matrix"),
        (0.54, 0.00, 0.46, 0.25, "pos. reg. of cysteine-\ntype endopeptidase\nactivity (GO:2001056)", "D1 outlier"),
    ]
    for x0, y0, bw, bh, txt, tag in box_specs:
        ax_box.add_patch(FancyBboxPatch(
            (x0, y0), bw, bh, boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor="#F3C79F", edgecolor="#444444", linewidth=0.8, zorder=6,
        ))
        ax_box.text(x0 + 0.022, y0 + bh * 0.46, txt, ha="left", va="center", fontsize=6.8, zorder=7)
        ax_box.text(x0 + bw - 0.014, y0 + bh - 0.014, tag, ha="right", va="top", fontsize=5.7,
                    fontweight="bold", color="#6E2C00", zorder=7)

    # 5 diagonal black leader lines (drawn behind ax_box so line 2 passes cleanly behind box 1 like published Figure 5D)
    leader_specs = [
        (0, (0.20, 0.90)),   # col 0 (D1 matrix) -> top-left box
        (1, (0.27, 0.39)),   # col 1 (D2 matrix) -> bottom-left box (passes behind top-left box)
        (2, (0.55, 0.25)),   # col 2 (D1 outlier) -> bottom-right box
        (3, (0.56, 0.54)),   # col 3 (D1/D2 matrix) -> middle-right box
        (4, (0.58, 0.80)),   # col 4 (D2 outlier) -> top-right box
    ]
    for col_i, xy_box in leader_specs:
        con = ConnectionPatch(
            xyA=(col_i, -0.52), coordsA=ax_mat.transData,
            xyB=xy_box, coordsB=ax_box.transData,
            color="#1A1A1A", linewidth=1.45, zorder=1,
        )
        fig.add_artist(con)

    ah.save_figure(fig, out_dir, "fig5d")
    plt.close(fig)

    metrics = {
        "d1_matrix_only_up_degs": int(u_cnt[(0,)]),
        "d1_matrix_only_down_degs": int(d_cnt[(0,)]),
        "d2_matrix_only_up_degs": int(u_cnt[(1,)]),
        "d2_matrix_only_down_degs": int(d_cnt[(1,)]),
        "d1_outlier_only_up_degs": int(u_cnt[(2,)]),
        "d1_outlier_only_down_degs": int(d_cnt[(2,)]),
        "d1_d2_matrix_shared_up_degs": int(u_cnt[(0, 1)]),
        "d2_outlier_only_up_degs": int(u_cnt[(3,)]),
        "n_intersections": len(all_keys),
        "all_7_pathway_callouts_sig": bool(path_ok),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
