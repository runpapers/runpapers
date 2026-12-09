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
"""Reproduce Figure 3C: Pathway analysis of DL-VM gradients in human matrix MSNs (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


PATHWAYS = [
    ("hsa05032", "Down", "Morphine addiction (hsa05032)"),
    ("R-HSA-111885", "Down", "Opioid Signalling (R-HSA-111885)"),
    ("hsa04727", "Down", "GABAergic synapse (hsa04727)"),
    ("GO:0098839", "Up", "postsynaptic density\nmembrane (GO:0098839)"),
    ("GO:0008076", "Up", "voltage-gated potassium channel\ncomplex (GO:0008076)"),
    ("hsa04512", "Down", "ECM-receptor interaction\n(hsa04512)"),
    ("GO:0005254", "Down", "chloride channel activity\n(GO:0005254)"),
    ("GO:0017046", "Down", "peptide hormone binding\n(GO:0017046)"),
    ("R-HSA-1474290", "Down", "Collagen formation\n(R-HSA-1474290)"),
    ("WP4540", "Up", "Hippo signaling\nregulation (WP4540)"),
    ("WP5289", "Down", "Axon guidance (WP5289)"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    df = ah.read_xlsx_sheet(ah.data_path(data_dir, "data_s6"), "8")
    df["p.adjust"] = pd.to_numeric(df["p.adjust"], errors="coerce")
    sub = df[df["Gene/Cell Type pair"].isin(["CNR1-CRYM, D1 matrix", "CNR1-CRYM, D2 matrix"])].copy()

    rows = []
    for pid, direction, label in PATHWAYS:
        m = sub[(sub["ID"].astype(str) == pid) & (sub["direction"].astype(str) == direction)]
        p_d1 = m.loc[m["Gene/Cell Type pair"] == "CNR1-CRYM, D1 matrix", "p.adjust"]
        p_d2 = m.loc[m["Gene/Cell Type pair"] == "CNR1-CRYM, D2 matrix", "p.adjust"]
        rows.append({
            "ID": pid,
            "direction": direction,
            "label": label,
            "p_adj_d1": float(p_d1.min()) if len(p_d1) else np.nan,
            "p_adj_d2": float(p_d2.min()) if len(p_d2) else np.nan,
        })
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "fig3c_dlvm_pathways.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.1, 5.4), facecolor="white")
    y_pos = np.arange(len(res))[::-1]
    c_d1 = "#2E8B57"
    c_d2 = "#7B3294"
    c_dl = "#D62728"
    c_vm = "#1F2A7C"

    for y, (_, r) in zip(y_pos, res.iterrows()):
        d1_val = -np.log10(r["p_adj_d1"]) if pd.notna(r["p_adj_d1"]) else np.nan
        d2_val = -np.log10(r["p_adj_d2"]) if pd.notna(r["p_adj_d2"]) else np.nan
        both = pd.notna(d1_val) and pd.notna(d2_val)
        if both:
            # Place shorter (less significant) lollipop on top (y + 0.14) and longer below (y - 0.14)
            if d1_val <= d2_val:
                y1, y2 = y + 0.14, y - 0.14
            else:
                y1, y2 = y - 0.14, y + 0.14
        else:
            y1 = y2 = y
        if pd.notna(d1_val):
            ax.plot([0.5, d1_val], [y1, y1], color="#222222", linewidth=0.95, zorder=1)
            ax.scatter([d1_val], [y1], s=58, color=c_d1, edgecolor="black", linewidth=0.45, zorder=3)
        if pd.notna(d2_val):
            ax.plot([0.5, d2_val], [y2, y2], color="#222222", linewidth=0.95, zorder=1)
            ax.scatter([d2_val], [y2], s=58, color=c_d2, edgecolor="black", linewidth=0.45, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(res["label"].tolist(), fontsize=7.8)
    for tick, direction in zip(ax.get_yticklabels(), res["direction"].tolist()):
        tick.set_color(c_dl if direction == "Up" else c_vm)

    ax.set_xlim(0.5, 10.2)
    ax.set_xticks([1, 3, 5, 7, 9])
    ax.set_xticklabels(["10⁻¹", "10⁻³", "10⁻⁵", "10⁻⁷", "10⁻⁹"], fontsize=8.0)
    ax.set_xlabel("Adjusted p-value", fontsize=8.8)
    ax.set_ylim(-0.7, len(res) - 0.3)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.85)

    # Multi-color title packed with exact typographic kerning matching published DL (red) - VM (navy)
    t_parts = [
        ("Pathway analysis of ", "black"),
        ("DL", c_dl),
        ("-", "black"),
        ("VM", c_vm),
        (" gradients", "black"),
    ]
    hpack = HPacker(
        children=[TextArea(txt, textprops=dict(color=col, fontsize=10.4, fontweight="bold")) for txt, col in t_parts],
        align="baseline", pad=0, sep=0,
    )
    aob = AnchoredOffsetbox(
        loc="center", child=hpack, frameon=False, pad=0,
        bbox_to_anchor=(0.52, 0.955), bbox_transform=fig.transFigure,
    )
    fig.add_artist(aob)

    # Top header matching published D1 matrix / D2 matrix color legend
    ax.text(0.20, 1.035, "D1 matrix", transform=ax.transAxes, color=c_d1, fontsize=8.5, fontweight="bold", ha="center")
    ax.text(0.74, 1.035, "D2 matrix", transform=ax.transAxes, color=c_d2, fontsize=8.5, fontweight="bold", ha="center")
    ax.plot([0.04, 0.36], [1.012, 1.012], transform=ax.transAxes, color=c_d1, linewidth=2.2, clip_on=False)
    ax.plot([0.56, 0.92], [1.012, 1.012], transform=ax.transAxes, color=c_d2, linewidth=2.2, clip_on=False)

    fig.text(0.50, 0.018, "Note: Data S6 sheet 8 omits p.adjust ≥ 0.05 (D2 on hsa04512; D1 on GO:0017046).",
             ha="center", va="center", fontsize=6.4, color="#555555")

    plt.subplots_adjust(left=0.51, right=0.96, top=0.87, bottom=0.14)
    ah.save_figure(fig, out_dir, "fig3c")
    plt.close(fig)

    d1_min_id = str(res.loc[res["p_adj_d1"].idxmin(), "ID"])
    ecm_row = res[res["ID"] == "hsa04512"].iloc[0]
    pep_row = res[res["ID"] == "GO:0017046"].iloc[0]
    morph_d1_p = float(res.iloc[0]["p_adj_d1"])
    metrics = {
        "n_pathways_plotted": int(len(res)),
        "morphine_addiction_p_adj_d1": morph_d1_p,
        "morphine_addiction_neg_log10_padj_d1": round(float(-np.log10(morph_d1_p)), 4),
        "morphine_addiction_p_adj_d2": float(res.iloc[0]["p_adj_d2"]),
        "morphine_addiction_d1_most_sig": bool(d1_min_id == "hsa05032" and morph_d1_p < 1e-9),
        "ecm_d1_only_and_peptide_hormone_d2_only": bool(
            pd.notna(ecm_row["p_adj_d1"]) and pd.isna(ecm_row["p_adj_d2"])
            and pd.isna(pep_row["p_adj_d1"]) and pd.notna(pep_row["p_adj_d2"])
        ),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
