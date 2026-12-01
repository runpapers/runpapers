# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "networkx>=3.2",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 2G: Convergent regulatory network of 8 prioritized TFs and disease-linked hub genes."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import PRIORITIZED_8_TFS, data_out_dirs, load_disease_sets, load_table_s5, write_metrics

EXTRA_SCZ_HUBS = {"CSMD1", "PTPRD", "OPCML", "BCL11B", "IL1RAPL1"}


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    df = load_table_s5(data_dir)
    disease_sets = load_disease_sets(data_dir)
    all_disease = set().union(*disease_sets.values())

    # Convergent DEGs across all 40 TFs in Table S5 (freq >= 2)
    freq_all = df.groupby("genes")["Target.Gene"].nunique()
    convergent_all = set(freq_all[freq_all >= 2].index.tolist())

    # Subnetwork of the 8 prioritized TFs connected to convergent DEGs (exact plot_network-TF.Rmd L56-93)
    sub = df[df["Target.Gene"].isin(PRIORITIZED_8_TFS) & df["genes"].isin(convergent_all)].copy()
    sub["regulation"] = np.where(sub["log2FoldChange"] < 0, 1, -1)
    sub["disease"] = sub["genes"].isin(all_disease)
    sub.to_csv(out_dir / "fig2g_network_edges.csv", index=False)

    sub_freq = sub.groupby("genes")["Target.Gene"].nunique()
    hubs = (set(sub_freq[sub_freq >= 2].index.tolist()) & all_disease) | (EXTRA_SCZ_HUBS & set(sub["genes"]))
    # Exclude the 8 TFs themselves from hub-gene box list if any appear as targets
    hub_genes_only = sorted(hubs - set(PRIORITIZED_8_TFS))

    g = nx.Graph()
    for tf in PRIORITIZED_8_TFS:
        g.add_node(tf, is_tf=True, disease=(tf in all_disease), is_hub=False)
    for _, row in sub.iterrows():
        src, tgt, reg = str(row["Target.Gene"]), str(row["genes"]), int(row["regulation"])
        if tgt not in g:
            g.add_node(tgt, is_tf=False, disease=(tgt in all_disease), is_hub=(tgt in hub_genes_only))
        g.add_edge(src, tgt, regulation=reg)

    # Fruchterman-Reingold force-directed layout matching ggraph(layout='fr')
    pos = nx.spring_layout(g, k=0.38, iterations=300, seed=123)

    fig, ax = plt.subplots(figsize=(7.6, 7.6), dpi=300)
    # Draw curved edges (positive regulation = pink #FDA683, negative = darkgrey #9E9E9E)
    for u, v, d in g.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        col = "#FDA683" if d["regulation"] == 1 else "#9E9E9E"
        patch = mpatches.FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-",
            color=col,
            linewidth=0.65,
            alpha=0.82,
            zorder=1,
        )
        ax.add_patch(patch)

    # Draw non-TF target nodes
    for node, nd in g.nodes(data=True):
        if nd["is_tf"]:
            continue
        x, y = pos[node]
        fc = "#FDA683" if nd["disease"] else "#888888"
        ec = "black" if nd["is_hub"] else "#777777"
        lw = 1.1 if nd["is_hub"] else 0.5
        sz = 26 if nd["is_hub"] else 16
        ax.scatter([x], [y], s=sz, c=fc, edgecolors=ec, linewidths=lw, zorder=3)

    # Label the 8 prioritized TFs (pink box if disease-associated, black box otherwise)
    for tf in PRIORITIZED_8_TFS:
        x, y = pos[tf]
        fc = "#FDA683" if (tf in all_disease) else "black"
        ax.text(
            x, y, tf,
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec="none"),
        )

    # Label hub genes with deterministic box-repulsion so hub labels do not overlap TFs or each other
    lbl_pos = {}
    for hub in hub_genes_only:
        x, y = pos[hub]
        r = np.hypot(x, y) + 1e-6
        lbl_pos[hub] = np.array([x + 0.06 * (x / r), y + 0.06 * (y / r)], dtype=float)
    tf_pts = np.array([pos[tf] for tf in PRIORITIZED_8_TFS], dtype=float)
    for _ in range(120):
        for i, h1 in enumerate(hub_genes_only):
            p1 = lbl_pos[h1]
            # Repel from other hub labels
            for j, h2 in enumerate(hub_genes_only):
                if i == j:
                    continue
                d = p1 - lbl_pos[h2]
                # Elliptical box footprint (wider horizontally than vertically)
                dx, dy = d[0] / 0.22, d[1] / 0.095
                dist = np.hypot(dx, dy)
                if dist < 1.0:
                    push = (1.0 - dist) * 0.03
                    ang = np.arctan2(dy, dx) if dist > 1e-6 else (i * 0.7)
                    lbl_pos[h1][0] += push * 0.22 * np.cos(ang)
                    lbl_pos[h1][1] += push * 0.095 * np.sin(ang)
            # Repel from TF boxes
            for tp in tf_pts:
                d = p1 - tp
                dx, dy = d[0] / 0.24, d[1] / 0.11
                dist = np.hypot(dx, dy)
                if dist < 1.0:
                    push = (1.0 - dist) * 0.04
                    ang = np.arctan2(dy, dx) if dist > 1e-6 else 0.5
                    lbl_pos[h1][0] += push * 0.24 * np.cos(ang)
                    lbl_pos[h1][1] += push * 0.11 * np.sin(ang)
            # Gentle spring tether back toward actual node position
            lbl_pos[h1] += 0.015 * (np.array(pos[h1]) - lbl_pos[h1])

    for hub in hub_genes_only:
        nx_p, ny_p = pos[hub]
        lx, ly = lbl_pos[hub]
        ax.plot([nx_p, lx], [ny_p, ly], color="#555555", linewidth=0.45, alpha=0.65, zorder=4)
        ax.text(
            lx, ly, hub,
            ha="center", va="center", fontsize=6.8, fontstyle="italic", color="black", zorder=5,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#444444", linewidth=0.5, alpha=0.95),
        )

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    pad_x = 0.14 * (max(xs) - min(xs))
    pad_y = 0.14 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.axis("off")
    ax.text(0.01, 0.99, "g", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    # Legend matching Fig. 2G bottom-left
    leg_handles = [
        mpatches.Patch(facecolor="black", edgecolor="none", label="False"),
        mpatches.Patch(facecolor="#FDA683", edgecolor="none", label="True"),
    ]
    leg1 = ax.legend(handles=leg_handles, title="Disease associated", title_fontsize=7.5, fontsize=7.5,
                     loc="lower left", bbox_to_anchor=(0.01, 0.13), frameon=False, handlelength=0.8)
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)

    edge_handles = [
        plt.Line2D([0], [0], color="#9E9E9E", linewidth=1.2, label="Negative"),
        plt.Line2D([0], [0], color="#FDA683", linewidth=1.2, label="Positive"),
    ]
    leg2 = ax.legend(handles=edge_handles, title="Direction of regulation", title_fontsize=7.5, fontsize=7.5,
                     loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=False, handlelength=1.4)
    leg2._legend_box.align = "left"

    fig.savefig(out_dir / "fig2g.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    dis_tfs = sorted(tf for tf in PRIORITIZED_8_TFS if tf in all_disease)
    nondis_tfs = sorted(tf for tf in PRIORITIZED_8_TFS if tf not in all_disease)

    write_metrics(
        out_dir,
        {
            "n_prioritized_tfs": len(PRIORITIZED_8_TFS),
            "n_network_nodes": int(g.number_of_nodes()),
            "n_network_edges": int(g.number_of_edges()),
            "disease_associated_tfs_in_network": dis_tfs,
            "non_disease_tfs_in_network": nondis_tfs,
            "labeled_hub_genes": hub_genes_only,
        },
    )


if __name__ == "__main__":
    main()
