# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "opencv-python-headless>=4.10",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figure 3H-J: Radial core-annulus human striosome clusters, GPC4 maps, and 4-gene dot plot."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

D1_CLUSTERS = ["Human-86", "Human-87", "Human-88"]
D2_CLUSTERS = ["Human-220", "Human-471", "Human-189", "Human-541"]
ALL_7_CLUSTERS = D1_CLUSTERS + D2_CLUSTERS
DOT_GENES = ["DRD1", "CNTN5", "GPC4", "COL5A3"]

CLUSTER_COLORS = {
    "Human-86": "#e6007e",
    "Human-87": "#f5b800",
    "Human-88": "#1c858c",
    "Human-220": "#f28e00",
    "Human-471": "#009944",
    "Human-189": "#b07cc6",
    "Human-541": "#4a64ad",
}

# Three exemplar human striosomes on Human z=7 (verified against Document S1 Figure S10C)
EXEMPLAR_BOXES_Z7 = [
    (15200.0, 59950.0, 17950.0, 62250.0),  # Top: elongated dorsal caudate striosome
    (16150.0, 62650.0, 19150.0, 65250.0),  # Middle: rounded dorsal caudate striosome
    (29100.0, 71950.0, 31900.0, 77250.0),  # Bottom: tall vertical putamen striosome
]


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = t2.SPECIES_META["human"]
    hum = t2.load_species_metadata(data_dir, "human", include_str=True, include_cluster=True)

    # Human z=7 striosome polygon masks
    h7 = hum[(hum["slab_z_order"] == 7) & (hum["STR"].astype(bool))].copy()
    strio7 = h7[h7["Group"].isin(t2.STRIOSOME_GROUPS)].copy()
    polys7 = t2.build_section_compartment_polygons(strio7, meta["strio_eps_um"], meta["bin_um"])

    # Extract 4 genes (DRD1, CNTN5, GPC4, COL5A3) for all 7-cluster QC cells + z=7 striosome SPNs
    ln_path = data_dir / meta["ln"]
    _, var_symbols = t2.read_h5ad_index_and_symbols(ln_path)
    gene_idx = np.array([int(np.where(var_symbols == g)[0][0]) for g in DOT_GENES], dtype=np.int64)

    cl_cells = hum[hum["Cluster"].isin(ALL_7_CLUSTERS)][["cell_label", "Cluster"]].reset_index(drop=True).copy()
    expr_cl = t2.extract_csr_subset(ln_path, cl_cells["cell_label"].to_numpy(), gene_idx)
    for j, g in enumerate(DOT_GENES):
        cl_cells[g] = expr_cl[:, j]

    # Spatial GPC4 expression on all z=7 D1 & D2 Striosome SPNs
    gpc4_col = np.array([int(np.where(var_symbols == "GPC4")[0][0])], dtype=np.int64)
    strio7_gpc4 = t2.extract_csr_subset(ln_path, strio7["cell_label"].to_numpy(), gpc4_col)[:, 0]
    strio7["GPC4"] = strio7_gpc4

    # Compute dot-plot matrix (mean, fraction expressing, per-gene min-max scaled mean 0..1)
    mean_mat = np.zeros((len(DOT_GENES), len(ALL_7_CLUSTERS)), dtype=np.float64)
    frac_mat = np.zeros((len(DOT_GENES), len(ALL_7_CLUSTERS)), dtype=np.float64)
    norm_mat = np.zeros((len(DOT_GENES), len(ALL_7_CLUSTERS)), dtype=np.float64)
    dot_rows = []
    for gi, g in enumerate(DOT_GENES):
        for ci, cl in enumerate(ALL_7_CLUSTERS):
            vals = cl_cells.loc[cl_cells["Cluster"] == cl, g].to_numpy()
            mean_mat[gi, ci] = float(vals.mean())
            frac_mat[gi, ci] = float((vals > 0).mean())
        mn, mx = float(mean_mat[gi].min()), float(mean_mat[gi].max())
        norm_mat[gi] = (mean_mat[gi] - mn) / (mx - mn) if mx > mn else 0.0
        for ci, cl in enumerate(ALL_7_CLUSTERS):
            dot_rows.append(
                {
                    "gene": g,
                    "cluster": cl,
                    "mean_ln_expr": round(mean_mat[gi, ci], 4),
                    "frac_expressing": round(frac_mat[gi, ci], 4),
                    "scaled_mean_0_1": round(norm_mat[gi, ci], 4),
                }
            )
    pd.DataFrame(dot_rows).to_csv(out_dir / "fig3j_cluster_dotplot.csv", index=False)

    gpc4_idx = DOT_GENES.index("GPC4")
    drd1_idx = DOT_GENES.index("DRD1")
    core_gpc4_min = min(mean_mat[gpc4_idx, ALL_7_CLUSTERS.index("Human-86")], mean_mat[gpc4_idx, ALL_7_CLUSTERS.index("Human-220")])
    annulus_gpc4_max = max(
        mean_mat[gpc4_idx, ALL_7_CLUSTERS.index(c)] for c in ["Human-87", "Human-88", "Human-471", "Human-189", "Human-541"]
    )
    d1_drd1_min = min(mean_mat[drd1_idx, ALL_7_CLUSTERS.index(c)] for c in D1_CLUSTERS)
    d2_drd1_max = max(mean_mat[drd1_idx, ALL_7_CLUSTERS.index(c)] for c in D2_CLUSTERS)

    metrics = {
        "n_d1_striosome_clusters": len(D1_CLUSTERS),
        "n_d2_striosome_clusters": len(D2_CLUSTERS),
        "n_exemplar_striosomes": len(EXEMPLAR_BOXES_Z7),
        "n_dotplot_genes": len(DOT_GENES),
        "gpc4_core_enriched": bool(core_gpc4_min > annulus_gpc4_max),
        "drd1_marks_d1_clusters": bool(d1_drd1_min > d2_drd1_max),
        "mean_gpc4_human86": round(mean_mat[gpc4_idx, 0], 4),
        "mean_gpc4_human220": round(mean_mat[gpc4_idx, 3], 4),
    }

    # Render Figure 3H-J matching published vertical layout
    fig = plt.figure(figsize=(6.8, 11.4), dpi=300)
    gs_top = fig.add_gridspec(
        3,
        3,
        left=0.07,
        right=0.96,
        top=0.96,
        bottom=0.35,
        height_ratios=[1.0, 1.0, 1.85],
        width_ratios=[1.0, 1.0, 1.0],
        wspace=0.14,
        hspace=0.07,
    )

    gpc4_norm = Normalize(vmin=0.0, vmax=2.5)
    gpc4_cmap = plt.get_cmap("viridis_r")

    for row_i, (bx0, by0, bx1, by1) in enumerate(EXEMPLAR_BOXES_Z7):
        in_bg = (h7["x_um"] >= bx0) & (h7["x_um"] <= bx1) & (h7["y_um"] >= by0) & (h7["y_um"] <= by1)
        bg_xy = h7.loc[in_bg, ["x_um", "y_um"]].to_numpy()
        in_st = (strio7["x_um"] >= bx0) & (strio7["x_um"] <= bx1) & (strio7["y_um"] >= by0) & (strio7["y_um"] <= by1)
        st_box = strio7.loc[in_st]

        # Col 0: D1 Striosome clusters (86, 87, 88)
        ax_d1 = fig.add_subplot(gs_top[row_i, 0])
        ax_d1.scatter(bg_xy[:, 0], bg_xy[:, 1], c="#dcdcdc", s=1.4, lw=0, rasterized=True, zorder=1)
        for cl in ["Human-88", "Human-87", "Human-86"]:  # draw core 86 on top
            sub = st_box[st_box["Cluster"] == cl]
            if len(sub):
                ax_d1.scatter(sub["x_um"], sub["y_um"], c=CLUSTER_COLORS[cl], s=11.0, lw=0, rasterized=True, zorder=3)
        t2.plot_polygons(ax_d1, polys7, facecolor="none", edgecolor="black", linewidth=1.1, zorder=4, smooth=True)

        # Col 1: D2 Striosome clusters (220, 471, 189, 541)
        ax_d2 = fig.add_subplot(gs_top[row_i, 1])
        ax_d2.scatter(bg_xy[:, 0], bg_xy[:, 1], c="#dcdcdc", s=1.4, lw=0, rasterized=True, zorder=1)
        for cl in ["Human-541", "Human-189", "Human-471", "Human-220"]:  # draw core 220 on top
            sub = st_box[st_box["Cluster"] == cl]
            if len(sub):
                ax_d2.scatter(sub["x_um"], sub["y_um"], c=CLUSTER_COLORS[cl], s=11.0, lw=0, rasterized=True, zorder=3)
        t2.plot_polygons(ax_d2, polys7, facecolor="none", edgecolor="black", linewidth=1.1, zorder=4, smooth=True)

        # Col 2: Panel I - GPC4 expression across D1 & D2 Striosome SPNs
        ax_gpc = fig.add_subplot(gs_top[row_i, 2])
        ax_gpc.scatter(bg_xy[:, 0], bg_xy[:, 1], c="#dcdcdc", s=1.4, lw=0, rasterized=True, zorder=1)
        st_zero = st_box[st_box["GPC4"] <= 0]
        st_pos = st_box[st_box["GPC4"] > 0].sort_values("GPC4", ascending=True)
        if len(st_zero):
            ax_gpc.scatter(st_zero["x_um"], st_zero["y_um"], c="#f3f3c8", s=7.5, alpha=0.45, lw=0, rasterized=True, zorder=2)
        if len(st_pos):
            ax_gpc.scatter(
                st_pos["x_um"],
                st_pos["y_um"],
                c=st_pos["GPC4"],
                cmap=gpc4_cmap,
                norm=gpc4_norm,
                s=10.0,
                lw=0,
                rasterized=True,
                zorder=3,
            )
        t2.plot_polygons(ax_gpc, polys7, facecolor="none", edgecolor="black", linewidth=1.1, zorder=4, smooth=True)

        for ax in (ax_d1, ax_d2, ax_gpc):
            ax.set_xlim(bx0, bx1)
            ax.set_ylim(by1, by0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spn_s in ax.spines.values():
                spn_s.set_linewidth(1.5)
                spn_s.set_edgecolor("black")

    # Legends below Panels H and I
    d1_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CLUSTER_COLORS[c], markersize=8.5, label=c)
        for c in D1_CLUSTERS
    ]
    d2_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CLUSTER_COLORS[c], markersize=8.5, label=c)
        for c in D2_CLUSTERS
    ]
    fig.legend(
        handles=d1_handles,
        title="D1 Striosome",
        title_fontsize=9.5,
        loc="upper left",
        bbox_to_anchor=(0.07, 0.335),
        frameon=False,
        fontsize=9.0,
        handletextpad=0.3,
        labelspacing=0.35,
    )
    fig.legend(
        handles=d2_handles,
        title="D2 Striosome",
        title_fontsize=9.5,
        loc="upper left",
        bbox_to_anchor=(0.35, 0.335),
        frameon=False,
        fontsize=9.0,
        handletextpad=0.3,
        labelspacing=0.35,
    )
    fig.text(0.82, 0.325, "D1 & D2\nStriosome SPNs", ha="center", va="top", fontsize=9.5)
    cax_i = fig.add_axes([0.72, 0.255, 0.20, 0.018])
    cb_i = fig.colorbar(ScalarMappable(norm=gpc4_norm, cmap=gpc4_cmap), cax=cax_i, orientation="horizontal")
    cb_i.set_ticks([0.0, 2.5])
    cb_i.set_ticklabels(["0", "2.5"])
    cb_i.ax.tick_params(labelsize=9.0)
    cb_i.set_label("GPC4", style="italic", fontsize=9.5)

    # Panel J: 4-gene dot plot across the 7 clusters
    ax_j = fig.add_axes([0.18, 0.055, 0.52, 0.155])
    red_cmap = plt.get_cmap("Reds")
    red_norm = Normalize(vmin=0.0, vmax=1.0)
    for gi in range(len(DOT_GENES)):
        for ci in range(len(ALL_7_CLUSTERS)):
            sz = max(18.0, 420.0 * (frac_mat[gi, ci] ** 1.35))
            ax_j.scatter(
                ci,
                len(DOT_GENES) - 1 - gi,
                s=sz,
                c=[red_cmap(red_norm(norm_mat[gi, ci]))],
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
    ax_j.set_xlim(-0.75, len(ALL_7_CLUSTERS) - 0.25)
    ax_j.set_ylim(-0.65, len(DOT_GENES) - 0.35)
    ax_j.set_yticks(np.arange(len(DOT_GENES))[::-1])
    ax_j.set_yticklabels(DOT_GENES, fontsize=10.0, style="italic")
    ax_j.set_xticks(np.arange(len(ALL_7_CLUSTERS)))
    ax_j.set_xticklabels([])
    ax_j.tick_params(axis="x", length=4, direction="in")
    ax_j.tick_params(axis="y", length=4, direction="in")
    for spn_s in ax_j.spines.values():
        spn_s.set_linewidth(1.1)

    # Colored cluster circle markers + short cluster IDs beneath x-axis
    for ci, cl in enumerate(ALL_7_CLUSTERS):
        short_id = cl.split("-")[1]
        ax_j.scatter([ci], [-1.02], s=95, c=[CLUSTER_COLORS[cl]], clip_on=False, zorder=5)
        ax_j.text(ci, -1.42, short_id, ha="center", va="top", fontsize=9.0, clip_on=False)

    # Panel J size legend + mean expression colorbar on the right
    ax_sz = fig.add_axes([0.74, 0.145, 0.22, 0.065])
    ax_sz.axis("off")
    for xi, pct in enumerate([0.2, 0.6, 1.0]):
        sz = max(18.0, 420.0 * (pct ** 1.35))
        ax_sz.scatter([xi], [0.65], s=sz, c="#888888", edgecolors="black", linewidths=0.6)
        ax_sz.text(xi, 0.08, str(int(pct * 100)), ha="center", va="top", fontsize=8.5)
    ax_sz.set_xlim(-0.5, 2.5)
    ax_sz.set_ylim(-0.4, 1.15)
    fig.text(0.85, 0.132, "Fraction of cells\nin group (%)", ha="center", va="top", fontsize=9.0)

    cax_j = fig.add_axes([0.75, 0.068, 0.20, 0.016])
    cb_j = fig.colorbar(ScalarMappable(norm=red_norm, cmap=red_cmap), cax=cax_j, orientation="horizontal")
    cb_j.set_ticks([0.0, 1.0])
    cb_j.set_ticklabels(["0", "1"])
    cb_j.ax.tick_params(labelsize=8.5)
    cb_j.set_label("Mean expression", fontsize=9.0)

    fig.text(0.015, 0.985, "H", fontsize=14, fontweight="bold", va="top")
    fig.text(0.67, 0.985, "I", fontsize=14, fontweight="bold", va="top")
    fig.text(0.015, 0.23, "J", fontsize=14, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig3hij.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
