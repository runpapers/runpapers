# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1D: Cross-species consensus snRNA-seq UMAP and marmoset striatal spatial cells."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Polygon
from scipy.spatial import ConvexHull

from _bg_spatial_t1 import (
    GROUP_COLORS,
    SPN_CALLOUT_GROUPS,
    draw_scalebar,
    load_species_obs,
    write_metrics,
)

# Representative marmoset section showcasing striatal compartments (z=13, barcode 1382036910)
MARMOSET_SHOWCASE_Z = 13


def _draw_soft_hull(ax: plt.Axes, xy: np.ndarray, facecolor: str, edgecolor: str, pad: float = 0.6) -> None:
    if len(xy) < 4:
        return
    hull = ConvexHull(xy)
    pts = xy[hull.vertices]
    center = pts.mean(axis=0)
    dirs = pts - center
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    expanded = pts + dirs / np.maximum(norms, 1e-6) * pad
    poly = Polygon(expanded, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=0.7, alpha=0.45, zorder=0)
    ax.add_patch(poly)


def _pick_spatial_anchor(sub: pd.DataFrame, group: str) -> tuple[float, float]:
    """Choose monotonically ordered spatial anchor points so right-side callout lines never cross."""
    g = sub[sub["Group"] == group]
    if g.empty:
        return float(sub["x_um"].median()), float(sub["y_um"].median())
    x = g["x_um"].to_numpy()
    y = g["y_um"].to_numpy()
    if group == "STRd D2 Matrix SPN":
        mask = (y > np.percentile(y, 86)) & (x < np.percentile(x, 48))
    elif group == "STRd D2 Striosome SPN":
        mask = (y > np.percentile(y, 76)) & (y < np.percentile(y, 85)) & (x < np.percentile(x, 45))
    elif group == "STRd D1 Striosome SPN":
        mask = (y > np.percentile(y, 68)) & (y < np.percentile(y, 76)) & (x < np.percentile(x, 42))
    elif group == "STRd D1 Matrix SPN":
        mask = (y > np.percentile(y, 55)) & (y < np.percentile(y, 66)) & (x < np.percentile(x, 38))
    elif group == "STRv D1 SPN":
        # Upper-medial dorsal edge of ventral STR (strictly above OT ICj island)
        mask = (y > np.percentile(y, 82)) & (x < np.percentile(x, 35))
    elif group == "OT ICj Granule":
        # Medial-ventral ICj island on left edge
        mask = (x < np.percentile(x, 30)) & (y > np.percentile(y, 55))
    elif group == "STR D2 SMYD2-HTR7 SPN":
        # Mid-lower striatum strictly below OT ICj and above NUDAP/D1D2
        mask = (y > np.percentile(y, 20)) & (y < np.percentile(y, 35)) & (x < np.percentile(x, 52))
    elif group == "STRv D1 NUDAP eSPN":
        # Lower-left magenta NUDAP patch
        mask = (x < np.percentile(x, 35)) & (y < np.percentile(y, 28))
    elif group == "STR D1D2 eSPN":
        # Lower-ventral eSPN cluster strictly below NUDAP anchor
        mask = (x > np.percentile(x, 35)) & (x < np.percentile(x, 65)) & (y < np.percentile(y, 20))
    else:
        mask = np.ones(len(g), dtype=bool)
    if mask.sum() >= 3:
        return float(np.median(x[mask])), float(np.median(y[mask]))
    return float(np.median(x)), float(np.median(y))


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute cluster-level UMAP centroids from the cross-species consensus snRNA-seq embedding
    emb = pd.read_csv(data_dir / "cell_2d_embedding_coordinates.csv", usecols=["cell_label", "x", "y"])
    c2c = pd.read_csv(data_dir / "cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    ctm = pd.read_csv(
        data_dir / "cluster_to_cluster_annotation_membership.csv",
        usecols=["cluster_alias", "cluster_annotation_term_set_name", "cluster_annotation_term_name"],
    )
    terms = pd.read_csv(
        data_dir / "cluster_annotation_term.csv",
        usecols=["cluster_annotation_term_set_name", "name"],
    )
    n_taxonomy_groups = int((terms["cluster_annotation_term_set_name"] == "Group").sum())

    grp_map = (
        ctm[ctm["cluster_annotation_term_set_name"] == "Group"][["cluster_alias", "cluster_annotation_term_name"]]
        .drop_duplicates()
        .rename(columns={"cluster_annotation_term_name": "Group"})
    )
    neigh_map = (
        ctm[ctm["cluster_annotation_term_set_name"] == "Neighborhood"][["cluster_alias", "cluster_annotation_term_name"]]
        .drop_duplicates()
        .rename(columns={"cluster_annotation_term_name": "Neighborhood"})
    )

    sub_map = (
        ctm[ctm["cluster_annotation_term_set_name"] == "Subclass"][["cluster_alias", "cluster_annotation_term_name"]]
        .drop_duplicates()
        .rename(columns={"cluster_annotation_term_name": "Subclass"})
    )

    merged = emb.merge(c2c, on="cell_label", how="inner")
    centroids = (
        merged.groupby("cluster_alias", sort=False)
        .agg(x=("x", "mean"), y=("y", "mean"), n_cells=("cell_label", "size"))
        .reset_index()
        .merge(grp_map, on="cluster_alias", how="left")
        .merge(sub_map, on="cluster_alias", how="left")
        .merge(neigh_map, on="cluster_alias", how="left")
    )
    n_umap_clusters = int(len(centroids))

    # 2. Load ALL QC-passing marmoset cells for showcase section z=13 (53,229 cells)
    # Rendering all section cells preserves the dorsal internal-capsule oligodendrocyte triangle;
    # STR-restricted cells are used for the locked SPN fraction metric and STR callout anchors.
    marm = load_species_obs(
        data_dir,
        "marmoset",
        qc=True,
        need_coords=True,
        need_specimen=True,
        annot_cols=("STR",),
        mmc_cols=("Group",),
        z_filter=(MARMOSET_SHOWCASE_Z,),
    )
    str_cells = marm[marm["STR"]].copy()
    spn_frac = float(str_cells["Group"].isin(SPN_CALLOUT_GROUPS).mean())

    # 3. Render publication figure matching Figure 1D layout
    fig = plt.figure(figsize=(12.6, 6.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.72, 1.05], wspace=0.04)
    ax_umap = fig.add_subplot(gs[0, 0])
    ax_mid = fig.add_subplot(gs[0, 1])
    ax_sp = fig.add_subplot(gs[0, 2])

    # Left: UMAP cluster centroids with lineage clouds
    nn_xy = centroids.loc[centroids["Neighborhood"] == "Nonneuron", ["x", "y"]].to_numpy()
    other_neur = centroids.loc[
        (centroids["Neighborhood"] != "Nonneuron") & (~centroids["Group"].isin(SPN_CALLOUT_GROUPS)),
        ["x", "y"],
    ].to_numpy()
    _draw_soft_hull(ax_umap, nn_xy, facecolor="#f0f0f0", edgecolor="#d8d8d8", pad=0.8)
    _draw_soft_hull(ax_umap, other_neur, facecolor="#e6f5ea", edgecolor="#cde8d5", pad=0.8)

    # Subtle connector lines within Subclasses and Groups to echo the published constellation web
    for _, sdf in centroids.groupby("Subclass", sort=False):
        g_centers = sdf.groupby("Group")[["x", "y"]].mean()
        if len(g_centers) >= 2:
            sx, sy = g_centers["x"].mean(), g_centers["y"].mean()
            for _, row in g_centers.iterrows():
                ax_umap.plot([sx, row["x"]], [sy, row["y"]], color="#d0d0d0", lw=0.35, alpha=0.45, zorder=1)
    for _, gdf in centroids.groupby("Group", sort=False):
        if len(gdf) >= 2:
            gx, gy = gdf["x"].mean(), gdf["y"].mean()
            for _, row in gdf.iterrows():
                ax_umap.plot([gx, row["x"]], [gy, row["y"]], color="#b8b8b8", lw=0.35, alpha=0.50, zorder=1)

    sizes = np.clip(np.log10(centroids["n_cells"].to_numpy() + 1.0) * 8.0, 9.0, 34.0)
    colors = centroids["Group"].map(GROUP_COLORS).fillna("#888888").tolist()
    ax_umap.scatter(
        centroids["x"],
        centroids["y"],
        c=colors,
        s=sizes,
        edgecolors="#333333",
        linewidths=0.25,
        zorder=3,
    )
    ax_umap.text(-5.8, 12.6, "Non-Neurons", fontsize=8.5, rotation=58, color="#444444", ha="center")
    ax_umap.text(
        13.2,
        -6.9,
        "GABAergic\nGlutamatergic\nCholinergic\nDopaminergic",
        fontsize=8.0,
        color="#3b8d5c",
        ha="center",
        va="center",
        linespacing=1.15,
    )
    ax_umap.set_xlim(-8.8, 17.5)
    ax_umap.set_ylim(-9.2, 18.8)
    ax_umap.set_aspect("equal", adjustable="box")
    ax_umap.axis("off")
    ax_umap.set_title("Group snRNA-seq UMAP", fontsize=15, pad=6)

    # Right: All QC-passing cells in marmoset showcase section z=13 (fills dorsal internal capsule notch)
    # Render non-SPN/glial cells lightly with smaller markers so white-matter internal capsule stays pale and airy
    non_spn = marm[~marm["Group"].isin(SPN_CALLOUT_GROUPS)]
    spn_only = marm[marm["Group"].isin(SPN_CALLOUT_GROUPS)]

    ax_sp.scatter(
        non_spn["x_um"],
        non_spn["y_um"],
        c=non_spn["Group"].map(GROUP_COLORS).fillna("#bbbbbb").tolist(),
        s=0.30,
        alpha=0.35,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    # Draw abundant matrix SPNs first, then rare/compartmental SPNs on top for crisp visibility
    draw_order = [
        "STRd D1 Matrix SPN",
        "STRd D2 Matrix SPN",
        "STRv D1 SPN",
        "STRv D2 SPN",
        "STRd D1 Striosome SPN",
        "STRd D2 Striosome SPN",
        "STR D2 SMYD2-HTR7 SPN",
        "STR D1D2 eSPN",
        "STRv D1 NUDAP eSPN",
        "OT ICj Granule",
    ]
    for grp in draw_order:
        gdf = spn_only[spn_only["Group"] == grp]
        if gdf.empty:
            continue
        sz = 1.6 if "Matrix" not in grp else 1.1
        ax_sp.scatter(
            gdf["x_um"],
            gdf["y_um"],
            c=GROUP_COLORS[grp],
            s=sz,
            alpha=0.85,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    xmin, xmax = float(marm["x_um"].min()), float(marm["x_um"].max())
    ymin, ymax = float(marm["y_um"].min()), float(marm["y_um"].max())
    ax_sp.set_xlim(xmin - 250, xmax + 250)
    ax_sp.set_ylim(ymin - 800, ymax + 250)
    ax_sp.set_aspect("equal", adjustable="box")
    ax_sp.axis("off")
    ax_sp.set_title("Group Spatial\nCells", fontsize=15, pad=6)
    draw_scalebar(ax_sp, length_data=2000.0, label="2 mm", loc="lower right", pad_x=0.08, pad_y=0.05, lw=1.6, fontsize=10)

    # Middle: Callout labels + dual leader lines connecting UMAP <-> Label <-> Spatial
    ax_mid.set_xlim(0.0, 1.0)
    ax_mid.set_ylim(0.0, 1.0)
    ax_mid.axis("off")

    # Monotonically ordered callout labels so zero leader lines cross on left or right
    # (STRv D2 SPN links to the UMAP cluster only, matching published Figure 1D where STRv D1 SPN anchors ventral STR)
    label_specs = [
        ("STRd D2 Matrix SPN", "STRd D2 Matrix SPN", 0.94, 0.08, 0.92, True),
        ("STRd D2 Striosome SPN", "STRd D2 Striosome SPN", 0.87, 0.03, 0.97, True),
        ("STRv D2 SPN", "STRv D2 SPN", 0.80, 0.22, 0.78, False),
        ("STRd D1 Striosome SPN", "STRd D1 Striosome\nSPN", 0.71, 0.14, 0.86, True),
        ("STRd D1 Matrix SPN", "STRd D1 Matrix\nSPN", 0.61, 0.19, 0.81, True),
        ("STRv D1 SPN", "STRv D1 SPN", 0.52, 0.24, 0.76, True),
        ("OT ICj Granule", "OT ICj\nGranule", 0.41, 0.30, 0.70, True),
        ("STR D2 SMYD2-HTR7 SPN", "STR D2 SMYD2-\nHTR7 SPN", 0.26, 0.18, 0.82, True),
        ("STRv D1 NUDAP eSPN", "STRv D1 NUDAP eSPN", 0.15, 0.08, 0.92, True),
        ("STR D1D2 eSPN", "STR D1D2 eSPN", 0.06, 0.20, 0.80, True),
    ]

    umap_grp_centers = centroids.groupby("Group")[["x", "y"]].mean()

    for grp, disp_text, y_pos, x_left, x_right, draw_right in label_specs:
        col = GROUP_COLORS[grp]
        ax_mid.text(
            0.50,
            y_pos,
            disp_text,
            ha="center",
            va="center",
            fontsize=9.1,
            fontweight="bold",
            color=col,
            linespacing=1.05,
        )
        # Left leader line to UMAP centroid
        ux, uy = float(umap_grp_centers.loc[grp, "x"]), float(umap_grp_centers.loc[grp, "y"])
        con_l = ConnectionPatch(
            xyA=(x_left, y_pos),
            coordsA=ax_mid.transData,
            xyB=(ux, uy),
            coordsB=ax_umap.transData,
            color="#222222",
            lw=0.85,
            zorder=5,
        )
        fig.add_artist(con_l)

        # Right leader line to spatial tissue anchor
        if draw_right:
            sx, sy = _pick_spatial_anchor(str_cells, grp)
            con_r = ConnectionPatch(
                xyA=(x_right, y_pos),
                coordsA=ax_mid.transData,
                xyB=(sx, sy),
                coordsB=ax_sp.transData,
                color="#222222",
                lw=0.85,
                zorder=5,
            )
            fig.add_artist(con_r)

    fig.text(0.015, 0.94, "D", fontsize=22, fontweight="bold")
    fig.savefig(out_dir / "fig1d.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "n_umap_clusters": n_umap_clusters,
            "n_taxonomy_groups": n_taxonomy_groups,
            "n_spn_callout_groups": len(SPN_CALLOUT_GROUPS),
            "marmoset_showcase_z_order": MARMOSET_SHOWCASE_Z,
            "marmoset_section_total_qc_cells": int(len(marm)),
            "marmoset_str_section_cells": int(len(str_cells)),
            "marmoset_str_section_spn_fraction": round(spn_frac, 4),
            "spn_most_abundant_in_striatum": bool(spn_frac > 0.5),
        },
    )


if __name__ == "__main__":
    main()
