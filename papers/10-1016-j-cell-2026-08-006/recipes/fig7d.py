#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 7D(i-ii) (snRNA-seq and Spatial HOXA-D chromosomal locus expression maps)."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track3a_utils import (
    compute_spatial_score,
    get_env_paths,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    write_outputs,
)


HOX_LAYOUT = [
    # (cluster, gene, order) — exact 38-gene layout from visualization_HOXloci.R
    ("HOXA", "HOXA1", 1), ("HOXA", "HOXA2", 2), ("HOXA", "HOXA3", 3), ("HOXA", "HOXA4", 4),
    ("HOXA", "HOXA5", 5), ("HOXA", "HOXA6", 6), ("HOXA", "HOXA7", 7), ("HOXA", "HOXA9", 9),
    ("HOXA", "HOXA10", 10), ("HOXA", "HOXA11", 11), ("HOXA", "HOXA13", 13),
    ("HOXB", "HOXB1", 1), ("HOXB", "HOXB2", 2), ("HOXB", "HOXB3", 3), ("HOXB", "HOXB4", 4),
    ("HOXB", "HOXB5", 5), ("HOXB", "HOXB6", 6), ("HOXB", "HOXB7", 7), ("HOXB", "HOXB9", 9),
    ("HOXB", "HOXB13", 13),
    ("HOXC", "HOXC4", 4), ("HOXC", "HOXC5", 5), ("HOXC", "HOXC6", 6), ("HOXC", "HOXC8", 8),
    ("HOXC", "HOXC9", 9), ("HOXC", "HOXC10", 10), ("HOXC", "HOXC11", 11), ("HOXC", "HOXC12", 12),
    ("HOXC", "HOXC13", 13),
    ("HOXD", "HOXD1", 1), ("HOXD", "HOXD3", 3), ("HOXD", "HOXD4", 4), ("HOXD", "HOXD8", 8),
    ("HOXD", "HOXD9", 9), ("HOXD", "HOXD10", 10), ("HOXD", "HOXD11", 11), ("HOXD", "HOXD12", 12),
    ("HOXD", "HOXD13", 13),
]

CLUSTER_Y = {"HOXD": 0.0, "HOXC": 1.15, "HOXB": 2.30, "HOXA": 3.45}


def _draw_mir10b_hairpin(ax: plt.Axes, x_stem: float, y_backbone: float) -> None:
    """Draw a clean schematic miR-10b-5p hairpin hanging below the HOXD backbone between HOXD4 and HOXD8."""
    y_top = y_backbone - 0.02
    y_bot = y_backbone - 0.62
    dx = 0.14
    ax.plot([x_stem - dx, x_stem - dx], [y_top, y_bot], color="#333333", lw=0.85, zorder=3)
    ax.plot([x_stem + dx, x_stem + dx], [y_top, y_bot], color="#333333", lw=0.85, zorder=3)
    for ry in np.linspace(y_bot + 0.08, y_top - 0.08, 5):
        ax.plot([x_stem - dx, x_stem + dx], [ry, ry], color="#555555", lw=0.65, zorder=3)
    ax.add_patch(Circle((x_stem, y_bot - 0.16), radius=0.20, facecolor="white", edgecolor="#333333", lw=0.85, zorder=4))
    ax.text(x_stem, y_bot - 0.44, "miR-10b-5p", ha="center", va="top", fontsize=8.4, style="italic")


def _draw_hox_grid(
    ax: plt.Axes,
    cax: plt.Axes,
    val_map: dict[str, float],
    cmap,
    norm,
    ticks: list[float],
    tick_labels: list[str],
    title_prefix: str,
    title_colored: str,
    title_color: str,
    title_suffix: str,
) -> None:
    ax.set_xlim(-0.2, 14.0)
    ax.set_ylim(-1.15, 4.35)
    ax.axis("off")

    # Backbone lines & cluster labels
    for cl, yc in CLUSTER_Y.items():
        ax.plot([0.2, 13.7], [yc + 0.42, yc + 0.42], color="black", lw=1.4, zorder=1)
        ax.text(0.1, yc + 0.42, cl, ha="right", va="center", fontsize=9.8, fontweight="normal")

    for cl, gene, order in HOX_LAYOUT:
        yc = CLUSTER_Y[cl]
        v = val_map.get(gene, np.nan)
        if np.isfinite(v):
            rgba = cmap(norm(np.clip(v, norm.vmin, norm.vmax)))
        else:
            rgba = "#CCCCCC"
        ax.add_patch(Rectangle((order - 0.43, yc), 0.86, 0.84, facecolor=rgba, edgecolor="black", lw=0.75, zorder=2))
        ax.text(order, yc + 0.42, str(order), ha="center", va="center", fontsize=9.2, color="black", zorder=3)

    _draw_mir10b_hairpin(ax, x_stem=4.85, y_backbone=CLUSTER_Y["HOXD"] + 0.42)

    # Colored title line matching fig7d-published.png
    ax.text(0.0, 4.55, title_prefix, ha="left", va="bottom", fontsize=9.6)
    ax.text(0.65, 4.55, title_colored, ha="left", va="bottom", fontsize=9.6, fontweight="bold", color=title_color)
    offset = 2.95 if "snRNA" in title_colored else 5.45
    ax.text(offset, 4.55, title_suffix, ha="left", va="bottom", fontsize=9.6)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = plt.colorbar(sm, cax=cax)
    cb.set_ticks(ticks)
    cb.set_ticklabels(tick_labels)
    cb.ax.tick_params(labelsize=8.2, pad=2)
    cb.outline.set_visible(False)
    cax.set_title("logCPM", fontsize=8.5, pad=6)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()
    hox_38_genes = [g for _, g, _ in HOX_LAYOUT]

    # 1. snRNA-seq HD Cd De-repressed MSN donor-level pseudobulk logCPM (edgeR prior=2)
    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("counts",), load_umap=False)
    meta = msn_obj["meta"]
    features = np.asarray(msn_obj["features"])
    feat_to_idx = {g: i for i, g in enumerate(features)}
    counts_csc = msn_obj["layers"]["counts"]

    dr_mask = (meta["Comparison_group"].astype(str) == "HD_Cd") & (meta["Celltype"].astype(str) == "De-repressed MSN")
    dr_idx = np.flatnonzero(dr_mask.to_numpy())
    dr_meta = meta.iloc[dr_idx]
    donors = sorted(dr_meta["donor"].astype(str).unique().tolist())

    hox_idx = np.array([feat_to_idx[g] for g in hox_38_genes], dtype=np.int64)
    per_donor_logcpm = np.zeros((len(donors), len(hox_38_genes)), dtype=np.float64)
    for di, dnr in enumerate(donors):
        cm = (dr_meta["donor"].astype(str) == dnr).to_numpy()
        cidx = dr_idx[cm]
        tot_umi = float(counts_csc[:, cidx].sum())
        g_umi = np.asarray(counts_csc[hox_idx, :][:, cidx].sum(axis=1)).ravel().astype(np.float64)
        per_donor_logcpm[di, :] = np.log2((g_umi + 2.0) / (tot_umi + 4.0) * 1e6)
    snrna_mean = per_donor_logcpm.mean(axis=0)
    snrna_map = {g: float(v) for g, v in zip(hox_38_genes, snrna_mean)}

    del counts_csc, msn_obj
    gc.collect()

    # 2. Spatial transcriptomics HD Cd de-repressed MSN avg_logCPM = mean(log1p(c / nUMI * 1e6))
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    X_hd, obs_hd, var_hd = load_visium_hd_h5ad(data_dir / "GSM9848654_BG_13_008um.h5ad")
    obs_hd["MSN_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["MSN_gene_score"])
    obs_hd["HOX_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["HOX_gene_score"])

    sp_dr_idx = np.flatnonzero((obs_hd["MSN_gene_score"].to_numpy() > 0.03) & (obs_hd["HOX_gene_score"].to_numpy() > 0.03))
    n_umi_dr = obs_hd["nUMI"].to_numpy(dtype=np.float64)[sp_dr_idx]
    vmap_hd = {g: i for i, g in enumerate(var_hd)}
    spatial_map: dict[str, float] = {}
    for g in hox_38_genes:
        if g in vmap_hd:
            vec = np.asarray(X_hd[sp_dr_idx, vmap_hd[g]].todense()).ravel().astype(np.float64)
            spatial_map[g] = float(np.mean(np.log1p(vec / n_umi_dr * 1e6)))
        else:
            spatial_map[g] = 0.0

    # Save backing table
    out_df = pd.DataFrame([
        {"cluster": cl, "gene": g, "order": ord_i, "snrna_logcpm": snrna_map[g], "spatial_avg_logcpm": spatial_map[g]}
        for cl, g, ord_i in HOX_LAYOUT
    ])
    out_df.to_csv(out_dir / "fig7d_hox_logcpm.csv", index=False)

    # Render stacked figure matching fig7d-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(7.0, 7.6), dpi=300, facecolor="white")
    fig.text(0.03, 0.975, r"$\it{miR\text{-}10b}$ upregulation in de-repressed MSNs", fontsize=12.0, fontweight="bold", va="top")

    hox_cmap = LinearSegmentedColormap.from_list("hox_div", ["#2C7BB6", "#9ECAE1", "#F2F2F2", "#F4A582", "#D7191C"])
    spatial_cmap = LinearSegmentedColormap.from_list(
        "hox_sp",
        [(0.0, "#D3DFEE"), (0.25 / 1.5, "#F6F6F6"), (0.85 / 1.5, "#F4A582"), (1.0, "#D7191C")],
    )

    ax1 = fig.add_axes([0.08, 0.51, 0.78, 0.37])
    cax1 = fig.add_axes([0.89, 0.60, 0.035, 0.21])
    _draw_hox_grid(
        ax1, cax1, snrna_map, hox_cmap, TwoSlopeNorm(vcenter=0.0, vmin=-3.5, vmax=6.0),
        ticks=[-3, 0, 3, 6], tick_labels=["-3", "0", "3", "6"],
        title_prefix="(i)", title_colored="snRNA-seq", title_color="#785116", title_suffix="HOX expression",
    )

    ax2 = fig.add_axes([0.08, 0.05, 0.78, 0.37])
    cax2 = fig.add_axes([0.89, 0.14, 0.035, 0.21])
    _draw_hox_grid(
        ax2, cax2, spatial_map, spatial_cmap, Normalize(vmin=0.0, vmax=1.5),
        ticks=[0.0, 0.5, 1.0, 1.5], tick_labels=["0", "0.5", "1.0", "1.5"],
        title_prefix="(ii)", title_colored="Spatial transcriptomics", title_color="#1A9850", title_suffix="HOX expression",
    )

    fig.savefig(out_dir / "fig7d.png", dpi=300)
    fig.savefig(out_dir / "fig7d.pdf", dpi=300)
    plt.close(fig)

    sn_ranked = sorted(snrna_map.items(), key=lambda kv: -kv[1])
    sp_ranked = sorted(spatial_map.items(), key=lambda kv: -kv[1])
    metrics = {
        "n_hox_grid_genes": len(HOX_LAYOUT),
        "n_snrna_hd_cd_donors": len(donors),
        "n_snrna_hd_cd_derep_cells": int(len(dr_idx)),
        "n_spatial_hd_derep_pixels": int(len(sp_dr_idx)),
        "snrna_logcpm_min": round(float(min(snrna_map.values())), 3),
        "snrna_logcpm_max": round(float(max(snrna_map.values())), 3),
        "snrna_top3": [(g, round(v, 3)) for g, v in sn_ranked[:3]],
        "snrna_hoxd3_and_hoxd10_top2": bool({sn_ranked[0][0], sn_ranked[1][0]} == {"HOXD3", "HOXD10"}),
        "spatial_top5": [(g, round(v, 3)) for g, v in sp_ranked[:5]],
        "spatial_hoxd10_top1": bool(sp_ranked[0][0] == "HOXD10"),
        "spatial_hoxc10_and_hoxc6_gt_08": bool(spatial_map["HOXC10"] > 0.8 and spatial_map["HOXC6"] > 0.8 and spatial_map["HOXC12"] > 0.8),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7d",
        panel="Figure 7D(i-ii)",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track3a_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7d.png", "fig7d.pdf"],
    )


if __name__ == "__main__":
    main()
