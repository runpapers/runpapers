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
"""Reproduce Figure 7A(i-iv) (Visium HD pure-Python RCTD maps, MSN/HOX ROIs, 16-um PCF g(r), and D1-D2 identity)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track3b_utils import (
    RCTD_6_PLOT_CLASSES,
    _build_pln_table,
    cluster_points,
    compute_pcf_16um,
    compute_spatial_score,
    compute_uncollapsed_gse327450_ref_means,
    get_env_paths,
    greedy_peak_nms,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    make_roi_grid,
    run_pure_python_rctd_uncollapsed,
    write_outputs,
)

# Exact named ROIs from visualization_spatial.R verified against fig7a-published.png
PN_ROIS = [
    ("PN D2o MSN", (275, 325, 190, 240)),
    ("PN D1o MSN", (285, 335, 255, 305)),
    ("PN MSN extra", (300, 350, 250, 300)),
]
HD_ROIS = [
    ("De-repressed ROI6", (630, 680, 630, 680)),
    ("De-repressed ROI2", (150, 200, 50, 100)),
    ("De-repressed ROI3", (320, 370, 20, 70)),
]
ROI2_BOUNDS = (150, 200, 50, 100)

RCTD_COLORS = {
    "MSN": "#E69F00",
    "Astrocyte": "#56B4E9",
    "Microglia": "#009E73",
    "Int": "#5C6BC0",
    "Oligo": "#CC79A7",
    "OPC": "#7B3294",
}
RCTD_LEGEND_LABELS = [
    ("MSN", "MSN"),
    ("Int", "Interneuron"),
    ("Astrocyte", "Astrocyte"),
    ("Oligo", "Oligodendrocyte"),
    ("Microglia", "Microglia"),
    ("OPC", "OPC"),
]


def render_rctd_slice(ax, rctd_res: dict, show_scalebar: bool = False) -> None:
    """Render 838x838 categorical 6-class Visium HD cell-type map on white background."""
    rgb_img = np.ones((838, 838, 3), dtype=np.float32)
    xs = rctd_res["x"]
    ys = rctd_res["y"]
    ft = rctd_res["first_type"]
    for ct in RCTD_6_PLOT_CLASSES:
        m = ft == ct
        if np.any(m):
            rgb_img[ys[m], xs[m]] = mcolors.to_rgb(RCTD_COLORS[ct])
    ax.imshow(rgb_img, origin="lower", extent=[0, 838, 0, 838], interpolation="nearest")
    if show_scalebar:
        # 2 mm = 250 Visium HD 8-um bins
        ax.add_patch(patches.Rectangle((540, 38), 250, 30, facecolor="black", edgecolor="none", zorder=5))
        ax.text(665, 82, "2 mm", ha="center", va="bottom", fontsize=9.2, color="black", zorder=5)
    ax.set_xlim(0, 838)
    ax.set_ylim(0, 838)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)


def detect_derep_clusters(obs: pd.DataFrame, bounds: tuple[int, int, int, int]) -> list[tuple[float, float, int]]:
    x0, x1, y0, y1 = bounds
    sub = obs[
        (obs["x"] >= x0)
        & (obs["x"] <= x1)
        & (obs["y"] >= y0)
        & (obs["y"] <= y1)
        & (obs["MSN_gene_score"] >= 0.03)
        & (obs["HOX_gene_score"] >= 0.04)
    ]
    return cluster_points(sub[["x", "y"]].to_numpy(dtype=np.float64), radius=4.0)


def detect_roi2_regular_msns(
    obs: pd.DataFrame,
    derep_clusters: list[tuple[float, float, int]],
    bounds: tuple[int, int, int, int] = ROI2_BOUNDS,
) -> list[tuple[float, float, int]]:
    x0, x1, y0, y1 = bounds
    sub = obs[
        (obs["x"] >= x0)
        & (obs["x"] <= x1)
        & (obs["y"] >= y0)
        & (obs["y"] <= y1)
        & (obs["MSN_gene_score"] >= 0.035)
        & (obs["HOX_gene_score"] < 0.03)
    ]
    return greedy_peak_nms(
        sub[["x", "y"]].to_numpy(dtype=np.float64),
        sub["MSN_gene_score"].to_numpy(dtype=np.float64),
        centroid_radius=2.2,
        suppress_radius=3.2,
        min_px=1,
        exclude_centers=derep_clusters,
        exclude_dist=4.5,
    )


def compute_snrna_d1_d2_bias(msn_rds_path: Path, gene_sets: dict[str, list[str]]) -> pd.DataFrame:
    """Compute per-donor D1 vs D2 bias in HD_Cd and HD_NAc de-repressed MSNs (analysis_derepression.R §12)."""
    rds = load_seurat_v5(msn_rds_path, layers=("counts",), load_umap=False, load_meta=True)
    meta = rds["meta"]
    genes = np.asarray(rds["features"], dtype=str)
    counts = rds["layers"]["counts"].tocsr()  # (genes x cells)
    gmap = {g: i for i, g in enumerate(genes)}

    def _score_cells(glist: list[str]) -> np.ndarray:
        idx = [gmap[g] for g in glist if g in gmap]
        sub = counts[idx, :].copy()
        sub.data = np.log1p(sub.data)
        return np.asarray(sub.sum(axis=0)).ravel().astype(np.float64) / float(len(idx))

    d1_sc = _score_cells(gene_sets["D1_gene_score"])
    d2_sc = _score_cells(gene_sets["D2_gene_score"])
    diff = d1_sc - d2_sc

    m = (meta["Celltype"].astype(str) == "De-repressed MSN") & (
        meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"])
    )
    donor_col = "donor" if "donor" in meta.columns else "Mayo_ID"
    sub = pd.DataFrame({
        "region": meta.loc[m, "Comparison_group"].astype(str).to_numpy(),
        "donor": meta.loc[m, donor_col].astype(str).to_numpy(),
        "is_d1": (diff[m.to_numpy()] > 0.0).astype(np.float64),
    })
    per_donor = sub.groupby(["region", "donor"], as_index=False).agg(
        d1_frac=("is_d1", "mean"),
        n_cells=("is_d1", "size"),
    )
    per_donor["d2_frac"] = 1.0 - per_donor["d1_frac"]
    return per_donor


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = get_env_paths()

    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")

    # 1. Load Visium HD PN & HD matrices + compute MSN, HOX, D1, D2 scores
    X_pn, obs_pn, var_pn = load_visium_hd_h5ad(data_dir / "GSM9848653_BG_14_008um.h5ad")
    X_hd, obs_hd, var_hd = load_visium_hd_h5ad(data_dir / "GSM9848654_BG_13_008um.h5ad")

    obs_pn["MSN_gene_score"], _ = compute_spatial_score(X_pn, var_pn, gene_sets["MSN_gene_score"])
    obs_pn["HOX_gene_score"], _ = compute_spatial_score(X_pn, var_pn, gene_sets["HOX_gene_score"])

    obs_hd["MSN_gene_score"], _ = compute_spatial_score(X_hd, var_hd, gene_sets["MSN_gene_score"])
    obs_hd["HOX_gene_score"], _ = compute_spatial_score(X_hd, var_hd, gene_sets["HOX_gene_score"])
    obs_hd["D1_gene_score"], _ = compute_spatial_score(X_hd, var_hd, gene_sets["D1_gene_score"])
    obs_hd["D2_gene_score"], _ = compute_spatial_score(X_hd, var_hd, gene_sets["D2_gene_score"])

    # 2. Pure-Python 6-donor 19-class uncollapsed GSE327450 RCTD + pan-MSN/pan-Int summation (Fig 7A(i))
    # Uses exact run_rctd.R common-gene reference UMI normalization and full-slice R spacexr::choose_sigma_c
    # noise parameters (0.21 across 678,204 PN bins; 0.25 across 684,116 HD bins)
    ref_by_slice, msn_cols, int_cols = compute_uncollapsed_gse327450_ref_means(
        data_dir / "GSE327450_Allcells.rds",
        data_dir / "GSE327450_MSN.rds",
        spatial_genes_by_key={"PN": var_pn, "HD": var_hd},
    )
    sigma_tables = {s: _build_pln_table(s) for s in (0.21, 0.25)}

    rctd_pn = run_pure_python_rctd_uncollapsed(
        X_pn, obs_pn, var_pn, ref_by_slice["PN"], msn_cols, int_cols,
        seed=seed, sigma_tables=sigma_tables, fixed_sigma=0.21, n_iter=15,
    )
    rctd_hd = run_pure_python_rctd_uncollapsed(
        X_hd, obs_hd, var_hd, ref_by_slice["HD"], msn_cols, int_cols,
        seed=seed, sigma_tables=sigma_tables, fixed_sigma=0.25, n_iter=15,
    )

    rctd_summary_df = pd.DataFrame([
        {"sample": "PN_BG14", "n_spots": rctd_pn["n_spots"], "sigma": rctd_pn["sigma"], **rctd_pn["pct6"]},
        {"sample": "HD_BG13", "n_spots": rctd_hd["n_spots"], "sigma": rctd_hd["sigma"], **rctd_hd["pct6"]},
    ])
    rctd_summary_df.to_csv(out_dir / "fig7ai_rctd_proportions.csv", index=False)

    # 3. Single-estimator area-domain 16-um PCF g(r) (Jones-Foster) + 499-perm null on full HD counts (Fig 7A(iii))
    pcf = compute_pcf_16um(obs_hd, r_max_um=500.0, n_r=250, n_perm=499, seed=seed)
    pcf_df = pd.DataFrame({
        "r_um": pcf["r_um"],
        "g_hox": pcf["g_hox"],
        "g_other_msn": pcf["g_other"],
        "g_other_msn_convolution": pcf["g_other_convolution"],
        "null_median": pcf["null_median"],
        "null_p05": pcf["null_p05"],
        "null_p95": pcf["null_p95"],
    })
    pcf_df.to_csv(out_dir / "fig7aiii_pcf_curves.csv", index=False)

    # 4. snRNA-seq D1-D2 bias bars across n=3 HD donors in NAc & Cd (Fig 7A(iv) top)
    d1d2_donor_df = compute_snrna_d1_d2_bias(data_dir / "GSE327450_MSN.rds", gene_sets)
    d1d2_donor_df.to_csv(out_dir / "fig7aiv_snrna_d1d2_bias_by_donor.csv", index=False)

    reg_stats = {}
    for cg in ("HD_NAc", "HD_Cd"):
        grp = d1d2_donor_df[d1d2_donor_df["region"] == cg]
        reg_stats[cg] = {
            "d1_mean": float(grp["d1_frac"].mean()),
            "d1_sd": float(grp["d1_frac"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "d2_mean": float(grp["d2_frac"].mean()),
            "d2_sd": float(grp["d2_frac"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "n_donors": int(len(grp)),
            "n_cells": int(grp["n_cells"].sum()),
        }

    # 5. Detect exact de-repressed clusters in the 3 HD ROIs + ROI2 regular MSNs
    hd_roi_circles = [detect_derep_clusters(obs_hd, b) for _, b in HD_ROIS]
    roi2_derep = hd_roi_circles[1]
    roi2_reg = detect_roi2_regular_msns(obs_hd, roi2_derep, ROI2_BOUNDS)

    # Classify each ROI2 circle's local D1 vs D2 mean bias for arrowheads
    def _local_d1d2(cx: float, cy: float) -> tuple[float, float]:
        d = np.hypot(obs_hd["x"].to_numpy() - cx, obs_hd["y"].to_numpy() - cy)
        near = d <= 2.5
        return float(obs_hd.loc[near, "D1_gene_score"].mean()), float(obs_hd.loc[near, "D2_gene_score"].mean())

    # 6. Render full Figure 7A(i-iv) matching fig7a-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(12.4, 7.6), dpi=300, facecolor="white")
    fig.text(0.014, 0.972, "A", fontsize=15.0, fontweight="bold", ha="left", va="top")
    fig.text(0.052, 0.968, "Spatial transcriptomics identifies de-repressed MSNs in HD Caudate",
             fontsize=13.0, ha="left", va="top")

    # ---- Panel 7A(i): Whole-slice PN & HD RCTD maps ----
    fig.text(0.165, 0.912, "(i) Cell type annotations", ha="center", va="bottom", fontsize=10.8)

    # Vertical PN / early-grade HD sidebar strips
    fig.patches.append(patches.Rectangle((0.025, 0.525), 0.024, 0.365, transform=fig.transFigure, facecolor="#F5F5F5", edgecolor="none"))
    fig.text(0.037, 0.708, "PN", ha="center", va="center", rotation=90, fontsize=10.5, fontweight="bold", color="#222222")
    fig.patches.append(patches.Rectangle((0.025, 0.135), 0.024, 0.365, transform=fig.transFigure, facecolor="#CCCCCC", edgecolor="none"))
    fig.text(0.037, 0.318, "early-grade HD", ha="center", va="center", rotation=90, fontsize=10.5, fontweight="bold", color="#222222")

    ax_pn_rctd = fig.add_axes([0.058, 0.525, 0.215, 0.365])
    render_rctd_slice(ax_pn_rctd, rctd_pn, show_scalebar=False)

    ax_hd_rctd = fig.add_axes([0.058, 0.135, 0.215, 0.365])
    render_rctd_slice(ax_hd_rctd, rctd_hd, show_scalebar=True)

    # 2x3 circular dot legend beneath HD RCTD
    for idx_l, (ct_key, ct_lbl) in enumerate(RCTD_LEGEND_LABELS):
        col_i = idx_l % 2
        row_i = idx_l // 2
        lx = 0.068 + col_i * 0.105
        ly = 0.098 - row_i * 0.030
        fig.patches.append(
            patches.Ellipse((lx, ly), 0.013, 0.020, transform=fig.transFigure,
                            facecolor=RCTD_COLORS[ct_key], edgecolor="none")
        )
        fig.text(lx + 0.011, ly, ct_lbl, ha="left", va="center", fontsize=8.8, color="#111111")

    # ---- Panel 7A(ii): 2x3 PN & 2x3 HD representative ROIs ----
    fig.text(0.505, 0.912, "(ii) representative ROIs of MSN and HOX scores", ha="center", va="bottom", fontsize=10.8)

    pn_msn_log = np.log1p(obs_pn["MSN_gene_score"].to_numpy())
    pn_hox_log = np.log1p(obs_pn["HOX_gene_score"].to_numpy())
    hd_msn_log = np.log1p(obs_hd["MSN_gene_score"].to_numpy())
    hd_hox_log = np.log1p(obs_hd["HOX_gene_score"].to_numpy())

    # Subtle shaded callout wedges from 7A(i) to 7A(ii)
    fig.patches.append(
        patches.Polygon([[0.275, 0.885], [0.312, 0.892], [0.312, 0.520], [0.275, 0.530]],
                        closed=True, transform=fig.transFigure, facecolor="#EAEAEA", edgecolor="none", zorder=0)
    )
    fig.patches.append(
        patches.Polygon([[0.275, 0.495], [0.312, 0.502], [0.312, 0.130], [0.275, 0.140]],
                        closed=True, transform=fig.transFigure, facecolor="#EAEAEA", edgecolor="none", zorder=0)
    )

    gs_pn = fig.add_gridspec(2, 3, left=0.315, right=0.695, bottom=0.525, top=0.890, wspace=0.045, hspace=0.045)
    for c_i, (_nm, bounds) in enumerate(PN_ROIS):
        x0, x1, y0, y1 = bounds
        for r_i, (vec, vmax, lbl) in enumerate([(pn_msn_log, 0.22, "MSN"), (pn_hox_log, 0.14, "HOX")]):
            ax = fig.add_subplot(gs_pn[r_i, c_i])
            img = make_roi_grid(obs_pn["x"].to_numpy(), obs_pn["y"].to_numpy(), vec, bounds)
            ax.imshow(img, origin="lower", extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
                      cmap="magma_r", vmin=0.0, vmax=vmax, interpolation="nearest")
            if c_i == 0:
                ax.text(x0 + 2.0, y1 - 2.0, lbl, ha="left", va="top", fontsize=9.8, color="black")
            if r_i == 1 and c_i == 2:
                ax.add_patch(patches.Rectangle((x1 - 14.5, y0 + 2.5), 12.5, 2.2, facecolor="black", edgecolor="none", zorder=5))
                ax.text(x1 - 8.2, y0 + 6.0, "100 µm", ha="center", va="bottom", fontsize=7.8, color="black", zorder=5)
            ax.set_xlim(x0 - 0.5, x1 + 0.5); ax.set_ylim(y0 - 0.5, y1 + 0.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.0)

    gs_hd = fig.add_gridspec(2, 3, left=0.315, right=0.695, bottom=0.135, top=0.500, wspace=0.045, hspace=0.045)
    for c_i, (_nm, bounds) in enumerate(HD_ROIS):
        x0, x1, y0, y1 = bounds
        circs = hd_roi_circles[c_i]
        for r_i, (vec, vmax, lbl) in enumerate([(hd_msn_log, 0.20, "MSN"), (hd_hox_log, 0.14, "HOX")]):
            ax = fig.add_subplot(gs_hd[r_i, c_i])
            img = make_roi_grid(obs_hd["x"].to_numpy(), obs_hd["y"].to_numpy(), vec, bounds)
            ax.imshow(img, origin="lower", extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
                      cmap="magma_r", vmin=0.0, vmax=vmax, interpolation="nearest")
            if r_i == 1:
                for cx, cy, _ in circs:
                    ax.add_patch(patches.Circle((cx, cy), radius=3.0, fill=False, edgecolor="black", lw=2.0, zorder=4))
            if c_i == 0:
                ax.text(x0 + 2.0, y1 - 2.0, lbl, ha="left", va="top", fontsize=9.8, color="black")
            if r_i == 1 and c_i == 2:
                ax.add_patch(patches.Rectangle((x1 - 14.5, y0 + 2.5), 12.5, 2.2, facecolor="black", edgecolor="none", zorder=5))
                ax.text(x1 - 8.2, y0 + 6.0, "100 µm", ha="center", va="bottom", fontsize=7.8, color="black", zorder=5)
            ax.set_xlim(x0 - 0.5, x1 + 0.5); ax.set_ylim(y0 - 0.5, y1 + 0.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.0)

    # ---- Panel 7A(iii): Spatial clustering PCF g(r) ----
    fig.text(0.848, 0.892, "(iii) De-repressed MSNs\nare spatially clustered", ha="center", va="bottom",
             fontsize=10.2, linespacing=1.12)
    ax_pcf = fig.add_axes([0.768, 0.595, 0.205, 0.280])
    m_plot = pcf["r_um"] <= 305.0
    ax_pcf.axvline(16.0, color="#222222", ls=":", lw=1.4, zorder=1)
    ax_pcf.axhline(1.0, color="#111111", ls="-", lw=1.3, zorder=2)
    ax_pcf.plot(pcf["r_um"][m_plot], pcf["g_other"][m_plot], color="#BDBDBD", lw=2.0, label="other MSNs", zorder=3)
    ax_pcf.plot(pcf["r_um"][m_plot], pcf["g_hox"][m_plot], color="#C61A1A", lw=2.2, label=r"HOX$^{\mathrm{high}}$ MSNs", zorder=4)
    ax_pcf.annotate(
        "spatial\nrandomness",
        xy=(300.0, 1.3),
        xytext=(272.0, 13.5),
        ha="center",
        va="bottom",
        fontsize=8.3,
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.6, "mutation_scale": 11},
    )
    ax_pcf.set_xlim(-5, 315)
    ax_pcf.set_ylim(-1.0, 38.5)
    ax_pcf.set_xticks([0, 100, 200, 300])
    ax_pcf.set_yticks([0, 10, 20, 30])
    ax_pcf.set_xlabel("distance (µm)", fontsize=9.2, labelpad=3)
    ax_pcf.set_ylabel("Pair correlation g(r)", fontsize=9.2, labelpad=3)
    ax_pcf.spines["top"].set_visible(False)
    ax_pcf.spines["right"].set_visible(False)
    ax_pcf.legend(loc="upper right", frameon=False, fontsize=8.3, handlelength=1.4, borderaxespad=0.2)

    # ---- Panel 7A(iv): Top D1-D2 identity bias bars + Bottom dual D1/D2 ROI2 ----
    fig.text(0.848, 0.482, "(iv) De-repressed MSNs\npreserve D1-D2 identity", ha="center", va="bottom",
             fontsize=10.2, linespacing=1.12)

    ax_bar = fig.add_axes([0.768, 0.345, 0.205, 0.115])
    y_pos = np.array([1.0, 0.0])  # NAc top, Cd bottom
    d1_means = np.array([reg_stats["HD_NAc"]["d1_mean"], reg_stats["HD_Cd"]["d1_mean"]])
    d2_means = np.array([reg_stats["HD_NAc"]["d2_mean"], reg_stats["HD_Cd"]["d2_mean"]])
    d1_sds = np.array([reg_stats["HD_NAc"]["d1_sd"], reg_stats["HD_Cd"]["d1_sd"]])
    d2_sds = np.array([reg_stats["HD_NAc"]["d2_sd"], reg_stats["HD_Cd"]["d2_sd"]])

    ax_bar.barh(y_pos, d1_means, height=0.68, color="#1B7837", edgecolor="black", lw=0.9)
    ax_bar.barh(y_pos, d2_means, left=d1_means, height=0.68, color="#6A3D9A", edgecolor="black", lw=0.9)
    ax_bar.errorbar(d1_means, y_pos, xerr=d1_sds, fmt="none", ecolor="black", elinewidth=0.9, capsize=3.0)
    ax_bar.errorbar(np.ones_like(y_pos), y_pos, xerr=d2_sds, fmt="none", ecolor="black", elinewidth=0.9, capsize=3.0)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(["NAc", "Cd"], fontsize=8.8)
    ax_bar.set_xlim(0.0, 1.15)
    ax_bar.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bar.tick_params(axis="x", labelsize=7.8)
    ax_bar.set_xlabel("D1-D2 identity bias (%)", fontsize=8.8, labelpad=2)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Bottom dual side-by-side ROI2 maps (left = D1 white->darkgreen, right = D2 white->purple)
    cmap_d1 = mcolors.LinearSegmentedColormap.from_list("w_d1", ["#FFFFFF", "#1B7837"])
    cmap_d2 = mcolors.LinearSegmentedColormap.from_list("w_d2", ["#FFFFFF", "#762A83"])
    x0, x1, y0, y1 = ROI2_BOUNDS
    img_d1 = make_roi_grid(obs_hd["x"].to_numpy(), obs_hd["y"].to_numpy(), np.log1p(obs_hd["D1_gene_score"].to_numpy()), ROI2_BOUNDS)
    img_d2 = make_roi_grid(obs_hd["x"].to_numpy(), obs_hd["y"].to_numpy(), np.log1p(obs_hd["D2_gene_score"].to_numpy()), ROI2_BOUNDS)

    ax_r2_d1 = fig.add_axes([0.722, 0.088, 0.128, 0.190])
    ax_r2_d2 = fig.add_axes([0.858, 0.088, 0.128, 0.190])

    n_d1_arrows = 0
    n_d2_arrows = 0
    for ax_r, img_r, cm_r, vmax_r, mode_d in [
        (ax_r2_d1, img_d1, cmap_d1, 0.045, "D1"),
        (ax_r2_d2, img_d2, cmap_d2, 0.075, "D2"),
    ]:
        ax_r.imshow(img_r, origin="lower", extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
                    cmap=cm_r, vmin=0.0, vmax=vmax_r, interpolation="nearest")
        for cx, cy, _ in roi2_reg:
            ax_r.add_patch(patches.Circle((cx, cy), radius=2.4, fill=False, edgecolor="#888888", lw=0.95, zorder=3))
            d1_v, d2_v = _local_d1d2(cx, cy)
            if mode_d == "D1" and (d1_v > 0.008 and d1_v >= d2_v * 0.45):
                ax_r.plot(cx - 2.6, cy - 1.2, marker=">", color="#1B7837", markersize=5.2, zorder=5)
                n_d1_arrows += 1
            elif mode_d == "D2" and (d2_v > 0.015 and d2_v > d1_v * 1.5):
                ax_r.plot(cx - 2.6, cy - 1.2, marker=">", color="#762A83", markersize=5.2, zorder=5)
                n_d2_arrows += 1
        for cx, cy, _ in roi2_derep:
            ax_r.add_patch(patches.Circle((cx, cy), radius=2.6, fill=False, edgecolor="black", lw=2.0, zorder=4))
            d1_v, d2_v = _local_d1d2(cx, cy)
            if mode_d == "D1" and d1_v > d2_v:
                ax_r.plot(cx + 2.6, cy - 2.0, marker="<", color="#1B7837", markersize=5.8, zorder=6)
                n_d1_arrows += 1
            elif mode_d == "D2" and d2_v >= d1_v:
                ax_r.plot(cx - 2.8, cy - 1.6, marker=">", color="#762A83", markersize=5.8, zorder=6)
                n_d2_arrows += 1
        ax_r.set_xlim(x0 - 0.5, x1 + 0.5); ax_r.set_ylim(y0 - 0.5, y1 + 0.5)
        ax_r.set_xticks([]); ax_r.set_yticks([])
        for sp in ax_r.spines.values():
            sp.set_linewidth(1.0)

    # 100 um scale bar beneath right ROI2 panel (12.5/50 = 25% of panel width)
    fig.patches.append(patches.Rectangle((0.916, 0.064), 0.032, 0.010, transform=fig.transFigure, facecolor="black", edgecolor="none"))
    fig.text(0.953, 0.069, "100 µm", ha="left", va="center", fontsize=8.2, color="black")

    fig.savefig(out_dir / "fig7a.png", dpi=300)
    fig.savefig(out_dir / "fig7a.pdf", dpi=300)
    plt.close(fig)

    # Extract key PCF points for target verification
    def _g_at(arr, r_target):
        idx = int(np.argmin(np.abs(pcf["r_um"] - r_target)))
        return round(float(arr[idx]), 3)

    check_rs = [0.0, 16.0, 50.0, 100.0, 150.0, 200.0, 300.0]
    g_hox_check = [_g_at(pcf["g_hox"], r_t) for r_t in check_rs]
    pcf_hox_monotone = bool(all(g_hox_check[i] > g_hox_check[i + 1] for i in range(len(g_hox_check) - 1)))

    n_pn_hox_high = int((obs_pn["HOX_gene_score"].to_numpy() > 0.03).sum())
    metrics = {
        "pn_rctd_n_spots": rctd_pn["n_spots"],
        "hd_rctd_n_spots": rctd_hd["n_spots"],
        "rctd_n_ref_classes": rctd_pn["n_ref_classes"],
        "pn_rctd_sigma": round(float(rctd_pn["sigma"]), 2),
        "hd_rctd_sigma": round(float(rctd_hd["sigma"]), 2),
        "pn_rctd_msn_pct": rctd_pn["pct6"]["MSN"],
        "pn_rctd_oligo_pct": rctd_pn["pct6"]["Oligo"],
        "pn_rctd_astro_pct": rctd_pn["pct6"]["Astrocyte"],
        "pn_rctd_int_pct": rctd_pn["pct6"]["Int"],
        "hd_rctd_msn_pct": rctd_hd["pct6"]["MSN"],
        "hd_rctd_oligo_pct": rctd_hd["pct6"]["Oligo"],
        "hd_rctd_astro_pct": rctd_hd["pct6"]["Astrocyte"],
        "hd_rctd_int_pct": rctd_hd["pct6"]["Int"],
        "hd_msn_fold_depletion": round(rctd_pn["pct6"]["MSN"] / max(rctd_hd["pct6"]["MSN"], 1e-6), 2),
        "n_pn_hox_high_bins": n_pn_hox_high,
        "n_hd_roi6_derep_clusters": int(len(hd_roi_circles[0])),
        "n_hd_roi2_derep_clusters": int(len(hd_roi_circles[1])),
        "n_hd_roi3_derep_clusters": int(len(hd_roi_circles[2])),
        "pcf_n_tiles_all": pcf["n_tiles_all"],
        "pcf_n_tiles_hox": pcf["n_tiles_hox"],
        "pcf_n_tiles_other_msn": pcf["n_tiles_other"],
        "pcf_hox_g_at_16um": _g_at(pcf["g_hox"], 16.0),
        "pcf_hox_g_at_50um": _g_at(pcf["g_hox"], 50.0),
        "pcf_hox_g_at_100um": _g_at(pcf["g_hox"], 100.0),
        "pcf_hox_g_at_150um": _g_at(pcf["g_hox"], 150.0),
        "pcf_hox_g_at_200um": _g_at(pcf["g_hox"], 200.0),
        "pcf_hox_g_at_300um": _g_at(pcf["g_hox"], 300.0),
        "pcf_hox_monotone_decreasing": pcf_hox_monotone,
        "pcf_other_g_at_16um": _g_at(pcf["g_other"], 16.0),
        "pcf_other_g_at_100um": _g_at(pcf["g_other"], 100.0),
        "pcf_other_g_at_16um_convolution": _g_at(pcf["g_other_convolution"], 16.0),
        "pcf_hox_to_other_ratio_at_16um": round(_g_at(pcf["g_hox"], 16.0) / max(_g_at(pcf["g_other"], 16.0), 1e-6), 2),
        "pcf_hox_exceeds_null_p95_at_16um": bool(_g_at(pcf["g_hox"], 16.0) > _g_at(pcf["null_p95"], 16.0)),
        "snrna_nac_d1_bias_mean": round(reg_stats["HD_NAc"]["d1_mean"], 4),
        "snrna_nac_d1_bias_sd": round(reg_stats["HD_NAc"]["d1_sd"], 4),
        "snrna_cd_d1_bias_mean": round(reg_stats["HD_Cd"]["d1_mean"], 4),
        "snrna_cd_d1_bias_sd": round(reg_stats["HD_Cd"]["d1_sd"], 4),
        "n_roi2_reg_msn_circles": int(len(roi2_reg)),
        "n_roi2_d1_arrowheads": int(n_d1_arrows),
        "n_roi2_d2_arrowheads": int(n_d2_arrows),
        "roi2_has_both_d1_and_d2_derep_msns": bool(
            len(roi2_derep) == 2
            and (
                (_local_d1d2(*roi2_derep[0][:2])[0] > _local_d1d2(*roi2_derep[0][:2])[1])
                != (_local_d1d2(*roi2_derep[1][:2])[0] > _local_d1d2(*roi2_derep[1][:2])[1])
            )
        ),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7a",
        panel="Figure 7A(i-iv)",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_track3b_utils.py", THIS_DIR / "_rds_reader.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7a.png", "fig7a.pdf"],
    )


if __name__ == "__main__":
    main()
