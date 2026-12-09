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
"""Reproduce Figure 2A(ii) (Visium HD spatial validation of D1 and D2 outlier MSNs in PN caudate)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _track3b_utils import (
    cluster_points,
    compute_spatial_score,
    get_env_paths,
    greedy_peak_nms,
    load_data_s3_markers,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    make_roi_grid,
    write_outputs,
)

D1O_ROI = (285, 335, 255, 305)  # PN D1o MSN (50 x 50 bins = 400 x 400 um)
D2O_ROI = (275, 325, 190, 240)  # PN D2o MSN (50 x 50 bins = 400 x 400 um)


def detect_outlier_and_msn_circles(
    obs: pd.DataFrame,
    bounds: tuple[int, int, int, int],
    outlier_col: str,
    outlier_thresh: float = 0.045,
    msn_thresh: float = 0.05,
) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, int]]]:
    x0, x1, y0, y1 = bounds
    sub = obs[(obs["x"] >= x0) & (obs["x"] <= x1) & (obs["y"] >= y0) & (obs["y"] <= y1)]
    out_df = sub[(sub["MSN_gene_score"] > 0.05) & (sub[outlier_col] > outlier_thresh)]
    raw_out = cluster_points(
        out_df[["x", "y"]].to_numpy(dtype=np.float64),
        radius=3.5,
        weights=out_df[outlier_col].to_numpy(dtype=np.float64),
    )
    # Keep strongest outlier soma(s) with >= 2 pixels (or top peak if single)
    strong_out = [c for c in raw_out if c[2] >= 2]
    if not strong_out and raw_out:
        strong_out = [max(raw_out, key=lambda c: c[2])]
    # Select the highest-scoring outlier soma inside the ROI
    if len(strong_out) > 1:
        def _peak_score(c):
            d = np.hypot(sub["x"].to_numpy() - c[0], sub["y"].to_numpy() - c[1])
            return float(sub.loc[d <= 3.5, outlier_col].max())
        strong_out = [max(strong_out, key=_peak_score)]

    reg_df = sub[sub["MSN_gene_score"] >= msn_thresh]
    reg_circles = greedy_peak_nms(
        reg_df[["x", "y"]].to_numpy(dtype=np.float64),
        reg_df["MSN_gene_score"].to_numpy(dtype=np.float64),
        centroid_radius=2.0,
        suppress_radius=3.5,
        min_px=2,
        exclude_centers=strong_out,
        exclude_dist=4.2,
    )
    return strong_out, reg_circles


def render_outlier_roi(
    ax,
    obs: pd.DataFrame,
    vals: np.ndarray,
    bounds: tuple[int, int, int, int],
    outlier_circles: list[tuple[float, float, int]],
    reg_circles: list[tuple[float, float, int]],
    title: str,
    show_scale_label: bool = False,
):
    x0, x1, y0, y1 = bounds
    img = make_roi_grid(obs["x"].to_numpy(), obs["y"].to_numpy(), vals, bounds=bounds)
    im = ax.imshow(
        img,
        origin="lower",
        extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
        cmap="magma_r",
        vmin=0.0,
        vmax=0.20,
        interpolation="nearest",
    )
    for cx, cy, _ in reg_circles:
        ax.add_patch(patches.Circle((cx, cy), radius=2.3, fill=False, edgecolor="#888888", lw=0.95, zorder=3))
    for cx, cy, _ in outlier_circles:
        ax.add_patch(patches.Circle((cx, cy), radius=2.6, fill=False, edgecolor="black", lw=2.0, zorder=4))

    # 100 um scale bar = 12.5 Visium HD 8-um bins at bottom right
    sb_x0 = x1 - 14.5
    sb_y0 = y0 + 2.5
    ax.add_patch(patches.Rectangle((sb_x0, sb_y0), 12.5, 1.8, facecolor="black", edgecolor="none", zorder=5))
    if show_scale_label:
        ax.text(sb_x0 + 6.25, sb_y0 + 3.0, "100 µm", ha="center", va="bottom", fontsize=8.8, color="black", zorder=5)

    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y0 - 0.5, y1 + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)
    ax.set_title(title, fontsize=10.0, pad=5, color="black")
    return im


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    s3_d1o = load_data_s3_markers(data_dir / "1-s2.0-S0092867426009335-mmc4.xlsx", "D1 outlier MSN DEGs", 2.0, 0.05)
    s3_d2o = load_data_s3_markers(data_dir / "1-s2.0-S0092867426009335-mmc4.xlsx", "D2 outlier MSN DEGs", 2.0, 0.05)

    X_pn, obs_pn, var_pn = load_visium_hd_h5ad(data_dir / "GSM9848653_BG_14_008um.h5ad")
    obs_pn["MSN_gene_score"], n_msn_var = compute_spatial_score(X_pn, var_pn, gene_sets["MSN_gene_score"])
    # Full Data S3 marker-set denominator (unmapped GRCh38-2020->2024-A symbols treated as 0)
    obs_pn["D1o_s3_full_score"], n_d1o_s3_var = compute_spatial_score(
        X_pn, var_pn, s3_d1o, denom_override=len(s3_d1o)
    )
    obs_pn["D2o_s3_full_score"], n_d2o_s3_var = compute_spatial_score(
        X_pn, var_pn, s3_d2o, denom_override=len(s3_d2o)
    )
    # Sensitivity scores: found-only denominator and score_gene_sets.xlsx (log2FC > 1)
    d1o_found, _ = compute_spatial_score(X_pn, var_pn, s3_d1o)
    d2o_found, _ = compute_spatial_score(X_pn, var_pn, s3_d2o)
    d1o_gs, _ = compute_spatial_score(X_pn, var_pn, gene_sets["D1o_gene_score"])
    d2o_gs, _ = compute_spatial_score(X_pn, var_pn, gene_sets["D2o_gene_score"])

    # Primary pie chart: exact unmodified cutoffs (MSN > 0.05, D1o > 0.02, D2o > 0.02, show_both=FALSE)
    m_msn = obs_pn["MSN_gene_score"].to_numpy() > 0.05
    a_s3 = obs_pn["D1o_s3_full_score"].to_numpy()[m_msn] > 0.02
    b_s3 = obs_pn["D2o_s3_full_score"].to_numpy()[m_msn] > 0.02
    n_d1o_only = int((a_s3 & ~b_s3).sum())
    n_d2o_only = int((b_s3 & ~a_s3).sum())
    n_both_s3 = int((a_s3 & b_s3).sum())
    n_neither = int((~a_s3 & ~b_s3).sum())
    denom_nb = n_d1o_only + n_d2o_only + n_neither
    pct_d1o = 100.0 * n_d1o_only / denom_nb
    pct_d2o = 100.0 * n_d2o_only / denom_nb
    pct_neither = 100.0 * n_neither / denom_nb

    # Sensitivity 1: Data S3 found-only denominator at cutoff > 0.03
    a_f = d1o_found[m_msn] > 0.03
    b_f = d2o_found[m_msn] > 0.03
    denom_f = int((a_f & ~b_f).sum() + (b_f & ~a_f).sum() + (~a_f & ~b_f).sum())
    pct_d1o_found003 = 100.0 * int((a_f & ~b_f).sum()) / denom_f
    pct_d2o_found003 = 100.0 * int((b_f & ~a_f).sum()) / denom_f

    # Sensitivity 2: score_gene_sets.xlsx (log2FC > 1) at cutoff > 0.02
    a_gs = d1o_gs[m_msn] > 0.02
    b_gs = d2o_gs[m_msn] > 0.02
    denom_gs = int((a_gs & ~b_gs).sum() + (b_gs & ~a_gs).sum() + (~a_gs & ~b_gs).sum())
    pct_d1o_gs = 100.0 * int((a_gs & ~b_gs).sum()) / denom_gs
    pct_d2o_gs = 100.0 * int((b_gs & ~a_gs).sum()) / denom_gs

    pie_df = pd.DataFrame([
        {"category": "D1 outlier", "bins": n_d1o_only, "pct_show_both_false": round(pct_d1o, 2)},
        {"category": "D2 outlier", "bins": n_d2o_only, "pct_show_both_false": round(pct_d2o, 2)},
        {"category": "neither", "bins": n_neither, "pct_show_both_false": round(pct_neither, 2)},
    ])
    pie_df.to_csv(out_dir / "fig2aii_pie_proportions.csv", index=False)

    d1o_circles, d1o_reg = detect_outlier_and_msn_circles(
        obs_pn, D1O_ROI, "D1o_s3_full_score", outlier_thresh=0.045, msn_thresh=0.05
    )
    d2o_circles, d2o_reg = detect_outlier_and_msn_circles(
        obs_pn, D2O_ROI, "D2o_s3_full_score", outlier_thresh=0.040, msn_thresh=0.05
    )

    # Render Figure 2A(ii) matching fig2aii-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.8})
    fig = plt.figure(figsize=(3.55, 8.9), dpi=300, facecolor="white")

    # Dashed rounded border matching published panel box
    border = patches.FancyBboxPatch(
        (0.03, 0.015), 0.94, 0.97,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        transform=fig.transFigure,
        facecolor="none", edgecolor="#222222", linewidth=1.2, linestyle=(0, (4, 3)),
    )
    fig.patches.append(border)

    fig.text(0.50, 0.942, "(ii) Spatial\ntranscriptomics\nvalidation", ha="center", va="center",
             fontsize=12.5, fontweight="normal", linespacing=1.12, color="black")

    # Top-left: PN Caudate Visium HD tissue footprint with ROI markers
    ax_foot = fig.add_axes([0.09, 0.748, 0.37, 0.140])
    foot_grid = np.zeros((838 // 4 + 1, 838 // 4 + 1), dtype=np.float32)
    foot_grid[obs_pn["y"].to_numpy() // 4, obs_pn["x"].to_numpy() // 4] = 1.0
    ax_foot.imshow(foot_grid, origin="lower", extent=[0, 838, 0, 838], cmap="Blues", vmin=0, vmax=1.8, interpolation="nearest")
    ax_foot.add_patch(patches.Rectangle((D1O_ROI[0], D1O_ROI[2]), 50, 50, fill=False, edgecolor="#009E73", lw=1.1))
    ax_foot.add_patch(patches.Rectangle((D2O_ROI[0], D2O_ROI[2]), 50, 50, fill=False, edgecolor="#CC79A7", lw=1.1))
    ax_foot.set_xticks([]); ax_foot.set_yticks([])
    for sp in ax_foot.spines.values():
        sp.set_edgecolor("#CCCCCC"); sp.set_linewidth(0.7)
    fig.text(0.275, 0.736, "Capture area mask\nVisium HD (n=1)", ha="center", va="top", fontsize=7.6, color="#222222", linespacing=1.12)

    # Top-right: Pie chart + legend
    ax_pie = fig.add_axes([0.52, 0.762, 0.40, 0.140])
    wedges, _ = ax_pie.pie(
        [pct_d1o, pct_d2o, pct_neither],
        colors=["#009E73", "#CC79A7", "#CCCCCC"],
        startangle=90,
        counterclock=True,
        wedgeprops={"edgecolor": "white", "linewidth": 0.3},
    )
    ax_pie.set_aspect("equal")

    # Pie legend directly beneath pie chart with generous gap above D1 outlier ROI title
    leg_items = [("#009E73", "D1 outlier"), ("#CC79A7", "D2 outlier"), ("#CCCCCC", "neither")]
    for k, (col, lbl) in enumerate(leg_items):
        yy = 0.742 - k * 0.023
        fig.patches.append(
            patches.Rectangle((0.52, yy - 0.006), 0.055, 0.015, transform=fig.transFigure,
                              facecolor=col, edgecolor="#333333", linewidth=0.7)
        )
        txt_col = col if col != "#CCCCCC" else "#555555"
        fig.text(0.59, yy + 0.001, lbl, ha="left", va="center", fontsize=9.2, color=txt_col, fontweight="normal")

    # Middle: D1 outlier gene score ROI
    ax_d1 = fig.add_axes([0.13, 0.378, 0.74, 0.252])
    im1 = render_outlier_roi(
        ax_d1, obs_pn, np.log1p(obs_pn["D1o_s3_full_score"].to_numpy()),
        D1O_ROI, d1o_circles, d1o_reg, title="D1 outlier gene score", show_scale_label=False,
    )

    # Lower: D2 outlier gene score ROI
    ax_d2 = fig.add_axes([0.13, 0.095, 0.74, 0.252])
    render_outlier_roi(
        ax_d2, obs_pn, np.log1p(obs_pn["D2o_s3_full_score"].to_numpy()),
        D2O_ROI, d2o_circles, d2o_reg, title="D2 outlier gene score", show_scale_label=True,
    )

    # Bottom colorbar: log exp. 0 .. 0.2
    ax_cb = fig.add_axes([0.24, 0.044, 0.52, 0.024])
    cb = fig.colorbar(im1, cax=ax_cb, orientation="horizontal")
    cb.set_ticks([])
    cb.outline.set_linewidth(0.6)
    fig.text(0.50, 0.072, "log exp.", ha="center", va="bottom", fontsize=9.0, color="black")
    fig.text(0.22, 0.056, "0", ha="right", va="center", fontsize=9.0, color="black")
    fig.text(0.78, 0.056, "0.2", ha="left", va="center", fontsize=9.0, color="black")

    fig.savefig(out_dir / "fig2aii.png", dpi=300)
    fig.savefig(out_dir / "fig2aii.pdf", dpi=300)
    plt.close(fig)

    d1_peak = d1o_circles[0] if d1o_circles else (0.0, 0.0, 0)
    d2_peak = d2o_circles[0] if d2o_circles else (0.0, 0.0, 0)
    metrics = {
        "n_pn_filtered_bins": int(len(obs_pn)),
        "n_msn_gated_bins": int(m_msn.sum()),
        "n_d1o_markers_s3_lfc2": int(len(s3_d1o)),
        "n_d2o_markers_s3_lfc2": int(len(s3_d2o)),
        "n_d1o_markers_in_pn_var": int(n_d1o_s3_var),
        "n_d2o_markers_in_pn_var": int(n_d2o_s3_var),
        "pie_d1o_pct": round(pct_d1o, 2),
        "pie_d2o_pct": round(pct_d2o, 2),
        "pie_neither_pct": round(pct_neither, 2),
        "pie_both_excluded_bins": int(n_both_s3),
        "pie_d1o_pct_found_denom_cutoff003": round(pct_d1o_found003, 2),
        "pie_d2o_pct_found_denom_cutoff003": round(pct_d2o_found003, 2),
        "pie_d1o_pct_score_xlsx_lfc1_cutoff002": round(pct_d1o_gs, 2),
        "pie_d2o_pct_score_xlsx_lfc1_cutoff002": round(pct_d2o_gs, 2),
        "d1o_roi_circle_x": round(d1_peak[0], 1),
        "d1o_roi_circle_y": round(d1_peak[1], 1),
        "d2o_roi_circle_x": round(d2_peak[0], 1),
        "d2o_roi_circle_y": round(d2_peak[1], 1),
        "n_d1o_roi_reg_msn_circles": int(len(d1o_reg)),
        "n_d2o_roi_reg_msn_circles": int(len(d2o_reg)),
        "d1o_peak_inside_expected_coord": bool(np.hypot(d1_peak[0] - 311.0, d1_peak[1] - 276.0) <= 3.0),
        "d2o_peak_inside_expected_coord": bool(np.hypot(d2_peak[0] - 307.0, d2_peak[1] - 213.0) <= 3.0),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig2aii",
        panel="Figure 2A(ii)",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_track3b_utils.py", THIS_DIR / "_rds_reader.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig2aii.png", "fig2aii.pdf"],
    )


if __name__ == "__main__":
    main()
