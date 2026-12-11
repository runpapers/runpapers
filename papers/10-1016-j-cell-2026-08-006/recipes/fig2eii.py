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
#   "scikit-learn>=1.4",
#   "umap-learn>=0.5.5",
#   "pynndescent>=0.5.11",
# ]
# ///
"""Reproduce Figure 2E(ii): Human snRNA-seq CHAT interneuron GNRH1/ADCYAP1 UMAPs paired with Visium HD spatial transcriptomics in PN human caudate (Linville et al., Cell 2026)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _chat_subcluster import compute_chat_subcluster_umap
from _track3b_utils import (
    cluster_points,
    compute_spatial_score,
    get_env_paths,
    get_spatial_gene_log1p,
    load_data_s3_markers,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    make_roi_grid,
    write_outputs,
)

CHAT_ROI1 = (375, 475, 300, 400)  # 100 x 100 bins = 800 x 800 um
CHAT_ROI2 = (210, 310, 150, 250)  # 100 x 100 bins = 800 x 800 um


def detect_chat_circles(
    obs: pd.DataFrame,
    adcy: np.ndarray,
    gnrh: np.ndarray,
    bounds: tuple[int, int, int, int],
    require_neuropeptide: bool = False,
) -> list[tuple[float, float, int]]:
    x0, x1, y0, y1 = bounds
    m = (
        (obs["x"].to_numpy() >= x0)
        & (obs["x"].to_numpy() <= x1)
        & (obs["y"].to_numpy() <= y1)
        & (obs["y"].to_numpy() >= y0)
        & (obs["CHAT_s3_score"].to_numpy() > 0.05)
    )
    xy = obs.loc[m, ["x", "y"]].to_numpy(dtype=np.float64)
    wt = obs.loc[m, "CHAT_s3_score"].to_numpy(dtype=np.float64)
    raw = cluster_points(xy, radius=5.0, weights=wt)
    out = []
    for cx, cy, n_px in raw:
        if n_px < 3:
            continue
        if require_neuropeptide:
            d = np.hypot(obs["x"].to_numpy() - cx, obs["y"].to_numpy() - cy)
            near = d <= 4.5
            if float(adcy[near].max()) <= 0.6 and float(gnrh[near].max()) <= 0.6:
                continue
        out.append((cx, cy, n_px))
    out.sort(key=lambda c: c[0])
    return out


def _pie_stats(mask: np.ndarray, adcy: np.ndarray, gnrh: np.ndarray) -> dict:
    n = int(mask.sum())
    a = adcy[mask] > 0.6
    g = gnrh[mask] > 0.6
    return {
        "n": n,
        "adcy_only": int((a & ~g).sum()),
        "gnrh_only": int((g & ~a).sum()),
        "both": int((a & g).sum()),
        "neither": int((~a & ~g).sum()),
        "pct_adcy": round(100.0 * float((a & ~g).sum()) / max(n, 1), 2),
        "pct_gnrh": round(100.0 * float((g & ~a).sum()) / max(n, 1), 2),
        "pct_both": round(100.0 * float((a & g).sum()) / max(n, 1), 2),
        "pct_neither": round(100.0 * float((~a & ~g).sum()) / max(n, 1), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = get_env_paths()

    # 1. Human snRNA-seq CHAT interneuron subcluster UMAP (identical geometry to fig2ei.py)
    chat_sn = compute_chat_subcluster_umap(
        data_dir / "Atlas_otherneurons.rds",
        genes=["GNRH1", "ADCYAP1"],
        seed=seed,
    )
    chat_xy = chat_sn["xy"]
    sn_gnrh = chat_sn["gene_data"]["GNRH1"]
    sn_adcy = chat_sn["gene_data"]["ADCYAP1"]
    sn_stats = chat_sn["stats"]

    # 2. Visium HD PN caudate spatial analysis (retained verbatim from v0.1.0)
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    s3_chat = load_data_s3_markers(data_dir / "1-s2.0-S0092867426009335-mmc4.xlsx", "CHAT int. DEGs", 2.0, 0.05)

    X_pn, obs_pn, var_pn = load_visium_hd_h5ad(data_dir / "GSM9848653_BG_14_008um.h5ad")
    obs_pn["CHAT_s3_score"], n_chat_s3_var = compute_spatial_score(X_pn, var_pn, s3_chat)
    chat_gs, n_chat_gs_var = compute_spatial_score(X_pn, var_pn, gene_sets["CHAT_gene_score"])
    adcy = get_spatial_gene_log1p(X_pn, var_pn, "ADCYAP1")
    gnrh = get_spatial_gene_log1p(X_pn, var_pn, "GNRH1")

    pie_s3 = _pie_stats(obs_pn["CHAT_s3_score"].to_numpy() > 0.05, adcy, gnrh)
    pie_gs08 = _pie_stats(chat_gs > 0.08, adcy, gnrh)
    pie_gs05 = _pie_stats(chat_gs > 0.05, adcy, gnrh)

    pie_df = pd.DataFrame([
        {"category": "ADCYAP1+", "bins": pie_s3["adcy_only"], "pct": pie_s3["pct_adcy"]},
        {"category": "both", "bins": pie_s3["both"], "pct": pie_s3["pct_both"]},
        {"category": "GNRH1+", "bins": pie_s3["gnrh_only"], "pct": pie_s3["pct_gnrh"]},
        {"category": "neither", "bins": pie_s3["neither"], "pct": pie_s3["pct_neither"]},
    ])
    pie_df.to_csv(out_dir / "fig2eii_pie_proportions.csv", index=False)

    roi1_circles = detect_chat_circles(obs_pn, adcy, gnrh, CHAT_ROI1, require_neuropeptide=False)
    roi2_circles = detect_chat_circles(obs_pn, adcy, gnrh, CHAT_ROI2, require_neuropeptide=True)

    # Render full Figure 2E(ii) matching fig2eii-published.png 1:1
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.8})
    fig = plt.figure(figsize=(7.2, 7.2), dpi=300, facecolor="white")

    fig.patches.append(
        patches.FancyBboxPatch(
            (0.018, 0.018), 0.964, 0.964,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            transform=fig.transFigure, facecolor="none", edgecolor="#222222",
            linewidth=1.15, linestyle=(0, (4, 3)),
        )
    )
    fig.text(
        0.50, 0.960,
        "(ii) Spatial transcriptomics validates heterogeneous\nexpression of neuropeptides:",
        ha="center", va="top", fontsize=11.6, linespacing=1.16,
    )

    # Top-left: TWO human snRNA-seq CHAT interneuron UMAP insets (GNRH1, ADCYAP1)
    umap_cmap = LinearSegmentedColormap.from_list("sn_expr", ["#dadada", "#fcbba1", "#ef3b2c", "#a50f15"])
    xlo, xhi = np.percentile(chat_xy[:, 0], [0.5, 99.5])
    ylo, yhi = np.percentile(chat_xy[:, 1], [0.5, 99.5])
    xpad = 0.08 * (xhi - xlo)
    ypad = 0.08 * (yhi - ylo)

    for k_i, (g_lbl, g_vec, left_x) in enumerate([
        ("GNRH1", sn_gnrh, 0.048),
        ("ADCYAP1", sn_adcy, 0.240),
    ]):
        ax_u = fig.add_axes([left_x, 0.625, 0.175, 0.200])
        ord_i = np.argsort(g_vec)
        vmax_g = float(np.percentile(g_vec[g_vec > 0], 96)) if (g_vec > 0).any() else 1.0
        ax_u.scatter(
            chat_xy[ord_i, 0], chat_xy[ord_i, 1],
            c=np.clip(g_vec[ord_i], 0.0, vmax_g),
            cmap=umap_cmap, vmin=0.0, vmax=max(vmax_g, 0.5),
            s=3.4, alpha=0.92, edgecolors="none", rasterized=True,
        )
        ax_u.set_xlim(xlo - xpad, xhi + xpad)
        ax_u.set_ylim(ylo - ypad, yhi + ypad)
        ax_u.set_aspect("equal", adjustable="box")
        ax_u.axis("off")
        ax_u.set_title(f"${g_lbl}$", fontsize=10.2, pad=3, color="#111111")

    # Top-middle: PN caudate Visium HD capture area footprint
    ax_foot = fig.add_axes([0.455, 0.675, 0.140, 0.145])
    foot_grid = np.zeros((838 // 4 + 1, 838 // 4 + 1), dtype=np.float32)
    foot_grid[obs_pn["y"].to_numpy() // 4, obs_pn["x"].to_numpy() // 4] = 1.0
    ax_foot.imshow(foot_grid, origin="lower", extent=[0, 838, 0, 838], cmap="Blues", vmin=0, vmax=1.8, interpolation="nearest")
    ax_foot.set_xticks([]); ax_foot.set_yticks([])
    for sp in ax_foot.spines.values():
        sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
    fig.text(0.525, 0.662, "Visium HD\n(n=1)", ha="center", va="top", fontsize=8.3, color="#222222", linespacing=1.12)

    # Top-right: Whole-slice CHAT gene score overview with dashed ROI1 & ROI2 boxes
    ax_ov = fig.add_axes([0.635, 0.600, 0.290, 0.242])
    ov_grid = np.zeros((838 // 2 + 1, 838 // 2 + 1), dtype=np.float32)
    gx = obs_pn["x"].to_numpy() // 2
    gy = obs_pn["y"].to_numpy() // 2
    chat_log = np.log1p(obs_pn["CHAT_s3_score"].to_numpy())
    np.maximum.at(ov_grid, (gy, gx), chat_log)
    ax_ov.imshow(ov_grid, origin="lower", extent=[0, 838, 0, 838], cmap="magma_r", vmin=0.0, vmax=0.18, interpolation="nearest")
    ax_ov.add_patch(patches.Rectangle((CHAT_ROI1[0], CHAT_ROI1[2]), 100, 100, fill=False, edgecolor="black", lw=1.1, ls="--"))
    ax_ov.add_patch(patches.Rectangle((CHAT_ROI2[0], CHAT_ROI2[2]), 100, 100, fill=False, edgecolor="black", lw=1.1, ls="--"))
    ax_ov.add_patch(patches.Rectangle((555, 35), 250, 26, facecolor="black", edgecolor="none", zorder=5))
    ax_ov.text(680, 76, "2 mm", ha="center", va="bottom", fontsize=8.4, color="black", zorder=5)
    ax_ov.set_xticks([]); ax_ov.set_yticks([])
    for sp in ax_ov.spines.values():
        sp.set_linewidth(1.05)
    ax_ov.set_title("CHAT gene score (431 markers)", fontsize=9.4, pad=5)

    # Clean zoom connector lines from overview ROI2 down to zoomed ROI grid
    fig.add_artist(plt.Line2D([0.708, 0.285], [0.642, 0.548], transform=fig.transFigure, color="#777777", lw=0.75))
    fig.add_artist(plt.Line2D([0.742, 0.942], [0.642, 0.548], transform=fig.transFigure, color="#777777", lw=0.75))

    # Left: Pie chart & legend
    ax_pie = fig.add_axes([0.045, 0.305, 0.205, 0.200])
    ax_pie.pie(
        [pie_s3["pct_adcy"], pie_s3["pct_both"], pie_s3["pct_gnrh"], pie_s3["pct_neither"]],
        colors=["#D7191C", "#636363", "#2B7BBA", "#CCCCCC"],
        startangle=90,
        counterclock=True,
        wedgeprops={"edgecolor": "white", "linewidth": 0.75},
    )
    ax_pie.set_aspect("equal")

    leg_rows = [
        ("#D7191C", "ADCYAP1+", True),
        ("#2B7BBA", "GNRH1+", True),
        ("#636363", "both", False),
        ("#CCCCCC", "neither", False),
    ]
    for k, (col, lbl, ital) in enumerate(leg_rows):
        yy = 0.270 - k * 0.032
        fig.patches.append(
            patches.Rectangle((0.068, yy - 0.008), 0.025, 0.019, transform=fig.transFigure,
                              facecolor=col, edgecolor="#333333", linewidth=0.65)
        )
        tcol = col if col != "#CCCCCC" else "#666666"
        fig.text(0.104, yy + 0.001, lbl, ha="left", va="center", fontsize=9.5,
                 color=tcol, style=("italic" if ital else "normal"))

    # 2 x 3 zoomed ROI grid (ROI1 top, ROI2 bottom; CHAT gene score, ADCYAP1, GNRH1)
    gs_roi = fig.add_gridspec(2, 3, left=0.285, right=0.942, bottom=0.125, top=0.515, wspace=0.06, hspace=0.09)
    col_specs = [
        ("CHAT gene score", chat_log, 0.0, 0.20, False),
        ("ADCYAP1", adcy, 0.0, 2.5, True),
        ("GNRH1", gnrh, 0.0, 2.5, True),
    ]
    row_specs = [
        ("ROI1", CHAT_ROI1, roi1_circles),
        ("ROI2", CHAT_ROI2, roi2_circles),
    ]

    im_gene_ref = None
    for r_i, (r_lbl, bounds, circs) in enumerate(row_specs):
        x0, x1, y0, y1 = bounds
        for c_i, (c_lbl, vec, vmin, vmax, ital) in enumerate(col_specs):
            ax = fig.add_subplot(gs_roi[r_i, c_i])
            img = make_roi_grid(obs_pn["x"].to_numpy(), obs_pn["y"].to_numpy(), vec, bounds=bounds)
            im = ax.imshow(
                img,
                origin="lower",
                extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
                cmap="magma_r",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if c_i == 2:
                im_gene_ref = im
            for cx, cy, _ in circs:
                ax.add_patch(patches.Circle((cx, cy), radius=6.2, fill=False, edgecolor="black", lw=1.55, zorder=4))
            ax.set_xlim(x0 - 0.5, x1 + 0.5)
            ax.set_ylim(y0 - 0.5, y1 + 0.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.05)
            if r_i == 0:
                ax.set_title(c_lbl, fontsize=9.8, style=("italic" if ital else "normal"), pad=5)
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontsize=9.8, labelpad=5)
            if r_i == 1 and c_i == 2:
                ax.add_patch(patches.Rectangle((x1 - 34.0, y0 + 5.0), 25.0, 3.8, facecolor="black", edgecolor="none", zorder=5))
                ax.text(x1 - 21.5, y0 + 11.2, "200 µm", ha="center", va="bottom", fontsize=8.2, color="black", zorder=5)

    # Bottom colorbar for zoomed ROIs: log exp. 0 .. 2.5
    ax_cb2 = fig.add_axes([0.505, 0.056, 0.220, 0.026])
    cb2 = fig.colorbar(im_gene_ref, cax=ax_cb2, orientation="horizontal")
    cb2.set_ticks([])
    cb2.outline.set_linewidth(0.65)
    fig.text(0.491, 0.069, "log exp.   0", ha="right", va="center", fontsize=9.0)
    fig.text(0.737, 0.069, "2.5", ha="left", va="center", fontsize=9.0)

    fig.savefig(out_dir / "fig2eii.png", dpi=300)
    fig.savefig(out_dir / "fig2eii.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "n_chat_markers_s3_lfc2": int(len(s3_chat)),
        "n_chat_markers_vs_printed_479": int(len(s3_chat)),
        "n_chat_markers_in_pn_var": int(n_chat_s3_var),
        "n_chat_markers_score_xlsx_lfc1": int(len(gene_sets["CHAT_gene_score"])),
        "n_chat_markers_score_xlsx_in_pn_var": int(n_chat_gs_var),
        "n_chat_gated_bins_gt_005": pie_s3["n"],
        "pie_adcyap1_only_pct": pie_s3["pct_adcy"],
        "pie_gnrh1_only_pct": pie_s3["pct_gnrh"],
        "pie_both_pct": pie_s3["pct_both"],
        "pie_neither_pct": pie_s3["pct_neither"],
        "pie_score_xlsx_gt008_n": pie_gs08["n"],
        "pie_score_xlsx_gt008_adcy_pct": pie_gs08["pct_adcy"],
        "pie_score_xlsx_gt008_gnrh_pct": pie_gs08["pct_gnrh"],
        "pie_score_xlsx_gt008_both_pct": pie_gs08["pct_both"],
        "pie_score_xlsx_gt008_neither_pct": pie_gs08["pct_neither"],
        "pie_score_xlsx_gt005_n": pie_gs05["n"],
        "n_roi1_chat_circles": int(len(roi1_circles)),
        "n_roi2_chat_neuropep_circles": int(len(roi2_circles)),
        "roi1_gnrh1_circle_present": bool(any(np.hypot(c[0] - 402.5, c[1] - 339.5) <= 4.0 for c in roi1_circles)),
        "roi1_adcyap1_circle_present": bool(any(np.hypot(c[0] - 427.0, c[1] - 366.5) <= 4.0 for c in roi1_circles)),
        "roi2_adcyap1_circle_present": bool(any(np.hypot(c[0] - 240.0, c[1] - 200.5) <= 4.0 for c in roi2_circles)),
        "roi2_gnrh1_circle_present": bool(any(np.hypot(c[0] - 284.0, c[1] - 196.0) <= 4.0 for c in roi2_circles)),
        "snrna_chat_total_nuclei": sn_stats["n_chat_total"],
        "snrna_chat_gnrh1_pos_pct": sn_stats["gnrh1_pos_pct"],
        "snrna_chat_adcyap1_pos_pct": sn_stats["adcyap1_pos_pct"],
        "snrna_chat_both_pos_pct": sn_stats["both_pos_pct"],
        "snrna_chat_adcyap1_drd2_pct": sn_stats["adcyap1_drd2_pct"],
        "snrna_chat_adcyap1_pth2r_pct": sn_stats["adcyap1_pth2r_pct"],
        "snrna_chat_gnrh1_gt_25pct": bool(sn_stats["gnrh1_pos_pct"] > 25.0),
        "snrna_chat_adcyap1_gt_15pct": bool(sn_stats["adcyap1_pos_pct"] > 15.0),
        "snrna_adcyap1_enriched_in_chat_drd2": bool(sn_stats["adcyap1_drd2_pct"] > sn_stats["adcyap1_pth2r_pct"]),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig2eii",
        panel="Figure 2E(ii)",
        script_path=Path(__file__).resolve(),
        helper_paths=[
            THIS_DIR / "_track3b_utils.py",
            THIS_DIR / "_rds_reader.py",
            THIS_DIR / "_chat_subcluster.py",
        ],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig2eii.png", "fig2eii.pdf"],
    )


if __name__ == "__main__":
    main()
