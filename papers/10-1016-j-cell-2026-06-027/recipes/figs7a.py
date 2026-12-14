#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure S7A: 3-replicate posterior Hotspot raw-count spatial correlation heatmaps (~33k transcripts)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import (
    POSTERIOR_COARSE_COLORS,
    POSTERIOR_FINE_COLORS,
    POSTERIOR_S7A_FINE_ORDER,
    run_posterior_denovo_and_s3_hotspot,
    seriate_posterior_blocks,
)

ROMAN_BLOCKS_S7A: list[tuple[str, str]] = [
    ("I", "P-I"),
    ("II", "P-II"),
    ("III", "P-III"),
    ("IV", "P-IV"),
    ("V", "P-V"),
    ("VI", "P-VI"),
    ("VIII", "P-VIII"),
    ("VII", "P-VII"),
    ("IX", "P-IX"),
    ("X", "P-X"),
]


def _block_downsample(mat: np.ndarray, out_n: int = 540) -> np.ndarray:
    n = mat.shape[0]
    edges = np.linspace(0, n, out_n + 1).astype(int)
    tmp = np.zeros((out_n, n), dtype=np.float32)
    for i in range(out_n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        tmp[i] = mat[a:b].mean(axis=0)
    out = np.zeros((out_n, out_n), dtype=np.float32)
    for j in range(out_n):
        a, b = edges[j], max(edges[j] + 1, edges[j + 1])
        out[:, j] = tmp[:, a:b].mean(axis=1)
    return out


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    hs = run_posterior_denovo_and_s3_hotspot(
        data_path(data_dir, "binned_iso"),
        data_path(data_dir, "mmc4"),
        samples=(5, 6, 7),
        k=36,
        fdr_thresh=0.01,
        min_coarse=300,
        min_fine=100,
        return_s3_rep_matrices=True,
    )

    s3_assigned = hs["s3_assigned"]
    rep_mats = hs["s3_rep_matrices"]
    C_avg_s3 = hs["C_avg_s3"]

    mods_arr = s3_assigned["module"].to_numpy()
    coarse_arr = s3_assigned["coarse"].to_numpy()
    perm = seriate_posterior_blocks(C_avg_s3, mods_arr, POSTERIOR_S7A_FINE_ORDER)
    mods_ord = mods_arr[perm]
    coarse_ord = coarse_arr[perm]

    # Build contiguous RGB strips for 300 (top) and 100 (bottom) module color bars
    strip_300 = np.array([to_rgb(POSTERIOR_COARSE_COLORS.get(c, "#ffffff")) for c in coarse_ord], dtype=np.float32)[None, :, :]
    strip_100 = np.array([to_rgb(POSTERIOR_FINE_COLORS.get(m, "#cccccc")) for m in mods_ord], dtype=np.float32)[None, :, :]
    combined_bar = np.vstack([np.repeat(strip_300, 12, axis=0), np.repeat(strip_100, 12, axis=0)])

    # Render 3 side-by-side square RdBu_r correlation heatmaps on [-8, +8] + bottom 300/100 bars
    fig = plt.figure(figsize=(13.2, 5.4), dpi=300, facecolor="white")
    gs_top = fig.add_gridspec(1, 3, left=0.03, right=0.98, top=0.91, bottom=0.25, wspace=0.09)

    vmin, vmax = -8.0, 8.0
    ax_rep2 = None
    ds0 = None
    for ri, (mat, title) in enumerate(zip(rep_mats, ["Replicate 1", "Replicate 2", "Replicate 3"])):
        ax = fig.add_subplot(gs_top[0, ri])
        if ri == 1:
            ax_rep2 = ax
        ds = _block_downsample(mat[np.ix_(perm, perm)], out_n=540)
        if ri == 0:
            ds0 = ds
        ax.imshow(ds, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
        ax.set_title(title, fontsize=12.0, fontweight="medium", pad=6, color="#111111")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.9)

    # Compact module bar directly beneath Replicate 2 (matching published Figure S7A)
    if ax_rep2 is not None:
        pos2 = ax_rep2.get_position()
        ax_mini = fig.add_axes([pos2.x0, pos2.y0 - 0.035, pos2.width, 0.024])
        ax_mini.imshow(combined_bar, aspect="auto", interpolation="nearest")
        ax_mini.set_xticks([])
        ax_mini.set_yticks([])
        for sp in ax_mini.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.75)

    # Full-width bottom zoomed dual module strip (300 top, 100 bottom) with Roman labels I..X
    ax_bar = fig.add_axes([0.048, 0.045, 0.928, 0.092])
    ax_bar.imshow(combined_bar, aspect="auto", interpolation="nearest")
    ax_bar.set_yticks([5.5, 17.5])
    ax_bar.set_yticklabels(["300", "100"], fontsize=9.2, fontweight="medium", color="#111111")
    ax_bar.tick_params(axis="y", length=0, pad=5)
    ax_bar.set_xticks([])
    for sp in ax_bar.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.9)

    n_tx = len(perm)
    for roman, cname in ROMAN_BLOCKS_S7A:
        idx_c = np.flatnonzero(coarse_ord == cname)
        if len(idx_c) > 0:
            mid = 0.5 * (float(idx_c[0]) + float(idx_c[-1]))
            ax_bar.text(mid, -2.5, roman, ha="center", va="bottom", fontsize=9.2, fontweight="medium", color="#111111")

    fig.savefig(out_dir / "figs7a.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Export ordered posterior module table
    pd.DataFrame(
        {
            "order": np.arange(n_tx, dtype=int),
            "transcript": s3_assigned["transcript"].to_numpy()[perm],
            "is_isoform": [str(t).startswith("ENSMUST") for t in s3_assigned["transcript"].to_numpy()[perm]],
            "coarse_module_300": coarse_ord,
            "fine_module_100": mods_ord,
        }
    ).to_csv(out_dir / "figs7a_posterior_modules.csv", index=False)

    # Quantify negative-tail fraction (C_z < -4.0) on off-diagonal upper triangle
    # plus Replicate 1 downsampled saturation fractions at +/- 6.8 (0.85 * vmax)
    triu_s3 = np.triu_indices(n_tx, k=1)
    frac_lt_m4_avg = float(np.mean(C_avg_s3[triu_s3] < -4.0))
    frac_lt_m4_s5 = float(np.mean(rep_mats[0][triu_s3] < -4.0))
    frac_lt_m4_s6 = float(np.mean(rep_mats[1][triu_s3] < -4.0))
    frac_lt_m4_s7 = float(np.mean(rep_mats[2][triu_s3] < -4.0))

    assert ds0 is not None
    idx_789 = np.flatnonzero(np.isin(coarse_ord, ["P-VIII", "P-VII", "P-IX"]))
    a7 = int(round(float(idx_789[0]) / float(n_tx) * 540.0))
    b7 = int(round(float(idx_789[-1] + 1) / float(n_tx) * 540.0))
    rep1_p789_dark_red_frac = round(float(np.mean(ds0[a7:b7, a7:b7] >= 6.8)), 4)
    rep1_all_dark_blue_frac = round(float(np.mean(ds0 <= -6.8)), 4)

    metrics = {
        "recipe": "figs7a",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "denovo_from_raw_counts": True,
        "n_replicates": 3,
        "n_common_fdr_lt_0p01": int(len(hs["common_idx"])),
        "n_common_isoforms_fdr_lt_0p01": int(sum(str(v).startswith("ENSMUST") for v in hs["common_names"])),
        "n_coarse_modules_ge300": hs["n_denovo_coarse"],
        "n_fine_modules_ge100": hs["n_denovo_fine"],
        "n_assigned_coarse": hs["n_denovo_assigned_coarse"],
        "n_assigned_fine": hs["n_denovo_assigned_fine"],
        "n_s3_assigned_plotted": int(n_tx),
        "heatmap_vmin": vmin,
        "heatmap_vmax": vmax,
        "frac_pairs_lt_minus4": round(frac_lt_m4_avg, 5),
        "frac_pairs_lt_minus4_s5": round(frac_lt_m4_s5, 5),
        "frac_pairs_lt_minus4_s6": round(frac_lt_m4_s6, 5),
        "frac_pairs_lt_minus4_s7": round(frac_lt_m4_s7, 5),
        "rep1_p789_dark_red_frac": rep1_p789_dark_red_frac,
        "rep1_all_dark_blue_frac": rep1_all_dark_blue_frac,
        **hs["rep_corrs"],
        **hs["concordance"],
        **hs["n_sig_per_sample"],
        "s3_coarse_module_sizes": {k: int(len(v)) for k, v in hs["s3_coarse_to_cols"].items() if len(v) > 0},
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
