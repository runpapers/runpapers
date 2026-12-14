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
"""Reproduce Figure S7B: Low-resolution (>=300 transcripts) posterior Hotspot spatial modules P-I..P-X + P-U."""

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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import (
    POSTERIOR_COARSE_COLORS,
    POSTERIOR_S7B_COARSE_ORDER,
    build_ccf_coarse_slice,
    compute_module_scores_bernoulli,
    draw_ccf_contours_um,
    rasterize_posterior_ccf_grid,
    run_posterior_denovo_and_s3_hotspot,
)

COARSE_CMAPS_POST: dict[str, LinearSegmentedColormap] = {
    "P-I":    LinearSegmentedColormap.from_list("p1", ["#ffffff", "#9ecae1", "#1f77b4"]),
    "P-II":   LinearSegmentedColormap.from_list("p2", ["#ffffff", "#fdae6b", "#e66101"]),
    "P-III":  LinearSegmentedColormap.from_list("p3", ["#ffffff", "#74c476", "#238b45"]),
    "P-IV":   LinearSegmentedColormap.from_list("p4", ["#ffffff", "#fb6a4a", "#cb181d"]),
    "P-V":    LinearSegmentedColormap.from_list("p5", ["#ffffff", "#bcbddc", "#756bb1"]),
    "P-VI":   LinearSegmentedColormap.from_list("p6", ["#ffffff", "#c49c94", "#6d291d"]),
    "P-VII":  LinearSegmentedColormap.from_list("p7", ["#ffffff", "#f768a1", "#c51b8a"]),
    "P-VIII": LinearSegmentedColormap.from_list("p8", ["#ffffff", "#bdbdbd", "#525252"]),
    "P-IX":   LinearSegmentedColormap.from_list("p9", ["#ffffff", "#e5e572", "#a6a600"]),
    "P-X":    LinearSegmentedColormap.from_list("p10", ["#ffffff", "#7fd8e6", "#0097a7"]),
}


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
        return_s3_rep_matrices=False,
    )

    # Compute Bernoulli module scores directly from Sample 5 raw counts for canonical P-I..P-X
    ms5 = (hs["sample_arr"] == 5)
    xy5 = hs["spatial_um"][ms5]
    score_targets = {m: hs["s3_coarse_to_cols"][m] for m in POSTERIOR_S7B_COARSE_ORDER if m != "P-U"}
    scores = compute_module_scores_bernoulli(
        hs["X"][ms5],
        hs["bin_totals"][ms5],
        xy5,
        score_targets,
        k=36,
    )

    ccf_sl = build_ccf_coarse_slice(data_dir / "annotation_25.nrrd", data_path(data_dir, "structure_graph"), ap_idx=307)

    # Compute consistent posterior AP=307 bounding box from a dummy call for P-U empty outline
    _, _, xlim_um, ylim_um = rasterize_posterior_ccf_grid(xy5, np.zeros(len(xy5)), ccf_sl, ml_min=228, pad=6, smooth_sigma=1.2, upsample=3)

    n_mods = len(POSTERIOR_S7B_COARSE_ORDER)
    fig, axes = plt.subplots(1, n_mods, figsize=(14.4, 2.35), dpi=300, facecolor="white")
    fig.suptitle("Resolution: >= 300 transcripts per module", fontsize=12.5, fontweight="medium", y=0.96, color="#111111")

    for i, mname in enumerate(POSTERIOR_S7B_COARSE_ORDER):
        ax = axes[i]
        ax.set_facecolor("white")
        if mname != "P-U":
            sc = scores[mname]
            img, ext_um, xlim_um, ylim_um = rasterize_posterior_ccf_grid(
                xy5, sc, ccf_sl, ml_min=228, pad=6, smooth_sigma=1.2, upsample=3
            )
            vals = img[np.isfinite(img)]
            vmin = float(np.percentile(vals, 25))
            vmax = float(np.percentile(vals, 99.0))
            if vmax <= vmin:
                vmax = vmin + 1.0
            ax.imshow(
                img,
                cmap=COARSE_CMAPS_POST[mname],
                vmin=vmin,
                vmax=vmax,
                extent=ext_um,
                origin="upper",
                interpolation="nearest",
                zorder=2,
            )
        draw_ccf_contours_um(ax, ccf_sl, color="#222222", lw=0.45, smooth_sigma=0.75, ml_min=228, zorder=6)
        ax.set_xlim(*xlim_um)
        ax.set_ylim(*ylim_um)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(mname, fontsize=9.2, fontweight="medium", loc="left", pad=3, color="#111111")

    plt.subplots_adjust(left=0.015, right=0.988, top=0.77, bottom=0.02, wspace=0.08)
    fig.savefig(out_dir / "figs7b.png", dpi=300, facecolor="white")
    plt.close(fig)

    summary_rows = []
    for mn in POSTERIOR_S7B_COARSE_ORDER:
        cols = hs["s3_coarse_to_cols"][mn]
        summary_rows.append(
            {
                "module": mn,
                "n_transcripts": int(len(cols)),
                "n_isoforms": int(sum(str(hs["var_names"][c]).startswith("ENSMUST") for c in cols)),
                "s5_score_p95": round(float(np.percentile(scores[mn], 95)), 4) if mn in scores else 0.0,
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "figs7b_coarse_modules.csv", index=False)

    metrics = {
        "recipe": "figs7b",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "denovo_from_raw_counts": True,
        "posterior_sample_plotted": 5,
        "ccf_ap_index": 307,
        "n_low_res_modules_incl_pu": n_mods,
        "n_coarse_modules_ge300": hs["n_denovo_coarse"],
        "n_s3_coarse_modules": 10,
        "n_common_fdr_lt_0p01": int(len(hs["common_idx"])),
        **hs["concordance"],
        "coarse_module_sizes": {r["module"]: r["n_transcripts"] for r in summary_rows},
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
