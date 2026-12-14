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
"""Reproduce Figure S7C: Medium-resolution (>=100 transcripts) posterior Hotspot spatial modules P-I-1..P-U-2."""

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
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import (
    POSTERIOR_S7C_COLS,
    build_ccf_coarse_slice,
    compute_module_scores_bernoulli,
    draw_ccf_contours_um,
    rasterize_posterior_ccf_grid,
    run_posterior_denovo_and_s3_hotspot,
)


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

    ms5 = (hs["sample_arr"] == 5)
    xy5 = hs["spatial_um"][ms5]
    scores = compute_module_scores_bernoulli(
        hs["X"][ms5],
        hs["bin_totals"][ms5],
        xy5,
        hs["s3_fine_to_cols"],
        k=36,
    )

    ccf_sl = build_ccf_coarse_slice(data_dir / "annotation_25.nrrd", data_path(data_dir, "structure_graph"), ap_idx=307)

    n_cols = len(POSTERIOR_S7C_COLS)
    n_rows = max(len(col) for col in POSTERIOR_S7C_COLS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.6, 8.6), dpi=300, facecolor="white")
    fig.suptitle("Resolution: >= 100 transcripts per module", fontsize=13.0, fontweight="medium", y=0.985, color="#111111")

    for ci, children in enumerate(POSTERIOR_S7C_COLS):
        for ri in range(n_rows):
            ax = axes[ri, ci]
            if ri >= len(children):
                ax.axis("off")
                continue
            fname = children[ri]
            sc = scores[fname]
            img, ext_um, xlim_um, ylim_um = rasterize_posterior_ccf_grid(
                xy5, sc, ccf_sl, ml_min=228, pad=6, smooth_sigma=1.1, upsample=3
            )
            vals = img[np.isfinite(img)]
            vmin = float(np.percentile(vals, 10))
            vmax = float(np.percentile(vals, 99.0))
            if vmax <= vmin:
                vmax = vmin + 1.0
            ax.set_facecolor("white")
            ax.imshow(
                img,
                cmap="plasma",
                vmin=vmin,
                vmax=vmax,
                extent=ext_um,
                origin="upper",
                interpolation="nearest",
                zorder=2,
            )
            draw_ccf_contours_um(ax, ccf_sl, color="#7fd8ff", lw=0.38, smooth_sigma=0.75, ml_min=228, zorder=6)
            ax.set_xlim(*xlim_um)
            ax.set_ylim(*ylim_um)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(fname, fontsize=8.8, fontweight="medium", loc="left", pad=2.5, color="#111111")

    plt.subplots_adjust(left=0.015, right=0.988, top=0.925, bottom=0.015, wspace=0.09, hspace=0.16)
    fig.savefig(out_dir / "figs7c.png", dpi=300, facecolor="white")
    plt.close(fig)

    all_fines = [fn for col in POSTERIOR_S7C_COLS for fn in col]
    summary_rows = [
        {
            "fine_module": fn,
            "parent_coarse": fn.rsplit("-", 1)[0],
            "n_transcripts": int(len(hs["s3_fine_to_cols"][fn])),
            "n_isoforms": int(sum(str(hs["var_names"][c]).startswith("ENSMUST") for c in hs["s3_fine_to_cols"][fn])),
        }
        for fn in all_fines
    ]
    pd.DataFrame(summary_rows).to_csv(out_dir / "figs7c_fine_modules.csv", index=False)

    metrics = {
        "recipe": "figs7c",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "denovo_from_raw_counts": True,
        "posterior_sample_plotted": 5,
        "ccf_ap_index": 307,
        "n_fine_modules_ge100": hs["n_denovo_fine"],
        "n_s3_fine_modules": len(all_fines),
        "n_parent_columns": n_cols,
        "max_column_depth": n_rows,
        **hs["concordance"],
        "fine_module_sizes": {r["fine_module"]: r["n_transcripts"] for r in summary_rows},
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
