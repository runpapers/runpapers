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
"""Reproduce Figure S5B: Spatial maps of cortical neuronal subtypes in anterior and posterior slices."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import load_wt_obs_and_raw_lognorm, render_s5_spatial_grid

ROW_SPECS_S5B = [
    [("Cortex L2/3 IT", "Cortex L2/3 IT", "#d62728"), ("Cortex L4/5 IT", "Cortex L4/5 IT", "#1f77b4")],
    [("Cortex L5 IT", "Cortex L5 IT", "#2ca02c"), ("Cortex L6 IT", "Cortex L6 IT", "#9467bd")],
    [("Cortex L5 ET", "Cortex L5 ET", "#d62728"), ("Cortex L5 NP", "Cortex L5 NP", "#1f77b4"), ("Cortex L6 CT", "Cortex L6 CT", "#2ca02c"), ("Cortex 6b", "Cortex 6b", "#9467bd")],
    [("Cortex L2/3 RSP", "Cortex L2/3 RSP", "#d62728"), ("Cortex L4 RSP", "Cortex L4 RSP", "#1f77b4")],
    [("Inhibitory_Lamp5", "Inhibitory_Lamp5", "#d62728"), ("Inhibitory_Pvalb", "Inhibitory_Pvalb", "#1f77b4"), ("Inhibitory_Sst", "Inhibitory_Sst", "#2ca02c"), ("Inhibitory_Vip", "Inhibitory_Vip", "#9467bd")],
]

MARKER_CHECK = [
    ("Cortex L2/3 IT", "Cux2"),
    ("Cortex L6 CT", "Foxp2"),
    ("Inhibitory_Pvalb", "Pvalb"),
    ("Inhibitory_Sst", "Sst"),
    ("Inhibitory_Vip", "Vip"),
    ("Inhibitory_Lamp5", "Lamp5"),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    markers = [g for _, g in MARKER_CHECK]
    obs, X_ln, _ = load_wt_obs_and_raw_lognorm(data_path(data_dir, "wt_h5ad"), markers)
    counts = render_s5_spatial_grid(obs, ROW_SPECS_S5B, out_dir / "figs5b.png", anterior_sample=1, posterior_sample=4)

    lbl = obs["cell_label"].values
    marker_enr = {}
    for j, (ct, g) in enumerate(MARKER_CHECK):
        in_m = float(X_ln[lbl == ct, j].mean())
        out_m = float(X_ln[lbl != ct, j].mean())
        marker_enr[f"{ct}_{g}_ratio"] = round(in_m / max(out_m, 1e-6), 2)

    all_sub = [raw for row in ROW_SPECS_S5B for raw, _, _ in row]
    metrics = {
        "recipe": "figs5b",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "anterior_sample": 1,
        "posterior_sample": 4,
        "n_cortical_subtypes": len(all_sub),
        "n_rows": len(ROW_SPECS_S5B),
        "all_6_raw_markers_enriched_gt_3x": all(v > 3.0 for v in marker_enr.values()),
        "raw_marker_enrichment": marker_enr,
        "counts_by_subtype": counts,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
