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
"""Reproduce Figure S5C: Spatial maps of non-cortical neuronal subtypes in anterior and posterior slices."""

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

ROW_SPECS_S5C = [
    [("Striatum_D1", "Striatum_D1", "#d62728"), ("Striatum_D2", "Striatum_D2", "#1f77b4"), ("Striatum_LSr", "Striatum_LSr", "#2ca02c"), ("Striatum_OT", "Striatum_OT", "#9467bd")],
    [("Hippocampus_CA1", "Hippocampus_CA1", "#d62728"), ("Hippocampus_CA2-CA3", "Hippocampus_CA2-CA3", "#1f77b4"), ("Hippocampus_DG", "Hippocampus_DG", "#2ca02c"), ("Hippocampus_IG", "Hippocampus_IG", "#9467bd")],
    [("Cortex Olfactory Areas", "Cortex Olfactory Areas", "#d62728"), ("Cortex Subplate & Amygdalar Areas", "Cortex Subplate & Amy", "#1f77b4")],
    [("Thalamus", "Thalamus", "#d62728"), ("Hypothalamus", "Hypothalamus", "#1f77b4"), ("Midbrain", "Midbrain", "#2ca02c")],
    [("Cholinergic_STR-HY", "Cholinergic_STR-HY", "#d62728"), ("Cholinergic_TH", "Cholinergic_TH", "#1f77b4")],
]

MARKER_CHECK = [
    ("Striatum_D1", "Drd1"),
    ("Striatum_D2", "Drd2"),
    ("Hippocampus_DG", "Prox1"),
    ("Thalamus", "Tcf7l2"),
    ("Cholinergic_STR-HY", "Chat"),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    markers = [g for _, g in MARKER_CHECK]
    obs, X_ln, _ = load_wt_obs_and_raw_lognorm(data_path(data_dir, "wt_h5ad"), markers)
    counts = render_s5_spatial_grid(obs, ROW_SPECS_S5C, out_dir / "figs5c.png", anterior_sample=1, posterior_sample=4)

    lbl = obs["cell_label"].values
    marker_enr = {}
    for j, (ct, g) in enumerate(MARKER_CHECK):
        in_m = float(X_ln[lbl == ct, j].mean())
        out_m = float(X_ln[lbl != ct, j].mean())
        marker_enr[f"{ct}_{g}_ratio"] = round(in_m / max(out_m, 1e-6), 2)

    all_sub = [raw for row in ROW_SPECS_S5C for raw, _, _ in row]
    metrics = {
        "recipe": "figs5c",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "anterior_sample": 1,
        "posterior_sample": 4,
        "n_non_cortical_subtypes": len(all_sub),
        "n_rows": len(ROW_SPECS_S5C),
        "all_5_raw_markers_enriched_gt_3x": all(v > 3.0 for v in marker_enr.values()),
        "raw_marker_enrichment": marker_enr,
        "counts_by_subtype": counts,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
