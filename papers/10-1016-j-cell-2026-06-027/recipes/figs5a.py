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
"""Reproduce Figure S5A: Spatial maps of non-neuronal cell classes in anterior and posterior slices."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics
from _trackb_supp_denovo import load_wt_obs_and_raw_lognorm, render_s5_spatial_grid

ROW_SPECS_S5A = [
    [("Astrocytes", "Astrocytes", "#d62728")],
    [("Microglia", "Microglia", "#d62728")],
    [("Oligodendrocytes", "Oligodendrocytes", "#d62728"), ("OPCs", "OPCs", "#1f77b4"), ("NFOLs", "NFOLs", "#2ca02c")],
    [("Ependymal", "Ependymal", "#d62728"), ("Choroid Plexus", "Choroid Plexus", "#1f77b4"), ("VLMCs", "VLMCs", "#2ca02c")],
    [("Endothelial", "Endothelial", "#d62728"), ("SMCs", "SMCs", "#1f77b4"), ("Pericytes", "Pericytes", "#2ca02c")],
]

MARKER_CHECK = [
    ("Astrocytes", "Gja1"),
    ("Microglia", "Ctss"),
    ("Oligodendrocytes", "Sox10"),
    ("Endothelial", "Flt1"),
    ("SMCs", "Acta2"),
    ("Choroid Plexus", "Kcnj13"),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    markers = [g for _, g in MARKER_CHECK]
    obs, X_ln, _ = load_wt_obs_and_raw_lognorm(data_path(data_dir, "wt_h5ad"), markers)
    counts = render_s5_spatial_grid(
        obs, ROW_SPECS_S5A, out_dir / "figs5a.png", anterior_sample=1, posterior_sample=4, fg_s=0.42, fg_alpha=0.88
    )

    # Verify de novo raw-count marker enrichment in each mapped non-neuronal class
    lbl = obs["cell_label"].values
    marker_enr = {}
    for j, (ct, g) in enumerate(MARKER_CHECK):
        in_m = float(X_ln[lbl == ct, j].mean())
        out_m = float(X_ln[lbl != ct, j].mean())
        marker_enr[f"{ct}_{g}_ratio"] = round(in_m / max(out_m, 1e-6), 2)

    all_non_neu = [raw for row in ROW_SPECS_S5A for raw, _, _ in row]
    metrics = {
        "recipe": "figs5a",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "anterior_sample": 1,
        "posterior_sample": 4,
        "n_non_neuronal_classes": len(all_non_neu),
        "n_rows": len(ROW_SPECS_S5A),
        "n_astrocytes_anterior": counts["Astrocytes"]["anterior"],
        "n_astrocytes_posterior": counts["Astrocytes"]["posterior"],
        "n_choroid_plexus_posterior": counts["Choroid Plexus"]["posterior"],
        "all_6_raw_markers_enriched_gt_3x": all(v > 3.0 for v in marker_enr.values()),
        "raw_marker_enrichment": marker_enr,
        "counts_by_class": counts,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
