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
"""Reproduce Figure S6B: Pdyn-Oprk1 anterior spatial colocalization map and 24x24 interaction dot plot."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_supp_denovo import CELL_LABEL_TO_LR24, LR_CELLTYPE_ORDER_24, run_s6_lr_panel


def main() -> None:
    run_s6_lr_panel(
        ligand="Pdyn",
        receptor="Oprk1",
        recipe_name="figs6b",
        celltype_order=LR_CELLTYPE_ORDER_24,
        label_map=CELL_LABEL_TO_LR24,
        n_neuronal=13,
        spatial_vmax=50.0,
        spatial_ticks=[0, 10, 20, 30, 40, 50],
        size_legend_vals=[0.1, 0.3, 0.5],
        size_legend_labels=["0.1", "0.3", "0.5"],
        size_cap=None,
        expr_vmin=3.2,
        expr_vmax=7.5,
        expr_ticks=[4, 5, 6, 7],
        anterior_sample=2,
        spatial_dot_s=2.6,
        size_power=1.0,
        size_max=145.0,
    )


if __name__ == "__main__":
    main()
