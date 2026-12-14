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
"""Reproduce Figure S6A: Pdgfb-Pdgfrb anterior spatial colocalization map and 22x22 interaction dot plot."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import CELL_LABEL_TO_LR22, LR_CELLTYPE_ORDER
from _trackb_supp_denovo import run_s6_lr_panel


def main() -> None:
    run_s6_lr_panel(
        ligand="Pdgfb",
        receptor="Pdgfrb",
        recipe_name="figs6a",
        celltype_order=LR_CELLTYPE_ORDER,
        label_map=CELL_LABEL_TO_LR22,
        n_neuronal=11,
        spatial_vmax=10.0,
        spatial_ticks=[0, 2, 4, 6, 8, 10],
        size_legend_vals=[0.001, 0.10, 0.30],
        size_legend_labels=["0.001", "0.10", "capped = 0.3"],
        size_cap=0.30,
        expr_vmin=2.8,
        expr_vmax=7.2,
        expr_ticks=[4, 6],
        anterior_sample=2,
        spatial_dot_s=2.6,
        size_power=0.68,
        size_max=175.0,
        cap_edgecolor="#1f77b4",
        cap_lw=1.5,
    )


if __name__ == "__main__":
    main()
