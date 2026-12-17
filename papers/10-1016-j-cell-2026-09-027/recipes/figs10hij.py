#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S10H-J: Spatial distribution and 3 mm insets in #4, AP19 and #4, AP26
for BAM (S10H), B cell (S10I), and T cell (S10J).

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figs10defg import render_immune_spatial_rows
from _track2_common import get_dirs, write_metrics


def main() -> None:
    data_dir, out_dir = get_dirs()
    row_specs = [
        ("H", "BAM", "BAM", "#000075", 1.0, 4.2),
        ("I", "B cells", "B cell", "#59691F", 1.4, 5.2),
        ("J", "T cells", "T cell", "#835019", 1.4, 5.2),
    ]
    counts = render_immune_spatial_rows(row_specs, data_dir, out_dir / "figs10hij.png")
    bam_19 = counts["BAM"]["#4, AP19"]
    bc_26 = counts["B cell"]["#4, AP26"]
    tc_26 = counts["T cell"]["#4, AP26"]
    write_metrics(
        out_dir,
        {
            "cell_counts": counts,
            "n_subtypes_shown": 3,
            "bcell_and_bam_more_abundant_than_tcell": bool(bc_26 > tc_26 and bam_19 > tc_26 and tc_26 > 0),
        },
    )


if __name__ == "__main__":
    main()
