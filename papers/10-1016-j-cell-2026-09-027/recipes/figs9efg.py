#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "scikit-learn>=1.4",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S9E-G: Spatial distribution of STR_Astro-1 + SDS (S9E),
Vascular_Astro/Ventricle_Astro + ABI3BP (S9F), and ImAstro + DOCK8 (S9G) across all 6 sections.

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figs9bcd import build_six_section_astro_maps, render_three_panel_box
from _track2_common import get_dirs, write_metrics

# Note: Zenodo obs['Astro_subtype'] literally stores 'Vascular_Astro' for the Ventricle_Astro
# cluster, which is why published Figure S9F prints 'Vascular_Astro' as its panel header.
PANEL_SPECS = [
    ("E", "STR_Astro-1", "STR_Astro-1", "SDS"),
    ("F", "Vascular_Astro", "Vascular_Astro", "ABI3BP"),
    ("G", "ImAstro", "ImAstro", "DOCK8"),
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    genes = [g for _, _, _, g in PANEL_SPECS]
    xy_by_sec, st_by_sec, cnt_by_sec, expr_by_sec = build_six_section_astro_maps(data_dir, out_dir, genes)
    p_metrics = render_three_panel_box(PANEL_SPECS, xy_by_sec, st_by_sec, cnt_by_sec, expr_by_sec, out_dir / "figs9efg.png")
    write_metrics(
        out_dir,
        {
            "n_sections": 6,
            "panels": p_metrics,
            "s9f_source_label_in_zenodo": "Vascular_Astro",
            "s9f_canonical_text_label": "Ventricle_Astro",
            "projected_n_ap18_d1": int(len(st_by_sec["#1, AP18"])),
            "projected_n_ap34_d3": int(len(st_by_sec["#3, AP34"])),
        },
    )


if __name__ == "__main__":
    main()
