#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 2C: Fractional composition of 12 major cell classes across 6 MERFISH+ sections."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASS_STACK_ORDER = [
    "OPC-Oligo",
    "Astro-Epen",
    "CN LGE GABA",
    "Vascular",
    "Immune",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "CN CGE GABA",
    "F M Glut",
    "CN GABA-Glut",
    "M Dopa",
]

LEGEND_LEFT = ["M Dopa", "F M Glut", "F M GABA", "OPC-Oligo", "Vascular", "Astro-Epen"]
LEGEND_RIGHT = ["CN GABA-Glut", "CN CGE GABA", "Cx GABA", "CN MGE GABA", "CN LGE GABA", "Immune"]


def slug(s: str) -> str:
    return (
        s.lower()
        .replace("#", "d")
        .replace(", ", "_")
        .replace(" ", "_")
        .replace("-", "_")
    )


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    counts_by_bar: dict[str, pd.Series] = {}
    all_counts = pd.Series(0, index=CLASS_STACK_ORDER, dtype=np.int64)
    total_cells = 0

    for s in tc.MERFISH_SAMPLES:
        d = tc.load_merfish_obs(data_dir, str(s["key"]), ["Class"])
        vc = pd.Series(d["Class"]).value_counts().reindex(CLASS_STACK_ORDER, fill_value=0)
        counts_by_bar[str(s["label"])] = vc
        all_counts += vc
        total_cells += int(vc.sum())

    bar_labels = ["ALL"] + [str(s["label"]) for s in tc.MERFISH_SAMPLES]
    pct_df = pd.DataFrame(index=CLASS_STACK_ORDER, columns=bar_labels, dtype=np.float64)
    pct_df["ALL"] = 100.0 * all_counts / all_counts.sum()
    for s in tc.MERFISH_SAMPLES:
        lbl = str(s["label"])
        vc = counts_by_bar[lbl]
        pct_df[lbl] = 100.0 * vc / vc.sum()

    pct_df.to_csv(out_dir / "fig2c_major_class_proportions.csv")

    fig = plt.figure(figsize=(4.4, 7.6), dpi=300, facecolor="white")
    ax_leg = fig.add_axes([0.05, 0.56, 0.90, 0.36])
    ax_leg.set_xlim(0, 10)
    ax_leg.set_ylim(0, 7.2)
    ax_leg.axis("off")
    ax_leg.text(5.0, 6.7, "Major cell classes", ha="center", va="center", fontsize=15)

    for col_i, items in enumerate([LEGEND_LEFT, LEGEND_RIGHT]):
        x0 = 0.2 if col_i == 0 else 4.7
        for row_i, cls in enumerate(items):
            y0 = 5.4 - row_i * 0.92
            ax_leg.add_patch(patches.Rectangle((x0, y0 - 0.28), 0.72, 0.56, color=tc.CLASS_CMAP[cls]))
            ax_leg.text(x0 + 0.95, y0, cls, ha="left", va="center", fontsize=11.5)

    ax = fig.add_axes([0.24, 0.16, 0.68, 0.37])
    x = np.arange(len(bar_labels))
    bottom = np.zeros(len(bar_labels), dtype=np.float64)
    for cls in CLASS_STACK_ORDER:
        vals = pct_df.loc[cls, bar_labels].to_numpy(dtype=np.float64)
        ax.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLASS_CMAP[cls], edgecolor="none")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, rotation=90, fontsize=11)
    ax.set_ylabel("Percent (%)", fontsize=12)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    tc.save_figure(out_dir, "fig2c", fig)

    metrics: dict[str, object] = {
        "n_major_classes": len(CLASS_STACK_ORDER),
        "n_sections": len(tc.MERFISH_SAMPLES),
        "total_cells": total_cells,
    }
    for bar in bar_labels:
        bs = slug(bar)
        for cls in CLASS_STACK_ORDER:
            metrics[f"pct_{bs}_{slug(cls)}"] = round(float(pct_df.loc[cls, bar]), 3)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
