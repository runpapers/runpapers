#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.9,<4",
# ]
# ///
"""Reproduce Figure 5D: Distribution of targeted isoforms per gene across the ~4,000-gene isoform library."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, read_xlsx_sheet, write_metrics


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    rows = read_xlsx_sheet(data_path(data_dir, "mmc2"), "ISO_Codebook_3")
    gene_counts: Counter[str] = Counter()
    n_targeted = 0
    n_blanks = 0
    n_unnamed = 0
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        eid = str(r[0]).strip()
        if eid.startswith("Blank"):
            n_blanks += 1
            continue
        if eid.startswith("ENSMUST"):
            n_targeted += 1
            gname = str(r[2] or "").strip() if len(r) > 2 else ""
            if gname:
                gene_counts[gname] += 1
            else:
                n_unnamed += 1

    dist = Counter(gene_counts.values())
    xs = list(range(1, 10))
    heights = [dist.get(k, 0) for k in xs]

    pd.DataFrame({"isoforms_per_gene": xs, "n_genes": heights}).to_csv(out_dir / "fig5d_isoforms_per_gene.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.5, 3.2), dpi=300)
    ax.bar(xs, heights, width=1.0, color="#a4ccf0", edgecolor="#222222", linewidth=0.8)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3000)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([0, 1000, 2000, 3000])
    ax.tick_params(labelsize=11, length=5, width=0.9)
    ax.set_xlabel("isoforms per gene", fontsize=13.5, labelpad=4)
    ax.set_ylabel("number of genes", fontsize=13.5, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5d.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "fig5d",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_targeted_isoforms": n_targeted,
        "n_blanks_excluded": n_blanks,
        "n_unnamed_isoforms_excluded": n_unnamed,
        "n_unique_genes": int(len(gene_counts)),
        "genes_with_1_isoform": dist.get(1, 0),
        "genes_with_2_isoforms": dist.get(2, 0),
        "genes_with_3_isoforms": dist.get(3, 0),
        "genes_with_4_isoforms": dist.get(4, 0),
        "genes_with_5_isoforms": dist.get(5, 0),
        "max_isoforms_per_gene": max(gene_counts.values()),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
