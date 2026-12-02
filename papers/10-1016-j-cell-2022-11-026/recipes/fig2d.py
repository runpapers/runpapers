# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2D of Joung, Ma, Tay et al. (Cell 2023): NMF gene program UMAP enrichment strip.

Visualizes single-cell enrichment weights of six highlighted NMF gene programs (5, 29, 23, 9, 27, 4)
across all 671,453 TF Atlas cells on the UMAP embedding.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PROGRAMS_2D = [
    (5, "5: heart, limb, and\nmuscle dev.", "prog5_diff_enrichment_ratio"),
    (29, "29: connective tissue dev.", "prog29_diff_enrichment_ratio"),
    (23, "23: chondrocyte and\ncartilage dev.", "prog23_diff_enrichment_ratio"),
    (9, "9: Wnt signaling", "prog9_diff_enrichment_ratio"),
    (27, "27: synapse and cell\njunction", "prog27_diff_enrichment_ratio"),
    (4, "4: metal ion response", "prog4_diff_enrichment_ratio"),
]


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"
    prog_ids = [p[0] for p in PROGRAMS_2D]

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)
        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            louvain = adata.obs["louvain"].astype(str).to_numpy()
            umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
            nmf_sub = np.asarray(adata.obsm["NMF"][:, prog_ids], dtype=np.float32)
        finally:
            adata.file.close()

    n_cells = int(len(louvain))
    diff_mask = np.isin(louvain, ["6", "7", "8"])
    stem_mask = ~diff_mask

    red_cmap = LinearSegmentedColormap.from_list(
        "paper_reds", ["#fff7f3", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
    )

    fig = plt.figure(figsize=(15.8, 3.35), dpi=200)
    gs = fig.add_gridspec(1, 6, wspace=0.06, left=0.02, right=0.905, top=0.78, bottom=0.05)

    rng = np.random.default_rng(42)
    shuffle_idx = rng.permutation(n_cells)

    metrics: dict[str, object] = {
        "n_cells": n_cells,
        "n_programs_plotted": len(PROGRAMS_2D),
    }
    program_stats = {}

    for col_i, (pid, title, metric_key) in enumerate(PROGRAMS_2D):
        vals = nmf_sub[:, col_i].astype(np.float64)
        diff_mean = float(vals[diff_mask].mean())
        stem_mean = float(vals[stem_mask].mean())
        ratio = diff_mean / max(stem_mean, 1e-12)
        metrics[metric_key] = round(ratio, 4)
        program_stats[str(pid)] = {
            "diff_mean": round(diff_mean, 6),
            "stem_mean": round(stem_mean, 6),
            "diff_vs_stem_ratio": round(ratio, 4),
            "p99": round(float(np.percentile(vals, 99)), 6),
        }

        ax = fig.add_subplot(gs[0, col_i])
        vmax = float(np.percentile(vals, 99.7))
        if vmax <= 0:
            vmax = float(vals.max()) or 1.0
        ax.scatter(
            umap[shuffle_idx, 0],
            umap[shuffle_idx, 1],
            c=vals[shuffle_idx],
            cmap=red_cmap,
            vmin=0.0,
            vmax=vmax,
            s=0.14,
            alpha=0.85,
            edgecolors="none",
            rasterized=True,
        )
        ax.set_title(title, fontsize=9.8, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_i == 0:
            ax.text(-0.04, 1.24, "D", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    cax = fig.add_axes([0.935, 0.12, 0.014, 0.62])
    sm = matplotlib.cm.ScalarMappable(cmap=red_cmap, norm=matplotlib.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=9.5, length=0)
    cb.set_label("gene program weight", fontsize=10, labelpad=4)
    cb.ax.yaxis.set_label_position("left")

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics["program_stats"] = program_stats
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
