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

Plots single-cell NMF gene program weights across the 671,453-cell TF Atlas UMAP for six
highlighted developmental and signaling programs (5, 29, 23, 9, 27, 4).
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
    (5, "5: heart, limb, and\nmuscle dev."),
    (29, "29: connective tissue dev."),
    (23, "23: chondrocyte and\ncartilage dev."),
    (9, "9: Wnt signaling"),
    (27, "27: synapse and cell\njunction"),
    (4, "4: metal ion response"),
]


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)
        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            louvain = adata.obs["louvain"].astype(str).to_numpy()
            umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
            nmf_sub = np.asarray(adata.obsm["NMF"][:, [p for p, _ in PROGRAMS_2D]], dtype=np.float32)
        finally:
            adata.file.close()

    n_cells = int(len(louvain))
    diff_mask = np.isin(louvain, ["6", "7", "8"])
    stem_mask = ~diff_mask

    ratios: dict[int, float] = {}
    for col_i, (pid, _) in enumerate(PROGRAMS_2D):
        vals = nmf_sub[:, col_i].astype(np.float64)
        ratios[pid] = float(vals[diff_mask].mean() / max(vals[stem_mask].mean(), 1e-12))

    # --- Plot 1 x 6 UMAP strip matching Figure 2D ---
    red_cmap = LinearSegmentedColormap.from_list(
        "nmf_reds", ["#fff7f3", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
    )
    rng = np.random.default_rng(42)
    shuffle_idx = rng.permutation(n_cells)

    fig = plt.figure(figsize=(15.4, 3.3), dpi=200)
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.14], wspace=0.08, left=0.02, right=0.92, top=0.77, bottom=0.06)

    for col_i, (pid, title) in enumerate(PROGRAMS_2D):
        ax = fig.add_subplot(gs[0, col_i])
        vals = nmf_sub[:, col_i]
        vmax = float(np.percentile(vals, 99.6))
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
        ax.set_title(title, fontsize=9.2, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        if col_i == 0:
            ax.text(-0.04, 1.24, "D", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    cax = fig.add_subplot(gs[0, 6])
    sm = matplotlib.cm.ScalarMappable(cmap=red_cmap, norm=matplotlib.colors.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["low", "high"])
    cb.set_label("gene program weight", fontsize=9.5, labelpad=10)
    cb.ax.yaxis.set_label_position("left")
    cb.ax.tick_params(labelsize=8.8, length=0)

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "n_cells": n_cells,
        "n_programs_plotted": len(PROGRAMS_2D),
        "prog5_enriched_in_diff": bool(ratios[5] > 1.5),
        "prog29_enriched_in_diff": bool(ratios[29] > 1.5),
        "prog23_enriched_in_diff": bool(ratios[23] > 1.5),
        "prog9_enriched_in_diff": bool(ratios[9] > 1.5),
        "prog27_enriched_in_diff": bool(ratios[27] > 1.5),
        "prog4_enriched_in_diff": bool(ratios[4] > 1.5),
        "prog5_diff_enrichment_ratio": round(ratios[5], 4),
        "prog29_diff_enrichment_ratio": round(ratios[29], 4),
        "prog23_diff_enrichment_ratio": round(ratios[23], 4),
        "prog9_diff_enrichment_ratio": round(ratios[9], 4),
        "prog27_diff_enrichment_ratio": round(ratios[27], 4),
        "prog4_diff_enrichment_ratio": round(ratios[4], 4),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
