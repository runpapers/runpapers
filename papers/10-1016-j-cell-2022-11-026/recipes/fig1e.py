# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1E of Joung, Ma, Tay et al. (Cell 2023): Pseudotime-regulated genes heatmap.

Performs exact vectorized OLS linear regression (equivalent to scipy.stats.linregress) of raw UMI
counts against diffusion pseudotime across all 671,453 cells and 37,528 genes, selects the top
1,000 significantly upregulated and top 1,000 significantly downregulated genes (FDR < 0.05), and
renders a smoothened z-scored expression heatmap ordered along diffusion pseudotime.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p[order] * n / ranks)[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_gz = data_dir / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz"
    labeled_up = ["FBN2", "SLIT2", "PRTG", "TTN", "FN1", "CHODL", "FGF13", "SOX5", "NLGN1"]
    labeled_dn = ["SOX2", "NCL", "HMGA1", "PODXL", "L1TD1", "POU5F1", "PTMA", "NPM1", "LIN28A", "CD24"]

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample_raw.h5ad"
        decompress_gz(raw_gz, tmp_h5)

        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            dpt = adata.obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
            n_counts = adata.obs["n_counts"].to_numpy(dtype=np.float64)
            genes = np.array(list(map(str, adata.var_names)))
        finally:
            adata.file.close()

        n_obs = len(dpt)
        n_vars = len(genes)
        x_mean = float(dpt.mean())
        dx = dpt - x_mean
        sxx = float(np.dot(dx, dx))

        # Pass 1: exact vectorized OLS linregress on raw counts vs diffusion pseudotime
        sum_y = np.zeros(n_vars, dtype=np.float64)
        sum_y2 = np.zeros(n_vars, dtype=np.float64)
        sum_xy = np.zeros(n_vars, dtype=np.float64)
        chunk_rows = 20000

        with h5py.File(tmp_h5, "r") as hf:
            x_h5 = hf["X"]
            for start in range(0, n_obs, chunk_rows):
                end = min(start + chunk_rows, n_obs)
                blk = np.asarray(x_h5[start:end, :], dtype=np.float64)
                sum_y += blk.sum(axis=0)
                sum_y2 += np.einsum("ij,ij->j", blk, blk)
                sum_xy += dx[start:end] @ blk

            y_mean = sum_y / n_obs
            syy = np.maximum(sum_y2 - n_obs * y_mean * y_mean, 0.0)
            denom = np.sqrt(sxx * syy)
            r = np.zeros(n_vars, dtype=np.float64)
            valid = denom > 0
            r[valid] = np.clip(sum_xy[valid] / denom[valid], -1.0, 1.0)
            df = n_obs - 2
            t_stat = np.zeros(n_vars, dtype=np.float64)
            ok = valid & (np.abs(r) < 1.0)
            t_stat[ok] = r[ok] * np.sqrt(df / (1.0 - r[ok] * r[ok]))
            pvals = np.ones(n_vars, dtype=np.float64)
            pvals[ok] = 2.0 * stats.t.sf(np.abs(t_stat[ok]), df)
            qvals = bh_fdr(pvals)

            sig_up = np.where((qvals < 0.05) & (t_stat > 0))[0]
            sig_dn = np.where((qvals < 0.05) & (t_stat < 0))[0]
            up_sorted = sig_up[np.argsort(-t_stat[sig_up])]
            dn_sorted = sig_dn[np.argsort(t_stat[sig_dn])]
            top_up_idx = up_sorted[:1000]
            top_dn_idx = dn_sorted[:1000]

            # Pass 2: bin cells into 200 equal-cell quantiles along diffusion pseudotime
            # and accumulate log1p(CP10k) means for the 2,000 selected genes.
            n_bins = 200
            dpt_rank = np.argsort(np.argsort(dpt))
            cell_bin = np.minimum((dpt_rank * n_bins) // n_obs, n_bins - 1)
            bin_counts = np.bincount(cell_bin, minlength=n_bins).astype(np.float64)

            sel_idx = np.concatenate([top_up_idx, top_dn_idx])
            n_sel = len(sel_idx)
            bin_sum = np.zeros((n_bins, n_sel), dtype=np.float64)
            bin_sum2 = np.zeros((n_bins, n_sel), dtype=np.float64)
            gene_sum = np.zeros(n_sel, dtype=np.float64)
            gene_sum2 = np.zeros(n_sel, dtype=np.float64)

            for start in range(0, n_obs, chunk_rows):
                end = min(start + chunk_rows, n_obs)
                blk = np.asarray(x_h5[start:end, :], dtype=np.float32)[:, sel_idx]
                scale = (1e4 / np.maximum(n_counts[start:end], 1.0)).astype(np.float32)
                blk = np.log1p(blk * scale[:, None]).astype(np.float64)
                gene_sum += blk.sum(axis=0)
                gene_sum2 += np.einsum("ij,ij->j", blk, blk)
                b_ids = cell_bin[start:end]
                for b in np.unique(b_ids):
                    m = b_ids == b
                    bin_sum[b] += blk[m].sum(axis=0)

    # Z-score each gene using global cell mean/std, then smooth across pseudotime bins
    g_mean = gene_sum / n_obs
    g_std = np.sqrt(np.maximum(gene_sum2 / n_obs - g_mean * g_mean, 1e-12))
    bin_means = bin_sum / np.maximum(bin_counts[:, None], 1.0)
    z_mat = (bin_means - g_mean[None, :]) / g_std[None, :]  # (n_bins, 2000)
    z_smooth = gaussian_filter1d(z_mat.T, sigma=2.0, axis=1)  # (2000, n_bins)

    up_genes = [str(genes[i]) for i in top_up_idx]
    dn_genes = [str(genes[i]) for i in top_dn_idx]
    # Order downregulated block with strongest downregulated at bottom (matching Figure 1E)
    up_mat = z_smooth[:1000, :]
    dn_mat = z_smooth[1000:, :][::-1, :]
    dn_genes_plot = dn_genes[::-1]

    # Metrics
    up_rank_map = {g: i + 1 for i, g in enumerate(up_genes)}
    dn_rank_map = {g: i + 1 for i, g in enumerate(dn_genes)}
    labeled_up_found = [g for g in labeled_up if g in up_rank_map]
    labeled_dn_found = [g for g in labeled_dn if g in dn_rank_map]

    # --- Plot matching Figure 1E ---
    fig = plt.figure(figsize=(5.6, 8.6), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.42], height_ratios=[1.0, 1.0], hspace=0.025, wspace=0.04, left=0.12, right=0.96, top=0.94, bottom=0.08)
    ax_up = fig.add_subplot(gs[0, 0])
    ax_dn = fig.add_subplot(gs[1, 0])
    ax_lbl_up = fig.add_subplot(gs[0, 1])
    ax_lbl_dn = fig.add_subplot(gs[1, 1])

    im = ax_up.imshow(up_mat, aspect="auto", cmap="viridis", vmin=-0.25, vmax=0.25, interpolation="none")
    ax_dn.imshow(dn_mat, aspect="auto", cmap="viridis", vmin=-0.25, vmax=0.25, interpolation="none")

    for ax, ylab in [(ax_up, "upregulated genes"), (ax_dn, "downregulated genes")]:
        ax.set_ylabel(ylab, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    ax_up.text(-0.14, 1.07, "E", transform=ax_up.transAxes, fontsize=14, fontweight="bold", va="top")
    ax_dn.annotate(
        "",
        xy=(0.72, -0.055),
        xytext=(0.28, -0.055),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.4},
    )
    ax_dn.text(0.50, -0.10, "diffusion pseudotime", transform=ax_dn.transAxes, ha="center", va="top", fontsize=11)

    # Right callout labels for upregulated genes (top)
    ax_lbl_up.set_xlim(0, 1)
    ax_lbl_up.set_ylim(999, 0)
    ax_lbl_up.axis("off")
    up_ann = sorted([(up_rank_map[g] - 1, g) for g in labeled_up if g in up_rank_map])
    y_targets_up = np.linspace(18, 420, len(up_ann))
    for (row_y, g), yt in zip(up_ann, y_targets_up):
        ax_lbl_up.plot([0.0, 0.24], [row_y, yt], color="black", lw=0.8)
        ax_lbl_up.text(0.28, yt, g, fontsize=9.5, fontstyle="italic", va="center", ha="left")

    # Right callout labels for downregulated genes (bottom)
    ax_lbl_dn.set_xlim(0, 1)
    ax_lbl_dn.set_ylim(999, 0)
    ax_lbl_dn.axis("off")
    dn_plot_map = {g: i for i, g in enumerate(dn_genes_plot)}
    dn_ann = sorted([(dn_plot_map[g], g) for g in labeled_dn if g in dn_plot_map])
    y_targets_dn = np.linspace(540, 985, len(dn_ann))
    for (row_y, g), yt in zip(dn_ann, y_targets_dn):
        ax_lbl_dn.plot([0.0, 0.24], [row_y, yt], color="black", lw=0.8)
        ax_lbl_dn.text(0.28, yt, g, fontsize=9.5, fontstyle="italic", va="center", ha="left")

    # Colorbar positioned cleanly between the two label groups on the right
    cax = fig.add_axes([0.76, 0.36, 0.04, 0.26])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-0.25, 0.0, 0.25])
    cb.set_ticklabels(["<-0.25", "0", ">0.25"])
    cb.ax.tick_params(labelsize=9, length=0)
    cb.set_label("expression z-score", fontsize=10, labelpad=6)
    cb.ax.yaxis.set_label_position("left")

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "top_up_genes_count": len(up_genes),
        "top_down_genes_count": len(dn_genes),
        "total_sig_up_fdr05": int(len(sig_up)),
        "total_sig_down_fdr05": int(len(sig_dn)),
        "labeled_up_genes_in_top1000": len(labeled_up_found),
        "labeled_down_genes_in_top1000": len(labeled_dn_found),
        "fbn2_up_rank": int(up_rank_map.get("FBN2", -1)),
        "cd24_down_rank": int(dn_rank_map.get("CD24", -1)),
        "lin28a_down_rank": int(dn_rank_map.get("LIN28A", -1)),
        "top15_up": up_genes[:15],
        "top15_down": dn_genes[:15],
        "labeled_up_ranks": {g: up_rank_map.get(g) for g in labeled_up},
        "labeled_down_ranks": {g: dn_rank_map.get(g) for g in labeled_dn},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
