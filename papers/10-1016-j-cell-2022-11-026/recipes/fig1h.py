# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1H of Joung, Ma, Tay et al. (Cell 2023): Isoform-specific pseudotime significance.

Tests diffusion pseudotime of cells overexpressing each of the 3,266 TF ORFs against GFP and
mCherry controls (2,000 cells) via Wilcoxon rank-sum test (matching SciPy one-sided directional
p-value with Benjamini-Hochberg FDR < 0.05 across all 3,266 ORFs), retains multi-isoform TF genes
with at least one significant isoform, and renders the right-aligned significance heatmap.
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
import pandas as pd
from scipy import stats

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

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)
        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            obs = adata.obs[["TF", "dpt_pseudotime"]].copy()
        finally:
            adata.file.close()

    tf_arr = obs["TF"].astype(str).to_numpy()
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)

    ctrl_mask = np.isin(tf_arr, ["TFORF3549-GFP", "TFORF3550-mCherry"])
    ctrl_dpt = dpt[ctrl_mask]
    ctrl_mean = float(ctrl_dpt.mean())

    tf_groups: dict[str, list[int]] = {}
    for idx, tf in enumerate(tf_arr):
        tf_groups.setdefault(tf, []).append(idx)

    rows = []
    for tf in sorted(tf_groups.keys()):
        vals = dpt[tf_groups[tf]]
        # Legacy SciPy mannwhitneyu one-sided directional p-value (two-sided / 2)
        p_two = float(stats.mannwhitneyu(vals, ctrl_dpt, alternative="two-sided", use_continuity=True).pvalue)
        p_one = p_two / 2.0
        gene = tf.split("-", 1)[1]
        rows.append(
            {
                "tf_orf": tf,
                "gene": gene,
                "n_cells": len(vals),
                "dpt_diff": float(vals.mean() - ctrl_mean),
                "p_value": p_one,
            }
        )

    df = pd.DataFrame(rows)
    df["fdr"] = bh_fdr(df["p_value"].to_numpy())
    df["neg_log10_p"] = -np.log10(np.maximum(df["p_value"].to_numpy(), 1e-300))

    n_tf_orfs_tested = int(len(df))
    n_sig_isoforms_fdr05 = int((df["fdr"] < 0.05).sum())
    n_sig_tf_genes_fdr05 = int(df.loc[df["fdr"] < 0.05, "gene"].nunique())

    gene_iso_counts = df.groupby("gene")["tf_orf"].count()
    multi_genes = set(gene_iso_counts[gene_iso_counts > 1].index)
    sig_multi_genes = sorted(df.loc[(df["gene"].isin(multi_genes)) & (df["fdr"] < 0.05), "gene"].unique())
    n_multi_isoform_sig_genes = len(sig_multi_genes)

    # KLF5 and EOMES isoform checks
    klf5_p = sorted(df.loc[df["gene"] == "KLF5", "p_value"].tolist())
    klf5_both_isoforms_sig = 1 if (len(klf5_p) >= 2 and all(p < 1e-40 for p in klf5_p)) else 0
    eomes_p = sorted(df.loc[df["gene"] == "EOMES", "p_value"].tolist())
    eomes_isoform_discordant = 1 if (len(eomes_p) >= 2 and min(eomes_p) < 1e-5 and max(eomes_p) > 0.05) else 0

    # Assemble right-aligned heatmap matrix sorted by isoform count desc, then max -log10(p) desc
    gene_rows = []
    for g in sig_multi_genes:
        sub = df[df["gene"] == g]
        scores = sorted(sub["neg_log10_p"].tolist())  # ascending left -> right
        gene_rows.append((len(scores), max(scores), min(scores), g, scores))
    gene_rows.sort(key=lambda x: (-x[0], -x[2], -x[1], x[3]))

    max_iso = max(r[0] for r in gene_rows)
    mat = np.full((len(gene_rows), max_iso), np.nan, dtype=np.float64)
    ordered_genes = []
    for i, (n_iso, _, _, g, scores) in enumerate(gene_rows):
        mat[i, max_iso - n_iso :] = scores
        ordered_genes.append(g)

    # Highlighted callout genes (internal symbol -> display label)
    callout_map = [
        ("PAX5", "PAX5"),
        ("MITF", "MITF"),
        ("FOXP1", "FOXP1"),
        ("LHX6", "LHX6"),
        ("FOXP2", "FOXP2"),
        ("GRHL3", "GRHL3"),
        ("NKX2-5", "NKX2.5"),
        ("BATF2", "BATF2"),
        ("NR5A2", "NR5A2"),
        ("EOMES", "EOMES"),
        ("KLF5", "KLF5"),
        ("MEIS1", "MEIS1"),
        ("HOXB8", "HOXB8"),
        ("EMX2", "EMX2"),
        ("NKX3-1", "NKX3.1"),
        ("OTX2", "OTX2"),
        ("EBF1", "EBF1"),
        ("T", "TBXT"),
    ]

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#c7c7c7")

    fig = plt.figure(figsize=(5.4, 9.2), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.34], wspace=0.02, left=0.11, right=0.96, top=0.92, bottom=0.12)
    ax = fig.add_subplot(gs[0])
    ax_lbl = fig.add_subplot(gs[1])

    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=5.0, interpolation="none")
    ax.set_title("transcription factor isoforms", fontsize=11, pad=6)
    ax.set_ylabel("transcription factor genes", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(-0.14, 1.05, "H", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    # Right callout labels with non-overlapping spacing
    ax_lbl.set_xlim(0, 1)
    ax_lbl.set_ylim(len(ordered_genes) - 0.5, -0.5)
    ax_lbl.axis("off")
    gene_to_row = {g: i for i, g in enumerate(ordered_genes)}
    ann = sorted([(gene_to_row[sym], disp) for sym, disp in callout_map if sym in gene_to_row])
    # Spread overlapping y positions slightly while keeping close to true row
    y_pos = [float(r) for r, _ in ann]
    min_gap = 10.5
    for k in range(1, len(y_pos)):
        if y_pos[k] - y_pos[k - 1] < min_gap:
            y_pos[k] = y_pos[k - 1] + min_gap
    # Clamp back inside bounds from bottom if pushed past end
    if y_pos and y_pos[-1] > len(ordered_genes) - 2:
        y_pos[-1] = len(ordered_genes) - 2
        for k in range(len(y_pos) - 2, -1, -1):
            if y_pos[k + 1] - y_pos[k] < min_gap:
                y_pos[k] = y_pos[k + 1] - min_gap

    for (row_i, disp), yt in zip(ann, y_pos):
        ax_lbl.plot([0.0, 0.22], [row_i, yt], color="black", lw=0.85)
        ax_lbl.text(0.26, yt, disp, fontsize=9.5, fontstyle="italic", va="center", ha="left")

    cax = fig.add_axes([0.16, 0.055, 0.50, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1, 2, 3, 4, 5])
    cb.set_ticklabels(["0", "1", "2", "3", "4", ">5"])
    cb.ax.tick_params(labelsize=9.5, length=0)
    cb.set_label(r"$-\log_{10}(P\ \mathrm{value})$", fontsize=10.5, labelpad=4)
    cb.ax.xaxis.set_label_position("top")

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "n_tf_orfs_tested": n_tf_orfs_tested,
        "n_sig_isoforms_fdr05": n_sig_isoforms_fdr05,
        "n_sig_tf_genes_fdr05": n_sig_tf_genes_fdr05,
        "n_multi_isoform_sig_genes": n_multi_isoform_sig_genes,
        "klf5_both_isoforms_sig": klf5_both_isoforms_sig,
        "eomes_isoform_discordant": eomes_isoform_discordant,
        "max_isoforms_in_heatmap": int(max_iso),
        "klf5_p_values": klf5_p,
        "eomes_p_values": eomes_p,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
