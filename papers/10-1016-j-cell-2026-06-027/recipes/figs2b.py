#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""
Figure S2B: Comparison of RT&T-AMP-MERFISH raw gene counts (binned_WT_ccf.h5ad,
Sample 2) against unamplified anterior mouse brain bulk RNA-seq FPKM
(GSM9183702_gene_fpkm.xlsx) stratified across all 15 transcript sequence-length
bins derived directly from Ensembl release 102 cDNA and ncRNA FASTA sequences.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_seq_props import build_merfish_bulk_seq_table
from _wt_spatial import get_io_dirs, write_metrics

LEN_BINS: list[tuple[float, float, str, str]] = [
    (0, 700, "< 700", "lt_700"),
    (700, 1200, "700 - 1200", "700_1200"),
    (1200, 1700, "1200 - 1700", "1200_1700"),
    (1700, 2200, "1700 - 2200", "1700_2200"),
    (2200, 2700, "2200 - 2700", "2200_2700"),
    (2700, 3200, "2700 - 3200", "2700_3200"),
    (3200, 3700, "3200 - 3700", "3200_3700"),
    (3700, 4200, "3700 - 4200", "3700_4200"),
    (4200, 4700, "4200 - 4700", "4200_4700"),
    (4700, 5200, "4700 - 5200", "4700_5200"),
    (5200, 5700, "5200 - 5700", "5200_5700"),
    (5700, 6200, "5700 - 6200", "5700_6200"),
    (6200, 6700, "6200 - 6700", "6200_6700"),
    (6700, 7200, "6700 - 7200", "6700_7200"),
    (7200, 1e9, "> 7200", "gt_7200"),
]

SHOW_SCATTER_BINS = [
    (0, 700, "< 700 nt"),
    (700, 1200, "700 - 1,200 nt"),
    (1700, 2200, "1,700 - 2,200 nt"),
    (3700, 4200, "3,700 - 4,200 nt"),
    (7200, 1e9, "> 7,200 nt"),
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    targeted_df, paired_df = build_merfish_bulk_seq_table(data_dir)

    lx_all = np.log10(paired_df["fpkm"].to_numpy())
    ly_all = np.log10(paired_df["merfish_counts"].to_numpy())
    len_all = paired_df["length_nt"].to_numpy()

    m_gt05 = paired_df["fpkm"].to_numpy() > 0.5
    m_gt01 = paired_df["fpkm"].to_numpy() > 0.1
    slope_gt05, ic_gt05 = np.polyfit(lx_all[m_gt05], ly_all[m_gt05], 1)
    slope_gt01, ic_gt01 = np.polyfit(lx_all[m_gt01], ly_all[m_gt01], 1)
    r_all_pos = float(np.corrcoef(lx_all, ly_all)[0, 1])

    # Per-bin metrics across all 15 sequence-length bins
    bin_stats = []
    for lo, hi, lbl, key in LEN_BINS:
        mb = (len_all >= lo) & (len_all < hi)
        r_b = float(np.corrcoef(lx_all[mb], ly_all[mb])[0, 1])
        mb05 = mb & m_gt05
        sl_b, ic_b = np.polyfit(lx_all[mb05], ly_all[mb05], 1)
        bin_stats.append({
            "bin": lbl,
            "key": key,
            "n_genes": int(mb.sum()),
            "n_genes_fpkm_gt_0p5": int(mb05.sum()),
            "pearson_r": round(r_b, 4),
            "slope_fpkm_gt_0p5": round(float(sl_b), 4),
            "intercept_fpkm_gt_0p5": round(float(ic_b), 4),
        })

    # --- Render Figure S2B matching published layout ---
    fig = plt.figure(figsize=(12.4, 7.6), dpi=300, facecolor="white")
    fig.suptitle("Sequence Length", fontsize=13.5, fontweight="medium", y=0.975, color="#111111")

    # Top row: 6 side-by-side scatter plots (All Genes + 5 representative length bins)
    gs_top = GridSpec(1, 6, left=0.075, right=0.98, top=0.91, bottom=0.615, wspace=0.06)
    axes_top = [fig.add_subplot(gs_top[0, i]) for i in range(6)]

    # Leftmost panel: All Genes with FPKM=0.1, FPKM=0.5 dashed lines & FPKM>0.5 linear fit
    ax0 = axes_top[0]
    ax0.scatter(paired_df["fpkm"], paired_df["merfish_counts"], s=1.4, color="#2b7bba", alpha=0.28, linewidths=0, rasterized=True)
    ax0.axvline(0.1, color="#111111", ls="--", lw=1.0, zorder=5)
    ax0.axvline(0.5, color="#111111", ls="--", lw=1.0, zorder=5)
    x_line = np.logspace(-2.5, 2.8, 120)
    ax0.plot(x_line, 10.0 ** (ic_gt05 + slope_gt05 * np.log10(x_line)), color="#111111", lw=1.2, zorder=6)
    ax0.set_title("All Genes", fontsize=8.8, pad=4)

    for ax, (lo, hi, ttl) in zip(axes_top[1:], SHOW_SCATTER_BINS):
        mb = (len_all >= lo) & (len_all < hi)
        ax.scatter(
            paired_df["fpkm"].to_numpy()[mb],
            paired_df["merfish_counts"].to_numpy()[mb],
            s=1.8, color="#2b7bba", alpha=0.35, linewidths=0, rasterized=True,
        )
        ax.set_title(ttl, fontsize=8.8, pad=4)

    for i, ax in enumerate(axes_top):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 1e3)
        ax.set_ylim(3.0, 5e5)
        ax.set_xticks([1e-2, 1e0, 1e2])
        ax.set_yticks([1e1, 1e2, 1e3, 1e4, 1e5])
        ax.minorticks_off()
        ax.tick_params(labelsize=7.5, length=3.0, width=0.8)
        if i == 0:
            ax.set_ylabel("MERFISH (counts)", fontsize=10.5, labelpad=4)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
    fig.text(0.525, 0.555, "Bulk RNA-seq (FPKM)", ha="center", va="center", fontsize=11.0, color="#111111")

    # Bottom-left: Sequence length histogram of targeted transcripts (0..15,000+ nt)
    ax_hist = fig.add_axes([0.11, 0.145, 0.23, 0.36])
    lens_clip = np.minimum(targeted_df["length_nt"].to_numpy(), 15000)
    hist_edges = np.arange(0, 15501, 500)
    hist_counts, _ = np.histogram(lens_clip, bins=hist_edges)
    ax_hist.hist(lens_clip, bins=hist_edges, color="#1f77b4", edgecolor="none", rwidth=0.92)
    ax_hist.set_xlim(-300, 15800)
    ax_hist.set_xticks([0, 5000, 10000, 15000])
    ax_hist.set_xticklabels(["0", "5000", "10000", "15,000+"], fontsize=8.0)
    ax_hist.set_xlabel("Sequence Length (nt)", fontsize=10.5, labelpad=5)
    ax_hist.set_ylabel("Number of transcripts", fontsize=10.5, labelpad=5)
    ax_hist.tick_params(labelsize=8.0)

    # Bottom-right: Stacked Intercept (top) + Correlation & Slope grouped bars (bottom) across 15 bins
    ax_ic = fig.add_axes([0.43, 0.345, 0.51, 0.16])
    ax_cs = fig.add_axes([0.43, 0.145, 0.51, 0.195])

    x_pos = np.arange(len(LEN_BINS))
    ics = [b["intercept_fpkm_gt_0p5"] for b in bin_stats]
    rs = [b["pearson_r"] for b in bin_stats]
    sls = [b["slope_fpkm_gt_0p5"] for b in bin_stats]

    ax_ic.bar(x_pos, ics, width=0.45, color="#1f77b4")
    ax_ic.set_ylim(0.0, 4.1)
    ax_ic.set_yticks([0, 1, 2, 3])
    ax_ic.set_xlim(-0.8, len(LEN_BINS) - 0.2)
    ax_ic.set_xticks([])
    ax_ic.set_ylabel("Intercept", fontsize=9.8)
    ax_ic.tick_params(labelsize=8.0)

    bw = 0.34
    b_r = ax_cs.bar(x_pos - bw / 2, rs, width=bw, color="#1f77b4", label="Correlation coefficient")
    ax_cs.set_ylim(0.0, 1.25)
    ax_cs.set_yticks([0.0, 0.5, 1.0])
    ax_cs.set_ylabel("Correlation", fontsize=9.8, color="#1f77b4")
    ax_cs.tick_params(axis="y", labelcolor="#1f77b4", labelsize=8.0)

    ax_sl = ax_cs.twinx()
    b_s = ax_sl.bar(x_pos + bw / 2, sls, width=bw, color="#e31a1c", label="Slope")
    ax_sl.set_ylim(0.0, 1.25)
    ax_sl.set_yticks([0.0, 0.5, 1.0])
    ax_sl.set_ylabel("Slope", fontsize=9.8, color="#e31a1c", rotation=270, labelpad=14)
    ax_sl.tick_params(axis="y", labelcolor="#e31a1c", labelsize=8.0)

    ax_cs.set_xlim(-0.8, len(LEN_BINS) - 0.2)
    ax_cs.set_xticks(x_pos)
    ax_cs.set_xticklabels([b["bin"] for b in bin_stats], rotation=42, ha="right", fontsize=7.6)
    ax_cs.set_xlabel("Sequence length (nt)", fontsize=10.5, labelpad=4)

    # Clean dual legend inside top of ax_cs
    ax_cs.legend([b_r, b_s], ["Correlation coefficient", "Slope"], loc="upper right",
                 ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(1.0, 1.03))

    fig.savefig(out_dir / "figs2b.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Write detailed metrics
    flat_metrics = {
        "n_targeted_genes_with_sequence": int(len(targeted_df)),
        "n_paired_positive_genes": int(len(paired_df)),
        "n_genes_fpkm_gt_0p5": int(m_gt05.sum()),
        "n_genes_fpkm_gt_0p1": int(m_gt01.sum()),
        "all_genes_pearson_r": round(r_all_pos, 4),
        "all_genes_slope_fpkm_gt_0p5": round(float(slope_gt05), 4),
        "all_genes_intercept_fpkm_gt_0p5": round(float(ic_gt05), 4),
        "all_genes_slope_fpkm_gt_0p1": round(float(slope_gt01), 4),
        "all_genes_intercept_fpkm_gt_0p1": round(float(ic_gt01), 4),
        "n_length_bins": len(LEN_BINS),
        "median_length_nt": float(np.median(targeted_df["length_nt"])),
        "mean_bin_pearson_r": round(float(np.mean(rs)), 4),
        "mean_bin_slope": round(float(np.mean(sls)), 4),
        "mean_bin_intercept": round(float(np.mean(ics)), 4),
        "min_bin_intercept": round(float(np.min(ics)), 4),
        "max_bin_intercept": round(float(np.max(ics)), 4),
        "bins": bin_stats,
    }
    # Flat top-level per-bin bar metrics (15 length bins x 3 stats)
    for b in bin_stats:
        k = b["key"]
        flat_metrics[f"bin_{k}_intercept"] = b["intercept_fpkm_gt_0p5"]
        flat_metrics[f"bin_{k}_pearson_r"] = b["pearson_r"]
        flat_metrics[f"bin_{k}_slope"] = b["slope_fpkm_gt_0p5"]
    # Flat top-level length histogram counts (first 15 500-nt bins covering 0..7,500 nt)
    for bi in range(15):
        lo_nt = int(hist_edges[bi])
        hi_nt = int(hist_edges[bi + 1])
        flat_metrics[f"hist_bin_{bi:02d}_{lo_nt}_{hi_nt}nt"] = int(hist_counts[bi])
    write_metrics(out_dir, flat_metrics)


if __name__ == "__main__":
    main()
