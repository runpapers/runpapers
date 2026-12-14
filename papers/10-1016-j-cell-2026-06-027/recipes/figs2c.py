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
Figure S2C: Comparison of RT&T-AMP-MERFISH raw gene counts (binned_WT_ccf.h5ad,
Sample 2) against unamplified anterior mouse brain bulk RNA-seq FPKM
(GSM9183702_gene_fpkm.xlsx) stratified across all 6 GC-content bins (<40% to
>60%) derived directly from Ensembl release 102 cDNA and ncRNA FASTA sequences.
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

GC_BINS: list[tuple[float, float, str, str, str]] = [
    (0.0, 40.0, "< 40 %", "<40", "lt_40"),
    (40.0, 45.0, "40 - 45 %", "40-45", "40_45"),
    (45.0, 50.0, "45 - 50 %", "45-50", "45_50"),
    (50.0, 55.0, "50 - 55 %", "50-55", "50_55"),
    (55.0, 60.0, "55 - 60 %", "55-60", "55_60"),
    (60.0, 100.1, "> 60 %", ">60", "gt_60"),
]


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()
    targeted_df, paired_df = build_merfish_bulk_seq_table(data_dir)

    lx_all = np.log10(paired_df["fpkm"].to_numpy())
    ly_all = np.log10(paired_df["merfish_counts"].to_numpy())
    gc_all = paired_df["gc_pct"].to_numpy()
    m_gt05 = paired_df["fpkm"].to_numpy() > 0.5

    bin_stats = []
    for lo, hi, ttl, lbl, key in GC_BINS:
        mb = (gc_all >= lo) & (gc_all < hi)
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

    # --- Render Figure S2C matching published layout ---
    fig = plt.figure(figsize=(12.4, 7.6), dpi=300, facecolor="white")
    fig.suptitle("GC Content", fontsize=13.5, fontweight="medium", y=0.975, color="#111111")

    # Top row: all 6 GC-content bin scatter plots
    gs_top = GridSpec(1, 6, left=0.075, right=0.98, top=0.91, bottom=0.615, wspace=0.06)
    axes_top = [fig.add_subplot(gs_top[0, i]) for i in range(6)]

    for i, (ax, (lo, hi, ttl, _, _)) in enumerate(zip(axes_top, GC_BINS)):
        mb = (gc_all >= lo) & (gc_all < hi)
        ax.scatter(
            paired_df["fpkm"].to_numpy()[mb],
            paired_df["merfish_counts"].to_numpy()[mb],
            s=1.6, color="#2b7bba", alpha=0.33, linewidths=0, rasterized=True,
        )
        ax.set_title(ttl, fontsize=8.8, pad=4)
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

    # Bottom-left: GC content histogram of targeted transcripts (20%..80%)
    # Published Figure S2C uses 11 equal intervals between 40% and 60% (width 20/11 = 1.818% GC)
    # with bar centers aligned to 40% and 60%; use matching edges for 1:1 visual & bin parity.
    gc_step = 20.0 / 11.0
    gc_hist_edges = 40.0 + (np.arange(-11, 23, dtype=np.float64) - 0.5) * gc_step
    gc_hist_counts, _ = np.histogram(targeted_df["gc_pct"].to_numpy(), bins=gc_hist_edges)
    ax_hist = fig.add_axes([0.16, 0.145, 0.25, 0.36])
    ax_hist.hist(targeted_df["gc_pct"].to_numpy(), bins=gc_hist_edges, color="#1f77b4", edgecolor="none", rwidth=0.92)
    ax_hist.set_xlim(20.0, 80.0)
    ax_hist.set_xticks([20, 40, 60, 80])
    ax_hist.set_xlabel("GC content (%)", fontsize=10.5, labelpad=5)
    ax_hist.set_ylabel("Number of transcripts", fontsize=10.5, labelpad=5)
    ax_hist.tick_params(labelsize=8.0)

    # Bottom-right: Stacked Intercept + Correlation & Slope grouped bars across 6 GC bins
    ax_ic = fig.add_axes([0.55, 0.345, 0.33, 0.16])
    ax_cs = fig.add_axes([0.55, 0.145, 0.33, 0.195])

    x_pos = np.arange(len(GC_BINS))
    ics = [b["intercept_fpkm_gt_0p5"] for b in bin_stats]
    rs = [b["pearson_r"] for b in bin_stats]
    sls = [b["slope_fpkm_gt_0p5"] for b in bin_stats]

    ax_ic.bar(x_pos, ics, width=0.38, color="#1f77b4")
    ax_ic.set_ylim(0.0, 4.1)
    ax_ic.set_yticks([0, 1, 2, 3])
    ax_ic.set_xlim(-0.7, len(GC_BINS) - 0.3)
    ax_ic.set_xticks([])
    ax_ic.set_ylabel("Intercept", fontsize=9.8)
    ax_ic.tick_params(labelsize=8.0)

    bw = 0.28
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

    ax_cs.set_xlim(-0.7, len(GC_BINS) - 0.3)
    ax_cs.set_xticks(x_pos)
    ax_cs.set_xticklabels([b["bin"] for b in bin_stats], rotation=40, ha="right", fontsize=8.0)
    ax_cs.set_xlabel("GC content (%)", fontsize=10.5, labelpad=4)

    ax_cs.legend([b_r, b_s], ["Correlation coefficient", "Slope"], loc="upper right",
                 ncol=2, frameon=False, fontsize=8.0, bbox_to_anchor=(1.02, 1.03))

    fig.savefig(out_dir / "figs2c.png", dpi=300, facecolor="white")
    plt.close(fig)

    flat_metrics = {
        "n_targeted_genes_with_sequence": int(len(targeted_df)),
        "n_paired_positive_genes": int(len(paired_df)),
        "n_gc_bins": len(GC_BINS),
        "median_gc_pct": round(float(np.median(targeted_df["gc_pct"])), 2),
        "mean_gc_pct": round(float(np.mean(targeted_df["gc_pct"])), 2),
        "min_bin_pearson_r": round(float(np.min(rs)), 4),
        "max_bin_pearson_r": round(float(np.max(rs)), 4),
        "mean_bin_pearson_r": round(float(np.mean(rs)), 4),
        "min_bin_slope": round(float(np.min(sls)), 4),
        "max_bin_slope": round(float(np.max(sls)), 4),
        "mean_bin_slope": round(float(np.mean(sls)), 4),
        "min_bin_intercept": round(float(np.min(ics)), 4),
        "max_bin_intercept": round(float(np.max(ics)), 4),
        "bins": bin_stats,
    }
    # Flat top-level per-bin bar metrics (6 GC bins x 3 stats)
    for b in bin_stats:
        k = b["key"]
        flat_metrics[f"bin_{k}_intercept"] = b["intercept_fpkm_gt_0p5"]
        flat_metrics[f"bin_{k}_pearson_r"] = b["pearson_r"]
        flat_metrics[f"bin_{k}_slope"] = b["slope_fpkm_gt_0p5"]
    # Flat top-level GC histogram counts across the 12 core printed bars (centers 38.18%..58.18%)
    # Index 11 in gc_hist_edges is centered at 40.00%, so indices 10..21 are centers 38.18%..58.18%
    for idx_out, hi_idx in enumerate(range(10, 22)):
        ctr_pct = int(round(0.5 * (gc_hist_edges[hi_idx] + gc_hist_edges[hi_idx + 1])))
        flat_metrics[f"hist_bin_{idx_out:02d}_gc{ctr_pct}pct"] = int(gc_hist_counts[hi_idx])
    write_metrics(out_dir, flat_metrics)


if __name__ == "__main__":
    main()
