# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 2C: Convergent DEG volcano plot (|log2FC| > 0.2) with 7 disorder sets and SCZ labels."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import data_out_dirs, load_disease_sets, load_table_s5, write_metrics


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    df = load_table_s5(data_dir)
    disease_sets = load_disease_sets(data_dir)
    all_disease = set().union(*disease_sets.values())
    scz_set = disease_sets["SCZ"]

    freq_map = df.groupby("genes")["Target.Gene"].nunique().to_dict()
    df["freq"] = df["genes"].map(freq_map)
    df["disease_associated"] = df["genes"].isin(all_disease)

    total_unique = len(freq_map)
    n_conv = sum(1 for v in freq_map.values() if v >= 2)
    conv_pct = (n_conv / total_unique) * 100.0

    # SCZ genes with frequency > 2
    scz_freq_gt2 = sorted(g for g, f in freq_map.items() if f > 2 and g in scz_set)

    # Filter |log2FC| > 0.2 per Fig. 2c caption
    plot_df = df[df["log2FoldChange"].abs() > 0.2].copy().reset_index(drop=True)
    plot_df.to_csv(out_dir / "fig2c_convergent_degs.csv", index=False)

    # Deterministic jitter within each convergence bin 1..5
    x_jitter = plot_df["freq"].to_numpy(dtype=float) + rng.uniform(-0.36, 0.36, size=len(plot_df))
    y_lfc = plot_df["log2FoldChange"].to_numpy(dtype=float)
    is_dis = plot_df["disease_associated"].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=300)
    # Non-disease in grey underneath, disease-associated in red on top
    ax.scatter(x_jitter[~is_dis], y_lfc[~is_dis], s=7, c="#BDBDBD", alpha=0.85, linewidths=0, zorder=2, label="False")
    ax.scatter(x_jitter[is_dis], y_lfc[is_dis], s=9, c="#E41A1C", alpha=0.95, linewidths=0, zorder=3, label="True")
    ax.axhline(0.0, color="black", linewidth=1.1, zorder=4)

    # Place bin labels 1..5 directly below y=0 like jjVolcano
    for b in range(1, 6):
        ax.text(b, -0.35, str(b), ha="center", va="top", fontsize=8.5, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))

    # Label the 6 SCZ genes (freq > 2) cleanly without label collisions
    label_offsets = {
        "PTPRD": (0.18, 1.7),
        "MAN2A1": (-0.30, 0.6),
        "OPCML": (-0.35, 0.8),
        "BCL11B": (0.10, -0.85),
        "IL1RAPL1": (0.15, -0.75),
        "CSMD1": (-0.15, -0.65),
    }
    for gene in scz_freq_gt2:
        sub_idx = plot_df.index[plot_df["genes"] == gene].to_numpy()
        if len(sub_idx) == 0:
            continue
        best_i = sub_idx[np.argmax(np.abs(y_lfc[sub_idx]))]
        dx, dy = label_offsets.get(gene, (0.0, 0.5))
        ax.text(
            x_jitter[best_i] + dx,
            y_lfc[best_i] + dy,
            gene,
            fontsize=8.5,
            fontstyle="italic",
            ha="center",
            va="center",
            zorder=6,
        )

    ax.set_xlim(0.45, 5.55)
    ax.set_ylim(-6.5, 9.2)
    ax.set_yticks([-6, -3, 0, 3, 6, 9])
    ax.set_xticks([])
    ax.set_xlabel("Number of convergence\nin TF perturbations", fontsize=9, labelpad=6)
    ax.set_ylabel(r"$\log_2$FC", fontsize=9)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    leg = ax.legend(title="Disease associated", title_fontsize=8.5, fontsize=8,
                    loc="upper right", frameon=False, markerscale=1.6, handletextpad=0.3)
    leg._legend_box.align = "left"
    ax.text(-0.14, 1.04, "c", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig2c.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "total_unique_degs": total_unique,
            "convergent_unique_degs": n_conv,
            "convergent_deg_pct": round(conv_pct, 2),
            "ptprd_tf_count": int(freq_map.get("PTPRD", 0)),
            "il1rapl1_tf_count": int(freq_map.get("IL1RAPL1", 0)),
            "scz_labeled_genes_freq_gt2": scz_freq_gt2,
            "n_rows_plotted_abs_lfc_gt_0_2": int(len(plot_df)),
        },
    )


if __name__ == "__main__":
    main()
