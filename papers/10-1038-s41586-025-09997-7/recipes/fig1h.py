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
"""Reproduce Figure 1H: Stacked barplot of sgRNA distributions per TF target on Day 7."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import TARGET_44_TFS, data_out_dirs, read_h5ad_meta, write_metrics

GUIDE_ORDER = ["g1", "g2", "g3", "g4", "g5", "g6"]


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    obs, _, _, _ = read_h5ad_meta(
        data_dir / "GSE284197_screen.h5ad",
        obs_cols=["timepoint", "perturbation", "sgRNA_effective", "Gene_target_single"],
    )

    assigned_all = int((obs["perturbation"].astype(str) != "WT").sum())

    d7 = obs[obs["timepoint"].astype(str) == "D7"].copy()
    sge = d7["sgRNA_effective"].astype(str)
    n_sge = sge.apply(lambda x: 0 if x in ("", "nan", "WT", "NA") else len(set(x.split(","))))
    single = d7[
        (n_sge == 1)
        & (d7["perturbation"].astype(str) == "Perturbed")
        & (~sge.isin(["non-targeting", "WT", "nan", "NA"]))
    ].copy()
    single["tf"] = single["Gene_target_single"].astype(str)
    single = single[single["tf"].isin(TARGET_44_TFS)].copy()
    single["guide_slot"] = single["sgRNA_effective"].astype(str).str.split("_").str[-1]

    n_unique_sgrnas = int(single["sgRNA_effective"].astype(str).nunique())
    mean_cells_per_sgrna = float(len(single) / n_unique_sgrnas)

    ct = pd.crosstab(single["tf"], single["guide_slot"]).reindex(index=TARGET_44_TFS, columns=GUIDE_ORDER, fill_value=0)
    frac = ct.div(ct.sum(axis=1), axis=0)
    frac.to_csv(out_dir / "fig1h_sgrna_fractions.csv")
    ct.to_csv(out_dir / "fig1h_sgrna_counts.csv")

    tfs_over_3 = sorted(ct.index[(ct[["g4", "g5", "g6"]].sum(axis=1) > 0)].tolist())

    # Inferno discrete palette matching R scale_fill_viridis(discrete=TRUE, option="B")
    cmap = plt.get_cmap("inferno")
    guide_colors = {g: cmap(i / (len(GUIDE_ORDER) - 1) * 0.92 + 0.04) for i, g in enumerate(GUIDE_ORDER)}

    fig, ax = plt.subplots(figsize=(10.5, 2.3), dpi=300)
    x = np.arange(len(TARGET_44_TFS))
    bottom = np.zeros(len(TARGET_44_TFS))
    for g in reversed(GUIDE_ORDER):
        vals = frac[g].to_numpy()
        ax.bar(x, vals, bottom=bottom, width=0.82, color=guide_colors[g], edgecolor="none", label=g)
        bottom += vals

    ax.set_xlim(-0.7, len(TARGET_44_TFS) - 0.3)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylabel("Cell fraction", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_44_TFS, rotation=90, fontsize=7.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.07, 1.15, "h", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=5.5,
                   markerfacecolor=guide_colors[g], markeredgecolor="black", markeredgewidth=0.4, label=g)
        for g in GUIDE_ORDER
    ]
    ax.legend(
        handles=handles, title="sgRNA", title_fontsize=8, fontsize=7.5,
        ncol=6, loc="upper left", bbox_to_anchor=(0.0, 1.35), frameon=False,
        handletextpad=0.25, columnspacing=0.9,
    )

    fig.savefig(out_dir / "fig1h.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "n_targeted_tfs": int(single["tf"].nunique()),
            "n_unique_targeting_sgrnas_d7": n_unique_sgrnas,
            "assigned_sgrna_cells_all_timepoints": assigned_all,
            "d7_singly_infected_targeting_cells": int(len(single)),
            "mean_singly_infected_cells_per_sgrna_d7": round(mean_cells_per_sgrna, 2),
            "n_tfs_with_over_3_guides_d7": int(len(tfs_over_3)),
            "tfs_with_over_3_guides_d7": tfs_over_3,
            "pou2f1_g1_plus_g4_frac": round(float(frac.loc["POU2F1", "g1"] + frac.loc["POU2F1", "g4"]), 3),
            "pou2f1_g2_plus_g5_frac": round(float(frac.loc["POU2F1", "g2"] + frac.loc["POU2F1", "g5"]), 3),
            "sox5_g1_plus_g4_frac": round(float(frac.loc["SOX5", "g1"] + frac.loc["SOX5", "g4"]), 3),
            "sox5_g3_plus_g6_frac": round(float(frac.loc["SOX5", "g3"] + frac.loc["SOX5", "g6"]), 3),
        },
    )


if __name__ == "__main__":
    main()
