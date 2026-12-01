# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 3G: Paired Wilcoxon boxplots of clonal cluster fractions in 8 human donors."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

DONORS_8 = [
    "GW16#161-F",
    "GW17#136-F",
    "GW18#183-M",
    "GW19#139-M",
    "GW19#153-F",
    "GW21#143-F",
    "GW21#154-F",
    "GW22#147-M",
]
TFS = ["NR2E1", "ARX", "ZNF219"]
CLUSTERS = ["EN-biased", "EN/IN-biased", "IN-biased"]

COLOR_NT = "#e64b35b2"
COLOR_PT = "#4dbbd5b2"


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    obs = clones.obs[
        (clones.obs["species"].astype(str) == "human")
        & (clones.obs["batch"].astype(str).isin(DONORS_8))
    ].copy()
    obs["batch"] = obs["batch"].astype(str)
    obs["Gene_target"] = obs["Gene_target"].astype(str)
    obs["Clonal cluster"] = obs["Clonal cluster"].astype(str)

    all_clusters = ["RG-biased", "EN-biased", "EN/IN-biased", "IN-biased", "Oligo-biased"]
    counts = (
        obs.groupby(["batch", "Gene_target", "Clonal cluster"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=all_clusters, fill_value=0)
    )
    fracs = counts.div(counts.sum(axis=1), axis=0)

    stat_rows = []
    donor_rows = []
    pvals: dict[str, float] = {}

    fig = plt.figure(figsize=(14.0, 2.75), dpi=300)
    # 3 TF groups (each 3 panels) with clean gaps + right margin for legend
    outer = fig.add_gridspec(1, 3, left=0.055, right=0.895, top=0.79, bottom=0.08, wspace=0.14)

    for tf_idx, tf in enumerate(TFS):
        inner = outer[tf_idx].subgridspec(1, 3, wspace=0.08)
        axes = [fig.add_subplot(inner[0, k]) for k in range(3)]
        pos0 = axes[0].get_position()
        pos2 = axes[2].get_position()
        fig.text(
            0.5 * (pos0.x0 + pos2.x1),
            0.94,
            f"{tf} KD",
            ha="center",
            va="top",
            fontsize=10.0,
        )

        for ax_idx, (ax, cl) in enumerate(zip(axes, CLUSTERS)):
            x_nt = np.array([float(fracs.loc[(d, "non-targeting"), cl]) for d in DONORS_8])
            x_pt = np.array([float(fracs.loc[(d, tf), cl]) for d in DONORS_8])
            res = wilcoxon(x_nt, x_pt, alternative="two-sided", method="exact")
            pval = float(res.pvalue)
            key = f"p_{tf.lower()}_{cl.lower().replace('/', '').replace('-', '_')}"
            pvals[key] = round(pval, 6)

            stat_rows.append({
                "tf": tf,
                "clonal_cluster": cl,
                "n_donors": len(DONORS_8),
                "nt_median": float(np.median(x_nt)),
                "perturbed_median": float(np.median(x_pt)),
                "mean_delta": float(np.mean(x_pt - x_nt)),
                "wilcoxon_stat": float(res.statistic),
                "wilcoxon_p_exact": pval,
            })
            for d, v_nt, v_pt in zip(DONORS_8, x_nt, x_pt):
                donor_rows.append({
                    "donor": d,
                    "tf": tf,
                    "clonal_cluster": cl,
                    "nt_fraction": v_nt,
                    "perturbed_fraction": v_pt,
                    "delta": v_pt - v_nt,
                })

            bp = ax.boxplot(
                [x_nt, x_pt],
                positions=[0, 1],
                widths=0.52,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.1},
                boxprops={"edgecolor": "#222222", "linewidth": 0.9},
                whiskerprops={"color": "#222222", "linewidth": 0.9},
                capprops={"color": "#222222", "linewidth": 0.9},
            )
            bp["boxes"][0].set_facecolor(COLOR_NT)
            bp["boxes"][1].set_facecolor(COLOR_PT)

            for v_nt, v_pt in zip(x_nt, x_pt):
                ax.plot([0, 1], [v_nt, v_pt], color="#111111", lw=0.75, alpha=0.85, zorder=3)
            ax.scatter(np.zeros(len(DONORS_8)), x_nt, color="#111111", s=14, zorder=4)
            ax.scatter(np.ones(len(DONORS_8)), x_pt, color="#111111", s=14, zorder=4)

            stars = p_to_stars(pval)
            if stars:
                y_bar = 0.78
                ax.plot([0, 0, 1, 1], [y_bar - 0.02, y_bar, y_bar, y_bar - 0.02], color="#222222", lw=0.8)
                ax.text(0.5, y_bar + 0.01, stars, ha="center", va="bottom", fontsize=9.5)

            ax.set_title(
                cl,
                fontsize=8.3,
                pad=5,
                bbox={"facecolor": "white", "edgecolor": "#333333", "linewidth": 0.8, "pad": 2.5},
            )
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(-0.02, 0.92)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75])
            ax.set_yticklabels(["0", "0.25", "0.50", "0.75"], fontsize=8.0)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["", ""])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if ax_idx > 0:
                ax.tick_params(axis="y", left=False, labelleft=False)
                ax.spines["left"].set_color("#cccccc")
            elif tf_idx == 0:
                ax.set_ylabel("Fraction", fontsize=9.2)

    legend_handles = [
        Patch(facecolor=COLOR_NT, edgecolor="#222222", label="NT"),
        Patch(facecolor=COLOR_PT, edgecolor="#222222", label="Perturbed"),
    ]
    fig.legend(
        handles=legend_handles,
        title="Perturbation",
        loc="center left",
        bbox_to_anchor=(0.91, 0.45),
        frameon=False,
        fontsize=8.5,
        title_fontsize=9.0,
    )
    fig.savefig(OUT_DIR / "fig3g.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3g.pdf")
    plt.close(fig)

    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "wilcoxon_stats.csv", index=False)
    pd.DataFrame(donor_rows).to_csv(OUT_DIR / "donor_clonal_fractions.csv", index=False)

    metrics = {
        "n_paired_individuals": len(DONORS_8),
        **pvals,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
