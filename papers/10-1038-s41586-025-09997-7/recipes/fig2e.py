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
"""Reproduce Figure 2E: One-sided Fisher's exact test enrichment of 7 disorder gene sets in convergent DEGs."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import data_out_dirs, load_disease_sets, load_table_s5, write_metrics


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    df = load_table_s5(data_dir)
    disease_sets = load_disease_sets(data_dir)

    freq = df.groupby("genes")["Target.Gene"].nunique()
    conv = set(freq[freq >= 2].index.tolist())
    nonconv = set(freq[freq == 1].index.tolist())

    rows = []
    for name, gset in disease_sets.items():
        a = len(gset & conv)
        b = len(gset & nonconv)
        cap_a = len(conv) - a
        cap_b = len(nonconv) - b
        table = [[a, b], [cap_a, cap_b]]
        _, pval = fisher_exact(table, alternative="greater")
        or_cond = float(odds_ratio(table, kind="conditional").statistic)
        rows.append({
            "disorder": name,
            "set_size": len(gset),
            "conv_overlap": a,
            "nonconv_overlap": b,
            "gene_ratio": a / len(gset),
            "odds_ratio": or_cond,
            "pvalue": float(pval),
            "neg_log10_p": float(-np.log10(max(pval, 1e-300))),
        })

    res = pd.DataFrame(rows).sort_values("gene_ratio", ascending=False).reset_index(drop=True)
    res.to_csv(out_dir / "fig2e_disorder_enrichment.csv", index=False)

    # Plot ascending bottom-to-top so top row is SCZ (highest gene ratio)
    plot_df = res.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.0, 2.7), dpi=300)
    y_pos = np.arange(len(plot_df))
    sizes = 25.0 + 75.0 * plot_df["odds_ratio"].to_numpy()
    colors = np.clip(plot_df["neg_log10_p"].to_numpy(), 0.0, 3.5)

    sc = ax.scatter(
        plot_df["gene_ratio"].to_numpy(),
        y_pos,
        s=sizes,
        c=colors,
        cmap="Greys",
        vmin=0.0,
        vmax=3.5,
        edgecolors="none",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["disorder"].tolist(), fontsize=8.5)
    ax.set_xlim(-0.005, 0.095)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xticklabels(["0", "0.02", "0.04", "0.06", "0.08"], fontsize=8)
    ax.set_ylim(-0.6, len(plot_df) - 0.4)
    ax.set_xlabel("Gene ratio", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.22, 1.08, "e", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.055, pad=0.05, aspect=10)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.set_title(r"$-\log_{10}[P]$", fontsize=8, pad=5)

    handles = [
        plt.scatter([], [], s=25.0 + 75.0 * o, c="black", label=str(o))
        for o in [0, 1, 2]
    ]
    ax.legend(handles=handles, title="Odds ratio", title_fontsize=8, fontsize=7.5,
              loc="center left", bbox_to_anchor=(1.32, 0.5), frameon=False, labelspacing=0.8)

    fig.savefig(out_dir / "fig2e.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    by_name = res.set_index("disorder")
    write_metrics(
        out_dir,
        {
            "n_disorder_sets": int(len(res)),
            "scz_p_lt_0_05": bool(by_name.loc["SCZ", "pvalue"] < 0.05),
            "mdd_p_lt_0_05": bool(by_name.loc["MDD", "pvalue"] < 0.05),
            "scz_pvalue": round(float(by_name.loc["SCZ", "pvalue"]), 5),
            "mdd_pvalue": round(float(by_name.loc["MDD", "pvalue"]), 5),
            "scz_gene_ratio": round(float(by_name.loc["SCZ", "gene_ratio"]), 4),
            "mdd_gene_ratio": round(float(by_name.loc["MDD", "gene_ratio"]), 4),
            "scz_odds_ratio": round(float(by_name.loc["SCZ", "odds_ratio"]), 3),
            "mdd_odds_ratio": round(float(by_name.loc["MDD", "odds_ratio"]), 3),
            "disorder_rank_order_by_gene_ratio": res["disorder"].tolist(),
        },
    )


if __name__ == "__main__":
    main()
