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
"""Reproduce Figure 2F: Odds ratio of 7 disorder gene sets across minimum shared TF perturbations (2..5)."""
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

DISORDER_ORDER = ["AD", "ADHD", "MDD", "NDD", "ASD", "BP", "SCZ"]
DISORDER_COLORS = {
    "AD": "#C0392B",
    "ADHD": "#2471A3",
    "MDD": "#6C6BA8",
    "NDD": "#6495AB",
    "ASD": "#E67E22",
    "BP": "#278246",
    "SCZ": "#F7DC6F",
}


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    df = load_table_s5(data_dir)
    disease_sets = load_disease_sets(data_dir)
    freq = df.groupby("genes")["Target.Gene"].nunique()

    thresholds = [2, 3, 4, 5]
    rows = []
    for t in thresholds:
        fg = set(freq[freq >= t].index.tolist())
        bg = set(freq[freq < t].index.tolist())
        for name in DISORDER_ORDER:
            gset = disease_sets[name]
            a = len(gset & fg)
            b = len(gset & bg)
            cap_a = len(fg) - a
            cap_b = len(bg) - b
            table = [[a, b], [cap_a, cap_b]]
            _, pval = fisher_exact(table, alternative="greater")
            or_cond = float(odds_ratio(table, kind="conditional").statistic)
            rows.append({
                "disorder": name,
                "min_tfs": t,
                "fg_overlap": a,
                "bg_overlap": b,
                "fg_total": len(fg),
                "bg_total": len(bg),
                "odds_ratio": or_cond,
                "pvalue": float(pval),
            })

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "fig2f_odds_ratio_curves.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.4, 2.8), dpi=300)
    for name in DISORDER_ORDER:
        sub = res[res["disorder"] == name].sort_values("min_tfs")
        ax.plot(
            sub["min_tfs"],
            sub["odds_ratio"],
            marker="o",
            markersize=4.5,
            linewidth=1.5,
            color=DISORDER_COLORS[name],
            label=name,
        )

    ax.set_xticks(thresholds)
    ax.set_xlim(1.7, 5.3)
    ax.set_ylim(-0.8, 23.0)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Minimum number of TF\nperturbations", fontsize=9)
    ax.set_ylabel("Odds ratio", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=2, loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=8, columnspacing=1.0)
    ax.text(-0.24, 1.08, "f", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig2f.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    scz_ors = res[res["disorder"] == "SCZ"].sort_values("min_tfs")["odds_ratio"].tolist()
    mdd_ors = res[res["disorder"] == "MDD"].sort_values("min_tfs")["odds_ratio"].tolist()
    scz_mono = all(scz_ors[i] < scz_ors[i + 1] for i in range(len(scz_ors) - 1))

    write_metrics(
        out_dir,
        {
            "n_thresholds": len(thresholds),
            "scz_or_at_min5": round(float(scz_ors[-1]), 3),
            "mdd_or_at_min5": round(float(mdd_ors[-1]), 3),
            "scz_or_series": [round(float(x), 3) for x in scz_ors],
            "mdd_or_series": [round(float(x), 3) for x in mdd_ors],
            "scz_or_monotonic_increase": bool(scz_mono),
        },
    )


if __name__ == "__main__":
    main()
