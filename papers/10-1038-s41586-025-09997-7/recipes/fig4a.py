# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Reproduce Figure 4A: Stage-resolved alluvial stacked barplots of clonal cluster fractions."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import CLUSTER_COLORS, CLUSTER_ORDER, DONORS_8, STAGES_6

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    ("non-targeting", "NT"),
    ("NR2E1", "NR2E1 KD"),
    ("ARX", "ARX KD"),
    ("SOX2", "SOX2 KD"),
    ("ZNF219", "ZNF219 KD"),
    ("NEUROD2", "NEUROD2 KD"),
]

# Stack from bottom (Oligo-biased) to top (RG-biased) matching ggplot2 geom_col + geom_flow
STACK_ORDER = list(reversed(CLUSTER_ORDER))


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    obs = clones.obs[
        (clones.obs["species"].astype(str) == "human")
        & (clones.obs["batch"].astype(str).isin(DONORS_8))
    ].copy()
    obs["stage"] = obs["batch"].astype(str).str.split("#").str[0]
    obs["Gene_target"] = obs["Gene_target"].astype(str)
    obs["Clonal cluster"] = obs["Clonal cluster"].astype(str)

    all_rows = []
    pct_tables: dict[str, pd.DataFrame] = {}

    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(14.8, 2.35), dpi=300)
    bar_w = 0.50
    xs = np.arange(len(STAGES_6), dtype=float)

    for ax, (cond_key, title) in zip(axes, CONDITIONS):
        sub = obs[obs["Gene_target"] == cond_key]
        ct = (
            sub.groupby(["stage", "Clonal cluster"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=STAGES_6, columns=CLUSTER_ORDER, fill_value=0)
        )
        pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        pct_tables[cond_key] = pct

        for st in STAGES_6:
            for cl in CLUSTER_ORDER:
                all_rows.append({
                    "condition": title,
                    "stage": st,
                    "clonal_cluster": cl,
                    "count": int(ct.loc[st, cl]),
                    "percentage": round(float(pct.loc[st, cl]), 4),
                })

        # Compute cumulative bottom/top bounds per stage for alluvial flows and bars
        bottoms = np.zeros((len(STACK_ORDER), len(STAGES_6)), dtype=float)
        tops = np.zeros((len(STACK_ORDER), len(STAGES_6)), dtype=float)
        cum = np.zeros(len(STAGES_6), dtype=float)
        for k, cl in enumerate(STACK_ORDER):
            vals = pct[cl].to_numpy(dtype=float)
            bottoms[k] = cum
            cum = cum + vals
            tops[k] = cum

        # Linear alluvial ribbons between adjacent stages
        for k, cl in enumerate(STACK_ORDER):
            col = CLUSTER_COLORS[cl]
            for s in range(len(STAGES_6) - 1):
                x0 = xs[s] + bar_w / 2.0
                x1 = xs[s + 1] - bar_w / 2.0
                poly = Polygon(
                    [
                        (x0, bottoms[k, s]),
                        (x1, bottoms[k, s + 1]),
                        (x1, tops[k, s + 1]),
                        (x0, tops[k, s]),
                    ],
                    closed=True,
                    facecolor=col,
                    edgecolor="#111111",
                    linewidth=0.45,
                    alpha=0.50,
                    zorder=1,
                )
                ax.add_patch(poly)

        # Stacked bars
        for k, cl in enumerate(STACK_ORDER):
            ax.bar(
                xs,
                tops[k] - bottoms[k],
                bottom=bottoms[k],
                width=bar_w,
                color=CLUSTER_COLORS[cl],
                edgecolor="#111111",
                linewidth=0.55,
                zorder=2,
            )

        ax.set_title(title, fontsize=9.0, loc="left", pad=5)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=7.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(STAGES_6, rotation=45, ha="right", fontsize=7.8)
        ax.set_xlim(-0.45, len(STAGES_6) - 0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "stage_clonal_fractions.csv", index=False)

    fig.subplots_adjust(left=0.035, right=0.99, top=0.84, bottom=0.22, wspace=0.32)
    fig.savefig(OUT_DIR / "fig4a.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4a.pdf")
    plt.close(fig)

    nt_pct = pct_tables["non-targeting"]
    nr2e1_pct = pct_tables["NR2E1"]
    arx_pct = pct_tables["ARX"]

    metrics = {
        "n_stages": len(STAGES_6),
        "n_conditions": len(CONDITIONS),
        "nt_gw16_en_biased_pct": round(float(nt_pct.loc["GW16", "EN-biased"]), 2),
        "nt_gw22_in_biased_pct": round(float(nt_pct.loc["GW22", "IN-biased"]), 2),
        "gw19_arx_lt_nt_lt_nr2e1_in_biased": bool(
            arx_pct.loc["GW19", "IN-biased"]
            < nt_pct.loc["GW19", "IN-biased"]
            < nr2e1_pct.loc["GW19", "IN-biased"]
        ),
        "gw22_nr2e1_gt_nt_oligo_biased": bool(
            nr2e1_pct.loc["GW22", "Oligo-biased"] > nt_pct.loc["GW22", "Oligo-biased"]
        ),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
