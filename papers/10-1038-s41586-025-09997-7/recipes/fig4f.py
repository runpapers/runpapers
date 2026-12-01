# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 4F: Donor median clonal pseudotime boxplots and paired Wilcoxon tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import DONORS_8, compute_clonal_pseudotime

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

COND_ORDER = [
    ("non-targeting", "NT", "#e64b35"),
    ("NR2E1", "NR2E1", "#4dbbd5"),
    ("ARX", "ARX", "#00a087"),
    ("SOX2", "SOX2", "#3c5488"),
    ("ZNF219", "ZNF219", "#f39b7f"),
    ("NEUROD2", "NEUROD2", "#8491b4"),
]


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
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    pt_all, _, _ = compute_clonal_pseudotime(
        np.asarray(hc.obsm["X_umap"], dtype=np.float64),
        hc.obs["Clonal cluster"].astype(str).to_numpy(),
        seed=1234,
    )

    obs = hc.obs.copy()
    obs["batch"] = obs["batch"].astype(str)
    obs["Gene_target"] = obs["Gene_target"].astype(str)
    obs["pseudotime"] = pt_all

    sub8 = obs[obs["batch"].isin(DONORS_8)].copy()
    donor_meds = sub8.groupby(["batch", "Gene_target"])["pseudotime"].median().unstack()
    donor_meds = donor_meds.loc[DONORS_8]
    donor_meds.to_csv(OUT_DIR / "donor_median_pseudotime.csv")

    nt_vals = donor_meds["non-targeting"].to_numpy(dtype=float)

    stat_rows = []
    pvals: dict[str, float] = {}
    meds: dict[str, float] = {"NT": float(np.median(nt_vals))}
    for key, label, _ in COND_ORDER[1:]:
        vals = donor_meds[key].to_numpy(dtype=float)
        res = wilcoxon(nt_vals, vals, alternative="two-sided", method="exact")
        p = float(res.pvalue)
        pvals[label] = p
        meds[label] = float(np.median(vals))
        stat_rows.append({
            "tf": label,
            "n_donors": len(DONORS_8),
            "nt_median": float(np.median(nt_vals)),
            "tf_median": float(np.median(vals)),
            "mean_delta": float(np.mean(vals - nt_vals)),
            "wilcoxon_stat": float(res.statistic),
            "wilcoxon_p_exact": p,
        })
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "wilcoxon_pseudotime_stats.csv", index=False)

    # Horizontal boxplots + overlaid donor points matching published Figure 4F
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
    ys = np.arange(len(COND_ORDER), dtype=float)
    data_list = [donor_meds[k].to_numpy(dtype=float) for k, _, _ in COND_ORDER]

    bp = ax.boxplot(
        data_list,
        positions=ys,
        orientation="horizontal",
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.1},
        boxprops={"edgecolor": "#222222", "linewidth": 0.9},
        whiskerprops={"color": "#222222", "linewidth": 0.9},
        capprops={"color": "#222222", "linewidth": 0.0},
    )
    for box, (_, _, col) in zip(bp["boxes"], COND_ORDER):
        box.set_facecolor(col)
        box.set_alpha(0.82)

    # Beeswarm-like slight vertical separation for overlapping points
    for yi, (vals, (_, _, col)) in enumerate(zip(data_list, COND_ORDER)):
        order = np.argsort(vals)
        offsets = np.zeros(len(vals))
        for k in range(1, len(vals)):
            if abs(vals[order[k]] - vals[order[k - 1]]) < 0.25:
                offsets[order[k]] = -0.11 if offsets[order[k - 1]] >= 0 else 0.11
        ax.scatter(
            vals,
            np.full(len(vals), yi) + offsets,
            facecolor=col,
            edgecolor="#111111",
            linewidth=0.7,
            s=38,
            zorder=4,
        )

    # Right-side significance brackets vs NT (matching Fig. 4F)
    x_max = float(max(v.max() for v in data_list))
    bracket_x = x_max + 0.55
    for idx_cond, label in [(1, "NR2E1"), (2, "ARX"), (4, "ZNF219")]:
        stars = p_to_stars(pvals[label])
        if stars:
            ax.plot(
                [bracket_x - 0.18, bracket_x, bracket_x, bracket_x - 0.18],
                [0, 0, idx_cond, idx_cond],
                color="#222222",
                lw=0.85,
            )
            ax.text(
                bracket_x + 0.16,
                0.5 * idx_cond,
                stars,
                ha="left",
                va="center",
                rotation=90,
                fontsize=9.5,
            )
            bracket_x += 0.65

    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in COND_ORDER], fontsize=9)
    ax.set_xlabel("Pseudotime", fontsize=9.5)
    ax.set_xlim(0.5, bracket_x + 0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4f.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4f.pdf")
    plt.close(fig)

    metrics = {
        "n_paired_individuals": len(DONORS_8),
        "p_nr2e1_vs_nt": round(pvals["NR2E1"], 6),
        "p_arx_vs_nt": round(pvals["ARX"], 6),
        "p_sox2_vs_nt": round(pvals["SOX2"], 6),
        "p_znf219_vs_nt": round(pvals["ZNF219"], 6),
        "p_neurod2_vs_nt": round(pvals["NEUROD2"], 6),
        "nr2e1_gt_nt_gt_arx_median_pt": bool(meds["NR2E1"] > meds["NT"] > meds["ARX"]),
        "arx_lower_than_nt": bool(meds["ARX"] < meds["NT"]),
        "arx_significant_lt_005": bool(pvals["ARX"] < 0.05),
        "znf219_gt_nt_and_lt_005": bool(meds["ZNF219"] > meds["NT"] and pvals["ZNF219"] < 0.05),
        "sox2_and_neurod2_nonsignificant": bool(pvals["SOX2"] >= 0.05 and pvals["NEUROD2"] >= 0.05),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
