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
"""Reproduce Figure 1D: Supervised cell-type UMAP and D0/D7 per-donor stacked barplots."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import SUPERVISED_COLORS, data_out_dirs, read_h5ad_meta, write_metrics


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    obs, obsm, _, _ = read_h5ad_meta(
        data_dir / "GSE284197_screen.h5ad",
        obs_cols=["supervised_name", "individual", "timepoint", "class"],
        obsm_keys=["X_umap"],
    )
    umap = obsm["X_umap"]

    order = rng.permutation(len(obs))
    u_ord = umap[order]
    sn_ord = obs["supervised_name"].astype(str).to_numpy()[order]
    cols_ord = [SUPERVISED_COLORS[v] for v in sn_ord]

    fig = plt.figure(figsize=(6.4, 7.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[2.4, 1.0], hspace=0.22, wspace=0.25)

    ax_u = fig.add_subplot(gs[0, :])
    ax_u.scatter(u_ord[:, 0], u_ord[:, 1], c=cols_ord, s=0.2, linewidths=0, rasterized=True)
    ax_u.set_aspect("equal", adjustable="datalim")
    ax_u.axis("off")
    ax_u.text(-0.02, 1.02, "d", transform=ax_u.transAxes, fontsize=12, fontweight="bold", va="top")

    # Four grouped legends matching the published layout around the UMAP
    legend_groups = [
        ("Excitatory", ["IPC_EN", "EN_ImN", "EN"], (0.02, 0.98), "upper left"),
        ("Radial glia/glia", ["RG-Astro", "RG_DIV", "OPC-Oligo"], (0.98, 0.98), "upper right"),
        ("Others", ["Technical", "Vasc", "MG"], (0.02, 0.04), "lower left"),
        ("Inhibitory", ["IPC_IN", "IN"], (0.98, 0.04), "lower right"),
    ]
    for title, items, xy, loc in legend_groups:
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", markersize=5,
                       markerfacecolor=SUPERVISED_COLORS[k], markeredgecolor="none", label=k)
            for k in items
        ]
        leg = ax_u.legend(
            handles=handles, title=title, title_fontsize=8, fontsize=7.5,
            loc=loc, bbox_to_anchor=xy, frameon=False, handletextpad=0.3, labelspacing=0.25,
        )
        leg._legend_box.align = "left"
        ax_u.add_artist(leg)

    # Bottom stacked barplots: D0 and D7 across the 4 individuals
    donors = ["GW16#130-F", "GW16#172-F", "GW18#140-M", "GW18#151-F"]
    donor_labels = ["GW16 130-F", "GW16 172-F", "GW18 140-M", "GW18 151-F"]
    # dittoSeq stacks in alphabetical order from top to bottom (bottom-up reversed)
    stack_order = sorted(SUPERVISED_COLORS.keys(), reverse=True)

    rows_table = []
    for ax_b, tp, title in [(fig.add_subplot(gs[1, 0]), "D0", "Differentiation D0"),
                            (fig.add_subplot(gs[1, 1]), "D7", "Differentiation D7")]:
        sub = obs[obs["timepoint"].astype(str) == tp]
        ct = pd.crosstab(sub["individual"].astype(str), sub["supervised_name"].astype(str))
        ct = ct.reindex(index=donors, columns=sorted(SUPERVISED_COLORS.keys()), fill_value=0)
        frac = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        for d in donors:
            for k in sorted(SUPERVISED_COLORS.keys()):
                rows_table.append({"timepoint": tp, "individual": d, "supervised_name": k,
                                   "n_cells": int(ct.loc[d, k]), "fraction": float(frac.loc[d, k])})
        x = np.arange(len(donors))
        bottom = np.zeros(len(donors))
        for k in stack_order:
            vals = frac[k].to_numpy()
            ax_b.bar(x, vals, bottom=bottom, width=0.72, color=SUPERVISED_COLORS[k], edgecolor="none")
            bottom += vals
        ax_b.set_title(title, fontsize=9, fontweight="bold", pad=4)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(donor_labels, rotation=45, ha="right", fontsize=7.5)
        ax_b.set_ylim(0, 1.02)
        ax_b.set_yticks([0, 0.5, 1.0])
        ax_b.tick_params(axis="y", labelsize=7.5)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)

    fig.savefig(out_dir / "fig1d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(rows_table).to_csv(out_dir / "fig1d_donor_fractions.csv", index=False)

    d0 = obs[obs["timepoint"].astype(str) == "D0"]
    d7 = obs[obs["timepoint"].astype(str) == "D7"]
    write_metrics(
        out_dir,
        {
            "n_supervised_cell_types": int(obs["supervised_name"].astype(str).nunique()),
            "day0_donor_count": int(d0["individual"].astype(str).nunique()),
            "day7_donor_count": int(d7["individual"].astype(str).nunique()),
            "day0_rg_div_pct": round(float((d0["supervised_name"].astype(str) == "RG_DIV").mean() * 100.0), 2),
            "day0_rg_class_pct": round(float((d0["class"].astype(str) == "Radial Glia").mean() * 100.0), 2),
        },
    )


if __name__ == "__main__":
    main()
