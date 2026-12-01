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
"""Reproduce Figure 1B-C: UMAPs of Day 0 and Day 7 cells by class, individual, sex, and timepoint."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import data_out_dirs, read_h5ad_meta, write_metrics

# Published Fig. 1B palettes matching Nature PDF legend colors
CLASS_COLORS = {
    "Excitatory Neurons": "#77BAB1",
    "Inhibitory Neurons": "#AEADCA",
    "Microglia": "#6DA9CF",
    "Oligodendrocytes": "#9AC471",
    "Radial Glia": "#CFD1D0",
    "Technical": "#BBD7BB",
    "Vascular": "#F6EA72",
}

INDIVIDUAL_COLORS = {
    "GW16#130-F": "#77BAB1",
    "GW16#172-F": "#6DA9CF",
    "GW18#140-M": "#CFD1D0",
    "GW18#151-F": "#F6EA72",
}

SEX_COLORS = {
    "F": "#77BAB1",
    "M": "#F6EA72",
}


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    obs, obsm, _, _ = read_h5ad_meta(
        data_dir / "GSE284197_screen.h5ad",
        obs_cols=["class", "individual", "sex", "timepoint", "supervised_name"],
        obsm_keys=["X_umap"],
    )
    umap = obsm["X_umap"]

    d0_mask = (obs["timepoint"].astype(str) == "D0").to_numpy()
    d7_mask = (obs["timepoint"].astype(str) == "D7").to_numpy()
    day0_cells = int(d0_mask.sum())
    day7_cells = int(d7_mask.sum())
    day0_inds = int(obs.loc[d0_mask, "individual"].astype(str).nunique())
    day7_inds = int(obs.loc[d7_mask, "individual"].astype(str).nunique())
    day0_rg_class_pct = float((obs.loc[d0_mask, "class"].astype(str) == "Radial Glia").mean() * 100.0)
    day0_rg_div_pct = float((obs.loc[d0_mask, "supervised_name"].astype(str) == "RG_DIV").mean() * 100.0)

    # Permute plotting order so overlapping categories mix cleanly like Scanpy
    order = rng.permutation(len(obs))
    u_ord = umap[order]

    fig, axes = plt.subplots(5, 1, figsize=(4.2, 10.5), dpi=300)
    plt.subplots_adjust(left=0.04, right=0.58, top=0.96, bottom=0.02, hspace=0.22)

    # Panel 1B: Class, Individual, Sex with published palettes
    panels_1b = [
        ("Class", "class", CLASS_COLORS, {
            "Excitatory Neurons": "Excitatory neurons",
            "Inhibitory Neurons": "Inhibitory neurons",
            "Microglia": "Microglia",
            "Oligodendrocytes": "Oligodendrocytes",
            "Radial Glia": "Radial glia",
            "Technical": "Technical",
            "Vascular": "Vascular",
        }),
        ("Individual", "individual", INDIVIDUAL_COLORS, {
            "GW16#130-F": "GW16 130-F",
            "GW16#172-F": "GW16 172-F",
            "GW18#140-M": "GW18 140-M",
            "GW18#151-F": "GW18 151-F",
        }),
        ("Sex", "sex", SEX_COLORS, {"F": "Female", "M": "Male"}),
    ]

    for ax, (title, col, cmap, rename) in zip(axes[:3], panels_1b):
        vals = obs[col].astype(str).to_numpy()[order]
        cats = sorted(rename.keys())
        colors = [cmap[v] for v in vals]
        ax.scatter(u_ord[:, 0], u_ord[:, 1], c=colors, s=0.15, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=9, fontweight="bold", pad=2)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", markersize=4.5,
                       markerfacecolor=cmap[c], markeredgecolor="none", label=rename[c])
            for c in cats
        ]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  frameon=False, fontsize=7.5, handletextpad=0.3, labelspacing=0.35)

    # Panel 1C: Differentiation day 0 and day 7 highlight UMAPs
    for ax, (title, mask) in zip(axes[3:], [("Differentiation day 0", d0_mask), ("Differentiation day 7", d7_mask)]):
        bg = ~mask
        ax.scatter(umap[bg, 0], umap[bg, 1], c="#D9D9D9", s=0.15, linewidths=0, rasterized=True)
        ax.scatter(umap[mask, 0], umap[mask, 1], c="#D62728", s=0.22, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=9, fontweight="bold", pad=2)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    axes[0].text(-0.08, 1.06, "b", transform=axes[0].transAxes, fontsize=12, fontweight="bold", va="top")
    axes[3].text(-0.08, 1.06, "c", transform=axes[3].transAxes, fontsize=12, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig1bc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = (
        obs.groupby(["timepoint", "individual", "sex", "class"], observed=True)
        .size()
        .reset_index(name="n_cells")
    )
    summary.to_csv(out_dir / "fig1bc_summary.csv", index=False)

    write_metrics(
        out_dir,
        {
            "day0_cells": day0_cells,
            "day0_individuals": day0_inds,
            "day7_cells": day7_cells,
            "day7_individuals": day7_inds,
            "total_cells": int(len(obs)),
            "day0_cycling_rg_pct": round(day0_rg_class_pct, 2),
            "day0_rg_div_only_pct": round(day0_rg_div_pct, 2),
        },
    )


if __name__ == "__main__":
    main()
