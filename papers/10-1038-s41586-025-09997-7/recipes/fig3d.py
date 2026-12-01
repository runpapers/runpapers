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
"""Reproduce Figure 3D: UpSet plot of multi-class compositions in human multicellular clones."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELLTYPE_TO_CLASS = {
    "RG-Astro": "Radial glia",
    "RG_DIV": "Radial glia",
    "EN": "Excitatory neurons",
    "EN_ImN": "Excitatory neurons",
    "IPC_EN": "Excitatory neurons",
    "IN": "Inhibitory neurons",
    "IPC_IN": "Inhibitory neurons",
    "OPC-Oligo": "Oligodendrocytes",
}

CLASSES_ORDERED = [
    "Oligodendrocytes",
    "Inhibitory neurons",
    "Excitatory neurons",
    "Radial glia",
]


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    n_human_clones = int(hc.n_obs)

    var_names = [str(v) for v in hc.var_names]
    counts = np.asarray(hc.layers["counts"], dtype=np.int64)

    present = pd.DataFrame(index=hc.obs_names)
    for cls in CLASSES_ORDERED:
        cols = [i for i, v in enumerate(var_names) if CELLTYPE_TO_CLASS.get(v) == cls]
        present[cls] = counts[:, cols].sum(axis=1) > 0

    set_sizes = present.sum(axis=0)
    # Match ComplexHeatmap::make_comb_mat(..., mode="intersect"), comb_degree >= 2,
    # ordered by (degree ascending, intersection size descending)
    rows = []
    for deg in (2, 3, 4):
        for comb in itertools.combinations(CLASSES_ORDERED, deg):
            size = int(present[list(comb)].all(axis=1).sum())
            rows.append({
                "degree": deg,
                "combination": "+".join(comb),
                "classes": comb,
                "intersection_size": size,
                "pct_of_all_clones": round(size / n_human_clones * 100.0, 3),
            })

    comb_df = pd.DataFrame(rows).sort_values(
        by=["degree", "intersection_size"], ascending=[True, False]
    ).reset_index(drop=True)
    comb_df.drop(columns=["classes"]).to_csv(OUT_DIR / "upset_intersections.csv", index=False)

    set_df = pd.DataFrame({
        "cell_class": CLASSES_ORDERED,
        "set_size": [int(set_sizes[c]) for c in CLASSES_ORDERED],
    })
    set_df.to_csv(OUT_DIR / "upset_set_sizes.csv", index=False)

    # Plot UpSet layout matching Figure 3D (ComplexHeatmap UpSet)
    fig = plt.figure(figsize=(6.4, 4.6), dpi=300)
    gs = GridSpec(
        2,
        2,
        width_ratios=[3.6, 1.35],
        height_ratios=[2.3, 1.25],
        hspace=0.08,
        wspace=0.06,
    )
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[1, 0], sharex=ax_bar)
    ax_set = fig.add_subplot(gs[1, 1], sharey=ax_mat)

    x = np.arange(len(comb_df))
    ax_bar.bar(x, comb_df["intersection_size"], width=0.62, color="#000000")
    ax_bar.set_ylabel("Intersection\nsize", fontsize=9)
    ax_bar.set_ylim(0, 3200)
    ax_bar.set_yticks([0, 1000, 2000, 3000])
    ax_bar.set_yticklabels(["0", "1,000", "2,000", "3,000"], fontsize=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)

    # Dot-and-line matrix (top row = Oligodendrocytes, bottom row = Radial glia)
    y_pos = np.arange(len(CLASSES_ORDERED))[::-1]  # 3, 2, 1, 0
    cls_to_y = dict(zip(CLASSES_ORDERED, y_pos))
    for i, cls in enumerate(CLASSES_ORDERED):
        y = cls_to_y[cls]
        if i % 2 == 1:
            ax_mat.axhspan(y - 0.5, y + 0.5, color="#f2f2f2", zorder=0)

    for xi, row in comb_df.iterrows():
        active_ys = sorted([cls_to_y[c] for c in row["classes"]])
        ax_mat.plot([xi, xi], [active_ys[0], active_ys[-1]], color="#111111", lw=1.4, zorder=2)
        for cls in CLASSES_ORDERED:
            y = cls_to_y[cls]
            if cls in row["classes"]:
                ax_mat.scatter([xi], [y], s=44, facecolor="#111111", edgecolor="#111111", lw=0.7, zorder=3)
            else:
                ax_mat.scatter([xi], [y], s=44, facecolor="#d0d0d0", edgecolor="#333333", lw=0.7, zorder=2)

    ax_mat.set_xlim(-0.6, len(comb_df) - 0.4)
    ax_mat.set_ylim(-0.6, len(CLASSES_ORDERED) - 0.4)
    ax_mat.set_yticks([cls_to_y[c] for c in CLASSES_ORDERED])
    ax_mat.set_yticklabels(CLASSES_ORDERED, fontsize=8.5)
    ax_mat.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_mat.tick_params(axis="y", length=0)
    for spine in ax_mat.spines.values():
        spine.set_visible(False)

    # Set-size horizontal bars on the right
    bar_ys = [cls_to_y[c] for c in CLASSES_ORDERED]
    bar_ws = [int(set_sizes[c]) for c in CLASSES_ORDERED]
    ax_set.barh(bar_ys, bar_ws, height=0.62, color="#000000")
    ax_set.set_xlim(0, 6200)
    ax_set.set_xticks([0, 2000, 4000])
    ax_set.set_xticklabels(["0", "2,000", "4,000"], rotation=90, fontsize=8)
    ax_set.set_xlabel("Set size", fontsize=9)
    ax_set.spines["top"].set_visible(False)
    ax_set.spines["right"].set_visible(False)
    ax_set.spines["left"].set_visible(False)
    ax_set.tick_params(axis="y", left=False, labelleft=False)

    fig.subplots_adjust(left=0.25, right=0.97, top=0.95, bottom=0.18)
    fig.savefig(OUT_DIR / "fig3d.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3d.pdf")
    plt.close(fig)

    def combo_count(target: set[str]) -> int:
        m = comb_df["classes"].apply(lambda c: set(c) == target)
        return int(comb_df.loc[m, "intersection_size"].iloc[0])

    rg_en_cnt = combo_count({"Radial glia", "Excitatory neurons"})
    rg_in_cnt = combo_count({"Radial glia", "Inhibitory neurons"})
    en_in_cnt = combo_count({"Excitatory neurons", "Inhibitory neurons"})

    metrics = {
        "n_human_multicellular_clones": n_human_clones,
        "n_cell_classes_plotted": len(CLASSES_ORDERED),
        "rg_en_intersection_count": rg_en_cnt,
        "rg_in_intersection_count": rg_in_cnt,
        "en_in_intersection_count": en_in_cnt,
        "rg_en_multiclass_pct": round(rg_en_cnt / n_human_clones * 100.0, 2),
        "rg_in_multiclass_pct": round(rg_in_cnt / n_human_clones * 100.0, 2),
        "en_in_multiclass_pct": round(en_in_cnt / n_human_clones * 100.0, 2),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
