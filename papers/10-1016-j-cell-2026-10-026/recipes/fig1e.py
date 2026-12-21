# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
# ]
# ///
"""Reproduce Figure 1E (stacked cell-type proportions across 131 caudate core donors)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _ctp_common import (
    SET3_CLASSES,
    SET3_COLORS,
    configure_matplotlib,
    core_ctp_filter,
    get_dirs,
    load_h5ad_obs,
    save_outputs,
)


def _map_1e_class(ann_class: pd.Series, ann_sub: pd.Series) -> pd.Series:
    out = pd.Series("OTHER", index=ann_class.index, dtype=object)
    out.loc[ann_class == "LGE_GABA"] = "SPN"
    out.loc[ann_class.isin(["MGE_GABA", "CGE_GABA"])] = "Interneuron"
    out.loc[ann_class == "oligodendrocyte"] = "Oligodendrocyte"
    out.loc[ann_class == "astrocyte"] = "Astrocyte"
    out.loc[ann_sub == "OPC"] = "OPC"
    out.loc[ann_class == "microglia"] = "Microglia"
    out.loc[ann_class.isin(["vascular", "VLMC"])] = "Vascular"
    return out


def _decade_bin(age: float) -> int:
    if age >= 90:
        return 90
    return int(age // 10) * 10


def main() -> None:
    data_dir, out_dir, _seed = get_dirs()
    configure_matplotlib()

    df = load_h5ad_obs(
        data_dir,
        columns=[
            "donor_internal_id",
            "age",
            "brain_region_abbreviation",
            "annotation_class",
            "annotation_sub_class",
            "annotation_most_specific",
            "metadata_exclusion_donor",
            "ctp_outlier_donor",
            "ctp_outlier_sample",
        ],
        regions=["CaH"],
    )
    df = core_ctp_filter(df, drop_na_most_specific=True)
    df = df.loc[df["region"] == "CaH"].copy()

    df["bar_class"] = _map_1e_class(df["annotation_class"], df["annotation_sub_class"])
    df = df.loc[df["bar_class"].isin(SET3_CLASSES)].copy()

    donor_age = (
        df.groupby("donor_internal_id", observed=True)["age"]
        .first()
        .astype(float)
        .rename("age")
    )
    counts = (
        df.groupby(["donor_internal_id", "bar_class"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SET3_CLASSES, fill_value=0)
    )
    fracs = counts.div(counts.sum(axis=1), axis=0)
    fracs["age"] = donor_age
    fracs["decade"] = fracs["age"].map(_decade_bin)
    fracs = fracs.reset_index().sort_values(
        ["age", "donor_internal_id"], ascending=[True, True], kind="mergesort"
    )

    decades_present = sorted(fracs["decade"].unique().tolist())
    gap = 1.4
    x_positions: list[float] = []
    decade_centers: dict[int, float] = {}
    decade_counts: dict[int, int] = {}

    cur_x = 0.0
    for dec in decades_present:
        n_dec = int((fracs["decade"] == dec).sum())
        decade_counts[dec] = n_dec
        xs_block = np.arange(n_dec, dtype=float) + cur_x
        x_positions.extend(xs_block.tolist())
        decade_centers[dec] = float(xs_block.mean())
        cur_x += n_dec + gap

    x_arr = np.asarray(x_positions, dtype=float)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    bottom = np.zeros(len(fracs), dtype=float)
    for cls in SET3_CLASSES:
        vals = fracs[cls].to_numpy(dtype=float)
        ax.bar(
            x_arr,
            vals,
            bottom=bottom,
            width=0.96,
            color=SET3_COLORS[cls],
            edgecolor="none",
            linewidth=0,
        )
        bottom += vals

    ax.set_xlim(-0.8, x_arr[-1] + 0.8)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75"], fontsize=10.0)
    ax.set_ylabel("Fraction of nuclei", fontsize=12.0, labelpad=10)

    # Label 30s..90+ beneath blocks; leave 20s strip (4 donors) unlabelled as published.
    tick_pos = [decade_centers[d] for d in decades_present if d >= 30]
    tick_lbl = ["90+" if d == 90 else f"{d}s" for d in decades_present if d >= 30]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=10.5)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.tick_params(axis="y", length=3.5, width=0.8)
    ax.set_xlabel("Donors ordered by age", fontsize=12.0, labelpad=14)
    ax.set_title("Caudate", loc="left", fontsize=14.5, pad=10, fontweight="normal")

    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    handles = [
        mpatches.Patch(facecolor=SET3_COLORS[c], edgecolor="none", label=c)
        for c in SET3_CLASSES
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=len(SET3_CLASSES),
        frameon=False,
        fontsize=10.0,
        handlelength=1.25,
        handleheight=1.25,
        columnspacing=1.2,
    )

    fig.tight_layout()
    fig.subplots_adjust(top=0.88, bottom=0.22)
    fig.text(0.015, 0.98, "E", fontsize=17, fontweight="bold", ha="left", va="top")

    metrics = {
        "n_cah_core_donors": int(len(fracs)),
        "n_stacked_cell_classes": len(SET3_CLASSES),
        "n_age_decade_blocks": len(decades_present),
        "n_donors_20s_strip": int(decade_counts.get(20, 0)),
        "n_donors_30s_strip": int(decade_counts.get(30, 0)),
        "n_donors_40s_strip": int(decade_counts.get(40, 0)),
        "n_donors_50s_strip": int(decade_counts.get(50, 0)),
        "n_donors_60s_strip": int(decade_counts.get(60, 0)),
        "n_donors_70s_strip": int(decade_counts.get(70, 0)),
        "n_donors_80s_strip": int(decade_counts.get(80, 0)),
        "n_donors_90plus_strip": int(decade_counts.get(90, 0)),
        "cah_spn_median": round(float(fracs["SPN"].median()), 4),
        "cah_oligo_median": round(float(fracs["Oligodendrocyte"].median()), 4),
    }

    save_outputs(fig, out_dir, "fig1e", metrics)


if __name__ == "__main__":
    main()
