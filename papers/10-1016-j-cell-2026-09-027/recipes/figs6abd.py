#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure S6A, S6B, and S6D: Subregion major-class, neuronal-class, and SPN subtype proportions."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALL_CLASSES = [
    "OPC-Oligo", "Astro-Epen", "CN LGE GABA", "Vascular", "Immune",
    "CN MGE GABA", "Cx GABA", "F M GABA", "CN CGE GABA", "F M Glut",
    "CN GABA-Glut", "M Dopa",
]
NEURONAL_CLASSES = [
    "CN LGE GABA", "CN MGE GABA", "Cx GABA", "F M GABA",
    "CN CGE GABA", "F M Glut", "CN GABA-Glut", "M Dopa",
]
SUBREGIONS = [
    ("Putamen", ["Putamen"]),
    ("Caudate", ["Caudate"]),
    ("NAc", ["NAC_shell", "NAC_core"]),
    ("GPe", ["GPe"]),
    ("GPi", ["GPi"]),
    ("White matter", ["White_matter"]),
]


def slug(s: str) -> str:
    return s.lower().replace("#", "d").replace(", ", "_").replace(" ", "_").replace("-", "_")


def main() -> None:
    data_dir, out_dir = tc.get_dirs()

    obs_parts = []
    for s in tc.MERFISH_SAMPLES:
        d = tc.load_merfish_obs(
            data_dir,
            str(s["key"]),
            ["Class", "Group", "Neighborhood", "GlobalSpatialModule_annotation"],
        )
        obs_parts.append(
            pd.DataFrame(
                {
                    "sample": str(s["label"]),
                    "Class": d["Class"],
                    "Group": d["Group"],
                    "Neighborhood": d["Neighborhood"],
                    "GSM": d["GlobalSpatialModule_annotation"],
                }
            )
        )
    obs = pd.concat(obs_parts, ignore_index=True)
    sec_order = [str(s["label"]) for s in tc.MERFISH_SAMPLES]

    metrics: dict[str, object] = {
        "n_sections": len(sec_order),
        "n_subregions": len(SUBREGIONS),
        "total_cells": int(len(obs)),
    }

    fig = plt.figure(figsize=(16.5, 11.2), dpi=300, facecolor="white")

    # =========================================================================
    # Panel S6A: Proportion of Major cell classes across 6 anatomical subregions
    # =========================================================================
    fig.text(0.008, 0.985, "A", fontsize=17, fontweight="bold", va="top")
    fig.text(0.45, 0.98, "Proportion of Major cell classes across major anatomical subregions", fontsize=13.5, ha="center", va="top")

    s6a_rows = []
    for ri, (reg_name, gsm_vals) in enumerate(SUBREGIONS):
        sub = obs[obs["GSM"].isin(gsm_vals)]
        present_secs = [sec for sec in sec_order if int((sub["sample"] == sec).sum()) > 500]
        bars = ["ALL"] + present_secs
        all_vc = sub["Class"].value_counts(normalize=True).reindex(ALL_CLASSES, fill_value=0.0) * 100.0
        # Sort classes per subregion by ALL descending (matches published S6A where NAc puts CN LGE GABA bottom)
        reg_order = all_vc.sort_values(ascending=False).index.tolist()

        mat = pd.DataFrame(index=reg_order, columns=bars, dtype=np.float64)
        mat["ALL"] = all_vc.loc[reg_order]
        for sec in present_secs:
            vc = sub[sub["sample"] == sec]["Class"].value_counts(normalize=True).reindex(reg_order, fill_value=0.0) * 100.0
            mat[sec] = vc

        ax = fig.add_axes([0.045 + ri * 0.132, 0.72, 0.112, 0.20])
        x = np.arange(len(bars))
        bottom = np.zeros(len(bars), dtype=np.float64)
        for cls in reg_order:
            vals = mat.loc[cls, bars].to_numpy(dtype=np.float64)
            ax.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLASS_CMAP_S6A[cls], edgecolor="none")
            bottom += vals
        ax.set_title(reg_name, fontsize=11, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(bars, rotation=90, fontsize=8.5)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if ri == 0:
            ax.set_ylabel("Percent (%)", fontsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for cls in ALL_CLASSES:
            metrics[f"s6a_{slug(reg_name)}_all_{slug(cls)}"] = round(float(all_vc[cls]), 3)
            s6a_rows.append({"subregion": reg_name, "class": cls, "ALL_pct": round(float(all_vc[cls]), 3)})
    pd.DataFrame(s6a_rows).to_csv(out_dir / "figs6a_subregion_major_classes.csv", index=False)

    # S6A Legend on right
    ax_la = fig.add_axes([0.84, 0.71, 0.155, 0.22])
    ax_la.set_xlim(0, 10)
    ax_la.set_ylim(0, 7.2)
    ax_la.axis("off")
    ax_la.text(5.0, 6.7, "Major cell classes", ha="center", va="center", fontsize=10.5)
    s6a_leg_left = ["CN GABA-Glut", "CN CGE GABA", "CN MGE GABA", "CN LGE GABA", "Vascular", "OPC-Oligo"]
    s6a_leg_right = ["M Dopa", "F M Glut", "Cx GABA", "F M GABA", "Immune", "Astro-Epen"]
    for ci, col_list in enumerate([s6a_leg_left, s6a_leg_right]):
        x0 = 0.0 if ci == 0 else 5.3
        for rj, cls in enumerate(col_list):
            y0 = 5.6 - rj * 0.95
            ax_la.add_patch(patches.Rectangle((x0, y0 - 0.30), 0.75, 0.60, color=tc.CLASS_CMAP_S6A[cls]))
            ax_la.text(x0 + 0.95, y0, cls, ha="left", va="center", fontsize=7.6)

    # =========================================================================
    # Panel S6B: Neuronal cell type proportions (ALL + 6 sections)
    # =========================================================================
    fig.text(0.008, 0.62, "B", fontsize=17, fontweight="bold", va="top")
    obs_neu = obs[obs["Class"].isin(NEURONAL_CLASSES)]
    b_bars = ["ALL"] + sec_order
    s6b_df = pd.DataFrame(index=NEURONAL_CLASSES, columns=b_bars, dtype=np.float64)
    s6b_df["ALL"] = obs_neu["Class"].value_counts(normalize=True).reindex(NEURONAL_CLASSES, fill_value=0.0) * 100.0
    for sec in sec_order:
        sub_n = obs_neu[obs_neu["sample"] == sec]
        s6b_df[sec] = sub_n["Class"].value_counts(normalize=True).reindex(NEURONAL_CLASSES, fill_value=0.0) * 100.0
    s6b_df.to_csv(out_dir / "figs6b_neuronal_class_proportions.csv")

    ax_b = fig.add_axes([0.055, 0.38, 0.22, 0.20])
    x = np.arange(len(b_bars))
    bottom = np.zeros(len(b_bars), dtype=np.float64)
    for cls in NEURONAL_CLASSES:
        vals = s6b_df.loc[cls, b_bars].to_numpy(dtype=np.float64)
        ax_b.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLASS_CMAP[cls], edgecolor="none")
        bottom += vals
    ax_b.set_title("Neuronal cell type proportions", fontsize=11.5, pad=6)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(b_bars, rotation=90, fontsize=8.5)
    ax_b.set_ylabel("Percent (%)", fontsize=10.5)
    ax_b.set_ylim(0, 103)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_lb = fig.add_axes([0.29, 0.38, 0.16, 0.20])
    ax_lb.set_xlim(0, 10)
    ax_lb.set_ylim(0, 8.5)
    ax_lb.axis("off")
    for idx, cls in enumerate(NEURONAL_CLASSES):
        y0 = 7.7 - idx * 0.96
        ax_lb.add_patch(patches.Rectangle((0.2, y0 - 0.3), 1.0, 0.6, color=tc.CLASS_CMAP[cls]))
        ax_lb.text(1.5, y0, cls, ha="left", va="center", fontsize=8.8)

    for bar in b_bars:
        for cls in NEURONAL_CLASSES:
            metrics[f"s6b_{slug(bar)}_{slug(cls)}"] = round(float(s6b_df.loc[cls, bar]), 3)

    # =========================================================================
    # Panel S6D: Proportion of SPN subtypes across 6 anatomical subregions
    # =========================================================================
    fig.text(0.008, 0.30, "D", fontsize=17, fontweight="bold", va="top")
    fig.text(0.45, 0.295, "Proportion of SPN across major anatomical subregions", fontsize=13.5, ha="center", va="top")

    obs_spn = obs[obs["Group"].isin(tc.SPN_GROUPS)]
    s6d_rows = []
    for ri, (reg_name, gsm_vals) in enumerate(SUBREGIONS):
        sub = obs_spn[obs_spn["GSM"].isin(gsm_vals)]
        present_secs = [sec for sec in sec_order if int((obs[(obs["GSM"].isin(gsm_vals)) & (obs["sample"] == sec)]).shape[0]) > 500]
        bars = ["ALL"] + present_secs
        all_vc = sub["Group"].value_counts(normalize=True).reindex(tc.SPN_GROUPS, fill_value=0.0) * 100.0
        # Per-region descending ALL order matches published Figure S6D
        reg_order = all_vc.sort_values(ascending=False).index.tolist()

        mat = pd.DataFrame(index=reg_order, columns=bars, dtype=np.float64)
        mat["ALL"] = all_vc.loc[reg_order]
        for sec in present_secs:
            sub_s = sub[sub["sample"] == sec]
            if len(sub_s) > 0:
                vc = sub_s["Group"].value_counts(normalize=True).reindex(reg_order, fill_value=0.0) * 100.0
            else:
                vc = pd.Series(0.0, index=reg_order)
            mat[sec] = vc

        ax = fig.add_axes([0.045 + ri * 0.132, 0.06, 0.112, 0.20])
        x = np.arange(len(bars))
        bottom = np.zeros(len(bars), dtype=np.float64)
        for grp in reg_order:
            vals = mat.loc[grp, bars].to_numpy(dtype=np.float64)
            ax.bar(x, vals, width=0.98, bottom=bottom, color=tc.CLUSTER_CMAP[grp], edgecolor="none")
            bottom += vals
        ax.set_title(reg_name, fontsize=11, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(bars, rotation=90, fontsize=8.5)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if ri == 0:
            ax.set_ylabel("Percent (%)", fontsize=10.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for grp in tc.SPN_GROUPS:
            metrics[f"s6d_{slug(reg_name)}_all_{slug(tc.to_short_group(grp))}"] = round(float(all_vc[grp]), 3)
            s6d_rows.append({"subregion": reg_name, "spn_subtype": tc.to_final_group(grp), "ALL_pct": round(float(all_vc[grp]), 3)})
    pd.DataFrame(s6d_rows).to_csv(out_dir / "figs6d_subregion_spn_subtypes.csv", index=False)

    # S6D Legend on right
    ax_ld = fig.add_axes([0.84, 0.05, 0.155, 0.22])
    ax_ld.set_xlim(0, 10)
    ax_ld.set_ylim(0, 10.2)
    ax_ld.axis("off")
    ax_ld.text(5.0, 9.7, "SPN subtypes", ha="center", va="center", fontsize=10.5)
    s6d_leg = [
        "STRv D1 MSN", "STRv D1 NUDAP MSN", "STRv D2 MSN", "STRd D2 StrioMat Hybrid MSN",
        "STR D1D2 Hybrid MSN", "STRd D1 Striosome MSN", "STRd D1 Matrix MSN",
        "STRd D2 Striosome MSN", "STRd D2 Matrix MSN",
    ]
    for idx, grp in enumerate(s6d_leg):
        y0 = 8.7 - idx * 0.98
        ax_ld.add_patch(patches.Rectangle((0.1, y0 - 0.30), 0.85, 0.60, color=tc.CLUSTER_CMAP[grp]))
        ax_ld.text(1.15, y0, tc.to_final_group(grp), ha="left", va="center", fontsize=7.8)

    tc.save_figure(out_dir, "figs6abd", fig)
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
