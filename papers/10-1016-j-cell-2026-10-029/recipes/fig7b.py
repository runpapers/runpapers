# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 7B: Scaled zonal marker expression in imputed 131-donor snRNA-seq vs Slide-tags."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fig7_utils import (
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    stream_cell_zone_gene_means,
)

GENES_7B = [
    "WLS",
    "KEL",
    "STRIT1",
    "LINC00958",
    "ENSG00000259255",
    "ENSG00000258426",
    "HTR2A",
    "AMIGO2",
    "ENSG00000258181",
    "ENSG00000287925",
    "TIMP2",
    "COL21A1",
    "BAIAP3",
    "SLC5A8",
    "ENSG00000287922",
    "RXFP2",
    "LINC02045",
]
ZONES = ["1", "2", "3", "4", "5", "6"]


def _rocket_r_cmap() -> mcolors.Colormap:
    stops = ["#FDE5D4", "#F6B48F", "#ED7953", "#D83B5E", "#A11A5B", "#611F53", "#2F1436", "#0D0819"]
    return mcolors.LinearSegmentedColormap.from_list("rocket_r_pub", stops, N=256)


def _zscore_rows(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (mat - mu) / sd


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig7b")

    pop_df, n_pop_cells, n_pop_donors = stream_cell_zone_gene_means(
        data_dir / "STR_D1_Matrix_SPN_filtered.h5ad", GENES_7B, zone_col="merge_step_6"
    )
    st_df, n_st_cells, n_st_donors = stream_cell_zone_gene_means(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad", GENES_7B, zone_col="D1_Matrix_Zone"
    )

    pop_raw = pop_df[ZONES].to_numpy(dtype=np.float64)
    st_raw = st_df[ZONES].to_numpy(dtype=np.float64)

    # Interleave 12 columns and z-score jointly per gene across all 12 modality-zone columns
    # (matching the published [-1.4, +2.8] scale and snRNA-seq vs Slide-tags amplitude contrast)
    mat_12_raw = np.empty((len(GENES_7B), 12), dtype=np.float64)
    mat_12_raw[:, 0::2] = pop_raw
    mat_12_raw[:, 1::2] = st_raw
    mat_12 = _zscore_rows(mat_12_raw)

    pop_z = _zscore_rows(pop_raw)
    st_z = _zscore_rows(st_raw)
    r_all = float(stats.pearsonr(pop_z.ravel(), st_z.ravel())[0])
    peak_matches = int(np.sum(np.argmax(pop_raw, axis=1) == np.argmax(st_raw, axis=1)))
    per_gene_r = [float(stats.pearsonr(pop_z[i], st_z[i])[0]) for i in range(len(GENES_7B))]

    fig = plt.figure(figsize=(6.8, 4.4))
    ax = fig.add_axes([0.29, 0.14, 0.48, 0.80])
    cax = fig.add_axes([0.835, 0.22, 0.025, 0.68])
    ax_bar = fig.add_axes([0.29, 0.105, 0.48, 0.032], sharex=ax)

    vmin, vmax = -1.4, 2.8
    im = ax.imshow(mat_12, aspect="auto", cmap=_rocket_r_cmap(), vmin=vmin, vmax=vmax, interpolation="nearest")

    # Subtle white cell grid + dark vertical zone separators
    for r in range(len(GENES_7B) + 1):
        ax.axhline(r - 0.5, color="white", lw=0.45, alpha=0.8)
    for c in range(13):
        if c in (2, 4, 6, 8, 10):
            ax.axvline(c - 0.5, color="#222222", lw=0.9)
        else:
            ax.axvline(c - 0.5, color="white", lw=0.45, alpha=0.8)

    ax.set_yticks(np.arange(len(GENES_7B)))
    ax.set_yticklabels(GENES_7B, fontsize=8.5, fontstyle="italic")
    ax.set_ylabel("Zonal marker genes", fontsize=11, labelpad=8)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=2.5, width=0.6)
    for sp_name in ("top", "right", "bottom", "left"):
        ax.spines[sp_name].set_visible(False)

    # Bottom modality indicator bar (snRNA-seq navy, Slide-tags forest green)
    navy = "#1A1B4B"
    green = "#13652E"
    for c in range(12):
        ax_bar.add_patch(
            mpatches.Rectangle((c - 0.5, 0.0), 1.0, 1.0, facecolor=navy if c % 2 == 0 else green, edgecolor="none")
        )
    for sep in (2, 4, 6, 8, 10):
        ax_bar.axvline(sep - 0.5, color="#222222", lw=0.9)
    ax_bar.set_xlim(-0.5, 11.5)
    ax_bar.set_ylim(0.0, 1.0)
    ax_bar.set_xticks([0.5, 2.5, 4.5, 6.5, 8.5, 10.5])
    ax_bar.set_xticklabels([f"Z{i}" for i in range(1, 7)], fontsize=10)
    ax_bar.tick_params(axis="x", length=0, pad=4)
    ax_bar.set_yticks([])
    for sp_name in ("top", "right", "bottom", "left"):
        ax_bar.spines[sp_name].set_visible(False)

    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cb.ax.tick_params(labelsize=8.5, length=0)
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("Scaled expression", fontsize=9.5, labelpad=5)

    # Modality legend bottom-right
    leg_handles = [
        mpatches.Patch(facecolor=navy, label="snRNA-seq"),
        mpatches.Patch(facecolor=green, label="Slide-tags"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.06),
        frameon=False,
        fontsize=9.5,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.25,
    )

    fig.text(0.04, 0.94, "B", fontsize=16, fontweight="bold", va="top")
    fig.savefig(out_dir / "fig7b.png", dpi=250)
    plt.close(fig)

    metrics = {
        "n_genes": len(GENES_7B),
        "n_zones": 6,
        "n_pop_donors": n_pop_donors,
        "n_pop_cells": n_pop_cells,
        "n_slidetags_donors": n_st_donors,
        "n_slidetags_cells": n_st_cells,
        "pearson_r_pop_vs_slidetags": round(r_all, 4),
        "median_per_gene_r": round(float(np.median(per_gene_r)), 4),
        "peak_zone_matches": peak_matches,
        "joint_z_min": round(float(mat_12.min()), 3),
        "joint_z_max": round(float(mat_12.max()), 3),
        "per_gene_r": {g: round(v, 4) for g, v in zip(GENES_7B, per_gene_r)},
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
