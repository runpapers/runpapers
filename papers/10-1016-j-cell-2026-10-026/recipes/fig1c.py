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
"""Reproduce Figure 1C (global 2D UMAP of ~3.9M singlet human brain nuclei)."""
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

import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from _ctp_common import (
    configure_matplotlib,
    get_dirs,
    read_h5_obs_column,
    save_outputs,
)

# Exact published UMAP color palette sampled directly from the 300-DPI reference crop.
CORTICAL_GRAY = "#e5e5e5"
SPN_LIGHT_TEAL = "#b0ddd5"
SPN_TEAL = "#96d2c7"
OLIGO_LAVENDER = "#bebbdb"
ASTRO_CORAL = "#ec7f71"
OPC_BLUE = "#86b2d5"
MICRO_ORANGE = "#f5b15c"
VASC_GREEN = "#b7d667"
STR_INT_YELLOW = "#faf6b1"
EPENDYMAL_PINK = "#f5bfb8"

SUBCLASS_TO_COLOR = {
    # Cortical neurons (light gray)
    "DFC_L23_IT_glut": CORTICAL_GRAY,
    "DFC_L4_IT_glut": CORTICAL_GRAY,
    "DFC_L5_IT_glut": CORTICAL_GRAY,
    "DFC_L6_IT_glut": CORTICAL_GRAY,
    "DFC_L6_CT_L6b_glut": CORTICAL_GRAY,
    "DFC_L6_IT_CAR3_glut": CORTICAL_GRAY,
    "DFC_L56_NP_glut": CORTICAL_GRAY,
    "DFC_L5_ET_glut": CORTICAL_GRAY,
    "DFC_CGE_GABA": CORTICAL_GRAY,
    "DFC_MGE_GABA": CORTICAL_GRAY,
    "out_of_scope_neuron": CORTICAL_GRAY,
    # SPNs (two-tone teal matching published lobes)
    "STR_D2_SPN": SPN_LIGHT_TEAL,
    "STR_D1_SPN": SPN_TEAL,
    "STR_D1D2_eccentric_SPN": SPN_TEAL,
    "STRv_D1_NUDAP_SPN": SPN_TEAL,
    "STR_D2_SMYD2-HTR7_SPN": SPN_TEAL,
    "extreme_ventral_SPN-ICj": SPN_TEAL,
    # Glia and vascular
    "oligodendrocyte": OLIGO_LAVENDER,
    "astrocyte": ASTRO_CORAL,
    "OPC": OPC_BLUE,
    "COP": OPC_BLUE,
    "microglia": MICRO_ORANGE,
    "BAM": MICRO_ORANGE,
    "monocyte": MICRO_ORANGE,
    "vascular": VASC_GREEN,
    "VLMC": VASC_GREEN,
    # Striatal interneurons
    "FS_PTHLH-PVALB_GABA": STR_INT_YELLOW,
    "TAC3-PLPP4_GABA": STR_INT_YELLOW,
    "SST-CHODL_GABA": STR_INT_YELLOW,
    "cholinergic_GABA": STR_INT_YELLOW,
    # Ependymal
    "ependymal": EPENDYMAL_PINK,
}

# Small lymphoid islands (T_cell, B_cell) are omitted from the published UMAP rendering.
EXCLUDED_FROM_PLOT = {"T_cell", "B_cell"}


def _draw_swatch_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    fontsize: float = 11.5,
    ha: str = "left",
    va: str = "center",
) -> None:
    """Place a legend-style colored square marker beside a UMAP class label."""
    box_w = 0.65
    box_h = 0.65
    rect = mpatches.Rectangle(
        (x - box_w - 0.35, y - box_h / 2.0),
        box_w,
        box_h,
        facecolor=color,
        edgecolor="none",
        zorder=6,
    )
    ax.add_patch(rect)
    ax.text(
        x,
        y,
        text,
        fontsize=fontsize,
        color="#000000",
        ha=ha,
        va=va,
        zorder=6,
        linespacing=1.15,
    )


def main() -> None:
    data_dir, out_dir, seed = get_dirs()
    configure_matplotlib()

    h5_files = sorted(Path(data_dir).glob("*.h5ad"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5ad files found in {data_dir}")

    total_nuclei = 0
    umap_x_parts: list[np.ndarray] = []
    umap_y_parts: list[np.ndarray] = []
    color_idx_parts: list[np.ndarray] = []

    palette = [
        CORTICAL_GRAY,
        SPN_LIGHT_TEAL,
        SPN_TEAL,
        OLIGO_LAVENDER,
        ASTRO_CORAL,
        OPC_BLUE,
        MICRO_ORANGE,
        VASC_GREEN,
        STR_INT_YELLOW,
        EPENDYMAL_PINK,
    ]
    hex_to_idx = {h: i for i, h in enumerate(palette)}
    sub_to_idx = {k: hex_to_idx[v] for k, v in SUBCLASS_TO_COLOR.items()}

    n_umap_total = 0
    for fp in h5_files:
        with h5py.File(fp, "r") as f:
            obs_g = f["obs"]
            in_u = read_h5_obs_column(obs_g, "in_global_umap").astype(str)
            total_nuclei += len(in_u)
            mask = in_u == "True"
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            n_umap_total += cnt
            subs = read_h5_obs_column(obs_g, "annotation_sub_class").astype(str)[mask]
            xy = f["obsm"]["X_umap"][:][mask]

            keep = np.array([s not in EXCLUDED_FROM_PLOT for s in subs], dtype=bool)
            subs = subs[keep]
            xy = xy[keep]
            c_idx = np.fromiter(
                (sub_to_idx.get(s, 0) for s in subs), dtype=np.int8, count=len(subs)
            )
            umap_x_parts.append(xy[:, 0].astype(np.float32))
            umap_y_parts.append(xy[:, 1].astype(np.float32))
            color_idx_parts.append(c_idx)

    xs = np.concatenate(umap_x_parts)
    ys = np.concatenate(umap_y_parts)
    c_idx = np.concatenate(color_idx_parts)

    # Deterministic seeded shuffle for thread-invariant rendering.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xs))
    xs = xs[order]
    ys = ys[order]
    c_idx = c_idx[order]

    # Map color indices directly to RGB float array for fast single-pass scatter.
    rgb_lut = np.array(
        [
            tuple(int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5))
            for h in palette
        ],
        dtype=np.float32,
    )
    colors = rgb_lut[c_idx]

    fig, ax = plt.subplots(figsize=(8.6, 6.5))
    ax.scatter(
        xs,
        ys,
        c=colors,
        s=1.4,
        marker="o",
        linewidths=0,
        edgecolors="none",
        rasterized=True,
    )

    ax.set_xlim(-22.5, 22.0)
    ax.set_ylim(-14.5, 20.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # 9 major class labels with colored legend squares (matching Figure 1C layout).
    _draw_swatch_label(ax, -7.8, 17.8, "Vascular", VASC_GREEN)
    _draw_swatch_label(ax, 3.8, 18.6, "Microglia", MICRO_ORANGE)
    _draw_swatch_label(ax, 10.8, 15.2, "Cortical glutamatergic\nneuron", CORTICAL_GRAY)
    _draw_swatch_label(ax, -10.4, 9.6, "OPC", OPC_BLUE)
    _draw_swatch_label(ax, -20.5, 3.0, "Cortical\ninterneuron", CORTICAL_GRAY)
    _draw_swatch_label(ax, -6.0, 2.0, "SPN", SPN_TEAL)
    _draw_swatch_label(ax, 13.5, -4.5, "Astrocyte", ASTRO_CORAL)
    _draw_swatch_label(ax, -3.0, -13.0, "Oligodendrocyte", OLIGO_LAVENDER)
    _draw_swatch_label(ax, -21.2, -9.8, "Striatal\ninterneuron", STR_INT_YELLOW)

    # 9 subpopulation / lobe callouts (total = 15 distinct labeled populations on Figure 1C).
    sub_labels = [
        (-15.5, 14.8, "D1D2 eSPN and\nD1 NUDAP eSPN", "left", 9.5),
        (-4.5, 9.3, "D1", "center", 10.0),
        (2.2, 10.5, "D2", "center", 10.0),
        (2.8, -1.6, "D2 SMYD2-HTR7 SPN", "center", 9.5),
        (10.0, -0.3, "Ependymal", "left", 9.5),
        (-12.2, 4.1, "SST-CHODL", "left", 9.5),
        (-18.8, -3.5, "PTHLH-PVALB", "left", 9.5),
        (-18.5, -7.2, "TAC3-PLPP4", "left", 9.5),
        (-15.0, -13.0, "Cholinergic", "left", 9.5),
    ]
    for lx, ly, txt, ha, fs in sub_labels:
        ax.text(
            lx,
            ly,
            txt,
            fontsize=fs,
            color="#000000",
            ha=ha,
            va="center",
            zorder=6,
            linespacing=1.15,
        )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.text(0.015, 0.98, "C", fontsize=17, fontweight="bold", ha="left", va="top")

    metrics = {
        "total_nuclei": total_nuclei,
        "total_nuclei_millions": round(total_nuclei / 1e6, 4),
        "n_umap_nuclei": n_umap_total,
        "n_umap_nuclei_millions": round(n_umap_total / 1e6, 3),
        "n_plotted_nuclei": int(len(xs)),
        "n_major_color_classes": 9,
        "n_annotated_subpopulations": 15,
    }

    save_outputs(fig, out_dir, "fig1c", metrics)


if __name__ == "__main__":
    main()
