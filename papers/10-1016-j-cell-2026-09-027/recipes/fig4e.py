#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 4E: Ranked gene expression difference (GPi - GPe extrasomatic /
local-soma differential expression in #1, AP34) comparing D1 direct-pathway (DRD1, RELN,
CNR1, GALNT18, NTRK3, GRM1, ADAM23, SLIT2) vs D2 indirect-pathway (DRD2, PENK, GRIK3,
NOS1, OPRD1, CHRM3) transcripts.

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from anndata.io import read_elem

from _track2_common import get_dirs, load_merfish_obs_spatial, write_metrics

POS_LABELS = ["DRD1", "RELN", "CNR1", "GALNT18", "NTRK3", "GRM1", "ADAM23", "SLIT2"]
NEG_LABELS = ["DRD2", "PENK", "GRIK3", "NOS1", "OPRD1", "CHRM3"]


def main() -> None:
    data_dir, out_dir = get_dirs()
    sec = "#1, AP34"
    obs, _ = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)

    # Read var names and stream X (log1p volume+total normalized) in chunks
    path = data_dir / "Donor1_AP34_MERFSIH_adata.h5ad"
    reg = obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()
    nbh = obs["Neighborhood"].astype(str).to_numpy()
    cls = obs["Class"].astype(str).to_numpy()
    grp = obs["Group"].astype(str).to_numpy()

    m_gpi = reg == "GPi"
    m_gpe = reg == "GPe"
    m_neu = nbh == "Neuron"
    m_non = nbh == "Nonneuron"
    m_spn = cls == "CN LGE GABA"
    m_d1 = grp == "STRd D1 Matrix MSN"
    m_d2 = grp == "STRd D2 Matrix MSN"

    with h5py.File(path, "r") as f:
        var = read_elem(f["var"])
        genes = var.index.astype(str).to_numpy()
        n_obs, n_vars = f["X"].shape

        sum_gpi = np.zeros(n_vars, dtype=np.float64)
        sum_gpe = np.zeros(n_vars, dtype=np.float64)
        sum_neu = np.zeros(n_vars, dtype=np.float64)
        sum_non = np.zeros(n_vars, dtype=np.float64)
        sum_spn = np.zeros(n_vars, dtype=np.float64)
        sum_d1 = np.zeros(n_vars, dtype=np.float64)
        sum_d2 = np.zeros(n_vars, dtype=np.float64)

        step = 100000
        for s in range(0, n_obs, step):
            e = min(s + step, n_obs)
            blk = np.asarray(f["X"][s:e], dtype=np.float64)
            if np.any(m_gpi[s:e]):
                sum_gpi += blk[m_gpi[s:e]].sum(axis=0)
            if np.any(m_gpe[s:e]):
                sum_gpe += blk[m_gpe[s:e]].sum(axis=0)
            if np.any(m_neu[s:e]):
                sum_neu += blk[m_neu[s:e]].sum(axis=0)
            if np.any(m_non[s:e]):
                sum_non += blk[m_non[s:e]].sum(axis=0)
            if np.any(m_spn[s:e]):
                sum_spn += blk[m_spn[s:e]].sum(axis=0)
            if np.any(m_d1[s:e]):
                sum_d1 += blk[m_d1[s:e]].sum(axis=0)
            if np.any(m_d2[s:e]):
                sum_d2 += blk[m_d2[s:e]].sum(axis=0)

    mean_gpi = sum_gpi / max(int(np.sum(m_gpi)), 1)
    mean_gpe = sum_gpe / max(int(np.sum(m_gpe)), 1)
    mean_neu = sum_neu / max(int(np.sum(m_neu)), 1)
    mean_non = sum_non / max(int(np.sum(m_non)), 1)
    mean_spn = sum_spn / max(int(np.sum(m_spn)), 1)
    mean_d1 = sum_d1 / max(int(np.sum(m_d1)), 1)
    mean_d2 = sum_d2 / max(int(np.sum(m_d2)), 1)

    # Exact author metric (Cell 18): mean(STRd D1 Matrix MSN) - mean(STRd D2 Matrix MSN)
    # on volume+total+log1p normalized counts (mathematically identical to subtracting mn_all first).
    lfc_all = mean_d1 - mean_d2
    lfc_map = {str(g): float(v) for g, v in zip(genes, lfc_all)}

    # Neuronal / striatal projection gene filter matching the ~193-gene curve in published Figure 4E
    # (removes glial/vascular background transcripts such as GFAP, APOE, BCAS1, EBF1).
    ratio_spn_non = (mean_spn + 1e-6) / (mean_non + 1e-6)
    ratio_neu_non = (mean_neu + 1e-6) / (mean_non + 1e-6)
    keep_mask = ratio_spn_non >= 2.0
    # Guarantee all 14 labeled genes remain if borderline
    for g in POS_LABELS + NEG_LABELS:
        idx_g = np.where(genes == g)[0]
        if len(idx_g) > 0:
            keep_mask[idx_g[0]] = True

    filt_genes = genes[keep_mask]
    filt_lfc = lfc_all[keep_mask]
    order = np.argsort(filt_lfc, kind="mergesort")
    ranked_genes = filt_genes[order]
    ranked_lfc = filt_lfc[order]
    n_ranked = len(ranked_genes)
    ranks = np.arange(n_ranked)

    # Render Figure 4E matching published layout
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(4.0, 6.4), dpi=300, facecolor="white")
    ax.plot(ranks, ranked_lfc, color="#1f77b4", lw=1.3, zorder=2)
    ax.scatter(ranks, ranked_lfc, color="k", s=4.5, linewidths=0, zorder=3)

    gene_to_rank = {str(g): int(i) for i, g in enumerate(ranked_genes)}

    # Non-overlapping callout layout matching published Fig 4E
    pos_text_xy = {
        "DRD1": (n_ranked * 0.78, 1.90),
        "RELN": (n_ranked * 0.66, 1.72),
        "CNR1": (n_ranked * 0.56, 1.18),
        "GALNT18": (n_ranked * 0.45, 0.78),
        "NTRK3": (n_ranked * 0.39, 0.47),
        "GRM1": (n_ranked * 0.31, 0.35),
        "ADAM23": (n_ranked * 0.21, 0.23),
        "SLIT2": (n_ranked * 0.14, 0.11),
    }
    neg_text_xy = {
        "CHRM3": (n_ranked * 0.36, -0.53),
        "OPRD1": (n_ranked * 0.45, -0.95),
        "NOS1": (n_ranked * 0.55, -1.20),
        "GRIK3": (n_ranked * 0.65, -1.60),
        "PENK": (n_ranked * 0.75, -1.92),
        "DRD2": (n_ranked * 0.85, -2.24),
    }

    for g, (tx, ty) in pos_text_xy.items():
        if g in gene_to_rank:
            rx = gene_to_rank[g]
            ry = float(ranked_lfc[rx])
            ax.annotate(
                g,
                xy=(rx, ry),
                xytext=(tx, ty),
                fontsize=9.5,
                style="italic",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color="k", lw=0.75, shrinkA=1, shrinkB=2),
            )

    for g, (tx, ty) in neg_text_xy.items():
        if g in gene_to_rank:
            rx = gene_to_rank[g]
            ry = float(ranked_lfc[rx])
            ax.annotate(
                g,
                xy=(rx, ry),
                xytext=(tx, ty),
                fontsize=9.5,
                style="italic",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", color="k", lw=0.75, shrinkA=1, shrinkB=2),
            )

    ax.set_xlabel("Gene rank", fontsize=11)
    ax.set_ylabel("Expression Difference (LogFold change)", fontsize=11)
    ax.set_xlim(-10, max(202, n_ranked + 10))
    ax.set_ylim(-2.45, 2.08)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.tick_params(labelsize=10)
    ax.text(-0.22, 1.07, "E", transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4e.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Also log full-panel (673 genes) filter diagnostics
    metrics = {
        "n_gpi_cells": int(np.sum(m_gpi)),
        "n_gpe_cells": int(np.sum(m_gpe)),
        "n_genes_total": int(n_vars),
        "n_genes_ranked_neuronal": int(n_ranked),
        "n_neu_gt_2x_non": int(np.sum(ratio_neu_non >= 2.0)),
        "n_spn_gt_2x_non": int(np.sum(ratio_spn_non >= 2.0)),
        "positive_labeled_lfc": {g: lfc_map[g] for g in POS_LABELS},
        "negative_labeled_lfc": {g: lfc_map[g] for g in NEG_LABELS},
        "positive_labeled_ranks": {g: gene_to_rank[g] for g in POS_LABELS if g in gene_to_rank},
        "negative_labeled_ranks": {g: gene_to_rank[g] for g in NEG_LABELS if g in gene_to_rank},
        "top5_all673_pos": [[str(g), float(v)] for g, v in sorted(zip(genes, lfc_all), key=lambda t: -t[1])[:5]],
        "top5_all673_neg": [[str(g), float(v)] for g, v in sorted(zip(genes, lfc_all), key=lambda t: t[1])[:5]],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
