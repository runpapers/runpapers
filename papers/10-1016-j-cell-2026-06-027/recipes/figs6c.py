#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure S6C: Spatial colocalization maps of 20 Notch1 ligand-receptor pairs on posterior brain."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import compute_lr_neighbors_per_sample, data_path, get_dirs, write_metrics
from _trackb_supp_denovo import load_wt_obs_and_raw_lognorm

# Exact 20 alphabetical Notch1 pairs matching Figure 4F and Figure S6C (posterior Sample 4)
NOTCH1_LIGANDS: list[str] = [
    "Adam17", "Ccn3", "Comp", "Dlk1", "Dlk2", "Dll1", "Dll3", "Dll4", "Egfl7", "Fgf2",
    "Jag1", "Jag2", "Mfap2", "Mfap5", "Mfng", "Psen1", "Rbp3", "Reln", "Thbs4", "Wnt5a",
]


def _nice_ticks(vmax: float) -> list[int]:
    iv = max(5, int(np.ceil(vmax)))
    if iv <= 6:
        return list(range(0, iv + 1, 1))
    if iv <= 13:
        return list(range(0, iv + 1, 2))
    if iv <= 28:
        return list(range(0, iv + 1, 5))
    return list(range(0, iv + 1, 10))


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    gene_cols = ["Notch1"] + NOTCH1_LIGANDS
    obs, X_ln, _ = load_wt_obs_and_raw_lognorm(data_path(data_dir, "wt_h5ad"), gene_cols)
    rec_expr = X_ln[:, 0]

    s4_mask = (obs["sample"].values == 4)
    s4_x = obs.loc[s4_mask, "ccf_z"].values.astype(np.float64)
    s4_y = obs.loc[s4_mask, "ccf_y"].values.astype(np.float64)
    s4_rec_pos = (rec_expr > 0.0)[s4_mask]
    s4_rec_idx = np.flatnonzero(s4_rec_pos)
    s4_ccf_coords = np.column_stack([s4_x, s4_y])
    s4_rec_tree = cKDTree(s4_ccf_coords[s4_rec_idx])

    summary_rows = []
    s4_nb_maps: dict[str, np.ndarray] = {}
    pair_metrics: dict[str, dict[str, float | int]] = {}
    vmax_flat: dict[str, float] = {}

    for j, lig in enumerate(NOTCH1_LIGANDS):
        # Global Table S5 colocalization score uses unaligned microscope (global_x, global_y)
        res = compute_lr_neighbors_per_sample(obs, X_ln[:, j + 1], rec_expr, radius_um=100.0)
        # Posterior Sample 4 display maps count 100 um ligand+ neighbors in plotted CCF (ccf_z, ccf_y)
        s4_lig_idx = np.flatnonzero((X_ln[:, j + 1] > 0.0)[s4_mask])
        vals = np.zeros(int(s4_mask.sum()), dtype=np.int32)
        if len(s4_lig_idx) > 0 and len(s4_rec_idx) > 0:
            lig_tree = cKDTree(s4_ccf_coords[s4_lig_idx])
            nbr_lists = s4_rec_tree.query_ball_tree(lig_tree, r=100.0)
            for ri_local, l_hits in enumerate(nbr_lists):
                r_cell = int(s4_rec_idx[ri_local])
                cnt = 0
                for li_local in l_hits:
                    if int(s4_lig_idx[li_local]) != r_cell:
                        cnt += 1
                vals[r_cell] = cnt
        s4_nb_maps[lig] = vals
        s4_ccf_max = int(vals[s4_rec_pos].max()) if s4_rec_pos.any() else 0
        vmax = float(max(5, s4_ccf_max))
        score_6 = round(float(res["colocalization_score"]), 6)
        vmax_flat[f"vmax_{lig}"] = vmax
        pair_metrics[lig] = {
            "colocalization_score": score_6,
            "s4_max_nb": s4_ccf_max,
            "colorbar_vmax": vmax,
        }
        summary_rows.append(
            {
                "ligand": lig,
                "receptor": "Notch1",
                "colocalization_score": score_6,
                "s4_max_nb": s4_ccf_max,
                "colorbar_vmax": vmax,
            }
        )

    pd.DataFrame(summary_rows).to_csv(out_dir / "figs6c_posterior_notch1_pairs.csv", index=False)

    fig, axes = plt.subplots(2, 10, figsize=(18.5, 4.5), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle("Notch1 signaling", x=0.015, y=0.985, ha="left", fontsize=14, fontweight="bold")

    for idx, lig in enumerate(NOTCH1_LIGANDS):
        r, c = divmod(idx, 10)
        ax = axes[r, c]
        ax.scatter(s4_x, s4_y, s=0.25, c="#ededed", linewidths=0, rasterized=True, zorder=1)
        vals = s4_nb_maps[lig][s4_rec_pos]
        rx, ry = s4_x[s4_rec_pos], s4_y[s4_rec_pos]
        order = np.argsort(vals)
        vmax = float(pair_metrics[lig]["colorbar_vmax"])
        sc = ax.scatter(
            rx[order],
            ry[order],
            c=np.clip(vals[order], 0, vmax),
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            s=1.8,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{lig}-Notch1", fontsize=8.0, fontweight="bold", pad=2)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.065, pad=0.02, shrink=0.72, aspect=14)
        cbar.set_ticks(_nice_ticks(vmax))
        cbar.ax.tick_params(labelsize=6.0, length=2, pad=1.5)

    plt.subplots_adjust(left=0.01, right=0.985, top=0.87, bottom=0.03, wspace=0.35, hspace=0.28)
    fig.savefig(out_dir / "figs6c.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "figs6c",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "normalized_de_novo_from_raw_counts": True,
        "posterior_sample_plotted": 4,
        "n_notch1_pairs": len(NOTCH1_LIGANDS),
        "total_notch1_receptor_cells": int((rec_expr > 0.0).sum()),
        "s4_notch1_receptor_cells": int(s4_rec_pos.sum()),
        "egfl7_notch1_score": pair_metrics["Egfl7"]["colocalization_score"],
        "ccn3_notch1_score": pair_metrics["Ccn3"]["colocalization_score"],
        "dlk1_notch1_score": pair_metrics["Dlk1"]["colocalization_score"],
        "thbs4_notch1_score": pair_metrics["Thbs4"]["colocalization_score"],
        **vmax_flat,
        "pairs": pair_metrics,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
