#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure 4F: Spatial colocalization maps of 20 Notch1 ligand-receptor pairs on anterior brain."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import (
    compute_lr_neighbors_per_sample,
    data_path,
    get_dirs,
    write_metrics,
)

# All 20 alphabetical Notch1 ligands with exact printed Figure 4F colorbar upper caps and tick intervals
NOTCH1_PAIRS: list[tuple[str, float, list[int]]] = [
    ("Adam17", 6.0, [0, 1, 2, 3, 4, 5, 6]),
    ("Ccn3", 25.0, [0, 5, 10, 15, 20, 25]),
    ("Comp", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Dlk1", 20.0, [0, 5, 10, 15, 20]),
    ("Dlk2", 9.0, [0, 2, 4, 6, 8]),
    ("Dll1", 8.0, [0, 2, 4, 6, 8]),
    ("Dll3", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Dll4", 6.0, [0, 1, 2, 3, 4, 5, 6]),
    ("Egfl7", 18.0, [0, 5, 10, 15]),
    ("Fgf2", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Jag1", 6.0, [0, 1, 2, 3, 4, 5, 6]),
    ("Jag2", 12.0, [0, 2, 4, 6, 8, 10, 12]),
    ("Mfap2", 9.0, [0, 2, 4, 6, 8]),
    ("Mfap5", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Mfng", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Psen1", 22.0, [0, 5, 10, 15, 20]),
    ("Rbp3", 5.0, [0, 1, 2, 3, 4, 5]),
    ("Reln", 22.0, [0, 5, 10, 15, 20]),
    ("Thbs4", 17.0, [0, 5, 10, 15]),
    ("Wnt5a", 5.0, [0, 1, 2, 3, 4, 5]),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    wt = ad.read_h5ad(data_path(data_dir, "wt_h5ad"), backed="r")
    obs = wt.obs[["sample", "global_x", "global_y", "ccf_z", "ccf_y"]].copy()
    v2i = {str(g): i for i, g in enumerate(wt.var_names)}

    ligands = [p[0] for p in NOTCH1_PAIRS]
    gene_cols = ["Notch1"] + ligands
    col_idxs = [v2i[g] for g in gene_cols]
    X_sub = wt.layers["logNormCounts"][:, col_idxs]
    if hasattr(X_sub, "toarray"):
        X_sub = X_sub.toarray()
    X_sub = np.asarray(X_sub, dtype=np.float32)

    rec_expr = X_sub[:, 0]

    # Compute exact 100-um neighbor colocalization de novo for all 20 printed Notch1 pairs across samples 1..4
    s2_mask = (obs["sample"] == 2).values
    s2_x = obs.loc[s2_mask, "ccf_z"].values.astype(float)
    s2_y = obs.loc[s2_mask, "ccf_y"].values.astype(float)
    s2_rec_pos = (rec_expr > 0.0)[s2_mask]

    summary_rows = []
    s2_nb_maps: dict[str, np.ndarray] = {}
    pair_metrics: dict[str, dict[str, float | int]] = {}

    for j, (lig, vmax, _) in enumerate(NOTCH1_PAIRS):
        res = compute_lr_neighbors_per_sample(obs, X_sub[:, j + 1], rec_expr, radius_um=100.0)
        s2_nb_maps[lig] = res["rec_lig_nb_count"][s2_mask]
        score_6 = round(float(res["colocalization_score"]), 6)
        pair_metrics[lig] = {
            "colocalization_score": score_6,
            "total_ligand_cells": int(res["total_ligand_cells"]),
            "total_l_to_r": int(res["total_l_to_r"]),
            "total_r_to_l": int(res["total_r_to_l"]),
        }
        summary_rows.append(
            {
                "ligand": lig,
                "receptor": "Notch1",
                "total_ligand_cells": int(res["total_ligand_cells"]),
                "total_receptor_cells": int(res["total_receptor_cells"]),
                "total_l_to_r": int(res["total_l_to_r"]),
                "total_r_to_l": int(res["total_r_to_l"]),
                "colocalization_score": score_6,
                "s2_max_nb": int(s2_nb_maps[lig][s2_rec_pos].max()) if s2_rec_pos.any() else 0,
                "colorbar_vmax": vmax,
            }
        )

    pd.DataFrame(summary_rows).to_csv(out_dir / "fig4f_notch1_pairs.csv", index=False)

    # Render 2 x 10 grid on Anterior Sample 2
    fig, axes = plt.subplots(2, 10, figsize=(18.5, 4.4), dpi=300)
    fig.suptitle("Notch1 signaling", x=0.015, y=0.985, ha="left", fontsize=14, fontweight="bold")

    for idx, (lig, vmax, ticks) in enumerate(NOTCH1_PAIRS):
        r, c = divmod(idx, 10)
        ax = axes[r, c]
        # Background tissue cells in faint gray
        ax.scatter(s2_x, s2_y, s=0.28, c="#ededed", linewidths=0, rasterized=True, zorder=1)
        # Receptor+ cells colored by ligand+ neighbor count within 100 um (sorted ascending so hotspots render on top)
        vals = s2_nb_maps[lig][s2_rec_pos]
        rx = s2_x[s2_rec_pos]
        ry = s2_y[s2_rec_pos]
        order = np.argsort(vals)
        sc = ax.scatter(
            rx[order],
            ry[order],
            c=np.clip(vals[order], 0, vmax),
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            s=2.0,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{lig}\u2013Notch1", fontsize=8.0, fontweight="bold", pad=2)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.065, pad=0.02, shrink=0.72, aspect=14)
        cbar.set_ticks(ticks)
        cbar.ax.tick_params(labelsize=6.0, length=2, pad=1.5)

    plt.subplots_adjust(left=0.01, right=0.985, top=0.87, bottom=0.03, wspace=0.35, hspace=0.28)
    fig.savefig(out_dir / "fig4f.png", dpi=300)
    plt.close(fig)

    metrics: dict[str, object] = {
        "recipe": "fig4f",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_notch1_pairs": len(NOTCH1_PAIRS),
        "total_notch1_receptor_cells": int((rec_expr > 0.0).sum()),
        "anterior_sample_plotted": 2,
        "egfl7_notch1_score": pair_metrics["Egfl7"]["colocalization_score"],
        "ccn3_notch1_score": pair_metrics["Ccn3"]["colocalization_score"],
        "dlk1_notch1_score": pair_metrics["Dlk1"]["colocalization_score"],
        "thbs4_notch1_score": pair_metrics["Thbs4"]["colocalization_score"],
        "pairs": pair_metrics,
    }
    for lig, pm in pair_metrics.items():
        lk = lig.lower()
        metrics[f"{lk}_notch1_score"] = pm["colocalization_score"]
        metrics[f"{lk}_total_ligand_cells"] = pm["total_ligand_cells"]
        metrics[f"{lk}_total_l_to_r"] = pm["total_l_to_r"]
        metrics[f"{lk}_total_r_to_l"] = pm["total_r_to_l"]
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
