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
"""Reproduce Figure 4G: Ccn3-Notch1 anterior/posterior spatial maps and 22x22 cell-type interaction dot plot."""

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
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import (
    CELL_LABEL_TO_LR22,
    LR_CELLTYPE_ORDER,
    compute_lr_neighbors_per_sample,
    data_path,
    get_dirs,
    write_metrics,
)


def run_lr_panel(
    ligand: str,
    recipe_name: str,
    spatial_vmax: float,
    spatial_ticks: list[int],
    size_legend_vals: list[float],
    expr_vmin: float,
    expr_vmax: float,
    expr_ticks: list[int],
) -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    wt = ad.read_h5ad(data_path(data_dir, "wt_h5ad"), backed="r")
    obs = wt.obs[["sample", "global_x", "global_y", "ccf_z", "ccf_y", "cell_label"]].copy()
    v2i = {str(g): i for i, g in enumerate(wt.var_names)}
    X_pair = wt.layers["logNormCounts"][:, [v2i[ligand], v2i["Notch1"]]]
    if hasattr(X_pair, "toarray"):
        X_pair = X_pair.toarray()
    X_pair = np.asarray(X_pair, dtype=np.float32)
    lig_expr = X_pair[:, 0]
    rec_expr = X_pair[:, 1]

    res = compute_lr_neighbors_per_sample(obs, lig_expr, rec_expr, radius_um=100.0)
    lr_group = obs["cell_label"].astype(str).map(CELL_LABEL_TO_LR22).values

    # Build 22 x 22 interaction matrices over pairs belonging to kept receptor+ cells (>=5 ligand+ neighbors)
    r_idx = res["pairs_rec_idx"]
    l_idx = res["pairs_lig_idx"]
    r_grp = lr_group[r_idx]
    l_grp = lr_group[l_idx]
    valid = pd.notna(r_grp) & pd.notna(l_grp)
    r_idx, l_idx = r_idx[valid], l_idx[valid]
    r_grp, l_grp = r_grp[valid], l_grp[valid]
    expr_sum = lig_expr[l_idx] + rec_expr[r_idx]

    n_ct = len(LR_CELLTYPE_ORDER)
    ct2i = {c: i for i, c in enumerate(LR_CELLTYPE_ORDER)}
    counts_mat = np.zeros((n_ct, n_ct), dtype=np.int64)
    sum_expr_mat = np.zeros((n_ct, n_ct), dtype=np.float64)
    for rg, lg, es in zip(r_grp, l_grp, expr_sum):
        ri, li = ct2i[rg], ct2i[lg]
        counts_mat[ri, li] += 1
        sum_expr_mat[ri, li] += float(es)

    total_pairs = int(counts_mat.sum())
    frac_mat = counts_mat / max(total_pairs, 1)
    mean_expr_mat = np.divide(sum_expr_mat, counts_mat, out=np.full_like(sum_expr_mat, np.nan), where=counts_mat > 0)

    # Save tidy interaction CSV
    rows = []
    for ri, rname in enumerate(LR_CELLTYPE_ORDER):
        for li, lname in enumerate(LR_CELLTYPE_ORDER):
            if counts_mat[ri, li] > 0:
                rows.append(
                    {
                        "receptor_cell_type": rname,
                        "ligand_cell_type": lname,
                        "n_pairs": int(counts_mat[ri, li]),
                        "frac_of_pairs": round(float(frac_mat[ri, li]), 6),
                        "mean_expression_sum": round(float(mean_expr_mat[ri, li]), 4),
                    }
                )
    df_int = pd.DataFrame(rows).sort_values("frac_of_pairs", ascending=False)
    df_int.to_csv(out_dir / f"{recipe_name}_interactions.csv", index=False)

    # Render Figure: left column (Anterior Sample 2 top + Posterior Sample 4 bottom) + right 22x22 dot plot
    fig = plt.figure(figsize=(11.2, 5.8), dpi=300)
    gs_left = fig.add_gridspec(2, 1, left=0.02, right=0.29, top=0.88, bottom=0.05, hspace=0.08)
    ax_ant = fig.add_subplot(gs_left[0, 0])
    ax_post = fig.add_subplot(gs_left[1, 0])
    ax_dot = fig.add_axes([0.46, 0.25, 0.37, 0.67])

    fig.text(0.03, 0.93, f"{ligand}-Notch1", fontsize=14.5, fontweight="bold")

    sc_last = None
    for ax_s, samp_id in [(ax_ant, 2), (ax_post, 4)]:
        ms = (obs["sample"] == samp_id).values
        sx = obs.loc[ms, "ccf_z"].values.astype(float)
        sy = obs.loc[ms, "ccf_y"].values.astype(float)
        rp = (rec_expr > 0.0)[ms]
        vals = res["rec_lig_nb_count"][ms][rp]
        rx, ry = sx[rp], sy[rp]
        order = np.argsort(vals)
        ax_s.scatter(sx, sy, s=0.25, c="#f0f0f0", linewidths=0, rasterized=True, zorder=1)
        sc_last = ax_s.scatter(
            rx[order],
            ry[order],
            c=np.clip(vals[order], 0, spatial_vmax),
            cmap="Reds",
            vmin=0,
            vmax=spatial_vmax,
            s=1.1,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        ax_s.invert_yaxis()
        ax_s.set_aspect("equal")
        ax_s.axis("off")

    cax_sp = fig.add_axes([0.245, 0.14, 0.012, 0.22])
    cb_sp = fig.colorbar(sc_last, cax=cax_sp)
    cb_sp.set_ticks(spatial_ticks)
    cb_sp.ax.tick_params(labelsize=7.0)

    # 22 x 22 dot plot
    ax_dot.set_facecolor("white")
    ax_dot.grid(True, linestyle=":", linewidth=0.45, color="#dddddd", zorder=0)
    nz_r, nz_c = np.where(counts_mat > 0)
    # Scale dot area proportionally to frac_of_pairs matching legend scale
    max_leg = max(size_legend_vals)
    size_scale = 95.0 / max_leg
    sc_dot = ax_dot.scatter(
        nz_c,
        nz_r,
        s=np.clip(frac_mat[nz_r, nz_c] * size_scale, 1.5, 160.0),
        c=mean_expr_mat[nz_r, nz_c],
        cmap="Reds",
        vmin=expr_vmin,
        vmax=expr_vmax,
        edgecolors="black",
        linewidths=0.45,
        zorder=3,
    )

    # Red dashed quadrant boxes: Neuronal (0..10) vs Non-neuronal (11..21)
    ax_dot.add_patch(Rectangle((-0.5, -0.5), 11, 11, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.1, zorder=4))
    ax_dot.add_patch(Rectangle((-0.5, 10.5), 11, 11, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.1, zorder=4))
    ax_dot.add_patch(Rectangle((10.5, 10.5), 11, 11, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.1, zorder=4))

    ax_dot.set_xlim(-0.5, n_ct - 0.5)
    ax_dot.set_ylim(n_ct - 0.5, -0.5)
    ax_dot.set_xticks(np.arange(n_ct))
    ax_dot.set_xticklabels(LR_CELLTYPE_ORDER, rotation=45, ha="right", fontsize=7.6, fontweight="bold")
    ax_dot.set_yticks(np.arange(n_ct))
    ax_dot.set_yticklabels(LR_CELLTYPE_ORDER, fontsize=7.6, fontweight="bold")
    ax_dot.set_xlabel("Ligand+ cell type", fontsize=9.5, fontweight="bold", labelpad=4)
    ax_dot.set_ylabel("Receptor+ cell type", fontsize=9.5, fontweight="bold", labelpad=4)
    for sp in ax_dot.spines.values():
        sp.set_linewidth(1.2)

    # Dot size legend (top-right)
    leg_handles = [
        ax_dot.scatter([], [], s=v * size_scale, c="#b8b8b8", edgecolors="black", linewidths=0.5, label=f"{v:.2f}")
        for v in size_legend_vals
    ]
    leg = ax_dot.legend(
        handles=leg_handles,
        title="Frac. of Pairs",
        title_fontsize=9.2,
        fontsize=8.6,
        loc="upper left",
        bbox_to_anchor=(1.03, 0.98),
        frameon=False,
        labelspacing=0.6,
    )
    leg.get_title().set_fontweight("bold")

    # Mean Expression Sum colorbar (bottom-right)
    cax_ex = fig.add_axes([0.855, 0.25, 0.014, 0.24])
    cb_ex = fig.colorbar(sc_dot, cax=cax_ex)
    cb_ex.set_ticks(expr_ticks)
    cb_ex.set_label("Mean Expression Sum", fontsize=9.2, fontweight="bold", labelpad=6)
    cb_ex.ax.tick_params(labelsize=8.2)

    fig.savefig(out_dir / f"{recipe_name}.png", dpi=300)
    plt.close(fig)

    top_row = df_int.iloc[0]
    kept_rec_cells = int(len(np.unique(r_idx)))
    metrics = {
        "recipe": recipe_name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ligand": ligand,
        "receptor": "Notch1",
        "colocalization_score": round(float(res["colocalization_score"]), 6),
        "total_ligand_cells": res["total_ligand_cells"],
        "total_receptor_cells": res["total_receptor_cells"],
        "total_l_to_r": res["total_l_to_r"],
        "total_r_to_l": res["total_r_to_l"],
        "kept_receptor_cells_ge5_nb": kept_rec_cells,
        "total_pairs_22x22": total_pairs,
        "top_receptor_type": str(top_row["receptor_cell_type"]),
        "top_ligand_type": str(top_row["ligand_cell_type"]),
        "top_pair_fraction": round(float(top_row["frac_of_pairs"]), 4),
        "top_pair_mean_expr_sum": round(float(top_row["mean_expression_sum"]), 3),
    }
    write_metrics(out_dir, metrics)


def main() -> None:
    run_lr_panel(
        ligand="Ccn3",
        recipe_name="fig4g",
        spatial_vmax=25.0,
        spatial_ticks=[0, 5, 10, 15, 20, 25],
        size_legend_vals=[0.01, 0.05, 0.10],
        expr_vmin=0.0,
        expr_vmax=8.0,
        expr_ticks=[0, 2, 4, 6, 8],
    )


if __name__ == "__main__":
    main()
