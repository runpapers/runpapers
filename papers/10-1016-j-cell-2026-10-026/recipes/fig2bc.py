# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figures 2B and 2C (cross-region glial proportion Spearman scatterplots)."""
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

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from _ctp_common import (
    bh_adjust,
    configure_matplotlib,
    core_ctp_filter,
    format_r_p,
    format_r_rho,
    get_dirs,
    load_h5ad_obs,
    read_table_s4,
    save_outputs,
    style_theme_bw,
)

GLIAL_TYPES = [
    ("astrocyte", "astrocyte", "annotation_class", "astro"),
    ("microglia", "microglia", "annotation_class", "microglia"),
    ("OPC", "OPC", "annotation_sub_class", "opc"),
    ("oligodendrocyte", "oligodendrocyte", "annotation_class", "oligo"),
]


def _match_s4_row(s4, cell_type: str, r1: str, r2: str) -> int:
    m1 = (
        (s4["Cell type 1"].astype(str) == cell_type)
        & (s4["Cell type 2"].astype(str) == cell_type)
        & (
            ((s4["Region 1"].astype(str) == r1) & (s4["Region 2"].astype(str) == r2))
            | ((s4["Region 1"].astype(str) == r2) & (s4["Region 2"].astype(str) == r1))
        )
    )
    idxs = s4.index[m1].tolist()
    if len(idxs) != 1:
        raise ValueError(f"Expected 1 Table S4 row for {cell_type} {r1}-{r2}, found {len(idxs)}")
    return int(idxs[0])


def _plot_scatter(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    cell_label: str,
    reg_x: str,
    reg_y: str,
    rho: float,
    padj: float,
) -> None:
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    pad = 0.05 * (hi - lo) if hi > lo else 0.01
    lim_lo = lo - pad
    lim_hi = hi + pad

    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#bdbdbd", linewidth=1.1, zorder=1)
    ax.scatter(x, y, s=11, color="#000000", edgecolors="none", zorder=2)

    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.minorticks_on()
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", labelsize=8.5, length=3.0, width=0.7)
    style_theme_bw(ax, grid_x=True, grid_y=True)

    ax.set_xlabel(f"{cell_label}\n({reg_x})", fontsize=10.5, labelpad=4)
    ax.set_ylabel(f"{cell_label}\n({reg_y})", fontsize=10.5, labelpad=4)

    ann = f"{format_r_rho(rho)}, {format_r_p(padj)}"
    ax.text(
        0.04,
        0.94,
        ann,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        color="#000000",
        zorder=4,
    )


def main() -> None:
    data_dir, out_dir, _seed = get_dirs()
    configure_matplotlib()

    df = load_h5ad_obs(
        data_dir,
        columns=[
            "donor_internal_id",
            "brain_region_abbreviation",
            "annotation_class",
            "annotation_sub_class",
            "annotation_most_specific",
            "metadata_exclusion_donor",
            "ctp_outlier_donor",
            "ctp_outlier_sample",
        ],
        regions=["CaH", "Pu", "DFC"],
    )
    df = core_ctp_filter(df, drop_na_most_specific=True)
    df = df.loc[df["region"].isin(["CaH", "Pu", "DFC"])].copy()

    grp = ["donor_internal_id", "region"]
    tot = df.groupby(grp, observed=True).size().rename("total")
    cnt_cls = df.groupby(grp + ["annotation_class"], observed=True).size().unstack(fill_value=0)
    cnt_sub = df.groupby(grp + ["annotation_sub_class"], observed=True).size().unstack(fill_value=0)

    frac = cnt_cls.index.to_frame(index=False)
    for label, col_val, src_col, key in GLIAL_TYPES:
        cnts = cnt_cls if src_col == "annotation_class" else cnt_sub
        frac[key] = (cnts[col_val] / tot).to_numpy()

    # Load Table S4 (498 tests) to apply joint 498-test BH correction cleanly.
    s4 = read_table_s4(data_dir)
    n_bh_tests = int(len(s4))
    raw_p_vec = s4["p-value"].to_numpy(dtype=np.float64).copy()

    # Compute exact Spearman rho and raw p directly from .h5ad proportions.
    results: dict[tuple[str, str], dict] = {}
    row_indices: dict[tuple[str, str], int] = {}

    for reg_y in ("Pu", "DFC"):
        for label, _col_val, _src_col, key in GLIAL_TYPES:
            wide = frac.pivot(index="donor_internal_id", columns="region", values=key)
            pair = wide[["CaH", reg_y]].dropna()
            x = pair["CaH"].to_numpy(dtype=np.float64)
            y = pair[reg_y].to_numpy(dtype=np.float64)
            rho, p_raw = stats.spearmanr(x, y)
            s4_idx = _match_s4_row(s4, label, "CaH", reg_y)
            raw_p_vec[s4_idx] = float(p_raw)
            row_indices[(key, reg_y)] = s4_idx
            results[(key, reg_y)] = {
                "x": x,
                "y": y,
                "n": int(len(pair)),
                "rho": float(rho),
                "p_raw": float(p_raw),
                "label": label,
            }

    padj_vec = bh_adjust(raw_p_vec)
    for k, s4_idx in row_indices.items():
        results[k]["padj"] = float(padj_vec[s4_idx])

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.0))
    for row_i, reg_y in enumerate(("Pu", "DFC")):
        for col_i, (_label, _cv, _sc, key) in enumerate(GLIAL_TYPES):
            ax = axes[row_i, col_i]
            info = results[(key, reg_y)]
            _plot_scatter(
                ax,
                info["x"],
                info["y"],
                info["label"],
                "CaH",
                reg_y,
                info["rho"],
                info["padj"],
            )

    fig.subplots_adjust(left=0.07, right=0.985, top=0.94, bottom=0.09, wspace=0.34, hspace=0.34)
    fig.text(0.015, 0.96, "B", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.47, "C", fontsize=17, fontweight="bold", ha="left", va="top")

    metrics = {
        "n_paired_cah_pu": results[("astro", "Pu")]["n"],
        "n_paired_cah_dfc": results[("astro", "DFC")]["n"],
        "n_bh_tests_table_s4": n_bh_tests,
    }
    for reg_y in ("Pu", "DFC"):
        reg_tag = reg_y.lower()
        for _l, _cv, _sc, key in GLIAL_TYPES:
            info = results[(key, reg_y)]
            metrics[f"{key}_cah_{reg_tag}_rho"] = round(info["rho"], 6)
            metrics[f"{key}_cah_{reg_tag}_padj"] = float(f"{info['padj']:.4e}")

    save_outputs(fig, out_dir, "fig2bc", metrics)


if __name__ == "__main__":
    main()
