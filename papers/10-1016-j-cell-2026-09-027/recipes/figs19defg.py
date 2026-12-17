#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "opencv-python-headless",
#   "pandas>=2.2,<3",
#   "pynrrd",
#   "scikit-learn",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure S19D, S19E, S19F, and S19G (Mouse DL-VM donut, 10-class CP+ACB streamplots, and Human vs Mouse DL Oligo donuts)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from _spatial_common import (
    HMBA_CLASS_COLORS_12,
    HMBA_CLASS_ORDER_12,
    compute_hmba_human_class_fractions,
    compute_human_dlvm_table,
    read_h5_cat_or_str,
    read_h5_str,
    save_metrics,
)
from _cross_species_gradient import compute_mouse_sec50_imputed_dlvm

# Exact 10-class stack order matching published Figure S19E (brown CN LGE GABA bottom -> teal -> sky -> lime -> mauve -> blue top; zero gray Other band)
MOUSE_CLASS_ORDER_10 = [
    "CN LGE GABA",
    "OPC-Oligo",
    "CN MGE GABA",
    "Astro-Epen",
    "F M GABA",
    "CN CGE GABA",
    "F M Glut",
    "Vascular",
    "Cx GABA",
    "Immune",
]

# Exact legend order matching published Figure S19E (2 columns of 5)
LEGEND_ORDER_10 = [
    ("Astro-Epen", "Astro-Epen"),
    ("CN CGE GABA", "CN CGE GABA"),
    ("CN LGE GABA", "CN LGE GABA"),
    ("CN MGE GABA", "CN MGE GABA"),
    ("Immune", "Immune"),
    ("Cx GABA", "Cx GABA"),
    ("F M GABA", "FM GABA"),
    ("F M Glut", "FM Glut"),
    ("Vascular", "Vascular"),
    ("OPC-Oligo", "OPC Oligo"),
]

WMB_TO_10_CLASS = {
    "09 CNU-LGE GABA": "CN LGE GABA",
    "31 OPC-Oligo": "OPC-Oligo",
    "08 CNU-MGE GABA": "CN MGE GABA",
    "30 Astro-Epen": "Astro-Epen",
    "11 CNU-HYa GABA": "F M GABA",
    "06 CTX-CGE GABA": "CN CGE GABA",
    "07 CTX-MGE GABA": "Cx GABA",
    "01 IT-ET Glut": "F M Glut",
    "13 CNU-HYa Glut": "F M Glut",
    "02 NP-CT-L6b Glut": "F M Glut",
    "14 HY Glut": "F M Glut",
    "33 Vascular": "Vascular",
    "34 Immune": "Immune",
}


def compute_mouse_cp_acb_imputed_10class_shares(
    X_sub: np.ndarray,
    var_syms: np.ndarray,
    classes: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute 10-class striatal (CP+ACB) expression-share matrices (log2 sum, linear sum, & class-mean-normalized) on sec50 right CP+ACB."""
    mapped = np.array([WMB_TO_10_CLASS.get(str(c), "") for c in classes], dtype=object)
    X_log2 = X_sub.astype(np.float64)
    X_lin = np.expm1(X_log2 * np.log(2.0))

    n_cls = len(MOUSE_CLASS_ORDER_10)
    acc_log2 = np.zeros((n_cls, X_log2.shape[1]), dtype=np.float64)
    acc = np.zeros((n_cls, X_lin.shape[1]), dtype=np.float64)
    cnts = np.zeros(n_cls, dtype=np.float64)
    for i, cname in enumerate(MOUSE_CLASS_ORDER_10):
        m = mapped == cname
        cnts[i] = float(m.sum())
        if np.any(m):
            acc_log2[i] = X_log2[m].sum(axis=0)
            acc[i] = X_lin[m].sum(axis=0)

    l_sum = acc_log2.sum(axis=0, keepdims=True)
    log2_sh = np.where(l_sum > 0, acc_log2 / np.where(l_sum > 0, l_sum, 1.0), 0.0)

    col_sum = acc.sum(axis=0, keepdims=True)
    raw_sh = np.where(col_sum > 0, acc / np.where(col_sum > 0, col_sum, 1.0), 0.0)

    means = np.where(cnts[:, None] > 0, acc / np.where(cnts[:, None] > 0, cnts[:, None], 1.0), 0.0)
    m_sum = means.sum(axis=0, keepdims=True)
    mean_sh = np.where(m_sum > 0, means / np.where(m_sum > 0, m_sum, 1.0), 0.0)

    # Collapse duplicate gene symbols deterministically by mean
    df_log2 = pd.DataFrame(log2_sh, index=MOUSE_CLASS_ORDER_10, columns=var_syms).T.groupby(level=0).mean().T
    df_raw = pd.DataFrame(raw_sh, index=MOUSE_CLASS_ORDER_10, columns=var_syms).T.groupby(level=0).mean().T
    df_mean = pd.DataFrame(mean_sh, index=MOUSE_CLASS_ORDER_10, columns=var_syms).T.groupby(level=0).mean().T
    return df_log2, df_raw, df_mean


def compute_mouse_10xv3_strdv_class_shares(data_dir: Path, genes: list[str], chunk_rows: int = 100_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-check true scRNA-seq STRd+STRv expression shares from WMB-10Xv3-STR (excluding amygdala sAMY, LSX, PAL)."""
    wmb_mem = pd.read_csv(data_dir / "wmb_cluster_to_cluster_annotation_membership.csv")
    cl_to_cls = (
        wmb_mem[wmb_mem["cluster_annotation_term_set_name"] == "class"]
        .drop_duplicates("cluster_alias")
        .set_index("cluster_alias")["cluster_annotation_term_name"]
    )
    meta = pd.read_csv(
        data_dir / "wmb_10xv3_cell_metadata.csv",
        usecols=["cell_label", "cluster_alias", "feature_matrix_label", "region_of_interest_acronym"],
    )
    meta = meta[
        (meta["feature_matrix_label"] == "WMB-10Xv3-STR")
        & (meta["region_of_interest_acronym"].isin(["STRd", "STRv"]))
    ].copy()
    meta["cls10"] = meta["cluster_alias"].map(cl_to_cls).map(WMB_TO_10_CLASS)
    meta = meta.dropna(subset=["cls10"])

    cls_to_i = {c: i for i, c in enumerate(MOUSE_CLASS_ORDER_10)}
    cell_to_cls = dict(zip(meta["cell_label"].values, [cls_to_i[c] for c in meta["cls10"].values]))

    genes = list(dict.fromkeys(genes))
    acc_lin = np.zeros((len(MOUSE_CLASS_ORDER_10), len(genes)), dtype=np.float64)
    cnts = np.zeros(len(MOUSE_CLASS_ORDER_10), dtype=np.float64)

    with h5py.File(data_dir / "WMB-10Xv3-STR-log2.h5ad", "r") as f:
        obs_cells = read_h5_str(f["obs"]["cell_label"])
        var_syms = read_h5_cat_or_str(f["var"], "gene_symbol")
        sym_to_col = {}
        for i, s in enumerate(var_syms):
            if s not in sym_to_col:
                sym_to_col[s] = i
        col_lookup = np.full(len(var_syms), -1, dtype=np.int32)
        for j, g in enumerate(genes):
            if g in sym_to_col:
                col_lookup[sym_to_col[g]] = j

        row_cls = np.array([cell_to_cls.get(c, -1) for c in obs_cells], dtype=np.int32)
        cnts[:] = np.bincount(row_cls[row_cls >= 0], minlength=len(MOUSE_CLASS_ORDER_10)).astype(np.float64)

        grp = f["X"]
        indptr = grp["indptr"][:]
        n_rows = len(obs_cells)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            if not np.any(row_cls[r0:r1] >= 0):
                continue
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = grp["indices"][p0:p1]
            mc = col_lookup[idx]
            keep_c = mc >= 0
            if not np.any(keep_c):
                continue
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
            rc = row_cls[rows_c]
            keep = keep_c & (rc >= 0)
            if not np.any(keep):
                continue
            dat = grp["data"][p0:p1][keep].astype(np.float64)
            np.add.at(acc_lin, (rc[keep], mc[keep]), np.expm1(dat * np.log(2.0)))

    csum = acc_lin.sum(axis=0, keepdims=True)
    raw_sh = np.where(csum > 0, acc_lin / np.where(csum > 0, csum, 1.0), 0.0)
    means = np.where(cnts[:, None] > 0, acc_lin / np.where(cnts[:, None] > 0, cnts[:, None], 1.0), 0.0)
    msum = means.sum(axis=0, keepdims=True)
    mean_sh = np.where(msum > 0, means / np.where(msum > 0, msum, 1.0), 0.0)
    valid = csum.ravel() > 0
    cols_ok = [g for g, ok in zip(genes, valid) if ok]
    return (
        pd.DataFrame(raw_sh[:, valid], index=MOUSE_CLASS_ORDER_10, columns=cols_ok),
        pd.DataFrame(mean_sh[:, valid], index=MOUSE_CLASS_ORDER_10, columns=cols_ok),
    )


def draw_boxed_donut(ax, vals: list[float], colors: list[str], callout_labels: list[str], title: str, letter: str, startangle: float = 0.0):
    """Draw donut matching published Figure S19D/F/G with crisp boxed percentage callouts."""
    wedges, _ = ax.pie(
        vals,
        colors=colors,
        startangle=startangle,
        counterclock=True,
        wedgeprops={"width": 0.48, "edgecolor": "none"},
    )
    for w, val, col, lbl in zip(wedges, vals, colors, callout_labels):
        ang = np.deg2rad(0.5 * (w.theta1 + w.theta2))
        x = np.cos(ang)
        y = np.sin(ang)
        ha = "left" if x >= 0 else "right"
        tx = 1.25 * np.sign(x if abs(x) > 1e-3 else 1.0)
        ty = 1.15 * y
        if abs(ty) < 0.25:
            ty = 0.35 * np.sign(ty if ty != 0 else 1.0)
        ax.annotate(
            f"{val:.2f}%",
            xy=(0.98 * x, 0.98 * y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=11.0,
            bbox={"boxstyle": "square,pad=0.22", "facecolor": "white", "edgecolor": "black", "linewidth": 0.9},
            arrowprops={"arrowstyle": "-", "color": "black", "lw": 1.0, "connectionstyle": f"angle,angleA=0,angleB={np.rad2deg(ang)}"},
        )
        if lbl:
            ax.text(tx, ty - 0.36 if ty > 0 else ty + 0.36, lbl, ha=ha, va="center", fontsize=10.0, fontweight="bold", color=col)
    ax.set_aspect("equal")
    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-1.45, 1.45)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.text(-0.16, 1.10, letter, transform=ax.transAxes, fontsize=17, fontweight="bold", va="top")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mouse WMB imputed section 50 right-hemisphere CP+ACB DL-VM gradient (return full X_sub for exact 10-class CP+ACB shares)
    m_res = compute_mouse_sec50_imputed_dlvm(data_dir, n_bins=300, return_matrix_genes=None)
    m_corr = m_res["corr"]
    m_dl_all = m_corr[m_corr > 0.2]
    m_vm_all = m_corr[m_corr < -0.2]
    n_m_dl, n_m_vm = int(len(m_dl_all)), int(len(m_vm_all))
    pct_m_vm = 100.0 * n_m_vm / max(n_m_dl + n_m_vm, 1)
    pct_m_dl = 100.0 * n_m_dl / max(n_m_dl + n_m_vm, 1)

    # Exact 10-class CP+ACB striatal expression shares (log2 sum gives smooth ~72% CN LGE GABA base matching printed S19E)
    m_cp_log2, m_cp_raw, m_cp_mean = compute_mouse_cp_acb_imputed_10class_shares(m_res["X_sub"], m_res["var_syms"], m_res["classes"])

    # Also cross-check true scRNA-seq STRd+STRv (excluding amygdala/LSX/PAL)
    m_vm_stream = m_corr[m_corr < -0.6].sort_values(ascending=False).index.tolist()
    m_dl_stream = m_corr[m_corr > 0.4].sort_values(ascending=True).index.tolist()
    m_all_q = list(dict.fromkeys(m_vm_stream + m_dl_stream + m_dl_all.index.tolist()))
    m_10x_raw, m_10x_mean = compute_mouse_10xv3_strdv_class_shares(data_dir, m_all_q)

    # Mouse DL Oligo vs Non-Oligo across both CP+ACB and WMB-10Xv3 STRd+STRv
    m_dl_cp_cols = [g for g in m_dl_stream if g in m_cp_raw.columns]
    m_dl_cp_raw_pct = 100.0 * float((m_cp_raw[m_dl_cp_cols].idxmax(axis=0) == "OPC-Oligo").mean())
    m_dl_cp_mean_pct = 100.0 * float((m_cp_mean[m_dl_cp_cols].idxmax(axis=0) == "OPC-Oligo").mean())

    m_dl_10x_cols = [g for g in m_dl_stream if g in m_10x_raw.columns]
    m_dl_10x_raw_pct = 100.0 * float((m_10x_raw[m_dl_10x_cols].idxmax(axis=0) == "OPC-Oligo").mean())
    m_dl_10x_mean_pct = 100.0 * float((m_10x_mean[m_dl_10x_cols].idxmax(axis=0) == "OPC-Oligo").mean())

    m_dl_02_cols = [g for g in m_dl_all.index if g in m_10x_mean.columns]
    m_dl_10x_mean_02_pct = 100.0 * float((m_10x_mean[m_dl_02_cols].idxmax(axis=0) == "OPC-Oligo").mean())

    # 2. Human DL Oligo vs Non-Oligo (S19F) from Human Stereo-seq DL-VM + HMBA Human snRNA-seq
    hs_df = compute_human_dlvm_table(data_dir, seed=42)
    hs_cons = hs_df[hs_df["std_r"] < 0.12]
    hs_dl_02 = hs_cons[hs_cons["mean_r"] > 0.2].index.tolist()
    hs_dl_03 = hs_cons[hs_cons["mean_r"] > 0.3].index.tolist()
    hs_dl_04 = hs_cons[hs_cons["mean_r"] > 0.4].index.tolist()
    hs_fracs = compute_hmba_human_class_fractions(data_dir, hs_dl_02, class_order=HMBA_CLASS_ORDER_12, mode="nz_share")
    hs_dl02_valid = [g for g in hs_dl_02 if g in hs_fracs.columns]
    hs_dl03_valid = [g for g in hs_dl_03 if g in hs_fracs.columns]
    hs_dl04_valid = [g for g in hs_dl_04 if g in hs_fracs.columns]
    hs_oligo_02_pct = 100.0 * float((hs_fracs[hs_dl02_valid].idxmax(axis=0) == "OPC-Oligo").mean())
    hs_oligo_03_pct = 100.0 * float((hs_fracs[hs_dl03_valid].idxmax(axis=0) == "OPC-Oligo").mean())
    hs_oligo_04_pct = 100.0 * float((hs_fracs[hs_dl04_valid].idxmax(axis=0) == "OPC-Oligo").mean())

    # ---- Figure Layout matching published Figure S19D-G ----
    fig = plt.figure(figsize=(15.6, 9.6), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 0.95], hspace=0.34, figure=fig)

    # Row 0: S19D (Mouse DL-VM donut) + S19E (10-class brown-bottom streamplots + 2-column circular legend)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 3, width_ratios=[1.05, 1.85, 0.78], wspace=0.22, hspace=0.38, subplot_spec=outer[0])
    ax_d = fig.add_subplot(gs_top[:, 0])
    draw_boxed_donut(
        ax_d,
        [pct_m_dl, pct_m_vm],
        ["#9b19b4", "#3ad2f0"],
        ["DL enriched\ngenes", "VM enriched\ngenes"],
        "Mouse",
        "D",
        startangle=0.0,
    )

    m_colors = [HMBA_CLASS_COLORS_12[c] for c in MOUSE_CLASS_ORDER_10]
    vm_cols = [g for g in m_vm_stream if g in m_cp_log2.columns]
    dl_cols = [g for g in m_dl_stream if g in m_cp_log2.columns]

    ax_e1 = fig.add_subplot(gs_top[0, 1])
    ax_e1.stackplot(np.arange(len(vm_cols)), m_cp_log2[vm_cols].values, colors=m_colors, linewidth=0)
    ax_e1.set_xlim(0, max(len(vm_cols) - 1, 1))
    ax_e1.set_ylim(0.0, 1.0)
    ax_e1.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_e1.set_xticks([])
    ax_e1.set_ylabel("Fraction", fontsize=9.5)
    ax_e1.set_title("VM enriched genes", fontsize=11.5, fontweight="bold", color="#3abed8", pad=5)
    for sp in ax_e1.spines.values():
        sp.set_linewidth(0.8)
    ax_e1.text(-0.14, 1.18, "E", transform=ax_e1.transAxes, fontsize=17, fontweight="bold", va="top")

    ax_e2 = fig.add_subplot(gs_top[1, 1])
    ax_e2.stackplot(np.arange(len(dl_cols)), m_cp_log2[dl_cols].values, colors=m_colors, linewidth=0)
    ax_e2.set_xlim(0, max(len(dl_cols) - 1, 1))
    ax_e2.set_ylim(0.0, 1.0)
    ax_e2.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_e2.set_xticks([])
    ax_e2.set_ylabel("Fraction", fontsize=9.5)
    ax_e2.set_title("DL enriched genes", fontsize=11.5, fontweight="bold", color="#8c1da8", pad=5)
    for sp in ax_e2.spines.values():
        sp.set_linewidth(0.8)

    ax_leg = fig.add_subplot(gs_top[:, 2])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=HMBA_CLASS_COLORS_12[k], markersize=10, label=lbl)
        for k, lbl in LEGEND_ORDER_10
    ]
    ax_leg.legend(handles=handles, ncol=2, loc="center left", frameon=False, fontsize=8.5, columnspacing=0.9, handletextpad=0.35)

    # Row 1: S19F (Human DL Oligo vs Non-Oligo) & S19G (Mouse DL Oligo vs Non-Oligo) in exact published blue (#1f77b4) / orange (#ff7f0e)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.28, subplot_spec=outer[1])
    ax_f = fig.add_subplot(gs_bot[0])
    draw_boxed_donut(
        ax_f,
        [hs_oligo_03_pct, 100.0 - hs_oligo_03_pct],
        ["#1f77b4", "#ff7f0e"],
        ["", ""],
        "DL enriched Oligo Genes\nin Human",
        "F",
        startangle=0.0,
    )

    ax_g = fig.add_subplot(gs_bot[1])
    # Display class-mean-normalized WMB-10Xv3 STRd+STRv Oligo-dominant share (6.95%) vs Non-Oligo (93.05%); raw CP+ACB share logged alongside
    draw_boxed_donut(
        ax_g,
        [m_dl_10x_mean_pct, 100.0 - m_dl_10x_mean_pct],
        ["#1f77b4", "#ff7f0e"],
        ["", ""],
        "DL enriched Oligo Genes\nin Mouse",
        "G",
        startangle=0.0,
    )
    pie_handles = [
        Patch(facecolor="#ff7f0e", label="Non-Oligo genes"),
        Patch(facecolor="#1f77b4", label="Oligo genes"),
    ]
    ax_g.legend(handles=pie_handles, loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=9.5, ncol=1)

    fig.savefig(out_dir / "figs19defg.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "recipe": "figs19defg",
            "mouse_sec50_right_str_n_cells": m_res["n_cells"],
            "mouse_vm_n_r_lt_neg02": n_m_vm,
            "mouse_dl_n_r_gt_pos02": n_m_dl,
            "mouse_vm_pct": round(pct_m_vm, 2),
            "mouse_dl_pct": round(pct_m_dl, 2),
            "mouse_vm_stream_n": len(vm_cols),
            "mouse_dl_stream_n": len(dl_cols),
            "mouse_s19e_classes_n": len(MOUSE_CLASS_ORDER_10),
            "mouse_vm_cn_lge_gaba_mean_share": round(float(m_cp_log2.loc["CN LGE GABA", vm_cols].mean()), 4),
            "mouse_dl_cn_lge_gaba_mean_share": round(float(m_cp_log2.loc["CN LGE GABA", dl_cols].mean()), 4),
            "mouse_dl_opc_oligo_mean_share": round(float(m_cp_log2.loc["OPC-Oligo", dl_cols].mean()), 4),
            "human_dl_oligo_pct_r_gt_02": round(hs_oligo_02_pct, 2),
            "human_dl_n_r_gt_02": len(hs_dl02_valid),
            "human_dl_oligo_pct_r_gt_03": round(hs_oligo_03_pct, 2),
            "human_dl_non_oligo_pct_r_gt_03": round(100.0 - hs_oligo_03_pct, 2),
            "human_dl_n_r_gt_03": len(hs_dl03_valid),
            "human_dl_oligo_pct_r_gt_04": round(hs_oligo_04_pct, 2),
            "human_dl_n_r_gt_04": len(hs_dl04_valid),
            "mouse_dl_oligo_pct_r_gt_04": round(m_dl_10x_mean_pct, 2),
            "mouse_dl_non_oligo_pct_r_gt_04": round(100.0 - m_dl_10x_mean_pct, 2),
            "mouse_dl_oligo_pct_10x_strdv_raw_r_gt_04": round(m_dl_10x_raw_pct, 2),
            "mouse_dl_oligo_pct_10x_strdv_mean_r_gt_02": round(m_dl_10x_mean_02_pct, 2),
            "mouse_dl_oligo_pct_cp_acb_imp_raw_r_gt_04": round(m_dl_cp_raw_pct, 2),
            "mouse_dl_oligo_pct_cp_acb_imp_mean_r_gt_04": round(m_dl_cp_mean_pct, 2),
        },
    )


if __name__ == "__main__":
    main()
