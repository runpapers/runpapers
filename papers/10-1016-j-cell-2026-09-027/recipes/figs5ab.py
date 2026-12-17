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
"""Reproduce Figure S5A-B: Neuronal group-level DEG dot plot and zoom boxes (1) SPNs & (2) GPe/GP subtypes."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NEURONAL_CLASSES = [
    "CN LGE GABA",
    "CN MGE GABA",
    "CN CGE GABA",
    "F M GABA",
    "F M Glut",
    "CN GABA-Glut",
    "M Dopa",
    "Cx GABA",
]

# Exact 84 neuronal marker genes visible top-to-bottom in published Figure S5A
S5A_GENES = [
    "CYP26B1", "CXCL14", "NPNT", "FOXP2", "TSHZ1", "CACNG5", "DRD1", "GLI3", "TESPA1", "OTOF",
    "CNR1", "LOXHD1", "PTK2B", "DRD2", "GPR88", "GPR6", "PDYN", "WFS1", "LAMP5", "CRYM",
    "SLC24A4", "PENK", "MYO5B", "CCK", "MPPED1", "ELFN1", "TSHZ2", "CPNE4", "SLC5A7", "CHAT",
    "COL19A1", "CTXND1", "NXPH1", "KIT", "GAD2", "SLC17A7", "ZBTB7C", "SCN5A", "FSTL5", "CRHR2",
    "BAIAP3", "VWA5B1", "SST", "FBN2", "NPY", "NOS1", "TRHDE", "CALB2", "CHRNA3", "TAC3",
    "LYPD1", "SEMA5B", "CRABP1", "ADRA1B", "GRIK3", "THSD7B", "ECEL1", "CPNE9", "SULF2", "TRPC3",
    "OPRD1", "SV2C", "GALNT18", "RELN", "COL12A1", "CHRM3", "RAB3B", "GFRA1", "SYT2", "GRM1",
    "VWC2L", "CHRNA7", "TAFA2", "DMBX1", "CUX2", "ZFPM2", "UNC13C", "RGS6", "GRIK1", "TBR1",
    "SULF1", "CNGB1", "OPRM1", "NPTX2", "CLMP", "TOX2", "DCLK1", "CBLN1", "SLC6A3", "TH",
    "ISL1", "KCNG1",
]

BOX1_HIGHLIGHT = {"TESPA1", "LOXHD1", "WFS1"}
BOX2_HIGHLIGHT = {"RAB3B", "SYT2", "GRM1"}

# Exact Box (1) and Box (2) group subsets (preprint Dryad keys) matching Figure S5B
BOX1_GROUPS = [
    "GPe MEIS2-SOX6 GABA", "OT D1 ICj", "STR D1D2 Hybrid MSN", "STRd D1 Matrix MSN",
    "STRd D1 Striosome MSN", "STRd D2 Matrix MSN", "STRd D2 StrioMat Hybrid MSN",
    "STRd D2 Striosome MSN", "STRv D1 MSN", "STRv D1 NUDAP MSN", "STRv D2 MSN",
]
BOX2_GROUPS = [
    "AMY-SLEA-BNST GABA", "GPe SOX6-CTXND1 GABA", "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "GPi Core", "SN EBF2 GABA", "SN GATA3-PVALB GABA", "SN SEMA5A GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA", "ZI-HTH GABA", "BF SKOR1 Glut",
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    gene_set = set(all_genes)
    genes_use = [g for g in S5A_GENES if g in gene_set]

    # Pass 1: exact 1st-99th QC across all 6 MERFISH+ sections
    tc_list, vol_list, cls_list, grp_list = [], [], [], []
    sec_sizes = []
    for s in tc.MERFISH_SAMPLES:
        d = tc.load_merfish_obs(data_dir, str(s["key"]), ["total_counts", "volm", "Class", "Group"])
        tc_list.append(d["total_counts"].astype(np.float64))
        vol_list.append(d["volm"].astype(np.float64))
        cls_list.append(d["Class"])
        grp_list.append(d["Group"])
        sec_sizes.append(len(d["Group"]))

    tc_all = np.concatenate(tc_list)
    vol_all = np.concatenate(vol_list)
    cls_all = np.concatenate(cls_list)
    grp_all = np.concatenate(grp_list)

    tc_p1, tc_p99 = np.percentile(tc_all, [1, 99])
    vol_p1, vol_p99 = np.percentile(vol_all, [1, 99])
    keep_all = (tc_all > tc_p1) & (tc_all < tc_p99) & (vol_all > vol_p1) & (vol_all < vol_p99)
    med_volm = float(np.median(vol_all[keep_all]))
    target_sum = float(np.median(tc_all[keep_all] * (med_volm / vol_all[keep_all])))

    # Neuronal groups sorted by NEURONAL_CLASSES -> alphabetical
    grp_order = []
    for cl in NEURONAL_CLASSES:
        sub_g = sorted(set(grp_all[keep_all & (cls_all == cl)].tolist()))
        grp_order.extend(sub_g)
    g2i = {g: i for i, g in enumerate(grp_order)}
    n_groups = len(grp_order)

    sel_idx = np.array([all_genes.index(g) for g in genes_use], dtype=np.int64)
    n_sel = len(genes_use)
    sum_expr = np.zeros((n_groups, n_sel), dtype=np.float64)
    cnt_expr = np.zeros((n_groups, n_sel), dtype=np.int64)
    grp_counts = np.zeros(n_groups, dtype=np.int64)

    offset = 0
    for s, n_sec in zip(tc.MERFISH_SAMPLES, sec_sizes):
        sec_keep = keep_all[offset : offset + n_sec]
        sec_vol = vol_all[offset : offset + n_sec]
        sec_tc = tc_all[offset : offset + n_sec]
        sec_grp = grp_all[offset : offset + n_sec]
        sec_cls = cls_all[offset : offset + n_sec]
        offset += n_sec
        is_neu = np.isin(sec_cls, NEURONAL_CLASSES)

        fp = data_dir / str(s["filename"])
        with h5py.File(fp, "r") as f:
            xraw = f["obsm"]["X_raw"]
            for i0 in range(0, n_sec, 80000):
                i1 = min(n_sec, i0 + 80000)
                mk = sec_keep[i0:i1] & is_neu[i0:i1]
                if not np.any(mk):
                    continue
                idx_local = np.where(mk)[0]
                rows_abs = i0 + idx_local
                blk = xraw[i0:i1][idx_local][:, sel_idx].astype(np.float64)
                v_sub = sec_vol[rows_abs][:, None]
                t_sub = (sec_tc[rows_abs] * (med_volm / sec_vol[rows_abs]))[:, None]
                blk = (blk / v_sub) * med_volm
                blk = np.log1p(blk * (target_sum / np.maximum(t_sub, 1e-12)))

                gids = np.array([g2i[g] for g in sec_grp[rows_abs]], dtype=np.int32)
                for gid in np.unique(gids):
                    mg = gids == gid
                    sum_expr[gid] += blk[mg].sum(axis=0)
                    cnt_expr[gid] += (blk[mg] > 0).sum(axis=0)
                    grp_counts[gid] += int(mg.sum())

    mean_mat = np.divide(sum_expr, np.maximum(grp_counts[:, None], 1))
    frac_mat = np.divide(cnt_expr, np.maximum(grp_counts[:, None], 1))
    disp_groups = [tc.to_final_group(g) for g in grp_order]

    mean_df = pd.DataFrame(mean_mat, index=grp_order, columns=genes_use)
    frac_df = pd.DataFrame(frac_mat, index=grp_order, columns=genes_use)
    mean_df.rename(index=tc.PREPRINT_TO_FINAL_GROUP).to_csv(out_dir / "figs5a_mean_expr.csv")
    frac_df.rename(index=tc.PREPRINT_TO_FINAL_GROUP).to_csv(out_dir / "figs5a_frac_expr.csv")

    # Combined Figure S5A (left) + S5B zoom (1) top-right & (2) bottom-right
    fig = plt.figure(figsize=(17.5, 16.0), dpi=300, facecolor="white")

    # Panel S5A
    ax_a = fig.add_axes([0.07, 0.04, 0.56, 0.78])
    gx, gy = np.meshgrid(np.arange(n_groups), np.arange(n_sel))
    f_vals = frac_mat.T.ravel()
    m_vals = mean_mat.T.ravel()
    sizes = np.clip(f_vals, 0.0, 1.0) * 52.0
    sc_a = ax_a.scatter(
        gx.ravel(), gy.ravel(), s=sizes, c=m_vals, cmap="Reds", vmin=0.0, vmax=5.0,
        edgecolors="#222222", linewidths=0.35, rasterized=True,
    )
    ax_a.set_xlim(-0.8, n_groups - 0.2)
    ax_a.set_ylim(n_sel - 0.2, -0.8)
    ax_a.xaxis.tick_top()
    ax_a.set_xticks(np.arange(n_groups))
    ax_a.set_xticklabels(disp_groups, rotation=90, fontsize=7.5)
    ax_a.set_yticks(np.arange(n_sel))
    ax_a.set_yticklabels(genes_use, fontsize=7.0, style="italic")

    # Highlight Box (1) and Box (2) on S5A
    b1_x0 = grp_order.index(BOX1_GROUPS[0]) - 0.5
    b1_x1 = grp_order.index(BOX1_GROUPS[-1]) + 0.5
    b1_y0 = genes_use.index("CYP26B1") - 0.5
    b1_y1 = genes_use.index("PENK") + 0.5
    ax_a.add_patch(patches.Rectangle((b1_x0, b1_y0), b1_x1 - b1_x0, b1_y1 - b1_y0, fill=False, edgecolor="k", lw=1.6))
    ax_a.text(b1_x0 + 0.4, b1_y1 - 0.6, "(1)", fontsize=13, fontweight="bold", va="bottom", ha="left")

    b2_x0 = grp_order.index(BOX2_GROUPS[0]) - 0.5
    b2_x1 = grp_order.index(BOX2_GROUPS[-1]) + 0.5
    b2_y0 = genes_use.index("CHRM3") - 0.5
    b2_y1 = genes_use.index("TBR1") + 0.5
    ax_a.add_patch(patches.Rectangle((b2_x0, b2_y0), b2_x1 - b2_x0, b2_y1 - b2_y0, fill=False, edgecolor="k", lw=1.6))
    ax_a.text(b2_x0 + 0.4, b2_y1 - 0.6, "(2)", fontsize=13, fontweight="bold", va="bottom", ha="left")
    fig.text(0.01, 0.97, "A", fontsize=18, fontweight="bold", va="top")

    # Panel S5B (1) top-right and (2) bottom-right
    fig.text(0.66, 0.97, "B", fontsize=18, fontweight="bold", va="top")

    b1_genes = genes_use[genes_use.index("CYP26B1") : genes_use.index("PENK") + 1]
    b2_genes = genes_use[genes_use.index("CHRM3") : genes_use.index("TBR1") + 1]

    for tag, g_sub, c_sub, hl_set, pos in [
        ("(1)", b1_genes, BOX1_GROUPS, BOX1_HIGHLIGHT, [0.73, 0.53, 0.24, 0.29]),
        ("(2)", b2_genes, BOX2_GROUPS, BOX2_HIGHLIGHT, [0.73, 0.14, 0.23, 0.21]),
    ]:
        ax_z = fig.add_axes(pos)
        sub_m = mean_df.loc[c_sub, g_sub].to_numpy()
        sub_f = frac_df.loc[c_sub, g_sub].to_numpy()
        zx, zy = np.meshgrid(np.arange(len(c_sub)), np.arange(len(g_sub)))
        ax_z.scatter(
            zx.ravel(), zy.ravel(), s=np.clip(sub_f.T.ravel(), 0, 1) * 95.0,
            c=sub_m.T.ravel(), cmap="Reds", vmin=0.0, vmax=5.0,
            edgecolors="#222222", linewidths=0.5,
        )
        ax_z.set_xlim(-0.6, len(c_sub) - 0.4)
        ax_z.set_ylim(len(g_sub) - 0.4, -0.6)
        ax_z.xaxis.tick_top()
        ax_z.set_xticks(np.arange(len(c_sub)))
        ax_z.set_xticklabels([tc.to_final_group(g) for g in c_sub], rotation=90, fontsize=8.0)
        ax_z.set_yticks(np.arange(len(g_sub)))
        ax_z.set_yticklabels(g_sub, fontsize=8.5, style="italic")
        for lbl_obj, gn in zip(ax_z.get_yticklabels(), g_sub):
            if gn in hl_set:
                lbl_obj.set_color("red")
                lbl_obj.set_fontweight("bold")
        ax_z.text(-0.34, 1.15, tag, transform=ax_z.transAxes, fontsize=15, fontweight="bold")

    # Shared legends below S5B
    ax_sz = fig.add_axes([0.69, 0.04, 0.13, 0.06])
    ax_sz.set_xlim(0, 5)
    ax_sz.set_ylim(0, 2.2)
    ax_sz.axis("off")
    ax_sz.text(2.5, 1.9, "Fraction of cells\nin group (%)", ha="center", va="center", fontsize=9.5)
    for si, pct in enumerate([20, 40, 60, 80, 100]):
        ax_sz.scatter([0.5 + si * 1.0], [0.9], s=(pct / 100.0) * 95.0, color="#777777", edgecolors="k", lw=0.5)
        ax_sz.text(0.5 + si * 1.0, 0.25, str(pct), ha="center", va="center", fontsize=8.5)

    ax_cb = fig.add_axes([0.84, 0.06, 0.12, 0.016])
    cb = fig.colorbar(sc_a, cax=ax_cb, orientation="horizontal")
    cb.set_ticks([0, 1, 2, 3, 4, 5])
    cb.ax.tick_params(labelsize=8.5)
    ax_cb.set_title("Mean expression\nin group", fontsize=9.5, pad=6)

    tc.save_figure(out_dir, "figs5ab", fig)

    metrics = {
        "n_neuronal_groups": n_groups,
        "n_genes_s5a": n_sel,
        "box1_n_groups": len(BOX1_GROUPS),
        "box1_n_genes": len(b1_genes),
        "box2_n_groups": len(BOX2_GROUPS),
        "box2_n_genes": len(b2_genes),
        "colorbar_vmin": 0.0,
        "colorbar_vmax": 5.0,
        "tespa1_strd_d1_matrix_mean": round(float(mean_df.loc["STRd D1 Matrix MSN", "TESPA1"]), 4),
        "loxhd1_strd_d1_matrix_mean": round(float(mean_df.loc["STRd D1 Matrix MSN", "LOXHD1"]), 4),
        "wfs1_strv_d1_mean": round(float(mean_df.loc["STRv D1 MSN", "WFS1"]), 4),
        "rab3b_cn_lhx6_gbx1_mean": round(float(mean_df.loc["GPe-NDB-SI LHX6-LHX8-GBX1 GABA", "RAB3B"]), 4),
        "syt2_gpi_core_mean": round(float(mean_df.loc["GPi Core", "SYT2"]), 4),
        "grm1_gpi_core_mean": round(float(mean_df.loc["GPi Core", "GRM1"]), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
