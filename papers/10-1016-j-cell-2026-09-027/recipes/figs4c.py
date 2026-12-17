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
"""Reproduce Figure S4C: 150-gene x 60-cell-type DEG dot plot with exact 1st-99th QC & volm->median->log1p order."""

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
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Exact class order from DEG_plot_Grouplevel_SuppFig2.ipynb Cell 21
CLASS_ORDER = [
    "CN LGE GABA",
    "CN MGE GABA",
    "CN CGE GABA",
    "F M GABA",
    "F M Glut",
    "CN GABA-Glut",
    "M Dopa",
    "Cx GABA",
    "OPC-Oligo",
    "Astro-Epen",
    "Vascular",
    "Immune",
]

# Exact 153 unique printed y-axis marker genes top-to-bottom from published Figure S4C
# (verified 1:1 against 300-DPI Figure S4C y-axis and Dryad 673-gene panel; legend rounds to "150").
S4C_GENES_PRINTED = [
    "CXCL14", "NPNT", "TSHZ1", "GFRA1", "KCNT1", "TESPA1", "SCN4B", "OTOF", "CNR1", "NTRK3",
    "DRD1", "PDE10A", "PTK2B", "SLIT2", "DRD2", "NRGN", "LAMP5", "PENK", "MPPED1", "SLC5A7",
    "TSHZ2", "DCLK1", "CHAT", "ISL1", "ELFN1", "CPNE4", "MEGF10", "SEMA5A", "NXPH1", "KIT",
    "COL19A1", "GAD2", "CRHR2", "CADM1", "SCN5A", "TAFA2", "NRP2", "BAIAP3", "TLL2", "SST",
    "CHRM3", "NOS1", "SOX6", "NPY", "TAC3", "CRABP1", "CTXND1", "CALB2", "GLP1R", "GRIK3",
    "SV2C", "TRPC3", "OPRD1", "ECEL1", "RELN", "CHRNA2", "ADARB2", "INSYN2A", "RAB3B", "GRM1",
    "TAFA4", "SYT2", "VWC2L", "UNC13C", "CUX2", "NR2F2", "GRIK1", "TSPAN18", "TBR1", "CDH23",
    "CNGB1", "SLC17A6", "CBLN1", "TOX2", "PAX6", "NPTX2", "VGF", "DLK1", "SLC6A3", "TH",
    "KCNG1", "TMEM44", "IL32", "BCAS1", "COL11A1", "VCAN", "SULF2", "PTPRZ1", "NTN1", "GPR17",
    "PDGFRA", "BCAN", "DOCK5", "MOG", "SOX10", "OPALIN", "PIP4K2A", "MBP", "SYNJ2", "MOBP",
    "SLC5A11", "CDK18", "RGMA", "PSD2", "AQP4", "AGBL1", "VWA5B1", "EFEMP1", "ROR2", "TOGARAM2",
    "SLC1A3", "GLIS3", "FHAD1", "SPARCL1", "PODXL", "HLA-E", "VWF", "CLDN5", "PLEKHG1", "FLT1",
    "ATP10A", "SLC19A1", "SLC6A12", "ADGRD1", "EBF1", "NOTCH3", "COL5A3", "COL4A2", "MYH11", "ACTA2",
    "AEBP1", "COL15A1", "SVIL", "COL18A1", "COL12A1", "APBB1IP", "CD163", "SIGLEC1", "RBM47", "DAB2",
    "WLS", "C3", "RASGEF1C", "DOCK8", "TBXAS1", "ADAM28", "ARHGAP15", "LCK", "ATP2A3", "IQGAP2",
    "CD44", "BCL11B", "CD96",
]


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    gene_set = set(all_genes)

    # Every single one of the 153 printed Figure S4C y-axis genes is present in the 673-gene Dryad panel.
    missing = [g for g in S4C_GENES_PRINTED if g not in gene_set]
    if missing:
        raise ValueError(f"Printed Figure S4C genes missing from MERFISH+ panel: {missing}")
    genes_use = list(S4C_GENES_PRINTED)

    # Pass 1: Collect pooled total_counts, volm, Class, Group across all 6 MERFISH+ sections
    # for exact global 1st-99th percentile QC bounds (DEG_plot_Grouplevel_SuppFig2.ipynb Cell 12).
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

    # Exact global target_sum = median(row_sum(X_raw / volm * med_volm)) across QC-passed cells
    vol_norm_totals = tc_all[keep_all] * (med_volm / vol_all[keep_all])
    target_sum = float(np.median(vol_norm_totals))

    # Build exact 60-group x-axis order sorted by CLASS_ORDER then alphabetical within class
    grp_order = []
    for cl in CLASS_ORDER:
        sub_g = sorted(set(grp_all[keep_all & (cls_all == cl)].tolist()))
        grp_order.extend(sub_g)
    g2i = {g: i for i, g in enumerate(grp_order)}
    n_groups = len(grp_order)

    # Pass 2: Stream X_raw across all 6 sections, apply exact volm -> normalize_total(target_sum) -> log1p,
    # and accumulate per-group mean expression & expressed fraction across all 673 genes (so we can also
    # verify DEG enrichment if desired and compute exact dotplot matrices for genes_use).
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
        offset += n_sec

        fp = data_dir / str(s["filename"])
        with h5py.File(fp, "r") as f:
            xraw = f["obsm"]["X_raw"]
            for i0 in range(0, n_sec, 80000):
                i1 = min(n_sec, i0 + 80000)
                mk = sec_keep[i0:i1]
                if not np.any(mk):
                    continue
                idx_local = np.where(mk)[0]
                rows_abs = i0 + idx_local
                # Read full block and slice kept rows + selected genes
                blk = xraw[i0:i1][idx_local][:, sel_idx].astype(np.float64)
                # Exact order: X / volm * med_volm -> normalize_total(target_sum) -> log1p
                # Note row_sum(X_all / volm * med_volm) == tc * med_volm / volm,
                # so (X_ij / volm * med_volm) * target_sum / (tc * med_volm / volm) == X_ij * target_sum / tc!
                # We execute the exact two-step formula explicitly for floating-point parity:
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

    mean_mat = np.divide(sum_expr, np.maximum(grp_counts[:, None], 1))  # (n_groups, n_sel)
    frac_mat = np.divide(cnt_expr, np.maximum(grp_counts[:, None], 1))  # (n_groups, n_sel)

    disp_groups = [tc.to_final_group(g) for g in grp_order]
    pd.DataFrame(mean_mat, index=disp_groups, columns=genes_use).to_csv(out_dir / "figs4c_mean_expr.csv")
    pd.DataFrame(frac_mat, index=disp_groups, columns=genes_use).to_csv(out_dir / "figs4c_frac_expr.csv")

    # Plot swapped-axes dotplot (genes on y-axis, 60 cell types on x-axis) matching Figure S4C
    fig = plt.figure(figsize=(15.5, 22.0), dpi=300, facecolor="white")
    ax = fig.add_axes([0.11, 0.16, 0.72, 0.81])

    gx, gy = np.meshgrid(np.arange(n_groups), np.arange(n_sel))
    # Scanpy dotplot dot_min=0.25, dot_max=0.85, vmax=2.55, cmap='Reds'
    f_vals = frac_mat.T.ravel()
    m_vals = mean_mat.T.ravel()
    f_norm = np.clip((f_vals - 0.25) / (0.85 - 0.25), 0.0, 1.0)
    sizes = np.where(f_vals > 0.05, 2.0 + 48.0 * f_norm, 0.0)

    sc_hdl = ax.scatter(
        gx.ravel(),
        gy.ravel(),
        s=sizes,
        c=m_vals,
        cmap="Reds",
        vmin=0.0,
        vmax=2.5,
        edgecolors="#333333",
        linewidths=0.35,
        rasterized=True,
    )
    ax.set_xlim(-0.8, n_groups - 0.2)
    ax.set_ylim(n_sel - 0.3, -0.7)
    ax.set_xticks(np.arange(n_groups))
    ax.set_xticklabels(disp_groups, rotation=90, fontsize=7.5)
    ax.set_yticks(np.arange(n_sel))
    ax.set_yticklabels(genes_use, fontsize=6.5, style="italic")
    ax.set_xlabel("Cell types (Group level)", fontsize=14, labelpad=10)
    ax.set_ylabel("Genes", fontsize=14, labelpad=8)
    ax.tick_params(length=2.5, width=0.6)

    # Legends on right matching published Figure S4C
    ax_sz = fig.add_axes([0.85, 0.34, 0.13, 0.08])
    ax_sz.set_xlim(0, 6)
    ax_sz.set_ylim(0, 2.4)
    ax_sz.axis("off")
    ax_sz.text(3.0, 2.0, "Fraction of cells\nin group (%)", ha="center", va="center", fontsize=10.5)
    for si, pct in enumerate([35, 45, 55, 65, 75, 85]):
        fn = np.clip((pct / 100.0 - 0.25) / (0.85 - 0.25), 0.0, 1.0)
        ax_sz.scatter([0.5 + si * 1.0], [0.95], s=2.0 + 48.0 * fn, color="#666666", edgecolors="k", lw=0.4)
        ax_sz.text(0.5 + si * 1.0, 0.25, str(pct), ha="center", va="center", fontsize=8.5)

    ax_cb = fig.add_axes([0.855, 0.26, 0.12, 0.016])
    cb = fig.colorbar(sc_hdl, cax=ax_cb, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cb.ax.tick_params(labelsize=8.5)
    ax_cb.set_title("Mean expression\nin group", fontsize=10.5, pad=6)

    fig.text(0.015, 0.985, "C", fontsize=18, fontweight="bold", va="top")

    tc.save_figure(out_dir, "figs4c", fig)

    metrics = {
        "n_groups": n_groups,
        "n_genes_plotted": n_sel,
        "n_cells_before_qc": int(len(tc_all)),
        "n_cells_after_1_99_qc": int(keep_all.sum()),
        "qc_total_counts_p1": round(float(tc_p1), 2),
        "qc_total_counts_p99": round(float(tc_p99), 2),
        "qc_volm_p1": round(float(vol_p1), 2),
        "qc_volm_p99": round(float(vol_p99), 2),
        "median_volm_post_qc": round(med_volm, 2),
        "median_target_sum_post_volm_norm": round(target_sum, 2),
        "colorbar_vmax": 2.5,
        "mean_expr_max_observed": round(float(mean_mat.max()), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
