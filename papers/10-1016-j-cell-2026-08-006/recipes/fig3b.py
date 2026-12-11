#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
# ]
# ///
"""Reproduce Figure 3B: Zonated gene expression heatmap across 1,250 genes in 156,892 human matrix MSNs."""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
import numpy as np
import openpyxl
import pandas as pd
from scipy.signal import oaconvolve

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5

# Exact 24 dorsolateral (left) and 24 ventromedial (right) callout genes printed in Figure 3B
DL_CALLOUTS: list[str] = [
    "CNR1", "ZNF385B", "PDE10A", "PLCB1", "EPB41", "SPOCK1",
    "SLC24A2", "RYR3", "MME", "ROBO2", "DPP10", "OPCML",
    "DACH1", "KCND2", "CHRM3", "TRPC6", "GRM3", "ADCY1",
    "CDH7", "SCN4B", "GRIK4", "PTN", "GRIK3", "GPR139",
]
VM_CALLOUTS: list[str] = [
    "CRYM", "HCN1", "ARHGAP6", "GRIA4", "PRKG1", "GABRA5",
    "PDE1C", "ROBO1", "CADM1", "ADCY2", "OPRM1", "CCK",
    "SEMA3E", "GABRG1", "KCNT2", "FGFR2", "GABRA3", "SHANK1",
    "NRP1", "SLC24A4", "PDYN", "DOCK10", "SLC25A48", "NDST4",
]

SPEC_COLORS: dict[str, str] = {
    "Conserved": "#111111",
    "D1-specific": "#1B7E32",
    "D2-specific": "#7B2D8E",
}

GRADIENT_BAR_CMAP = LinearSegmentedColormap.from_list(
    "dl_vm_bar",
    ["#E3000B", "#F2655B", "#FFFFFF", "#7B85BF", "#3B4798"],
    N=256,
)


def _get_env() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir, seed


def _rescue_gene_symbol(val: object) -> tuple[str, bool]:
    """Decode Excel-corrupted MARCH2 (45718 / 2025-03-02) and MARCH10 (45726 / 2025-03-10) gene names."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        iv = int(round(val))
        if iv == 45718:
            return "MARCH2", True
        if iv == 45726:
            return "MARCH10", True
        return str(val), False
    if isinstance(val, (datetime.datetime, datetime.date)):
        if val.month == 3 and val.day == 2:
            return "MARCH2", True
        if val.month == 3 and val.day == 10:
            return "MARCH10", True
        return str(val), False
    s = str(val).strip()
    if s == "45718":
        return "MARCH2", True
    if s == "45726":
        return "MARCH10", True
    return s, False


def _load_data_s6_matrix_genes(xlsx_path: Path) -> tuple[pd.DataFrame, int, int]:
    """Load Data S6 Tabs 4 (D1 matrix) and 5 (D2 matrix) and construct the 1,250-gene union."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)

    def read_sheet(sheet_name: str) -> tuple[pd.DataFrame, int]:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        header = [str(c) for c in rows[0]]
        recs = []
        n_rescued = 0
        for row in rows[1:]:
            if row[0] is None:
                continue
            g, rescued = _rescue_gene_symbol(row[0])
            if rescued:
                n_rescued += 1
            recs.append((g, float(row[1]), float(row[2]), float(row[3])))
        return pd.DataFrame(recs, columns=["gene", "Estimate", "Bonf", "logCPM"]), n_rescued

    d1, r1 = read_sheet("4")
    d2, r2 = read_sheet("5")
    wb.close()

    m = d1.merge(d2, on="gene", how="outer", suffixes=("_d1", "_d2"))
    in_d1 = m["Estimate_d1"].notna()
    in_d2 = m["Estimate_d2"].notna()

    # Check sign conflicts where gene appears in both D1 and D2
    both = in_d1 & in_d2
    sign_conflicts = int(((m.loc[both, "Estimate_d1"] * m.loc[both, "Estimate_d2"]) < 0).sum())

    m["specificity"] = np.where(both, "Conserved", np.where(in_d1, "D1-specific", "D2-specific"))
    m["mean_estimate"] = m[["Estimate_d1", "Estimate_d2"]].mean(axis=1)
    m["direction"] = np.where(m["mean_estimate"] > 0, "Dorsolateral", "Ventromedial")
    return m, r1 + r2, sign_conflicts


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = _get_env()
    rng = np.random.default_rng(seed)

    s6_path = data_dir / "1-s2.0-S0092867426009335-mmc7.xlsx"
    genes_df, n_rescued, sign_conflicts = _load_data_s6_matrix_genes(s6_path)

    rds_path = data_dir / "Atlas_MSN.rds"
    obj = load_seurat_v5(rds_path, layers=("data",), load_umap=False, load_meta=True)
    meta: pd.DataFrame = obj["meta"]
    features: list[str] = obj["features"]
    data_csc = obj["layers"]["data"]

    feat_idx = {g: i for i, g in enumerate(features)}
    celltypes = meta["Celltype"].astype(str).to_numpy()
    d1_mask = celltypes == "D1 matrix MSN"
    d2_mask = celltypes == "D2 matrix MSN"
    mat_idx = np.flatnonzero(d1_mask | d2_mask)
    n_matrix = len(mat_idx)

    # Map all 1,250 union genes to Atlas_MSN features
    mapped_mask = genes_df["gene"].isin(feat_idx)
    n_mapped = int(mapped_mask.sum())
    genes_df = genes_df.loc[mapped_mask].reset_index(drop=True)
    g_rows = np.array([feat_idx[g] for g in genes_df["gene"]], dtype=np.int64)

    # Extract only the 1,250 target gene rows across the 156,892 matrix MSNs in one low-RAM pass
    row_remap = np.full(len(features), -1, dtype=np.int32)
    row_remap[g_rows] = np.arange(len(g_rows), dtype=np.int32)
    expr_raw = np.zeros((len(g_rows), n_matrix), dtype=np.float32)
    indptr = data_csc.indptr
    indices = data_csc.indices
    vals = data_csc.data
    for out_j, col_j in enumerate(mat_idx):
        s_p, e_p = indptr[col_j], indptr[col_j + 1]
        r_mapped = row_remap[indices[s_p:e_p]]
        keep = r_mapped >= 0
        if np.any(keep):
            expr_raw[r_mapped[keep], out_j] = vals[s_p:e_p][keep]
    del obj["layers"], data_csc

    # Order 156,892 matrix MSNs by decreasing CNR1 - CRYM, breaking exact ties (e.g. 0-0)
    # by deterministic random permutation so sample/donor order never bands the score=0 zone
    cnr1_pos = int(np.flatnonzero(genes_df["gene"].to_numpy() == "CNR1")[0])
    crym_pos = int(np.flatnonzero(genes_df["gene"].to_numpy() == "CRYM")[0])
    score = expr_raw[cnr1_pos, :].astype(np.float64) - expr_raw[crym_pos, :].astype(np.float64)
    tie_perm = rng.permutation(n_matrix)
    cell_order = tie_perm[np.argsort(-score[tie_perm], kind="mergesort")]

    expr = expr_raw[:, cell_order]
    del expr_raw

    # Per-gene Z-score across all 156,892 matrix MSNs (ddof=1 matching R scale())
    means = expr.mean(axis=1, keepdims=True, dtype=np.float64)
    stds = expr.std(axis=1, ddof=1, keepdims=True, dtype=np.float64)
    stds = np.where(stds > 0, stds, 1.0)
    Z = ((expr.astype(np.float64) - means) / stds).astype(np.float32)
    del expr

    # Wide symmetric Gaussian smoothing (window=15,000, sd=4,000) + contiguous 600-bin block averaging
    # smoothly bridges the score == 0 dropout plateau without vertical striping
    win = 15000
    sd = 4000.0
    t_k = np.arange(-win, win + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t_k / sd) ** 2)
    kernel /= kernel.sum()
    kernel = kernel.astype(np.float64)

    n_valid = n_matrix - 2 * win
    n_bins = 600
    bin_edges = np.linspace(0, n_valid, n_bins + 1, dtype=np.int64)
    t_axis = np.linspace(-1.0, 1.0, n_bins, dtype=np.float64)
    t_denom = float(np.dot(t_axis, t_axis))

    smoothed_binned = np.empty((len(genes_df), n_bins), dtype=np.float32)
    slopes = np.empty(len(genes_df), dtype=np.float64)
    dl_minus_vm = np.empty(len(genes_df), dtype=np.float64)

    # Batched FFT overlap-add convolution + contiguous block mean for stripe-free rendering and low RAM
    batch_sz = 64
    for s in range(0, len(genes_df), batch_sz):
        e = min(s + batch_sz, len(genes_df))
        conv = oaconvolve(Z[s:e, :].astype(np.float64), kernel[None, :], mode="valid", axes=1)
        sb = np.empty((e - s, n_bins), dtype=np.float64)
        for b in range(n_bins):
            sb[:, b] = conv[:, bin_edges[b] : bin_edges[b + 1]].mean(axis=1)
        smoothed_binned[s:e, :] = sb.astype(np.float32)
        slopes[s:e] = (sb @ t_axis) / t_denom
        # Contrast between leftmost 10% (dorsolateral) and rightmost 10% (ventromedial)
        dl_minus_vm[s:e] = sb[:, :60].mean(axis=1) - sb[:, -60:].mean(axis=1)
    del Z

    genes_df["smoothed_slope"] = np.round(slopes, 5)
    genes_df["dl_minus_vm_z"] = np.round(dl_minus_vm, 5)

    # Partition into top 455 DL genes (ordered strongest DL at top -> weakest at divider)
    # and bottom 795 VM genes (ordered weakest below divider -> strongest VM at bottom)
    dl_df = genes_df[genes_df["direction"] == "Dorsolateral"].copy()
    vm_df = genes_df[genes_df["direction"] == "Ventromedial"].copy()

    dl_order_idx = dl_df.sort_values("smoothed_slope", ascending=True).index.to_numpy()
    vm_order_idx = vm_df.sort_values("smoothed_slope", ascending=True).index.to_numpy()

    ordered_idx = np.concatenate([dl_order_idx, vm_order_idx])
    H = smoothed_binned[ordered_idx, :]
    n_dl = len(dl_order_idx)
    n_vm = len(vm_order_idx)

    # Save tidy gene table
    ordered_genes_df = genes_df.loc[ordered_idx].copy()
    ordered_genes_df.insert(0, "heatmap_row", np.arange(len(ordered_genes_df)))
    ordered_genes_df.to_csv(out_dir / "fig3b_zonated_genes.csv", index=False)

    gene_meta = genes_df.set_index("gene")
    dl24_neg = int(sum(gene_meta.loc[g, "smoothed_slope"] < 0 for g in DL_CALLOUTS))
    vm24_pos = int(sum(gene_meta.loc[g, "smoothed_slope"] > 0 for g in VM_CALLOUTS))
    dl_all_neg_frac = float((dl_df["smoothed_slope"] < 0).mean())
    vm_all_pos_frac = float((vm_df["smoothed_slope"] > 0).mean())

    # Render Figure 3B matching published layout (607 x 686 -> 6.8 x 7.7 in)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(6.8, 7.7))
    fig.patch.set_facecolor("white")

    # Main title with bold top-left panel letter B matching published Figure 3B
    fig.text(0.025, 0.955, "B", ha="left", va="center", fontsize=19.5, fontweight="bold", color="#111111")
    fig.text(
        0.515,
        0.955,
        "Zonated gene expression in matrix MSNs",
        ha="center",
        va="center",
        fontsize=14.2,
        color="#111111",
    )

    # Top Dorsolateral <----> Ventromedial header + gradient bar (aligned with heatmap [0.205, 0.795])
    ax_hdr = fig.add_axes([0.205, 0.875, 0.590, 0.055])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    ax_hdr.text(0.0, 0.52, "Dorsolateral", ha="left", va="center", fontsize=12.5, color="#C81D25")
    ax_hdr.text(1.0, 0.52, "Ventromedial", ha="right", va="center", fontsize=12.5, color="#323D91")
    ax_hdr.annotate(
        "",
        xy=(0.68, 0.52),
        xytext=(0.30, 0.52),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.3, mutation_scale=11),
    )

    ax_bar = fig.add_axes([0.205, 0.838, 0.590, 0.030])
    grad_img = np.linspace(0.0, 1.0, 256)[None, :]
    ax_bar.imshow(grad_img, aspect="auto", cmap=GRADIENT_BAR_CMAP, interpolation="none")
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.0)

    # Main 1,250-gene viridis heatmap
    ax_hm = fig.add_axes([0.205, 0.125, 0.590, 0.695])
    norm = Normalize(vmin=-1.0, vmax=1.0, clip=True)
    ax_hm.imshow(H, aspect="auto", cmap="viridis", norm=norm, interpolation="bilinear")
    ax_hm.axhline(n_dl - 0.5, color="white", lw=1.4, zorder=4)
    ax_hm.text(n_bins * 0.50, n_dl * 0.50, f"{n_dl} genes", ha="center", va="center", color="white", fontsize=12.5, zorder=5)
    ax_hm.text(
        n_bins * 0.50,
        n_dl + n_vm * 0.50,
        f"{n_vm} genes",
        ha="center",
        va="center",
        color="white",
        fontsize=12.5,
        zorder=5,
    )
    ax_hm.set_xticks([])
    ax_hm.set_yticks([])
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    # Left (24 DL) and Right (24 VM) italicized color-coded gene lists + trapezoid bracket pointers
    ax_ann = fig.add_axes([0.0, 0.125, 1.0, 0.695])
    ax_ann.set_xlim(0.0, 1.0)
    ax_ann.set_ylim(1.0, 0.0)  # match heatmap y-direction: 0 at top, 1 at bottom
    ax_ann.axis("off")

    y_list = np.linspace(0.022, 0.978, 24)
    for y_pos, g in zip(y_list, DL_CALLOUTS):
        col = SPEC_COLORS[str(gene_meta.loc[g, "specificity"])]
        ax_ann.text(0.158, y_pos, g, ha="right", va="center", fontsize=9.6, style="italic", color=col)
    for y_pos, g in zip(y_list, VM_CALLOUTS):
        col = SPEC_COLORS[str(gene_meta.loc[g, "specificity"])]
        ax_ann.text(0.842, y_pos, g, ha="left", va="center", fontsize=9.6, style="italic", color=col)

    # Clearly visible diagonal trapezoid bracket lines linking DL list to top 455 block and VM list to bottom 795 block
    dl_frac = n_dl / (n_dl + n_vm)
    ax_ann.plot([0.166, 0.203], [y_list[0], 0.002], color="#222222", lw=0.9)
    ax_ann.plot([0.166, 0.203], [y_list[-1], dl_frac - 0.012], color="#222222", lw=0.9)
    ax_ann.plot([0.834, 0.797], [y_list[0], dl_frac + 0.012], color="#222222", lw=0.9)
    ax_ann.plot([0.834, 0.797], [y_list[-1], 0.998], color="#222222", lw=0.9)

    # Bottom-left dashed specificity legend box (clean rounded pill rectangle)
    ax_leg = fig.add_axes([0.07, 0.022, 0.56, 0.075])
    ax_leg.set_xlim(0, 6.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")
    leg_box = FancyBboxPatch(
        (0.12, 0.14),
        5.76,
        0.72,
        boxstyle="round,pad=0.04,rounding_size=0.32",
        facecolor="white",
        edgecolor="#333333",
        linewidth=0.95,
        linestyle=(0, (3.2, 2.2)),
    )
    ax_leg.add_patch(leg_box)
    ax_leg.text(1.08, 0.50, "Conserved", ha="center", va="center", fontsize=11.0, fontweight="bold", color=SPEC_COLORS["Conserved"])
    ax_leg.text(3.06, 0.50, "D1-specific", ha="center", va="center", fontsize=11.0, fontweight="bold", color=SPEC_COLORS["D1-specific"])
    ax_leg.text(5.02, 0.50, "D2-specific", ha="center", va="center", fontsize=11.0, fontweight="bold", color=SPEC_COLORS["D2-specific"])

    # Bottom-right Z-score viridis colorbar (-1, 0, 1)
    cax = fig.add_axes([0.66, 0.042, 0.165, 0.032])
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=9.5, length=3.0, pad=2, width=0.85)
    cb.ax.set_title("Z-score", fontsize=10.8, fontweight="bold", pad=4, color="#111111")
    for sp in cb.ax.spines.values():
        sp.set_visible(False)

    fig.savefig(out_dir / "fig3b.png", dpi=300)
    fig.savefig(out_dir / "fig3b.pdf")
    plt.close(fig)

    metrics = {
        "n_matrix_msn_cells": int(n_matrix),
        "n_d1_matrix_msn": int(d1_mask.sum()),
        "n_d2_matrix_msn": int(d2_mask.sum()),
        "n_genes_total": int(len(genes_df)),
        "n_genes_dorsolateral": int(n_dl),
        "n_genes_ventromedial": int(n_vm),
        "n_genes_conserved": int((genes_df["specificity"] == "Conserved").sum()),
        "n_genes_d1_specific": int((genes_df["specificity"] == "D1-specific").sum()),
        "n_genes_d2_specific": int((genes_df["specificity"] == "D2-specific").sum()),
        "n_sign_conflicts": int(sign_conflicts),
        "n_excel_dates_rescued": int(n_rescued),
        "n_genes_mapped_in_rds": int(n_mapped),
        "smoothed_columns": int(n_valid),
        "dl24_neg_slope_count": int(dl24_neg),
        "vm24_pos_slope_count": int(vm24_pos),
        "dl_455_frac_neg_slope": round(dl_all_neg_frac, 4),
        "vm_795_frac_pos_slope": round(vm_all_pos_frac, 4),
        "cnr1_smoothed_slope": float(gene_meta.loc["CNR1", "smoothed_slope"]),
        "crym_smoothed_slope": float(gene_meta.loc["CRYM", "smoothed_slope"]),
        "cnr1_dl_minus_vm_z": float(gene_meta.loc["CNR1", "dl_minus_vm_z"]),
        "crym_dl_minus_vm_z": float(gene_meta.loc["CRYM", "dl_minus_vm_z"]),
        "top_dl_gene": str(ordered_genes_df.iloc[0]["gene"]),
        "bottom_vm_gene": str(ordered_genes_df.iloc[-1]["gene"]),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"fig3b done in {metrics['runtime_seconds']}s | {n_dl}+{n_vm}={len(genes_df)} genes | top={metrics['top_dl_gene']}, bottom={metrics['bottom_vm_gene']}")


if __name__ == "__main__":
    main()
