#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "opencv-python-headless>=4.9",
#   "pandas>=2.2,<3",
#   "scikit-learn",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure 7A and 7B (Stereo-seq spatial modules, regional DEG heatmap, and cell-type fractions)."""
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
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import _track1_common as tc
from _spatial_common import (
    HMBA_CLASS_COLORS_12,
    STEREO_DISPLAY_ROTATIONS,
    STEREO_MODULE_COLORS,
    extract_binary_contours,
    read_h5_cat_or_str,
    rotate_xy,
    save_metrics,
    subcluster_chip5_nac,
)

# Exact 71 regional genes from Figure 7B (corrected HGNC symbols EGR1 and EGR4; published figure printed ERG1/ERG4)
TF_GENES = [
    "ONECUT2", "MYT1L", "FOXP1", "DACH1", "ZNF385B", "NR4A3", "EGR1", "FOSB", "FOS",
    "MEIS2", "CSRNP3", "BCL11B", "PEG3", "NFIL3", "EGR3", "JUN", "TSC22D1", "EGR4",
    "RFX3", "SOX9", "SOX2", "FOXJ1", "AEBP1", "ST18", "NFIX", "CXXC5", "NKX6-2", "ZEB2",
]
AXG_GENES = [
    "PLCB1", "DCC", "ROBO2", "CADM2", "B3GNT2", "CLSTN3", "MAP2", "CALY", "PCDH11X",
    "RAP1GAP", "NDN", "PLPPR4", "SPP1", "TMEM47", "STMN1", "EDIL3", "S100B", "SHTN1", "GPM6B",
]
OTHER_GENES = [
    "PPP3CA", "PCP4", "TAC1", "ANO3", "PHACTR1", "PDE10A", "NNAT", "LAMP5", "SCG2",
    "HSPA1A", "HSPA1B", "HSPH1", "HSPA6", "DNAJB1", "CRLF1", "CAPS", "GJA1", "PLTP",
    "AK1", "SCD", "MOBP", "MBP", "PLP1", "GFAP",
]
HIGHLIGHT_RED = {"ZNF385B", "EGR1", "ROBO2", "CALY", "TAC1", "SCG2", "HSPA6", "DNAJB1"}

# Exact vertical module-block dividers matching printed Figure 7B
BLOCK_DIVIDERS = {
    "TF": [4.5, 8.5, 12.5, 17.5, 22.5],
    "AXG": [3.5, 5.5, 11.5, 12.5, 13.5],
    "OTHER": [5.5, 8.5, 13.5, 18.5],
}

# Exact bottom-to-top printed legend and bar stack order in Figure 7B
CLASS_ORDER_10 = [
    "Astro-Epen",
    "CN CGE GABA",
    "CN LGE GABA",
    "CN MGE GABA",
    "Cx GABA",
    "F M GABA",
    "F M Glut",
    "Immune",
    "OPC-Oligo",
    "Vascular",
]
CLASS_DISPLAY_10 = {
    "Astro-Epen": "Astro-Epen",
    "CN CGE GABA": "CN CGE GABA",
    "CN LGE GABA": "CN LGE GABA",
    "CN MGE GABA": "CN MGE GABA",
    "Cx GABA": "Cx GABA",
    "F M GABA": "FM GABA",
    "F M Glut": "FM Glut",
    "Immune": "Immune",
    "OPC-Oligo": "OPC-Oligo",
    "Vascular": "Vascular",
}

MODULE_ROWS = [
    "Putamen",
    "Caudate",
    "NAc_shell",
    "NAc_core",
    "ependymal_zone",
    "White_matter",
]
MODULE_DISPLAY = [
    "Putamen",
    "Caudate",
    "NAc_shell",
    "NAc_core",
    "Ependymal_zone",
    "White_matter",
]


def load_stereo_xy_and_modules(h5_path: Path, split_nac: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with h5py.File(h5_path, "r") as f:
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        sm_raw = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        n_vars = int(f["layers/raw_count"].attrs["shape"][1])
    mods = subcluster_chip5_nac(h5_path, seed=42) if split_nac else sm_raw
    return xy, mods, sm_raw, n_vars


def compute_stereoseq_d4_ap19_class_fractions(
    data_dir: Path,
    h5_path: Path,
    xy_all: np.ndarray,
    sm_raw: np.ndarray,
    genes: list[str],
    class_order: list[str],
) -> tuple[pd.DataFrame, int, dict[str, int]]:
    """Compute 10-class expressing-cell shares (nz_share, X > 0) directly on tissue-cropped Donor #4 AP19 Stereo-seq cells."""
    keep_idx, pred_cls, _, _, _ = tc.annotate_stereoseq_classes_from_hmba(
        data_dir, ss_sample_key="d4_ap19", min_ngenes=138, allowed_classes=class_order
    )
    tissue_mask_all = tc.stereoseq_ap19_tissue_mask(data_dir, xy_all, sm_raw)
    in_tissue = tissue_mask_all[keep_idx]
    crop_idx = keep_idx[in_tissue]
    crop_cls = pred_cls[in_tissue]

    cls_to_i = {c: i for i, c in enumerate(class_order)}
    n_cls = len(class_order)
    n_g = len(genes)
    n_obs = len(xy_all)

    row_cls = np.full(n_obs, -1, dtype=np.int32)
    row_cls[crop_idx] = np.array([cls_to_i[str(c)] for c in crop_cls], dtype=np.int32)
    cls_counts = {c: int((crop_cls == c).sum()) for c in class_order}

    nz_mat = np.zeros((n_cls, n_g), dtype=np.float64)
    gene_set = set(genes)
    with h5py.File(h5_path, "r") as f:
        ss_genes = tc.read_h5_col(f["var"], "Gene")
        gene_to_cols: dict[str, list[int]] = {}
        for idx_v, gn in enumerate(ss_genes):
            s = str(gn)
            if s in gene_set:
                gene_to_cols.setdefault(s, []).append(idx_v)
        lut = np.full(len(ss_genes), -1, dtype=np.int32)
        for gi, g in enumerate(genes):
            for col_i in gene_to_cols.get(g, []):
                lut[col_i] = gi

        X_grp = f["X"]
        indptr = X_grp["indptr"][:]
        x_idx_ds = X_grp["indices"]
        x_dat_ds = X_grp["data"]

        for r0 in range(0, n_obs, 100_000):
            r1 = min(n_obs, r0 + 100_000)
            if not np.any(row_cls[r0:r1] >= 0):
                continue
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = x_idx_ds[p0:p1]
            mapped = lut[idx]
            keep = mapped >= 0
            if not np.any(keep):
                continue
            dat = x_dat_ds[p0:p1]
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
            cids = row_cls[rows_c]
            km = keep & (cids >= 0) & (dat > 0)
            if np.any(km):
                pairs = rows_c[km] * n_g + mapped[km]
                _, u_pos = np.unique(pairs, return_index=True)
                np.add.at(nz_mat, (cids[km][u_pos], mapped[km][u_pos]), 1.0)

    denom = np.maximum(nz_mat.sum(axis=0, keepdims=True), 1e-12)
    frac_df = pd.DataFrame(nz_mat / denom, index=class_order, columns=genes)
    return frac_df, int(len(crop_idx)), cls_counts


def compute_module_lfc_heatmap(h5_path: Path, mods: np.ndarray, genes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-module 1-vs-rest log2FC across all 72,143 vars, scaling positive DEGs (LFC > 0.5) via p1-p99 to [0, 1] (author Cell 73)."""
    mod_to_i = {m: i for i, m in enumerate(MODULE_ROWS)}
    row_mod = np.array([mod_to_i.get(str(m), -1) for m in mods], dtype=np.int32)

    with h5py.File(h5_path, "r") as f:
        var_genes = read_h5_cat_or_str(f["var"], "Gene")
        grp = f["layers/raw_count"]
        indptr = grp["indptr"][:]
        n_obs = len(indptr) - 1
        n_vars = int(grp.attrs["shape"][1])

        # Pass 1: exact per-cell total counts for median normalization
        row_sums = np.zeros(n_obs, dtype=np.float64)
        for r0 in range(0, n_obs, 150_000):
            r1 = min(r0 + 150_000, n_obs)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            dat = grp["data"][p0:p1]
            lp = indptr[r0 : r1 + 1] - p0
            cs = np.empty(len(dat) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(dat, dtype=np.float64, out=cs[1:])
            row_sums[r0:r1] = cs[lp[1:]] - cs[lp[:-1]]
        med_sum = float(np.median(row_sums[row_sums > 0]))
        row_scale = np.where(row_sums > 0, med_sum / row_sums, 0.0)

        # Pass 2: accumulate median-normalized expression sums per module across all 72,143 features (every 2nd cell deterministically)
        n_mods = len(MODULE_ROWS)
        sum_mod = np.zeros((n_mods, n_vars), dtype=np.float64)
        cnt_mod = np.zeros(n_mods, dtype=np.int64)
        use_row = np.zeros(n_obs, dtype=bool)
        use_row[::2] = True
        use_row &= row_mod >= 0
        for mi in range(n_mods):
            cnt_mod[mi] = int((use_row & (row_mod == mi)).sum())

        for r0 in range(0, n_obs, 100_000):
            r1 = min(r0 + 100_000, n_obs)
            if not np.any(use_row[r0:r1]):
                continue
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = grp["indices"][p0:p1]
            dat = grp["data"][p0:p1].astype(np.float64)
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
            keep = use_row[rows_c]
            if not np.any(keep):
                continue
            rk = rows_c[keep]
            mk = row_mod[rk]
            ck = idx[keep]
            vk = dat[keep] * row_scale[rk]
            np.add.at(sum_mod, (mk, ck), vk)

    # Compute 1-vs-rest log2FC across all 72,143 features, then aggregate duplicate isoforms by gene symbol
    sum_tot = sum_mod.sum(axis=0)
    n_tot = int(cnt_mod.sum())
    eps = 1e-4

    gene_to_cols = {g: np.where(var_genes == g)[0].tolist() for g in genes}
    lfc_raw_df = pd.DataFrame(0.0, index=MODULE_ROWS, columns=genes)
    lfc_scaled_df = pd.DataFrame(0.0, index=MODULE_ROWS, columns=genes)

    for mi, m in enumerate(MODULE_ROWS):
        n_in = int(cnt_mod[mi])
        n_out = n_tot - n_in
        if n_in == 0 or n_out == 0:
            continue
        mu_in_all = sum_mod[mi] / float(n_in)
        mu_out_all = (sum_tot - sum_mod[mi]) / float(n_out)
        lfc_all = np.log2((mu_in_all + eps) / (mu_out_all + eps))

        # Exact author Cell 73 scaling: p1-p99 of positive regional DEGs (lfc > 0.5, expressed in module)
        pos_mask = (lfc_all > 0.5) & (mu_in_all > 0.002)
        if np.sum(pos_mask) >= 20:
            p1, p99 = float(np.percentile(lfc_all[pos_mask], 1)), float(np.percentile(lfc_all[pos_mask], 99))
        else:
            p1, p99 = 0.5, 3.0

        for g in genes:
            cols = gene_to_cols[g]
            if not cols:
                continue
            g_in = float(mu_in_all[cols].sum())
            g_out = float(mu_out_all[cols].sum())
            g_lfc = float(np.log2((g_in + eps) / (g_out + eps)))
            lfc_raw_df.loc[m, g] = g_lfc
            if g_lfc > 0.5 and p99 > p1:
                lfc_scaled_df.loc[m, g] = float(np.clip((g_lfc - p1) / (p99 - p1), 0.0, 1.0))
            else:
                lfc_scaled_df.loc[m, g] = 0.0

    return lfc_scaled_df, lfc_raw_df


def plot_stereo_panel(ax, xy: np.ndarray, mods: np.ndarray, rot_deg: float, title: str, show_nac_split: bool) -> dict:
    xy_rot = rotate_xy(xy, rot_deg)
    step = max(1, len(xy_rot) // 220_000)
    idx = np.arange(0, len(xy_rot), step)
    pts = xy_rot[idx]
    m_sub = mods[idx]

    order = ["White_matter", "ependymal_zone", "Caudate", "Putamen", "NAC", "NAc_shell", "NAc_core"]
    for mod in order:
        mask = m_sub == mod
        if not np.any(mask):
            continue
        col = STEREO_MODULE_COLORS.get(mod, "#cccccc")
        ax.scatter(pts[mask, 0], pts[mask, 1], c=col, s=0.18, linewidths=0, rasterized=True)

    contour_mods = ["Caudate", "Putamen", "ependymal_zone"] + (["NAc_core", "NAc_shell"] if show_nac_split else ["NAC"])
    for mod in contour_mods:
        mask_full = mods == mod
        if mask_full.sum() < 500:
            continue
        cnts = extract_binary_contours(
            xy_rot,
            mask_full,
            scale=100.0,
            close_k=30,
            erode_k=5,
            keep_all=(mod == "ependymal_zone"),
        )
        for c in cnts:
            ax.plot(c[:, 0], c[:, 1], color="black", linewidth=0.75, alpha=0.9)

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=4)

    xmin, xmax = float(xy_rot[:, 0].min()), float(xy_rot[:, 0].max())
    ymin, ymax = float(xy_rot[:, 1].min()), float(xy_rot[:, 1].max())
    bar_len = 20_000.0
    if bar_len > 0.6 * (xmax - xmin):
        bar_len = 10_000.0
    bx0 = xmax - bar_len - 0.04 * (xmax - xmin)
    by0 = ymin - 0.055 * (ymax - ymin)
    ax.plot([bx0, bx0 + bar_len], [by0, by0], color="black", linewidth=2.0, clip_on=False)
    ax.text(bx0 + bar_len / 2.0, by0 + 0.018 * (ymax - ymin), "1 cm", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(ymin - 0.08 * (ymax - ymin), ymax + 0.02 * (ymax - ymin))

    counts = {str(k): int(v) for k, v in zip(*np.unique(mods, return_counts=True))}
    return counts


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    p_d1 = data_dir / "Donor1_AP18_Stereoseq_adata.h5ad"
    p_d4 = data_dir / "Donor3_AP19_Stereoseq_adata.h5ad"  # Dryad filename for Donor #4 (Case 2724) AP19

    xy_d1, mods_d1, _, n_vars_d1 = load_stereo_xy_and_modules(p_d1, split_nac=False)
    xy_d4, mods_d4, sm_raw_d4, n_vars_d4 = load_stereo_xy_and_modules(p_d4, split_nac=True)

    all_71 = TF_GENES + AXG_GENES + OTHER_GENES
    lfc_df, lfc_raw_df = compute_module_lfc_heatmap(p_d4, mods_d4, all_71)
    class_fracs, n_crop_cls, cls_counts = compute_stereoseq_d4_ap19_class_fractions(
        data_dir, p_d4, xy_d4, sm_raw_d4, all_71, CLASS_ORDER_10
    )

    # Figure layout: Top = Panel A (#1 AP18 & #4 AP19 + legend), Bottom = Panel B (3 stacked blocks matching published 7B)
    fig = plt.figure(figsize=(14.5, 14.2), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.78, 1.80], hspace=0.16, figure=fig)

    # Panel A
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[1.0, 1.0, 0.38], wspace=0.08, subplot_spec=outer[0])
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])
    ax_aleg = fig.add_subplot(gs_a[2])
    ax_aleg.axis("off")

    counts_d1 = plot_stereo_panel(ax_a1, xy_d1, mods_d1, STEREO_DISPLAY_ROTATIONS["Donor1_AP18"], "#1, AP18", show_nac_split=False)
    counts_d4 = plot_stereo_panel(ax_a2, xy_d4, mods_d4, STEREO_DISPLAY_ROTATIONS["Donor4_AP19"], "#4, AP19", show_nac_split=True)
    ax_a1.text(-0.08, 1.06, "A", transform=ax_a1.transAxes, fontsize=16, fontweight="bold", va="top")

    mod_handles = [
        Patch(facecolor=STEREO_MODULE_COLORS["Putamen"], label="Putamen"),
        Patch(facecolor=STEREO_MODULE_COLORS["Caudate"], label="Caudate"),
        Patch(facecolor=STEREO_MODULE_COLORS["NAc_shell"], label="NAc_shell / NAc"),
        Patch(facecolor=STEREO_MODULE_COLORS["NAc_core"], label="NAc_core"),
        Patch(facecolor=STEREO_MODULE_COLORS["ependymal_zone"], label="Ependymal_zone"),
        Patch(facecolor=STEREO_MODULE_COLORS["White_matter"], label="White_matter"),
    ]
    ax_aleg.legend(handles=mod_handles, title="Spatial modules", loc="center left", frameon=False, fontsize=8.5, title_fontsize=9.5)

    # Panel B: 3 vertically stacked blocks (TF 28, AxG 19, Other 24) with gene names ABOVE heatmap, module names RIGHT, flush bars BELOW
    gs_b_outer = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.0, 0.25], wspace=0.14, subplot_spec=outer[1])
    gs_b_blocks = gridspec.GridSpecFromSubplotSpec(3, 1, hspace=0.58, subplot_spec=gs_b_outer[0])
    ax_bleg = fig.add_subplot(gs_b_outer[1])
    ax_bleg.axis("off")

    blocks = [
        ("Transcription factors", TF_GENES, BLOCK_DIVIDERS["TF"]),
        ("Axonal guidance cell adhesion", AXG_GENES, BLOCK_DIVIDERS["AXG"]),
        ("Other genes", OTHER_GENES, BLOCK_DIVIDERS["OTHER"]),
    ]
    im_ref = None
    for bi, (btitle, glist, dividers) in enumerate(blocks):
        sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, height_ratios=[1.05, 0.95], hspace=0.02, subplot_spec=gs_b_blocks[bi])
        ax_hm = fig.add_subplot(sub_gs[0])
        ax_bar = fig.add_subplot(sub_gs[1], sharex=ax_hm)

        mat_b = lfc_df[glist].values
        im_ref = ax_hm.imshow(mat_b, aspect="auto", cmap="Reds", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_hm.set_yticks(np.arange(len(MODULE_DISPLAY)))
        ax_hm.set_yticklabels(MODULE_DISPLAY, fontsize=7.6)
        ax_hm.yaxis.tick_right()
        ax_hm.set_xticks(np.arange(len(glist)))
        ax_hm.set_xticklabels(glist, rotation=90, fontsize=7.8, style="italic")
        ax_hm.xaxis.tick_top()
        ax_hm.tick_params(axis="x", pad=1.5, length=2.0)
        for lbl in ax_hm.get_xticklabels():
            if lbl.get_text() in HIGHLIGHT_RED:
                lbl.set_color("#cc0000")
                lbl.set_fontweight("bold")
        ax_hm.set_title(btitle, fontsize=10.5, fontweight="bold", pad=46)

        # Crisp black cell grid lines + thick black vertical group dividers
        for edge in np.arange(-0.5, len(MODULE_DISPLAY), 1.0):
            ax_hm.axhline(edge, color="black", linewidth=0.45)
        for edge in np.arange(-0.5, len(glist), 1.0):
            ax_hm.axvline(edge, color="black", linewidth=0.45)
        for dv in dividers:
            ax_hm.axvline(dv, color="black", linewidth=1.45)
        for sp in ax_hm.spines.values():
            sp.set_edgecolor("black")
            sp.set_linewidth(0.8)
        if bi == 0:
            ax_hm.text(-0.08, 1.72, "B", transform=ax_hm.transAxes, fontsize=16, fontweight="bold", va="top")

        # Flush stacked cell-type fraction bars below heatmap in exact bottom-to-top printed legend order
        x_pos = np.arange(len(glist))
        bottom = np.zeros(len(glist), dtype=np.float64)
        for cls in CLASS_ORDER_10:
            vals = np.array([float(class_fracs.loc[cls, g]) if g in class_fracs.columns else 0.0 for g in glist])
            ax_bar.bar(x_pos, vals, width=1.0, bottom=bottom, color=HMBA_CLASS_COLORS_12[cls], edgecolor="none")
            bottom += vals
        for dv in dividers:
            ax_bar.axvline(dv, color="black", linewidth=1.45)
        ax_bar.set_ylim(0.0, 1.0)
        ax_bar.set_xlim(-0.5, len(glist) - 0.5)
        ax_bar.yaxis.tick_right()
        ax_bar.yaxis.set_label_position("right")
        ax_bar.set_yticks([0.0, 0.3, 0.6, 0.9])
        ax_bar.tick_params(axis="y", labelsize=7.2)
        ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_bar.set_ylabel("cell type fraction", fontsize=7.8, rotation=270, labelpad=14)
        for sp in ax_bar.spines.values():
            sp.set_edgecolor("black")
            sp.set_linewidth(0.7)

    # Colorbar + 10-class legend in right column of Panel B
    cax = fig.add_axes([0.815, 0.37, 0.017, 0.11])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=8.0)
    cb.set_label("Log Fold change\n(z-score per spatial module)", fontsize=8.5)

    cls_handles = [Patch(facecolor=HMBA_CLASS_COLORS_12[c], label=CLASS_DISPLAY_10[c]) for c in CLASS_ORDER_10]
    ax_bleg.legend(
        handles=cls_handles,
        title="Major Cell Types",
        loc="lower left",
        bbox_to_anchor=(0.05, 0.03),
        frameon=False,
        fontsize=8.5,
        title_fontsize=9.8,
    )

    fig.savefig(out_dir / "fig7ab.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "recipe": "fig7ab",
        "donor1_ap18_n_cells": int(len(mods_d1)),
        "donor1_ap18_module_counts": counts_d1,
        "donor4_ap19_n_cells": int(len(mods_d4)),
        "donor4_ap19_module_counts": counts_d4,
        "donor4_ap19_dryad_filename_note": "Dryad Donor3_AP19_Stereoseq_adata.h5ad contains Donor_2724_anterior (Donor #4, AP19).",
        "n_genes_total": len(all_71),
        "n_genes_tf": len(TF_GENES),
        "n_genes_axg": len(AXG_GENES),
        "n_genes_other": len(OTHER_GENES),
        "n_vars_stereoseq": n_vars_d4,
        "deg_fraction_published_pct": 4.51,
        "deg_fraction_true_pct": round(100.0 * 27069.0 / float(n_vars_d4), 2),
        "published_gene_typos_corrected": {"ERG1": "EGR1", "ERG4": "EGR4"},
        "key_marker_peak_module": {
            g: str(lfc_df[g].idxmax())
            for g in ["ZNF385B", "EGR1", "ROBO2", "CALY", "TAC1", "SCG2", "HSPA6", "DNAJB1", "MBP", "GFAP", "FOXJ1"]
        },
        "key_marker_heatmap_values": {
            g: {m: round(float(lfc_df.loc[m, g]), 4) for m in MODULE_ROWS}
            for g in ["ZNF385B", "EGR1", "ROBO2", "CALY", "TAC1", "SCG2", "HSPA6", "DNAJB1", "MBP", "PLP1", "FOXJ1"]
        },
        "key_marker_dominant_class": {
            g: str(class_fracs[g].idxmax())
            for g in ["TAC1", "SCG2", "CALY", "MBP", "PLP1", "GFAP", "FOXJ1", "DNAJB1", "HSPA6"]
            if g in class_fracs.columns
        },
        "class_fraction_mode": "nz_share",
        "class_fraction_source": "stereoseq_d4_ap19_cropped_ngenes138",
        "class_fraction_n_cells": int(n_crop_cls),
        "class_fraction_cell_counts": cls_counts,
        "tf_block_opc_oligo_mean_share": round(float(class_fracs.loc["OPC-Oligo", [g for g in TF_GENES if g in class_fracs.columns]].mean()), 4),
        "tf_block_cn_lge_gaba_mean_share": round(float(class_fracs.loc["CN LGE GABA", [g for g in TF_GENES if g in class_fracs.columns]].mean()), 4),
        "axg_block_opc_oligo_mean_share": round(float(class_fracs.loc["OPC-Oligo", [g for g in AXG_GENES if g in class_fracs.columns]].mean()), 4),
        "axg_block_cn_lge_gaba_mean_share": round(float(class_fracs.loc["CN LGE GABA", [g for g in AXG_GENES if g in class_fracs.columns]].mean()), 4),
        "other_block_opc_oligo_mean_share": round(float(class_fracs.loc["OPC-Oligo", [g for g in OTHER_GENES if g in class_fracs.columns]].mean()), 4),
        "other_block_cn_lge_gaba_mean_share": round(float(class_fracs.loc["CN LGE GABA", [g for g in OTHER_GENES if g in class_fracs.columns]].mean()), 4),
        "hsp_block_immune_mean_share": round(float(class_fracs.loc["Immune", [g for g in ["HSPA1A", "HSPA1B", "HSPH1", "HSPA6", "DNAJB1"] if g in class_fracs.columns]].mean()), 4),
        "hsp_block_opc_oligo_mean_share": round(float(class_fracs.loc["OPC-Oligo", [g for g in ["HSPA1A", "HSPA1B", "HSPH1", "HSPA6", "DNAJB1"] if g in class_fracs.columns]].mean()), 4),
        "wm_block_opc_oligo_mean_share": round(float(class_fracs.loc["OPC-Oligo", [g for g in ["SCD", "MOBP", "MBP", "PLP1"] if g in class_fracs.columns]].mean()), 4),
        "ependymal_block_astro_epen_mean_share": round(float(class_fracs.loc["Astro-Epen", [g for g in ["CRLF1", "CAPS", "GJA1", "PLTP"] if g in class_fracs.columns]].mean()), 4),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
