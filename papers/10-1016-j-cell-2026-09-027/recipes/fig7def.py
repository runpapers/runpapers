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
"""Clean-room reproduction of Figure 7D, 7E, and 7F (Human DL-VM curve with 32 callouts, stacked 4-species heatmaps, and full-section NRGN/NNAT maps)."""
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
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from _spatial_common import (
    STEREO_DISPLAY_ROTATIONS,
    compute_human_dlvm_table,
    extract_binary_contours,
    gaussian_spatial_smooth,
    read_h5_cat_or_str,
    rotate_xy,
    save_metrics,
    stereoseq_normalize_rows,
)
from _cross_species_gradient import (
    compute_mouse_sec50_imputed_dlvm,
    compute_primate_str_imputed_dlvm,
    load_mgi_1to1_dict,
)

TOP10_DL = ["MBP", "NRGN", "PDE10A", "SLC24A2", "HPCA", "RGS4", "BCAS1", "SPOCK1", "HIPK2", "CNDP1"]
TOP10_VM = ["LY6H", "PDYN", "PEG10", "PCSK1N", "PGM2L1", "GDA", "SYNPR", "RAP1GAP", "CRYM", "NNAT"]
SPATIAL_GENES_7F = ["NRGN", "NNAT"]

# Exact 32 printed DL/VM callout genes from Figure 7D with functional category colors
DL_CALLOUTS_14 = [
    ("MBP", "other"),
    ("NRGN", "other"),
    ("PDE10A", "other"),
    ("ZNF385B", "tf"),
    ("SLC24A2", "other"),
    ("HPCA", "other"),
    ("RGS4", "other"),
    ("SPOCK1", "other"),
    ("HIPK2", "other"),
    ("CNDP1", "other"),
    ("TESPA1", "other"),
    ("PRKCB", "other"),
    ("STRIT1", "other"),
    ("MOBP", "other"),
]
VM_CALLOUTS_18 = [
    ("CREG2", "other"),
    ("P2RY1", "other"),
    ("GALNTL6", "other"),
    ("PRKG1", "other"),
    ("TSPYL2", "other"),
    ("TMEM130", "other"),
    ("SLC22A17", "other"),
    ("LY6H", "other"),
    ("PDYN", "other"),
    ("PEG10", "other"),
    ("TMEM59L", "other"),
    ("PCSK1N", "other"),
    ("PGM2L1", "other"),
    ("GDA", "other"),
    ("SYNPR", "other"),
    ("RAP1GAP", "axg"),
    ("CRYM", "other"),
    ("NNAT", "other"),
]
CAT_COLOR = {"axg": "#0000ff", "tf": "#ff0000", "other": "#000000"}


def load_human_chip34_full_spatial_genes(data_dir: Path, genes: list[str], downsample: int = 5):
    """Load FULL un-eroded Human #1 AP18 Stereo-seq section with black module contours (never eroded mask for display)."""
    p = data_dir / "Donor1_AP18_Stereoseq_adata.h5ad"
    with h5py.File(p, "r") as f:
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        mods = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        var_g = read_h5_cat_or_str(f["var"], "Gene")
        sub_idx = np.arange(0, len(xy), downsample, dtype=np.int64)
        g2c = {g: np.where(var_g == g)[0].tolist() for g in genes}
        flat_cols = sorted({c for cs in g2c.values() for c in cs})
        cpos = {c: i for i, c in enumerate(flat_cols)}
        mat, _ = stereoseq_normalize_rows(f, flat_cols, row_indices=sub_idx)

    g_mat = np.zeros((len(sub_idx), len(genes)), dtype=np.float64)
    for gi, g in enumerate(genes):
        if g2c[g]:
            g_mat[:, gi] = mat[:, [cpos[c] for c in g2c[g]]].sum(axis=1)
    sm = gaussian_spatial_smooth(xy[sub_idx], g_mat, radius=500.0, sigma=200.0)
    xy_rot_full = rotate_xy(xy, STEREO_DISPLAY_ROTATIONS["Donor1_AP18"])
    xy_rot_sub = xy_rot_full[sub_idx]

    contours = []
    for mod in ("Caudate", "Putamen", "NAC", "ependymal_zone"):
        mask = mods == mod
        if mask.sum() >= 500:
            contours.extend(
                extract_binary_contours(
                    xy_rot_full,
                    mask,
                    scale=100.0,
                    close_k=30,
                    erode_k=5,
                    keep_all=(mod == "ependymal_zone"),
                )
            )
    return xy_rot_sub, {g: sm[:, i] for i, g in enumerate(genes)}, contours


def plot_soft_coolwarm_spatial(ax, xy_s: np.ndarray, vals: np.ndarray, contours: list[np.ndarray], sp_name: str, inv_y: bool):
    """Render soft lavender-blue coolwarm spatial expression map with black contours matching fig7f-published.png."""
    rng = np.random.default_rng(42)
    if sp_name == "Human":
        p2, p99 = float(np.percentile(vals, 2)), float(np.percentile(vals, 99))
        norm = np.clip((vals - p2) / max(p99 - p2, 1e-8), 0.0, 1.0)
        cval = 0.14 + 0.86 * norm
        order = np.argsort(norm)
        sz = 0.08 + 0.65 * (norm[order] ** 1.35)
        alpha = 0.88
    elif sp_name == "Mouse":
        p5, p995 = float(np.percentile(vals, 5)), float(np.percentile(vals, 99.5))
        norm = np.clip((vals - p5) / max(p995 - p5, 1e-8), 0.0, 1.0)
        cval = 0.28 + 0.62 * (norm ** 1.2)
        order = rng.permutation(len(norm))
        sz = 0.45 + 0.55 * norm[order]
        alpha = 0.78
    else:
        # Macaque & Marmoset kNN-imputed full sections: pale lavender-blue background with fine pole-concentrated red puncta
        p5, p995 = float(np.percentile(vals, 5)), float(np.percentile(vals, 99.5))
        norm = np.clip((vals - p5) / max(p995 - p5, 1e-8), 0.0, 1.0)
        cval = 0.24 + 0.72 * (norm ** 1.65)
        low_i = rng.permutation(np.where(norm < 0.60)[0])
        hi_i = np.where(norm >= 0.60)[0]
        hi_i = hi_i[np.argsort(norm[hi_i])]
        order = np.concatenate([low_i, hi_i])
        sz = 0.07 + 0.36 * (norm[order] ** 1.5)
        alpha = 0.76

    sc = ax.scatter(
        xy_s[order, 0],
        xy_s[order, 1],
        c=cval[order],
        s=sz,
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        linewidths=0,
        alpha=alpha,
        rasterized=True,
    )
    for cnt in contours:
        ax.plot(cnt[:, 0], cnt[:, 1], color="black", linewidth=0.55 if sp_name != "Mouse" else 0.45, alpha=0.88)
    if inv_y:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_b in ax.spines.values():
        sp_b.set_visible(False)
    return sc


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Human 3-section DL-VM gradient table (strictly eroded GM for 1D correlation)
    hs_df = compute_human_dlvm_table(data_dir, seed=42)
    consistent = hs_df[hs_df["std_r"] < 0.12].sort_values("mean_r", ascending=True)

    # 2. Mouse WMB imputed section 50 right-hemisphere DL-VM gradient
    hs_to_mm = load_mgi_1to1_dict(data_dir / "HOM_MouseHumanSequence.rpt")
    all_20 = TOP10_DL + TOP10_VM
    mm_20 = {g: hs_to_mm.get(g, g.capitalize()) for g in all_20}
    mm_spatial = [mm_20[g] for g in SPATIAL_GENES_7F]
    mouse_res = compute_mouse_sec50_imputed_dlvm(data_dir, n_bins=300, return_matrix_genes=mm_spatial)
    mm_corr = mouse_res["corr"]

    # 3. Macaque (CX.43.Plane.09) & Marmoset (CX.42.20.07) FULL sections + STR-only 1D correlations
    mac_res = compute_primate_str_imputed_dlvm(data_dir, "Macaque", all_20, n_bins=150)
    mar_res = compute_primate_str_imputed_dlvm(data_dir, "Marmoset", all_20, n_bins=150)

    # 4. Human #1 AP18 FULL un-eroded spatial expression for NRGN and NNAT
    hs_xy, hs_spatial, hs_contours = load_human_chip34_full_spatial_genes(data_dir, SPATIAL_GENES_7F, downsample=5)

    def build_4sp_table(glist: list[str]) -> pd.DataFrame:
        rows = []
        for g in glist:
            h_r = float(hs_df.loc[g, "mean_r"]) if g in hs_df.index else np.nan
            mac_r = float(mac_res["corr"].get(g, np.nan))
            mar_r = float(mar_res["corr"].get(g, np.nan))
            mg = mm_20[g]
            m_r = float(mm_corr.get(mg, np.nan))
            rows.append({"Human": h_r, "Macaque": mac_r, "Marmoset": mar_r, "Mouse": m_r})
        return pd.DataFrame(rows, index=glist)

    dl_tab = build_4sp_table(TOP10_DL)
    vm_tab = build_4sp_table(TOP10_VM)

    valid_orth = [(h, hs_to_mm[h]) for h in hs_df.index if h in hs_to_mm and hs_to_mm[h] in mm_corr.index]
    orth_df = pd.DataFrame({
        "h": [h for h, _ in valid_orth],
        "hr": [float(hs_df.loc[h, "mean_r"]) for h, _ in valid_orth],
        "mr": [float(mm_corr.loc[m]) for _, m in valid_orth],
    })
    top50 = pd.concat([orth_df.nlargest(50, "hr"), orth_df.nsmallest(50, "hr")])
    hm_r, hm_p = pearsonr(top50["hr"].values, top50["mr"].values)

    # ---- Figure Layout: Left = 7D (tall ranked curve + 32 callouts), Mid = 7E (vertically stacked Top-10 DL above Top-10 VM), Right = 7F (2x4 full sections) ----
    fig = plt.figure(figsize=(20.5, 9.2), dpi=300)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.72, 2.35], wspace=0.28, left=0.06, right=0.93, top=0.92, bottom=0.08, figure=fig)

    # ---- Panel 7D ----
    ax_d = fig.add_subplot(outer[0])
    n_cons = len(consistent)
    x_rank = np.arange(n_cons)
    y_mean = consistent["mean_r"].values
    ax_d.scatter(x_rank, y_mean, color="black", s=0.9, linewidths=0, rasterized=True)

    # Left vertical DL (purple) and VM (cyan) bars outside y-axis matching fig7d-published.png
    ax_d.add_patch(Rectangle((-0.26, 0.49), 0.09, 0.49, transform=ax_d.transAxes, facecolor="#c85ae8", edgecolor="none", clip_on=False))
    ax_d.text(-0.215, 0.735, "DL", transform=ax_d.transAxes, ha="center", va="center", rotation=90, fontsize=15, fontweight="bold", color="black")
    ax_d.add_patch(Rectangle((-0.26, 0.02), 0.09, 0.44, transform=ax_d.transAxes, facecolor="#4dd2f7", edgecolor="none", clip_on=False))
    ax_d.text(-0.215, 0.24, "VM", transform=ax_d.transAxes, ha="center", va="center", rotation=90, fontsize=15, fontweight="bold", color="black")

    # Top-left 3-category legend
    leg_items = [
        ("Axonal guidance and\ncell adhesion", CAT_COLOR["axg"]),
        ("Transcription factors", CAT_COLOR["tf"]),
        ("Other genes", CAT_COLOR["other"]),
    ]
    for li, (lname, lcol) in enumerate(leg_items):
        yl = 1.04 - 0.145 * li
        ax_d.add_patch(Rectangle((n_cons * 0.02, yl - 0.025), n_cons * 0.055, 0.055, facecolor=lcol, edgecolor="none"))
        ax_d.text(n_cons * 0.095, yl, lname, va="center", ha="left", fontsize=8.0, color="black")

    # Annotate ALL 14 DL callouts (upper right -> left) and ALL 18 VM callouts (lower left -> right)
    g_names = consistent.index.values
    dl_present = []
    for g, c in DL_CALLOUTS_14:
        hits = np.where(g_names == g)[0]
        if len(hits):
            gi = int(hits[0])
            dl_present.append((g, c, gi, float(y_mean[gi])))
        elif g in hs_df.index:
            rv = float(hs_df.loc[g, "mean_r"])
            gi = int(np.clip(np.searchsorted(y_mean, rv), 0, n_cons - 1))
            dl_present.append((g, c, gi, float(y_mean[gi])))
    # Sort descending by actual correlation so leader lines fan cleanly without crossing
    dl_present.sort(key=lambda t: t[3], reverse=True)
    y_dl_slots = np.linspace(0.98, 0.09, len(dl_present))
    x_dl_slots = np.linspace(n_cons * 0.86, n_cons * 0.42, len(dl_present))
    for idx_k, (g, cat, gi, yv) in enumerate(dl_present):
        bbox_kw = {"boxstyle": "square,pad=0.12", "facecolor": "#c85ae8", "edgecolor": "none"} if g == "NRGN" else None
        ax_d.annotate(
            g,
            xy=(gi, yv),
            xytext=(x_dl_slots[idx_k], y_dl_slots[idx_k]),
            ha="right",
            va="center",
            fontsize=7.0,
            style="italic",
            fontweight="bold" if g in ("NRGN", "ZNF385B") else "normal",
            color=CAT_COLOR[cat],
            bbox=bbox_kw,
            arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.6, "shrinkA": 1.5, "shrinkB": 1.5},
        )

    vm_present = []
    for g, c in VM_CALLOUTS_18:
        hits = np.where(g_names == g)[0]
        if len(hits):
            gi = int(hits[0])
            vm_present.append((g, c, gi, float(y_mean[gi])))
        elif g in hs_df.index:
            rv = float(hs_df.loc[g, "mean_r"])
            gi = int(np.clip(np.searchsorted(y_mean, rv), 0, n_cons - 1))
            vm_present.append((g, c, gi, float(y_mean[gi])))
    # Sort descending by actual correlation (topmost VM down to NNAT at bottom)
    vm_present.sort(key=lambda t: t[3], reverse=True)
    y_vm_slots = np.linspace(-0.18, -1.16, len(vm_present))
    x_vm_slots = np.linspace(n_cons * 0.68, n_cons * 0.24, len(vm_present))
    for idx_k, (g, cat, gi, yv) in enumerate(vm_present):
        bbox_kw = {"boxstyle": "square,pad=0.12", "facecolor": "#4dd2f7", "edgecolor": "none"} if g == "NNAT" else None
        ax_d.annotate(
            g,
            xy=(gi, yv),
            xytext=(x_vm_slots[idx_k], y_vm_slots[idx_k]),
            ha="left",
            va="center",
            fontsize=7.0,
            style="italic",
            fontweight="bold" if g in ("NNAT", "RAP1GAP") else "normal",
            color=CAT_COLOR[cat],
            bbox=bbox_kw,
            arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.6, "shrinkA": 1.5, "shrinkB": 1.5},
        )

    ax_d.set_xlim(-n_cons * 0.04, n_cons * 1.05)
    ax_d.set_ylim(-1.24, 1.15)
    ax_d.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_d.set_xlabel("Gene rank", fontsize=11.5)
    ax_d.set_ylabel("Correlation of gene expression gradients", fontsize=11.5)
    ax_d.tick_params(labelsize=9.5)
    for sp in ax_d.spines.values():
        sp.set_linewidth(1.0)
    ax_d.text(-0.28, 1.05, "D", transform=ax_d.transAxes, fontsize=17, fontweight="bold", va="top")

    # ---- Panel 7E: Vertically stacked Top-10 DL above Top-10 VM ----
    gs_e = gridspec.GridSpecFromSubplotSpec(2, 1, hspace=0.22, subplot_spec=outer[1])
    for ei, (etitle, tab, hi_gene, hi_col) in enumerate([
        ("Top 10 DL", dl_tab, "NRGN", "#c85ae8"),
        ("Top 10 VM", vm_tab, "NNAT", "#4dd2f7"),
    ]):
        ax_e = fig.add_subplot(gs_e[ei])
        im_e = ax_e.imshow(tab.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto", interpolation="nearest")
        ax_e.set_yticks(np.arange(len(tab)))
        ax_e.set_yticklabels(tab.index, fontsize=9.2, style="italic")
        for lbl in ax_e.get_yticklabels():
            if lbl.get_text() == hi_gene:
                lbl.set_bbox({"boxstyle": "square,pad=0.14", "facecolor": hi_col, "edgecolor": "none"})
                lbl.set_fontweight("bold")
        ax_e.set_xticks(np.arange(4))
        ax_e.set_xticklabels(["Human", "Macaque", "Marmoset", "Mouse"], rotation=38, ha="right", fontsize=8.5)
        for xe in np.arange(-0.5, 4, 1):
            ax_e.axvline(xe, color="black", linewidth=0.7)
        for ye in np.arange(-0.5, len(tab), 1):
            ax_e.axhline(ye, color="black", linewidth=0.7)
        for sp in ax_e.spines.values():
            sp.set_edgecolor("black")
            sp.set_linewidth(0.9)
        cb_e = fig.colorbar(im_e, ax=ax_e, fraction=0.07, pad=0.04)
        cb_e.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cb_e.ax.tick_params(labelsize=7.5)
        cb_e.set_label("Correlation with axis", fontsize=8.5)
        if ei == 0:
            ax_e.text(-0.52, 1.12, "E", transform=ax_e.transAxes, fontsize=17, fontweight="bold", va="top")

    # ---- Panel 7F: 2x4 FULL un-eroded sections with black contours + purple/cyan banners ----
    gs_f = gridspec.GridSpecFromSubplotSpec(
        4, 4, height_ratios=[0.11, 1.0, 0.11, 1.0], wspace=0.08, hspace=0.08, subplot_spec=outer[2]
    )
    sp_data = [
        ("Human", hs_xy, hs_spatial, hs_contours, False, "10 mm", 20_000.0),
        ("Macaque", mac_res["xy"], mac_res["gene_expr"], mac_res["contours"], mac_res["inv_y"], "2 mm", 2.0),
        ("Marmoset", mar_res["xy"], mar_res["gene_expr"], mar_res["contours"], mar_res["inv_y"], "2 mm", 2.0),
        ("Mouse", mouse_res["xy"], {g: mouse_res["gene_expr"][mm_20[g]] for g in SPATIAL_GENES_7F}, mouse_res["contours"], True, "1 mm", 1.0),
    ]

    row_banners = [
        (0, "NRGN", "Nrgn", "#c85ae8"),
        (2, "NNAT", "Nnat", "#4dd2f7"),
    ]
    banner_top_axes = []
    for brow, g_prim, g_mouse, bcol in row_banners:
        ax_bp = fig.add_subplot(gs_f[brow, 0:3])
        ax_bp.set_facecolor(bcol)
        ax_bp.text(0.5, 0.5, g_prim, ha="center", va="center", fontsize=12.5, fontweight="bold", style="italic", color="black")
        ax_bp.set_xticks([])
        ax_bp.set_yticks([])
        for sp_b in ax_bp.spines.values():
            sp_b.set_visible(False)

        ax_bm = fig.add_subplot(gs_f[brow, 3])
        ax_bm.set_facecolor(bcol)
        ax_bm.text(0.5, 0.5, g_mouse, ha="center", va="center", fontsize=12.5, fontweight="bold", style="italic", color="black")
        ax_bm.set_xticks([])
        ax_bm.set_yticks([])
        for sp_b in ax_bm.spines.values():
            sp_b.set_visible(False)
        if brow == 0:
            banner_top_axes = [ax_bp, ax_bm]

    f_axes_grid = [[None] * 4 for _ in range(2)]
    for ri, g in enumerate(SPATIAL_GENES_7F):
        grid_r = 1 if ri == 0 else 3
        for ci, (sp_name, xy_s, expr_dict, cnts, inv_y, bar_lbl, bar_len) in enumerate(sp_data):
            ax_f = fig.add_subplot(gs_f[grid_r, ci])
            f_axes_grid[ri][ci] = ax_f
            vals = np.asarray(expr_dict[g], dtype=np.float64)
            plot_soft_coolwarm_spatial(ax_f, xy_s, vals, cnts, sp_name, inv_y)

            # Scale bar beneath every panel (matching fig7f-published.png)
            xmin, xmax = float(xy_s[:, 0].min()), float(xy_s[:, 0].max())
            ymin, ymax = float(xy_s[:, 1].min()), float(xy_s[:, 1].max())
            bl = min(bar_len, 0.55 * (xmax - xmin))
            bx0 = xmax - bl - 0.04 * (xmax - xmin)
            if inv_y:
                by0 = ymax + 0.08 * (ymax - ymin)
                ax_f.plot([bx0, bx0 + bl], [by0, by0], color="black", linewidth=2.0, clip_on=False)
                ax_f.text(bx0 + bl / 2.0, by0 - 0.025 * (ymax - ymin), bar_lbl, ha="center", va="bottom", fontsize=8.0)
                ax_f.set_ylim(ymax + 0.13 * (ymax - ymin), ymin - 0.02 * (ymax - ymin))
            else:
                by0 = ymin - 0.08 * (ymax - ymin)
                ax_f.plot([bx0, bx0 + bl], [by0, by0], color="black", linewidth=2.0, clip_on=False)
                ax_f.text(bx0 + bl / 2.0, by0 + 0.025 * (ymax - ymin), bar_lbl, ha="center", va="bottom", fontsize=8.0)
                ax_f.set_ylim(ymin - 0.13 * (ymax - ymin), ymax + 0.02 * (ymax - ymin))

    # Aligned species headers strictly ABOVE the purple NRGN banner + vertical dashed species dividers
    fig.canvas.draw()
    banner_y_top = max(a.get_position().y1 for a in banner_top_axes)
    for ci, (sp_name, *_rest) in enumerate(sp_data):
        bb = f_axes_grid[0][ci].get_position()
        fig.text(0.5 * (bb.x0 + bb.x1), banner_y_top + 0.016, sp_name, ha="center", va="bottom", fontsize=11.0, fontweight="bold")
    fig.text(f_axes_grid[0][0].get_position().x0 - 0.028, banner_y_top + 0.032, "F", fontsize=17, fontweight="bold", va="top")

    for ci in range(3):
        b_l = f_axes_grid[0][ci].get_position()
        b_r = f_axes_grid[0][ci + 1].get_position()
        x_mid = 0.5 * (b_l.x1 + b_r.x0)
        y_top = banner_y_top + 0.030
        y_bot = min(f_axes_grid[1][ci].get_position().y0, f_axes_grid[1][ci + 1].get_position().y0) - 0.01
        fig.lines.append(plt.Line2D([x_mid, x_mid], [y_bot, y_top], transform=fig.transFigure, color="#777777", linestyle="--", linewidth=1.2))

    # Shared colorbar on far right
    cax_f = fig.add_axes([0.945, 0.28, 0.013, 0.34])
    sm_cb = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0.0, 1.0))
    cb_f = fig.colorbar(sm_cb, cax=cax_f)
    cb_f.set_ticks([0.0, 1.0])
    cb_f.set_ticklabels(["Low", "High"])
    cb_f.ax.tick_params(labelsize=9.5)

    fig.savefig(out_dir / "fig7def.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "recipe": "fig7def",
            "human_n_consistent_std_lt_0_12": int(len(consistent)),
            "n_7d_dl_callouts": len(dl_present),
            "n_7d_vm_callouts": len(vm_present),
            "mouse_sec50_right_str_n_cells": mouse_res["n_cells"],
            "mouse_n_genes_correlated": int(len(mm_corr)),
            "macaque_section": mac_res["section"],
            "macaque_str_n_cells": mac_res["n_cells"],
            "macaque_full_n_cells": mac_res["n_cells_full"],
            "marmoset_section": mar_res["section"],
            "marmoset_str_n_cells": mar_res["n_cells"],
            "marmoset_full_n_cells": mar_res["n_cells_full"],
            "human_mouse_top50_dl_vm_pearson_r": round(float(hm_r), 4),
            "human_mouse_top50_dl_vm_p": float(hm_p),
            "top10_dl_correlations": {
                g: {sp: (round(float(v), 4) if pd.notna(v) else None) for sp, v in dl_tab.loc[g].items()}
                for g in TOP10_DL
            },
            "top10_vm_correlations": {
                g: {sp: (round(float(v), 4) if pd.notna(v) else None) for sp, v in vm_tab.loc[g].items()}
                for g in TOP10_VM
            },
        },
    )


if __name__ == "__main__":
    main()
