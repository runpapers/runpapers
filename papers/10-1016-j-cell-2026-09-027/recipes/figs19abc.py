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
"""Clean-room reproduction of Figure S19A, S19B, and S19C (horizontal 3-donor Stereo-seq modules, section-specific S19B boxes, and 4-species full-section S19C maps)."""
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
from matplotlib.patches import Rectangle
import numpy as np

from _spatial_common import (
    STEREO_DISPLAY_ROTATIONS,
    STEREO_MODULE_COLORS,
    extract_binary_contours,
    gaussian_spatial_smooth,
    read_h5_cat_or_str,
    rotate_xy,
    save_metrics,
    stereoseq_normalize_rows,
    subcluster_chip5_nac,
)
from _cross_species_gradient import (
    compute_mouse_sec50_imputed_dlvm,
    compute_primate_str_imputed_dlvm,
    load_mgi_1to1_dict,
)

S19B_GENES = ["PDE10A", "PCP4", "PEG10", "SLC6A11", "PVALB"]
S19C_GENES = ["CNR1", "STRIT1", "SYNPR", "PDYN"]


def load_stereo_section_all(h5_path: Path, rot_deg: float, genes: list[str], split_nac: bool, downsample: int = 5):
    with h5py.File(h5_path, "r") as f:
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        mods = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        var_g = read_h5_cat_or_str(f["var"], "Gene")
        g2c = {g: np.where(var_g == g)[0].tolist() for g in genes}
        flat_cols = sorted({c for cs in g2c.values() for c in cs})
        cpos = {c: i for i, c in enumerate(flat_cols)}
        sub_idx = np.arange(0, len(xy), downsample, dtype=np.int64)
        mat, _ = stereoseq_normalize_rows(f, flat_cols, row_indices=sub_idx)

    if split_nac:
        mods = subcluster_chip5_nac(h5_path, seed=42)

    g_mat = np.zeros((len(sub_idx), len(genes)), dtype=np.float64)
    for gi, g in enumerate(genes):
        if g2c[g]:
            g_mat[:, gi] = mat[:, [cpos[c] for c in g2c[g]]].sum(axis=1)
    sm = gaussian_spatial_smooth(xy[sub_idx], g_mat, radius=500.0, sigma=200.0)
    xy_rot_full = rotate_xy(xy, rot_deg)
    xy_rot_sub = xy_rot_full[sub_idx]

    c_mods = ["Caudate", "Putamen", "ependymal_zone", "Gpe"] + (["NAc_core", "NAc_shell"] if split_nac else ["NAC"])
    contours = []
    for m in c_mods:
        mask = mods == m
        if mask.sum() < 500:
            continue
        contours.extend(extract_binary_contours(xy_rot_full, mask, scale=100.0, close_k=30, erode_k=5, keep_all=(m == "ependymal_zone")))

    expr_dict = {g: sm[:, i] for i, g in enumerate(genes)}
    return xy_rot_sub, mods[sub_idx], expr_dict, contours, {str(k): int(v) for k, v in zip(*np.unique(mods, return_counts=True))}


def draw_soft_coolwarm(ax, xy_s: np.ndarray, vals: np.ndarray, contours: list[np.ndarray], sp_name: str, inv_y: bool = False):
    rng = np.random.default_rng(42)
    if sp_name == "Human":
        p2, p99 = float(np.percentile(vals, 2)), float(np.percentile(vals, 99))
        norm = np.clip((vals - p2) / max(p99 - p2, 1e-8), 0.0, 1.0)
        cval = 0.14 + 0.86 * norm
        order = np.argsort(norm)
        sz = 0.07 + 0.62 * (norm[order] ** 1.35)
        alpha = 0.88
    elif sp_name == "Mouse":
        p5, p995 = float(np.percentile(vals, 5)), float(np.percentile(vals, 99.5))
        norm = np.clip((vals - p5) / max(p995 - p5, 1e-8), 0.0, 1.0)
        cval = 0.28 + 0.62 * (norm ** 1.2)
        order = rng.permutation(len(norm))
        sz = 0.42 + 0.50 * norm[order]
        alpha = 0.78
    else:
        p5, p995 = float(np.percentile(vals, 5)), float(np.percentile(vals, 99.5))
        norm = np.clip((vals - p5) / max(p995 - p5, 1e-8), 0.0, 1.0)
        cval = 0.24 + 0.72 * (norm ** 1.65)
        low_i = rng.permutation(np.where(norm < 0.60)[0])
        hi_i = np.where(norm >= 0.60)[0]
        hi_i = hi_i[np.argsort(norm[hi_i])]
        order = np.concatenate([low_i, hi_i])
        sz = 0.07 + 0.34 * (norm[order] ** 1.5)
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
    for c in contours:
        ax.plot(c[:, 0], c[:, 1], color="black", linewidth=0.50 if sp_name != "Mouse" else 0.42, alpha=0.88)
    if inv_y:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sc


def add_scale_bar(ax, xy_s: np.ndarray, bar_len: float, bar_lbl: str, inv_y: bool = False, fs: float = 7.0):
    xmin, xmax = float(xy_s[:, 0].min()), float(xy_s[:, 0].max())
    ymin, ymax = float(xy_s[:, 1].min()), float(xy_s[:, 1].max())
    bl = min(bar_len, 0.55 * (xmax - xmin))
    bx0 = xmin + 0.06 * (xmax - xmin)
    if inv_y:
        by0 = ymax + 0.08 * (ymax - ymin)
        ax.plot([bx0, bx0 + bl], [by0, by0], color="black", linewidth=1.8, clip_on=False)
        ax.text(bx0 + bl / 2.0, by0 - 0.025 * (ymax - ymin), bar_lbl, ha="center", va="bottom", fontsize=fs)
        ax.set_ylim(ymax + 0.13 * (ymax - ymin), ymin - 0.02 * (ymax - ymin))
    else:
        by0 = ymin - 0.08 * (ymax - ymin)
        ax.plot([bx0, bx0 + bl], [by0, by0], color="black", linewidth=1.8, clip_on=False)
        ax.text(bx0 + bl / 2.0, by0 + 0.025 * (ymax - ymin), bar_lbl, ha="center", va="bottom", fontsize=fs)
        ax.set_ylim(ymin - 0.13 * (ymax - ymin), ymax + 0.02 * (ymax - ymin))


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_human_genes = list(dict.fromkeys(S19B_GENES + S19C_GENES))
    sec_specs = [
        ("Donor1_AP18", "#1, AP18", data_dir / "Donor1_AP18_Stereoseq_adata.h5ad", STEREO_DISPLAY_ROTATIONS["Donor1_AP18"], False),
        ("Donor4_AP19", "#4, AP19", data_dir / "Donor3_AP19_Stereoseq_adata.h5ad", STEREO_DISPLAY_ROTATIONS["Donor4_AP19"], True),
        ("Donor2_AP21", "#2, AP21", data_dir / "Donor2_AP21_Stereoseq_adata.h5ad", STEREO_DISPLAY_ROTATIONS["Donor2_AP21"], False),
    ]
    stereo_map = {}
    mod_counts_all = {}
    for sid, lbl, path, rot_deg, split_nac in sec_specs:
        xy_s, mods_s, expr_d, cnts, mcnts = load_stereo_section_all(path, rot_deg, all_human_genes, split_nac, downsample=5)
        stereo_map[sid] = (lbl, xy_s, mods_s, expr_d, cnts)
        mod_counts_all[sid] = mcnts

    # 4-species S19C data (CNR1, STRIT1, SYNPR, PDYN) on FULL un-eroded tissue sections
    hs_to_mm = load_mgi_1to1_dict(data_dir / "HOM_MouseHumanSequence.rpt")
    mm_map = {g: hs_to_mm.get(g, g.capitalize()) for g in S19C_GENES}
    mouse_res = compute_mouse_sec50_imputed_dlvm(data_dir, n_bins=300, return_matrix_genes=[mm_map[g] for g in S19C_GENES])
    mac_res = compute_primate_str_imputed_dlvm(data_dir, "Macaque", S19C_GENES, n_bins=150)
    mar_res = compute_primate_str_imputed_dlvm(data_dir, "Marmoset", S19C_GENES, n_bins=150)

    # Full un-eroded Human #1 AP18 section + contours for S19C
    _, hs_xy_full, _, hs_expr_full, hs_cnts_full = stereo_map["Donor1_AP18"]

    # ---- Layout matching figs19a/b/c-published.png ----
    # Row 0: S19A (3 donors horizontally + circular legend)
    # Row 1: S19B (4 regional boxes: Putamen PDE10A, Caudate PCP4, NAc PEG10, GPe SLC6A11+PVALB)
    # Row 2: S19C (Left DL purple bar [CNR1 / STRIT1 x 4 species] | Right VM cyan bar [SYNPR / PDYN x 4 species])
    fig = plt.figure(figsize=(20.0, 17.5), dpi=300)
    outer = gridspec.GridSpec(3, 1, height_ratios=[0.72, 0.76, 1.38], hspace=0.22, left=0.04, right=0.97, top=0.96, bottom=0.03, figure=fig)

    # ---- Panel S19A: Horizontal 3 Stereo-seq donors ----
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 4, width_ratios=[1.05, 0.95, 1.05, 0.45], wspace=0.08, subplot_spec=outer[0])
    mod_draw_order = ["White_matter", "ependymal_zone", "Gpe", "Caudate", "Putamen", "NAC", "NAc_shell", "NAc_core"]
    for ci, sid in enumerate(["Donor1_AP18", "Donor4_AP19", "Donor2_AP21"]):
        lbl, xy_s, mods_s, _, cnts = stereo_map[sid]
        ax_a = fig.add_subplot(gs_a[ci])
        for m in mod_draw_order:
            mm = mods_s == m
            if np.any(mm):
                ax_a.scatter(xy_s[mm, 0], xy_s[mm, 1], c=STEREO_MODULE_COLORS.get(m, "#cccccc"), s=0.20, linewidths=0, rasterized=True)
        for c in cnts:
            ax_a.plot(c[:, 0], c[:, 1], color="black", linewidth=0.55)
        ax_a.set_aspect("equal")
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        for sp in ax_a.spines.values():
            sp.set_visible(False)
        ax_a.set_title(lbl, fontsize=10.5, fontweight="bold", pad=4)
        add_scale_bar(ax_a, xy_s, 20_000.0, "1 cm", inv_y=False, fs=8.0)
        if ci == 0:
            ax_a.text(-0.18, 1.12, "A", transform=ax_a.transAxes, fontsize=17, fontweight="bold", va="top")
        if ci == 1:
            ax_a.text(0.5, 1.15, "Stereo-seq Modules", transform=ax_a.transAxes, ha="center", va="bottom", fontsize=12.5, fontweight="bold")

    ax_aleg = fig.add_subplot(gs_a[3])
    ax_aleg.axis("off")
    mod_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["Caudate"], markersize=9, label="Caudate"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["Putamen"], markersize=9, label="Putamen"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["NAc_core"], markersize=9, label="NAc_core"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["NAc_shell"], markersize=9, label="NAc_shell"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["Gpe"], markersize=9, label="GPe"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["White_matter"], markersize=9, label="White_matter"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=STEREO_MODULE_COLORS["ependymal_zone"], markersize=9, label="Ependymal_zone"),
    ]
    ax_aleg.legend(handles=mod_handles, loc="center left", frameon=False, fontsize=10.0, handletextpad=0.4)

    # ---- Panel S19B: Section-specific 4 regional boxes matching figs19b-published.png ----
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, wspace=0.06, subplot_spec=outer[1])
    b_boxes = [
        ("Enriched in Putamen", "PDE10A", [("Donor1_AP18", "PDE10A"), ("Donor4_AP19", "PDE10A")]),
        ("Enriched in Caudate", "PCP4", [("Donor1_AP18", "PCP4"), ("Donor4_AP19", "PCP4")]),
        ("Enriched in NAc", "PEG10", [("Donor1_AP18", "PEG10"), ("Donor4_AP19", "PEG10")]),
        ("Enriched in GPe", None, [("Donor2_AP21", "SLC6A11"), ("Donor2_AP21", "PVALB")]),
    ]
    for bi, (reg_hdr, single_gene, pair_specs) in enumerate(b_boxes):
        sub_b = gridspec.GridSpecFromSubplotSpec(3, 2, height_ratios=[0.16, 0.14, 1.0], hspace=0.04, wspace=0.04, subplot_spec=gs_b[bi])
        ax_bh = fig.add_subplot(sub_b[0, :])
        ax_bh.text(0.5, 0.5, reg_hdr, ha="center", va="center", fontsize=11.0, fontweight="bold")
        ax_bh.set_xticks([]); ax_bh.set_yticks([])
        for sp in ax_bh.spines.values():
            sp.set_visible(False)
        if bi == 0:
            ax_bh.text(-0.10, 1.15, "B", transform=ax_bh.transAxes, fontsize=17, fontweight="bold", va="top")

        box_axes = [ax_bh]
        if single_gene is not None:
            ax_gh = fig.add_subplot(sub_b[1, :])
            ax_gh.text(0.5, 0.5, single_gene, ha="center", va="center", fontsize=11.0, style="italic", fontweight="bold")
            ax_gh.set_xticks([]); ax_gh.set_yticks([])
            for sp in ax_gh.spines.values():
                sp.set_visible(False)
            box_axes.append(ax_gh)
        else:
            for pi, (_, gn) in enumerate(pair_specs):
                ax_gh = fig.add_subplot(sub_b[1, pi])
                ax_gh.text(0.5, 0.5, gn, ha="center", va="center", fontsize=11.0, style="italic", fontweight="bold")
                ax_gh.set_xticks([]); ax_gh.set_yticks([])
                for sp in ax_gh.spines.values():
                    sp.set_visible(False)
                box_axes.append(ax_gh)

        for pi, (sid, gn) in enumerate(pair_specs):
            _, xy_s, _, expr_d, cnts = stereo_map[sid]
            ax_p = fig.add_subplot(sub_b[2, pi])
            draw_soft_coolwarm(ax_p, xy_s, expr_d[gn], cnts, "Human", inv_y=False)
            add_scale_bar(ax_p, xy_s, 20_000.0, "1 cm", inv_y=False, fs=7.0)
            box_axes.append(ax_p)

        fig.canvas.draw()
        bbs = [a.get_position() for a in box_axes]
        x0, x1 = min(b.x0 for b in bbs) - 0.003, max(b.x1 for b in bbs) + 0.003
        y0, y1 = min(b.y0 for b in bbs) - 0.003, max(b.y1 for b in bbs) + 0.003
        y_h1 = ax_bh.get_position().y0 - 0.001
        y_h2 = box_axes[1].get_position().y0 - 0.001
        mid_x = 0.5 * (x0 + x1)
        fig.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, fill=False, edgecolor="black", linewidth=0.95))
        fig.lines.append(plt.Line2D([x0, x1], [y_h1, y_h1], transform=fig.transFigure, color="black", linewidth=0.8))
        fig.lines.append(plt.Line2D([x0, x1], [y_h2, y_h2], transform=fig.transFigure, color="black", linewidth=0.8))
        fig.lines.append(plt.Line2D([mid_x, mid_x], [y0, y_h2 if single_gene else y_h1], transform=fig.transFigure, color="black", linewidth=0.75))

    # ---- Panel S19C: 2x2 grouped DL (left) and VM (right) across ALL 4 FULL un-eroded species ----
    gs_c_lr = gridspec.GridSpecFromSubplotSpec(1, 2, wspace=0.09, subplot_spec=outer[2])
    sp_specs = [
        ("Human", hs_xy_full, hs_expr_full, hs_cnts_full, False, "1 cm", 20_000.0),
        ("Macaque", mac_res["xy"], mac_res["gene_expr"], mac_res["contours"], mac_res["inv_y"], "2 mm", 2.0),
        ("Marmoset", mar_res["xy"], mar_res["gene_expr"], mar_res["contours"], mar_res["inv_y"], "2 mm", 2.0),
        ("Mouse", mouse_res["xy"], {g: mouse_res["gene_expr"][mm_map[g]] for g in S19C_GENES}, mouse_res["contours"], True, "1 mm", 1.0),
    ]

    for side_i, (side_lbl, side_col, gpair) in enumerate([
        ("DL", "#c85ae8", ["CNR1", "STRIT1"]),
        ("VM", "#4dd2f7", ["SYNPR", "PDYN"]),
    ]):
        gs_side = gridspec.GridSpecFromSubplotSpec(2, 1, hspace=0.14, subplot_spec=gs_c_lr[side_i])
        side_boxes = []
        for gi_row, g in enumerate(gpair):
            sub_g = gridspec.GridSpecFromSubplotSpec(2, 4, height_ratios=[0.13, 1.0], wspace=0.04, hspace=0.04, subplot_spec=gs_side[gi_row])
            ax_gh = fig.add_subplot(sub_g[0, :])
            ax_gh.text(0.5, 0.5, g, ha="center", va="center", fontsize=11.5, style="italic", fontweight="bold")
            ax_gh.set_xticks([]); ax_gh.set_yticks([])
            for sp in ax_gh.spines.values():
                sp.set_visible(False)

            row_axes = [ax_gh]
            for ci, (sp_name, xy_s, ed, cnts, inv_y, bar_lbl, bar_len) in enumerate(sp_specs):
                ax_c = fig.add_subplot(sub_g[1, ci])
                draw_soft_coolwarm(ax_c, xy_s, np.asarray(ed[g], dtype=np.float64), cnts, sp_name, inv_y=inv_y)
                add_scale_bar(ax_c, xy_s, bar_len, bar_lbl, inv_y=inv_y, fs=7.2)
                row_axes.append(ax_c)

            fig.canvas.draw()
            bbs = [a.get_position() for a in row_axes]
            x0, x1 = min(b.x0 for b in bbs) - 0.003, max(b.x1 for b in bbs) + 0.003
            y0, y1 = min(b.y0 for b in bbs) - 0.003, max(b.y1 for b in bbs) + 0.003
            y_hdr = ax_gh.get_position().y0 - 0.001
            fig.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, fill=False, edgecolor="black", linewidth=0.95))
            fig.lines.append(plt.Line2D([x0, x1], [y_hdr, y_hdr], transform=fig.transFigure, color="black", linewidth=0.8))
            for ci in range(3):
                xm = 0.5 * (row_axes[ci + 1].get_position().x1 + row_axes[ci + 2].get_position().x0)
                fig.lines.append(plt.Line2D([xm, xm], [y0, y_hdr], transform=fig.transFigure, color="black", linewidth=0.7))
            if gi_row == 0:
                for ci, (sp_name, *_rest) in enumerate(sp_specs):
                    bb = row_axes[ci + 1].get_position()
                    fig.text(0.5 * (bb.x0 + bb.x1), y1 + 0.008, sp_name, ha="center", va="bottom", fontsize=10.5, fontweight="bold")
            side_boxes.append((x0, x1, y0, y1))

        # Left vertical DL / VM colored bar for this side
        sx0 = min(b[0] for b in side_boxes)
        sy0 = min(b[2] for b in side_boxes)
        sy1 = max(b[3] for b in side_boxes)
        bar_w = 0.014
        fig.add_artist(Rectangle((sx0 - bar_w - 0.004, sy0), bar_w, sy1 - sy0, transform=fig.transFigure, facecolor=side_col, edgecolor="none"))
        fig.text(sx0 - 0.5 * bar_w - 0.004, 0.5 * (sy0 + sy1), side_lbl, ha="center", va="center", rotation=90, fontsize=12.5, fontweight="bold", color="black")
        if side_i == 0:
            fig.text(sx0 - bar_w - 0.008, sy1 + 0.030, "C", fontsize=17, fontweight="bold", va="top")

    # Shared colorbar on the far right of S19C
    cax = fig.add_axes([0.978, 0.14, 0.010, 0.16])
    sm_cb = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm_cb, cax=cax)
    cb.set_ticks([0.0, 1.0])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=8.5)

    fig.savefig(out_dir / "figs19abc.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure-verifiable S19B regional enrichment checks & S19C 4-species gradient polarity checks
    _, _, mods_ap18, expr_ap18, _ = stereo_map["Donor1_AP18"]
    _, _, mods_ap21, expr_ap21, _ = stereo_map["Donor2_AP21"]
    s19b_putamen_pde10a = bool(expr_ap18["PDE10A"][mods_ap18 == "Putamen"].mean() > expr_ap18["PDE10A"][mods_ap18 == "White_matter"].mean())
    s19b_caudate_pcp4 = bool(expr_ap18["PCP4"][mods_ap18 == "Caudate"].mean() > expr_ap18["PCP4"][mods_ap18 == "White_matter"].mean())
    s19b_nac_peg10 = bool(expr_ap18["PEG10"][mods_ap18 == "NAC"].mean() > expr_ap18["PEG10"][mods_ap18 == "Putamen"].mean())
    s19b_gpe_slc6a11 = bool(expr_ap21["SLC6A11"][mods_ap21 == "Gpe"].mean() > expr_ap21["SLC6A11"][mods_ap21 == "White_matter"].mean())
    s19b_gpe_pvalb = bool(expr_ap21["PVALB"][mods_ap21 == "Gpe"].mean() > expr_ap21["PVALB"][mods_ap21 == "White_matter"].mean())
    s19c_polarities_match = bool(
        all(float(r["corr"].get(g, 0.0)) > 0 for g in ("CNR1", "STRIT1") for r in (mac_res, mar_res))
        and all(float(r["corr"].get(g, 0.0)) < 0 for g in ("SYNPR", "PDYN") for r in (mac_res, mar_res))
        and float(mouse_res["corr"].get(mm_map["CNR1"], 0.0)) > 0
        and float(mouse_res["corr"].get(mm_map["STRIT1"], 0.0)) > 0
        and float(mouse_res["corr"].get(mm_map["SYNPR"], 0.0)) < 0
        and float(mouse_res["corr"].get(mm_map["PDYN"], 0.0)) < 0
    )

    save_metrics(
        out_dir,
        {
            "recipe": "figs19abc",
            "n_s19a_donors": 3,
            "s19b_all_5_regional_markers_enriched": bool(
                s19b_putamen_pde10a and s19b_caudate_pcp4 and s19b_nac_peg10 and s19b_gpe_slc6a11 and s19b_gpe_pvalb
            ),
            "s19c_dl_vm_polarities_conserved_3nonhuman": s19c_polarities_match,
            "human_module_counts": mod_counts_all,
            "macaque_section": mac_res["section"],
            "macaque_full_n_cells": mac_res["n_cells_full"],
            "marmoset_section": mar_res["section"],
            "marmoset_full_n_cells": mar_res["n_cells_full"],
            "s19b_genes": S19B_GENES,
            "s19c_genes": S19C_GENES,
            "s19c_correlations": {
                g: {
                    "Macaque": round(float(mac_res["corr"].get(g, np.nan)), 4),
                    "Marmoset": round(float(mar_res["corr"].get(g, np.nan)), 4),
                    "Mouse": round(float(mouse_res["corr"].get(mm_map[g], np.nan)), 4),
                }
                for g in S19C_GENES
            },
        },
    )


if __name__ == "__main__":
    main()
