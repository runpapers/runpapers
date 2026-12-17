#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 3A-C: Non-neuronal & OPC-Oligo proportions, Oligo OPALIN vs PLEKHG1
spatial distribution with three zoom rows in #1 AP34, and 20-gene Oligo DEG heatmap.

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from _track2_common import (
    CLASS_CMAP,
    CLUSTER_CMAP,
    FOUR_ZENODO_ORDER,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    get_dirs,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    load_zenodo_contours,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

FIG3C_GENES = [
    "OPALIN", "BCAS1", "MATN2", "KCNK10", "ERBIN",
    "CDH23", "HHIP", "PTK2", "PTGDS", "LPAR1",
    "MOBP", "NTNG2", "SLC5A11", "ATP10B", "ST18",
    "MBP", "CDK18", "CPXM2", "FMNL2", "SYNJ2",
]


def main() -> None:
    data_dir, out_dir = get_dirs()

    # 1. Panel 3A: Load obs across all 6 Dryad MERFISH+ sections
    obs_by_sec = {}
    for sec in SIX_SECTION_ORDER:
        obs, _ = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)
        obs_by_sec[sec] = obs

    all_obs = pd.concat([obs_by_sec[s] for s in SIX_SECTION_ORDER], ignore_index=True)

    nn_order = ["OPC-Oligo", "Astro-Epen", "Vascular", "Immune"]
    ol_order = ["Oligo OPALIN", "ImOligo", "Oligo PLEKHG1", "OPC", "COP"]
    bar_cols = ["ALL"] + SIX_SECTION_ORDER

    def compute_stack(df_all: pd.DataFrame, filter_col: str, filter_val: str, group_col: str, cats: list[str]):
        res = {}
        sub_all = df_all[df_all[filter_col] == filter_val]
        vc_all = sub_all[group_col].value_counts(normalize=True) * 100.0
        res["ALL"] = {c: float(vc_all.get(c, 0.0)) for c in cats}
        for s in SIX_SECTION_ORDER:
            sub = obs_by_sec[s]
            sub = sub[sub[filter_col] == filter_val]
            vc = sub[group_col].value_counts(normalize=True) * 100.0
            res[s] = {c: float(vc.get(c, 0.0)) for c in cats}
        return res

    nn_pct = compute_stack(all_obs, "Neighborhood", "Nonneuron", "Class", nn_order)
    ol_pct = compute_stack(all_obs, "Class", "OPC-Oligo", "Group", ol_order)

    # 2. Panel 3B: #1, AP34 spatial map in Zenodo frame + 3 zoom rows
    obs34, xy34_raw = load_merfish_obs_spatial(data_dir, "#1, AP34", use_zenodo_xy_if_available=True)
    xy34 = transform_xy(xy34_raw, "#1, AP34")
    cnt34 = transform_contours(load_zenodo_contours(data_dir, "#1, AP34"), "#1, AP34")

    # Zoom boxes from Figure_Main_nonNeuronal_Spatialmap_mainFig3_SuppFig6.ipynb Cell 24
    # Box 1 (internal capsule): x in [-9000, -5000], y in [-5500, -1500]
    # Box 2 (putamen):          x in [5000, 9000],   y in [1000, 5000]
    # Box 3 (GPe):              x in [-4000, 0],     y in [1000, 5000]
    zoom_boxes = [
        ("1", (-9000.0, -5000.0), (-5500.0, -1500.0)),
        ("2", (5000.0, 9000.0), (1000.0, 5000.0)),
        ("3", (-4000.0, 0.0), (1000.0, 5000.0)),
    ]

    # 3. Panel 3C: Oligo OPALIN vs Oligo PLEKHG1 20-gene DEG heatmap
    # Reproduce exact author 4-section QC pipeline (volm 1-99% + total_counts 1-99% global ->
    # Oligo subset -> volm 2-98% + oligo_counts 2-98% + 20th-pct RNA-density linear floor +
    # Group_bootstrapping_probability > 0.6 & Class_bootstrapping_probability > 0.8)
    def compute_oligo_heatmap(secs: list[str]):
        oligo_raws = []
        oligo_vols = []
        oligo_grps = []
        oligo_gprob = []
        oligo_cprob = []
        # Compute global 1-99% percentiles across selected sections
        vols_all = np.concatenate([obs_by_sec[s]["volm"].to_numpy(dtype=np.float64) for s in secs])
        tcts_all = np.concatenate([obs_by_sec[s]["total_counts"].to_numpy(dtype=np.float64) for s in secs])
        v1, v99 = np.percentile(vols_all, [1, 99])
        t1, t99 = np.percentile(tcts_all, [1, 99])
        for s in secs:
            o = obs_by_sec[s]
            v = o["volm"].to_numpy(dtype=np.float64)
            tc = o["total_counts"].to_numpy(dtype=np.float64)
            g = o["Group"].astype(str).to_numpy()
            keep = (v > v1) & (v < v99) & (tc > t1) & (tc < t99) & np.isin(g, ["Oligo OPALIN", "Oligo PLEKHG1"])
            ridx = np.nonzero(keep)[0]
            raw20 = load_merfish_gene_matrix(data_dir, s, FIG3C_GENES, row_indices=ridx, use_raw=True)
            oligo_raws.append(raw20)
            oligo_vols.append(v[ridx])
            oligo_grps.append(g[ridx])
            oligo_gprob.append(o["Group_bootstrapping_probability"].to_numpy(dtype=np.float64)[ridx])
            oligo_cprob.append(o["Class_bootstrapping_probability"].to_numpy(dtype=np.float64)[ridx])

        X_raw = np.vstack(oligo_raws)
        vol = np.concatenate(oligo_vols)
        grps = np.concatenate(oligo_grps)
        gprob = np.concatenate(oligo_gprob)
        cprob = np.concatenate(oligo_cprob)

        # Also use total_counts across 20 genes vs all 673? Author sums across 91 Oligo_markers;
        # use exact obs['total_counts'] for RNA-density floor on all genes or raw sum:
        # Let's use total_counts from obs (consistent & exact) for volume/count/density QC
        tc_obs = np.concatenate([
            obs_by_sec[s]["total_counts"].to_numpy(dtype=np.float64)[
                (obs_by_sec[s]["volm"].to_numpy(dtype=np.float64) > v1)
                & (obs_by_sec[s]["volm"].to_numpy(dtype=np.float64) < v99)
                & (obs_by_sec[s]["total_counts"].to_numpy(dtype=np.float64) > t1)
                & (obs_by_sec[s]["total_counts"].to_numpy(dtype=np.float64) < t99)
                & np.isin(obs_by_sec[s]["Group"].astype(str).to_numpy(), ["Oligo OPALIN", "Oligo PLEKHG1"])
            ]
            for s in secs
        ])
        n_before = len(vol)
        v_cond = (vol > np.percentile(vol, 2)) & (vol < np.percentile(vol, 98))
        c_cond = (tc_obs > np.percentile(tc_obs, 2)) & (tc_obs < np.percentile(tc_obs, 98))
        dens_slope = np.percentile(tc_obs / vol, 20)
        c_min = np.percentile(tc_obs, 2)
        d_cond = tc_obs >= (dens_slope * vol + c_min)
        p_cond = (gprob > 0.6) & (cprob > 0.8)
        fcond = v_cond & c_cond & d_cond & p_cond

        X_f = X_raw[fcond]
        vol_f = vol[fcond]
        grps_f = grps[fcond]
        # Volume normalize + total-count normalize (using obs total_counts scaled by vol) + log1p
        med_v = float(np.median(vol_f))
        X_vn = X_f / vol_f[:, None] * med_v
        rs = (tc_obs[fcond] / vol_f) * med_v
        tsum = float(np.median(rs))
        X_log = np.log1p(X_vn / np.where(rs > 0, rs, 1.0)[:, None] * tsum)
        mu = X_log.mean(axis=0, keepdims=True)
        sd = X_log.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-9, np.inf, sd)
        Xz = (X_log - mu) / sd
        m_op = grps_f == "Oligo OPALIN"
        m_pl = grps_f == "Oligo PLEKHG1"
        mat = np.column_stack([Xz[m_op].mean(axis=0), Xz[m_pl].mean(axis=0)])
        return mat, int(n_before), int(fcond.sum()), int(m_op.sum()), int(m_pl.sum())

    hmat_4, n_bef_4, n_aft_4, n_op_4, n_pl_4 = compute_oligo_heatmap(FOUR_ZENODO_ORDER)
    hmat_6, n_bef_6, n_aft_6, n_op_6, n_pl_6 = compute_oligo_heatmap(SIX_SECTION_ORDER)

    # -----------------------------------------------------------------------
    # Render composite 300-DPI figure matching published Figures 3A, 3B, 3C
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(16.5, 5.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 2.25, 0.72], wspace=0.22, left=0.04, right=0.98, top=0.90, bottom=0.14)

    # --- Panel A ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.45)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    x_pos = np.arange(len(bar_cols))
    bot = np.zeros(len(bar_cols))
    for cat in nn_order:
        vals = np.array([nn_pct[c][cat] for c in bar_cols])
        ax_a1.bar(x_pos, vals, width=0.96, bottom=bot, color=CLASS_CMAP[cat], edgecolor="none", label=cat)
        bot += vals
    ax_a1.set_xticks(x_pos)
    ax_a1.set_xticklabels(bar_cols, rotation=90, fontsize=7.5)
    ax_a1.set_ylim(0, 103)
    ax_a1.set_ylabel("Percent (%)", fontsize=8.5)
    ax_a1.set_title("Non-neuronal cells", fontsize=9.5, pad=44)
    ax_a1.spines[["top", "right"]].set_visible(False)
    h1, l1 = ax_a1.get_legend_handles_labels()
    ax_a1.legend(h1[::-1], l1[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=7, handlelength=1.0, labelspacing=0.2)
    ax_a1.text(-0.35, 1.24, "A", transform=ax_a1.transAxes, fontsize=13, fontweight="bold", va="top")

    bot = np.zeros(len(bar_cols))
    for cat in ol_order:
        vals = np.array([ol_pct[c][cat] for c in bar_cols])
        ax_a2.bar(x_pos, vals, width=0.96, bottom=bot, color=CLUSTER_CMAP[cat], edgecolor="none", label=cat)
        bot += vals
    ax_a2.set_xticks(x_pos)
    ax_a2.set_xticklabels(bar_cols, rotation=90, fontsize=7.5)
    ax_a2.set_ylim(0, 103)
    ax_a2.set_ylabel("Percent (%)", fontsize=8.5)
    ax_a2.set_title("OPC-Oligo subtypes", fontsize=9.5, pad=52)
    ax_a2.spines[["top", "right"]].set_visible(False)
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a2.legend(h2[::-1], l2[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=7, handlelength=1.0, labelspacing=0.18)

    # --- Panel B ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.05, 1.85], wspace=0.08)
    ax_b0 = fig.add_subplot(gs_b[0])
    gs_bz = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs_b[1], wspace=0.05, hspace=0.08)

    grp34 = obs34["Group"].astype(str).to_numpy()
    m_op34 = grp34 == "Oligo OPALIN"
    m_pl34 = grp34 == "Oligo PLEKHG1"

    # Background light gray tissue cells (subsampled deterministically for crispness)
    rng = np.random.default_rng(0)
    bg_idx = rng.choice(len(xy34), size=min(120000, len(xy34)), replace=False)
    ax_b0.scatter(xy34[bg_idx, 0], xy34[bg_idx, 1], c="#e5e5e5", s=0.05, linewidths=0, rasterized=True, zorder=1)
    ax_b0.scatter(xy34[m_op34, 0], xy34[m_op34, 1], c=CLUSTER_CMAP["Oligo OPALIN"], s=0.08, linewidths=0, rasterized=True, zorder=2)
    ax_b0.scatter(xy34[m_pl34, 0], xy34[m_pl34, 1], c=CLUSTER_CMAP["Oligo PLEKHG1"], s=0.18, linewidths=0, rasterized=True, zorder=3)
    plot_contours(ax_b0, cnt34, lw=0.7, color="k")
    xmin, ymin = xy34.min(axis=0)
    xmax, ymax = xy34.max(axis=0)
    for b_lbl, (x0, x1), (y0, y1) in zoom_boxes:
        rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="k", lw=1.2, ls="--", zorder=15)
        ax_b0.add_patch(rect)
        ax_b0.text(0.5 * (x0 + x1), y1 + 1200, b_lbl, ha="center", va="top", fontsize=9, fontweight="bold", color="k", zorder=16)
    ax_b0.set_xlim(xmin - 600, xmax + 600)
    ax_b0.set_ylim(ymax + 3500, ymin - 1200)
    ax_b0.set_aspect("equal")
    ax_b0.axis("off")
    add_scalebar(ax_b0, xmax - 10500, ymax + 2200, 10000.0, label="1 cm", lw=2.0, fontsize=8, text_dy=-400)
    # Legend above overview
    leg_handles = [
        patches.Patch(color=CLUSTER_CMAP["Oligo OPALIN"], label="Oligo OPALIN"),
        patches.Patch(color=CLUSTER_CMAP["Oligo PLEKHG1"], label="Oligo PLEKHG1"),
    ]
    ax_b0.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), frameon=False, fontsize=7.5, handlelength=0.9)
    ax_b0.text(-0.08, 1.13, "B", transform=ax_b0.transAxes, fontsize=13, fontweight="bold", va="top")

    col_titles = ["merged", "Oligo OPALIN", "Oligo PLEKHG1"]
    for row_i, (b_lbl, (x0, x1), (y0, y1)) in enumerate(zoom_boxes):
        in_box = (xy34[:, 0] >= x0) & (xy34[:, 0] <= x1) & (xy34[:, 1] >= y0) & (xy34[:, 1] <= y1)
        xy_b = xy34[in_box]
        op_b = m_op34[in_box]
        pl_b = m_pl34[in_box]
        for col_i in range(3):
            axz = fig.add_subplot(gs_bz[row_i, col_i])
            axz.scatter(xy_b[:, 0], xy_b[:, 1], c="#eeeeee", s=0.15, linewidths=0, rasterized=True, zorder=1)
            if col_i in (0, 1):
                axz.scatter(xy_b[op_b, 0], xy_b[op_b, 1], c=CLUSTER_CMAP["Oligo OPALIN"], s=0.5, linewidths=0, rasterized=True, zorder=2)
            if col_i in (0, 2):
                axz.scatter(xy_b[pl_b, 0], xy_b[pl_b, 1], c=CLUSTER_CMAP["Oligo PLEKHG1"], s=0.8, linewidths=0, rasterized=True, zorder=3)
            plot_contours(axz, cnt34, lw=0.8, color="k", xlim=(x0, x1), ylim=(y0, y1))
            axz.set_xlim(x0, x1)
            axz.set_ylim(y1, y0)
            axz.set_aspect("equal")
            axz.set_xticks([])
            axz.set_yticks([])
            for sp in axz.spines.values():
                sp.set_edgecolor("k")
                sp.set_linewidth(0.8)
            if row_i == 0:
                axz.set_title(col_titles[col_i], fontsize=8, pad=4)
            if col_i == 0:
                axz.text(-0.18, 0.85, b_lbl, transform=axz.transAxes, fontsize=10, fontweight="bold", va="center")
            if row_i == 0 and col_i == 0:
                add_scalebar(axz, x1 - 2700, y1 - 350, 2500.0, label="2.5 mm", lw=1.8, fontsize=7, text_dy=-180)
            if row_i == 1 and col_i == 1:
                # Two indicator arrows pointing to Oligo OPALIN-rich striatopallidal white-matter bundles in Putamen (Fig 3B)
                for (ax_tip, ay_tip), (ax_tail, ay_tail) in [
                    ((6750.0, 2950.0), (6350.0, 2050.0)),
                    ((7550.0, 3250.0), (7250.0, 2350.0)),
                ]:
                    axz.annotate(
                        "",
                        xy=(ax_tip, ay_tip),
                        xytext=(ax_tail, ay_tail),
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6, mutation_scale=11),
                        zorder=15,
                    )

    # --- Panel C ---
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.0, 0.05], hspace=0.10)
    ax_c = fig.add_subplot(gs_c[0])
    ax_cb = fig.add_subplot(gs_c[1])
    im = ax_c.imshow(hmat_4, aspect="auto", cmap="coolwarm", vmin=-0.5, vmax=0.3, interpolation="nearest")
    ax_c.set_yticks(np.arange(len(FIG3C_GENES)))
    ax_c.set_yticklabels(FIG3C_GENES, fontsize=7.5, style="italic")
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Oligo\nOPALIN", "Oligo\nPLEKHG1"], fontsize=8, fontweight="bold")
    ax_c.xaxis.tick_top()
    for tick_lbl, col_hex in zip(ax_c.get_xticklabels(), [CLUSTER_CMAP["Oligo OPALIN"], CLUSTER_CMAP["Oligo PLEKHG1"]]):
        tick_lbl.set_color(col_hex)
    ax_c.tick_params(axis="x", length=0, pad=3)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, cax=ax_cb, orientation="horizontal")
    cbar.set_ticks([-0.5, 0.0, 0.3])
    cbar.set_ticklabels(["-0.5", "0", "0.3"])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("z-scored expression", fontsize=8)
    ax_c.text(-0.55, 1.12, "C", transform=ax_c.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig3abc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Emit complete metrics.json
    metrics = {
        "fig3a_non_neuronal_pct": nn_pct,
        "fig3a_opc_oligo_pct": ol_pct,
        "fig3a_all_opc_oligo_pct": nn_pct["ALL"]["OPC-Oligo"],
        "fig3a_all_astro_epen_pct": nn_pct["ALL"]["Astro-Epen"],
        "fig3a_all_vascular_pct": nn_pct["ALL"]["Vascular"],
        "fig3a_all_immune_pct": nn_pct["ALL"]["Immune"],
        "fig3a_all_oligo_opalin_pct": ol_pct["ALL"]["Oligo OPALIN"],
        "fig3a_all_imoligo_pct": ol_pct["ALL"]["ImOligo"],
        "fig3a_all_oligo_plekhg1_pct": ol_pct["ALL"]["Oligo PLEKHG1"],
        "fig3a_all_opc_pct": ol_pct["ALL"]["OPC"],
        "fig3a_all_cop_pct": ol_pct["ALL"]["COP"],
        "fig3b_ap34_n_oligo_opalin": int(m_op34.sum()),
        "fig3b_ap34_n_oligo_plekhg1": int(m_pl34.sum()),
        "fig3c_n_genes": len(FIG3C_GENES),
        "fig3c_4sec_n_oligo_before_qc": n_bef_4,
        "fig3c_4sec_n_oligo_after_qc": n_aft_4,
        "fig3c_4sec_n_opalin": n_op_4,
        "fig3c_4sec_n_plekhg1": n_pl_4,
        "fig3c_6sec_n_oligo_after_qc": n_aft_6,
        "fig3c_opalin_zscore_4sec": {g: float(hmat_4[i, 0]) for i, g in enumerate(FIG3C_GENES)},
        "fig3c_plekhg1_zscore_4sec": {g: float(hmat_4[i, 1]) for i, g in enumerate(FIG3C_GENES)},
        "fig3c_opalin_zscore_6sec": {g: float(hmat_6[i, 0]) for i, g in enumerate(FIG3C_GENES)},
        "fig3c_plekhg1_zscore_6sec": {g: float(hmat_6[i, 1]) for i, g in enumerate(FIG3C_GENES)},
        "fig3c_top10_opalin_higher_count": int(np.sum(hmat_4[:10, 0] > hmat_4[:10, 1])),
        "fig3c_bottom10_plekhg1_higher_count": int(np.sum(hmat_4[10:, 1] > hmat_4[10:, 0])),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
