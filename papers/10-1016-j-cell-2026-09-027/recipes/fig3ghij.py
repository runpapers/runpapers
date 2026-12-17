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
"""Reproduce Figure 3G-J: Spatial distribution of all 6 astrocyte subtypes (#3 AP18 & #1 AP34),
WM_Astro + AQP1 (#3 AP18 & #1 AP34), STR_Astro-2 + ADGRV1 (#3 AP18 & #1 AP34), and
GP-TH_Astro + SLC6A11 (#4 AP26 & #1 AP34).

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
import matplotlib.gridspec as gridspec
import numpy as np

from _track2_common import (
    ASTRO_CMAP,
    MERFISH_SECTIONS,
    add_scalebar,
    get_dirs,
    load_zenodo_astrocyte_data,
    load_zenodo_contours,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)


def plot_astro_section_pair(
    fig,
    gs_slot,
    sec_pair: list[str],
    xy_by_sec: dict,
    subtypes_by_sec: dict,
    cnt_by_sec: dict,
    highlight_subtype: str | None = None,
    expr_by_sec: dict | None = None,
    title: str = "",
    show_cbar: bool = False,
    show_scalebar: bool = False,
    section_titles: bool = False,
    panel_letter: str = "",
) -> None:
    gs_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[0.85, 1.0], wspace=0.06)
    axes = [fig.add_subplot(gs_sub[0]), fig.add_subplot(gs_sub[1])]
    rng = np.random.default_rng(0)

    for i, sec in enumerate(sec_pair):
        ax = axes[i]
        xy = xy_by_sec[sec]
        st = subtypes_by_sec[sec]
        cnt = cnt_by_sec[sec]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)

        if expr_by_sec is not None:
            vals = expr_by_sec[sec]
            # Match author Astrocyte_clustering_resultFigures.ipynb Cell 62: p1-p99 normalization plotted in
            # unsorted/shuffled cell order (never sorting high-on-top) with soft pastel coolwarm density.
            m_lo, m_hi = np.percentile(vals, [1, 99])
            en = np.clip((vals - m_lo) / max(m_hi - m_lo, 1e-9), 0.0, 1.0)
            cval = 0.22 + 0.66 * en
            sz = 0.22 + en * 0.28
            perm = rng.permutation(len(xy))
            ax.scatter(
                xy[perm, 0],
                xy[perm, 1],
                c=cval[perm],
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=sz[perm],
                alpha=0.58,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
        elif highlight_subtype is None:
            perm = rng.permutation(len(xy))
            cols = np.array([ASTRO_CMAP[x] for x in st[perm]])
            ax.scatter(xy[perm, 0], xy[perm, 1], c=cols, s=0.35, linewidths=0, rasterized=True, zorder=2)
        else:
            ax.scatter(xy[:, 0], xy[:, 1], c="#eeeeee", s=0.10, linewidths=0, rasterized=True, zorder=1)
            m = st == highlight_subtype
            ax.scatter(xy[m, 0], xy[m, 1], c=ASTRO_CMAP[highlight_subtype], s=0.45, linewidths=0, rasterized=True, zorder=2)

        plot_contours(ax, cnt, lw=0.55, color="k")
        ax.set_xlim(xmin - 500, xmax + 500)
        ax.set_ylim(ymax + 3200, ymin - 800)
        if MERFISH_SECTIONS[sec]["invert_x"]:
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.axis("off")
        if section_titles:
            ax.set_title(sec, fontsize=8.5, pad=2)
        if show_scalebar and i == 1:
            add_scalebar(ax, xmax - 10500, ymax + 2200, 10000.0, label="1 cm", lw=2.0, fontsize=8, text_dy=-400)

    if title:
        axes[0].text(0.55, 1.03, title, transform=axes[0].transAxes, fontsize=9.5, style="italic" if expr_by_sec is not None else "normal", ha="center", va="bottom")
    if panel_letter:
        axes[0].text(-0.14, 1.10, panel_letter, transform=axes[0].transAxes, fontsize=13, fontweight="bold", va="top")
    if show_cbar:
        pos = axes[0].get_position()
        cax = fig.add_axes([pos.x0 - 0.012, pos.y0 + 0.56 * pos.height, 0.008, 0.34 * pos.height])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="coolwarm"), cax=cax)
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=7, length=0)
        cb.outline.set_visible(False)


def main() -> None:
    data_dir, out_dir = get_dirs()
    genes = ["AQP1", "ADGRV1", "SLC6A11"]

    # Load final_filtered_adata_customCluster.h5ad (note: layers['log_count'] is z-scored, matching paper!)
    adata_fin = load_zenodo_astrocyte_data(
        data_dir,
        out_dir,
        which="final",
        genes=genes,
        load_spatial=True,
        load_log_count=True,
    )
    obs = adata_fin["obs"]
    sp_all = adata_fin["X_spatial"]
    lc_bug = adata_fin["log_count"]

    # Also load true log1p from astrocyte_subclustering.h5ad to quantify rank correlation vs z-scored layers['log_count']
    adata_sub = load_zenodo_astrocyte_data(
        data_dir,
        out_dir,
        which="subclustering",
        genes=genes,
        load_log_count=True,
    )
    keep_sub = adata_sub["obs"]["Astro_subtype"].astype(str).to_numpy() != "Astro_unk"
    lc_true = adata_sub["log_count"][keep_sub]

    samples = obs["samples"].astype(str).to_numpy()
    subtypes = np.array(["Ventricle_Astro" if x == "Vascular_Astro" else x for x in obs["Astro_subtype"].astype(str).to_numpy()])

    target_secs = ["#3, AP18", "#4, AP26", "#1, AP34"]
    xy_by_sec, st_by_sec, cnt_by_sec = {}, {}, {}
    expr_bug = {g: {} for g in genes}
    expr_true_corr = {}

    for sec in target_secs:
        loc_id = MERFISH_SECTIONS[sec]["local_id"]
        m = samples == loc_id
        xy_by_sec[sec] = transform_xy(sp_all[m], sec)
        st_by_sec[sec] = subtypes[m]
        cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
        for gi, g in enumerate(genes):
            expr_bug[g][sec] = lc_bug[m, gi]
            expr_true_corr[f"{sec}_{g}_r"] = float(np.corrcoef(lc_bug[m, gi], lc_true[m, gi])[0, 1])

    # Render Figure 3G-J composite layout matching published Figure 3 bottom half
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(16.5, 6.4), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(1, 3, width_ratios=[1.15, 2.05, 1.05], wspace=0.14, left=0.03, right=0.98, top=0.92, bottom=0.05)

    # Panel G: all 6 astrocyte subtypes (#3 AP18 & #1 AP34)
    plot_astro_section_pair(
        fig, gs_outer[0], ["#3, AP18", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        highlight_subtype=None, show_scalebar=True, section_titles=True, panel_letter="G",
    )

    # Middle column: Panel H (top: WM_Astro + AQP1) & Panel I (bottom: STR_Astro-2 + ADGRV1)
    gs_mid = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[1], wspace=0.14, hspace=0.18)
    plot_astro_section_pair(
        fig, gs_mid[0, 0], ["#3, AP18", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        highlight_subtype="WM_Astro", title="WM_Astro", panel_letter="H",
    )
    plot_astro_section_pair(
        fig, gs_mid[0, 1], ["#3, AP18", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        expr_by_sec=expr_bug["AQP1"], title="AQP1", show_cbar=True,
    )
    plot_astro_section_pair(
        fig, gs_mid[1, 0], ["#3, AP18", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        highlight_subtype="STR_Astro-2", title="STR_Astro-2", panel_letter="I",
    )
    plot_astro_section_pair(
        fig, gs_mid[1, 1], ["#3, AP18", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        expr_by_sec=expr_bug["ADGRV1"], title="ADGRV1", show_cbar=True,
    )

    # Right column: Panel J (top: GP-TH_Astro, bottom: SLC6A11 in #4 AP26 & #1 AP34!)
    gs_j = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[2], hspace=0.18)
    plot_astro_section_pair(
        fig, gs_j[0], ["#4, AP26", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        highlight_subtype="GP-TH_Astro", title="GP-TH_Astro", panel_letter="J",
    )
    plot_astro_section_pair(
        fig, gs_j[1], ["#4, AP26", "#1, AP34"], xy_by_sec, st_by_sec, cnt_by_sec,
        expr_by_sec=expr_bug["SLC6A11"], title="SLC6A11", show_cbar=True, show_scalebar=True,
    )

    fig.savefig(out_dir / "fig3ghij.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Quantitative enrichment metrics & figure-verifiable regional enrichment checks
    uniq_st = sorted(set(subtypes.tolist()))
    aqp1_by_st = {s: float(lc_bug[subtypes == s, 0].mean()) for s in uniq_st}
    adgrv1_by_st = {s: float(lc_bug[subtypes == s, 1].mean()) for s in uniq_st}
    slc6a11_by_st = {s: float(lc_bug[subtypes == s, 2].mean()) for s in uniq_st}
    metrics = {
        "fig3g_ap18_n_astrocytes": int(len(st_by_sec["#3, AP18"])),
        "fig3g_ap34_n_astrocytes": int(len(st_by_sec["#1, AP34"])),
        "fig3j_ap26_n_astrocytes": int(len(st_by_sec["#4, AP26"])),
        "fig3h_wm_astro_aqp1_mean_z": float(lc_bug[subtypes == "WM_Astro", 0].mean()),
        "fig3h_other_astro_aqp1_mean_z": float(lc_bug[subtypes != "WM_Astro", 0].mean()),
        "fig3i_str_astro2_adgrv1_mean_z": float(lc_bug[subtypes == "STR_Astro-2", 1].mean()),
        "fig3i_other_astro_adgrv1_mean_z": float(lc_bug[subtypes != "STR_Astro-2", 1].mean()),
        "fig3j_gpth_astro_slc6a11_mean_z": float(lc_bug[subtypes == "GP-TH_Astro", 2].mean()),
        "fig3j_other_astro_slc6a11_mean_z": float(lc_bug[subtypes != "GP-TH_Astro", 2].mean()),
        "fig3h_aqp1_top_subtype": max(aqp1_by_st, key=aqp1_by_st.get),
        "fig3i_adgrv1_top_subtype": max(adgrv1_by_st, key=adgrv1_by_st.get),
        "fig3j_slc6a11_top_subtype": max(slc6a11_by_st, key=slc6a11_by_st.get),
        "fig3h_aqp1_enriched_in_wm_astro": bool(lc_bug[subtypes == "WM_Astro", 0].mean() > lc_bug[subtypes != "WM_Astro", 0].mean()),
        "fig3i_adgrv1_enriched_in_str_astro2": bool(lc_bug[subtypes == "STR_Astro-2", 1].mean() > lc_bug[subtypes != "STR_Astro-2", 1].mean()),
        "fig3j_slc6a11_enriched_in_gpth_astro": bool(lc_bug[subtypes == "GP-TH_Astro", 2].mean() > lc_bug[subtypes != "GP-TH_Astro", 2].mean()),
        "log_count_zscore_vs_true_log1p_corr": expr_true_corr,
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
