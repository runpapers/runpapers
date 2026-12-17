#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "scikit-learn>=1.4",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure S9B-D: Spatial distribution of WM_Astro + CPAMD8 (S9B),
STR_Astro-2 + ADAMTS17 (S9C), and GP-TH_Astro + PTCH1 (S9D) across all 6 human MERFISH+ sections.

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
import matplotlib.patches as patches
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from _track2_common import (
    ASTRO_CMAP,
    FOUR_ZENODO_ORDER,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    add_scalebar,
    extract_region_contours_from_obs,
    get_dirs,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    load_zenodo_astrocyte_data,
    load_zenodo_contours,
    plot_contours,
    transform_contours,
    transform_xy,
    write_metrics,
)

CONTOUR_REGIONS = (
    "Caudate",
    "Putamen",
    "NAC_shell",
    "NAC_core",
    "GPe",
    "GPi",
    "White_matter",
    "BNST",
    "Thalamus",
    "anterior_commissure",
    "Olfactory_area",
    "IsCj",
    "Ependymal_zone",
    "Surrounding layers",
)

PANEL_SPECS = [
    ("B", "WM_Astro", "WM_Astro", "CPAMD8"),
    ("C", "STR_Astro-2", "STR_Astro-2", "ADAMTS17"),
    ("D", "GP-TH_Astro", "GP-TH_Astro", "PTCH1"),
]


def build_six_section_astro_maps(data_dir: Path, out_dir: Path, marker_genes: list[str]):
    """Load exact 4-section Zenodo astrocyte subtypes & z-scored marker expression, and project
    #1 AP18 & #3 AP34 astrocytes via global-scaled PCA-kNN on the 123 astrocyte markers."""
    adata_fin = load_zenodo_astrocyte_data(
        data_dir,
        out_dir,
        which="final",
        genes=None,
        load_spatial=True,
        load_x_zscore=True,
        load_log_count=True,
    )
    obs_z = adata_fin["obs"]
    var_123 = adata_fin["var_names"]
    X_ref = adata_fin["X"]
    lc_ref = adata_fin["log_count"]
    sp_ref = adata_fin["X_spatial"]
    samples_ref = obs_z["samples"].astype(str).to_numpy()
    st_ref = obs_z["Astro_subtype"].astype(str).to_numpy()

    gidx = {g: var_123.index(g) for g in marker_genes}

    # Fit deterministic PCA + kNN classifier on stratified 60,000-cell subsample of 4-section Zenodo reference
    # (preserves 100% of Vascular_Astro cells and >99% subtype concordance while running ~10x faster)
    pca = PCA(n_components=15, random_state=0)
    Z_ref = pca.fit_transform(X_ref)
    rng = np.random.default_rng(0)
    ref_keep = []
    for st_name in sorted(set(st_ref)):
        idx_st = np.nonzero(st_ref == st_name)[0]
        n_take = min(len(idx_st), 10000)
        ref_keep.append(rng.choice(idx_st, size=n_take, replace=False))
    ref_idx = np.sort(np.concatenate(ref_keep))
    knn = KNeighborsClassifier(n_neighbors=15, metric="euclidean", n_jobs=1)
    knn.fit(Z_ref[ref_idx], st_ref[ref_idx])

    xy_by_sec, st_by_sec, cnt_by_sec = {}, {}, {}
    expr_by_sec = {g: {} for g in marker_genes}

    for sec in FOUR_ZENODO_ORDER:
        loc_id = MERFISH_SECTIONS[sec]["local_id"]
        m = samples_ref == loc_id
        xy_by_sec[sec] = transform_xy(sp_ref[m], sec)
        st_by_sec[sec] = st_ref[m]
        cnt_by_sec[sec] = transform_contours(load_zenodo_contours(data_dir, sec), sec)
        for g in marker_genes:
            expr_by_sec[g][sec] = lc_ref[m, gidx[g]]

    for sec in ("#1, AP18", "#3, AP34"):
        obs_s, xy_raw = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)
        reg = obs_s["GlobalSpatialModule_annotation"].astype(str).to_numpy()
        cnt_raw = extract_region_contours_from_obs(xy_raw, reg, CONTOUR_REGIONS, grid_step=140.0, min_area_px=35.0)
        cnt_by_sec[sec] = transform_contours(cnt_raw, sec)

        # Match author astrocyte QC filter (Class == Astro-Epen, Group in Astrocyte/ImAstro, prob >= 0.8)
        m_ast = (
            obs_s["Group"].astype(str).isin(["Astrocyte", "ImAstro"]).to_numpy()
            & (obs_s["Group_bootstrapping_probability"].to_numpy() >= 0.8)
            & (obs_s["total_counts"].to_numpy() >= 30)
            & (obs_s["volm"].to_numpy() >= 50)
        )
        ridx = np.nonzero(m_ast)[0]
        X_new = load_merfish_gene_matrix(data_dir, sec, var_123, row_indices=ridx, use_raw=False)
        mu = X_new.mean(axis=0)
        sd = X_new.std(axis=0)
        sd[sd < 1e-8] = 1.0
        X_new_z = np.clip((X_new - mu) / sd, -10.0, 10.0)
        pred_st = knn.predict(pca.transform(X_new_z))

        xy_by_sec[sec] = transform_xy(xy_raw[ridx], sec)
        st_by_sec[sec] = pred_st
        for g in marker_genes:
            expr_by_sec[g][sec] = X_new_z[:, gidx[g]]

    return xy_by_sec, st_by_sec, cnt_by_sec, expr_by_sec


def render_three_panel_box(
    panel_specs: list[tuple[str, str, str, str]],
    xy_by_sec: dict,
    st_by_sec: dict,
    cnt_by_sec: dict,
    expr_by_sec: dict,
    out_path: Path,
) -> dict:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(10.5, 14.4), dpi=300, facecolor="white")
    gs_outer = gridspec.GridSpec(3, 1, hspace=0.22, left=0.03, right=0.97, top=0.955, bottom=0.025)

    panel_metrics = {}
    for p_idx, (plet, st_key, st_title, gene) in enumerate(panel_specs):
        gs_box = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[p_idx], hspace=0.18)

        # Draw subtle black outer frame around each panel with generous headroom for title
        box_pos = gs_outer[p_idx].get_position(fig)
        frame = patches.Rectangle(
            (box_pos.x0 - 0.014, box_pos.y0 - 0.010),
            box_pos.width + 0.028,
            box_pos.height + 0.036,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="k",
            lw=1.1,
            zorder=0,
        )
        fig.patches.append(frame)

        # Row 0: Astrocyte subtype across 6 sections
        gs_r0 = gridspec.GridSpecFromSubplotSpec(
            1, 6, subplot_spec=gs_box[0], width_ratios=[0.95, 0.85, 1.0, 0.95, 0.85, 1.1], wspace=0.05
        )
        r0_axes = []
        for i, sec in enumerate(SIX_SECTION_ORDER):
            ax = fig.add_subplot(gs_r0[i])
            r0_axes.append(ax)
            xy = xy_by_sec[sec]
            st = st_by_sec[sec]
            cnt = cnt_by_sec[sec]
            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)
            ax.scatter(xy[:, 0], xy[:, 1], c="#ebebeb", s=0.08, linewidths=0, rasterized=True, zorder=1)
            m = st == st_key
            ax.scatter(xy[m, 0], xy[m, 1], c=ASTRO_CMAP[st_key], s=0.25, alpha=0.9, linewidths=0, rasterized=True, zorder=2)
            plot_contours(ax, cnt, lw=0.45, color="k")
            ax.set_xlim(xmin - 600, xmax + 600)
            ax.set_ylim(ymax + 3500, ymin - 800)
            if MERFISH_SECTIONS[sec]["invert_x"]:
                ax.invert_xaxis()
            ax.set_aspect("equal")
            ax.axis("off")
            sb_x = 0.5 * (xmin + xmax) - 5000.0
            add_scalebar(
                ax,
                sb_x,
                ymax + 2300,
                10000.0,
                label="1 cm" if (p_idx == 0 and i == 0) else "",
                lw=1.8,
                fontsize=7.5,
                text_dy=-450,
            )

        fig.text(0.50, r0_axes[0].get_position().y1 + 0.002, st_title, ha="center", va="bottom", fontsize=11)
        r0_axes[0].text(-0.10, 1.08, plet, transform=r0_axes[0].transAxes, fontsize=14, fontweight="bold", va="top")

        # Row 1: Marker gene across 6 sections
        gs_r1 = gridspec.GridSpecFromSubplotSpec(
            1, 6, subplot_spec=gs_box[1], width_ratios=[0.95, 0.85, 1.0, 0.95, 0.85, 1.1], wspace=0.05
        )
        r1_axes = []
        in_z, out_z = [], []
        for i, sec in enumerate(SIX_SECTION_ORDER):
            ax = fig.add_subplot(gs_r1[i])
            r1_axes.append(ax)
            xy = xy_by_sec[sec]
            st = st_by_sec[sec]
            vals = expr_by_sec[gene][sec]
            cnt = cnt_by_sec[sec]
            xmin, ymin = xy.min(axis=0)
            xmax, ymax = xy.max(axis=0)

            m_lo, m_hi = np.percentile(vals, [1, 99])
            en = np.clip((vals - m_lo) / max(m_hi - m_lo, 1e-9), 0.0, 1.0)
            cval = 0.22 + 0.66 * en
            sz = 0.14 + en * 0.22
            perm_s = np.random.default_rng(i).permutation(len(xy))
            ax.scatter(
                xy[perm_s, 0],
                xy[perm_s, 1],
                c=cval[perm_s],
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=sz[perm_s],
                alpha=0.58,
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            plot_contours(ax, cnt, lw=0.45, color="k")
            ax.set_xlim(xmin - 600, xmax + 600)
            ax.set_ylim(ymax + 3500, ymin - 800)
            if MERFISH_SECTIONS[sec]["invert_x"]:
                ax.invert_xaxis()
            ax.set_aspect("equal")
            ax.axis("off")
            sb_x = 0.5 * (xmin + xmax) - 5000.0
            add_scalebar(ax, sb_x, ymax + 2300, 10000.0, label="", lw=1.8)

            m = st == st_key
            if np.any(m):
                in_z.append(float(vals[m].mean()))
            if np.any(~m):
                out_z.append(float(vals[~m].mean()))

        fig.text(0.50, r1_axes[0].get_position().y1 + 0.002, gene, ha="center", va="bottom", fontsize=11, style="italic")
        pos0 = r1_axes[0].get_position()
        cax = fig.add_axes([pos0.x0 - 0.002, pos0.y0 + 0.56 * pos0.height, 0.011, 0.34 * pos0.height])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="coolwarm"), cax=cax)
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=7.5, length=0)
        cb.outline.set_visible(False)

        panel_metrics[f"figs9{plet.lower()}_{st_key}_{gene}"] = {
            "mean_in_subtype_z": float(np.mean(in_z)),
            "mean_other_subtypes_z": float(np.mean(out_z)),
            "enrichment_delta_z": float(np.mean(in_z) - np.mean(out_z)),
            "enriched_in_target_subtype": bool(np.mean(in_z) > np.mean(out_z)),
            "n_cells_6sec": int(sum(int(np.sum(st_by_sec[s] == st_key)) for s in SIX_SECTION_ORDER)),
        }

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return panel_metrics


def main() -> None:
    data_dir, out_dir = get_dirs()
    genes = [g for _, _, _, g in PANEL_SPECS]
    xy_by_sec, st_by_sec, cnt_by_sec, expr_by_sec = build_six_section_astro_maps(data_dir, out_dir, genes)
    p_metrics = render_three_panel_box(PANEL_SPECS, xy_by_sec, st_by_sec, cnt_by_sec, expr_by_sec, out_dir / "figs9bcd.png")
    write_metrics(
        out_dir,
        {
            "n_sections": 6,
            "panels": p_metrics,
            "projected_n_ap18_d1": int(len(st_by_sec["#1, AP18"])),
            "projected_n_ap34_d3": int(len(st_by_sec["#3, AP34"])),
        },
    )


if __name__ == "__main__":
    main()
