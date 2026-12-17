#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 3D-F: Astrocyte UMAP + 5 marker overlays, 46-gene astrocyte subtype
DEG heatmap, and 6-section + ALL astrocyte subtype stacked barplot.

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
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

from _track2_common import (
    ASTRO_CMAP,
    FOUR_ZENODO_ORDER,
    MERFISH_SECTIONS,
    SIX_SECTION_ORDER,
    get_dirs,
    get_seed,
    load_merfish_gene_matrix,
    load_merfish_obs_spatial,
    load_zenodo_astrocyte_data,
    write_metrics,
)

# Exact 46 genes left-to-right in published Figure 3E
FIG3E_GENES = [
    "TNC", "CPAMD8", "AQP1", "SLC24A4", "ADAMTS9", "CHI3L1", "SDS",
    "VAX1", "CXCL14", "GFRA1", "ADGRV1", "COL5A3", "WIF1", "GLI3",
    "SLC1A3", "SPARCL1", "ADAMTS17", "OAF", "CADM1", "TMEM132C", "NTM",
    "SLC6A11", "PSD2", "MCC", "PLPP3", "SYTL4", "PTCH1", "TOGARAM2",
    "AEBP1", "ABI3BP", "EMP1", "SERPINA3", "LYPD1", "CD44", "SORBS1",
    "PARD3", "DOCK8", "C3", "RBM47", "BLNK", "TBXAS1", "NPL", "CTSH",
    "APOE", "CST3", "AQP4",
]

ASTRO_ROWS_3E = ["ImAstro", "Ventricle_Astro", "GP-TH_Astro", "STR_Astro-2", "STR_Astro-1", "WM_Astro"]
ASTRO_BAR_ORDER_3F = ["STR_Astro-1", "STR_Astro-2", "WM_Astro", "GP-TH_Astro", "ImAstro", "Ventricle_Astro"]
UMAP_MARKERS_3D = ["AQP4", "AQP1", "SLC6A11", "CHI3L1", "ADGRV1"]


def rename_astro_label(s: str) -> str:
    return "Ventricle_Astro" if s == "Vascular_Astro" else s


def classify_new_section_astrocytes(
    data_dir: Path,
    sec_label: str,
    genes_123: list[str],
    med_volm_ref: float,
    tsum_ref: float,
    mu_ref: np.ndarray,
    sd_ref: np.ndarray,
    pca: PCA,
    knn: KNeighborsClassifier,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply author astrocyte QC + global reference normalization + PCA-kNN projection."""
    obs, _ = load_merfish_obs_spatial(data_dir, sec_label, use_zenodo_xy_if_available=False)
    keep_ast = obs["Subclass"].astype(str).to_numpy() == "Astrocyte"
    ridx = np.nonzero(keep_ast)[0]
    raw_123 = load_merfish_gene_matrix(data_dir, sec_label, genes_123, row_indices=ridx, use_raw=True)
    vol = obs["volm"].to_numpy(dtype=np.float64)[ridx]
    tc = raw_123.sum(axis=1)
    qc = (
        (vol > np.percentile(vol, 2))
        & (vol < np.percentile(vol, 98))
        & (tc > np.percentile(tc, 2))
        & (tc < np.percentile(tc, 98))
        & (tc >= np.percentile(tc / vol, 20) * vol + np.percentile(tc, 2))
    )
    raw_q = raw_123[qc]
    vol_q = vol[qc]
    # Volume-normalize using reference median volume, normalize total to reference target_sum, log1p
    Xv = raw_q / vol_q[:, None] * med_volm_ref
    rs = Xv.sum(axis=1)
    Xlog = np.log1p(Xv / np.where(rs > 0, rs, 1.0)[:, None] * tsum_ref)
    # Global reference z-score (preserves true regional composition across anterior vs posterior!)
    Xz = np.clip((Xlog - mu_ref) / sd_ref, -10.0, 10.0)
    Z = pca.transform(Xz)
    preds = knn.predict(Z)
    return ridx[qc], preds


def main() -> None:
    data_dir, out_dir = get_dirs()
    seed = get_seed()

    # Load Zenodo final_filtered_adata_customCluster.h5ad (289,805 x 123)
    adata_fin = load_zenodo_astrocyte_data(
        data_dir,
        out_dir,
        which="final",
        load_umap=True,
        load_x_zscore=True,
        load_log_count=True,
        load_x_raw=True,
    )
    obs = adata_fin["obs"]
    genes_123 = adata_fin["var_names"]
    gmap = {g: i for i, g in enumerate(genes_123)}
    umap = adata_fin["X_umap"]
    X_z = adata_fin["X"]
    X_lc_bug = adata_fin["log_count"]
    X_raw_fin = adata_fin["X_raw"]

    # Also check true log1p in astrocyte_subclustering.h5ad for audit
    adata_sub = load_zenodo_astrocyte_data(
        data_dir,
        out_dir,
        which="subclustering",
        genes=FIG3E_GENES,
        load_log_count=True,
    )
    sub_obs = adata_sub["obs"]
    keep_sub = sub_obs["Astro_subtype"].astype(str).to_numpy() != "Astro_unk"
    true_log_3e = adata_sub["log_count"][keep_sub]
    sub_labels = np.array([rename_astro_label(x) for x in sub_obs["Astro_subtype"].astype(str).to_numpy()[keep_sub]])

    # Rename Vascular_Astro -> Ventricle_Astro for published Figure 3D-F labels
    subtypes_raw = obs["Astro_subtype"].astype(str).to_numpy()
    subtypes = np.array([rename_astro_label(x) for x in subtypes_raw])
    samples = obs["samples"].astype(str).to_numpy()

    # Verify layers['log_count'] overwrite bug quantitatively
    lc_vs_x_max_diff = float(np.max(np.abs(X_lc_bug - X_z)))
    lc_min_val = float(np.min(X_lc_bug))
    true_log_min_val = float(np.min(true_log_3e))

    # --- Panel 3E matrix (author notebook Cell 37 + Cell 48) ---
    idx_3e = np.array([gmap[g] for g in FIG3E_GENES], dtype=np.int64)
    # Author used layers['log_count'] of final_filtered_adata (which was overwritten by z-scores), then z-scored again
    M_raw_3e = X_lc_bug[:, idx_3e]
    mu_3e = M_raw_3e.mean(axis=0, keepdims=True)
    sd_3e = M_raw_3e.std(axis=0, keepdims=True)
    sd_3e = np.where(sd_3e < 1e-9, np.inf, sd_3e)
    Mz_3e = (M_raw_3e - mu_3e) / sd_3e

    hmat_3e = np.zeros((len(ASTRO_ROWS_3E), len(FIG3E_GENES)), dtype=np.float64)
    for r_i, st in enumerate(ASTRO_ROWS_3E):
        hmat_3e[r_i] = Mz_3e[subtypes == st].mean(axis=0)

    # Also compute true-log1p z-score matrix for comparison
    mu_t = true_log_3e.mean(axis=0, keepdims=True)
    sd_t = np.where(true_log_3e.std(axis=0, keepdims=True) < 1e-9, np.inf, true_log_3e.std(axis=0, keepdims=True))
    Mz_t = (true_log_3e - mu_t) / sd_t
    hmat_3e_true = np.zeros_like(hmat_3e)
    for r_i, st in enumerate(ASTRO_ROWS_3E):
        hmat_3e_true[r_i] = Mz_t[sub_labels == st].mean(axis=0)
    corr_bug_vs_true_3e = float(np.corrcoef(hmat_3e.ravel(), hmat_3e_true.ravel())[0, 1])

    # --- Panel 3F: 4 Zenodo sections + 2 projected 2026 sections (#1 AP18, #3 AP34) ---
    vol_ref = obs["volm"].to_numpy(dtype=np.float64)
    med_volm_ref = float(np.median(vol_ref))
    Xv_ref = X_raw_fin / vol_ref[:, None] * med_volm_ref
    rs_ref = Xv_ref.sum(axis=1)
    tsum_ref = float(np.median(rs_ref))
    Xlog_ref = np.log1p(Xv_ref / np.where(rs_ref > 0, rs_ref, 1.0)[:, None] * tsum_ref)
    mu_ref = Xlog_ref.mean(axis=0, keepdims=True)
    sd_ref = np.where(Xlog_ref.std(axis=0, keepdims=True) > 1e-9, Xlog_ref.std(axis=0, keepdims=True), 1.0)
    Xz_ref = np.clip((Xlog_ref - mu_ref) / sd_ref, -10.0, 10.0)

    pca = PCA(n_components=15, svd_solver="full").fit(Xz_ref)
    Z_ref = pca.transform(Xz_ref)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(len(Z_ref), size=min(80000, len(Z_ref)), replace=False)
    knn = KNeighborsClassifier(n_neighbors=15, metric="cosine", n_jobs=1).fit(Z_ref[fit_idx], subtypes[fit_idx])

    local_to_sec = {MERFISH_SECTIONS[s]["local_id"]: s for s in FOUR_ZENODO_ORDER}
    counts_by_sec = {}
    for loc_id, sec in local_to_sec.items():
        m = samples == loc_id
        vc = pd.Series(subtypes[m]).value_counts()
        counts_by_sec[sec] = {c: int(vc.get(c, 0)) for c in ASTRO_BAR_ORDER_3F}

    for new_sec in ("#1, AP18", "#3, AP34"):
        _, preds = classify_new_section_astrocytes(
            data_dir, new_sec, genes_123, med_volm_ref, tsum_ref, mu_ref, sd_ref, pca, knn
        )
        vc = pd.Series(preds).value_counts()
        counts_by_sec[new_sec] = {c: int(vc.get(c, 0)) for c in ASTRO_BAR_ORDER_3F}

    pct_3f = {}
    tot_all = {c: sum(counts_by_sec[s][c] for s in SIX_SECTION_ORDER) for c in ASTRO_BAR_ORDER_3F}
    sum_all = sum(tot_all.values())
    pct_3f["ALL"] = {c: 100.0 * tot_all[c] / sum_all for c in ASTRO_BAR_ORDER_3F}
    for s in SIX_SECTION_ORDER:
        tot_s = sum(counts_by_sec[s].values())
        pct_3f[s] = {c: 100.0 * counts_by_sec[s][c] / tot_s for c in ASTRO_BAR_ORDER_3F}

    # Exact 4-section archived-only proportions (Zenodo final_filtered_adata_customCluster.h5ad)
    tot_4sec = {c: sum(counts_by_sec[s][c] for s in FOUR_ZENODO_ORDER) for c in ASTRO_BAR_ORDER_3F}
    sum_4sec = sum(tot_4sec.values())
    pct_3f_4sec_all = {c: 100.0 * tot_4sec[c] / sum_4sec for c in ASTRO_BAR_ORDER_3F}

    # -----------------------------------------------------------------------
    # Render composite 300-DPI figure matching published Figures 3D, 3E, 3F
    # -----------------------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig = plt.figure(figsize=(16.5, 5.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.85, 0.85], wspace=0.22, left=0.03, right=0.98, top=0.92, bottom=0.18)

    # --- Panel D: Main Astrocyte UMAP + 5 marker UMAPs ---
    gs_d = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs[0], wspace=0.04, hspace=0.04)
    ax_um = fig.add_subplot(gs_d[1:, :2])
    ax_m_top = [fig.add_subplot(gs_d[0, i]) for i in range(3)]
    ax_m_right = [fig.add_subplot(gs_d[1, 2]), fig.add_subplot(gs_d[2, 2])]

    # Shuffle point order deterministically for unbiased visual mixing
    perm = rng.permutation(len(umap))
    u_shuf = umap[perm]
    col_map_arr = np.array([ASTRO_CMAP[x] for x in subtypes[perm]])
    ax_um.scatter(u_shuf[:, 0], u_shuf[:, 1], c=col_map_arr, s=0.12, linewidths=0, alpha=0.85, rasterized=True)
    ax_um.set_xticks([])
    ax_um.set_yticks([])
    for sp in ax_um.spines.values():
        sp.set_visible(False)
    # Small UMAP1/UMAP2 axis arrows at bottom-left
    ux0, ux1 = umap[:, 0].min(), umap[:, 0].max()
    uy0, uy1 = umap[:, 1].min(), umap[:, 1].max()
    ax_um.annotate("", xy=(ux0 + 0.22 * (ux1 - ux0), uy0), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="->", lw=1.0, color="k"))
    ax_um.annotate("", xy=(ux0, uy0 + 0.22 * (uy1 - uy0)), xytext=(ux0, uy0), arrowprops=dict(arrowstyle="->", lw=1.0, color="k"))
    ax_um.text(ux0 + 0.11 * (ux1 - ux0), uy0 - 0.06 * (uy1 - uy0), "UMAP1", ha="center", va="top", fontsize=7)
    ax_um.text(ux0 - 0.05 * (ux1 - ux0), uy0 + 0.11 * (uy1 - uy0), "UMAP2", ha="right", va="center", rotation=90, fontsize=7)

    # Marker overlays (AQP4, AQP1, SLC6A11 on top; CHI3L1, ADGRV1 on right)
    sub_idx = perm[::3]  # 96k cells for crisp fast UMAP overlays
    for ax_m, gn in zip(ax_m_top + ax_m_right, UMAP_MARKERS_3D):
        expr = X_z[sub_idx, gmap[gn]]
        lo, hi = np.percentile(expr, [1, 99])
        ax_m.scatter(
            umap[sub_idx, 0], umap[sub_idx, 1], c=expr, cmap="coolwarm",
            vmin=lo, vmax=hi, s=0.08, linewidths=0, rasterized=True,
        )
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        ax_m.text(0.04, 0.94, gn, transform=ax_m.transAxes, fontsize=7.5, style="italic", va="top", ha="left")
        for sp in ax_m.spines.values():
            sp.set_edgecolor("k")
            sp.set_linewidth(0.7)

    leg_order_3d = ["ImAstro", "STR_Astro-2", "Ventricle_Astro", "STR_Astro-1", "GP-TH_Astro", "WM_Astro"]
    leg_d = [patches.Patch(color=ASTRO_CMAP[k], label=k) for k in leg_order_3d]
    ax_um.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.75, -0.05), ncol=2, frameon=False, fontsize=7.5, handlelength=0.9)
    ax_m_top[0].text(-0.28, 1.08, "D", transform=ax_m_top[0].transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Panel E: 46-gene transposed heatmap ---
    gs_e = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], height_ratios=[0.08, 1.0], width_ratios=[0.05, 1.0], wspace=0.02, hspace=0.14)
    ax_ecb = fig.add_subplot(gs_e[0, 1])
    ax_eside = fig.add_subplot(gs_e[1, 0])
    ax_e = fig.add_subplot(gs_e[1, 1])

    im_e = ax_e.imshow(hmat_3e, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
    for r_i in range(1, len(ASTRO_ROWS_3E)):
        ax_e.axhline(r_i - 0.5, color="k", lw=0.7)
    ax_e.set_xticks(np.arange(len(FIG3E_GENES)))
    ax_e.set_xticklabels(FIG3E_GENES, rotation=90, fontsize=6.5, style="italic")
    ax_e.set_yticks([])
    for sp in ax_e.spines.values():
        sp.set_visible(False)

    # Left subtype color strip
    side_rgb = np.array([matplotlib.colors.to_rgb(ASTRO_CMAP[k]) for k in ASTRO_ROWS_3E])[:, None, :]
    ax_eside.imshow(side_rgb, aspect="auto", interpolation="nearest")
    for r_i in range(1, len(ASTRO_ROWS_3E)):
        ax_eside.axhline(r_i - 0.5, color="k", lw=0.7)
    ax_eside.set_xticks([])
    ax_eside.set_yticks([])
    ax_eside.set_ylabel("Astrocyte subtypes", fontsize=9, labelpad=4)
    for sp in ax_eside.spines.values():
        sp.set_visible(False)

    # Centered horizontal colorbar above heatmap
    pos_cb = ax_ecb.get_position()
    ax_ecb.set_position([pos_cb.x0 + 0.30 * pos_cb.width, pos_cb.y0, 0.40 * pos_cb.width, pos_cb.height * 0.65])
    cb_e = fig.colorbar(im_e, cax=ax_ecb, orientation="horizontal")
    cb_e.set_ticks([-1.0, 0.0, 1.0])
    cb_e.set_ticklabels(["-1", "0", "1"])
    cb_e.ax.tick_params(labelsize=7.5)
    ax_ecb.set_title("z-scored expression", fontsize=8.5, pad=3)
    ax_eside.text(-1.2, 1.16, "E", transform=ax_eside.transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Panel F: Stacked barplot ---
    ax_f = fig.add_subplot(gs[2])
    bar_cols = ["ALL"] + SIX_SECTION_ORDER
    x_pos = np.arange(len(bar_cols))
    bot = np.zeros(len(bar_cols))
    for st in ASTRO_BAR_ORDER_3F:
        vals = np.array([pct_3f[c][st] for c in bar_cols])
        ax_f.bar(x_pos, vals, width=0.96, bottom=bot, color=ASTRO_CMAP[st], edgecolor="none", label=st)
        bot += vals
    ax_f.set_xticks(x_pos)
    ax_f.set_xticklabels(bar_cols, rotation=90, fontsize=7.5)
    ax_f.set_ylim(0, 103)
    ax_f.set_ylabel("Percent (%)", fontsize=8.5)
    ax_f.set_title("Astrocyte subtypes", fontsize=9.5, pad=62)
    ax_f.spines[["top", "right"]].set_visible(False)
    hf, lf = ax_f.get_legend_handles_labels()
    ax_f.legend(hf[::-1], lf[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=7, handlelength=1.0, labelspacing=0.16)
    ax_f.text(-0.32, 1.30, "F", transform=ax_f.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig3def.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "fig3d_n_astrocytes_zenodo": int(len(obs)),
        "fig3d_n_genes_zenodo": len(genes_123),
        "fig3d_n_subtypes": len(ASTRO_ROWS_3E),
        "fig3d_zenodo_log_count_vs_x_max_abs_diff": lc_vs_x_max_diff,
        "fig3d_zenodo_log_count_min": lc_min_val,
        "fig3d_subclustering_true_log_count_min": true_log_min_val,
        "fig3e_n_genes": len(FIG3E_GENES),
        "fig3e_bug_vs_true_log1p_corr": corr_bug_vs_true_3e,
        "fig3e_subtype_top_marker_zscore": {
            "WM_Astro_AQP1": float(hmat_3e[ASTRO_ROWS_3E.index("WM_Astro"), FIG3E_GENES.index("AQP1")]),
            "STR_Astro-1_CHI3L1": float(hmat_3e[ASTRO_ROWS_3E.index("STR_Astro-1"), FIG3E_GENES.index("CHI3L1")]),
            "STR_Astro-2_ADGRV1": float(hmat_3e[ASTRO_ROWS_3E.index("STR_Astro-2"), FIG3E_GENES.index("ADGRV1")]),
            "GP-TH_Astro_SLC6A11": float(hmat_3e[ASTRO_ROWS_3E.index("GP-TH_Astro"), FIG3E_GENES.index("SLC6A11")]),
            "Ventricle_Astro_ABI3BP": float(hmat_3e[ASTRO_ROWS_3E.index("Ventricle_Astro"), FIG3E_GENES.index("ABI3BP")]),
            "ImAstro_DOCK8": float(hmat_3e[ASTRO_ROWS_3E.index("ImAstro"), FIG3E_GENES.index("DOCK8")]),
        },
        "fig3e_colorbar_clamped_zscore": {
            "WM_Astro_AQP1": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("WM_Astro"), FIG3E_GENES.index("AQP1")], -1.0, 1.0)),
            "STR_Astro-1_CHI3L1": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("STR_Astro-1"), FIG3E_GENES.index("CHI3L1")], -1.0, 1.0)),
            "STR_Astro-2_ADGRV1": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("STR_Astro-2"), FIG3E_GENES.index("ADGRV1")], -1.0, 1.0)),
            "GP-TH_Astro_SLC6A11": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("GP-TH_Astro"), FIG3E_GENES.index("SLC6A11")], -1.0, 1.0)),
            "Ventricle_Astro_ABI3BP": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("Ventricle_Astro"), FIG3E_GENES.index("ABI3BP")], -1.0, 1.0)),
            "ImAstro_DOCK8": float(np.clip(hmat_3e[ASTRO_ROWS_3E.index("ImAstro"), FIG3E_GENES.index("DOCK8")], -1.0, 1.0)),
        },
        "fig3e_marker_peak_subtype": {
            g: ASTRO_ROWS_3E[int(np.argmax(hmat_3e[:, FIG3E_GENES.index(g)]))]
            for g in ["AQP1", "CHI3L1", "ADGRV1", "SLC6A11", "ABI3BP", "DOCK8"]
        },
        "fig3f_pct_by_section": pct_3f,
        "fig3f_4sec_archived_all_pct": pct_3f_4sec_all,
        "fig3f_counts_by_section": counts_by_sec,
        "fig3f_all_str_astro1_pct": pct_3f["ALL"]["STR_Astro-1"],
        "fig3f_all_str_astro2_pct": pct_3f["ALL"]["STR_Astro-2"],
        "fig3f_all_wm_astro_pct": pct_3f["ALL"]["WM_Astro"],
        "fig3f_all_gpth_astro_pct": pct_3f["ALL"]["GP-TH_Astro"],
        "fig3f_all_imastro_pct": pct_3f["ALL"]["ImAstro"],
        "fig3f_all_ventricle_astro_pct": pct_3f["ALL"]["Ventricle_Astro"],
        "fig3f_ap19_ventricle_astro_pct": pct_3f["#4, AP19"]["Ventricle_Astro"],
        "fig3f_ap34d1_gpth_astro_pct": pct_3f["#1, AP34"]["GP-TH_Astro"],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
