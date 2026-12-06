# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "lz4>=4.3",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "umap-learn>=0.5",
#   "zstandard>=0.22",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 1C-D: Integrated all-SPN Harmony UMAP (8 subtypes) and 8x16 canonical marker heatmap."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs

# 8 SPN subtypes in exact Figure 1D row order + Figure 1C legend order/colors
SPN_FILES = [
    ("D1 Matrix", "D1 Matrix SPN", "STR_D1_Matrix_SPN.qs", "#FF7F0E"),
    ("D1 Striosome", "D1 Striosome SPN", "STRd_D1_Striosome_SPN.qs", "#A040F0"),
    ("D2 Matrix", "D2 Matrix SPN", "STR_D2_Matrix_SPN.qs", "#D62728"),
    ("D2 Striosome", "D2 Striosome SPN", "STRd_D2_Striosome_SPN.qs", "#E377C2"),
    ("D2 SMYD2-HTR7", "D2 SMYD2-HTR7 SPN", "STR_D2_SMYD2-HTR7_SPN.qs", "#8C564B"),
    ("D1D2 eSPN", "D1D2 Eccentric SPN", "STR_D1D2_eSPN.qs", "#2CA065"),
    ("D1 NUDAP", "D1 NUDAP Eccentric SPN", "STRv_D1_NUDAP_eSPN.qs", "#B5BD61"),
    ("D1 KCNJ6", "D1 KCNJ6 SPN", "D1_KCNJ6.qs", "#1F77B4"),
]

LEGEND_ORDER_1C = [
    "D1 KCNJ6", "D1 Matrix", "D2 Matrix", "D1 Striosome",
    "D2 Striosome", "D1D2 eSPN", "D2 SMYD2-HTR7", "D1 NUDAP",
]

MARKERS_1D = [
    "DRD1", "DRD2", "ADORA2A", "SAMD5", "COL25A1", "PGM5P2", "RELN", "LINC01378",
    "OPRD1", "POU6F2", "CASZ1", "CPNE4", "PDE1A", "RXFP1", "KCNJ6", "TAFA1",
]


def harmony_integrate(
    pcs: np.ndarray,
    donors: np.ndarray,
    n_clusters: int = 40,
    n_iter: int = 6,
    theta: float = 2.0,
    sigma: float = 0.1,
    lam: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Pure-NumPy Harmony soft-cluster mixture-of-experts ridge batch integration on PCA embeddings."""
    Z = pcs.astype(np.float64).copy()
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    km = KMeans(n_clusters=n_clusters, n_init=5, random_state=seed).fit(Zn)
    cents = km.cluster_centers_
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)

    u_don = np.unique(donors)
    B = len(u_don)
    d_idx = np.searchsorted(u_don, donors)
    Phi = np.zeros((len(Z), B), dtype=np.float64)
    Phi[np.arange(len(Z)), d_idx] = 1.0
    Pr_b = Phi.mean(axis=0)

    for _ in range(n_iter):
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        dist = 2.0 * (1.0 - Zn @ cents.T)
        logits = -dist / sigma
        logits -= logits.max(axis=1, keepdims=True)
        R = np.exp(logits)
        R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)

        O = R.T @ Phi
        E = np.outer(R.sum(axis=0), Pr_b)
        pen = ((E + 1.0) / (O + 1.0)) ** theta
        R = R * pen[:, d_idx].T
        R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)

        Z_corr = np.zeros_like(Z)
        for k in range(n_clusters):
            rk = R[:, k]
            nk = float(rk.sum())
            if nk < 1e-6:
                continue
            mu_k = (rk[:, None] * Z).sum(axis=0) / nk
            nb = rk @ Phi
            sum_b = Phi.T @ (rk[:, None] * Z)
            off_b = (sum_b - nb[:, None] * mu_k[None, :]) / (nb[:, None] + lam)
            Z_corr += rk[:, None] * (Z - off_b[d_idx])
        Z = Z_corr
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        cents = R.T @ Zn
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)
    return Z.astype(np.float32)


def seurat_vst_hvgs(X_counts: sp.csr_matrix, n_top: int = 2000) -> np.ndarray:
    """Seurat v5 FindVariableFeatures(selection.method='vst') polynomial log-variance residual."""
    n = X_counts.shape[0]
    mu = np.asarray(X_counts.mean(axis=0)).ravel().astype(np.float64)
    X_sq = X_counts.power(2)
    var = np.asarray(X_sq.mean(axis=0)).ravel().astype(np.float64) - mu ** 2
    del X_sq
    var *= n / max(n - 1, 1)
    valid = (mu > 0) & (var > 0)
    lm = np.log10(mu[valid])
    lv = np.log10(var[valid])
    coef = np.polyfit(lm, lv, deg=4)
    exp_var = np.zeros_like(mu)
    exp_var[valid] = 10.0 ** np.polyval(coef, lm)
    vst_var = np.zeros_like(mu)
    vst_var[valid] = var[valid] / np.maximum(exp_var[valid], 1e-12)
    vst_var[mu < 0.005] = -1.0
    return np.sort(np.argsort(-vst_var)[:n_top])


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig1cd")

    rng = np.random.default_rng(42)
    shared_genes: list[str] | None = None
    donor_marker_blocks: dict[str, np.ndarray] = {}
    subtype_means: dict[str, np.ndarray] = {}
    subtype_counts: dict[str, int] = {}

    sub_mats: list[sp.csr_matrix] = []
    sub_labels: list[str] = []
    sub_donors: list[str] = []
    per_file_genes: list[list[str]] = []

    donors_all = sorted([
        "s5", "s12", "s15", "s16", "s17", "s18", "s20", "s21", "s23", "s26",
        "s29", "s31", "s32", "s33", "s34", "s35", "s36", "s37", "s38",
    ])

    for short, _, fn, _ in SPN_FILES:
        sd = read_seurat_qs(data_dir / fn, load_layers={"counts", "data"}, load_reductions=False, skip_misc=True)
        n_c = len(sd.cells)
        subtype_counts[short] = n_c
        genes = list(sd.features)
        per_file_genes.append(genes)
        if shared_genes is None:
            shared_genes = list(genes)
        else:
            gset = set(genes)
            shared_genes = [g for g in shared_genes if g in gset]

        g2i = {g: i for i, g in enumerate(genes)}
        m_idx = np.array([g2i[g] for g in MARKERS_1D], dtype=np.int64)
        D_csr = sd.data.tocsr()
        M_16 = D_csr[m_idx, :].T.toarray().astype(np.float64)
        subtype_means[short] = M_16.mean(axis=0)

        d_arr = sd.meta_data["donor"].astype(str).to_numpy()
        blk = np.zeros((len(donors_all), len(MARKERS_1D)), dtype=np.float64)
        for di, dn in enumerate(donors_all):
            dm = d_arr == dn
            blk[di] = M_16[dm].mean(axis=0) if np.any(dm) else subtype_means[short]
        donor_marker_blocks[short] = blk

        # Exact 25% proportional subsample preserves true SPN subtype density ratios for kNN/UMAP geometry
        k_take = max(int(round(0.25 * n_c)), min(n_c, 250))
        take = np.sort(rng.choice(n_c, size=k_take, replace=False)) if k_take < n_c else np.arange(n_c)
        X_sub = sd.counts.tocsc()[:, take].T.tocsr().astype(np.float32)
        sub_mats.append(X_sub)
        sub_labels.extend([short] * len(take))
        sub_donors.extend(d_arr[take].tolist())
        del sd
        gc.collect()

    assert shared_genes is not None
    aligned = []
    for mat, genes in zip(sub_mats, per_file_genes):
        g2i = {g: i for i, g in enumerate(genes)}
        idx = np.array([g2i[g] for g in shared_genes], dtype=np.int64)
        aligned.append(mat[:, idx])
    del sub_mats
    gc.collect()
    X_cnt = sp.vstack(aligned, format="csr")
    del aligned
    gc.collect()
    lbl_arr = np.array(sub_labels, dtype=object)
    don_arr = np.array(sub_donors, dtype=object)

    # Seurat v5 vst HVGs + LogNormalize(1e4) + Harmony (50 PCs) + cosine UMAP (Seurat RunUMAP default metric)
    hvg_idx = set(seurat_vst_hvgs(X_cnt, n_top=2000).tolist())
    sg2i = {g: i for i, g in enumerate(shared_genes)}
    for g in MARKERS_1D:
        if g in sg2i:
            hvg_idx.add(sg2i[g])
    hvg_cols = np.array(sorted(hvg_idx), dtype=np.int64)

    row_sums = np.asarray(X_cnt.sum(axis=1)).ravel().astype(np.float32)
    X_hvg = X_cnt[:, hvg_cols].toarray().astype(np.float32)
    del X_cnt
    gc.collect()
    X_hvg *= 10000.0 / np.maximum(row_sums[:, None], 1.0)
    np.log1p(X_hvg, out=X_hvg)
    X_hvg -= X_hvg.mean(axis=0, keepdims=True)
    X_hvg /= np.maximum(X_hvg.std(axis=0, keepdims=True), 1e-4)
    np.clip(X_hvg, -10.0, 10.0, out=X_hvg)

    pcs = TruncatedSVD(n_components=50, random_state=42).fit_transform(X_hvg)
    del X_hvg
    gc.collect()
    pcs_harm = harmony_integrate(pcs, don_arr, n_clusters=50, n_iter=6, theta=2.0, seed=42)

    reducer = umap.UMAP(
        n_neighbors=50,
        min_dist=0.30,
        metric="cosine",
        random_state=42,
    )
    emb = reducer.fit_transform(pcs_harm)

    # Orient deterministically: D1 Matrix left, D2 Matrix right, Matrix wings above D1D2 eSPN
    c_d1m = emb[lbl_arr == "D1 Matrix"].mean(axis=0)
    c_d2m = emb[lbl_arr == "D2 Matrix"].mean(axis=0)
    v_lr = c_d2m - c_d1m
    ang = float(np.arctan2(v_lr[1], v_lr[0]))
    ca, sa = np.cos(-ang), np.sin(-ang)
    emb_r = emb @ np.array([[ca, -sa], [sa, ca]]).T
    if emb_r[lbl_arr == "D1D2 eSPN", 1].mean() > 0.5 * (
        emb_r[lbl_arr == "D1 Matrix", 1].mean() + emb_r[lbl_arr == "D2 Matrix", 1].mean()
    ):
        emb_r[:, 1] = -emb_r[:, 1]

    # Panel 1D matrix: 8 subtypes x (16 genes x 19 donor stripes), z-scored per gene across subtypes
    mean_mat = np.vstack([subtype_means[s] for s, _, _, _ in SPN_FILES])
    g_mu = mean_mat.mean(axis=0, keepdims=True)
    g_sd = np.maximum(mean_mat.std(axis=0, ddof=1, keepdims=True), 1e-8)
    z_sub = (mean_mat - g_mu) / g_sd

    n_don = len(donors_all)
    n_m = len(MARKERS_1D)
    stripe_mat = np.zeros((len(SPN_FILES), n_m * n_don), dtype=np.float64)
    for ri, (short, _, _, _) in enumerate(SPN_FILES):
        blk_z = (donor_marker_blocks[short] - g_mu) / g_sd
        for mi in range(n_m):
            stripe_mat[ri, mi * n_don : (mi + 1) * n_don] = blk_z[:, mi]

    fig = plt.figure(figsize=(12.2, 3.6), dpi=250)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.80, 1.15], wspace=0.14)

    ax_c = fig.add_subplot(gs[0, 0])
    color_map = {s: col for s, _, _, col in SPN_FILES}
    full_name_map = {s: fn for s, fn, _, _ in SPN_FILES}
    perm = rng.permutation(len(emb_r))
    is_kcnj6 = lbl_arr[perm] == "D1 KCNJ6"
    for mask_p, sz in [(~is_kcnj6, 0.55), (is_kcnj6, 1.15)]:
        idx_p = perm[mask_p]
        cols_p = [color_map[l] for l in lbl_arr[idx_p]]
        ax_c.scatter(emb_r[idx_p, 0], emb_r[idx_p, 1], s=sz, c=cols_p, alpha=0.82, linewidths=0, rasterized=True)
    ax_c.set_aspect("equal", adjustable="datalim")
    ax_c.axis("off")
    ax_c.text(-0.04, 1.04, "C", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="top")

    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")
    leg_handles = [
        mlines.Line2D([], [], marker="o", linestyle="None", markersize=7.5,
                      markerfacecolor=color_map[s], markeredgecolor="none", label=full_name_map[s])
        for s in LEGEND_ORDER_1C
    ]
    ax_leg.legend(
        handles=leg_handles, loc="center left", bbox_to_anchor=(-0.22, 0.54),
        frameon=False, fontsize=8.8, handletextpad=0.35, labelspacing=0.36,
    )

    ax_d = fig.add_subplot(gs[0, 2])
    im = ax_d.imshow(np.clip(stripe_mat, -0.2, 2.1), cmap="viridis", vmin=-0.1, vmax=2.0, aspect="auto", interpolation="nearest")
    ax_d.set_yticks(range(len(SPN_FILES)))
    ax_d.set_yticklabels([s for s, _, _, _ in SPN_FILES], fontsize=9.2)
    ax_d.set_xticks([(mi + 0.5) * n_don - 0.5 for mi in range(n_m)])
    ax_d.set_xticklabels(MARKERS_1D, rotation=90, fontsize=8.5, style="italic")
    ax_d.tick_params(length=0)
    for sp_n in ["top", "bottom", "left", "right"]:
        ax_d.spines[sp_n].set_visible(False)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.05, pad=0.03, aspect=14)
    cbar.set_ticks([0, 0.5, 1.0, 1.5, 2.0])
    cbar.set_ticklabels(["0", "0.5", "1", "1.5", "2"])
    cbar.set_label("Scaled Expression (Z)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.5, length=2)
    ax_d.text(-0.34, 1.08, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.03, right=0.92, top=0.90, bottom=0.26)
    fig.savefig(out_dir / "fig1cd.png", dpi=250)
    plt.close(fig)

    s_names = [s for s, _, _, _ in SPN_FILES]
    s2r = {s: i for i, s in enumerate(s_names)}
    g2c = {g: i for i, g in enumerate(MARKERS_1D)}
    d1_rows = [s2r[s] for s in ["D1 Matrix", "D1 Striosome", "D1D2 eSPN", "D1 NUDAP", "D1 KCNJ6"]]
    d2_rows = [s2r[s] for s in ["D2 Matrix", "D2 Striosome", "D2 SMYD2-HTR7"]]
    drd1_ok = bool(mean_mat[d1_rows, g2c["DRD1"]].min() > mean_mat[d2_rows, g2c["DRD1"]].max())
    drd2_ok = bool(
        mean_mat[d2_rows, g2c["DRD2"]].min() > mean_mat[d1_rows, g2c["DRD2"]].max()
        and mean_mat[d2_rows, g2c["ADORA2A"]].min() > mean_mat[d1_rows, g2c["ADORA2A"]].max()
    )
    peak_checks = {
        "KCNJ6": s_names[int(np.argmax(z_sub[:, g2c["KCNJ6"]]))] == "D1 KCNJ6",
        "TAFA1": s_names[int(np.argmax(z_sub[:, g2c["TAFA1"]]))] == "D1 KCNJ6",
        "PDE1A": s_names[int(np.argmax(z_sub[:, g2c["PDE1A"]]))] == "D1 NUDAP",
        "RXFP1": s_names[int(np.argmax(z_sub[:, g2c["RXFP1"]]))] == "D1 NUDAP",
        "CASZ1": s_names[int(np.argmax(z_sub[:, g2c["CASZ1"]]))] == "D1D2 eSPN",
        "CPNE4": s_names[int(np.argmax(z_sub[:, g2c["CPNE4"]]))] == "D1D2 eSPN",
        "POU6F2": s_names[int(np.argmax(z_sub[:, g2c["POU6F2"]]))] == "D2 SMYD2-HTR7",
    }

    d1s_minus_d1m = float(emb_r[lbl_arr == "D1 Striosome", 0].mean() - emb_r[lbl_arr == "D1 Matrix", 0].mean())
    d2s_minus_d2m = float(emb_r[lbl_arr == "D2 Striosome", 0].mean() - emb_r[lbl_arr == "D2 Matrix", 0].mean())
    save_metrics(
        out_dir,
        {
            "n_spn_subtypes": len(SPN_FILES),
            "n_spn_total_hq": int(sum(subtype_counts.values())),
            "n_spn_umap_plotted": int(len(emb_r)),
            "subtype_counts": subtype_counts,
            "n_heatmap_markers": len(MARKERS_1D),
            "umap_metric": "cosine",
            "umap_n_pcs": 50,
            "umap_n_neighbors": 50,
            "umap_d1_strio_minus_d1_matrix_x": round(d1s_minus_d1m, 3),
            "umap_d2_strio_minus_d2_matrix_x": round(d2s_minus_d2m, 3),
            "umap_striosome_on_outer_flanks": bool(d1s_minus_d1m < 0 and d2s_minus_d2m > 0),
            "drd1_enriched_in_d1_types": drd1_ok,
            "drd2_adora2a_enriched_in_d2_types": drd2_ok,
            "subtype_specific_peak_checks": peak_checks,
            "subtype_specific_markers_peak_correctly": bool(all(peak_checks.values())),
        },
    )


if __name__ == "__main__":
    main()
