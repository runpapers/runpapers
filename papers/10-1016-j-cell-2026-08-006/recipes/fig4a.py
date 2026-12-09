#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.3",
#   "umap-learn>=0.5",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 4A (Mouse striatal neuron UMAP across whole, dorsal, and ventral striatum)."""

from __future__ import annotations

import gzip
import io
import sys
import tarfile
import time
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import umap

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _track2_utils import get_env_paths, write_outputs


NEUR12 = [
    "D1_matrix_MSN", "D1_striosome_MSN", "D1_outlier_MSN",
    "D2_matrix_MSN", "D2_striosome_MSN", "D2_outlier_MSN",
    "D1_interface_MSN",
    "Pthlh_interneuron", "Sst.Npy_interneuron", "Chat_interneuron",
    "Th_interneuron", "D1.3_granular_interneuron",
]

DISPLAY_LABELS = {
    "D1_matrix_MSN": "D1 matrix",
    "D1_striosome_MSN": "D1 striosome",
    "D1_outlier_MSN": "D1 outlier",
    "D2_matrix_MSN": "D2 matrix",
    "D2_striosome_MSN": "D2 striosome",
    "D2_outlier_MSN": "D2 outlier",
    "D1_interface_MSN": "D1 interface",
    "Pthlh_interneuron": "Pthlh int.",
    "Sst.Npy_interneuron": "Sst/Npy int.",
    "Chat_interneuron": "Chat int.",
    "Th_interneuron": "Th int.",
    "D1.3_granular_interneuron": "D1/3 granular int.",
}

SUBTYPE_COLORS = {
    "D1_matrix_MSN": "#B86B4B",
    "D1_striosome_MSN": "#DFB6A5",
    "D1_outlier_MSN": "#9F97C9",
    "D2_matrix_MSN": "#6B741B",
    "D2_striosome_MSN": "#D6D400",
    "D2_outlier_MSN": "#EFEBA2",
    "D1_interface_MSN": "#A7CBE2",
    "Pthlh_interneuron": "#C91668",
    "Sst.Npy_interneuron": "#DA9AC4",
    "Chat_interneuron": "#DE3131",
    "Th_interneuron": "#984EA3",
    "D1.3_granular_interneuron": "#284B63",
}

WS_SAMPLE_TO_BATCH = {
    "190912_R62_snRNA-G2": 1,
    "190912_R62_snRNA-G3": 2,
    "190912_R62_snRNA-G4": 3,
    "190912_R62_snRNA-G5": 4,
    "190913_R62_snRNA-G10": 8,
    "190913_R62_snRNA-G11": 9,
    "190913_R62_snRNA-G12": 10,
    "190913_R62_snRNA-G9": 11,
}


def _harmony_cleanroom(
    Z: np.ndarray,
    batch_codes: np.ndarray,
    extra_codes: np.ndarray | None = None,
    n_clusters: int = 80,
    theta: float = 2.0,
    theta_extra: float = 2.5,
    sigma: float = 0.1,
    ridge: float = 1.0,
    max_iter: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Clean-room MIT NumPy/SciPy multi-covariate Harmony (Korsunsky et al. 2019) soft k-means + MoE correction."""
    n, d = Z.shape
    B = int(batch_codes.max()) + 1
    # One-hot batch indicator (n x B) and prior batch proportions
    Phi = np.zeros((n, B), dtype=np.float64)
    Phi[np.arange(n), batch_codes] = 1.0
    Pr_b = Phi.mean(axis=0)  # (B,)
    Phi_design = np.hstack([np.ones((n, 1), dtype=np.float64), Phi])  # (n, B+1)
    ridge_diag = np.diag([0.0] + [ridge] * B)

    if extra_codes is not None:
        Be = int(extra_codes.max()) + 1
        Phi_e = np.zeros((n, Be), dtype=np.float64)
        Phi_e[np.arange(n), extra_codes] = 1.0
        Pr_e = Phi_e.mean(axis=0)

    # Cosine-normalize Z for spherical clustering
    Z_corr = Z.astype(np.float64, copy=True)
    Z_cos = Z_corr / (np.linalg.norm(Z_corr, axis=1, keepdims=True) + 1e-12)

    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, random_state=seed, n_init=3)
    km.fit(Z_cos)
    Y = km.cluster_centers_.astype(np.float64)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12  # (K, d)

    # Initialize soft cluster assignments R (n, K)
    sim = Z_cos @ Y.T
    logits = (2.0 * sim - 2.0) / sigma
    logits -= logits.max(axis=1, keepdims=True)
    R = np.exp(logits)
    R /= R.sum(axis=1, keepdims=True)

    rng_h = np.random.default_rng(seed)
    R_colsum = R.sum(axis=0)
    O = Phi.T @ R  # (B, K) observed batch x cluster counts
    if extra_codes is not None:
        Oe = Phi_e.T @ R

    n_blocks = 20
    for _it in range(max_iter):
        # Inner cluster refinement (Korsunsky et al. 2019): update centroids + 20 asynchronous 5%-block R updates
        for _inner in range(2):
            Y = R.T @ Z_cos
            Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12
            perm = rng_h.permutation(n)
            blocks = np.array_split(perm, n_blocks)
            for blk in blocks:
                R_old = R[blk]
                O = np.maximum(O - Phi[blk].T @ R_old, 0.0)
                R_colsum = np.maximum(R_colsum - R_old.sum(axis=0), 0.0)
                E = np.outer(Pr_b, R_colsum)
                log_pen = (theta * np.log((E + 1.0) / (O + 1.0)))[batch_codes[blk], :]
                if extra_codes is not None:
                    Oe = np.maximum(Oe - Phi_e[blk].T @ R_old, 0.0)
                    Ee = np.outer(Pr_e, R_colsum)
                    log_pen = log_pen + (theta_extra * np.log((Ee + 1.0) / (Oe + 1.0)))[extra_codes[blk], :]
                logits = (2.0 * (Z_cos[blk] @ Y.T) - 2.0) / sigma + log_pen
                logits -= logits.max(axis=1, keepdims=True)
                R_new = np.exp(logits)
                R_new /= R_new.sum(axis=1, keepdims=True)
                R[blk] = R_new
                O += Phi[blk].T @ R_new
                R_colsum += R_new.sum(axis=0)
                if extra_codes is not None:
                    Oe += Phi_e[blk].T @ R_new

        # Mixture-of-experts ridge regression correction per cluster
        Z_new = Z.astype(np.float64, copy=True)
        for k in range(n_clusters):
            rk = R[:, k]
            if rk.sum() < 1e-6:
                continue
            P_w = Phi_design * rk[:, None]
            lhs = P_w.T @ Phi_design + ridge_diag
            rhs = P_w.T @ Z
            W = np.linalg.solve(lhs, rhs)
            Z_new -= rk[:, None] * W[1 + batch_codes, :]
        Z_corr = Z_new
        Z_cos = Z_corr / (np.linalg.norm(Z_corr, axis=1, keepdims=True) + 1e-12)

    return Z_corr.astype(np.float32)


def _draw_umap_arrows(ax: plt.Axes, scale: float = 0.16, fontsize: float = 7.5) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = (x1 - x0) * scale
    dy = (y1 - y0) * scale
    ox = x0 + (x1 - x0) * 0.02
    oy = y0 + (y1 - y0) * 0.03
    ax.annotate("", xy=(ox + dx, oy), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
    ax.annotate("", xy=(ox, oy + dy), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
    ax.text(ox + dx * 0.5, oy - (y1 - y0) * 0.04, "UMAP1", ha="center", va="top", fontsize=fontsize)
    ax.text(ox - (x1 - x0) * 0.03, oy + dy * 0.5, "UMAP2", ha="right", va="center", rotation=90, fontsize=fontsize)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = get_env_paths()
    rng = np.random.default_rng(seed)

    # 1. Load metadata from GSE294239_annotation.h5ad
    a = ad.read_h5ad(data_dir / "GSE294239_annotation.h5ad", backed="r")
    obs = a.obs.copy()
    a.file.close()

    sub_obs = obs[
        obs["Dx"].isin(["Control", "vehicle"])
        & obs["region"].isin(["striatum", "DS", "VS"])
        & obs["CellType"].isin(NEUR12)
    ].copy()
    sub_obs["bc16"] = sub_obs.index.str.split("#").str[1].str.split("-").str[0]

    n_annotated = int(len(sub_obs))
    n_ws_mice = int(sub_obs.loc[sub_obs["region"] == "striatum", "Sample"].nunique())
    n_ds_mice = int(sub_obs.loc[sub_obs["region"] == "DS", "Sample"].nunique())
    n_vs_mice = int(sub_obs.loc[sub_obs["region"] == "VS", "Sample"].nunique())
    n_sst_npy = int((sub_obs["CellType"] == "Sst.Npy_interneuron").sum())

    # 2. Load raw counts for WS (GSE152058) and DS/VS (GSE294239_RAW.tar) on common gene symbols
    rd = pd.read_csv(data_dir / "GSE152058_R62_snRNA_processed_rowdata.tsv.gz", sep="\t")
    cd = pd.read_csv(data_dir / "GSE152058_R62_snRNA_processed_coldata.tsv.gz", sep="\t")
    ws_genes = rd["Gene"].astype(str).to_numpy()
    ws_gene_idx: dict[str, int] = {}
    for i, g in enumerate(ws_genes):
        if g not in ws_gene_idx:
            ws_gene_idx[g] = i

    # Inspect one DS/VS h5 gene list to intersect common genes
    dsvs_samples = set(sub_obs.loc[sub_obs["region"].isin(["DS", "VS"]), "Sample"].astype(str).unique())
    dsvs_obs = sub_obs[sub_obs["region"].isin(["DS", "VS"])]
    dsvs_lookup = {bc: i for i, bc in enumerate(dsvs_obs.index)}

    with tarfile.open(data_dir / "GSE294239_RAW.tar", "r") as tf:
        h5_members = [m for m in tf.getmembers() if m.name.endswith(".h5") and m.name.split("_")[1] in dsvs_samples]
        with h5py.File(io.BytesIO(tf.extractfile(h5_members[0]).read()), "r") as hf:
            raw_genes = np.array([x.decode() for x in hf["matrix/features/name"][:]])
    raw_gene_idx: dict[str, int] = {}
    for i, g in enumerate(raw_genes):
        if g not in raw_gene_idx:
            raw_gene_idx[g] = i

    common_genes = sorted(set(ws_gene_idx.keys()) & set(raw_gene_idx.keys()))
    ws_g_sel = np.array([ws_gene_idx[g] for g in common_genes], dtype=np.int64)
    raw_g_sel = np.array([raw_gene_idx[g] for g in common_genes], dtype=np.int64)

    # Read GSE152058 WS matched neurons
    ws_obs = sub_obs[sub_obs["region"] == "striatum"].copy()
    ws_obs["ws_key"] = ws_obs["bc16"] + "-" + ws_obs["Sample"].astype(str).map(WS_SAMPLE_TO_BATCH).astype(str)
    cd_bc_to_col = {bc: j for j, bc in enumerate(cd["Barcode"].astype(str))}
    ws_matched_mask = ws_obs["ws_key"].isin(cd_bc_to_col)
    ws_matched_obs = ws_obs[ws_matched_mask].copy()
    ws_col_idx = np.array([cd_bc_to_col[k] for k in ws_matched_obs["ws_key"]], dtype=np.int64)

    with gzip.open(data_dir / "GSE152058_R62_snRNA_processed_counts.mtx.gz", "rb") as fh:
        mtx = spio.mmread(fh).tocsc()
    X_ws = mtx[:, ws_col_idx].tocsr()[ws_g_sel, :].T.tocsr().astype(np.float32)  # (n_ws_matched, n_common)
    del mtx

    # Read GSE294239_RAW.tar DS/VS vehicle neurons
    dsvs_blocks = []
    dsvs_obs_parts = []
    with tarfile.open(data_dir / "GSE294239_RAW.tar", "r") as tf:
        for m in sorted(h5_members, key=lambda x: x.name):
            samp = m.name.split("_")[1]
            with h5py.File(io.BytesIO(tf.extractfile(m).read()), "r") as hf:
                bcs = [f"{samp}#{x.decode()}" for x in hf["matrix/barcodes"][:]]
                keep_local = []
                keep_global_bc = []
                for loc_i, full_bc in enumerate(bcs):
                    if full_bc in dsvs_lookup:
                        keep_local.append(loc_i)
                        keep_global_bc.append(full_bc)
                if not keep_local:
                    continue
                data = hf["matrix/data"][:]
                indices = hf["matrix/indices"][:]
                indptr = hf["matrix/indptr"][:]
                shape = tuple(hf["matrix/shape"][:])
                mat = sparse.csc_matrix((data, indices, indptr), shape=shape)
                sub_m = mat[:, np.asarray(keep_local, dtype=np.int64)].tocsr()[raw_g_sel, :].T.tocsr().astype(np.float32)
                dsvs_blocks.append(sub_m)
                dsvs_obs_parts.append(dsvs_obs.loc[keep_global_bc])

    X_all = sparse.vstack([X_ws] + dsvs_blocks, format="csr")
    meta_umap = pd.concat([ws_matched_obs.drop(columns=["ws_key"])] + dsvs_obs_parts, axis=0)
    del X_ws, dsvs_blocks

    # 3. STAR Methods preprocessing: log1p(CP10K) -> top 2,500 HVGs -> PCA(50) -> Harmony -> UMAP
    row_sums = np.asarray(X_all.sum(axis=1)).ravel()
    scale = np.where(row_sums > 0, 10000.0 / row_sums, 0.0).astype(np.float32)
    X_all = sparse.diags(scale) @ X_all
    X_all = X_all.tocsr()
    X_all.data = np.log1p(X_all.data)

    # Select top 3,000 HVGs via exact Seurat mean-binned standardized dispersion (20 bins per batch)
    # Matching Seurat::FindVariableFeatures(selection.method='vst'/'disp') & scanpy flavor='seurat'
    n_cells = X_all.shape[0]
    batches = meta_umap["batch"].astype(str).to_numpy()
    z_disp_sum = np.zeros(X_all.shape[1], dtype=np.float64)
    n_batches = 0
    for b_val in np.unique(batches):
        bm = batches == b_val
        Xb = X_all[bm, :]
        # Linear CP10K mean & variance for Seurat dispersion (expm1 of log1p data)
        Xb_lin = Xb.copy()
        Xb_lin.data = np.expm1(Xb_lin.data)
        gm = np.asarray(Xb_lin.mean(axis=0)).ravel()
        Xb_sq = Xb_lin.copy()
        Xb_sq.data **= 2
        gv = np.maximum(np.asarray(Xb_sq.mean(axis=0)).ravel() - gm ** 2, 0.0)
        del Xb_lin, Xb_sq
        disp = np.where(gm > 1e-4, gv / np.maximum(gm, 1e-8), 0.0)
        log_m = np.log1p(gm)
        log_d = np.log(np.maximum(disp, 1e-8))
        # Bin into 20 equal-width bins of log_m (Seurat default) and z-score log_d within each bin
        valid = (gm > 0.01) & (disp > 0)
        z_d = np.full(X_all.shape[1], -10.0, dtype=np.float64)
        if valid.any():
            bins = np.linspace(log_m[valid].min() - 1e-9, log_m[valid].max() + 1e-9, 21)
            b_idx = np.digitize(log_m, bins)
            for bi in range(1, 22):
                m_bi = valid & (b_idx == bi)
                if m_bi.sum() >= 2:
                    vals = log_d[m_bi]
                    z_d[m_bi] = (vals - vals.mean()) / (vals.std() + 1e-8)
                elif m_bi.sum() == 1:
                    z_d[m_bi] = 0.0
        z_disp_sum += z_d
        n_batches += 1
    hvg_idx = np.argsort(z_disp_sum / max(n_batches, 1))[::-1][:3000]

    X_hvg = X_all[:, hvg_idx].toarray().astype(np.float32)
    del X_all
    hm = X_hvg.mean(axis=0, keepdims=True)
    hs = X_hvg.std(axis=0, keepdims=True)
    X_hvg = np.clip((X_hvg - hm) / np.where(hs > 1e-6, hs, 1.0), -10.0, 10.0)

    svd = TruncatedSVD(n_components=50, random_state=seed)
    Z_pca = svd.fit_transform(X_hvg).astype(np.float32)
    del X_hvg

    # Clean-room multi-covariate Harmony across Sample (22 libraries) + region (striatum/DS/VS)
    sample_codes = pd.Categorical(meta_umap["Sample"].astype(str)).codes
    region_codes = pd.Categorical(meta_umap["region"].astype(str)).codes
    Z_harm = _harmony_cleanroom(
        Z_pca, sample_codes, extra_codes=region_codes,
        n_clusters=60, theta=2.0, theta_extra=2.0, sigma=0.1, ridge=1.0, max_iter=10, seed=seed,
    )

    # UMAP on Harmony embedding
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.30, metric="cosine", random_state=seed, low_memory=True)
    emb = reducer.fit_transform(Z_harm).astype(np.float32)

    # 15-NN subtype purity check on UMAP coordinates
    nn = NearestNeighbors(n_neighbors=16, n_jobs=4).fit(emb)
    _, nbrs = nn.kneighbors(emb)
    ct_arr = meta_umap["CellType"].astype(str).to_numpy()
    purity_15nn = float(np.mean(ct_arr[nbrs[:, 1:]] == ct_arr[:, None]))

    # Dorsoventral within-island mixing entropy on DS/VS D1_matrix_MSN and D2_matrix_MSN
    reg_arr = meta_umap["region"].astype(str).to_numpy()
    m_dv_mat = np.isin(reg_arr, ["DS", "VS"]) & np.isin(ct_arr, ["D1_matrix_MSN", "D2_matrix_MSN"])
    emb_dv = emb[m_dv_mat]
    is_ds_dv = (reg_arr[m_dv_mat] == "DS").astype(np.float64)
    nn_dv = NearestNeighbors(n_neighbors=16, n_jobs=4).fit(emb_dv)
    _, nbrs_dv = nn_dv.kneighbors(emb_dv)
    p_ds = is_ds_dv[nbrs_dv[:, 1:]].mean(axis=1)
    h_bits = -(
        np.where(p_ds > 0.0, p_ds * np.log2(np.where(p_ds > 0.0, p_ds, 1.0)), 0.0)
        + np.where(p_ds < 1.0, (1.0 - p_ds) * np.log2(np.where(p_ds < 1.0, 1.0 - p_ds, 1.0)), 0.0)
    )
    dv_entropy_bits = float(np.mean(h_bits))

    # Backing tables
    comp_tbl = pd.crosstab(sub_obs["CellType"].astype(str), sub_obs["region"].astype(str)).reindex(NEUR12)
    comp_tbl["total"] = comp_tbl.sum(axis=1)
    comp_tbl.to_csv(out_dir / "fig4a_subtype_region_counts.csv")
    pd.DataFrame({
        "barcode": meta_umap.index,
        "Sample": meta_umap["Sample"].astype(str).values,
        "region": meta_umap["region"].astype(str).values,
        "CellType": ct_arr,
        "UMAP1": emb[:, 0],
        "UMAP2": emb[:, 1],
    }).to_csv(out_dir / "fig4a_umap_coords.csv.gz", index=False, compression="gzip")

    # 4. Render 3-part Figure 4A matching fig4a-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(8.6, 10.6), dpi=300, facecolor="white")
    fig.text(0.018, 0.985, "A", fontsize=15.0, fontweight="bold", ha="left", va="top")
    fig.suptitle(f"UMAP of mouse striatal neurons ({n_annotated:,} annotated; {n_cells:,} with raw counts)",
                 fontsize=11.5, fontweight="bold", y=0.985)

    ax_main = fig.add_axes([0.04, 0.03, 0.92, 0.61])
    ax_main.patch.set_alpha(0.0)
    ax_bar = fig.add_axes([0.04, 0.72, 0.27, 0.21])
    ax_ins = fig.add_axes([0.33, 0.71, 0.34, 0.22])
    ax_leg = fig.add_axes([0.70, 0.64, 0.28, 0.31])
    ax_leg.set_zorder(10)

    # Top-left: Clean 3-row cohort legend swatches only (matching fig4a-published.png; no invented bar chart)
    r_cols = {"striatum": "#8E8E8E", "DS": "#008080", "VS": "#D97706"}
    ax_bar.set_xlim(0, 100); ax_bar.set_ylim(0, 10)
    ax_bar.axis("off")
    leg_items = [
        (r_cols["striatum"], f"Striatum (n={n_ws_mice})\n(Lee et al.)"),
        (r_cols["DS"], f"Dorsal striatum\n(n={n_ds_mice})"),
        (r_cols["VS"], f"Ventral striatum\n(n={n_vs_mice})"),
    ]
    for li, (lc, lt) in enumerate(leg_items):
        yy = 7.8 - li * 2.8
        ax_bar.add_patch(plt.Rectangle((4, yy - 0.75), 11, 1.50, facecolor=lc, edgecolor="black", lw=0.8))
        ax_bar.text(19, yy, lt, fontsize=8.8, va="center", ha="left", linespacing=1.15)

    # Top-center: Dorsoventral inset UMAP (DS teal vs VS orange over WS light grey)
    m_ws = reg_arr == "striatum"
    m_dsvs = ~m_ws
    ord_dsvs = rng.permutation(np.flatnonzero(m_dsvs))
    ax_ins.scatter(emb[m_ws, 0], emb[m_ws, 1], c="#DDDDDD", s=0.12, alpha=0.30, linewidths=0, rasterized=True)
    ax_ins.scatter(emb[ord_dsvs, 0], emb[ord_dsvs, 1],
                   c=np.where(reg_arr[ord_dsvs] == "DS", "#008080", "#D97706"),
                   s=0.16, alpha=0.55, linewidths=0, rasterized=True)
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    for sp in ax_ins.spines.values():
        sp.set_visible(False)
    ax_ins.margins(0.08)
    _draw_umap_arrows(ax_ins, scale=0.22, fontsize=6.8)

    # Top-right: Dashed MSN and Interneuron legend boxes matching fig4a-published.png
    ax_leg.set_xlim(0, 10); ax_leg.set_ylim(0, 12.6); ax_leg.axis("off")
    ax_leg.text(5.0, 12.45, "MSNs:", ha="center", va="top", fontsize=9.0, fontweight="bold")
    ax_leg.add_patch(FancyBboxPatch((0.5, 6.05), 9.0, 5.55, boxstyle="round,pad=0.15,rounding_size=0.4",
                                    facecolor="white", edgecolor="#333333", ls="--", lw=0.9))
    for i, ct in enumerate(NEUR12[:7]):
        yy = 11.15 - i * 0.76
        ax_leg.scatter([1.4], [yy], s=58, c=SUBTYPE_COLORS[ct], edgecolors="none")
        ax_leg.text(2.3, yy, DISPLAY_LABELS[ct], va="center", ha="left", fontsize=8.3)

    ax_leg.text(5.0, 5.55, "Interneurons:", ha="center", va="top", fontsize=9.0, fontweight="bold")
    ax_leg.add_patch(FancyBboxPatch((0.5, 0.45), 9.0, 4.25, boxstyle="round,pad=0.15,rounding_size=0.4",
                                    facecolor="white", edgecolor="#333333", ls="--", lw=0.9))
    for i, ct in enumerate(NEUR12[7:]):
        yy = 4.25 - i * 0.78
        ax_leg.scatter([1.4], [yy], s=58, c=SUBTYPE_COLORS[ct], edgecolors="none")
        ax_leg.text(2.3, yy, DISPLAY_LABELS[ct].replace(" int.", ""), va="center", ha="left", fontsize=8.3)

    # Main 12-subtype UMAP
    ord_all = rng.permutation(n_cells)
    c_main = [SUBTYPE_COLORS[x] for x in ct_arr[ord_all]]
    ax_main.scatter(emb[ord_all, 0], emb[ord_all, 1], c=c_main, s=0.22, alpha=0.65, linewidths=0, rasterized=True)
    ax_main.set_xticks([]); ax_main.set_yticks([])
    for sp in ax_main.spines.values():
        sp.set_visible(False)

    # Compute cluster medians and place clean radial outward callout labels
    x_mid, y_mid = float(np.median(emb[:, 0])), float(np.median(emb[:, 1]))
    x_span = float(np.ptp(emb[:, 0]))
    y_span = float(np.ptp(emb[:, 1]))
    placed = []
    for ct in NEUR12:
        m = ct_arr == ct
        cx, cy = float(np.median(emb[m, 0])), float(np.median(emb[m, 1]))
        vx, vy = cx - x_mid, cy - y_mid
        norm = np.hypot(vx, vy) + 1e-6
        tx = cx + (vx / norm) * x_span * 0.11
        ty = cy + (vy / norm) * y_span * 0.11
        # Nudge away from already-placed text labels to prevent overlap
        for px, py in placed:
            if abs(tx - px) < x_span * 0.14 and abs(ty - py) < y_span * 0.055:
                ty += (y_span * 0.065 if ty >= py else -y_span * 0.065)
        placed.append((tx, ty))
        ax_main.annotate(
            DISPLAY_LABELS[ct], xy=(cx, cy), xytext=(tx, ty),
            fontsize=8.6, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
            arrowprops=dict(arrowstyle="-", color="black", lw=0.85),
        )
    ax_main.margins(0.14)
    _draw_umap_arrows(ax_main, scale=0.13, fontsize=8.0)

    fig.savefig(out_dir / "fig4a.png", dpi=300)
    fig.savefig(out_dir / "fig4a.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "n_subtypes": int(sub_obs["CellType"].nunique()),
        "n_ws_mice": n_ws_mice,
        "n_ds_mice": n_ds_mice,
        "n_vs_mice": n_vs_mice,
        "n_sst_npy_interneurons": n_sst_npy,
        "n_nuclei_annotated": n_annotated,
        "n_nuclei_with_raw_counts": int(n_cells),
        "n_nuclei_umap_raw_matched": int(n_cells),
        "n_common_genes": int(len(common_genes)),
        "umap_15nn_subtype_purity": round(purity_15nn, 4),
        "umap_15nn_subtype_purity_gt_085": bool(purity_15nn > 0.85),
        "dv_within_msn_island_entropy_bits": round(dv_entropy_bits, 4),
        "dv_within_msn_island_well_mixed": bool(dv_entropy_bits > 0.70),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig4a",
        panel="Figure 4A",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig4a.png", "fig4a.pdf"],
    )


if __name__ == "__main__":
    main()
