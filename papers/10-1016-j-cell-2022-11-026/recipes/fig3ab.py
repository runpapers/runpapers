# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Figure 3A-B: UMAP of 28,825 differentiated TF Atlas cells by Louvain clusters and Cao et al. cell types.

Maps all 28,825 cells against all 77 Cao et al. 2020 fetal cell types (GSE156793_S6 pseudobulk)
via k=30 Harmony-PCA neighborhood smoothing of upregulated HVGs projected onto Cao gene-wise
specificity z-scores (score > 0.3).
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELLTYPE_PALETTE = {
    "Bronchiolar and alveolar epithelial cells": "#58a4c4",
    "Ciliated epithelial cells": "#f5c785",
    "ENS neurons": "#7673ae",
    "Inhibitory neurons": "#6a51a3",
    "Astrocytes": "#f8bfaf",
    "Intestinal epithelial cells": "#2d563d",
    "Metanephric cells": "#2eaa57",
    "Squamous epithelial cells": "#f6c6b8",
    "Smooth muscle cells": "#9cd6c8",
    "Stromal cells": "#b53f8d",
    "Syncytiotrophoblasts and villous cytotrophoblasts": "#ef5276",
    "Ureteric bud cells": "#74517b",
    "Vascular endothelial cells": "#59c6f2",
    "STC2_TLX1 positive cells": "#ecafcf",
    "Mesothelial cells": "#deeab1",
    "Chromaffin cells": "#caa57d",
    "Ganglion cells": "#8c96c6",
    "Neuroendocrine cells": "#cbebf6",
    "Skeletal muscle cells": "#7aaf93",
}

# Exact 15 published Figure 3B legend entries (12 Cao et al. Main_cluster_name + 3 post-hoc sub-labels)
PUB_FIG3B_LEGEND_15 = {
    "Bronchiolar and alveolar epithelial cells",
    "Ciliated epithelial cells",
    "EMT smooth muscle",
    "ENS neurons",
    "GRHL squamous epithelial",
    "Intestinal epithelial cells",
    "KLF squamous epithelial",
    "Metanephric cells",
    "Squamous epithelial cells",
    "PAEP_MECOM positive cells",
    "Smooth muscle cells",
    "Stromal cells",
    "Syncytiotrophoblasts and villous cytotrophoblasts",
    "Ureteric bud cells",
    "Vascular endothelial cells",
}


def compute_cao_mapping(
    X_hvg: np.ndarray,
    hvgs: list[str],
    pca_harmony: np.ndarray,
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Map differentiated cells to all 77 Cao et al. 2020 fetal cell types via kNN-smoothed specificity scoring."""
    s2 = pd.read_csv(data_dir / "GSE156793_S2_Metadata_genes.txt.gz")
    s6 = pd.read_csv(data_dir / "GSE156793_S6_gene_expression_celltype.txt.gz")
    s6 = s6.merge(s2[["gene_id", "gene_short_name"]], left_on="RowID", right_on="gene_id")
    ct_cols = [c for c in s6.columns if c not in ("RowID", "gene_id", "gene_short_name")]
    s6_g = s6.groupby("gene_short_name")[ct_cols].mean()

    ct_names = [c.split("-", 1)[1] for c in ct_cols]
    unique_cts = sorted(set(ct_names))
    df_ct = pd.DataFrame(
        {ct: s6_g[[c for c, n in zip(ct_cols, ct_names) if n == ct]].mean(axis=1) for ct in unique_cts}
    )

    common = [g for g in hvgs if g in df_ct.index]
    c_idx = np.array([hvgs.index(g) for g in common], dtype=np.int64)
    X_sub = X_hvg[:, c_idx]

    # kNN smoothing (k=30) in Harmony PCA space to denoise single-cell dropout
    n_cells = X_sub.shape[0]
    nn = NearestNeighbors(n_neighbors=30, metric="euclidean", n_jobs=4).fit(pca_harmony)
    _, inds = nn.kneighbors(pca_harmony)
    row_i = np.repeat(np.arange(n_cells), 30)
    W = csr_matrix(
        (np.full(len(row_i), 1.0 / 30.0, dtype=np.float32), (row_i, inds.ravel())),
        shape=(n_cells, n_cells),
    )
    Q = W @ X_sub

    # Positive upregulated HVG weights projected onto Cao et al. gene-wise specificity z-scores
    R_log = np.log1p(df_ct.loc[common].to_numpy(dtype=np.float32))
    R_z = (R_log - R_log.mean(axis=1, keepdims=True)) / (R_log.std(axis=1, keepdims=True) + 0.2)
    Q_pos = np.maximum(Q - 0.3, 0.0)
    Q_w = Q_pos / (Q_pos.sum(axis=1, keepdims=True) + 1e-6)
    scores = Q_w @ R_z

    best_idx = np.argmax(scores, axis=1)
    best_score = scores[np.arange(n_cells), best_idx]
    pred_ct = np.array([unique_cts[i] for i in best_idx])
    return pred_ct, best_score, unique_cts


def main() -> None:
    gz_path = DATA_DIR / "GSE217460_210322_TFAtlas_differentiated.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFAtlas_diff.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        umap = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
        pca = np.asarray(adata.obsm["X_pca_harmony"], dtype=np.float32)
        X_hvg = np.asarray(adata.X[:], dtype=np.float32)
        hvgs = list(adata.var_names)
        louv_cats = list(adata.obs["louvain"].cat.categories)
        louv_colors = list(adata.uns["louvain_colors"])
        louv = adata.obs["louvain"].astype(str).to_numpy()
        tfs = adata.obs["TF"].astype(str).to_numpy()
        adata.file.close()

    pred_ct, best_score, _ = compute_cao_mapping(X_hvg, hvgs, pca, DATA_DIR)
    mapped_mask = best_score > 0.3

    # Save cell-level mapping summary
    df_map = pd.DataFrame(
        {
            "louvain": louv,
            "TF": tfs,
            "pred_celltype": pred_ct,
            "score": np.round(best_score, 4),
            "mapped_gt_03": mapped_mask,
        }
    )
    ct_counts = df_map.loc[mapped_mask, "pred_celltype"].value_counts()
    ct_counts.rename_axis("celltype").reset_index(name="n_cells").to_csv(
        OUT_DIR / "fig3b_mapped_celltype_counts.csv", index=False
    )
    pd.crosstab(df_map.loc[mapped_mask, "louvain"], df_map.loc[mapped_mask, "pred_celltype"]).to_csv(
        OUT_DIR / "fig3ab_louvain_x_celltype.csv"
    )

    color_map = dict(zip(louv_cats, louv_colors))
    n_cells = len(louv)
    rng = np.random.default_rng(int(os.environ.get("RP_SEED", "0")))
    order = rng.permutation(n_cells)

    fig = plt.figure(figsize=(13.6, 4.9), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 0.58, 1.55, 1.05], wspace=0.06)

    # Panel A: Louvain clusters
    ax_a = fig.add_subplot(gs[0, 0])
    a_cols = np.array([color_map[c] for c in louv])
    ax_a.scatter(umap[order, 0], umap[order, 1], c=a_cols[order], s=0.6, alpha=0.82, linewidths=0, rasterized=True)
    for cl in louv_cats:
        m = louv == cl
        cx, cy = np.median(umap[m, 0]), np.median(umap[m, 1])
        disp = cl.replace("-", ".")
        ax_a.text(
            cx,
            cy,
            disp,
            ha="center",
            va="center",
            fontsize=7.2,
            color="#111111",
            bbox=dict(boxstyle="circle,pad=0.14", facecolor=color_map[cl], edgecolor="none", alpha=0.72),
        )
    ax_a.set_title("Louvain clusters", fontsize=11, pad=6)
    ax_a.set_xlabel("UMAP 1", fontsize=10)
    ax_a.set_ylabel("UMAP 2", fontsize=10)
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # Legend for Panel A (2 columns matching published 0..9.0 / 9.1..17)
    ax_la = fig.add_subplot(gs[0, 1])
    ax_la.axis("off")
    ax_la.set_xlim(0, 1)
    ax_la.set_ylim(0, 1)
    col1 = ["0", "1", "2", "3", "4", "5", "6", "7-0", "7-1", "7-2", "8-0", "8-1", "9-0"]
    col2 = ["9-1", "9-2", "10", "11-0", "11-1", "12-0", "12-1", "13", "14", "15", "16", "17"]
    for i, cl in enumerate(col1):
        y = 0.96 - i * 0.075
        ax_la.scatter([0.25], [y], s=190, color=color_map[cl], edgecolors="none")
        ax_la.text(0.25, y, cl.replace("-", "."), ha="center", va="center", fontsize=6.8)
    for i, cl in enumerate(col2):
        y = 0.96 - i * 0.075
        ax_la.scatter([0.72], [y], s=190, color=color_map[cl], edgecolors="none")
        ax_la.text(0.72, y, cl.replace("-", "."), ha="center", va="center", fontsize=6.8)

    # Panel B: Mapped Cao et al. cell types (top 15 mapped cell types with score > 0.3)
    ax_b = fig.add_subplot(gs[0, 2])
    top15 = list(ct_counts.head(15).index)
    top15_sorted = sorted(top15, key=lambda s: s.lower())
    fallback_colors = plt.get_cmap("tab20").colors
    ct_col_map = {}
    for idx, ct in enumerate(top15_sorted):
        ct_col_map[ct] = CELLTYPE_PALETTE.get(ct, matplotlib.colors.to_hex(fallback_colors[idx % 20]))

    bg = ~(mapped_mask & np.isin(pred_ct, top15))
    ax_b.scatter(umap[bg, 0], umap[bg, 1], c="#eeeeee", s=0.5, alpha=0.55, linewidths=0, rasterized=True)
    fg_idx = np.where(~bg)[0]
    fg_order = rng.permutation(fg_idx)
    fg_cols = np.array([ct_col_map[c] for c in pred_ct[fg_order]])
    ax_b.scatter(umap[fg_order, 0], umap[fg_order, 1], c=fg_cols, s=0.7, alpha=0.85, linewidths=0, rasterized=True)
    ax_b.set_title("cell types (Cao et al. pseudobulk score > 0.3)", fontsize=10.5, pad=6)
    ax_b.set_xlabel("UMAP 1", fontsize=10)
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    ax_lb = fig.add_subplot(gs[0, 3])
    ax_lb.axis("off")
    ax_lb.set_xlim(0, 1)
    ax_lb.set_ylim(0, 1)
    for i, ct in enumerate(top15_sorted):
        y = 0.95 - i * 0.063
        ax_lb.scatter([0.05], [y], s=85, color=ct_col_map[ct], edgecolors="none")
        short = ct.replace(" cells", "").replace(
            "Syncytiotrophoblasts and villous cytotrophoblasts", "syncytio- & villous cyto-trophoblasts"
        )
        ax_lb.text(0.12, y, short, ha="left", va="center", fontsize=8.0)

    fig.savefig(OUT_DIR / "fig3ab.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Check key lineage recoveries and exact-set legend overlap against published Figure 3B
    cl_top = {}
    cl_top2 = {}
    for cl in ("7-0", "7-2", "8-1", "9-1", "10", "11-0", "11-1", "13", "16"):
        sub = df_map[(df_map["louvain"] == cl) & df_map["mapped_gt_03"]]
        vc = sub["pred_celltype"].value_counts()
        cl_top[cl] = vc.index[0] if len(vc) else ""
        cl_top2[cl] = list(vc.head(2).index)

    cl13_sub = df_map[(df_map["louvain"] == "13") & df_map["mapped_gt_03"]]["pred_celltype"].value_counts()
    cl13_airway = int(
        cl13_sub.get("Bronchiolar and alveolar epithelial cells", 0) + cl13_sub.get("Ciliated epithelial cells", 0)
    )

    cl06_sub = df_map[df_map["louvain"].isin(["0", "1", "2", "3", "4", "5", "6"]) & df_map["mapped_gt_03"]]
    cl06_sq_frac = float((cl06_sub["pred_celltype"] == "Squamous epithelial cells").mean()) if len(cl06_sub) else 0.0

    top15_set = set(top15)
    n_pub_fig3b_matched = len(top15_set & PUB_FIG3B_LEGEND_15)
    n_extra_non_pub = len(top15_set - PUB_FIG3B_LEGEND_15)

    ectoderm_ok = int(ct_counts.get("Inhibitory neurons", 0) + ct_counts.get("Astrocytes", 0)) > 1000
    mesoderm_ok = (
        int(
            ct_counts.get("Smooth muscle cells", 0)
            + ct_counts.get("Stromal cells", 0)
            + ct_counts.get("Metanephric cells", 0)
        )
        > 1000
    )
    endoderm_ok = (
        int(ct_counts.get("Intestinal epithelial cells", 0) + ct_counts.get("Ciliated epithelial cells", 0)) > 500
    )
    trophoblast_ok = int(ct_counts.get("Syncytiotrophoblasts and villous cytotrophoblasts", 0)) >= 200

    metrics = {
        "n_differentiated_cells": int(n_cells),
        "n_louvain_clusters": int(len(louv_cats)),
        "n_unique_tf_orfs": int(len(np.unique(tfs))),
        "n_mapped_gt_03": int(mapped_mask.sum()),
        "pct_mapped_gt_03": round(float(mapped_mask.mean() * 100.0), 2),
        "n_top_mapped_celltypes_ge_200": int((ct_counts >= 200).sum()),
        "n_pub_fig3b_legend_labels_matched": int(n_pub_fig3b_matched),
        "n_extra_non_pub_fig3b_labels_in_top15": int(n_extra_non_pub),
        "all_three_germ_layers_and_trophoblast_recovered": bool(
            ectoderm_ok and mesoderm_ok and endoderm_ok and trophoblast_ok
        ),
        "cl9_1_maps_to_trophoblasts": bool(cl_top["9-1"] == "Syncytiotrophoblasts and villous cytotrophoblasts"),
        "cl7_2_maps_to_vascular_endothelial": bool(cl_top["7-2"] == "Vascular endothelial cells"),
        "cl11_1_maps_to_stromal": bool(cl_top["11-1"] == "Stromal cells"),
        "cl7_0_maps_to_smooth_muscle": bool(cl_top["7-0"] == "Smooth muscle cells"),
        "cl8_1_maps_to_intestinal_epithelial": bool(cl_top["8-1"] == "Intestinal epithelial cells"),
        "cl16_maps_to_inhibitory_neurons": bool(cl_top["16"] == "Inhibitory neurons"),
        "cl10_top2_includes_metanephric": bool("Metanephric cells" in cl_top2["10"]),
        "cl13_has_ciliated_or_bronchiolar": bool(cl13_airway >= 100),
        "cl0_to_6_maps_to_squamous_epithelial": bool(cl06_sq_frac >= 0.5),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
