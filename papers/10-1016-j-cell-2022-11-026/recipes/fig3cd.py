# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Figure 3C-D: Normalized TF ORF percentages across differentiated clusters and nominated cell types."""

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
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Published Figure 3C cluster column order
CLUSTER_ORDER = [
    "6", "4", "2", "1", "15", "13", "10", "9-0", "9-1", "7-2", "7-1", "7-0",
    "12-0", "5", "12-1", "11-0", "11-1", "0", "3", "9-2", "14", "8-1", "8-0", "16", "17",
]

# Minimum cells of a TF ORF inside a cluster/cell-type to avoid 1-2 cell ratio artifacts
MIN_CLUSTER_TF_CELLS = 5

# Exact 16 published Figure 3D cell-type columns and the 15 columns with named >5% top driver TF prefixes
PUB_FIG3D_COLUMNS_16 = {
    "Inhibitory neurons",
    "Granule neurons",
    "ENS neurons",
    "Smooth muscle cells",
    "Vascular endothelial cells",
    "Stromal cells",
    "Ciliated epithelial cells",
    "Bronchiolar and alveolar epithelial cells",
    "EMT smooth muscle",
    "STC2_TLX1 positive cells",
    "GRHL squamous epithelial",
    "Syncytiotrophoblasts and villous cytotrophoblasts",
    "KLF squamous epithelial",
    "Squamous epithelial cells",
    "Intestinal epithelial cells",
    "Erythroblasts",
}

PUB_FIG3D_DRIVER_PAIRINGS_15: dict[str, tuple[str, ...]] = {
    "Inhibitory neurons": ("LMX1B-", "ONECUT2-", "LHX1-"),
    "Granule neurons": ("NEUROD1-",),
    "ENS neurons": ("FERD3L-",),
    "Smooth muscle cells": ("BHLHA9-", "T-", "TBXT-", "MSGN1-", "TCF7L2-"),
    "Vascular endothelial cells": ("FLI1-",),
    "Stromal cells": ("GLIS1-", "EOMES-"),
    "Ciliated epithelial cells": ("NHLH1-", "ASCL2-", "ASCL3-", "FIGLA-", "SOX13-"),
    "Bronchiolar and alveolar epithelial cells": ("MYOG-", "BSX-", "ZNF121-"),
    "EMT smooth muscle": ("PTF1A-", "NKX2-6-", "NKX2.6-"),
    "STC2_TLX1 positive cells": ("ZNF37A-", "POU5F2-", "ZNF718-"),
    "GRHL squamous epithelial": ("GRHL3-", "GRHL1-", "TFAP2B-", "TFAP2A-"),
    "KLF squamous epithelial": ("KLF4-", "KLF17-", "KLF5-", "KLF2-", "KLF1-"),
    "Squamous epithelial cells": ("PAX5-", "NR5A2-", "PAX2-"),
    "Intestinal epithelial cells": ("NR5A2-", "HNF4A-"),
    "Erythroblasts": ("HIF3A-", "NR5A2-", "FOXP4-", "E2F6-"),
}


def load_isoform_map(data_dir: Path) -> dict[str, str]:
    """Map TFORFxxxx-GENE strings to published isoform names (e.g., PAX5-7) via Table S1A."""
    s1a = pd.read_excel(data_dir / "1-s2.0-S0092867422014702-mmc2.xlsx", sheet_name="Table S1A")
    mp = {}
    for _, row in s1a.iterrows():
        tforf = str(row["Name"]).strip()
        gene = str(row["RefSeq Gene Name"]).strip()
        iso = str(row["Isoform ID"]).strip()
        if tforf and gene and iso and iso != "nan":
            mp[f"{tforf}-{gene}"] = iso
    return mp


def compute_cao_mapping(
    X_hvg: np.ndarray,
    hvgs: list[str],
    pca_harmony: np.ndarray,
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Map differentiated cells to all 77 Cao et al. 2020 cell types via kNN-smoothed specificity scoring."""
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

    n_cells = X_sub.shape[0]
    nn = NearestNeighbors(n_neighbors=30, metric="euclidean", n_jobs=4).fit(pca_harmony)
    _, inds = nn.kneighbors(pca_harmony)
    row_i = np.repeat(np.arange(n_cells), 30)
    W = csr_matrix(
        (np.full(len(row_i), 1.0 / 30.0, dtype=np.float32), (row_i, inds.ravel())),
        shape=(n_cells, n_cells),
    )
    Q = W @ X_sub

    R_log = np.log1p(df_ct.loc[common].to_numpy(dtype=np.float32))
    R_z = (R_log - R_log.mean(axis=1, keepdims=True)) / (R_log.std(axis=1, keepdims=True) + 0.2)
    Q_pos = np.maximum(Q - 0.3, 0.0)
    Q_w = Q_pos / (Q_pos.sum(axis=1, keepdims=True) + 1e-6)
    scores = Q_w @ R_z

    best_idx = np.argmax(scores, axis=1)
    best_score = scores[np.arange(n_cells), best_idx]
    pred_ct = np.array([unique_cts[i] for i in best_idx])
    return pred_ct, best_score


def select_top5_rows(pct_df: pd.DataFrame, col_order: list[str], thresh: float = 5.0) -> list[str]:
    """Select up to 5 most enriched TF ORFs > thresh% per column, preserving diagonal block order."""
    selected: list[str] = []
    seen: set[str] = set()
    for col in col_order:
        if col not in pct_df.columns:
            continue
        s = pct_df[col].dropna()
        s = s[s > thresh].sort_values(ascending=False).head(5)
        for tf in s.index:
            if tf not in seen:
                selected.append(tf)
                seen.add(tf)
    return selected


def main() -> None:
    iso_map = load_isoform_map(DATA_DIR)

    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        tmp_p = Path(tmp)
        # 1. Read total per-TF cell counts across the 671,453-cell TF Atlas
        p_all = tmp_p / "TFAtlas_sub_raw.h5ad"
        with gzip.open(DATA_DIR / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz", "rb") as fi, open(p_all, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        a_all = ad.read_h5ad(p_all, backed="r")
        tf_total_counts = a_all.obs["TF"].astype(str).value_counts()
        n_atlas_cells = int(a_all.shape[0])
        a_all.file.close()
        p_all.unlink()

        # 2. Read differentiated cells
        p_diff = tmp_p / "TFAtlas_diff.h5ad"
        with gzip.open(DATA_DIR / "GSE217460_210322_TFAtlas_differentiated.h5ad.gz", "rb") as fi, open(p_diff, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        a_d = ad.read_h5ad(p_diff, backed="r")
        X_hvg = np.asarray(a_d.X[:], dtype=np.float32)
        hvgs = list(a_d.var_names)
        pca = np.asarray(a_d.obsm["X_pca_harmony"], dtype=np.float32)
        tfs = a_d.obs["TF"].astype(str).to_numpy()
        louv = a_d.obs["louvain"].astype(str).to_numpy()
        a_d.file.close()
        p_diff.unlink()

    # Panel C: % of total TF Atlas cells per Louvain cluster (require >= 5 cells in cluster)
    ct_c = pd.crosstab(pd.Series(tfs, name="TF"), pd.Series(louv, name="louvain"))
    denom_c = tf_total_counts.reindex(ct_c.index).astype(float)
    pct_c = ct_c.div(denom_c, axis=0) * 100.0
    pct_c = pct_c.where(ct_c >= MIN_CLUSTER_TF_CELLS, 0.0)
    pct_c = pct_c.reindex(columns=CLUSTER_ORDER, fill_value=0.0)

    # AMI for TFs with >5% of their total TF Atlas cells in at least one differentiated cluster
    gt5_tfs = set(pct_c.index[pct_c.max(axis=1) > 5.0])
    mask_gt5 = np.isin(tfs, list(gt5_tfs))
    ami_gt5 = float(adjusted_mutual_info_score(tfs[mask_gt5], louv[mask_gt5]))

    rows_c = select_top5_rows(pct_c, CLUSTER_ORDER, thresh=5.0)
    mask_top5 = np.isin(tfs, rows_c)
    ami_top5 = float(adjusted_mutual_info_score(tfs[mask_top5], louv[mask_top5]))

    mat_c_df = pct_c.loc[rows_c, CLUSTER_ORDER].copy()
    mat_c_df.index = [iso_map.get(t, t) for t in mat_c_df.index]
    mat_c_df.columns = [c.replace("-", ".") for c in mat_c_df.columns]
    mat_c_df.to_csv(OUT_DIR / "fig3c_cluster_tf_percentages.csv")

    # Panel D: % of total TF Atlas cells per nominated Cao et al. cell type (score > 0.3)
    pred_ct, best_score = compute_cao_mapping(X_hvg, hvgs, pca, DATA_DIR)
    mapped = best_score > 0.3
    ct_counts = pd.Series(pred_ct[mapped]).value_counts()
    top16_cts = list(ct_counts.head(16).index)

    ct_d = pd.crosstab(
        pd.Series(tfs[mapped], name="TF"),
        pd.Series(pred_ct[mapped], name="celltype"),
    )
    denom_d = tf_total_counts.reindex(ct_d.index).astype(float)
    pct_d = ct_d.div(denom_d, axis=0) * 100.0
    pct_d = pct_d.where(ct_d >= MIN_CLUSTER_TF_CELLS, 0.0)
    pct_d = pct_d.reindex(columns=top16_cts, fill_value=0.0)

    rows_d = select_top5_rows(pct_d, top16_cts, thresh=5.0)
    mat_d_df = pct_d.loc[rows_d, top16_cts].copy()
    mat_d_df.index = [iso_map.get(t, t) for t in mat_d_df.index]
    mat_d_df.columns = [
        c.replace(" cells", "").replace("Syncytiotrophoblasts and villous cytotrophoblasts", "syncytio- & villous trophoblasts")
        for c in mat_d_df.columns
    ]
    mat_d_df.to_csv(OUT_DIR / "fig3d_celltype_tf_percentages.csv")

    # Plot side-by-side heatmaps with interpolation="none"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 12.2), dpi=200, gridspec_kw={"wspace": 0.42})

    # Panel C
    ax_c = axes[0]
    im_c = ax_c.imshow(mat_c_df.to_numpy(dtype=float), cmap="Reds", vmin=0.0, vmax=40.0, aspect="auto", interpolation="none")
    ax_c.set_yticks(np.arange(len(mat_c_df)))
    ax_c.set_yticklabels(mat_c_df.index, fontstyle="italic", fontsize=8.5)
    ax_c.set_xticks(np.arange(len(mat_c_df.columns)))
    ax_c.set_xticklabels(mat_c_df.columns, rotation=90, fontsize=8.5)
    ax_c.set_xlabel("cluster", fontsize=10)
    ax_c.set_title("C  TF ORF enrichment per Louvain cluster", fontsize=10.5, loc="left", pad=8)
    ax_c.tick_params(length=0)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    cbar_c = fig.colorbar(im_c, ax=ax_c, orientation="horizontal", fraction=0.032, pad=0.08, ticks=[0, 10, 20, 30, 40])
    cbar_c.set_label("percent cells with TF ORF", fontsize=9)
    cbar_c.outline.set_visible(False)

    # Panel D
    ax_d = axes[1]
    im_d = ax_d.imshow(mat_d_df.to_numpy(dtype=float), cmap="Reds", vmin=0.0, vmax=30.0, aspect="auto", interpolation="none")
    ax_d.set_yticks(np.arange(len(mat_d_df)))
    ax_d.set_yticklabels(mat_d_df.index, fontstyle="italic", fontsize=8.5)
    ax_d.set_xticks(np.arange(len(mat_d_df.columns)))
    ax_d.set_xticklabels(mat_d_df.columns, rotation=90, fontsize=8.5)
    ax_d.set_xlabel("cell types", fontsize=10)
    ax_d.set_title("D  TF ORF enrichment per Cao et al. cell type (pseudobulk)", fontsize=10.5, loc="left", pad=8)
    ax_d.tick_params(length=0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    cbar_d = fig.colorbar(im_d, ax=ax_d, orientation="horizontal", fraction=0.032, pad=0.28, ticks=[0, 10, 20, 30])
    cbar_d.set_label("percent cells with TF ORF", fontsize=9)
    cbar_d.outline.set_visible(False)

    fig.savefig(OUT_DIR / "fig3cd.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Key cluster and exact-set cell-type driver nomination checks against published Figure 3C-D
    cl2_top5 = [iso_map.get(t, t) for t in pct_c["2"].sort_values(ascending=False).head(5).index]
    cl0_top5 = [iso_map.get(t, t) for t in pct_c["0"].sort_values(ascending=False).head(5).index]
    cl81_top5 = [iso_map.get(t, t) for t in pct_c["8-1"].sort_values(ascending=False).head(5).index]

    def top5_gt5_for(ct_name: str) -> list[str]:
        if ct_name not in pct_d.columns:
            return []
        s = pct_d[ct_name]
        s = s[s > 5.0].sort_values(ascending=False).head(5)
        return [iso_map.get(t, t) for t in s.index]

    n_pub_3d_cols = len(set(top16_cts) & PUB_FIG3D_COLUMNS_16)
    n_pub_3d_pairings = sum(
        1
        for ct_name, prefixes in PUB_FIG3D_DRIVER_PAIRINGS_15.items()
        if any(x.startswith(prefixes) for x in top5_gt5_for(ct_name))
    )

    metrics = {
        "n_atlas_cells": n_atlas_cells,
        "n_tfs_gt_5pct_in_any_cluster": int(len(gt5_tfs)),
        "ami_gt5_tfs": round(ami_gt5, 4),
        "ami_top5_plotted_tfs": round(ami_top5, 4),
        "n_rows_fig3c": int(len(rows_c)),
        "n_rows_fig3d": int(len(rows_d)),
        "n_pub_fig3d_columns_in_top16": int(n_pub_3d_cols),
        "n_pub_fig3d_driver_pairings_matched": int(n_pub_3d_pairings),
        "pax5_7_cl2_pct": round(float(pct_c.loc["TFORF0519-PAX5", "2"]), 2) if "TFORF0519-PAX5" in pct_c.index else 0.0,
        "klf5_1_cl0_pct": round(float(pct_c.loc["TFORF0983-KLF5", "0"]), 2) if "TFORF0983-KLF5" in pct_c.index else 0.0,
        "hnf4a_7_cl8_1_pct": round(float(pct_c.loc["TFORF2957-HNF4A", "8-1"]), 2) if "TFORF2957-HNF4A" in pct_c.index else 0.0,
        "cl2_top5_all_pax5_pax2": bool(all(x.startswith(("PAX5-", "PAX2-")) for x in cl2_top5)),
        "cl0_top5_all_klf": bool(all(x.startswith("KLF") for x in cl0_top5)),
        "cl8_1_top5_all_hnf4": bool(all(x.startswith("HNF4") for x in cl81_top5)),
        "fli1_top_in_vascular_endothelial": bool("FLI1-1" in top5_gt5_for("Vascular endothelial cells")),
        "eomes_or_glis1_top_in_stromal": bool(
            any(x.startswith(("EOMES-", "GLIS1-")) for x in top5_gt5_for("Stromal cells"))
        ),
        "hnf4a_top_in_intestinal_epithelial": bool(
            any(x.startswith("HNF4A-") for x in top5_gt5_for("Intestinal epithelial cells"))
        ),
        "bhlha9_or_tbxt_top_in_smooth_muscle": bool(
            any(x.startswith(("BHLHA9-", "T-", "TBXT-", "MSGN1-")) for x in top5_gt5_for("Smooth muscle cells"))
        ),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
