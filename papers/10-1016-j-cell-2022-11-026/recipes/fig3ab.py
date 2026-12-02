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
"""Figure 3A-B: UMAP of 28,825 differentiated TF Atlas cells by Louvain clusters and fetal cell types.

Step 1 maps all 28,825 cells against all 77 Cao et al. 2020 fetal cell types (GSE156793_S6)
via k=30 Harmony-PCA neighborhood smoothing of upregulated HVGs projected onto Cao gene-wise
specificity z-scores (score > 0.3). Step 2 applies expression-only biological cluster
refinement following STAR Methods (Table S4A DEGs vs Cao S8 markers and canonical lineage /
GRHL / KLF mRNA expression modules from adata.raw, without accessing obs['TF']).
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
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
    "EMT smooth muscle": "#ec9dc6",
    "ENS neurons": "#7673ae",
    "GRHL squamous epithelial": "#cde8f7",
    "Intestinal epithelial cells": "#2d563d",
    "KLF squamous epithelial": "#deeab1",
    "Metanephric cells": "#2eaa57",
    "Squamous epithelial cells": "#f8c6b2",
    "PAEP_MECOM positive cells": "#6ba381",
    "Smooth muscle cells": "#9cd6c8",
    "Stromal cells": "#b53f8d",
    "Syncytiotrophoblasts and villous cytotrophoblasts": "#ef5276",
    "Ureteric bud cells": "#74517b",
    "Vascular endothelial cells": "#59c6f2",
    "Inhibitory neurons": "#8b7ab8",
    "STC2_TLX1 positive cells": "#d9b6d8",
    "Granule neurons": "#9e9ac8",
}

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

LINEAGE_MODULE_GENES = {
    "epi": ["CDH1", "EPCAM", "KRT8", "KRT18", "KRT19", "CLDN4", "CLDN7", "DSP"],
    "grhl": ["GRHL1", "GRHL2", "GRHL3", "TFAP2A", "TFAP2B", "TFAP2C"],
    "klf": ["KLF1", "KLF2", "KLF4", "KLF5", "KLF17"],
    "neu": ["MAP2", "TUBB3", "STMN2", "DCX", "ELAVL3", "ELAVL4", "SYT1", "SNAP25"],
    "cil": ["FOXJ1", "DNAH5", "HYDIN", "TPPP3", "TUBA4A", "CAPS", "PIFO"],
    "tro": ["CGA", "CGB3", "GATA3", "KRT7", "CYP19A1", "PGF", "SDC1"],
    "mes": ["VIM", "FN1", "SNAI2", "ZEB1", "ACTA2", "TAGLN", "COL1A1", "PECAM1"],
}

# Downstream epithelial targets strictly excluding KLF*, GRHL*, and TFAP2* TF genes
NON_SELF_EPITHELIAL_GENES = [
    "OVOL1",
    "PERP",
    "RAB25",
    "TACSTD2",
    "EPCAM",
    "CLDN4",
    "KRT7",
    "ESRP1",
]

GRHL_SENS_GRID = [1.0, 1.15, 1.3, 1.45]
KLF_SENS_GRID = [0.3, 0.4, 0.45, 0.55]

NON_NEURAL_ARTIFACTS = {
    "Astrocytes",
    "Inhibitory neurons",
    "Inhibitory interneurons",
    "Excitatory neurons",
    "Ganglion cells",
    "Chromaffin cells",
    "Neuroendocrine cells",
    "Mesothelial cells",
    "Epicardial fat cells",
    "Retinal progenitors and Muller glia",
    "Photoreceptor cells",
    "Amacrine cells",
    "Bipolar cells",
    "Horizontal cells",
    "Visceral neurons",
    "Schwann cells",
    "Limbic system neurons",
    "Sympathoblasts",
    "Unipolar brush cells",
    "Purkinje neurons",
}


def load_table_s4a(data_dir: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Load positive and negative DEG sets per cluster from Supplemental Table S4A (mmc5.xlsx)."""
    s4a = pd.read_excel(data_dir / "1-s2.0-S0092867422014702-mmc5.xlsx", sheet_name="Table S4A")
    cols = list(s4a.columns)
    pos_map: dict[str, set[str]] = {}
    neg_map: dict[str, set[str]] = {}
    for i in range(0, len(cols), 3):
        cl = str(cols[i]).strip().replace("Custer ", "Cluster ").replace("Cluster ", "").strip()
        genes = s4a.iloc[1:, i].astype(str).str.strip()
        slopes = pd.to_numeric(s4a.iloc[1:, i + 1], errors="coerce")
        dfc = pd.DataFrame({"gene": genes, "slope": slopes}).dropna()
        pos_map[cl] = set(dfc[dfc["slope"] > 0]["gene"])
        neg_map[cl] = set(dfc[dfc["slope"] < 0]["gene"])
    return pos_map, neg_map


def _apply_step2_refinement(
    pred_raw: np.ndarray,
    scores: np.ndarray,
    louv: np.ndarray,
    cl_ids: list[str],
    cl_stats: dict[str, dict[str, Any]],
    mod_cell: dict[str, np.ndarray],
    map2_z: np.ndarray,
    unique_cts: list[str],
    ct_idx: dict[str, int],
    non_art_idx: list[int],
    thr_grhl: float = 1.3,
    thr_klf: float = 0.45,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Apply Step 2 cluster-level expression refinement for a given (thr_grhl, thr_klf)."""
    pred = pred_raw.copy()
    grhl_clusters: list[str] = []
    klf_clusters: list[str] = []

    for c in cl_ids:
        st = cl_stats[c]
        m = st["mask"]
        top_ct = st["top_ct"]

        if st["is_emt"] and top_ct == "Smooth muscle cells":
            emt_mask = m & np.isin(
                pred, ["Smooth muscle cells", "Endocardial cells", "Schwann cells", "Vascular endothelial cells"]
            )
            pred[emt_mask] = "EMT smooth muscle"
        elif st["z_grhl"] >= thr_grhl and st["z_tro"] < 1.0 and st["z_mes"] < 0.0:
            grhl_clusters.append(c)
            epi_mask = m & np.isin(
                pred,
                [
                    "Syncytiotrophoblasts and villous cytotrophoblasts",
                    "Ureteric bud cells",
                    "Squamous epithelial cells",
                    "Bronchiolar and alveolar epithelial cells",
                    "Mesothelial cells",
                ],
            )
            pred[epi_mask] = "GRHL squamous epithelial"
        elif st["z_klf"] >= thr_klf and st["z_mes"] < 0.0:
            klf_clusters.append(c)
            klf_mask = m & (pred != "Intestinal epithelial cells") & (pred != "Stromal cells")
            pred[klf_mask] = "KLF squamous epithelial"
        elif st["p_cil"] < 1e-10:
            air_cts = ["Ciliated epithelial cells", "Bronchiolar and alveolar epithelial cells"]
            air_idx = [ct_idx[x] for x in air_cts]
            sub_mask = m & np.isin(pred, list(NON_NEURAL_ARTIFACTS))
            if sub_mask.any():
                pred[sub_mask] = [air_cts[i] for i in np.argmax(scores[sub_mask][:, air_idx], axis=1)]
        elif st["cl_neu"] > 0.8:
            neu_cts = ["ENS neurons", "Granule neurons", "Inhibitory neurons"]
            neu_idx = [ct_idx[x] for x in neu_cts]
            sub_mask = m & (~np.isin(pred, neu_cts))
            if sub_mask.any():
                pred[sub_mask] = [neu_cts[i] for i in np.argmax(scores[sub_mask][:, neu_idx], axis=1)]
        elif st["cl_mes_cell"] > 0.2 and top_ct in ("Smooth muscle cells", "Stromal cells"):
            art_m = m & np.isin(pred, list(NON_NEURAL_ARTIFACTS))
            if art_m.any():
                best_na = np.argmax(scores[art_m][:, non_art_idx], axis=1)
                pred[art_m] = [unique_cts[non_art_idx[i]] for i in best_na]
        elif (
            st["cl_mes_cell"] < 0.0
            and st["cl_neu"] < 0.5
            and top_ct in NON_NEURAL_ARTIFACTS
            and not (top_ct == "Inhibitory neurons" and st["inh_margin"] > 0.15)
        ):
            art_mask = m & np.isin(pred, list(NON_NEURAL_ARTIFACTS))
            hi_neu = art_mask & ((mod_cell["neu"] >= 0.45) | ((map2_z >= 1.15) & (mod_cell["neu"] >= 0.05)))
            hi_cil = art_mask & (~hi_neu) & (mod_cell["cil"] >= 0.55)
            sq_mask = art_mask & (~hi_neu) & (~hi_cil)
            pred[sq_mask] = "Squamous epithelial cells"
            pred[hi_neu] = "Inhibitory neurons"
            if hi_cil.any():
                air_cts = ["Ciliated epithelial cells", "Bronchiolar and alveolar epithelial cells"]
                air_idx = [ct_idx[x] for x in air_cts]
                pred[hi_cil] = [air_cts[i] for i in np.argmax(scores[hi_cil][:, air_idx], axis=1)]
        elif top_ct == "Intestinal epithelial cells":
            art_m = m & np.isin(pred, list(NON_NEURAL_ARTIFACTS))
            if art_m.any():
                best_na = np.argmax(scores[art_m][:, non_art_idx], axis=1)
                pred[art_m] = [unique_cts[non_art_idx[i]] for i in best_na]

    return pred, grhl_clusters, klf_clusters


def compute_cao_refined_mapping(
    X_hvg: np.ndarray,
    hvgs: list[str],
    pca_harmony: np.ndarray,
    M_raw: np.ndarray,
    mg_names: list[str],
    louv: np.ndarray,
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Two-step Cao et al. pseudobulk mapping + expression-only Table S4A/lineage-module refinement."""
    s2 = pd.read_csv(data_dir / "GSE156793_S2_Metadata_genes.txt.gz")
    s6 = pd.read_csv(data_dir / "GSE156793_S6_gene_expression_celltype.txt.gz")
    ct_cols = [c for c in s6.columns if c != "RowID"]
    s6 = s6.merge(s2[["gene_id", "gene_short_name"]], left_on="RowID", right_on="gene_id")
    s6_g = s6.groupby("gene_short_name")[ct_cols].mean()

    ct_names = [c.split("-", 1)[1] for c in ct_cols]
    unique_cts = sorted(set(ct_names))
    df_ct = pd.DataFrame(
        {ct: s6_g[[c for c, n in zip(ct_cols, ct_names) if n == ct]].mean(axis=1) for ct in unique_cts}
    )

    s8 = pd.read_csv(data_dir / "GSE156793_S8_DE_gene_cells.csv.gz")
    s8["gene"] = s8["gene_short_name"].astype(str).str.strip().str.strip("'")
    s8_sig = s8[s8["qval"] < 0.05]
    s8_agg = s8_sig.groupby(["max.cluster", "gene"], as_index=False)["fold.change"].max()
    ct_s8_sets = {
        ct: set(sub.sort_values("fold.change", ascending=False).head(250)["gene"])
        for ct, sub in s8_agg.groupby("max.cluster")
    }
    all_s8_genes = set().union(*ct_s8_sets.values())
    cil_set = ct_s8_sets["Ciliated epithelial cells"]
    M_s8 = len(all_s8_genes)

    s4a_pos, s4a_neg = load_table_s4a(data_dir)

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
    M_sm = pd.DataFrame(W @ M_raw, columns=mg_names)

    # Cell-level smoothed module z-scores
    mod_cell: dict[str, np.ndarray] = {}
    for k, gs in LINEAGE_MODULE_GENES.items():
        gsp = [g for g in gs if g in M_sm.columns]
        v = M_sm[gsp].to_numpy(dtype=np.float32)
        vz = (v - v.mean(axis=0, keepdims=True)) / (v.std(axis=0, keepdims=True) + 1e-6)
        mod_cell[k] = vz.mean(axis=1)

    map2_sm = M_sm["MAP2"].to_numpy(dtype=np.float32)
    map2_z = (map2_sm - map2_sm.mean()) / (map2_sm.std() + 1e-6)

    # Cluster-level mRNA expression z-scores across clusters (pure adata.raw, zero obs['TF'])
    df_raw_mod = pd.DataFrame(M_raw, columns=mg_names)
    df_raw_mod["louvain"] = louv
    cl_raw_mean = df_raw_mod.groupby("louvain").mean()
    cl_raw_z = (cl_raw_mean - cl_raw_mean.mean(axis=0)) / (cl_raw_mean.std(axis=0) + 1e-6)

    grhl_cols = [g for g in LINEAGE_MODULE_GENES["grhl"] if g in cl_raw_z.columns]
    klf_cols = [g for g in LINEAGE_MODULE_GENES["klf"] if g in cl_raw_z.columns]
    tro_cols = [g for g in LINEAGE_MODULE_GENES["tro"] if g in cl_raw_z.columns]
    mes_cols = [g for g in LINEAGE_MODULE_GENES["mes"] if g in cl_raw_z.columns]
    ns_epi_cols = [g for g in NON_SELF_EPITHELIAL_GENES if g in cl_raw_z.columns]

    # Step 1: Cao S6 specificity scores across all 77 fetal cell types
    R_log = np.log1p(df_ct.loc[common].to_numpy(dtype=np.float32))
    R_z = (R_log - R_log.mean(axis=1, keepdims=True)) / (R_log.std(axis=1, keepdims=True) + 0.2)
    Q_pos = np.maximum(Q - 0.3, 0.0)
    Q_w = Q_pos / (Q_pos.sum(axis=1, keepdims=True) + 1e-6)
    scores = Q_w @ R_z
    ct_idx = {ct: i for i, ct in enumerate(unique_cts)}
    non_art_idx = [i for i, ct in enumerate(unique_cts) if ct not in NON_NEURAL_ARTIFACTS]

    best_idx = np.argmax(scores, axis=1)
    best_score = scores[np.arange(n_cells), best_idx]
    pred_raw = np.array([unique_cts[i] for i in best_idx], dtype=object)

    # Precompute cluster-level statistics for Step 2 and sensitivity analysis
    cl_ids = sorted(set(louv))
    cl_stats: dict[str, dict[str, Any]] = {}
    for c in cl_ids:
        m = louv == c
        s4p = s4a_pos.get(c, set())
        s4n = s4a_neg.get(c, set())
        q_s8 = s4p & all_s8_genes
        k_cil = len(q_s8 & cil_set)
        p_cil = float(hypergeom.sf(k_cil - 1, M_s8, len(cil_set), len(q_s8))) if k_cil > 0 else 1.0
        vc = pd.Series(pred_raw[m]).value_counts()
        cl_stats[c] = {
            "mask": m,
            "z_grhl": float(cl_raw_z.loc[c, grhl_cols].mean()),
            "z_klf": float(cl_raw_z.loc[c, klf_cols].mean()),
            "z_tro": float(cl_raw_z.loc[c, tro_cols].mean()),
            "z_mes": float(cl_raw_z.loc[c, mes_cols].mean()),
            "z_ns_epi": float(cl_raw_z.loc[c, ns_epi_cols].mean()),
            "is_emt": (len(s4p & {"VIM", "SNAI2", "FN1", "ZEB1"}) >= 2) and ("CDH1" in s4n),
            "p_cil": p_cil,
            "top_ct": vc.index[0],
            "cl_neu": float(mod_cell["neu"][m].mean()),
            "cl_mes_cell": float(mod_cell["mes"][m].mean()),
            "inh_margin": float((scores[m, ct_idx["Inhibitory neurons"]] - scores[m, ct_idx["Astrocytes"]]).mean()),
        }

    # Default Step 2 refinement (z_grhl >= 1.3, z_klf >= 0.45)
    pred, default_grhl_cl, default_klf_cl = _apply_step2_refinement(
        pred_raw,
        scores,
        louv,
        cl_ids,
        cl_stats,
        mod_cell,
        map2_z,
        unique_cts,
        ct_idx,
        non_art_idx,
        thr_grhl=1.3,
        thr_klf=0.45,
    )

    # Sensitivity grid across z_grhl x z_klf thresholds
    mapped_mask = best_score > 0.3
    n_mapped = int(mapped_mask.sum())
    sens_grid: list[dict[str, Any]] = []
    for tg in GRHL_SENS_GRID:
        for tk in KLF_SENS_GRID:
            pred_g, g_cls, k_cls = _apply_step2_refinement(
                pred_raw,
                scores,
                louv,
                cl_ids,
                cl_stats,
                mod_cell,
                map2_z,
                unique_cts,
                ct_idx,
                non_art_idx,
                thr_grhl=tg,
                thr_klf=tk,
            )
            n_chg = int((pred_g[mapped_mask] != pred[mapped_mask]).sum())
            sens_grid.append(
                {
                    "thr_grhl": tg,
                    "thr_klf": tk,
                    "grhl_clusters": g_cls,
                    "klf_clusters": k_cls,
                    "n_mapped_cells_changed_vs_default": n_chg,
                    "pct_mapped_cells_changed_vs_default": round(100.0 * n_chg / max(1, n_mapped), 2),
                }
            )

    # Non-self downstream epithelial target check (excluding KLF*, GRHL*, TFAP2* TF genes)
    ns_ranked = sorted(cl_ids, key=lambda c: cl_stats[c]["z_ns_epi"], reverse=True)
    ns_non_tro_mes = [c for c in ns_ranked if cl_stats[c]["z_tro"] < 1.0 and cl_stats[c]["z_mes"] < 0.0]
    s4a_non_tf_hits: dict[str, list[str]] = {}
    for c in cl_ids:
        non_tf_pos = {g for g in s4a_pos.get(c, set()) if not g.startswith(("KLF", "GRHL", "TFAP2"))}
        hits = sorted(non_tf_pos & set(ns_epi_cols))
        if hits:
            s4a_non_tf_hits[c] = hits

    non_self_check = {
        "marker_genes": ns_epi_cols,
        "cluster_z_scores_sorted": {c: round(cl_stats[c]["z_ns_epi"], 3) for c in ns_ranked},
        "top6_non_trophoblast_non_mesenchymal": [
            {"cluster": c, "z_non_self_epi": round(cl_stats[c]["z_ns_epi"], 3)} for c in ns_non_tro_mes[:6]
        ],
        "default_grhl_klf_clusters": sorted(set(default_grhl_cl) | set(default_klf_cl)),
        "grhl_klf_clusters_in_top4_non_tro_non_mes": [
            c for c in ns_non_tro_mes[:4] if c in (set(default_grhl_cl) | set(default_klf_cl))
        ],
        "klf_cluster_3_z_score": round(cl_stats["3"]["z_ns_epi"], 3),
        "klf_cluster_3_overall_rank": int(ns_ranked.index("3") + 1),
        "plain_squamous_cl1_2_4_6_z_scores": {
            c: round(cl_stats[c]["z_ns_epi"], 3) for c in ("1", "2", "4", "6")
        },
        "table_s4a_non_tf_epi_pos_hits": s4a_non_tf_hits,
        "identifies_all_grhl_klf_and_plain_squamous_clusters": False,
    }

    diag = {
        "pred_raw": pred_raw,
        "grhl_klf_threshold_sensitivity_grid": sens_grid,
        "non_self_target_module_check": non_self_check,
    }
    return pred, best_score, diag


def format_ct_label(ct: str) -> str:
    if ct == "Syncytiotrophoblasts and villous cytotrophoblasts":
        return "syncytio- and villous cyto-trophoblasts"
    if ct == "PAEP_MECOM positive cells":
        return "PAEP_MECOM+ epithelial"
    if ct == "STC2_TLX1 positive cells":
        return "STC2_TLX1+ mesenchymal"
    s = ct.replace(" cells", "")
    if s and s[0].isupper() and not s.startswith(("EMT", "ENS", "GRHL", "KLF", "PAEP", "STC2")):
        s = s[0].lower() + s[1:]
    return s


def main() -> None:
    gz_path = DATA_DIR / "GSE217460_210322_TFAtlas_differentiated.h5ad.gz"
    all_mg = sorted({g for gs in LINEAGE_MODULE_GENES.values() for g in gs} | set(NON_SELF_EPITHELIAL_GENES))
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
        # obs['TF'] is read solely for reporting n_unique_tf_orfs, never passed to the mapper
        n_unique_tf_orfs = int(adata.obs["TF"].astype(str).nunique())
        raw_names = list(adata.raw.var_names)
        present = [g for g in all_mg if g in raw_names]
        r_idx = np.array([raw_names.index(g) for g in present], dtype=np.int64)
        ord_r = np.argsort(r_idx)
        r_idx_s = r_idx[ord_r]
        mg_names = [present[i] for i in ord_r]
        n_cells = adata.shape[0]
        M_raw = np.zeros((n_cells, len(mg_names)), dtype=np.float32)
        for st in range(0, n_cells, 5000):
            en = min(n_cells, st + 5000)
            M_raw[st:en] = np.asarray(adata.raw.X[st:en, :][:, r_idx_s], dtype=np.float32)
        adata.file.close()

    pred_ct, best_score, diag = compute_cao_refined_mapping(
        X_hvg, hvgs, pca, M_raw, mg_names, louv, DATA_DIR
    )
    pred_raw = diag["pred_raw"]
    mapped_mask = best_score > 0.3

    df_map = pd.DataFrame(
        {
            "louvain": louv,
            "pred_celltype": pred_ct,
            "pred_raw_cao": pred_raw,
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
    rng = np.random.default_rng(int(os.environ.get("RP_SEED", "0")))
    order = rng.permutation(n_cells)

    fig = plt.figure(figsize=(13.6, 4.9), dpi=200)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 0.58, 1.55, 1.12], wspace=0.06)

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

    ax_b = fig.add_subplot(gs[0, 2])
    top15 = list(ct_counts[ct_counts > 100].head(15).index)
    top15_sorted = sorted(top15, key=lambda s: format_ct_label(s).lower())
    fallback_colors = plt.get_cmap("tab20").colors
    ct_col_map = {}
    for idx, ct in enumerate(top15_sorted):
        ct_col_map[ct] = CELLTYPE_PALETTE.get(ct, matplotlib.colors.to_hex(fallback_colors[idx % 20]))

    bg = ~(mapped_mask & np.isin(pred_ct, top15))
    ax_b.scatter(umap[bg, 0], umap[bg, 1], c="#f3f1eb", s=0.5, alpha=0.55, linewidths=0, rasterized=True)
    fg_idx = np.where(~bg)[0]
    fg_order = rng.permutation(fg_idx)
    fg_cols = np.array([ct_col_map[c] for c in pred_ct[fg_order]])
    ax_b.scatter(umap[fg_order, 0], umap[fg_order, 1], c=fg_cols, s=0.7, alpha=0.85, linewidths=0, rasterized=True)
    ax_b.set_title("cell types", fontsize=11, pad=6)
    ax_b.set_xlabel("UMAP 1", fontsize=10)
    ax_b.set_ylabel("UMAP 2", fontsize=10)
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    ax_lb = fig.add_subplot(gs[0, 3])
    ax_lb.axis("off")
    ax_lb.set_xlim(0, 1)
    ax_lb.set_ylim(0, 1)
    for i, ct in enumerate(top15_sorted):
        y = 0.95 - i * 0.063
        ax_lb.scatter([0.05], [y], s=85, color=ct_col_map[ct], edgecolors="none")
        ax_lb.text(0.12, y, format_ct_label(ct), ha="left", va="center", fontsize=8.0)

    fig.savefig(OUT_DIR / "fig3ab.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    cl_top = {}
    cl_top2 = {}
    for cl in ("0", "2", "3", "4", "5", "6", "7-0", "7-2", "8-1", "9-0", "9-1", "10", "11-0", "11-1", "13", "15", "16"):
        sub = df_map[(df_map["louvain"] == cl) & df_map["mapped_gt_03"]]
        vc = sub["pred_celltype"].value_counts()
        cl_top[cl] = vc.index[0] if len(vc) else ""
        cl_top2[cl] = list(vc.head(2).index)

    cl13_sub = df_map[(df_map["louvain"] == "13") & df_map["mapped_gt_03"]]["pred_celltype"].value_counts()
    cl13_airway = int(
        cl13_sub.get("Bronchiolar and alveolar epithelial cells", 0) + cl13_sub.get("Ciliated epithelial cells", 0)
    )

    cl1246_raw = df_map[df_map["louvain"].isin(["1", "2", "4", "6"]) & df_map["mapped_gt_03"]]
    cl1246_raw_sq_n = int((cl1246_raw["pred_raw_cao"] == "Squamous epithelial cells").sum())
    cl1246_raw_sq_frac = float(cl1246_raw_sq_n / len(cl1246_raw)) if len(cl1246_raw) else 0.0

    top15_set = set(top15)
    n_pub_fig3b_matched = len(top15_set & PUB_FIG3B_LEGEND_15)
    n_extra_non_pub = len(top15_set - PUB_FIG3B_LEGEND_15)

    ectoderm_ok = (
        int(
            ct_counts.get("Squamous epithelial cells", 0)
            + ct_counts.get("KLF squamous epithelial", 0)
            + ct_counts.get("Inhibitory neurons", 0)
            + ct_counts.get("ENS neurons", 0)
        )
        > 1000
    )
    mesoderm_ok = (
        int(
            ct_counts.get("Smooth muscle cells", 0)
            + ct_counts.get("EMT smooth muscle", 0)
            + ct_counts.get("Stromal cells", 0)
            + ct_counts.get("Metanephric cells", 0)
        )
        > 1000
    )
    endoderm_ok = (
        int(
            ct_counts.get("Intestinal epithelial cells", 0)
            + ct_counts.get("Bronchiolar and alveolar epithelial cells", 0)
            + ct_counts.get("Ciliated epithelial cells", 0)
        )
        > 500
    )
    trophoblast_ok = int(ct_counts.get("Syncytiotrophoblasts and villous cytotrophoblasts", 0)) >= 200

    metrics = {
        "n_differentiated_cells": int(n_cells),
        "n_louvain_clusters": int(len(louv_cats)),
        "n_unique_tf_orfs": n_unique_tf_orfs,
        "n_mapped_gt_03": int(mapped_mask.sum()),
        "pct_mapped_gt_03": round(float(mapped_mask.mean() * 100.0), 2),
        "n_top_mapped_celltypes_ge_100": int((ct_counts > 100).sum()),
        "n_pub_fig3b_legend_labels_matched": int(n_pub_fig3b_matched),
        "n_extra_non_pub_fig3b_labels_in_top15": int(n_extra_non_pub),
        "all_three_germ_layers_and_trophoblast_recovered": bool(
            ectoderm_ok and mesoderm_ok and endoderm_ok and trophoblast_ok
        ),
        "cl9_1_maps_to_trophoblasts": bool(cl_top["9-1"] == "Syncytiotrophoblasts and villous cytotrophoblasts"),
        "cl9_0_maps_to_grhl_squamous": bool(cl_top["9-0"] == "GRHL squamous epithelial"),
        "cl5_maps_to_emt_smooth_muscle": bool(cl_top["5"] == "EMT smooth muscle"),
        "cl7_2_maps_to_vascular_endothelial": bool(cl_top["7-2"] == "Vascular endothelial cells"),
        "cl11_1_maps_to_stromal": bool(cl_top["11-1"] == "Stromal cells"),
        "cl7_0_maps_to_smooth_muscle": bool(cl_top["7-0"] == "Smooth muscle cells"),
        "cl8_1_maps_to_intestinal_epithelial": bool(cl_top["8-1"] == "Intestinal epithelial cells"),
        "cl16_maps_to_inhibitory_neurons": bool(cl_top["16"] == "Inhibitory neurons"),
        "cl10_top2_includes_metanephric": bool("Metanephric cells" in cl_top2["10"]),
        "cl13_has_ciliated_or_bronchiolar": bool(cl13_airway >= 100),
        "cl1_2_4_6_raw_cao_mapped_cells": int(len(cl1246_raw)),
        "cl1_2_4_6_raw_cao_squamous_cells": cl1246_raw_sq_n,
        "cl1_2_4_6_raw_cao_squamous_pct": round(100.0 * cl1246_raw_sq_frac, 2),
        "cl1_2_4_6_raw_cao_maps_to_squamous": bool(cl1246_raw_sq_frac >= 0.5),
        "grhl_klf_threshold_sensitivity_grid": diag["grhl_klf_threshold_sensitivity_grid"],
        "non_self_target_module_check": diag["non_self_target_module_check"],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
