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
from typing import Any

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.neighbors import NearestNeighbors

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_ORDER = [
    "6", "4", "2", "1", "15", "13", "10", "9-0", "9-1", "7-2", "7-1", "7-0",
    "12-0", "5", "12-1", "11-0", "11-1", "0", "3", "9-2", "14", "8-1", "8-0", "16", "17",
]

MIN_CLUSTER_TF_CELLS = 5

PUB_FIG3D_COLUMNS_16 = [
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
]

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

LINEAGE_COLUMN_ORDER = [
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
    "Metanephric cells",
    "Ureteric bud cells",
    "PAEP_MECOM positive cells",
]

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


def select_top5_rows(pct_df: pd.DataFrame, col_order: list[str], thresh: float = 5.0) -> list[str]:
    """Select up to 5 most enriched TF ORFs > thresh% per cluster column (Panel 3C)."""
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


def select_peak_rows(pct_df: pd.DataFrame, col_order: list[str], thresh: float = 5.0) -> list[str]:
    """Assign each TF ORF to its primary peak column among displayed cell types, taking top 5 > thresh% (Panel 3D)."""
    sub = pct_df.reindex(columns=col_order, fill_value=0.0)
    peak_col = sub.idxmax(axis=1)
    peak_val = sub.max(axis=1)
    selected: list[str] = []
    seen: set[str] = set()
    for col in col_order:
        mask = (peak_col == col) & (peak_val > thresh)
        s = sub.loc[mask, col].sort_values(ascending=False).head(5)
        for tf in s.index:
            if tf not in seen:
                selected.append(tf)
                seen.add(tf)
    return selected


def format_ct_col(ct: str) -> str:
    if ct == "Syncytiotrophoblasts and villous cytotrophoblasts":
        return "syncytio- and villous cyto-trophoblast"
    if ct == "STC2_TLX1 positive cells":
        return "STC2_TLX1+ mesenchymal"
    if ct == "PAEP_MECOM positive cells":
        return "PAEP_MECOM+ epithelial"
    s = ct.replace(" cells", "")
    if s and s[0].isupper() and not s.startswith(("EMT", "ENS", "GRHL", "KLF", "PAEP", "STC2")):
        s = s[0].lower() + s[1:]
    return s


def main() -> None:
    iso_map = load_isoform_map(DATA_DIR)
    all_mg = sorted({g for gs in LINEAGE_MODULE_GENES.values() for g in gs} | set(NON_SELF_EPITHELIAL_GENES))

    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        tmp_p = Path(tmp)
        p_all = tmp_p / "TFAtlas_sub_raw.h5ad"
        with gzip.open(DATA_DIR / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz", "rb") as fi, open(p_all, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        a_all = ad.read_h5ad(p_all, backed="r")
        tf_total_counts = a_all.obs["TF"].astype(str).value_counts()
        n_atlas_cells = int(a_all.shape[0])
        a_all.file.close()
        p_all.unlink()

        p_diff = tmp_p / "TFAtlas_diff.h5ad"
        with gzip.open(DATA_DIR / "GSE217460_210322_TFAtlas_differentiated.h5ad.gz", "rb") as fi, open(p_diff, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        a_d = ad.read_h5ad(p_diff, backed="r")
        X_hvg = np.asarray(a_d.X[:], dtype=np.float32)
        hvgs = list(a_d.var_names)
        pca = np.asarray(a_d.obsm["X_pca_harmony"], dtype=np.float32)
        tfs = a_d.obs["TF"].astype(str).to_numpy()
        louv = a_d.obs["louvain"].astype(str).to_numpy()
        raw_names = list(a_d.raw.var_names)
        present = [g for g in all_mg if g in raw_names]
        r_idx = np.array([raw_names.index(g) for g in present], dtype=np.int64)
        ord_r = np.argsort(r_idx)
        r_idx_s = r_idx[ord_r]
        mg_names = [present[i] for i in ord_r]
        n_diff = a_d.shape[0]
        M_raw = np.zeros((n_diff, len(mg_names)), dtype=np.float32)
        for st in range(0, n_diff, 5000):
            en = min(n_diff, st + 5000)
            M_raw[st:en] = np.asarray(a_d.raw.X[st:en, :][:, r_idx_s], dtype=np.float32)
        a_d.file.close()
        p_diff.unlink()

    # Panel C: % of total TF Atlas cells per Louvain cluster (require >= 5 cells in cluster)
    ct_c = pd.crosstab(pd.Series(tfs, name="TF"), pd.Series(louv, name="louvain"))
    denom_c = tf_total_counts.reindex(ct_c.index).astype(float)
    pct_c = ct_c.div(denom_c, axis=0) * 100.0
    pct_c = pct_c.where(ct_c >= MIN_CLUSTER_TF_CELLS, 0.0)
    pct_c = pct_c.reindex(columns=CLUSTER_ORDER, fill_value=0.0)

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

    # Panel D: % of total TF Atlas cells per nominated cell type (score > 0.3; mapper uses zero obs['TF'])
    pred_ct, best_score, diag = compute_cao_refined_mapping(
        X_hvg, hvgs, pca, M_raw, mg_names, louv, DATA_DIR
    )
    mapped = best_score > 0.3
    ct_counts = pd.Series(pred_ct[mapped]).value_counts()

    ct_d = pd.crosstab(
        pd.Series(tfs[mapped], name="TF"),
        pd.Series(pred_ct[mapped], name="celltype"),
    )
    denom_d = tf_total_counts.reindex(ct_d.index).astype(float)
    pct_d_all = ct_d.div(denom_d, axis=0) * 100.0
    pct_d_all = pct_d_all.where(ct_d >= MIN_CLUSTER_TF_CELLS, 0.0)

    top16_raw = list(ct_counts.head(16).index)
    order_rank = {ct: i for i, ct in enumerate(LINEAGE_COLUMN_ORDER)}
    top16_cts = sorted(top16_raw, key=lambda c: (order_rank.get(c, 999), -int(ct_counts.get(c, 0))))

    pct_d = pct_d_all.reindex(columns=top16_cts, fill_value=0.0)
    rows_d = select_peak_rows(pct_d, top16_cts, thresh=5.0)
    mat_d_df = pct_d.loc[rows_d, top16_cts].copy()
    mat_d_df.index = [iso_map.get(t, t) for t in mat_d_df.index]
    mat_d_df.columns = [format_ct_col(c) for c in mat_d_df.columns]
    mat_d_df.to_csv(OUT_DIR / "fig3d_celltype_tf_percentages.csv")

    # Plot side-by-side heatmaps with interpolation="none"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 12.2), dpi=200, gridspec_kw={"wspace": 0.42})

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

    ax_d = axes[1]
    im_d = ax_d.imshow(mat_d_df.to_numpy(dtype=float), cmap="Reds", vmin=0.0, vmax=30.0, aspect="auto", interpolation="none")
    ax_d.set_yticks(np.arange(len(mat_d_df)))
    ax_d.set_yticklabels(mat_d_df.index, fontstyle="italic", fontsize=8.5)
    ax_d.set_xticks(np.arange(len(mat_d_df.columns)))
    ax_d.set_xticklabels(mat_d_df.columns, rotation=90, fontsize=8.5)
    ax_d.set_xlabel("cell types", fontsize=10)
    ax_d.set_title("D  TF ORF enrichment per nominated cell type", fontsize=10.5, loc="left", pad=8)
    ax_d.tick_params(length=0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    cbar_d = fig.colorbar(im_d, ax=ax_d, orientation="horizontal", fraction=0.032, pad=0.28, ticks=[0, 10, 20, 30])
    cbar_d.set_label("percent cells with TF ORF", fontsize=9)
    cbar_d.outline.set_visible(False)

    fig.savefig(OUT_DIR / "fig3cd.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    cl2_top5 = [iso_map.get(t, t) for t in pct_c["2"].sort_values(ascending=False).head(5).index]
    cl0_top5 = [iso_map.get(t, t) for t in pct_c["0"].sort_values(ascending=False).head(5).index]
    cl81_top5 = [iso_map.get(t, t) for t in pct_c["8-1"].sort_values(ascending=False).head(5).index]

    def top5_gt5_for(ct_name: str) -> list[str]:
        if ct_name not in pct_d.columns:
            return []
        s = pct_d[ct_name]
        s = s[s > 5.0].sort_values(ascending=False).head(5)
        return [iso_map.get(t, t) for t in s.index]

    n_pub_3d_cols = len(set(top16_cts) & set(PUB_FIG3D_COLUMNS_16))
    matched_pairing_names = [
        ct_name
        for ct_name, prefixes in PUB_FIG3D_DRIVER_PAIRINGS_15.items()
        if any(x.startswith(prefixes) for x in top5_gt5_for(ct_name))
    ]

    metrics = {
        "n_atlas_cells": n_atlas_cells,
        "n_tfs_gt_5pct_in_any_cluster": int(len(gt5_tfs)),
        "ami_gt5_tfs": round(ami_gt5, 4),
        "ami_top5_plotted_tfs": round(ami_top5, 4),
        "n_rows_fig3c": int(len(rows_c)),
        "n_rows_fig3d": int(len(rows_d)),
        "n_pub_fig3d_columns_in_top16": int(n_pub_3d_cols),
        "n_pub_fig3d_driver_pairings_matched": int(len(matched_pairing_names)),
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
        "pax5_or_pax2_top_in_squamous_epithelial": bool(
            any(x.startswith(("PAX5-", "PAX2-")) for x in top5_gt5_for("Squamous epithelial cells"))
        ),
        "ptf1a_top_in_emt_smooth_muscle": bool(
            any(x.startswith("PTF1A-") for x in top5_gt5_for("EMT smooth muscle"))
        ),
        "grhl_klf_threshold_sensitivity_grid": diag["grhl_klf_threshold_sensitivity_grid"],
        "non_self_target_module_check": diag["non_self_target_module_check"],
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
