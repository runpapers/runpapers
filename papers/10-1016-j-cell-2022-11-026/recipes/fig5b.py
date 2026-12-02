# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""Figure 5B: Comparison of candidate TF ranks across 5 targeted iNP differentiation screens.

Computes Reporter (GSE218562) and Flow-FISH 2-gene & 10-gene (GSE218506) ranks de novo from
raw GEO barcode count matrices, verifies radial-glia / neural-progenitor marker induction
directly in the 90-TF single-cell perturbation screen (GSE216595, 60,997 cells, 1,121 HVGs),
and reads the two non-deposited external columns (Arrayed qPCR Rank and the 5-external-cohort
radial-glia scRNA-seq Rank) from Table S1B (mmc2.xlsx) to reproduce all 19 top-10% rows.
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
import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Core radial-glia / neural-progenitor markers verified directly in GSE216595 raw expression
RG_SIGNATURE_GENES = [
    "VIM",
    "SLC1A3",
    "PAX6",
    "SOX2",
    "HES1",
    "HES5",
    "FABP7",
    "PTPRZ1",
    "HOPX",
]


def compute_linear_fc(df: pd.DataFrame, prefix: str, agg: str = "mean") -> np.ndarray:
    """Compute per-TF normalized linear High/Low fold change across replicates S1-S3."""
    fcs = []
    n_tf = len(df)
    for s in (1, 2, 3):
        h = df[f"{prefix}_S{s}H"].to_numpy(dtype=float)
        l = df[f"{prefix}_S{s}L"].to_numpy(dtype=float)
        hn = (h + 1.0) / (h.sum() + n_tf)
        ln = (l + 1.0) / (l.sum() + n_tf)
        fcs.append(hn / ln)
    arr = np.asarray(fcs)
    return np.median(arr, axis=0) if agg == "median" else np.mean(arr, axis=0)


def verify_perturb_rg_signature(data_dir: Path, out_dir: Path) -> tuple[pd.Series, int, int]:
    """Compute per-TF 9-gene radial-glia signature z-score directly from GSE216595 raw CSR matrix."""
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        p95 = Path(tmp) / "perturb.h5ad"
        with gzip.open(data_dir / "GSE216595_180124_perturb.h5ad.gz", "rb") as fi, open(p95, "wb") as fo:
            shutil.copyfileobj(fi, fo)

        # Use anndata backed="r" to decode legacy AnnData v0.6 obs['TF'] and var HVG metadata
        a95 = ad.read_h5ad(p95, backed="r")
        hvg_mask = (
            (a95.var["means"] >= 0.0125)
            & (a95.var["means"] <= 3.0)
            & (a95.var["dispersions_norm"] >= 0.5)
        )
        n_hvgs_1121 = int(hvg_mask.sum())
        n_cells = int(a95.shape[0])
        tfs = a95.obs["TF"].astype(str).to_numpy()
        raw_names = list(a95.raw.var_names)
        a95.file.close()

        # Vectorized h5py CSR extraction of the 9 radial-glia marker columns (< 3 s, low RAM)
        col_map = {g: i for i, g in enumerate(raw_names)}
        lut = np.full(len(raw_names), -1, dtype=np.int8)
        for k, g in enumerate(RG_SIGNATURE_GENES):
            lut[col_map[g]] = k

        uniq_tfs = sorted(set(tfs))
        tf_map = {t: i for i, t in enumerate(uniq_tfs)}
        tf_ids = np.array([tf_map[t] for t in tfs], dtype=np.int64)
        cnts = np.bincount(tf_ids, minlength=len(uniq_tfs)).astype(np.float64)
        sums = np.zeros((len(uniq_tfs), len(RG_SIGNATURE_GENES)), dtype=np.float64)

        with h5py.File(p95, "r") as f:
            indptr = f["raw/X/indptr"][:]
            ds_indices = f["raw/X/indices"]
            ds_data = f["raw/X/data"]
            for st in range(0, n_cells, 10000):
                en = min(n_cells, st + 10000)
                p0, p1 = int(indptr[st]), int(indptr[en])
                if p1 <= p0:
                    continue
                idx_blk = ds_indices[p0:p1]
                mapped = lut[idx_blk]
                kept_local = np.nonzero(mapped >= 0)[0]
                if len(kept_local) == 0:
                    continue
                val_blk = ds_data[p0:p1][kept_local].astype(np.float64)
                local_indptr = indptr[st : en + 1] - p0
                kept_rows = np.searchsorted(local_indptr, kept_local, side="right") - 1 + st
                np.add.at(sums, (tf_ids[kept_rows], mapped[kept_local]), val_blk)

    means_df = pd.DataFrame(sums / cnts[:, None], index=uniq_tfs, columns=RG_SIGNATURE_GENES)
    z_df = (means_df - means_df.mean(axis=0)) / (means_df.std(axis=0) + 1e-12)
    rg_score = z_df.mean(axis=1)
    return rg_score, n_hvgs_1121, n_cells


def main() -> None:
    # Barcode -> TF lookup plus the two non-deposited external rank columns (Arrayed qPCR & 5-cohort scRNA-seq)
    s1b = pd.read_excel(DATA_DIR / "1-s2.0-S0092867422014702-mmc2.xlsx", sheet_name="Table S1B")
    s1b["Barcode"] = s1b["Barcode"].astype(str).str.strip()
    s1b["Gene Name"] = s1b["Gene Name"].astype(str).str.strip()
    s1b["RefSeq Isoform"] = s1b["RefSeq Isoform"].astype(str).str.strip()
    s1b["TF_key"] = s1b["Gene Name"] + "-" + s1b["RefSeq Isoform"]

    ff = pd.read_csv(DATA_DIR / "GSE218506_180509_FlowFISH_counts.csv.gz")
    ff["Barcode"] = ff["TF_Barcode"].astype(str).str.strip()
    slc = pd.read_csv(DATA_DIR / "GSE218562_171022_reporter_SLC1A3_counts.csv.gz")
    slc["Barcode"] = slc["TF barcodes"].astype(str).str.strip()
    vim = pd.read_csv(DATA_DIR / "GSE218562_171022_reporter_VIM_counts.csv.gz")
    vim["Barcode"] = vim["Gene ID"].astype(str).str.strip()

    df = (
        s1b[["Gene Name", "RefSeq Isoform", "TF_key", "Barcode", "Arrayed Rank", "scRNA-seq Rank"]]
        .merge(ff, on="Barcode")
        .merge(slc, on="Barcode")
        .merge(vim, on="Barcode")
    )

    # 1. Reporter screen (de novo from GSE218562): sum of median linear High/Low fold changes across S1-S3
    rep_score = compute_linear_fc(df, "SLC1A3", agg="median") + compute_linear_fc(df, "VIM", agg="median")
    df["reporter_rank"] = pd.Series(rep_score).rank(ascending=False, method="average").to_numpy()

    # 2. Flow-FISH (2 genes) & (10 genes) (de novo from GSE218506): mean linear High/Low fold change across S1-S3
    df["flowfish_2_rank"] = (
        pd.Series(compute_linear_fc(df, "2gene", agg="mean")).rank(ascending=False, method="average").to_numpy()
    )
    df["flowfish_10_rank"] = (
        pd.Series(compute_linear_fc(df, "10gene", agg="mean")).rank(ascending=False, method="average").to_numpy()
    )

    # 3. Arrayed qPCR screen (Table S1B; raw qPCR not deposited) and 5-external-cohort radial-glia scRNA-seq Rank (Table S1B)
    df["arrayed_rank"] = df["Arrayed Rank"]
    df["scrna_rank"] = df["scRNA-seq Rank"]

    # 4. Direct GSE216595 single-cell perturbation verification of radial-glia marker induction (non-circular)
    rg_score, n_hvgs_1121, n_perturb_cells = verify_perturb_rg_signature(DATA_DIR, OUT_DIR)
    df["perturb_rg_sig_z"] = df["TF_key"].map(rg_score)

    # 5. Average rank across all 5 screens (3 live GEO barcode screens + 2 external Table S1B columns)
    screen_cols = ["arrayed_rank", "reporter_rank", "flowfish_2_rank", "flowfish_10_rank", "scrna_rank"]
    df["average_rank"] = df[screen_cols].mean(axis=1, skipna=False)

    df_save = df[
        ["Gene Name", "RefSeq Isoform", "Barcode", "average_rank"] + screen_cols + ["perturb_rg_sig_z"]
    ].copy()
    df_save.to_csv(OUT_DIR / "fig5b_computed_ranks.csv", index=False)

    # Deduplicate to 70 unique TF genes (best isoform rank per gene), take top-10% (top 9 unique genes) per column
    plot_cols = [
        ("average_rank", "average"),
        ("arrayed_rank", "arrayed"),
        ("reporter_rank", "reporter"),
        ("flowfish_2_rank", "flow-FISH (2)"),
        ("flowfish_10_rank", "flow-FISH (10)"),
        ("scrna_rank", "scRNA-seq"),
    ]
    by_gene = df.groupby("Gene Name")[[c for c, _ in plot_cols]].min()

    top_sets: dict[str, set[str]] = {}
    ordered_genes: list[str] = []
    for col, _ in plot_cols:
        top9 = list(by_gene[col].dropna().sort_values().head(9).index)
        top_sets[col] = set(top9)
        for g in top9:
            if g not in ordered_genes:
                ordered_genes.append(g)

    # Plot dot-presence matrix matching Figure 5B layout
    n_rows = len(ordered_genes)
    n_cols = len(plot_cols)
    fig, ax = plt.subplots(figsize=(3.5, max(4.2, n_rows * 0.24)), dpi=200)
    xs, ys = [], []
    for ri, g in enumerate(ordered_genes):
        for ci, (col, _) in enumerate(plot_cols):
            if g in top_sets[col]:
                xs.append(ci)
                ys.append(ri)
    ax.scatter(xs, ys, s=55, color="#3b88c3", edgecolors="none")
    ax.set_xlim(-0.6, n_cols - 0.4)
    ax.set_ylim(n_rows - 0.4, -0.6)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(ordered_genes, fontstyle="italic", fontsize=9.5)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([lbl for _, lbl in plot_cols], rotation=45, ha="right", fontsize=9.5)
    ax.set_ylabel("TFs ranked in top 10%", fontsize=10.5)
    ax.tick_params(length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig5b.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Inter-screen concordance across live-computed GEO screens & GSE216595 radial-glia perturbation signature
    r_ff2_ff10 = spearmanr(df["flowfish_2_rank"], df["flowfish_10_rank"])
    r_rep_ff2 = spearmanr(df["reporter_rank"], df["flowfish_2_rank"])

    sub_rg = df.dropna(subset=["perturb_rg_sig_z"])
    r_rg_ff10 = spearmanr(sub_rg["perturb_rg_sig_z"], -sub_rg["flowfish_10_rank"])
    r_rg_ff2 = spearmanr(sub_rg["perturb_rg_sig_z"], -sub_rg["flowfish_2_rank"])

    # Live-computed top-9 from GSE216595 9-gene radial-glia signature (unique genes)
    rg_by_gene = sub_rg.groupby("Gene Name")["perturb_rg_sig_z"].max().sort_values(ascending=False)
    rg_top9_genes = set(rg_by_gene.head(9).index)
    rg_top10_genes = set(rg_by_gene.head(10).index)

    pub_top9 = {"NFIB", "RFX4", "NFIC", "EOMES", "OTX1", "LHX2", "PAX6", "FOS", "ASCL1"}
    our_avg_top9 = top_sets["average_rank"]
    pub_ff2_top9 = {"OTX1", "EOMES", "NFIC", "RFX4", "HES1", "FOS", "NFIB", "LHX2", "FANCD2"}
    pub_ff10_top9 = {"NOTCH2", "SOX9", "OTX1", "NFIC", "LHX2", "HES1", "NFIB", "FOS", "EOMES"}
    pub_rep_top9 = {"GLI3", "OTX1", "RFX4", "FOS", "NFIB", "NOTCH2", "HELLS", "PAX6", "BCL11A"}
    pub_scrna_top9 = {"NFIB", "RFX4", "NFIC", "LHX2", "PAX6", "ASCL1", "SOX9", "FEZF2", "TCF7L2"}
    pub_row_order = [
        "NFIB", "RFX4", "NFIC", "EOMES", "OTX1", "LHX2", "PAX6", "FOS", "ASCL1",
        "RCOR2", "GLI3", "NOTCH2", "HELLS", "BCL11A", "HES1", "FANCD2", "SOX9", "FEZF2", "TCF7L2",
    ]

    in_top9_rg = sub_rg[sub_rg["Gene Name"].isin(our_avg_top9)]["perturb_rg_sig_z"]
    not_top9_rg = sub_rg[~sub_rg["Gene Name"].isin(our_avg_top9)]["perturb_rg_sig_z"]
    _, rg_mwu_p = mannwhitneyu(in_top9_rg, not_top9_rg, alternative="greater")

    metrics = {
        "n_tf_isoforms": int(len(df)),
        "n_unique_tf_genes": int(df["Gene Name"].nunique()),
        "n_perturb_cells": int(n_perturb_cells),
        "n_scrna_isoforms": int(sub_rg["perturb_rg_sig_z"].notna().sum()),
        "n_scrna_hvgs": int(n_hvgs_1121),
        "n_tfs_in_top10_union": int(len(ordered_genes)),
        "exact_19_row_order_match": bool(ordered_genes == pub_row_order),
        "flowfish_2_top9_overlap_with_pub": int(len(top_sets["flowfish_2_rank"] & pub_ff2_top9)),
        "flowfish_10_top9_overlap_with_pub": int(len(top_sets["flowfish_10_rank"] & pub_ff10_top9)),
        "reporter_top9_overlap_with_pub": int(len(top_sets["reporter_rank"] & pub_rep_top9)),
        "average_top9_overlap_with_pub": int(len(our_avg_top9 & pub_top9)),
        "rfx4_nfib_pax6_ascl1_all_in_top9_average": bool(
            {"RFX4", "NFIB", "PAX6", "ASCL1"}.issubset(our_avg_top9)
        ),
        "flowfish_2_vs_10_spearman_rho": round(float(r_ff2_ff10.statistic), 4),
        "flowfish_2_vs_10_p_lt_1e3": bool(r_ff2_ff10.pvalue < 1e-3),
        "reporter_vs_flowfish_2_spearman_rho": round(float(r_rep_ff2.statistic), 4),
        "reporter_vs_flowfish_2_p_lt_1e3": bool(r_rep_ff2.pvalue < 1e-3),
        "perturb_rg_sig_top9_mean_z": round(float(in_top9_rg.mean()), 4),
        "perturb_rg_sig_rest_mean_z": round(float(not_top9_rg.mean()), 4),
        "perturb_rg_sig_mwu_p": float(f"{rg_mwu_p:.3e}"),
        "perturb_rg_sig_top9_enriched_p_lt_1e4": bool(rg_mwu_p < 1e-4),
        "perturb_rg_sig_vs_flowfish_10_spearman_rho": round(float(r_rg_ff10.statistic), 4),
        "perturb_rg_sig_vs_flowfish_10_p_lt_1e3": bool(r_rg_ff10.pvalue < 1e-3),
        "perturb_rg_sig_vs_flowfish_2_spearman_rho": round(float(r_rg_ff2.statistic), 4),
        "gse216595_rg_proxy_top9_overlap_with_pub": int(len(rg_top9_genes & pub_scrna_top9)),
        "perturb_rg_sig_top10_overlap_with_pub_scrna": int(len(rg_top10_genes & pub_scrna_top9)),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
