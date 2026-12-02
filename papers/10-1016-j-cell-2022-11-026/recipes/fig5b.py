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

Computes Reporter (GSE218562), Flow-FISH 2-gene & 10-gene (GSE218506), and scRNA-seq
(GSE216595 correlated against Cao et al. 2020 fetal brain astroglia) ranks from scratch
from deposited GEO matrices. Uses Table S1B (mmc2.xlsx) only for barcode-to-gene lookup
and the undeposited arrayed qPCR screen rank column.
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
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def compute_scrna_ranks(data_dir: Path, out_dir: Path) -> tuple[pd.Series, int]:
    """Rank 87 TF isoforms in GSE216595 by Pearson correlation to Cao fetal brain astroglia on 1,121 HVGs."""
    s2 = pd.read_csv(data_dir / "GSE156793_S2_Metadata_genes.txt.gz")
    s6 = pd.read_csv(data_dir / "GSE156793_S6_gene_expression_celltype.txt.gz")
    s6_m = s2[["gene_id", "gene_short_name"]].merge(
        s6[["RowID", "Cerebrum-Astrocytes", "Cerebellum-Astrocytes"]],
        left_on="gene_id",
        right_on="RowID",
    )
    astro_tpm = s6_m.groupby("gene_short_name")[["Cerebrum-Astrocytes", "Cerebellum-Astrocytes"]].mean().mean(axis=1)
    # Convert Cao TPM to log1p(CP10K) scale matching Scanpy log-normalized expression
    cao_astro = np.log1p(astro_tpm / 100.0)

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        p95 = Path(tmp) / "perturb.h5ad"
        with gzip.open(data_dir / "GSE216595_180124_perturb.h5ad.gz", "rb") as fi, open(p95, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        a95 = ad.read_h5ad(p95, backed="r")
        hvg_df = a95.var[
            (a95.var["means"] >= 0.0125)
            & (a95.var["means"] <= 3.0)
            & (a95.var["dispersions_norm"] >= 0.5)
        ]
        hvgs_1121 = list(hvg_df.index)
        n_hvgs_1121 = len(hvgs_1121)

        var_map = {g: i for i, g in enumerate(a95.var_names)}
        h_idx = np.array([var_map[g] for g in hvgs_1121], dtype=np.int64)
        ord_h = np.argsort(h_idx)
        h_idx_s = h_idx[ord_h]
        hvgs_s = [hvgs_1121[i] for i in ord_h]

        tfs = a95.obs["TF"].astype(str).to_numpy()
        uniq_tfs = sorted(set(tfs))
        tf_map = {t: i for i, t in enumerate(uniq_tfs)}
        tf_ids = np.array([tf_map[t] for t in tfs], dtype=np.int64)

        sums = np.zeros((len(uniq_tfs), len(hvgs_s)), dtype=np.float64)
        cnts = np.bincount(tf_ids, minlength=len(uniq_tfs)).astype(np.float64)
        n_cells = a95.shape[0]
        for start in range(0, n_cells, 5000):
            end = min(n_cells, start + 5000)
            blk = np.asarray(a95.X[start:end, h_idx_s], dtype=np.float64)
            np.add.at(sums, tf_ids[start:end], blk)
        means = pd.DataFrame(sums / cnts[:, None], index=uniq_tfs, columns=hvgs_s)
        a95.file.close()
        p95.unlink()

    common = [g for g in hvgs_s if g in cao_astro.index]
    rv = cao_astro.loc[common].to_numpy(dtype=float)
    M = means[common].to_numpy(dtype=float)
    Mc = M - M.mean(axis=1, keepdims=True)
    rc = rv - rv.mean()
    r = (Mc @ rc) / (np.linalg.norm(Mc, axis=1) * np.linalg.norm(rc) + 1e-12)
    ranks = pd.Series(r, index=uniq_tfs).rank(ascending=False, method="average")
    return ranks, n_hvgs_1121


def main() -> None:
    # Barcode -> TF lookup + undeposited Arrayed Rank only (other 4 screens computed from GEO)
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
        s1b[["Gene Name", "RefSeq Isoform", "TF_key", "Barcode", "Arrayed Rank"]]
        .merge(ff, on="Barcode")
        .merge(slc, on="Barcode")
        .merge(vim, on="Barcode")
    )

    # 1. Reporter screen: sum of median linear High/Low fold changes across S1-S3 (SLC1A3 + VIM)
    rep_score = compute_linear_fc(df, "SLC1A3", agg="median") + compute_linear_fc(df, "VIM", agg="median")
    df["reporter_rank"] = pd.Series(rep_score).rank(ascending=False, method="average").to_numpy()

    # 2. Flow-FISH (2 genes) & (10 genes): mean linear High/Low fold change across S1-S3
    df["flowfish_2_rank"] = (
        pd.Series(compute_linear_fc(df, "2gene", agg="mean")).rank(ascending=False, method="average").to_numpy()
    )
    df["flowfish_10_rank"] = (
        pd.Series(compute_linear_fc(df, "10gene", agg="mean")).rank(ascending=False, method="average").to_numpy()
    )

    # 3. scRNA-seq screen (GSE216595, 87 TF isoforms on 1,121 HVGs vs Cao fetal brain astroglia)
    scrna_ranks, n_hvgs_1121 = compute_scrna_ranks(DATA_DIR, OUT_DIR)
    df["scrna_rank"] = df["TF_key"].map(scrna_ranks)

    # 4. Arrayed screen (from Table S1B; raw qPCR not deposited)
    df["arrayed_rank"] = df["Arrayed Rank"]

    # 5. Average rank across all 5 screens (requiring all 5 screens present, matching Table S1B)
    screen_cols = ["arrayed_rank", "reporter_rank", "flowfish_2_rank", "flowfish_10_rank", "scrna_rank"]
    df["average_rank"] = df[screen_cols].mean(axis=1, skipna=False)

    df_save = df[["Gene Name", "RefSeq Isoform", "Barcode", "average_rank"] + screen_cols].copy()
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

    # Inter-screen concordance across the 4 pooled GEO screens (independent of Table S1B)
    r_ff2_ff10 = spearmanr(df["flowfish_2_rank"], df["flowfish_10_rank"])
    r_rep_ff2 = spearmanr(df["reporter_rank"], df["flowfish_2_rank"])
    sub_sc = df.dropna(subset=["scrna_rank"])
    r_ff10_sc = spearmanr(sub_sc["flowfish_10_rank"], sub_sc["scrna_rank"])

    # External validation against published Figure 5B top-10% gene sets
    pub_top9 = {"NFIB", "RFX4", "NFIC", "EOMES", "OTX1", "LHX2", "PAX6", "FOS", "ASCL1"}
    our_avg_top9 = top_sets["average_rank"]
    pub_ff2_top9 = {"OTX1", "EOMES", "NFIC", "RFX4", "HES1", "FOS", "NFIB", "LHX2", "FANCD2"}
    pub_ff10_top9 = {"NOTCH2", "SOX9", "OTX1", "NFIC", "LHX2", "HES1", "NFIB", "FOS", "EOMES"}
    pub_rep_top9 = {"GLI3", "OTX1", "RFX4", "FOS", "NFIB", "NOTCH2", "HELLS", "PAX6", "BCL11A"}
    pub_scrna_top9 = {"NFIB", "RFX4", "NFIC", "LHX2", "PAX6", "ASCL1", "SOX9", "FEZF2", "TCF7L2"}

    metrics = {
        "n_tf_isoforms": int(len(df)),
        "n_unique_tf_genes": int(df["Gene Name"].nunique()),
        "n_scrna_isoforms": int(df["scrna_rank"].notna().sum()),
        "n_scrna_hvgs": int(n_hvgs_1121),
        "n_tfs_in_top10_union": int(len(ordered_genes)),
        "flowfish_2_top9_overlap_with_pub": int(len(top_sets["flowfish_2_rank"] & pub_ff2_top9)),
        "flowfish_10_top9_overlap_with_pub": int(len(top_sets["flowfish_10_rank"] & pub_ff10_top9)),
        "reporter_top9_overlap_with_pub": int(len(top_sets["reporter_rank"] & pub_rep_top9)),
        "scrna_top9_overlap_with_pub": int(len(top_sets["scrna_rank"] & pub_scrna_top9)),
        "average_top9_overlap_with_pub": int(len(our_avg_top9 & pub_top9)),
        "rfx4_nfib_pax6_ascl1_all_in_top9_average": bool(
            {"RFX4", "NFIB", "PAX6", "ASCL1"}.issubset(our_avg_top9)
        ),
        "flowfish_2_vs_10_spearman_rho": round(float(r_ff2_ff10.statistic), 4),
        "flowfish_2_vs_10_p_lt_1e3": bool(r_ff2_ff10.pvalue < 1e-3),
        "reporter_vs_flowfish_2_spearman_rho": round(float(r_rep_ff2.statistic), 4),
        "reporter_vs_flowfish_2_p_lt_1e3": bool(r_rep_ff2.pvalue < 1e-3),
        "flowfish_10_vs_scrna_spearman_rho": round(float(r_ff10_sc.statistic), 4),
        "flowfish_10_vs_scrna_p_lt_1e3": bool(r_ff10_sc.pvalue < 1e-3),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
