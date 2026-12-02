# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "rdata>=1.0",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6C: Joint SHARE-seq GRN heatmaps (upstream TF ORFs and downstream TFs)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import (
    attrs_to_dict,
    extract_chromvar_and_motifs,
    extract_dgc_matrix,
    extract_metadata,
    parse_shareseq_rds,
    r_vec_as_dict,
)

# Exact 26 differentiated cluster column order matching published Figure 6C
CL_ORDER = [
    "1.0", "1.1", "1.2", "1.3",
    "2.2", "2.0", "5",
    "8.0", "8.1", "11",
    "3.0", "9.1",
    "3.3", "9.0", "10", "7.1",
    "7.0", "2.1", "12", "4",
    "3.2", "3.1",
    "6.0", "6.1",
    "1.4", "2.3",
]

GRN_BLOCKS = [
    ("1", ["1.0", "1.1", "1.2", "1.3"]),
    ("2", ["2.2", "2.0", "5"]),
    ("3", ["8.0", "8.1", "11"]),
    ("4", ["3.0", "9.1"]),
    ("5", ["3.3", "9.0", "10", "7.1"]),
    ("6", ["7.0", "2.1", "12", "4"]),
    ("7", ["3.2", "3.1"]),
    ("8", ["6.0", "6.1"]),
    ("9", ["1.4", "2.3"]),
]

# Key callout TFs highlighted on published Figure 6C for clean legible labeling
HIGHLIGHT_ORFS = {
    "ESRRA", "NR3C2", "HNF1B", "PAX2", "PAX5", "KLF17", "KLF1", "KLF5", "KLF2", "KLF4",
    "ZFAT", "TCF7L2", "ASCL4", "ASCL3", "ASCL2", "NHLH1", "FIGLA", "SOX6", "NKX2-6",
    "ZBTB46", "GRHL3", "PTF1A", "TCF4", "FLI1", "MSGN1", "MESP1", "MESP2", "EOMES",
    "T", "TBXT", "SOX13", "DMRTA2", "GLIS1", "GLIS3", "SP2", "FERD3L", "ATOH7", "ATOH1",
    "NEUROD4", "BHLHA9", "NEUROG3", "NEUROD1", "CDX1", "CDX2", "HOXD11", "LHX6", "NR5A2", "NR5A1",
}

HIGHLIGHT_DOWN = {
    "POU5F1", "SOX2", "KLF17", "KLF2", "KLF4", "KLF5", "SP1", "SP3", "TCF3",
    "FOXA1", "FOXA2", "FOXP2", "FOXP1", "FIGLA", "TEAD1", "TEAD4", "GRHL2", "GRHL1",
    "TFAP2C", "NFIB", "ELF1", "BATF3", "JUNB", "FOS", "BACH1", "ETV6", "FLI1", "ERG", "ETS1",
    "GATA4", "MSGN1", "MEIS2", "EOMES", "TBX20", "GLI2", "GLIS1", "OTX2", "FERD3L",
    "NHLH1", "ASCL1", "NEUROD1", "TWIST1", "ATOH7", "CDX1", "CDX2", "CDX4", "HOXD9",
    "HOXA13", "HOXA10", "HOXC9", "HOXD11", "DLX5", "LHX6", "LMX1A", "NR5A1", "ESRRA",
}


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR adjustment along the last axis."""
    p = np.asarray(pvals, dtype=np.float64)
    n = p.shape[-1]
    order = np.argsort(p, axis=-1)
    sorted_p = np.take_along_axis(p, order, axis=-1)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q = sorted_p * n / ranks
    q = np.minimum.accumulate(q[..., ::-1], axis=-1)[..., ::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    np.put_along_axis(out, order, q, axis=-1)
    return out


def presto_auc_and_fdr(mat: np.ndarray, cl_labels: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wilcoxon / Presto AUC and BH-adjusted two-sided FDR for (n_features, n_cells)."""
    n_feat, n_cells = mat.shape
    n_cl = len(clusters)
    auc = np.zeros((n_cl, n_feat), dtype=np.float64)
    pvals = np.ones((n_cl, n_feat), dtype=np.float64)

    cl_masks = [cl_labels == c for c in clusters]
    cl_ns = np.array([int(m.sum()) for m in cl_masks], dtype=np.float64)
    n2s = n_cells - cl_ns

    for fi in range(n_feat):
        vals = mat[fi]
        ranks = rankdata(vals, method="average")
        # Tie correction term sum(t^3 - t)
        _, counts = np.unique(vals, return_counts=True)
        tie_term = float(np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64)))
        for ci, m in enumerate(cl_masks):
            n1 = cl_ns[ci]
            n2 = n2s[ci]
            if n1 == 0 or n2 == 0:
                auc[ci, fi] = 0.5
                continue
            r_sum = float(ranks[m].sum())
            u = r_sum - 0.5 * n1 * (n1 + 1.0)
            a = u / (n1 * n2)
            auc[ci, fi] = a
            mu = 0.5 * n1 * n2
            var = (n1 * n2 / 12.0) * ((n_cells + 1.0) - tie_term / (n_cells * (n_cells - 1.0)))
            if var > 0:
                z = abs(u - mu) / np.sqrt(var)
                pvals[ci, fi] = float(2.0 * norm.sf(z))

    fdr = bh_adjust(pvals)
    return auc, fdr


def parse_motif_gene(mname: str) -> str:
    """Map JASPAR motif name (e.g. 'FOXA1', 'PAX6', 'KLF4(var.2)') to primary uppercase human TF symbol."""
    s = str(mname).strip()
    if "(" in s:
        s = s.split("(", 1)[0]
    if "::" in s:
        s = s.split("::", 1)[0]
    return s.upper()


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    cv_mat, motif_ids, motif_to_tf = extract_chromvar_and_motifs(root_attrs)
    assays = r_vec_as_dict(root_attrs["assays"])
    rna_a = attrs_to_dict(assays["RNA"])
    rna_csc, rna_genes, _ = extract_dgc_matrix(rna_a["data"])
    del root_attrs

    cl_labels = meta["cluster_label"].values
    all_clusters = ["0"] + CL_ORDER

    # 1. Left panel: normalized TF ORF percentages per cluster (filter n_cells >= 20 for stability)
    tf_counts = meta["TF"].value_counts()
    valid_tfs = set(tf_counts[tf_counts >= 20].index)
    meta_v = meta[meta["TF"].isin(valid_tfs)]
    ct_tf = pd.crosstab(meta_v["TF"], meta_v["cluster_label"]).reindex(columns=all_clusters, fill_value=0)
    pct_tf = ct_tf.div(ct_tf.sum(axis=1), axis=0) * 100.0

    # Select up to top 6 TF ORFs > 5% per differentiated cluster, grouped by GRN 1..9
    seen_orfs: set[str] = set()
    orf_blocks: list[tuple[str, list[str]]] = []
    for grn_id, cl_list in GRN_BLOCKS:
        blk_orfs: list[str] = []
        for cl in cl_list:
            s = pct_tf[cl]
            cand = s[s > 5.0].sort_values(ascending=False).head(6).index.tolist()
            for orf in cand:
                if orf not in seen_orfs:
                    seen_orfs.add(orf)
                    blk_orfs.append(orf)
        orf_blocks.append((grn_id, blk_orfs))

    # 2. Right panel: exact Presto Wilcoxon AUC + BH FDR on chromVAR motifs AND matching RNA genes
    rna_gene_to_idx = {g.upper(): i for i, g in enumerate(rna_genes)}
    # Also map TBXT <-> T alias
    if "T" in rna_gene_to_idx and "TBXT" not in rna_gene_to_idx:
        rna_gene_to_idx["TBXT"] = rna_gene_to_idx["T"]

    motif_rows_valid = []
    motif_genes_valid = []
    rna_rows_valid = []
    seen_mg: set[str] = set()
    for mi, mid in enumerate(motif_ids):
        raw_m = motif_to_tf.get(mid, "")
        if "::" in raw_m:
            continue  # Skip heterodimer composite motifs to match single-TF downstream panel
        g = parse_motif_gene(raw_m)
        if g in rna_gene_to_idx and g not in seen_mg:
            seen_mg.add(g)
            motif_rows_valid.append(mi)
            motif_genes_valid.append(g)
            rna_rows_valid.append(rna_gene_to_idx[g])

    cv_sub = cv_mat[motif_rows_valid]  # (n_tf, 69085)
    rna_csr = rna_csc.tocsr()
    rna_sub = rna_csr[rna_rows_valid].toarray()  # (n_tf, 69085)
    del rna_csc, rna_csr

    cv_auc, cv_fdr = presto_auc_and_fdr(cv_sub, cl_labels, CL_ORDER)
    rna_auc, rna_fdr = presto_auc_and_fdr(rna_sub, cl_labels, CL_ORDER)
    mean_auc = 0.5 * (cv_auc + rna_auc)
    sig_both = (cv_fdr < 0.05) & (rna_fdr < 0.05) & (cv_auc > 0.5) & (rna_auc > 0.5)

    # Select top downstream TFs per cluster, grouped into GRN 1..9
    cl_to_pos = {c: i for i, c in enumerate(CL_ORDER)}
    seen_down: set[str] = set()
    down_blocks: list[tuple[str, list[str]]] = []
    for grn_id, cl_list in GRN_BLOCKS:
        blk_down: list[str] = []
        for cl in cl_list:
            ci = cl_to_pos[cl]
            sig_idx = np.where(sig_both[ci])[0]
            if len(sig_idx) == 0:
                continue
            order = sig_idx[np.argsort(mean_auc[ci, sig_idx])[::-1][:6]]
            for ti in order:
                g = motif_genes_valid[ti]
                if g not in seen_down:
                    seen_down.add(g)
                    blk_down.append(g)
        down_blocks.append((grn_id, blk_down))

    # Dual-role positive feedback TFs (both selected top ORF gene and nominated downstream TF)
    top_orf_genes = {
        ("TBXT" if o.split("-", 1)[1].strip() == "T" else o.split("-", 1)[1].strip())
        for _, bl in orf_blocks
        for o in bl
    }
    all_down_genes = {g for _, bl in down_blocks for g in bl}
    # Also check global feedback TFs (any TF ORF > 5% in a cluster where same TF is sig downstream)
    feedback_global: set[str] = set()
    down_gene_to_idx = {g: i for i, g in enumerate(motif_genes_valid)}
    for cl_i, cl in enumerate(CL_ORDER):
        top_c = pct_tf[cl][pct_tf[cl] > 5.0].sort_values(ascending=False).head(6).index.tolist()
        for orf in top_c:
            g = orf.split("-", 1)[1].strip()
            g_norm = "TBXT" if g == "T" else g
            if g_norm in down_gene_to_idx and sig_both[cl_i, down_gene_to_idx[g_norm]]:
                feedback_global.add(g_norm)
    dual_role_display = top_orf_genes & all_down_genes

    # Export tidy CSVs
    orf_all_list = [o for _, bl in orf_blocks for o in bl]
    pct_tf.loc[orf_all_list, CL_ORDER].to_csv(out_dir / "fig6c_upstream_tf_orf_pct.csv")
    down_all_list = [g for _, bl in down_blocks for g in bl]
    df_down = pd.DataFrame(
        mean_auc[:, [down_gene_to_idx[g] for g in down_all_list]].T,
        index=down_all_list,
        columns=CL_ORDER,
    )
    df_down.to_csv(out_dir / "fig6c_downstream_tf_mean_auc.csv")

    # Plot 9-block side-by-side heatmaps matching published Figure 6C
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
        }
    )
    n_blocks = len(GRN_BLOCKS)
    heights = [max(len(orf_blocks[i][1]), len(down_blocks[i][1]), 3) for i in range(n_blocks)]
    fig, axes = plt.subplots(
        n_blocks,
        2,
        figsize=(10.4, 10.6),
        dpi=300,
        gridspec_kw={"height_ratios": heights, "wspace": 0.34, "hspace": 0.08},
    )

    blue_col = "#1f77b4"
    im_left = None
    im_right = None
    for bi in range(n_blocks):
        grn_id = GRN_BLOCKS[bi][0]
        ax_l, ax_r = axes[bi, 0], axes[bi, 1]

        # Left heatmap
        bl_orfs = orf_blocks[bi][1]
        mat_l = pct_tf.loc[bl_orfs, CL_ORDER].values if bl_orfs else np.zeros((1, len(CL_ORDER)))
        im_left = ax_l.imshow(
            np.clip(mat_l, 0.0, 30.0),
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=30.0,
            interpolation="none",
        )
        ax_l.set_ylabel(grn_id, rotation=0, labelpad=14, va="center", fontsize=10, fontweight="bold")
        ax_l.set_yticks(np.arange(len(bl_orfs)))
        lbls_l = [o.split("-", 1)[1].strip() for o in bl_orfs]
        ax_l.set_yticklabels(lbls_l, fontsize=5.8, fontstyle="italic")
        ax_l.yaxis.tick_right()
        for tick, g_lbl in zip(ax_l.get_yticklabels(), lbls_l):
            gn = "TBXT" if g_lbl == "T" else g_lbl
            tick.set_color(blue_col if gn in dual_role_display else "black")
        ax_l.tick_params(axis="y", length=2, pad=2)

        # Right heatmap
        bl_down = down_blocks[bi][1]
        mat_r = (
            mean_auc[:, [down_gene_to_idx[g] for g in bl_down]].T
            if bl_down
            else np.full((1, len(CL_ORDER)), 0.5)
        )
        im_right = ax_r.imshow(
            np.clip(mat_r, 0.50, 0.65),
            aspect="auto",
            cmap="viridis",
            vmin=0.50,
            vmax=0.65,
            interpolation="none",
        )
        ax_r.set_yticks(np.arange(len(bl_down)))
        ax_r.set_yticklabels(bl_down, fontsize=5.8, fontstyle="italic")
        ax_r.yaxis.tick_right()
        for tick, g_lbl in zip(ax_r.get_yticklabels(), bl_down):
            tick.set_color(blue_col if g_lbl in dual_role_display else "black")
        ax_r.tick_params(axis="y", length=2, pad=2)

        for ax in (ax_l, ax_r):
            ax.set_xticks(np.arange(len(CL_ORDER)))
            if bi == n_blocks - 1:
                ax.set_xticklabels(CL_ORDER, rotation=90, fontsize=7.5)
                ax.set_xlabel("cluster", fontsize=9)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)

    axes[0, 0].set_title("TF ORF", fontsize=10.5, pad=6)
    axes[0, 1].set_title("downstream TF", fontsize=10.5, pad=6)
    fig.text(0.055, 0.91, "GRN", fontsize=10.5, fontweight="bold")

    cax_l = fig.add_axes([0.14, 0.035, 0.25, 0.015])
    cb_l = fig.colorbar(im_left, cax=cax_l, orientation="horizontal")
    cb_l.set_ticks([0, 10, 20, 30])
    cb_l.set_ticklabels(["0", "10", "20", ">30"])
    cb_l.ax.set_title("percent cells with TF ORF", fontsize=8.5, pad=4)

    cax_r = fig.add_axes([0.56, 0.035, 0.25, 0.015])
    cb_r = fig.colorbar(im_right, cax=cax_r, orientation="horizontal")
    cb_r.set_ticks([0.50, 0.55, 0.60, 0.65])
    cb_r.set_ticklabels(["<0.50", "0.55", "0.60", ">0.65"])
    cb_r.ax.set_title("average TF motif and RNA AUC", fontsize=8.5, pad=4)

    fig.subplots_adjust(left=0.10, right=0.92, top=0.90, bottom=0.11)
    fig.savefig(out_dir / "fig6c.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6c.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Check canonical GRN biological pairings from main text p. 220
    def cl_top_orfs(cl: str) -> set[str]:
        s = pct_tf[cl]
        return {o.split("-", 1)[1].strip() for o in s[s > 5.0].sort_values(ascending=False).head(6).index}

    def cl_sig_down(cl: str) -> set[str]:
        ci = cl_to_pos[cl]
        return {motif_genes_valid[i] for i in np.where(sig_both[ci])[0]}

    grn8_ok = ({"CDX1", "CDX2"} <= cl_top_orfs("6.0")) and ("HOXD11" in cl_top_orfs("6.1")) and ({"CDX1", "CDX2", "CDX4", "HOXA10"} <= cl_sig_down("6.0"))
    grn3_ok = ({"ASCL2", "ASCL3", "ASCL4"} <= cl_top_orfs("8.0")) and ("NHLH1" in cl_top_orfs("8.1")) and ({"FOXA1", "FOXA2", "FOXP1", "FOXP2"} <= cl_sig_down("8.0"))
    grn6_ok = ({"MSGN1", "MESP1", "MESP2"} <= cl_top_orfs("7.0")) and ({"GATA4", "MSGN1", "MEIS2"} <= cl_sig_down("7.0"))
    grn4_ok = ("GRHL3" in cl_top_orfs("9.1")) and ({"GRHL1", "GRHL2", "TFAP2C", "TEAD4"} <= cl_sig_down("9.1"))
    grn5_ok = ("FLI1" in cl_top_orfs("10")) and ({"FLI1", "ERG", "ETS1", "FOS"} <= (cl_sig_down("7.1") | cl_sig_down("10")))

    metrics = {
        "n_grn_blocks": int(n_blocks),
        "n_clusters_plotted": int(len(CL_ORDER)),
        "n_upstream_orfs_selected": int(len(orf_all_list)),
        "n_downstream_tfs_selected": int(len(down_all_list)),
        "n_positive_feedback_tfs": int(len(feedback_global)),
        "n_dual_role_displayed": int(len(dual_role_display)),
        "feedback_tfs_list": sorted(feedback_global),
        "key_feedback_tfs_recovered": bool({"KLF5", "FIGLA", "MSGN1", "ATOH7"}.issubset(feedback_global)),
        "grn8_cdx_hox_match": bool(grn8_ok),
        "grn3_ascl_fox_match": bool(grn3_ok),
        "grn6_msgn1_gata_match": bool(grn6_ok),
        "grn4_grhl_trophoblast_match": bool(grn4_ok),
        "grn5_fli1_endothelial_match": bool(grn5_ok),
        "key_grn_upstream_downstream_match": bool(grn8_ok and grn3_ok and grn6_ok and grn4_ok and grn5_ok),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
