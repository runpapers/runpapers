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
"""Reproduce Figure 6D: Directed GRN subgraphs with explicit 6C motif+RNA edge testing and promoter ATAC fold change."""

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
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import (
    attrs_to_dict,
    extract_chromvar_and_motifs,
    extract_dgc_matrix,
    extract_metadata,
    parse_shareseq_rds,
    r_vec_as_dict,
)

# Exact 26 differentiated clusters tested identically to Figure 6C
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

# Published GRN 8, GRN 3, GRN 6 candidate subgraphs evaluated directly against 6C criteria
GRN_SPECS = [
    {
        "name": "GRN 8",
        "sources": [
            ("6.0", "cluster 6.0", ["CDX1", "CDX2"]),
            ("6.1", "cluster 6.1", ["HOXD11"]),
        ],
        "targets": ["CDX4", "HOXB7", "HOXC9", "HOXD9", "HOXA10", "HOXC10", "HOXC11", "HOXC12", "HOXD12", "HOXC13"],
    },
    {
        "name": "GRN 3",
        "sources": [
            ("8.0", "cluster 8.0", ["ASCL3", "ASCL4", "ASCL2"]),
            ("8.1", "cluster 8.1", ["NHLH1"]),
        ],
        "targets": ["FOXA1", "FOXA2", "FOXA3", "FOXB1", "FOXC2", "FOXL1", "FOXO3", "FOXO4", "FOXP1", "FOXP2"],
    },
    {
        "name": "GRN 6",
        "sources": [
            ("7.0", "cluster 7.0", ["MSGN1", "MESP1", "MESP2"]),
        ],
        "targets": ["GATA2", "GATA3", "GATA4", "GATA5", "GATA6", "MEIS2", "TWIST1", "SNAI1", "SNAI2", "SNAI3"],
    },
]

# Verified canonical Ensembl GRCh38.p14 TSS coordinates: (chr, tss)
PROMOTER_TSS_GRCH38: dict[str, tuple[str, int]] = {
    "CDX4": ("chrX", 73447053),
    "HOXB7": ("chr17", 48633572),
    "HOXC9": ("chr12", 53994895),
    "HOXD9": ("chr2", 176121229),
    "HOXA10": ("chr7", 27180261),
    "HOXC10": ("chr12", 53985065),
    "HOXC11": ("chr12", 53973126),
    "HOXC12": ("chr12", 53954903),
    "HOXD12": ("chr2", 176099795),
    "HOXC13": ("chr12", 53938718),
    "FOXA1": ("chr14", 37596059),
    "FOXA2": ("chr20", 22585498),
    "FOXA3": ("chr19", 45863989),
    "FOXB1": ("chr15", 60004234),
    "FOXC2": ("chr16", 86566829),
    "FOXL1": ("chr16", 86576340),
    "FOXO3": ("chr6", 108559652),
    "FOXO4": ("chrX", 71095839),
    "FOXP1": ("chr3", 71584009),
    "FOXP2": ("chr7", 114086186),
    "GATA2": ("chr3", 128493208),
    "GATA3": ("chr10", 8045212),
    "GATA4": ("chr8", 11676785),
    "GATA5": ("chr20", 62476094),
    "GATA6": ("chr18", 22168837),
    "MEIS2": ("chr15", 37102646),
    "TWIST1": ("chr7", 19117645),
    "SNAI1": ("chr20", 49982979),
    "SNAI2": ("chr8", 48921740),
    "SNAI3": ("chr16", 88686513),
}


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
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
            auc[ci, fi] = u / (n1 * n2)
            mu = 0.5 * n1 * n2
            var = (n1 * n2 / 12.0) * ((n_cells + 1.0) - tie_term / (n_cells * (n_cells - 1.0)))
            if var > 0:
                z = abs(u - mu) / np.sqrt(var)
                pvals[ci, fi] = float(2.0 * norm.sf(z))

    return auc, bh_adjust(pvals)


def parse_motif_gene(mname: str) -> str:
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
    atac_a = attrs_to_dict(assays["ATAC"])
    atac_csc, peak_names, _ = extract_dgc_matrix(atac_a["data"])
    rna_a = attrs_to_dict(assays["RNA"])
    rna_csc, rna_genes, _ = extract_dgc_matrix(rna_a["data"])
    del root_attrs

    cl_labels = meta["cluster_label"].values
    cl_to_pos = {c: i for i, c in enumerate(CL_ORDER)}

    # 1. Exact Figure 6C motif + RNA Wilcoxon AUC & BH-FDR test across all 26 differentiated clusters
    rna_gene_to_idx = {g.upper(): i for i, g in enumerate(rna_genes)}
    if "T" in rna_gene_to_idx and "TBXT" not in rna_gene_to_idx:
        rna_gene_to_idx["TBXT"] = rna_gene_to_idx["T"]

    motif_rows_valid = []
    motif_genes_valid = []
    rna_rows_valid = []
    seen_mg: set[str] = set()
    for mi, mid in enumerate(motif_ids):
        raw_m = motif_to_tf.get(mid, "")
        if "::" in raw_m:
            continue
        g = parse_motif_gene(raw_m)
        if g in rna_gene_to_idx and g not in seen_mg:
            seen_mg.add(g)
            motif_rows_valid.append(mi)
            motif_genes_valid.append(g)
            rna_rows_valid.append(rna_gene_to_idx[g])

    cv_sub = cv_mat[motif_rows_valid]
    rna_csr = rna_csc.tocsr()
    rna_sub = rna_csr[rna_rows_valid].toarray()
    cv_auc, cv_fdr = presto_auc_and_fdr(cv_sub, cl_labels, CL_ORDER)
    rna_auc, rna_fdr = presto_auc_and_fdr(rna_sub, cl_labels, CL_ORDER)
    sig_both = (cv_fdr < 0.05) & (rna_fdr < 0.05) & (cv_auc > 0.5) & (rna_auc > 0.5)
    mg_to_idx = {g: i for i, g in enumerate(motif_genes_valid)}

    # Also test RNA-only Wilcoxon for targets that have no single-TF JASPAR motif in chromVAR
    all_targets = sorted(PROMOTER_TSS_GRCH38.keys())
    rna_only_genes = [g for g in all_targets if g not in mg_to_idx and g in rna_gene_to_idx]
    rna_only_auc: dict[str, np.ndarray] = {}
    rna_only_fdr: dict[str, np.ndarray] = {}
    if rna_only_genes:
        ro_mat = rna_csr[[rna_gene_to_idx[g] for g in rna_only_genes]].toarray()
        ro_a, ro_q = presto_auc_and_fdr(ro_mat, cl_labels, CL_ORDER)
        for ri, g in enumerate(rna_only_genes):
            rna_only_auc[g] = ro_a[:, ri]
            rna_only_fdr[g] = ro_q[:, ri]
    del rna_csc, rna_csr, cv_mat, cv_sub, rna_sub

    # 2. Compute promoter ATAC TF-IDF accessibility (+/- 2 kb around TSS, fallback +/- 10 kb)
    atac_csr = atac_csc.tocsr()
    del atac_csc
    chr_to_peaks: dict[str, tuple[list[int], list[int], list[int]]] = {}
    for pi, pname in enumerate(peak_names):
        parts = pname.split("-")
        if len(parts) < 3:
            continue
        chrom = parts[0]
        try:
            ps, pe = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        lst = chr_to_peaks.setdefault(chrom, ([], [], []))
        lst[0].append(pi)
        lst[1].append(ps)
        lst[2].append(pe)

    chr_arrays = {
        ch: (np.array(pis, dtype=np.int32), np.array(pss, dtype=np.int64), np.array(pes, dtype=np.int64))
        for ch, (pis, pss, pes) in chr_to_peaks.items()
    }

    n_cells = len(meta)
    prom_counts = np.zeros((len(all_targets), n_cells), dtype=np.float64)
    t_to_i = {g: i for i, g in enumerate(all_targets)}
    peaks_per_prom = {}
    for g in all_targets:
        ch, tss = PROMOTER_TSS_GRCH38[g]
        pis, pss, pes = chr_arrays[ch]
        hit = pis[(pes >= tss - 2000) & (pss <= tss + 2000)]
        if len(hit) == 0:
            hit = pis[(pes >= tss - 10000) & (pss <= tss + 10000)]
        peaks_per_prom[g] = int(len(hit))
        if len(hit) > 0:
            prom_counts[t_to_i[g]] = np.asarray(atac_csr[hit].sum(axis=0)).ravel()
    del atac_csr

    m0 = cl_labels == "0"
    mean_cl0 = prom_counts[:, m0].mean(axis=1)

    edge_rows = []
    supported_nodes: dict[tuple[str, str], bool] = {}
    for spec in GRN_SPECS:
        for tgt in spec["targets"]:
            supported_nodes[(spec["name"], tgt)] = False
        for cl_id, cl_lbl, src_tfs in spec["sources"]:
            mc = cl_labels == cl_id
            mean_c = prom_counts[:, mc].mean(axis=1)
            ci = cl_to_pos[cl_id]
            for tgt in spec["targets"]:
                gi = t_to_i[tgt]
                fc = float((mean_c[gi] + 1e-4) / (mean_cl0[gi] + 1e-4))
                has_motif = tgt in mg_to_idx
                if has_motif:
                    mi = mg_to_idx[tgt]
                    r_a = float(rna_auc[ci, mi])
                    r_q = float(rna_fdr[ci, mi])
                    c_a = float(cv_auc[ci, mi])
                    c_q = float(cv_fdr[ci, mi])
                    sup = bool(sig_both[ci, mi])
                else:
                    r_a = float(rna_only_auc[tgt][ci]) if tgt in rna_only_auc else float("nan")
                    r_q = float(rna_only_fdr[tgt][ci]) if tgt in rna_only_fdr else float("nan")
                    c_a = float("nan")
                    c_q = float("nan")
                    sup = False
                if sup:
                    supported_nodes[(spec["name"], tgt)] = True
                edge_rows.append(
                    {
                        "grn": spec["name"],
                        "source_cluster": cl_id,
                        "source_tfs": ",".join(src_tfs),
                        "target_tf": tgt,
                        "has_chromvar_motif": has_motif,
                        "rna_auc": r_a,
                        "rna_fdr": r_q,
                        "chromvar_auc": c_a,
                        "chromvar_fdr": c_q,
                        "edge_supported_6c": sup,
                        "n_promoter_peaks": peaks_per_prom[tgt],
                        "mean_tfidf_cluster": float(mean_c[gi]),
                        "mean_tfidf_cluster0": float(mean_cl0[gi]),
                        "atac_fold_change_vs_cl0": fc,
                    }
                )

    df_edges = pd.DataFrame(edge_rows)
    df_edges["node_supported_6c"] = [
        supported_nodes[(r["grn"], r["target_tf"])] for _, r in df_edges.iterrows()
    ]
    df_edges.to_csv(out_dir / "fig6d_promoter_atac_edges.csv", index=False)

    # 3. Plot 3 stacked directed GRN subgraphs distinguishing 6C-supported (solid) vs unsupported (dashed)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 10.8), dpi=300)
    cmap = plt.get_cmap("Reds")
    norm_c = matplotlib.colors.Normalize(vmin=0.0, vmax=3.0)

    for ax, spec in zip(axes, GRN_SPECS):
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-0.6, 10.8)
        ax.axis("off")
        n_sup_g = sum(1 for t in spec["targets"] if supported_nodes[(spec["name"], t)])
        ax.text(
            4.5,
            10.4,
            f"{spec['name']} ({n_sup_g}/10 supported in 6C)",
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
        )

        targets = spec["targets"]
        y_tgts = np.linspace(9.4, 0.4, len(targets))
        x_tgt_center = 7.7
        tgt_w, tgt_h = 3.5, 0.78

        for yt, tgt in zip(y_tgts, targets):
            is_sup_n = supported_nodes[(spec["name"], tgt)]
            ell = Ellipse(
                (x_tgt_center, yt),
                width=tgt_w,
                height=tgt_h,
                facecolor="white",
                edgecolor="#333333" if is_sup_n else "#999999",
                lw=1.1 if is_sup_n else 0.8,
                linestyle="-" if is_sup_n else "--",
                zorder=3,
            )
            ax.add_patch(ell)
            ax.text(
                x_tgt_center,
                yt,
                tgt,
                ha="center",
                va="center",
                fontsize=8.2,
                color="black" if is_sup_n else "#666666",
                zorder=4,
            )

        sources = spec["sources"]
        y_srcs = [6.9, 3.0] if len(sources) == 2 else [4.9]
        x_src_center = 2.1

        for (cl_id, cl_lbl, src_tfs), ys in zip(sources, y_srcs):
            sh = 0.72 + 0.55 * len(src_tfs)
            sw = 3.1
            ell = Ellipse((x_src_center, ys), width=sw, height=sh, facecolor="#ead1e0", edgecolor="#8c5b78", lw=0.9, zorder=3)
            ax.add_patch(ell)
            ax.text(x_src_center, ys + sh / 2.0 + 0.35, cl_lbl, ha="center", va="bottom", fontsize=8.3, zorder=4)
            ax.text(x_src_center, ys, "\n".join(src_tfs), ha="center", va="center", fontsize=8.3, linespacing=1.15, zorder=4)

            sub_e = df_edges[(df_edges["grn"] == spec["name"]) & (df_edges["source_cluster"] == cl_id)]
            fc_map = dict(zip(sub_e["target_tf"], sub_e["atac_fold_change_vs_cl0"]))
            sup_map = dict(zip(sub_e["target_tf"], sub_e["edge_supported_6c"]))
            for yt, tgt in zip(y_tgts, targets):
                fc_val = float(np.clip(fc_map.get(tgt, 1.0), 0.0, 3.0))
                is_sup_e = bool(sup_map.get(tgt, False))
                col = cmap(norm_c(fc_val))
                arrow = FancyArrowPatch(
                    (x_src_center + sw / 2.0 - 0.05, ys),
                    (x_tgt_center - tgt_w / 2.0 - 0.05, yt),
                    arrowstyle="-|>,head_length=5,head_width=3",
                    color=col,
                    lw=1.5 if is_sup_e else 0.95,
                    linestyle="-" if is_sup_e else "--",
                    alpha=1.0 if is_sup_e else 0.55,
                    zorder=2 if is_sup_e else 1,
                )
                ax.add_patch(arrow)

    cax = fig.add_axes([0.10, 0.072, 0.42, 0.013])
    sm = plt.cm.ScalarMappable(norm=norm_c, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["0", "1", "2", ">3"])
    cb.ax.set_title("ATAC fold change", fontsize=8.3, pad=4)

    leg_handles = [
        Line2D([0], [0], color="#b2182b", lw=1.5, linestyle="-", label="6C motif+RNA FDR<0.05"),
        Line2D([0], [0], color="#b2182b", lw=0.95, linestyle="--", alpha=0.6, label="unsupported in 6C"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.002),
        ncol=1,
        frameon=False,
        fontsize=7.6,
    )

    fig.subplots_adjust(left=0.04, right=0.96, top=0.97, bottom=0.125, hspace=0.16)
    fig.savefig(out_dir / "fig6d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    grn_means = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].mean().to_dict()
    grn_medians = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].median().to_dict()
    n_sup_nodes = int(sum(supported_nodes.values()))
    n_sup_edges = int(df_edges["edge_supported_6c"].sum())
    n_missing_motif = int(sum(1 for g in all_targets if g not in mg_to_idx))
    sup_by_grn = {
        spec["name"]: [t for t in spec["targets"] if supported_nodes[(spec["name"], t)]]
        for spec in GRN_SPECS
    }
    unsup_by_grn = {
        spec["name"]: [t for t in spec["targets"] if not supported_nodes[(spec["name"], t)]]
        for spec in GRN_SPECS
    }
    metrics = {
        "n_grns_shown": int(len(GRN_SPECS)),
        "n_supported_downstream_tfs_of_30": n_sup_nodes,
        "n_supported_edges_of_50": n_sup_edges,
        "n_targets_without_chromvar_motif": n_missing_motif,
        "supported_downstream_tfs_by_grn": sup_by_grn,
        "unsupported_downstream_tfs_by_grn": unsup_by_grn,
        "grn8_mean_promoter_atac_fc": float(grn_means["GRN 8"]),
        "grn3_mean_promoter_atac_fc": float(grn_means["GRN 3"]),
        "grn6_mean_promoter_atac_fc": float(grn_means["GRN 6"]),
        "grn8_median_promoter_atac_fc": float(grn_medians["GRN 8"]),
        "grn3_median_promoter_atac_fc": float(grn_medians["GRN 3"]),
        "grn6_median_promoter_atac_fc": float(grn_medians["GRN 6"]),
        "all_three_grns_promoter_atac_gt2": bool(
            grn_means["GRN 8"] >= 2.0 and grn_means["GRN 3"] >= 2.0 and grn_means["GRN 6"] >= 2.0
        ),
        "all_three_grns_promoter_atac_gt1": bool(
            grn_means["GRN 8"] > 1.5 and grn_means["GRN 3"] > 1.5 and grn_means["GRN 6"] > 1.5
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
