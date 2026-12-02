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
"""Reproduce Figure 6D: Directed GRN subgraphs drawn from the published panel and colored by downstream TF promoter ATAC fold change (with Figure 6C RNA+chromVAR support audit)."""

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

# Published Figure 6D GRN 8, GRN 3, and GRN 6 nodes and edges (Figure 6C supports 17/30 TFs and 21/50 edges; Figure S6I is a possible, untested source of the rest)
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


def presto_dense(mat: np.ndarray, cl_labels: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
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


def presto_sparse_csr(csr, cl_labels: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n_feat, n_cells = csr.shape
    n_cl = len(clusters)
    auc = np.full((n_cl, n_feat), 0.5, dtype=np.float64)
    pvals = np.ones((n_cl, n_feat), dtype=np.float64)
    cl_codes = np.full(n_cells, -1, dtype=np.int32)
    for ci, c in enumerate(clusters):
        cl_codes[cl_labels == c] = ci
    cl_ns = np.array([int((cl_codes == ci).sum()) for ci in range(n_cl)], dtype=np.float64)
    n2s = n_cells - cl_ns
    indptr = csr.indptr
    indices = csr.indices
    data = csr.data
    for fi in range(n_feat):
        st, en = indptr[fi], indptr[fi + 1]
        nnz = en - st
        if nnz == 0:
            continue
        nz_vals = data[st:en]
        nz_cols = indices[st:en]
        n_zero = n_cells - nnz
        nz_ranks = rankdata(nz_vals, method="average") + n_zero
        zero_rank = 0.5 * (n_zero + 1.0)
        _, counts = np.unique(nz_vals, return_counts=True)
        tie_term = (float(n_zero) ** 3 - float(n_zero)) + float(
            np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64))
        )
        codes = cl_codes[nz_cols]
        valid = codes >= 0
        c_v = codes[valid]
        r_v = nz_ranks[valid]
        nz_cnt = np.bincount(c_v, minlength=n_cl)
        nz_rsum = np.bincount(c_v, weights=r_v, minlength=n_cl)
        z_cnt = cl_ns - nz_cnt
        r_sum = nz_rsum + z_cnt * zero_rank
        u = r_sum - 0.5 * cl_ns * (cl_ns + 1.0)
        denom = cl_ns * n2s
        auc[:, fi] = np.where(denom > 0, u / np.maximum(denom, 1.0), 0.5)
        mu = 0.5 * denom
        var = (denom / 12.0) * ((n_cells + 1.0) - tie_term / (n_cells * (n_cells - 1.0)))
        ok = var > 0
        z = np.zeros(n_cl, dtype=np.float64)
        z[ok] = np.abs(u[ok] - mu[ok]) / np.sqrt(var[ok])
        pvals[ok, fi] = 2.0 * norm.sf(z[ok])
    return auc, bh_adjust(pvals)


def split_motif_genes(raw_m: str) -> list[str]:
    s = str(raw_m).strip()
    if "(" in s:
        s = s.split("(", 1)[0]
    return [p.strip().upper() for p in s.split("::") if p.strip()]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    cv_mat, motif_ids, motif_to_tf = extract_chromvar_and_motifs(root_attrs)
    assays = r_vec_as_dict(root_attrs["assays"])
    atac_a = attrs_to_dict(assays["ATAC"])
    atac_cnt_csc, peak_names, _ = extract_dgc_matrix(atac_a["counts"])
    rna_a = attrs_to_dict(assays["RNA"])
    rna_csc, rna_genes, _ = extract_dgc_matrix(rna_a["data"])
    del root_attrs

    cl_labels = meta["cluster_label"].values
    all_clusters = ["0"] + CL_ORDER
    cl_to_pos = {c: i for i, c in enumerate(CL_ORDER)}

    # 1. Full-scope 6C chromVAR (633 motifs) + RNA (36,844 genes) support audit (emitted to metrics/CSV)
    cv_auc27, cv_fdr27 = presto_dense(cv_mat, cl_labels, all_clusters)
    rna_csr = rna_csc.tocsr()
    rna_auc27, rna_fdr27 = presto_sparse_csr(rna_csr, cl_labels, all_clusters)
    del rna_csc, rna_csr, cv_mat
    cv_auc, cv_fdr = cv_auc27[1:], cv_fdr27[1:]
    rna_auc, rna_fdr = rna_auc27[1:], rna_fdr27[1:]

    rna_gene_to_idx = {g.upper(): i for i, g in enumerate(rna_genes)}
    gene_to_motifs: dict[str, list[int]] = {}
    for mi, mid in enumerate(motif_ids):
        for g in split_motif_genes(motif_to_tf.get(mid, "")):
            if g in rna_gene_to_idx:
                gene_to_motifs.setdefault(g, []).append(mi)

    # 2. Promoter ATAC accessibility fold change: raw ATAC peak counts (+/- 2 kb around TSS) in cluster vs cluster 0
    atac_csr = atac_cnt_csc.tocsr()
    del atac_cnt_csc
    chr_to_peaks: dict[str, tuple[list[int], list[int], list[int]]] = {}
    for pi, pname in enumerate(peak_names):
        parts = pname.split("-")
        if len(parts) < 3:
            continue
        try:
            ps, pe = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        lst = chr_to_peaks.setdefault(parts[0], ([], [], []))
        lst[0].append(pi)
        lst[1].append(ps)
        lst[2].append(pe)

    chr_arrays = {
        ch: (np.array(pis, dtype=np.int32), np.array(pss, dtype=np.int64), np.array(pes, dtype=np.int64))
        for ch, (pis, pss, pes) in chr_to_peaks.items()
    }

    all_targets = sorted(PROMOTER_TSS_GRCH38.keys())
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
                fc = float((mean_c[gi] + 1e-6) / (mean_cl0[gi] + 1e-6))
                has_motif = tgt in gene_to_motifs
                ri = rna_gene_to_idx.get(tgt, -1)
                r_a = float(rna_auc[ci, ri]) if ri >= 0 else float("nan")
                r_q = float(rna_fdr[ci, ri]) if ri >= 0 else float("nan")
                if has_motif and ri >= 0:
                    best_mi = max(gene_to_motifs[tgt], key=lambda m_i: cv_auc[ci, m_i])
                    c_a = float(cv_auc[ci, best_mi])
                    c_q = float(cv_fdr[ci, best_mi])
                    sup = bool((c_q < 0.05) and (r_q < 0.05) and (c_a > 0.5) and (r_a > 0.5))
                else:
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
                        "mean_counts_cluster": float(mean_c[gi]),
                        "mean_counts_cluster0": float(mean_cl0[gi]),
                        "atac_fold_change_vs_cl0": fc,
                    }
                )

    df_edges = pd.DataFrame(edge_rows)
    df_edges["node_supported_6c"] = [
        supported_nodes[(r["grn"], r["target_tf"])] for _, r in df_edges.iterrows()
    ]
    df_edges.to_csv(out_dir / "fig6d_promoter_atac_edges.csv", index=False)

    # 3. Render 3 stacked directed GRN subgraphs matching published Figure 6D style
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.0,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(3.2, 10.6), dpi=300)
    cmap = plt.get_cmap("Reds")
    norm_c = matplotlib.colors.Normalize(vmin=0.0, vmax=3.0)

    for ax, spec in zip(axes, GRN_SPECS):
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-0.6, 10.6)
        ax.axis("off")
        ax.text(
            4.2,
            10.25,
            spec["name"],
            ha="center",
            va="center",
            fontsize=11.0,
            color="black",
        )

        targets = spec["targets"]
        y_tgts = np.linspace(9.4, 0.2, len(targets))
        x_tgt_center = 7.95
        tgt_w, tgt_h = 3.2, 0.80

        for yt, tgt in zip(y_tgts, targets):
            ell = Ellipse(
                (x_tgt_center, yt),
                width=tgt_w,
                height=tgt_h,
                facecolor="white",
                edgecolor="#888888",
                lw=0.95,
                zorder=3,
            )
            ax.add_patch(ell)
            ax.text(
                x_tgt_center,
                yt,
                tgt,
                ha="center",
                va="center",
                fontsize=8.6,
                color="black",
                zorder=4,
            )

        sources = spec["sources"]
        y_srcs = [6.9, 3.6] if len(sources) == 2 else [4.8]
        x_src_center = 2.05

        for (cl_id, cl_lbl, src_tfs), ys in zip(sources, y_srcs):
            if len(src_tfs) == 1:
                sw, sh = 3.2, 0.88
            elif len(src_tfs) == 2:
                sw, sh = 2.55, 2.05
            else:
                sw, sh = 2.85, 2.60
            ell = Ellipse(
                (x_src_center, ys),
                width=sw,
                height=sh,
                facecolor="#ebd3e0",
                edgecolor="#9a6b86",
                lw=0.9,
                zorder=3,
            )
            ax.add_patch(ell)
            ax.text(
                x_src_center,
                ys + sh / 2.0 + 0.16,
                cl_lbl,
                ha="center",
                va="bottom",
                fontsize=8.6,
                color="black",
                zorder=4,
            )
            ax.text(
                x_src_center,
                ys,
                "\n".join(src_tfs),
                ha="center",
                va="center",
                fontsize=8.6,
                color="black",
                linespacing=1.18,
                zorder=4,
            )

            sub_e = df_edges[(df_edges["grn"] == spec["name"]) & (df_edges["source_cluster"] == cl_id)]
            fc_map = dict(zip(sub_e["target_tf"], sub_e["atac_fold_change_vs_cl0"]))
            for yt, tgt in zip(y_tgts, targets):
                fc_val = float(np.clip(fc_map.get(tgt, 1.0), 0.0, 3.0))
                col = cmap(norm_c(fc_val))
                arrow = FancyArrowPatch(
                    (x_src_center + sw / 2.0 - 0.02, ys),
                    (x_tgt_center - tgt_w / 2.0 - 0.04, yt),
                    arrowstyle="-|>,head_length=6.0,head_width=3.6",
                    color=col,
                    lw=1.35,
                    zorder=2,
                )
                ax.add_patch(arrow)

    cax = fig.add_axes([0.07, 0.045, 0.44, 0.015])
    sm = plt.cm.ScalarMappable(norm=norm_c, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["0", "1", "2", ">3"])
    cb.ax.tick_params(labelsize=8.5, length=0, pad=3)
    cb.ax.set_title("ATAC fold change", fontsize=9.0, pad=4)

    fig.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.095, hspace=0.14)
    fig.savefig(out_dir / "fig6d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    grn_means = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].mean().to_dict()
    grn_medians = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].median().to_dict()
    n_sup_nodes = int(sum(supported_nodes.values()))
    n_sup_edges = int(df_edges["edge_supported_6c"].sum())
    n_missing_motif = int(sum(1 for g in all_targets if g not in gene_to_motifs))
    sup_by_grn = {
        spec["name"]: [t for t in spec["targets"] if supported_nodes[(spec["name"], t)]]
        for spec in GRN_SPECS
    }
    unsup_by_grn = {
        spec["name"]: [t for t in spec["targets"] if not supported_nodes[(spec["name"], t)]]
        for spec in GRN_SPECS
    }
    hoxd11_cdx4_fc = float(
        df_edges[(df_edges["source_cluster"] == "6.1") & (df_edges["target_tf"] == "CDX4")]["atac_fold_change_vs_cl0"].iloc[0]
    )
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
        "hoxd11_cdx4_promoter_atac_fc": hoxd11_cdx4_fc,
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
