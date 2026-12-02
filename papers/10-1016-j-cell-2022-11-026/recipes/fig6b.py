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
"""Reproduce Figure 6B: Joint SHARE-seq cluster marker dotplot (RNA and ATAC fold change)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import (
    attrs_to_dict,
    extract_dgc_matrix,
    extract_metadata,
    parse_shareseq_rds,
    r_vec_as_dict,
)

# Exact 27-cluster y-axis order matching published Figure 6B
CLUSTER_ORDER = [
    "0", "1.0", "1.1", "1.2", "1.3", "2.2", "2.0", "5",
    "8.0", "8.1", "11", "3.0", "9.1", "3.3", "9.0", "10",
    "7.1", "7.0", "2.1", "12", "4", "3.2", "3.1", "6.0",
    "6.1", "1.4", "2.3",
]

# Exact 45 marker genes x-axis order matching published Figure 6B
MARKERS_45 = [
    "SOX2", "PODXL", "EPCAM", "CHODL", "NGFR", "FOXA2", "DNAH5", "FOXJ1", "RASGRF2",
    "SLC2A1", "ATP2C2", "TAGLN", "ACTA2", "CDH6", "LUM", "GRHL3", "KRT8", "CDH1",
    "MYH9", "NCAM1", "HAPLN1", "SNAI2", "COL1A1", "PCSK2", "PAX7", "CDH5", "PECAM1",
    "KDR", "ZEB1", "PLXNA2", "TMTC2", "COL1A2", "TTN", "TBXT", "COL9A3", "PRDM16",
    "NRCAM", "MAP2", "HOXA10", "HOXB8", "HOXC4", "MLLT3", "ABCA1", "SERPINB9", "LRFN5",
]

# Canonical GRCh38 gene-body + 2kb upstream promoter coordinates (Ensembl GRCh38.p14): (chr, start, end, strand)
GENE_COORDS_GRCH38: dict[str, tuple[str, int, int, int]] = {
    "SOX2": ("chr3", 181711925, 181714436, 1),
    "PODXL": ("chr7", 131500254, 131558217, -1),
    "EPCAM": ("chr2", 47345158, 47387601, 1),
    "CHODL": ("chr21", 17901263, 18270231, 1),
    "NGFR": ("chr17", 49495286, 49515020, 1),
    "FOXA2": ("chr20", 22580998, 22585498, -1),
    "DNAH5": ("chr5", 13690328, 14011818, -1),
    "FOXJ1": ("chr17", 76136333, 76141256, -1),
    "RASGRF2": ("chr5", 80960234, 81230166, 1),
    "SLC2A1": ("chr1", 42925353, 42958904, -1),
    "ATP2C2": ("chr16", 84368476, 84465779, 1),
    "TAGLN": ("chr11", 117197509, 117207464, 1),
    "ACTA2": ("chr10", 88934815, 88991339, -1),
    "CDH6": ("chr5", 31193679, 31329146, 1),
    "LUM": ("chr12", 91102526, 91111682, -1),
    "GRHL3": ("chr1", 24199558, 24364482, 1),
    "KRT8": ("chr12", 52897182, 52949954, -1),
    "CDH1": ("chr16", 68737242, 68835543, 1),
    "MYH9": ("chr22", 36281277, 36388018, -1),
    "NCAM1": ("chr11", 112961275, 113278436, 1),
    "HAPLN1": ("chr5", 83637805, 83723528, -1),
    "SNAI2": ("chr8", 48917284, 48921740, -1),
    "COL1A1": ("chr17", 50184101, 50201704, -1),
    "PCSK2": ("chr20", 17226107, 17484578, 1),
    "PAX7": ("chr1", 18630846, 18748876, 1),
    "CDH5": ("chr16", 66366588, 66404784, 1),
    "PECAM1": ("chr17", 64319415, 64431594, -1),
    "KDR": ("chr4", 55078144, 55125623, -1),
    "ZEB1": ("chr10", 31318495, 31529814, 1),
    "PLXNA2": ("chr1", 208022242, 208244850, -1),
    "TMTC2": ("chr12", 82686880, 83134870, 1),
    "COL1A2": ("chr7", 94394360, 94431227, 1),
    "TTN": ("chr2", 178525989, 178830802, -1),
    "TBXT": ("chr6", 166157656, 166168815, -1),
    "COL9A3": ("chr20", 62816244, 62841164, 1),
    "PRDM16": ("chr1", 3069003, 3438621, 1),
    "NRCAM": ("chr7", 108147623, 108456717, -1),
    "MAP2": ("chr2", 209423988, 209734235, 1),
    "HOXA10": ("chr7", 27170592, 27180261, -1),
    "HOXB8": ("chr17", 48611377, 48618003, -1),
    "HOXC4": ("chr12", 54015897, 54056030, 1),
    "MLLT3": ("chr9", 20341669, 20622526, -1),
    "ABCA1": ("chr9", 104781006, 104928248, -1),
    "SERPINB9": ("chr6", 2887169, 2903318, -1),
    "LRFN5": ("chr14", 41606660, 41904549, 1),
}


def compute_fold_change_vs_other(cell_mat: np.ndarray, cl_labels: np.ndarray, clusters: list[str]) -> np.ndarray:
    """Compute per-cluster mean divided by mean across all other clusters."""
    n_cl = len(clusters)
    n_genes = cell_mat.shape[0]
    total_sum = cell_mat.sum(axis=1)
    n_total = cell_mat.shape[1]
    fc = np.ones((n_cl, n_genes), dtype=np.float64)
    for ci, cl in enumerate(clusters):
        m = cl_labels == cl
        n_c = int(m.sum())
        if n_c == 0 or n_c == n_total:
            continue
        c_sum = cell_mat[:, m].sum(axis=1)
        c_mean = c_sum / n_c
        o_mean = (total_sum - c_sum) / (n_total - n_c)
        fc[ci] = (c_mean + 1e-6) / (o_mean + 1e-6)
    return fc


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    assays = r_vec_as_dict(root_attrs["assays"])

    # Extract normalized RNA counts for the 45 marker genes (map TBXT -> T alias if needed)
    rna_a = attrs_to_dict(assays["RNA"])
    rna_csc, rna_genes, _ = extract_dgc_matrix(rna_a["counts"])
    rna_csr = rna_csc.tocsr()
    del rna_csc
    g2i = {g: i for i, g in enumerate(rna_genes)}
    rna_row_idx = [g2i[g] if g in g2i else g2i["T"] for g in MARKERS_45]
    # Library-size normalize RNA counts (CP10K) so fold changes reflect expression rate
    rna_sub = rna_csr[rna_row_idx].toarray().astype(np.float64)
    del rna_csr
    rna_lib = np.maximum(meta["nCount_RNA"].values, 1.0)
    rna_cp10k = rna_sub / rna_lib[None, :] * 1e4

    # Extract Signac TF-IDF ATAC accessibility overlapping each gene locus (+2kb upstream promoter)
    atac_a = attrs_to_dict(assays["ATAC"])
    atac_csc, peak_names, _ = extract_dgc_matrix(atac_a["data"])
    atac_csr = atac_csc.tocsr()
    del atac_csc, root_attrs

    # Index peaks by chromosome for O(P) fast interval matching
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
    atac_gene_counts = np.zeros((len(MARKERS_45), n_cells), dtype=np.float64)
    peaks_per_gene = {}
    for gi, g in enumerate(MARKERS_45):
        ch, gs, ge, strand = GENE_COORDS_GRCH38[g]
        w_start = gs - 2000 if strand == 1 else gs
        w_end = ge if strand == 1 else ge + 2000
        if ch in chr_arrays:
            pis, pss, pes = chr_arrays[ch]
            hit = pis[(pes >= w_start) & (pss <= w_end)]
            peaks_per_gene[g] = int(len(hit))
            if len(hit) > 0:
                atac_gene_counts[gi] = np.asarray(atac_csr[hit].sum(axis=0)).ravel()
        else:
            peaks_per_gene[g] = 0
    del atac_csr

    cl_labels = meta["cluster_label"].values
    rna_fc = compute_fold_change_vs_other(rna_cp10k, cl_labels, CLUSTER_ORDER)
    atac_fc = compute_fold_change_vs_other(atac_gene_counts, cl_labels, CLUSTER_ORDER)

    # Export tidy CSVs
    pd.DataFrame(rna_fc, index=CLUSTER_ORDER, columns=MARKERS_45).to_csv(out_dir / "fig6b_rna_fold_change.csv")
    pd.DataFrame(atac_fc, index=CLUSTER_ORDER, columns=MARKERS_45).to_csv(out_dir / "fig6b_atac_fold_change.csv")

    # Plot Figure 6B dotplot (color = RNA FC [0..3], size = ATAC FC [1..3])
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.linewidth": 0.9,
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)

    n_cl, n_g = rna_fc.shape
    xs, ys = np.meshgrid(np.arange(n_g), np.arange(n_cl))
    rna_clip = np.clip(rna_fc, 0.0, 3.0)
    atac_clip = np.clip(atac_fc, 0.5, 3.0)
    # Map ATAC FC [0.5..3.0] to clean marker area [8..120]
    sizes = 8.0 + ((atac_clip - 0.5) / 2.5) ** 1.35 * 112.0

    sc = ax.scatter(
        xs.ravel(),
        ys.ravel(),
        c=rna_clip.ravel(),
        s=sizes.ravel(),
        cmap="viridis",
        vmin=0.0,
        vmax=3.0,
        edgecolors="none",
    )

    ax.set_yticks(np.arange(n_cl))
    ax.set_yticklabels(CLUSTER_ORDER, fontsize=8.0)
    ax.set_ylabel("cluster", fontsize=10)
    ax.invert_yaxis()

    ax.set_xticks(np.arange(n_g))
    ax.set_xticklabels(MARKERS_45, rotation=90, fontsize=8.0, fontstyle="italic")
    ax.set_xlim(-0.8, n_g - 0.2)
    ax.set_ylim(n_cl - 0.3, -0.7)

    # Colorbar for RNA fold change
    cax = fig.add_axes([0.92, 0.54, 0.018, 0.34])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["0", "1", "2", ">3"])
    cb.set_label("RNA fold change", fontsize=9)

    # Size legend for ATAC fold change
    size_vals = [3.0, 2.0, 1.0]
    size_lbls = [">3", "2", "1"]
    size_handles = [
        plt.scatter(
            [], [], s=8.0 + ((v - 0.5) / 2.5) ** 1.35 * 112.0, color="#3b2663", edgecolors="none", label=lbl
        )
        for v, lbl in zip(size_vals, size_lbls)
    ]
    fig.legend(
        handles=size_handles,
        title="ATAC fold change",
        loc="center left",
        bbox_to_anchor=(0.905, 0.28),
        frameon=False,
        fontsize=8.5,
        title_fontsize=9,
        labelspacing=1.0,
    )

    fig.subplots_adjust(left=0.07, right=0.89, top=0.96, bottom=0.16)
    fig.savefig(out_dir / "fig6b.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6b.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Key marker checks matching Figure 6B visual peaks
    df_r = pd.DataFrame(rna_fc, index=CLUSTER_ORDER, columns=MARKERS_45)
    df_a = pd.DataFrame(atac_fc, index=CLUSTER_ORDER, columns=MARKERS_45)
    corr_ra = float(np.corrcoef(np.log1p(rna_fc.ravel()), np.log1p(atac_fc.ravel()))[0, 1])

    key_checks = {
        "foxa2_in_8_0": float(df_r.loc["8.0", "FOXA2"]) > 2.5,
        "foxj1_in_8_0": float(df_r.loc["8.0", "FOXJ1"]) > 2.5,
        "grhl3_in_9_1": float(df_r.loc["9.1", "GRHL3"]) > 2.5,
        "cdh5_pecam1_kdr_in_7_1": (
            float(df_r.loc["7.1", "CDH5"]) > 2.5
            and float(df_r.loc["7.1", "PECAM1"]) > 2.5
            and float(df_r.loc["7.1", "KDR"]) > 2.5
        ),
        "hox_in_6_0": float(df_r.loc["6.0", "HOXA10"]) > 2.5 and float(df_r.loc["6.0", "HOXB8"]) > 2.5,
        "zeb1_col1a2_in_7_0": float(df_r.loc["7.0", "ZEB1"]) > 2.5 and float(df_r.loc["7.0", "COL1A2"]) > 2.5,
        "ttn_in_2_1": float(df_r.loc["2.1", "TTN"]) > 2.0,
        "map2_in_3_1": float(df_r.loc["3.1", "MAP2"]) > 2.0,
    }

    metrics = {
        "n_clusters_plotted": int(n_cl),
        "n_marker_genes": int(n_g),
        "n_genes_with_atac_peaks": int(sum(v > 0 for v in peaks_per_gene.values())),
        "rna_atac_log_fc_pearson_r": corr_ra,
        "atac_rna_positive_concordance": bool(corr_ra > 0.25),
        "key_cluster_markers_enriched": bool(all(key_checks.values())),
        "key_checks_detail": key_checks,
        "cdh5_7_1_rna_fc": float(df_r.loc["7.1", "CDH5"]),
        "cdh5_7_1_atac_fc": float(df_a.loc["7.1", "CDH5"]),
        "grhl3_9_1_rna_fc": float(df_r.loc["9.1", "GRHL3"]),
        "grhl3_9_1_atac_fc": float(df_a.loc["9.1", "GRHL3"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
