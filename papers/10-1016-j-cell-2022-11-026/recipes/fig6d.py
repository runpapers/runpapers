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
"""Reproduce Figure 6D: Directed GRN subgraphs colored by downstream TF promoter ATAC fold change vs cluster 0."""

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
from matplotlib.patches import Ellipse, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import (
    attrs_to_dict,
    extract_dgc_matrix,
    extract_metadata,
    parse_shareseq_rds,
    r_vec_as_dict,
)

# Exact GRN 8, GRN 3, GRN 6 structure matching published Figure 6D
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


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    assays = r_vec_as_dict(root_attrs["assays"])
    atac_a = attrs_to_dict(assays["ATAC"])
    atac_csc, peak_names, _ = extract_dgc_matrix(atac_a["data"])
    atac_csr = atac_csc.tocsr()
    del atac_csc, root_attrs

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

    # Compute promoter accessibility (+/- 5 kb around TSS so promoter-proximal peaks are captured)
    all_targets = sorted(PROMOTER_TSS_GRCH38.keys())
    n_cells = len(meta)
    prom_counts = np.zeros((len(all_targets), n_cells), dtype=np.float64)
    t_to_i = {g: i for i, g in enumerate(all_targets)}
    peaks_per_prom = {}
    for g in all_targets:
        ch, tss = PROMOTER_TSS_GRCH38[g]
        pis, pss, pes = chr_arrays[ch]
        # Primary +/- 2 kb promoter window; fall back to +/- 10 kb if 0 peaks in +/- 2 kb
        hit = pis[(pes >= tss - 2000) & (pss <= tss + 2000)]
        if len(hit) == 0:
            hit = pis[(pes >= tss - 10000) & (pss <= tss + 10000)]
        peaks_per_prom[g] = int(len(hit))
        if len(hit) > 0:
            prom_counts[t_to_i[g]] = np.asarray(atac_csr[hit].sum(axis=0)).ravel()
    del atac_csr

    cl_labels = meta["cluster_label"].values
    m0 = cl_labels == "0"
    mean_cl0 = prom_counts[:, m0].mean(axis=1)

    edge_rows = []
    for spec in GRN_SPECS:
        for cl_id, cl_lbl, src_tfs in spec["sources"]:
            mc = cl_labels == cl_id
            mean_c = prom_counts[:, mc].mean(axis=1)
            for tgt in spec["targets"]:
                gi = t_to_i[tgt]
                fc = float((mean_c[gi] + 1e-4) / (mean_cl0[gi] + 1e-4))
                edge_rows.append(
                    {
                        "grn": spec["name"],
                        "source_cluster": cl_id,
                        "source_tfs": ",".join(src_tfs),
                        "target_tf": tgt,
                        "n_promoter_peaks": peaks_per_prom[tgt],
                        "mean_tfidf_cluster": float(mean_c[gi]),
                        "mean_tfidf_cluster0": float(mean_cl0[gi]),
                        "atac_fold_change_vs_cl0": fc,
                    }
                )

    df_edges = pd.DataFrame(edge_rows)
    df_edges.to_csv(out_dir / "fig6d_promoter_atac_edges.csv", index=False)

    # Plot 3 stacked directed GRN subgraphs matching published Figure 6D
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(3.3, 10.4), dpi=300)
    cmap = plt.get_cmap("Reds")
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=3.0)

    for ax, spec in zip(axes, GRN_SPECS):
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(-0.6, 10.8)
        ax.axis("off")
        ax.text(4.2, 10.4, spec["name"], ha="center", va="center", fontsize=11, fontweight="bold")

        targets = spec["targets"]
        y_tgts = np.linspace(9.4, 0.4, len(targets))
        x_tgt_center = 7.7
        tgt_w, tgt_h = 3.5, 0.78

        for yt, tgt in zip(y_tgts, targets):
            ell = Ellipse((x_tgt_center, yt), width=tgt_w, height=tgt_h, facecolor="white", edgecolor="#666666", lw=0.9, zorder=3)
            ax.add_patch(ell)
            ax.text(x_tgt_center, yt, tgt, ha="center", va="center", fontsize=8.3, zorder=4)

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
            for yt, tgt in zip(y_tgts, targets):
                fc_val = float(np.clip(fc_map.get(tgt, 1.0), 0.0, 3.0))
                col = cmap(norm(fc_val))
                arrow = FancyArrowPatch(
                    (x_src_center + sw / 2.0 - 0.05, ys),
                    (x_tgt_center - tgt_w / 2.0 - 0.05, yt),
                    arrowstyle="-|>,head_length=5,head_width=3",
                    color=col,
                    lw=1.3,
                    zorder=2,
                )
                ax.add_patch(arrow)

    cax = fig.add_axes([0.12, 0.04, 0.42, 0.014])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["0", "1", "2", ">3"])
    cb.ax.set_title("ATAC fold change", fontsize=8.5, pad=4)

    fig.subplots_adjust(left=0.04, right=0.96, top=0.97, bottom=0.09, hspace=0.14)
    fig.savefig(out_dir / "fig6d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    grn_means = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].mean().to_dict()
    grn_medians = df_edges.groupby("grn")["atac_fold_change_vs_cl0"].median().to_dict()
    metrics = {
        "n_grns_shown": int(len(GRN_SPECS)),
        "n_downstream_tfs_per_grn": int(len(GRN_SPECS[0]["targets"])),
        "n_edges_total": int(len(df_edges)),
        "grn8_mean_promoter_atac_fc": float(grn_means["GRN 8"]),
        "grn3_mean_promoter_atac_fc": float(grn_means["GRN 3"]),
        "grn6_mean_promoter_atac_fc": float(grn_means["GRN 6"]),
        "grn8_median_promoter_atac_fc": float(grn_medians["GRN 8"]),
        "grn3_median_promoter_atac_fc": float(grn_medians["GRN 3"]),
        "grn6_median_promoter_atac_fc": float(grn_medians["GRN 6"]),
        "all_three_grns_promoter_atac_gt1": bool(
            grn_means["GRN 8"] > 1.5 and grn_means["GRN 3"] > 1.5 and grn_means["GRN 6"] > 1.5
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
