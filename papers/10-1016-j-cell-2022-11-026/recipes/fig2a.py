# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2A of Joung, Ma, Tay et al. (Cell 2023): Global TF correlation & 100-program NMF heatmap.

Computes mean NMF program weights across all 3,266 TF ORFs from the 671,453-cell TF Atlas,
z-scores each of the 100 NMF programs across TF ORFs, clusters TF ORFs by Ward hierarchical
clustering with correlation distance (1 - r), and plots the TF family bar, mean diffusion
pseudotime bar, 3,266 x 3,266 pairwise Pearson correlation matrix, and 100 x 3,266 NMF weight
heatmap with the 10 published Figure 2A co-functional TF annotations.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle


FAMILY_COLORS = {
    "ZF-C2H2": "#f6d5c8",
    "ZF-other": "#cde8f4",
    "Homeobox": "#22a84a",
    "MYB": "#f5b67c",
    "bZIP": "#ec6a70",
    "ARID": "#587d8b",
    "Forkhead": "#f4b9a4",
    "ZBTB": "#8b72b0",
    "Nuclear Receptor": "#44b7ec",
    "HMG": "#66a979",
    "bHLH": "#a23e8f",
    "T-box": "#599ad3",
    "ETS": "#69bfa8",
    "SMAD": "#255033",
    "E2F": "#d5e4a5",
    "THAP": "#e7d2e7",
    "RHD": "#6a4c70",
    "Misc": "#c7bfb1",
    "Ctrl": "#555555",
}


def classify_tf_family(gene: str) -> str:
    g = gene.upper()
    if g in ("GFP", "MCHERRY"):
        return "Ctrl"
    if g.startswith(("ZBTB",)):
        return "ZBTB"
    if g.startswith(("ZNF", "ZFP", "ZSCAN", "ZKSCAN", "KLF", "GLI", "SP1", "SP2", "SP3", "SP4", "SP5", "SP6", "SP7", "SP8", "SP9", "EGR", "PRDM", "OSR", "SNAI", "SCRT", "SALL", "IKZF", "BCL11", "ZEB", "WT1", "YY1", "YY2", "CTCF", "CTCFL", "MAZ", "PATZ", "ZIC", "OVOL", "HIC1", "HIC2")):
        return "ZF-C2H2"
    if g.startswith(("GATA", "ZFHX", "ZFAT", "ZMYM", "ZC3H", "ZC4H", "ZBED", "ZRANB", "GATAD", "TRPS", "MYT1", "INSM")):
        return "ZF-other"
    if g.startswith(("HOX", "LHX", "LMX", "PAX", "POU", "OTX", "PITX", "IRX", "NKX", "CDX", "HDX", "EMX", "DLX", "MSX", "BARX", "MEIS", "PBX", "SIX", "EN1", "EN2", "GBX", "GSX", "EVX", "HMX", "ISL", "NANOG", "CRX", "RAX", "VSX", "SHOX", "ARX", "ALX", "PRRX", "SATB", "CUX", "ONECUT", "HHEX", "PROX", "TGIF", "PKNOX", "UNCX", "VENTX", "DRGX", "PROP1", "HESX", "ESX1", "DUX", "LBX", "TLX", "VAX", "MNX", "PDX", "BSX", "DBX", "NOBOX")):
        return "Homeobox"
    if g.startswith(("MYB", "DMTF", "TERF", "SNAPC")):
        return "MYB"
    if g.startswith(("ATF", "BATF", "FOS", "JUN", "MAF", "CREB", "CEBP", "NFE", "NRL", "XBP", "DDIT3", "BACH", "DBP", "HLF", "TEF")):
        return "bZIP"
    if g.startswith("ARID"):
        return "ARID"
    if g.startswith("FOX"):
        return "Forkhead"
    if g.startswith(("NR0", "NR1", "NR2", "NR3", "NR4", "NR5", "NR6", "ESR", "PPAR", "RARA", "RARB", "RARG", "RXR", "ROR", "HNF4", "VDR", "THRA", "THRB", "PGR", "AR")):
        return "Nuclear Receptor"
    if g.startswith(("SOX", "TCF7", "LEF1", "HMG", "TOX", "BBX", "CIC", "SRY")):
        return "HMG"
    if g.startswith(("ASCL", "NEUROD", "NEUROG", "MYOG", "MYF", "MYOD", "TWIST", "HAND", "MSGN", "MESP", "BHLH", "HES", "HEY", "ID1", "ID2", "ID3", "ID4", "MITF", "TFE", "MYC", "MAX", "MXD", "MXI", "OLIG", "HELT", "FERD3L", "NHLH", "TCF3", "TCF4", "TCF12", "TCF15", "TCF21", "TCF23", "MSC", "PTF1A", "ATOH", "TAL", "LYL", "USF", "SREBF", "ARNT", "AHR", "HIF", "EPAS", "NPAS", "CLOCK", "SIM", "NCOA")):
        return "bHLH"
    if g in ("T", "TBXT", "EOMES", "MGA") or g.startswith("TBX"):
        return "T-box"
    if g.startswith(("ETS", "ETV", "ERG", "FLI1", "ELK", "ELF", "SPI1", "SPIB", "SPIC", "FEV", "GABPA", "ERF", "EHF", "SPDEF")):
        return "ETS"
    if g.startswith("SMAD"):
        return "SMAD"
    if g.startswith(("E2F", "TFDP")):
        return "E2F"
    if g.startswith("THAP"):
        return "THAP"
    if g.startswith(("NFKB", "REL", "NFATC", "NFAT5")):
        return "RHD"
    return "Misc"


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)
        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            obs = adata.obs[["TF", "dpt_pseudotime"]].copy()
            nmf = np.asarray(adata.obsm["NMF"], dtype=np.float64)
        finally:
            adata.file.close()

    tf_arr = obs["TF"].astype(str).to_numpy()
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
    tf_list = sorted(obs["TF"].astype(str).unique().tolist())
    n_tfs = len(tf_list)
    n_progs = nmf.shape[1]
    tf_to_idx = {tf: i for i, tf in enumerate(tf_list)}
    cell_tf_idx = np.array([tf_to_idx[t] for t in tf_arr], dtype=np.int32)
    tf_counts = np.bincount(cell_tf_idx, minlength=n_tfs).astype(np.float64)

    tf_nmf = np.zeros((n_tfs, n_progs), dtype=np.float64)
    np.add.at(tf_nmf, cell_tf_idx, nmf)
    tf_nmf /= tf_counts[:, None]

    tf_dpt = np.zeros(n_tfs, dtype=np.float64)
    np.add.at(tf_dpt, cell_tf_idx, dpt)
    tf_dpt /= tf_counts

    # Column-wise z-score of each NMF program across the 3,266 TF ORFs
    z_nmf = (tf_nmf - tf_nmf.mean(axis=0, keepdims=True)) / (tf_nmf.std(axis=0, keepdims=True) + 1e-12)

    # Pairwise Pearson correlation across 100 z-scored NMF programs & Ward clustering with 1 - r
    corr_dist = pdist(z_nmf, metric="correlation")
    corr_dist = np.nan_to_num(corr_dist, nan=1.0, posinf=1.0, neginf=0.0)
    corr_dist = np.clip(corr_dist, 0.0, 2.0)
    Z = linkage(corr_dist, method="ward")
    order = leaves_list(Z)

    # Orient dendrogram so high-pseudotime differentiated TFs sit on the left (matching Figure 2A)
    left_dpt = float(tf_dpt[order[: n_tfs // 4]].mean())
    right_dpt = float(tf_dpt[order[-n_tfs // 4 :]].mean())
    if right_dpt > left_dpt:
        order = order[::-1]

    z_ord = z_nmf[order]
    tf_ord = [tf_list[i] for i in order]
    genes_ord = [t.split("-", 1)[1] for t in tf_ord]
    dpt_ord = tf_dpt[order]

    # Exact 3,266 x 3,266 Pearson correlation matrix on z_ord
    z_centered = z_ord - z_ord.mean(axis=1, keepdims=True)
    z_norm = z_centered / (np.linalg.norm(z_centered, axis=1, keepdims=True) + 1e-12)
    corr_mat = z_norm @ z_norm.T

    # Order the 100 NMF programs by enriched (0..49) sorted by peak TF position, then depleted (50..99)
    enr_peak = [int(np.argmax(z_ord[:, k])) for k in range(50)]
    dep_peak = [int(np.argmax(z_ord[:, k])) for k in range(50, 100)]
    prog_order = sorted(range(50), key=lambda k: enr_peak[k]) + sorted(range(50, 100), key=lambda k: dep_peak[k - 50])
    nmf_heat = z_ord[:, prog_order].T  # (100, 3266)

    gene_to_positions: dict[str, list[int]] = {}
    for pos, g in enumerate(genes_ord):
        gene_to_positions.setdefault(g, []).append(pos)

    def max_pair_r(g1: str, g2: str) -> float:
        p1 = gene_to_positions.get(g1, [])
        p2 = gene_to_positions.get(g2, [])
        vals = [float(corr_mat[a, b]) for a in p1 for b in p2 if a != b]
        return max(vals) if vals else 0.0

    gfp_mcherry_r = max_pair_r("GFP", "mCherry")
    cdx1_cdx2_hdx_r = float(np.mean([max_pair_r("CDX1", "CDX2"), max_pair_r("CDX1", "HDX"), max_pair_r("CDX2", "HDX")]))
    esrrb_nanog_r = max_pair_r("ESRRB", "NANOG")
    klf17_klf_r = float(np.mean([max_pair_r("KLF17", g) for g in ("KLF1", "KLF2", "KLF4", "KLF5")]))
    dmrta2_tbxt_r = max_pair_r("DMRTA2", "T")
    pax2_pax5_r = max_pair_r("PAX2", "PAX5")

    # Locate dense active-isoform diagonal blocks for zoomed Panels B and C
    b_progs = [11, 5, 29, 3, 20, 23, 38, 9]
    c_progs = [37, 27, 19, 22, 4, 14, 25]
    b_seeds = ["T", "DMRTA2", "SOX6", "MSGN1", "MYOG", "LHX9", "LHX2", "HOXA10", "HOXA11", "GRHL3"]
    c_seeds = ["PAX5", "PAX2", "KLF5", "KLF4", "KLF17", "ESRRB", "NANOG", "HNF4A", "NR1H2"]

    def dense_window(seed_genes: list[str], progs: list[int], width: int = 240) -> tuple[int, int]:
        pts = [
            p
            for g in seed_genes
            for p in gene_to_positions.get(g, [])
            if z_ord[p, progs].max() > 1.5
        ]
        if not pts:
            pts = [p for g in seed_genes for p in gene_to_positions.get(g, [])]
        best_lo, best_cnt = 0, -1
        for p in sorted(pts):
            lo = max(0, min(n_tfs - width, p - width // 4))
            cnt = sum(1 for x in pts if lo <= x <= lo + width)
            if cnt > best_cnt:
                best_cnt = cnt
                best_lo = lo
        in_win = [x for x in pts if best_lo <= x <= best_lo + width]
        lo = max(0, min(in_win) - 18) if in_win else best_lo
        hi = min(n_tfs - 1, max(in_win) + 18) if in_win else min(n_tfs - 1, best_lo + width)
        return lo, hi

    b_lo, b_hi = dense_window(b_seeds, b_progs, width=280)
    c_lo, c_hi = dense_window(c_seeds, c_progs, width=280)

    # --- Plot matching Figure 2A ---
    fig = plt.figure(figsize=(14.8, 9.9), dpi=200)
    gs = fig.add_gridspec(
        4, 2,
        height_ratios=[0.032, 0.032, 1.0, 0.42],
        width_ratios=[1.0, 0.22],
        hspace=0.025, wspace=0.03,
        left=0.055, right=0.98, top=0.94, bottom=0.11,
    )

    # Top strip 1: TF family
    ax_fam = fig.add_subplot(gs[0, 0])
    fams = [classify_tf_family(g) for g in genes_ord]
    fam_rgb = np.array([matplotlib.colors.to_rgb(FAMILY_COLORS[f]) for f in fams], dtype=np.float32)[None, :, :]
    ax_fam.imshow(fam_rgb, aspect="auto", interpolation="none")
    ax_fam.set_xticks([])
    ax_fam.set_yticks([])
    for sp in ax_fam.spines.values():
        sp.set_visible(False)
    ax_fam.set_title("transcription factors", fontsize=12, pad=8)
    ax_fam.text(1.01, 0.5, "TF family", transform=ax_fam.transAxes, va="center", ha="left", fontsize=9.5)
    ax_fam.text(-0.045, 2.2, "A", transform=ax_fam.transAxes, fontsize=15, fontweight="bold", va="top")

    # Top strip 2: mean pseudotime
    ax_dpt = fig.add_subplot(gs[1, 0])
    red_cmap = LinearSegmentedColormap.from_list("dpt_red", ["#fff5f0", "#fc9272", "#de2d26", "#67000d"])
    dpt_vmax = float(np.percentile(dpt_ord, 99.0))
    dpt_vmin = float(np.percentile(dpt_ord, 5.0))
    im_dpt = ax_dpt.imshow(dpt_ord[None, :], aspect="auto", cmap=red_cmap, vmin=dpt_vmin, vmax=dpt_vmax, interpolation="none")
    ax_dpt.set_xticks([])
    ax_dpt.set_yticks([])
    for sp in ax_dpt.spines.values():
        sp.set_visible(False)
    ax_dpt.text(1.01, 0.5, "pseudotime", transform=ax_dpt.transAxes, va="center", ha="left", fontsize=9.5)

    # Middle panel: 3,266 x 3,266 pairwise Pearson correlation heatmap
    ax_cor = fig.add_subplot(gs[2, 0])
    im_cor = ax_cor.imshow(corr_mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=0.4, interpolation="none")
    ax_cor.set_ylabel("transcription factors", fontsize=11.5)
    ax_cor.set_xticks([])
    ax_cor.set_yticks([])
    for lbl, lo, hi in [("B", b_lo, b_hi), ("C", c_lo, c_hi)]:
        if hi - lo > 15:
            ax_cor.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, edgecolor="white", lw=1.4))
            ax_cor.text(hi + 28, (lo + hi) / 2, lbl, color="white", fontsize=10.5, fontweight="bold", va="center")

    # Bottom panel: 100 x 3,266 NMF z-score heatmap
    ax_nmf = fig.add_subplot(gs[3, 0])
    im_nmf = ax_nmf.imshow(nmf_heat, aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0, interpolation="none")
    ax_nmf.set_ylabel("gene programs", fontsize=11.5)
    ax_nmf.set_xticks([])
    ax_nmf.set_yticks([])
    prog_to_row = {pid: r for r, pid in enumerate(prog_order)}
    for lbl, lo, hi, progs in [("B", b_lo, b_hi, b_progs), ("C", c_lo, c_hi, c_progs)]:
        rows = [prog_to_row[p] for p in progs if p in prog_to_row]
        if rows and hi - lo > 15:
            r_lo = max(0, min(rows) - 1)
            r_hi = min(n_progs - 1, max(rows) + 1)
            ax_nmf.add_patch(Rectangle((lo, r_lo), hi - lo, r_hi - r_lo, fill=False, edgecolor="black", lw=1.2))
            ax_nmf.text(hi + 22, (r_lo + r_hi) / 2, lbl, color="black", fontsize=9.5, fontweight="bold", va="center")

    # Exact 10 published Figure 2A bottom annotation groups (ESRRB/NANOG & KLF1-17 belong in Panel 2C)
    bottom_groups = [
        ("GFP\nmCherry", ["GFP", "mCherry"], "#d62728"),
        ("CDX1/2\nHDX", ["CDX1", "CDX2", "HDX"], "#888888"),
        ("SCRT1\nSCRT2", ["SCRT1", "SCRT2"], "#e69f00"),
        ("IRF2\nIRF8/3", ["IRF2", "IRF8", "IRF3"], "#2ca02c"),
        ("SNAI3\nSNAI1/2", ["SNAI1", "SNAI2", "SNAI3"], "#d62728"),
        ("PITX2/3\nOTX1/2, CRX", ["PITX2", "PITX3", "OTX1", "OTX2", "CRX"], "#e69f00"),
        ("MYC/MYCN\nE2F5", ["MYC", "MYCN", "E2F5"], "#1f77b4"),
        ("NR4A1-3", ["NR4A1", "NR4A2", "NR4A3"], "#e69f00"),
        ("HELT\nOLIG3", ["HELT", "OLIG3"], "#2ca02c"),
        ("IRX1/3/5", ["IRX5", "IRX3", "IRX1"], "#e69f00"),
    ]
    placed = []
    for label, gnames, ecol in bottom_groups:
        pts = [p for g in gnames for p in gene_to_positions.get(g, [])]
        if not pts:
            continue
        x_med = float(np.median(pts))
        placed.append((x_med, label, ecol))
    placed.sort(key=lambda x: x[0])
    x_targets = np.linspace(0.03, 0.96, len(placed)) if placed else []
    for (x_med, label, ecol), xt in zip(placed, x_targets):
        ax_nmf.annotate(
            label,
            xy=(x_med, 99.5),
            xytext=(xt, -0.22),
            xycoords="data",
            textcoords="axes fraction",
            ha="center",
            va="top",
            fontsize=7.4,
            bbox={"boxstyle": "square,pad=0.20", "facecolor": "white", "edgecolor": ecol, "lw": 1.0},
            arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.65},
            annotation_clip=False,
        )

    # Right sidebar: TF family legend + colorbars
    ax_leg = fig.add_subplot(gs[2, 1])
    ax_leg.axis("off")
    handles = [Patch(facecolor=col, edgecolor="none", label=fam) for fam, col in FAMILY_COLORS.items()]
    ax_leg.legend(
        handles=handles,
        title="TF family",
        ncol=2,
        loc="upper left",
        frameon=False,
        fontsize=7.8,
        title_fontsize=9.5,
        columnspacing=0.6,
        handlelength=1.0,
        handletextpad=0.35,
    )

    cax_dpt = fig.add_axes([0.825, 0.50, 0.11, 0.015])
    cb_dpt = fig.colorbar(im_dpt, cax=cax_dpt, orientation="horizontal")
    cb_dpt.set_ticks([dpt_vmin, dpt_vmax])
    cb_dpt.set_ticklabels(["low", "high"])
    cb_dpt.ax.tick_params(labelsize=8.5, length=0)
    cb_dpt.set_label("pseudotime", fontsize=9.5, labelpad=3)
    cb_dpt.ax.xaxis.set_label_position("top")

    cax_cor = fig.add_axes([0.825, 0.43, 0.11, 0.015])
    cb_cor = fig.colorbar(im_cor, cax=cax_cor, orientation="horizontal")
    cb_cor.set_ticks([0.0, 0.4])
    cb_cor.set_ticklabels(["<0", ">0.4"])
    cb_cor.ax.tick_params(labelsize=8.5, length=0)
    cb_cor.set_label("Pearson correlation", fontsize=9.5, labelpad=3)
    cb_cor.ax.xaxis.set_label_position("top")

    cax_nmf = fig.add_axes([0.825, 0.26, 0.11, 0.015])
    cb_nmf = fig.colorbar(im_nmf, cax=cax_nmf, orientation="horizontal")
    cb_nmf.set_ticks([-3.0, 3.0])
    cb_nmf.set_ticklabels(["<-3", ">3"])
    cb_nmf.ax.tick_params(labelsize=8.5, length=0)
    cb_nmf.set_label("z-score of NMF weights", fontsize=9.5, labelpad=3)
    cb_nmf.ax.xaxis.set_label_position("top")

    ax_ann_leg = fig.add_axes([0.815, 0.05, 0.16, 0.16])
    ax_ann_leg.axis("off")
    ann_handles = [
        Patch(facecolor="white", edgecolor="#d62728", lw=1.2, label="functionally equivalent"),
        Patch(facecolor="white", edgecolor="#1f77b4", lw=1.2, label="regulate one another"),
        Patch(facecolor="white", edgecolor="#2ca02c", lw=1.2, label="cooperate"),
        Patch(facecolor="white", edgecolor="#e69f00", lw=1.2, label="same TF family"),
        Patch(facecolor="white", edgecolor="#888888", lw=1.2, label="uncharacterized"),
    ]
    ax_ann_leg.legend(
        handles=ann_handles,
        title="TF annotation",
        loc="upper left",
        frameon=False,
        fontsize=8.2,
        title_fontsize=9.2,
        handlelength=1.1,
        handletextpad=0.45,
    )

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "n_tf_orfs": n_tfs,
        "n_nmf_programs": n_progs,
        "n_annotated_groups_plotted": len(placed),
        "gfp_mcherry_strongly_correlated": bool(gfp_mcherry_r > 0.5),
        "cdx1_cdx2_hdx_positively_correlated": bool(cdx1_cdx2_hdx_r > 0.3),
        "esrrb_nanog_positively_correlated": bool(esrrb_nanog_r > 0.3),
        "klf17_klf_activators_positively_correlated": bool(klf17_klf_r > 0.3),
        "dmrta2_tbxt_positively_correlated": bool(dmrta2_tbxt_r > 0.3),
        "pax2_pax5_positively_correlated": bool(pax2_pax5_r > 0.3),
        "gfp_mcherry_pearson_r": round(gfp_mcherry_r, 4),
        "cdx1_cdx2_hdx_mean_r": round(cdx1_cdx2_hdx_r, 4),
        "esrrb_nanog_pearson_r": round(esrrb_nanog_r, 4),
        "klf17_klf_activators_mean_r": round(klf17_klf_r, 4),
        "dmrta2_tbxt_pearson_r": round(dmrta2_tbxt_r, 4),
        "pax2_pax5_pearson_r": round(pax2_pax5_r, 4),
        "cdx1_hdx_r": round(max_pair_r("CDX1", "HDX"), 4),
        "cdx2_hdx_r": round(max_pair_r("CDX2", "HDX"), 4),
        "cdx1_cdx2_r": round(max_pair_r("CDX1", "CDX2"), 4),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
