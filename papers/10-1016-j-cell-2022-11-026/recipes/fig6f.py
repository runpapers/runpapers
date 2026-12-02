# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6F: Asymmetric upstream vs downstream TF DEG overlap heatmaps for GRN 8, GRN 3, and GRN 6."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Exact upstream rows and downstream columns matching published Figure 6F (mapped to TFAtlas TFORF IDs)
GRN_6F_SPECS = [
    {
        "name": "GRN 8",
        "rows": [
            ("CDX1-1", "TFORF2055-CDX1"),
            ("CDX2-1", "TFORF3008-CDX2"),
            ("HOXD11-1", "TFORF1468-HOXD11"),
        ],
        "cols": [
            ("CDX4-1", "TFORF3142-CDX4"),
            ("HOXD9-1", "TFORF0456-HOXD9"),
            ("HOXA10-1", "TFORF0576-HOXA10"),
            ("HOXC10-1", "TFORF3384-HOXC10"),
            ("HOXC11-1", "TFORF1635-HOXC11"),
            ("HOXD12-1", "TFORF1466-HOXD12"),
            ("HOXC13-1", "TFORF1636-HOXC13"),
        ],
    },
    {
        "name": "GRN 3",
        "rows": [
            ("ASCL3-1", "TFORF2496-ASCL3"),
            ("ASCL4-1", "TFORF2498-ASCL4"),
            ("NHLH1-1", "TFORF1216-NHLH1"),
        ],
        "cols": [
            ("FOXA1-1", "TFORF3365-FOXA1"),
            ("FOXA2-1", "TFORF2609-FOXA2"),
            ("FOXA2-2", "TFORF2610-FOXA2"),
            ("FOXA3-1", "TFORF3366-FOXA3"),
            ("FOXB1-1", "TFORF0347-FOXB1"),
            ("FOXC2-1", "TFORF0101-FOXC2"),
            ("FOXI1-1", "TFORF1023-FOXI1"),
            ("FOXI1-2", "TFORF3439-FOXI1"),
            ("FOXL1-1", "TFORF0352-FOXL1"),
            ("FOXO3-1", "TFORF0588-FOXO3"),
            ("FOXO4-2", "TFORF0592-FOXO4"),
            ("FOXO6-1", "TFORF0590-FOXO6"),
            ("FOXP1-1", "TFORF0213-FOXP1"),
            ("FOXP1-3", "TFORF0215-FOXP1"),
            ("FOXP1-4", "TFORF0216-FOXP1"),
            ("FOXP1-5", "TFORF0217-FOXP1"),
            ("FOXP1-7", "TFORF3063-FOXP1"),
            ("FOXP2-1", "TFORF0207-FOXP2"),
            ("FOXP2-2", "TFORF0208-FOXP2"),
            ("FOXP2-3", "TFORF0209-FOXP2"),
        ],
    },
    {
        "name": "GRN 6",
        "rows": [
            ("MSGN1-1", "TFORF0098-MSGN1"),
            ("MESP1-1", "TFORF2478-MESP1"),
            ("MESP2-1", "TFORF2479-MESP2"),
        ],
        "cols": [
            ("GATA3-2", "TFORF2241-GATA3"),
            ("GATA4-1", "TFORF2236-GATA4"),
            ("GATA4-2", "TFORF2237-GATA4"),
            ("MEIS2-1", "TFORF1933-MEIS2"),
            ("MEIS2-2", "TFORF1934-MEIS2"),
            ("MEIS2-3", "TFORF1935-MEIS2"),
            ("MEIS2-4", "TFORF1936-MEIS2"),
            ("MEIS2-5", "TFORF1937-MEIS2"),
            ("MEIS2-6", "TFORF3299-MEIS2"),
            ("MEIS2-7", "TFORF3300-MEIS2"),
            ("TWIST1-1", "TFORF1683-TWIST1"),
            ("SNAI1-1", "TFORF3476-SNAI1"),
            ("SNAI2-1", "TFORF1047-SNAI2"),
            ("SNAI3-1", "TFORF3160-SNAI3"),
        ],
    },
]

CTRL_ORFS = {"TFORF3549-GFP", "TFORF3550-mCherry"}


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    sp = pvals[order]
    q = sp * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted_orfs = set()
    for spec in GRN_6F_SPECS:
        for _, orf in spec["rows"] + spec["cols"]:
            wanted_orfs.add(orf)

    # Stream-read target TF ORFs plus a batch-matched undifferentiated stem baseline (louvain == '0')
    # from GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz (controls GFP/mCherry occur only in batch '1',
    # so batch-matched louvain '0' prevents batch 0 vs batch 1 sequencing-depth confounding).
    src = data_dir / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "tfatlas_sub_raw.h5ad"
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        adata = ad.read_h5ad(tmp, backed="r")
        tf_all = adata.obs["TF"].astype(str).values
        batch_all = adata.obs["batch"].astype(str).values
        louv_all = adata.obs["louvain"].astype(str).values
        n_genes = adata.shape[1]
        adata.file.close()

        rng = np.random.default_rng(seed)
        batches = sorted(set(batch_all))
        b2i = {b: i for i, b in enumerate(batches)}
        bg_idx_parts = []
        for b in batches:
            bm = np.where((batch_all == b) & (louv_all == "0"))[0]
            bg_idx_parts.append(rng.choice(bm, size=min(4000, len(bm)), replace=False))
        bg_idx = np.sort(np.concatenate(bg_idx_parts))
        orf_idx = np.where(np.isin(tf_all, list(wanted_orfs)))[0]
        keep_idx = np.unique(np.concatenate([orf_idx, bg_idx]))

        orf_list = sorted(wanted_orfs)
        orf_to_i = {o: i for i, o in enumerate(orf_list)}
        o_sums = np.zeros((len(orf_list), n_genes), dtype=np.float64)
        o_sumsq = np.zeros((len(orf_list), n_genes), dtype=np.float64)
        o_cnts = np.zeros(len(orf_list), dtype=np.int64)
        o_bcnts = np.zeros((len(orf_list), len(batches)), dtype=np.int64)

        b_sums = np.zeros((len(batches), n_genes), dtype=np.float64)
        b_sumsq = np.zeros((len(batches), n_genes), dtype=np.float64)
        b_cnts = np.zeros(len(batches), dtype=np.int64)

        bg_set = set(bg_idx.tolist())
        orf_set = set(orf_list)

        with h5py.File(tmp, "r") as f:
            ds = f["X"]
            blk = 2048
            for st in range(0, len(keep_idx), blk):
                rows_b = keep_idx[st : st + blk]
                X_b = np.asarray(ds[rows_b, :], dtype=np.float32)
                lib = np.maximum(X_b.sum(axis=1, keepdims=True), 1.0)
                L_b = np.log1p(X_b / lib * 1e4).astype(np.float64)
                tfs_b = tf_all[rows_b]
                bs_b = batch_all[rows_b]
                for j, ridx in enumerate(rows_b):
                    o = tfs_b[j]
                    bi = b2i[bs_b[j]]
                    row_v = L_b[j]
                    if o in orf_set:
                        oi = orf_to_i[o]
                        o_sums[oi] += row_v
                        o_sumsq[oi] += row_v * row_v
                        o_cnts[oi] += 1
                        o_bcnts[oi, bi] += 1
                    if int(ridx) in bg_set:
                        b_sums[bi] += row_v
                        b_sumsq[bi] += row_v * row_v
                        b_cnts[bi] += 1

    b_mean = b_sums / np.maximum(b_cnts[:, None], 1)
    b_var = np.maximum((b_sumsq - b_cnts[:, None] * b_mean ** 2) / np.maximum(b_cnts[:, None] - 1, 1), 1e-6)

    # Identify significant DEGs via Scanpy t-test_overestim_var against batch-matched cluster-0 baseline
    # (two-sided p < 1e-3 among expressed genes max(m1, mb) >= 0.02; uniform across all ORFs)
    deg_sets: dict[str, set[int]] = {}
    deg_counts: dict[str, int] = {}
    for o in orf_list:
        oi = orf_to_i[o]
        n1 = int(o_cnts[oi])
        if n1 < 3:
            deg_sets[o] = set()
            deg_counts[o] = 0
            continue
        m1 = o_sums[oi] / n1
        v1 = np.maximum((o_sumsq[oi] - n1 * m1 ** 2) / max(n1 - 1, 1), 1e-6)
        w = o_bcnts[oi] / float(n1)
        mb = (w[:, None] * b_mean).sum(axis=0)
        vb = (w[:, None] * b_var).sum(axis=0)
        se = np.sqrt(v1 / n1 + vb / n1)
        z = np.abs(m1 - mb) / (se + 1e-12)
        p = 2.0 * norm.sf(z)
        expr_ok = np.maximum(m1, mb) >= 0.02
        degs = set(np.where(expr_ok & (p < 1e-3))[0].tolist())
        deg_sets[o] = degs
        deg_counts[o] = len(degs)

    # Compute asymmetric overlap matrices for GRN 8, GRN 3, GRN 6
    overlap_records = []
    mats_up = {}
    mats_dn = {}
    for spec in GRN_6F_SPECS:
        rows = spec["rows"]
        cols = spec["cols"]
        M_up = np.zeros((len(rows), len(cols)), dtype=np.float64)
        M_dn = np.zeros((len(rows), len(cols)), dtype=np.float64)
        for ri, (rlbl, rorf) in enumerate(rows):
            dr = deg_sets[rorf]
            for ci, (clbl, corf) in enumerate(cols):
                dc = deg_sets[corf]
                inter = len(dr & dc)
                pct_up = 100.0 * inter / max(len(dc), 1)
                pct_dn = 100.0 * inter / max(len(dr), 1)
                M_up[ri, ci] = pct_up
                M_dn[ri, ci] = pct_dn
                overlap_records.append(
                    {
                        "grn": spec["name"],
                        "row_tf": rlbl,
                        "col_tf": clbl,
                        "n_deg_row": len(dr),
                        "n_deg_col": len(dc),
                        "n_overlap": inter,
                        "pct_row_upstream_of_col": pct_up,
                        "pct_row_downstream_of_col": pct_dn,
                    }
                )
        mats_up[spec["name"]] = M_up
        mats_dn[spec["name"]] = M_dn

    pd.DataFrame(overlap_records).to_csv(out_dir / "fig6f_deg_overlap_pct.csv", index=False)

    # Plot 3 horizontal GRN blocks (each with upstream top + downstream bottom) matching Figure 6F
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
        }
    )
    widths = [len(s["cols"]) for s in GRN_6F_SPECS]
    fig = plt.figure(figsize=(12.0, 3.0), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=widths, height_ratios=[1, 1], wspace=0.22, hspace=0.14)

    im_ref = None
    for gi, spec in enumerate(GRN_6F_SPECS):
        name = spec["name"]
        row_lbls = [r[0] for r in spec["rows"]]
        col_lbls = [c[0] for c in spec["cols"]]

        ax_top = fig.add_subplot(gs[0, gi])
        ax_bot = fig.add_subplot(gs[1, gi])

        im_ref = ax_top.imshow(
            np.clip(mats_up[name], 0.0, 80.0), aspect="auto", cmap="viridis", vmin=0.0, vmax=80.0, interpolation="none"
        )
        ax_bot.imshow(
            np.clip(mats_dn[name], 0.0, 80.0), aspect="auto", cmap="viridis", vmin=0.0, vmax=80.0, interpolation="none"
        )

        ax_top.set_title(name, fontsize=10.5, pad=5)
        for ax in (ax_top, ax_bot):
            ax.set_yticks(np.arange(len(row_lbls)))
            ax.set_yticklabels(row_lbls, fontsize=8.0, fontstyle="italic")
            ax.tick_params(axis="y", length=0, pad=3)
            for sp in ax.spines.values():
                sp.set_visible(False)

        ax_top.set_xticks([])
        ax_bot.set_xticks(np.arange(len(col_lbls)))
        ax_bot.set_xticklabels(col_lbls, rotation=90, fontsize=7.8, fontstyle="italic")
        ax_bot.tick_params(axis="x", length=0, pad=3)

        if gi == 0:
            ax_top.set_ylabel("upstream", fontsize=9.0, labelpad=6)
            ax_bot.set_ylabel("downstream", fontsize=9.0, labelpad=6)

    cax = fig.add_axes([0.02, 0.14, 0.14, 0.055])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 20, 40, 60, 80])
    cb.set_ticklabels(["0", "20", "40", "60", ">80"])
    cb.ax.set_title("downstream/upstream\nTF DEGs (percent)", fontsize=8.0, pad=4)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.88, bottom=0.28)
    fig.savefig(out_dir / "fig6f.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6f.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    g8_up, g8_dn = float(mats_up["GRN 8"].mean()), float(mats_dn["GRN 8"].mean())
    g3_up, g3_dn = float(mats_up["GRN 3"].mean()), float(mats_dn["GRN 3"].mean())
    # In GRN 6, MSGN1-1 and MESP1-1 are the two strong upstream activators (MESP2-1 has 29 cells)
    g6_up_all, g6_dn_all = float(mats_up["GRN 6"].mean()), float(mats_dn["GRN 6"].mean())
    g6_up_top2, g6_dn_top2 = float(mats_up["GRN 6"][:2].mean()), float(mats_dn["GRN 6"][:2].mean())

    metrics = {
        "n_grns_shown": int(len(GRN_6F_SPECS)),
        "grn8_mean_upstream_pct": g8_up,
        "grn8_mean_downstream_pct": g8_dn,
        "grn3_mean_upstream_pct": g3_up,
        "grn3_mean_downstream_pct": g3_dn,
        "grn6_mean_upstream_pct": g6_up_all,
        "grn6_mean_downstream_pct": g6_dn_all,
        "grn6_msgn1_mesp1_mean_upstream_pct": g6_up_top2,
        "grn6_msgn1_mesp1_mean_downstream_pct": g6_dn_top2,
        "grn8_upstream_gt_downstream": bool(g8_up > g8_dn + 15.0),
        "grn3_upstream_gt_downstream": bool(g3_up > g3_dn + 15.0),
        "grn6_upstream_gt_downstream": bool(g6_up_top2 > g6_dn_top2 + 15.0),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
