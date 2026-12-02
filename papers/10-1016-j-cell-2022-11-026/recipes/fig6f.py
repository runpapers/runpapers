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


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment across all tested genes."""
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q = sorted_p * n / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_overlap_matrices(
    deg_sets: dict[str, set[int]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    overlap_records = []
    mats_up = {}
    mats_dn = {}
    for spec in GRN_6F_SPECS:
        rows = spec["rows"]
        cols = spec["cols"]
        M_up = np.full((len(rows), len(cols)), np.nan, dtype=np.float64)
        M_dn = np.full((len(rows), len(cols)), np.nan, dtype=np.float64)
        for ri, (rlbl, rorf) in enumerate(rows):
            dr = deg_sets[rorf]
            for ci, (clbl, corf) in enumerate(cols):
                dc = deg_sets[corf]
                inter = len(dr & dc)
                pct_up = (100.0 * inter / len(dc)) if len(dc) > 0 else float("nan")
                pct_dn = (100.0 * inter / len(dr)) if (len(dr) > 0 and len(dc) > 0) else float("nan")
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
    return mats_up, mats_dn, overlap_records


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted_orfs = sorted({orf for spec in GRN_6F_SPECS for _, orf in spec["rows"] + spec["cols"]})
    orf_to_i = {o: i for i, o in enumerate(wanted_orfs)}

    src = data_dir / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "tfatlas_sub_raw.h5ad"
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=32 * 1024 * 1024)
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
            bg_idx_parts.append(rng.choice(bm, size=min(6000, len(bm)), replace=False))
        bg_idx = np.unique(np.concatenate(bg_idx_parts))
        bg_mask = np.zeros(len(tf_all), dtype=bool)
        bg_mask[bg_idx] = True

        orf_mask = np.isin(tf_all, wanted_orfs)
        keep_idx = np.where(orf_mask | bg_mask)[0]

        o_sums = np.zeros((len(wanted_orfs), n_genes), dtype=np.float64)
        o_sumsq = np.zeros((len(wanted_orfs), n_genes), dtype=np.float64)
        o_cnts = np.zeros(len(wanted_orfs), dtype=np.int64)
        o_bcnts = np.zeros((len(wanted_orfs), len(batches)), dtype=np.int64)

        b_sums = np.zeros((len(batches), n_genes), dtype=np.float64)
        b_sumsq = np.zeros((len(batches), n_genes), dtype=np.float64)
        b_cnts = np.zeros(len(batches), dtype=np.int64)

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
                is_bg = bg_mask[rows_b]
                for j in range(len(rows_b)):
                    o = tfs_b[j]
                    bi = b2i[bs_b[j]]
                    row_v = L_b[j]
                    row_v2 = row_v * row_v
                    if o in orf_to_i:
                        oi = orf_to_i[o]
                        o_sums[oi] += row_v
                        o_sumsq[oi] += row_v2
                        o_cnts[oi] += 1
                        o_bcnts[oi, bi] += 1
                    if is_bg[j]:
                        b_sums[bi] += row_v
                        b_sumsq[bi] += row_v2
                        b_cnts[bi] += 1

    b_mean = b_sums / np.maximum(b_cnts[:, None], 1)
    b_var = np.maximum((b_sumsq - b_cnts[:, None] * b_mean ** 2) / np.maximum(b_cnts[:, None] - 1, 1), 1e-6)

    # Identify significant DEGs via two-sided Scanpy t-test_overestim_var across a 4-threshold sensitivity grid
    # (plotted heatmap uses two-sided p < 5e-3, expr >= 0.02 vs batch-matched cluster 0)
    grid_defs = [
        ("p_lt_1e-3", "p", 1e-3),
        ("p_lt_5e-3", "p", 5e-3),
        ("p_lt_1e-2", "p", 1e-2),
        ("bh_fdr_lt_0.05", "q", 0.05),
    ]
    grid_deg_sets: dict[str, dict[str, set[int]]] = {name: {} for name, _, _ in grid_defs}
    for o in wanted_orfs:
        oi = orf_to_i[o]
        n1 = int(o_cnts[oi])
        if n1 < 3:
            for name, _, _ in grid_defs:
                grid_deg_sets[name][o] = set()
            continue
        m1 = o_sums[oi] / n1
        v1 = np.maximum((o_sumsq[oi] - n1 * m1 ** 2) / max(n1 - 1, 1), 1e-6)
        w = o_bcnts[oi] / float(n1)
        mb = (w[:, None] * b_mean).sum(axis=0)
        vb = (w[:, None] * b_var).sum(axis=0)
        se = np.sqrt(v1 / n1 + vb / n1)
        z = np.abs(m1 - mb) / (se + 1e-12)
        p = 2.0 * norm.sf(z)
        q = bh_adjust(p)
        expr_ok = np.maximum(m1, mb) >= 0.02
        for name, kind, thr in grid_defs:
            stat = p if kind == "p" else q
            grid_deg_sets[name][o] = set(np.where(expr_ok & (stat < thr))[0].tolist())

    deg_sets = grid_deg_sets["p_lt_5e-3"]
    mats_up, mats_dn, overlap_records = compute_overlap_matrices(deg_sets)

    df_ov = pd.DataFrame(overlap_records)
    df_ov.to_csv(out_dir / "fig6f_deg_overlap_pct.csv", index=False)

    # Render Figure 6F matching published compact aspect ratio, square brackets, and clean viridis colorbar
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
        }
    )
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")

    widths = [len(s["cols"]) for s in GRN_6F_SPECS]
    fig = plt.figure(figsize=(10.2, 2.65), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=widths, height_ratios=[1, 1], wspace=0.25, hspace=0.14)

    im_ref = None
    top_ax0 = None
    bot_ax0 = None
    any_sparse_col = False
    for gi, spec in enumerate(GRN_6F_SPECS):
        name = spec["name"]
        row_lbls = [r[0] for r in spec["rows"]]
        col_lbls = []
        for clbl, corf in spec["cols"]:
            if len(deg_sets[corf]) < 5:
                col_lbls.append(f"{clbl}*")
                any_sparse_col = True
            else:
                col_lbls.append(clbl)

        ax_top = fig.add_subplot(gs[0, gi])
        ax_bot = fig.add_subplot(gs[1, gi])
        if gi == 0:
            top_ax0 = ax_top
            bot_ax0 = ax_bot

        mu_plot = np.ma.masked_invalid(np.clip(mats_up[name], 0.0, 80.0))
        md_plot = np.ma.masked_invalid(np.clip(mats_dn[name], 0.0, 80.0))
        im_ref = ax_top.imshow(mu_plot, aspect="auto", cmap=cmap, vmin=0.0, vmax=80.0, interpolation="none")
        ax_bot.imshow(md_plot, aspect="auto", cmap=cmap, vmin=0.0, vmax=80.0, interpolation="none")

        ax_top.set_title(name, fontsize=10.0, pad=5)
        for ax in (ax_top, ax_bot):
            ax.set_yticks(np.arange(len(row_lbls)))
            ax.set_yticklabels(row_lbls, fontsize=8.0, fontstyle="italic")
            ax.tick_params(axis="y", length=0, pad=3)
            for sp in ax.spines.values():
                sp.set_visible(False)

        ax_top.set_xticks([])
        ax_bot.set_xticks(np.arange(len(col_lbls)))
        ax_bot.set_xticklabels(col_lbls, rotation=90, fontsize=7.6, fontstyle="italic")
        ax_bot.tick_params(axis="x", length=0, pad=3)

    fig.subplots_adjust(left=0.215, right=0.985, top=0.87, bottom=0.33)
    fig.canvas.draw()

    # Draw crisp left-hand "[" square brackets for upstream and downstream blocks matching published Figure 6F
    for ax_ref, lbl in ((top_ax0, "upstream"), (bot_ax0, "downstream")):
        bb = ax_ref.get_position()
        x_b = bb.x0 - 0.080
        tick_w = 0.006
        bracket = matplotlib.lines.Line2D(
            [x_b + tick_w, x_b, x_b, x_b + tick_w],
            [bb.y1 - 0.006, bb.y1 - 0.006, bb.y0 + 0.006, bb.y0 + 0.006],
            transform=fig.transFigure,
            color="black",
            lw=0.9,
            clip_on=False,
        )
        fig.add_artist(bracket)
        fig.text(
            x_b - 0.005,
            0.5 * (bb.y0 + bb.y1),
            lbl,
            ha="right",
            va="center",
            fontsize=8.6,
            color="black",
        )

    cax = fig.add_axes([0.025, 0.16, 0.165, 0.062])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 20, 40, 60, 80])
    cb.set_ticklabels(["0", "20", "40", "60", ">80"])
    cb.ax.tick_params(labelsize=8.0, length=0, pad=2)
    cb.ax.set_title("downstream/upstream\nTF DEGs (percent)", fontsize=8.2, pad=4)

    if any_sparse_col:
        fig.text(
            0.985,
            0.015,
            "* <5 DEGs at two-sided p < 5e-3 (see metrics.json for 4-threshold sensitivity grid)",
            ha="right",
            va="bottom",
            fontsize=7.2,
            color="#444444",
        )

    fig.savefig(out_dir / "fig6f.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6f.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Evaluate 4-threshold sensitivity grid
    sparse_probe_orfs = [
        ("FOXA2-1", "TFORF2609-FOXA2"),
        ("FOXP1-1", "TFORF0213-FOXP1"),
        ("FOXP1-3", "TFORF0215-FOXP1"),
        ("FOXP1-4", "TFORF0216-FOXP1"),
    ]
    sensitivity_grid: dict[str, dict] = {}
    for gname, _, _ in grid_defs:
        g_degs = grid_deg_sets[gname]
        g_up, g_dn, g_recs = compute_overlap_matrices(g_degs)
        gdf = pd.DataFrame(g_recs)
        g3_c = gdf[gdf["grn"] == "GRN 3"].groupby("col_tf")["n_deg_col"].first()
        g3_zero = sorted(g3_c[g3_c == 0].index.tolist())
        g3_low = sorted(g3_c[(g3_c > 0) & (g3_c < 5)].index.tolist())
        msgn1_g = gdf[(gdf["grn"] == "GRN 6") & (gdf["row_tf"] == "MSGN1-1")]
        mesp1_g = gdf[(gdf["grn"] == "GRN 6") & (gdf["row_tf"] == "MESP1-1")]
        sensitivity_grid[gname] = {
            "grn3_n_zero_deg_cols": int(len(g3_zero)),
            "grn3_zero_deg_cols": g3_zero,
            "grn3_n_low_deg_cols_lt5": int(len(g3_low)),
            "grn3_low_deg_cols_lt5": g3_low,
            "sparse_grn3_orf_deg_counts": {lbl: int(len(g_degs[orf])) for lbl, orf in sparse_probe_orfs},
            "grn6_msgn1_n_cols_up_gt_dn": int(
                (msgn1_g["pct_row_upstream_of_col"] > msgn1_g["pct_row_downstream_of_col"]).sum()
            ),
            "grn6_mesp1_n_cols_up_gt_dn": int(
                (mesp1_g["pct_row_upstream_of_col"] > mesp1_g["pct_row_downstream_of_col"]).sum()
            ),
            "grn6_mesp1_n_cols_dn_gt_up": int(
                (mesp1_g["pct_row_downstream_of_col"] > mesp1_g["pct_row_upstream_of_col"]).sum()
            ),
            "grn8_mean_upstream_pct": float(np.nanmean(g_up["GRN 8"])),
            "grn3_mean_upstream_pct": float(np.nanmean(g_up["GRN 3"])),
            "grn6_msgn1_mesp1_mean_upstream_pct": float(np.nanmean(g_up["GRN 6"][:2])),
        }

    g8_up, g8_dn = float(np.nanmean(mats_up["GRN 8"])), float(np.nanmean(mats_dn["GRN 8"]))
    g3_up, g3_dn = float(np.nanmean(mats_up["GRN 3"])), float(np.nanmean(mats_dn["GRN 3"]))
    g6_up_all, g6_dn_all = float(np.nanmean(mats_up["GRN 6"])), float(np.nanmean(mats_dn["GRN 6"]))
    g6_up_top2, g6_dn_top2 = float(np.nanmean(mats_up["GRN 6"][:2])), float(np.nanmean(mats_dn["GRN 6"][:2]))

    grn3_cols = df_ov[df_ov["grn"] == "GRN 3"].groupby("col_tf")["n_deg_col"].first()
    grn3_zero_cols = sorted(grn3_cols[grn3_cols == 0].index.tolist())
    grn3_low_cols = sorted(grn3_cols[(grn3_cols > 0) & (grn3_cols < 5)].index.tolist())
    mesp1_df = df_ov[(df_ov["grn"] == "GRN 6") & (df_ov["row_tf"] == "MESP1-1")]
    mesp1_dn_gt_up = sorted(
        mesp1_df[mesp1_df["pct_row_downstream_of_col"] > mesp1_df["pct_row_upstream_of_col"]]["col_tf"].tolist()
    )
    msgn1_df = df_ov[(df_ov["grn"] == "GRN 6") & (df_ov["row_tf"] == "MSGN1-1")]
    msgn1_up_gt_dn = int((msgn1_df["pct_row_upstream_of_col"] > msgn1_df["pct_row_downstream_of_col"]).sum())

    metrics = {
        "n_grns_shown": int(len(GRN_6F_SPECS)),
        "plotted_deg_threshold": "two-sided t-test_overestim_var p < 5e-3, expr >= 0.02",
        "grn8_mean_upstream_pct": g8_up,
        "grn8_mean_downstream_pct": g8_dn,
        "grn3_mean_upstream_pct": g3_up,
        "grn3_mean_downstream_pct": g3_dn,
        "grn3_n_zero_deg_cols": int(len(grn3_zero_cols)),
        "grn3_zero_deg_cols": grn3_zero_cols,
        "grn3_n_low_deg_cols_lt5": int(len(grn3_low_cols)),
        "grn3_low_deg_cols_lt5": grn3_low_cols,
        "grn3_n_zero_deg_cols_bh_fdr05": int(sensitivity_grid["bh_fdr_lt_0.05"]["grn3_n_zero_deg_cols"]),
        "grn3_zero_deg_cols_bh_fdr05": sensitivity_grid["bh_fdr_lt_0.05"]["grn3_zero_deg_cols"],
        "grn6_mean_upstream_pct": g6_up_all,
        "grn6_mean_downstream_pct": g6_dn_all,
        "grn6_msgn1_mesp1_mean_upstream_pct": g6_up_top2,
        "grn6_msgn1_mesp1_mean_downstream_pct": g6_dn_top2,
        "grn6_msgn1_n_cols_up_gt_dn": msgn1_up_gt_dn,
        "grn6_mesp1_n_cols_dn_gt_up": int(len(mesp1_dn_gt_up)),
        "grn6_mesp1_cols_dn_gt_up": mesp1_dn_gt_up,
        "grn8_upstream_gt_downstream": bool(g8_up > g8_dn + 15.0),
        "grn3_upstream_gt_downstream": bool(g3_up > g3_dn + 15.0),
        "grn6_upstream_gt_downstream": bool(g6_up_top2 > g6_dn_top2 + 15.0),
        "threshold_sensitivity_grid": sensitivity_grid,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
