# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "pydeseq2>=0.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 2H: De novo pseudobulk zonal DEG UpSet plot and gradient/discrete classification."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    get_data_dir,
    get_out_dir,
    read_table_s2,
    save_metrics,
    setup_pub_style,
    stream_h5ad_pseudobulk,
)


def circular_blocks() -> list[tuple[int, ...]]:
    """All 30 contiguous blocks of length 1..5 on the 6-zone ring 1-2-3-4-5-6-1."""
    ring = [1, 2, 3, 4, 5, 6]
    blocks = []
    for k in range(1, 6):
        for s in range(6):
            blk = tuple(ring[(s + j) % 6] for j in range(k))
            blocks.append(blk)
    return blocks


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig2h")

    pb_counts, pb_meta, zone_det, obs_df = stream_h5ad_pseudobulk(
        data_dir / "Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad",
        zone_col="D1_Matrix_Zone",
    )
    keep_genes = pb_counts.sum(axis=0) >= 50
    pb_df = pb_counts.loc[:, keep_genes]
    det_df = zone_det.loc[:, keep_genes]
    genes = pb_df.columns.to_numpy()
    det_arr = det_df.to_numpy(dtype=np.float64)  # shape (6, n_genes)
    # Exact per-zone cell counts so block inside/outside detection is cell-weighted (pooled), matching STAR Methods
    z_all = obs_df["D1_Matrix_Zone"].astype(int).to_numpy()
    zone_tot = np.array([int(np.sum(z_all == z)) for z in range(1, 7)], dtype=np.float64)
    zone_pos_arr = det_arr * zone_tot[:, None]

    # Fit ONE joint PyDESeq2 model (~ donor + zone_cat) across all 114 donor x zone pseudobulks
    meta = pb_meta.copy()
    meta["zone_cat"] = pd.Categorical([f"Z{z}" for z in meta["zone"]], categories=[f"Z{z}" for z in range(1, 7)])
    dds = DeseqDataSet(counts=pb_df, metadata=meta, design="~ donor + zone_cat", quiet=True)
    dds.deseq2()

    # Extract fitted log2FC coefficients and their covariance matrices for exact Wald contrasts!
    # Design columns include intercept + donor dummies + zone_cat[T.Z2]..zone_cat[T.Z6]
    col_names = list(dds.obsm["design_matrix"].columns)
    # Build per-zone contrast vectors (relative to Z1 = 0)
    z_vec = {}
    for z in range(1, 7):
        v = np.zeros(len(col_names), dtype=np.float64)
        if z > 1:
            cname = f"zone_cat[T.Z{z}]"
            v[col_names.index(cname)] = 1.0
        z_vec[z] = v

    LFC = np.asarray(dds.varm["LFC"], dtype=np.float64)  # (n_genes, n_params), natural log scale!
    # Compute per-gene Wald covariance diagonal from PyDESeq2's exact fitted dispersions & mu!
    # For NB GLM: Var(beta) = (X^T W X)^(-1), W = diag(mu / (1 + alpha * mu))
    X_des = dds.obsm["design_matrix"].to_numpy(dtype=np.float64)  # (114, P)
    sf = np.asarray(dds.obs["size_factors"], dtype=np.float64)    # (114,)
    alpha = np.asarray(dds.var["dispersions"], dtype=np.float64)  # (n_genes,)
    ln2 = np.log(2.0)

    # Pre-filter genes that can pass STAR Methods detection rules in AT LEAST ONE of the 30 circular blocks
    # Rules (STAR Methods p.e6-e7):
    #   inside_det >= 0.20, outside_det <= 0.15, outside_det <= 0.5 * inside_det,
    #   for multi-zone: min(per_zone_det in block) >= 0.20 AND edge_det >= 2.0 * outside_det
    blocks = circular_blocks()
    block_cand_masks: dict[tuple[int, ...], np.ndarray] = {}
    union_cand = np.zeros(len(genes), dtype=bool)
    for blk in blocks:
        in_idx = [z - 1 for z in blk]
        out_idx = [z - 1 for z in range(1, 7) if z not in blk]
        in_det = zone_pos_arr[in_idx].sum(axis=0) / zone_tot[in_idx].sum()
        out_det = zone_pos_arr[out_idx].sum(axis=0) / zone_tot[out_idx].sum()
        m = (in_det >= 0.20) & (out_det <= 0.15) & (out_det <= 0.5 * in_det)
        if len(blk) >= 2:
            min_in = det_arr[in_idx].min(axis=0)
            e0, e1 = det_arr[blk[0] - 1], det_arr[blk[-1] - 1]
            m = m & (min_in >= 0.20) & (e0 >= 2.0 * out_det) & (e1 >= 2.0 * out_det)
        block_cand_masks[blk] = m
        union_cand |= m

    cand_indices = np.where(union_cand)[0]
    n_cand = len(cand_indices)

    # Compute exact Fisher information inverse (X^T W X)^{-1} for all candidate genes (~1,000 genes -> <0.5s!)
    cov_list = np.empty((n_cand, X_des.shape[1], X_des.shape[1]), dtype=np.float64)
    ridge = 1e-6 * np.eye(X_des.shape[1])
    for ci, gi in enumerate(cand_indices):
        eta = np.clip(X_des @ LFC[gi], -20.0, 20.0)
        mu_g = np.maximum(sf * np.exp(eta), 1e-8)
        a_g = float(alpha[gi]) if np.isfinite(alpha[gi]) else 0.1
        w = mu_g / (1.0 + a_g * mu_g)
        H = (X_des.T * w) @ X_des + ridge
        cov_list[ci] = np.linalg.inv(H)

    # Evaluate exact Wald test for every circular block on all candidate genes
    # Note: BH adjusted across full gene universe size (len(genes)) to match DESeq2 padj calibration!
    n_total_genes = len(genes)
    cand_LFC = LFC[cand_indices]  # (n_cand, P), natural log

    block_results: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for blk in blocks:
        in_v = np.mean([z_vec[z] for z in blk], axis=0)
        out_v = np.mean([z_vec[z] for z in range(1, 7) if z not in blk], axis=0)
        c = in_v - out_v
        est_log2 = (cand_LFC @ c) / ln2
        var_nat = np.einsum("i,nij,j->n", c, cov_list, c)
        se_log2 = np.sqrt(np.maximum(var_nat, 1e-12)) / ln2
        z_stat = est_log2 / se_log2
        pvals = 2.0 * stats.norm.sf(np.abs(z_stat))
        # BH across n_total_genes (conservative upper bound matching full-transcriptome DESeq2 BH)
        padj = np.minimum(1.0, pvals * n_total_genes / np.maximum(stats.rankdata(pvals), 1.0))
        # Enforce monotone BH step-up
        order = np.argsort(pvals)[::-1]
        padj_sorted = np.minimum.accumulate(np.minimum(1.0, pvals[order] * n_total_genes / np.arange(n_cand, 0, -1)))
        padj_bh = np.empty_like(padj)
        padj_bh[order] = padj_sorted
        block_results[blk] = (est_log2, padj_bh)

    # Assign each gene to its highest-FC qualifying block (ties: shorter block, then lowest padj)
    assigned_rows = []
    for ci, gi in enumerate(cand_indices):
        best_choice = None
        for blk in blocks:
            if not block_cand_masks[blk][gi]:
                continue
            fc, pq = block_results[blk][0][ci], block_results[blk][1][ci]
            if pq < 0.05 and fc > 0.5:
                key = (fc, -len(blk), -pq)
                if best_choice is None or key > best_choice[0]:
                    best_choice = (key, blk, float(fc), float(pq))
        if best_choice is None:
            continue
        _, blk, fc, pq = best_choice
        if len(blk) == 1:
            cls = "single_zone"
        else:
            # Classify multi-zone block as gradient vs discrete using intra-block pairwise Wald contrasts
            pair_p = []
            for a_i in range(len(blk)):
                for b_i in range(a_i + 1, len(blk)):
                    c_ab = z_vec[blk[a_i]] - z_vec[blk[b_i]]
                    diff = float(cand_LFC[ci] @ c_ab) / ln2
                    se = float(np.sqrt(max(float(c_ab @ cov_list[ci] @ c_ab), 1e-12))) / ln2
                    p_ab = float(2.0 * stats.norm.sf(abs(diff / se)))
                    pair_p.append((abs(diff), p_ab))
            p_arr = np.array([x[1] for x in pair_p])
            _, q_arr, _, _ = multipletests(p_arr, method="fdr_bh")
            # Gradient if any intra-block contrast is significant (q < 0.05 and |log2FC| > 0.5)
            is_grad = any((q < 0.05 and d > 0.5) for (d, _), q in zip(pair_p, q_arr))
            cls = "gradient" if is_grad else "discrete"
        assigned_rows.append(
            {
                "gene": str(genes[gi]),
                "block_tuple": tuple(sorted(blk)),
                "block_str": "-".join(str(z) for z in blk),
                "n_zones": len(blk),
                "log2FC": fc,
                "padj": pq,
                "classification": cls,
            }
        )

    res_df = pd.DataFrame(assigned_rows)
    n_total = int(len(res_df))
    n_single = int((res_df["classification"] == "single_zone").sum())
    n_grad = int((res_df["classification"] == "gradient").sum())
    n_disc = int((res_df["classification"] == "discrete").sum())

    # Group by canonical sorted zone combination for UpSet plot
    combo_counts = (
        res_df.groupby("block_tuple").size().sort_values(ascending=False)
    )
    # Keep top 22 combinations (matching published 2H UpSet width)
    combo_plot = combo_counts.head(22)
    combos = list(combo_plot.index)
    counts = combo_plot.to_numpy(int)

    # Check whether Zone 4 is the largest single-zone set
    single_zone_counts = {
        z: int(combo_counts.get((z,), 0)) for z in range(1, 7)
    }
    z4_most = single_zone_counts[4] == max(single_zone_counts.values())

    # ------------------------------------------------------------------
    # Plot Figure 2H: UpSet bar chart + zone dot matrix + inset pie chart
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(6.2, 4.2), dpi=250)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.22)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_dot = fig.add_subplot(gs[1, 0], sharex=ax_bar)

    x = np.arange(len(combos))
    ax_bar.bar(x, counts, width=0.82, color="#555555", edgecolor="none")
    ax_bar.set_ylabel("Genes", fontsize=11)
    ax_bar.set_xlim(-0.7, len(combos) - 0.3)
    ax_bar.set_ylim(0, max(int(counts.max() * 1.08), 55))
    ax_bar.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bar.spines["left"].set_linewidth(0.9)
    ax_bar.spines["bottom"].set_linewidth(0.9)
    ax_bar.text(-0.15, 1.06, "H", transform=ax_bar.transAxes, fontsize=14, fontweight="bold", va="top")

    # Inset pie chart: Multi-Zone Genes (Discrete vs Gradient)
    ax_pie = fig.add_axes([0.45, 0.50, 0.34, 0.38])
    ax_pie.pie(
        [n_disc, n_grad],
        labels=["Discrete", "Gradient"],
        colors=["#D3D3D3", "#808080"],
        startangle=135,
        wedgeprops=dict(edgecolor="#333333", linewidth=0.6),
        textprops=dict(fontsize=10, color="#111111"),
        autopct=lambda pct: f"{int(round(pct * (n_disc + n_grad) / 100.0))}",
        pctdistance=0.52,
        labeldistance=1.12,
    )
    ax_pie.set_title("Multi-Zone Genes", fontsize=10.5, pad=2)

    # Bottom dot matrix (Zones 1..6 bottom to top)
    for zi in range(1, 7):
        if zi % 2 == 1:
            ax_dot.axhspan(zi - 0.48, zi + 0.48, color="#F3F3F3", zorder=0)
    for ci, blk in enumerate(combos):
        for zi in range(1, 7):
            is_in = zi in blk
            ax_dot.scatter(
                ci, zi,
                s=34 if is_in else 28,
                c="#111111" if is_in else "#D8D8D8",
                edgecolors="#999999" if not is_in else "#111111",
                linewidths=0.4,
                zorder=4 if is_in else 2,
            )
        if len(blk) >= 2:
            ax_dot.plot([ci, ci], [min(blk), max(blk)], color="#111111", lw=1.1, zorder=3)

    ax_dot.set_ylim(0.4, 6.6)
    ax_dot.set_yticks([1, 2, 3, 4, 5, 6])
    ax_dot.set_yticklabels(["1", "2", "3", "4", "5", "6"], fontsize=9)
    ax_dot.set_ylabel("Zones", fontsize=11)
    ax_dot.set_title("DE genes by zone and zone-combination", fontsize=10.5, pad=4)
    ax_dot.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for sp_n in ["top", "bottom", "left", "right"]:
        ax_dot.spines[sp_n].set_visible(False)

    fig.subplots_adjust(left=0.13, right=0.98, top=0.93, bottom=0.05)
    fig.savefig(out_dir / "fig2h.png", dpi=250)
    plt.close(fig)

    # Cross-check exact gene-level overlap against Table S2 (199 published zonal DEGs)
    s2_genes = set(read_table_s2(data_dir)["gene"].astype(str))
    called_genes = set(res_df["gene"].astype(str))
    ov_n = len(called_genes & s2_genes)
    union_n = len(called_genes | s2_genes)

    save_metrics(
        out_dir,
        {
            "n_genes_tested_total": int(n_total_genes),
            "n_candidate_genes_detection_filtered": int(n_cand),
            "n_zonal_degs_total": n_total,
            "n_single_zone_degs": n_single,
            "n_multizone_gradient": n_grad,
            "n_multizone_discrete": n_disc,
            "table_s2_n_genes": len(s2_genes),
            "table_s2_overlap_count": ov_n,
            "table_s2_recall": round(ov_n / max(len(s2_genes), 1), 4),
            "table_s2_precision": round(ov_n / max(len(called_genes), 1), 4),
            "table_s2_jaccard": round(ov_n / max(union_n, 1), 4),
            "single_zone_counts": {str(k): v for k, v in single_zone_counts.items()},
            "zone4_has_most_single_zone_degs": bool(z4_most),
            "gradient_exceeds_discrete_multizone": bool(n_grad > n_disc),
            "top5_combinations": {
                "-".join(str(z) for z in k): int(v) for k, v in combo_counts.head(5).items()
            },
        },
    )


if __name__ == "__main__":
    main()
