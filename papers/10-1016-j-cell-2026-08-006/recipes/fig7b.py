#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
# ]
# ///
"""Reproduce Figure 7B (HTT CAG repeat length vs HOX de-repression and 4-subgroup heatmap)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track2_utils import get_env_paths, load_repeat_sizing, load_score_gene_sets, write_outputs


def _cag_to_x(cag: np.ndarray) -> np.ndarray:
    """Piecewise transform matching Fig 7B(i-ii): linear 40..140 in [0, 10], log 140..1000 in [10, 12.6]."""
    c = np.asarray(cag, dtype=np.float64)
    out = np.empty_like(c)
    lo = c <= 140.0
    out[lo] = (c[lo] - 40.0) / 10.0  # 40->0, 50->1, ..., 140->10
    hi = ~lo
    # Map 140..1000 smoothly into [10.0, 12.6] via log
    out[hi] = 10.0 + 2.6 * (np.log10(np.clip(c[hi], 140.0, 1100.0)) - np.log10(140.0)) / (np.log10(1000.0) - np.log10(140.0))
    return out


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("counts", "data"), load_umap=False)
    rs = load_repeat_sizing(data_dir / "GSE327439_percell_repeat_sizing.csv.gz")
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")

    meta = msn_obj["meta"].copy()
    meta = meta.join(rs[["cag_repeats_mean_exp", "expansion_index"]], how="left")
    features = np.asarray(msn_obj["features"])
    feat_to_idx = {g: i for i, g in enumerate(features)}

    # Counts-based HOX_gene_score (matches Fig 7B(i) y-axis 0-0.5 and 18.03% >140 CAG)
    counts_csc = msn_obj["layers"]["counts"]
    data_csc = msn_obj["layers"]["data"]
    hox_genes = [g for g in gene_sets["HOX_gene_score"] if g in feat_to_idx]
    hox_idx = np.array([feat_to_idx[g] for g in hox_genes], dtype=np.int64)
    hox_sub = counts_csc[hox_idx, :].tocsc()
    hox_sub.data = np.log1p(hox_sub.data)
    meta["HOX_gene_score"] = np.asarray(hox_sub.mean(axis=0)).ravel()

    # Filter HD repeat-sized MSNs
    hd_mask = meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"]) & meta["cag_repeats_mean_exp"].notna()
    hd_idx = np.flatnonzero(hd_mask.to_numpy())
    df = meta.iloc[hd_idx].copy()
    n_hd_msns = int(len(df))

    cag = df["cag_repeats_mean_exp"].to_numpy(dtype=np.float64)
    hox = df["HOX_gene_score"].to_numpy(dtype=np.float64)
    is_derep = hox > 0.03
    is_high_exp = cag >= 140.0

    subgrp = np.where(
        ~is_derep & ~is_high_exp, "Not de-rep +\nlow expansion",
        np.where(~is_derep & is_high_exp, "Not de-rep +\nhigh expansion",
                 np.where(is_derep & ~is_high_exp, "De-rep +\nlow expansion",
                          "De-rep +\nhigh expansion")),
    )
    df["subgroup"] = subgrp

    # 11 bins [40,50)..[130,140), [140,1000)
    edges = [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 1000]
    bin_rows = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (cag >= lo) & (cag < hi)
        nb = int(m.sum())
        nh = int((m & is_derep).sum())
        bin_rows.append({
            "bin": f"[{lo},{hi})",
            "lo": lo,
            "hi": hi,
            "n_total": nb,
            "n_hox_high": nh,
            "pct_hox_high": (100.0 * nh / nb) if nb > 0 else 0.0,
        })
    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(out_dir / "fig7b_cag_bins.csv", index=False)
    pct_derep_ge140 = float(100.0 * (is_derep & is_high_exp).sum() / max(1, int(is_high_exp.sum())))

    # (iii) Top-100 variable genes across the 4 subgroups (analysis_HOXCAGsubgroup.R §12/13.1)
    # Use log-normalized layer='data' on the 1,756 HD repeat-sized MSNs, min_pct_genome=0.01
    sub_data_csr = data_csc[:, hd_idx].tocsr()
    nnz_per_gene = np.diff(sub_data_csr.indptr)
    keep_genes = np.flatnonzero(nnz_per_gene >= 0.01 * n_hd_msns)
    grp_names = [
        "Not de-rep +\nlow expansion",
        "Not de-rep +\nhigh expansion",
        "De-rep +\nlow expansion",
        "De-rep +\nhigh expansion",
    ]
    mat_sub = sub_data_csr[keep_genes, :]
    grp_means = np.zeros((len(keep_genes), 4), dtype=np.float64)
    for j, gn in enumerate(grp_names):
        gmask = (subgrp == gn)
        grp_means[:, j] = np.asarray(mat_sub[:, gmask].mean(axis=1)).ravel()
    var_across = grp_means.var(axis=1, ddof=1)
    top100_rel = np.argsort(var_across)[::-1][:100]
    top100_genes = features[keep_genes[top100_rel]].tolist()
    top100_means = grp_means[top100_rel, :]
    # Row-wise z-score across the 4 group means
    rm = top100_means.mean(axis=1, keepdims=True)
    rsd = top100_means.std(axis=1, ddof=1, keepdims=True)
    zmat = np.divide(top100_means - rm, rsd, out=np.zeros_like(top100_means), where=rsd > 1e-12)

    # Hierarchical clustering (Ward.D2) on rows and columns
    row_Z = linkage(zmat, method="ward")
    row_order = leaves_list(row_Z)
    col_Z = linkage(zmat.T, method="ward")
    col_order = leaves_list(col_Z)
    # Orient columns so Not de-rep is left and De-rep is right
    if "De-rep" in grp_names[col_order[0]]:
        col_order = col_order[::-1]

    z_ordered = zmat[np.ix_(row_order, col_order)]
    genes_ordered = [top100_genes[i] for i in row_order]
    cols_ordered = [grp_names[j] for j in col_order]

    pd.DataFrame(z_ordered, index=genes_ordered, columns=[c.replace("\n", " ") for c in cols_ordered]).to_csv(
        out_dir / "fig7b_top100_zscores.csv"
    )
    df[["Comparison_group", "Celltype", "cag_repeats_mean_exp", "HOX_gene_score", "subgroup"]].to_csv(
        out_dir / "fig7b_cells.csv"
    )

    # Render figure matching fig7b-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(10.2, 6.8), dpi=300, facecolor="white")
    fig.text(0.02, 0.965, "A specific HTT CAG repeat threshold is neither necessary\nnor sufficient for MSN de-repression",
             fontsize=11.5, fontweight="bold", va="top")

    gs_left = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.34,
                               left=0.08, right=0.69, top=0.84, bottom=0.11)
    ax_sc = fig.add_subplot(gs_left[0, 0])
    ax_bar = fig.add_subplot(gs_left[1, 0])

    # Right heatmap + dendrogram + colorbar
    ax_dend = fig.add_axes([0.74, 0.755, 0.22, 0.052])
    ax_hm = fig.add_axes([0.74, 0.21, 0.22, 0.540])
    ax_cb = fig.add_axes([0.81, 0.835, 0.13, 0.022])

    # (i) Scatter plot (show CAG >= 40..1000 matching Fig 7B(i) x-axis; annotate n=1756 total)
    m_in = (cag >= 39.5) & (cag <= 1050.0)
    x_pts = _cag_to_x(cag[m_in])
    y_pts = hox[m_in]
    reg_pts = df["Comparison_group"].astype(str).to_numpy()[m_in]
    # Plot NAc first or interleave, putting high-HOX cells cleanly visible
    order_sc = np.argsort(y_pts)
    col_map = {"HD_Cd": "#2B7A78", "HD_NAc": "#8B4513"}
    c_sc = [col_map[r] for r in reg_pts[order_sc]]

    for gx in [0, 2, 4, 6, 8, 10, 12.6]:
        ax_sc.axvline(gx, color="#E6E6E6", lw=0.7, zorder=0)
    ax_sc.axvline(10.0, color="#888888", lw=1.6, ls=":", zorder=2)

    ax_sc.scatter(x_pts[order_sc], y_pts[order_sc], c=c_sc, s=30, alpha=0.82,
                  edgecolors="#1F1F1F", linewidths=0.35, zorder=3, rasterized=True)

    # 3 dashed ellipses matching fig7b-published.png
    ax_sc.add_patch(Ellipse((0.35, 0.24), width=1.15, height=0.40, fill=False, ls="--", lw=1.0, ec="black", zorder=4))
    ax_sc.text(1.15, 0.36, "De-rep +\nlow expansion", fontsize=8.3, ha="left", va="center")

    ax_sc.add_patch(Ellipse((10.85, 0.26), width=1.9, height=0.47, fill=False, ls="--", lw=1.0, ec="black", zorder=4))
    ax_sc.text(9.65, 0.36, "De-rep +\nhigh expansion", fontsize=8.3, ha="right", va="center")

    ax_sc.add_patch(Ellipse((11.2, 0.005), width=2.9, height=0.055, fill=False, ls="--", lw=1.0, ec="black", zorder=4))
    ax_sc.text(12.6, -0.048, "Not de-rep + high expansion", fontsize=8.0, ha="right", va="top")

    ax_sc.set_xlim(-0.15, 12.75)
    ax_sc.set_ylim(-0.025, 0.51)
    ax_sc.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_sc.set_xticks([])
    ax_sc.set_ylabel("HOX score", fontsize=9.5, style="italic")
    ax_sc.set_title("(i) Single cell measurements of DNA-level HTT CAG repeat lengths",
                    fontsize=9.5, fontweight="bold", loc="left", pad=6)
    ax_sc.text(0.02, 0.94, f"n={n_hd_msns:,} MSNs", transform=ax_sc.transAxes, fontsize=9, va="top")
    h_sc = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#2B7A78",
                   markeredgecolor="black", markeredgewidth=0.6, label="Cd"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#8B4513",
                   markeredgecolor="black", markeredgewidth=0.6, label="NAc"),
    ]
    ax_sc.legend(handles=h_sc, loc="upper center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=False, fontsize=8.8)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    # (ii) 11-bin stacked frequency bar aligned vertically with (i)
    bar_lefts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.12]
    bar_widths = [0.84] * 10 + [2.42]
    for idx_b, row in bin_df.iterrows():
        bl = bar_lefts[idx_b] + 0.08
        bw = bar_widths[idx_b]
        p_hi = row["pct_hox_high"]
        p_lo = 100.0 - p_hi
        ax_bar.bar(bl, p_hi, width=bw, align="edge", color="#E61919", edgecolor="none")
        ax_bar.bar(bl, p_lo, bottom=p_hi, width=bw, align="edge", color="#D9D9D9", edgecolor="none")
        ax_bar.text(bl + bw / 2.0, 102.5, str(int(row["n_total"])), ha="center", va="bottom",
                    fontsize=7.6, color="#666666")
    ax_bar.axvline(10.0, color="#888888", lw=1.6, ls=":")
    ax_bar.set_xlim(-0.15, 12.75)
    ax_bar.set_ylim(0, 114)
    ax_bar.set_yticks([0, 25, 50, 75, 100])
    ax_bar.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_bar.set_xticks([0, 2, 4, 6, 8, 10, 12.6])
    ax_bar.set_xticklabels(["40", "60", "80", "100", "120", "140", "1000"])
    ax_bar.set_xlabel("HTT CAG repeat length (expanded allele)", fontsize=9.5)
    ax_bar.set_title("(ii) Frequency distribution of de-repression", fontsize=9.5, fontweight="bold", loc="left", pad=8)
    h_bar = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#D9D9D9", edgecolor="black", lw=0.7, label=r"$\mathrm{HOX^{low}}$"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#E61919", edgecolor="black", lw=0.7, label=r"$\mathrm{HOX^{high}}$"),
    ]
    ax_bar.legend(handles=h_bar, loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=2, frameon=False, fontsize=8.3)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # (iii) Dendrogram + heatmap
    fig.text(0.735, 0.940, "(iii) Subgroup\ntranscriptional differences", fontsize=9.5, fontweight="bold", va="top")
    col_Z_plot = linkage(z_ordered.T, method="ward")
    dendrogram(col_Z_plot, ax=ax_dend, color_threshold=0, above_threshold_color="#333333", no_labels=True)
    ax_dend.set_xticks([]); ax_dend.set_yticks([])
    for sp in ax_dend.spines.values():
        sp.set_visible(False)

    im = ax_hm.imshow(z_ordered, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.0, interpolation="none")
    ax_hm.set_yticks([])
    ax_hm.set_xticks(range(4))
    ax_hm.set_xticklabels(cols_ordered, rotation=90, fontsize=7.8, ha="center")
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(im, cax=ax_cb, orientation="horizontal")
    cb.set_ticks([-2, 0, 2])
    cb.ax.tick_params(labelsize=7.5, pad=1)
    fig.text(0.80, 0.846, "z-score:", ha="right", va="center", fontsize=8.0)

    fig.savefig(out_dir / "fig7b.png", dpi=300)
    fig.savefig(out_dir / "fig7b.pdf", dpi=300)
    plt.close(fig)

    hox_in_top100 = [g for g in top100_genes if g.startswith("HOX")]
    metrics = {
        "n_hd_repeat_sized_msns": n_hd_msns,
        "bin_40_50_count": int(bin_df.loc[bin_df["bin"] == "[40,50)", "n_total"].iloc[0]),
        "bin_70_80_count": int(bin_df.loc[bin_df["bin"] == "[70,80)", "n_total"].iloc[0]),
        "bin_80_90_count": int(bin_df.loc[bin_df["bin"] == "[80,90)", "n_total"].iloc[0]),
        "bin_sum_40_1000": int(bin_df["n_total"].sum()),
        "pct_derep_gt140": round(pct_derep_ge140, 2),
        "n_genome_genes_gt1pct": int(len(keep_genes)),
        "cdkn2a_and_hox_in_top100": bool(("CDKN2A" in top100_genes) and (len(hox_in_top100) >= 2)),
        "hox_genes_in_top100": hox_in_top100,
        "subgroup_counts": {k.replace("\n", " "): int((subgrp == k).sum()) for k in grp_names},
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7b",
        panel="Figure 7B",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7b.png", "fig7b.pdf"],
    )


if __name__ == "__main__":
    main()
