#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 7E (snRNA & spatial HOX volcanoes, 4-set UpSet, and SREBF2/TNRC6A/FAIM2/MOAP1 validation)."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track3a_utils import (
    bh_fdr,
    compute_spatial_score,
    detect_roi2_msn_circles,
    enrichr_fisher_gmt,
    get_env_paths,
    get_spatial_gene_log1p,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    render_roi2_panel,
    write_outputs,
)


HD_MODIFIERS = {
    "MSH3", "HTT", "MSH2", "PMS2", "MLH3", "FAN1", "MSH6", "ATAD5",
    "TEFM", "PMS1", "MLH1", "TCERG1", "RRM2B", "CCDC82", "LIG1", "POLD1", "MED15",
}
DEATH_LINKED = {
    "MOAP1", "BCL2L13", "CDIP1", "PEG3", "BEX3", "PNMA1", "GPX4", "CASP3", "CASP7", "CASP9",
    "BAX", "BAK1", "PMAIP1", "BBC3", "FAS", "FADD", "TNFRSF10B", "TP53", "CDKN1A", "CDKN2A",
}
SN_POS_LABELS = {
    "HOXD3", "HOXA3", "HOXD10", "HOXB3", "HOXC4", "PAX3", "NRXN3", "HOXC8", "TBX5",
    "GATA4", "SREBF2", "HECW1", "HOTAIR", "TNRC6A", "JAK1", "HOTTIP", "ONECUT1",
}
SN_NEG_LABELS = {"GRIA2", "CHL1", "UNC5D"}
SP_POS_LABELS = {"NRN1", "ATP1A3", "TRAC", "HSPA8"}


def _vectorized_spearman_rows(mat_csr, target: np.ndarray, gene_names: np.ndarray, min_pct: float) -> pd.DataFrame:
    n_obs = mat_csr.shape[1]
    min_n = int(np.ceil(min_pct * n_obs))
    nnz = np.diff(mat_csr.indptr)
    keep = np.flatnonzero(nnz >= min_n)

    y_rk = stats.rankdata(target)
    yc = y_rk - y_rk.mean()
    y_norm = np.sqrt(np.sum(yc ** 2))

    rhos = np.empty(len(keep), dtype=np.float64)
    chunk = 1000
    for s in range(0, len(keep), chunk):
        e = min(s + chunk, len(keep))
        blk = mat_csr[keep[s:e], :].toarray()
        rk = np.apply_along_axis(stats.rankdata, 1, blk)
        rk -= rk.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(rk ** 2, axis=1)) * y_norm
        rhos[s:e] = np.divide(rk @ yc, denom, out=np.zeros(e - s), where=denom > 0)

    t_stat = rhos * np.sqrt((n_obs - 2.0) / np.maximum(1.0 - rhos ** 2, 1e-300))
    pvals = 2.0 * stats.t.sf(np.abs(t_stat), df=n_obs - 2)
    padj = bh_fdr(pvals)
    return pd.DataFrame({"gene": gene_names[keep], "rho": rhos, "p_val": pvals, "padj": padj})


def _load_s15_upset_sets(xlsx_path: Path) -> dict[str, set[str]]:
    """Load exact 4 gene sets from Data S15 (mmc16.xlsx Tabs 1, 3, 4, 5) for Figure 7E(ii) UpSet."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)

    def _read_filter(sheet: str, col1: str, thr1: float, col2: str, thr2: float, gcol: str = "gene") -> set[str]:
        ws = wb[sheet]
        it = ws.iter_rows(values_only=True)
        hdr = [str(c).strip() if c is not None else "" for c in next(it)]
        gi = hdr.index(gcol) if gcol in hdr else 0
        i1, i2 = hdr.index(col1), hdr.index(col2)
        out = set()
        for r in it:
            if not r or r[gi] is None:
                continue
            try:
                if float(r[i1]) > thr1 and float(r[i2]) < thr2:
                    out.add(str(r[gi]).strip())
            except (TypeError, ValueError):
                continue
        return out

    sets = {
        "sn_derep": _read_filter("1", "DESeq2_log2FC", 1.0, "DESeq2_FDR", 0.05),
        "sp_derep": _read_filter("3", "avg_logFC", 0.05, "padj", 0.001),
        "sn_corr": _read_filter("4", "rho", 0.2, "padj", 0.01),
        "sp_corr": _read_filter("5", "rho", 0.2, "padj", 0.01),
    }
    wb.close()
    return sets


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    hox_set_39 = set(gene_sets["HOX_gene_score"])

    # 1. snRNA-seq HOX correlations on HD_Cd De-repressed MSNs (layer='data', min_pct=0.05 -> 15,134 genes)
    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("data",), load_umap=False)
    meta = msn_obj["meta"]
    features = np.asarray(msn_obj["features"])
    feat_to_idx = {g: i for i, g in enumerate(features)}
    data_csc = msn_obj["layers"]["data"]

    dr_mask = (meta["Comparison_group"].astype(str) == "HD_Cd") & (meta["Celltype"].astype(str) == "De-repressed MSN")
    dr_idx = np.flatnonzero(dr_mask.to_numpy())

    hox_idx = np.array([feat_to_idx[g] for g in gene_sets["HOX_gene_score"] if g in feat_to_idx], dtype=np.int64)
    sn_sub_csc = data_csc[:, dr_idx]
    hox_score_sn = np.asarray(sn_sub_csc[hox_idx, :].mean(axis=0)).ravel()

    # Pull SREBF2 & TNRC6A layer='data' directly (fixing visualization_correlationplots.R line 245 double-log1p bug)
    srebf2_vec = np.asarray(sn_sub_csc[feat_to_idx["SREBF2"], :].todense()).ravel()
    tnrc6a_vec = np.asarray(sn_sub_csc[feat_to_idx["TNRC6A"], :].todense()).ravel()

    sn_cor = _vectorized_spearman_rows(sn_sub_csc.tocsr(), hox_score_sn, features, min_pct=0.05)
    sn_cor.to_csv(out_dir / "fig7e_snrna_hox_correlations.csv", index=False)

    del data_csc, sn_sub_csc, msn_obj
    gc.collect()

    # Offline Enrichr Fisher + BH on snRNA positive HOX-correlated genes (rho > 0.2, padj < 0.01)
    # Match Data S15 Tab 4 exact 143-gene positive set (or our computed positive set)
    sn_pos_genes = sn_cor.loc[(sn_cor["rho"] > 0.2) & (sn_cor["padj"] < 0.01), "gene"].tolist()
    upset_sets = _load_s15_upset_sets(data_dir / "1-s2.0-S0092867426009335-mmc16.xlsx")
    enr_hd = enrichr_fisher_gmt(upset_sets["sn_corr"], data_dir / "HDSigDB_Human_2021.gmt")
    suz12_row = enr_hd[enr_hd["term"].str.contains("16630818", case=False, na=False)].iloc[0]
    prc2_row = enr_hd[enr_hd["term"].str.contains("27526204", case=False, na=False)].iloc[0]

    # 2. Spatial HOX correlations on HD MSN > 0.03 pixels (min_pct = 0.01) + ROI2 FAIM2 & MOAP1
    X_hd, obs_hd, var_hd = load_visium_hd_h5ad(data_dir / "GSM9848654_BG_13_008um.h5ad")
    obs_hd["MSN_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["MSN_gene_score"])
    obs_hd["HOX_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["HOX_gene_score"])
    derep_circles, reg_circles = detect_roi2_msn_circles(obs_hd)

    sp_msn_idx = np.flatnonzero(obs_hd["MSN_gene_score"].to_numpy() > 0.03)
    hox_sp_vec = obs_hd["HOX_gene_score"].to_numpy()[sp_msn_idx]
    # Transpose (spots x genes) -> (genes x spots) CSR for vectorized correlation
    sp_cor = _vectorized_spearman_rows(X_hd[sp_msn_idx, :].T.tocsr(), hox_sp_vec, var_hd, min_pct=0.01)
    sp_cor.to_csv(out_dir / "fig7e_spatial_hox_correlations.csv", index=False)

    faim2_vec = get_spatial_gene_log1p(X_hd, var_hd, "FAIM2")
    moap1_vec = get_spatial_gene_log1p(X_hd, var_hd, "MOAP1")

    # 3. 4-set exclusive UpSet table matching Figure 7E(ii)
    s_sn_c, s_sn_d = upset_sets["sn_corr"], upset_sets["sn_derep"]
    s_sp_c, s_sp_d = upset_sets["sp_corr"], upset_sets["sp_derep"]
    all_union = s_sn_c | s_sn_d | s_sp_c | s_sp_d
    upset_combos = []
    for mask_bits in range(1, 16):
        b_snc = bool(mask_bits & 1)
        b_snd = bool(mask_bits & 2)
        b_spc = bool(mask_bits & 4)
        b_spd = bool(mask_bits & 8)
        members = {
            g for g in all_union
            if ((g in s_sn_c) == b_snc)
            and ((g in s_sn_d) == b_snd)
            and ((g in s_sp_c) == b_spc)
            and ((g in s_sp_d) == b_spd)
        }
        if not members:
            continue
        non_hox = [g for g in members if g not in hox_set_39]
        upset_combos.append({
            "sn_corr": b_snc, "sn_derep": b_snd, "sp_corr": b_spc, "sp_derep": b_spd,
            "n_all": len(members), "n_non_hox": len(non_hox),
            "genes": ";".join(sorted(members)),
        })
    upset_df = (
        pd.DataFrame(upset_combos)
        .sort_values(["n_all", "sn_corr", "sn_derep", "sp_corr", "sp_derep"], ascending=[False, False, False, False, False])
        .reset_index(drop=True)
    )
    upset_df.to_csv(out_dir / "fig7e_upset.csv", index=False)

    example_map = {
        (False, True, False, False): "HAND1/2, PAX1, TWIST1",
        (False, False, False, True): "FAIM2, UCHL1, PRNP, NEFL, MOAP1",
        (True, True, False, False): "PAX3, TBX5, HOTAIR",
        (True, False, False, False): "NRXN3, JAK1, HECW1",
        (True, True, False, True): "SREBF2, TNRC6A",
        (False, True, False, True): "POLR2A, ANXA6, SLC17A6",
        (True, False, False, True): "SPIN1, AAK1",
        (False, False, True, True): "ATP1A3, TRAC, HSPA8",
        (False, True, True, True): "NRN1",
    }

    # 4. Render 3-column Figure 7E matching fig7e-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.0})
    fig = plt.figure(figsize=(15.4, 5.2), dpi=300, facecolor="white")
    fig.text(0.006, 0.980, "E", fontsize=15.0, fontweight="bold", ha="left", va="top")
    fig.text(0.032, 0.975, "MSN de-repression engages diverse pathways including gene silencing machinery and pro-survival genes",
             fontsize=11.5, fontweight="bold", va="top")

    # Top legend for (i)
    h_vol = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color="#B22222", label="HOX correlated"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color="#2E6DA4", label="HOX anti-correlated"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color="#006400", label="HD modifiers (Fig. 6A)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color="#111111", label="cell death-linked"),
    ]
    fig.legend(handles=h_vol, loc="upper left", bbox_to_anchor=(0.035, 0.925), ncol=4, frameon=False, fontsize=8.3, columnspacing=1.0)

    ax_v1 = fig.add_axes([0.055, 0.13, 0.19, 0.70])
    ax_v2 = fig.add_axes([0.275, 0.13, 0.165, 0.70])
    ax_up = fig.add_axes([0.465, 0.08, 0.255, 0.78])
    ax_s1 = fig.add_axes([0.755, 0.54, 0.105, 0.28])
    ax_s2 = fig.add_axes([0.885, 0.54, 0.105, 0.28])
    ax_sp1 = fig.add_axes([0.765, 0.07, 0.105, 0.34])
    ax_sp2 = fig.add_axes([0.885, 0.07, 0.105, 0.34])
    ax_cb = fig.add_axes([0.735, 0.13, 0.012, 0.22])

    fig.text(0.018, 0.905, "(i)", fontsize=9.8, fontweight="bold")

    def _plot_volcano(ax: plt.Axes, df_c: pd.DataFrame, y_cap: float, title_tag: str, is_sn: bool) -> None:
        x = df_c["rho"].to_numpy()
        y = np.minimum(-np.log10(np.maximum(df_c["padj"].to_numpy(), 1e-300)), y_cap)
        g = df_c["gene"].to_numpy()
        # Per visualization_volcano.R lines 120 & 296-310 (color_sig = FALSE): highlight only curated gene_groups
        pos_m = np.isin(g, list(SN_POS_LABELS if is_sn else SP_POS_LABELS))
        neg_m = np.isin(g, list(SN_NEG_LABELS)) if is_sn else np.zeros(len(g), dtype=bool)
        mod_m = np.isin(g, list(HD_MODIFIERS))
        dth_m = np.isin(g, list(DEATH_LINKED))
        bg_m = ~(pos_m | neg_m | mod_m | dth_m)

        ax.scatter(x[bg_m], y[bg_m], c="#CCCCCC", s=5.5, alpha=0.65, linewidths=0, zorder=2, rasterized=True)
        ax.scatter(x[dth_m], y[dth_m], c="#111111", s=16, alpha=0.90, linewidths=0, zorder=4)
        ax.scatter(x[mod_m], y[mod_m], c="#006400", s=18, alpha=0.92, linewidths=0, zorder=5)
        ax.scatter(x[pos_m], y[pos_m], c="#B22222", s=18, alpha=0.92, linewidths=0, zorder=5)
        ax.scatter(x[neg_m], y[neg_m], c="#2E6DA4", s=18, alpha=0.92, linewidths=0, zorder=5)

        # Soft pale-grey tilted oval behind the positive HOX-correlated arm (matching fig7e-published.png)
        theta = np.linspace(0.0, 2.0 * np.pi, 120)
        if is_sn:
            w_in, h_in = 0.19 * 15.4, 0.70 * 5.2
            cx_a, cy_a, a_in, b_in, deg = 0.695, 0.535, 1.76, 0.44, 67.5
        else:
            w_in, h_in = 0.165 * 15.4, 0.70 * 5.2
            cx_a, cy_a, a_in, b_in, deg = 0.855, 0.755, 0.76, 0.30, 74.5
        rad = np.deg2rad(deg)
        ux = a_in * np.cos(theta)
        uy = b_in * np.sin(theta)
        px = cx_a + (ux * np.cos(rad) - uy * np.sin(rad)) / w_in
        py = cy_a + (ux * np.sin(rad) + uy * np.cos(rad)) / h_in
        ax.add_patch(Polygon(np.column_stack([px, py]), closed=True, facecolor="#EAEAEA",
                             edgecolor="none", alpha=0.80, transform=ax.transAxes, zorder=1))

        ax.set_xlabel(r"Spearman correlation ($\rho$) with HOX score", fontsize=8.0)
        if is_sn:
            ax.set_ylabel(r"$-\log_{10}(\mathrm{FDR})$", fontsize=8.6)
            ax.set_xlim(-0.38, 0.78)
            ax.set_ylim(-5, 162)
            ax.set_yticks([0, 50, 100, 150])
            ax.text(0.04, 0.96, title_tag, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color="#785116", va="top")
        else:
            ax.set_xlim(-0.12, 0.28)
            ax.set_ylim(-4, 124)
            ax.set_yticks([0, 30, 60, 90, 120])
            ax.text(0.04, 0.96, title_tag, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color="#1A9850", va="top")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _plot_volcano(ax_v1, sn_cor, y_cap=150.0, title_tag="snRNA-seq", is_sn=True)
    # Key gene labels on snRNA volcano (clean staggered positions matching fig7e-published.png)
    sn_lookup = {r["gene"]: (float(r["rho"]), min(-np.log10(max(float(r["padj"]), 1e-300)), 150.0)) for _, r in sn_cor.iterrows()}
    sn_lbls = [
        ("HOXD3", (0.48, 155), "right"), ("HOXA3", (0.74, 155), "center"), ("HOXD10", (0.73, 141), "center"),
        ("HOXB3", (0.46, 130), "right"), ("HOXC4", (0.61, 113), "left"), ("PAX3", (0.52, 98), "left"),
        ("NRXN3", (0.40, 86), "right"), ("HOXC8", (0.37, 76), "right"), ("TBX5", (0.31, 66), "right"),
        ("GATA4", (0.49, 63), "left"), ("SREBF2", (0.42, 51), "left"), ("HECW1", (0.21, 41), "right"),
        ("HOTAIR", (0.43, 38), "left"), ("TNRC6A", (0.19, 31), "right"), ("JAK1", (0.39, 27), "left"),
        ("HOTTIP", (0.36, 17), "left"), ("ONECUT1", (0.17, 13), "right"),
        ("GRIA2", (-0.29, 58), "center"), ("CHL1", (-0.22, 46), "left"), ("UNC5D", (-0.17, 30), "left"),
    ]
    for gn, (tx, ty), ha in sn_lbls:
        if gn in sn_lookup:
            gx, gy = sn_lookup[gn]
            ax_v1.annotate(gn, xy=(gx, gy), xytext=(tx, ty), fontsize=6.5, fontweight="bold", ha=ha, va="center",
                           arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5))

    # Offline Enrichr boxes inside snRNA volcano (narrow enough to stay well clear of NRXN3/HOXC8)
    ax_v1.add_patch(FancyBboxPatch((-0.355, 102), 0.58, 22, boxstyle="round,pad=0.02,rounding_size=0.04",
                                   facecolor="#DFB1A8", edgecolor="#7A3E36", lw=0.7, zorder=4))
    ax_v1.text(-0.335, 113, f"Developmental TF Genes\nBound By Suz12 (PMID:16630818)\nBH={suz12_row['bh_fdr']:.2e}",
               fontsize=5.4, va="center", ha="left", zorder=5)
    ax_v1.add_patch(FancyBboxPatch((-0.355, 76), 0.50, 22, boxstyle="round,pad=0.02,rounding_size=0.04",
                                   facecolor="#DFB1A8", edgecolor="#7A3E36", lw=0.7, zorder=4))
    ax_v1.text(-0.335, 87, f"PRC2 deficiency up-reg.\nat 6mon (PMID:27526204)\nBH={prc2_row['bh_fdr']:.2e}",
               fontsize=5.4, va="center", ha="left", zorder=5)

    # Spatial volcano (right of (i))
    _plot_volcano(ax_v2, sp_cor, y_cap=115.0, title_tag="spatial", is_sn=False)
    sp_lookup = {r["gene"]: (float(r["rho"]), min(-np.log10(max(float(r["padj"]), 1e-300)), 115.0)) for _, r in sp_cor.iterrows()}
    for gn, (dx, dy) in [("NRN1", (-0.025, 2)), ("ATP1A3", (-0.025, 2)), ("TRAC", (-0.015, 7)), ("HSPA8", (-0.02, -5))]:
        if gn in sp_lookup:
            gx, gy = sp_lookup[gn]
            ax_v2.text(gx + dx, gy + dy, gn, fontsize=7.5, fontweight="bold", ha="right", va="center")

    # (ii) 4-set UpSet matrix + count heatmap + example gene labels
    ax_up.set_xlim(0, 12.2)
    ax_up.set_ylim(-0.7, 11.4)
    ax_up.axis("off")
    ax_up.text(0.0, 11.35, "(ii) Comparison across technologies", fontsize=9.2, fontweight="bold", va="top")

    # Header dots for the 4 sets
    col_xs = [0.6, 1.35, 2.35, 3.10]
    ax_up.text(0.975, 10.25, "snRNA", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#785116")
    ax_up.text(2.725, 10.25, "spatial", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1A9850")
    ax_up.add_patch(FancyBboxPatch((0.25, 8.75), 1.45, 1.35, boxstyle="round,pad=0.05,rounding_size=0.18",
                                   facecolor="none", edgecolor="#444444", ls=":", lw=0.8))
    ax_up.add_patch(FancyBboxPatch((2.00, 8.75), 1.45, 1.35, boxstyle="round,pad=0.05,rounding_size=0.18",
                                   facecolor="none", edgecolor="#444444", ls=":", lw=0.8))
    # Top row in header = HOX correlated; bottom row = de-repressed MSN enriched
    ax_up.add_patch(Circle((col_xs[0], 9.75), 0.24, facecolor="#8C6239", edgecolor="#222222", lw=0.7))
    ax_up.add_patch(Circle((col_xs[1], 9.75), 0.24, facecolor="#CFCFCF", edgecolor="none"))
    ax_up.add_patch(Circle((col_xs[2], 9.75), 0.24, facecolor="#3FA36C", edgecolor="#222222", lw=0.7))
    ax_up.add_patch(Circle((col_xs[3], 9.75), 0.24, facecolor="#CFCFCF", edgecolor="none"))
    ax_up.text(3.65, 9.75, "HOX correlated", va="center", ha="left", fontsize=7.6)

    ax_up.add_patch(Circle((col_xs[0], 9.10), 0.24, facecolor="#CFCFCF", edgecolor="none"))
    ax_up.add_patch(Circle((col_xs[1], 9.10), 0.24, facecolor="#8C6239", edgecolor="#222222", lw=0.7))
    ax_up.add_patch(Circle((col_xs[2], 9.10), 0.24, facecolor="#CFCFCF", edgecolor="none"))
    ax_up.add_patch(Circle((col_xs[3], 9.10), 0.24, facecolor="#3FA36C", edgecolor="#222222", lw=0.7))
    ax_up.text(3.65, 9.10, "de-repressed MSN enriched", va="center", ha="left", fontsize=7.6)

    vir = plt.get_cmap("viridis")
    max_u = float(upset_df["n_all"].max())
    for ri, row in upset_df.iterrows():
        ry = 8.0 - ri * 0.88
        flags = [bool(row["sn_corr"]), bool(row["sn_derep"]), bool(row["sp_corr"]), bool(row["sp_derep"])]
        for cx, fl in zip(col_xs, flags):
            ax_up.add_patch(Circle((cx, ry), 0.24, facecolor=("#555555" if fl else "#DCDCDC"),
                                   edgecolor=("#111111" if fl else "none"), lw=0.7, zorder=2))
        # 2-column viridis heatmap cells (all / non-HOX)
        for ci_c, cnt in enumerate((int(row["n_all"]), int(row["n_non_hox"]))):
            bx = 3.70 + ci_c * 1.05
            norm_v = cnt / max_u
            rgba = vir(norm_v)
            ax_up.add_patch(Rectangle((bx, ry - 0.40), 1.00, 0.80, facecolor=rgba, edgecolor="#222222", lw=0.55))
            txt_col = "black" if norm_v > 0.72 else "white"
            ax_up.text(bx + 0.50, ry, str(cnt), ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
        key_tuple = (flags[0], flags[1], flags[2], flags[3])
        ex_str = example_map.get(key_tuple, "")
        ax_up.text(5.92, ry, ex_str, ha="left", va="center", fontsize=7.0, style="italic")

    ax_up.text(3.55, -0.25, "#:", ha="right", va="center", fontsize=7.8, fontweight="bold")
    ax_up.text(4.20, -0.25, "all", ha="center", va="center", fontsize=7.4, rotation=55)
    ax_up.text(5.25, -0.25, "non-\nHOX", ha="center", va="center", fontsize=7.0, rotation=55)

    # (iii) Validation scatter plots (SREBF2 & TNRC6A) + spatial maps (FAIM2 & MOAP1)
    fig.text(0.745, 0.905, "(iii) Validation of de-repression associated genes", fontsize=9.2, fontweight="bold")
    sn_rho_map = dict(zip(sn_cor["gene"], sn_cor["rho"]))
    for ax_sc, gname, y_vals, ylims, yticks in [
        (ax_s1, "SREBF2", srebf2_vec, (-0.1, 2.25), [0.0, 0.5, 1.0, 1.5, 2.0]),
        (ax_s2, "TNRC6A", tnrc6a_vec, (-0.15, 4.15), [0, 1, 2, 3, 4]),
    ]:
        ax_sc.scatter(hox_score_sn, y_vals, c="#B22222", s=5, alpha=0.45, linewidths=0, rasterized=True)
        m_slope, m_int = np.polyfit(hox_score_sn, y_vals, 1)
        xg = np.linspace(0.0, 0.25, 50)
        ax_sc.plot(xg, m_slope * xg + m_int, color="black", lw=1.4)
        ax_sc.set_xlim(-0.01, 0.26)
        ax_sc.set_ylim(*ylims)
        ax_sc.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
        ax_sc.set_xticklabels(["0.00", "0.05", "0.10", "0.15", "0.20", "0.25"], fontsize=6.2)
        ax_sc.set_yticks(yticks)
        ax_sc.tick_params(axis="y", labelsize=6.8)
        ax_sc.set_xlabel("HOX score", fontsize=7.6)
        ax_sc.set_ylabel(f"{gname} expression", fontsize=7.4)
        ax_sc.set_title(f"{gname}   $\\rho$ = {sn_rho_map[gname]:.2f}", fontsize=8.2, style="italic", pad=4)
        ax_sc.spines["top"].set_visible(False)
        ax_sc.spines["right"].set_visible(False)

    im_sp = render_roi2_panel(ax_sp1, obs_hd, faim2_vec, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                              title="FAIM2", title_italic=True, show_scale_label=False)
    render_roi2_panel(ax_sp2, obs_hd, moap1_vec, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                      title="MOAP1", title_italic=True, show_scale_label=True)
    cb = fig.colorbar(im_sp, cax=ax_cb)
    cb.set_ticks([0, 1, 2, 3])
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.tick_params(labelsize=7.2, pad=1)
    fig.text(0.739, 0.37, "log\nexp.", ha="center", va="bottom", fontsize=7.5)

    fig.savefig(out_dir / "fig7e.png", dpi=300)
    fig.savefig(out_dir / "fig7e.pdf", dpi=300)
    plt.close(fig)

    # Extract UpSet metrics cleanly
    def _get_u(b_snc, b_snd, b_spc, b_spd):
        r = upset_df[(upset_df["sn_corr"] == b_snc) & (upset_df["sn_derep"] == b_snd) &
                     (upset_df["sp_corr"] == b_spc) & (upset_df["sp_derep"] == b_spd)].iloc[0]
        return int(r["n_all"]), int(r["n_non_hox"])

    u1_all, u1_nh = _get_u(False, True, False, False)
    u2_all, u2_nh = _get_u(False, False, False, True)
    u3_all, u3_nh = _get_u(True, True, False, False)
    u5_all, u5_nh = _get_u(True, True, False, True)
    sp_hits = sp_cor[(sp_cor["rho"] > 0.2) & (sp_cor["padj"] < 0.01)].sort_values("rho", ascending=False)

    metrics = {
        "snrna_n_cells_hd_cd_derep": int(len(dr_idx)),
        "snrna_n_genes_tested": int(len(sn_cor)),
        "snrna_n_pos_corr_computed": int(len(sn_pos_genes)),
        "snrna_srebf2_rho": round(float(sn_rho_map["SREBF2"]), 4),
        "snrna_tnrc6a_rho": round(float(sn_rho_map["TNRC6A"]), 4),
        "snrna_hoxd10_rho": round(float(sn_rho_map["HOXD10"]), 4),
        "snrna_enrichr_suz12_bh_fdr": float(suz12_row["bh_fdr"]),
        "snrna_enrichr_suz12_neglog10_fdr": round(float(suz12_row["neg_log10_fdr"]), 3),
        "snrna_enrichr_prc2_bh_fdr": float(prc2_row["bh_fdr"]),
        "snrna_enrichr_prc2_neglog10_fdr": round(float(prc2_row["neg_log10_fdr"]), 3),
        "spatial_n_msn_pixels": int(len(sp_msn_idx)),
        "spatial_n_genes_tested": int(len(sp_cor)),
        "spatial_n_pos_corr_hits": int(len(sp_hits)),
        "spatial_pos_corr_genes": sp_hits["gene"].tolist(),
        "upset_sn_derep_only_all": u1_all,
        "upset_sp_derep_only_all": u2_all,
        "upset_sp_derep_only_nonhox": u2_nh,
        "upset_sn_both_all": u3_all,
        "upset_sn_both_sp_derep_all": u5_all,
        "upset_sn_both_sp_derep_nonhox": u5_nh,
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7e",
        panel="Figure 7E",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track3a_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7e.png", "fig7e.pdf"],
    )


if __name__ == "__main__":
    main()
