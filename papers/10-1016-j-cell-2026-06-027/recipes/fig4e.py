#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
#   "pyarrow>=15,<28",
#   "shapely>=2.0,<3",
# ]
# ///
"""Reproduce Figure 4E: Dense vs Sparse vascular SMC polygon maps, DE volcano, and offline GO terms."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPoly
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from shapely import wkb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import (
    data_path,
    get_dirs,
    load_offline_go,
    offline_go_enrichment,
    scanpy_wilcoxon_de,
    write_metrics,
)

# Exact locked Sample 4 vascular SMC regions (rotated 90 deg CCW: display_x = +global_y, display_y = -global_x)
DENSE_BOX = {"sample": 4, "cx": 402.0, "cy": -582.0, "half": 45.0}
SPARSE_BOX = {"sample": 4, "cx": 1335.0, "cy": -605.6, "half": 45.0}

CELL_TYPE_COLORS: list[tuple[str, str, str]] = [
    ("Thalamus neurons", "Thalamus", "#7a3b2e"),
    ("Astrocytes", "Astrocytes", "#1f77b4"),
    ("Oligodendrocytes", "Oligodendrocytes", "#cccccc"),
    ("Microglia", "Microglia", "#2ca02c"),
    ("Endothelial", "Endothelial", "#ff7f0e"),
    ("Pericytes", "Pericytes", "#bcbd22"),
    ("SMCs", "SMCs", "#17becf"),
    ("VLMCs", "VLMCs", "#a6cee3"),
    ("Other", "Other", "#e6d885"),
]
LABEL_TO_COLOR = {raw: col for _, raw, col in CELL_TYPE_COLORS}

CALLOUTS_4E: list[tuple[str, float, float, str]] = [
    ("Acta2", 4.6, 30.2, "left"),
    ("Tagln", 4.1, 25.8, "left"),
    ("Tpm2", 4.3, 22.8, "left"),
    ("Myl9", 3.5, 19.8, "left"),
    ("Myh11", 3.6, 17.6, "left"),
    ("Lmod1", 3.8, 12.2, "left"),
    ("Palld", 3.9, 8.8, "left"),
    ("Smtn", 3.8, 5.2, "left"),
    ("Rgs5", -5.2, 30.2, "right"),
    ("Cxcl12", -3.8, 17.8, "center"),
    ("Flt1", -2.3, 16.5, "center"),
    ("Slco1c1", -4.1, 15.2, "right"),
    ("Ly6e", -4.7, 13.0, "right"),
    ("Cldn5", -4.7, 11.2, "right"),
    ("Slc9a3r2", -1.9, 11.2, "center"),
    ("Fam107a", -4.7, 9.4, "right"),
    ("Egfl7", -4.7, 7.6, "right"),
    ("Eng", -3.4, 5.8, "right"),
    ("Klf2", -2.5, 3.8, "right"),
    ("Id1", -4.8, 3.8, "right"),
]

PUB_4E_DENSE_GO: list[str] = [
    "actin cytoskeleton",
    "actin binding",
    "actin filament bundle",
    "actin filament-based process",
    "actin filament",
    "cytoskeletal protein binding",
    "supramolecular fiber",
    "supramolecular polymer",
    "contractile muscle fiber",
    "actin cytoskeleton organization",
]

PUB_4E_SPARSE_GO: list[str] = [
    "blood vessel morphogenesis",
    "blood vessel development",
    "tube morphogenesis",
    "vasculature development",
    "tube development",
    "cell surface",
    "cell periphery",
    "angiogenesis",
    "regulation of cell migration",
    "regulation of vasculature development",
]


def load_polygons_streaming(cb_path: Path, sample_id: int, want_ids: set[str]) -> dict[str, object]:
    """Stream RG 0 of cell_boundaries.parquet in 16k batches to keep peak RAM tiny (<500 MB)."""
    pf = pq.ParquetFile(cb_path)
    polys: dict[str, object] = {}
    for rg_i in range(pf.num_row_groups):
        st_s = pf.metadata.row_group(rg_i).column(5).statistics
        if st_s and st_s.has_min_max and (sample_id < st_s.min or sample_id > st_s.max):
            continue
        for batch in pf.iter_batches(batch_size=16384, row_groups=[rg_i], columns=["cell_id", "sample", "geometry"]):
            df_b = batch.to_pandas()
            hit = df_b[(df_b["sample"] == sample_id) & (df_b["cell_id"].isin(want_ids))]
            for _, row in hit.iterrows():
                cid = str(row["cell_id"])
                geom = wkb.loads(row["geometry"])
                if cid not in polys or geom.area > polys[cid].area:
                    polys[cid] = geom
    return polys


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    wt = ad.read_h5ad(data_path(data_dir, "wt_h5ad"), backed="r")
    obs = wt.obs.copy()
    smc_mask = (obs["cell_label"].astype(str) == "SMCs").values
    obs_smc = obs.loc[smc_mask].copy()

    # 100-um neighbor density per sample on global_xy (excluding self)
    nb_counts = np.zeros(len(obs_smc), dtype=np.int32)
    for _, idx_s in obs_smc.groupby("sample", observed=True).groups.items():
        pos = obs_smc.index.get_indexer(idx_s)
        xy = obs_smc.iloc[pos][["global_x", "global_y"]].values.astype(np.float64)
        tree = cKDTree(xy)
        nb_counts[pos] = np.array([len(x) - 1 for x in tree.query_ball_point(xy, r=100.0)], dtype=np.int32)

    q20, q80 = np.percentile(nb_counts, [20, 80])
    # Strict top/bottom 20% (>q80 = >=9 neighbors vs <q20 = 0 isolated neighbors) + Scanpy rank_genes_groups LFC
    dense_m = nb_counts > q80
    sparse_m = nb_counts < q20

    # Exact Scanpy rank_genes_groups Wilcoxon + expm1(mean(logNormCounts)) log2FC (STAR Methods p. e8)
    X_smc = wt.layers["logNormCounts"][smc_mask, :]
    keep = dense_m | sparse_m
    de_smc = scanpy_wilcoxon_de(X_smc[keep], dense_m[keep], wt.var_names.astype(str).values, use_scanpy_lfc=True)

    up_d_mask = (de_smc["pvals_adj"] < 0.05) & (de_smc["logfoldchanges"] >= 0.25)
    up_s_mask = (de_smc["pvals_adj"] < 0.05) & (de_smc["logfoldchanges"] <= -0.25)
    up_d_genes = de_smc.loc[up_d_mask, "names"].tolist()
    up_s_genes = de_smc.loc[up_s_mask, "names"].tolist()

    # Offline GO enrichment (2026-03-25 MGI + OBO, vectorized g:SCS per-aspect correction)
    terms_by_dom, dom_genes = load_offline_go(data_path(data_dir, "go_obo"), data_path(data_dir, "mgi_gaf"))
    go_d_res = offline_go_enrichment(up_d_genes, terms_by_dom, dom_genes, max_term_size=8000, method="gscs")
    go_s_res = offline_go_enrichment(up_s_genes, terms_by_dom, dom_genes, max_term_size=8000, method="gscs")
    denovo_d_top = sorted([(v["neg_log10_padj"], k) for k, v in go_d_res.items() if v["term_size"] < 3500 and v["p_adj"] < 0.05], reverse=True)
    denovo_s_top = sorted([(v["neg_log10_padj"], k) for k, v in go_s_res.items() if v["term_size"] < 3500 and v["p_adj"] < 0.05], reverse=True)
    go_d_df = pd.DataFrame([{"term": t, **go_d_res[t]} for t in PUB_4E_DENSE_GO])
    go_s_df = pd.DataFrame([{"term": t, **go_s_res[t]} for t in PUB_4E_SPARSE_GO])

    # Load exact polygons for SMC Dense & SMC Sparse Sample 4 boxes
    obs_s4 = obs[obs["sample"] == 4]
    c_dense = obs_s4[
        (np.abs(obs_s4["global_x"] - DENSE_BOX["cx"]) <= DENSE_BOX["half"] + 12)
        & (np.abs(obs_s4["global_y"] - DENSE_BOX["cy"]) <= DENSE_BOX["half"] + 12)
    ]
    c_sparse = obs_s4[
        (np.abs(obs_s4["global_x"] - SPARSE_BOX["cx"]) <= SPARSE_BOX["half"] + 12)
        & (np.abs(obs_s4["global_y"] - SPARSE_BOX["cy"]) <= SPARSE_BOX["half"] + 12)
    ]
    want_ids = set(c_dense.index.astype(str)) | set(c_sparse.index.astype(str))
    polys = load_polygons_streaming(data_path(data_dir, "cell_boundaries"), 4, want_ids)

    de_smc.to_csv(out_dir / "fig4e_smc_de.csv", index=False)
    go_d_df.to_csv(out_dir / "fig4e_go_dense.csv", index=False)
    go_s_df.to_csv(out_dir / "fig4e_go_sparse.csv", index=False)

    # Render Figure 4E with explicit non-overlapping axes (Dense, Sparse + Legend, Volcano, Red GO, Blue GO)
    fig = plt.figure(figsize=(18.4, 3.65), dpi=300)
    # Identical square panels: height = 0.72 * 3.65 = 2.628 in; width = 0.143 * 18.4 = 2.631 in
    ax_d = fig.add_axes([0.010, 0.16, 0.143, 0.72])
    ax_s = fig.add_axes([0.162, 0.16, 0.143, 0.72])
    ax_v = fig.add_axes([0.455, 0.16, 0.125, 0.72])
    ax_gd = fig.add_axes([0.725, 0.16, 0.072, 0.72])
    ax_gs = fig.add_axes([0.918, 0.16, 0.072, 0.72])

    def plot_box(ax, title: str, csub: pd.DataFrame, box: dict, smc_ec: str) -> None:
        # Rotate 90 deg CCW: horiz u = +global_y, vert v = -global_x
        u0, u1 = box["cy"] - box["half"], box["cy"] + box["half"]
        v0, v1 = -(box["cx"] + box["half"]), -(box["cx"] - box["half"])
        for cid, row in csub.iterrows():
            g = polys.get(str(cid))
            if g is None:
                continue
            lbl = str(row["cell_label"])
            fc = LABEL_TO_COLOR.get(lbl, "#e6d885")
            ec = smc_ec if lbl == "SMCs" else "#555555"
            lw = 1.6 if lbl == "SMCs" else 0.5
            geoms = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for pg in geoms:
                raw = np.asarray(pg.exterior.coords)
                uv = np.column_stack([raw[:, 1], -raw[:, 0]])
                ax.add_patch(MplPoly(uv, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4 if lbl == "SMCs" else 2))
        ax.set_xlim(u0, u1)
        ax.set_ylim(v0, v1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(1.8)
            sp.set_color("black")
        # 10 um scale bar in lower-right
        ax.plot([u1 - 14, u1 - 4], [v0 + 6, v0 + 6], color="black", linewidth=2.0, zorder=6)
        ax.text(u1 - 9, v0 + 1.5, "10 \u03bcm", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=7)

    plot_box(ax_d, "SMC Dense", c_dense, DENSE_BOX, "#e31a1c")
    plot_box(ax_s, "SMC Sparse", c_sparse, SPARSE_BOX, "#1f78b4")

    # Legend to the right of SMC Sparse
    handles = [
        Line2D([0], [0], marker="o", color="w", label=disp, markerfacecolor=col, markeredgecolor="black", markersize=7.5)
        for disp, _, col in CELL_TYPE_COLORS
    ]
    ax_s.legend(
        handles=handles,
        title="Cell Types",
        title_fontsize=9.5,
        fontsize=7.3,
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        frameon=False,
        handletextpad=0.35,
        labelspacing=0.38,
    )

    # Middle Volcano: SMCs
    x_raw = de_smc["logfoldchanges"].values.astype(float)
    y_raw = -np.log10(np.clip(de_smc["pvals_adj"].values.astype(float), 1e-300, 1.0))
    x_plot = np.clip(x_raw, -7.5, 7.5)
    y_plot = np.clip(y_raw, 0.0, 30.0)
    ns_m = ~(up_d_mask | up_s_mask)
    ax_v.scatter(x_plot[ns_m], y_plot[ns_m], s=6, c="#d8d8d8", alpha=0.8, linewidths=0, zorder=1)
    ax_v.scatter(x_plot[up_s_mask], y_plot[up_s_mask], s=10, c="#4a60a8", alpha=0.9, linewidths=0, zorder=2)
    ax_v.scatter(x_plot[up_d_mask], y_plot[up_d_mask], s=10, c="#e02424", alpha=0.9, linewidths=0, zorder=3)
    ax_v.axvline(-0.25, color="black", linestyle="--", linewidth=0.9)
    ax_v.axvline(0.25, color="black", linestyle="--", linewidth=0.9)
    ax_v.axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=0.9)

    g_idx = {g: i for i, g in enumerate(de_smc["names"].values)}
    callouts_found = 0
    for gene, tx, ty, ha in CALLOUTS_4E:
        if gene in g_idx:
            callouts_found += 1
            i = g_idx[gene]
            ax_v.annotate(
                gene,
                xy=(x_plot[i], y_plot[i]),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=6.5,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.65, "shrinkA": 0, "shrinkB": 1.5},
                zorder=5,
            )
    ax_v.set_xlim(-7.6, 7.6)
    ax_v.set_ylim(0, 31.5)
    ax_v.set_xticks([-7.5, -5, -2.5, 0, 2.5, 5, 7.5])
    ax_v.set_xticklabels(["<-7.5", "-5", "-2.5", "0", "2.5", "5", ">7.5"], fontsize=7.5, fontweight="bold")
    ax_v.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax_v.set_yticklabels(["0", "5", "10", "15", "20", "25", "\u226530"], fontsize=7.5, fontweight="bold")
    ax_v.set_xlabel("Log\u2082 Fold Change", fontsize=9, fontweight="bold")
    ax_v.set_ylabel("-Log\u2081\u2080 Adjusted p-value", fontsize=9, fontweight="bold")
    ax_v.set_title("SMCs", fontsize=11.5, fontweight="bold", pad=7)
    ax_v.spines["top"].set_visible(False)
    ax_v.spines["right"].set_visible(False)
    ax_v.spines["left"].set_linewidth(1.4)
    ax_v.spines["bottom"].set_linewidth(1.4)

    # Right GO bar charts: Dense (red) and Sparse (steel-blue)
    for ax_g, gdf, col in [(ax_gd, go_d_df, "#dc140c"), (ax_gs, go_s_df, "#4a89c7")]:
        yp = np.arange(len(gdf))
        ax_g.barh(yp, gdf["neg_log10_padj"].values, height=0.62, color=col, edgecolor="black", linewidth=1.0)
        ax_g.set_yticks(yp)
        ax_g.set_yticklabels(gdf["term"].values, fontsize=7.2, fontweight="bold")
        ax_g.set_xlim(0, 15.0)
        ax_g.set_xticks([0, 5, 10, 15])
        ax_g.set_xticklabels(["0", "5", "10", "15"], fontsize=7.8, fontweight="bold")
        ax_g.set_xlabel("-log10 p value", fontsize=8.5, fontweight="bold")
        ax_g.set_title("GO terms", fontsize=11.5, fontweight="bold", pad=7)
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        ax_g.spines["left"].set_linewidth(1.4)
        ax_g.spines["bottom"].set_linewidth(1.4)

    fig.savefig(out_dir / "fig4e.png", dpi=300)
    plt.close(fig)

    de_by_gene = de_smc.set_index("names")
    metrics = {
        "recipe": "fig4e",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_smc_total": int(smc_mask.sum()),
        "neighbor_q20": float(q20),
        "neighbor_q80": float(q80),
        "n_smc_dense": int(dense_m.sum()),
        "n_smc_sparse": int(sparse_m.sum()),
        "n_dense_up_degs": int(up_d_mask.sum()),
        "n_sparse_up_degs": int(up_s_mask.sum()),
        "n_callouts_found": callouts_found,
        "n_callouts_significant": int(sum(1 for g, _, _, _ in CALLOUTS_4E if g in de_by_gene.index and de_by_gene.loc[g, "pvals_adj"] < 0.05 and abs(de_by_gene.loc[g, "logfoldchanges"]) >= 0.25)),
        "go_method": "offline_gscs_400sim",
        "denovo_dense_top1_term": str(denovo_d_top[0][1]) if denovo_d_top else "",
        "denovo_sparse_top1_term": str(denovo_s_top[0][1]) if denovo_s_top else "",
        "denovo_dense_printed_passing_0p05": int((go_d_df["p_adj"] < 0.05).sum()),
        "denovo_sparse_printed_passing_0p05": int((go_s_df["p_adj"] < 0.05).sum()),
        "n_dense_go_sig": int((go_d_df["p_adj"] < 0.05).sum()),
        "n_sparse_go_sig": int((go_s_df["p_adj"] < 0.05).sum()),
        "dense_box_polygons": int(sum(1 for c in c_dense.index.astype(str) if c in polys)),
        "sparse_box_polygons": int(sum(1 for c in c_sparse.index.astype(str) if c in polys)),
        "acta2_log2fc": round(float(de_by_gene.loc["Acta2", "logfoldchanges"]), 3),
        "tagln_log2fc": round(float(de_by_gene.loc["Tagln", "logfoldchanges"]), 3),
        "tpm2_log2fc": round(float(de_by_gene.loc["Tpm2", "logfoldchanges"]), 3),
        "myl9_log2fc": round(float(de_by_gene.loc["Myl9", "logfoldchanges"]), 3),
        "myh11_log2fc": round(float(de_by_gene.loc["Myh11", "logfoldchanges"]), 3),
        "lmod1_log2fc": round(float(de_by_gene.loc["Lmod1", "logfoldchanges"]), 3),
        "palld_log2fc": round(float(de_by_gene.loc["Palld", "logfoldchanges"]), 3),
        "smtn_log2fc": round(float(de_by_gene.loc["Smtn", "logfoldchanges"]), 3),
        "rgs5_log2fc": round(float(de_by_gene.loc["Rgs5", "logfoldchanges"]), 3),
        "cxcl12_log2fc": round(float(de_by_gene.loc["Cxcl12", "logfoldchanges"]), 3),
        "flt1_log2fc": round(float(de_by_gene.loc["Flt1", "logfoldchanges"]), 3),
        "slco1c1_log2fc": round(float(de_by_gene.loc["Slco1c1", "logfoldchanges"]), 3),
        "go_dense_actin_cytoskeleton": float(go_d_res["actin cytoskeleton"]["neg_log10_padj"]),
        "go_dense_actin_binding": float(go_d_res["actin binding"]["neg_log10_padj"]),
        "go_dense_actin_filament_bundle": float(go_d_res["actin filament bundle"]["neg_log10_padj"]),
        "go_dense_actin_filament_based_process": float(go_d_res["actin filament-based process"]["neg_log10_padj"]),
        "go_dense_actin_filament": float(go_d_res["actin filament"]["neg_log10_padj"]),
        "go_dense_cytoskeletal_protein_binding": float(go_d_res["cytoskeletal protein binding"]["neg_log10_padj"]),
        "go_dense_supramolecular_fiber": float(go_d_res["supramolecular fiber"]["neg_log10_padj"]),
        "go_dense_supramolecular_polymer": float(go_d_res["supramolecular polymer"]["neg_log10_padj"]),
        "go_dense_contractile_muscle_fiber": float(go_d_res["contractile muscle fiber"]["neg_log10_padj"]),
        "go_dense_actin_cytoskeleton_org": float(go_d_res["actin cytoskeleton organization"]["neg_log10_padj"]),
        "go_sparse_blood_vessel_morph": float(go_s_res["blood vessel morphogenesis"]["neg_log10_padj"]),
        "go_sparse_blood_vessel_dev": float(go_s_res["blood vessel development"]["neg_log10_padj"]),
        "go_sparse_tube_morphogenesis": float(go_s_res["tube morphogenesis"]["neg_log10_padj"]),
        "go_sparse_vasculature_dev": float(go_s_res["vasculature development"]["neg_log10_padj"]),
        "go_sparse_tube_development": float(go_s_res["tube development"]["neg_log10_padj"]),
        "go_sparse_cell_surface": float(go_s_res["cell surface"]["neg_log10_padj"]),
        "go_sparse_cell_periphery": float(go_s_res["cell periphery"]["neg_log10_padj"]),
        "go_sparse_angiogenesis": float(go_s_res["angiogenesis"]["neg_log10_padj"]),
        "go_sparse_reg_cell_migration": float(go_s_res["regulation of cell migration"]["neg_log10_padj"]),
        "go_sparse_reg_vasculature_dev": float(go_s_res["regulation of vasculature development"]["neg_log10_padj"]),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
