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
# ]
# ///
"""Reproduce Figure 4C: Inhibitory_Pvalb isocortex spatial DE volcano and offline GO terms."""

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
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import (
    data_path,
    decode_isocortex_mask,
    get_dirs,
    load_offline_go,
    offline_go_enrichment,
    scanpy_wilcoxon_de,
    write_metrics,
)

PUBLISHED_4C_GO: list[tuple[str, str]] = [
    ("cell junction", "cell junction"),
    ("synapse", "synapse"),
    ("neuron projection", "neuron projection"),
    ("plasma membrane bounded cell projection", "plasma memb. bounded cell projection"),
    ("neurogenesis", "neurogenesis"),
    ("generation of neurons", "generation of neurons"),
    ("presynapse", "presynapse"),
    ("neuron differentiation", "neuron differentiation"),
    ("cell projection", "cell projection"),
    ("cell morphogenesis", "cell morphogenesis"),
    ("cell projection morphogenesis", "cell projection morphogenesis"),
    ("axon", "axon"),
]

# Callout genes and curated label offsets (dx, dy) in plot coordinates (clamped x in [-7.5,7.5], y in [0,30])
CALLOUTS_4C: list[tuple[str, float, float, str]] = [
    ("Syt2", 5.2, 29.0, "left"),
    ("Vamp1", 3.3, 26.2, "left"),
    ("Kcnab2", 3.2, 16.5, "left"),
    ("Kcnab3", 3.4, 9.8, "left"),
    ("Kcnip2", 3.5, 5.5, "left"),
    ("Scn4b", 4.2, 3.0, "left"),
    ("Zcchc12", -2.1, 8.0, "center"),
    ("Cdh4", -3.8, 6.8, "right"),
    ("Id2", -4.7, 5.4, "right"),
    ("Col25a1", -3.4, 3.4, "right"),
    ("Pcdh8", -4.8, 2.0, "right"),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    wt = ad.read_h5ad(data_path(data_dir, "wt_h5ad"), backed="r")
    is_ctx = decode_isocortex_mask(wt.obs["annot"].values, data_path(data_dir, "structure_graph"))
    labels = wt.obs["cell_label"].astype(str).values
    raw_genes = wt.var_names.astype(str).values

    # Compute exact de novo Scanpy Wilcoxon (tie_correct=False) on layers['logNormCounts'] for Pvalb (+ audit Sst/Lamp5/Vip)
    audit_counts: dict[str, dict[str, int]] = {}
    de_pvalb: pd.DataFrame | None = None
    for ctype in ("Inhibitory_Pvalb", "Inhibitory_Sst", "Inhibitory_Lamp5", "Inhibitory_Vip"):
        m = labels == ctype
        Xsub = wt.layers["logNormCounts"][m]
        df_de = scanpy_wilcoxon_de(Xsub, is_ctx[m], raw_genes, use_scanpy_lfc=True)
        n_up = int(((df_de["pvals_adj"] < 0.05) & (df_de["logfoldchanges"] > 0.25)).sum())
        n_dn = int(((df_de["pvals_adj"] < 0.05) & (df_de["logfoldchanges"] < -0.25)).sum())
        audit_counts[ctype] = {"n_total": n_up + n_dn, "n_up": n_up, "n_down": n_dn, "n_ctx": int(is_ctx[m].sum()), "n_non_ctx": int((~is_ctx[m]).sum())}
        if ctype == "Inhibitory_Pvalb":
            de_pvalb = df_de

    assert de_pvalb is not None
    up_mask = (de_pvalb["pvals_adj"] < 0.05) & (de_pvalb["logfoldchanges"] > 0.25)
    dn_mask = (de_pvalb["pvals_adj"] < 0.05) & (de_pvalb["logfoldchanges"] < -0.25)
    up_genes = de_pvalb.loc[up_mask, "names"].tolist()

    # Offline GO enrichment via immutable 2026-03-25 MGI GAF + go-basic.obo (g:SCS per-aspect correction)
    terms_by_dom, dom_genes = load_offline_go(data_path(data_dir, "go_obo"), data_path(data_dir, "mgi_gaf"))
    go_res = offline_go_enrichment(up_genes, terms_by_dom, dom_genes, max_term_size=3500, method="gscs")

    # Non-circular de novo ranking across ALL mouse GO terms (T < 3500)
    denovo_ranked = sorted(
        [(v["neg_log10_padj"], k) for k, v in go_res.items() if v["passes_lt_max"] and v["p_adj"] < 0.05],
        reverse=True,
    )
    denovo_top15_names = {k for _, k in denovo_ranked[:15]}
    pub_keys = {k for k, _ in PUBLISHED_4C_GO}
    denovo_top15_overlap = len(denovo_top15_names & pub_keys)
    denovo_sig_printed = sum(1 for k in pub_keys if go_res[k]["p_adj"] < 0.05)

    go_rows = []
    for key, disp in PUBLISHED_4C_GO:
        info = go_res[key]
        go_rows.append({"term": key, "display": disp, **info})
    go_df = pd.DataFrame(go_rows)

    # Save CSV outputs
    de_pvalb.to_csv(out_dir / "fig4c_de.csv", index=False)
    go_df.to_csv(out_dir / "fig4c_go.csv", index=False)

    # Plot Figure 4C: left volcano + right GO bars
    fig, (ax_v, ax_g) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.35]}, dpi=300)

    x_raw = de_pvalb["logfoldchanges"].values.astype(float)
    y_raw = -np.log10(np.clip(de_pvalb["pvals_adj"].values.astype(float), 1e-300, 1.0))
    x_plot = np.clip(x_raw, -7.5, 7.5)
    y_plot = np.clip(y_raw, 0.0, 30.0)
    n_clamped_top = int((y_raw > 30.0).sum())

    ns_m = ~(up_mask | dn_mask)
    ax_v.scatter(x_plot[ns_m], y_plot[ns_m], s=7, c="#d8d8d8", alpha=0.8, linewidths=0, zorder=1)
    ax_v.scatter(x_plot[dn_mask], y_plot[dn_mask], s=11, c="#4a60a8", alpha=0.9, linewidths=0, zorder=2)
    ax_v.scatter(x_plot[up_mask], y_plot[up_mask], s=11, c="#e02424", alpha=0.9, linewidths=0, zorder=3)

    ax_v.axvline(-0.25, color="black", linestyle="--", linewidth=1.0, zorder=4)
    ax_v.axvline(0.25, color="black", linestyle="--", linewidth=1.0, zorder=4)
    ax_v.axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=1.0, zorder=4)

    g_idx = {g: i for i, g in enumerate(de_pvalb["names"].values)}
    callouts_found = 0
    for gene, tx, ty, ha in CALLOUTS_4C:
        if gene in g_idx:
            callouts_found += 1
            i = g_idx[gene]
            ax_v.annotate(
                gene,
                xy=(x_plot[i], y_plot[i]),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=7.8,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.85, "shrinkA": 0, "shrinkB": 2},
                zorder=5,
            )

    ax_v.set_xlim(-7.6, 7.6)
    ax_v.set_ylim(0, 31.2)
    ax_v.set_xticks([-7.5, -5, -2.5, 0, 2.5, 5, 7.5])
    ax_v.set_xticklabels(["<-7.5", "-5", "-2.5", "0", "2.5", "5", ">7.5"], fontsize=8.8, fontweight="bold")
    ax_v.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax_v.set_yticklabels(["0", "5", "10", "15", "20", "25", "\u226530"], fontsize=8.8, fontweight="bold")
    ax_v.set_xlabel("Log\u2082 Fold Change", fontsize=10, fontweight="bold")
    ax_v.set_ylabel("-Log\u2081\u2080 Adjusted p-value", fontsize=10, fontweight="bold")
    ax_v.set_title("Inhibitory_Pvalb", fontsize=13.5, fontweight="bold", pad=10)
    ax_v.spines["top"].set_visible(False)
    ax_v.spines["right"].set_visible(False)
    ax_v.spines["left"].set_linewidth(1.5)
    ax_v.spines["bottom"].set_linewidth(1.5)

    # Right panel: GO bars (bottom = cell junction, top = axon)
    y_pos = np.arange(len(go_df))
    ax_g.barh(y_pos, go_df["neg_log10_padj"].values, height=0.62, color="#dc140c", edgecolor="black", linewidth=1.2)
    ax_g.set_yticks(y_pos)
    ax_g.set_yticklabels(go_df["display"].values, fontsize=8.8, fontweight="bold")
    ax_g.set_xlim(0, 10.0)
    ax_g.set_xticks([0, 2, 4, 6, 8, 10])
    ax_g.set_xticklabels(["0", "2", "4", "6", "8", "10"], fontsize=8.8, fontweight="bold")
    ax_g.set_xlabel("-log10 p value", fontsize=9.8, fontweight="bold")
    ax_g.set_title("GO terms", fontsize=13.5, fontweight="bold", pad=10)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.spines["left"].set_linewidth(1.5)
    ax_g.spines["bottom"].set_linewidth(1.5)
    ax_g.tick_params(axis="y", length=5, width=1.4)
    ax_g.tick_params(axis="x", length=5, width=1.4)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(out_dir / "fig4c.png", dpi=300)
    plt.close(fig)

    pub_vals = np.array([7.647, 7.355, 5.015, 3.903, 3.903, 3.845, 3.728, 3.611, 3.552, 3.142, 3.084, 2.528])
    pred_vals = go_df["neg_log10_padj"].values
    metrics = {
        "recipe": "fig4c",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_genes_tested": int(len(de_pvalb)),
        "n_pvalb_cells": int(audit_counts["Inhibitory_Pvalb"]["n_ctx"] + audit_counts["Inhibitory_Pvalb"]["n_non_ctx"]),
        "n_pvalb_isocortex": audit_counts["Inhibitory_Pvalb"]["n_ctx"],
        "n_pvalb_non_isocortex": audit_counts["Inhibitory_Pvalb"]["n_non_ctx"],
        "n_pvalb_degs": audit_counts["Inhibitory_Pvalb"]["n_total"],
        "n_pvalb_up": audit_counts["Inhibitory_Pvalb"]["n_up"],
        "n_pvalb_down": audit_counts["Inhibitory_Pvalb"]["n_down"],
        "n_lamp5_degs": audit_counts["Inhibitory_Lamp5"]["n_total"],
        "n_clamped_above_30": n_clamped_top,
        "n_callouts_found": callouts_found,
        "inhibitory_subclass_deg_audit": audit_counts,
        "lamp5_text_discrepancy_note": "De novo logNormCounts Scanpy Wilcoxon and mmc5.xlsx both yield 87 Lamp5 DEGs (52 up, 35 down), vs 78 printed in main text (digit transposition).",
        "go_release": "2026-03-25",
        "go_method": "offline_gscs_400sim",
        "denovo_top15_overlap_with_printed": int(denovo_top15_overlap),
        "denovo_printed_terms_passing_padj_0p05": int(denovo_sig_printed),
        "denovo_top_go_term": str(denovo_ranked[0][1]) if denovo_ranked else "",
        "n_go_terms_significant": int((go_df["p_adj"] < 0.05).sum()),
        "n_go_terms_lt2000": int(go_df["passes_lt2000"].sum()),
        "n_go_terms_lt3500": int(go_df["passes_lt_max"].sum()),
        "go_pearson_r_vs_published": round(float(np.corrcoef(pred_vals, pub_vals)[0, 1]), 4),
        "go_mae_vs_published": round(float(np.mean(np.abs(pred_vals - pub_vals))), 4),
        "top_go_term": str(go_df.iloc[0]["term"]),
        "top_go_neg_log10_padj": float(go_df.iloc[0]["neg_log10_padj"]),
        "go_cell_junction": float(go_res["cell junction"]["neg_log10_padj"]),
        "go_synapse": float(go_res["synapse"]["neg_log10_padj"]),
        "go_neuron_projection": float(go_res["neuron projection"]["neg_log10_padj"]),
        "go_plasma_memb_cell_proj": float(go_res["plasma membrane bounded cell projection"]["neg_log10_padj"]),
        "go_neurogenesis": float(go_res["neurogenesis"]["neg_log10_padj"]),
        "go_generation_of_neurons": float(go_res["generation of neurons"]["neg_log10_padj"]),
        "go_presynapse": float(go_res["presynapse"]["neg_log10_padj"]),
        "go_neuron_differentiation": float(go_res["neuron differentiation"]["neg_log10_padj"]),
        "go_cell_projection": float(go_res["cell projection"]["neg_log10_padj"]),
        "go_cell_morphogenesis": float(go_res["cell morphogenesis"]["neg_log10_padj"]),
        "go_cell_proj_morphogenesis": float(go_res["cell projection morphogenesis"]["neg_log10_padj"]),
        "go_axon": float(go_res["axon"]["neg_log10_padj"]),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
