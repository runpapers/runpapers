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
"""Reproduce Figure 4D: Inhibitory_Vip isocortex spatial DE volcano and offline GO terms."""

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

PUBLISHED_4D_GO: list[str] = [
    "signaling receptor activator activity",
    "signaling receptor regulator activity",
    "cell junction",
    "synapse",
    "receptor ligand activity",
    "anterograde trans-synaptic signaling",
    "chemical synaptic transmission",
    "trans-synaptic signaling",
    "molecular function regulator activity",
    "synaptic signaling",
]

# All 19 published callout genes (Vip at +2.2503 / 27.154 is clamped onto y=10.0 without a text label)
CALLOUTS_4D: list[tuple[str, float, float, str]] = [
    ("Scg2", 3.6, 10.6, "left"),
    ("Shisa9", 3.6, 9.2, "left"),
    ("Maf", 3.3, 8.3, "left"),
    ("Nfix", 3.7, 7.6, "left"),
    ("Vgf", 3.3, 6.7, "left"),
    ("Pcp4l1", 3.2, 6.0, "left"),
    ("Kcnip1", 2.8, 5.4, "left"),
    ("Kit", 4.1, 4.6, "left"),
    ("Egfr", 3.8, 4.0, "left"),
    ("Tac2", 2.9, 3.5, "left"),
    ("Stac2", 4.4, 2.8, "left"),
    ("Osbpl3", 4.4, 2.2, "left"),
    ("Trp53i11", -3.4, 7.0, "right"),
    ("Fxyd6", -2.5, 5.9, "right"),
    ("Sdc3", -2.1, 4.7, "right"),
    ("Cbx5", -0.6, 4.4, "right"),
    ("St6galnac5", -3.9, 4.2, "right"),
    ("Htr3a", -3.2, 2.9, "right"),
    ("C130073E24Rik", -3.4, 0.35, "center"),
]


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    wt = ad.read_h5ad(data_path(data_dir, "wt_h5ad"), backed="r")
    is_ctx = decode_isocortex_mask(wt.obs["annot"].values, data_path(data_dir, "structure_graph"))
    m = wt.obs["cell_label"].astype(str).values == "Inhibitory_Vip"
    Xsub = wt.layers["logNormCounts"][m]
    de_vip = scanpy_wilcoxon_de(Xsub, is_ctx[m], wt.var_names.astype(str).values, use_scanpy_lfc=True)

    up_mask = (de_vip["pvals_adj"] < 0.05) & (de_vip["logfoldchanges"] > 0.25)
    dn_mask = (de_vip["pvals_adj"] < 0.05) & (de_vip["logfoldchanges"] < -0.25)
    up_genes = de_vip.loc[up_mask, "names"].tolist()

    terms_by_dom, dom_genes = load_offline_go(data_path(data_dir, "go_obo"), data_path(data_dir, "mgi_gaf"))
    go_res = offline_go_enrichment(up_genes, terms_by_dom, dom_genes, max_term_size=3500, method="gscs")

    # Non-circular de novo ranking across ALL mouse GO terms (T < 3500)
    denovo_ranked = sorted(
        [(v["neg_log10_padj"], k) for k, v in go_res.items() if v["passes_lt_max"] and v["p_adj"] < 0.05],
        reverse=True,
    )
    denovo_top15_names = {k for _, k in denovo_ranked[:15]}
    pub_keys = set(PUBLISHED_4D_GO)
    denovo_top15_overlap = len(denovo_top15_names & pub_keys)
    denovo_sig_printed = sum(1 for k in pub_keys if go_res[k]["p_adj"] < 0.05)

    go_df = pd.DataFrame([{"term": t, **go_res[t]} for t in PUBLISHED_4D_GO])

    de_vip.to_csv(out_dir / "fig4d_de.csv", index=False)
    go_df.to_csv(out_dir / "fig4d_go.csv", index=False)

    # Plot Figure 4D: left volcano (y clamped to [0, 10] matching Vip red dot at (+2.2503, 10.0)) + right GO bars
    fig, (ax_v, ax_g) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.35]}, dpi=300)

    x_raw = de_vip["logfoldchanges"].values.astype(float)
    y_raw = -np.log10(np.clip(de_vip["pvals_adj"].values.astype(float), 1e-300, 1.0))
    x_plot = np.clip(x_raw, -7.5, 7.5)
    y_plot = np.clip(y_raw, 0.0, 10.0)
    clamped_mask = y_raw > 10.0

    ns_m = ~(up_mask | dn_mask)
    ax_v.scatter(x_plot[ns_m], y_plot[ns_m], s=7, c="#d8d8d8", alpha=0.8, linewidths=0, zorder=1)
    ax_v.scatter(x_plot[dn_mask], y_plot[dn_mask], s=11, c="#4a60a8", alpha=0.9, linewidths=0, zorder=2)
    ax_v.scatter(x_plot[up_mask], y_plot[up_mask], s=11, c="#e02424", alpha=0.9, linewidths=0, zorder=3)

    ax_v.axvline(-0.25, color="black", linestyle="--", linewidth=1.0, zorder=4)
    ax_v.axvline(0.25, color="black", linestyle="--", linewidth=1.0, zorder=4)
    ax_v.axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=1.0, zorder=4)

    g_idx = {g: i for i, g in enumerate(de_vip["names"].values)}
    callouts_found = 0
    for gene, tx, ty, ha in CALLOUTS_4D:
        if gene in g_idx:
            callouts_found += 1
            i = g_idx[gene]
            ax_v.annotate(
                gene,
                xy=(x_plot[i], y_plot[i]),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=7.4,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.75, "shrinkA": 0, "shrinkB": 2},
                zorder=5,
            )

    ax_v.set_xlim(-7.6, 7.6)
    ax_v.set_ylim(0, 10.95)
    ax_v.set_xticks([-7.5, -5, -2.5, 0, 2.5, 5, 7.5])
    ax_v.set_xticklabels(["<-7.5", "-5", "-2.5", "0", "2.5", "5", ">7.5"], fontsize=8.8, fontweight="bold")
    ax_v.set_yticks([0, 2, 4, 6, 8, 10])
    ax_v.set_yticklabels(["0", "2", "4", "6", "8", "10"], fontsize=8.8, fontweight="bold")
    ax_v.set_xlabel("Log\u2082 Fold Change", fontsize=10, fontweight="bold")
    ax_v.set_ylabel("-Log\u2081\u2080 Adjusted p-value", fontsize=10, fontweight="bold")
    ax_v.set_title("Inhibitory_Vip", fontsize=13.5, fontweight="bold", pad=10)
    ax_v.spines["top"].set_visible(False)
    ax_v.spines["right"].set_visible(False)
    ax_v.spines["left"].set_linewidth(1.5)
    ax_v.spines["bottom"].set_linewidth(1.5)

    # Right panel: 10 GO bars
    y_pos = np.arange(len(go_df))
    ax_g.barh(y_pos, go_df["neg_log10_padj"].values, height=0.62, color="#dc140c", edgecolor="black", linewidth=1.2)
    ax_g.set_yticks(y_pos)
    ax_g.set_yticklabels(go_df["term"].values, fontsize=8.8, fontweight="bold")
    ax_g.set_xlim(0, 4.0)
    ax_g.set_xticks([0, 1, 2, 3, 4])
    ax_g.set_xticklabels(["0", "1", "2", "3", "4"], fontsize=8.8, fontweight="bold")
    ax_g.set_xlabel("-log10 p value", fontsize=9.8, fontweight="bold")
    ax_g.set_title("GO terms", fontsize=13.5, fontweight="bold", pad=10)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.spines["left"].set_linewidth(1.5)
    ax_g.spines["bottom"].set_linewidth(1.5)
    ax_g.tick_params(axis="y", length=5, width=1.4)
    ax_g.tick_params(axis="x", length=5, width=1.4)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(out_dir / "fig4d.png", dpi=300)
    plt.close(fig)

    pub_vals = np.array([3.327, 3.130, 2.983, 2.418, 2.160, 2.074, 2.074, 2.049, 2.025, 1.902])
    pred_vals = go_df["neg_log10_padj"].values
    vip_row = de_vip.loc[de_vip["names"] == "Vip"].iloc[0]
    metrics = {
        "recipe": "fig4d",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_genes_tested": int(len(de_vip)),
        "n_vip_cells": int(m.sum()),
        "n_vip_isocortex": int(is_ctx[m].sum()),
        "n_vip_non_isocortex": int((~is_ctx[m]).sum()),
        "n_vip_degs": int(up_mask.sum() + dn_mask.sum()),
        "n_vip_up": int(up_mask.sum()),
        "n_vip_down": int(dn_mask.sum()),
        "n_callouts_found": callouts_found,
        "vip_log2fc": round(float(vip_row["logfoldchanges"]), 4),
        "vip_neg_log10_padj": round(float(-np.log10(max(float(vip_row["pvals_adj"]), 1e-300))), 3),
        "n_clamped_at_10": int(clamped_mask.sum()),
        "clamped_genes_at_10": de_vip.loc[clamped_mask, "names"].astype(str).tolist(),
        "go_release": "2026-03-25",
        "go_method": "offline_gscs_400sim",
        "denovo_top15_overlap_with_printed": int(denovo_top15_overlap),
        "denovo_printed_terms_passing_padj_0p05": int(denovo_sig_printed),
        "n_go_terms_significant": int((go_df["p_adj"] < 0.05).sum()),
        "n_go_terms_lt2000": int(go_df["passes_lt2000"].sum()),
        "n_go_terms_lt3500": int(go_df["passes_lt_max"].sum()),
        "go_mae_vs_published": round(float(np.mean(np.abs(pred_vals - pub_vals))), 4),
        "top_go_term": str(go_df.iloc[0]["term"]),
        "top_go_neg_log10_padj": float(go_df.iloc[0]["neg_log10_padj"]),
        "go_signaling_receptor_activator": float(go_res["signaling receptor activator activity"]["neg_log10_padj"]),
        "go_signaling_receptor_regulator": float(go_res["signaling receptor regulator activity"]["neg_log10_padj"]),
        "go_cell_junction": float(go_res["cell junction"]["neg_log10_padj"]),
        "go_synapse": float(go_res["synapse"]["neg_log10_padj"]),
        "go_receptor_ligand": float(go_res["receptor ligand activity"]["neg_log10_padj"]),
        "go_anterograde_trans_synaptic": float(go_res["anterograde trans-synaptic signaling"]["neg_log10_padj"]),
        "go_chemical_synaptic_transmission": float(go_res["chemical synaptic transmission"]["neg_log10_padj"]),
        "go_trans_synaptic_signaling": float(go_res["trans-synaptic signaling"]["neg_log10_padj"]),
        "go_molecular_function_regulator": float(go_res["molecular function regulator activity"]["neg_log10_padj"]),
        "go_synaptic_signaling": float(go_res["synaptic signaling"]["neg_log10_padj"]),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
