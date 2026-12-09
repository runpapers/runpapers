#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
#   "pydeseq2>=0.4,<0.6",
# ]
# ///
"""Reproduce Figure 6F (de-repressed MSN UMAPs, inferred lost MSNs, and conserved marker Venn + Enrichr)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np
import openpyxl
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track2_utils import (
    enrichr_fisher_gmt,
    get_env_paths,
    load_repeat_sizing,
    load_score_gene_sets,
    write_outputs,
)


def _read_s15_sig(xlsx_path: Path, sheet_idx: int, lfc_min: float = 1.0, fdr_max: float = 0.05) -> set[str]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[sheet_idx]]
    it = ws.iter_rows(values_only=True)
    hdr = [str(c) if c is not None else "" for c in next(it)]
    lfc_i = hdr.index("DESeq2_log2FC")
    fdr_i = hdr.index("DESeq2_FDR")
    genes: set[str] = set()
    for row in it:
        if row is None or row[0] is None:
            continue
        try:
            if float(row[lfc_i]) > lfc_min and float(row[fdr_i]) < fdr_max:
                genes.add(str(row[0]))
        except (TypeError, ValueError):
            continue
    wb.close()
    return genes


def _pydeseq2_derep_vs_other(counts_csc, features, meta_df, region_code: str) -> dict[str, int]:
    """Clean-room PyDESeq2 (~ log_tot_z + condition) for De-repressed vs Other HD MSNs."""
    sub_mask = (meta_df["Comparison_group"].astype(str) == f"HD_{region_code}").to_numpy()
    sub_idx = np.flatnonzero(sub_mask)
    sub_meta = meta_df.iloc[sub_idx]
    donors = sorted(sub_meta["donor"].astype(str).unique().tolist())

    pb_cols = []
    pb_meta = []
    for cond_lbl, is_derep in [("other", False), ("derep", True)]:
        for dnr in donors:
            cm = (sub_meta["donor"].astype(str) == dnr).to_numpy() & (
                (sub_meta["Celltype"].astype(str) == "De-repressed MSN").to_numpy() == is_derep
            )
            cidx = sub_idx[cm]
            vec = np.asarray(counts_csc[:, cidx].sum(axis=1)).ravel().astype(np.int64)
            pb_cols.append(vec)
            pb_meta.append({"sample": f"{dnr}_{cond_lbl}", "condition": cond_lbl, "tot_umi": int(vec.sum())})

    pb_mat = np.vstack(pb_cols)  # samples x genes
    keep = (pb_mat >= 10).sum(axis=0) >= 2
    counts_df = pd.DataFrame(pb_mat[:, keep], index=[r["sample"] for r in pb_meta], columns=features[keep])
    md = pd.DataFrame(pb_meta).set_index("sample")
    lt = np.log1p(md["tot_umi"].to_numpy(dtype=np.float64))
    md["log_tot_z"] = (lt - lt.mean()) / (lt.std() + 1e-12)

    dds = DeseqDataSet(counts=counts_df, metadata=md, design="~log_tot_z + condition", n_cpus=4, quiet=True)
    dds.deseq2()
    stat = DeseqStats(dds, contrast=["condition", "derep", "other"], n_cpus=4, quiet=True)
    stat.summary()
    res = stat.results_df
    n_fdr05 = int((res["padj"] < 0.05).sum())
    n_lfc1 = int(((res["padj"] < 0.05) & (res["log2FoldChange"] > 1.0)).sum())
    return {"n_tested": int(len(res)), "n_fdr05": n_fdr05, "n_fdr05_lfc_gt1": n_lfc1}


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    all_obj = load_seurat_v5(data_dir / "GSE327450_Allcells.rds", layers=(), load_umap=False)
    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("counts", "data"), load_umap=True)
    rs = load_repeat_sizing(data_dir / "GSE327439_percell_repeat_sizing.csv.gz")
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")

    all_meta = all_obj["meta"].copy()
    msn_meta = msn_obj["meta"].copy().join(rs[["cag_repeats_mean_exp", "expansion_index"]], how="left")
    msn_umap = msn_obj["umap"]
    features = np.asarray(msn_obj["features"])
    feat_to_idx = {g: i for i, g in enumerate(features)}
    counts_csc = msn_obj["layers"]["counts"]
    data_csc = msn_obj["layers"]["data"]

    # Counts-based HOX_gene_score for 6F(i) UMAP + data-layer HOX_gene_score for 6F(ii) classification (analysis_derepression.R:49)
    hox_idx = np.array([feat_to_idx[g] for g in gene_sets["HOX_gene_score"] if g in feat_to_idx], dtype=np.int64)
    hox_sub = counts_csc[hox_idx, :].tocsc()
    hox_sub.data = np.log1p(hox_sub.data)
    hox_score = np.asarray(hox_sub.mean(axis=0)).ravel()
    hox_data = np.asarray(data_csc[hox_idx, :].mean(axis=0)).ravel()
    msn_meta["HOX_gene_score"] = hox_score
    msn_meta["HOX_gene_score_data"] = hox_data

    # (ii) Pooled classified-nuclei remaining / de-repressed (data-layer HOX > 0.03) / inferred lost MSN composition
    msn_is_derep = msn_meta["Celltype"].astype(str) == "De-repressed MSN"
    derep_barcodes_hox = set(msn_meta.index[hox_data > 0.03])
    all_classified = all_meta[~all_meta["Celltype"].astype(str).isin(["nan", "None", ""])].copy()
    all_classified["is_msn"] = all_classified["Celltype"].astype(str) == "MSN"
    all_classified["is_derep"] = all_classified.index.isin(derep_barcodes_hox) & all_classified["is_msn"]

    comp_rows = []
    for reg_lbl, grp_pn, grp_hd in [("Cd", "PN_Cd", "HD_Cd"), ("NAc", "PN_NAc", "HD_NAc")]:
        pn_sub = all_classified[all_classified["Comparison_group"].astype(str) == grp_pn]
        hd_sub = all_classified[all_classified["Comparison_group"].astype(str) == grp_hd]
        # Primary: pooled classified nuclei per Comparison_group
        pn_msn_prop = float(pn_sub["is_msn"].mean())
        hd_msn_prop = float(hd_sub["is_msn"].mean())
        hd_derep_prop = float(hd_sub["is_derep"].mean())
        pct_derep = 100.0 * hd_derep_prop / pn_msn_prop
        pct_intact = 100.0 * (hd_msn_prop - hd_derep_prop) / pn_msn_prop
        pct_lost = 100.0 * (pn_msn_prop - hd_msn_prop) / pn_msn_prop

        # Companion sensitivity check: equal-weight donor-mean across the n=3 donors per Comparison_group
        pn_msn_dm = float(pn_sub.groupby("donor", observed=True)["is_msn"].mean().mean())
        hd_msn_dm = float(hd_sub.groupby("donor", observed=True)["is_msn"].mean().mean())
        hd_derep_dm = float(hd_sub.groupby("donor", observed=True)["is_derep"].mean().mean())
        pct_derep_dm = 100.0 * hd_derep_dm / pn_msn_dm
        pct_intact_dm = 100.0 * (hd_msn_dm - hd_derep_dm) / pn_msn_dm
        pct_lost_dm = 100.0 * (pn_msn_dm - hd_msn_dm) / pn_msn_dm

        comp_rows.append({
            "region": reg_lbl,
            "pn_msn_prop": pn_msn_prop,
            "hd_msn_prop": hd_msn_prop,
            "hd_derep_prop": hd_derep_prop,
            "pct_intact": pct_intact,
            "pct_derep": pct_derep,
            "pct_lost": pct_lost,
            "pct_intact_donor_mean": pct_intact_dm,
            "pct_derep_donor_mean": pct_derep_dm,
            "pct_lost_donor_mean": pct_lost_dm,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "fig6f_lost_msn.csv", index=False)

    # (iii) Data S15 Venn + Offline Fisher/BH Enrichr from declared GMTs + PyDESeq2 cross-check
    s15_path = data_dir / "1-s2.0-S0092867426009335-mmc16.xlsx"
    cd_sig = _read_s15_sig(s15_path, 1)
    nac_sig = _read_s15_sig(s15_path, 2)
    shared = cd_sig & nac_sig
    cd_only = cd_sig - nac_sig
    nac_only = nac_sig - cd_sig

    enr_hdsig = enrichr_fisher_gmt(shared, data_dir / "HDSigDB_Human_2021.gmt")
    enr_chea = enrichr_fisher_gmt(shared, data_dir / "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X.gmt")
    enr_gomf = enrichr_fisher_gmt(shared, data_dir / "GO_Molecular_Function_2023.gmt")

    prc2_row = enr_hdsig[enr_hdsig["term"].str.contains("27526204", case=False, na=False)].iloc[0]
    suz12_row = enr_chea[enr_chea["term"].str.contains("SUZ12 CHEA", case=False, na=False)].iloc[0]
    gomf_row = enr_gomf[enr_gomf["term"].str.contains("GO:1990837", case=False, na=False)].iloc[0]

    enrich_summary = pd.DataFrame([
        {"library": "GO_Molecular_Function_2023", "label": "Sequence-Specific Double\n-Stranded DNA Binding\n(GO:1990837)",
         "term": gomf_row["term"], "overlap": int(gomf_row["overlap"]), "p_value": float(gomf_row["p_value"]),
         "bh_fdr": float(gomf_row["bh_fdr"]), "neg_log10_fdr": float(gomf_row["neg_log10_fdr"])},
        {"library": "HDSigDB_Human_2021", "label": "PRC2 deficiency up-\nregulated genes at 6mon\n(PMID:27526204)",
         "term": prc2_row["term"], "overlap": int(prc2_row["overlap"]), "p_value": float(prc2_row["p_value"]),
         "bh_fdr": float(prc2_row["bh_fdr"]), "neg_log10_fdr": float(prc2_row["neg_log10_fdr"])},
        {"library": "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X", "label": "SUZ12 CHEA",
         "term": suz12_row["term"], "overlap": int(suz12_row["overlap"]), "p_value": float(suz12_row["p_value"]),
         "bh_fdr": float(suz12_row["bh_fdr"]), "neg_log10_fdr": float(suz12_row["neg_log10_fdr"])},
    ])
    enrich_summary.to_csv(out_dir / "fig6f_enrichr.csv", index=False)

    # Clean-room PyDESeq2 cross-check on raw counts
    pydeseq_cd = _pydeseq2_derep_vs_other(counts_csc, features, msn_meta, "Cd")
    pydeseq_nac = _pydeseq2_derep_vs_other(counts_csc, features, msn_meta, "NAc")

    # Render figure matching fig6f-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(10.0, 7.6), dpi=300, facecolor="white")
    fig.text(0.014, 0.985, "F", fontsize=15.5, fontweight="bold", ha="left", va="top")
    fig.suptitle("Features of de-repressed MSNs across subregions", fontsize=12.5, fontweight="bold", y=0.98)

    gs_top = fig.add_gridspec(1, 3, wspace=0.06, left=0.04, right=0.97, top=0.90, bottom=0.47)
    ax_u1 = fig.add_subplot(gs_top[0, 0])
    ax_u2 = fig.add_subplot(gs_top[0, 1])
    ax_u3 = fig.add_subplot(gs_top[0, 2])

    ax_bar = fig.add_axes([0.09, 0.09, 0.37, 0.25])
    ax_venn = fig.add_axes([0.50, 0.04, 0.48, 0.38])

    # (i) Panel 1: De-repressed MSNs red over grey
    is_dr = msn_is_derep.to_numpy()
    ax_u1.scatter(msn_umap[~is_dr, 0], msn_umap[~is_dr, 1], c="#CCCCCC", s=0.45, alpha=0.65, linewidths=0, rasterized=True)
    ax_u1.scatter(msn_umap[is_dr, 0], msn_umap[is_dr, 1], c="#E61919", s=0.95, alpha=0.9, linewidths=0, rasterized=True)
    ax_u1.set_title("(i) De-repressed MSNs", fontsize=9.8, fontweight="bold", pad=5)
    ax_u1.set_xticks([]); ax_u1.set_yticks([])
    h_dr = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, color="#CCCCCC", label="other MSN"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, color="#E61919", label="de-repressed"),
    ]
    ax_u1.legend(handles=h_dr, loc="lower right", frameon=False, fontsize=8.2, handletextpad=0.25)

    # (i) Panel 2: HOX score (viridis, ordered high on top)
    ord_hox = np.argsort(hox_score)
    vmax_hox = float(np.quantile(hox_score[hox_score > 0], 0.96)) if (hox_score > 0).any() else 0.25
    sc2 = ax_u2.scatter(msn_umap[ord_hox, 0], msn_umap[ord_hox, 1], c=np.clip(hox_score[ord_hox], 0, vmax_hox),
                        cmap="viridis", vmin=0, vmax=vmax_hox, s=0.55, alpha=0.85, linewidths=0, rasterized=True)
    ax_u2.set_title("HOX score", fontsize=9.8, fontweight="bold", style="italic", pad=5)
    ax_u2.set_xticks([]); ax_u2.set_yticks([])
    cax2 = ax_u2.inset_axes([0.82, 0.08, 0.08, 0.22])
    cb2 = fig.colorbar(sc2, cax=cax2)
    cb2.set_ticks([])
    ax_u2.text(0.86, 0.32, "high", transform=ax_u2.transAxes, ha="center", va="bottom", fontsize=7.8)
    ax_u2.text(0.86, 0.06, "low", transform=ax_u2.transAxes, ha="center", va="top", fontsize=7.8)

    # (i) Panel 3: delta CAG (expansion_index) sized & colored bubbles over MSN silhouette
    ax_u3.scatter(msn_umap[:, 0], msn_umap[:, 1], c="#E8E8E8", s=0.35, alpha=0.5, linewidths=0, rasterized=True)
    hd_rs_m = msn_meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"]) & msn_meta["expansion_index"].notna()
    ei_idx = np.flatnonzero(hd_rs_m.to_numpy())
    ei_vals = np.clip(msn_meta["expansion_index"].iloc[ei_idx].to_numpy(dtype=np.float64), 0.0, None)
    ord_ei = np.argsort(ei_vals)
    ei_idx = ei_idx[ord_ei]
    ei_vals = ei_vals[ord_ei]
    cag_cmap = LinearSegmentedColormap.from_list("dcag", ["#2166AC", "#762A83", "#E61919"])
    sizes = 8.0 + 75.0 * np.sqrt(np.clip(ei_vals, 0, 800) / 800.0)
    sc3 = ax_u3.scatter(msn_umap[ei_idx, 0], msn_umap[ei_idx, 1], c=np.clip(ei_vals, 0, 150),
                        cmap=cag_cmap, vmin=0, vmax=150, s=sizes, alpha=0.68,
                        edgecolors="white", linewidths=0.2, rasterized=True)
    ax_u3.set_title(r"$\Delta$CAG", fontsize=9.8, fontweight="bold", pad=5)
    ax_u3.set_xticks([]); ax_u3.set_yticks([])
    # Colorbar & size legend inside bottom-right of panel 3
    cax3 = ax_u3.inset_axes([0.80, 0.06, 0.06, 0.28])
    cb3 = fig.colorbar(sc3, cax=cax3)
    cb3.set_ticks([0, 50, 100, 150])
    cb3.set_ticklabels(["0", "50", "100", ">150"])
    cb3.ax.tick_params(labelsize=7.0, pad=1)
    for lv_i, lv in enumerate([0, 200, 400, 600, 800]):
        yy = 0.29 - lv_i * 0.055
        ss = 8.0 + 75.0 * np.sqrt(lv / 800.0)
        ax_u3.scatter([0.62], [yy], s=ss * 0.7, c="#666666", alpha=0.75, transform=ax_u3.transAxes)
        ax_u3.text(0.66, yy, str(lv), transform=ax_u3.transAxes, va="center", ha="left", fontsize=7.0)

    for ax in (ax_u1, ax_u2, ax_u3):
        ax.margins(0.08)
        for sp in ax.spines.values():
            sp.set_linewidth(0.85)

    # (ii) Horizontal stacked bar chart (Cd top, NAc bottom)
    y_pos = [1, 0]
    labels_y = ["Cd", "NAc"]
    for yi, reg_lbl in zip(y_pos, labels_y):
        r = comp_df[comp_df["region"] == reg_lbl].iloc[0]
        p1, p2, p3 = r["pct_intact"], r["pct_derep"], r["pct_lost"]
        ax_bar.barh(yi, p1, height=0.62, color="#BDBDBD", edgecolor="black", lw=0.9, label="MSN" if yi == 1 else None)
        ax_bar.barh(yi, p2, left=p1, height=0.62, color="#E61919", edgecolor="black", lw=0.9,
                    label="de-repressed MSN" if yi == 1 else None)
        ax_bar.barh(yi, p3, left=p1 + p2, height=0.62, color="#4D4D4D", edgecolor="black", lw=0.9,
                    label="lost MSN" if yi == 1 else None)
    ax_bar.set_yticks([0, 1])
    ax_bar.set_yticklabels(["NAc", "Cd"], fontsize=9)
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xticks([0, 25, 50, 75, 100])
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_title("(ii) Frequency across subregion", fontsize=9.8, fontweight="bold", loc="left", pad=22)
    ax_bar.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False,
                  fontsize=8.0, handlelength=1.2, columnspacing=0.9)

    # (iii) Conserved markers Venn + Enrichr pathway boxes
    ax_venn.set_xlim(0, 10)
    ax_venn.set_ylim(0, 7.6)
    ax_venn.axis("off")
    ax_venn.text(0.0, 7.35, "(iii) Conserved markers across subregion", fontsize=9.8, fontweight="bold", va="top")

    # Vertical overlapping circles for Cd (top) and NAc (bottom)
    cx, cy_top, cy_bot, rad = 2.6, 4.95, 3.35, 1.18
    ax_venn.add_patch(Circle((cx, cy_top), rad, facecolor="#4B7B7C", edgecolor="#222222", lw=0.9, alpha=0.88))
    ax_venn.add_patch(Circle((cx, cy_bot), rad, facecolor="#B37A4C", edgecolor="#222222", lw=0.9, alpha=0.82))
    ax_venn.text(cx, cy_top + 0.35, str(len(cd_only)), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax_venn.text(cx, (cy_top + cy_bot) / 2.0, str(len(shared)), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
    ax_venn.text(cx, cy_bot - 0.35, str(len(nac_only)), ha="center", va="center", color="white", fontsize=10, fontweight="bold")

    # Up-arrows & labels left of Venn
    ax_venn.annotate("", xy=(0.85, 5.75), xytext=(0.85, 4.95), arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0))
    ax_venn.text(0.85, 4.65, "Cd", ha="center", va="top", color="#2B6B6B", fontsize=9.5, fontweight="bold")
    ax_venn.annotate("", xy=(0.85, 3.85), xytext=(0.85, 3.05), arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0))
    ax_venn.text(0.85, 2.75, "NAc", ha="center", va="top", color="#8B4513", fontsize=9.5, fontweight="bold")

    # Representative shared markers below Venn
    ax_venn.annotate("", xy=(cx + 0.35, 4.10), xytext=(2.85, 1.80),
                     arrowprops=dict(arrowstyle="-", color="#222222", lw=0.8, connectionstyle="arc3,rad=0.22"))
    ax_venn.text(2.4, 1.60, "HOXD4/9/10  TWIST1\nHOXC6/8/9/11  ONECUT1\nHOXA3/4  CDKN2A",
                 ha="center", va="top", fontsize=7.8, style="italic", linespacing=1.25)

    # Connecting polygon from overlap to 3 rounded brown pathway boxes
    ax_venn.add_patch(Polygon([[cx + 0.85, 4.35], [4.55, 6.45], [4.55, 2.25], [cx + 0.85, 3.95]],
                              closed=True, facecolor="#E6E6E6", edgecolor="none", zorder=0))

    max_nlp = float(enrich_summary["neg_log10_fdr"].max())
    box_specs = [
        (0, 5.05, 1.50),  # GO:1990837
        (1, 3.35, 1.50),  # PRC2 6mon
        (2, 2.25, 0.90),  # SUZ12 CHEA
    ]
    for row_i, by, bh in box_specs:
        r = enrich_summary.iloc[row_i]
        # Scale bar width gently by -log10(BH FDR) while ensuring full text legibility
        bw = 2.8 + 2.35 * (float(r["neg_log10_fdr"]) / max_nlp)
        ax_venn.add_patch(FancyBboxPatch((4.55, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.22",
                                         facecolor="#9A6634", edgecolor="#3D2612", lw=0.8, zorder=2))
        fdr_str = f"BH={r['bh_fdr']:.2e}"
        txt = f"{r['label']}  [{fdr_str}]" if row_i == 2 else f"{r['label']}\n({fdr_str})"
        ax_venn.text(4.72, by + bh / 2.0, txt, color="white", fontsize=7.3, va="center", ha="left", zorder=3)

    fig.savefig(out_dir / "fig6f.png", dpi=300)
    fig.savefig(out_dir / "fig6f.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "venn_cd_only": int(len(cd_only)),
        "venn_shared": int(len(shared)),
        "venn_nac_only": int(len(nac_only)),
        "enrichr_prc2_6mon_bh_fdr": float(prc2_row["bh_fdr"]),
        "enrichr_prc2_6mon_neglog10_fdr": round(float(prc2_row["neg_log10_fdr"]), 3),
        "enrichr_suz12_chea_bh_fdr": float(suz12_row["bh_fdr"]),
        "enrichr_suz12_chea_neglog10_fdr": round(float(suz12_row["neg_log10_fdr"]), 3),
        "enrichr_go1990837_p_value": float(gomf_row["p_value"]),
        "enrichr_go1990837_bh_fdr": float(gomf_row["bh_fdr"]),
        "cd_remaining_msn_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_intact"].iloc[0]), 2),
        "cd_derepressed_msn_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_derep"].iloc[0]), 2),
        "cd_inferred_lost_msn_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_lost"].iloc[0]), 2),
        "cd_derep_msn_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_derep"].iloc[0]), 2),
        "cd_remaining_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_intact_donor_mean"].iloc[0]), 2),
        "cd_derepressed_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_derep_donor_mean"].iloc[0]), 2),
        "cd_inferred_lost_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "Cd", "pct_lost_donor_mean"].iloc[0]), 2),
        "nac_remaining_msn_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_intact"].iloc[0]), 2),
        "nac_derepressed_msn_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_derep"].iloc[0]), 2),
        "nac_inferred_lost_msn_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_lost"].iloc[0]), 2),
        "nac_derep_msn_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_derep"].iloc[0]), 2),
        "nac_remaining_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_intact_donor_mean"].iloc[0]), 2),
        "nac_derepressed_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_derep_donor_mean"].iloc[0]), 2),
        "nac_inferred_lost_msn_donor_mean_pct": round(float(comp_df.loc[comp_df["region"] == "NAc", "pct_lost_donor_mean"].iloc[0]), 2),
        "pydeseq2_derep_vs_other_cd": pydeseq_cd,
        "pydeseq2_derep_vs_other_nac": pydeseq_nac,
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig6f",
        panel="Figure 6F",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig6f.png", "fig6f.pdf"],
    )


if __name__ == "__main__":
    main()
