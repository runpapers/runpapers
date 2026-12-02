# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.1,<3",
#   "scipy>=1.11",
# ]
# ///
"""Figure 7J: Percentile rank ranges of known triple TF combinations redrawn from published Table S6C-S6D alongside a separate companion panel showing stratified Cao S3 Loom CelliD recomputation."""

from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _comb_pred import (
    build_s6_cluster_profiles,
    compute_s6_level_ranges,
    hgt_score,
    load_cao2020_signatures_and_spec_tfs,
    load_table_s6_clusters,
    load_table_s6_scores,
    load_tf_atlas_differentiated,
    score_triple_combinations,
)

KNOWN_TRIPLES = [
    ("Hepatoblasts", "hepatoblasts", ("HNF4A", "HNF1A", "FOXA1")),
    ("Hepatoblasts", "hepatoblasts", ("HNF4A", "HNF1A", "FOXA2")),
    ("ENS neurons", "ENS neurons", ("POU3F2", "ASCL1", "NEUROD1")),
    ("Excitatory neurons", "Excitatory neurons", ("ASCL1", "NR4A2", "LMX1A")),
    ("Cardiomyocytes", "Cardiomyocytes", ("ESRRG", "MESP1", "GATA4")),
    ("Cardiomyocytes", "Cardiomyocytes", ("ESRRG", "MESP1", "TBX5")),
    ("Hepatoblasts", "hepatoblasts", ("GATA4", "HNF1A", "FOXA1")),
    ("Hepatoblasts", "hepatoblasts", ("GATA4", "HNF1A", "FOXA2")),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    target_cts = ["Hepatoblasts", "ENS neurons", "Excitatory neurons", "Cardiomyocytes"]
    orf_to_cl, cl_to_genes, _, g2cl, n_orfs, n_cl = load_table_s6_clusters(data_dir, "Table S6C")
    s6d_scores = load_table_s6_scores(data_dir, "Table S6D", target_cts)
    n_total_triples = n_cl * (n_cl - 1) * (n_cl - 2) // 6  # 562,475

    # Independent de novo S3 Loom CelliD scoring on exact Table S6C clusters (for cross-validation & below-99% triples)
    means_X, _, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof_s6c, cl_genes_list = build_s6_cluster_profiles(means_X, cnts, tfs, orf_to_cl, n_clusters=n_cl)
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, _, sig_sizes = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )
    triples, overlaps_s3, tie_expr_s3, has_spec_s3 = score_triple_combinations(
        cl_prof_s6c, cl_genes_list, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    # Index triples for fast lookup
    tr_to_idx = {(int(a) + 1, int(b) + 1, int(c) + 1): idx for idx, (a, b, c) in enumerate(triples)}

    s6d_level_map: dict[str, dict[float, dict[str, float | int]]] = {}
    s6d_tr_map: dict[str, dict[tuple[int, int, int], float]] = {}
    s3_spearman: dict[str, float] = {}
    for j, ct in enumerate(target_cts):
        lvs = compute_s6_level_ranges(s6d_scores[ct], n_total_combos=n_total_triples)
        s6d_level_map[ct] = {round(float(lv["score"]), 6): lv for lv in lvs}
        s6d_tr_map[ct] = {(p[0], p[1], p[2]): sc for p, sc in s6d_scores[ct]}
        p_vals, d_vals = [], []
        for tr, psc in s6d_scores[ct]:
            if tr in tr_to_idx:
                p_vals.append(psc)
                d_vals.append(int(overlaps_s3[tr_to_idx[tr], j]))
        rho, _ = spearmanr(p_vals, d_vals)
        s3_spearman[ct] = float(rho) if np.isfinite(rho) else 0.0

    n_univ = len(hvgs)
    rows = []
    for ct, ct_disp, (g1, g2, g3) in KNOWN_TRIPLES:
        j = target_cts.index(ct)
        cands: set[tuple[int, int, int]] = set()
        for c1 in g2cl.get(g1, ()):
            for c2 in g2cl.get(g2, ()):
                for c3 in g2cl.get(g3, ()):
                    s = tuple(sorted((c1, c2, c3)))
                    if len(set(s)) == 3:
                        cands.add(s)

        # First search exact Table S6D (top 1% = 5,624 triples)
        best_s6d = None
        for tr in sorted(cands):
            if tr in s6d_tr_map[ct]:
                sc = s6d_tr_map[ct][tr]
                if best_s6d is None or sc > best_s6d[1]:
                    best_s6d = (tr, sc)

        # Independent de novo S3 Loom CelliD score on exact Table S6C clusters
        mask_f = has_spec_s3[:, j]
        ov_f = overlaps_s3[mask_f, j]
        n_sig = len(sigs[ct])
        best_denovo = None
        for tr in sorted(cands):
            idx_r = tr_to_idx[tr]
            k = int(overlaps_s3[idx_r, j])
            te = float(tie_expr_s3[idx_r, j])
            if best_denovo is None or (k, te) > (best_denovo[1], best_denovo[2]):
                best_denovo = (
                    tr,
                    k,
                    te,
                    hgt_score(k, n_univ, n_sig, 200),
                    float(100.0 * (ov_f < k).mean()),
                    float(100.0 * (ov_f <= k).mean()),
                )

        if best_s6d is not None:
            tr, sc = best_s6d
            lv = s6d_level_map[ct][round(sc, 6)]
            rows.append(
                {
                    "cell_type": ct,
                    "cell_type_label": ct_disp,
                    "triple_label": f"{g1}-{g2}-{g3}",
                    "source": "Table_S6D",
                    "in_table_s6d_top1pct": True,
                    "cluster_a": tr[0],
                    "cluster_b": tr[1],
                    "cluster_c": tr[2],
                    "signature_score": float(sc),
                    "percentile_lo": float(lv["percentile_lo"]),
                    "percentile_hi": float(lv["percentile_hi"]),
                    "denovo_s3_score": float(best_denovo[3]),
                    "denovo_s3_pct_lo": float(best_denovo[4]),
                    "denovo_s3_pct_hi": float(best_denovo[5]),
                }
            )
        else:
            tr = best_denovo[0]
            rows.append(
                {
                    "cell_type": ct,
                    "cell_type_label": ct_disp,
                    "triple_label": f"{g1}-{g2}-{g3}",
                    "source": "Cao_S3_Loom_below_S6D_top1pct",
                    "in_table_s6d_top1pct": False,
                    "cluster_a": tr[0],
                    "cluster_b": tr[1],
                    "cluster_c": tr[2],
                    "signature_score": float(best_denovo[3]),
                    "percentile_lo": float(best_denovo[4]),
                    "percentile_hi": float(best_denovo[5]),
                    "denovo_s3_score": float(best_denovo[3]),
                    "denovo_s3_pct_lo": float(best_denovo[4]),
                    "denovo_s3_pct_hi": float(best_denovo[5]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig7j_known_triple_ranks.csv", index=False)

    # Render Figure 7J with two clean separate axes (no mixing of Table S6D and Cao S3 Loom scales):
    # Left panel: published Table S6D top-1% scores (x=0..3, y=80..100)
    # Right panel: our stratified Cao S3 Loom CelliD recomputation across all 8 known triples (y=0..100)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.2,
            "axes.linewidth": 1.0,
        }
    )
    fig = plt.figure(figsize=(9.6, 4.45), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], left=0.07, right=0.84, top=0.85, bottom=0.14, wspace=0.62)
    ax_pub = fig.add_subplot(gs[0, 0])
    ax_s3 = fig.add_subplot(gs[0, 1])

    bar_s6d = "#4c8cb8"
    bar_s3 = "#5b7fa6"
    cap_pub = 0.045

    # --- Left panel: published Table S6D top-1% known triples ---
    pub_grouped: dict[tuple[str, float], list[dict]] = {}
    below_s6d: list[dict] = []
    for rec in rows:
        if rec["in_table_s6d_top1pct"]:
            key = (rec["cell_type"], round(rec["signature_score"], 4))
            pub_grouped.setdefault(key, []).append(rec)
        else:
            below_s6d.append(rec)

    for (_, _), grp in sorted(pub_grouped.items(), key=lambda kv: -kv[0][1]):
        x_val = float(grp[0]["signature_score"])
        y_lo = float(grp[0]["percentile_lo"])
        y_hi = float(grp[0]["percentile_hi"])
        ax_pub.plot([x_val, x_val], [y_lo, y_hi], color=bar_s6d, lw=1.6, zorder=3)
        ax_pub.plot([x_val - cap_pub, x_val + cap_pub], [y_lo, y_lo], color=bar_s6d, lw=1.4, zorder=3)
        ax_pub.plot([x_val - cap_pub, x_val + cap_pub], [y_hi, y_hi], color=bar_s6d, lw=1.4, zorder=3)

        ct_lbl = grp[0]["cell_type_label"]
        t_lines = [r["triple_label"] for r in grp]
        if x_val > 2.4:
            x_txt, y_txt = x_val + 0.09, y_hi
            ax_pub.text(x_txt, y_txt, ct_lbl, ha="left", va="top", fontsize=8.4, color="black", clip_on=False)
            for ti, tl in enumerate(t_lines):
                ax_pub.text(
                    x_txt, y_txt - 1.15 * (ti + 1), tl, ha="left", va="top", fontsize=8.2, fontstyle="italic", color="black", clip_on=False
                )
        else:
            x_txt, y_txt = 0.16, 99.2
            ax_pub.plot([1.15, x_val - 0.06], [y_txt, 0.5 * (y_lo + y_hi)], color="black", lw=0.75)
            ax_pub.text(x_txt, y_txt, ct_lbl, ha="left", va="center", fontsize=8.4, color="black", clip_on=False)
            for ti, tl in enumerate(t_lines):
                ax_pub.text(
                    x_txt, y_txt - 1.15 * (ti + 1), tl, ha="left", va="center", fontsize=8.1, fontstyle="italic", color="black", clip_on=False
                )

    if below_s6d:
        ax_pub.text(
            0.14,
            90.2,
            "Not exported in Table S6D top 1%\n(see right panel for Cao S3 Loom):",
            ha="left",
            va="top",
            fontsize=7.5,
            color="#555555",
        )
        y_cur = 87.3
        seen_ct: list[tuple[str, list[str]]] = []
        for r in below_s6d:
            if seen_ct and seen_ct[-1][0] == r["cell_type_label"]:
                seen_ct[-1][1].append(r["triple_label"])
            else:
                seen_ct.append((r["cell_type_label"], [r["triple_label"]]))
        for ct_l, lbls in seen_ct:
            ax_pub.text(
                0.14,
                y_cur,
                f"{ct_l}: {', '.join(lbls)}",
                ha="left",
                va="top",
                fontsize=7.0,
                fontstyle="italic",
                color="#555555",
                clip_on=False,
            )
            y_cur -= 1.85

    ax_pub.set_xlim(0.0, 3.0)
    ax_pub.set_xticks([0, 1, 2, 3])
    ax_pub.set_ylim(80.0, 100.3)
    ax_pub.set_yticks([80, 85, 90, 95, 100])
    ax_pub.set_xlabel("cell type gene signature score (Table S6D)", fontsize=8.8)
    ax_pub.set_ylabel("percentile rank", fontsize=9.2)
    ax_pub.set_title("known triple TF", fontsize=10.0, pad=16)
    ax_pub.text(
        0.5,
        1.015,
        "Redrawn from published Table S6D scores",
        transform=ax_pub.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#444444",
    )
    ax_pub.spines["top"].set_visible(False)
    ax_pub.spines["right"].set_visible(False)

    # --- Right panel: stratified Cao S3 Loom CelliD recomputation across all 8 triples ---
    s3_grouped: dict[tuple[str, float], list[dict]] = {}
    for rec in rows:
        key = (rec["cell_type"], round(rec["denovo_s3_score"], 4))
        s3_grouped.setdefault(key, []).append(rec)

    s3_groups_sorted = sorted(s3_grouped.items(), key=lambda kv: (-kv[1][0]["denovo_s3_pct_hi"], -kv[0][1]))
    cap_s3 = 0.042
    # Clean disjoint vertical anchor bands on y=0..100 for the 6 distinct recomputed bars
    s3_y_bands = [99.5, 84.0, 69.5, 55.5, 40.5, 15.0]
    for gi, ((ct, _), grp) in enumerate(s3_groups_sorted):
        x_val = float(grp[0]["denovo_s3_score"])
        y_lo = float(grp[0]["denovo_s3_pct_lo"])
        y_hi = float(grp[0]["denovo_s3_pct_hi"])
        ax_s3.plot([x_val, x_val], [y_lo, y_hi], color=bar_s3, lw=1.6, zorder=3)
        ax_s3.plot([x_val - cap_s3, x_val + cap_s3], [y_lo, y_lo], color=bar_s3, lw=1.4, zorder=3)
        ax_s3.plot([x_val - cap_s3, x_val + cap_s3], [y_hi, y_hi], color=bar_s3, lw=1.4, zorder=3)

        ct_lbl = grp[0]["cell_type_label"]
        t_lines = [r["triple_label"] for r in grp]
        y_band = s3_y_bands[gi] if gi < len(s3_y_bands) else max(8.0, 0.5 * (y_lo + y_hi))
        x_txt = x_val + 0.14 if x_val >= 1.4 else max(x_val + 0.24, 0.68)
        y_bar_anchor = y_hi if gi == 0 else (y_lo if gi in (2, 3, 5) else 0.5 * (y_lo + y_hi))
        if abs(y_band - y_bar_anchor) > 4.0 or (x_txt - x_val) > 0.20:
            ax_s3.plot([x_val + 0.05, x_txt - 0.04], [y_bar_anchor, y_band - 2.0], color="#666666", lw=0.65)
        ax_s3.text(x_txt, y_band, ct_lbl, ha="left", va="top", fontsize=8.0, color="#222222", clip_on=False)
        for ti, tl in enumerate(t_lines):
            ax_s3.text(
                x_txt,
                y_band - 5.2 * (ti + 1),
                tl,
                ha="left",
                va="top",
                fontsize=7.6,
                fontstyle="italic",
                color="#222222",
                clip_on=False,
            )

    ax_s3.set_xlim(0.0, 2.7)
    ax_s3.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_s3.set_ylim(0.0, 103.0)
    ax_s3.set_yticks([0, 20, 40, 60, 80, 100])
    ax_s3.set_xlabel("cell type gene signature score (Cao S3 Loom)", fontsize=8.8)
    ax_s3.set_ylabel("percentile rank (Cao S3 Loom)", fontsize=9.2)
    ax_s3.set_title("Cao S3 Loom recomputation", fontsize=10.0, pad=16)
    ax_s3.text(
        0.5,
        1.015,
        "Stratified CelliD RunMCA on Table S6C clusters",
        transform=ax_s3.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#444444",
    )
    ax_s3.spines["top"].set_visible(False)
    ax_s3.spines["right"].set_visible(False)

    fig.savefig(out_dir / "fig7j.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7j.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    by_tr = {r["triple_label"]: r for r in rows}
    metrics = {
        "n_tf_orfs_clustered": int(n_orfs),
        "n_triple_clusters": int(n_cl),
        "n_total_triple_combos": int(n_total_triples),
        "n_known_triples_evaluated": int(len(rows)),
        "table_s6d_n_known_triples_in_top1pct": int(sum(1 for r in rows if r["in_table_s6d_top1pct"])),
        "table_s6d_hepatoblasts_hnf4a_hnf1a_foxa1_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA1"]["percentile_hi"]),
        "table_s6d_hepatoblasts_hnf4a_hnf1a_foxa2_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA2"]["percentile_hi"]),
        "table_s6d_ens_neurons_pou3f2_ascl1_neurod1_pct_hi": float(by_tr["POU3F2-ASCL1-NEUROD1"]["percentile_hi"]),
        "hepatoblasts_hnf4a_hnf1a_foxa1_s3_pct_lo": float(by_tr["HNF4A-HNF1A-FOXA1"]["denovo_s3_pct_lo"]),
        "hepatoblasts_hnf4a_hnf1a_foxa1_s3_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA1"]["denovo_s3_pct_hi"]),
        "hepatoblasts_hnf4a_hnf1a_foxa2_s3_pct_lo": float(by_tr["HNF4A-HNF1A-FOXA2"]["denovo_s3_pct_lo"]),
        "hepatoblasts_hnf4a_hnf1a_foxa2_s3_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA2"]["denovo_s3_pct_hi"]),
        "ens_neurons_pou3f2_ascl1_neurod1_s3_pct_lo": float(by_tr["POU3F2-ASCL1-NEUROD1"]["denovo_s3_pct_lo"]),
        "ens_neurons_pou3f2_ascl1_neurod1_s3_pct_hi": float(by_tr["POU3F2-ASCL1-NEUROD1"]["denovo_s3_pct_hi"]),
        "excitatory_ascl1_nr4a2_lmx1a_s3_pct_lo": float(by_tr["ASCL1-NR4A2-LMX1A"]["denovo_s3_pct_lo"]),
        "excitatory_ascl1_nr4a2_lmx1a_s3_pct_hi": float(by_tr["ASCL1-NR4A2-LMX1A"]["denovo_s3_pct_hi"]),
        "cardiomyocytes_esrrg_mesp1_gata4_s3_pct_lo": float(by_tr["ESRRG-MESP1-GATA4"]["denovo_s3_pct_lo"]),
        "cardiomyocytes_esrrg_mesp1_gata4_s3_pct_hi": float(by_tr["ESRRG-MESP1-GATA4"]["denovo_s3_pct_hi"]),
        "cardiomyocytes_esrrg_mesp1_tbx5_s3_pct_lo": float(by_tr["ESRRG-MESP1-TBX5"]["denovo_s3_pct_lo"]),
        "cardiomyocytes_esrrg_mesp1_tbx5_s3_pct_hi": float(by_tr["ESRRG-MESP1-TBX5"]["denovo_s3_pct_hi"]),
        "hepatoblasts_gata4_hnf1a_foxa1_s3_pct_lo": float(by_tr["GATA4-HNF1A-FOXA1"]["denovo_s3_pct_lo"]),
        "hepatoblasts_gata4_hnf1a_foxa1_s3_pct_hi": float(by_tr["GATA4-HNF1A-FOXA1"]["denovo_s3_pct_hi"]),
        "hepatoblasts_gata4_hnf1a_foxa2_s3_pct_lo": float(by_tr["GATA4-HNF1A-FOXA2"]["denovo_s3_pct_lo"]),
        "hepatoblasts_gata4_hnf1a_foxa2_s3_pct_hi": float(by_tr["GATA4-HNF1A-FOXA2"]["denovo_s3_pct_hi"]),
        "hepatoblasts_s3_loom_spearman_vs_s6d": float(s3_spearman["Hepatoblasts"]),
        "ens_neurons_s3_loom_spearman_vs_s6d": float(s3_spearman["ENS neurons"]),
        "excitatory_s3_loom_spearman_vs_s6d": float(s3_spearman["Excitatory neurons"]),
        "cardiomyocytes_s3_loom_spearman_vs_s6d": float(s3_spearman["Cardiomyocytes"]),
        "cellid_s3_loom_sig_sizes_in_hvg": sig_sizes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
