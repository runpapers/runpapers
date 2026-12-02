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
"""Figure 7D: Percentile rank ranges of known double TF combinations redrawn from published Table S6A-S6B alongside stratified Cao S3 Loom CelliD recomputation."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _comb_pred import (
    build_s6_cluster_profiles,
    compute_s6_level_ranges,
    double_s3_spearman_vs_s6b,
    hgt_score,
    load_cao2020_signatures_and_spec_tfs,
    load_table_s6_clusters,
    load_table_s6_scores,
    load_tf_atlas_differentiated,
    score_double_combinations,
)

KNOWN_DOUBLES = [
    ("Hepatoblasts", "hepatoblasts", "HNF4A", "FOXA1"),
    ("Hepatoblasts", "hepatoblasts", "HNF4A", "FOXA2"),
    ("Hepatoblasts", "hepatoblasts", "HNF1A", "FOXA2"),
    ("Astrocytes", "Astrocytes", "SOX9", "NFIB"),
    ("Astrocytes", "Astrocytes", "SOX9", "NFIA"),
    ("Inhibitory neurons", "Inhibitory neurons", "ASCL1", "DLX2"),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    target_cts = ["Hepatoblasts", "Astrocytes", "Inhibitory neurons"]
    orf_to_cl, cl_to_genes, _, g2cl, n_orfs, n_cl = load_table_s6_clusters(data_dir, "Table S6A")
    s6b_scores = load_table_s6_scores(data_dir, "Table S6B", target_cts)
    n_total_pairs = n_cl * (n_cl - 1) // 2  # 66,430

    # Independent de novo S3 Loom CelliD cross-validation on exact Table S6A clusters
    means_X, _, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof_s6a, cl_genes_list = build_s6_cluster_profiles(means_X, cnts, tfs, orf_to_cl, n_clusters=n_cl)
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, _, sig_sizes = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )
    _, _, overlaps_s3, tie_expr_s3, has_spec_s3 = score_double_combinations(
        cl_prof_s6a, cl_genes_list, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    # Precompute Table S6B level lookup and Spearman cross-validation per cell type
    s6b_level_map: dict[str, dict[float, dict[str, float | int]]] = {}
    s6b_pair_map: dict[str, dict[tuple[int, int], float]] = {}
    s3_spearman: dict[str, float] = {}
    for j, ct in enumerate(target_cts):
        lvs = compute_s6_level_ranges(s6b_scores[ct], n_total_combos=n_total_pairs)
        s6b_level_map[ct] = {round(float(lv["score"]), 6): lv for lv in lvs}
        s6b_pair_map[ct] = {(p[0], p[1]): sc for p, sc in s6b_scores[ct]}
        s3_spearman[ct] = double_s3_spearman_vs_s6b(s6b_scores[ct], overlaps_s3[:, j], n_cl)

    n_univ = len(hvgs)
    rows = []
    for ct, ct_disp, g1, g2 in KNOWN_DOUBLES:
        j = target_cts.index(ct)
        # First search exact Table S6B (top 10% = 6,643 pairs)
        best_s6b = None
        for c1 in g2cl.get(g1, ()):
            for c2 in g2cl.get(g2, ()):
                if c1 == c2:
                    continue
                pair = (c1, c2) if c1 < c2 else (c2, c1)
                if pair in s6b_pair_map[ct]:
                    sc = s6b_pair_map[ct][pair]
                    if best_s6b is None or sc > best_s6b[1]:
                        best_s6b = (pair, sc)

        # Also compute independent de novo S3 Loom CelliD score on the exact Table S6A clusters
        ov_s3_col = overlaps_s3[:, j]
        mask_f = has_spec_s3[:, j]
        ov_f = ov_s3_col[mask_f]
        n_sig = len(sigs[ct])
        best_denovo = None
        for c1 in g2cl.get(g1, ()):
            for c2 in g2cl.get(g2, ()):
                if c1 == c2:
                    continue
                a, b = (c1 - 1, c2 - 1) if c1 < c2 else (c2 - 1, c1 - 1)
                pidx = a * n_cl - a * (a + 1) // 2 + (b - a - 1)
                k = int(ov_s3_col[pidx])
                te = float(tie_expr_s3[pidx, j])
                if best_denovo is None or (k, te) > (best_denovo[2], best_denovo[3]):
                    best_denovo = (
                        a + 1,
                        b + 1,
                        k,
                        te,
                        hgt_score(k, n_univ, n_sig, 200),
                        float(100.0 * (ov_f < k).mean()),
                        float(100.0 * (ov_f <= k).mean()),
                    )

        if best_s6b is not None:
            pair, sc = best_s6b
            lv = s6b_level_map[ct][round(sc, 6)]
            p_lo = float(lv["percentile_lo"])
            p_hi = float(lv["percentile_hi"])
            # Note if this is the lowest level in Table S6B (truncated at top-10% boundary = 90.0%)
            min_sc_s6b = min(s6b_level_map[ct].keys())
            is_trunc = abs(round(sc, 6) - min_sc_s6b) < 1e-5 and p_lo <= 90.01
            rows.append(
                {
                    "cell_type": ct,
                    "cell_type_label": ct_disp,
                    "tf1": g1,
                    "tf2": g2,
                    "pair_label": f"{g1}-{g2}",
                    "source": "Table_S6B_truncated_lo" if is_trunc else "Table_S6B",
                    "in_table_s6b_top10pct": True,
                    "cluster_a": pair[0],
                    "cluster_b": pair[1],
                    "signature_score": float(sc),
                    "percentile_lo": p_lo,
                    "percentile_hi": p_hi,
                    "denovo_s3_score": float(best_denovo[4]),
                    "denovo_s3_pct_lo": float(best_denovo[5]),
                    "denovo_s3_pct_hi": float(best_denovo[6]),
                }
            )
        else:
            # Below Table S6B top-10% export cutoff (e.g., Inhibitory neurons ASCL1-DLX2)
            rows.append(
                {
                    "cell_type": ct,
                    "cell_type_label": ct_disp,
                    "tf1": g1,
                    "tf2": g2,
                    "pair_label": f"{g1}-{g2}",
                    "source": "Cao_S3_Loom_below_S6B_top10pct",
                    "in_table_s6b_top10pct": False,
                    "cluster_a": int(best_denovo[0]),
                    "cluster_b": int(best_denovo[1]),
                    "signature_score": float(best_denovo[4]),
                    "percentile_lo": float(best_denovo[5]),
                    "percentile_hi": float(best_denovo[6]),
                    "denovo_s3_score": float(best_denovo[4]),
                    "denovo_s3_pct_lo": float(best_denovo[5]),
                    "denovo_s3_pct_hi": float(best_denovo[6]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig7d_known_double_ranks.csv", index=False)

    # Render Figure 7D matching published axes (x = 0..3, y = 80..100) and typography
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(4.1, 4.3), dpi=300)
    bar_color = "#4c8cb8"
    cap = 0.042

    # Group pairs sharing identical (cell_type, score) such as HNF4A-FOXA1 / HNF4A-FOXA2
    grouped: dict[tuple[str, float], list[dict]] = {}
    for rec in rows:
        if rec["in_table_s6b_top10pct"]:
            key = (rec["cell_type"], round(rec["signature_score"], 4))
            grouped.setdefault(key, []).append(rec)

    for (ct, _), grp in sorted(grouped.items(), key=lambda kv: kv[0][1]):
        x_val = float(grp[0]["signature_score"])
        y_lo = float(grp[0]["percentile_lo"])
        y_hi = float(grp[0]["percentile_hi"])
        is_trunc = grp[0]["source"] == "Table_S6B_truncated_lo"
        ax.plot([x_val, x_val], [y_lo, y_hi], color=bar_color, lw=1.5, zorder=3)
        ax.plot([x_val - cap, x_val + cap], [y_hi, y_hi], color=bar_color, lw=1.4, zorder=3)
        if is_trunc:
            # Show clean dashed continuation tail down to 87.3% boundary? No — end at exact S6B 90% floor with arrow!
            ax.plot([x_val - cap, x_val + cap], [y_lo, y_lo], color=bar_color, lw=1.1, linestyle=":", zorder=3)
            ax.annotate(
                "",
                xy=(x_val, y_lo - 1.2),
                xytext=(x_val, y_lo),
                arrowprops={"arrowstyle": "->", "color": bar_color, "lw": 1.1},
            )
        else:
            ax.plot([x_val - cap, x_val + cap], [y_lo, y_lo], color=bar_color, lw=1.4, zorder=3)

        ct_lbl = grp[0]["cell_type_label"]
        pair_lines = [r["pair_label"] for r in grp]
        # Place non-overlapping two-style labels (regular cell type, italic TF pairs) right next to each bar
        x_txt = x_val + 0.09
        if x_val > 2.0:
            # Top-right hepatoblasts HNF4A-FOXA1/2
            y_anchor, va_align = y_hi, "top"
        elif ct == "Hepatoblasts":
            # HNF1A-FOXA2 anchored near top of bar so it clears Astrocytes SOX9-NFIB below
            y_anchor, va_align = y_hi + 0.45, "center"
        elif x_val > 1.2:
            # Astrocytes SOX9-NFIB anchored slightly below center so it clears HNF1A-FOXA2 above
            y_anchor, va_align = 0.5 * (y_lo + y_hi) + 0.2, "center"
        else:
            # Astrocytes SOX9-NFIA anchored cleanly in lower range
            y_anchor, va_align = 0.5 * (y_lo + y_hi) + 0.25, "center"
        ax.text(x_txt, y_anchor, ct_lbl, ha="left", va=va_align, fontsize=8.8, color="black", clip_on=False)
        for pi, plbl in enumerate(pair_lines):
            ax.text(
                x_txt,
                y_anchor - 1.15 * (pi + 1),
                plbl,
                ha="left",
                va=va_align,
                fontsize=8.8,
                fontstyle="italic",
                color="black",
                clip_on=False,
            )

    # Transparently annotate any known pair below Table S6B's top-10% export cutoff
    below = [r for r in rows if not r["in_table_s6b_top10pct"]]
    for bi, rec in enumerate(below):
        ax.text(
            0.22,
            84.2 - 3.0 * bi,
            f"{rec['cell_type_label']}",
            ha="left",
            va="center",
            fontsize=8.6,
            color="#555555",
        )
        ax.text(
            0.22,
            83.0 - 3.0 * bi,
            f"{rec['pair_label']} (below Table S6B top-10% cutoff;\nS3 Loom CV: {rec['denovo_s3_pct_lo']:.1f}-{rec['denovo_s3_pct_hi']:.1f}%)",
            ha="left",
            va="top",
            fontsize=7.6,
            fontstyle="italic",
            color="#555555",
        )

    ax.set_xlim(0.0, 3.0)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(80.0, 100.3)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_xlabel("cell type gene signature score", fontsize=9.8)
    ax.set_ylabel("percentile rank", fontsize=9.8)
    ax.set_title("known double TF", fontsize=10.2, pad=16)
    ax.text(
        0.5,
        1.015,
        "Redrawn from published Table S6B scores",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#444444",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    by_pair = {r["pair_label"]: r for r in rows}
    metrics = {
        "n_tf_orfs_clustered": int(n_orfs),
        "n_double_clusters": int(n_cl),
        "n_total_double_pairs": int(n_total_pairs),
        "n_known_doubles_evaluated": int(len(rows)),
        "table_s6b_n_known_doubles_in_top10pct": int(sum(1 for r in rows if r["in_table_s6b_top10pct"])),
        "table_s6b_hepatoblasts_hnf4a_foxa1_pct_hi": float(by_pair["HNF4A-FOXA1"]["percentile_hi"]),
        "table_s6b_hepatoblasts_hnf4a_foxa2_pct_hi": float(by_pair["HNF4A-FOXA2"]["percentile_hi"]),
        "table_s6b_hepatoblasts_hnf1a_foxa2_pct_hi": float(by_pair["HNF1A-FOXA2"]["percentile_hi"]),
        "table_s6b_astrocytes_sox9_nfib_pct_lo": float(by_pair["SOX9-NFIB"]["percentile_lo"]),
        "table_s6b_astrocytes_sox9_nfib_pct_hi": float(by_pair["SOX9-NFIB"]["percentile_hi"]),
        "table_s6b_astrocytes_sox9_nfia_pct_lo": float(by_pair["SOX9-NFIA"]["percentile_lo"]),
        "table_s6b_astrocytes_sox9_nfia_pct_hi": float(by_pair["SOX9-NFIA"]["percentile_hi"]),
        "hepatoblasts_hnf4a_foxa1_s3_pct_lo": float(by_pair["HNF4A-FOXA1"]["denovo_s3_pct_lo"]),
        "hepatoblasts_hnf4a_foxa1_s3_pct_hi": float(by_pair["HNF4A-FOXA1"]["denovo_s3_pct_hi"]),
        "hepatoblasts_hnf4a_foxa2_s3_pct_lo": float(by_pair["HNF4A-FOXA2"]["denovo_s3_pct_lo"]),
        "hepatoblasts_hnf4a_foxa2_s3_pct_hi": float(by_pair["HNF4A-FOXA2"]["denovo_s3_pct_hi"]),
        "hepatoblasts_hnf1a_foxa2_s3_pct_lo": float(by_pair["HNF1A-FOXA2"]["denovo_s3_pct_lo"]),
        "hepatoblasts_hnf1a_foxa2_s3_pct_hi": float(by_pair["HNF1A-FOXA2"]["denovo_s3_pct_hi"]),
        "astrocytes_sox9_nfib_s3_pct_lo": float(by_pair["SOX9-NFIB"]["denovo_s3_pct_lo"]),
        "astrocytes_sox9_nfib_s3_pct_hi": float(by_pair["SOX9-NFIB"]["denovo_s3_pct_hi"]),
        "astrocytes_sox9_nfia_s3_pct_lo": float(by_pair["SOX9-NFIA"]["denovo_s3_pct_lo"]),
        "astrocytes_sox9_nfia_s3_pct_hi": float(by_pair["SOX9-NFIA"]["denovo_s3_pct_hi"]),
        "inhibitory_ascl1_dlx2_s3_pct_lo": float(by_pair["ASCL1-DLX2"]["denovo_s3_pct_lo"]),
        "inhibitory_ascl1_dlx2_s3_pct_hi": float(by_pair["ASCL1-DLX2"]["denovo_s3_pct_hi"]),
        "hepatoblasts_s3_loom_spearman_vs_s6b": float(s3_spearman["Hepatoblasts"]),
        "astrocytes_s3_loom_spearman_vs_s6b": float(s3_spearman["Astrocytes"]),
        "inhibitory_s3_loom_spearman_vs_s6b": float(s3_spearman["Inhibitory neurons"]),
        "cellid_s3_loom_sig_sizes_in_hvg": sig_sizes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
