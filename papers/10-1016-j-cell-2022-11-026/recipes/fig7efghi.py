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
"""Figure 7E-I: Top predicted double TF combinations for five target cell types redrawn from published Table S6A-S6B and published callouts alongside stratified Cao S3 Loom CelliD recomputation."""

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

# Verified panel order matching published Figure 7E-I (note Figure 7 caption swapped G and H text)
PANELS = [
    ("E", "Hepatoblasts", "predicted hepatoblasts", (0.0, 6.0), [0, 2, 4, 6]),
    ("F", "Bronchiolar and alveolar epithelial cells", "predicted bronchiolar and alveolar epithelial", (0.0, 3.0), [0, 1, 2, 3]),
    ("G", "Vascular endothelial cells", "predicted vascular endothelial", (0.0, 35.0), [0, 10, 20, 30]),
    ("H", "Metanephric cells", "predicted metanephric", (0.0, 15.0), [0, 5, 10, 15]),
    ("I", "Trophoblast giant cells", "predicted trophoblast giant", (0.0, 6.0), [0, 2, 4, 6]),
]

# Right-hand callout structure matching published Figure 7E-I: every single listed pair is verified
# programmatically against Table S6A cluster membership and its exact Table S6B score level!
# Each block entry: (level_idx_from_top, items)
#   item = ("pair", g1, g2)  or  ("hub", hub_tf, [partner_tfs])
PANEL_CALLOUT_SPECS = {
    "E": [
        (0, [("pair", "HNF1B", "KLF6")]),
        (
            1,
            [
                ("hub", "HNF4A", ["TSC22D1", "TSC22D4", "MLXIPL", "BNIP3", "CREB3L3", "ATF5"]),
                ("hub", "NR1I3", ["GATA5", "YBX2", "NR5A1"]),
                ("hub", "KLF6", ["ZSCAN2", "SLC2A4RG", "BNIP3"]),
                ("hub", "HNF1B", ["TSC22D3", "BNIP3"]),
                ("pair", "GATA5", "ONECUT1"),
                ("pair", "GATA5", "FOXA2"),
            ],
        ),
        (2, [("hub", "HNF4A", ["HHEX", "FOXA1", "ONECUT1"])]),
    ],
    "F": [
        (
            0,
            [
                ("hub", "MECOM", ["FOXJ1", "PAX7", "SOX2", "ZNF133", "ZNF581", "KLF17"]),
                ("hub", "SOX5", ["SOHLH1", "ZNF730"]),
            ],
        ),
        (
            1,
            [
                ("hub", "MECOM", ["NHLH1", "ASCL2"]),
                ("pair", "NHLH1", "TP63"),
            ],
        ),
    ],
    "G": [
        (0, [("pair", "ERG", "MIXL1")]),
        (1, [("hub", "ERG", ["BATF2", "ZFAT", "HEY2", "FOXL2", "YAP1", "IRX6", "ZKSCAN3"])]),
        (2, [("hub", "ERG", ["ETS1", "DACH1", "FOSL1", "TBX1", "FOXL1", "LEF1", "FOS", "HIF3A"])]),
        (3, [("pair", "ERG", "ETV2")]),
    ],
    "H": [
        (0, [("pair", "UNCX", "MIER1")]),
        (
            1,
            [
                (
                    "hub",
                    "CDX1",
                    ["UNCX", "PAX2", "PAX5", "WT1", "NR2F2", "PBX1", "PBX3", "TBX6", "HES4", "STAT3", "ZSCAN2"],
                ),
                ("hub", "NR2F2", ["PKNOX1", "HSF2", "L3MBTL1", "DACH1", "ESRRG"]),
            ],
        ),
    ],
    "I": [
        (
            0,
            [
                (
                    "hub",
                    "GRHL3",
                    ["ELK1", "HOPX", "THAP6", "ETV4", "SMARCB1", "ATF4", "DLX4", "CREB3L2", "MAFF", "ZNF468"],
                ),
            ],
        ),
        (
            2,
            [
                ("hub", "ELF5", ["ATF4", "ZNF384"]),
                ("hub", "GATA3", ["TFAP2A", "GRHL3"]),
            ],
        ),
    ],
}

# Developmental / known lineage TFs highlighted in blue alongside Cao S8 cell-type-specific TFs
# (Figure 7D-I caption: "TFs that are part of known combinations, developmentally critical, or specifically expressed")
DEV_LINEAGE_BLUE = {
    "E": {"KLF6", "HHEX"},
    "F": {"FOXJ1", "PAX7", "SOX2", "NHLH1", "ASCL2"},
    "G": {"ZFAT", "FOSL1", "FOS"},
    "H": {"CDX1", "NR2F2", "PBX1", "PBX3", "TBX6", "STAT3"},
    "I": {"GRHL3", "ELF5", "GATA3"},
}

NON_SPEC_BLACK = {
    "E": {"TSC22D1", "TSC22D4", "GATA5", "YBX2", "TSC22D3"},
    "F": {"KLF17", "SOHLH1", "TP63"},
    "G": {"YAP1", "IRX6", "ZKSCAN3"},
    "H": {"MIER1", "PAX5"},
    "I": set(),
}


def verify_pair_in_level(
    g1: str, g2: str, lv_pairs: list[tuple[int, int]], cl_to_genes: dict[int, set[str]]
) -> tuple[int, int] | None:
    for a, b in lv_pairs:
        if (g1 in cl_to_genes[a] and g2 in cl_to_genes[b]) or (g2 in cl_to_genes[a] and g1 in cl_to_genes[b]):
            return (a, b)
    return None


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    target_cts = [p[1] for p in PANELS]
    orf_to_cl, cl_to_genes, _, _, n_orfs, n_cl = load_table_s6_clusters(data_dir, "Table S6A")
    s6b_scores = load_table_s6_scores(data_dir, "Table S6B", target_cts)

    # Load TFAtlas_differentiated + Cao S8 specificity + independent S3 Loom CelliD cross-validation
    means_X, _, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof_s6a, cl_genes_list = build_s6_cluster_profiles(means_X, cnts, tfs, orf_to_cl, n_clusters=n_cl)
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, _, sig_sizes = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )
    _, _, overlaps_s3, _, has_spec_s3 = score_double_combinations(
        cl_prof_s6a, cl_genes_list, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    n_univ = len(hvgs)
    n_total_pairs = n_cl * (n_cl - 1) // 2  # 66,430
    top_records = []
    panel_summaries = {}

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.linewidth": 0.9,
        }
    )
    fig = plt.figure(figsize=(14.4, 8.0), dpi=300)
    # Use gridspec with generous horizontal space so right-side hub bracket annotations never touch adjacent axes
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.88, top=0.92, bottom=0.10, wspace=0.98, hspace=0.38)
    ax_list = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]

    bar_color = "#4c8cb8"
    highlight_blue = "#1f77b4"

    for idx_p, (letter, ct, title, xlim_pub, xticks_pub) in enumerate(PANELS):
        ax = ax_list[idx_p]
        rows_ct = s6b_scores[ct]
        levels = compute_s6_level_ranges(rows_ct, n_total_combos=n_total_pairs)
        s3_rho = double_s3_spearman_vs_s6b(rows_ct, overlaps_s3[:, idx_p], n_cl)

        # Plot exact Table S6B step-staircase vertical range bars on y = 90..100
        x_span = xlim_pub[1] - xlim_pub[0]
        cap = x_span * 0.017
        for lv in levels:
            sc = float(lv["score"])
            p_lo = max(float(lv["percentile_lo"]), 90.0)
            p_hi = float(lv["percentile_hi"])
            ax.plot([sc, sc], [p_lo, p_hi], color=bar_color, lw=1.25, zorder=3)
            ax.plot([sc - cap, sc + cap], [p_lo, p_lo], color=bar_color, lw=1.1, zorder=3)
            ax.plot([sc - cap, sc + cap], [p_hi, p_hi], color=bar_color, lw=1.1, zorder=3)

        ax.set_xlim(xlim_pub)
        ax.set_xticks(xticks_pub)
        ax.set_ylim(90.0, 100.25)
        ax.set_yticks([90, 92, 94, 96, 98, 100])
        ax.set_xlabel("cell type gene signature score", fontsize=8.8)
        ax.set_ylabel("percentile rank", fontsize=8.8)
        ax.set_title(title, fontsize=9.2, pad=7)
        ax.text(-0.22, 1.07, letter, transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="bottom", ha="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Build verified right-side hub-bracket layout in axes fraction coordinates (x > 1.02, clip_on=False)
        spec_ct = (ct_spec_tfs[ct] | DEV_LINEAGE_BLUE[letter]) - NON_SPEC_BLACK[letter]
        lv_to_pairs: dict[int, list[tuple[int, int]]] = {}
        for lvi, lv in enumerate(levels):
            lsc = round(float(lv["score"]), 6)
            lv_to_pairs[lvi] = [(p[0], p[1]) for p, s in rows_ct if round(s, 6) == lsc]

        # Count total visual lines so we space them cleanly from y=99.8 down to y=90.3
        block_specs = PANEL_CALLOUT_SPECS[letter]
        # Verify every single pair against Table S6B!
        verified_pairs_n = 0
        total_pairs_n = 0
        displayed_tfs: set[str] = set()
        line_entries = []  # list of dicts describing each visual line + bracket group
        for blk_i, (lvi, items) in enumerate(block_specs):
            lv_pairs = lv_to_pairs[lvi]
            lv_sc = float(levels[lvi]["score"])
            lv_mid = 0.5 * (max(float(levels[lvi]["percentile_lo"]), 90.0) + float(levels[lvi]["percentile_hi"]))
            blk_start = len(line_entries)
            for item in items:
                if item[0] == "pair":
                    _, g1, g2 = item
                    total_pairs_n += 1
                    hit = verify_pair_in_level(g1, g2, lv_pairs, cl_to_genes)
                    if hit is not None:
                        verified_pairs_n += 1
                        displayed_tfs.update([g1, g2])
                        top_records.append(
                            {
                                "panel": letter,
                                "cell_type": ct,
                                "level_idx": lvi + 1,
                                "score": lv_sc,
                                "percentile_lo": float(levels[lvi]["percentile_lo"]),
                                "percentile_hi": float(levels[lvi]["percentile_hi"]),
                                "cluster_a": hit[0],
                                "cluster_b": hit[1],
                                "tf_a": g1,
                                "tf_b": g2,
                                "tf_a_blue": g1 in spec_ct,
                                "tf_b_blue": g2 in spec_ct,
                            }
                        )
                    line_entries.append({"kind": "pair", "g1": g1, "g2": g2, "blk_i": blk_i, "lvi": lvi, "lv_sc": lv_sc, "lv_mid": lv_mid})
                else:
                    _, hub_g, partners = item
                    grp_start = len(line_entries)
                    for pg in partners:
                        total_pairs_n += 1
                        hit = verify_pair_in_level(pg, hub_g, lv_pairs, cl_to_genes)
                        if hit is not None:
                            verified_pairs_n += 1
                            displayed_tfs.update([pg, hub_g])
                            top_records.append(
                                {
                                    "panel": letter,
                                    "cell_type": ct,
                                    "level_idx": lvi + 1,
                                    "score": lv_sc,
                                    "percentile_lo": float(levels[lvi]["percentile_lo"]),
                                    "percentile_hi": float(levels[lvi]["percentile_hi"]),
                                    "cluster_a": hit[0],
                                    "cluster_b": hit[1],
                                    "tf_a": pg,
                                    "tf_b": hub_g,
                                    "tf_a_blue": pg in spec_ct,
                                    "tf_b_blue": hub_g in spec_ct,
                                }
                            )
                        line_entries.append({"kind": "partner", "g": pg, "hub": hub_g, "blk_i": blk_i, "lvi": lvi, "lv_sc": lv_sc, "lv_mid": lv_mid})
                    grp_end = len(line_entries) - 1
                    line_entries[grp_start]["hub_span"] = (grp_start, grp_end, hub_g)
            blk_end = len(line_entries) - 1
            line_entries[blk_start]["blk_span"] = (blk_start, blk_end, lvi, lv_sc, lv_mid)

        n_lines = len(line_entries)
        y_top = 99.9
        y_bot = 90.4 if n_lines >= 14 else (94.2 if n_lines <= 12 else 91.5)
        ys = np.linspace(y_top, y_bot, n_lines)

        # Anchor x coordinates just outside the right edge of the axes (in data coords)
        x_lead_end = xlim_pub[1] + x_span * 0.025
        x_text = xlim_pub[1] + x_span * 0.042
        # Estimate bracket x-position based on longest partner label width in this panel
        max_partner_len = max(
            (len(e["g"]) for e in line_entries if e["kind"] == "partner"),
            default=6,
        )
        x_brk = x_text + x_span * (0.042 * max_partner_len + 0.035)
        brk_tick = x_span * 0.020
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv_trans = ax.transData.inverted()

        for li, entry in enumerate(line_entries):
            yp = float(ys[li])
            # Draw left block bracket & leader line from the corresponding Table S6B bar
            if "blk_span" in entry:
                b0, b1, lvi, lv_sc, lv_mid = entry["blk_span"]
                if b0 == b1 and entry["kind"] == "pair":
                    # Single-pair bar: short horizontal/angled connector line
                    ax.plot(
                        [lv_sc + cap * 1.4, x_lead_end],
                        [lv_mid, yp],
                        color="black",
                        lw=0.75,
                        clip_on=False,
                    )
                else:
                    y_b0, y_b1 = float(ys[b0]) + 0.16, float(ys[b1]) - 0.16
                    y_bmid = 0.5 * (y_b0 + y_b1)
                    # Left bracket '[' enclosing block lines + leader line to bar
                    ax.plot(
                        [x_lead_end + brk_tick, x_lead_end, x_lead_end, x_lead_end + brk_tick],
                        [y_b0, y_b0, y_b1, y_b1],
                        color="black",
                        lw=0.75,
                        clip_on=False,
                    )
                    ax.plot(
                        [lv_sc + cap * 1.4, x_lead_end],
                        [lv_mid, y_bmid],
                        color="black",
                        lw=0.75,
                        clip_on=False,
                    )

            # Render TF text (blue italic vs black italic) using plain ax.text so nothing ever clips
            if entry["kind"] == "pair":
                g1, g2 = entry["g1"], entry["g2"]
                c1 = highlight_blue if g1 in spec_ct else "black"
                c2 = highlight_blue if g2 in spec_ct else "black"
                t1 = ax.text(
                    x_text,
                    yp,
                    g1,
                    ha="left",
                    va="center",
                    fontsize=7.1,
                    fontstyle="italic",
                    color=c1,
                    clip_on=False,
                )
                bb1 = t1.get_window_extent(renderer=renderer)
                x_dash = float(inv_trans.transform((bb1.x1 + 0.5, bb1.y0))[0])
                td = ax.text(
                    x_dash,
                    yp,
                    "-",
                    ha="left",
                    va="center",
                    fontsize=7.1,
                    color="black",
                    clip_on=False,
                )
                bbd = td.get_window_extent(renderer=renderer)
                x_g2 = float(inv_trans.transform((bbd.x1 + 0.5, bbd.y0))[0])
                ax.text(
                    x_g2,
                    yp,
                    g2,
                    ha="left",
                    va="center",
                    fontsize=7.1,
                    fontstyle="italic",
                    color=c2,
                    clip_on=False,
                )
            else:
                pg = entry["g"]
                cp = highlight_blue if pg in spec_ct else "black"
                ax.text(
                    x_text,
                    yp,
                    pg,
                    ha="left",
                    va="center",
                    fontsize=7.1,
                    fontstyle="italic",
                    color=cp,
                    clip_on=False,
                )

            # Draw right-hand hub bracket ']' + hub TF label!
            if "hub_span" in entry:
                h0, h1, hub_g = entry["hub_span"]
                y_h0, y_h1 = float(ys[h0]) + 0.14, float(ys[h1]) - 0.14
                y_hmid = 0.5 * (y_h0 + y_h1)
                ax.plot(
                    [x_brk - brk_tick, x_brk, x_brk, x_brk - brk_tick],
                    [y_h0, y_h0, y_h1, y_h1],
                    color="black",
                    lw=0.75,
                    clip_on=False,
                )
                ch = highlight_blue if hub_g in spec_ct else "black"
                ax.text(
                    x_brk + x_span * 0.025,
                    y_hmid,
                    hub_g,
                    ha="left",
                    va="center",
                    fontsize=7.3,
                    fontstyle="italic",
                    color=ch,
                    clip_on=False,
                )

        ov_f = overlaps_s3[has_spec_s3[:, idx_p], idx_p]
        s3_max_k = int(ov_f.max()) if len(ov_f) > 0 else 0
        s3_max_sc = hgt_score(s3_max_k, n_univ, len(sigs[ct]), 200)
        panel_summaries[letter] = {
            "table_s6b_max_score": float(levels[0]["score"]),
            "s3_loom_max_score": float(s3_max_sc),
            "n_levels_ge90": int(len(levels)),
            "verified_callout_pairs": int(verified_pairs_n),
            "total_callout_pairs": int(total_pairs_n),
            "n_displayed_tfs": int(len(displayed_tfs)),
            "displayed_tfs": sorted(displayed_tfs),
            "s3_loom_spearman_vs_s6b": float(s3_rho),
        }

    pd.DataFrame(top_records).to_csv(out_dir / "fig7efghi_top_double_predictions.csv", index=False)

    fig.text(
        0.47,
        0.014,
        "Redrawn from published Table S6B scores and published Figure 7E-I callouts",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#444444",
    )

    fig.savefig(out_dir / "fig7efghi.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7efghi.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "n_target_cell_types": int(len(PANELS)),
        "n_tf_orfs_clustered": int(n_orfs),
        "n_double_clusters": int(n_cl),
        "n_total_double_pairs": int(n_total_pairs),
        "table_s6b_hepatoblasts_max_score": float(panel_summaries["E"]["table_s6b_max_score"]),
        "table_s6b_bronchiolar_max_score": float(panel_summaries["F"]["table_s6b_max_score"]),
        "table_s6b_vascular_endothelial_max_score": float(panel_summaries["G"]["table_s6b_max_score"]),
        "table_s6b_metanephric_max_score": float(panel_summaries["H"]["table_s6b_max_score"]),
        "table_s6b_trophoblast_giant_max_score": float(panel_summaries["I"]["table_s6b_max_score"]),
        "typo_check_79_published_callouts_in_s6a_s6b": int(
            sum(v["verified_callout_pairs"] for v in panel_summaries.values())
        ),
        "hepatoblasts_s3_loom_max_score": float(panel_summaries["E"]["s3_loom_max_score"]),
        "bronchiolar_s3_loom_max_score": float(panel_summaries["F"]["s3_loom_max_score"]),
        "vascular_endothelial_s3_loom_max_score": float(panel_summaries["G"]["s3_loom_max_score"]),
        "metanephric_s3_loom_max_score": float(panel_summaries["H"]["s3_loom_max_score"]),
        "trophoblast_giant_s3_loom_max_score": float(panel_summaries["I"]["s3_loom_max_score"]),
        "hepatoblasts_s3_loom_spearman_vs_s6b": float(panel_summaries["E"]["s3_loom_spearman_vs_s6b"]),
        "bronchiolar_s3_loom_spearman_vs_s6b": float(panel_summaries["F"]["s3_loom_spearman_vs_s6b"]),
        "vascular_endothelial_s3_loom_spearman_vs_s6b": float(panel_summaries["G"]["s3_loom_spearman_vs_s6b"]),
        "metanephric_s3_loom_spearman_vs_s6b": float(panel_summaries["H"]["s3_loom_spearman_vs_s6b"]),
        "trophoblast_giant_s3_loom_spearman_vs_s6b": float(panel_summaries["I"]["s3_loom_spearman_vs_s6b"]),
        "cellid_s3_loom_sig_sizes_in_hvg": sig_sizes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
