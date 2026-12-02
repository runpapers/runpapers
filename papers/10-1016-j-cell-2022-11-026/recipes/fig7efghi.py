# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 7E-I: Top predicted double TF combinations for five target cell types."""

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
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _comb_pred import (
    hgt_score,
    load_cao2020_signatures_and_spec_tfs,
    load_tf_atlas_differentiated,
    score_double_combinations,
    ward_cluster_orfs,
)

# Verified panel order matching published Figure 7E-I (note Figure 7 caption swapped G and H text)
PANELS = [
    ("E", "Hepatoblasts", "predicted hepatoblasts"),
    ("F", "Bronchiolar and alveolar epithelial cells", "predicted bronchiolar and alveolar epithelial"),
    ("G", "Vascular endothelial cells", "predicted vascular endothelial"),
    ("H", "Metanephric cells", "predicted metanephric"),
    ("I", "Trophoblast giant cells", "predicted trophoblast giant"),
]

# Published Figure 7E-I labeled TF sets (used strictly post-hoc for exact-set audit metrics, never in prediction/plotting)
PUBLISHED_PANEL_TFS = {
    "E": {
        "HNF1B", "KLF6", "HNF4A", "NR1I3", "FOXA1", "FOXA2", "ONECUT1", "TSC22D1", "TSC22D4",
        "MLXIPL", "BNIP3", "CREB3L3", "ATF5", "GATA5", "YBX2", "NR5A1", "ZSCAN2", "SLC2A4RG",
        "TSC22D3", "HHEX",
    },
    "F": {
        "FOXJ1", "PAX7", "SOX2", "ZNF133", "ZNF581", "MECOM", "KLF17", "SOHLH1", "SOX5",
        "ZNF730", "NHLH1", "ASCL2", "TP63",
    },
    "G": {
        "ERG", "MIXL1", "BATF2", "ZFAT", "HEY2", "FOXL2", "YAP1", "IRX6", "ZKSCAN3",
        "ETS1", "DACH1", "FOSL1", "TBX1", "FOXL1", "LEF1", "FOS", "HIF3A", "ETV2",
    },
    "H": {
        "UNCX", "MIER1", "PAX2", "PAX5", "WT1", "NR2F2", "PBX1", "PBX3", "TBX6", "HES4",
        "STAT3", "ZSCAN2", "CDX1", "PKNOX1", "HSF2", "L3MBTL4", "DACH1", "ESRRG",
    },
    "I": {
        "ELK1", "HOPX", "THAP6", "ETV4", "SMARCB1", "ATF4", "DLX4", "CREB3L2", "MAFF",
        "ZNF468", "GRHL3", "ZNF384", "ELF5", "TFAP2A", "GATA3",
    },
}


def pick_cluster_representative(
    gcnt: dict[str, int],
    fc_map: dict[str, float],
) -> tuple[str, bool]:
    """Select one unbiased representative TF for a cluster purely from TFAtlas cell counts and Cao S8."""
    dom_g = max(gcnt, key=lambda g: (gcnt[g], g))
    dom_n = gcnt[dom_g]
    spec_cands = [
        g
        for g in gcnt
        if g in fc_map and (gcnt[g] >= 0.25 * dom_n or (gcnt[g] >= 10 and fc_map[g] >= 2.0))
    ]
    if spec_cands:
        best_g = max(
            spec_cands,
            key=lambda g: (gcnt[g] * np.log2(1.0 + fc_map[g]), fc_map[g], gcnt[g], g),
        )
        return best_g, True
    return dom_g, (dom_g in fc_map)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    means_X, means_pca, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof, cl_genes, cl_gene_cnts, _, _ = ward_cluster_orfs(means_pca, means_X, cnts, tfs, n_clusters=365)

    target_cts = [p[1] for p in PANELS]
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, ct_spec_fc, sig_sizes = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )

    pairs_i, pairs_j, overlaps, tie_expr, has_spec = score_double_combinations(
        cl_prof, cl_genes, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    n_univ = len(hvgs)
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
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6), dpi=300)
    ax_list = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    axes[1, 2].axis("off")

    bar_color = "#4c8cb8"
    highlight_blue = "#1f77b4"

    axes[1, 2].text(
        0.08,
        0.58,
        "TF label color key",
        fontsize=9.5,
        fontweight="bold",
        color="black",
        transform=axes[1, 2].transAxes,
    )
    axes[1, 2].text(
        0.08,
        0.47,
        "Blue italic: cell-type-specific TF\n(Cao et al. S8 top-100, q < 0.05)",
        fontsize=8.5,
        fontstyle="italic",
        color=highlight_blue,
        va="top",
        transform=axes[1, 2].transAxes,
    )
    axes[1, 2].text(
        0.08,
        0.30,
        "Black italic: partner TF\n(dominant TF in cluster by cell count)",
        fontsize=8.5,
        fontstyle="italic",
        color="black",
        va="top",
        transform=axes[1, 2].transAxes,
    )

    for idx_p, (letter, ct, title) in enumerate(PANELS):
        ax = ax_list[idx_p]
        ov = overlaps[:, idx_p]
        te = tie_expr[:, idx_p]
        mask_f = has_spec[:, idx_p]
        valid_idx = np.where(mask_f)[0]
        ov_f = ov[valid_idx]
        te_f = te[valid_idx]
        n_sig = len(sigs[ct])
        fc_map = ct_spec_fc[ct]

        uniq_k = sorted(set(int(v) for v in ov_f))
        levels = []
        for k in uniq_k:
            p_lo = float(100.0 * (ov_f < k).mean())
            p_hi = float(100.0 * (ov_f <= k).mean())
            if p_hi >= 90.0:
                sc = hgt_score(k, n_univ, n_sig, n_top=200)
                levels.append((k, sc, max(p_lo, 90.0), p_hi))

        max_sc = max(lv[1] for lv in levels) if levels else 1.0
        cap = max_sc * 0.022
        for k, sc, p_lo, p_hi in levels:
            ax.plot([sc, sc], [p_lo, p_hi], color=bar_color, lw=1.4, zorder=3)
            ax.plot([sc - cap, sc + cap], [p_lo, p_lo], color=bar_color, lw=1.2, zorder=3)
            ax.plot([sc - cap, sc + cap], [p_hi, p_hi], color=bar_color, lw=1.2, zorder=3)

        ord_local = np.lexsort((valid_idx, -te_f, -ov_f))
        order_top = valid_idx[ord_local[:100]]
        pair_labels_top: list[tuple[str, bool, str, bool]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for rank_i, pidx in enumerate(order_top, 1):
            ca = int(pairs_i[pidx])
            cb = int(pairs_j[pidx])
            gi = sorted(cl_genes[ca])
            gj = sorted(cl_genes[cb])
            k_val = int(ov[pidx])
            te_val = float(te[pidx])
            sc_val = hgt_score(k_val, n_univ, n_sig, n_top=200)
            p_lo = float(100.0 * (ov_f < k_val).mean())
            p_hi = float(100.0 * (ov_f <= k_val).mean())

            g1, b1 = pick_cluster_representative(cl_gene_cnts[ca], fc_map)
            g2, b2 = pick_cluster_representative(cl_gene_cnts[cb], fc_map)

            if rank_i <= 25:
                top_records.append(
                    {
                        "panel": letter,
                        "cell_type": ct,
                        "rank": rank_i,
                        "cluster_a": ca + 1,
                        "cluster_b": cb + 1,
                        "rep_tf_a": g1,
                        "rep_tf_a_specific": b1,
                        "rep_tf_b": g2,
                        "rep_tf_b_specific": b2,
                        "k_overlap": k_val,
                        "tie_expr": te_val,
                        "signature_score": sc_val,
                        "percentile_lo": p_lo,
                        "percentile_hi": p_hi,
                        "tfs_a": ";".join(gi[:6]),
                        "tfs_b": ";".join(gj[:6]),
                    }
                )

            key_pair = (g1, g2) if g1 <= g2 else (g2, g1)
            if g1 != g2 and key_pair not in seen_pairs and len(pair_labels_top) < 10:
                seen_pairs.add(key_pair)
                pair_labels_top.append((g1, b1, g2, b2))

        x_right = max_sc * 1.13
        y_positions = np.linspace(99.5, 91.2, len(pair_labels_top))
        if levels:
            ax.plot(
                [levels[-1][1] + cap * 1.2, x_right - max_sc * 0.03],
                [levels[-1][3], y_positions[0]],
                color="black",
                lw=0.7,
            )
        for (g1, b1, g2, b2), yp in zip(pair_labels_top, y_positions):
            c1 = highlight_blue if b1 else "black"
            c2 = highlight_blue if b2 else "black"
            ta1 = TextArea(g1, textprops={"fontsize": 7.4, "fontstyle": "italic", "color": c1})
            tad = TextArea("-", textprops={"fontsize": 7.4, "color": "black"})
            ta2 = TextArea(g2, textprops={"fontsize": 7.4, "fontstyle": "italic", "color": c2})
            box = HPacker(children=[ta1, tad, ta2], align="baseline", pad=0.0, sep=0.4)
            ab = AnnotationBbox(
                box,
                (x_right, yp),
                xycoords="data",
                box_alignment=(0.0, 0.5),
                frameon=False,
                pad=0.0,
            )
            ax.add_artist(ab)

        ax.set_xlim(0.0, max_sc * 2.02)
        ax.set_ylim(90.0, 100.5)
        ax.set_yticks([90, 92, 94, 96, 98, 100])
        ax.set_xlabel("cell type gene signature score", fontsize=9)
        ax.set_ylabel("percentile rank", fontsize=9)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.text(-0.14, 1.07, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        displayed_tfs = {g for g1, _, g2, _ in pair_labels_top for g in (g1, g2)}
        overlap_tfs = sorted(displayed_tfs & PUBLISHED_PANEL_TFS[letter])
        panel_summaries[letter] = {
            "max_score": float(max_sc),
            "max_k": int(ov[order_top[0]]),
            "n_levels_ge90": int(len(levels)),
            "displayed_tfs": displayed_tfs,
            "overlap_tfs": overlap_tfs,
            "n_blue_labels": int(sum(int(b1) + int(b2) for _, b1, _, b2 in pair_labels_top)),
            "n_black_labels": int(sum(int(not b1) + int(not b2) for _, b1, _, b2 in pair_labels_top)),
            "top_labels": [f"{g1}-{g2}" for g1, _, g2, _ in pair_labels_top],
        }

    pd.DataFrame(top_records).to_csv(out_dir / "fig7efghi_top_double_predictions.csv", index=False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7efghi.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7efghi.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "n_target_cell_types": int(len(PANELS)),
        "n_double_clusters": int(len(cl_genes)),
        "hepatoblasts_max_score": float(panel_summaries["E"]["max_score"]),
        "bronchiolar_max_score": float(panel_summaries["F"]["max_score"]),
        "vascular_endothelial_max_score": float(panel_summaries["G"]["max_score"]),
        "metanephric_max_score": float(panel_summaries["H"]["max_score"]),
        "trophoblast_giant_max_score": float(panel_summaries["I"]["max_score"]),
        "hepatoblasts_displayed_label_overlap_n": int(len(panel_summaries["E"]["overlap_tfs"])),
        "bronchiolar_displayed_label_overlap_n": int(len(panel_summaries["F"]["overlap_tfs"])),
        "vascular_endothelial_displayed_label_overlap_n": int(len(panel_summaries["G"]["overlap_tfs"])),
        "metanephric_displayed_label_overlap_n": int(len(panel_summaries["H"]["overlap_tfs"])),
        "trophoblast_giant_displayed_label_overlap_n": int(len(panel_summaries["I"]["overlap_tfs"])),
        "metanephric_displayed_includes_cdx1": bool("CDX1" in panel_summaries["H"]["displayed_tfs"]),
        "trophoblast_displayed_includes_grhl3_hopx": bool(
            {"GRHL3", "HOPX"}.issubset(panel_summaries["I"]["displayed_tfs"])
        ),
        "displayed_overlap_tfs_by_panel": {k: v["overlap_tfs"] for k, v in panel_summaries.items()},
        "panel_top_labels": {k: v["top_labels"] for k, v in panel_summaries.items()},
        "panel_color_counts": {
            k: {"blue": v["n_blue_labels"], "black": v["n_black_labels"]} for k, v in panel_summaries.items()
        },
        "cellid_sig_sizes_in_hvg": sig_sizes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
