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
"""Reproduce Figure 7J: Percentile rank ranges of known triple TF combinations."""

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
    hgt_score,
    load_cao2020_signatures_and_spec_tfs,
    load_tf_atlas_differentiated,
    score_triple_combinations,
    ward_cluster_orfs,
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

    means_X, means_pca, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof, cl_genes, _, g2cl, _ = ward_cluster_orfs(means_pca, means_X, cnts, tfs, n_clusters=151)

    target_cts = ["Hepatoblasts", "ENS neurons", "Excitatory neurons", "Cardiomyocytes"]
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, _, _ = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )

    triples, overlaps, tie_expr, has_spec = score_triple_combinations(
        cl_prof, cl_genes, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    n_univ = len(hvgs)
    rows = []
    for ct, ct_disp, (g1, g2, g3) in KNOWN_TRIPLES:
        j = target_cts.index(ct)
        mask_f = has_spec[:, j]
        ov_f = overlaps[mask_f, j]
        n_sig = len(sigs[ct])

        cands: set[tuple[int, int, int]] = set()
        for c1 in g2cl.get(g1, ()):
            for c2 in g2cl.get(g2, ()):
                for c3 in g2cl.get(g3, ()):
                    s = tuple(sorted((c1, c2, c3)))
                    if len(set(s)) == 3:
                        cands.add(s)

        best = None
        for a, b, c in sorted(cands):
            m = (triples[:, 0] == a) & (triples[:, 1] == b) & (triples[:, 2] == c)
            idx_r = int(np.where(m)[0][0])
            if not mask_f[idx_r]:
                continue
            k = int(overlaps[idx_r, j])
            te_val = float(tie_expr[idx_r, j])
            if best is None or (k, te_val) > (best["k_overlap"], best["tie_expr"]):
                sc = hgt_score(k, n_univ, n_sig, n_top=200)
                p_lo = float(100.0 * (ov_f < k).mean())
                p_hi = float(100.0 * (ov_f <= k).mean())
                best = {
                    "cell_type": ct,
                    "cell_type_label": ct_disp,
                    "triple_label": f"{g1}-{g2}-{g3}",
                    "cluster_a": int(a + 1),
                    "cluster_b": int(b + 1),
                    "cluster_c": int(c + 1),
                    "k_overlap": k,
                    "tie_expr": te_val,
                    "n_sig_genes": n_sig,
                    "signature_score": sc,
                    "percentile_lo": p_lo,
                    "percentile_hi": p_hi,
                    "n_filtered_triples": int(mask_f.sum()),
                }
        rows.append(best)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig7j_known_triple_ranks.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=300)

    grouped: dict[tuple[str, float], list[dict]] = {}
    for rec in rows:
        key = (rec["cell_type"], round(rec["signature_score"], 4))
        grouped.setdefault(key, []).append(rec)

    bar_color = "#4c8cb8"
    sorted_groups = sorted(grouped.values(), key=lambda g: (g[0]["signature_score"], g[0]["percentile_hi"]))
    used_x: list[float] = []
    y_min = min(r["percentile_lo"] for r in rows)
    y_floor = 50.0 if y_min < 80.0 else 80.0

    top_callouts = []
    for grp in sorted_groups:
        x_val = float(grp[0]["signature_score"])
        while any(abs(x_val - ux) < 0.08 for ux in used_x):
            x_val += 0.10
        used_x.append(x_val)

        y_lo = float(grp[0]["percentile_lo"])
        y_hi = float(grp[0]["percentile_hi"])
        y_mid = 0.5 * (y_lo + y_hi)
        ax.plot([x_val, x_val], [y_lo, y_hi], color=bar_color, lw=1.6, zorder=3)
        cap = 0.05
        ax.plot([x_val - cap, x_val + cap], [y_lo, y_lo], color=bar_color, lw=1.4, zorder=3)
        ax.plot([x_val - cap, x_val + cap], [y_hi, y_hi], color=bar_color, lw=1.4, zorder=3)

        ct_lbl = grp[0]["cell_type_label"]
        t_lines = "\n".join(r["triple_label"] for r in grp)
        text_str = f"{ct_lbl}\n{t_lines}"
        if y_mid >= 84.0:
            top_callouts.append((x_val, y_mid, text_str))
        else:
            ax.text(
                x_val + 0.11,
                y_mid,
                text_str,
                ha="left",
                va="center",
                fontsize=7.6,
                color="black",
                linespacing=1.18,
            )

    top_callouts.sort(key=lambda item: -item[1])
    if top_callouts:
        x_label_col = max(used_x) + 0.42
        y_slots = np.linspace(98.5, 84.0, len(top_callouts))
        for (xv, ym, tstr), ys in zip(top_callouts, y_slots):
            ax.plot([xv + 0.06, x_label_col - 0.06], [ym, ys], color="#444444", lw=0.75, zorder=2)
            ax.text(
                x_label_col,
                ys,
                tstr,
                ha="left",
                va="center",
                fontsize=7.4,
                color="black",
                linespacing=1.16,
            )

    ax.set_xlim(0.0, max(4.2, max(used_x) + 2.35))
    ax.set_ylim(y_floor, 101.5)
    ax.set_xlabel("cell type gene signature score", fontsize=10)
    ax.set_ylabel("percentile rank", fontsize=10)
    ax.set_title("known triple TF", fontsize=10.5, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7j.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7j.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    by_tr = {r["triple_label"]: r for r in rows}
    metrics = {
        "n_tf_orfs_clustered": int(len(tfs)),
        "n_triple_clusters": int(len(cl_genes)),
        "n_total_triple_combos": int(len(triples)),
        "n_known_triples_evaluated": int(len(rows)),
        "hepatoblasts_hnf4a_hnf1a_foxa1_pct_lo": float(by_tr["HNF4A-HNF1A-FOXA1"]["percentile_lo"]),
        "hepatoblasts_hnf4a_hnf1a_foxa1_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA1"]["percentile_hi"]),
        "hepatoblasts_hnf4a_hnf1a_foxa2_pct_lo": float(by_tr["HNF4A-HNF1A-FOXA2"]["percentile_lo"]),
        "hepatoblasts_hnf4a_hnf1a_foxa2_pct_hi": float(by_tr["HNF4A-HNF1A-FOXA2"]["percentile_hi"]),
        "ens_neurons_pou3f2_ascl1_neurod1_pct_lo": float(by_tr["POU3F2-ASCL1-NEUROD1"]["percentile_lo"]),
        "ens_neurons_pou3f2_ascl1_neurod1_pct_hi": float(by_tr["POU3F2-ASCL1-NEUROD1"]["percentile_hi"]),
        "excitatory_ascl1_nr4a2_lmx1a_pct_lo": float(by_tr["ASCL1-NR4A2-LMX1A"]["percentile_lo"]),
        "excitatory_ascl1_nr4a2_lmx1a_pct_hi": float(by_tr["ASCL1-NR4A2-LMX1A"]["percentile_hi"]),
        "cardiomyocytes_esrrg_mesp1_gata4_pct_lo": float(by_tr["ESRRG-MESP1-GATA4"]["percentile_lo"]),
        "cardiomyocytes_esrrg_mesp1_gata4_pct_hi": float(by_tr["ESRRG-MESP1-GATA4"]["percentile_hi"]),
        "hepatoblasts_gata4_hnf1a_foxa1_pct_lo": float(by_tr["GATA4-HNF1A-FOXA1"]["percentile_lo"]),
        "hepatoblasts_gata4_hnf1a_foxa1_pct_hi": float(by_tr["GATA4-HNF1A-FOXA1"]["percentile_hi"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
