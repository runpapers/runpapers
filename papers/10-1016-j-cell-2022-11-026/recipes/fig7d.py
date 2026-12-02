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
"""Reproduce Figure 7D: Percentile rank ranges of known double TF combinations."""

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
    score_double_combinations,
    ward_cluster_orfs,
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

    means_X, means_pca, cnts, tfs, hvgs = load_tf_atlas_differentiated(data_dir, out_dir)
    cl_prof, cl_genes, _, g2cl, _ = ward_cluster_orfs(means_pca, means_X, cnts, tfs, n_clusters=365)

    target_cts = ["Hepatoblasts", "Astrocytes", "Inhibitory neurons"]
    tf_genes_all = {o.split("-", 1)[1].strip() for o in tfs if "-" in o}
    sigs, ct_spec_tfs, _, _ = load_cao2020_signatures_and_spec_tfs(
        data_dir, out_dir, hvgs, tf_genes_all, target_cts, n_features=200, max_spec_tfs=100, seed=seed
    )

    pairs_i, pairs_j, overlaps, tie_expr, has_spec = score_double_combinations(
        cl_prof, cl_genes, sigs, ct_spec_tfs, target_cts, n_top=200
    )

    n_cl = len(cl_genes)
    n_univ = len(hvgs)
    rows = []
    for ct, ct_disp, g1, g2 in KNOWN_DOUBLES:
        j = target_cts.index(ct)
        ov = overlaps[:, j]
        te = tie_expr[:, j]
        mask_f = has_spec[:, j]
        ov_f = ov[mask_f]
        n_sig = len(sigs[ct])

        best = None
        for c1 in g2cl.get(g1, ()):
            for c2 in g2cl.get(g2, ()):
                if c1 == c2:
                    continue
                a, b = (c1, c2) if c1 < c2 else (c2, c1)
                pidx = a * n_cl - a * (a + 1) // 2 + (b - a - 1)
                if not mask_f[pidx]:
                    continue
                k = int(ov[pidx])
                te_val = float(te[pidx])
                if best is None or (k, te_val) > (best["k_overlap"], best["tie_expr"]):
                    sc = hgt_score(k, n_univ, n_sig, n_top=200)
                    p_lo = float(100.0 * (ov_f < k).mean())
                    p_hi = float(100.0 * (ov_f <= k).mean())
                    best = {
                        "cell_type": ct,
                        "cell_type_label": ct_disp,
                        "tf1": g1,
                        "tf2": g2,
                        "pair_label": f"{g1}-{g2}",
                        "cluster_a": int(a + 1),
                        "cluster_b": int(b + 1),
                        "k_overlap": k,
                        "tie_expr": te_val,
                        "n_sig_genes": n_sig,
                        "signature_score": sc,
                        "percentile_lo": p_lo,
                        "percentile_hi": p_hi,
                        "n_filtered_pairs": int(mask_f.sum()),
                    }
        rows.append(best)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig7d_known_double_ranks.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, ax = plt.subplots(figsize=(4.2, 4.4), dpi=300)

    grouped: dict[tuple[str, float], list[dict]] = {}
    for rec in rows:
        key = (rec["cell_type"], round(rec["signature_score"], 4))
        grouped.setdefault(key, []).append(rec)

    bar_color = "#4c8cb8"
    sorted_groups = sorted(grouped.values(), key=lambda g: (g[0]["signature_score"], g[0]["percentile_hi"]))
    used_x: list[float] = []
    y_min = min(min(r["percentile_lo"] for r in rows), 80.0)
    y_floor = 0.0 if y_min < 60.0 else 80.0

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
        cap = 0.045
        ax.plot([x_val - cap, x_val + cap], [y_lo, y_lo], color=bar_color, lw=1.4, zorder=3)
        ax.plot([x_val - cap, x_val + cap], [y_hi, y_hi], color=bar_color, lw=1.4, zorder=3)

        ct_lbl = grp[0]["cell_type_label"]
        pair_lines = "\n".join(r["pair_label"] for r in grp)
        text_str = f"{ct_lbl}\n{pair_lines}"
        if y_mid >= 82.0:
            top_callouts.append((x_val, y_mid, text_str))
        else:
            ax.text(
                x_val + 0.09,
                y_mid,
                text_str,
                ha="left",
                va="center",
                fontsize=8.0,
                color="black",
                linespacing=1.18,
            )

    top_callouts.sort(key=lambda item: -item[0])
    if top_callouts:
        x_label_col = max(used_x) + 0.35
        y_hi_slot = 98.5
        y_lo_slot = max(y_floor + 38.0, 62.0) if y_floor < 50.0 else 83.0
        y_slots = np.linspace(y_hi_slot, y_lo_slot, len(top_callouts))
        for (xv, ym, tstr), ys in zip(top_callouts, y_slots):
            ax.plot([xv + 0.05, x_label_col - 0.05], [ym, ys], color="#444444", lw=0.75, zorder=2)
            ax.text(
                x_label_col,
                ys,
                tstr,
                ha="left",
                va="center",
                fontsize=7.8,
                color="black",
                linespacing=1.15,
            )

    max_x = max(used_x) + 1.85
    ax.set_xlim(0.0, max(3.0, max_x))
    ax.set_ylim(y_floor, 101.0)
    ax.set_xlabel("cell type gene signature score", fontsize=10)
    ax.set_ylabel("percentile rank", fontsize=10)
    ax.set_title("known double TF", fontsize=10.5, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7d.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7d.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    by_pair = {r["pair_label"]: r for r in rows}
    metrics = {
        "n_tf_orfs_clustered": int(len(tfs)),
        "n_double_clusters": int(n_cl),
        "n_total_double_pairs": int(len(pairs_i)),
        "n_known_doubles_evaluated": int(len(rows)),
        "hepatoblasts_hnf4a_foxa1_score": float(by_pair["HNF4A-FOXA1"]["signature_score"]),
        "hepatoblasts_hnf4a_foxa1_pct_lo": float(by_pair["HNF4A-FOXA1"]["percentile_lo"]),
        "hepatoblasts_hnf4a_foxa1_pct_hi": float(by_pair["HNF4A-FOXA1"]["percentile_hi"]),
        "hepatoblasts_hnf4a_foxa2_pct_lo": float(by_pair["HNF4A-FOXA2"]["percentile_lo"]),
        "hepatoblasts_hnf4a_foxa2_pct_hi": float(by_pair["HNF4A-FOXA2"]["percentile_hi"]),
        "hepatoblasts_hnf1a_foxa2_pct_lo": float(by_pair["HNF1A-FOXA2"]["percentile_lo"]),
        "hepatoblasts_hnf1a_foxa2_pct_hi": float(by_pair["HNF1A-FOXA2"]["percentile_hi"]),
        "astrocytes_sox9_nfib_score": float(by_pair["SOX9-NFIB"]["signature_score"]),
        "astrocytes_sox9_nfib_pct_lo": float(by_pair["SOX9-NFIB"]["percentile_lo"]),
        "astrocytes_sox9_nfib_pct_hi": float(by_pair["SOX9-NFIB"]["percentile_hi"]),
        "astrocytes_sox9_nfia_pct_lo": float(by_pair["SOX9-NFIA"]["percentile_lo"]),
        "astrocytes_sox9_nfia_pct_hi": float(by_pair["SOX9-NFIA"]["percentile_hi"]),
        "inhibitory_ascl1_dlx2_pct_lo": float(by_pair["ASCL1-DLX2"]["percentile_lo"]),
        "inhibitory_ascl1_dlx2_pct_hi": float(by_pair["ASCL1-DLX2"]["percentile_hi"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
