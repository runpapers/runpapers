# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 7B-C: Prediction accuracy curves for double (n=44) and triple (n=3) TF combinations."""

from __future__ import annotations

import gzip
import itertools
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def score_models_for_order(
    means: np.ndarray,
    unique_conds: list[str],
    singles: list[tuple[str, str]],
    targets: list[tuple[tuple[str, ...], str]],
    order_k: int,
    include_nonlinear: bool,
    seed: int,
) -> tuple[dict[str, list[int]], int]:
    c2i = {c: i for i, c in enumerate(unique_conds)}
    single_names = [s[0] for s in singles]
    S_mat = {s[0]: means[c2i[s[1]]] for s in singles}
    all_combos = [tuple(sorted(c)) for c in itertools.combinations(single_names, order_k)]
    n_possible = len(all_combos)

    methods = ["average", "linear"] + (["kernel ridge", "random forest"] if include_nonlinear else [])
    ranks: dict[str, list[int]] = {m: [] for m in methods}

    for true_combo, cond in targets:
        y = means[c2i[cond]]
        yc = y - y.mean()
        yn = float(np.linalg.norm(yc)) + 1e-12

        for meth in methods:
            scored = []
            for comb in all_combos:
                if meth == "average":
                    v = sum(S_mat[g] for g in comb) / float(order_k)
                    vc = v - v.mean()
                    sc = float(np.dot(yc, vc) / (yn * (float(np.linalg.norm(vc)) + 1e-12)))
                elif meth == "linear":
                    Xf = np.column_stack([S_mat[g] for g in comb])
                    sc = float(LinearRegression(fit_intercept=False, positive=True).fit(Xf, y).score(Xf, y))
                elif meth == "kernel ridge":
                    Xf = np.column_stack([S_mat[g] for g in comb])
                    sc = float(KernelRidge(alpha=1.0).fit(Xf, y).score(Xf, y))
                else:
                    Xf = np.column_stack([S_mat[g] for g in comb])
                    rf = RandomForestRegressor(max_depth=4, n_estimators=200, random_state=seed, n_jobs=-1)
                    sc = float(rf.fit(Xf, y).score(Xf, y))
                scored.append((sc, comb))
            scored.sort(key=lambda item: -item[0])
            r = [c for _, c in scored].index(true_combo) + 1
            ranks[meth].append(r)
    return ranks, n_possible


def accuracy_curve(ranks: list[int], n_possible: int, max_pct: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute percent accuracy at each integer top-k threshold up to max_pct% of n_possible."""
    n_eval = len(ranks)
    max_k = int(np.floor(max_pct / 100.0 * n_possible))
    ks = np.arange(1, max_k + 1)
    xs = 100.0 * ks / float(n_possible)
    ys = np.array([100.0 * sum(r <= k for r in ranks) / float(n_eval) for k in ks], dtype=np.float64)
    return xs, ys


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    src = data_dir / "GSE217066_210715_combinatorial.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td) / "comb.h5ad"
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        adata = ad.read_h5ad(tmp, backed="r")
        tf_vals = adata.obs["TF"].astype(str).values
        pca_h = np.asarray(adata.obsm["X_pca_harmony"][:], dtype=np.float64)
        adata.file.close()

    unique_conds = sorted(set(tf_vals))
    c2i = {c: i for i, c in enumerate(unique_conds)}
    idx = np.array([c2i[c] for c in tf_vals], dtype=np.int64)
    cnts = np.bincount(idx)
    sums = np.zeros((len(unique_conds), pca_h.shape[1]), dtype=np.float64)
    np.add.at(sums, idx, pca_h)
    means = sums / cnts[:, None]

    singles, doubles, triples = [], [], []
    for c in unique_conds:
        parts = [p.strip() for p in c.split(",")]
        non_gfp = [p for p in parts if "GFP" not in p]
        if len(non_gfp) == 1:
            singles.append((non_gfp[0], c))
        elif len(non_gfp) == 2:
            doubles.append((tuple(sorted(non_gfp)), c))
        elif len(non_gfp) == 3:
            triples.append((tuple(sorted(non_gfp)), c))

    ranks_d, n_pos_d = score_models_for_order(means, unique_conds, singles, doubles, 2, True, seed)
    ranks_t, n_pos_t = score_models_for_order(means, unique_conds, singles, triples, 3, False, seed)

    # Save tidy curve table
    curve_rows = []
    for order_lbl, rdict, n_pos in [("double", ranks_d, n_pos_d), ("triple", ranks_t, n_pos_t)]:
        for meth, rlist in rdict.items():
            xs, ys = accuracy_curve(rlist, n_pos, max_pct=20.0)
            for k_i, (xv, yv) in enumerate(zip(xs, ys), 1):
                curve_rows.append(
                    {
                        "order": order_lbl,
                        "method": meth,
                        "top_k": k_i,
                        "pct_combinations_evaluated": float(xv),
                        "pct_accuracy": float(yv),
                    }
                )
    pd.DataFrame(curve_rows).to_csv(out_dir / "fig7bc_accuracy_curves.csv", index=False)

    # Plot stacked Figure 7B and Figure 7C matching published style
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 1.0,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 5.8), dpi=300)
    colors = {
        "random": "#999999",
        "average": "#e66161",
        "linear": "#f4a460",
        "kernel ridge": "#76b793",
        "random forest": "#2b7bba",
    }

    # Panel B: double TF (n = 44)
    ax = axes[0]
    x_rand_d = np.linspace(0.0, 20.0, 41)
    ax.plot(x_rand_d, x_rand_d, color=colors["random"], lw=1.4, marker="o", markersize=2.2, label="random")
    for meth in ["average", "linear", "kernel ridge", "random forest"]:
        xs, ys = accuracy_curve(ranks_d[meth], n_pos_d, max_pct=20.0)
        ax.plot(xs, ys, color=colors[meth], lw=1.5, marker="o", markersize=2.6, label=meth)
    ax.set_xlim(0, 20.5)
    ax.set_ylim(0, 103)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("percent combinations evaluated", fontsize=9.5)
    ax.set_ylabel(f"percent accuracy (n = {len(doubles)})", fontsize=9.5)
    ax.set_title("double TF", fontsize=10.5, pad=6)
    ax.text(-0.22, 1.08, "B", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.62), frameon=False, fontsize=9, handlelength=1.2)

    # Panel C: triple TF (n = 3)
    ax = axes[1]
    x_rand_t = np.linspace(0.0, 20.0, 41)
    ax.plot(x_rand_t, x_rand_t, color=colors["random"], lw=1.4, marker="o", markersize=2.2, label="random")
    for meth in ["average", "linear"]:
        xs, ys = accuracy_curve(ranks_t[meth], n_pos_t, max_pct=20.0)
        ax.plot(xs, ys, color=colors[meth], lw=1.5, marker="o", markersize=2.6, label=meth)
    ax.set_xlim(0, 20.5)
    ax.set_ylim(0, 103)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("percent combinations evaluated", fontsize=9.5)
    ax.set_ylabel(f"percent accuracy (n = {len(triples)})", fontsize=9.5)
    ax.set_title("triple TF", fontsize=10.5, pad=6)
    ax.text(-0.22, 1.08, "C", transform=ax.transAxes, fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.72), frameon=False, fontsize=9, handlelength=1.2)

    fig.tight_layout(h_pad=1.6)
    fig.savefig(out_dir / "fig7bc.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig7bc.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    def pct_at_k(rlist: list[int], k: int) -> float:
        return float(100.0 * sum(r <= k for r in rlist) / len(rlist))

    avg_top1 = pct_at_k(ranks_d["average"], 1)
    lin_top1 = pct_at_k(ranks_d["linear"], 1)
    krr_top1 = pct_at_k(ranks_d["kernel ridge"], 1)
    rf_top1 = pct_at_k(ranks_d["random forest"], 1)

    metrics = {
        "n_doubles_evaluated": int(len(doubles)),
        "n_triples_evaluated": int(len(triples)),
        "n_possible_double_combos": int(n_pos_d),
        "n_possible_triple_combos": int(n_pos_t),
        "double_avg_top1_accuracy_pct": avg_top1,
        "double_avg_top2_accuracy_pct": pct_at_k(ranks_d["average"], 2),
        "double_avg_top4_accuracy_pct": pct_at_k(ranks_d["average"], 4),
        "double_avg_top5_accuracy_pct": pct_at_k(ranks_d["average"], 5),
        "double_avg_top20pct_accuracy_pct": pct_at_k(ranks_d["average"], 9),
        "double_lin_top1_accuracy_pct": lin_top1,
        "double_lin_top4_accuracy_pct": pct_at_k(ranks_d["linear"], 4),
        "double_krr_top1_accuracy_pct": krr_top1,
        "double_krr_top4_accuracy_pct": pct_at_k(ranks_d["kernel ridge"], 4),
        "double_rf_top1_accuracy_pct": rf_top1,
        "triple_avg_top1_accuracy_pct": pct_at_k(ranks_t["average"], 1),
        "triple_avg_top2pct_accuracy_pct": pct_at_k(ranks_t["average"], 2),
        "triple_lin_top5pct_accuracy_pct": pct_at_k(ranks_t["linear"], 6),
        "avg_outperforms_regression_top1": bool(avg_top1 > lin_top1 and avg_top1 > krr_top1 and avg_top1 > rf_top1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
