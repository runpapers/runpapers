# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 5I: IN_LMO1/RIC3 marker dotplot across ARX KD, ARX/LMO1 dKD, and NT."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

GENES_13 = [
    "RIC3-DT",
    "RIC3",
    "LMO1",
    "FOXP4",
    "IQCH",
    "IQCH-AS1",
    "TFAP2B",
    "STK32A",
    "EFNA5",
    "SDK2",
    "ST8SIA5",
    "ARX",
    "ZBTB16",
]

CONDS = [
    ("ARX", "ARX"),
    ("ARX,LMO1", "dKD"),
    ("non-targeting", "NT"),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad")
    keep_targets = [c[0] for c in CONDS]
    sub = adata[
        (adata.obs["species"].astype(str) == "human")
        & (adata.obs["Gene_target"].astype(str).isin(keep_targets))
    ].copy()

    # Match DEG_dKD_DEseq2.ipynb cell 8: normalize_total(target_sum=1e4) + log1p
    X = sub.X.tocsr().astype(np.float64, copy=True)
    rs = np.asarray(X.sum(axis=1)).ravel()
    inv = np.where(rs > 0, 1e4 / rs, 0.0)
    X.data *= np.repeat(inv, np.diff(X.indptr))
    np.log1p(X.data, out=X.data)

    gene_idx = [sub.var_names.get_loc(g) for g in GENES_13]
    M = X[:, gene_idx].toarray()
    gt = sub.obs["Gene_target"].astype(str).values

    mean_mat = np.zeros((len(CONDS), len(GENES_13)), dtype=np.float64)
    frac_mat = np.zeros((len(CONDS), len(GENES_13)), dtype=np.float64)
    counts = {}

    for i, (raw_c, lbl) in enumerate(CONDS):
        m = gt == raw_c
        counts[lbl] = int(m.sum())
        mean_mat[i] = M[m].mean(axis=0)
        frac_mat[i] = (M[m] > 0).mean(axis=0)

    records = []
    for i, (_, lbl) in enumerate(CONDS):
        for j, g in enumerate(GENES_13):
            records.append(
                {
                    "condition": lbl,
                    "n_cells": counts[lbl],
                    "gene": g,
                    "mean_log1p_cp10k": float(mean_mat[i, j]),
                    "frac_expressing": float(frac_mat[i, j]),
                }
            )
    pd.DataFrame(records).to_csv(out_dir / "dkd_marker_dotplot.csv", index=False)

    # Plot matching Figure 5I (legends on top, 3 rows x 13 columns)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.linewidth": 0.75,
        }
    )
    fig = plt.figure(figsize=(6.4, 3.3), dpi=300)
    ax = fig.add_axes([0.11, 0.30, 0.85, 0.36])

    vmax = float(mean_mat.max())
    cmap = plt.get_cmap("Reds")
    norm = Normalize(vmin=0.0, vmax=vmax)
    dot_max = 0.75
    max_area = 290.0

    xs, ys, sizes, cols = [], [], [], []
    for i in range(len(CONDS)):
        for j in range(len(GENES_13)):
            if frac_mat[i, j] > 0.001:
                f = min(frac_mat[i, j], dot_max) / dot_max
                xs.append(j)
                ys.append(i)
                sizes.append(f * max_area)
                cols.append(cmap(norm(mean_mat[i, j])))

    ax.scatter(xs, ys, s=sizes, c=cols, edgecolors="black", linewidths=0.65, zorder=3)
    ax.set_xlim(-0.7, len(GENES_13) - 0.3)
    ax.set_ylim(len(CONDS) - 0.5, -0.5)
    ax.set_xticks(range(len(GENES_13)))
    ax.set_xticklabels(GENES_13, rotation=90, fontstyle="italic", fontsize=9.5)
    ax.set_yticks(range(len(CONDS)))
    ax.set_yticklabels([c[1] for c in CONDS], fontsize=10)

    # Top colorbar ("Mean expression")
    cax = fig.add_axes([0.27, 0.78, 0.22, 0.045])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, vmax])
    cb.set_ticklabels(["Low", "High"])
    cb.ax.tick_params(labelsize=8.5, length=2)
    fig.text(0.38, 0.885, "Mean\nexpression", ha="center", va="center", fontsize=9.5)

    # Top size legend ("Expression (%)")
    ax_sz = fig.add_axes([0.55, 0.71, 0.28, 0.22])
    ax_sz.axis("off")
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)
    ax_sz.text(0.5, 0.88, "Expression (%)", ha="center", va="center", fontsize=9.5)
    pct_ticks = [20, 40, 60, 80, 100]
    lx = np.linspace(0.14, 0.86, len(pct_ticks))
    for x0, pct in zip(lx, pct_ticks):
        ax_sz.scatter([x0], [0.54], s=[(pct / 100.0) * max_area * 0.75], color="#999999", edgecolors="black", linewidths=0.7)
        ax_sz.text(x0, 0.26, str(pct), ha="center", va="top", rotation=45, fontsize=8)

    fig.savefig(out_dir / "fig5i.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5i.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    idx_lmo1 = GENES_13.index("LMO1")
    idx_ric3 = GENES_13.index("RIC3")
    idx_efna5 = GENES_13.index("EFNA5")
    idx_arx = GENES_13.index("ARX")

    partial_order = bool(
        (mean_mat[0, idx_lmo1] > mean_mat[1, idx_lmo1] > mean_mat[2, idx_lmo1])
        and (mean_mat[0, idx_ric3] > mean_mat[1, idx_ric3] > mean_mat[2, idx_ric3])
        and (mean_mat[0, idx_efna5] > mean_mat[1, idx_efna5] > mean_mat[2, idx_efna5])
    )
    arx_lower = bool(
        (mean_mat[2, idx_arx] > mean_mat[0, idx_arx])
        and (mean_mat[2, idx_arx] > mean_mat[1, idx_arx])
    )

    metrics = {
        "n_marker_genes": len(GENES_13),
        "n_arx_cells": counts["ARX"],
        "n_dkd_cells": counts["dKD"],
        "n_nt_cells": counts["NT"],
        "lmo1_mean_arx": float(mean_mat[0, idx_lmo1]),
        "lmo1_mean_dkd": float(mean_mat[1, idx_lmo1]),
        "lmo1_mean_nt": float(mean_mat[2, idx_lmo1]),
        "ric3_mean_arx": float(mean_mat[0, idx_ric3]),
        "ric3_mean_dkd": float(mean_mat[1, idx_ric3]),
        "ric3_mean_nt": float(mean_mat[2, idx_ric3]),
        "efna5_mean_arx": float(mean_mat[0, idx_efna5]),
        "efna5_mean_dkd": float(mean_mat[1, idx_efna5]),
        "efna5_mean_nt": float(mean_mat[2, idx_efna5]),
        "arx_mean_arx": float(mean_mat[0, idx_arx]),
        "arx_mean_dkd": float(mean_mat[1, idx_arx]),
        "arx_mean_nt": float(mean_mat[2, idx_arx]),
        "key_markers_partial_rescue_order": partial_order,
        "arx_knockdown_lower_than_nt": arx_lower,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
