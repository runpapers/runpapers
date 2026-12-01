# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 1F: Cluster marker dotplot and cell-count barplot across 11 supervised cell types."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import (
    SUPERVISED_ORDER,
    data_out_dirs,
    read_h5ad_gene_log1p_norm,
    read_h5ad_meta,
    write_metrics,
)

MARKER_GENES = [
    "HMGB2", "GLI3", "HOPX", "EOMES", "SSTR2", "NEUROD6",
    "DLX2", "ST18", "SCGN", "OLIG2", "EBF1", "AIF1",
]


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    h5_path = data_dir / "GSE284197_screen.h5ad"

    obs, _, _, _ = read_h5ad_meta(h5_path, obs_cols=["supervised_name"])
    expr = read_h5ad_gene_log1p_norm(h5_path, MARKER_GENES, target_sum=1e4, exclude_highly_expressed=True)

    sn = obs["supervised_name"].astype(str)
    counts = sn.value_counts().reindex(SUPERVISED_ORDER, fill_value=0)

    mean_mat = pd.DataFrame(index=SUPERVISED_ORDER, columns=MARKER_GENES, dtype=float)
    frac_mat = pd.DataFrame(index=SUPERVISED_ORDER, columns=MARKER_GENES, dtype=float)
    for ct in SUPERVISED_ORDER:
        sub = expr.loc[(sn == ct).to_numpy()]
        mean_mat.loc[ct] = sub.mean(axis=0)
        frac_mat.loc[ct] = (sub > 0).mean(axis=0)

    # Scanpy standard_scale='var': min-max scale each gene column across clusters to [0, 1]
    scaled = mean_mat.copy()
    for g in MARKER_GENES:
        lo, hi = float(scaled[g].min()), float(scaled[g].max())
        scaled[g] = (scaled[g] - lo) / (hi - lo) if hi > lo else 0.0

    # Save tidy dotplot table
    rows = []
    for ct in SUPERVISED_ORDER:
        for g in MARKER_GENES:
            rows.append({
                "supervised_name": ct,
                "gene": g,
                "n_cells": int(counts[ct]),
                "mean_log1p": float(mean_mat.loc[ct, g]),
                "scaled_mean": float(scaled.loc[ct, g]),
                "pct_expressing": float(frac_mat.loc[ct, g] * 100.0),
            })
    pd.DataFrame(rows).to_csv(out_dir / "fig1f_dotplot_values.csv", index=False)

    # Plot: left dotplot + right horizontal cell-count barplot + top legends
    fig = plt.figure(figsize=(6.4, 5.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.18, 1.0], width_ratios=[3.6, 1.1], hspace=0.12, wspace=0.06)

    ax_dot = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1], sharey=ax_dot)

    n_rows, n_cols = len(SUPERVISED_ORDER), len(MARKER_GENES)
    xs, ys, sizes, cols = [], [], [], []
    cmap = plt.get_cmap("Reds")
    for r, ct in enumerate(SUPERVISED_ORDER):
        for c, g in enumerate(MARKER_GENES):
            xs.append(c)
            ys.append(r)
            # Scanpy dot_max=0.6
            f = min(float(frac_mat.loc[ct, g]), 0.6) / 0.6
            sizes.append(max(2.0, (f ** 1.2) * 145.0))
            cols.append(cmap(float(scaled.loc[ct, g])))

    ax_dot.scatter(xs, ys, s=sizes, c=cols, edgecolors="black", linewidths=0.5)
    ax_dot.set_xlim(-0.7, n_cols - 0.3)
    ax_dot.set_ylim(n_rows - 0.5, -0.5)
    ax_dot.set_xticks(range(n_cols))
    ax_dot.set_xticklabels(MARKER_GENES, rotation=90, fontsize=8.5, fontstyle="italic")
    ax_dot.set_yticks(range(n_rows))
    ax_dot.set_yticklabels(SUPERVISED_ORDER, fontsize=8.5)
    ax_dot.tick_params(axis="both", length=3)
    for spine in ax_dot.spines.values():
        spine.set_linewidth(0.7)
    ax_dot.text(-0.22, 1.06, "f", transform=ax_dot.transAxes, fontsize=12, fontweight="bold", va="top")

    # Right cell-count barplot
    y_pos = np.arange(n_rows)
    bar_vals = [int(counts[ct]) for ct in SUPERVISED_ORDER]
    ax_bar.barh(y_pos, bar_vals, height=0.65, color="#F2726B", edgecolor="#8C1D18", linewidth=0.5)
    max_c = max(bar_vals)
    ax_bar.set_xlim(0, max_c * 1.65)
    for r, v in enumerate(bar_vals):
        lbl = f"{v:,}" if v < 100 else f"{int(round(v, -2)):,}"
        ax_bar.text(v + max_c * 0.05, r, lbl, va="center", ha="left", fontsize=7.5)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ("top", "right", "bottom"):
        ax_bar.spines[sp].set_visible(False)
    ax_bar.spines["left"].set_linewidth(0.7)

    # Top legends: Expression (%) dot sizes & Mean expression Reds colorbar
    ax_leg = fig.add_subplot(gs[0, :])
    ax_leg.axis("off")
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.text(0.32, 0.85, "Expression (%)", ha="center", va="center", fontsize=8)
    for i, pct in enumerate([20, 40, 60, 80, 100]):
        frac_v = min(pct / 100.0, 0.6) / 0.6
        # Show progressive size steps across 20..100 for legend clarity
        s_leg = max(6.0, ((pct / 100.0) ** 1.2) * 145.0)
        xp = 0.21 + i * 0.055
        ax_leg.scatter([xp], [0.42], s=s_leg, c="#9E9E9E", edgecolors="black", linewidths=0.5)
        ax_leg.text(xp, 0.02, str(pct), ha="center", va="bottom", fontsize=7, rotation=45)

    cax = fig.add_axes([0.58, 0.84, 0.22, 0.025])
    sm = plt.cm.ScalarMappable(cmap="Reds", norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=7.5, length=0)
    cbar.ax.set_title("Mean expression", fontsize=8, pad=4)

    fig.savefig(out_dir / "fig1f.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "n_marker_genes": len(MARKER_GENES),
            "rg_div_cells": int(counts["RG_DIV"]),
            "rg_astro_cells": int(counts["RG-Astro"]),
            "ipc_en_cells": int(counts["IPC_EN"]),
            "en_imn_cells": int(counts["EN_ImN"]),
            "en_cells": int(counts["EN"]),
            "ipc_in_cells": int(counts["IPC_IN"]),
            "in_cells": int(counts["IN"]),
            "opc_oligo_cells": int(counts["OPC-Oligo"]),
            "vasc_cells": int(counts["Vasc"]),
            "mg_cells": int(counts["MG"]),
            "technical_cells": int(counts["Technical"]),
        },
    )


if __name__ == "__main__":
    main()
