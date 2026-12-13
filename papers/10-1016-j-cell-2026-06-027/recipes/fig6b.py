# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
# ]
# ///
"""Reproduce Figure 6B: 26-cell-type x 11-isoform log2 enrichment heatmap for Figure 6A isoforms."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _trackc_iso_arch import (
    ROWS_26,
    compute_fig6bc_enrichment,
    get_fig6bc_cmap,
    load_cellxgene_iso_columns,
    load_iso_codebook3,
    write_metrics,
)

# Exact printed column order in Figure 6B (Mef2c 218/210/226; Lmo7 205/201; Grb10 203/201)
ISO_6B = [
    "Mef2c-218", "Mef2c-210", "Mef2c-226",
    "Tcf7l2-205", "Tcf7l2-209",
    "Lmo7-205", "Lmo7-201",
    "Grb10-203", "Grb10-201",
    "Tcf4-204", "Tcf4-207",
]
GENE_SEPS = [3, 5, 7, 9]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in ISO_6B]
    obs, X_sub = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", tids)
    mat_raw, row_counts = compute_fig6bc_enrichment(obs, X_sub, eps=1e-6, global_mode="all_cells")
    mat_clip = np.clip(mat_raw, -5.0, 5.0)

    df_out = pd.DataFrame(np.round(mat_clip, 4), index=ROWS_26, columns=ISO_6B)
    df_out.index.name = "cell_type"
    df_out.to_csv(out_dir / "fig6b_enrichment.csv")

    fig = plt.figure(figsize=(6.9, 5.8), dpi=300, facecolor="white")

    ax = fig.add_axes([0.335, 0.215, 0.545, 0.720])
    im = ax.imshow(mat_clip, cmap=get_fig6bc_cmap(), vmin=-5.0, vmax=5.0, aspect="auto", interpolation="nearest")

    ax.set_yticks(np.arange(len(ROWS_26)))
    ax.set_yticklabels(ROWS_26, fontsize=8.4, color="#111111")
    ax.set_xticks(np.arange(len(ISO_6B)))
    ax.set_xticklabels(ISO_6B, rotation=48, ha="right", rotation_mode="anchor", fontsize=9.0, color="#111111")
    ax.tick_params(axis="both", length=0, pad=3)

    # Thick black border, Neurons / Non-neuronal separator (row 15), and vertical gene separators
    for sp in ax.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.3)
    ax.axhline(14.5, color="#111111", linewidth=1.35)
    for sep_x in GENE_SEPS:
        ax.axvline(sep_x - 0.5, color="#111111", linewidth=1.25)

    # Left brackets for Neurons (rows 0..14) and Non-neuronal cells (rows 15..25)
    ax_b = fig.add_axes([0.045, 0.215, 0.055, 0.720])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(25.5, -0.5)
    ax_b.axis("off")
    for y_top, y_bot, label in [(-0.4, 14.3, "Neurons"), (14.7, 25.4, "Non-neuronal cells")]:
        ax_b.plot([0.88, 0.62, 0.62, 0.88], [y_top, y_top, y_bot, y_bot], color="#333333", lw=0.9)
        ax_b.text(0.28, 0.5 * (y_top + y_bot), label, rotation=90, ha="center", va="center", fontsize=9.8, color="#111111")

    # Right colorbar matching printed >=5 / <=-5 style
    cax = fig.add_axes([0.905, 0.455, 0.032, 0.340])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([])
    cb.outline.set_edgecolor("#111111")
    cb.outline.set_linewidth(1.0)
    fig.text(0.921, 0.805, "≥5", ha="center", va="bottom", fontsize=9.8, color="#111111")
    fig.text(0.921, 0.445, "≤-5", ha="center", va="top", fontsize=9.8, color="#111111")
    fig.text(0.923, 0.300, r"$\log_2$Enrichment", rotation=90, ha="center", va="center", fontsize=10.5, color="#111111")

    def val(row_name: str, iso_name: str) -> float:
        return round(float(mat_clip[ROWS_26.index(row_name), ISO_6B.index(iso_name)]), 4)

    metrics = {
        "panel": "Figure 6B",
        "n_cells_total": int(len(obs)),
        "n_cell_types": len(ROWS_26),
        "n_isoforms": len(ISO_6B),
        "mef2c_218_cortex_it": val("Cortex IT excitatory", "Mef2c-218"),
        "mef2c_210_cortex_it": val("Cortex IT excitatory", "Mef2c-210"),
        "mef2c_226_cortex_it": val("Cortex IT excitatory", "Mef2c-226"),
        "tcf7l2_209_thalamus": val("Thalamus", "Tcf7l2-209"),
        "tcf7l2_205_nfols": val("NFOLs", "Tcf7l2-205"),
        "lmo7_205_olfactory": val("Olfactory Areas", "Lmo7-205"),
        "lmo7_201_thalamus": val("Thalamus", "Lmo7-201"),
        "grb10_203_midbrain": val("Midbrain", "Grb10-203"),
        "grb10_201_choroid_plexus": val("Choroid Plexus", "Grb10-201"),
        "grb10_201_pericytes": val("Pericytes", "Grb10-201"),
        "tcf4_207_pvalb": val("Inhibitory Pvalb", "Tcf4-207"),
        "tcf4_207_thalamus": val("Thalamus", "Tcf4-207"),
        "mef2c_218_dg_gt_ca1": bool(val("Hippocampus DG", "Mef2c-218") > val("Hippocampus CA1", "Mef2c-218")),
        "tcf7l2_209_thalamus_gt_cortex_it": bool(val("Thalamus", "Tcf7l2-209") > val("Cortex IT excitatory", "Tcf7l2-209") + 5.0),
        "grb10_switch_cp_vs_hypothalamus": bool(
            val("Choroid Plexus", "Grb10-201") > 2.5 and val("Hypothalamus", "Grb10-203") > 1.5
        ),
    }

    out_png = out_dir / "fig6b.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, fig6b_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
