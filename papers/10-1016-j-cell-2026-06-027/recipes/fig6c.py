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
"""Reproduce Figure 6C: 26-cell-type x 10-isoform log2 enrichment heatmap for Figure 6D isoforms."""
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

# Exact printed column order in Figure 6C (Ntrk2-202 before Ntrk2-201; Abl1 before Pcyt1b!)
ISO_6C = [
    "Gphn-201", "Gphn-202",
    "Ntrk2-202", "Ntrk2-201",
    "Abl1-201", "Abl1-209",
    "Pcyt1b-201", "Pcyt1b-202",
    "5031439G07Rik-201", "5031439G07Rik-202",
]
GENE_SEPS = [2, 4, 6, 8]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in ISO_6C]
    obs, X_sub = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", tids)
    mat_raw, _ = compute_fig6bc_enrichment(obs, X_sub, eps=1e-6, global_mode="all_cells")
    mat_clip = np.clip(mat_raw, -5.0, 5.0)

    df_out = pd.DataFrame(np.round(mat_clip, 4), index=ROWS_26, columns=ISO_6C)
    df_out.index.name = "cell_type"
    df_out.to_csv(out_dir / "fig6c_enrichment.csv")

    fig = plt.figure(figsize=(6.9, 6.0), dpi=300, facecolor="white")

    ax = fig.add_axes([0.335, 0.255, 0.545, 0.685])
    im = ax.imshow(mat_clip, cmap=get_fig6bc_cmap(), vmin=-5.0, vmax=5.0, aspect="auto", interpolation="nearest")

    ax.set_yticks(np.arange(len(ROWS_26)))
    ax.set_yticklabels(ROWS_26, fontsize=8.4, color="#111111")
    ax.set_xticks(np.arange(len(ISO_6C)))
    ax.set_xticklabels(ISO_6C, rotation=48, ha="right", rotation_mode="anchor", fontsize=8.8, color="#111111")
    ax.tick_params(axis="both", length=0, pad=3)

    for sp in ax.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.3)
    ax.axhline(14.5, color="#111111", linewidth=1.35)
    for sep_x in GENE_SEPS:
        ax.axvline(sep_x - 0.5, color="#111111", linewidth=1.25)

    ax_b = fig.add_axes([0.045, 0.255, 0.055, 0.685])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(25.5, -0.5)
    ax_b.axis("off")
    for y_top, y_bot, label in [(-0.4, 14.3, "Neurons"), (14.7, 25.4, "Non-neuronal cells")]:
        ax_b.plot([0.88, 0.62, 0.62, 0.88], [y_top, y_top, y_bot, y_bot], color="#333333", lw=0.9)
        ax_b.text(0.28, 0.5 * (y_top + y_bot), label, rotation=90, ha="center", va="center", fontsize=9.8, color="#111111")

    cax = fig.add_axes([0.905, 0.485, 0.032, 0.330])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([])
    cb.outline.set_edgecolor("#111111")
    cb.outline.set_linewidth(1.0)
    fig.text(0.921, 0.825, "≥5", ha="center", va="bottom", fontsize=9.8, color="#111111")
    fig.text(0.921, 0.475, "≤-5", ha="center", va="top", fontsize=9.8, color="#111111")
    fig.text(0.923, 0.335, r"$\log_2$Enrichment", rotation=90, ha="center", va="center", fontsize=10.5, color="#111111")

    def val(row_name: str, iso_name: str) -> float:
        return round(float(mat_clip[ROWS_26.index(row_name), ISO_6C.index(iso_name)]), 4)

    metrics = {
        "panel": "Figure 6C",
        "n_cells_total": int(len(obs)),
        "n_cell_types": len(ROWS_26),
        "n_isoforms": len(ISO_6C),
        "gphn_201_subcortical": val("Subcortical plate & Amyg", "Gphn-201"),
        "gphn_202_nfols": val("NFOLs", "Gphn-202"),
        "ntrk2_202_astrocytes": val("Astrocytes", "Ntrk2-202"),
        "ntrk2_201_pvalb": val("Inhibitory Pvalb", "Ntrk2-201"),
        "abl1_201_nfols": val("NFOLs", "Abl1-201"),
        "abl1_201_microglia": val("Microglia", "Abl1-201"),
        "abl1_209_cortex_it": val("Cortex IT excitatory", "Abl1-209"),
        "pcyt1b_201_subcortical": val("Subcortical plate & Amyg", "Pcyt1b-201"),
        "pcyt1b_202_nfols": val("NFOLs", "Pcyt1b-202"),
        "rik503_201_nfols": val("NFOLs", "5031439G07Rik-201"),
        "rik503_202_hypothalamus": val("Hypothalamus", "5031439G07Rik-202"),
        "ntrk2_astro_vs_neuron_switch": bool(
            val("Astrocytes", "Ntrk2-202") > 1.2 and val("Inhibitory Pvalb", "Ntrk2-201") > 1.2
        ),
        "abl1_nfol_vs_cortex_switch": bool(
            val("NFOLs", "Abl1-201") > 3.0 and val("Cortex IT excitatory", "Abl1-209") > 0.8
        ),
    }

    out_png = out_dir / "fig6c.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, fig6c_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
