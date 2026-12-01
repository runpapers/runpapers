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
"""Reproduce Figure 1E: Feature UMAPs of HOPX, MKI67, NEUROD2, DLX2, and BCAS1."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import data_out_dirs, read_h5ad_gene_log1p_norm, read_h5ad_meta, write_metrics

MARKERS = ["HOPX", "MKI67", "NEUROD2", "DLX2", "BCAS1"]


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    h5_path = data_dir / "GSE284197_screen.h5ad"

    obs, obsm, _, _ = read_h5ad_meta(
        h5_path,
        obs_cols=["class", "supervised_name"],
        obsm_keys=["X_umap"],
    )
    umap = obsm["X_umap"]
    expr = read_h5ad_gene_log1p_norm(h5_path, MARKERS, target_sum=1e4, exclude_highly_expressed=True)

    fig, axes = plt.subplots(5, 1, figsize=(2.6, 8.8), dpi=300)
    plt.subplots_adjust(left=0.18, right=0.96, top=0.96, bottom=0.02, hspace=0.18)

    for ax, gene in zip(axes, MARKERS):
        vals = expr[gene].to_numpy()
        # Plot highest-expressing cells on top like Scanpy sort_order=True
        ord_idx = np.argsort(vals, kind="mergesort")
        vmax = float(np.percentile(vals, 99.5)) if np.any(vals > 0) else 1.0
        vmax = max(vmax, 1e-6)
        sc = ax.scatter(
            umap[ord_idx, 0],
            umap[ord_idx, 1],
            c=np.clip(vals[ord_idx] / vmax, 0.0, 1.0),
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=0.16,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(gene, fontsize=9, fontweight="bold", pad=2)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    axes[0].text(-0.18, 1.06, "e", transform=axes[0].transAxes, fontsize=12, fontweight="bold", va="top")

    cax = fig.add_axes([0.08, 0.04, 0.045, 0.16])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=7.5, length=0)
    cbar.outline.set_visible(False)

    fig.savefig(out_dir / "fig1e.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Verify marker specificity by class and supervised_name
    cls_means = expr.groupby(obs["class"].astype(str).to_numpy()).mean()
    sn_means = expr.groupby(obs["supervised_name"].astype(str).to_numpy()).mean()
    coexpr = (expr["HOPX"] * expr["MKI67"]).groupby(obs["supervised_name"].astype(str).to_numpy()).mean()
    cls_means.to_csv(out_dir / "fig1e_class_means.csv")
    sn_means.to_csv(out_dir / "fig1e_celltype_means.csv")

    write_metrics(
        out_dir,
        {
            "n_marker_genes_plotted": len(MARKERS),
            "hopx_top_class_is_rg": str(cls_means["HOPX"].idxmax()) == "Radial Glia",
            "mki67_top_celltype_is_rg_div": str(sn_means["MKI67"].idxmax()) == "RG_DIV",
            "hopx_mki67_coexpr_top_is_rg_div": str(coexpr.idxmax()) == "RG_DIV",
            "neurod2_top_class_is_en": str(cls_means["NEUROD2"].idxmax()) == "Excitatory Neurons",
            "dlx2_top_class_is_in": str(cls_means["DLX2"].idxmax()) == "Inhibitory Neurons",
            "bcas1_top_class_is_oligo": str(cls_means["BCAS1"].idxmax()) == "Oligodendrocytes",
        },
    )


if __name__ == "__main__":
    main()
