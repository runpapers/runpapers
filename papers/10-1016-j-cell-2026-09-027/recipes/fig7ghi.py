#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "opencv-python-headless",
#   "pandas>=2.2,<3",
#   "scikit-learn",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure 7G, 7H, and 7I (Human DL-VM gradient donut and HMBA snRNA-seq cell-type streamplots)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np

from _spatial_common import (
    HMBA_CLASS_COLORS_12,
    HMBA_CLASS_ORDER_12,
    compute_hmba_human_class_fractions,
    compute_human_dlvm_table,
    save_metrics,
)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = compute_human_dlvm_table(data_dir, seed=42)

    # Consistent DL-VM gradient genes across 3 human Stereo-seq donors (std < 0.12 per author Cell 127)
    consistent = df[df["std_r"] < 0.12].copy()
    dl_donut = consistent[consistent["mean_r"] > 0.2]
    vm_donut = consistent[consistent["mean_r"] < -0.2]
    n_dl = int(len(dl_donut))
    n_vm = int(len(vm_donut))
    n_tot = max(n_dl + n_vm, 1)
    pct_vm = 100.0 * n_vm / n_tot
    pct_dl = 100.0 * n_dl / n_tot

    # Also compute STAR Methods std < 0.2 sensitivity check
    consistent_02 = df[df["std_r"] < 0.20]
    n_dl_02 = int((consistent_02["mean_r"] > 0.2).sum())
    n_vm_02 = int((consistent_02["mean_r"] < -0.2).sum())
    pct_vm_02 = 100.0 * n_vm_02 / max(n_dl_02 + n_vm_02, 1)
    pct_dl_02 = 100.0 * n_dl_02 / max(n_dl_02 + n_vm_02, 1)

    # Streamplot gene subsets: VM genes (mean_r < -0.6, ordered from -0.6 toward most negative) and DL genes (mean_r > 0.4, ordered ascending)
    vm_stream = consistent[consistent["mean_r"] < -0.6].sort_values("mean_r", ascending=False)
    dl_stream = consistent[consistent["mean_r"] > 0.4].sort_values("mean_r", ascending=True)
    # Fallback if threshold yields very few genes
    if len(dl_stream) < 10:
        dl_stream = consistent[consistent["mean_r"] > 0.2].sort_values("mean_r", ascending=True)

    query_genes = list(dict.fromkeys(list(vm_stream.index) + list(dl_stream.index)))
    frac_df = compute_hmba_human_class_fractions(data_dir, query_genes, class_order=HMBA_CLASS_ORDER_12, mode="nz_share")

    vm_genes_valid = [g for g in vm_stream.index if g in frac_df.columns]
    dl_genes_valid = [g for g in dl_stream.index if g in frac_df.columns]

    vm_mat = frac_df[vm_genes_valid].values
    dl_mat = frac_df[dl_genes_valid].values

    fig = plt.figure(figsize=(14.5, 5.2), dpi=300)
    gs = gridspec.GridSpec(2, 3, width_ratios=[0.95, 1.85, 0.58], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.38, figure=fig)

    # Panel 7G: Donut chart
    ax_g = fig.add_subplot(gs[:, 0])
    wedges, _ = ax_g.pie(
        [pct_vm, pct_dl],
        colors=["#00cfe8", "#9b4dca"],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 1.2},
    )
    ax_g.text(0.0, 0.06, "Human\ngradient genes", ha="center", va="center", fontsize=9.0, fontweight="bold")
    ax_g.text(0.0, -0.18, f"n = {n_dl + n_vm:,}", ha="center", va="center", fontsize=8.0, color="#444444")
    ax_g.text(-1.12, -0.96, f"VM-enriched\n{pct_vm:.2f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#008fa3")
    ax_g.text(1.02, 0.90, f"DL-enriched\n{pct_dl:.2f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#7a2fa8")
    ax_g.set_title("Human DL–VM gene polarity", fontsize=10.5, fontweight="bold", pad=8)
    ax_g.text(-0.18, 1.06, "G", transform=ax_g.transAxes, fontsize=16, fontweight="bold", va="top")

    # Panel 7H: VM-enriched gradient genes streamplot
    ax_h = fig.add_subplot(gs[0, 1])
    colors_12 = [HMBA_CLASS_COLORS_12[c] for c in HMBA_CLASS_ORDER_12]
    ax_h.stackplot(np.arange(len(vm_genes_valid)), vm_mat, colors=colors_12, linewidth=0)
    ax_h.set_xlim(0, max(len(vm_genes_valid) - 1, 1))
    ax_h.set_ylim(0.0, 1.0)
    ax_h.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_h.set_xticks([])
    ax_h.set_ylabel("Cell-type fraction", fontsize=8.5)
    ax_h.set_xlabel(f"VM-enriched gradient genes (n = {len(vm_genes_valid)}; r < -0.6)", fontsize=8.5)
    ax_h.set_title("Cell-class composition of ventromedial gradient genes", fontsize=9.5, fontweight="bold", pad=4)
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)
    ax_h.text(-0.14, 1.15, "H", transform=ax_h.transAxes, fontsize=16, fontweight="bold", va="top")

    # Panel 7I: DL-enriched gradient genes streamplot
    ax_i = fig.add_subplot(gs[1, 1])
    ax_i.stackplot(np.arange(len(dl_genes_valid)), dl_mat, colors=colors_12, linewidth=0)
    ax_i.set_xlim(0, max(len(dl_genes_valid) - 1, 1))
    ax_i.set_ylim(0.0, 1.0)
    ax_i.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax_i.set_xticks([])
    ax_i.set_ylabel("Cell-type fraction", fontsize=8.5)
    ax_i.set_xlabel(f"DL-enriched gradient genes (n = {len(dl_genes_valid)}; r > 0.4)", fontsize=8.5)
    ax_i.set_title("Cell-class composition of dorsolateral gradient genes", fontsize=9.5, fontweight="bold", pad=4)
    ax_i.spines["top"].set_visible(False)
    ax_i.spines["right"].set_visible(False)
    ax_i.text(-0.14, 1.15, "I", transform=ax_i.transAxes, fontsize=16, fontweight="bold", va="top")

    # Shared 12-class legend on right
    ax_leg = fig.add_subplot(gs[:, 2])
    ax_leg.axis("off")
    handles = [Patch(facecolor=HMBA_CLASS_COLORS_12[c], label=c) for c in HMBA_CLASS_ORDER_12]
    ax_leg.legend(handles=handles, title="Major cell classes", loc="center left", frameon=False, fontsize=8.0, title_fontsize=9.0)

    fig.savefig(out_dir / "fig7ghi.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    vm_class_means = {c: round(float(frac_df.loc[c, vm_genes_valid].mean()), 4) for c in HMBA_CLASS_ORDER_12}
    dl_class_means = {c: round(float(frac_df.loc[c, dl_genes_valid].mean()), 4) for c in HMBA_CLASS_ORDER_12}

    save_metrics(
        out_dir,
        {
            "recipe": "fig7ghi",
            "n_genes_3section_common": int(len(df)),
            "n_consistent_std_lt_0_12": int(len(consistent)),
            "human_vm_n_std012": n_vm,
            "human_dl_n_std012": n_dl,
            "human_vm_pct": round(pct_vm, 2),
            "human_dl_pct": round(pct_dl, 2),
            "human_vm_pct_std020": round(pct_vm_02, 2),
            "human_dl_pct_std020": round(pct_dl_02, 2),
            "vm_stream_n_genes": len(vm_genes_valid),
            "dl_stream_n_genes": len(dl_genes_valid),
            "vm_mean_class_fractions": vm_class_means,
            "dl_mean_class_fractions": dl_class_means,
            "vm_cn_lge_gaba_mean_share": vm_class_means["CN LGE GABA"],
            "dl_opc_oligo_mean_share": dl_class_means["OPC-Oligo"],
            "dl_cn_lge_gaba_mean_share": dl_class_means["CN LGE GABA"],
        },
    )


if __name__ == "__main__":
    main()
