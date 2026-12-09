#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
# ]
# ///
"""Reproduce Figure 6D (all-cell and MSN UMAPs with subregion, HD status, and HTT allele overlays)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track2_utils import get_env_paths, load_repeat_sizing, write_outputs


ALLCELLS_COLORS = {
    "Oligo": "#00A878",
    "OPC": "#F4A698",
    "Microglia": "#C0392B",
    "Astrocyte": "#F5DF1E",
    "Ependymal": "#4B5DAA",
    "MSN": "#7A5C3E",
    "PTHLH Int": "#D84A8B",
    "TAC3 Int": "#E88B38",
    "D1/3 granular Int": "#2F80B7",
    "SST/NPY Int": "#B94D9D",
    "CHAT Int": "#9E2A2B",
    "nan": "#74A832",
}

MSN_COLORS = {
    "D1 interface MSN": "#E65F5F",
    "D1 matrix MSN": "#1B7140",
    "D1 outlier MSN": "#FF0052",
    "D1 striosome MSN": "#53BC76",
    "D1/D2 shell MSN": "#ADD8E6",
    "D2 matrix MSN": "#A553BC",
    "D2 striosome MSN": "#DA37C9",
    "D2 outlier MSN": "#E595E5",
    "De-repressed MSN": "#58595B",
}


def _draw_umap_arrows(ax: plt.Axes) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = (x1 - x0) * 0.16
    dy = (y1 - y0) * 0.16
    ox = x0 + (x1 - x0) * 0.03
    oy = y0 + (y1 - y0) * 0.04
    ax.annotate("", xy=(ox + dx, oy), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
    ax.annotate("", xy=(ox, oy + dy), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
    ax.text(ox + dx * 0.5, oy - (y1 - y0) * 0.045, "UMAP1", ha="center", va="top", fontsize=7)
    ax.text(ox - (x1 - x0) * 0.035, oy + dy * 0.5, "UMAP2", ha="right", va="center", rotation=90, fontsize=7)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = get_env_paths()
    rng = np.random.default_rng(seed)

    all_obj = load_seurat_v5(data_dir / "GSE327450_Allcells.rds", layers=(), load_umap=True)
    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=(), load_umap=True)
    rs = load_repeat_sizing(data_dir / "GSE327439_percell_repeat_sizing.csv.gz")

    all_meta = all_obj["meta"].copy()
    all_umap = all_obj["umap"]
    all_ct = all_meta["Celltype"].astype(str)

    msn_meta = msn_obj["meta"].copy()
    msn_umap = msn_obj["umap"]
    msn_meta = msn_meta.join(rs[["cag_repeats_mean_norm", "cag_repeats_mean_exp", "expansion_index"]], how="left")

    has_wt = msn_meta["cag_repeats_mean_norm"].notna() & (msn_meta["cag_repeats_mean_norm"] > 0)
    has_hd = msn_meta["cag_repeats_mean_exp"].notna() & (msn_meta["cag_repeats_mean_exp"] > 0)
    allele = np.where(
        has_wt & has_hd, "Both",
        np.where(has_wt & ~has_hd, "Normal only",
                 np.where(~has_wt & has_hd, "Expanded only", "Neither")),
    )
    msn_meta["allele_class"] = allele

    # Counts & metrics
    all_total = int(len(all_meta))
    all_msn = int((all_ct == "MSN").sum())
    all_na = int((all_ct == "nan").sum())
    msn_total = int(len(msn_meta))
    n_cd = int((msn_meta["region"].astype(str) == "Caudate").sum())
    n_nac = int((msn_meta["region"].astype(str) == "NAc").sum())
    n_hd = int(msn_meta["Comparison_group"].astype(str).str.startswith("HD").sum())
    n_pn = int(msn_meta["Comparison_group"].astype(str).str.startswith("PN").sum())

    # Backing summary table
    summary_rows = []
    for ct, cnt in all_ct.value_counts().items():
        summary_rows.append({"object": "Allcells", "category": "Celltype", "label": ct, "n_nuclei": int(cnt)})
    for ct, cnt in msn_meta["Celltype"].astype(str).value_counts().items():
        summary_rows.append({"object": "MSN", "category": "Celltype", "label": ct, "n_nuclei": int(cnt)})
    for lbl, cnt in pd.Series(allele).value_counts().items():
        summary_rows.append({"object": "MSN", "category": "allele_class", "label": lbl, "n_nuclei": int(cnt)})
    pd.DataFrame(summary_rows).to_csv(out_dir / "fig6d_cell_counts.csv", index=False)

    # Render figure matching fig6d-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(10.2, 8.6), dpi=300, facecolor="white")
    fig.text(0.014, 0.988, "D", fontsize=15.5, fontweight="bold", ha="left", va="top")
    fig.suptitle("UMAPs across cell types and metadata", fontsize=13, fontweight="bold", y=0.985)

    gs = fig.add_gridspec(2, 6, height_ratios=[1.22, 1.0], hspace=0.22, wspace=0.14,
                          left=0.04, right=0.97, top=0.905, bottom=0.03)
    ax1 = fig.add_subplot(gs[0, 0:3])
    ax2 = fig.add_subplot(gs[0, 3:6])
    ax3 = fig.add_subplot(gs[1, 0:2])
    ax4 = fig.add_subplot(gs[1, 2:4])
    ax5 = fig.add_subplot(gs[1, 4:6])

    # (i) Allcells UMAP
    ord1 = rng.permutation(all_total)
    c1 = [ALLCELLS_COLORS.get(x, "#888888") for x in all_ct.iloc[ord1]]
    ax1.scatter(all_umap[ord1, 0], all_umap[ord1, 1], c=c1, s=0.18, alpha=0.65,
                linewidths=0, rasterized=True)
    ax1.set_title(f"(i) Cell class annotation\n{all_total:,} nuclei", fontsize=10, fontweight="bold", pad=4)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # Clean non-overlapping cluster callouts on (i)
    all_label_specs = [
        ("Oligo", "Oligo.", (3.2, 4.4)),
        ("OPC", "OPCs", (-4.8, 2.2)),
        ("nan", "Vascular /\nunclassified", (-4.5, 1.6)),
        ("Microglia", "Microglia", (-3.5, 3.8)),
        ("Astrocyte", "Astrocyte", (0.5, 4.5)),
        ("Ependymal", "Ependymal", (1.2, -3.6)),
        ("MSN", "MSNs", (-4.2, -0.5)),
        ("PTHLH Int", "Interneurons", (5.8, -0.6)),
    ]
    for key, text, (dx, dy) in all_label_specs:
        mask = (all_ct == key).to_numpy()
        if not mask.any():
            continue
        cx, cy = np.median(all_umap[mask, 0]), np.median(all_umap[mask, 1])
        ax1.annotate(
            text, xy=(cx, cy), xytext=(cx + dx, cy + dy),
            fontsize=8.2, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
        )
    ax1.margins(0.14)
    _draw_umap_arrows(ax1)

    # (ii) MSN subtype UMAP
    ord2 = rng.permutation(msn_total)
    msn_ct_s = msn_meta["Celltype"].astype(str)
    # Draw non-derepressed first, then De-repressed on top so it's clearly visible
    is_derep = (msn_ct_s == "De-repressed MSN").to_numpy()
    idx_bg = ord2[~is_derep[ord2]]
    idx_fg = ord2[is_derep[ord2]]
    ax2.scatter(msn_umap[idx_bg, 0], msn_umap[idx_bg, 1],
                c=[MSN_COLORS[x] for x in msn_ct_s.iloc[idx_bg]],
                s=0.65, alpha=0.55, linewidths=0, rasterized=True)
    ax2.scatter(msn_umap[idx_fg, 0], msn_umap[idx_fg, 1],
                c=MSN_COLORS["De-repressed MSN"],
                s=0.95, alpha=0.80, linewidths=0, rasterized=True)
    ax2.set_title(f"(ii) MSN annotation\n{msn_total:,} nuclei (Allcells MSN: {all_msn:,})",
                  fontsize=10, fontweight="bold", pad=4)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)

    msn_label_specs = [
        ("D2 outlier MSN", "D2 outlier", (2.6, 1.0), "black"),
        ("D2 striosome MSN", "D2 strio.", (2.8, -0.4), "black"),
        ("D2 matrix MSN", "D2 matrix", (-3.5, 0.8), "black"),
        ("D1/D2 shell MSN", "D1/2-TAFA1", (2.8, 0.9), "black"),
        ("De-repressed MSN", "de-repressed\nMSNs", (4.5, -1.1), "#C41E3A"),
        ("D1 matrix MSN", "D1 matrix", (-3.5, -1.4), "black"),
        ("D1 striosome MSN", "D1 strio.", (2.6, -1.6), "black"),
        ("D1 interface MSN", "D1 interface", (-1.5, 3.1), "black"),
        ("D1 outlier MSN", "D1 outlier", (1.8, -2.5), "black"),
    ]
    for key, text, (dx, dy), col in msn_label_specs:
        mask = (msn_ct_s == key).to_numpy()
        if not mask.any():
            continue
        cx, cy = np.median(msn_umap[mask, 0]), np.median(msn_umap[mask, 1])
        ax2.annotate(
            text, xy=(cx, cy), xytext=(cx + dx, cy + dy),
            fontsize=8.0, color=col, fontweight=("bold" if col != "black" else "normal"),
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
        )
    ax2.margins(0.14)

    # (iii) Subregion status
    reg_cols = np.where(msn_meta["region"].astype(str) == "Caudate", "#369E9E", "#DF7B2A")
    ax3.scatter(msn_umap[ord2, 0], msn_umap[ord2, 1], c=reg_cols[ord2], s=0.45, alpha=0.55,
                linewidths=0, rasterized=True)
    ax3.set_title("(iii) Subregion status", fontsize=9.8, fontweight="bold", pad=4)
    ax3.set_xticks([]); ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_visible(False)
    h3 = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#369E9E",
                   markeredgecolor="black", markeredgewidth=0.6, label=f"Cd ({round(n_cd/1000)}k)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#DF7B2A",
                   markeredgecolor="black", markeredgewidth=0.6, label=f"NAc ({round(n_nac/1000)}k)"),
    ]
    ax3.legend(handles=h3, loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.3)

    # (iv) HD status
    hd_cols = np.where(msn_meta["Comparison_group"].astype(str).str.startswith("HD"), "#111111", "#999999")
    ax4.scatter(msn_umap[ord2, 0], msn_umap[ord2, 1], c=hd_cols[ord2], s=0.45, alpha=0.55,
                linewidths=0, rasterized=True)
    ax4.set_title("(iv) HD status", fontsize=9.8, fontweight="bold", pad=4)
    ax4.set_xticks([]); ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_visible(False)
    h4 = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#111111",
                   markeredgecolor="black", markeredgewidth=0.6, label=f"HD ({round(n_hd/1000)}k)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="#999999",
                   markeredgecolor="black", markeredgewidth=0.6, label=f"PN ({round(n_pn/1000)}k)"),
    ]
    ax4.legend(handles=h4, loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.3)

    # (v) HTT CAG repeat length allele overlay
    allele_order = [
        ("Neither", "#D6D6D6", 0.45, 0.55),
        ("Normal only", "#2166AC", 4.5, 0.85),
        ("Expanded only", "#D6604D", 4.5, 0.85),
        ("Both", "#8E44AD", 5.5, 0.90),
    ]
    for cls, col, sz, alp in allele_order:
        m = (allele == cls)
        ax5.scatter(msn_umap[m, 0], msn_umap[m, 1], c=col, s=sz, alpha=alp,
                    linewidths=0, rasterized=True)
    ax5.set_title("(v) HTT CAG repeat length", fontsize=9.8, fontweight="bold", pad=4)
    ax5.set_xticks([]); ax5.set_yticks([])
    for sp in ax5.spines.values():
        sp.set_visible(False)
    h5 = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, markerfacecolor="#2166AC",
                   markeredgecolor="black", markeredgewidth=0.5, label="normal allele"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, markerfacecolor="#D6604D",
                   markeredgecolor="black", markeredgewidth=0.5, label="expanded allele"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6.5, markerfacecolor="#8E44AD",
                   markeredgecolor="black", markeredgewidth=0.5, label="both alleles"),
    ]
    ax5.legend(handles=h5, loc="lower right", frameon=False, fontsize=8.0, handletextpad=0.3)

    fig.savefig(out_dir / "fig6d.png", dpi=300)
    fig.savefig(out_dir / "fig6d.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "allcells_total_nuclei": all_total,
        "allcells_msn_count": all_msn,
        "allcells_na_vascular_unclassified_count": all_na,
        "msn_rds_total_nuclei": msn_total,
        "n_msn_subtypes": int(msn_ct_s.nunique()),
        "cd_msn_count": n_cd,
        "nac_msn_count": n_nac,
        "cd_msn_count_k": round(n_cd / 1000.0, 3),
        "nac_msn_count_k": round(n_nac / 1000.0, 3),
        "hd_msn_count": n_hd,
        "pn_msn_count": n_pn,
        "hd_msn_count_k": round(n_hd / 1000.0, 3),
        "allele_normal_only": int((allele == "Normal only").sum()),
        "allele_expanded_only": int((allele == "Expanded only").sum()),
        "allele_both": int((allele == "Both").sum()),
        "allele_neither": int((allele == "Neither").sum()),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig6d",
        panel="Figure 6D",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig6d.png", "fig6d.pdf"],
    )


if __name__ == "__main__":
    main()
