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
"""Reproduce Figure 1I: Per-sgRNA DESeq2 knockdown efficiency dotplot from Supplementary Table 4."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import TARGET_44_TFS, data_out_dirs, load_xlsx_table, write_metrics

GUIDE_ORDER = ["g1", "g2", "g3", "g4", "g5", "g6"]


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))
    rng = np.random.default_rng(seed)

    df = load_xlsx_table(
        data_dir / "41586_2025_9997_MOESM1_ESM.xlsx",
        "TableS4. KD efficiency",
        header_row=1,
    )
    df["log2FC"] = pd.to_numeric(df["log2FC"], errors="coerce")
    df["pvalue"] = pd.to_numeric(df["pvalue"], errors="coerce")
    df["guide"] = df["guide"].astype(str).str.strip()
    df["gene"] = df["gene"].astype(str).str.strip()

    # Lowest log2FC across cell classes per sgRNA (Methods & plot_misc1.Rmd)
    min_df = df.sort_values("log2FC").drop_duplicates("guide", keep="first").copy()
    min_df["guide_slot"] = min_df["guide"].str.split("_").str[-1]
    min_df["expr_pct_to_nt"] = (2.0 ** min_df["log2FC"]) * 100.0
    min_df["kd_pct"] = 100.0 - min_df["expr_pct_to_nt"]
    min_df["significant"] = min_df["pvalue"] < 0.05
    min_df["active"] = min_df["log2FC"] <= -0.4
    min_df = min_df.sort_values(["gene", "guide_slot"]).reset_index(drop=True)
    min_df.to_csv(out_dir / "fig1i_kd_efficiency.csv", index=False)

    active_df = min_df[min_df["active"]]
    inactive_df = min_df[~min_df["active"]]
    med_residual = float(active_df["expr_pct_to_nt"].median())
    med_kd = float(active_df["kd_pct"].median())

    cmap = plt.get_cmap("inferno")
    guide_colors = {g: cmap(i / (len(GUIDE_ORDER) - 1) * 0.92 + 0.04) for i, g in enumerate(GUIDE_ORDER)}

    fig, ax = plt.subplots(figsize=(10.5, 2.7), dpi=300)
    tf_to_x = {tf: i for i, tf in enumerate(TARGET_44_TFS)}

    # Per-TF mean crossbar
    for tf, grp in min_df.groupby("gene"):
        if tf not in tf_to_x:
            continue
        x0 = tf_to_x[tf]
        m = float(grp["expr_pct_to_nt"].mean())
        ax.plot([x0 - 0.34, x0 + 0.34], [m, m], color="black", linewidth=0.9, zorder=2)

    # Jittered dots filled by sgRNA slot, black border for P < 0.05 else lightgrey
    xs = np.array([tf_to_x[g] for g in min_df["gene"]], dtype=float)
    xs = xs + rng.uniform(-0.14, 0.14, size=len(xs))
    ys = min_df["expr_pct_to_nt"].to_numpy()
    fills = [guide_colors.get(s, "#888888") for s in min_df["guide_slot"]]
    edges = ["black" if sig else "#BFBFBF" for sig in min_df["significant"]]

    ax.scatter(xs, ys, s=26, c=fills, edgecolors=edges, linewidths=0.85, zorder=3)
    ax.axhline(75.0, color="black", linestyle="--", linewidth=0.85, zorder=1)

    ax.set_xlim(-0.7, len(TARGET_44_TFS) - 0.3)
    ax.set_ylim(0, 152)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("Expression to NT (%)", fontsize=8.5)
    ax.set_xticks(range(len(TARGET_44_TFS)))
    ax.set_xticklabels(TARGET_44_TFS, rotation=90, fontsize=7.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.07, 1.08, "i", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    sig_handle = plt.Line2D([0], [0], marker="o", linestyle="", markersize=5.5,
                            markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.9, label="P < 0.05")
    ax.legend(handles=[sig_handle], title="Significance", title_fontsize=7.5, fontsize=7.5,
              loc="upper right", frameon=False)

    fig.savefig(out_dir / "fig1i.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "n_tfs_evaluated": int(min_df["gene"].nunique()),
            "n_targeting_sgrnas_evaluated": int(len(min_df)),
            "n_inactive_sgrnas": int(len(inactive_df)),
            "n_active_sgrnas": int(len(active_df)),
            "median_active_kd_pct": round(med_kd, 2),
            "median_active_residual_pct": round(med_residual, 2),
            "inactive_sgrna_list": sorted(inactive_df["guide"].tolist()),
        },
    )


if __name__ == "__main__":
    main()
