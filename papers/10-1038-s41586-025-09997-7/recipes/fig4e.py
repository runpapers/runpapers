# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 4E: Ridge plots of clonal pseudotime distributions across GW16-GW22 in NT clones."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _clonal_pseudotime import DONORS_8, STAGES_6, compute_clonal_pseudotime

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    pt_all, _, _ = compute_clonal_pseudotime(
        np.asarray(hc.obsm["X_umap"], dtype=np.float64),
        hc.obs["Clonal cluster"].astype(str).to_numpy(),
        seed=1234,
    )

    obs = hc.obs.copy()
    obs["batch"] = obs["batch"].astype(str)
    obs["stage"] = obs["batch"].str.split("#").str[0]
    obs["Gene_target"] = obs["Gene_target"].astype(str)
    obs["pseudotime"] = pt_all

    nt = obs[obs["batch"].isin(DONORS_8) & (obs["Gene_target"] == "non-targeting")].copy()

    x_grid = np.linspace(-2.5, 14.5, 400)
    summary_rows = []

    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    overlap_scale = 5.4
    y_step = 0.28

    # Plot from top stage (GW22) down to bottom (GW16) so lower curves sit in front (ggridges)
    stage_medians = {}
    for idx, st in enumerate(STAGES_6):
        vals = nt.loc[nt["stage"] == st, "pseudotime"].to_numpy(dtype=float)
        stage_medians[st] = float(np.median(vals))
        summary_rows.append({
            "stage": st,
            "n_nt_clones": int(len(vals)),
            "median_pseudotime": round(float(np.median(vals)), 4),
            "mean_pseudotime": round(float(np.mean(vals)), 4),
            "iqr_pseudotime": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
        })

    for idx in range(len(STAGES_6) - 1, -1, -1):
        st = STAGES_6[idx]
        vals = nt.loc[nt["stage"] == st, "pseudotime"].to_numpy(dtype=float)
        kde = gaussian_kde(vals, bw_method=0.26)
        dens = kde(x_grid) * overlap_scale
        base = idx * y_step
        ax.fill_between(x_grid, base, base + dens, color="#d3d3d3", alpha=0.72, zorder=10 - idx)
        ax.plot(x_grid, base + dens, color="#111111", lw=0.95, zorder=10 - idx + 0.1)
        ax.axhline(base, color="#bdbdbd", lw=0.5, zorder=0)

    ax.set_yticks([i * y_step for i in range(len(STAGES_6))])
    ax.set_yticklabels(STAGES_6, fontsize=9)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xticklabels(["0", "4", "8", "12"], fontsize=8.5)
    ax.set_xlim(-2.2, 13.8)
    ax.set_ylim(-0.05, (len(STAGES_6) - 1) * y_step + 1.15)
    ax.set_xlabel("Pseudotime", fontsize=9.5)
    ax.xaxis.grid(True, color="#e0e0e0", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", length=0)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4e.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4e.pdf")
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "stage_pseudotime_summary.csv", index=False)

    med_vec = [stage_medians[s] for s in STAGES_6]
    rho = float(spearmanr(np.arange(len(STAGES_6)), med_vec).statistic)
    early_mean = float(np.mean([stage_medians[s] for s in ("GW16", "GW17", "GW18")]))
    late_mean = float(np.mean([stage_medians[s] for s in ("GW19", "GW21", "GW22")]))

    metrics = {
        "n_stages": len(STAGES_6),
        "stage_pseudotime_spearman_rho": round(rho, 4),
        "gw22_gt_gw16_median_pt": bool(stage_medians["GW22"] > stage_medians["GW16"]),
        "late_stages_gt_early_stages": bool(late_mean > early_mean),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
