# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Supplemental Figure S8D: Cortical-depth dependence (Mean +- SD across Samples 5-7) and CCF spatial maps for two Lamp5 isoforms in IT neurons."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _trackc_iso_arch import write_metrics
from _trackc_supp_gradient_cp_hipp import compute_s8cd_isoform_depth, draw_s8cd_panel

ISOFORMS = ["Lamp5-201", "Lamp5-203"]
COLORS = ["#1f77b4", "#b8c4e0"]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    res = compute_s8cd_isoform_depth(data_dir, ISOFORMS, rep_sample=5, n_bins=8)

    rows = []
    for j, tn in enumerate(ISOFORMS):
        for b, bc in enumerate(res["bin_centers"]):
            rows.append({
                "isoform": tn,
                "bin_center": round(float(bc), 4),
                "sample5": round(float(res["per_rep"][0, j, b]), 4),
                "sample6": round(float(res["per_rep"][1, j, b]), 4),
                "sample7": round(float(res["per_rep"][2, j, b]), 4),
                "mean": round(float(res["means"][j, b]), 4),
                "sd_ddof1": round(float(res["sd1"][j, b]), 4),
                "sem": round(float(res["sem"][j, b]), 4),
            })
    pd.DataFrame(rows).to_csv(out_dir / "figs8d_depth_curves.csv", index=False)

    fig = plt.figure(figsize=(6.4, 6.2), dpi=300, facecolor="white")
    draw_s8cd_panel(
        fig, "Lamp5", res, COLORS,
        yticks=[0.5, 1.0, 1.5, 2.0, 2.5],
        ylim=(0.05, 2.70),
    )

    out_png = out_dir / "figs8d.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)

    m201 = res["means"][0]
    m203 = res["means"][1]
    per_bin_metrics: dict[str, object] = {}
    for j, tn in enumerate(ISOFORMS):
        prefix = tn.lower().replace("-", "_")
        for b in range(8):
            per_bin_metrics[f"{prefix}_bin{b}_mean"] = round(float(res["means"][j, b]), 3)
            per_bin_metrics[f"{prefix}_bin{b}_sd1"] = round(float(res["sd1"][j, b]), 3)
    metrics: dict[str, object] = {
        "panel": "Supplemental Figure S8D",
        "gene": "Lamp5",
        "n_isoforms": 2,
        "n_bins": 8,
        "n_replicates": 3,
        "n_it_cells_3slices": res["n_cells_3slices"],
        "n_it_cells_rep": res["n_cells_rep"],
        "error_bar_statistic": "SD (ddof=1 across Samples 5-7, matching published error bars)",
        **per_bin_metrics,
        "lamp5_201_vs_203_depth_crossover": bool(m201[0] > m203[0] + 0.5 and m203[6] > m201[6]),
    }
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, figs8d_depth_curves.csv, and metrics.json")


if __name__ == "__main__":
    main()
