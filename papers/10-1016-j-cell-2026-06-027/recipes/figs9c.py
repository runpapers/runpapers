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
"""Reproduce Supplemental Figure S9C: 25-um pixel-enrichment spatial maps for ten additional Hippocampus isoform-switching genes (24 isoforms, including Auts2)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _trackc_iso_arch import (
    POSTERIOR_AP,
    REP_SAMPLE,
    load_binned_iso_columns,
    load_iso_codebook3,
    load_posterior_ccf,
    rasterize_isoform_grid,
    render_spatial_map,
    write_metrics,
)
from _trackc_supp_gradient_cp_hipp import S9C_LAYOUT


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _, _ in S9C_LAYOUT for tn in tns]
    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in all_names]
    name_to_col = {tn: i for i, tn in enumerate(all_names)}

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    bin_data = load_binned_iso_columns(data_dir / "binned_ISO_ccf.h5ad", tids, sample_id=REP_SAMPLE)
    counts = bin_data["counts"]
    spatial_um = bin_data["spatial_um"]
    sl_mask = ccf["sl_raw"] > 0

    fig = plt.figure(figsize=(14.0, 7.3), dpi=300, facecolor="white")
    fig.text(
        0.024, 0.49, "Hippocampus",
        fontsize=15.0, fontweight="bold", rotation=90,
        ha="center", va="center", color="#111111",
    )

    metrics: dict[str, object] = {
        "panel": "Supplemental Figure S9C",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "n_genes": len(S9C_LAYOUT),
        "n_isoforms": len(all_names),
        "n_bins_sample": bin_data["n_bins"],
    }

    map_w = 0.088
    map_gap = 0.004
    map_h = 0.245
    row_y = [0.680, 0.355, 0.030]

    for gene, tnames, row, x0 in S9C_LAYOUT:
        n_m = len(tnames)
        grp_w = n_m * map_w + (n_m - 1) * map_gap
        y_m = row_y[row]
        fig.text(
            x0 + grp_w * 0.50, y_m + map_h + 0.036, gene,
            fontsize=11.5, fontweight="bold", ha="center", va="bottom", color="#111111",
        )
        for k, tn in enumerate(tnames):
            vals = counts[:, name_to_col[tn]]
            enr = vals / max(float(vals.mean()), 1e-9)
            grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
            vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
            ax = fig.add_axes([x0 + k * (map_w + map_gap), y_m, map_w, map_h])
            render_spatial_map(
                ax, grid, ccf, vmax=vmax_iso,
                cmap_name="viridis", contour_color="white", contour_lw=0.55,
                title=tn, title_fontsize=8.6, gamma=0.85, coarse_contours=True,
            )
            metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

    out_png = out_dir / "figs9c.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json ({len(all_names)} maps across {len(S9C_LAYOUT)} genes)")


if __name__ == "__main__":
    main()
