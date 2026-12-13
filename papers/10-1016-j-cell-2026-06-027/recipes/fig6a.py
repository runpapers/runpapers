# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6A: 25-um pixel-enrichment spatial maps and transcript architectures for five region/cell-type-specific genes."""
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
    draw_gene_schematic,
    extract_gtf_transcripts,
    load_binned_iso_columns,
    load_posterior_ccf,
    rasterize_isoform_grid,
    render_spatial_map,
    write_metrics,
)

# Exact printed map order vs printed architecture track order!
GENES_6A = [
    ("Mef2c", ["Mef2c-210", "Mef2c-218", "Mef2c-226"], ["Mef2c-218", "Mef2c-210", "Mef2c-226"], 0, 0.045),
    ("Tcf7l2", ["Tcf7l2-205", "Tcf7l2-209"], ["Tcf7l2-205", "Tcf7l2-209"], 0, 0.615),
    ("Lmo7", ["Lmo7-205", "Lmo7-201"], ["Lmo7-205", "Lmo7-201"], 1, 0.025),
    ("Grb10", ["Grb10-203", "Grb10-201"], ["Grb10-203", "Grb10-201"], 1, 0.352),
    ("Tcf4", ["Tcf4-204", "Tcf4-207"], ["Tcf4-204", "Tcf4-207"], 1, 0.678),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = list(dict.fromkeys(tn for _, m_ord, _, _, _ in GENES_6A for tn in m_ord))
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]
    name_to_col = {tn: i for i, tn in enumerate(all_names)}

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    bin_data = load_binned_iso_columns(data_dir / "binned_ISO_ccf.h5ad", tids, sample_id=REP_SAMPLE)
    counts = bin_data["counts"]
    spatial_um = bin_data["spatial_um"]
    sl_mask = ccf["sl_raw"] > 0

    fig = plt.figure(figsize=(10.6, 8.0), dpi=300, facecolor="white")

    metrics: dict[str, object] = {
        "panel": "Figure 6A",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "n_genes": len(GENES_6A),
        "n_isoforms": len(all_names),
        "n_bins_sample": bin_data["n_bins"],
    }

    map_w = 0.148
    map_gap = 0.008
    row_map_y = [0.625, 0.105]
    map_h = 0.278
    row_arch_y = [0.495, 0.012]
    row_arch_h = [0.112, 0.082]

    for gene, map_order, arch_order, row, x0 in GENES_6A:
        n_m = len(map_order)
        grp_w = n_m * map_w + (n_m - 1) * map_gap
        y_m = row_map_y[row]
        y_a = row_arch_y[row]
        h_a = row_arch_h[row]

        fig.text(
            x0 + grp_w * 0.50, y_m + map_h + 0.042, gene,
            fontsize=13.0, fontweight="bold", ha="center", va="bottom", color="#111111",
        )

        # 25-um pixel enrichment = counts / mean(counts across section bins), locally smoothed
        grids = []
        for k, tn in enumerate(map_order):
            vals = counts[:, name_to_col[tn]]
            enr = vals / max(float(vals.mean()), 1e-9)
            grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
            grids.append(grid)
            vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
            ax = fig.add_axes([x0 + k * (map_w + map_gap), y_m, map_w, map_h])
            render_spatial_map(
                ax, grid, ccf, vmax=vmax_iso,
                cmap_name="viridis", contour_color="white", contour_lw=0.62,
                title=tn, title_fontsize=10.2, gamma=0.85, coarse_contours=True,
            )
            metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

        ax_a = fig.add_axes([x0 + 0.01, y_a, grp_w - 0.015, h_a])
        draw_gene_schematic(
            ax_a,
            [tx_map[tn] for tn in arch_order],
            annotate_mef2c=(gene == "Mef2c"),
            label_fontsize=8.5,
        )

        g_low = gene.lower()
        if len(grids) >= 2:
            r01 = float(np.corrcoef(grids[0][sl_mask], grids[1][sl_mask])[0, 1])
            metrics[f"{g_low}_spatial_r_01"] = round(r01, 4)

    metrics["spatial_divergence_tcf7l2_lmo7_grb10"] = bool(
        metrics["tcf7l2_spatial_r_01"] < 0.65
        and metrics["lmo7_spatial_r_01"] < 0.25
        and metrics["grb10_spatial_r_01"] < 0.25
    )

    out_png = out_dir / "fig6a.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
