# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 7C: Hippocampus CCFv3 diagram (CA1, CA2/3, DG), 25-um pixel-enrichment spatial maps, and transcript architectures."""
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
    draw_fig7c_ccf_diagram,
    draw_gene_schematic,
    extract_gtf_transcripts,
    load_binned_iso_columns,
    load_posterior_ccf,
    rasterize_isoform_grid,
    render_spatial_map,
    write_metrics,
)

GENES_7C = [
    ("Tafa1", ["Tafa1-201", "Tafa1-202"], 0, 0.225),
    ("Cd34", ["Cd34-202", "Cd34-204"], 0, 0.615),
    ("Cadm3", ["Cadm3-202", "Cadm3-204", "Cadm3-205"], 1, 0.032),
    ("Ifitm10", ["Ifitm10-202", "Ifitm10-205"], 1, 0.630),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _, _ in GENES_7C for tn in tns]
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]
    name_to_col = {tn: i for i, tn in enumerate(all_names)}

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    bin_data = load_binned_iso_columns(data_dir / "binned_ISO_ccf.h5ad", tids, sample_id=REP_SAMPLE)
    counts = bin_data["counts"]
    spatial_um = bin_data["spatial_um"]
    sl_mask = ccf["sl_raw"] > 0

    fig = plt.figure(figsize=(11.0, 8.6), dpi=300, facecolor="white")

    # Top-left: Detailed Hippocampus CCF diagram (keep unchanged)
    ax_ccf = fig.add_axes([0.018, 0.600, 0.180, 0.285])
    ccf_info = draw_fig7c_ccf_diagram(ax_ccf, data_dir)

    metrics: dict[str, object] = {
        "panel": "Figure 7C",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "CA1_ribbon_voxels": ccf_info["CA1_voxels"],
        "CA23_ribbon_voxels": ccf_info["CA23_voxels"],
        "DG_voxels": ccf_info["DG_voxels"],
        "n_genes": len(GENES_7C),
        "n_isoforms": len(all_names),
        "n_bins_sample": bin_data["n_bins"],
    }

    map_w = 0.172
    map_gap = 0.008
    row_map_y = [0.605, 0.115]
    map_h = 0.280
    row_arch_y = [0.482, 0.012]
    row_arch_h = [0.112, 0.092]

    for gene, tnames, row, x0 in GENES_7C:
        n_m = len(tnames)
        grp_w = n_m * map_w + (n_m - 1) * map_gap
        y_m = row_map_y[row]
        y_a = row_arch_y[row]
        h_a = row_arch_h[row]

        fig.text(
            x0 + grp_w * 0.50, y_m + map_h + 0.042, gene,
            fontsize=13.5, fontweight="bold", ha="center", va="bottom", color="#111111",
        )

        for k, tn in enumerate(tnames):
            vals = counts[:, name_to_col[tn]]
            enr = vals / max(float(vals.mean()), 1e-9)
            grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
            vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
            ax = fig.add_axes([x0 + k * (map_w + map_gap), y_m, map_w, map_h])
            render_spatial_map(
                ax, grid, ccf, vmax=vmax_iso,
                cmap_name="viridis", contour_color="white", contour_lw=0.62,
                title=tn, title_fontsize=10.5, gamma=0.85, coarse_contours=True,
            )
            metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

        ax_a = fig.add_axes([x0 + 0.012, y_a, grp_w - 0.018, h_a])
        draw_gene_schematic(
            ax_a,
            [tx_map[tn] for tn in tnames],
            annotate_tafa1=(gene == "Tafa1"),
            label_fontsize=8.6,
        )

    out_png = out_dir / "fig7c.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
