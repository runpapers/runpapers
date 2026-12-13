# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6D: 25-um pixel-enrichment spatial maps and transcript architectures for five broadly distributed genes with cell-type-specific isoforms."""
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

# Exact printed layout & order (note Ntrk2-202 before Ntrk2-201!)
GENES_6D = [
    ("Gphn", ["Gphn-201", "Gphn-202"], 0, 0.025, False),
    ("Ntrk2", ["Ntrk2-202", "Ntrk2-201"], 0, 0.352, False),
    ("Pcyt1b", ["Pcyt1b-201", "Pcyt1b-202"], 0, 0.678, False),
    ("Abl1", ["Abl1-201", "Abl1-209"], 1, 0.165, False),
    ("5031439G07Rik", ["5031439G07Rik-201", "5031439G07Rik-202"], 1, 0.555, True),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _, _, _ in GENES_6D for tn in tns]
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]
    name_to_col = {tn: i for i, tn in enumerate(all_names)}

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    bin_data = load_binned_iso_columns(data_dir / "binned_ISO_ccf.h5ad", tids, sample_id=REP_SAMPLE)
    counts = bin_data["counts"]
    spatial_um = bin_data["spatial_um"]
    sl_mask = ccf["sl_raw"] > 0

    fig = plt.figure(figsize=(10.8, 7.6), dpi=300, facecolor="white")

    metrics: dict[str, object] = {
        "panel": "Figure 6D",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "n_genes": len(GENES_6D),
        "n_isoforms": len(all_names),
        "n_bins_sample": bin_data["n_bins"],
    }

    map_w = 0.145
    map_gap = 0.008
    row_map_y = [0.618, 0.110]
    map_h = 0.285
    row_arch_y = [0.515, 0.015]
    arch_h = 0.085

    for gene, tnames, row, x0, vertical_labels in GENES_6D:
        gap_use = 0.032 if vertical_labels else map_gap
        grp_w = 2 * map_w + gap_use
        y_m = row_map_y[row]
        y_a = row_arch_y[row]

        title_y = y_m + map_h + (0.025 if vertical_labels else 0.042)
        fig.text(
            x0 + grp_w * 0.50, title_y, gene,
            fontsize=13.0, fontweight="bold", ha="center", va="bottom", color="#111111",
        )

        grids = []
        for k, tn in enumerate(tnames):
            vals = counts[:, name_to_col[tn]]
            enr = vals / max(float(vals.mean()), 1e-9)
            grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
            grids.append(grid)
            vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
            ax = fig.add_axes([x0 + k * (map_w + gap_use), y_m, map_w, map_h])
            render_spatial_map(
                ax, grid, ccf, vmax=vmax_iso,
                cmap_name="viridis", contour_color="white", contour_lw=0.62,
                title="" if vertical_labels else tn,
                title_fontsize=10.2,
                left_label=tn if vertical_labels else None,
                gamma=0.85, coarse_contours=True,
            )
            metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

        ax_a = fig.add_axes([x0 + 0.008, y_a, grp_w - 0.015, arch_h])
        draw_gene_schematic(ax_a, [tx_map[tn] for tn in tnames], label_fontsize=8.5)

        g_key = gene.lower()
        r01 = float(np.corrcoef(grids[0][sl_mask], grids[1][sl_mask])[0, 1])
        metrics[f"{g_key}_spatial_r_01"] = round(r01, 4)

    out_png = out_dir / "fig6d.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
