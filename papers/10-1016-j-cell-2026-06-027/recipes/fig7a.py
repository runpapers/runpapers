# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 7A: Choroid Plexus CCFv3 diagram, 25-um pixel-enrichment spatial maps, transcript architectures, and Slc31a1 protein domains."""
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
    ARCH_COLORS,
    POSTERIOR_AP,
    REP_SAMPLE,
    draw_fig7a_ccf_diagram,
    draw_gene_schematic,
    extract_gtf_transcripts,
    load_binned_iso_columns,
    load_posterior_ccf,
    load_slc31a1_protein_domains,
    rasterize_isoform_grid,
    render_spatial_map,
    write_metrics,
)

GENES_7A_TOP = [
    ("Lepr", ["Lepr-201", "Lepr-203"], 0.165),
    ("Flrt2", ["Flrt2-201", "Flrt2-202"], 0.440),
    ("Slc31a1", ["Slc31a1-201", "Slc31a1-202"], 0.725),
]
GENE_7A_BOT = ("Atp2b2", ["Atp2b2-202", "Atp2b2-203", "Atp2b2-204", "Atp2b2-205", "Atp2b2-206"], 0.012)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _ in GENES_7A_TOP for tn in tns] + list(GENE_7A_BOT[1])
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    slc_domains = load_slc31a1_protein_domains(tx_map)
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]
    name_to_col = {tn: i for i, tn in enumerate(all_names)}

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    bin_data = load_binned_iso_columns(data_dir / "binned_ISO_ccf.h5ad", tids, sample_id=REP_SAMPLE)
    counts = bin_data["counts"]
    spatial_um = bin_data["spatial_um"]
    sl_mask = ccf["sl_raw"] > 0

    fig = plt.figure(figsize=(14.2, 8.0), dpi=300, facecolor="white")

    # Top-left: Detailed Choroid Plexus CCF diagram (keep unchanged)
    ax_ccf = fig.add_axes([0.015, 0.615, 0.130, 0.305])
    ccf_info = draw_fig7a_ccf_diagram(ax_ccf, data_dir)

    metrics: dict[str, object] = {
        "panel": "Figure 7A",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "ventral_chpl_voxels": ccf_info["ventral_chpl_voxels"],
        "n_genes": 4,
        "n_isoforms": len(all_names),
        "n_bins_sample": bin_data["n_bins"],
        "slc31a1_201_aa": slc_domains[tx_map["Slc31a1-201"]["transcript_id"]]["protein_length_aa"],
        "slc31a1_202_aa": slc_domains[tx_map["Slc31a1-202"]["transcript_id"]]["protein_length_aa"],
        "atp2b2_206_is_coding_style": bool(tx_map["Atp2b2-206"]["is_coding_style"]),
    }

    map_w = 0.125
    map_gap = 0.006
    map_h = 0.295
    y_top_map = 0.615

    # Top row: Lepr, Flrt2, Slc31a1
    for gene, tnames, x0 in GENES_7A_TOP:
        grp_w = 2 * map_w + map_gap
        fig.text(
            x0 + grp_w * 0.50, y_top_map + map_h + 0.042, gene,
            fontsize=13.0, fontweight="bold", ha="center", va="bottom", color="#111111",
        )
        for k, tn in enumerate(tnames):
            vals = counts[:, name_to_col[tn]]
            enr = vals / max(float(vals.mean()), 1e-9)
            grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
            vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
            ax = fig.add_axes([x0 + k * (map_w + map_gap), y_top_map, map_w, map_h])
            render_spatial_map(
                ax, grid, ccf, vmax=vmax_iso,
                cmap_name="viridis", contour_color="white", contour_lw=0.60,
                title=tn, title_fontsize=10.0, gamma=0.85, coarse_contours=True,
            )
            metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

        if gene == "Slc31a1":
            ax_a = fig.add_axes([x0 + 0.005, 0.495, grp_w - 0.005, 0.120])
            draw_gene_schematic(ax_a, [tx_map[tn] for tn in tnames], protein_domains=slc_domains, label_fontsize=8.5)
            fig.text(x0 + 0.025, 0.482, "Protein Domains", fontsize=9.2, color="#111111", ha="left", va="top")
            fig.text(x0 + 0.025, 0.456, "Copper Transporter", fontsize=8.4, color=ARCH_COLORS["Copper Transporter"], ha="left", va="top")
            fig.text(x0 + 0.145, 0.456, "Transmembrane Region", fontsize=8.4, color=ARCH_COLORS["Transmembrane Region"], ha="left", va="top")
            fig.text(x0 + 0.025, 0.434, "Non Cytoplasmic Domain", fontsize=8.4, color=ARCH_COLORS["Non Cytoplasmic Domain"], ha="left", va="top")
            fig.text(x0 + 0.155, 0.434, "Membrane Helix", fontsize=8.4, color="#9e82b5", ha="left", va="top")
        else:
            ax_a = fig.add_axes([x0 + 0.005, 0.545, grp_w - 0.005, 0.068])
            draw_gene_schematic(ax_a, [tx_map[tn] for tn in tnames], label_fontsize=8.5)

    # Bottom row: Atp2b2 (5 isoforms + 5 tracks)
    gene_b, tnames_b, x0_b = GENE_7A_BOT
    grp_w_b = 5 * map_w + 4 * map_gap
    y_bot_map = 0.155
    fig.text(
        x0_b + grp_w_b * 0.44, y_bot_map + map_h + 0.042, gene_b,
        fontsize=13.0, fontweight="bold", ha="center", va="bottom", color="#111111",
    )
    for k, tn in enumerate(tnames_b):
        vals = counts[:, name_to_col[tn]]
        enr = vals / max(float(vals.mean()), 1e-9)
        grid = rasterize_isoform_grid(spatial_um, enr, ccf, sigma=1.05)
        vmax_iso = max(float(np.percentile(grid[sl_mask], 99.2)), 1.0)
        ax = fig.add_axes([x0_b + k * (map_w + map_gap), y_bot_map, map_w, map_h])
        render_spatial_map(
            ax, grid, ccf, vmax=vmax_iso,
            cmap_name="viridis", contour_color="white", contour_lw=0.60,
            title=tn, title_fontsize=10.0, gamma=0.85, coarse_contours=True,
        )
        metrics[f"{tn.lower().replace('-', '_')}_vmax"] = round(vmax_iso, 3)

    ax_ab = fig.add_axes([x0_b + 0.015, 0.012, grp_w_b - 0.02, 0.132])
    draw_gene_schematic(ax_ab, [tx_map[tn] for tn in tnames_b], label_fontsize=8.4)

    out_png = out_dir / "fig7a.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
