# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pillow>=10.0",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 5G: six-probe dominant and balanced isoform single-cell spatial maps, Allen ISH references, and transcript architectures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from _trackc_iso_arch import (
    POSTERIOR_AP,
    REP_SAMPLE,
    crop_allen_ish_right_hemi,
    draw_gene_schematic,
    extract_gtf_transcripts,
    load_cellxgene_iso_sample,
    load_posterior_ccf,
    render_cell_scatter_map,
    write_metrics,
)

GENES_5G = [
    ("Crym", ["Crym-201", "Crym-202"], "allen_ish_Crym_73492431_ds4.jpg", "orange"),
    ("Gfap", ["Gfap-201", "Gfap-202"], "allen_ish_Gfap_79626787_ds4.jpg", "orange"),
    ("Spon1", ["Spon1-201", "Spon1-202"], "allen_ish_Spon1_71663737_ds4.jpg", "orange"),
    ("Gda", ["Gda-201", "Gda-203"], "allen_ish_Gda_73980497_ds4.jpg", "orange"),
    ("Gabrq", ["Gabrq-201", "Gabrq-202"], "allen_ish_Gabrq_79608989_ds4.jpg", "purple"),
    ("Tmem108", ["Tmem108-201", "Tmem108-202"], "allen_ish_Tmem108_71154670_ds4.jpg", "purple"),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _, _ in GENES_5G for tn in tns]
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    cell_data = load_cellxgene_iso_sample(data_dir / "cellxgene_ISO_labels.h5ad", tids, sample_id=REP_SAMPLE)
    counts = cell_data["counts"]
    spatial_um = cell_data["spatial_um"]

    cmap_orange = LinearSegmentedColormap.from_list("merfish_orange_pts", ["#fde3c0", "#f29d4b", "#d95f02", "#8c3500"])
    cmap_purple = LinearSegmentedColormap.from_list("merfish_purple_pts", ["#edd0e8", "#c875ba", "#912783", "#520948"])
    plt.colormaps.register(cmap_orange, force=True)
    plt.colormaps.register(cmap_purple, force=True)

    fig = plt.figure(figsize=(15.2, 7.2), dpi=300, facecolor="white")

    metrics: dict[str, object] = {
        "panel": "Figure 5G",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "n_genes": len(GENES_5G),
        "n_isoforms": len(all_names),
        "n_cells_sample": cell_data["n_cells"],
    }

    col_x = [0.022, 0.350, 0.678]
    col_w = 0.305
    row_top = [0.925, 0.432]
    map_h = 0.295
    arch_h = 0.080
    arch_gap = 0.012

    idx_offset = 0
    for g_idx, (gene, tnames, ish_file, hue) in enumerate(GENES_5G):
        r, c = divmod(g_idx, 3)
        x0 = col_x[c]
        y_map = row_top[r] - map_h
        y_arch = y_map - arch_gap - arch_h

        fig.text(
            x0 + col_w * 0.50, row_top[r] + (0.046 if gene == "Tmem108" else 0.036), gene,
            fontsize=12.5, fontweight="bold", ha="center", va="bottom", color="#111111",
        )

        iso_vals = [counts[:, idx_offset + k] for k in range(len(tnames))]
        iso_sums = [float(v.sum()) for v in iso_vals]
        idx_offset += len(tnames)

        # Shared per-gene vmax at 88th percentile of positive cells across the gene's isoforms
        pos_all = np.concatenate([v[v > 0] for v in iso_vals])
        vmax = float(np.percentile(pos_all, 88.0)) if len(pos_all) > 0 else 1.0
        vmax = max(vmax, 1.0)

        sub_w = col_w / 3.04
        sub_gap = (col_w - 3 * sub_w) / 2.0

        ax_ish = fig.add_axes([x0, y_map, sub_w, map_h])
        rh_im = crop_allen_ish_right_hemi(data_dir / ish_file)
        ax_ish.imshow(rh_im, interpolation="bilinear")
        ax_ish.set_title(f"{gene} (Allen)" if gene != "Tmem108" else "Tmem108\n(Allen)", fontsize=9.2, pad=3, color="#111111")
        ax_ish.set_xticks([]); ax_ish.set_yticks([])
        for sp in ax_ish.spines.values():
            sp.set_visible(False)

        cmap_name = "merfish_orange_pts" if hue == "orange" else "merfish_purple_pts"
        for k, tn in enumerate(tnames):
            ax_m = fig.add_axes([x0 + (k + 1) * (sub_w + sub_gap), y_map, sub_w, map_h])
            render_cell_scatter_map(
                ax_m, spatial_um, iso_vals[k], ccf, vmax=vmax,
                cmap_name=cmap_name, contour_color="#111111", contour_lw=0.60,
                dark_bg=False, dot_size=3.2, title=tn, title_fontsize=9.2,
            )

        ax_a = fig.add_axes([x0 + 0.015, y_arch, col_w - 0.02, arch_h])
        draw_gene_schematic(ax_a, [tx_map[tn] for tn in tnames], label_fontsize=8.2)

        dom_ratio = iso_sums[0] / max(iso_sums[1], 1.0)
        tot = max(sum(iso_sums), 1.0)
        p0, p1 = iso_sums[0] / tot, iso_sums[1] / tot
        ent = -(p0 * np.log2(max(p0, 1e-12)) + p1 * np.log2(max(p1, 1e-12)))
        g_low = gene.lower()
        metrics[f"{g_low}_iso1_counts"] = int(round(iso_sums[0]))
        metrics[f"{g_low}_iso2_counts"] = int(round(iso_sums[1]))
        metrics[f"{g_low}_iso1_to_iso2_ratio"] = round(dom_ratio, 3)
        metrics[f"{g_low}_norm_entropy"] = round(float(ent), 4)

    metrics["all_4_dominant_iso1_gt_1_5x"] = bool(all(
        metrics[f"{g}_iso1_to_iso2_ratio"] > 1.5 for g in ["crym", "gfap", "spon1", "gda"]
    ))
    metrics["both_balanced_entropy_gt_0_85"] = bool(
        metrics["gabrq_norm_entropy"] > 0.85 and metrics["tmem108_norm_entropy"] > 0.85
    )

    out_png = out_dir / "fig5g.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
