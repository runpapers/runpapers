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
"""Reproduce Figure 5H: 4-probe-dominant vs 6-probe isoform single-cell spatial maps, Allen ISH references, and transcript architectures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from _trackc_iso_arch import (
    ARCH_COLORS,
    POSTERIOR_AP,
    REP_SAMPLE,
    crop_allen_ish_right_hemi,
    draw_gene_schematic,
    extract_gtf_transcripts,
    get_tss_legend_handler,
    load_cellxgene_iso_sample,
    load_posterior_ccf,
    render_cell_scatter_map,
    write_metrics,
)

GENES_5H = [
    ("Rapgef5", ["Rapgef5-206", "Rapgef5-207"], "allen_ish_Rapgef5_69989532_ds4.jpg"),
    ("Hs6st2", ["Hs6st2-201", "Hs6st2-202"], "allen_ish_Hs6st2_72060258_ds4.jpg"),
    ("Cdk14", ["Cdk14-202", "Cdk14-206", "Cdk14-207"], "allen_ish_Cdk14_71467939_ds4.jpg"),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_names = [tn for _, tns, _ in GENES_5H for tn in tns]
    tx_map = extract_gtf_transcripts(data_dir / "Mus_musculus.GRCm38.102.gtf.gz", set(all_names))
    tids = [tx_map[tn]["transcript_id"] for tn in all_names]

    ccf = load_posterior_ccf(data_dir, ap_index=POSTERIOR_AP, ml_start=228, pad=6)
    cell_data = load_cellxgene_iso_sample(data_dir / "cellxgene_ISO_labels.h5ad", tids, sample_id=REP_SAMPLE)
    counts = cell_data["counts"]
    spatial_um = cell_data["spatial_um"]

    cmap_blue = LinearSegmentedColormap.from_list("merfish_blue_pts", ["#c6def2", "#6baed6", "#2171b5", "#08306b"])
    plt.colormaps.register(cmap_blue, force=True)

    fig = plt.figure(figsize=(15.4, 4.4), dpi=300, facecolor="white")

    metrics: dict[str, object] = {
        "panel": "Figure 5H",
        "representative_sample": REP_SAMPLE,
        "ccf_posterior_ap": POSTERIOR_AP,
        "n_genes": len(GENES_5H),
        "n_isoforms": len(all_names),
        "n_cells_sample": cell_data["n_cells"],
    }

    unit_w = 0.088
    sub_gap = 0.005
    group_gap = 0.028
    x_cursor = 0.028
    y_map = 0.365
    map_h = 0.485
    y_arch = 0.145
    arch_h = 0.195

    idx_offset = 0
    for gene, tnames, ish_file in GENES_5H:
        n_maps = 1 + len(tnames)
        grp_w = n_maps * unit_w + (n_maps - 1) * sub_gap
        fig.text(
            x_cursor + grp_w * 0.50, y_map + map_h + 0.055, gene,
            fontsize=12.5, fontweight="bold", ha="center", va="bottom", color="#111111",
        )

        iso_vals = [counts[:, idx_offset + k] for k in range(len(tnames))]
        iso_sums = [float(v.sum()) for v in iso_vals]
        idx_offset += len(tnames)

        pos_all = np.concatenate([v[v > 0] for v in iso_vals])
        vmax = float(np.percentile(pos_all, 88.0)) if len(pos_all) > 0 else 1.0
        vmax = max(vmax, 1.0)

        ax_ish = fig.add_axes([x_cursor, y_map, unit_w, map_h])
        ax_ish.imshow(crop_allen_ish_right_hemi(data_dir / ish_file), interpolation="bilinear")
        ax_ish.set_title(f"{gene} (Allen)", fontsize=9.0, pad=3, color="#111111")
        ax_ish.set_xticks([]); ax_ish.set_yticks([])
        for sp in ax_ish.spines.values():
            sp.set_visible(False)

        for k, tn in enumerate(tnames):
            ax_m = fig.add_axes([x_cursor + (k + 1) * (unit_w + sub_gap), y_map, unit_w, map_h])
            render_cell_scatter_map(
                ax_m, spatial_um, iso_vals[k], ccf, vmax=vmax,
                cmap_name="merfish_blue_pts", contour_color="#111111", contour_lw=0.60,
                dark_bg=False, dot_size=3.2, title=tn, title_fontsize=9.0,
            )

        ax_a = fig.add_axes([x_cursor + 0.015, y_arch, grp_w - 0.02, arch_h])
        draw_gene_schematic(ax_a, [tx_map[tn] for tn in tnames], label_fontsize=8.2)

        g_low = gene.lower()
        for k, tn in enumerate(tnames):
            suf = tn.rsplit("-", 1)[-1]
            metrics[f"{g_low}_{suf}_counts"] = int(round(iso_sums[k]))
        metrics[f"{g_low}_dominant_ratio"] = round(iso_sums[0] / max(max(iso_sums[1:]), 1.0), 3)

        x_cursor += grp_w + group_gap

    metrics["all_3_4probe_dominant"] = bool(
        metrics["rapgef5_dominant_ratio"] > 1.5
        and metrics["hs6st2_dominant_ratio"] > 1.3
        and metrics["cdk14_dominant_ratio"] > 1.5
    )

    # Bottom shared transcript architecture legend with crisp bent green TSS arrow
    tss_dummy = Line2D([], [], color=ARCH_COLORS["tss"], label="Transcription Start Site (TSS)")
    leg_handles = [
        Patch(facecolor=ARCH_COLORS["coding"], edgecolor=ARCH_COLORS["coding"], label="Coding transcript body"),
        Patch(facecolor=ARCH_COLORS["utr_face"], edgecolor=ARCH_COLORS["utr_edge"], lw=1.0, label="5'/3' UTR"),
        Patch(facecolor=ARCH_COLORS["noncoding"], edgecolor=ARCH_COLORS["noncoding"], label="Noncoding transcript body"),
        Line2D([0], [0], color=ARCH_COLORS["intron"], lw=2.0, label="Spliced intron"),
        tss_dummy,
    ]
    fig.legend(
        handles=leg_handles,
        handler_map={tss_dummy: get_tss_legend_handler()},
        loc="lower center", bbox_to_anchor=(0.50, 0.015),
        ncol=5, frameon=False, fontsize=9.2, handlelength=1.6, columnspacing=1.5,
    )

    out_png = out_dir / "fig5h.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json")


if __name__ == "__main__":
    main()
