# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2C: Gray-matter vs white-matter spatial enrichment of Oligo OPALIN and Oligo PLEKHG1."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _bg_spatial_t1 import (
    REGION_COLORS,
    compute_log2_enrichment_grid,
    draw_scalebar,
    load_manual_annotation_polygons,
    load_species_obs,
    plot_log2_enrichment_grid,
    write_metrics,
)

SPECIES_CONFIG = [
    ("Marmoset", "marmoset", 22, 150.0, (-0.5, 0.5), True, 1.0, False),
    ("Macaque", "macaque", 15, 250.0, (-0.3, 0.3), False, 20.0, True),
    ("Human", "human", 12, 500.0, (-0.5, 0.5), False, 20.0, True),
]
OUTLINE_REGIONS = ("STR", "GPe", "GPi")
OLIGO_GROUPS = ("Oligo OPALIN", "Oligo PLEKHG1")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.45, 1.05]})
    plt.subplots_adjust(wspace=0.30, left=0.04, right=0.94, top=0.88, bottom=0.10)

    str_enrichments: dict[str, float] = {}
    wm_enrichments: dict[str, float] = {}
    human_finite_below_neg05 = 0
    human_true_zero_opalin = 0

    for idx, (label, sp, z_plane, bsize, vlims, rot_mid, scale_f, inv_y) in enumerate(SPECIES_CONFIG):
        ax = axes[idx]
        obs = load_species_obs(
            data_dir,
            sp,
            qc=True,
            need_coords=True,
            need_specimen=True,
            annot_cols=OUTLINE_REGIONS,
            mmc_cols=("Group",),
        )
        oligo = obs[obs["Group"].isin(OLIGO_GROUPS)].copy()
        global_opalin = float((oligo["Group"] == "Oligo OPALIN").mean())

        sec = oligo[oligo["z_order"] == z_plane].copy()
        xy = sec[["x_um", "y_um"]].to_numpy()
        is_opalin = (sec["Group"] == "Oligo OPALIN").to_numpy()

        # Section-level STR vs white-matter/outside log2 enrichment metrics
        in_str = sec["STR"].to_numpy()
        in_wm = ~(sec["STR"] | sec["GPe"] | sec["GPi"]).to_numpy()
        p_str = float(is_opalin[in_str].mean())
        p_wm = float(is_opalin[in_wm].mean())
        str_enrichments[sp] = float(np.log2(p_str / global_opalin))
        wm_enrichments[sp] = float(np.log2(p_wm / global_opalin))

        enr, tot, cat_h, ext = compute_log2_enrichment_grid(xy, is_opalin, global_opalin, bsize)
        if sp == "human":
            # Quantify upstream set_under(< -0.5) masking artifact vs true zero-OPALIN bins in Human z=12
            human_finite_below_neg05 = int(np.sum(np.isfinite(enr) & (enr < vlims[0])))
            human_true_zero_opalin = int(np.sum((tot > 0) & (cat_h == 0)))
        sm = plot_log2_enrichment_grid(ax, enr, tot, ext, vlims=vlims, cmap_name="PiYG_r")

        key = str(sec["brain_section_barcode"].iloc[0]) if sp == "marmoset" else str(z_plane)
        for reg in OUTLINE_REGIONS:
            polys = load_manual_annotation_polygons(
                data_dir, sp, key, reg, swap_coords=True, rotate_midline=rot_mid, scale_factor=scale_f
            )
            for poly in polys:
                ax.plot(poly[:, 0], poly[:, 1], color=REGION_COLORS[reg], lw=2.2, zorder=3)

        if inv_y:
            ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title(label, fontsize=12, fontweight="bold", pad=4)

        if sp == "human":
            # Annotate internal capsule (ic) white-matter tract clearly inward from the top axis border
            ax.text(
                0.52,
                0.82,
                "ic",
                transform=ax.transAxes,
                fontsize=12.0,
                fontweight="bold",
                color="#111111",
                ha="center",
                va="center",
                zorder=6,
            )

        draw_scalebar(
            ax,
            length_data=2000.0,
            label="2 mm",
            loc="lower left",
            pad_x=0.06,
            pad_y=0.05,
            lw=1.5,
            fontsize=9.0,
        )

        cb = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.055, shrink=0.68)
        cb.ax.tick_params(labelsize=8.0)
        cb.set_label(r"$\mathrm{Log}_2(\mathrm{enrichment})$", fontsize=8.8)
        cb.ax.text(0.5, 1.04, "More\nOligo OPALIN", transform=cb.ax.transAxes, ha="center", va="bottom", fontsize=7.6, color="#8e0152", fontweight="bold", linespacing=1.05)
        cb.ax.text(0.5, -0.04, "More\nOligo PLEKHG1", transform=cb.ax.transAxes, ha="center", va="top", fontsize=7.6, color="#276419", fontweight="bold", linespacing=1.05)

        del obs, oligo, sec
        gc.collect()

    fig.text(0.012, 0.92, "C", fontsize=20, fontweight="bold")
    fig.savefig(out_dir / "fig2c.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "marmoset_opalin_str_log2_enrichment": round(str_enrichments["marmoset"], 4),
            "macaque_opalin_str_log2_enrichment": round(str_enrichments["macaque"], 4),
            "human_opalin_str_log2_enrichment": round(str_enrichments["human"], 4),
            "marmoset_opalin_wm_log2_enrichment": round(wm_enrichments["marmoset"], 4),
            "macaque_opalin_wm_log2_enrichment": round(wm_enrichments["macaque"], 4),
            "human_opalin_wm_log2_enrichment": round(wm_enrichments["human"], 4),
            "opalin_gm_enriched_all_species": bool(all(str_enrichments[s] > 0.0 for s in ("marmoset", "macaque", "human"))),
            "plekhg1_wm_enriched_all_species": bool(all(wm_enrichments[s] < 0.0 for s in ("marmoset", "macaque", "human"))),
            "all_three_species_str_vs_wm_enriched": bool(
                all(str_enrichments[s] > wm_enrichments[s] for s in ("marmoset", "macaque", "human"))
            ),
            "marmoset_human_colorbar_abs_limit": 0.5,
            "macaque_colorbar_abs_limit": 0.3,
            "human_z12_finite_low_bins_painted_grey_upstream": human_finite_below_neg05,
            "human_z12_true_zero_opalin_bins": human_true_zero_opalin,
        },
    )


if __name__ == "__main__":
    main()
