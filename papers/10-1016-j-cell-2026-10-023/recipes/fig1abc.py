# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1A-C: Cross-primate DRD1 transcript density showcases and coronal spatial montages."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

from _bg_spatial_t1 import (
    GROUP_COLORS,
    REGION_COLORS,
    compute_midline_transform,
    draw_scalebar,
    load_manual_annotation_polygons,
    load_marmoset_hemisphere_outline,
    load_midline_coords,
    load_slab_polygon,
    load_species_obs,
    points_in_polygon,
    write_metrics,
)

MARM_DRD1_BARCODES = ["1382042618", "1382037649", "1382036910", "1382036586", "1388175041"]
MAC_DRD1_SLABS = [("CX42", 5), ("CX43", 7), ("CX43", 9), ("CX43", 11), ("CX45", 9)]
HUM_DRD1_SLABS = [("CX.13", 5), ("CX.17", 3), ("CX.17", 5), ("CX.17", 7), ("CX.19", 7)]
DOT_REGIONS = ("STR", "GPe", "GPi", "SN", "STH")


def _extract_drd1_xy(npz_path: Path) -> np.ndarray:
    """Load ONLY DRD1 transcript (x, y) coordinates from an .npz spot archive."""
    with np.load(npz_path, allow_pickle=True) as zf:
        genes = zf["gene_id_to_name"]
        matches = np.where(genes == "DRD1")[0]
        if len(matches) == 0:
            raise ValueError(f"DRD1 not found in {npz_path.name}")
        drd1_id = int(matches[0])
        gene_ids = zf["gene_ids"]
        mask = gene_ids == drd1_id
        pos = zf["pos"]
        xy = np.asarray(pos[mask, :2], dtype=np.float64)
    return xy


def _plot_staggered_drd1(
    ax: plt.Axes,
    drd1_list: list[np.ndarray],
    outlines: list[np.ndarray],
    interval_label: str,
    span_label: str,
    step_x_frac: float = 0.85,
    step_y_frac: float = 0.08,
    nbins: int = 180,
) -> None:
    """Render 5 staggered DRD1 density heatmaps (magma_r) with hemisphere outlines and R-C extent guides."""
    widths = [float(o[:, 0].max() - o[:, 0].min()) for o in outlines]
    heights = [float(o[:, 1].max() - o[:, 1].min()) for o in outlines]
    ref_w = float(np.max(widths))
    ref_h = float(np.max(heights))
    dx_step = ref_w * step_x_frac
    dy_step = ref_h * step_y_frac

    cmap = plt.get_cmap("magma_r")
    all_x: list[float] = []
    all_y: list[float] = []
    slice_bottoms: list[tuple[float, float]] = []
    slice_tops: list[tuple[float, float]] = []

    for i, (xy, poly) in enumerate(zip(drd1_list, outlines)):
        cx = 0.5 * (poly[:, 0].min() + poly[:, 0].max())
        cy = 0.5 * (poly[:, 1].min() + poly[:, 1].max())
        ox = i * dx_step
        oy = i * dy_step

        poly_shift = np.column_stack([poly[:, 0] - cx + ox, poly[:, 1] - cy + oy])
        x0, x1 = float(poly_shift[:, 0].min()), float(poly_shift[:, 0].max())
        y0, y1 = float(poly_shift[:, 1].min()), float(poly_shift[:, 1].max())
        all_x.extend([x0, x1])
        all_y.extend([y0, y1])
        slice_bottoms.append((0.5 * (x0 + x1), y0))
        slice_tops.append((0.5 * (x0 + x1), y1))

        ax.fill(poly_shift[:, 0], poly_shift[:, 1], facecolor="#f8f8f8", edgecolor="none", zorder=2 * i + 1)

        if len(xy) > 0:
            xs = xy[:, 0] - cx + ox
            ys = xy[:, 1] - cy + oy
            span = max(x1 - x0, y1 - y0, 1.0)
            bsize = span / nbins
            xe = np.arange(x0, x1 + bsize, bsize)
            ye = np.arange(y0, y1 + bsize, bsize)
            if len(xe) >= 2 and len(ye) >= 2:
                hist, _, _ = np.histogram2d(xs, ys, bins=[xe, ye])
                hist = gaussian_filter(hist, sigma=0.7)
                pos_vals = hist[hist > 0]
                if len(pos_vals) > 0:
                    vmax = float(np.percentile(pos_vals, 99.5))
                    vmax = max(vmax, 1e-6)
                    normed = np.clip(np.log1p(hist) / np.log1p(vmax), 0.0, 1.0)
                    rgba = cmap(normed.T)
                    rgba[..., 3] = np.where(hist.T > vmax * 0.015, 0.94, 0.0)
                    ax.imshow(
                        rgba,
                        origin="lower",
                        extent=[float(xe[0]), float(xe[-1]), float(ye[0]), float(ye[-1])],
                        interpolation="bilinear",
                        aspect="equal",
                        rasterized=True,
                        zorder=2 * i + 2,
                    )

        ax.plot(poly_shift[:, 0], poly_shift[:, 1], color="black", lw=0.75, zorder=2 * i + 3)

    # Tilted R -- C baseline with total sampling span (15 mm / 30 mm / 50 mm) and middle interval bar (200 um / 1 mm)
    y_span = max(all_y) - min(all_y)
    bx0, by0 = slice_bottoms[0][0] - 0.30 * ref_w, slice_bottoms[0][1] - 0.14 * y_span
    bx1, by1 = slice_bottoms[-1][0] + 0.25 * ref_w, slice_bottoms[-1][1] - 0.04 * y_span
    ax.plot([bx0, bx1], [by0, by1], color="black", lw=1.0, zorder=20)
    ax.text(bx0, by0 + 0.03 * y_span, "R", fontsize=9.5, fontweight="bold", ha="left", va="bottom", zorder=21)
    ax.text(bx1, by1 + 0.03 * y_span, "C", fontsize=9.5, fontweight="bold", ha="right", va="bottom", zorder=21)
    ax.text(
        0.72 * bx1 + 0.28 * bx0,
        0.72 * by1 + 0.28 * by0 - 0.03 * y_span,
        span_label,
        fontsize=8.8,
        ha="center",
        va="top",
        zorder=21,
    )

    # Middle-section sampling interval callout bar above slices 1..3
    ix0, iy0 = slice_tops[1][0], slice_tops[1][1] + 0.06 * y_span
    ix1, iy1 = slice_tops[3][0], slice_tops[3][1] + 0.06 * y_span
    ax.plot([ix0, ix1], [iy0, iy1], color="black", lw=0.95, zorder=20)
    ax.text(
        0.5 * (ix0 + ix1),
        0.5 * (iy0 + iy1) + 0.025 * y_span,
        interval_label,
        fontsize=8.5,
        ha="center",
        va="bottom",
        zorder=21,
    )

    pad_x = 0.08 * (max(all_x) - min(all_x))
    pad_y_lo = 0.26 * y_span
    pad_y_hi = 0.22 * y_span
    ax.set_xlim(min(all_x) - pad_x, max(all_x) + pad_x)
    ax.set_ylim(min(all_y) - pad_y_lo, max(all_y) + pad_y_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def _plot_montage(
    fig: plt.Figure,
    subspec,
    obs: pd.DataFrame,
    species: str,
    data_dir: Path,
    ncols: int,
    order_col: str,
    x_col: str,
    y_col: str,
    invert_y: bool,
    scalebar_len: float,
    show_region_legend: bool = False,
) -> int:
    """Plot a complete coronal montage grid with hemisphere outlines, Group colors, and region dots."""
    planes = sorted(obs[order_col].dropna().unique())
    n_planes = len(planes)
    nrows = int(np.ceil(n_planes / ncols))
    gs = subspec.subgridspec(nrows, ncols, wspace=0.02, hspace=0.05)

    # Pre-load macaque/human slab polygons
    poly_cache: dict[str, np.ndarray | None] = {}
    grouped = {k: v for k, v in obs.groupby(order_col, sort=False)}

    # Global outline span for uniform scaling across planes of the same species
    plane_polys: dict[object, np.ndarray | None] = {}
    max_w, max_h = 0.0, 0.0
    for pl in planes:
        sec = grouped[pl]
        if species == "marmoset":
            bc = str(sec["brain_section_barcode"].iloc[0])
            poly = load_marmoset_hemisphere_outline(data_dir, bc)
        else:
            skey = str(sec["slab_key"].iloc[0])
            if skey not in poly_cache:
                poly_cache[skey] = load_slab_polygon(data_dir, species, skey)
            poly = poly_cache[skey]
        plane_polys[pl] = poly
        if poly is not None:
            max_w = max(max_w, float(poly[:, 0].max() - poly[:, 0].min()))
            max_h = max(max_h, float(poly[:, 1].max() - poly[:, 1].min()))
        else:
            max_w = max(max_w, float(sec[x_col].max() - sec[x_col].min()))
            max_h = max(max_h, float(sec[y_col].max() - sec[y_col].min()))

    half_w = 0.56 * max_w
    half_h = 0.58 * max_h

    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c])

        if idx < n_planes:
            pl = planes[idx]
            sec = grouped[pl]
            poly = plane_polys[pl]
            if poly is not None:
                cx = 0.5 * (poly[:, 0].min() + poly[:, 0].max())
                cy = 0.5 * (poly[:, 1].min() + poly[:, 1].max())
                ax.plot(poly[:, 0], poly[:, 1], color="#222222", lw=0.45, zorder=1)
            else:
                cx = 0.5 * (sec[x_col].min() + sec[x_col].max())
                cy = 0.5 * (sec[y_col].min() + sec[y_col].max())

            # Draw non-neuronal cells softly in background, then neuronal Groups crisply on top
            plot_df = sec if len(sec) <= 30000 else sec.iloc[:: max(1, len(sec) // 30000)]
            if "Neighborhood" in plot_df.columns:
                is_nn = (plot_df["Neighborhood"] == "Nonneuron") | (plot_df["Group"] == "Adjacent")
                bg_df = plot_df[is_nn]
                fg_df = plot_df[~is_nn]
                if not bg_df.empty:
                    ax.scatter(
                        bg_df[x_col],
                        bg_df[y_col],
                        c=bg_df["Group"].map(GROUP_COLORS).fillna("#cccccc").tolist(),
                        s=0.10,
                        alpha=0.28,
                        linewidths=0,
                        rasterized=True,
                        zorder=2,
                    )
                if not fg_df.empty:
                    ax.scatter(
                        fg_df[x_col],
                        fg_df[y_col],
                        c=fg_df["Group"].map(GROUP_COLORS).fillna("#cccccc").tolist(),
                        s=0.20,
                        alpha=0.88,
                        linewidths=0,
                        rasterized=True,
                        zorder=3,
                    )
            else:
                cols = plot_df["Group"].map(GROUP_COLORS).fillna("#cccccc").tolist()
                ax.scatter(
                    plot_df[x_col],
                    plot_df[y_col],
                    c=cols,
                    s=0.16,
                    alpha=0.82,
                    linewidths=0,
                    rasterized=True,
                    zorder=2,
                )

            ax.set_xlim(cx - half_w, cx + half_w)
            ax.set_ylim(cy - half_h, cy + half_h)
            if invert_y:
                ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")

            # Crisp rectangular card border around each coronal section tile
            ax.set_facecolor("white")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_obj in ax.spines.values():
                sp_obj.set_visible(True)
                sp_obj.set_edgecolor("#555555")
                sp_obj.set_linewidth(0.45)

            # Place 1 cm scale bar inside the first tile (lower-left) for ALL 3 species (A, B, C)
            if idx == 0:
                draw_scalebar(
                    ax,
                    length_data=scalebar_len,
                    label="1 cm",
                    loc="lower left",
                    pad_x=0.08,
                    pad_y=0.14,
                    lw=1.2,
                    fontsize=6.5,
                )
                ax.text(-0.14, 0.85, "R", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="right", va="center", clip_on=False)

            if idx == n_planes - 1:
                ax.text(1.14, 0.15, "C", transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="center", clip_on=False)

            # Region presence dots centered just above the card top border
            present = [reg for reg in DOT_REGIONS if reg in sec.columns and int(sec[reg].sum()) >= 10]
            if present:
                xs_dot = np.linspace(0.5 - 0.08 * (len(present) - 1), 0.5 + 0.08 * (len(present) - 1), len(present))
                for xd, reg in zip(xs_dot, present):
                    ax.scatter(
                        [xd],
                        [1.06],
                        transform=ax.transAxes,
                        c=REGION_COLORS[reg],
                        s=9,
                        edgecolors="none",
                        clip_on=False,
                        zorder=5,
                    )

        elif show_region_legend and idx == nrows * ncols - 1:
            ax.axis("off")
            handles = [
                Patch(facecolor=REGION_COLORS[reg], edgecolor="black", lw=0.4, label=reg)
                for reg in DOT_REGIONS
            ] + [
                Patch(facecolor="#d3d3d3", edgecolor="black", lw=0.4, label="Adj"),
            ]
            leg = ax.legend(
                handles=handles,
                title="Region",
                loc="center",
                frameon=True,
                edgecolor="#555555",
                facecolor="white",
                fontsize=7.8,
                title_fontsize=8.5,
                handlelength=1.2,
                handletextpad=0.4,
                labelspacing=0.25,
            )
            leg.get_frame().set_linewidth(0.5)
        else:
            ax.axis("off")

    return n_planes


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load DRD1 showcase coordinates (5 per species)
    marm_drd1, marm_out = [], []
    for bc in MARM_DRD1_BARCODES:
        xy = _extract_drd1_xy(data_dir / f"{bc}_transcripts.npz")
        bg_polys = load_manual_annotation_polygons(
            data_dir, "marmoset", bc, "basal_ganglia_and_adjacent", swap_coords=True, rotate_midline=False, scale_factor=1.0
        )
        midline = load_midline_coords(data_dir, bc)
        if bg_polys:
            mask = points_in_polygon(xy, bg_polys[0])
            xy = xy[mask]
        if midline is not None and len(xy) > 0:
            xy, _ = compute_midline_transform(xy, midline)
        hem = load_marmoset_hemisphere_outline(data_dir, bc)
        assert hem is not None, f"Missing marmoset hemisphere outline for {bc}"
        marm_drd1.append(xy)
        marm_out.append(hem)

    mac_drd1, mac_out = [], []
    for slab, set_n in MAC_DRD1_SLABS:
        xy = _extract_drd1_xy(data_dir / f"macaque_{slab}_Set{set_n}.npz")
        hem = load_slab_polygon(data_dir, "macaque", slab)
        assert hem is not None, f"Missing macaque slab polygon for {slab}"
        hem = hem.copy()
        hem[:, 1] = -hem[:, 1]
        # Verify unit match: if xy median magnitude is ~20x polygon, scale polygon by 20
        if len(xy) > 0 and (np.max(np.abs(xy[:, 0])) > 5.0 * np.max(np.abs(hem[:, 0]))):
            hem = hem * 20.0
        mac_drd1.append(xy)
        mac_out.append(hem)

    hum_drd1, hum_out = [], []
    for slab, set_n in HUM_DRD1_SLABS:
        xy = _extract_drd1_xy(data_dir / f"human_{slab}_Set{set_n}.npz")
        hem = load_slab_polygon(data_dir, "human", slab)
        assert hem is not None, f"Missing human slab polygon for {slab}"
        hem = hem.copy()
        hem[:, 1] = -hem[:, 1]
        if len(xy) > 0 and (np.max(np.abs(xy[:, 0])) > 5.0 * np.max(np.abs(hem[:, 0]))):
            hem = hem * 20.0
        hum_drd1.append(xy)
        hum_out.append(hem)

    # 2. Render complete 3-species Figure 1A-C sequentially to keep peak RAM low
    fig = plt.figure(figsize=(13.5, 22.0), dpi=250)
    outer = fig.add_gridspec(6, 1, height_ratios=[1.15, 2.2, 1.15, 2.3, 1.15, 2.1], hspace=0.14)

    # Panel A: Marmoset
    ax_a_top = fig.add_subplot(outer[0, 0])
    _plot_staggered_drd1(ax_a_top, marm_drd1, marm_out, interval_label="200 µm", span_label="15 mm", step_x_frac=0.95, step_y_frac=0.06)
    ax_a_top.set_title("Common marmoset (Xenium) — DRD1 & 46 coronal sections", fontsize=12, fontweight="bold", pad=8)
    fig.text(0.03, 0.905, "A", fontsize=22, fontweight="bold")

    marm_obs = load_species_obs(
        data_dir, "marmoset", qc=True, need_coords=True, need_specimen=True, annot_cols=DOT_REGIONS, mmc_cols=("Group", "Neighborhood")
    )
    marm_qc = int(len(marm_obs))
    marm_n = _plot_montage(
        fig, outer[1, 0], marm_obs, "marmoset", data_dir, ncols=12, order_col="z_order",
        x_col="x_um", y_col="y_um", invert_y=False, scalebar_len=10000.0, show_region_legend=False
    )
    del marm_obs
    gc.collect()

    # Panel B: Macaque
    ax_b_top = fig.add_subplot(outer[2, 0])
    _plot_staggered_drd1(ax_b_top, mac_drd1, mac_out, interval_label="1 mm", span_label="30 mm", step_x_frac=0.95, step_y_frac=0.08)
    ax_b_top.set_title("Rhesus macaque (MERSCOPE) — DRD1 & 28 QC coronal sections", fontsize=12, fontweight="bold", pad=8)
    fig.text(0.03, 0.615, "B", fontsize=22, fontweight="bold")

    mac_obs = load_species_obs(
        data_dir, "macaque", qc=True, need_coords=True, need_specimen=True, annot_cols=DOT_REGIONS, mmc_cols=("Group", "Neighborhood")
    )
    mac_qc = int(len(mac_obs))
    mac_n = _plot_montage(
        fig, outer[3, 0], mac_obs, "macaque", data_dir, ncols=7, order_col="z_order",
        x_col="x_slab_pixel", y_col="y_slab_pixel", invert_y=True, scalebar_len=500.0, show_region_legend=False
    )
    del mac_obs
    gc.collect()

    # Panel C: Human
    ax_c_top = fig.add_subplot(outer[4, 0])
    _plot_staggered_drd1(ax_c_top, hum_drd1, hum_out, interval_label="1 mm", span_label="50 mm", step_x_frac=0.95, step_y_frac=0.06)
    ax_c_top.set_title("Human (MERSCOPE) — DRD1 & 19 coronal sections", fontsize=12, fontweight="bold", pad=8)
    fig.text(0.03, 0.320, "C", fontsize=22, fontweight="bold")

    hum_obs = load_species_obs(
        data_dir, "human", qc=True, need_coords=True, need_specimen=True, annot_cols=DOT_REGIONS, mmc_cols=("Group", "Neighborhood")
    )
    hum_qc = int(len(hum_obs))
    hum_n = _plot_montage(
        fig, outer[5, 0], hum_obs, "human", data_dir, ncols=7, order_col="slab_plane_order",
        x_col="x_slab_pixel", y_col="y_slab_pixel", invert_y=True, scalebar_len=500.0, show_region_legend=True
    )
    del hum_obs
    gc.collect()

    fig.savefig(out_dir / "fig1abc.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    write_metrics(
        out_dir,
        {
            "marmoset_qc_cells": marm_qc,
            "macaque_qc_cells": mac_qc,
            "human_qc_cells": hum_qc,
            "total_qc_cells": marm_qc + mac_qc + hum_qc,
            "marmoset_n_sections": marm_n,
            "macaque_n_sections": mac_n,
            "macaque_n_sections_collected_text": 28,
            "human_n_sections": hum_n,
            "n_drd1_showcase_sections_total": len(marm_drd1) + len(mac_drd1) + len(hum_drd1),
            "marmoset_drd1_total_spots": int(sum(len(x) for x in marm_drd1)),
            "macaque_drd1_total_spots": int(sum(len(x) for x in mac_drd1)),
            "human_drd1_total_spots": int(sum(len(x) for x in hum_drd1)),
        },
    )


if __name__ == "__main__":
    main()
