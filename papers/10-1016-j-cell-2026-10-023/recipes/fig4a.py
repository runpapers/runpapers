# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "contourpy>=1.2",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figure 4A: Marmoset SPN gradient principal component (PCg) 12-level contour montage."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic_2d

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

Z_PLANES_4A = list(range(7, 34, 2))  # 14 coronal sections: 7, 9, 11, ..., 33
N_LEVELS = 12


def smooth_section_field(
    x: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    *,
    res: int = 120,
    sigma_um: float = 150.0,
    margin_um: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin scattered cell values onto a 2D grid, NaN-aware Gaussian smooth, and mask by cell distance."""
    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(y.min()), float(y.max())
    span_x = max(x1 - x0, 1.0)
    sigma_bins = sigma_um / (span_x / float(res))

    # Pad bounding box so distance mask stays strictly inside the grid
    px0, px1 = x0 - 1.5 * margin_um, x1 + 1.5 * margin_um
    py0, py1 = y0 - 1.5 * margin_um, y1 + 1.5 * margin_um
    ex = np.linspace(px0, px1, res + 1)
    ey = np.linspace(py0, py1, res + 1)

    val_sum, _, _, _ = binned_statistic_2d(x, y, v, statistic="sum", bins=[ex, ey])
    cnt, _, _, _ = binned_statistic_2d(x, y, v, statistic="count", bins=[ex, ey])
    val_sum = np.nan_to_num(val_sum.T, nan=0.0)
    cnt = cnt.T.astype(np.float64)

    num = gaussian_filter(val_sum, sigma=sigma_bins)
    den = gaussian_filter(cnt, sigma=sigma_bins)
    z_grid = num / np.maximum(den, 1e-9)

    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    gx, gy = np.meshgrid(cx, cy)

    dist, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([gx.ravel(), gy.ravel()]), k=1)
    z_grid[dist.reshape(gx.shape) > margin_um] = np.nan
    return gx, gy, z_grid


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    spn, kept_genes, loadings, var_ratio = t2.compute_spn_pcg(
        data_dir, "marmoset", use_rotated_marmoset=True, min_raw_mean=0.25, n_pcs=10
    )

    pc1_load = loadings[:, 1]
    pos_order = np.argsort(pc1_load)[::-1]
    neg_order = np.argsort(pc1_load)
    top1_pos = str(kept_genes[int(pos_order[0])])
    top1_neg = str(kept_genes[int(neg_order[0])])

    pd.DataFrame(
        {
            "gene": kept_genes,
            "pcg_loading": pc1_load,
        }
    ).sort_values("pcg_loading", ascending=False).to_csv(out_dir / "fig4a_marmoset_pcg_loadings.csv", index=False)

    # Smooth every marmoset section to compute shared global contour levels across the species
    grids: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for z_val, sec in spn.groupby("slab_z_order"):
        x = sec["x_um"].to_numpy()
        y = sec["y_um"].to_numpy()
        v = sec["PC_1"].to_numpy()
        if len(x) < 20:
            continue
        grids[int(z_val)] = smooth_section_field(x, y, v, res=120, sigma_um=150.0, margin_um=50.0)

    pooled = np.concatenate([g[2][np.isfinite(g[2])].ravel() for g in grids.values()])
    vmin = float(pooled.min())
    vmax = float(pooled.max())
    levels = np.linspace(vmin, vmax, N_LEVELS + 1)
    cmap = plt.get_cmap("viridis")
    norm = BoundaryNorm(levels, ncolors=cmap.N)

    plotted_zs = [z for z in Z_PLANES_4A if z in grids]
    sec_rows = []
    for z in plotted_zs:
        sub = spn[spn["slab_z_order"] == z]
        sec_rows.append(
            {
                "z_order": z,
                "n_spns": len(sub),
                "mean_pcg": round(float(sub["PC_1"].mean()), 4),
                "min_pcg_smoothed": round(float(np.nanmin(grids[z][2])), 4),
                "max_pcg_smoothed": round(float(np.nanmax(grids[z][2])), 4),
            }
        )
    pd.DataFrame(sec_rows).to_csv(out_dir / "fig4a_contour_sections.csv", index=False)

    metrics = {
        "n_marmoset_spns": len(spn),
        "n_genes_gt_025": len(kept_genes),
        "n_contour_sections": len(plotted_zs),
        "n_contour_levels": N_LEVELS,
        "top1_pos_gene_marmoset": top1_pos,
        "top1_neg_gene_marmoset": top1_neg,
        "pcg_colorbar_min": round(vmin, 2),
        "pcg_colorbar_max": round(vmax, 2),
        "pcg_var_ratio": round(float(var_ratio[1]), 5),
    }

    # Render Figure 4A: 2 rows x 7 columns montage + shared PCg colorbar
    fig, axes = plt.subplots(2, 7, figsize=(13.6, 4.1), dpi=300, sharex=True, sharey=True)
    cf = None
    for ax, z in zip(axes.ravel(), plotted_zs):
        gx, gy, zg = grids[z]
        cf = ax.contourf(gx, gy, zg, levels=levels, norm=norm, cmap=cmap, extend="both")
        ax.contour(gx, gy, zg, levels=levels, colors="white", linewidths=0.45)
        ax.set_aspect("equal")
        ax.axis("off")

    for ax in axes.ravel()[len(plotted_zs):]:
        ax.axis("off")

    # 2 mm scale bar and D/L compass on top-left section
    ax0 = axes[0, 0]
    t2.add_scale_bar(ax0, 2000.0, label="2 mm", x_frac=0.58, y_frac=0.04, lw=2.6, fontsize=8.5, show_label=True)
    t2.add_dl_compass(ax0, x0=-0.10, y0=0.14, length=0.18, fontsize=8.5)

    # Rostral (R) and Caudal (C) arrows matching published Figure 4A
    fig.text(0.068, 0.945, "R", fontsize=11, ha="center", va="bottom")
    fig.add_artist(
        matplotlib.patches.FancyArrowPatch(
            (0.088, 0.925), (0.048, 0.925), transform=fig.transFigure, arrowstyle="simple", mutation_scale=13, color="#222222"
        )
    )
    fig.text(0.822, 0.112, "C", fontsize=11, ha="center", va="bottom")
    fig.add_artist(
        matplotlib.patches.FancyArrowPatch(
            (0.802, 0.092), (0.842, 0.092), transform=fig.transFigure, arrowstyle="simple", mutation_scale=13, color="#222222"
        )
    )

    fig.subplots_adjust(left=0.055, right=0.885, top=0.92, bottom=0.06, wspace=0.04, hspace=0.08)

    cax = fig.add_axes([0.922, 0.12, 0.015, 0.78])
    cb = fig.colorbar(cf, cax=cax, extend="both")
    tick_idx = [0, 2, 4, 6, 8, 10, 12]
    cb.set_ticks([levels[i] for i in tick_idx])
    cb.set_ticklabels([f"{levels[i]:.2f}" for i in tick_idx])
    cb.ax.tick_params(labelsize=8.5)
    fig.text(0.914, 0.51, r"PC$_{\mathrm{g}}$", fontsize=10.5, ha="right", va="center")
    cb.outline.set_visible(False)

    fig.text(0.01, 0.97, "A", fontsize=14, fontweight="bold", va="top")
    fig.savefig(out_dir / "fig4a.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
