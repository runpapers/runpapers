#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
# ]
# ///
"""Reproduce Figure 3A(i): Matrix MSNs harbor CNR1-CRYM gradients with dorsal/ventral UMAP inset."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5

DORSAL_COLOR = "#069A9D"
VENTRAL_COLOR = "#E37400"
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "cnr1_crym_bwr",
    ["#3B4798", "#6876BD", "#FFFFFF", "#F05048", "#E3000B"],
    N=256,
)

CELLTYPE_ORDER: list[str] = [
    "D1 matrix MSN",
    "D2 matrix MSN",
    "D1 striosome MSN",
    "D2 striosome MSN",
    "D1 outlier MSN",
    "D2 outlier MSN",
    "D1-TAFA1 MSN",
    "D2-TAFA1 MSN",
    "D1 interface MSN",
]


def _get_env() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir, seed


def _draw_umap_arrows(ax: plt.Axes) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = (x1 - x0) * 0.14
    dy = (y1 - y0) * 0.12
    ox = x0 + (x1 - x0) * 0.045
    oy = y0 + (y1 - y0) * 0.055
    ax.annotate(
        "",
        xy=(ox + dx, oy),
        xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(ox, oy + dy),
        xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=10),
    )
    ax.text(ox + dx * 0.48, oy - (y1 - y0) * 0.015, "UMAP1", ha="center", va="top", fontsize=9.2)
    ax.text(
        ox - (x1 - x0) * 0.015,
        oy + dy * 0.50,
        "UMAP2",
        ha="right",
        va="center",
        rotation=90,
        fontsize=9.2,
    )


def _draw_kde_dashed_outline(
    ax: plt.Axes,
    pts: np.ndarray,
    *,
    mass_frac: float = 0.965,
    sigma: float = 3.5,
    lw: float = 1.35,
) -> None:
    """Draw a smooth dashed outer contour around a matrix MSN lobe."""
    x, y = pts[:, 0], pts[:, 1]
    pad_x = 1.6
    pad_y = 1.6
    xmin, xmax = float(np.percentile(x, 0.5) - pad_x), float(np.percentile(x, 99.5) + pad_x)
    ymin, ymax = float(np.percentile(y, 0.5) - pad_y), float(np.percentile(y, 99.5) + pad_y)
    nx, ny = 140, 140
    H, xe, ye = np.histogram2d(x, y, bins=[nx, ny], range=[[xmin, xmax], [ymin, ymax]])
    Z = gaussian_filter(H.T, sigma=sigma)
    flat = np.sort(Z.ravel())[::-1]
    csum = np.cumsum(flat) / max(flat.sum(), 1e-12)
    thr = float(flat[np.searchsorted(csum, mass_frac)])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    ax.contour(xc, yc, Z, levels=[thr], colors=["#111111"], linewidths=lw, linestyles=[(0, (3.2, 2.2))], zorder=6)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = _get_env()
    rng = np.random.default_rng(seed)

    rds_path = data_dir / "Atlas_MSN.rds"
    obj = load_seurat_v5(rds_path, layers=("data",), load_umap=True, load_meta=True)
    meta: pd.DataFrame = obj["meta"]
    umap = np.asarray(obj["umap"], dtype=np.float64)
    features: list[str] = obj["features"]
    data_csc = obj["layers"]["data"]

    feat_idx = {g: i for i, g in enumerate(features)}
    cnr1_expr = np.asarray(data_csc[feat_idx["CNR1"], :].todense()).ravel().astype(np.float64)
    crym_expr = np.asarray(data_csc[feat_idx["CRYM"], :].todense()).ravel().astype(np.float64)
    score = cnr1_expr - crym_expr

    # Free sparse matrix immediately
    del obj["layers"], data_csc

    n_cells = len(meta)
    celltypes = meta["Celltype"].astype(str).to_numpy()
    regions = meta["region"].astype(str).to_numpy()
    is_dorsal = np.isin(regions, ["Putamen", "Caudate"])
    is_ventral = regions == "NAc"

    # Compute per-subtype gradient summary CSV
    rows = []
    sub_stats: dict[str, dict[str, float]] = {}
    for ct in CELLTYPE_ORDER:
        m = celltypes == ct
        md = m & is_dorsal
        mv = m & is_ventral
        st = {
            "n_nuclei": int(m.sum()),
            "n_dorsal": int(md.sum()),
            "n_ventral": int(mv.sum()),
            "all_mean": round(float(score[m].mean()), 4),
            "dorsal_mean": round(float(score[md].mean()), 4),
            "ventral_mean": round(float(score[mv].mean()), 4),
            "dv_diff": round(float(score[md].mean() - score[mv].mean()), 4),
            "p05": round(float(np.percentile(score[m], 5)), 4),
            "p95": round(float(np.percentile(score[m], 95)), 4),
        }
        sub_stats[ct] = st
        rows.append({"Celltype": ct, **st})
    pd.DataFrame(rows).to_csv(out_dir / "fig3ai_gradient_summary.csv", index=False)

    d1m = celltypes == "D1 matrix MSN"
    d2m = celltypes == "D2 matrix MSN"
    rho_d1 = float(spearmanr(score[d1m], is_dorsal[d1m].astype(float)).statistic)
    rho_d2 = float(spearmanr(score[d2m], is_dorsal[d2m].astype(float)).statistic)

    # Colorbar-anchored ventromedial outer rim (leftmost 25% UMAP1) vs dorsolateral core (rightmost 40% UMAP1)
    zone_means: dict[str, float] = {}
    for prefix, mask in (("d1_matrix", d1m), ("d2_matrix", d2m)):
        q25, q60 = np.percentile(umap[mask, 0], [25, 60])
        zone_means[f"{prefix}_rim_mean"] = round(float(score[mask & (umap[:, 0] <= q25)].mean()), 4)
        zone_means[f"{prefix}_core_mean"] = round(float(score[mask & (umap[:, 0] >= q60)].mean()), 4)

    # 15-NN UMAP-neighborhood local mean for smooth visual display (metrics stay raw single-nucleus scores)
    tree = cKDTree(umap)
    _, nn_idx = tree.query(umap, k=15)
    score_display = score[nn_idx].mean(axis=1)

    # Render Figure 3A(i) matching published layout (562 x 642 -> 6.3 x 7.1 in)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "none"})
    fig = plt.figure(figsize=(6.3, 7.1))
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.04, 0.045, 0.94, 0.875])
    ax.set_facecolor("white")

    # Shuffled order of 15-NN locally smoothed scores reproduces the pale-blue rim and solid red core cleanly
    perm = rng.permutation(n_cells)
    norm = Normalize(vmin=-2.0, vmax=2.0, clip=True)
    ax.scatter(
        umap[perm, 0],
        umap[perm, 1],
        c=score_display[perm],
        cmap=SCORE_CMAP,
        norm=norm,
        s=0.35,
        alpha=0.80,
        linewidths=0,
        rasterized=True,
    )

    # Smooth bold dashed black outlines around D2 matrix and D1 matrix lobes
    _draw_kde_dashed_outline(ax, umap[d2m], mass_frac=0.965, sigma=3.8, lw=1.4)
    _draw_kde_dashed_outline(ax, umap[d1m], mass_frac=0.965, sigma=3.8, lw=1.4)

    ax.set_xlim(-5.2, 15.2)
    ax.set_ylim(-10.8, 13.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # All 9 MSN labels with clean straight leader lines matching published Figure 3A(i)
    annotations = [
        ("D2 matrix", (-0.8, 6.2), (1.3, 4.1), "left", "center"),
        ("D2 striosome", (3.6, 8.9), (5.5, 6.8), "left", "center"),
        ("D2 outlier", (7.1, 11.4), (7.6, 8.9), "center", "top"),
        ("D1 outlier", (11.7, 3.8), (12.0, 6.3), "center", "bottom"),
        ("D1 interface", (11.0, 0.5), (8.6, 0.9), "right", "center"),
        (r"D2-$\it{TAFA1}$", (0.7, 1.8), (2.2, 2.2), "left", "center"),
        (r"D1-$\it{TAFA1}$", (1.3, -0.1), (3.1, -0.2), "left", "center"),
        ("D1 striosome", (3.6, -4.1), (4.6, -2.2), "center", "bottom"),
        ("D1 matrix", (-0.4, -7.8), (2.5, -10.0), "left", "center"),
    ]
    for txt, xy, xytext, ha, va in annotations:
        ax.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=11.0,
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#111111", lw=1.15, shrinkA=2, shrinkB=0),
            zorder=8,
        )

    _draw_umap_arrows(ax)
    ax.set_title(
        r"(i)  Matrix MSNs harbor $\it{CNR1}$-$\it{CRYM}$ gradients",
        fontsize=13.2,
        fontweight="normal",
        loc="left",
        pad=8,
        color="#111111",
    )

    # Top-right horizontal CNR1 - CRYM colorbar
    cax = fig.add_axes([0.785, 0.77, 0.165, 0.042])
    sm = plt.cm.ScalarMappable(cmap=SCORE_CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-2, 0, 2])
    cb.ax.tick_params(labelsize=9.5, length=3.5, pad=2, width=0.9)
    for sp in cb.ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.9)
    cb.ax.set_title(r"$\it{CNR1}$ - $\it{CRYM}$" + "\nscore", fontsize=10.5, pad=4, color="#111111")

    # Bottom-right rounded dashed inset: dorsal (Putamen+Caudate, teal) vs ventral (NAc, orange)
    ax_frame = fig.add_axes([0.615, 0.075, 0.355, 0.285])
    ax_frame.set_xlim(0, 1)
    ax_frame.set_ylim(0, 1)
    ax_frame.axis("off")
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.96,
        0.96,
        boxstyle="round,pad=0.015,rounding_size=0.09",
        facecolor="white",
        edgecolor="#222222",
        linewidth=1.0,
        linestyle=(0, (3.2, 2.2)),
        zorder=1,
    )
    ax_frame.add_patch(box)

    ax_in = fig.add_axes([0.630, 0.095, 0.320, 0.245])
    ax_in.set_facecolor("none")
    reg_colors = np.where(is_dorsal, DORSAL_COLOR, VENTRAL_COLOR)
    # Unshuffled Seurat object order matches published inset's clean orange outer rims and solid teal cores
    ax_in.scatter(
        umap[:, 0],
        umap[:, 1],
        c=reg_colors,
        s=0.22,
        alpha=0.70,
        linewidths=0,
        rasterized=True,
    )
    ax_in.set_xlim(-5.0, 14.8)
    ax_in.set_ylim(-10.2, 13.4)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_visible(False)

    # Dorsal & ventral swatches inside bottom-right of inset box
    ax_frame.scatter([0.56, 0.56], [0.29, 0.14], s=140, c=[DORSAL_COLOR, VENTRAL_COLOR],
                     edgecolors="#222222", linewidths=0.8, zorder=5)
    ax_frame.text(0.65, 0.29, "dorsal", ha="left", va="center", fontsize=10.5, color="#111111", zorder=5)
    ax_frame.text(0.65, 0.14, "ventral", ha="left", va="center", fontsize=10.5, color="#111111", zorder=5)

    fig.text(
        0.50,
        0.012,
        "UMAP displays 15-NN locally smoothed CNR1-CRYM scores (clamped [-2, 2]); metrics report raw single-nucleus scores.",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="#555555",
        style="italic",
    )

    fig.savefig(out_dir / "fig3ai.png", dpi=300)
    fig.savefig(out_dir / "fig3ai.pdf")
    plt.close(fig)

    metrics = {
        "n_msn_nuclei": int(n_cells),
        "n_dorsal_msn": int(is_dorsal.sum()),
        "n_ventral_msn": int(is_ventral.sum()),
        "n_d1_matrix_msn": int(d1m.sum()),
        "n_d2_matrix_msn": int(d2m.sum()),
        "d1_matrix_dorsal_mean": sub_stats["D1 matrix MSN"]["dorsal_mean"],
        "d1_matrix_ventral_mean": sub_stats["D1 matrix MSN"]["ventral_mean"],
        "d1_matrix_dv_diff": sub_stats["D1 matrix MSN"]["dv_diff"],
        "d2_matrix_dorsal_mean": sub_stats["D2 matrix MSN"]["dorsal_mean"],
        "d2_matrix_ventral_mean": sub_stats["D2 matrix MSN"]["ventral_mean"],
        "d2_matrix_dv_diff": sub_stats["D2 matrix MSN"]["dv_diff"],
        "d1_striosome_dorsal_mean": sub_stats["D1 striosome MSN"]["dorsal_mean"],
        "d2_striosome_dorsal_mean": sub_stats["D2 striosome MSN"]["dorsal_mean"],
        "d1_tafa1_all_mean": sub_stats["D1-TAFA1 MSN"]["all_mean"],
        "d2_tafa1_all_mean": sub_stats["D2-TAFA1 MSN"]["all_mean"],
        "d1_matrix_rim_mean": zone_means["d1_matrix_rim_mean"],
        "d1_matrix_core_mean": zone_means["d1_matrix_core_mean"],
        "d2_matrix_rim_mean": zone_means["d2_matrix_rim_mean"],
        "d2_matrix_core_mean": zone_means["d2_matrix_core_mean"],
        "d1_matrix_spearman_rho_dorsal": round(rho_d1, 4),
        "d2_matrix_spearman_rho_dorsal": round(rho_d2, 4),
        "both_matrix_dorsal_gt_ventral": bool(
            sub_stats["D1 matrix MSN"]["dv_diff"] > 0.25 and sub_stats["D2 matrix MSN"]["dv_diff"] > 0.25
        ),
        "d1_matrix_dv_shift_gt_0p2": bool(sub_stats["D1 matrix MSN"]["dv_diff"] > 0.20),
        "d2_matrix_dv_shift_gt_0p2": bool(sub_stats["D2 matrix MSN"]["dv_diff"] > 0.20),
        "d1_tafa1_ventromedial_lt_neg0p2": bool(sub_stats["D1-TAFA1 MSN"]["all_mean"] < -0.20),
        "d2_tafa1_ventromedial_lt_neg0p25": bool(sub_stats["D2-TAFA1 MSN"]["all_mean"] < -0.25),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"fig3ai done in {metrics['runtime_seconds']}s | D1 dv={metrics['d1_matrix_dv_diff']}, D2 dv={metrics['d2_matrix_dv_diff']}")


if __name__ == "__main__":
    main()
