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
"""Reproduce Figure 1B: UMAP of human striatal MSN subtypes (~219,000 nuclei)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5

# Exact 10 MSN fine-subtype colors sampled from published Figure 1B/1C legend
MSN_SUBTYPE_COLORS: dict[str, str] = {
    "D1 matrix MSN": "#126F39",
    "D1 striosome MSN": "#59B36A",
    "D1 outlier MSN": "#E50048",
    "D1-TAFA1 MSN": "#30461F",
    "D2 matrix MSN": "#A0509A",
    "D2 striosome MSN": "#D9A0C8",
    "D2 outlier MSN": "#BD4693",
    "D2-TAFA1 MSN": "#643167",
    "D1 interface-CHST9": "#E35556",
    "D1 interface-HTR4": "#A91411",
}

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
    dy = (y1 - y0) * 0.13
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
    ax.text(ox + dx * 0.48, oy - (y1 - y0) * 0.015, "UMAP1", ha="center", va="top", fontsize=9.5)
    ax.text(
        ox - (x1 - x0) * 0.015,
        oy + dy * 0.50,
        "UMAP2",
        ha="right",
        va="center",
        rotation=90,
        fontsize=9.5,
    )


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = _get_env()
    rng = np.random.default_rng(seed)

    rds_path = data_dir / "Atlas_MSN.rds"
    obj = load_seurat_v5(rds_path, layers=(), load_umap=True, load_meta=True)
    meta: pd.DataFrame = obj["meta"]
    umap = np.asarray(obj["umap"], dtype=np.float64)
    n_cells = len(meta)

    subtypes = meta["Subtype"].astype(str).to_numpy()
    celltypes = meta["Celltype"].astype(str).to_numpy()

    # Map every cell to its exact published RGB hex color
    colors = np.array([MSN_SUBTYPE_COLORS[s] for s in subtypes], dtype=object)

    # Compute exact Celltype & Subtype summaries
    ct_counts = meta["Celltype"].astype(str).value_counts().to_dict()
    st_counts = meta["Subtype"].astype(str).value_counts().to_dict()
    centroids: dict[str, tuple[float, float]] = {}
    summary_rows = []
    for ct in CELLTYPE_ORDER:
        m = celltypes == ct
        xm, ym = float(np.median(umap[m, 0])), float(np.median(umap[m, 1]))
        centroids[ct] = (xm, ym)
        summary_rows.append(
            {
                "Celltype": ct,
                "n_nuclei": int(m.sum()),
                "pct_msn": round(100.0 * float(m.sum()) / n_cells, 3),
                "umap1_median": round(xm, 4),
                "umap2_median": round(ym, 4),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "fig1b_msn_summary.csv", index=False)

    # Render Figure 1B matching published layout (610 x 675 aspect)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "none"})
    fig, ax = plt.subplots(figsize=(6.4, 7.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    perm = rng.permutation(n_cells)
    ax.scatter(
        umap[perm, 0],
        umap[perm, 1],
        c=colors[perm],
        s=1.05,
        alpha=1.0,
        linewidths=0,
        rasterized=True,
    )

    ax.set_xlim(-5.2, 15.2)
    ax.set_ylim(-10.8, 13.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Cluster labels and clean straight pointer lines matching published Figure 1B
    # Each tuple: (display_text, target_xy, text_xy, ha, va)
    annotations = [
        ("D2 matrix", (-1.1, 6.2), (1.3, 4.1), "left", "center"),
        ("D2 striosome", (3.6, 8.9), (5.5, 7.6), "left", "center"),
        ("D2 outlier", (7.1, 11.4), (8.8, 10.6), "left", "center"),
        ("D1 outlier", (11.7, 3.8), (11.7, 6.5), "center", "bottom"),
        ("D1 interface", (11.6, 1.3), (11.6, -1.6), "center", "top"),
        (r"D2-$\it{TAFA1}$", (0.7, 1.8), (2.1, 2.2), "left", "center"),
        (r"D1-$\it{TAFA1}$", (1.3, -0.1), (3.0, -0.2), "left", "center"),
        ("D1 striosome", (3.6, -4.1), (5.0, -3.5), "left", "center"),
        ("D1 matrix", (0.4, -7.8), (2.1, -9.8), "left", "center"),
    ]
    for txt, xy, xytext, ha, va in annotations:
        ax.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=11.5,
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#111111", lw=1.15, shrinkA=2, shrinkB=0),
        )

    _draw_umap_arrows(ax)
    fig.text(0.025, 0.952, "B", fontsize=19.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(
        0.105,
        0.950,
        "UMAP of MSN subtypes (~219,000 nuclei)",
        fontsize=14.0,
        fontweight="normal",
        ha="left",
        va="center",
        color="#111111",
    )

    fig.subplots_adjust(left=0.04, right=0.98, top=0.915, bottom=0.03)
    fig.savefig(out_dir / "fig1b.png", dpi=300)
    fig.savefig(out_dir / "fig1b.pdf")
    plt.close(fig)

    metrics = {
        "n_msn_nuclei": int(n_cells),
        "n_celltypes": int(meta["Celltype"].nunique()),
        "n_subtypes": int(meta["Subtype"].nunique()),
        "n_donors": int(meta["donor_id"].nunique()),
        "n_libraries": int(meta["Sample"].nunique()),
        "n_d1_matrix_msn": int(ct_counts["D1 matrix MSN"]),
        "n_d2_matrix_msn": int(ct_counts["D2 matrix MSN"]),
        "n_d1_striosome_msn": int(ct_counts["D1 striosome MSN"]),
        "n_d2_striosome_msn": int(ct_counts["D2 striosome MSN"]),
        "n_d1_outlier_msn": int(ct_counts["D1 outlier MSN"]),
        "n_d2_outlier_msn": int(ct_counts["D2 outlier MSN"]),
        "n_d1_interface_msn": int(ct_counts["D1 interface MSN"]),
        "n_d1_interface_chst9": int(st_counts["D1 interface-CHST9"]),
        "n_d1_interface_htr4": int(st_counts["D1 interface-HTR4"]),
        "n_d1_tafa1_msn": int(ct_counts["D1-TAFA1 MSN"]),
        "n_d2_tafa1_msn": int(ct_counts["D2-TAFA1 MSN"]),
        "d2_matrix_above_d1_matrix": bool(centroids["D2 matrix MSN"][1] > centroids["D1 matrix MSN"][1]),
        "d1_outlier_right_of_matrix": bool(centroids["D1 outlier MSN"][0] > centroids["D1 matrix MSN"][0] + 8.0),
        "d1_outlier_above_d1_interface": bool(centroids["D1 outlier MSN"][1] > centroids["D1 interface MSN"][1]),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"fig1b done in {metrics['runtime_seconds']}s | n={n_cells:,}")


if __name__ == "__main__":
    main()
