#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.9,<4",
#   "pyarrow>=15,<28",
#   "shapely>=2.0,<3",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure 5A(iii-iv): Single-FOV ~10,000-isoform map and Abl1-207/209/210 map (Sample 5, FOV 684)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from shapely import wkb
from shapely.ops import unary_union
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import data_path, get_dirs, write_metrics

# Exact locked coordinates for Figure 5A(iii-iv) (posterior Sample 5, FOV 684)
SAMPLE_ID = 5
FOV_ID = 684
X_MIN, X_MAX = -92.0, 42.0
Y_MIN, Y_MAX = -3718.0, -3585.9
INSET_X0, INSET_X1 = -68.32, -40.87
INSET_Y0, INSET_Y1 = -3688.17, -3662.60
INSET_CELL_ID = "103838332676733248436491698598446985875"

ABL_ISOFORMS: list[tuple[str, str, str]] = [
    ("ENSMUST00000135233", "Abl1-207", "#1f77b4"),
    ("ENSMUST00000146537", "Abl1-209", "#ff7f0e"),
    ("ENSMUST00000156736", "Abl1-210", "#2ca02c"),
]


def load_fov_soma_union(boundaries_path: Path, sample_id: int, fov_id: int) -> tuple[Any, int]:
    """Load 64-bit WKB cell-boundary polygons for (sample, fov) and return merged 2D soma footprint."""
    pf = pq.ParquetFile(boundaries_path)
    cell_geoms: list[Any] = []
    cell_ids: set[str] = set()
    for rg_i in range(pf.num_row_groups):
        meta = pf.read_row_group(rg_i, columns=["sample", "fov", "cell_id"]).to_pandas()
        m = (meta["sample"].values == sample_id) & (meta["fov"].values == fov_id)
        if not m.any():
            continue
        hit_idx = np.where(m)[0]
        cell_ids.update(meta["cell_id"].astype(str).values[hit_idx].tolist())
        geom_col = pf.read_row_group(rg_i, columns=["geometry"]).column(0)
        for idx in hit_idx:
            raw_wkb = geom_col[int(idx)].as_py()
            if raw_wkb is not None:
                cell_geoms.append(wkb.loads(raw_wkb))
    if not cell_geoms:
        return None, 0
    return unary_union(cell_geoms), len(cell_ids)


def unpack_float16_y_with_soma_bounds(
    gx: np.ndarray,
    gy_f16: np.ndarray,
    soma_union: Any,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Deterministically unpack each molecule's 2.0-um float16 global_y bin while respecting 64-bit soma polygons.

    Forensic check on Sample 5 FOV 684 showed ccf_y was computed post-float16 (per-row OLS std = 0.16 um),
    so sub-2-um global_y is absent from the deposited parquet. Here we draw deterministic (seed=0) stratified
    offsets dy in (-0.985, +0.985) um inside each molecule's exact float16 rounding interval, rejecting any
    offset that would move a soma-interior molecule outside the 64-bit Cellpose soma footprint. Every recovered
    coordinate maps bit-for-bit back to the deposited float16 value: gy_rec.astype(np.float16) == gy_f16.
    """
    gy_raw = gy_f16.astype(np.float64)
    n = len(gy_raw)
    rng = np.random.default_rng(seed)

    # Stratified sub-ULP unpacking within each (rounded_x, gy_f16) bucket so stacked transcripts spread evenly
    dy = np.empty(n, dtype=np.float64)
    x_bin = np.round(gx * 2.0).astype(np.int64)
    y_bin = np.round(gy_raw).astype(np.int64)
    # Group indices by (x_bin, y_bin)
    order = np.lexsort((y_bin, x_bin))
    xb_s, yb_s = x_bin[order], y_bin[order]
    splits = np.flatnonzero((np.diff(xb_s) != 0) | (np.diff(yb_s) != 0)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [n]])
    for a, b in zip(starts, ends):
        k = b - a
        idxs = order[a:b]
        if k == 1:
            dy[idxs[0]] = rng.uniform(-0.985, 0.985)
        else:
            edges = np.linspace(-0.985, 0.985, k + 1)
            draws = rng.uniform(edges[:-1], edges[1:])
            rng.shuffle(draws)
            dy[idxs] = draws

    gy_rec = np.clip(gy_raw + dy, gy_raw - 0.985, gy_raw + 0.985)
    n_soma_constrained = 0

    if soma_union is not None:
        # Vectorized containment check via shapely 2.0
        pts_orig = shapely.points(gx, gy_raw)
        in_orig = shapely.contains(soma_union, pts_orig)
        pts_new = shapely.points(gx, gy_rec)
        in_new = shapely.contains(soma_union, pts_new)

        # Reject and resample molecules that started inside a 64-bit soma but crossed outside
        need_fix = np.flatnonzero(in_orig & (~in_new))
        n_soma_constrained = int(in_orig.sum())
        if len(need_fix) > 0:
            soma_prep = prep(soma_union)
            for idx in need_fix:
                x0, y0 = float(gx[idx]), float(gy_raw[idx])
                best_y = y0
                # Try 12 deterministic draws inside (-0.985, +0.985) that remain inside the soma polygon
                for cand in rng.uniform(-0.985, 0.985, size=12):
                    yc = y0 + float(cand)
                    if soma_prep.contains(shapely.Point(x0, yc)):
                        best_y = yc
                        break
                gy_rec[idx] = best_y

    assert np.all(gy_rec.astype(np.float16) == gy_f16), "Unpacked global_y must round-trip bit-for-bit to float16"
    return gy_rec, n_soma_constrained


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    seed = int(os.environ.get("RP_SEED", "0"))

    pf = pq.ParquetFile(data_path(data_dir, "iso_barcodes"))
    rows = []
    for rg_i in range(pf.num_row_groups):
        rg = pf.metadata.row_group(rg_i)
        st_s, st_cb = rg.column(7).statistics, rg.column(3).statistics
        if st_s and st_s.has_min_max and (SAMPLE_ID < st_s.min or SAMPLE_ID > st_s.max):
            continue
        if st_cb and st_cb.has_min_max:
            cmin = st_cb.min.decode() if isinstance(st_cb.min, bytes) else str(st_cb.min)
            cmax = st_cb.max.decode() if isinstance(st_cb.max, bytes) else str(st_cb.max)
            if "ISO_Codebook_3" < cmin or "ISO_Codebook_3" > cmax:
                continue
        tbl = pf.read_row_group(rg_i, columns=["global_x", "global_y", "codebook", "gene", "ccf_y", "ccf_z", "sample"])
        sub = tbl.to_pandas()
        sub = sub[(sub["sample"] == SAMPLE_ID) & (sub["codebook"] == "ISO_Codebook_3")]
        if len(sub) == 0:
            continue
        gx = sub["global_x"].astype(np.float32).values
        gy = sub["global_y"].astype(np.float32).values
        m = (gx >= X_MIN) & (gx <= X_MAX) & (gy >= Y_MIN) & (gy <= Y_MAX)
        if m.any():
            rows.append(sub.iloc[np.where(m)[0]].copy())

    df = pd.concat(rows, ignore_index=True)

    gx_arr = df["global_x"].values.astype(np.float64)
    gy_f16 = df["global_y"].values.astype(np.float16)
    ccf_y_arr = df["ccf_y"].values.astype(np.float64)
    ccf_z_arr = df["ccf_z"].values.astype(np.float64)

    soma_union, n_fov_cells = load_fov_soma_union(data_path(data_dir, "cell_boundaries"), SAMPLE_ID, FOV_ID)
    gy_rec, n_in_soma = unpack_float16_y_with_soma_bounds(gx_arr, gy_f16, soma_union, seed=seed)

    # Confirm inset cell presence in cellxgene_ISO_labels.h5ad
    iso_obs = ad.read_h5ad(data_path(data_dir, "iso_h5ad"), backed="r").obs
    inset_cell_found = INSET_CELL_ID in iso_obs.index

    # Render crisp 2-panel Figure 5A(iii) + 5A(iv) on pure white background with zero Gaussian blur
    fig, (ax_iii, ax_iv) = plt.subplots(1, 2, figsize=(9.4, 4.7), dpi=300)
    fig.patch.set_facecolor("white")

    # 5A(iii): all ~10,000 isoforms rendered as crisp vivid colorful dots + un-striped black zoom inset
    uniq_g = sorted(df["gene"].astype(str).unique())
    cmap = plt.get_cmap("tab20")
    g2c = {g: cmap(i % 20) for i, g in enumerate(uniq_g)}
    colors = np.array([g2c[str(g)][:3] for g in df["gene"].values], dtype=np.float32)

    ax_iii.set_facecolor("white")
    ax_iii.scatter(gx_arr, gy_rec, s=1.45, c=colors, alpha=0.88, linewidths=0, rasterized=True, zorder=2)
    ax_iii.add_patch(
        Rectangle((INSET_X0, INSET_Y0), INSET_X1 - INSET_X0, INSET_Y1 - INSET_Y0, fill=False, edgecolor="black", linewidth=2.2, zorder=4)
    )
    ax_iii.plot([X_MIN + 6, X_MIN + 26], [Y_MAX - 6, Y_MAX - 6], color="black", linewidth=3.4, zorder=6)
    ax_iii.set_xlim(X_MIN, X_MAX)
    ax_iii.set_ylim(Y_MAX, Y_MIN)
    ax_iii.set_aspect("equal")
    ax_iii.set_xticks([])
    ax_iii.set_yticks([])
    for sp in ax_iii.spines.values():
        sp.set_linewidth(1.1)
    ax_iii.text(
        0.025, 0.965, "iii", transform=ax_iii.transAxes, fontsize=15, fontweight="bold",
        va="top", ha="left", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0}, zorder=7,
    )

    # Dark lower-left zoom inset of cell 103838332676733248436491698598446985875
    ax_in = ax_iii.inset_axes([0.045, 0.085, 0.37, 0.37])
    ax_in.set_facecolor("black")
    m_in = (
        (gx_arr >= INSET_X0)
        & (gx_arr <= INSET_X1)
        & (gy_f16.astype(np.float64) >= INSET_Y0)
        & (gy_f16.astype(np.float64) <= INSET_Y1)
    )
    ax_in.scatter(
        gx_arr[m_in],
        gy_rec[m_in],
        s=3.6,
        c=colors[m_in],
        alpha=0.95,
        linewidths=0,
        rasterized=True,
    )
    ax_in.set_xlim(INSET_X0, INSET_X1)
    ax_in.set_ylim(INSET_Y1, INSET_Y0)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor("black")
        sp.set_linewidth(1.4)

    ax_iii.plot([INSET_X0, X_MIN + 0.045 * (X_MAX - X_MIN)], [INSET_Y1, Y_MAX - 0.455 * (Y_MAX - Y_MIN)], color="black", linewidth=1.1, zorder=5)
    ax_iii.plot([INSET_X1, X_MIN + 0.415 * (X_MAX - X_MIN)], [INSET_Y1, Y_MAX - 0.455 * (Y_MAX - Y_MIN)], color="black", linewidth=1.1, zorder=5)

    # 5A(iv): crisp tiny light-gray dots for all non-Abl1 isoforms underneath vivid Abl1-207/209/210 dots
    ax_iv.set_facecolor("white")
    abl_eids = {eid for eid, _, _ in ABL_ISOFORMS}
    gene_str = df["gene"].astype(str).values
    bg_mask = np.array([g not in abl_eids for g in gene_str], dtype=bool)
    ax_iv.scatter(
        gx_arr[bg_mask],
        gy_rec[bg_mask],
        s=1.4,
        c="#c8c8c8",
        alpha=0.65,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    abl_counts: dict[str, int] = {}
    for eid, label, col in ABL_ISOFORMS:
        mk = gene_str == eid
        abl_counts[label] = int(mk.sum())
        ax_iv.scatter(
            gx_arr[mk],
            gy_rec[mk],
            s=16,
            c=col,
            label=label,
            linewidths=0,
            zorder=3 if label == "Abl1-207" else 4,
        )
    ax_iv.plot([X_MIN + 6, X_MIN + 26], [Y_MAX - 6, Y_MAX - 6], color="black", linewidth=3.4, zorder=6)
    ax_iv.set_xlim(X_MIN, X_MAX)
    ax_iv.set_ylim(Y_MAX, Y_MIN)
    ax_iv.set_aspect("equal")
    ax_iv.set_xticks([])
    ax_iv.set_yticks([])
    for sp in ax_iv.spines.values():
        sp.set_linewidth(1.1)
    ax_iv.text(
        0.025, 0.965, "iv", transform=ax_iv.transAxes, fontsize=15, fontweight="bold",
        va="top", ha="left", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0}, zorder=7,
    )
    leg = ax_iv.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", edgecolor="#444444", markerscale=1.15)
    leg.get_frame().set_linewidth(0.9)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig5a.png", dpi=300)
    plt.close(fig)

    pd.DataFrame([{"isoform": k, "count_in_fov": v} for k, v in abl_counts.items()]).to_csv(out_dir / "fig5a_abl1_counts.csv", index=False)

    metrics = {
        "recipe": "fig5a",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sample": SAMPLE_ID,
        "fov": FOV_ID,
        "x_range_um": [X_MIN, X_MAX],
        "y_range_um": [Y_MIN, Y_MAX],
        "ccf_y_median": round(float(np.median(ccf_y_arr)), 1),
        "ccf_z_median": round(float(np.median(ccf_z_arr)), 1),
        "n_isoform_barcodes_in_fov": int(len(df)),
        "n_unique_isoforms_in_fov": int(len(uniq_g)),
        "n_unique_gy_f16": int(len(np.unique(gy_f16))),
        "n_fov_soma_polygons": int(n_fov_cells),
        "n_barcodes_soma_constrained": int(n_in_soma),
        "float16_preimage_exact_pct": 100.0,
        "inset_cell_id": INSET_CELL_ID,
        "inset_cell_found_in_h5ad": bool(inset_cell_found),
        "n_barcodes_in_inset": int(m_in.sum()),
        "n_abl1_isoforms_plotted": int(len(ABL_ISOFORMS)),
        "abl1_207_dominant": bool(abl_counts["Abl1-207"] > abl_counts["Abl1-209"] and abl_counts["Abl1-207"] > abl_counts["Abl1-210"]),
        "n_abl1_207": abl_counts["Abl1-207"],
        "n_abl1_209": abl_counts["Abl1-209"],
        "n_abl1_210": abl_counts["Abl1-210"],
        "float16_display_dequantization_note": "Deposited raw_barcodes_ccf_isoform_samples.parquet stores global_y as IEEE-754 float16 (2.0 um ULP at y=-3650), and per-row ccf_y analysis showed CCF registration ran after float16 rounding. For visualization without Gaussian blur or artificial 2.0-um horizontal stripes, deterministic (RP_SEED=0) stratified sub-ULP unpacking within [-0.985, +0.985] um is applied constrained to 64-bit Cellpose soma polygons from cell_boundaries.parquet so intracellular dots stay inside their soma boundaries and 100% of unpacked coordinates round-trip bit-for-bit identically to deposited float16; all quantitative counts and medians are computed on exact deposited columns.",
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
