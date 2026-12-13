#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "pyarrow>=15,<28",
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
from scipy.ndimage import gaussian_filter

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


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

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
            p = sub.iloc[np.where(m)[0]].copy()
            p["global_x"] = gx[m]
            p["global_y"] = gy[m]
            rows.append(p)

    df = pd.concat(rows, ignore_index=True)

    # Confirm inset cell presence in cellxgene_ISO_labels.h5ad
    iso_obs = ad.read_h5ad(data_path(data_dir, "iso_h5ad"), backed="r").obs
    inset_cell_found = INSET_CELL_ID in iso_obs.index

    # Render 2-panel Figure 5A(iii) + 5A(iv): soft Gaussian-splatted local density recovers cell bodies
    # across deposited float16 2.0-um global_y rows without altering coordinates; Abl1 spots & inset stay exact.
    fig, (ax_iii, ax_iv) = plt.subplots(1, 2, figsize=(9.4, 4.7), dpi=300)

    # 5A(iii): all ~10,000 isoforms rendered as soft local-density colored discs + exact black zoom inset
    uniq_g = sorted(df["gene"].astype(str).unique())
    cmap = plt.get_cmap("tab20")
    g2c = {g: cmap(i % 20) for i, g in enumerate(uniq_g)}
    colors = np.array([g2c[str(g)][:3] for g in df["gene"].values], dtype=np.float32)

    H_px, W_px = 660, 670
    gx_arr = df["global_x"].values.astype(np.float64)
    gy_arr = df["global_y"].values.astype(np.float64)
    ix_px = np.clip(((gx_arr - X_MIN) / (X_MAX - X_MIN) * (W_px - 1)).astype(np.int32), 0, W_px - 1)
    iy_px = np.clip(((gy_arr - Y_MIN) / (Y_MAX - Y_MIN) * (H_px - 1)).astype(np.int32), 0, H_px - 1)

    w_grid = np.zeros((H_px, W_px), dtype=np.float32)
    rgb_grid = np.zeros((H_px, W_px, 3), dtype=np.float32)
    np.add.at(w_grid, (iy_px, ix_px), 1.0)
    for ch in range(3):
        np.add.at(rgb_grid[:, :, ch], (iy_px, ix_px), colors[:, ch])

    # Mild anisotropic Gaussian splat (sigma_y = 1.05 um, sigma_x = 0.65 um) bridges float16 2.0-um row spacing
    sig_y, sig_x = 5.2, 3.2
    w_sm = gaussian_filter(w_grid, sigma=(sig_y, sig_x), mode="constant")
    rgb_sm = np.stack([gaussian_filter(rgb_grid[:, :, ch], sigma=(sig_y, sig_x), mode="constant") for ch in range(3)], axis=-1)
    rgb_mean = rgb_sm / np.maximum(w_sm[:, :, None], 1e-6)
    alpha_iii = np.clip(1.0 - np.exp(-w_sm / 0.14), 0.0, 0.92)
    canvas_iii = (1.0 - alpha_iii[:, :, None]) * 1.0 + alpha_iii[:, :, None] * rgb_mean
    ax_iii.imshow(canvas_iii, extent=[X_MIN, X_MAX, Y_MAX, Y_MIN], origin="upper", interpolation="bilinear", zorder=1)
    # Subtle exact-coordinate puncta overlay on top of soft cell-body density
    ax_iii.scatter(gx_arr, gy_arr, s=0.32, c=colors, alpha=0.45, linewidths=0, rasterized=True, zorder=2)
    ax_iii.add_patch(
        Rectangle((INSET_X0, INSET_Y0), INSET_X1 - INSET_X0, INSET_Y1 - INSET_Y0, fill=False, edgecolor="black", linewidth=2.2, zorder=4)
    )
    # 20 um scale bar bottom-left
    ax_iii.plot([X_MIN + 6, X_MIN + 26], [Y_MAX - 6, Y_MAX - 6], color="black", linewidth=3.2, zorder=6)
    ax_iii.set_xlim(X_MIN, X_MAX)
    ax_iii.set_ylim(Y_MAX, Y_MIN)
    ax_iii.set_aspect("equal")
    ax_iii.set_xticks([])
    ax_iii.set_yticks([])
    for sp in ax_iii.spines.values():
        sp.set_linewidth(1.1)
    ax_iii.text(0.025, 0.96, "iii", transform=ax_iii.transAxes, fontsize=15, fontweight="bold", va="top", ha="left")

    # Dark lower-left zoom inset of cell 103838332676733248436491698598446985875
    ax_in = ax_iii.inset_axes([0.045, 0.085, 0.37, 0.37])
    ax_in.set_facecolor("black")
    sub_in = df[
        (df["global_x"] >= INSET_X0)
        & (df["global_x"] <= INSET_X1)
        & (df["global_y"] >= INSET_Y0)
        & (df["global_y"] <= INSET_Y1)
    ]
    ax_in.scatter(
        sub_in["global_x"],
        sub_in["global_y"],
        s=2.4,
        c=[g2c[str(g)] for g in sub_in["gene"].values],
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

    # Connecting leader lines from black box bottom corners to dark inset top corners
    ax_iii.plot([INSET_X0, X_MIN + 0.045 * (X_MAX - X_MIN)], [INSET_Y1, Y_MAX - 0.455 * (Y_MAX - Y_MIN)], color="black", linewidth=1.1, zorder=5)
    ax_iii.plot([INSET_X1, X_MIN + 0.415 * (X_MAX - X_MIN)], [INSET_Y1, Y_MAX - 0.455 * (Y_MAX - Y_MIN)], color="black", linewidth=1.1, zorder=5)

    # 5A(iv): Abl1-207, Abl1-209, Abl1-210 at exact coordinates over soft local-density gray cell bodies
    alpha_iv = np.clip(1.0 - np.exp(-w_sm / 0.16), 0.0, 1.0)
    gray_val = 1.0 - 0.30 * alpha_iv
    canvas_iv = np.repeat(gray_val[:, :, None], 3, axis=-1)
    ax_iv.imshow(canvas_iv, extent=[X_MIN, X_MAX, Y_MAX, Y_MIN], origin="upper", interpolation="bilinear", zorder=1)
    abl_counts: dict[str, int] = {}
    for eid, label, col in ABL_ISOFORMS:
        sk = df[df["gene"].astype(str) == eid]
        abl_counts[label] = int(len(sk))
        ax_iv.scatter(
            sk["global_x"],
            sk["global_y"],
            s=16,
            c=col,
            label=label,
            linewidths=0,
            zorder=3 if label == "Abl1-207" else 4,
        )
    ax_iv.plot([X_MIN + 6, X_MIN + 26], [Y_MAX - 6, Y_MAX - 6], color="black", linewidth=3.2, zorder=6)
    ax_iv.set_xlim(X_MIN, X_MAX)
    ax_iv.set_ylim(Y_MAX, Y_MIN)
    ax_iv.set_aspect("equal")
    ax_iv.set_xticks([])
    ax_iv.set_yticks([])
    for sp in ax_iv.spines.values():
        sp.set_linewidth(1.1)
    ax_iv.text(0.025, 0.96, "iv", transform=ax_iv.transAxes, fontsize=15, fontweight="bold", va="top", ha="left")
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
        "ccf_y_median": round(float(df["ccf_y"].median()), 1),
        "ccf_z_median": round(float(df["ccf_z"].median()), 1),
        "n_isoform_barcodes_in_fov": int(len(df)),
        "n_unique_isoforms_in_fov": int(len(uniq_g)),
        "inset_cell_id": INSET_CELL_ID,
        "inset_cell_found_in_h5ad": bool(inset_cell_found),
        "n_barcodes_in_inset": int(len(sub_in)),
        "n_abl1_isoforms_plotted": int(len(ABL_ISOFORMS)),
        "abl1_207_dominant": bool(abl_counts["Abl1-207"] > abl_counts["Abl1-209"] and abl_counts["Abl1-207"] > abl_counts["Abl1-210"]),
        "n_abl1_207": abl_counts["Abl1-207"],
        "n_abl1_209": abl_counts["Abl1-209"],
        "n_abl1_210": abl_counts["Abl1-210"],
        "float16_quantization_note": "Deposited raw_barcodes_ccf_isoform_samples.parquet stores global_x/y as IEEE-754 float16 (y ULP = 2.0 um at y=-3650, x ULP = 0.0625 um); 5A(iii) and 5A(iv) background use soft Gaussian-splatted density (sigma = 1.05 x 0.65 um) to recover cortical cell-body silhouettes without shifting coordinates, while Abl1-207/209/210 foreground spots and the black inset use exact deposited positions. Raw DAPI/poly-A micrographs in 5A(i-ii) are un-deposited.",
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
