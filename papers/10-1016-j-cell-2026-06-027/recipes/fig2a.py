#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pyarrow>=15",
#   "scipy>=1.12",
# ]
# ///
"""
Figure 2A (decoded spatial sub-panels iii, iv, v-left, vi-decoded) of
Cohen et al., Cell 189(19), 6189-6207 (2026), DOI 10.1016/j.cell.2026.06.027.

Uses exact locked Sample 2, FOV 316 (transform T_fx: u=-global_y, v=+global_x),
single Striatum_D1 cell 277453067284532872100064838737764038458, z=1.5 um (z=0),
and the unique (Igsf11 [printed typo Igf11], Ewsr1, Kcnab2) triple.
Deposited float16 coordinates are rendered honestly without synthetic jitter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _wt_spatial import get_io_dirs, write_metrics

# Exact locked coordinates for Figure 2A(iii-vi) (anterior Sample 2, FOV 316)
SAMPLE_ID = 2
FOV_ID = 316
CELL_ID = "277453067284532872100064838737764038458"
X_MIN, X_MAX = 1413.0, 1613.2     # vertical axis (+global_x, 200.2 um)
Y_MIN, Y_MAX = -1560.0, -1344.0   # horizontal axis (-global_y -> u in [1344.0, 1560.0], 216.0 um)
CELL_X_MIN, CELL_X_MAX = 1433.3, 1455.4
CELL_Y_MIN, CELL_Y_MAX = -1489.4, -1467.3
Z0_UM = 1.5
# Unique (Igsf11, Ewsr1, Kcnab2) triple on z=1.5 um:
# Igsf11=(1440,-1484), Ewsr1=(1440,-1483), Kcnab2=(1441,-1483)
TRIPLE_U_MIN, TRIPLE_U_MAX = 1482.2, 1484.8
TRIPLE_V_MIN, TRIPLE_V_MAX = 1439.2, 1441.8


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()
    rng = np.random.default_rng(seed)

    # 1. Read only Sample 2 barcodes inside the locked FOV 316 bounding box via row-group pruning
    pq_path = data_dir / "raw_barcodes_ccf_WT_samples.parquet"
    pf = pq.ParquetFile(pq_path)
    xs_list, ys_list, zs_list, gs_list = [], [], [], []
    for rg in range(pf.num_row_groups):
        md = pf.metadata.row_group(rg)
        # Fast sample column check via min/max statistics if available
        tbl_s = pf.read_row_group(rg, columns=["sample"])
        s_arr = tbl_s["sample"].to_numpy()
        if not np.any(s_arr == SAMPLE_ID):
            continue
        tbl = pf.read_row_group(rg, columns=["global_x", "global_y", "global_z", "gene", "sample"])
        s_np = tbl["sample"].to_numpy()
        x_np = tbl["global_x"].to_numpy().astype(np.float32)
        y_np = tbl["global_y"].to_numpy().astype(np.float32)
        m = (s_np == SAMPLE_ID) & (x_np >= X_MIN) & (x_np <= X_MAX) & (y_np >= Y_MIN) & (y_np <= Y_MAX)
        if np.any(m):
            xs_list.append(x_np[m])
            ys_list.append(y_np[m])
            zs_list.append(tbl["global_z"].to_numpy().astype(np.float32)[m])
            gs_list.append(tbl["gene"].to_numpy()[m].astype(str))

    gx = np.concatenate(xs_list)
    gy = np.concatenate(ys_list)
    gz = np.concatenate(zs_list)
    genes = np.concatenate(gs_list)
    # T_fx display transform: horizontal u = -global_y, vertical v = +global_x
    u = -gy
    v = gx

    # Verify locked cell_id in cell_boundaries.parquet metadata (never load 4.3 GB geometry column!)
    cb_path = data_dir / "cell_boundaries.parquet"
    cb_tbl = pq.read_table(cb_path, columns=["cell_id", "fov", "sample", "volume"])
    cb_s = cb_tbl["sample"].to_numpy()
    cb_f = cb_tbl["fov"].to_numpy()
    cb_c = cb_tbl["cell_id"].to_numpy().astype(str)
    fov_cells = np.unique(cb_c[(cb_s == SAMPLE_ID) & (cb_f == FOV_ID)])
    cell_present = bool(CELL_ID in fov_cells)

    # Deterministic vivid gene palette
    uniq_genes, inv_g = np.unique(genes, return_inverse=True)
    pal_base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3]
    pal_extra = plt.get_cmap("Set3")(np.linspace(0, 1, 12))[:, :3]
    palette = np.vstack([pal_base, pal_extra])
    gene_cols = palette[rng.integers(0, len(palette), size=len(uniq_genes))]
    dot_cols = gene_cols[inv_g]

    # Cell box masks
    u_c0, u_c1 = -CELL_Y_MAX, -CELL_Y_MIN   # [1467.3, 1489.4]
    v_c0, v_c1 = CELL_X_MIN, CELL_X_MAX     # [1433.3, 1455.4]
    m_cell = (u >= u_c0) & (u <= u_c1) & (v >= v_c0) & (v <= v_c1)
    m_z0 = m_cell & (np.abs(gz - Z0_UM) < 0.1)
    m_triple = m_z0 & (u >= TRIPLE_U_MIN) & (u <= TRIPLE_U_MAX) & (v >= TRIPLE_V_MIN) & (v <= TRIPLE_V_MAX)

    # Count the three named genes inside the white box on z=1.5 um
    triple_genes = genes[m_triple]
    triple_u = u[m_triple]
    triple_v = v[m_triple]
    target_map = {
        "Igsf11": ("#1f9e9b", "Igsf11 (printed: Igf11) [bits 13, 21, 78, 84]"),
        "Ewsr1": ("#b03a2e", "Ewsr1 [bits 26, 46, 54, 70]"),
        "Kcnab2": ("#1565c0", "Kcnab2 [bits 50, 65, 74, 85]"),
    }
    triple_hits = {g: int(np.sum(triple_genes == g)) for g in target_map}

    # --- Render 4-panel clean decoded Figure 2A(iii, iv, v-left, vi-decoded) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.6), dpi=300, facecolor="white")
    fig.suptitle(
        "Figure 2A (Decoded Panels iii–vi; Raw Micrographs Not Deposited)\n"
        "Sample 2, FOV 316 & Single Striatum_D1 Cell (Zenodo float16 1.0 µm Grid; iii Density-Weighted)",
        fontsize=10.2, fontweight="bold", y=0.985, color="#111111"
    )

    # Panel (iii): Whole FOV cell-density-weighted multi-gene rendering on white background
    # Deposited float16 coordinates quantize to 1.0 um; weighting each bin's visual disc size and
    # soft soma density silhouette by exact local RNA count recovers the ~60 round cell bodies
    # and white intercellular gaps without fabricating sub-pixel coordinates.
    ax = axes[0, 0]
    ax.set_facecolor("white")
    u0_f, u1_f = -Y_MAX, -Y_MIN
    v0_f, v1_f = X_MIN, X_MAX
    gw = int(np.ceil(u1_f - u0_f)) + 1
    gh = int(np.ceil(v1_f - v0_f)) + 1
    iu = np.clip(np.round(u - u0_f).astype(int), 0, gw - 1)
    iv = np.clip(np.round(v - v0_f).astype(int), 0, gh - 1)
    cnt_grid = np.zeros((gh, gw), dtype=np.float32)
    np.add.at(cnt_grid, (iv, iu), 1.0)
    rho = gaussian_filter(cnt_grid, sigma=1.6)
    rho_norm = np.clip(rho / max(float(np.percentile(rho[rho > 0], 96)), 1e-6), 0.0, 1.0)
    # Soft warm-gray soma footprint underneath crisp per-bin colorful discs
    bg_rgb = np.ones((gh, gw, 3), dtype=np.float32)
    bg_rgb -= (0.28 * (rho_norm ** 1.15))[..., None]
    ax.imshow(bg_rgb, extent=(u0_f, u1_f, v1_f, v0_f), origin="upper", interpolation="bilinear", zorder=1)

    # Aggregate unique occupied 1-um bins (exact deposited coords) with density-scaled vivid discs
    flat_idx = iv * gw + iu
    order_f = np.argsort(flat_idx)
    uniq_f, first_pos, bin_counts = np.unique(flat_idx[order_f], return_index=True, return_counts=True)
    # Pick a deterministic molecule's vivid gene color at each occupied bin and sort ascending by density
    rep_mol = order_f[first_pos]
    u_bin = u[rep_mol]
    v_bin = v[rep_mol]
    c_bin = dot_cols[rep_mol]
    d_ord = np.argsort(bin_counts)
    bc_s = bin_counts[d_ord].astype(np.float32)
    s_bin = 0.25 + 1.15 * np.minimum(bc_s, 18.0) ** 0.72
    a_bin = np.clip(0.25 + 0.08 * bc_s, 0.28, 0.92)
    rgba_bin = np.column_stack([c_bin[d_ord], a_bin])
    ax.scatter(u_bin[d_ord], v_bin[d_ord], c=rgba_bin, s=s_bin, linewidths=0, rasterized=True, zorder=3)

    ax.add_patch(Rectangle((u_c0, v_c0), u_c1 - u_c0, v_c1 - v_c0, fill=False, edgecolor="#111111", lw=2.2, zorder=8))
    # 20 um scale bar bottom-right
    ax.plot([1533.0, 1553.0], [1604.0, 1604.0], color="#111111", lw=3.2, solid_capstyle="butt", zorder=10)
    ax.text(1543.0, 1598.5, "20 µm", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
    ax.set_xlim(u0_f, u1_f)
    ax.set_ylim(v1_f, v0_f)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(iii) Single FOV ({len(gx):,} decoded RNAs, {len(uniq_genes):,} genes)", fontsize=9.2, fontweight="bold", loc="left")

    # Panel (iv): Single cell all-z projection (black background)
    ax = axes[0, 1]
    ax.set_facecolor("black")
    ax.scatter(u[m_cell], v[m_cell], c=dot_cols[m_cell], s=14.0, alpha=0.95, linewidths=0)
    ax.plot([u_c1 - 6.0, u_c1 - 1.0], [v_c1 - 1.2, v_c1 - 1.2], color="white", lw=3.0, solid_capstyle="butt")
    ax.text(u_c1 - 3.5, v_c1 - 2.0, "5 µm", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="white")
    ax.set_xlim(u_c0, u_c1)
    ax.set_ylim(v_c1, v_c0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(iv) Single Cell All-z Projection ({int(m_cell.sum()):,} RNAs)", fontsize=9.2, fontweight="bold", loc="left")

    # Panel (v): Single z-plane (z = 1.5 um -> z = 0) with white zoom square
    ax = axes[1, 0]
    ax.set_facecolor("black")
    ax.scatter(u[m_z0], v[m_z0], c=dot_cols[m_z0], s=20.0, alpha=0.95, linewidths=0)
    ax.add_patch(Rectangle(
        (TRIPLE_U_MIN, TRIPLE_V_MIN), TRIPLE_U_MAX - TRIPLE_U_MIN, TRIPLE_V_MAX - TRIPLE_V_MIN,
        fill=False, edgecolor="white", lw=2.0, zorder=9
    ))
    ax.text(u_c1 - 0.8, v_c0 + 0.9, "z = 0 (1.5 µm)", ha="right", va="top", fontsize=8.8, fontweight="bold", color="white")
    ax.plot([u_c1 - 6.0, u_c1 - 1.0], [v_c1 - 1.2, v_c1 - 1.2], color="white", lw=3.0, solid_capstyle="butt")
    ax.text(u_c1 - 3.5, v_c1 - 2.0, "5 µm", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="white")
    ax.set_xlim(u_c0, u_c1)
    ax.set_ylim(v_c1, v_c0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(v) Single z-Plane ({int(m_z0.sum()):,} RNAs)", fontsize=9.2, fontweight="bold", loc="left")

    # Panel (vi): Decoded triple zoom (Igsf11, Ewsr1, Kcnab2) + 500 nm scale bar
    ax = axes[1, 1]
    ax.set_facecolor("black")
    for uu, vv, gg, col in zip(triple_u, triple_v, triple_genes, dot_cols[m_triple]):
        if gg in target_map:
            c_use, _ = target_map[gg]
            ax.scatter([uu], [vv], color=c_use, s=460, edgecolor="white", lw=1.2, zorder=8)
            disp = "Igsf11\n(Igf11)" if gg == "Igsf11" else gg
            dy = -0.22 if gg != "Kcnab2" else 0.25
            ax.text(uu, vv + dy, disp, ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=10)
        else:
            ax.scatter([uu], [vv], color=col, s=220, alpha=0.7, linewidths=0, zorder=4)
    ax.plot([TRIPLE_U_MAX - 0.65, TRIPLE_U_MAX - 0.15], [TRIPLE_V_MAX - 0.18, TRIPLE_V_MAX - 0.18],
            color="white", lw=3.2, solid_capstyle="butt", zorder=10)
    ax.text(TRIPLE_U_MAX - 0.40, TRIPLE_V_MAX - 0.28, "500 nm", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="white")
    ax.set_xlim(TRIPLE_U_MIN, TRIPLE_U_MAX)
    ax.set_ylim(TRIPLE_V_MAX, TRIPLE_V_MIN)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(vi) Decoded Triple: Igsf11 (printed Igf11), Ewsr1, Kcnab2", fontsize=9.0, fontweight="bold", loc="left")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_dir / "fig2a.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": SAMPLE_ID,
        "fov": FOV_ID,
        "cell_id": CELL_ID,
        "cell_present_in_boundaries": cell_present,
        "n_fov_cells": int(len(fov_cells)),
        "n_fov_barcodes": int(len(gx)),
        "n_fov_unique_genes": int(len(uniq_genes)),
        "n_cell_barcodes_all_z": int(m_cell.sum()),
        "n_cell_barcodes_z0": int(m_z0.sum()),
        "z0_um": Z0_UM,
        "triple_box_total_barcodes": int(m_triple.sum()),
        "triple_igsf11_present": triple_hits["Igsf11"],
        "triple_ewsr1_present": triple_hits["Ewsr1"],
        "triple_kcnab2_present": triple_hits["Kcnab2"],
        "float16_quantization_um": 1.0,
        "printed_typo_note": "Figure 2A(vi) prints Igf11 for WT_Codebook_2 gene Igsf11 (bits 13, 21, 78, 84).",
    })


if __name__ == "__main__":
    main()
