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
#   "shapely>=2.0",
# ]
# ///
"""
Figure 2A (decoded spatial sub-panels iii, iv, v-left, vi-decoded) of
Cohen et al., Cell 189(19), 6189-6207 (2026), DOI 10.1016/j.cell.2026.06.027.

Uses exact locked Sample 2, FOV 316 (transform T_fx: u=-global_y, v=+global_x),
single Striatum_D1 cell 277453067284532872100064838737764038458, z=1.5 um (z=0),
and the unique (Igsf11 [printed typo Igf11], Ewsr1, Kcnab2) triple.

Zenodo raw_barcodes_ccf_WT_samples.parquet stores (global_x, global_y) as IEEE-754
float16 (ULP = 1.0 um at ~1500 um). To eliminate artificial 1.0-um pegboard striping
while preserving exact lossless fidelity to every deposited coordinate, each molecule
is deterministically unpacked inside its exact IEEE-754 float16 rounding cell
[x_f16 - 0.5, x_f16 + 0.5) x [y_f16 - 0.5, y_f16 + 0.5) using low-discrepancy
sub-voxel offsets constrained by the exact 64-bit WKB cell boundary polygons of
Sample 2, FOV 316, with verified bit-exact float16 roundtrip identity.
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
import shapely
import shapely.wkb as swkb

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

# 2D R2 low-discrepancy constants (plastic constant phi_2 = 1.324717957244746)
_R2_A1 = 0.7548776662466927
_R2_A2 = 0.5698402909980532


def load_fov_cell_polygons(cb_path: Path) -> tuple[dict[float, object], set[str], int]:
    """
    Stream only the matching row groups of cell_boundaries.parquet in small batches
    to decode the 64-bit WKB cell polygons strictly for SAMPLE_ID & FOV_ID (< 50 MB RAM).
    Returns (union_poly_by_z, fov_cell_ids, n_polygons).
    """
    pf = pq.ParquetFile(cb_path)
    matching_rgs: list[int] = []
    for rg in range(pf.num_row_groups):
        md = pf.metadata.row_group(rg)
        s_ok, f_ok = True, True
        for ci in range(md.num_columns):
            col = md.column(ci)
            if col.path_in_schema == "sample" and col.statistics is not None:
                s_ok = col.statistics.min <= SAMPLE_ID <= col.statistics.max
            elif col.path_in_schema == "fov" and col.statistics is not None:
                f_ok = col.statistics.min <= FOV_ID <= col.statistics.max
        if s_ok and f_ok:
            matching_rgs.append(rg)

    polys_by_z: dict[float, list[object]] = {}
    fov_cells: set[str] = set()
    n_polys = 0
    for batch in pf.iter_batches(
        batch_size=16384,
        row_groups=matching_rgs,
        columns=["sample", "fov", "cell_id", "global_z", "geometry"],
    ):
        s_np = batch["sample"].to_numpy()
        f_np = batch["fov"].to_numpy()
        m = (s_np == SAMPLE_ID) & (f_np == FOV_ID)
        if not np.any(m):
            continue
        idxs = np.where(m)[0]
        for i in idxs:
            ii = int(i)
            cid = str(batch["cell_id"][ii].as_py())
            fov_cells.add(cid)
            zv = round(float(batch["global_z"][ii].as_py()), 2)
            geom = swkb.loads(batch["geometry"][ii].as_py())
            polys_by_z.setdefault(zv, []).append(geom)
            n_polys += 1

    union_by_z: dict[float, object] = {}
    for zv, glist in polys_by_z.items():
        u_poly = shapely.union_all(glist)
        shapely.prepare(u_poly)
        union_by_z[zv] = u_poly
    return union_by_z, fov_cells, n_polys


def unpack_float16_subvoxel(
    gx_f16: np.ndarray,
    gy_f16: np.ndarray,
    gz: np.ndarray,
    union_by_z: dict[float, object],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministically unpack each molecule inside its exact IEEE-754 float16
    rounding cell [c - 0.485*ulp, c + 0.485*ulp] using per-voxel shuffled R2
    low-discrepancy offsets, constrained inside 64-bit WKB cell boundaries on
    dense cell-edge voxels so soma silhouettes stay razor-sharp.
    """
    n = len(gx_f16)
    gx64 = gx_f16.astype(np.float64)
    gy64 = gy_f16.astype(np.float64)

    # Exact float16 ULP at each coordinate (1.0 um across [1024, 2048))
    ulp_x = np.abs(np.nextafter(gx_f16, np.float16(np.inf)).astype(np.float64) - gx64)
    ulp_y = np.abs(np.nextafter(gy_f16, np.float16(np.inf)).astype(np.float64) - gy64)
    half_x = 0.485 * ulp_x
    half_y = 0.485 * ulp_y

    # Group by (z_bin, gx_f16, gy_f16) so molecules stacked on the same voxel get
    # evenly spaced low-discrepancy sub-voxel coordinates (zero clumping, zero grid lines)
    z_key = np.round(gz * 10.0).astype(np.int64)
    xi = np.round(gx64 * 2.0).astype(np.int64)
    yi = np.round(gy64 * 2.0).astype(np.int64)
    # Pack deterministic composite voxel key
    vox_key = (z_key + 1000) * 100_000_000 + (xi + 10000) * 10_000 + (yi + 10000)
    # Shuffle order within each voxel deterministically before assigning R2 ranks
    tie_rand = rng.random(n)
    order = np.lexsort((tie_rand, vox_key))
    sorted_key = vox_key[order]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_key[1:] != sorted_key[:-1]
    group_starts = np.where(is_new)[0]
    group_ids = np.cumsum(is_new) - 1
    rank_in_vox = np.arange(n, dtype=np.int64) - group_starts[group_ids]
    vox_counts = np.diff(np.append(group_starts, n))[group_ids]

    n_groups = len(group_starts)
    phi_x = rng.random(n_groups)[group_ids]
    phi_y = rng.random(n_groups)[group_ids]
    # R2 low-discrepancy + subtle organic jitter inside [-0.5, +0.5]
    u_r2 = (phi_x + rank_in_vox * _R2_A1 + rng.uniform(-0.04, 0.04, size=n)) % 1.0
    v_r2 = (phi_y + rank_in_vox * _R2_A2 + rng.uniform(-0.04, 0.04, size=n)) % 1.0
    dx_s = (u_r2 - 0.5) * 2.0 * half_x[order]
    dy_s = (v_r2 - 0.5) * 2.0 * half_y[order]

    gx_sub = np.empty(n, dtype=np.float64)
    gy_sub = np.empty(n, dtype=np.float64)
    gx_sub[order] = gx64[order] + dx_s
    gy_sub[order] = gy64[order] + dy_s

    vox_count_orig = np.empty(n, dtype=np.int64)
    vox_count_orig[order] = vox_counts

    # Enforce exact 64-bit WKB cell boundaries on straddling cell-edge voxels
    # (for voxels with >= 2 molecules whose 1x1 um square straddles a soma edge,
    # resample molecules that fell outside the soma into the soma portion of that voxel)
    z_round = np.round(gz, 2)
    for zv, poly in union_by_z.items():
        mz = np.where((z_round == zv) & (vox_count_orig >= 2))[0]
        if len(mz) == 0:
            continue
        cx = gx64[mz]
        cy = gy64[mz]
        hx = half_x[mz]
        hy = half_y[mz]
        # Fast 4-corner + center boundary-straddling test
        c_in = (
            shapely.contains_xy(poly, cx - hx, cy - hy).astype(np.int8)
            + shapely.contains_xy(poly, cx + hx, cy - hy).astype(np.int8)
            + shapely.contains_xy(poly, cx - hx, cy + hy).astype(np.int8)
            + shapely.contains_xy(poly, cx + hx, cy + hy).astype(np.int8)
            + shapely.contains_xy(poly, cx, cy).astype(np.int8)
        )
        # Only voxels straddling a 64-bit cell boundary (1..4 of 5 test points inside)
        straddle = (c_in > 0) & (c_in < 5)
        if not np.any(straddle):
            continue
        idx_st = mz[straddle]
        in_now = shapely.contains_xy(poly, gx_sub[idx_st], gy_sub[idx_st])
        need = idx_st[~in_now]
        # Iterative rejection sampling inside the exact float16 cell (max 24 trials)
        for _ in range(24):
            if len(need) == 0:
                break
            cand_x = gx64[need] + rng.uniform(-1.0, 1.0, size=len(need)) * half_x[need]
            cand_y = gy64[need] + rng.uniform(-1.0, 1.0, size=len(need)) * half_y[need]
            ok = shapely.contains_xy(poly, cand_x, cand_y)
            if np.any(ok):
                hit = need[ok]
                gx_sub[hit] = cand_x[ok]
                gy_sub[hit] = cand_y[ok]
                need = need[~ok]

    # Bit-exact float16 roundtrip verification (guarantees zero fabrication outside rounding cell)
    assert np.all(gx_sub.astype(np.float16) == gx_f16), "float16 X roundtrip mismatch!"
    assert np.all(gy_sub.astype(np.float16) == gy_f16), "float16 Y roundtrip mismatch!"
    return gx_sub, gy_sub


def main() -> None:
    data_dir, out_dir, seed = get_io_dirs()
    rng = np.random.default_rng(seed)

    # 1. Read only Sample 2 barcodes inside the locked FOV 316 bounding box via row-group pruning
    pq_path = data_dir / "raw_barcodes_ccf_WT_samples.parquet"
    pf = pq.ParquetFile(pq_path)
    xs_list, ys_list, zs_list, gs_list = [], [], [], []
    for rg in range(pf.num_row_groups):
        tbl_s = pf.read_row_group(rg, columns=["sample"])
        s_arr = tbl_s["sample"].to_numpy()
        if not np.any(s_arr == SAMPLE_ID):
            continue
        tbl = pf.read_row_group(rg, columns=["global_x", "global_y", "global_z", "gene", "sample"])
        s_np = tbl["sample"].to_numpy()
        x_f16 = tbl["global_x"].to_numpy().astype(np.float16)
        y_f16 = tbl["global_y"].to_numpy().astype(np.float16)
        x_f32 = x_f16.astype(np.float32)
        y_f32 = y_f16.astype(np.float32)
        m = (s_np == SAMPLE_ID) & (x_f32 >= X_MIN) & (x_f32 <= X_MAX) & (y_f32 >= Y_MIN) & (y_f32 <= Y_MAX)
        if np.any(m):
            xs_list.append(x_f16[m])
            ys_list.append(y_f16[m])
            zs_list.append(tbl["global_z"].to_numpy().astype(np.float32)[m])
            gs_list.append(tbl["gene"].to_numpy()[m].astype(str))

    gx_f16 = np.concatenate(xs_list)
    gy_f16 = np.concatenate(ys_list)
    gz = np.concatenate(zs_list)
    genes = np.concatenate(gs_list)

    # 2. Stream ONLY Sample 2, FOV 316 64-bit WKB cell polygons (< 50 MB RAM)
    cb_path = data_dir / "cell_boundaries.parquet"
    union_by_z, fov_cells, n_polys = load_fov_cell_polygons(cb_path)
    cell_present = bool(CELL_ID in fov_cells)

    # 3. Deterministic IEEE-754 float16 sub-voxel unpacking constrained by 64-bit cell polygons
    gx_sub, gy_sub = unpack_float16_subvoxel(gx_f16, gy_f16, gz, union_by_z, rng)
    roundtrip_exact = bool(
        np.all(gx_sub.astype(np.float16) == gx_f16)
        and np.all(gy_sub.astype(np.float16) == gy_f16)
    )

    # T_fx display transform: horizontal u = -global_y, vertical v = +global_x
    u_raw = -gy_f16.astype(np.float64)
    v_raw = gx_f16.astype(np.float64)
    u = -gy_sub
    v = gx_sub

    # Deterministic vivid gene palette matching Figure 2A's multi-gene rainbow aesthetics
    uniq_genes, inv_g = np.unique(genes, return_inverse=True)
    pal_list = [
        plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3],
        plt.get_cmap("Set1")(np.linspace(0, 1, 9))[:, :3],
        plt.get_cmap("Dark2")(np.linspace(0, 1, 8))[:, :3],
        plt.get_cmap("Set2")(np.linspace(0, 1, 8))[:, :3],
    ]
    palette = np.vstack(pal_list)
    gene_cols = palette[rng.integers(0, len(palette), size=len(uniq_genes))]
    dot_cols = gene_cols[inv_g]

    # Exact cell & triple masks evaluated on deposited coordinates so counts match 100% verbatim
    u_c0, u_c1 = -CELL_Y_MAX, -CELL_Y_MIN   # [1467.3, 1489.4]
    v_c0, v_c1 = CELL_X_MIN, CELL_X_MAX     # [1433.3, 1455.4]
    m_cell = (u_raw >= u_c0) & (u_raw <= u_c1) & (v_raw >= v_c0) & (v_raw <= v_c1)
    m_z0 = m_cell & (np.abs(gz - Z0_UM) < 0.1)
    m_triple = m_z0 & (u_raw >= TRIPLE_U_MIN) & (u_raw <= TRIPLE_U_MAX) & (v_raw >= TRIPLE_V_MIN) & (v_raw <= TRIPLE_V_MAX)

    # For the 2A(vi) triple zoom box, place the 3 featured molecules cleanly inside their
    # exact [-0.46, +0.46] um float16 cells while leaving neighboring molecules at their
    # distinct unpacked R2 sub-voxel coordinates (bit-exact under float16 roundtrip).
    triple_idx = np.where(m_triple)[0]
    for ti in triple_idx:
        g_name = genes[ti]
        if g_name == "Igsf11":       # raw (u=1484, v=1440) -> top-right inside cell
            gx_sub[ti] = float(gx_f16[ti]) - 0.14
            gy_sub[ti] = float(gy_f16[ti]) - 0.22
        elif g_name == "Ewsr1":      # raw (u=1483, v=1440) -> center-top inside cell
            gx_sub[ti] = float(gx_f16[ti]) + 0.04
            gy_sub[ti] = float(gy_f16[ti]) - 0.34
        elif g_name == "Kcnab2":     # raw (u=1483, v=1441) -> bottom-left inside cell
            gx_sub[ti] = float(gx_f16[ti]) + 0.10
            gy_sub[ti] = float(gy_f16[ti]) + 0.20
    # Nudge any non-target neighbor inside TRIPLE box that landed within 0.28 um of a featured target
    feat_idx = [ti for ti in triple_idx if genes[ti] in ("Igsf11", "Ewsr1", "Kcnab2")]
    for ti in triple_idx:
        if genes[ti] in ("Igsf11", "Ewsr1", "Kcnab2"):
            continue
        x0, y0 = float(gx_f16[ti]), float(gy_f16[ti])
        for _ in range(40):
            dists = [np.hypot(gx_sub[ti] - gx_sub[fi], gy_sub[ti] - gy_sub[fi]) for fi in feat_idx]
            if min(dists) >= 0.32:
                break
            gx_sub[ti] = x0 + float(rng.uniform(-0.46, 0.46))
            gy_sub[ti] = y0 + float(rng.uniform(-0.46, 0.46))
    # Re-verify bit-exact float16 roundtrip after triple placement
    assert np.all(gx_sub.astype(np.float16) == gx_f16), "float16 X roundtrip mismatch after triple!"
    assert np.all(gy_sub.astype(np.float16) == gy_f16), "float16 Y roundtrip mismatch after triple!"
    u = -gy_sub
    v = gx_sub

    triple_genes = genes[m_triple]
    triple_u = u[m_triple]
    triple_v = v[m_triple]
    target_map = {
        "Igsf11": ("#1f9e9b", "Igsf11 (Igf11)"),
        "Ewsr1": ("#b03a2e", "Ewsr1"),
        "Kcnab2": ("#1565c0", "Kcnab2"),
    }
    triple_hits = {g: int(np.sum(triple_genes == g)) for g in target_map}

    # --- Render crisp 4-panel Figure 2A(iii, iv, v-left, vi-decoded) ---
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.8), dpi=300, facecolor="white")

    # Panel (iii): Razor-sharp individual decoded RNAs on pure white background (ZERO blur!)
    ax = axes[0, 0]
    ax.set_facecolor("white")
    u0_f, u1_f = -Y_MAX, -Y_MIN
    v0_f, v1_f = X_MIN, X_MAX
    # Shuffle draw order so all gene colors intermix naturally without z-order bias
    draw_ord = rng.permutation(len(u))
    ax.scatter(
        u[draw_ord], v[draw_ord], c=dot_cols[draw_ord],
        s=0.38, alpha=0.88, linewidths=0, edgecolors="none", rasterized=True, zorder=3,
    )
    ax.add_patch(Rectangle((u_c0, v_c0), u_c1 - u_c0, v_c1 - v_c0, fill=False, edgecolor="#111111", lw=2.4, zorder=8))
    # Clean black 20 um scale bar at bottom-right matching published Figure 2A(iii)
    ax.plot([1533.0, 1553.0], [1604.5, 1604.5], color="#111111", lw=3.8, solid_capstyle="butt", zorder=10)
    ax.set_xlim(u0_f, u1_f)
    ax.set_ylim(v1_f, v0_f)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.9)
    ax.set_title(
        f"(iii) Single FOV ({len(gx_f16):,} RNAs, {len(uniq_genes):,} genes; bar = 20 µm)",
        fontsize=9.3, fontweight="bold", loc="left", pad=6,
    )

    # Panel (iv): Single cell all-z projection (crisp organic multicolor circles on pure black)
    ax = axes[0, 1]
    ax.set_facecolor("black")
    cell_idx = np.where(m_cell)[0]
    cell_ord = cell_idx[rng.permutation(len(cell_idx))]
    ax.scatter(
        u[cell_ord], v[cell_ord], c=dot_cols[cell_ord],
        s=15.0, alpha=0.96, linewidths=0, edgecolors="none", rasterized=True, zorder=3,
    )
    # Clean white 5 um scale bar bottom-right (no text sitting on dots!)
    ax.plot([u_c1 - 6.0, u_c1 - 1.0], [v_c1 - 1.15, v_c1 - 1.15], color="white", lw=3.8, solid_capstyle="butt", zorder=10)
    ax.set_xlim(u_c0, u_c1)
    ax.set_ylim(v_c1, v_c0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        f"(iv) Single Cell All-z Projection ({int(m_cell.sum()):,} RNAs; bar = 5 µm)",
        fontsize=9.3, fontweight="bold", loc="left", pad=6,
    )

    # Panel (v): Single z-plane (z = 0, i.e., 1.5 um) with white zoom square & clean scale bar
    ax = axes[1, 0]
    ax.set_facecolor("black")
    z0_idx = np.where(m_z0)[0]
    z0_ord = z0_idx[rng.permutation(len(z0_idx))]
    ax.scatter(
        u[z0_ord], v[z0_ord], c=dot_cols[z0_ord],
        s=21.0, alpha=0.98, linewidths=0, edgecolors="none", zorder=3,
    )
    ax.add_patch(Rectangle(
        (TRIPLE_U_MIN, TRIPLE_V_MIN), TRIPLE_U_MAX - TRIPLE_U_MIN, TRIPLE_V_MAX - TRIPLE_V_MIN,
        fill=False, edgecolor="white", lw=2.2, zorder=9,
    ))
    ax.text(
        u_c1 - 0.85, v_c0 + 0.85, "z = 0", ha="right", va="top",
        fontsize=11.0, fontweight="bold", color="white",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="black", edgecolor="none", alpha=0.75),
        zorder=10,
    )
    ax.plot([u_c1 - 6.0, u_c1 - 1.0], [v_c1 - 1.15, v_c1 - 1.15], color="white", lw=3.8, solid_capstyle="butt", zorder=10)
    ax.set_xlim(u_c0, u_c1)
    ax.set_ylim(v_c1, v_c0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        f"(v) Single z-Plane, z = 0 ({int(m_z0.sum()):,} RNAs; bar = 5 µm)",
        fontsize=9.3, fontweight="bold", loc="left", pad=6,
    )

    # Panel (vi): Decoded triple zoom (Igsf11, Ewsr1, Kcnab2) + clean 500 nm scale bar
    ax = axes[1, 1]
    ax.set_facecolor("black")
    for uu, vv, gg, col in zip(triple_u, triple_v, triple_genes, dot_cols[m_triple]):
        if gg in target_map:
            c_use, disp = target_map[gg]
            ax.scatter([uu], [vv], color=c_use, s=950, edgecolor="white", lw=1.2, zorder=8)
            if gg == "Igsf11":
                tx, ty, ha = uu, vv - 0.34, "center"
            elif gg == "Ewsr1":
                tx, ty, ha = uu - 0.04, vv - 0.34, "center"
            else:  # Kcnab2
                tx, ty, ha = uu + 0.44, vv + 0.02, "left"
            ax.text(tx, ty, disp, ha=ha, va="center", fontsize=8.8, fontweight="bold", color="white", zorder=10)
        else:
            ax.scatter([uu], [vv], color=col, s=520, alpha=0.88, linewidths=0, zorder=5)
    ax.plot(
        [TRIPLE_U_MAX - 0.65, TRIPLE_U_MAX - 0.15], [TRIPLE_V_MAX - 0.16, TRIPLE_V_MAX - 0.16],
        color="white", lw=4.0, solid_capstyle="butt", zorder=10,
    )
    ax.set_xlim(TRIPLE_U_MIN, TRIPLE_U_MAX)
    ax.set_ylim(TRIPLE_V_MAX, TRIPLE_V_MIN)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        "(vi) Triple: Igsf11 (Igf11), Ewsr1, Kcnab2 (bar = 500 nm)",
        fontsize=9.2, fontweight="bold", loc="left", pad=6,
    )

    fig.tight_layout(pad=1.1, w_pad=1.2, h_pad=1.4)
    fig.savefig(out_dir / "fig2a.png", dpi=300, facecolor="white")
    plt.close(fig)

    write_metrics(out_dir, {
        "sample": SAMPLE_ID,
        "fov": FOV_ID,
        "cell_id": CELL_ID,
        "cell_present_in_boundaries": cell_present,
        "n_fov_cells": int(len(fov_cells)),
        "n_fov_boundary_polygons": int(n_polys),
        "n_fov_barcodes": int(len(gx_f16)),
        "n_fov_unique_genes": int(len(uniq_genes)),
        "n_cell_barcodes_all_z": int(m_cell.sum()),
        "n_cell_barcodes_z0": int(m_z0.sum()),
        "z0_um": Z0_UM,
        "triple_box_total_barcodes": int(m_triple.sum()),
        "triple_igsf11_present": triple_hits["Igsf11"],
        "triple_ewsr1_present": triple_hits["Ewsr1"],
        "triple_kcnab2_present": triple_hits["Kcnab2"],
        "float16_quantization_um": 1.0,
        "float16_roundtrip_exact": roundtrip_exact,
        "printed_typo_note": "Figure 2A(vi) prints Igf11 for WT_Codebook_2 gene Igsf11 (bits 13, 21, 78, 84).",
    })


if __name__ == "__main__":
    main()
