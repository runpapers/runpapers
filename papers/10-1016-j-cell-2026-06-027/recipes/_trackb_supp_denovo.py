# SPDX-License-Identifier: MIT
"""Shared de novo raw-count helpers for Wave 3 Track B recipes (Figures S5A-S5D, S6A-S6C, S7A-S7C, 5F)."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
from scipy.stats import norm

from _trackb_de_lr_iso import (
    CELL_LABEL_TO_LR22,
    LR_CELLTYPE_ORDER,
    bh_adjust,
    compute_lr_neighbors_per_sample,
    data_path,
    get_dirs,
    read_xlsx_sheet,
    write_metrics,
)

# Exact 24-cell-type order for Figure S6B (Pdyn-Oprk1): splits Striatum into D1 / D2 / other (LSr + OT)
LR_CELLTYPE_ORDER_24: list[str] = [
    "Cortex IT Exc Neu",
    "Cortex non-IT excitatory Neu",
    "Cortical subplate Neu",
    "Olfactory Areas Neu",
    "Hippocampus Neu",
    "Thalamus Neu",
    "Hypothalamus Neu",
    "Midbrain Neu",
    "Cholinergic Neu",
    "Striatum_D1 Neu",
    "Striatum_D2 Neu",
    "Striatum_other Neu",
    "Inhibitory Neu",
    "Astrocytes",
    "Oligodendrocytes",
    "NFOLs",
    "OPCs",
    "Microglia",
    "Endothelial",
    "Pericytes",
    "SMCs",
    "VLMCs",
    "Ependymal",
    "Choroid Plexus",
]

CELL_LABEL_TO_LR24: dict[str, str] = {
    **{
        k: (
            "Cortex non-IT excitatory Neu"
            if v == "Cortex non-IT Exc Neu"
            else ("Olfactory Areas Neu" if v == "Olfactory Area Neu" else v)
        )
        for k, v in CELL_LABEL_TO_LR22.items()
    },
    "Striatum_D1": "Striatum_D1 Neu",
    "Striatum_D2": "Striatum_D2 Neu",
    "Striatum_LSr": "Striatum_other Neu",
    "Striatum_OT": "Striatum_other Neu",
}


def _read_h5_str(ds) -> np.ndarray:
    vals = ds[:]
    return np.array([v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in vals])


def _read_h5_obs_col(obs_grp: h5py.Group, key: str) -> np.ndarray:
    obj = obs_grp[key]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _read_h5_str(obj["categories"])
        codes = obj["codes"][:]
        return cats[codes]
    if obj.dtype.kind in ("S", "O", "U"):
        return _read_h5_str(obj)
    return obj[:]


def load_wt_obs_and_raw_lognorm(
    wt_h5ad_path: Path,
    gene_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute log1p(1e4 * X_raw / row_sum) 100% de novo from raw counts X via h5py CSR streaming.

    Never reads precomputed layers/logNormCounts. Returns (obs_df, X_lognorm [n_cells x len(gene_names)], row_sums).
    """
    with h5py.File(wt_h5ad_path, "r") as f:
        obs_g = f["obs"]
        obs = pd.DataFrame(
            {
                "sample": _read_h5_obs_col(obs_g, "sample").astype(np.int64),
                "cell_label": _read_h5_obs_col(obs_g, "cell_label").astype(str),
                "global_x": obs_g["global_x"][:].astype(np.float64),
                "global_y": obs_g["global_y"][:].astype(np.float64),
                "ccf_z": obs_g["ccf_z"][:].astype(np.float64),
                "ccf_y": obs_g["ccf_y"][:].astype(np.float64),
            }
        )
        n_cells = len(obs)
        vnames = _read_h5_str(f["var/_index"])
        v2i = {str(g): i for i, g in enumerate(vnames)}
        target_cols = np.array([v2i[g] for g in gene_names], dtype=np.int64)
        col_lut = np.full(len(vnames), -1, dtype=np.int32)
        for out_j, col_i in enumerate(target_cols):
            col_lut[col_i] = out_j

        indptr = f["X/indptr"][:]
        ds_idx = f["X/indices"]
        ds_dat = f["X/data"]

        row_sums = np.zeros(n_cells, dtype=np.float64)
        raw_sub = np.zeros((n_cells, len(gene_names)), dtype=np.float64)
        chunk_rows = 20000
        for r0 in range(0, n_cells, chunk_rows):
            r1 = min(n_cells, r0 + chunk_rows)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            sub_ip = indptr[r0 : r1 + 1] - p0
            if p1 == p0:
                continue
            idx_c = ds_idx[p0:p1]
            dat_c = ds_dat[p0:p1].astype(np.float64, copy=False)
            # Fast per-row sum via reduceat on non-empty rows
            counts_per_row = np.diff(sub_ip)
            row_ids = np.repeat(np.arange(r1 - r0, dtype=np.int32), counts_per_row)
            np.add.at(row_sums[r0:r1], row_ids, dat_c)
            mapped = col_lut[idx_c]
            hit = mapped >= 0
            if hit.any():
                raw_sub[r0 + row_ids[hit], mapped[hit]] = dat_c[hit]

    denom = np.where(row_sums > 0.0, row_sums, 1.0)[:, None]
    X_lognorm = np.log1p(1e4 * raw_sub / denom).astype(np.float32)
    return obs, X_lognorm, row_sums


def render_s5_spatial_grid(
    obs: pd.DataFrame,
    row_specs: list[list[tuple[str, str, str]]],
    out_png: Path,
    anterior_sample: int = 1,
    posterior_sample: int = 4,
    fg_s: float = 1.05,
    fg_alpha: float = 0.92,
) -> dict[str, dict[str, int]]:
    """Render 5-row x 2-column (anterior + posterior) Figure S5A/S5B/S5C spatial cell-type maps."""
    m_ant = (obs["sample"].values == anterior_sample)
    m_post = (obs["sample"].values == posterior_sample)
    ant_x = obs.loc[m_ant, "ccf_z"].values
    ant_y = obs.loc[m_ant, "ccf_y"].values
    ant_lbl = obs.loc[m_ant, "cell_label"].values
    post_x = obs.loc[m_post, "ccf_z"].values
    post_y = obs.loc[m_post, "ccf_y"].values
    post_lbl = obs.loc[m_post, "cell_label"].values

    # Compute consistent tight limits for anterior and posterior hemispheres
    ant_xlim = (float(ant_x.min()) - 250, float(ant_x.max()) + 250)
    ant_ylim = (float(ant_y.max()) + 250, float(ant_y.min()) - 250)
    post_xlim = (float(post_x.min()) - 250, float(post_x.max()) + 250)
    post_ylim = (float(post_y.max()) + 250, float(post_y.min()) - 250)

    n_rows = len(row_specs)
    fig = plt.figure(figsize=(5.5, 2.02 * n_rows), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(n_rows, 2, left=0.02, right=0.61, top=0.985, bottom=0.015, wspace=0.0, hspace=0.0)

    counts_out: dict[str, dict[str, int]] = {}
    for ri, items in enumerate(row_specs):
        ax_a = fig.add_subplot(gs[ri, 0])
        ax_p = fig.add_subplot(gs[ri, 1])

        for ax, sx, sy, slbl, xlim, ylim, skey in [
            (ax_a, ant_x, ant_y, ant_lbl, ant_xlim, ant_ylim, "anterior"),
            (ax_p, post_x, post_y, post_lbl, post_xlim, post_ylim, "posterior"),
        ]:
            ax.set_facecolor("white")
            ax.scatter(sx, sy, s=0.35, c="#e2e2e2", linewidths=0, rasterized=True, zorder=1)
            for raw_lbl, disp_lbl, col in items:
                mk = (slbl == raw_lbl)
                counts_out.setdefault(raw_lbl, {})[skey] = int(mk.sum())
                if mk.any():
                    ax.scatter(sx[mk], sy[mk], s=fg_s, c=col, alpha=fg_alpha, linewidths=0, rasterized=True, zorder=2)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
                sp.set_linewidth(1.0)

        # Clean row legend to the right of the posterior panel
        handles = [
            plt.Line2D([0], [0], marker="o", color="w", label=disp, markerfacecolor=col, markersize=5.2)
            for _, disp, col in items
        ]
        ax_p.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.03, 0.5),
            frameon=False,
            fontsize=8.2,
            handletextpad=0.35,
            labelspacing=0.42,
        )

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return counts_out


def run_s6_lr_panel(
    ligand: str,
    receptor: str,
    recipe_name: str,
    celltype_order: list[str],
    label_map: dict[str, str],
    n_neuronal: int,
    spatial_vmax: float,
    spatial_ticks: list[int],
    size_legend_vals: list[float],
    size_legend_labels: list[str],
    size_cap: float | None,
    expr_vmin: float,
    expr_vmax: float,
    expr_ticks: list[int],
    anterior_sample: int = 2,
    spatial_dot_s: float = 2.6,
    size_power: float = 1.0,
    size_max: float = 145.0,
    cap_edgecolor: str = "#1f77b4",
    cap_lw: float = 1.5,
) -> None:
    """Run a 100% de novo raw-count Figure S6A/S6B LR spatial map (Blues) + interaction dot plot."""
    import time

    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()
    obs, X_ln, _ = load_wt_obs_and_raw_lognorm(data_path(data_dir, "wt_h5ad"), [ligand, receptor])
    lig_expr = X_ln[:, 0]
    rec_expr = X_ln[:, 1]

    res = compute_lr_neighbors_per_sample(obs, lig_expr, rec_expr, radius_um=100.0)
    lr_group = obs["cell_label"].astype(str).map(label_map).values

    r_idx = res["pairs_rec_idx"]
    l_idx = res["pairs_lig_idx"]
    r_grp = lr_group[r_idx]
    l_grp = lr_group[l_idx]
    valid = pd.notna(r_grp) & pd.notna(l_grp)
    r_idx, l_idx = r_idx[valid], l_idx[valid]
    r_grp, l_grp = r_grp[valid], l_grp[valid]
    expr_sum = lig_expr[l_idx] + rec_expr[r_idx]

    n_ct = len(celltype_order)
    ct2i = {c: i for i, c in enumerate(celltype_order)}
    counts_mat = np.zeros((n_ct, n_ct), dtype=np.int64)
    sum_expr_mat = np.zeros((n_ct, n_ct), dtype=np.float64)
    for rg, lg, es in zip(r_grp, l_grp, expr_sum):
        ri, li = ct2i[rg], ct2i[lg]
        counts_mat[ri, li] += 1
        sum_expr_mat[ri, li] += float(es)

    total_pairs = int(counts_mat.sum())
    frac_mat = counts_mat / max(total_pairs, 1)
    mean_expr_mat = np.divide(sum_expr_mat, counts_mat, out=np.full_like(sum_expr_mat, np.nan), where=counts_mat > 0)

    rows = []
    for ri, rname in enumerate(celltype_order):
        for li, lname in enumerate(celltype_order):
            if counts_mat[ri, li] > 0:
                rows.append(
                    {
                        "receptor_cell_type": rname,
                        "ligand_cell_type": lname,
                        "n_pairs": int(counts_mat[ri, li]),
                        "frac_of_pairs": round(float(frac_mat[ri, li]), 6),
                        "mean_expression_sum": round(float(mean_expr_mat[ri, li]), 4),
                    }
                )
    df_int = pd.DataFrame(rows).sort_values("frac_of_pairs", ascending=False)
    df_int.to_csv(out_dir / f"{recipe_name}_interactions.csv", index=False)

    # Render side-by-side figure: left anterior spatial map (Blues) + right dot plot
    fig = plt.figure(figsize=(11.6, 5.7), dpi=300)
    fig.patch.set_facecolor("white")
    ax_sp = fig.add_axes([0.012, 0.24, 0.20, 0.60])
    ax_dot = fig.add_axes([0.465, 0.29, 0.37, 0.65])

    fig.text(0.025, 0.89, f"{ligand}-{receptor}", fontsize=13.5, fontweight="bold")

    ms = (obs["sample"].values == anterior_sample)
    sx = obs.loc[ms, "ccf_z"].values
    sy = obs.loc[ms, "ccf_y"].values
    rp = (rec_expr > 0.0)[ms]
    vals = res["rec_lig_nb_count"][ms][rp]
    rx, ry = sx[rp], sy[rp]
    order = np.argsort(vals)
    ax_sp.scatter(sx, sy, s=0.35, c="#ebebeb", linewidths=0, rasterized=True, zorder=1)
    sc_sp = ax_sp.scatter(
        rx[order],
        ry[order],
        c=np.clip(vals[order], 0, spatial_vmax),
        cmap="Blues",
        vmin=0,
        vmax=spatial_vmax,
        s=spatial_dot_s,
        alpha=0.95,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    ax_sp.invert_yaxis()
    ax_sp.set_aspect("equal")
    ax_sp.axis("off")

    cax_sp = fig.add_axes([0.218, 0.37, 0.011, 0.28])
    cb_sp = fig.colorbar(sc_sp, cax=cax_sp)
    cb_sp.set_ticks(spatial_ticks)
    cb_sp.ax.tick_params(labelsize=7.0)

    # Dot plot
    ax_dot.set_facecolor("white")
    ax_dot.grid(True, linestyle=":", linewidth=0.45, color="#dddddd", zorder=0)
    nz_r, nz_c = np.where(counts_mat > 0)
    cap_ref = float(size_cap) if size_cap is not None else float(max(size_legend_vals))

    def _dot_area(frac_arr: np.ndarray | float) -> np.ndarray | float:
        clipped = np.minimum(frac_arr, cap_ref) if size_cap is not None else frac_arr
        normed = np.maximum(clipped / max(cap_ref, 1e-9), 0.0)
        return np.clip(size_max * (normed ** size_power), 1.8, size_max * 1.45)

    frac_nz = frac_mat[nz_r, nz_c]
    dot_sizes = _dot_area(frac_nz)
    if size_cap is not None:
        is_cap = frac_nz >= size_cap
        edge_cols = [cap_edgecolor if c_flag else "#222222" for c_flag in is_cap]
        edge_lws = [cap_lw if c_flag else 0.48 for c_flag in is_cap]
    else:
        edge_cols = "#222222"
        edge_lws = 0.48

    sc_dot = ax_dot.scatter(
        nz_c,
        nz_r,
        s=dot_sizes,
        c=mean_expr_mat[nz_r, nz_c],
        cmap="Reds",
        vmin=expr_vmin,
        vmax=expr_vmax,
        edgecolors=edge_cols,
        linewidths=edge_lws,
        zorder=3,
    )

    n_non = n_ct - n_neuronal
    ax_dot.add_patch(Rectangle((-0.5, -0.5), n_neuronal, n_neuronal, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.0, zorder=4))
    ax_dot.add_patch(Rectangle((-0.5, n_neuronal - 0.5), n_neuronal, n_non, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.0, zorder=4))
    ax_dot.add_patch(Rectangle((n_neuronal - 0.5, n_neuronal - 0.5), n_non, n_non, fill=False, edgecolor="#c0392b", linestyle="--", linewidth=1.0, zorder=4))

    ax_dot.set_xlim(-0.5, n_ct - 0.5)
    ax_dot.set_ylim(n_ct - 0.5, -0.5)
    ax_dot.set_xticks(np.arange(n_ct))
    ax_dot.set_xticklabels(celltype_order, rotation=45, ha="right", fontsize=7.0, fontweight="bold")
    ax_dot.set_yticks(np.arange(n_ct))
    ax_dot.set_yticklabels(celltype_order, fontsize=7.0, fontweight="bold")
    ax_dot.set_xlabel("Ligand+ cell type", fontsize=9.0, fontweight="bold", labelpad=4)
    ax_dot.set_ylabel("Receptor+ cell type", fontsize=9.0, fontweight="bold", labelpad=4)
    for sp in ax_dot.spines.values():
        sp.set_linewidth(1.1)

    leg_handles = [
        ax_dot.scatter([], [], s=float(_dot_area(v)), c="#b8b8b8", edgecolors="#222222", linewidths=0.55, label=lbl)
        for v, lbl in zip(size_legend_vals, size_legend_labels)
    ]
    leg = ax_dot.legend(
        handles=leg_handles,
        title="Frac. of Pairs",
        title_fontsize=8.8,
        fontsize=8.0,
        loc="upper left",
        bbox_to_anchor=(1.03, 0.96),
        frameon=False,
        labelspacing=0.55,
    )
    leg.get_title().set_fontweight("bold")

    cax_ex = fig.add_axes([0.855, 0.26, 0.013, 0.25])
    cb_ex = fig.colorbar(sc_dot, cax=cax_ex)
    cb_ex.set_ticks(expr_ticks)
    cb_ex.set_label("Mean Expression Sum", fontsize=8.8, fontweight="bold", labelpad=6)
    cb_ex.ax.tick_params(labelsize=7.8)

    fig.savefig(out_dir / f"{recipe_name}.png", dpi=300)
    plt.close(fig)

    top_row = df_int.iloc[0]
    metrics = {
        "recipe": recipe_name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "normalized_de_novo_from_raw_counts": True,
        "ligand": ligand,
        "receptor": receptor,
        "n_cell_types_in_dotplot": n_ct,
        "colocalization_score": round(float(res["colocalization_score"]), 6),
        "total_ligand_cells": int(res["total_ligand_cells"]),
        "total_receptor_cells": int(res["total_receptor_cells"]),
        "total_l_to_r": int(res["total_l_to_r"]),
        "total_r_to_l": int(res["total_r_to_l"]),
        "kept_receptor_cells_ge5_nb": int(len(np.unique(r_idx))),
        "total_pairs": total_pairs,
        "top_receptor_type": str(top_row["receptor_cell_type"]),
        "top_ligand_type": str(top_row["ligand_cell_type"]),
        "top_pair_fraction": round(float(top_row["frac_of_pairs"]), 4),
        "top_pair_mean_expr_sum": round(float(top_row["mean_expression_sum"]), 3),
    }
    write_metrics(out_dir, metrics)


# --- CCFv3 + Posterior Hotspot raw-count helpers (Figures S7A-S7C, 5F) ---

def read_nrrd_uint32(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    sep = raw.find(b"\n\n")
    body_off = sep + 2 if sep >= 0 else raw.find(b"\r\n\r\n") + 4
    hdr_txt = raw[: (sep if sep >= 0 else body_off - 4)].decode("ascii")
    sizes, encoding = None, "raw"
    for line in hdr_txt.splitlines():
        if line.startswith("sizes:"):
            sizes = tuple(int(x) for x in line.split(":", 1)[1].split())
        elif line.startswith("encoding:"):
            encoding = line.split(":", 1)[1].strip().lower()
    body = gzip.decompress(raw[body_off:]) if encoding in ("gzip", "gz") else raw[body_off:]
    assert sizes is not None
    return np.frombuffer(body, dtype="<u4").reshape(sizes, order="F")


def build_ccf_coarse_slice(nrrd_path: Path, sg_path: Path, ap_idx: int = 307) -> np.ndarray:
    vol = read_nrrd_uint32(nrrd_path)
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    nodes: dict[int, dict[str, Any]] = {}

    def walk(node: dict[str, Any], path: list[str], id_path: list[int]) -> None:
        nid = int(node["id"])
        nodes[nid] = {"st_level": node.get("st_level"), "path": path + [node["acronym"]], "id_path": id_path + [nid]}
        for ch in node.get("children", []):
            walk(ch, path + [node["acronym"]], id_path + [nid])

    for root in sg["msg"]:
        walk(root, [], [])

    sl = vol[ap_idx]
    lut: dict[int, int] = {0: 0}
    for vid in np.unique(sl).tolist():
        if vid == 0 or vid not in nodes:
            lut[vid] = 0
            continue
        v = nodes[vid]
        if "VS" in v["path"]:
            lut[vid] = vid
        elif "fiber tracts" in v["path"]:
            lut[vid] = 1009
        else:
            assigned = v["id_path"][0]
            for aid in v["id_path"]:
                lv = nodes[aid].get("st_level")
                if lv is not None and lv <= 5:
                    assigned = aid
            lut[vid] = assigned
    keys = np.array(sorted(lut.keys()), dtype=np.uint32)
    vals = np.array([lut[int(k)] for k in keys], dtype=np.uint32)
    return vals[np.searchsorted(keys, sl)]


def draw_ccf_contours_um(
    ax,
    reg_slice: np.ndarray,
    color: str = "#111111",
    lw: float = 0.55,
    smooth_sigma: float = 0.75,
    ml_min: int = 224,
    zorder: int = 10,
) -> None:
    """Draw smooth CCFv3 contours in micrometer coordinates (25 um/voxel)."""
    sub = reg_slice[:, ml_min:]
    xs = np.arange(ml_min, reg_slice.shape[1], dtype=float) * 25.0
    ys = np.arange(reg_slice.shape[0], dtype=float) * 25.0
    for rid in np.unique(sub):
        if rid == 0:
            continue
        mask = (sub == rid).astype(float)
        if mask.sum() < 6:
            continue
        sm = gaussian_filter(mask, sigma=smooth_sigma)
        ax.contour(xs, ys, sm, levels=[0.5], colors=[color], linewidths=lw, zorder=zorder)
    outer = (sub > 0).astype(float)
    if outer.sum() >= 6:
        ax.contour(xs, ys, gaussian_filter(outer, sigma=smooth_sigma), levels=[0.5], colors=[color], linewidths=lw * 1.15, zorder=zorder + 1)


def build_hotspot_weights(spatial_um: np.ndarray, k: int = 36) -> sparse.csr_matrix:
    """Row-normalized Gaussian k-NN spatial smoother (for smooth spatial module score visualization)."""
    n = len(spatial_um)
    tree = cKDTree(spatial_um)
    dists, nbrs = tree.query(spatial_um, k=k + 1)
    dists, nbrs = dists[:, 1:], nbrs[:, 1:]
    sigma = np.maximum(dists[:, max(0, k // 3 - 1)], 1e-6)[:, None]
    w = np.exp(-0.5 * (dists / sigma) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    return sparse.csr_matrix((w.ravel().astype(np.float32), (rows, nbrs.ravel().astype(np.int32))), shape=(n, n))


def build_hotspot_weights_unweighted_sym(spatial_um: np.ndarray, k: int = 36) -> sparse.csr_matrix:
    """Exact official hotspotsc default k-NN graph: weighted_graph=False + make_weights_non_redundant.

    Returns symmetric zero-diagonal CSR matrix W_sym = W_dir + W_dir.T with entries in {1.0, 2.0}.
    """
    n = len(spatial_um)
    tree = cKDTree(spatial_um)
    _, nbrs = tree.query(spatial_um, k=k + 1)
    nbrs = nbrs[:, 1:]
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = nbrs.ravel().astype(np.int32)
    W_dir = sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (rows, cols)), shape=(n, n))
    W_sym = (W_dir + W_dir.T).tocsr()
    W_sym.setdiag(0.0)
    W_sym.eliminate_zeros()
    return W_sym


def fit_bernoulli_model_linear_xhat(
    B: np.ndarray,
    umi_counts: np.ndarray,
    n_qbins: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact official hotspotsc bernoulli_model.fit_gene_model_linear standardization.

    Bins log10(umi_counts) into 30 quantile bins, computes Laplace-smoothed per-bin detection rates
    (detects + 1) / (totals + 2), fits 2-parameter linear logit OLS across all transcripts at once,
    and returns (X_hat [float32], valid_mask [bool]).
    """
    n_b = B.shape[0]
    det = B.sum(axis=0, dtype=np.float64)
    valid = (det > 0) & (det < n_b)
    log_umi = np.log10(np.maximum(umi_counts.astype(np.float64), 1.0))
    qcodes = pd.qcut(log_umi, n_qbins, labels=False, duplicates="drop")
    qcodes = np.asarray(qcodes, dtype=np.int32)
    n_q = int(qcodes.max()) + 1

    bin_centers = np.empty(n_q, dtype=np.float64)
    bin_totals = np.empty(n_q, dtype=np.float64)
    bin_detects = np.empty((n_q, B.shape[1]), dtype=np.float64)
    for b in range(n_q):
        mb = (qcodes == b)
        bin_centers[b] = float(log_umi[mb].mean())
        bin_totals[b] = float(mb.sum())
        bin_detects[b] = B[mb].sum(axis=0, dtype=np.float64)

    p_bin = (bin_detects + 1.0) / (bin_totals[:, None] + 2.0)
    y_logit = np.log(p_bin / (1.0 - p_bin))
    X_des = np.column_stack([np.ones(n_q, dtype=np.float64), bin_centers])
    beta = np.linalg.pinv(X_des) @ y_logit  # shape (2, n_genes)
    logit_p = np.clip(beta[0][None, :] + np.outer(log_umi, beta[1]), -30.0, 30.0)
    P = np.clip(1.0 / (1.0 + np.exp(-logit_p)), 1e-7, 1.0 - 1e-7).astype(np.float32)
    X_hat = (B - P) / np.sqrt(P * (np.float32(1.0) - P))
    if not np.all(valid):
        X_hat[:, ~valid] = np.float32(0.0)
    return X_hat.astype(np.float32, copy=False), valid


def load_binned_iso_raw(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Load binned_ISO_ccf.h5ad raw counts via h5py -> (X_csr_int32, var_names, sample_int, spatial_um)."""
    with h5py.File(path, "r") as f:
        var_names = _read_h5_str(f["var/_index"])
        sample = _read_h5_obs_col(f["obs"], "sample").astype(np.int64)
        spatial = f["obsm/spatial"][:].astype(np.float64)
        data = f["X/data"][:].astype(np.int32, copy=False)
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
    X = sparse.csr_matrix((data, indices, indptr), shape=(len(sample), len(var_names)))
    return X, var_names, sample, spatial


def run_denovo_bernoulli_hotspot_screening(
    X_csr: sparse.csr_matrix,
    sample_arr: np.ndarray,
    spatial_um: np.ndarray,
    samples: tuple[int, ...] = (5, 6, 7),
    k: int = 36,
    fdr_thresh: float = 0.01,
    block_cols: int = 1024,
) -> dict[str, Any]:
    """100% de novo vectorized official hotspotsc Bernoulli autocorrelation screening across all replicates.

    Uses unweighted symmetric k-NN graph (W_sym = W_dir + W_dir.T, weighted_graph=False), 30-quantile-bin
    linear-logit Bernoulli null model (bernoulli_model.fit_gene_model_linear), and exact unit-variance
    single-gene Z = (X_hat^T W_sym X_hat) / sqrt(2 * ||W_sym||_F^2).
    """
    n_genes = X_csr.shape[1]
    bin_totals = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    z_per_sample: dict[int, np.ndarray] = {}
    sig_per_sample: dict[int, np.ndarray] = {}

    for sid in samples:
        ms = (sample_arr == sid)
        Xs = X_csr[ms].tocsc()
        xy = spatial_um[ms]
        W_sym = build_hotspot_weights_unweighted_sym(xy, k=k)
        sd_H = np.sqrt(max(2.0 * float(W_sym.multiply(W_sym).sum()), 1e-12))
        umi_s = bin_totals[ms]

        z_scores = np.zeros(n_genes, dtype=np.float64)
        for c0 in range(0, n_genes, block_cols):
            c1 = min(n_genes, c0 + block_cols)
            B = (Xs[:, c0:c1].toarray() > 0).astype(np.float32)
            X_hat, valid = fit_bernoulli_model_linear_xhat(B, umi_s, n_qbins=30)
            WX = W_sym.dot(X_hat)
            H = np.sum(X_hat * WX, axis=0, dtype=np.float64)
            z_scores[c0:c1] = np.where(valid, H / sd_H, 0.0)

        padj = bh_adjust(norm.sf(z_scores))
        z_per_sample[sid] = z_scores
        sig_per_sample[sid] = (padj < fdr_thresh)

    common_mask = np.ones(n_genes, dtype=bool)
    for sid in samples:
        common_mask &= sig_per_sample[sid]
    return {
        "z_per_sample": z_per_sample,
        "sig_per_sample": sig_per_sample,
        "common_mask": common_mask,
        "common_idx": np.where(common_mask)[0].astype(np.int32),
        "bin_totals": bin_totals,
    }


def compute_local_corr_matrix_bernoulli(
    X_s: sparse.csr_matrix,
    sel_idx: np.ndarray,
    bin_totals_s: np.ndarray,
    spatial_s: np.ndarray,
    k: int = 36,
) -> np.ndarray:
    """Exact official hotspotsc Bernoulli pairwise local Z-correlation matrix (compute_hs_pairs_centered_cond).

    Uses unweighted symmetric k-NN graph W_sym = W_dir + W_dir.T, 30-quantile-bin linear-logit Bernoulli
    standardization, and conditional denominator max(||W_sym x||_2, ||W_sym y||_2).
    """
    W_sym = build_hotspot_weights_unweighted_sym(spatial_s, k=k)
    B = (X_s[:, sel_idx].toarray() > 0).astype(np.float32)
    X_hat, _ = fit_bernoulli_model_linear_xhat(B, bin_totals_s, n_qbins=30)
    del B
    WX = W_sym.dot(X_hat)
    lc = X_hat.T @ WX
    eg2_sqrt = np.linalg.norm(WX, axis=0).astype(np.float32)
    denom = np.maximum(np.maximum(eg2_sqrt[:, None], eg2_sqrt[None, :]), np.float32(1e-12))
    C = (lc / denom).astype(np.float32, copy=False)
    np.fill_diagonal(C, 0.0)
    return C


def hotspot_assign_modules_from_linkage(
    Z: np.ndarray,
    n_items: int,
    min_cluster_genes: int,
    z_threshold: float = 0.0,
) -> np.ndarray:
    """Exact Hotspot bottom-up tree-cut module assignment (DeTomaso & Yosef 2021 assign_modules).

    Walks scipy linkage matrix Z (shape (n-1, 4)) where Z[i, 2] is merge distance (max_C - C_merge).
    Merges two child branches into one module only if both children are smaller than min_cluster_genes,
    or if one child is smaller and the other is already an active module and merge similarity > z_threshold.
    Returns 1-based module IDs (0 = unassigned).
    """
    max_d = float(Z[:, 2].max()) if len(Z) else 0.0
    # Node metadata: (size, module_id_or_None, leaves_list)
    # Use iterative tree traversal matching hotspot/modules.py assign_modules
    n_nodes = 2 * n_items - 1
    sizes = np.ones(n_nodes, dtype=np.int32)
    left = np.full(n_nodes, -1, dtype=np.int32)
    right = np.full(n_nodes, -1, dtype=np.int32)
    merge_sim = np.zeros(n_nodes, dtype=np.float64)

    for i in range(n_items - 1):
        u = int(Z[i, 0])
        v = int(Z[i, 1])
        nid = n_items + i
        left[nid] = u
        right[nid] = v
        sizes[nid] = sizes[u] + sizes[v]
        merge_sim[nid] = max_d - float(Z[i, 2])

    # Top-down / bottom-up Hotspot rule:
    # A branch becomes a distinct module once its size >= min_cluster_genes.
    # When two branches merge:
    #   - If BOTH already contain >=1 module: keep their modules separate (no merge).
    #   - If ONE contains a module and the OTHER is an unassigned leaf/subcluster (< min_cluster_genes):
    #     absorb the smaller subcluster into the module if merge_sim >= z_threshold, else leave unassigned.
    #   - If NEITHER contains a module: form a new module at this node if sizes[nid] >= min_cluster_genes and merge_sim >= z_threshold.
    labels = np.zeros(n_items, dtype=np.int32)
    node_has_mod = np.zeros(n_nodes, dtype=bool)
    node_single_mod = np.zeros(n_nodes, dtype=np.int32)  # >0 if entire subtree has exactly 1 module

    def collect_leaves(root: int) -> list[int]:
        out: list[int] = []
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur < n_items:
                out.append(cur)
            else:
                stack.append(left[cur])
                stack.append(right[cur])
        return out

    next_mod = 1
    for i in range(n_items - 1):
        nid = n_items + i
        u, v = left[nid], right[nid]
        hu, hv = node_has_mod[u], node_has_mod[v]
        if hu and hv:
            node_has_mod[nid] = True
            node_single_mod[nid] = 0
        elif hu and not hv:
            node_has_mod[nid] = True
            node_single_mod[nid] = node_single_mod[u]
            if node_single_mod[u] > 0 and merge_sim[nid] >= z_threshold:
                for lf in collect_leaves(v):
                    labels[lf] = node_single_mod[u]
        elif hv and not hu:
            node_has_mod[nid] = True
            node_single_mod[nid] = node_single_mod[v]
            if node_single_mod[v] > 0 and merge_sim[nid] >= z_threshold:
                for lf in collect_leaves(u):
                    labels[lf] = node_single_mod[v]
        else:
            if sizes[nid] >= min_cluster_genes and merge_sim[nid] >= z_threshold:
                mod_id = next_mod
                next_mod += 1
                node_has_mod[nid] = True
                node_single_mod[nid] = mod_id
                for lf in collect_leaves(nid):
                    labels[lf] = mod_id
    return labels


def compute_denovo_posterior_hotspot(
    binned_iso_path: Path,
    samples: tuple[int, ...] = (5, 6, 7),
    k: int = 36,
    fdr_thresh: float = 0.01,
    min_coarse: int = 300,
    min_fine: int = 100,
    z_threshold_coarse: float = 1.645,
    z_threshold_fine: float = 1.645,
    pam_z_assign: float = 1.645,
    return_rep_matrices: bool = False,
) -> dict[str, Any]:
    """100% de novo raw-count 3-replicate posterior Hotspot (screening -> C5,C6,C7 -> C_avg -> linkage -> modules).

    Runs zero-table-S3 Bernoulli Hotspot across all ~32,684 transcripts (genes + isoforms) in binned_ISO_ccf.h5ad:
    1. Screen spatially autocorrelated transcripts (k=36, FDR<0.01) across Samples 5, 6, and 7 (intersection).
    2. Compute pairwise local Z-correlation matrices C5, C6, C7 and average C_avg = (C5 + C6 + C7) / 3.
    3. Build average-linkage dendrogram on max(C_avg) - C_avg and cut at min_coarse=300 and min_fine=100.
    4. Assign unmerged peripheral leaves whose highest mean Z-correlation to an existing module >= pam_z_assign
       (Hotspot core_only=False / dynamicTreeCut PAM step), keeping weak leaves unassigned (0).
    5. Label coarse modules P-I..P-X in dendrogram leaf order and fine modules P-<coarse>-<k>, grouping fine
       modules whose majority was unassigned at min_coarse into P-U (P-U-1, P-U-2, ...).
    """
    from collections import Counter
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    X, var_names, sample_arr, spatial_um = load_binned_iso_raw(binned_iso_path)
    scr = run_denovo_bernoulli_hotspot_screening(X, sample_arr, spatial_um, samples=samples, k=k, fdr_thresh=fdr_thresh)
    common_idx = scr["common_idx"]
    common_names = var_names[common_idx]
    bin_tot = scr["bin_totals"]

    Cs: list[np.ndarray] = []
    for sid in samples:
        ms = (sample_arr == sid)
        Cs.append(compute_local_corr_matrix_bernoulli(X[ms], common_idx, bin_tot[ms], spatial_um[ms], k=k))

    triu = np.triu_indices(len(common_idx), k=1)
    rep_corrs = {
        "r_s5_s6": round(float(np.corrcoef(Cs[0][triu][::100], Cs[1][triu][::100])[0, 1]), 4),
        "r_s5_s7": round(float(np.corrcoef(Cs[0][triu][::100], Cs[2][triu][::100])[0, 1]), 4),
        "r_s6_s7": round(float(np.corrcoef(Cs[1][triu][::100], Cs[2][triu][::100])[0, 1]), 4),
    }

    C_avg = (Cs[0] + Cs[1] + Cs[2]) / np.float32(3.0)
    if not return_rep_matrices:
        Cs.clear()

    C_sym = 0.5 * (C_avg + C_avg.T)
    np.fill_diagonal(C_sym, 0.0)
    cmax = float(C_sym.max())
    D = np.maximum(cmax - C_sym, 0.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    del D
    leaf_ord = leaves_list(Z)

    coarse_core = hotspot_assign_modules_from_linkage(Z, len(common_idx), min_cluster_genes=min_coarse, z_threshold=z_threshold_coarse)
    fine_core = hotspot_assign_modules_from_linkage(Z, len(common_idx), min_cluster_genes=min_fine, z_threshold=z_threshold_fine)

    def _pam_assign(core_lbl: np.ndarray, z_min: float) -> np.ndarray:
        out = core_lbl.copy()
        mods = sorted(m for m in np.unique(core_lbl) if m > 0)
        if not mods:
            return out
        un = np.flatnonzero(out == 0)
        if len(un) == 0:
            return out
        # Compute mean local Z-correlation of every unassigned gene to each core module
        mod_means = np.empty((len(un), len(mods)), dtype=np.float32)
        for j, m in enumerate(mods):
            idx_m = np.flatnonzero(core_lbl == m)
            mod_means[:, j] = C_sym[np.ix_(un, idx_m)].mean(axis=1)
        best_j = np.argmax(mod_means, axis=1)
        best_z = mod_means[np.arange(len(un)), best_j]
        assign_mask = best_z >= z_min
        out[un[assign_mask]] = np.array([mods[j] for j in best_j[assign_mask]], dtype=np.int32)
        return out

    coarse_lbl = _pam_assign(coarse_core, pam_z_assign)
    fine_lbl = _pam_assign(fine_core, pam_z_assign)

    # Order coarse modules left-to-right by median dendrogram leaf position -> Roman numerals P-I..P-X...
    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
    leaf_pos = np.empty(len(common_idx), dtype=np.int32)
    leaf_pos[leaf_ord] = np.arange(len(common_idx), dtype=np.int32)

    coarse_ids = sorted(
        [int(m) for m in np.unique(coarse_lbl) if m > 0],
        key=lambda m: float(np.median(leaf_pos[coarse_lbl == m])),
    )
    coarse_id_to_name = {m: f"P-{romans[i] if i < len(romans) else str(i + 1)}" for i, m in enumerate(coarse_ids)}
    coarse_names_ordered = [coarse_id_to_name[m] for m in coarse_ids]

    # Map each fine module to its parent coarse module (or P-U if majority was unassigned at min_coarse)
    fine_ids = sorted(
        [int(m) for m in np.unique(fine_lbl) if m > 0],
        key=lambda m: float(np.median(leaf_pos[fine_lbl == m])),
    )
    parent_groups: dict[str, list[int]] = {cn: [] for cn in coarse_names_ordered}
    parent_groups["P-U"] = []
    for fm in fine_ids:
        c_votes = Counter(int(c) for c in coarse_lbl[fine_lbl == fm])
        top_c, top_cnt = c_votes.most_common(1)[0]
        if top_c > 0 and top_cnt >= 0.45 * int((fine_lbl == fm).sum()):
            parent_groups[coarse_id_to_name[top_c]].append(fm)
        else:
            parent_groups["P-U"].append(fm)

    fine_id_to_name: dict[int, str] = {}
    fine_parent_map: dict[str, str] = {}
    fine_names_ordered: list[str] = []
    for pname in coarse_names_ordered + ["P-U"]:
        for k_i, fm in enumerate(parent_groups[pname], 1):
            fname = f"{pname}-{k_i}"
            fine_id_to_name[fm] = fname
            fine_parent_map[fname] = pname
            fine_names_ordered.append(fname)

    # Build transcript -> name mappings (relative to binned_ISO_ccf.h5ad column indices)
    coarse_to_cols: dict[str, np.ndarray] = {}
    for cid, cname in coarse_id_to_name.items():
        coarse_to_cols[cname] = common_idx[coarse_lbl == cid]
    # P-U = union of all P-U-* fine modules (or unassigned transcripts in P-U fine modules)
    pu_fines = parent_groups["P-U"]
    if pu_fines:
        coarse_to_cols["P-U"] = common_idx[np.isin(fine_lbl, pu_fines)]
    else:
        coarse_to_cols["P-U"] = common_idx[coarse_lbl == 0]

    fine_to_cols: dict[str, np.ndarray] = {
        fine_id_to_name[fm]: common_idx[fine_lbl == fm] for fm in fine_ids
    }

    return {
        "X": X,
        "var_names": var_names,
        "sample_arr": sample_arr,
        "spatial_um": spatial_um,
        "bin_totals": bin_tot,
        "common_idx": common_idx,
        "common_names": common_names,
        "n_sig_per_sample": {f"sample_{s}": int(scr["sig_per_sample"][s].sum()) for s in samples},
        "rep_corrs": rep_corrs,
        "rep_matrices": Cs if return_rep_matrices else None,
        "C_sym": C_sym,
        "leaf_ord": leaf_ord,
        "coarse_lbl": coarse_lbl,
        "fine_lbl": fine_lbl,
        "coarse_id_to_name": coarse_id_to_name,
        "fine_id_to_name": fine_id_to_name,
        "coarse_names_ordered": coarse_names_ordered + ["P-U"],
        "fine_names_ordered": fine_names_ordered,
        "parent_groups": {k: [fine_id_to_name[fm] for fm in v] for k, v in parent_groups.items()},
        "coarse_to_cols": coarse_to_cols,
        "fine_to_cols": fine_to_cols,
    }


def compute_module_scores_bernoulli(
    X_s: sparse.csr_matrix,
    bin_totals_s: np.ndarray,
    spatial_s: np.ndarray,
    mod_gene_indices: dict[str, np.ndarray],
    k: int = 36,
) -> dict[str, np.ndarray]:
    """Compute Hotspot module scores per spatial bin (first PC / smoothed standardized mean of binary residuals)."""
    n_b = X_s.shape[0]
    W = build_hotspot_weights(spatial_s, k=k)
    N_rel = (bin_totals_s / max(float(bin_totals_s.mean()), 1.0)).astype(np.float64)
    scores: dict[str, np.ndarray] = {}
    for mname, gidx in mod_gene_indices.items():
        if len(gidx) == 0:
            scores[mname] = np.zeros(n_b, dtype=np.float32)
            continue
        B = (X_s[:, gidx].toarray() > 0).astype(np.float32)
        det = B.sum(axis=0, dtype=np.float64)
        p_bar = np.clip(det / n_b, 1e-7, 1.0 - 1e-7)
        lam = -np.log1p(-p_bar)
        P = np.clip(1.0 - np.exp(-np.outer(N_rel, lam)), 1e-7, 1.0 - 1e-7).astype(np.float32)
        X_hat = (B - P) / np.sqrt(P * (1.0 - P))
        # Smooth standardized expression with W and average across module transcripts (oriented positive on enrichment)
        raw_mean = X_hat.mean(axis=1)
        sc = W.dot(raw_mean).astype(np.float32)
        scores[mname] = sc
    return scores


# --- Posterior Table S3 canonical ordering, concordance & smooth AP=307 CCFv3 helpers (Figures S7A-S7C) ---

POSTERIOR_S7A_FINE_ORDER: list[str] = [
    "P-I-1", "P-I-2", "P-I-3",
    "P-II-1", "P-II-2", "P-II-3",
    "P-III-1",
    "P-IV-1",
    "P-V-1",
    "P-U-1",
    "P-VI-1",
    "P-VIII-1", "P-VIII-2",
    "P-VII-1", "P-VII-2", "P-VII-3", "P-VII-4", "P-VII-5",
    "P-IX-1", "P-IX-2", "P-IX-3",
    "P-X-1", "P-X-2",
    "P-U-2",
]

POSTERIOR_S7B_COARSE_ORDER: list[str] = [
    "P-I", "P-II", "P-III", "P-IV", "P-V", "P-VI", "P-VII", "P-VIII", "P-IX", "P-X", "P-U",
]

POSTERIOR_S7C_COLS: list[list[str]] = [
    ["P-I-1", "P-I-2", "P-I-3"],
    ["P-II-1", "P-II-2", "P-II-3"],
    ["P-III-1"],
    ["P-IV-1"],
    ["P-V-1"],
    ["P-VI-1"],
    ["P-VII-1", "P-VII-2", "P-VII-3", "P-VII-4", "P-VII-5"],
    ["P-VIII-1", "P-VIII-2"],
    ["P-IX-1", "P-IX-2", "P-IX-3"],
    ["P-X-1", "P-X-2"],
    ["P-U-1", "P-U-2"],
]

POSTERIOR_COARSE_COLORS: dict[str, str] = {
    "P-I":    "#1f77b4",
    "P-II":   "#ff7f0e",
    "P-III":  "#2ca02c",
    "P-IV":   "#d62728",
    "P-V":    "#9467bd",
    "P-VI":   "#8c564b",
    "P-VII":  "#e377c2",
    "P-VIII": "#7f7f7f",
    "P-IX":   "#bcbd22",
    "P-X":    "#17becf",
    "P-U":    "#ffffff",
}

POSTERIOR_FINE_COLORS: dict[str, str] = {
    "P-I-1":    "#1f7a8c",
    "P-I-2":    "#6b2217",
    "P-I-3":    "#f27f1b",
    "P-II-1":   "#b5486e",
    "P-II-2":   "#7e479e",
    "P-II-3":   "#f4a5ae",
    "P-III-1":  "#3b6e22",
    "P-IV-1":   "#74b86a",
    "P-V-1":    "#3b73b9",
    "P-U-1":    "#f6eb74",
    "P-VI-1":   "#d62728",
    "P-VIII-1": "#2ca02c",
    "P-VIII-2": "#c0398e",
    "P-VII-1":  "#9edae5",
    "P-VII-2":  "#66bd2b",
    "P-VII-3":  "#8ac926",
    "P-VII-4":  "#9ad92c",
    "P-VII-5":  "#e7298a",
    "P-IX-1":   "#17becf",
    "P-IX-2":   "#f7e017",
    "P-IX-3":   "#8dd3e7",
    "P-X-1":    "#3949ab",
    "P-X-2":    "#74b86a",
    "P-U-2":    "#5e3585",
}


def load_table_s3_posterior(mmc4_path: Path) -> pd.DataFrame:
    """Read Table S3 Posterior Hotspot modules (columns 3-4 of Sheet1) without openpyxl."""
    rows = read_xlsx_sheet(mmc4_path, "Sheet1")
    recs: list[tuple[str, str, str]] = []
    for r in rows[3:]:
        if len(r) >= 5 and r[3]:
            tx = str(r[3]).strip()
            mod = str(r[4]).strip() if r[4] is not None else "-1"
            coarse = "-".join(mod.split("-")[:2]) if mod.startswith("P-") else "-1"
            recs.append((tx, mod, coarse))
    return pd.DataFrame(recs, columns=["transcript", "module", "coarse"])


def _contingency_np(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    _, it = np.unique(y_true, return_inverse=True)
    _, ip = np.unique(y_pred, return_inverse=True)
    mat = np.zeros((int(it.max()) + 1, int(ip.max()) + 1), dtype=np.int64)
    np.add.at(mat, (it, ip), 1)
    return mat


def adjusted_rand_index_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure-NumPy Hubert-Arabie Adjusted Rand Index."""
    c = _contingency_np(y_true, y_pred).astype(np.float64)
    n = c.sum()
    if n < 2:
        return 0.0
    sc = float(np.sum(c * (c - 1.0) / 2.0))
    a = c.sum(axis=1)
    b = c.sum(axis=0)
    sa = float(np.sum(a * (a - 1.0) / 2.0))
    sb = float(np.sum(b * (b - 1.0) / 2.0))
    tot = n * (n - 1.0) / 2.0
    exp = sa * sb / tot
    denom = 0.5 * (sa + sb) - exp
    return float((sc - exp) / denom) if abs(denom) > 1e-12 else 0.0


def normalized_mutual_info_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure-NumPy arithmetic-average Normalized Mutual Information."""
    c = _contingency_np(y_true, y_pred).astype(np.float64)
    n = c.sum()
    if n < 2:
        return 0.0
    pi = c.sum(axis=1) / n
    pj = c.sum(axis=0) / n
    pij = c / n
    hi = -float(np.sum(pi[pi > 0] * np.log(pi[pi > 0])))
    hj = -float(np.sum(pj[pj > 0] * np.log(pj[pj > 0])))
    nz = pij > 0
    mi = float(np.sum(pij[nz] * np.log(pij[nz] / np.outer(pi, pj)[nz])))
    denom = 0.5 * (hi + hj)
    return float(mi / denom) if denom > 1e-12 else 0.0


def run_posterior_denovo_and_s3_hotspot(
    binned_iso_path: Path,
    mmc4_path: Path,
    samples: tuple[int, ...] = (5, 6, 7),
    k: int = 36,
    fdr_thresh: float = 0.01,
    min_coarse: int = 300,
    min_fine: int = 100,
    z_threshold_coarse: float = 1.645,
    z_threshold_fine: float = 1.645,
    pam_z_assign: float = 1.645,
    return_s3_rep_matrices: bool = False,
) -> dict[str, Any]:
    """Run 100% de novo 3-replicate raw-count posterior Hotspot AND slice the same matrices to Table S3.

    Computes the 3-replicate pairwise Bernoulli local Z-correlation matrices ONCE on the union of
    de novo FDR<0.01 transcripts and Table S3 assigned transcripts, runs 100% de novo bottom-up
    UPGMA + PAM module detection (zero Table S3 leakage), evaluates ARI/NMI concordance vs Table S3,
    and returns exact Table S3 module transcript indices and (optionally) replicate correlation matrices.
    """
    from collections import Counter
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    X, var_names, sample_arr, spatial_um = load_binned_iso_raw(binned_iso_path)
    df_s3 = load_table_s3_posterior(mmc4_path)
    v2i = {str(v): i for i, v in enumerate(var_names)}

    scr = run_denovo_bernoulli_hotspot_screening(X, sample_arr, spatial_um, samples=samples, k=k, fdr_thresh=fdr_thresh)
    common_idx = scr["common_idx"]
    common_names = var_names[common_idx]
    bin_tot = scr["bin_totals"]

    s3_assigned = df_s3[df_s3["module"].isin(POSTERIOR_S7A_FINE_ORDER) & df_s3["transcript"].isin(v2i)].copy()
    mrank = {m: i for i, m in enumerate(POSTERIOR_S7A_FINE_ORDER)}
    s3_assigned["mrank"] = s3_assigned["module"].map(mrank)
    s3_assigned = s3_assigned.sort_values(["mrank", "transcript"]).reset_index(drop=True)
    s3_idx = np.array([v2i[t] for t in s3_assigned["transcript"]], dtype=np.int32)

    idx_union = np.unique(np.concatenate([common_idx, s3_idx]))
    u_pos = {int(c): pos for pos, c in enumerate(idx_union)}
    pos_dn = np.array([u_pos[int(c)] for c in common_idx], dtype=np.int32)
    pos_s3 = np.array([u_pos[int(c)] for c in s3_idx], dtype=np.int32)

    Cs_u: list[np.ndarray] = []
    for sid in samples:
        ms = (sample_arr == sid)
        Cs_u.append(compute_local_corr_matrix_bernoulli(X[ms], idx_union, bin_tot[ms], spatial_um[ms], k=k))

    # Replicate correlations on de novo common transcripts (matching prior metrics)
    triu_dn = np.triu_indices(len(pos_dn), k=1)
    c5_dn_s = Cs_u[0][np.ix_(pos_dn, pos_dn)][triu_dn][::100]
    c6_dn_s = Cs_u[1][np.ix_(pos_dn, pos_dn)][triu_dn][::100]
    c7_dn_s = Cs_u[2][np.ix_(pos_dn, pos_dn)][triu_dn][::100]
    rep_corrs = {
        "r_s5_s6": round(float(np.corrcoef(c5_dn_s, c6_dn_s)[0, 1]), 4),
        "r_s5_s7": round(float(np.corrcoef(c5_dn_s, c7_dn_s)[0, 1]), 4),
        "r_s6_s7": round(float(np.corrcoef(c6_dn_s, c7_dn_s)[0, 1]), 4),
    }

    C_avg_u = (Cs_u[0] + Cs_u[1] + Cs_u[2]) / np.float32(3.0)
    if return_s3_rep_matrices:
        s3_rep_mats = [C[np.ix_(pos_s3, pos_s3)].copy() for C in Cs_u]
        C_avg_s3 = C_avg_u[np.ix_(pos_s3, pos_s3)].copy()
    else:
        s3_rep_mats = None
        C_avg_s3 = None
    Cs_u.clear()

    # 100% de novo UPGMA + PAM module detection strictly on common_idx
    C_dn = C_avg_u[np.ix_(pos_dn, pos_dn)]
    del C_avg_u
    C_sym = 0.5 * (C_dn + C_dn.T)
    np.fill_diagonal(C_sym, 0.0)
    del C_dn
    cmax = float(C_sym.max())
    D = np.maximum(cmax - C_sym, 0.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    del D
    leaf_ord = leaves_list(Z)

    coarse_core = hotspot_assign_modules_from_linkage(Z, len(common_idx), min_cluster_genes=min_coarse, z_threshold=z_threshold_coarse)
    fine_core = hotspot_assign_modules_from_linkage(Z, len(common_idx), min_cluster_genes=min_fine, z_threshold=z_threshold_fine)

    def _pam(core_lbl: np.ndarray, z_min: float) -> np.ndarray:
        out = core_lbl.copy()
        mods = sorted(m for m in np.unique(core_lbl) if m > 0)
        un = np.flatnonzero(out == 0)
        if not mods or len(un) == 0:
            return out
        mod_means = np.empty((len(un), len(mods)), dtype=np.float32)
        for j, m in enumerate(mods):
            mod_means[:, j] = C_sym[np.ix_(un, np.flatnonzero(core_lbl == m))].mean(axis=1)
        best_j = np.argmax(mod_means, axis=1)
        best_z = mod_means[np.arange(len(un)), best_j]
        ok = best_z >= z_min
        out[un[ok]] = np.array([mods[j] for j in best_j[ok]], dtype=np.int32)
        return out

    coarse_lbl = _pam(coarse_core, pam_z_assign)
    fine_lbl = _pam(fine_core, pam_z_assign)
    del C_sym

    # Quantify de novo raw-count concordance vs Table S3 Posterior
    s3_f_map = dict(zip(s3_assigned["transcript"], s3_assigned["module"]))
    s3_c_map = dict(zip(s3_assigned["transcript"], s3_assigned["coarse"]))
    eval_f = np.array([str(v) in s3_f_map for v in common_names])
    y_f_s3 = np.array([s3_f_map[str(v)] for v in common_names[eval_f]])
    y_c_s3 = np.array([s3_c_map[str(v)] for v in common_names[eval_f]])
    c_only = y_c_s3 != "P-U"

    concordance = {
        "denovo_s3_assigned_recall": round(float(eval_f.sum()) / max(len(s3_assigned), 1), 4),
        "denovo_coarse_ari_vs_s3": round(adjusted_rand_index_np(y_c_s3[c_only], coarse_lbl[eval_f][c_only]), 4),
        "denovo_coarse_nmi_vs_s3": round(normalized_mutual_info_np(y_c_s3[c_only], coarse_lbl[eval_f][c_only]), 4),
        "denovo_fine_ari_vs_s3": round(adjusted_rand_index_np(y_f_s3, fine_lbl[eval_f]), 4),
        "denovo_fine_nmi_vs_s3": round(normalized_mutual_info_np(y_f_s3, fine_lbl[eval_f]), 4),
    }

    # Build Table S3 coarse & fine index dicts (relative to binned_ISO_ccf.h5ad columns)
    s3_coarse_to_cols: dict[str, np.ndarray] = {}
    for cm in POSTERIOR_S7B_COARSE_ORDER:
        if cm == "P-U":
            s3_coarse_to_cols[cm] = np.array([], dtype=np.int32)
        else:
            txs = s3_assigned[s3_assigned["coarse"] == cm]["transcript"]
            s3_coarse_to_cols[cm] = np.array([v2i[t] for t in txs], dtype=np.int32)

    s3_fine_to_cols: dict[str, np.ndarray] = {
        fm: np.array([v2i[t] for t in s3_assigned[s3_assigned["module"] == fm]["transcript"]], dtype=np.int32)
        for fm in POSTERIOR_S7A_FINE_ORDER
    }

    n_dn_coarse = int(len([m for m in np.unique(coarse_lbl) if m > 0]))
    n_dn_fine = int(len([m for m in np.unique(fine_lbl) if m > 0]))
    return {
        "X": X,
        "var_names": var_names,
        "sample_arr": sample_arr,
        "spatial_um": spatial_um,
        "bin_totals": bin_tot,
        "common_idx": common_idx,
        "common_names": common_names,
        "n_sig_per_sample": {f"sample_{s}": int(scr["sig_per_sample"][s].sum()) for s in samples},
        "rep_corrs": rep_corrs,
        "n_denovo_coarse": n_dn_coarse,
        "n_denovo_fine": n_dn_fine,
        "n_denovo_assigned_coarse": int((coarse_lbl > 0).sum()),
        "n_denovo_assigned_fine": int((fine_lbl > 0).sum()),
        "concordance": concordance,
        "s3_assigned": s3_assigned,
        "s3_rep_matrices": s3_rep_mats,
        "C_avg_s3": C_avg_s3,
        "s3_coarse_to_cols": s3_coarse_to_cols,
        "s3_fine_to_cols": s3_fine_to_cols,
    }


def seriate_posterior_blocks(
    C_avg: np.ndarray,
    mods_arr: np.ndarray,
    fine_order: list[str] = POSTERIOR_S7A_FINE_ORDER,
) -> np.ndarray:
    """Optimal-leaf-order transcripts within each fine module by intra-module correlation profile."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist

    perm = np.zeros(len(mods_arr), dtype=np.int32)
    cur = 0
    for m_name in fine_order:
        loc = np.where(mods_arr == m_name)[0]
        if len(loc) == 0:
            continue
        if len(loc) > 2:
            sub = C_avg[np.ix_(loc, loc)].astype(np.float64)
            d = pdist(sub, metric="correlation")
            if not np.all(np.isfinite(d)):
                d = pdist(sub, metric="euclidean")
            d = np.nan_to_num(d, nan=0.0, posinf=2.0, neginf=0.0)
            Z = linkage(d, method="average", optimal_ordering=len(loc) <= 180)
            ord_loc = leaves_list(Z)
            strengths = sub.mean(axis=1)[ord_loc]
            half = max(1, len(ord_loc) // 2)
            if float(strengths[half:].mean()) > float(strengths[:half].mean()):
                ord_loc = ord_loc[::-1]
            loc = loc[ord_loc]
        perm[cur : cur + len(loc)] = loc
        cur += len(loc)
    return perm


def rasterize_posterior_ccf_grid(
    spatial_um: np.ndarray,
    values: np.ndarray,
    ccf_reg_slice: np.ndarray,
    ml_min: int = 228,
    pad: int = 6,
    smooth_sigma: float = 1.15,
    upsample: int = 3,
) -> tuple[np.ndarray, tuple[float, float, float, float], tuple[float, float], tuple[float, float]]:
    """Rasterize 25-um scores and clip cleanly to the smooth AP=307 right-hemisphere CCFv3 outer silhouette.

    Upsamples both the normalized-convolution score grid and the smoothed CCFv3 brain mask by `upsample`
    with grid_mode=True so the rendered boundary sits flush on the exact 0.5 CCFv3 contour with zero
    jagged 25-um voxel stair-stepping.
    """
    sub_full = ccf_reg_slice[:, ml_min:]
    ys, xs = np.where(sub_full > 0)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(sub_full.shape[0], int(ys.max()) + pad + 1)
    x0 = 0
    x1 = min(sub_full.shape[1], int(xs.max()) + pad + 1)
    h, w = y1 - y0, x1 - x0
    reg_crop = sub_full[y0:y1, x0:x1]

    # Map bin centers (in um) onto voxel grid indices (floor avoids banker's rounding on .5 voxel centers)
    ix = np.floor(spatial_um[:, 0] / 25.0).astype(int) - (ml_min + x0)
    iy = np.floor(spatial_um[:, 1] / 25.0).astype(int) - y0
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)

    num = np.zeros((h, w), dtype=np.float64)
    den = np.zeros((h, w), dtype=np.float64)
    np.add.at(num, (iy[ok], ix[ok]), values[ok])
    np.add.at(den, (iy[ok], ix[ok]), 1.0)
    mask_t = den > 0
    raw = np.divide(num, den, out=np.zeros_like(num), where=mask_t)

    # Normalized Gaussian smoothing (never bleeds toward zero at tissue edge)
    s_num = gaussian_filter(raw * mask_t.astype(float), sigma=smooth_sigma)
    s_den = gaussian_filter(mask_t.astype(float), sigma=smooth_sigma)
    # Fill any tiny interior tissue-registration gap near CCFv3 outer border with wider fallback
    f_num = gaussian_filter(raw * mask_t.astype(float), sigma=max(smooth_sigma * 2.2, 2.5))
    f_den = gaussian_filter(mask_t.astype(float), sigma=max(smooth_sigma * 2.2, 2.5))
    smoothed = np.where(
        s_den > 1e-3,
        np.divide(s_num, s_den, out=np.zeros_like(s_num), where=s_den > 1e-3),
        np.divide(f_num, f_den, out=np.zeros_like(f_num), where=f_den > 1e-6),
    )

    # Smooth CCFv3 outer mask matching draw_ccf_contours_um(smooth_sigma=0.75, level=0.5)
    brain_sm = gaussian_filter((reg_crop > 0).astype(float), sigma=0.75)
    if upsample > 1:
        sm_hi = zoom(smoothed, upsample, order=1, grid_mode=True, mode="grid-constant")
        br_hi = zoom(brain_sm, upsample, order=1, grid_mode=True, mode="grid-constant")
        # Keep midline crisp at x = ml_min
        ccf_mask_hi = br_hi >= 0.5
        img = np.where(ccf_mask_hi, sm_hi, np.nan)
    else:
        img = np.where(brain_sm >= 0.5, smoothed, np.nan)

    x_left = (ml_min + x0 - 0.5) * 25.0
    x_right = (ml_min + x1 - 0.5) * 25.0
    y_top = (y0 - 0.5) * 25.0
    y_bot = (y1 - 0.5) * 25.0
    extent_um = (x_left, x_right, y_bot, y_top)
    xlim_um = ((ml_min - 1.0) * 25.0, (ml_min + x1 - 1.0) * 25.0)
    ylim_um = ((y1 - 1.0) * 25.0, (y0 + 1.0) * 25.0)
    return img, extent_um, xlim_um, ylim_um
