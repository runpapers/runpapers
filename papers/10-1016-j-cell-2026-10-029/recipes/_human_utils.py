# SPDX-License-Identifier: MIT
"""Shared utilities for human Slide-tags striatum spatial atlas recipes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Color palettes matching the published figures
# ---------------------------------------------------------------------------

ZONE_COLORS: dict[int, str] = {
    1: "#F8766D",
    2: "#B79F00",
    3: "#00BA38",
    4: "#00BFC4",
    5: "#619CFF",
    6: "#F564E3",
}

DIFFUSE_SPN_COLORS: dict[str, str] = {
    "STR D1 Matrix SPN": "#1F4E79",
    "STR D2 Matrix SPN": "#7EB6D9",
    "STR D1D2 eSPN": "#C65911",
    "STR D2 SMYD2-HTR7 SPN": "#E6B800",
}

CLUSTERED_SPN_COLORS: dict[str, str] = {
    "STRd D1 Striosome SPN": "#E41A1C",
    "STRd D2 Striosome SPN": "#FB9A99",
    "D1 KCNJ6": "#6A3D9A",
    "STRv D1 NUDAP eSPN": "#1B7837",
}

COMPARTMENT_COLORS: dict[str, str] = {
    "Matrix": "#4C72B0",
    "Striosome": "#C44E52",
    "D1 NUDAP": "#55A868",
    "D1 KCNJ6": "#EE854A",
}

DONORS_NUMERIC_ORDER: list[str] = [
    "s5", "s12", "s15", "s16", "s17", "s18", "s20", "s21", "s23",
    "s26", "s29", "s31", "s32", "s33", "s34", "s35", "s36", "s37", "s38",
]

# Figure 2C displays the 18 remaining donors (9 top + 9 bottom) with s5 in 2B
DONORS_2C_ORDER: list[str] = [d for d in DONORS_NUMERIC_ORDER if d != "s5"]


def get_expr_cmap() -> mcolors.Colormap:
    """Yellow -> orange -> magenta -> deep indigo colormap for spatial expression."""
    colors = ["#FFE033", "#FCA636", "#E16462", "#B12A90", "#5C01A6", "#1D0066"]
    return mcolors.LinearSegmentedColormap.from_list("striatum_expr", colors, N=256)


def setup_pub_style() -> None:
    """Configure crisp sans-serif publication styling."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def get_data_dir() -> Path:
    env = os.environ.get("RP_DATA_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "runpapers" / "data" / "10-1016-j-cell-2026-10-029"


def get_out_dir(recipe_id: str) -> Path:
    env = os.environ.get("RP_OUT_DIR")
    if env:
        out = Path(env)
    else:
        out = Path(__file__).resolve().parent.parent / "out" / recipe_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_metrics(out_dir: Path, metrics: dict) -> Path:
    p = out_dir / "metrics.json"
    p.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return p


# ---------------------------------------------------------------------------
# Memory-bounded backed="r" AnnData streaming helpers (<= 4 GB RAM safe)
# ---------------------------------------------------------------------------


def stream_h5ad_log1p_genes(
    h5ad_path: Path,
    genes: Iterable[str],
    chunk_size: int = 5000,
    scale_factor: float = 10000.0,
) -> tuple[pd.DataFrame, np.ndarray, list[str], dict[str, np.ndarray]]:
    """Stream selected genes from backed h5ad as log1p(counts / nCount * 1e4).

    Returns ``(obs_df, expr_matrix [n_cells x n_found], found_genes, obsm_dict)``.
    Peak memory is proportional to ``n_cells * len(genes)`` only.
    """
    import anndata as ad
    import scipy.sparse as sp

    adata = ad.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.copy()
    obsm = {k: np.asarray(adata.obsm[k]) for k in adata.obsm.keys()}
    var_names = list(adata.var_names)
    g2i = {g: i for i, g in enumerate(var_names)}
    found_genes = [g for g in genes if g in g2i]
    col_idx = np.array([g2i[g] for g in found_genes], dtype=np.int64)
    n_cells = adata.n_obs

    expr = np.empty((n_cells, len(found_genes)), dtype=np.float32)
    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = adata.X[start:end]
        if sp.issparse(blk):
            blk = blk.tocsr()
            row_sums = np.asarray(blk.sum(axis=1)).ravel().astype(np.float64)
            sub = blk[:, col_idx].toarray().astype(np.float64)
        else:
            blk = np.asarray(blk, dtype=np.float64)
            row_sums = blk.sum(axis=1)
            sub = blk[:, col_idx]
        inv = scale_factor / np.maximum(row_sums[:, None], 1.0)
        expr[start:end] = np.log1p(sub * inv).astype(np.float32)
    adata.file.close()
    return obs, expr, found_genes, obsm


def stream_h5ad_pseudobulk(
    h5ad_path: Path,
    zone_col: str = "D1_Matrix_Zone",
    chunk_size: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream raw counts and per-zone detection fractions per donor x zone.

    Returns ``(pb_counts_df, pb_meta_df, zone_det_df, obs_df)`` where
    ``zone_det_df`` has shape ``(6, n_genes)`` giving fraction of cells with
    count > 0 per zone across all donors.
    """
    import anndata as ad
    import scipy.sparse as sp

    adata = ad.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.copy()
    var_names = np.array(adata.var_names)
    n_cells, n_genes = adata.shape

    zones = obs[zone_col].astype(int).to_numpy()
    donors = obs["donor"].astype(str).to_numpy()
    dz_labels = np.array([f"{d}_Z{z}" for d, z in zip(donors, zones)])
    groups = sorted(np.unique(dz_labels).tolist())
    g2i = {g: i for i, g in enumerate(groups)}
    row_g = np.array([g2i[x] for x in dz_labels], dtype=np.int32)

    pb_counts = np.zeros((len(groups), n_genes), dtype=np.int64)
    zone_pos = np.zeros((6, n_genes), dtype=np.int64)
    zone_tot = np.zeros(6, dtype=np.int64)

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = adata.X[start:end]
        if not sp.issparse(blk):
            blk = sp.csr_matrix(blk)
        else:
            blk = blk.tocsr()
        m = end - start
        rg = row_g[start:end]
        G = sp.csr_matrix(
            (np.ones(m, dtype=np.float64), (rg, np.arange(m))),
            shape=(len(groups), m),
        )
        pb_counts += np.asarray((G @ blk).todense(), dtype=np.int64)

        zb = zones[start:end] - 1
        blk_bin = blk.copy()
        blk_bin.data = np.ones_like(blk_bin.data, dtype=np.float64)
        Z = sp.csr_matrix(
            (np.ones(m, dtype=np.float64), (zb, np.arange(m))),
            shape=(6, m),
        )
        zone_pos += np.asarray((Z @ blk_bin).todense(), dtype=np.int64)
        for z0 in range(6):
            zone_tot[z0] += int(np.sum(zb == z0))

    adata.file.close()
    pb_meta = pd.DataFrame(
        {
            "donor": [g.split("_Z")[0] for g in groups],
            "zone": [int(g.split("_Z")[1]) for g in groups],
        },
        index=groups,
    )
    pb_counts_df = pd.DataFrame(pb_counts, index=groups, columns=var_names)
    zone_det_df = pd.DataFrame(
        zone_pos / np.maximum(zone_tot[:, None], 1),
        index=[1, 2, 3, 4, 5, 6],
        columns=var_names,
    )
    return pb_counts_df, pb_meta, zone_det_df, obs


def _fast_desc_avg_ranks_int(vals: np.ndarray) -> np.ndarray:
    """Exact descending average ranks for positive integer counts (bit-identical to scipy rankdata)."""
    from scipy import stats

    iv = vals.astype(np.int64, copy=False)
    if len(iv) > 0 and np.all(iv == vals):
        vmax = int(iv.max())
        if 0 < vmax <= 4096:
            bc = np.bincount(iv, minlength=vmax + 1)
            gt = np.empty(vmax + 1, dtype=np.float64)
            gt[vmax] = 0.0
            gt[:-1] = np.cumsum(bc[:0:-1])[::-1]
            rk_lut = gt + 0.5 * (bc + 1.0)
            return rk_lut[iv]
    return stats.rankdata(-vals, method="average")


def stream_h5ad_ucell(
    h5ad_path: Path,
    signatures: dict[str, list[str]],
    max_rank: int = 1500,
    chunk_size: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream exact UCell v2.6.2 (Andreatta & Carmona 2021) scores in chunks.

    Matches R ``UCell::u_stat(rank_value, maxRank=max_rank)`` bit-for-bit:
    genes with descending average rank ``> max_rank`` (including unexpressed zeros)
    receive ``max_rank + 1``; if all signature genes have rank ``> max_rank``, score
    is ``0.0``; otherwise ``score = max(0, 1 - (sum(ranks) - r_min) / (n_g * max_rank))``
    where ``r_min = n_g * (n_g + 1) / 2``. Ranks on raw counts are strictly invariant
    to monotone ``log1p(CP10k)`` normalization.
    """
    import anndata as ad
    import scipy.sparse as sp

    adata = ad.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.copy()
    var_names = list(adata.var_names)
    g2i = {g: i for i, g in enumerate(var_names)}
    n_cells, n_genes = adata.shape

    sig_names = list(signatures.keys())
    n_sigs = len(sig_names)
    sig_masks = np.zeros((n_sigs, n_genes), dtype=bool)
    sig_lens = np.zeros(n_sigs, dtype=np.int32)
    for k, sname in enumerate(sig_names):
        idx = [g2i[g] for g in signatures[sname] if g in g2i]
        sig_masks[k, idx] = True
        sig_lens[k] = len(idx)

    scores = np.zeros((n_cells, n_sigs), dtype=np.float64)
    cap_f = float(max_rank)
    cap_out = float(max_rank + 1)

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = adata.X[start:end]
        if not sp.issparse(blk):
            blk = sp.csr_matrix(blk)
        else:
            blk = blk.tocsr()
        indptr, indices, data = blk.indptr, blk.indices, blk.data
        for local_i in range(end - start):
            a0, a1 = indptr[local_i], indptr[local_i + 1]
            cols = indices[a0:a1]
            vals = data[a0:a1]
            if len(vals) == 0:
                continue
            ranks = _fast_desc_avg_ranks_int(vals)
            for k in range(n_sigs):
                n_g = int(sig_lens[k])
                if n_g <= 0:
                    continue
                m = sig_masks[k, cols]
                if not np.any(m):
                    continue
                rk_h = ranks[m]
                sig_rk = rk_h[rk_h <= cap_f]
                n_sig = len(sig_rk)
                if n_sig == 0:
                    continue
                r_sum = float(sig_rk.sum()) + (n_g - n_sig) * cap_out
                r_min = n_g * (n_g + 1) * 0.5
                sc_val = 1.0 - (r_sum - r_min) / (n_g * cap_f)
                scores[start + local_i, k] = sc_val if sc_val > 0.0 else 0.0

    adata.file.close()
    return obs, pd.DataFrame(scores, index=obs.index, columns=sig_names)


# ---------------------------------------------------------------------------
# Spatial alignment & plotting helpers
# ---------------------------------------------------------------------------


def align_donor_d1_axes(
    xy: np.ndarray,
    zones: np.ndarray,
    k_nn: int = 10,
    sd_thresh: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray], float]:
    """Filter spatial outliers (k=10 median NN > mean + 3 SD) and project to (DV, CP).

    DV unit vector runs from Zone 1 centroid to Zone 4 centroid; CP is orthogonal
    with Zone 2 centroid positive. Returns ``(keep_mask, dv, cp, centroids_2d, L)``
    where ``centroids_2d`` are centered at the donor's all-cell mean and normalized
    by overall RMS radius so all 6 zone centroids (including Z1 & Z4) retain natural
    cross-donor positional spread in the aligned common coordinate framework.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(xy)
    dists, _ = tree.query(xy, k=min(k_nn + 1, len(xy)))
    med_d = np.median(dists[:, 1:], axis=1)
    keep = med_d <= (med_d.mean() + sd_thresh * med_d.std(ddof=1))

    xy_k = xy[keep]
    z_k = zones[keep]
    cents = {zv: xy_k[z_k == zv].mean(axis=0) for zv in range(1, 7)}
    v = cents[4] - cents[1]
    L = float(np.linalg.norm(v))
    u_dv = v / L
    u_cp = np.array([-u_dv[1], u_dv[0]])
    if np.dot(cents[2] - cents[1], u_cp) < 0:
        u_cp = -u_cp
    origin = xy_k.mean(axis=0)
    rms_r = float(np.sqrt(np.mean(np.sum((xy_k - origin) ** 2, axis=1))))
    scale = max(rms_r * 2.0, 1e-6)
    dv = ((xy - origin) @ u_dv) / L
    cp = ((xy - origin) @ u_cp) / L
    cent_aligned = {
        zv: np.array([float(np.dot(cents[zv] - origin, u_dv) / scale),
                      float(np.dot(cents[zv] - origin, u_cp) / scale)])
        for zv in range(1, 7)
    }
    return keep, dv, cp, cent_aligned, L


def add_scalebar(
    ax: plt.Axes,
    length_um: float,
    label: str,
    loc: tuple[float, float] = (0.72, 0.04),
    lw: float = 2.0,
    fontsize: float = 8.5,
) -> None:
    """Draw a clean black scalebar in data units anchored near axis fraction ``loc``."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    sx = x0 + loc[0] * (x1 - x0)
    sy = y0 + loc[1] * (y1 - y0)
    ax.plot([sx, sx + length_um], [sy, sy], color="black", lw=lw, solid_capstyle="butt", clip_on=False)
    ax.text(
        sx + 0.5 * length_um,
        sy - 0.025 * (y1 - y0),
        label,
        ha="center",
        va="top",
        fontsize=fontsize,
        color="black",
        clip_on=False,
    )


def add_corner_arrows(
    ax: plt.Axes,
    xlabel: str = "M-L",
    ylabel: str = "D-V",
    origin: tuple[float, float] = (0.02, 0.03),
    length: float = 0.14,
    fontsize: float = 7.5,
) -> None:
    """Draw compact L-shaped orientation arrows in axes coordinates."""
    ox, oy = origin
    ax.annotate(
        "",
        xy=(ox + length, oy),
        xytext=(ox, oy),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=7),
    )
    ax.annotate(
        "",
        xy=(ox, oy + length * 1.15),
        xytext=(ox, oy),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=7),
    )
    ax.text(
        ox + length * 0.5,
        oy - 0.02,
        xlabel,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
    )
    ax.text(
        ox - 0.015,
        oy + length * 0.58,
        ylabel,
        transform=ax.transAxes,
        ha="right",
        va="center",
        rotation=90,
        fontsize=fontsize,
    )


def read_table_s2(data_dir: Path) -> pd.DataFrame:
    """Read Table S2 (199 D1 matrix zonal DE genes) from the cached Excel file."""
    return pd.read_excel(data_dir / "table_s2_d1_matrix_zonal_de_genes.xlsx")
