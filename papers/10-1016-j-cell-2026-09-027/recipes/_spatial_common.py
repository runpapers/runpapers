# MIT License
"""Clean-room shared helpers for human/primate/mouse basal ganglia spatial & cross-species recipes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree


STEREO_MODULE_COLORS: Dict[str, str] = {
    "Caudate": "#00d0ff",
    "Putamen": "#f032e6",
    "NAC": "#5d00ff",
    "NAc_core": "#bfff45",
    "NAc_shell": "#5d00ff",
    "White_matter": "#3cb44b",
    "Ependymal_zone": "#33bfaf",
    "ependymal_zone": "#33bfaf",
    "Gpe": "#0034f2",
    "GPe": "#0034f2",
}

STEREO_DISPLAY_ROTATIONS: Dict[str, float] = {
    "Donor1_AP18": -90.0,
    "Donor4_AP19": -40.0,
    "Donor2_AP21": 10.0,
}

HMBA_CLASS_ORDER_12: List[str] = [
    "CN LGE GABA",
    "OPC-Oligo",
    "CN MGE GABA",
    "Astro-Epen",
    "F M GABA",
    "CN CGE GABA",
    "F M Glut",
    "Vascular",
    "M Dopa",
    "CN GABA-Glut",
    "Cx GABA",
    "Immune",
]

HMBA_CLASS_COLORS_12: Dict[str, str] = {
    "Astro-Epen": "#bfef45",
    "CN CGE GABA": "#dc08f3",
    "CN LGE GABA": "#D55E00",
    "CN MGE GABA": "#56B4E9",
    "Cx GABA": "#02FFE1",
    "F M GABA": "#000075",
    "F M Glut": "#fabed4",
    "Immune": "#1227E1",
    "OPC-Oligo": "#01AC7F",
    "Vascular": "#CC79A7",
    "M Dopa": "#969594",
    "CN GABA-Glut": "#F3CF00",
}

SPN_HOMOLOG_COLORS: Dict[str, str] = {
    "STRd D1 Striosome SPN": "#00f3f7",
    "STRd D1 Matrix SPN": "#3e0aae",
    "STRd D2 Striosome SPN": "#06b374",
    "STRd D2 Matrix SPN": "#8e0537",
}


def read_h5_str(ds: h5py.Dataset) -> np.ndarray:
    arr = ds[:]
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8")
    return np.array([x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr])


def read_h5_cat_or_str(grp: h5py.Group, col: str) -> np.ndarray:
    obj = grp[col]
    if isinstance(obj, h5py.Group) and "categories" in obj:
        cats = read_h5_str(obj["categories"])
        codes = obj["codes"][:]
        out = np.full(len(codes), "", dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        return out
    return read_h5_str(obj)


def rotate_xy(xy: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return np.asarray(xy, dtype=np.float64) @ rot


def extract_binary_contours(
    xy: np.ndarray,
    mask: np.ndarray,
    scale: float = 100.0,
    close_k: int = 30,
    erode_k: int = 5,
    keep_all: bool = False,
    min_area: int = 20,
) -> List[np.ndarray]:
    """Rasterize masked 2D points at `scale`, morphologically close/erode, and return contours in data coords."""
    import cv2

    pts = xy[mask]
    if len(pts) < 10:
        return []
    xmin, ymin = xy[:, 0].min(), xy[:, 1].min()
    xmax, ymax = xy[:, 0].max(), xy[:, 1].max()
    pad = max(close_k, erode_k) + 10
    w = int(np.ceil((xmax - xmin) / scale)) + 2 * pad + 2
    h = int(np.ceil((ymax - ymin) / scale)) + 2 * pad + 2
    grid = np.zeros((h, w), dtype=np.uint8)
    gx = np.floor((pts[:, 0] - xmin) / scale).astype(np.int32) + pad
    gy = np.floor((pts[:, 1] - ymin) / scale).astype(np.int32) + pad
    gx = np.clip(gx, 0, w - 1)
    gy = np.clip(gy, 0, h - 1)
    grid[gy, gx] = 255
    if close_k > 0:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k_close)
    # Remove tiny specks
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    cleaned = np.zeros_like(grid)
    for idx in range(1, num_lbl):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[lbl_img == idx] = 255
    grid = cleaned
    if erode_k > 0:
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
        grid = cv2.erode(grid, k_erode, iterations=1)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    chosen = contours if keep_all else [contours[0]]
    out: List[np.ndarray] = []
    for cnt in chosen:
        if len(cnt) < 5:
            continue
        arr = cnt[:, 0, :].astype(np.float64)
        arr[:, 0] = (arr[:, 0] - pad + 0.5) * scale + xmin
        arr[:, 1] = (arr[:, 1] - pad + 0.5) * scale + ymin
        arr = np.vstack([arr, arr[0]])
        out.append(arr)
    return out


def stream_csr_gene_columns(
    h5_file: h5py.File,
    matrix_path: str,
    col_indices: Sequence[int],
    row_indices: np.ndarray | None = None,
    chunk_rows: int = 100_000,
    dtype=np.float32,
) -> np.ndarray:
    """Stream selected columns from a CSR HDF5 group into a dense (n_sel_rows, len(col_indices)) array."""
    grp = h5_file[matrix_path]
    shape = tuple(int(v) for v in grp.attrs["shape"])
    n_rows = shape[0]
    indptr = grp["indptr"][:]
    col_indices = np.asarray(col_indices, dtype=np.int64)
    col_lookup = np.full(shape[1], -1, dtype=np.int32)
    for j_out, c in enumerate(col_indices):
        col_lookup[c] = j_out

    if row_indices is None:
        out = np.zeros((n_rows, len(col_indices)), dtype=dtype)
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = grp["indices"][p0:p1]
            mapped = col_lookup[idx]
            keep = mapped >= 0
            if not np.any(keep):
                continue
            dat = grp["data"][p0:p1][keep]
            # Find row for each kept entry
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_chunk = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)[keep]
            np.add.at(out, (rows_chunk, mapped[keep]), dat.astype(dtype))
        return out

    row_indices = np.asarray(row_indices, dtype=np.int64)
    row_map = np.full(n_rows, -1, dtype=np.int32)
    row_map[row_indices] = np.arange(len(row_indices), dtype=np.int32)
    out = np.zeros((len(row_indices), len(col_indices)), dtype=dtype)
    r_min, r_max = int(row_indices.min()), int(row_indices.max()) + 1
    for r0 in range(r_min, r_max, chunk_rows):
        r1 = min(r0 + chunk_rows, r_max)
        sub_map = row_map[r0:r1]
        if not np.any(sub_map >= 0):
            continue
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p0 == p1:
            continue
        idx = grp["indices"][p0:p1]
        mapped_col = col_lookup[idx]
        keep_col = mapped_col >= 0
        if not np.any(keep_col):
            continue
        counts = np.diff(indptr[r0 : r1 + 1])
        rows_chunk = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
        mapped_row = row_map[rows_chunk]
        keep = keep_col & (mapped_row >= 0)
        if not np.any(keep):
            continue
        dat = grp["data"][p0:p1][keep]
        np.add.at(out, (mapped_row[keep], mapped_col[keep]), dat.astype(dtype))
    return out


def stereoseq_normalize_rows(
    h5_file: h5py.File,
    col_indices: Sequence[int],
    row_indices: np.ndarray | None = None,
    layer: str = "layers/raw_count",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Stereo-seq normalize_total(median) + log1p for selected columns using exact full-row totals."""
    grp = h5_file[layer]
    indptr = grp["indptr"][:]
    n_rows = len(indptr) - 1
    # Exact row sums over all 72,143 vars (chunked)
    row_sums = np.zeros(n_rows, dtype=np.float64)
    for r0 in range(0, n_rows, 150_000):
        r1 = min(r0 + 150_000, n_rows)
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p0 == p1:
            continue
        dat = grp["data"][p0:p1]
        local_ptr = indptr[r0 : r1 + 1] - p0
        # reduceat on non-empty rows
        lens = np.diff(local_ptr)
        nz = lens > 0
        if np.any(nz):
            starts = local_ptr[:-1][nz]
            # Compute via prefix sums for safety
            cs = np.empty(len(dat) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(dat, dtype=np.float64, out=cs[1:])
            row_sums[r0:r1] = cs[local_ptr[1:]] - cs[local_ptr[:-1]]
    pos_sums = row_sums[row_sums > 0]
    med_sum = float(np.median(pos_sums)) if len(pos_sums) else 1.0
    mat = stream_csr_gene_columns(h5_file, layer, col_indices, row_indices=row_indices, dtype=np.float64)
    rs = row_sums if row_indices is None else row_sums[row_indices]
    scale = np.where(rs > 0, med_sum / rs, 0.0)
    mat *= scale[:, None]
    np.log1p(mat, out=mat)
    return mat, row_sums


def gaussian_spatial_smooth(
    xy: np.ndarray,
    values: np.ndarray,
    radius: float = 500.0,
    sigma: float = 200.0,
) -> np.ndarray:
    """Row-normalized Gaussian kernel spatial smoothing (matches Stereo-seq author protocol)."""
    from sklearn.neighbors import radius_neighbors_graph

    adj = radius_neighbors_graph(xy, radius=radius, mode="distance", include_self=True, n_jobs=1)
    adj = adj.tocsr()
    # Apply exp(-0.5 * (d / sigma)^2) to nonzeros (plus diagonal self-weight = 1.0)
    adj.data = np.exp(-0.5 * (adj.data / sigma) ** 2)
    adj.setdiag(1.0)
    row_sum = np.asarray(adj.sum(axis=1)).ravel()
    inv_row = np.where(row_sum > 0, 1.0 / row_sum, 0.0)
    w_mat = sp.diags(inv_row) @ adj
    return w_mat @ values


def subcluster_chip5_nac(h5_path: Path, seed: int = 42) -> np.ndarray:
    """Split Donor4 AP19 (Dryad Donor3_AP19) NAC cells into NAc_core vs NAc_shell via spatial marker clustering."""
    core_markers = ["DNAJB1", "HSPA6", "HSPA1A", "HSPA1B", "HSPH1", "EGR1", "FOS", "JUN"]
    shell_markers = ["SCG2", "CALY", "TAC1", "PDYN", "NNAT", "PPP1R1B", "PENK", "ZNF385B"]
    all_m = core_markers + shell_markers

    with h5py.File(h5_path, "r") as f:
        mods = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        var_genes = read_h5_cat_or_str(f["var"], "Gene")
        nac_idx = np.where(mods == "NAC")[0]

        # Collect columns for marker genes
        gene_to_cols: Dict[str, List[int]] = {}
        for g in all_m:
            cols = np.where(var_genes == g)[0].tolist()
            if cols:
                gene_to_cols[g] = cols
        flat_cols = sorted({c for cs in gene_to_cols.values() for c in cs})
        col_pos = {c: i for i, c in enumerate(flat_cols)}

        # Subsample every 5th NAC cell deterministically (matches author downsample_factor=5)
        sub_idx = nac_idx[::5]
        mat, _ = stereoseq_normalize_rows(f, flat_cols, row_indices=sub_idx)

    # Aggregate isoforms per marker gene
    g_mat = np.zeros((len(sub_idx), len(all_m)), dtype=np.float64)
    for gi, g in enumerate(all_m):
        if g in gene_to_cols:
            idx_local = [col_pos[c] for c in gene_to_cols[g]]
            g_mat[:, gi] = mat[:, idx_local].sum(axis=1)

    # Spatially smooth over NAC subsampled cells with wide kernel (d=900, w=500 per AP19a notebook)
    sub_xy = xy[sub_idx]
    sm = gaussian_spatial_smooth(sub_xy, g_mat, radius=900.0, sigma=500.0)
    # Z-score each marker across NAC cells
    mu = sm.mean(axis=0, keepdims=True)
    sd = np.where(sm.std(axis=0, keepdims=True) > 1e-8, sm.std(axis=0, keepdims=True), 1.0)
    z = (sm - mu) / sd
    core_score = z[:, : len(core_markers)].mean(axis=1)
    shell_score = z[:, len(core_markers) :].mean(axis=1)
    diff = core_score - shell_score

    # Smooth score spatially once more and split into two spatial domains via 2-means on (core_score, shell_score, z)
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=20, random_state=seed)
    cl = km.fit_predict(z)
    # Identify which cluster has higher core_score - shell_score (DNAJB1/HSPA6 vs SCG2/CALY)
    m0 = diff[cl == 0].mean()
    m1 = diff[cl == 1].mean()
    core_cl = 0 if m0 > m1 else 1
    sub_labels = np.where(cl == core_cl, "NAc_core", "NAc_shell")

    # Transfer to all NAC cells via nearest neighbor in spatial coords
    tree = cKDTree(sub_xy)
    _, nn = tree.query(xy[nac_idx], k=1)
    out = mods.copy()
    out[nac_idx] = sub_labels[nn]
    return out


def compute_stereoseq_section_dlvm(
    h5_path: Path,
    rotate_deg: float,
    axis_col: int,
    bin_width: float = 150.0,
    subsample_n: int = 300_000,
    seed: int = 42,
) -> pd.Series:
    """Compute per-gene DL-VM Pearson r for one Stereo-seq section (eroded GM mask, Gaussian smooth, binned Z-score)."""
    import cv2
    from sklearn.neighbors import radius_neighbors_graph

    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        mods = read_h5_cat_or_str(f["obs"], "SpatialModule_annotation")
        xy = f["obsm"]["spatial"][:].astype(np.float64)
        var_genes = read_h5_cat_or_str(f["var"], "Gene")
        n_obs, n_vars = int(f["layers/raw_count"].attrs["shape"][0]), int(f["layers/raw_count"].attrs["shape"][1])

        # Eroded gray-matter mask (Putamen + Caudate + NAC)
        gm_mask = np.isin(mods, ["Putamen", "Caudate", "NAC"])
        contours = extract_binary_contours(xy, gm_mask, scale=100.0, close_k=20, erode_k=40, keep_all=False)
        if contours:
            poly = contours[0].astype(np.float32)
            # Vectorized point-in-polygon via rasterized eroded mask (exact & fast)
            xmin, ymin = xy[:, 0].min(), xy[:, 1].min()
            xmax, ymax = xy[:, 0].max(), xy[:, 1].max()
            pad = 50
            w = int(np.ceil((xmax - xmin) / 100.0)) + 2 * pad + 2
            h = int(np.ceil((ymax - ymin) / 100.0)) + 2 * pad + 2
            poly_px = np.column_stack([
                np.round((poly[:, 0] - xmin) / 100.0) + pad,
                np.round((poly[:, 1] - ymin) / 100.0) + pad,
            ]).astype(np.int32)
            mask_img = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask_img, [poly_px], 255)
            gx = np.clip(np.floor((xy[:, 0] - xmin) / 100.0).astype(np.int32) + pad, 0, w - 1)
            gy = np.clip(np.floor((xy[:, 1] - ymin) / 100.0).astype(np.int32) + pad, 0, h - 1)
            eroded_gm = gm_mask & (mask_img[gy, gx] > 0)
        else:
            eroded_gm = gm_mask

        # Deterministic subsample of 300k cells across the section (matches author protocol)
        if n_obs > subsample_n:
            sel = np.sort(rng.choice(n_obs, size=subsample_n, replace=False))
        else:
            sel = np.arange(n_obs, dtype=np.int64)

        sel_gm_mask = eroded_gm[sel]
        sel_xy = xy[sel]

        # Build sparse CSR for selected rows normalized by median total count + log1p
        grp = f["layers/raw_count"]
        indptr = grp["indptr"][:]
        # Exact row sums for selected rows
        sel_set = np.zeros(n_obs, dtype=bool)
        sel_set[sel] = True
        row_sums = np.zeros(n_obs, dtype=np.float64)
        for r0 in range(0, n_obs, 150_000):
            r1 = min(r0 + 150_000, n_obs)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            dat = grp["data"][p0:p1]
            lp = indptr[r0 : r1 + 1] - p0
            cs = np.empty(len(dat) + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(dat, dtype=np.float64, out=cs[1:])
            row_sums[r0:r1] = cs[lp[1:]] - cs[lp[:-1]]
        med_sum = float(np.median(row_sums[row_sums > 0]))

        # Assemble CSR for `sel` rows directly
        sub_counts = np.diff(indptr)[sel]
        new_indptr = np.empty(len(sel) + 1, dtype=np.int64)
        new_indptr[0] = 0
        np.cumsum(sub_counts, out=new_indptr[1:])
        total_nnz = int(new_indptr[-1])
        new_indices = np.empty(total_nnz, dtype=np.int32)
        new_data = np.empty(total_nnz, dtype=np.float32)

        # Stream in row chunks to extract `sel`
        pos_out = 0
        sel_pos = 0
        for r0 in range(0, n_obs, 100_000):
            r1 = min(r0 + 100_000, n_obs)
            # Find sel entries in [r0, r1)
            s0 = sel_pos
            while sel_pos < len(sel) and sel[sel_pos] < r1:
                sel_pos += 1
            if s0 == sel_pos:
                continue
            chunk_sel = sel[s0:sel_pos]
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            c_idx = grp["indices"][p0:p1]
            c_dat = grp["data"][p0:p1]
            for r in chunk_sel:
                a = int(indptr[r]) - p0
                b = int(indptr[r + 1]) - p0
                n_e = b - a
                if n_e > 0:
                    new_indices[pos_out : pos_out + n_e] = c_idx[a:b]
                    rs = row_sums[r]
                    sc_val = (med_sum / rs) if rs > 0 else 0.0
                    new_data[pos_out : pos_out + n_e] = np.log1p(c_dat[a:b].astype(np.float64) * sc_val).astype(np.float32)
                    pos_out += n_e
        X_sel = sp.csr_matrix((new_data, new_indices, new_indptr), shape=(len(sel), n_vars))

    # Build Gaussian spatial smoothing weights ONLY for rows in eroded GM (target rows = gm, source cols = all sel)
    gm_local_idx = np.where(sel_gm_mask)[0]
    adj_all = radius_neighbors_graph(sel_xy, radius=500.0, mode="distance", include_self=True, n_jobs=1).tocsr()
    adj_gm = adj_all[gm_local_idx, :].tocsr()
    adj_gm.data = np.exp(-0.5 * (adj_gm.data / 200.0) ** 2)
    # Ensure self-weight is 1.0
    adj_gm = adj_gm + sp.csr_matrix(
        (np.ones(len(gm_local_idx), dtype=np.float64), (np.arange(len(gm_local_idx)), gm_local_idx)),
        shape=adj_gm.shape,
    )
    # Remove double-counting of diagonal (since include_self=True put 0->exp(0)=1 already)
    # Actually exp(-0.5*(0/200)^2)=1.0 was ALREADY placed by include_self=True! So undo the extra +1:
    adj_gm = adj_all[gm_local_idx, :].tocsr()
    adj_gm.data = np.exp(-0.5 * (adj_gm.data / 200.0) ** 2)
    rsum = np.asarray(adj_gm.sum(axis=1)).ravel()
    w_gm = sp.diags(np.where(rsum > 0, 1.0 / rsum, 0.0)) @ adj_gm

    # Rotate GM coordinates and digitize into bins of width `bin_width`
    gm_rot = rotate_xy(sel_xy[gm_local_idx], rotate_deg)
    coord = gm_rot[:, axis_col]
    c_min, c_max = float(coord.min()), float(coord.max())
    edges = np.arange(c_min, c_max + bin_width, bin_width)
    bins = np.digitize(coord, edges) - 1
    uniq_bins, inv_bins = np.unique(bins, return_inverse=True)
    n_bins = len(uniq_bins)

    # Bin aggregation matrix B: (n_bins, n_gm_cells), each row averages cells in that bin
    bin_counts = np.bincount(inv_bins, minlength=n_bins).astype(np.float64)
    B = sp.csr_matrix(
        (1.0 / bin_counts[inv_bins], (inv_bins, np.arange(len(gm_local_idx)))),
        shape=(n_bins, len(gm_local_idx)),
    )
    # Key algebraic speedup: (B @ w_gm) @ X_sel is (n_bins x n_sel) @ (n_sel x n_vars) -> tiny dense (n_bins x 72,143)!
    BW = B @ w_gm
    binned = BW @ X_sel
    if sp.issparse(binned):
        binned = binned.toarray()
    binned = np.asarray(binned, dtype=np.float64)

    # Average duplicate var['Gene'] isoforms (matches author groupby('Gene').mean())
    uniq_genes, inv_g = np.unique(var_genes, return_inverse=True)
    g_counts = np.bincount(inv_g).astype(np.float64)
    G_agg = sp.csr_matrix(
        (1.0 / g_counts[inv_g], (np.arange(n_vars), inv_g)),
        shape=(n_vars, len(uniq_genes)),
    )
    binned_g = binned @ G_agg  # (n_bins, n_uniq_genes)

    # Z-score across bins & compute Pearson r with bin index 0..n_bins-1
    mu = binned_g.mean(axis=0)
    sd = binned_g.std(axis=0, ddof=1)
    valid = sd > 1e-12
    x_idx = np.arange(n_bins, dtype=np.float64)
    x_z = (x_idx - x_idx.mean()) / x_idx.std(ddof=0)
    z_g = np.zeros_like(binned_g)
    z_g[:, valid] = (binned_g[:, valid] - mu[valid]) / binned_g[:, valid].std(axis=0, ddof=0)
    r_vals = np.full(len(uniq_genes), np.nan, dtype=np.float64)
    r_vals[valid] = (x_z[:, None] * z_g[:, valid]).mean(axis=0)
    ser = pd.Series(r_vals, index=uniq_genes).dropna()
    return ser


def compute_human_dlvm_table(data_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Compute 3-section Human Stereo-seq DL-VM Pearson r table (chip34, chip5, chip11)."""
    specs = [
        ("chip34", data_dir / "Donor1_AP18_Stereoseq_adata.h5ad", -45.0, 0),
        ("chip5", data_dir / "Donor3_AP19_Stereoseq_adata.h5ad", 5.0, 0),
        ("chip11", data_dir / "Donor2_AP21_Stereoseq_adata.h5ad", -5.0, 1),
    ]
    series_map = {}
    for key, path, deg, ax_col in specs:
        series_map[key] = compute_stereoseq_section_dlvm(path, rotate_deg=deg, axis_col=ax_col, seed=seed)
    df = pd.DataFrame(series_map).dropna()
    vals = df[["chip34", "chip5", "chip11"]].values
    df["mean_r"] = vals.mean(axis=1)
    df["std_r"] = vals.std(axis=1, ddof=0)
    df = df.sort_values("mean_r", ascending=True)
    return df


def compute_hmba_human_class_fractions(
    data_dir: Path,
    genes: Sequence[str],
    class_order: Sequence[str] = HMBA_CLASS_ORDER_12,
    mode: str = "nz_share",
) -> pd.DataFrame:
    """Stream HMBA Human snRNA-seq h5ad and compute per-Class expression share ('nz_share' or 'expr_share')."""
    c2c = pd.read_csv(data_dir / "hmba_cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    c2t = pd.read_csv(
        data_dir / "hmba_cluster_to_cluster_annotation_membership.csv",
        usecols=["cluster_alias", "cluster_annotation_term_set_name", "cluster_annotation_term_name"],
    )
    cl_to_class = (
        c2t[c2t["cluster_annotation_term_set_name"] == "Class"]
        .drop_duplicates("cluster_alias")
        .set_index("cluster_alias")["cluster_annotation_term_name"]
    )
    c2c["Class"] = c2c["cluster_alias"].map(cl_to_class)
    cell_to_class = c2c.dropna(subset=["Class"]).set_index("cell_label")["Class"]

    with h5py.File(data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad", "r") as f:
        obs_cells = read_h5_str(f["obs"]["cell_label"])
        var_syms = read_h5_cat_or_str(f["var"], "gene_symbol")
        sym_to_col = {}
        for i, s in enumerate(var_syms):
            if s not in sym_to_col:
                sym_to_col[s] = i

        valid_genes = [g for g in genes if g in sym_to_col]
        col_idx = [sym_to_col[g] for g in valid_genes]

        obs_class = pd.Series(obs_cells).map(cell_to_class).fillna("").values
        class_to_id = {c: i for i, c in enumerate(class_order)}
        row_cls = np.array([class_to_id.get(c, -1) for c in obs_class], dtype=np.int32)

        grp = f["X"]
        shape = tuple(int(v) for v in grp.attrs["shape"])
        n_rows = shape[0]
        indptr = grp["indptr"][:]
        col_lookup = np.full(shape[1], -1, dtype=np.int32)
        for j, c in enumerate(col_idx):
            col_lookup[c] = j

        acc = np.zeros((len(class_order), len(valid_genes)), dtype=np.float64)
        for r0 in range(0, n_rows, 150_000):
            r1 = min(r0 + 150_000, n_rows)
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = grp["indices"][p0:p1]
            mc = col_lookup[idx]
            keep = mc >= 0
            if not np.any(keep):
                continue
            dat = grp["data"][p0:p1][keep]
            pos = dat > 0
            if not np.any(pos):
                continue
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_chunk = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)[keep][pos]
            rc = row_cls[rows_chunk]
            gc = mc[keep][pos]
            ok = rc >= 0
            if mode == "expr_share":
                vals = np.expm1(dat[pos][ok].astype(np.float64) * np.log(2.0))
                np.add.at(acc, (rc[ok], gc[ok]), vals)
            else:
                np.add.at(acc, (rc[ok], gc[ok]), 1.0)

    col_sums = acc.sum(axis=0, keepdims=True)
    shares = np.where(col_sums > 0, acc / np.where(col_sums > 0, col_sums, 1.0), 0.0)
    return pd.DataFrame(shares, index=list(class_order), columns=valid_genes)


def save_metrics(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = dict(payload)

    def _flatten(prefix: str, obj: dict) -> None:
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                _flatten(key, v)
            elif key not in merged:
                merged[key] = v

    for k, v in payload.items():
        if isinstance(v, dict):
            _flatten(str(k), v)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2, sort_keys=True)
