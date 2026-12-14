# SPDX-License-Identifier: MIT
"""
Shared offline helper utilities for Supplemental Figure S3 (Figures S3A-S3H) of
Cohen et al., Cell 189(19), 6189-6207 (2026), DOI 10.1016/j.cell.2026.06.027.

All routines run 100% offline from files inside $RP_DATA_DIR with pure-Python +
NumPy/SciPy/h5py/pyarrow/igraph/leidenalg/Pillow/Matplotlib dependencies.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.interpolate import RBFInterpolator

ANTERIOR_AP_25 = 166
ANTERIOR_AP_200 = 21  # 166 * 25 / 200 = 20.75 -> AP_200 = 21 (200-um grid: 67x41x58)
BG_DARK = "#19120b"

# Exact printed order of all 72 gene pairs (9 rows x 8 cols) in Figure S3G
# (68 unique genes; Cd24a, Stard8, Sv2c, and Elfn1 appear twice in the printed figure).
S3G_PRINTED_ORDER: list[tuple[str, float]] = [
    # Row 1
    ("Krt80", 0.96), ("Rasgrp2", 0.95), ("Thbs4", 0.94), ("Reln", 0.91),
    ("Fxyd7", 0.91), ("Fxyd6", 0.90), ("Cux2", 0.90), ("Tmem163", 0.90),
    # Row 2
    ("Sema3e", 0.88), ("Cdhr1", 0.86), ("Rarres2", 0.86), ("Fbxo34", 0.85),
    ("Tmem196", 0.85), ("Tnnc1", 0.84), ("Coch", 0.84), ("Nts", 0.84),
    # Row 3
    ("Ntng2", 0.84), ("Fam163b", 0.83), ("Cd24a", 0.81), ("Gfap", 0.81),
    ("Tesc", 0.81), ("Cd24a", 0.81), ("Cldn11", 0.81), ("Cbln4", 0.80),
    # Row 4
    ("Gfpt2", 0.79), ("Rprm", 0.78), ("Col5a1", 0.77), ("Epha10", 0.76),
    ("Camk1g", 0.76), ("Rxfp1", 0.75), ("Mme", 0.75), ("Ddit4l", 0.74),
    # Row 5
    ("Parm1", 0.74), ("Adamts4", 0.74), ("Pdzrn3", 0.73), ("Ric8b", 0.73),
    ("Cntnap1", 0.72), ("Rbp4", 0.71), ("Igfn1", 0.71), ("Sstr4", 0.70),
    # Row 6
    ("Frzb", 0.69), ("Tshz1", 0.69), ("A830036E02Rik", 0.69), ("Homer2", 0.69),
    ("Kctd8", 0.67), ("Lgi2", 0.67), ("Tox3", 0.66), ("Slit3", 0.64),
    # Row 7
    ("Phactr2", 0.59), ("Rasl10a", 0.59), ("Stard8", 0.58), ("Mapk12", 0.58),
    ("Sv2c", 0.58), ("Synpo2", 0.58), ("Stard8", 0.58), ("Sv2c", 0.58),
    # Row 8
    ("Slc26a10", 0.56), ("Zic1", 0.55), ("Nwd2", 0.54), ("Chrm2", 0.53),
    ("Rfx3", 0.52), ("Ngb", 0.52), ("Ankrd34b", 0.51), ("Gfra1", 0.51),
    # Row 9
    ("Igsf11", 0.48), ("Sun2", 0.46), ("Lamc2", 0.44), ("Elfn1", 0.43),
    ("Elfn1", 0.43), ("Npy1r", 0.35), ("Ankrd6", 0.24), ("Cpne8", 0.25),
]

S3H_GENES: list[str] = [
    "Fxyd7", "Rarres2", "Cd24a", "Nts", "Col5a1", "Ric8b",
    "Stard8", "Gfra1", "Tshz1", "Igsf11", "Tox3", "Cntnap1",
]


def get_io_dirs() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir, seed


def write_metrics(out_dir: Path, payload: dict[str, Any]) -> None:
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def _read_nrrd_raw(path: Path, expected_dtype: str) -> np.ndarray:
    """Pure-Python + gzip + NumPy reader for gzip-compressed Allen CCFv3 NRRD volumes."""
    raw = path.read_bytes()
    sep = raw.find(b"\n\n")
    if sep < 0:
        sep = raw.find(b"\r\n\r\n")
        body_off = sep + 4
    else:
        body_off = sep + 2
    hdr_txt = raw[:sep].decode("ascii")
    sizes = None
    encoding = "raw"
    for line in hdr_txt.splitlines():
        if line.startswith("sizes:"):
            sizes = tuple(int(x) for x in line.split(":", 1)[1].split())
        elif line.startswith("encoding:"):
            encoding = line.split(":", 1)[1].strip().lower()
    body = raw[body_off:]
    if encoding in ("gzip", "gz"):
        body = gzip.decompress(body)
    assert sizes is not None, f"NRRD sizes header missing in {path}"
    return np.frombuffer(body, dtype=expected_dtype).reshape(sizes, order="F")


def read_nrrd_uint32(path: Path) -> np.ndarray:
    return _read_nrrd_raw(path, "<u4")


def read_nrrd_float32(path: Path) -> np.ndarray:
    return _read_nrrd_raw(path, "<f4")


def load_structure_graph(sg_path: Path) -> tuple[dict[int, dict[str, Any]], np.ndarray]:
    """Return (nodes_by_id, sorted_ids_1based) from Allen CCFv3 structure_graph_1.json."""
    with open(sg_path, encoding="utf-8") as fh:
        sg = json.load(fh)
    nodes: dict[int, dict[str, Any]] = {}
    all_ids: list[int] = []

    def walk(node: dict[str, Any], path: list[str], id_path: list[int]) -> None:
        nid = int(node["id"])
        all_ids.append(nid)
        nodes[nid] = {
            "id": nid,
            "acronym": node["acronym"],
            "name": node["name"],
            "st_level": node.get("st_level"),
            "path": path + [node["acronym"]],
            "id_path": id_path + [nid],
        }
        for ch in node.get("children", []):
            walk(ch, path + [node["acronym"]], id_path + [nid])

    for root in sg["msg"]:
        walk(root, [], [])
    sorted_1based = np.array([0] + sorted(all_ids), dtype=np.int64)
    return nodes, sorted_1based


def build_s3_ccf_masks(
    annot_vol: np.ndarray,
    nodes: dict[int, dict[str, Any]],
    ap_idx: int = ANTERIOR_AP_25,
    ml_min: int = 228,
) -> dict[str, np.ndarray]:
    """
    Build boolean right-hemisphere masks for CTX (cerebral cortex), STR (dorsal+ventral
    striatum + SI/PALv), and fiber tracts on Allen CCFv3 slice ap_idx.
    """
    sl = annot_vol[ap_idx, :, ml_min:]

    def ids_under(anc: set[str]) -> list[int]:
        return [nid for nid, v in nodes.items() if any(a in anc for a in v["path"])]

    ctx_ids = ids_under({"CTX"})
    str_ids = list(set(ids_under({"STRd", "STRv", "PALv"})) | {803})
    fib_ids = ids_under({"fiber tracts"})
    vs_ids = ids_under({"VS"})

    return {
        "slice": sl,
        "ctx": np.isin(sl, ctx_ids),
        "str": np.isin(sl, str_ids),
        "fiber": np.isin(sl, fib_ids),
        "vs": np.isin(sl, vs_ids),
        "tissue": sl > 0,
    }


def build_ccf_coarse_slice(
    vol: np.ndarray,
    nodes: dict[int, dict[str, Any]],
    ap_idx: int = ANTERIOR_AP_25,
) -> np.ndarray:
    """Coarse st_level<=5 + VS + fiber tracts CCF region slice (for S3H gray outlines)."""
    sl = vol[ap_idx]
    uniq = set(np.unique(sl).tolist())
    lut: dict[int, int] = {0: 0}
    for vid in uniq:
        if vid == 0:
            continue
        v = nodes.get(vid)
        if not v:
            lut[vid] = 0
            continue
        if "VS" in v["path"]:
            lut[vid] = vid
            continue
        if "aco" in v["path"]:
            lut[vid] = 900
            continue
        if "fiber tracts" in v["path"]:
            lut[vid] = 1009
            continue
        assigned = v["id_path"][0]
        for aid in v["id_path"]:
            lv = nodes[aid].get("st_level")
            if lv is not None and lv <= 5:
                assigned = aid
        lut[vid] = assigned
    keys = np.array(sorted(lut.keys()), dtype=np.uint32)
    vals = np.array([lut[int(k)] for k in keys], dtype=np.uint32)
    return vals[np.searchsorted(keys, sl)]


def draw_ccf_contours(
    ax,
    reg_slice: np.ndarray,
    color: str = "#111111",
    lw: float = 0.6,
    smooth_sigma: float = 0.55,
    ml_min: int = 224,
    zorder: int = 10,
) -> None:
    """Draw smooth anti-aliased region contours on right hemisphere (25-um voxel coords)."""
    sub = reg_slice[:, ml_min:]
    xs = np.arange(ml_min, reg_slice.shape[1], dtype=float)
    ys = np.arange(reg_slice.shape[0], dtype=float)
    for rid in np.unique(sub):
        if rid == 0:
            continue
        mask = (sub == rid).astype(float)
        if mask.sum() < 4:
            continue
        sm = gaussian_filter(mask, sigma=smooth_sigma)
        ax.contour(xs, ys, sm, levels=[0.5], colors=[color], linewidths=lw, zorder=zorder)


def _read_h5_str(ds) -> np.ndarray:
    vals = ds[:]
    return np.array([v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in vals])


def _read_h5_obs_str(obs_grp: h5py.Group, key: str) -> np.ndarray:
    obj = obs_grp[key]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        return _read_h5_str(obj["categories"])[obj["codes"][:]]
    return _read_h5_str(obj)


def load_anterior_sample_cells_raw(
    h5_path: Path,
    sample_id: str = "2",
) -> dict[str, Any]:
    """
    Load raw counts X and spatial metadata for one anterior WT slice directly from
    cellxgene_WT_labels.h5ad via h5py (streaming only the selected sample's rows).
    """
    with h5py.File(h5_path, "r") as f:
        obs = f["obs"]
        sample = _read_h5_obs_str(obs, "sample")
        mask = sample == sample_id
        idx = np.where(mask)[0]
        cell_label = _read_h5_obs_str(obs, "cell_label")[idx]
        gx = obs["global_x"][:][idx].astype(np.float64)
        gy = obs["global_y"][:][idx].astype(np.float64)
        ccf_y = obs["ccf_y"][:][idx].astype(np.float64)
        ccf_z = obs["ccf_z"][:][idx].astype(np.float64)
        annot = obs["annot"][:][idx].astype(np.int64)
        genes = _read_h5_str(f["var/_index"])

        # Slice contiguous rows of raw counts X
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        assert np.array_equal(idx, np.arange(i0, i1)), "Expected contiguous sample rows"
        indptr = f["X/indptr"][i0 : i1 + 1]
        p0, p1 = int(indptr[0]), int(indptr[-1])
        data = f["X/data"][p0:p1].astype(np.float32)
        indices = f["X/indices"][p0:p1]
        X_raw = sparse.csr_matrix((data, indices, indptr - p0), shape=(len(idx), len(genes)))

    return {
        "X_raw": X_raw,
        "genes": genes,
        "global_x": gx,
        "global_y": gy,
        "ccf_y": ccf_y,
        "ccf_z": ccf_z,
        "annot": annot,
        "cell_label": cell_label,
    }


def cluster_anterior_de_novo_leiden(
    X_raw: sparse.csr_matrix,
    genes: np.ndarray,
    resolution: float = 0.25,
    n_hvgs: int = 2500,
    n_pcs: int = 30,
    k_neighbors: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """
    De novo low-resolution Leiden clustering (~8-10 clusters per STAR Methods p. e6)
    computed strictly from raw counts:
      1. Library-size normalize to 10,000 + log1p
      2. Top-variance HVGs -> z-score (clip [-10, 10]) -> 30 PCs (TruncatedSVD)
      3. kNN graph (k=25) -> Leiden RBConfiguration (resolution=0.25)
      4. Unsupervised marker-gene scoring to identify CTX, STR, and fiber clusters
         (never touching obs['cell_label']).
    """
    from scipy.spatial import cKDTree
    from sklearn.decomposition import TruncatedSVD
    from sklearn.utils.extmath import svd_flip
    import igraph as ig
    import leidenalg
    import threadpoolctl

    with threadpoolctl.threadpool_limits(limits=1):
        # 1. Normalize raw counts -> log1p(1e4 * X / row_sum) in float64
        row_sums = np.asarray(X_raw.sum(axis=1)).ravel().astype(np.float64)
        row_sums = np.maximum(row_sums, 1.0)
        scale = 1e4 / row_sums
        X_log = X_raw.astype(np.float64).copy()
        X_log.data = np.log1p(X_log.data * np.repeat(scale, np.diff(X_log.indptr)))

        # 2. Top variable genes + z-score + PCA in float64 (deterministic sign flip)
        mu = np.asarray(X_log.mean(axis=0)).ravel().astype(np.float64)
        sq = np.asarray(X_log.power(2).mean(axis=0)).ravel().astype(np.float64)
        var = np.maximum(sq - mu * mu, 0.0)
        top_idx = np.argsort(-var, kind="mergesort")[:n_hvgs]

        X_sub = X_log[:, top_idx].toarray().astype(np.float64)
        X_sub -= X_sub.mean(axis=0, keepdims=True)
        sd = X_sub.std(axis=0, keepdims=True)
        sd[sd < 1e-6] = 1.0
        X_sub /= sd
        np.clip(X_sub, -10.0, 10.0, out=X_sub)

        svd = TruncatedSVD(n_components=n_pcs, random_state=seed)
        U = svd.fit_transform(X_sub)
        U, _ = svd_flip(U, svd.components_)
        pcs = np.ascontiguousarray(U, dtype=np.float64)

        # 3. Deterministic single-threaded kNN graph (sorted undirected edges) + Leiden
        _, nbrs = cKDTree(pcs).query(pcs, k=k_neighbors, workers=1)
        n_c = len(pcs)
        edges = sorted(
            {
                (min(int(u), int(v)), max(int(u), int(v)))
                for u in range(n_c)
                for v in nbrs[u, 1:]
                if int(u) != int(v)
            }
        )
        g = ig.Graph(n=n_c, edges=edges, directed=False)

        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            seed=seed,
        )
    mem = np.asarray(part.membership, dtype=np.int32)
    n_clusters = int(mem.max()) + 1

    # 4. Unsupervised marker-gene identification of CTX, STR, fiber clusters
    gene_to_idx = {str(gname): i for i, gname in enumerate(genes)}
    marker_sets = {
        "ctx": ["Slc17a7", "Satb2", "Cux2", "Rorb", "Fezf2", "Foxp2"],
        "str": ["Drd1", "Drd2", "Ppp1r1b", "Gpr88", "Pde10a", "Penk"],
        "fiber": ["Mbp", "Plp1", "Mobp", "Mog", "Cldn11", "Mag"],
    }
    region_cluster: dict[str, int] = {}
    used: set[int] = set()
    for reg, mlist in marker_sets.items():
        cols_m = [gene_to_idx[m] for m in mlist if m in gene_to_idx]
        scores = []
        for c in range(n_clusters):
            if c in used:
                continue
            mc = mem == c
            val = float(X_log[mc][:, cols_m].mean())
            scores.append((val, c))
        scores.sort(reverse=True)
        best_c = scores[0][1]
        region_cluster[reg] = int(best_c)
        used.add(best_c)

    return {
        "membership": mem,
        "n_clusters": n_clusters,
        "ctx_cluster": region_cluster["ctx"],
        "str_cluster": region_cluster["str"],
        "fiber_cluster": region_cluster["fiber"],
    }


def render_polyt_proxy_microscope(
    parquet_path: Path,
    sample_id: int = 2,
    bin_um: float = 25.0,
    pad_um: float = 150.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Build the Fixed Channel-1 (polyT proxy) image in microscope display coordinates
    u = -global_y (horizontal, medial left -> lateral right) and
    v = +global_x (vertical, dorsal top -> ventral bottom) at bin_um resolution
    by streaming total raw decoded RNA barcode counts for sample_id.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    # Identify row groups containing sample_id via row-group statistics
    target_rgs: list[int] = []
    for rgi in range(pf.num_row_groups):
        rg = pf.metadata.row_group(rgi)
        sample_col = None
        for ci in range(rg.num_columns):
            if rg.column(ci).path_in_schema == "sample":
                sample_col = rg.column(ci)
                break
        if sample_col is None or sample_col.statistics is None:
            target_rgs.append(rgi)
            continue
        smin, smax = sample_col.statistics.min, sample_col.statistics.max
        # Handle int or str stats
        try:
            if int(smin) <= sample_id <= int(smax):
                target_rgs.append(rgi)
        except Exception:
            if str(sample_id) in (str(smin), str(smax)):
                target_rgs.append(rgi)

    # Pass 1: find exact bounding box across target row groups
    u_min, u_max = np.inf, -np.inf
    v_min, v_max = np.inf, -np.inf
    n_total = 0
    for rgi in target_rgs:
        tbl = pf.read_row_group(rgi, columns=["global_x", "global_y", "sample"])
        s_arr = tbl["sample"].to_numpy(zero_copy_only=False)
        m = (s_arr == sample_id) if np.issubdtype(s_arr.dtype, np.integer) else (s_arr.astype(str) == str(sample_id))
        if not np.any(m):
            continue
        gx = tbl["global_x"].to_numpy(zero_copy_only=False)[m].astype(np.float32)
        gy = tbl["global_y"].to_numpy(zero_copy_only=False)[m].astype(np.float32)
        u = -gy
        v = gx
        u_min = min(u_min, float(u.min()))
        u_max = max(u_max, float(u.max()))
        v_min = min(v_min, float(v.min()))
        v_max = max(v_max, float(v.max()))
        n_total += int(m.sum())

    u0 = float(np.floor((u_min - pad_um) / bin_um) * bin_um)
    u1 = float(np.ceil((u_max + pad_um) / bin_um) * bin_um)
    v0 = float(np.floor((v_min - pad_um) / bin_um) * bin_um)
    v1 = float(np.ceil((v_max + pad_um) / bin_um) * bin_um)
    w = int(round((u1 - u0) / bin_um))
    h = int(round((v1 - v0) / bin_um))
    grid = np.zeros((h, w), dtype=np.float64)

    # Pass 2: accumulate 2D histogram
    for rgi in target_rgs:
        tbl = pf.read_row_group(rgi, columns=["global_x", "global_y", "sample"])
        s_arr = tbl["sample"].to_numpy(zero_copy_only=False)
        m = (s_arr == sample_id) if np.issubdtype(s_arr.dtype, np.integer) else (s_arr.astype(str) == str(sample_id))
        if not np.any(m):
            continue
        gx = tbl["global_x"].to_numpy(zero_copy_only=False)[m].astype(np.float32)
        gy = tbl["global_y"].to_numpy(zero_copy_only=False)[m].astype(np.float32)
        iu = np.floor((-gy - u0) / bin_um).astype(np.int32)
        iv = np.floor((gx - v0) / bin_um).astype(np.int32)
        ok = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        np.add.at(grid, (iv[ok], iu[ok]), 1.0)

    bounds = {
        "u0": u0, "u1": u1, "v0": v0, "v1": v1,
        "bin_um": bin_um, "w": w, "h": h, "n_barcodes": n_total,
    }
    return grid, bounds


def rasterize_cells_microscope(
    gx: np.ndarray,
    gy: np.ndarray,
    bounds: dict[str, float],
    smooth_sigma: float = 1.4,
) -> np.ndarray:
    """Smoothed 2D histogram of selected cells on the microscope grid (u=-gy, v=gx)."""
    u0, v0, bin_um = bounds["u0"], bounds["v0"], bounds["bin_um"]
    w, h = int(bounds["w"]), int(bounds["h"])
    iu = np.floor((-gy - u0) / bin_um).astype(np.int32)
    iv = np.floor((gx - v0) / bin_um).astype(np.int32)
    ok = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    hist = np.zeros((h, w), dtype=np.float64)
    np.add.at(hist, (iv[ok], iu[ok]), 1.0)
    if smooth_sigma > 0:
        hist = gaussian_filter(hist, sigma=smooth_sigma)
    return hist


def fit_and_warp_nissl_to_microscope(
    gx: np.ndarray,
    gy: np.ndarray,
    ccf_z: np.ndarray,
    ccf_y: np.ndarray,
    nissl_slice: np.ndarray,
    polyt_grid: np.ndarray,
    bounds: dict[str, float],
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Fit a smooth 2D thin-plate-spline RBF inverse warp mapping microscope (u=-gy, v=gx)
    to Allen CCFv3 25-um voxel coordinates (ccf_z/25, ccf_y/25) on Sample 2 cells,
    validate held-out RMSE (um), and warp nissl_slice onto the microscope grid.
    """
    u = -gy
    v = gx
    cz_vx = ccf_z / 25.0
    cy_vx = ccf_y / 25.0

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(u))
    n_tr = min(4000, len(u) // 2)
    tr, te = perm[:n_tr], perm[n_tr:]

    X_tr = np.column_stack([u[tr], v[tr]])
    Y_tr = np.column_stack([cz_vx[tr], cy_vx[tr]])
    rbf = RBFInterpolator(X_tr, Y_tr, kernel="thin_plate_spline", smoothing=25.0)

    pred_te = rbf(np.column_stack([u[te], v[te]]))
    err_um = (pred_te - np.column_stack([cz_vx[te], cy_vx[te]])) * 25.0
    rmse_um = float(np.sqrt(np.mean(np.sum(err_um ** 2, axis=1))))

    # Evaluate RBF across tissue support (dilated slightly beyond polyT support)
    w, h = int(bounds["w"]), int(bounds["h"])
    u0, v0, bin_um = bounds["u0"], bounds["v0"], bounds["bin_um"]
    support = binary_dilation(polyt_grid > 0, iterations=6)
    ys_q, xs_q = np.where(support)
    u_q = u0 + (xs_q + 0.5) * bin_um
    v_q = v0 + (ys_q + 0.5) * bin_um
    ccf_q = rbf(np.column_stack([u_q, v_q]))
    cz_q = ccf_q[:, 0]
    cy_q = ccf_q[:, 1]

    sampled = map_coordinates(nissl_slice.astype(np.float64), [cy_q, cz_q], order=1, mode="constant", cval=0.0)
    sampled = np.where(cz_q >= 228.0, np.maximum(sampled, 0.0), 0.0)
    warped = np.zeros((h, w), dtype=np.float64)
    warped[ys_q, xs_q] = sampled
    return warped, rmse_um


def tint_channel_rgb(
    img: np.ndarray,
    color_rgb: tuple[float, float, float],
    bg_rgb: tuple[float, float, float] = (25 / 255.0, 18 / 255.0, 11 / 255.0),
    p_hi: float = 99.0,
) -> np.ndarray:
    """Map a non-negative 2D intensity image onto a smooth dark-bg -> color_rgb RGB image."""
    arr = np.asarray(img, dtype=np.float64)
    pos = arr[arr > 0]
    vmax = float(np.percentile(pos, p_hi)) if len(pos) > 0 else 1.0
    norm = np.clip(arr / max(vmax, 1e-9), 0.0, 1.0)
    out = np.empty(arr.shape + (3,), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = bg_rgb[ch] + norm * (color_rgb[ch] - bg_rgb[ch])
    return np.clip(out, 0.0, 1.0)


def read_allen_grid_energy_zip(zip_path: Path) -> np.ndarray:
    """
    Read an Allen Brain Atlas 200-um Grid Energy zip archive (energy.raw + energy.mhd)
    into a (67, 41, 58) float32 array indexed as (AP, DV, ML).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_bytes = zf.read("energy.raw")
    arr = np.frombuffer(raw_bytes, dtype="<f4")
    # Standard Allen 200-um grid: DimSize = 67 41 58 in Fortran order (AP=67, DV=41, ML=58)
    return arr.reshape((67, 41, 58), order="F")


# Exact verified anterior (CCFv3 AP=166) Allen ISH SectionImage filenames (flat in $RP_DATA_DIR)
S3H_IMAGE_SPECS: list[tuple[str, int, int, str]] = [
    ("Fxyd7",   73592536, 73507001, "allen_ish_Fxyd7_73507001_ds4.jpg"),
    ("Rarres2", 75077281, 74982449, "allen_ish_Rarres2_74982449_ds4.jpg"),
    ("Cd24a",   79591541, 79608727, "allen_ish_Cd24a_79608727_ds4.jpg"),
    ("Nts",     73788032, 73735977, "allen_ish_Nts_73735977_ds4.jpg"),
    ("Col5a1",  75147768, 75166449, "allen_ish_Col5a1_75166449_ds4.jpg"),
    ("Ric8b",   70301277, 70024705, "allen_ish_Ric8b_70024705_ds4.jpg"),
    ("Stard8",  73521808, 73450929, "allen_ish_Stard8_73450929_ds4.jpg"),
    ("Gfra1",   71064217, 71054328, "allen_ish_Gfra1_71054328_ds4.jpg"),
    ("Tshz1",   72129289, 72060751, "allen_ish_Tshz1_72060751_ds4.jpg"),
    ("Igsf11",  72103820, 71961102, "allen_ish_Igsf11_71961102_ds4.jpg"),
    ("Tox3",    75077172, 74976763, "allen_ish_Tox3_74976763_ds4.jpg"),
    ("Cntnap1", 73992931, 73972112, "allen_ish_Cntnap1_73972112_ds4.jpg"),
]

S3E_MEF2C_IMAGE = ("Mef2c", 79567505, 79584897, "allen_ish_Mef2c_79584897_ds4.jpg")
S3E_MEF2C_ENERGY_ZIP = "allen_ish_Mef2c_79567505_energy.zip"


def load_binned_wt_200um_rh(
    h5_path: Path,
    target_genes: list[str] | None = None,
    sample_id: str = "1",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Bin 25-um CCF-registered RT&T-AMP-MERFISH counts from binned_WT_ccf.h5ad into the
    exact Allen 200-um right-hemisphere grid (41 DV x 29 ML, ML_idx = 29..57) using
    exact +100 um voxel centering (mapping CCFv3 midline 5700 um to ML_idx = 29).
    Returns (counts_3d [n_genes, 41, 29], tissue_support [41, 29], matched_genes).
    """
    with h5py.File(h5_path, "r") as f:
        all_genes = _read_h5_str(f["var/_index"])
        sample = _read_h5_obs_str(f["obs"], "sample")
        spatial = f["obsm/spatial"][:].astype(np.float64)
        X = sparse.csr_matrix(
            (f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
            shape=(len(sample), len(all_genes)),
        )

    gene_to_idx = {str(g): i for i, g in enumerate(all_genes)}
    if target_genes is None:
        matched_genes = [str(g) for g in all_genes]
        col_idx = np.arange(len(all_genes), dtype=np.int32)
    else:
        matched_genes = [g for g in target_genes if g in gene_to_idx]
        col_idx = np.array([gene_to_idx[g] for g in matched_genes], dtype=np.int32)

    m = (sample == sample_id) if sample_id != "all" else np.ones(len(sample), dtype=bool)
    sp = spatial[m]
    iz = np.clip(np.floor((sp[:, 0] + 100.0) / 200.0).astype(int), 0, 57) - 29
    iy = np.clip(np.floor((sp[:, 1] + 100.0) / 200.0).astype(int), 0, 40)
    ok_rh = (iz >= 0) & (iz < 29)
    pix = iy[ok_rh] * 29 + iz[ok_rh]

    X_sub = X[m][ok_rh][:, col_idx].tocsr()
    P = sparse.csr_matrix(
        (np.ones(int(ok_rh.sum()), dtype=np.float32), (pix, np.arange(int(ok_rh.sum())))),
        shape=(41 * 29, int(ok_rh.sum())),
    )
    G = (P @ X_sub).toarray().T.reshape((len(matched_genes), 41, 29))
    sup = np.bincount(pix, minlength=41 * 29).reshape((41, 29)) > 0
    return G.astype(np.float32), sup, matched_genes


def compute_spatial_corr_200um(
    merf_rh: np.ndarray,
    allen_rh: np.ndarray,
    support_mask: np.ndarray,
    sigma: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute pixel-wise Pearson correlation coefficient between a 200-um MERFISH count map
    and an Allen ISH Grid Energy slice (both 41x29 right hemisphere) inside support_mask
    after matched Gaussian smoothing (sigma=1.0 voxel).
    """
    mg = np.maximum(np.asarray(merf_rh, dtype=np.float64), 0.0)
    ag = np.maximum(np.asarray(allen_rh, dtype=np.float64), 0.0)
    if sigma > 0:
        mg_s = gaussian_filter(mg, sigma=sigma)
        ag_s = gaussian_filter(ag, sigma=sigma)
    else:
        mg_s, ag_s = mg, ag
    mv = mg_s[support_mask]
    av = ag_s[support_mask]
    if mv.std() < 1e-12 or av.std() < 1e-12:
        r = float("nan")
    else:
        r = float(np.corrcoef(mv, av)[0, 1])
    return r, mg_s, ag_s


def load_allen_ish_rh_cropped(jpg_path: Path) -> np.ndarray:
    """
    Load an Allen Mouse Brain Atlas coronal ISH SectionImage JPEG, extract the right
    hemisphere (unflipped), trim any dark slide-scanner border lines, and tightly crop
    around the stained tissue with clean white padding.
    """
    from PIL import Image

    rgb = np.array(Image.open(jpg_path).convert("RGB"))
    H, W = rgb.shape[:2]
    # Trim thin outer scanner frame (top/bottom/right) before tissue detection
    rh = rgb[:, W // 2 :].copy()
    lum0 = 0.299 * rh[..., 0] + 0.587 * rh[..., 1] + 0.114 * rh[..., 2]
    # Strip edge rows/cols dominated by dark scanner borders (mean lum < 120 or >30% pixels < 40)
    top_trim = 0
    while top_trim < 20 and ((lum0[top_trim] < 40).mean() > 0.15):
        top_trim += 1
    bot_trim = rh.shape[0]
    while bot_trim > rh.shape[0] - 20 and ((lum0[bot_trim - 1] < 40).mean() > 0.15):
        bot_trim -= 1
    right_trim = rh.shape[1]
    while right_trim > rh.shape[1] - 20 and ((lum0[:, right_trim - 1] < 40).mean() > 0.15):
        right_trim -= 1
    rh = rh[top_trim:bot_trim, :right_trim]

    lum = 0.299 * rh[..., 0] + 0.587 * rh[..., 1] + 0.114 * rh[..., 2]
    tissue = (lum < 245.0) & (lum > 35.0)
    r_ok = tissue.sum(axis=1) > max(4, int(rh.shape[1] * 0.04))
    c_ok = tissue.sum(axis=0) > max(4, int(rh.shape[0] * 0.04))
    if r_ok.any() and c_ok.any():
        y0, y1 = np.where(r_ok)[0][[0, -1]]
        x0, x1 = np.where(c_ok)[0][[0, -1]]
        pad_y = max(4, int(0.025 * (y1 - y0)))
        pad_x = max(4, int(0.025 * (x1 - x0)))
        y0 = max(0, int(y0) - pad_y)
        y1 = min(rh.shape[0], int(y1) + pad_y + 1)
        x0 = max(0, int(x0) - pad_x)
        x1 = min(rh.shape[1], int(x1) + pad_x + 1)
        rh = rh[y0:y1, x0:x1]
    return rh


def stream_sample_molecules_ccf(
    parquet_path: Path,
    gene_names: list[str],
    sample_id: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stream decoded RNA molecule coordinates (ccf_z_vx, ccf_y_vx in 25-um CCFv3 voxels)
    for gene_names in sample_id from raw_barcodes_ccf_WT_samples.parquet via row-group
    min/max pushdown (matches fig2d.py).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    gene_set = pa.array(gene_names)
    pf = pq.ParquetFile(parquet_path)
    samp_col_idx = pf.schema_arrow.get_field_index("sample")
    cols = ["gene", "ccf_z", "ccf_y", "sample"]
    g_parts, z_parts, y_parts = [], [], []
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(samp_col_idx).statistics
        if st is not None and st.has_min_max:
            try:
                if not (int(st.min) <= sample_id <= int(st.max)):
                    continue
            except Exception:
                pass
        tbl = pf.read_row_group(rg, columns=cols)
        mask = pc.and_(pc.equal(tbl["sample"], sample_id), pc.is_in(tbl["gene"], value_set=gene_set))
        sub = tbl.filter(mask)
        if sub.num_rows > 0:
            g_parts.append(sub["gene"].to_numpy(zero_copy_only=False).astype(str))
            z_parts.append(sub["ccf_z"].to_numpy(zero_copy_only=False).astype(np.float32))
            y_parts.append(sub["ccf_y"].to_numpy(zero_copy_only=False).astype(np.float32))

    mol_gene = np.concatenate(g_parts) if g_parts else np.array([], dtype=str)
    mol_z = np.concatenate(z_parts) if z_parts else np.array([], dtype=np.float32)
    mol_y = np.concatenate(y_parts) if y_parts else np.array([], dtype=np.float32)
    scale = 2.5 if (len(mol_z) > 0 and float(np.nanmedian(mol_z)) < 2000.0) else 25.0
    return mol_gene, mol_z / scale, mol_y / scale

