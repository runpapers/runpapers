# SPDX-License-Identifier: MIT
"""
Shared offline helper utilities for Track A whole-transcriptome spatial,
Hotspot, and Allen CCFv3 recipes (Figures 2A-2D, 3A-3F, 4A-4B) of
Cohen et al., Cell 189(19), 6189-6207 (2026), DOI 10.1016/j.cell.2026.06.027.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ANTERIOR_AP = 166
POSTERIOR_WT_S4_AP = 300
POSTERIOR_ISO_AP = 307


def get_io_dirs() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir, seed


def write_metrics(out_dir: Path, payload: dict[str, Any]) -> None:
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def read_nrrd_uint32(path: Path) -> np.ndarray:
    """Pure-Python + gzip + NumPy reader for gzip-compressed Allen CCFv3 NRRD."""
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
    assert sizes is not None, "NRRD sizes header missing"
    return np.frombuffer(body, dtype="<u4").reshape(sizes, order="F")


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


def build_ccf_region_slice(
    vol: np.ndarray,
    nodes: dict[int, dict[str, Any]],
    ap_idx: int = ANTERIOR_AP,
    keep_extra: set[str] | None = None,
) -> np.ndarray:
    """Map raw leaf CCFv3 IDs on slice ap_idx to clean st_level<=5 + VS + fiber tracts divisions."""
    sl = vol[ap_idx]
    uniq = set(np.unique(sl).tolist())
    extra = keep_extra or set()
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
        assigned = None
        if extra:
            for acr, aid in zip(reversed(v["path"]), reversed(v["id_path"])):
                if acr in extra:
                    assigned = aid
                    break
        if assigned is None:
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
    lw: float = 0.75,
    smooth_sigma: float = 0.75,
    ml_min: int = 224,
    zorder: int = 10,
) -> None:
    """Draw smooth anti-aliased region contours on right hemisphere (in 25-um voxel coords)."""
    sub = reg_slice[:, ml_min:]
    xs = np.arange(ml_min, reg_slice.shape[1], dtype=float)
    ys = np.arange(reg_slice.shape[0], dtype=float)
    for rid in np.unique(sub):
        if rid == 0:
            continue
        mask = (sub == rid).astype(float)
        if mask.sum() < 6:
            continue
        sm = gaussian_filter(mask, sigma=smooth_sigma)
        ax.contour(xs, ys, sm, levels=[0.5], colors=[color], linewidths=lw, zorder=zorder)


def read_h5_str(ds) -> np.ndarray:
    vals = ds[:]
    return np.array([v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in vals])


def read_h5_cat(grp) -> np.ndarray:
    cats = read_h5_str(grp["categories"])
    codes = grp["codes"][:]
    return cats[codes]


def load_binned_wt(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Load binned_WT_ccf.h5ad -> (X_csr_int64, genes, sample_str, spatial_um)."""
    with h5py.File(path, "r") as f:
        genes = read_h5_str(f["var/_index"])
        sample = read_h5_cat(f["obs/sample"])
        spatial = f["obsm/spatial"][:].astype(np.float64)
        data = f["X/data"][:]
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
    X = sparse.csr_matrix((data, indices, indptr), shape=(len(sample), len(genes)))
    return X, genes, sample, spatial


def _read_h5_obs_str(obs_grp: h5py.Group, key: str) -> np.ndarray:
    obj = obs_grp[key]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        return read_h5_cat(obj)
    return read_h5_str(obj)


def load_cellxgene_wt_lognorm(
    path: Path,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load ONLY layers/logNormCounts + obs/{cell_label,sample,ccf_y,ccf_z} from
    cellxgene_WT_labels.h5ad via h5py (avoids loading raw X and /raw/X into RAM).
    """
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        cell_label = _read_h5_obs_str(obs, "cell_label")
        sample = _read_h5_obs_str(obs, "sample")
        ccf_y = obs["ccf_y"][:].astype(np.float64)
        ccf_z = obs["ccf_z"][:].astype(np.float64)
        n_genes = len(f["var/_index"])
        n_cells = len(cell_label)
        lg = f["layers/logNormCounts"]
        data = lg["data"][:].astype(np.float32)
        indices = lg["indices"][:]
        indptr = lg["indptr"][:]
        enc = str(lg.attrs.get("encoding-type", "csr_matrix"))
    if "csc" in enc:
        X = sparse.csc_matrix((data, indices, indptr), shape=(n_cells, n_genes)).tocsr()
    else:
        X = sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes))
    return X, cell_label, sample, ccf_y, ccf_z


def select_consensus_hvgs_seurat(
    X_log_csr: sparse.csr_matrix,
    samples: np.ndarray,
    n_top_genes: int = 2500,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Per-sample Seurat-flavor dispersion HVG selection matching Scanpy
    highly_variable_genes(batch_key='sample', n_top_genes=2500, flavor='seurat')
    in pure NumPy/SciPy (immune to scanpy/scipy csr_array incompatibilities).
    """
    n_genes = X_log_csr.shape[1]
    uniq_samples = np.unique(samples)
    n_batches = np.zeros(n_genes, dtype=np.int32)
    disp_mat = np.full((len(uniq_samples), n_genes), np.nan, dtype=np.float64)

    for si, s in enumerate(uniq_samples):
        sub = X_log_csr[samples == s]
        n_s = sub.shape[0]
        if n_s < 2:
            continue
        X_lin = sub.copy()
        X_lin.data = np.expm1(X_lin.data.astype(np.float64))
        mean = np.asarray(X_lin.mean(axis=0)).ravel()
        sq_mean = np.asarray(X_lin.power(2).mean(axis=0)).ravel()
        var = np.maximum(sq_mean - mean * mean, 0.0) * (n_s / (n_s - 1.0))

        mean_safe = np.where(mean <= 0.0, 1e-12, mean)
        disp = var / mean_safe
        disp = np.where(disp <= 0.0, np.nan, disp)
        disp_log = np.log(disp)
        mean_log = np.log1p(mean)

        # Bin mean_log into n_bins equal-width bins and z-normalize disp_log within each bin
        m_min = float(np.nanmin(mean_log))
        m_max = float(np.nanmax(mean_log))
        edges = np.linspace(m_min - 1e-6, m_max + 1e-6, n_bins + 1)
        bins = np.clip(np.digitize(mean_log, edges) - 1, 0, n_bins - 1)
        disp_norm = np.full(n_genes, np.nan, dtype=np.float64)
        for b in range(n_bins):
            mb = (bins == b) & np.isfinite(disp_log)
            cnt = int(mb.sum())
            if cnt == 1:
                disp_norm[mb] = 0.0
            elif cnt > 1:
                vals = disp_log[mb]
                mu_b = float(vals.mean())
                sd_b = float(vals.std(ddof=1))
                disp_norm[mb] = (vals - mu_b) / (sd_b if sd_b > 1e-12 else 1.0)
        disp_mat[si] = disp_norm

        order_s = np.argsort(np.where(np.isfinite(disp_norm), -disp_norm, np.inf))
        top_s = order_s[: min(n_top_genes, n_genes)]
        n_batches[top_s] += 1

    with np.errstate(all="ignore"):
        med_disp = np.nanmedian(disp_mat, axis=0)
    med_disp = np.where(np.isfinite(med_disp), med_disp, -np.inf)
    # Sort by (-n_batches, -med_disp)
    rank_idx = np.lexsort((-med_disp, -n_batches))
    mask = np.zeros(n_genes, dtype=bool)
    mask[rank_idx[: min(n_top_genes, n_genes)]] = True
    return mask


def load_table_s3_anterior(mmc4_path: Path) -> pd.DataFrame:
    """Read Table S3 Anterior Hotspot modules (gene, module, coarse)."""
    df = pd.read_excel(mmc4_path, sheet_name=0, skiprows=2)
    ant = df.iloc[:, :2].copy()
    ant.columns = ["gene", "module"]
    ant = ant.dropna(subset=["gene"]).reset_index(drop=True)
    ant["gene"] = ant["gene"].astype(str)
    ant["module"] = ant["module"].astype(str)
    ant["coarse"] = ant["module"].apply(lambda m: "-".join(m.split("-")[:2]) if "-" in m else m)
    return ant


def rasterize_25um_grid(
    spatial_um: np.ndarray,
    values: np.ndarray,
    ml_range_vx: tuple[int, int] = (218, 405),
    dv_range_vx: tuple[int, int] = (24, 306),
    smooth_sigma: float = 1.4,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """
    Rasterize 25-um bin values onto a regular image grid in voxel coordinates.
    Returns (smoothed_grid, tissue_mask, extent=(x0, x1, y1, y0)) where NaN outside tissue.
    """
    x0, x1 = ml_range_vx
    y0, y1 = dv_range_vx
    w, h = x1 - x0, y1 - y0
    # Note: bin centers end in .5 (e.g. 5587.5/25 = 223.5); MUST use floor, never banker's round()!
    ix = np.floor(spatial_um[:, 0] / 25.0).astype(int) - x0
    iy = np.floor(spatial_um[:, 1] / 25.0).astype(int) - y0
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)

    num = np.zeros((h, w), dtype=np.float64)
    den = np.zeros((h, w), dtype=np.float64)
    np.add.at(num, (iy[ok], ix[ok]), values[ok])
    np.add.at(den, (iy[ok], ix[ok]), 1.0)
    mask = den > 0
    raw = np.divide(num, den, out=np.zeros_like(num), where=mask)
    if smooth_sigma > 0:
        # Normalized convolution so tissue edge never bleeds toward zero!
        s_num = gaussian_filter(raw * mask.astype(float), sigma=smooth_sigma)
        s_den = gaussian_filter(mask.astype(float), sigma=smooth_sigma)
        out = np.divide(s_num, s_den, out=np.zeros_like(s_num), where=s_den > 1e-6)
    else:
        out = raw
    out_masked = np.where(mask, out, np.nan)
    extent = (float(x0), float(x1), float(y1), float(y0))
    return out_masked, mask, extent


def compute_hotspot_module_score(
    X_s: sparse.csr_matrix,
    gene_indices: list[int],
    bin_totals: np.ndarray,
    spatial_um: np.ndarray,
    k: int = 36,
) -> np.ndarray:
    """
    Compute Hotspot-style spatially smoothed standardized module score on a slice:
    sum of Bernoulli-standardized gene residuals across module genes, smoothed over
    the k=36 spatial kNN neighborhood (DeTomaso & Yosef 2021).
    """
    n_bins = X_s.shape[0]
    B_sub = (X_s[:, gene_indices].toarray() > 0).astype(np.float64)
    det = B_sub.sum(axis=0)
    N_rel = bin_totals / max(float(bin_totals.mean()), 1.0)
    p_bar = np.clip(det / n_bins, 1e-7, 1.0 - 1e-7)
    lam = -np.log1p(-p_bar)
    P = np.clip(1.0 - np.exp(-np.outer(N_rel, lam)), 1e-7, 1.0 - 1e-7)
    Z_res = (B_sub - P) / np.sqrt(P * (1.0 - P))
    raw_score = Z_res.mean(axis=1)

    # Smooth with k=36 Gaussian kNN weights (same kernel as Hotspot)
    tree = cKDTree(spatial_um)
    dists, nbrs = tree.query(spatial_um, k=k + 1)
    sigma = np.maximum(dists[:, max(1, k // 3)], 1e-6)
    w = np.exp(-(dists ** 2) / (sigma[:, None] ** 2))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    smoothed = np.sum(w * raw_score[nbrs], axis=1)
    return smoothed


def build_hotspot_weights(coords: np.ndarray, k: int = 36) -> sparse.csr_matrix:
    """Build Hotspot Gaussian kNN spatial weight matrix (zero diagonal, row-normalized)."""
    n = len(coords)
    tree = cKDTree(coords)
    dists, nbrs = tree.query(coords, k=k + 1)
    dists = dists[:, 1:]
    nbrs = nbrs[:, 1:]
    sigma = np.maximum(dists[:, max(0, k // 3 - 1)], 1e-6)
    w = np.exp(-(dists ** 2) / (sigma[:, None] ** 2))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = nbrs.ravel().astype(np.int32)
    return sparse.csr_matrix((w.ravel().astype(np.float32), (rows, cols)), shape=(n, n))


def procrustes_align_2d(
    xy: np.ndarray,
    labels: np.ndarray,
    target_anchors: dict[str, tuple[float, float]],
) -> np.ndarray:
    """
    Rigidly align a 2D embedding via orthogonal Procrustes (rotation + optional
    reflection only, preserving all pairwise Euclidean distances verbatim) so
    major biological islands sit in the published figure quadrants.
    """
    src_pts, dst_pts = [], []
    for lab, tgt in target_anchors.items():
        m = labels == lab
        if np.any(m):
            src_pts.append(np.median(xy[m], axis=0))
            dst_pts.append(np.array(tgt, dtype=np.float64))
    if len(src_pts) < 3:
        return xy
    S = np.vstack(src_pts)
    T = np.vstack(dst_pts)
    S_c = S - S.mean(axis=0)
    T_c = T - T.mean(axis=0)
    U, _, Vt = np.linalg.svd(S_c.T @ T_c)
    R = U @ Vt  # orthogonal 2x2 (rotation or reflection)
    xy_c = xy - xy.mean(axis=0)
    return xy_c @ R
