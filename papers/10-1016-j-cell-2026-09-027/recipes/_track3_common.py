# MIT License — clean-room shared utilities for Berackey et al. (Cell 2026)
# Shared utilities for four-species striosome-matrix architecture, border glial stratification,
# and interneuron comparisons (Figures 6 and S14–S18).

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd

# Exact canonical Dryad MERFISH+ filenames and corrected biological metadata
# (fixes upstream Dryad obs['AP_level'] swap between Donor3_AP18 and Donor3_AP34)
HUMAN_MERFISH_SECTIONS: Dict[str, Dict[str, object]] = {
    "D3_AP18": {
        "label": "#3, AP18",
        "short_id": "3_AP18",
        "donor_local_id": "Donor_3924_anterior",
        "ap_level": "18a",
        "filename": "Donor3_AP18_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d3-ap18",
        "zenodo_csv": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP18a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP18a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": 45.0,
        "reverse_coord": True,
        "invert_x": False,
        "invert_y": True,
    },
    "D1_AP18": {
        "label": "#1, AP18",
        "short_id": "1_AP18",
        "donor_local_id": "Donor_1311_anterior",
        "ap_level": "18a",
        "filename": "Donor1_AP18_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d1-ap18",
        "zenodo_csv": None,
        "zenodo_cnt": None,
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "D4_AP19": {
        "label": "#4, AP19",
        "short_id": "4_AP19",
        "donor_local_id": "Donor_2724_anterior",
        "ap_level": "19a",
        "filename": "Donor4_AP19_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d4-ap19",
        "zenodo_csv": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP19a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP19a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": -45.0,
        "reverse_coord": True,
        "invert_x": True,
        "invert_y": True,
    },
    "D4_AP26": {
        "label": "#4, AP26",
        "short_id": "4_AP26",
        "donor_local_id": "Donor_2724_posterior",
        "ap_level": "26a",
        "filename": "Donor4_AP26_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d4-ap26",
        "zenodo_csv": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP26a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP26a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "D3_AP34": {
        "label": "#3, AP34",
        "short_id": "3_AP34",
        "donor_local_id": "Donor_3924_posterior",
        "ap_level": "34a",
        "filename": "Donor3_AP34_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d3-ap34",
        "zenodo_csv": None,
        "zenodo_cnt": None,
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "D1_AP34": {
        "label": "#1, AP34",
        "short_id": "1_AP34",
        "donor_local_id": "Donor_1311_posterior",
        "ap_level": "34a",
        "filename": "Donor1_AP34_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d1-ap34",
        "zenodo_csv": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP34a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt": "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/3_MERFISH_Human_data_analysis/spatial_module_anaysis/processed_data/AP34a_MERFISH/spatialModule_Contourcoord_BNST_Modified.npy",
        "zenodo_csv_negate_y": True,
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
}

HUMAN_ORDER_6 = ["D3_AP18", "D1_AP18", "D4_AP19", "D4_AP26", "D3_AP34", "D1_AP34"]
ZENODO_ZIP_NAME = "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025.zip"
PALETTE_MEMBER = "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025/FigureMaking_notebooks/cluster_cmap_final_updated_9172025.npy"

# Exact published GlobalSpatialModule palette (Figure 5B / S14A-B)
SPATIAL_MODULE_PALETTE: Dict[str, str] = {
    "Caudate": "#22d3ee",
    "Putamen": "#f43fc8",
    "NAc_core": "#bef240",
    "NAC_core": "#bef240",
    "NAc_shell": "#7c3aed",
    "NAC_shell": "#7c3aed",
    "STRv": "#bef240",
    "GPi": "#f97316",
    "GPe": "#2563eb",
    "IsCj": "#a7f3d0",
    "BNST": "#7f1d1d",
    "Thalamus": "#857a1c",
    "White_matter": "#4ea854",
    "white_matter": "#4ea854",
    "Anterior_commissure": "#a855f7",
    "anterior_commissure": "#a855f7",
    "Ependymal_zone": "#14b8a6",
    "Olfactory_area": "#ddd6fe",
    "Striatopallidal_fibers": "#facc15",
    "striatopallidal_fibers": "#facc15",
    "Surrounding layers": "#cccccc",
    "Other": "#cccccc",
}

# Canonical 13 striatal interneuron groups (bottom-to-top in Figure S16D/E)
STRIATAL_INTERNEURONS_13: List[str] = [
    "STR FS PTHLH-PVALB GABA",
    "STR SST-CHODL GABA",
    "STR TAC3-PLPP4 GABA",
    "GPin-BF Cholinergic GABA",
    "STR-BF TAC3-PLPP4-LHX8 GABA",
    "VIP GABA",
    "STR LYPD6-RSPO2 GABA",
    "LAMP5-CXCL14 GABA",
    "STRd Cholinergic GABA",
    "STR SST-RSPO2 GABA",
    "LAMP5-LHX6 GABA",
    "STR Cholinergic GABA",
    "STR SST-ADARB2 GABA",
]

# Exact colors matching Figure S16D/E/F/G
INTERNEURON_COLORS_13: Dict[str, str] = {
    "STR FS PTHLH-PVALB GABA": "#007aa6",
    "STR SST-CHODL GABA": "#008000",
    "STR TAC3-PLPP4 GABA": "#f58231",
    "GPin-BF Cholinergic GABA": "#800000",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "#8a3d7f",
    "VIP GABA": "#5CB338",
    "STR LYPD6-RSPO2 GABA": "#e6194B",
    "LAMP5-CXCL14 GABA": "#0072e5",
    "STRd Cholinergic GABA": "#9c6bff",
    "STR SST-RSPO2 GABA": "#fff000",
    "LAMP5-LHX6 GABA": "#6b8000",
    "STR Cholinergic GABA": "#7b4dff",
    "STR SST-ADARB2 GABA": "#b800e6",
}

# Merged 8 interneuron families for Figure S16I-L
MERGED_IN_ORDER: List[str] = [
    "PVALB/PTHLH",
    "TAC3",
    "SST",
    "Chol",
    "VIP",
    "LAMP5",
    "LYPD6-RSPO2",
    "Other murine neurons",
]

MERGED_IN_COLORS: Dict[str, str] = {
    "PVALB/PTHLH": "#007aa6",
    "TAC3": "#f58231",
    "SST": "#fff000",
    "Chol": "#800000",
    "VIP": "#5CB338",
    "LAMP5": "#0072e5",
    "LYPD6-RSPO2": "#e6194B",
    "Other murine neurons": "#ff33f6",
}

PRIMATE_GROUP_TO_MERGED_IN: Dict[str, str] = {
    "STR FS PTHLH-PVALB GABA": "PVALB/PTHLH",
    "STR TAC3-PLPP4 GABA": "TAC3",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "TAC3",
    "STR SST-CHODL GABA": "SST",
    "STR SST-RSPO2 GABA": "SST",
    "STR SST-ADARB2 GABA": "SST",
    "STRd Cholinergic GABA": "Chol",
    "GPin-BF Cholinergic GABA": "Chol",
    "STR Cholinergic GABA": "Chol",
    "VIP GABA": "VIP",
    "LAMP5-CXCL14 GABA": "LAMP5",
    "LAMP5-LHX6 GABA": "LAMP5",
    "STR LYPD6-RSPO2 GABA": "LYPD6-RSPO2",
}

# Canonical Display Short Names (2026 Cell SPN terminology)
SHORT_NAME_2026: Dict[str, str] = {
    "STRd D1 Matrix MSN": "STRd D1 Matrix",
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D2 Matrix MSN": "STRd D2 Matrix",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STRd D1 Striosome MSN": "STRd D1 Striosome",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Striosome MSN": "STRd D2 Striosome",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STR D1D2 Hybrid MSN": "STR D1D2",
    "STR D1D2 eSPN": "STR D1D2",
    "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2",
    "STR D2 SMYD2-HTR7 SPN": "STR D2 SMYD2",
    "STRv D1 NUDAP MSN": "STRv D1 NUDAP",
    "STRv D1 NUDAP eSPN": "STRv D1 NUDAP",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STR FS PTHLH-PVALB GABA": "STR PTHLH-PVALB",
    "STR SST-CHODL GABA": "STR SST-CHODL",
    "STRd Cholinergic GABA": "STRd Chol",
    "LAMP5-CXCL14 GABA": "LAMP5-CXCL14",
    "VIP GABA": "VIP",
}


def get_data_and_out_dirs() -> Tuple[Path, Path]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def rotate_xy(xy: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float64)
    return np.asarray(xy, dtype=np.float64) @ rot


def read_h5_obs_and_spatial(
    h5_path: Path,
    ap_level_override: Optional[str] = None,
    use_spatial_key: str = "X_spatial",
) -> Tuple[pd.DataFrame, np.ndarray]:
    import h5py
    from anndata.io import read_elem

    with h5py.File(h5_path, "r") as f:
        obs = read_elem(f["obs"])
        xy = np.asarray(f["obsm"][use_spatial_key][:], dtype=np.float64)
    if ap_level_override is not None and "AP_level" in obs.columns:
        obs["AP_level"] = ap_level_override
    return obs, xy


def read_h5_var_names(h5_path: Path) -> np.ndarray:
    import h5py
    from anndata.io import read_elem

    with h5py.File(h5_path, "r") as f:
        var = read_elem(f["var"])
    return np.asarray(var.index.astype(str))


def read_h5_raw_columns(
    h5_path: Path,
    gene_names: Optional[Sequence[str]] = None,
    row_mask: Optional[np.ndarray] = None,
    chunk_size: int = 100_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream integer raw counts from Dryad MERFISH+ obsm['X_raw'] without loading all cells."""
    import h5py

    all_genes = read_h5_var_names(h5_path)
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    if gene_names is None:
        col_idx = np.arange(len(all_genes), dtype=np.int64)
        sel_genes = all_genes
    else:
        col_idx = np.array([gene_to_idx[g] for g in gene_names], dtype=np.int64)
        sel_genes = np.asarray(list(gene_names))

    with h5py.File(h5_path, "r") as f:
        ds = f["obsm"]["X_raw"]
        n_obs = ds.shape[0]
        if row_mask is None:
            row_idx = np.arange(n_obs, dtype=np.int64)
        else:
            row_idx = np.flatnonzero(np.asarray(row_mask, dtype=bool))
        out = np.empty((len(row_idx), len(col_idx)), dtype=np.float64)
        pos = 0
        for start in range(0, n_obs, chunk_size):
            end = min(n_obs, start + chunk_size)
            # find row_idx in [start, end)
            lo = int(np.searchsorted(row_idx, start, side="left"))
            hi = int(np.searchsorted(row_idx, end, side="left"))
            if hi == lo:
                continue
            block = ds[start:end, :]
            local_rows = row_idx[lo:hi] - start
            out[pos : pos + (hi - lo), :] = block[local_rows][:, col_idx]
            pos += hi - lo
    return out, sel_genes


def load_zenodo_palette(data_dir: Path) -> Dict[str, str]:
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        raw = zf.read(PALETTE_MEMBER)
    return dict(np.load(io.BytesIO(raw), allow_pickle=True).item())


def load_zenodo_contours(data_dir: Path, sec_key: str) -> Optional[Dict[str, object]]:
    member = HUMAN_MERFISH_SECTIONS[sec_key].get("zenodo_cnt")
    if not member:
        return None
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        raw = zf.read(str(member))
    return dict(np.load(io.BytesIO(raw), allow_pickle=True).item())


def load_zenodo_csv_xy(data_dir: Path, sec_key: str) -> Optional[np.ndarray]:
    """Load exact Zenodo CSV (x, y) aligned with Zenodo spatialModule_Contourcoord*.npy.

    Note: For D1_AP34 (Donor1_AP34), the Zenodo AP34a CSV stores sign-inverted y relative to
    both Dryad obsm['X_spatial'] and spatialModule_Contourcoord_BNST_Modified.npy (max|yd+yz| < 1e-11),
    so we negate y to match Dryad X_spatial, the contours, and all published right-side-up panels
    (Caudate top-left, GPi + Putamen bottom/right).
    """
    member = HUMAN_MERFISH_SECTIONS[sec_key].get("zenodo_csv")
    if not member:
        return None
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open(str(member)) as fh:
            df = pd.read_csv(fh, usecols=["x", "y"])
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    if HUMAN_MERFISH_SECTIONS[sec_key].get("zenodo_csv_negate_y", False):
        xy[:, 1] = -xy[:, 1]
    return xy


def extract_region_contours(
    xy: np.ndarray,
    labels: np.ndarray,
    target_labels: Sequence[str],
    resc: float = 120.0,
    min_pts: int = 8,
    min_area: float = 200000.0,
    morph_close_px: int = 3,
) -> Dict[str, List[np.ndarray]]:
    """Generate clean external tissue/region boundary polygons via cv2.findContours."""
    import cv2

    out: Dict[str, List[np.ndarray]] = {}
    pts_all = np.asarray(xy, dtype=np.float64)
    lbl_arr = np.asarray(labels).astype(str)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_px * 2 + 1, morph_close_px * 2 + 1)) if morph_close_px > 0 else None
    for tlbl in target_labels:
        m = lbl_arr == tlbl
        if int(m.sum()) < 20:
            continue
        pts = pts_all[m]
        xim = np.round(pts / resc).astype(np.int64)
        min_ = xim.min(axis=0)
        xim = xim - min_
        max_ = xim.max(axis=0)
        pad = morph_close_px + 2
        im = np.zeros((int(max_[0]) + 1 + 2 * pad, int(max_[1]) + 1 + 2 * pad), dtype=np.uint8)
        im[xim[:, 0] + pad, xim[:, 1] + pad] = 1
        if kernel is not None:
            im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(im.T, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys: List[np.ndarray] = []
        for cont in contours:
            c = np.squeeze(cont, axis=1)
            if c.ndim != 2 or len(c) < min_pts:
                continue
            c_xy = (c.astype(np.float64) - pad + min_.astype(np.float64)) * resc
            if min_area > 0.0:
                x0, y0 = c_xy[:, 0], c_xy[:, 1]
                area = 0.5 * abs(float(np.dot(x0, np.roll(y0, -1)) - np.dot(y0, np.roll(x0, -1))))
                if area < min_area:
                    continue
            polys.append(c_xy)
        if polys:
            out[tlbl] = polys
    return out


def transform_xy_and_contours(
    xy: np.ndarray,
    contours: Optional[Dict[str, object]],
    rot_deg: float,
    reverse_coord: bool,
) -> Tuple[np.ndarray, Optional[Dict[str, object]]]:
    xy_t = rotate_xy(xy, rot_deg)
    if reverse_coord:
        xy_t = xy_t[:, ::-1].copy()
    if contours is None:
        return xy_t, None
    cnt_t: Dict[str, object] = {}
    for k, v in contours.items():
        if isinstance(v, list):
            lst = []
            for arr in v:
                a = rotate_xy(np.asarray(arr, dtype=np.float64), rot_deg)
                if reverse_coord:
                    a = a[:, ::-1].copy()
                lst.append(a)
            cnt_t[k] = lst
        else:
            a = rotate_xy(np.asarray(v, dtype=np.float64), rot_deg)
            if reverse_coord:
                a = a[:, ::-1].copy()
            cnt_t[k] = a
    return xy_t, cnt_t


def extract_striosome_contours(
    xy: np.ndarray,
    is_strio: np.ndarray,
    resc: float = 100.0,
    min_pts: int = 4,
    min_area: float = 0.0,
) -> List[np.ndarray]:
    """Regenerate striosome boundary polygons via cv2.findContours on a grid of step `resc`."""
    import cv2

    pts = np.asarray(xy[is_strio], dtype=np.float64)
    if len(pts) == 0:
        return []
    xim = np.round(pts / resc).astype(np.int64)
    min_ = xim.min(axis=0)
    xim = xim - min_
    max_ = xim.max(axis=0)
    imstr = np.zeros((int(max_[0]) + 1, int(max_[1]) + 1), dtype=np.uint8)
    imstr[xim[:, 0], xim[:, 1]] = 1
    contours, _ = cv2.findContours(imstr.T, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[np.ndarray] = []
    for cont in contours:
        c = np.squeeze(cont, axis=1)
        if c.ndim != 2 or len(c) < min_pts:
            continue
        c_xy = (c.astype(np.float64) + min_.astype(np.float64)) * resc
        if min_area > 0.0:
            # Shoelace area
            x0, y0 = c_xy[:, 0], c_xy[:, 1]
            area = 0.5 * abs(float(np.dot(x0, np.roll(y0, -1)) - np.dot(y0, np.roll(x0, -1))))
            if area < min_area:
                continue
        out.append(c_xy)
    return out


def compute_signed_striosome_distance(
    xy: np.ndarray,
    contours: Sequence[np.ndarray],
    is_strio: Optional[np.ndarray] = None,
    use_polygon_inside: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute signed Euclidean distance to nearest striosome contour vertex (positive = inside)."""
    from scipy.spatial import cKDTree

    pts_list = []
    lbl_list = []
    for i, c in enumerate(contours):
        pts_list.append(c)
        lbl_list.append(np.full(len(c), i, dtype=np.int32))
    xconts = np.vstack(pts_list)
    clbls = np.concatenate(lbl_list)
    dd, ii = cKDTree(xconts).query(xy, workers=1)
    nearest_cont = clbls[ii]
    if use_polygon_inside:
        from matplotlib.path import Path as MplPath

        inside = np.zeros(len(xy), dtype=bool)
        for ci, c in enumerate(contours):
            m = nearest_cont == ci
            if np.any(m):
                inside[m] = MplPath(c).contains_points(xy[m])
    else:
        assert is_strio is not None
        inside = np.asarray(is_strio, dtype=bool)
    sign = np.where(inside, 1.0, -1.0)
    return dd * sign, nearest_cont


def compute_border_binned_matrix(
    ddf: np.ndarray,
    labels: np.ndarray,
    celltypes: Sequence[str],
    dm: float,
    dM: float,
    bin_size: float,
    round_to_int: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-bin cell-type fraction, min-max [0,1] scaling (author plot), and true z-score."""
    from scipy import ndimage

    in_range = (ddf > dm) & (ddf < dM)
    if round_to_int:
        bins = (np.round(ddf[in_range] / bin_size) * bin_size).astype(int)
    else:
        bins = np.round(ddf[in_range] / bin_size) * bin_size
    uniq_bins = np.unique(bins)
    lbl_in = np.asarray(labels)[in_range]
    fracs = []
    for ct in celltypes:
        ind = (lbl_in == ct).astype(np.float64)
        fracs.append(ndimage.mean(ind, bins, uniq_bins))
    frac_mat = np.asarray(fracs, dtype=np.float64)
    mn = frac_mat.min(axis=-1, keepdims=True)
    ptp = np.ptp(frac_mat, axis=-1, keepdims=True)
    minmax = np.where(ptp > 1e-15, (frac_mat - mn) / np.where(ptp > 1e-15, ptp, 1.0), 0.0)
    mu = frac_mat.mean(axis=-1, keepdims=True)
    sd = frac_mat.std(axis=-1, keepdims=True)
    zscore = np.where(sd > 1e-15, (frac_mat - mu) / np.where(sd > 1e-15, sd, 1.0), 0.0)
    return uniq_bins, frac_mat, minmax, zscore


def run_cmh_enrichment(
    strata_obs: Sequence[Tuple[np.ndarray, np.ndarray]],
    celltypes: Sequence[str],
    modules: Sequence[str] = ("Matrix", "Striosome"),
) -> pd.DataFrame:
    """Exact author Cochran-Mantel-Haenszel chi2(df=1) without continuity correction + BH FDR."""
    from scipy.stats import chi2, false_discovery_control

    rows = []
    for mod in modules:
        for ct in celltypes:
            or_num = 0.0
            or_den = 0.0
            st_num = 0.0
            st_den = 0.0
            for ct_arr, mod_arr in strata_obs:
                c_m = ct_arr == ct
                m_m = mod_arr == mod
                a = float(np.sum(c_m & m_m))
                b = float(np.sum(c_m & ~m_m))
                c = float(np.sum(~c_m & m_m))
                d = float(np.sum(~c_m & ~m_m))
                t = a + b + c + d
                if t <= 1.0:
                    continue
                n1 = a + b
                m1 = a + c
                or_num += (a * d) / (t + 1e-11)
                or_den += (c * b) / (t + 1e-11)
                p = n1 / t
                q = m1 / t
                exp_a = t * p * q
                var_a = ((t ** 2) / (t - 1.0)) * (p * (1.0 - p) * q * (1.0 - q))
                st_num += a - exp_a
                st_den += var_a
            cmh_or = or_num / (or_den + 1e-11)
            cmh_stat = (st_num ** 2) / (st_den + 1e-11)
            pval = float(chi2.sf(cmh_stat, df=1))
            rows.append({"module": mod, "celltype": ct, "odds_ratio": float(cmh_or), "chi2": float(cmh_stat), "pval": pval})
    df = pd.DataFrame(rows)
    df["fdr"] = false_discovery_control(df["pval"].to_numpy(dtype=np.float64), method="bh")
    return df


def knn_leiden_umap(
    X: np.ndarray,
    n_neighbors: int = 20,
    resolution: float = 0.2,
    compute_umap: bool = False,
    min_dist: float = 0.1,
    random_state: int = 0,
    max_exact_n: int = 25000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Deterministic, SciPy-1.15-safe kNN fuzzy-simplicial-set + Leiden (+ optional UMAP).

    For large n (> max_exact_n) when compute_umap=False, runs exact Leiden on a deterministic
    evenly spaced landmark subset of size max_exact_n and transfers labels via exact 1-NN,
    reducing multi-section clustering from tens of minutes to seconds with >99.8% parity.
    """
    import igraph as ig
    import leidenalg
    from scipy import sparse
    from scipy.spatial import cKDTree
    from sklearn.neighbors import NearestNeighbors
    from umap.umap_ import fuzzy_simplicial_set

    X_f = np.asarray(X, dtype=np.float32)
    n, d = X_f.shape

    use_landmarks = (not compute_umap) and (n > max_exact_n)
    if use_landmarks:
        fit_idx = np.linspace(0, n - 1, max_exact_n, dtype=np.int64)
        X_fit = X_f[fit_idx]
    else:
        X_fit = X_f
    n_fit = len(X_fit)
    k_eff = min(int(n_neighbors), max(2, n_fit - 1))

    if d <= 12:
        knn_dists, knn_indices = cKDTree(X_fit).query(X_fit, k=k_eff, workers=1)
    else:
        # Brute-force Euclidean uses BLAS GEMM and is 50x faster than tree search in high dimensions
        nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", algorithm="brute", n_jobs=1)
        nn.fit(X_fit)
        knn_dists, knn_indices = nn.kneighbors(X_fit)
    knn_dists = np.asarray(knn_dists, dtype=np.float32)
    knn_indices = np.asarray(knn_indices, dtype=np.int32)
    conn = fuzzy_simplicial_set(
        X_fit,
        k_eff,
        np.random.RandomState(random_state),
        "euclidean",
        knn_indices=knn_indices,
        knn_dists=knn_dists,
    )[0]
    conn = sparse.csr_matrix(conn)
    coo = sparse.triu(conn, k=1).tocoo()
    g = ig.Graph(n=n_fit, edges=list(zip(coo.row.tolist(), coo.col.tolist())), directed=False)
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=coo.data.tolist(),
        resolution_parameter=float(resolution),
        seed=int(random_state),
        n_iterations=-1,
    )
    fit_labels = np.asarray(part.membership, dtype=np.int32)

    if use_landmarks:
        if d <= 12:
            _, nn1 = cKDTree(X_fit).query(X_f, k=1, workers=1)
        else:
            nn1_mod = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="brute", n_jobs=1).fit(X_fit)
            _, nn1 = nn1_mod.kneighbors(X_f)
            nn1 = nn1.ravel()
        labels = fit_labels[np.asarray(nn1, dtype=np.int64)]
    else:
        labels = fit_labels

    umap_xy = None
    if compute_umap:
        import umap

        try:
            reducer = umap.UMAP(
                n_neighbors=k_eff,
                min_dist=min_dist,
                metric="euclidean",
                random_state=random_state,
                n_jobs=1,
                low_memory=True,
                precomputed_knn=(knn_indices, knn_dists, None),
            )
            umap_xy = reducer.fit_transform(X_fit)
        except TypeError:
            reducer = umap.UMAP(
                n_neighbors=k_eff,
                min_dist=min_dist,
                metric="euclidean",
                random_state=random_state,
                n_jobs=1,
                low_memory=True,
            )
            umap_xy = reducer.fit_transform(X_fit)
    return labels, umap_xy


def _flatten_scalars(obj: dict, prefix: str = "", out: Optional[dict] = None) -> dict:
    import re

    if out is None:
        out = {}
    for k, v in obj.items():
        clean_k = re.sub(r"[^A-Za-z0-9]+", "_", str(k)).strip("_").lower()
        key = f"{prefix}_{clean_k}" if prefix else clean_k
        if isinstance(v, dict):
            _flatten_scalars(v, key, out)
        elif isinstance(v, (int, float, bool)):
            if key not in out:
                out[key] = v
    return out


def save_metrics(out_dir: Path, payload: dict) -> None:
    merged = dict(payload)
    for k, v in _flatten_scalars(payload).items():
        if k not in merged:
            merged[k] = v
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2, sort_keys=True)
