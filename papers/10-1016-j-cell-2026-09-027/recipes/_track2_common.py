"""Shared pure-Python clean-room helpers for glial subclustering, projection/axon-guidance,
and human cellular community figure recipes (10.1016/j.cell.2026.09.027).

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Canonical 6-section human MERFISH+ registry (with Dryad AP_level guard)
# ---------------------------------------------------------------------------
# Note: Dryad Donor3_AP18_MERFSIH_adata.h5ad and Donor3_AP34_MERFSIH_adata.h5ad
# store swapped internal obs['AP_level'] strings ('34a' vs '18a'); always derive
# biological section identity from filename / Donor_local_ID via this table.
MERFISH_SECTIONS: Dict[str, dict] = {
    "#3, AP18": {
        "filename": "Donor3_AP18_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d3-ap18",
        "local_id": "Donor_3924_anterior",
        "ap_true": "18a",
        "in_zenodo": True,
        "zenodo_csv_suffix": "AP18a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt_suffix": "AP18a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": 45.0,
        "reverse_coord": True,
        "invert_x": False,
        "invert_y": True,
    },
    "#1, AP18": {
        "filename": "Donor1_AP18_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d1-ap18",
        "local_id": "Donor_1311_anterior",
        "ap_true": "18a",
        "in_zenodo": False,
        "zenodo_csv_suffix": None,
        "zenodo_cnt_suffix": None,
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "#4, AP19": {
        "filename": "Donor4_AP19_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d4-ap19",
        "local_id": "Donor_2724_anterior",
        "ap_true": "19a",
        "in_zenodo": True,
        "zenodo_csv_suffix": "AP19a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt_suffix": "AP19a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": -45.0,
        "reverse_coord": True,
        "invert_x": True,
        "invert_y": True,
    },
    "#4, AP26": {
        "filename": "Donor4_AP26_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d4-ap26",
        "local_id": "Donor_2724_posterior",
        "ap_true": "26a",
        "in_zenodo": True,
        "zenodo_csv_suffix": "AP26a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt_suffix": "AP26a_MERFISH/spatialModule_Contourcoord.npy",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "#3, AP34": {
        "filename": "Donor3_AP34_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d3-ap34",
        "local_id": "Donor_3924_posterior",
        "ap_true": "34a",
        "in_zenodo": False,
        "zenodo_csv_suffix": None,
        "zenodo_cnt_suffix": None,
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
    "#1, AP34": {
        "filename": "Donor1_AP34_MERFSIH_adata.h5ad",
        "data_id": "dryad-merfish-d1-ap34",
        "local_id": "Donor_1311_posterior",
        "ap_true": "34a",
        "in_zenodo": True,
        "zenodo_csv_suffix": "AP34a_MERFISH/GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt_suffix": "AP34a_MERFISH/spatialModule_Contourcoord_BNST_Modified.npy",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
    },
}

SIX_SECTION_ORDER: List[str] = [
    "#3, AP18",
    "#1, AP18",
    "#4, AP19",
    "#4, AP26",
    "#3, AP34",
    "#1, AP34",
]
FOUR_ZENODO_ORDER: List[str] = [
    "#3, AP18",
    "#4, AP19",
    "#4, AP26",
    "#1, AP34",
]
ZENODO_ZIP_NAME = "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025.zip"

# ---------------------------------------------------------------------------
# Canonical author RGB palettes (from cluster_cmap_final_updated_9172025.npy)
# ---------------------------------------------------------------------------
CLASS_CMAP: Dict[str, str] = {
    "Astro-Epen": "#E69F00",
    "CN CGE GABA": "#dc08f3",
    "CN LGE GABA": "#D55E00",
    "CN MGE GABA": "#56B4E9",
    "Cx GABA": "#469990",
    "F M GABA": "#000075",
    "F M Glut": "#3cb44b",
    "Immune": "#1227E1",
    "OPC-Oligo": "#009E73",
    "Vascular": "#CC79A7",
    "M Dopa": "#FF008C",
    "CN GABA-Glut": "#07FDE4",
}

CLUSTER_CMAP: Dict[str, str] = {
    "AMY-SLEA-BNST D1 GABA": "#004B00",
    "GPe MEIS2-SOX6 GABA": "#469990",
    "GPe SOX6-CTXND1 GABA": "#bd3b6bc6",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA": "#0727f5",
    "GPi Core": "#ffa203ff",
    "GPi Shell": "#7207f5",
    "GPin-BF Cholinergic GABA": "#800000",
    "OT D1 ICj": "#005E00",
    "STR Cholinergic GABA": "#7955FF",
    "STR D1D2 Hybrid MSN": "#aaffc3",
    "STR SST-ADARB2 GABA": "#AB00F4",
    "STR SST-CHODL GABA": "#008900",
    "STR SST-RSPO2 GABA": "#FFFF00",
    "STRd Cholinergic GABA": "#9C6AFF",
    "STRd D1 Matrix MSN": "#3e0aaeff",
    "STRd D1 Striosome MSN": "#00f3f7ff",
    "STRd D2 Matrix MSN": "#8e0537ff",
    "STRd D2 StrioMat Hybrid MSN": "#D815E6",
    "STRd D2 Striosome MSN": "#06b374ff",
    "STRv D1 MSN": "#dd0101ff",
    "STRv D1 NUDAP MSN": "#8a2be2",
    "STRv D2 MSN": "#b3b606e7",
    "AMY-SLEA-BNST GABA": "#E11267",
    "Astrocyte": "#e6a40aff",
    "B cells": "#59691F",
    "BAM": "#000075",
    "BF SKOR1 Glut": "#B23E43",
    "COP": "#f45442ff",
    "Endo": "#009dff9c",
    "Ependymal": "#8F6B04",
    "ImAstro": "#aaffc3",
    "ImOligo": "#808000",
    "LAMP5-CXCL14 GABA": "#0376E6",
    "LAMP5-LHX6 GABA": "#6C8401",
    "Microglia": "#B02169",
    "Monocyte": "#e6194B",
    "OB Dopa-GABA": "#4658AB",
    "OB FRMD7 GABA": "#3E5DE1",
    "OPC": "#326A3E",
    "Oligo OPALIN": "#d205cfff",
    "Oligo PLEKHG1": "#19f800d2",
    "Pericyte": "#f032e6",
    "SMC": "#b2f705ff",
    "SN EBF2 GABA": "#B96040",
    "SN GATA3-PVALB GABA": "#CC5072",
    "SN SEMA5A GABA": "#B03921",
    "SN SOX6 Dopa": "#AF23A5",
    "SN-VTR CALB1 Dopa": "#9A62B8",
    "SN-VTR GAD2 Dopa": "#8E5BE0",
    "SN-VTR-HTH GATA3-TCF7L2 GABA": "#A86014",
    "STH PVALB-PITX2 Glut": "#CD4A02",
    "STR FS PTHLH-PVALB GABA": "#037BAB",
    "STR LYPD6-RSPO2 GABA": "#e6194B",
    "STR TAC3-PLPP4 GABA": "#f58231",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "#864082",
    "T cells": "#835019",
    "VIP GABA": "#5CB338",
    "VLMC": "#f7810bff",
    "VTR-HTH Glut": "#6B77B0",
    "ZI-HTH GABA": "#7E476D",
}

ASTRO_CMAP: Dict[str, str] = {
    "GP-TH_Astro": "#e6194b",
    "STR_Astro-1": "#c27605",
    "STR_Astro-2": "#ffe119",
    "Ventricle_Astro": "#4363d8",
    "Vascular_Astro": "#4363d8",
    "ImAstro": "#911eb4",
    "WM_Astro": "#42d4f4",
}

REGION_CMAP: Dict[str, str] = {
    "BNST": "#730520ff",
    "Caudate": "#00d0ffff",
    "Ependymal_zone": "#33bfafff",
    "GPe": "#0034f2ff",
    "Gpe": "#0034f2ff",
    "GPi": "#f86a04ff",
    "Gpi": "#f86a04ff",
    "GrayMatter_fibers": "#ffe119",
    "striatopallidal_fibers": "#ffe119",
    "Striatopallidal_fibers": "#ffe119",
    "Internal_Capsule": "#3cb44b",
    "White_matter": "#3cb44b",
    "Putamen": "#f032e6",
    "NAC_shell": "#5d00ffff",
    "NAc_shell": "#5d00ffff",
    "NAC_core": "#bfff45",
    "NAc_core": "#bfff45",
    "Thalamus": "#808000",
    "anterior_commissure": "#be08f5ff",
    "Anterior_commissure": "#be08f5ff",
    "whitematter(Olfactory area)": "#dcbeff",
    "Olfactory_area": "#dcbeff",
    "Olfactory area": "#dcbeff",
    "IsCj": "#aaffc3",
    "Surrounding layers": "#b7bdb9",
}

SHORT_NAME_MAP: Dict[str, str] = {
    "STRd D1 Matrix MSN": "STRd D1 Matrix",
    "STRd D1 Striosome MSN": "STRd D1 Striosome",
    "STRd D2 Matrix MSN": "STRd D2 Matrix",
    "STRd D2 Striosome MSN": "STRd D2 Striosome",
    "STRv D1 MSN": "STRv D1",
    "STRv D2 MSN": "STRv D2",
    "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2",
    "STR D1D2 Hybrid MSN": "STR D1D2",
    "STRv D1 NUDAP MSN": "STRv D1 NUDAP",
    "OT D1 ICj": "OT ICj",
    "GPe MEIS2-SOX6 GABA": "GPe MEIS2-SOX6",
    "AMY-SLEA-BNST GABA": "CN GABA",
    "AMY-SLEA-BNST D1 GABA": "CN D1 GABA",
    "SN SEMA5A GABA": "IP SEMA5A",
    "SN EBF2 GABA": "SN EBF2",
    "OB FRMD7 GABA": "OB FRMD7",
    "OB Dopa-GABA": "OB Dopa-GABA",
    "GPi Shell": "GPi Shell",
    "GPi Core": "GPi Core",
    "SN GATA3-PVALB GABA": "SN GATA3-PVALB",
    "GPe SOX6-CTXND1 GABA": "GPe SOX-CTXND1",
    "ZI-HTH GABA": "ZI-HTH GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA": "F M GATA3-TCF7L2",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA": "CN LHX6-GBX1",
    "VIP GABA": "VIP",
    "LAMP5-CXCL14 GABA": "LAMP5-CXCL14",
    "STR SST-CHODL GABA": "STR SST-CHODL",
    "STR SST-RSPO2 GABA": "STR SST-RSPO2",
    "STR LYPD6-RSPO2 GABA": "STR LYPD6-RSPO2",
    "STR SST-ADARB2 GABA": "STR SST-ADARB2",
    "LAMP5-LHX6 GABA": "LAMP5-LHX6",
    "STR FS PTHLH-PVALB GABA": "STR PTHLH-PVALB",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "STR-BF TAC3-LHX8",
    "GPin-BF Cholinergic GABA": "GPin-BF Chol",
    "STR Cholinergic GABA": "STR Chol",
    "STRd Cholinergic GABA": "STRd Chol",
    "SN-VTR GAD2 Dopa": "GAD2 Dopa",
    "SN SOX6 Dopa": "SOX6 Dopa",
    "SN-VTR CALB1 Dopa": "CALB1 Dopa",
    "BF SKOR1 Glut": "BF SKOR1 Glut",
    "VTR-HTH Glut": "VTR-HTH Glut",
    "STH PVALB-PITX2 Glut": "STH PITX2 Glut",
    "OPC": "OPC",
    "COP": "COP",
    "ImOligo": "ImOligo",
    "Oligo PLEKHG1": "Oligo PLEKHG1",
    "Oligo OPALIN": "Oligo OPALIN",
    "ImAstro": "ImAstro",
    "Astrocyte": "Astrocyte",
    "Ependymal": "Ependymal",
    "Microglia": "Microglia",
    "BAM": "BAM",
    "Monocyte": "Monocyte",
    "B cells": "B cell",
    "T cells": "T cell",
    "VLMC": "VLMC",
    "SMC": "SMC",
    "Pericyte": "Pericyte",
    "Endo": "Endo",
}


# ---------------------------------------------------------------------------
# Environment & I/O helpers
# ---------------------------------------------------------------------------
def get_dirs() -> Tuple[Path, Path]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def get_seed() -> int:
    return int(os.environ.get("RP_SEED", "0"))


def write_metrics(out_dir: Path, metrics: dict) -> None:
    import re

    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            v = float(obj)
            return None if (np.isnan(v) or np.isinf(v)) else v
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return obj

    def _slug(s: str) -> str:
        s2 = re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
        return s2 or "k"

    cleaned = _clean(metrics)
    flat: dict = {}

    def _walk(prefix: str, obj) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                sk = _slug(k)
                nxt = f"{prefix}__{sk}" if prefix else sk
                _walk(nxt, v)
        elif not isinstance(obj, list):
            if prefix and prefix not in cleaned and prefix not in flat:
                flat[prefix] = obj

    for top_k, top_v in cleaned.items():
        if isinstance(top_v, dict):
            _walk(_slug(top_k), top_v)

    merged = dict(cleaned)
    merged.update(flat)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Coordinate & contour helpers
# ---------------------------------------------------------------------------
def rotate_coords(xy: np.ndarray, deg: float) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float64)
    if deg == 0.0:
        return arr.copy()
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    rmat = np.array([[c, -s], [s, c]], dtype=np.float64)
    return arr @ rmat


def transform_xy(xy: np.ndarray, sec_label: str) -> np.ndarray:
    meta = MERFISH_SECTIONS[sec_label]
    out = rotate_coords(xy, meta["rot_deg"])
    if meta["reverse_coord"]:
        out = out[:, ::-1].copy()
    return out


def transform_contours(contours: Dict[str, object], sec_label: str) -> Dict[str, List[np.ndarray]]:
    out: Dict[str, List[np.ndarray]] = {}
    for k, v in contours.items():
        if isinstance(v, list):
            out[k] = [transform_xy(np.asarray(a, dtype=np.float64), sec_label) for a in v]
        else:
            out[k] = [transform_xy(np.asarray(v, dtype=np.float64), sec_label)]
    return out


def plot_contours(
    ax,
    contours_tx: Dict[str, List[np.ndarray]],
    lw: float = 0.6,
    color: str = "k",
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    allowed_keys: Optional[Sequence[str]] = None,
) -> None:
    if allowed_keys is None:
        allowed_keys = (
            "Caudate",
            "Putamen",
            "NAC_shell",
            "NAC_core",
            "Gpi",
            "Gpe",
            "GPi",
            "GPe",
            "Internal_Capsule",
            "White_matter",
            "BNST",
            "anterior_commissure",
            "Thalamus",
            "whitematter(Olfactory area)",
            "Olfactory_area",
            "IsCj",
            "Ependymal_zone",
        )
    for k in allowed_keys:
        if k not in contours_tx:
            continue
        for poly in contours_tx[k]:
            if poly.shape[0] < 3:
                continue
            if xlim is not None and ylim is not None:
                m = (
                    (poly[:, 0] >= xlim[0])
                    & (poly[:, 0] <= xlim[1])
                    & (poly[:, 1] >= ylim[0])
                    & (poly[:, 1] <= ylim[1])
                )
                if not np.any(m):
                    continue
                # Split contiguous segments inside zoom box to avoid jump lines
                idx = np.nonzero(m)[0]
                splits = np.where(np.diff(idx) > 1)[0] + 1
                for seg in np.split(idx, splits):
                    if len(seg) >= 2:
                        ax.plot(poly[seg, 0], poly[seg, 1], lw=lw, c=color, zorder=10)
            else:
                ax.plot(poly[:, 0], poly[:, 1], lw=lw, c=color, zorder=10)


def extract_region_contours_from_obs(
    xy_raw: np.ndarray,
    region_labels: np.ndarray,
    regions: Sequence[str],
    grid_step: float = 120.0,
    min_area_px: float = 40.0,
) -> Dict[str, List[np.ndarray]]:
    """Generate clean external region polygons from cell coordinates using cv2.findContours."""
    import cv2

    xy = np.asarray(xy_raw, dtype=np.float64)
    xmin, ymin = xy.min(axis=0) - 3.0 * grid_step
    xmax, ymax = xy.max(axis=0) + 3.0 * grid_step
    nx = int(np.ceil((xmax - xmin) / grid_step)) + 2
    ny = int(np.ceil((ymax - ymin) / grid_step)) + 2
    gx = np.clip(np.floor((xy[:, 0] - xmin) / grid_step).astype(np.int32), 0, nx - 1)
    gy = np.clip(np.floor((xy[:, 1] - ymin) / grid_step).astype(np.int32), 0, ny - 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out: Dict[str, List[np.ndarray]] = {}
    for reg in regions:
        m = region_labels == reg
        if not np.any(m):
            continue
        grid = np.zeros((ny, nx), dtype=np.uint8)
        grid[gy[m], gx[m]] = 255
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel)
        grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in cnts:
            if cv2.contourArea(c) < min_area_px:
                continue
            pts = c[:, 0, :].astype(np.float64)
            pts[:, 0] = pts[:, 0] * grid_step + xmin + 0.5 * grid_step
            pts[:, 1] = pts[:, 1] * grid_step + ymin + 0.5 * grid_step
            pts = np.vstack([pts, pts[0:1]])
            polys.append(pts)
        if polys:
            out[reg] = polys
    return out


# ---------------------------------------------------------------------------
# HDF5 & Zenodo ZIP loaders (low-RAM streaming, flat $RP_DATA_DIR)
# ---------------------------------------------------------------------------
def load_merfish_obs_spatial(
    data_dir: Path,
    sec_label: str,
    use_zenodo_xy_if_available: bool = False,
):
    """Load obs DataFrame + X_spatial (float64) from Dryad MERFISH+ h5ad with AP_level guard."""
    import h5py
    import pandas as pd
    from anndata.io import read_elem

    meta = MERFISH_SECTIONS[sec_label]
    path = data_dir / meta["filename"]
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        xy = np.asarray(f["obsm/X_spatial"][:], dtype=np.float64)
    # Enforce mandatory AP_level guard (swapped in Donor3_AP18 / Donor3_AP34 Dryad obs)
    obs["AP_level_corrected"] = meta["ap_true"]
    obs["section_label"] = sec_label
    obs["local_id_true"] = meta["local_id"]
    if use_zenodo_xy_if_available and meta["in_zenodo"]:
        # AP19 Zenodo contours use Zenodo CSV coords (Dryad X_spatial is in a different frame);
        # AP34 Zenodo CSV has negated y relative to Dryad X_spatial & AP34 contours (Dryad matches contours 1:1).
        if sec_label == "#4, AP19":
            zcsv = load_zenodo_csv(data_dir, sec_label, usecols=["x", "y"])
            if len(zcsv) == len(obs):
                xy = zcsv[["x", "y"]].to_numpy(dtype=np.float64)
    return obs, xy


def load_merfish_gene_matrix(
    data_dir: Path,
    sec_label: str,
    genes: Sequence[str],
    row_indices: Optional[np.ndarray] = None,
    use_raw: bool = False,
) -> np.ndarray:
    """Stream selected gene columns (and optional row subset) from Dryad MERFISH+ h5ad as float64."""
    import h5py
    from anndata.io import read_elem

    meta = MERFISH_SECTIONS[sec_label]
    path = data_dir / meta["filename"]
    with h5py.File(path, "r") as f:
        var = read_elem(f["var"])
        vnames = var.index.astype(str).tolist()
        gmap = {g: i for i, g in enumerate(vnames)}
        gcols = np.array([gmap[g] for g in genes], dtype=np.int64)
        ds = f["obsm/X_raw"] if use_raw else f["X"]
        n_obs = ds.shape[0]
        if row_indices is None:
            out = np.empty((n_obs, len(gcols)), dtype=np.float64)
            step = 100000
            for s in range(0, n_obs, step):
                e = min(s + step, n_obs)
                blk = ds[s:e]
                out[s:e] = blk[:, gcols]
            return out
        else:
            ridx = np.asarray(row_indices, dtype=np.int64)
            out = np.empty((len(ridx), len(gcols)), dtype=np.float64)
            # Stream contiguous chunks covering requested rows to avoid slow HDF5 fancy indexing
            order = np.argsort(ridx, kind="mergesort")
            r_sorted = ridx[order]
            step = 100000
            pos = 0
            n_req = len(r_sorted)
            for s in range(0, n_obs, step):
                e = min(s + step, n_obs)
                p_end = int(np.searchsorted(r_sorted, e, side="left"))
                if p_end > pos:
                    blk = ds[s:e]
                    local_r = r_sorted[pos:p_end] - s
                    out[order[pos:p_end]] = blk[local_r][:, gcols]
                    pos = p_end
                if pos >= n_req:
                    break
            return out


def _find_zip_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [n for n in zf.namelist() if n.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"ZIP member ending with {suffix!r} not found in {zf.filename}")
    return matches[0]


def load_zenodo_contours(data_dir: Path, sec_label: str) -> Dict[str, object]:
    meta = MERFISH_SECTIONS[sec_label]
    if not meta["zenodo_cnt_suffix"]:
        return {}
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        mem = _find_zip_member(zf, meta["zenodo_cnt_suffix"])
        raw = zf.read(mem)
    return np.load(io.BytesIO(raw), allow_pickle=True).item()


def load_zenodo_csv(data_dir: Path, sec_label: str, usecols: Optional[Sequence[str]] = None):
    import pandas as pd

    meta = MERFISH_SECTIONS[sec_label]
    if not meta["zenodo_csv_suffix"]:
        raise ValueError(f"Section {sec_label} has no Zenodo spatial CSV")
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        mem = _find_zip_member(zf, meta["zenodo_csv_suffix"])
        with zf.open(mem) as fh:
            if usecols is None:
                return pd.read_csv(fh, index_col=0, low_memory=False)
            return pd.read_csv(fh, usecols=list(usecols), low_memory=False)


def load_zenodo_astrocyte_data(
    data_dir: Path,
    out_dir: Path,
    which: str = "final",
    genes: Optional[Sequence[str]] = None,
    load_umap: bool = False,
    load_spatial: bool = False,
    load_x_zscore: bool = False,
    load_log_count: bool = False,
    load_x_raw: bool = False,
) -> dict:
    """Extract Zenodo astrocyte .h5ad to $TMPDIR/$RP_OUT_DIR, read needed fields, and delete temp file."""
    import h5py
    from anndata.io import read_elem

    suffix = (
        "final_filtered_adata_customCluster.h5ad"
        if which == "final"
        else "astrocyte_subclustering.h5ad"
    )
    zpath = data_dir / ZENODO_ZIP_NAME
    tmp_root = Path(os.environ.get("TMPDIR", str(out_dir)))
    tmp_root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="rp_astro_", suffix=".h5ad", dir=str(tmp_root))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            mem = _find_zip_member(zf, suffix)
            with zf.open(mem) as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
        res = {}
        with h5py.File(tmp_path, "r") as f:
            obs = read_elem(f["obs"])
            var = read_elem(f["var"])
            res["obs"] = obs
            res["var_names"] = var.index.astype(str).tolist()
            if load_umap and "obsm/X_umap" in f:
                res["X_umap"] = np.asarray(f["obsm/X_umap"][:], dtype=np.float64)
            if load_spatial and "obsm/X_spatial" in f:
                res["X_spatial"] = np.asarray(f["obsm/X_spatial"][:], dtype=np.float64)
            gcols = None
            if genes is not None:
                gmap = {g: i for i, g in enumerate(res["var_names"])}
                gcols = np.array([gmap[g] for g in genes], dtype=np.int64)
            if load_x_zscore:
                X = np.asarray(f["X"][:], dtype=np.float64)
                res["X"] = X[:, gcols] if gcols is not None else X
            if load_log_count:
                lc = np.asarray(f["layers/log_count"][:], dtype=np.float64)
                res["log_count"] = lc[:, gcols] if gcols is not None else lc
            if load_x_raw:
                xr = np.asarray(f["layers/X_raw"][:], dtype=np.float64)
                res["X_raw"] = xr[:, gcols] if gcols is not None else xr
        return res
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# Allen HMBA human snRNA-seq O(1) LUT streaming loader
# ---------------------------------------------------------------------------
def load_hmba_snrna_genes(
    data_dir: Path,
    target_genes: Sequence[str],
    target_groups: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Stream selected genes (log2(CPM+1) values as float64) and Group labels from HMBA human snRNA-seq.

    Returns (expr_log2_cpm1 [n_sel, n_genes], groups [n_sel], found_genes).
    """
    import h5py
    import pandas as pd
    from anndata.io import read_elem

    tsets = pd.read_csv(data_dir / "hmba_cluster_annotation_term_set.csv")
    terms = pd.read_csv(data_dir / "hmba_cluster_annotation_term.csv")
    cl_to_term = pd.read_csv(data_dir / "hmba_cluster_to_cluster_annotation_membership.csv")
    c2c = pd.read_csv(data_dir / "hmba_cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])

    grp_ts = tsets.loc[tsets["name"].str.lower() == "group", "label"].iloc[0]
    grp_terms = terms.loc[terms["cluster_annotation_term_set_label"] == grp_ts, ["label", "name"]].rename(
        columns={"label": "cluster_annotation_term_label", "name": "Group"}
    )
    cl_grp = cl_to_term.merge(grp_terms, on="cluster_annotation_term_label")[["cluster_alias", "Group"]]
    c2g = c2c.merge(cl_grp, on="cluster_alias")[["cell_label", "Group"]]
    c2g_map = dict(zip(c2g["cell_label"].values, c2g["Group"].values))

    with h5py.File(data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad", "r") as f:
        h_obs = read_elem(f["obs"])
        h_var = read_elem(f["var"])
        syms = h_var["gene_symbol"].astype(str).values
        gmap = {}
        for idx, s in enumerate(syms):
            if s not in gmap:
                gmap[s] = idx
        found_genes = [g for g in target_genes if g in gmap]
        gcols = [gmap[g] for g in found_genes]

        groups_all = pd.Series(h_obs.index.astype(str)).map(c2g_map).fillna("").to_numpy(dtype=object)
        if target_groups is not None:
            keep_mask = np.isin(groups_all, list(target_groups))
        else:
            keep_mask = groups_all != ""
        keep_rows = np.nonzero(keep_mask)[0]
        row_to_out = np.full(len(groups_all), -1, dtype=np.int32)
        row_to_out[keep_rows] = np.arange(len(keep_rows), dtype=np.int32)

        indptr = f["X/indptr"][:]
        data_ds = f["X/data"]
        idx_ds = f["X/indices"]
        lut = np.full(len(syms), -1, dtype=np.int16)
        for k, col in enumerate(gcols):
            lut[col] = k

        out = np.zeros((len(keep_rows), len(found_genes)), dtype=np.float64)
        n_obs = len(groups_all)
        chunk = 100000
        for s in range(0, n_obs, chunk):
            e = min(s + chunk, n_obs)
            if not np.any(keep_mask[s:e]):
                continue
            p0, p1 = int(indptr[s]), int(indptr[e])
            if p1 == p0:
                continue
            ci = idx_ds[p0:p1]
            ck = lut[ci]
            m = ck >= 0
            if not np.any(m):
                continue
            pos = np.nonzero(m)[0] + p0
            rows = np.searchsorted(indptr[s:e + 1], pos, side="right") - 1 + s
            orows = row_to_out[rows]
            valid = orows >= 0
            if not np.any(valid):
                continue
            cd = data_ds[p0:p1][m][valid]
            out[orows[valid], ck[m][valid]] = cd

    return out, groups_all[keep_rows], found_genes


def log2_cpm1_to_ln_cp10k1(x_log2_cpm1: np.ndarray) -> np.ndarray:
    """Convert ABC Atlas log2(CPM+1) to standard Scanpy ln(1 + CP10K)."""
    cpm = np.expm1(np.asarray(x_log2_cpm1, dtype=np.float64) * np.log(2.0))
    return np.log1p(np.maximum(cpm, 0.0) / 100.0)


def log2_cpm1_to_ln_cpm1(x_log2_cpm1: np.ndarray) -> np.ndarray:
    """Convert ABC Atlas log2(CPM+1) to natural log ln(CPM+1)."""
    return np.asarray(x_log2_cpm1, dtype=np.float64) * np.log(2.0)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def add_scalebar(
    ax,
    x_pos: float,
    y_pos: float,
    length_um: float,
    label: str = "",
    lw: float = 2.5,
    color: str = "k",
    fontsize: float = 8.0,
    text_dy: float = 0.0,
) -> None:
    ax.plot([x_pos, x_pos + length_um], [y_pos, y_pos], color=color, lw=lw, solid_capstyle="butt", zorder=20)
    if label:
        ax.text(
            x_pos + 0.5 * length_um,
            y_pos + text_dy,
            label,
            ha="center",
            va="bottom" if text_dy <= 0 else "top",
            fontsize=fontsize,
            color=color,
            zorder=20,
        )
