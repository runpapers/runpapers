# SPDX-License-Identifier: MIT
"""Shared clean-room helpers for Track 1 recipes (Figures 1, 2, S1-S7)."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Iterable

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

# Canonical 60-cell-type palette (cluster_cmap_final_updated_9172025.npy,
# md5:c460d26db38b5c98488dc8c9f10a5c9d), keyed by Dryad obs['Group'] names.
CLUSTER_CMAP: dict[str, str] = {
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

# Main 12-class palette (Figs 1B, 1G, 2C, S2A, S6B).
CLASS_CMAP: dict[str, str] = {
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
    "M Dopa": "#FF008C",
    "CN GABA-Glut": "#13FD07",
}

# Subregion barplot 12-class palette matching Figure S6A.
CLASS_CMAP_S6A: dict[str, str] = {
    "Astro-Epen": "#E69F00",
    "CN CGE GABA": "#dc08f3",
    "CN LGE GABA": "#D55E00",
    "CN MGE GABA": "#56B4E9",
    "Cx GABA": "#469990",
    "F M GABA": "#000075",
    "F M Glut": "#ffe600",
    "Immune": "#1227E1",
    "OPC-Oligo": "#009E73",
    "Vascular": "#CC79A7",
    "M Dopa": "#FF008C",
    "CN GABA-Glut": "#02FFE1",
}

# 2025 Dryad/Zenodo Group name -> 2026 published full name (Table S2).
PREPRINT_TO_FINAL_GROUP: dict[str, str] = {
    "STRd D2 Matrix MSN": "STRd D2 Matrix SPN",
    "STRd D1 Matrix MSN": "STRd D1 Matrix SPN",
    "STRd D2 Striosome MSN": "STRd D2 Striosome SPN",
    "STR D1D2 Hybrid MSN": "STR D1D2 eSPN",
    "STRv D1 MSN": "STRv D1 SPN",
    "STRd D1 Striosome MSN": "STRd D1 Striosome SPN",
    "STRv D1 NUDAP MSN": "STRv D1 NUDAP eSPN",
    "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2-HTR7 SPN",
    "STRv D2 MSN": "STRv D2 SPN",
    "OT D1 ICj": "OT ICj Granule",
    "GPi Shell": "GPi Shell GABA-Glut",
    "GPi Core": "GPi Core GABA",
    "SN EBF2 GABA": "IP EBF2 GABA",
    "SN SEMA5A GABA": "IP SEMA5A GABA",
    "B cells": "B cell",
    "T cells": "T cell",
}
FINAL_TO_PREPRINT_GROUP: dict[str, str] = {
    v: k for k, v in PREPRINT_TO_FINAL_GROUP.items()
}

# 2025 Dryad/Zenodo Group name -> Table S2 short display name.
GROUP_SHORT_NAME: dict[str, str] = {
    "STRd D2 Matrix MSN": "STRd D2 Matrix",
    "STRd D1 Matrix MSN": "STRd D1 Matrix",
    "STRd D2 Striosome MSN": "STRd D2 Striosome",
    "STR D1D2 Hybrid MSN": "STR D1D2",
    "STRv D1 MSN": "STRv D1",
    "STRd D1 Striosome MSN": "STRd D1 Striosome",
    "STRv D1 NUDAP MSN": "STRv D1 NUDAP",
    "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2",
    "STRv D2 MSN": "STRv D2",
    "OT D1 ICj": "OT ICj",
    "GPe MEIS2-SOX6 GABA": "GPe MEIS2-SOX6",
    "VIP GABA": "VIP",
    "LAMP5-CXCL14 GABA": "LAMP5-CXCL14",
    "STR FS PTHLH-PVALB GABA": "STR PTHLH-PVALB",
    "STR SST-CHODL GABA": "STR SST-CHODL",
    "STR TAC3-PLPP4 GABA": "STR TAC3",
    "STR LYPD6-RSPO2 GABA": "STR LYPD6-RSPO2",
    "GPin-BF Cholinergic GABA": "GPin-BF Chol",
    "STR SST-RSPO2 GABA": "STR SST-RSPO2",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "STR-BF TAC3-LHX8",
    "LAMP5-LHX6 GABA": "LAMP5-LHX6",
    "STRd Cholinergic GABA": "STRd Chol",
    "STR SST-ADARB2 GABA": "STR SST-ADARB2",
    "STR Cholinergic GABA": "STR Chol",
    "GPi Shell": "GPi Shell",
    "BF SKOR1 Glut": "BF SKOR1 Glut",
    "VTR-HTH Glut": "VTR-HTH Glut",
    "STH PVALB-PITX2 Glut": "STH PITX2 Glut",
    "GPi Core": "GPi Core",
    "AMY-SLEA-BNST D1 GABA": "CN D1 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA": "CN LHX6-GBX1",
    "GPe SOX6-CTXND1 GABA": "GPe SOX6-CTXND1",
    "SN EBF2 GABA": "IP EBF2",
    "AMY-SLEA-BNST GABA": "CN GABA",
    "ZI-HTH GABA": "ZI-HTH GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA": "F M GATA3-TCF7L2",
    "SN SEMA5A GABA": "IP SEMA5A",
    "SN GATA3-PVALB GABA": "SN GATA3-PVALB",
    "OB FRMD7 GABA": "OB FRMD7",
    "OB Dopa-GABA": "OB Dopa-GABA",
    "SN SOX6 Dopa": "SOX6 Dopa",
    "SN-VTR CALB1 Dopa": "CALB1 Dopa",
    "SN-VTR GAD2 Dopa": "GAD2 Dopa",
    "OPC": "OPC",
    "Oligo OPALIN": "Oligo OPALIN",
    "COP": "COP",
    "ImOligo": "ImOligo",
    "Oligo PLEKHG1": "Oligo PLEKHG1",
    "ImAstro": "ImAstro",
    "Astrocyte": "Astrocyte",
    "Ependymal": "Ependymal",
    "Pericyte": "Pericyte",
    "Endo": "Endo",
    "VLMC": "VLMC",
    "SMC": "SMC",
    "Microglia": "Microglia",
    "B cells": "B cell",
    "BAM": "BAM",
    "T cells": "T cell",
    "Monocyte": "Monocyte",
}

PREPRINT_TO_FINAL_SUBCLASS: dict[str, str] = {
    "ACx MEIS2 GABA": "OB MEIS2 GABA",
    "SN PAX7 GABA": "IP PAX7 GABA",
    "STR D1 MSN": "STR D1 SPN",
    "STR D2 MSN": "STR D2 SPN",
    "STR Hybrid MSN": "STR Eccentric SPN",
}
FINAL_TO_PREPRINT_SUBCLASS: dict[str, str] = {
    **{v: k for k, v in PREPRINT_TO_FINAL_SUBCLASS.items()},
    "OT Granule GABA": "OT Granular GABA",
}

# Canonical 6 MERFISH+ sections (exact Dryad filenames, overriding swapped
# obs['AP_level'] on Donor3_AP18 and Donor3_AP34).
MERFISH_SAMPLES: list[dict[str, object]] = [
    {
        "key": "d3_ap18",
        "label": "#3, AP18",
        "short": "AP18_d3",
        "donor": "Donor_3924_anterior",
        "ap": "18a",
        "filename": "Donor3_AP18_MERFSIH_adata.h5ad",
        "rot_deg": 45.0,
        "reverse_coord": True,
        "invert_x": False,
        "invert_y": True,
        "posterior": False,
        "zenodo_dir": "AP18a_MERFISH",
        "zenodo_csv": "GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt": "spatialModule_Contourcoord.npy",
    },
    {
        "key": "d1_ap18",
        "label": "#1, AP18",
        "short": "AP18_d1",
        "donor": "Donor_1311_anterior",
        "ap": "18a",
        "filename": "Donor1_AP18_MERFSIH_adata.h5ad",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
        "posterior": False,
        "zenodo_dir": None,
        "zenodo_csv": None,
        "zenodo_cnt": None,
    },
    {
        "key": "d4_ap19",
        "label": "#4, AP19",
        "short": "AP19_d4",
        "donor": "Donor_2724_anterior",
        "ap": "19a",
        "filename": "Donor4_AP19_MERFSIH_adata.h5ad",
        "rot_deg": -45.0,
        "reverse_coord": True,
        "invert_x": True,
        "invert_y": True,
        "posterior": False,
        "zenodo_dir": "AP19a_MERFISH",
        "zenodo_csv": "GroupLevelspatialModule_MatrixStriosome_included_cleaned_final.csv",
        "zenodo_cnt": "spatialModule_Contourcoord.npy",
    },
    {
        "key": "d4_ap26",
        "label": "#4, AP26",
        "short": "AP26_d4",
        "donor": "Donor_2724_posterior",
        "ap": "26a",
        "filename": "Donor4_AP26_MERFSIH_adata.h5ad",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
        "posterior": True,
        "zenodo_dir": "AP26a_MERFISH",
        "zenodo_csv": "GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt": "spatialModule_Contourcoord.npy",
    },
    {
        "key": "d3_ap34",
        "label": "#3, AP34",
        "short": "AP34_d3",
        "donor": "Donor_3924_posterior",
        "ap": "34a",
        "filename": "Donor3_AP34_MERFSIH_adata.h5ad",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
        "posterior": True,
        "zenodo_dir": None,
        "zenodo_csv": None,
        "zenodo_cnt": None,
    },
    {
        "key": "d1_ap34",
        "label": "#1, AP34",
        "short": "AP34_d1",
        "donor": "Donor_1311_posterior",
        "ap": "34a",
        "filename": "Donor1_AP34_MERFSIH_adata.h5ad",
        "rot_deg": 0.0,
        "reverse_coord": False,
        "invert_x": False,
        "invert_y": True,
        "posterior": True,
        "zenodo_dir": "AP34a_MERFISH",
        "zenodo_csv": "GroupLevelspatialModule_MatrixStriosome_included_cleaned_ver2.csv",
        "zenodo_cnt": "spatialModule_Contourcoord_BNST_Modified.npy",
    },
]
MERFISH_BY_KEY: dict[str, dict[str, object]] = {s["key"]: s for s in MERFISH_SAMPLES}

# Canonical 3 Stereo-seq sections (mapping Donor3_AP19_Stereoseq -> Donor #4 AP19).
STEREOSEQ_SAMPLES: list[dict[str, object]] = [
    {
        "key": "d4_ap19",
        "label": "#4, AP19",
        "donor": "Donor_2724_anterior",
        "ap": "19a",
        "chip": "chip5",
        "filename": "Donor3_AP19_Stereoseq_adata.h5ad",
    },
    {
        "key": "d1_ap18",
        "label": "#1, AP18",
        "donor": "Donor_1311_anterior",
        "ap": "18a",
        "chip": "chip34",
        "filename": "Donor1_AP18_Stereoseq_adata.h5ad",
    },
    {
        "key": "d2_ap21",
        "label": "#2, AP21",
        "donor": "Donor_5129_anterior",
        "ap": "21a",
        "chip": "chip11",
        "filename": "Donor2_AP21_Stereoseq_adata.h5ad",
    },
]
STEREOSEQ_BY_KEY: dict[str, dict[str, object]] = {
    s["key"]: s for s in STEREOSEQ_SAMPLES
}

SPN_GROUPS: list[str] = [
    "STRd D2 Matrix MSN",
    "STRd D2 Striosome MSN",
    "STRd D1 Matrix MSN",
    "STRd D1 Striosome MSN",
    "STRv D2 MSN",
    "STR D1D2 Hybrid MSN",
    "STRv D1 MSN",
    "STRv D1 NUDAP MSN",
    "STRd D2 StrioMat Hybrid MSN",
]

GP_GROUPS: list[str] = [
    "GPe MEIS2-SOX6 GABA",
    "GPe SOX6-CTXND1 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "GPin-BF Cholinergic GABA",
    "GPi Core",
    "GPi Shell",
]

ZENODO_ZIP_NAME = "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025.zip"


def get_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def to_final_group(name: str) -> str:
    return PREPRINT_TO_FINAL_GROUP.get(name, name)


def to_short_group(name: str) -> str:
    return GROUP_SHORT_NAME.get(name, name)


def read_h5_col(group, col: str):
    import h5py
    import numpy as np

    obj = group[col]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = [
            x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in obj["categories"][:]
        ]
        codes = obj["codes"][:]
        return np.array([cats[c] if c >= 0 else "" for c in codes], dtype=object)
    arr = obj[:]
    if arr.dtype.kind in ("S", "O"):
        return np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr],
            dtype=object,
        )
    return arr


def rotate_xy(xy, deg: float):
    import numpy as np

    if deg == 0.0:
        return xy.astype(np.float64, copy=True)
    rad = np.deg2rad(deg)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float64)
    return np.matmul(xy.astype(np.float64), rot)


def transform_xy(xy, rot_deg: float, reverse_coord: bool):
    out = rotate_xy(xy, rot_deg)
    if reverse_coord:
        out = out[:, ::-1]
    return out


def transform_contours(cnt_dict: dict, rot_deg: float, reverse_coord: bool) -> dict:
    out = {}
    for k, v in cnt_dict.items():
        if isinstance(v, list):
            out[k] = [transform_xy(arr, rot_deg, reverse_coord) for arr in v]
        else:
            out[k] = transform_xy(v, rot_deg, reverse_coord)
    return out


def load_merfish_obs(
    data_dir: Path,
    sample_key: str,
    cols: Iterable[str],
    need_spatial: bool = False,
    need_umap: bool = False,
) -> dict:
    import h5py
    import numpy as np

    info = MERFISH_BY_KEY[sample_key]
    fp = data_dir / str(info["filename"])
    out = {}
    with h5py.File(fp, "r") as f:
        obs = f["obs"]
        for c in cols:
            if c == "AP_level":
                # Mandatory Wave 0a guard: override swapped Donor3 AP_level.
                n_obs = len(obs["_index"])
                out[c] = np.full(n_obs, str(info["ap"]), dtype=object)
            else:
                out[c] = read_h5_col(obs, c)
        if need_spatial:
            out["X_spatial"] = f["obsm"]["X_spatial"][:].astype(np.float64)
        if need_umap:
            out["X_umap"] = f["obsm"]["X_umap"][:].astype(np.float64)
    return out


def load_merfish_gene_names(data_dir: Path, sample_key: str = "d4_ap19") -> list[str]:
    import h5py

    fp = data_dir / str(MERFISH_BY_KEY[sample_key]["filename"])
    with h5py.File(fp, "r") as f:
        return list(read_h5_col(f["var"], "_index"))


def load_zenodo_member_bytes(data_dir: Path, suffix: str) -> bytes:
    zpath = data_dir / ZENODO_ZIP_NAME
    with zipfile.ZipFile(zpath, "r") as zf:
        matches = [m for m in zf.namelist() if m.endswith(suffix)]
        if not matches:
            raise FileNotFoundError(f"Zenodo member ending with {suffix!r} not found")
        return zf.read(matches[0])


def load_zenodo_csv_xy_and_contours(data_dir: Path, sample_key: str):
    """Load exact Zenodo spatial CSV (x, y) and spatialModule_Contourcoord*.npy.

    Note: On d1_ap34 (Donor1_AP34), Dryad obsm['X_spatial'] already matches the
    Zenodo spatialModule_Contourcoord_BNST_Modified.npy frame while the Zenodo
    CSV stores negated y; returning xy=None on d1_ap34 keeps cells aligned to contours.
    """
    import numpy as np
    import pandas as pd

    info = MERFISH_BY_KEY[sample_key]
    zdir = info["zenodo_dir"]
    if not zdir:
        return None, None
    cnt_bytes = load_zenodo_member_bytes(data_dir, f"{zdir}/{info['zenodo_cnt']}")
    cnt = np.load(io.BytesIO(cnt_bytes), allow_pickle=True).item()
    if sample_key == "d1_ap34":
        return None, cnt
    csv_bytes = load_zenodo_member_bytes(data_dir, f"{zdir}/{info['zenodo_csv']}")
    df = pd.read_csv(io.BytesIO(csv_bytes), usecols=["x", "y"])
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    return xy, cnt


def extract_contours_from_mask_points(
    xy,
    labels,
    target_labels: Iterable[str],
    grid_step: float = 120.0,
    min_area_px: float = 15.0,
    dilate_px: int = 2,
) -> dict[str, list]:
    """Generate clean closed polygon contours via cv2.findContours for sections without Zenodo .npy."""
    import cv2
    import numpy as np

    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    pad = 5
    nx = int(np.ceil((xmax - xmin) / grid_step)) + 2 * pad + 1
    ny = int(np.ceil((ymax - ymin) / grid_step)) + 2 * pad + 1
    ix = np.clip(((xy[:, 0] - xmin) / grid_step).astype(int) + pad, 0, nx - 1)
    iy = np.clip(((xy[:, 1] - ymin) / grid_step).astype(int) + pad, 0, ny - 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    out: dict[str, list] = {}
    for lbl in target_labels:
        m = labels == lbl
        if not np.any(m):
            continue
        grid = np.zeros((ny, nx), dtype=np.uint8)
        grid[iy[m], ix[m]] = 255
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel)
        grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            if cv2.contourArea(c) < min_area_px:
                continue
            pts = c[:, 0, :].astype(np.float64)
            pts[:, 0] = (pts[:, 0] - pad) * grid_step + xmin
            pts[:, 1] = (pts[:, 1] - pad) * grid_step + ymin
            # Close loop
            pts = np.vstack([pts, pts[0:1]])
            polys.append(pts)
        if polys:
            out[lbl] = polys
    return out


def stereoseq_ap19_tissue_mask(
    data_dir: Path,
    xy_ss_raw,
    sm_ss,
    grid_step: float = 200.0,
    dilate_px: int = 6,
):
    """Return boolean mask of Donor #4 AP19 Stereo-seq cells inside the outer tissue contour.

    Dryad Donor3_AP19_Stereoseq_adata.h5ad (913,599 cells) is pre-crop and retains off-tissue
    chip-border cells in the upper-right triangle outside the tissue slice. Registering the
    adjacent AP19a Zenodo spatialModule_Contourcoord.npy polygons onto Stereo-seq AP19 via the
    four shared anatomical landmarks (Caudate, Putamen, NAC, Ependymal_zone) yields the exact
    outer tissue contour polygon.
    """
    import cv2
    import numpy as np

    _, z_cnt = load_zenodo_csv_xy_and_contours(data_dir, "d4_ap19")
    if not z_cnt:
        return np.ones(len(xy_ss_raw), dtype=bool)

    def _cmed(keys):
        pts = np.vstack(
            [np.vstack(z_cnt[k]) if isinstance(z_cnt[k], list) else z_cnt[k] for k in keys]
        )
        return np.median(pts, axis=0)

    src_pts = np.array(
        [
            _cmed(["Caudate"]),
            _cmed(["Putamen"]),
            _cmed(["NAC_shell", "NAC_core"]),
            _cmed(["Ependymal_zone"]),
        ],
        dtype=np.float64,
    )
    dst_pts = np.array(
        [
            np.median(xy_ss_raw[sm_ss == "Caudate"], axis=0),
            np.median(xy_ss_raw[sm_ss == "Putamen"], axis=0),
            np.median(xy_ss_raw[sm_ss == "NAC"], axis=0),
            np.median(xy_ss_raw[sm_ss == "ependymal_zone"], axis=0),
        ],
        dtype=np.float64,
    )
    X_des = np.hstack([src_pts, np.ones((len(src_pts), 1), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(X_des, dst_pts, rcond=None)

    xmin = float(min(0.0, xy_ss_raw[:, 0].min()))
    ymin = float(min(0.0, xy_ss_raw[:, 1].min()))
    xmax = float(max(62000.0, xy_ss_raw[:, 0].max()))
    ymax = float(max(44000.0, xy_ss_raw[:, 1].max()))
    nx = int(np.ceil((xmax - xmin) / grid_step)) + 10
    ny = int(np.ceil((ymax - ymin) / grid_step)) + 10
    mask = np.zeros((ny, nx), dtype=np.uint8)
    for v in z_cnt.values():
        polys = v if isinstance(v, list) else [v]
        for arr in polys:
            p = arr @ coef[:2] + coef[2]
            px = np.round((p[:, 0] - xmin) / grid_step).astype(np.int32)
            py = np.round((p[:, 1] - ymin) / grid_step).astype(np.int32)
            cv2.fillPoly(mask, [np.column_stack([px, py])], 255)

    mask_closed = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    )
    cnts, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_filled = np.zeros_like(mask_closed)
    cv2.drawContours(mask_filled, cnts, -1, 255, thickness=cv2.FILLED)
    if dilate_px > 0:
        mask_filled = cv2.dilate(
            mask_filled,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
            ),
        )
    ix = np.clip(np.round((xy_ss_raw[:, 0] - xmin) / grid_step).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.round((xy_ss_raw[:, 1] - ymin) / grid_step).astype(np.int32), 0, ny - 1)
    return mask_filled[iy, ix] > 0


def plot_contours(ax, cnt_dict: dict, lw: float = 0.6, color: str = "k", keys=None, zorder: int = 5):
    if not cnt_dict:
        return
    use_keys = keys if keys is not None else list(cnt_dict.keys())
    for k in use_keys:
        if k not in cnt_dict:
            continue
        v = cnt_dict[k]
        if isinstance(v, list):
            for arr in v:
                if len(arr) >= 2:
                    ax.plot(arr[:, 0], arr[:, 1], lw=lw, c=color, zorder=zorder)
        elif hasattr(v, "ndim") and v.ndim == 2 and len(v) >= 2:
            ax.plot(v[:, 0], v[:, 1], lw=lw, c=color, zorder=zorder)


def load_hmba_human_annotations(data_dir: Path):
    """Return DataFrame indexed by cell_label with donor_label, Class, Subclass, Group."""
    import pandas as pd

    meta = pd.read_csv(
        data_dir / "hmba_human_cell_metadata.csv",
        usecols=["cell_label", "donor_label"],
    )
    c2c = pd.read_csv(
        data_dir / "hmba_cell_to_cluster_membership.csv",
        usecols=["cell_label", "cluster_alias"],
    )
    c2t = pd.read_csv(
        data_dir / "hmba_cluster_to_cluster_annotation_membership.csv",
        usecols=["cluster_alias", "cluster_annotation_term_set_name", "cluster_annotation_term_name"],
    )
    df = meta.merge(c2c, on="cell_label", how="inner")
    for lvl in ("Neighborhood", "Class", "Subclass", "Group"):
        sub = c2t[c2t["cluster_annotation_term_set_name"] == lvl].drop_duplicates("cluster_alias")
        mp = dict(zip(sub["cluster_alias"], sub["cluster_annotation_term_name"]))
        df[lvl] = df["cluster_alias"].map(mp)
    return df


def compute_hmba_snrna_means_log1p_1e4(
    data_dir: Path,
    target_genes: list[str],
    level: str = "Subclass",
    chunk_size: int = 40000,
):
    """Stream HMBA-10xMultiome-BG-Human-log2.h5ad via h5py CSR chunks.

    HMBA-10xMultiome-BG-Human-log2.h5ad stores log2(CPM+1) in X.
    Converting back to linear CPM (2**X - 1), restricting to target_genes,
    re-normalizing to target_sum=1e4 + log1p matches the authors'
    MERFISH__integration_correlation_to_Allen_snRNAseq_mainFig2.ipynb pipeline.
    Returns (means_df, counts_series, matched_genes).
    """
    import h5py
    import numpy as np
    import pandas as pd

    ann = load_hmba_human_annotations(data_dir).set_index("cell_label")
    fp = data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad"
    with h5py.File(fp, "r") as f:
        obs_ids = read_h5_col(f["obs"], "cell_label")
        var_syms = read_h5_col(f["var"], "gene_symbol")
        sym_to_idx = {}
        for i, s in enumerate(var_syms):
            if s not in sym_to_idx:
                sym_to_idx[s] = i
        matched = [g for g in target_genes if g in sym_to_idx]
        col_indices = np.array([sym_to_idx[g] for g in matched], dtype=np.int64)
        n_g = len(matched)
        lut = np.full(len(var_syms), -1, dtype=np.int32)
        lut[col_indices] = np.arange(n_g, dtype=np.int32)

        labels = ann[level].reindex(obs_ids).to_numpy(dtype=object)
        valid_mask = pd.notna(labels)
        uniq_labels = sorted(pd.unique(labels[valid_mask]).tolist())
        lbl_to_id = {lb: i for i, lb in enumerate(uniq_labels)}
        lbl_ids = np.array([lbl_to_id.get(lb, -1) for lb in labels], dtype=np.int32)

        sums = np.zeros((len(uniq_labels), n_g), dtype=np.float64)
        counts = np.zeros(len(uniq_labels), dtype=np.int64)

        X_grp = f["X"]
        indptr = X_grp["indptr"][:]
        indices_ds = X_grp["indices"]
        data_ds = X_grp["data"]
        n_obs = len(obs_ids)

        for i0 in range(0, n_obs, chunk_size):
            i1 = min(n_obs, i0 + chunk_size)
            c_lbl = lbl_ids[i0:i1]
            if np.all(c_lbl < 0):
                continue
            p0, p1 = int(indptr[i0]), int(indptr[i1])
            local_indptr = indptr[i0 : i1 + 1] - p0
            idx_chunk = indices_ds[p0:p1]
            dat_chunk = data_ds[p0:p1]
            mapped = lut[idx_chunk]
            keep = mapped >= 0

            # Build dense chunk (chunk_size x n_g) of linear CPM = 2^x - 1
            n_c = i1 - i0
            mat = np.zeros((n_c, n_g), dtype=np.float64)
            if np.any(keep):
                row_ids = np.repeat(np.arange(n_c, dtype=np.int32), np.diff(local_indptr))
                r_k = row_ids[keep]
                c_k = mapped[keep]
                v_k = np.expm1(dat_chunk[keep].astype(np.float64) * np.log(2.0))
                mat[r_k, c_k] = v_k

            row_sums = mat.sum(axis=1, keepdims=True)
            nz = row_sums[:, 0] > 0
            mat[nz] = np.log1p(mat[nz] * (1e4 / row_sums[nz]))

            for lid in np.unique(c_lbl):
                if lid < 0:
                    continue
                m = c_lbl == lid
                sums[lid] += mat[m].sum(axis=0)
                counts[lid] += int(m.sum())

    means = np.divide(sums, np.maximum(counts[:, None], 1))
    means_df = pd.DataFrame(means, index=uniq_labels, columns=matched)
    counts_ser = pd.Series(counts, index=uniq_labels)
    return means_df, counts_ser, matched


def write_metrics(out_dir: Path, metrics: dict) -> None:
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)


def save_figure(out_dir: Path, recipe_id: str, fig, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(out_dir / f"{recipe_id}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def annotate_stereoseq_classes_from_hmba(
    data_dir: Path,
    ss_sample_key: str = "d4_ap19",
    min_ngenes: int = 138,
    allowed_classes: list[str] | None = None,
    chunk_size: int = 50000,
):
    """Map Stereo-seq cells to HMBA major Classes via cosine/Pearson correlation to snRNA-seq centroids.

    Dryad Stereo-seq .h5ad files do not store precomputed Class or X_umap columns.
    Following STAR Methods (MapMyCells to Allen HMBA taxonomy), we compute Allen HMBA
    Class mean log1p(1e4) expression across the shared MERFISH+ 672-gene marker panel,
    z-score genes across classes, and assign each QC-filtered Stereo-seq cell to its
    highest-correlating Class. Returns (cell_indices, pred_classes, X_shared_log1p, matched_genes, sn_means).
    """
    import h5py
    import numpy as np

    merfish_genes = load_merfish_gene_names(data_dir, "d4_ap19")
    sn_means, _, matched_hmba = compute_hmba_snrna_means_log1p_1e4(
        data_dir, merfish_genes, level="Class"
    )
    if allowed_classes is not None:
        keep_cls = [c for c in allowed_classes if c in sn_means.index]
        sn_means = sn_means.loc[keep_cls]

    ss_fp = data_dir / str(STEREOSEQ_BY_KEY[ss_sample_key]["filename"])
    with h5py.File(ss_fp, "r") as f:
        ss_genes = read_h5_col(f["var"], "Gene")
        ng = read_h5_col(f["obs"], "NGenes").astype(np.float64)
        n_obs = len(ng)
        keep_cells = np.where(ng >= min_ngenes)[0]

        # Build mapping from Stereo-seq var idx -> matched gene index (summing isoforms)
        ss_gene_to_cols: dict[str, list[int]] = {}
        for idx, gn in enumerate(ss_genes):
            ss_gene_to_cols.setdefault(str(gn), []).append(idx)
        shared_genes = [g for g in matched_hmba if g in ss_gene_to_cols]
        n_g = len(shared_genes)
        lut = np.full(len(ss_genes), -1, dtype=np.int32)
        for gi, g in enumerate(shared_genes):
            for col_i in ss_gene_to_cols[g]:
                lut[col_i] = gi

        # Prepare row-centered unit-norm class centroids (MapMyCells-style direct Pearson correlation;
        # avoids subtracting cross-class gene means which biases sparse zero-heavy cells toward glia).
        C = sn_means[shared_genes].to_numpy(dtype=np.float64)
        C_c = C - C.mean(axis=1, keepdims=True)
        C_c = C_c / np.maximum(np.linalg.norm(C_c, axis=1, keepdims=True), 1e-12)
        class_names = np.array(sn_means.index.tolist(), dtype=object)

        # Stream raw_count for kept cells
        grp = f["layers"]["raw_count"]
        indptr = grp["indptr"][:]
        indices_ds = grp["indices"]
        data_ds = grp["data"]

        n_keep = len(keep_cells)
        X_out = np.zeros((n_keep, n_g), dtype=np.float32)
        pred_ids = np.zeros(n_keep, dtype=np.int32)

        for start in range(0, n_keep, chunk_size):
            end = min(n_keep, start + chunk_size)
            c_idx = keep_cells[start:end]
            mat = np.zeros((end - start, n_g), dtype=np.float64)
            # Contiguous block read from min to max indptr of this chunk
            p_min = int(indptr[c_idx[0]])
            p_max = int(indptr[c_idx[-1] + 1])
            idx_blk = indices_ds[p_min:p_max]
            dat_blk = data_ds[p_min:p_max]
            for li, orig_i in enumerate(c_idx):
                a = int(indptr[orig_i]) - p_min
                b = int(indptr[orig_i + 1]) - p_min
                if a == b:
                    continue
                m_cols = lut[idx_blk[a:b]]
                valid = m_cols >= 0
                if np.any(valid):
                    np.add.at(mat[li], m_cols[valid], dat_blk[a:b][valid])

            rs = mat.sum(axis=1, keepdims=True)
            nz = rs[:, 0] > 0
            mat[nz] = np.log1p(mat[nz] * (1e4 / rs[nz]))
            X_out[start:end] = mat.astype(np.float32)

            # Row-centered Pearson correlation against snRNA-seq class centroids
            M_c = mat - mat.mean(axis=1, keepdims=True)
            scores = M_c @ C_c.T
            pred_ids[start:end] = np.argmax(scores, axis=1)

    return keep_cells, class_names[pred_ids], X_out, shared_genes, sn_means

