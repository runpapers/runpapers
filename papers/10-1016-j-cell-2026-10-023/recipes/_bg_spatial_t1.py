# SPDX-License-Identifier: MIT
"""Clean-room MIT shared utilities for Figures 1 and 2 of the primate basal ganglia spatial atlas."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Published figure color palette for the 61 conserved Groups (+ Adjacent)
GROUP_COLORS: dict[str, str] = {
    "STRd D1 Matrix SPN": "#1f77b4",
    "STRd D1 Striosome SPN": "#d62728",
    "STRd D2 Matrix SPN": "#aec7e8",
    "STRd D2 Striosome SPN": "#ff9896",
    "STRv D1 SPN": "#339933",
    "STRv D2 SPN": "#98df8a",
    "STR D2 SMYD2-HTR7 SPN": "#5713c3",
    "STR D1D2 eSPN": "#9467bd",
    "STRv D1 NUDAP eSPN": "#e377c2",
    "OT ICj Granule": "#ff7f0e",
    "GPe MEIS2-SOX6 GABA": "#937a2e",
    "AMY-SLEA-BNST GABA": "#b69e14",
    "AMY-SLEA-BNST D1 GABA": "#9e86de",
    "IP SEMA5A GABA": "#3604fb",
    "IP EBF2 GABA": "#c8df45",
    "OB FRMD7 GABA": "#cd0753",
    "OB Dopa-GABA": "#902f6b",
    "GPi Shell GABA-Glut": "#642265",
    "GPi Core GABA": "#d3489a",
    "SN GATA3-PVALB GABA": "#017d7c",
    "GPe SOX6-CTXND1 GABA": "#e9dc4d",
    "ZI-HTH GABA": "#c49c94",
    "SN-VTR-HTH GATA3-TCF7L2 GABA": "#1dbfcf",
    "SN GATA3-PAX8 GABA": "#ff7266",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA": "#B2520E",
    "VIP GABA": "#fc2b80",
    "LAMP5-CXCL14 GABA": "#f6b5d1",
    "STR SST-CHODL GABA": "#708297",
    "STR SST-RSPO2 GABA": "#f3b79b",
    "STR LYPD6-RSPO2 GABA": "#488edc",
    "STR SST-ADARB2 GABA": "#fde020",
    "LAMP5-LHX6 GABA": "#00af88",
    "STR FS PTHLH-PVALB GABA": "#e16c95",
    "STR TAC3-PLPP4 GABA": "#21eef1",
    "STR-BF TAC3-PLPP4-LHX8 GABA": "#9d3b4f",
    "GPin-BF Cholinergic GABA": "#6FC7B2",
    "STR Cholinergic GABA": "#8f5ff5",
    "STRd Cholinergic GABA": "#a9f266",
    "SN-VTR GAD2 Dopa": "#3EC918",
    "SN SOX6 Dopa": "#D7AAE4",
    "SN-VTR CALB1 Dopa": "#854098",
    "BF SKOR1 Glut": "#eb0077",
    "VTR-HTH Glut": "#54621f",
    "STH PVALB-PITX2 Glut": "#f57e20",
    "OPC": "#f5e689",
    "COP": "#CCA43D",
    "ImOligo": "#CC915C",
    "Oligo PLEKHG1": "#594a26",
    "Oligo OPALIN": "#66391F",
    "ImAstro": "#401e66",
    "Astrocyte": "#195f8d",
    "Ependymal": "#564860",
    "Microglia": "#995C60",
    "BAM": "#CC887A",
    "Monocyte": "#C3CC7A",
    "B cell": "#999517",
    "T cell": "#5A662E",
    "VLMC": "#a8afa5",
    "SMC": "#858881",
    "Pericyte": "#B97300",
    "Endo": "#66493D",
    "Adjacent": "#D3D3D3",
}

GROUP_DENDROGRAM_ORDER: list[str] = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
    "OT ICj Granule",
    "GPe MEIS2-SOX6 GABA",
    "AMY-SLEA-BNST GABA",
    "AMY-SLEA-BNST D1 GABA",
    "ZI-HTH GABA",
    "IP SEMA5A GABA",
    "IP EBF2 GABA",
    "GPi Core GABA",
    "SN GATA3-PVALB GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA",
    "SN GATA3-PAX8 GABA",
    "GPe SOX6-CTXND1 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "OB FRMD7 GABA",
    "OB Dopa-GABA",
    "VIP GABA",
    "LAMP5-CXCL14 GABA",
    "STR SST-CHODL GABA",
    "STR SST-RSPO2 GABA",
    "STR LYPD6-RSPO2 GABA",
    "STR SST-ADARB2 GABA",
    "LAMP5-LHX6 GABA",
    "STR FS PTHLH-PVALB GABA",
    "STR TAC3-PLPP4 GABA",
    "STR-BF TAC3-PLPP4-LHX8 GABA",
    "GPin-BF Cholinergic GABA",
    "STR Cholinergic GABA",
    "STRd Cholinergic GABA",
    "GPi Shell GABA-Glut",
    "SN-VTR GAD2 Dopa",
    "SN SOX6 Dopa",
    "SN-VTR CALB1 Dopa",
    "BF SKOR1 Glut",
    "STH PVALB-PITX2 Glut",
    "VTR-HTH Glut",
    "OPC",
    "COP",
    "ImOligo",
    "Oligo PLEKHG1",
    "Oligo OPALIN",
    "ImAstro",
    "Astrocyte",
    "Ependymal",
    "Microglia",
    "BAM",
    "Monocyte",
    "B cell",
    "T cell",
    "VLMC",
    "SMC",
    "Pericyte",
    "Endo",
]

GROUP_DISPLAY_ORDER: list[str] = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
    "OT ICj Granule",
    "GPe MEIS2-SOX6 GABA",
    "AMY-SLEA-BNST GABA",
    "AMY-SLEA-BNST D1 GABA",
    "IP SEMA5A GABA",
    "IP EBF2 GABA",
    "OB FRMD7 GABA",
    "OB Dopa-GABA",
    "GPi Shell GABA-Glut",
    "GPi Core GABA",
    "SN GATA3-PVALB GABA",
    "GPe SOX6-CTXND1 GABA",
    "ZI-HTH GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA",
    "SN GATA3-PAX8 GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "VIP GABA",
    "LAMP5-CXCL14 GABA",
    "STR SST-CHODL GABA",
    "STR SST-RSPO2 GABA",
    "STR LYPD6-RSPO2 GABA",
    "STR SST-ADARB2 GABA",
    "LAMP5-LHX6 GABA",
    "STR FS PTHLH-PVALB GABA",
    "STR TAC3-PLPP4 GABA",
    "STR-BF TAC3-PLPP4-LHX8 GABA",
    "GPin-BF Cholinergic GABA",
    "STR Cholinergic GABA",
    "STRd Cholinergic GABA",
    "SN-VTR GAD2 Dopa",
    "SN SOX6 Dopa",
    "SN-VTR CALB1 Dopa",
    "BF SKOR1 Glut",
    "VTR-HTH Glut",
    "STH PVALB-PITX2 Glut",
    "OPC",
    "COP",
    "ImOligo",
    "Oligo PLEKHG1",
    "Oligo OPALIN",
    "ImAstro",
    "Astrocyte",
    "Ependymal",
    "Microglia",
    "BAM",
    "Monocyte",
    "B cell",
    "T cell",
    "VLMC",
    "SMC",
    "Pericyte",
    "Endo",
]

GROUP_SHORT_NAMES: dict[str, str] = {
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STRv D1 SPN": "STRv D1",
    "STRv D2 SPN": "STRv D2",
    "STR D2 SMYD2-HTR7 SPN": "STR D2 SMYD2",
    "STR D1D2 eSPN": "STR D1D2",
    "STRv D1 NUDAP eSPN": "STRv D1 NUDAP",
    "OT ICj Granule": "OT ICj",
    "GPe MEIS2-SOX6 GABA": "GPe MEIS2-SOX6",
    "AMY-SLEA-BNST GABA": "CN GABA",
    "AMY-SLEA-BNST D1 GABA": "CN D1 GABA",
    "IP SEMA5A GABA": "IP SEMA5a",
    "IP EBF2 GABA": "IP EBF2",
    "OB FRMD7 GABA": "OB FRMD7",
    "OB Dopa-GABA": "OB Dopa-GABA",
    "GPi Shell GABA-Glut": "GPi Shell",
    "GPi Core GABA": "GPi Core",
    "SN GATA3-PVALB GABA": "SN GATA3-PVALB",
    "GPe SOX6-CTXND1 GABA": "GPe SOX6-CTXND1",
    "ZI-HTH GABA": "ZI-HTH GABA",
    "SN-VTR-HTH GATA3-TCF7L2 GABA": "F M GATA3-TCF7L2",
    "SN GATA3-PAX8 GABA": "SN GATA3-PAX8",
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
    "STR-BF TAC3-PLPP4-LHX8 GABA": "CN TAC3-LHX8",
    "GPin-BF Cholinergic GABA": "GPin-BF Chol",
    "STR Cholinergic GABA": "STR Chol",
    "STRd Cholinergic GABA": "STRd Chol",
    "SN-VTR GAD2 Dopa": "GAD2 Dopa",
    "SN SOX6 Dopa": "SOX6 Dopa",
    "SN-VTR CALB1 Dopa": "CALB1 Dopa",
    "BF SKOR1 Glut": "BF SKOR1 Glut",
    "VTR-HTH Glut": "VTR-HTH Glut",
    "STH PVALB-PITX2 Glut": "STH PITX Glut",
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
    "B cell": "B cell",
    "T cell": "T cell",
    "VLMC": "VLMC",
    "SMC": "SMC",
    "Pericyte": "Pericyte",
    "Endo": "Endo",
}

REGION_ORDER: list[str] = ["STR", "GPe", "GPi", "SN", "STH", "Basal ganglia and adjacent"]

REGION_COLORS: dict[str, str] = {
    "STR": "#1f77b4",
    "GPe": "#ff7f0e",
    "GPi": "#2ca02c",
    "SN": "#d62728",
    "STH": "#9467bd",
    "Basal ganglia and adjacent": "#d3d3d3",
}

SPN_CALLOUT_GROUPS: list[str] = [
    "STRd D2 Matrix SPN",
    "STRv D2 SPN",
    "STRd D2 Striosome SPN",
    "STRd D1 Striosome SPN",
    "STRd D1 Matrix SPN",
    "STRv D1 SPN",
    "OT ICj Granule",
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
]


def _species_prefix(species: str) -> str:
    sp = species.lower()
    if sp == "marmoset":
        return "marmoset_xenium"
    if sp == "macaque":
        return "macaque_merscope"
    if sp == "human":
        return "human_merscope"
    raise ValueError(f"Unknown species: {species}")


def load_species_obs(
    data_dir: Path,
    species: str,
    qc: bool = True,
    entropy_max: float | str | None = "auto",
    need_coords: bool = False,
    need_specimen: bool = False,
    annot_cols: Iterable[str] | None = None,
    mmc_cols: Iterable[str] = ("Group",),
    z_filter: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Load harmonized spatial cell metadata from ABC Atlas 20261101 CSV tables.

    When qc=True and entropy_max='auto', applies abc_atlas_visualization == True
    and (for macaque and human) Group_entropy <= 0.7, matching the published QC
    convention across Figures 1 and 2 (marmoset uses abc_atlas_visualization only).
    Always applies the mandatory Human-23 cluster reassignment
    (Cluster == 'Human-23' -> Group = 'STRd D1 Matrix SPN') for human data.
    """
    sp = species.lower()
    prefix = _species_prefix(sp)

    if entropy_max == "auto":
        eff_entropy_max: float | None = 0.7 if (qc and sp in ("macaque", "human")) else None
    else:
        eff_entropy_max = entropy_max

    meta_cols = ["cell_label", "brain_section_barcode", "abc_atlas_visualization"]
    meta = pd.read_csv(data_dir / f"{prefix}_cell_metadata.csv", usecols=meta_cols)
    if qc:
        meta = meta[meta["abc_atlas_visualization"] == True].copy()  # noqa: E712

    if need_specimen or z_filter is not None:
        spec = pd.read_csv(
            data_dir / f"{prefix}_specimen_metadata.csv",
            usecols=["brain_section_barcode", "brain_slab_label", "donor_label", "slab_z_order", "slab_plane_order"],
        )
        spec["slab_key"] = [
            str(lbl).replace(f"{don}.", "").replace(".", "")
            for lbl, don in zip(spec["brain_slab_label"], spec["donor_label"])
        ]
        meta = meta.merge(spec, on="brain_section_barcode", how="left")
        meta.rename(columns={"slab_z_order": "z_order"}, inplace=True)
        if z_filter is not None:
            z_set = set(z_filter)
            meta = meta[meta["z_order"].isin(z_set)].copy()

    # Read MMC results (always pull Cluster for human so Human-23 fix is guaranteed)
    req_mmc = ["cell_label"] + list(mmc_cols)
    if sp == "human" and "Cluster" not in req_mmc:
        req_mmc.append("Cluster")
    if eff_entropy_max is not None and "Group_entropy" not in req_mmc:
        req_mmc.append("Group_entropy")
    req_mmc = list(dict.fromkeys(req_mmc))
    mmc = pd.read_csv(data_dir / f"{prefix}_mmc_results.csv", usecols=req_mmc)
    meta = meta.merge(mmc, on="cell_label", how="inner")

    if sp == "human" and "Group" in meta.columns and "Cluster" in meta.columns:
        meta.loc[meta["Cluster"] == "Human-23", "Group"] = "STRd D1 Matrix SPN"

    if eff_entropy_max is not None:
        meta = meta[meta["Group_entropy"] <= eff_entropy_max].copy()

    if need_coords:
        if sp == "marmoset":
            coords = pd.read_csv(
                data_dir / "marmoset_xenium_rotated_coordinates.csv",
                usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"],
            )
            meta = meta.merge(coords, on="cell_label", how="left")
            meta["x_um"] = meta["x_rotated_mm"] * 1000.0
            meta["y_um"] = meta["y_rotated_mm"] * 1000.0
        else:
            coords = pd.read_csv(
                data_dir / f"{prefix}_slab_plane_coordinates.csv",
                usecols=["cell_label", "x_slab_mm", "y_slab_mm", "x_slab_pixel", "y_slab_pixel"],
            )
            meta = meta.merge(coords, on="cell_label", how="left")
            meta["x_um"] = meta["x_slab_mm"] * 1000.0
            meta["y_um"] = meta["y_slab_mm"] * 1000.0

    if annot_cols is not None:
        annot_path = data_dir / f"{prefix}_cell_anatomical_annotations.csv"
        header_cols = list(pd.read_csv(annot_path, nrows=0).columns)
        use_a = ["cell_label"] + [c for c in annot_cols if c in header_cols]
        annot = pd.read_csv(annot_path, usecols=use_a)
        meta = meta.merge(annot, on="cell_label", how="left")
        for c in annot_cols:
            if c not in meta.columns:
                meta[c] = False
            else:
                meta[c] = meta[c].fillna(False).astype(bool)

    return meta


def _extract_polygon_rings(geom: dict) -> list[np.ndarray]:
    """Extract all 2D exterior polygon rings from a GeoJSON geometry object."""
    gtype = geom.get("type")
    if gtype == "Polygon":
        return [np.asarray(geom["coordinates"][0], dtype=float)]
    if gtype == "MultiPolygon":
        return [np.asarray(poly[0], dtype=float) for poly in geom["coordinates"]]
    if gtype == "LineString":
        return [np.asarray(geom["coordinates"], dtype=float)]
    if gtype == "GeometryCollection":
        rings: list[np.ndarray] = []
        for sub in geom.get("geometries", []):
            rings.extend(_extract_polygon_rings(sub))
        return rings
    return []


def compute_midline_transform(
    pts_xy: np.ndarray,
    midline_yx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (x, y) points using a napari (y, x) midline so the midline is vertical at x=0 with tissue on +x."""
    p0_y, p0_x = float(midline_yx[0, 0]), float(midline_yx[0, 1])
    p1_y, p1_x = float(midline_yx[-1, 0]), float(midline_yx[-1, 1])
    angle = math.atan2(p1_y - p0_y, p1_x - p0_x) + math.pi / 2.0
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=float)

    line_xy = midline_yx[:, [1, 0]]
    rot_line = line_xy @ rot
    rot_pts = pts_xy @ rot

    if np.mean(rot_line[:, 0]) > np.mean(rot_pts[:, 0]):
        rot_line = -rot_line
        rot_pts = -rot_pts

    tx = -rot_line[0, 0]
    rot_line[:, 0] += tx
    rot_pts[:, 0] += tx
    return rot_pts, rot_line


def load_marmoset_hemisphere_outline(data_dir: Path, barcode: str | int) -> np.ndarray | None:
    """Load a marmoset rotated hemisphere outline GeoJSON (GeometryCollection)."""
    bc = str(barcode)
    matches = sorted(data_dir.glob(f"marmoset_hemisphere_outline_rotated_coords_*{bc}*.geojson"))
    if not matches:
        return None
    obj = json.loads(matches[0].read_text(encoding="utf-8"))
    rings = _extract_polygon_rings(obj)
    return rings[0] if rings else None


def load_slab_polygon(data_dir: Path, species: str, slab_name: str) -> np.ndarray | None:
    """Load a macaque or human slab hemisphere polygon from the JSON collection."""
    sp = species.lower()
    fn = "QM23.50.001_slab_polygons.json" if sp == "macaque" else "H22.30.001_slab_polygons.json"
    obj = json.loads((data_dir / fn).read_text(encoding="utf-8"))
    key = slab_name.replace(".", "") if sp == "human" else slab_name.replace(".", "")
    if key not in obj and slab_name in obj:
        key = slab_name
    if key not in obj:
        return None
    arr = np.asarray(obj[key], dtype=float)
    return arr


def _find_manual_annotation_file(data_dir: Path, species: str, key: str | int) -> Path | None:
    sp = species.lower()
    k = str(key)
    if sp == "marmoset":
        matches = sorted(data_dir.glob(f"*{k}*manual_annotations*.geojson"))
    elif sp == "macaque":
        matches = sorted(data_dir.glob(f"QM23.50.001_*zpos-{k}_manual_annotations*.geojson"))
    else:
        matches = sorted(data_dir.glob(f"H22.30.001_*zpos-{k}_manual_annotations*.geojson"))
    return matches[0] if matches else None


def load_manual_annotation_polygons(
    data_dir: Path,
    species: str,
    key: str | int,
    layer_name: str,
    swap_coords: bool = True,
    rotate_midline: bool = False,
    scale_factor: float = 1.0,
) -> list[np.ndarray]:
    """Load manual anatomical region polygons from a section GeoJSON FeatureCollection."""
    path = _find_manual_annotation_file(data_dir, species, key)
    if path is None:
        return []
    fc = json.loads(path.read_text(encoding="utf-8"))
    feats = fc.get("features", [])

    # Extract raw target rings
    raw_rings: list[np.ndarray] = []
    midline_rings: list[np.ndarray] = []
    for feat in feats:
        lname = feat.get("properties", {}).get("layer_name")
        if lname == layer_name:
            raw_rings.extend(_extract_polygon_rings(feat["geometry"]))
        elif lname == "midline":
            midline_rings.extend(_extract_polygon_rings(feat["geometry"]))

    if not raw_rings:
        return []

    out: list[np.ndarray] = []
    if rotate_midline and midline_rings:
        midline_yx = midline_rings[0]
        swapped = [r[:, [1, 0]] if swap_coords else r.copy() for r in raw_rings]
        p0_y, p0_x = float(midline_yx[0, 0]), float(midline_yx[0, 1])
        p1_y, p1_x = float(midline_yx[-1, 0]), float(midline_yx[-1, 1])
        angle = math.atan2(p1_y - p0_y, p1_x - p0_x) + math.pi / 2.0
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=float)

        line_xy = midline_yx[:, [1, 0]]
        rot_line = line_xy @ rot

        # Use basal_ganglia_and_adjacent for consistent orientation check across all regions in a section
        bg_rings: list[np.ndarray] = []
        for feat in feats:
            if feat.get("properties", {}).get("layer_name") == "basal_ganglia_and_adjacent":
                bg_rings.extend(_extract_polygon_rings(feat["geometry"]))
        ref_pts = (
            np.vstack([r[:, [1, 0]] if swap_coords else r for r in bg_rings])
            if bg_rings
            else np.vstack(swapped)
        )
        rot_ref = ref_pts @ rot
        flip = np.mean(rot_line[:, 0]) > np.mean(rot_ref[:, 0])
        if flip:
            rot_line = -rot_line
        tx = -rot_line[0, 0]
        for ring in swapped:
            rr = ring @ rot
            if flip:
                rr = -rr
            rr[:, 0] += tx
            out.append(rr * scale_factor)
    else:
        for ring in raw_rings:
            arr = ring[:, [1, 0]] if swap_coords else ring.copy()
            out.append(arr * scale_factor)
    return out


def load_midline_coords(data_dir: Path, barcode: str | int) -> np.ndarray | None:
    """Load the unswapped midline LineString coordinates from a marmoset GeoJSON."""
    path = _find_manual_annotation_file(data_dir, "marmoset", barcode)
    if path is None:
        return None
    fc = json.loads(path.read_text(encoding="utf-8"))
    for feat in fc.get("features", []):
        if feat.get("properties", {}).get("layer_name") == "midline":
            rings = _extract_polygon_rings(feat["geometry"])
            if rings:
                return rings[0]
    return None


def points_in_polygon(pts_xy: np.ndarray, poly_xy: np.ndarray) -> np.ndarray:
    """Vectorized point-in-polygon boolean mask."""
    return mpath.Path(poly_xy).contains_points(pts_xy)


def compute_log2_enrichment_grid(
    xy: np.ndarray,
    is_category: np.ndarray,
    global_prop: float,
    binsize: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Compute a 2D spatial log2 enrichment grid over bins of size `binsize`."""
    x, y = xy[:, 0], xy[:, 1]
    x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
    y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
    x_edges = np.arange(x_min, x_max + binsize, binsize)
    y_edges = np.arange(y_min, y_max + binsize, binsize)
    if len(x_edges) < 2:
        x_edges = np.array([x_min, x_min + binsize])
    if len(y_edges) < 2:
        y_edges = np.array([y_min, y_min + binsize])

    total_hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    cat_hist, _, _ = np.histogram2d(x[is_category], y[is_category], bins=[x_edges, y_edges])

    enrichment = np.full(total_hist.shape, np.nan, dtype=float)
    nonzero_cat = (total_hist > 0) & (cat_hist > 0)
    enrichment[nonzero_cat] = np.log2((cat_hist[nonzero_cat] / total_hist[nonzero_cat]) / global_prop)

    # Transpose to (ny, nx) for imshow(origin='lower')
    extent = [float(x_edges[0]), float(x_edges[-1]), float(y_edges[0]), float(y_edges[-1])]
    return enrichment.T, total_hist.T, cat_hist.T, extent


def plot_log2_enrichment_grid(
    ax: plt.Axes,
    enrichment: np.ndarray,
    total_hist: np.ndarray,
    extent: list[float],
    vlims: tuple[float, float],
    cmap_name: str = "PiYG_r",
    no_cells_color: str = "white",
    no_category_color: str = "lightgrey",
) -> plt.cm.ScalarMappable:
    """Render a 2D log2 enrichment grid with distinct colors for empty vs zero-category bins."""
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=vlims[0], vmax=vlims[1])
    rgba = np.zeros((*enrichment.shape, 4), dtype=float)

    empty = total_hist == 0
    zero_cat = (total_hist > 0) & np.isnan(enrichment)
    valid = ~empty & ~zero_cat

    rgba[empty] = mcolors.to_rgba(no_cells_color)
    rgba[zero_cat] = mcolors.to_rgba(no_category_color)
    rgba[valid] = cmap(norm(np.clip(enrichment[valid], vlims[0], vlims[1])))

    im = ax.imshow(
        rgba,
        origin="lower",
        extent=extent,
        interpolation="none",
        aspect="equal",
        rasterized=True,
    )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


def draw_scalebar(
    ax: plt.Axes,
    length_data: float,
    label: str = "",
    loc: str = "lower left",
    pad_x: float = 0.06,
    pad_y: float = 0.06,
    lw: float = 1.8,
    fontsize: float = 9.0,
    color: str = "black",
) -> None:
    """Draw a clean horizontal scale bar in data coordinates."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = x1 - x0
    dy = y1 - y0
    if "left" in loc:
        sx0 = x0 + pad_x * dx
        sx1 = sx0 + length_data * (1.0 if dx > 0 else -1.0)
    else:
        sx1 = x1 - pad_x * dx
        sx0 = sx1 - length_data * (1.0 if dx > 0 else -1.0)

    if "lower" in loc:
        sy = y0 + pad_y * dy
        ty = sy - 0.03 * dy
        va = "top"
    else:
        sy = y1 - pad_y * dy
        ty = sy + 0.03 * dy
        va = "bottom"

    ax.plot([sx0, sx1], [sy, sy], color=color, lw=lw, solid_capstyle="butt", clip_on=False)
    if label:
        ax.text(
            0.5 * (sx0 + sx1),
            ty,
            label,
            ha="center",
            va=va,
            fontsize=fontsize,
            color=color,
            clip_on=False,
        )


def write_metrics(out_dir: Path, metrics: dict) -> None:
    """Persist machine-checked metrics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
