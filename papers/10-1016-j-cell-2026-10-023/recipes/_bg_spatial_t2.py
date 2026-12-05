"""Clean-room MIT shared utilities for Track 2 spatial striatum recipes (Figures 3 and 4).

Supports compact ABC Atlas 20261101 flat CSV metadata and HDF5 CSR expression matrices
for marmoset (Xenium), macaque (MERSCOPE), and human (MERSCOPE) basal ganglia datasets.
"""
from __future__ import annotations

import json
import pathlib
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

CANONICAL_SPN_GROUPS = [
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
]

DORSAL_SPN_GROUPS = [
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
]

STRIOSOME_GROUPS = ["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"]
MATRIX_GROUPS = ["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"]
NUDAP_GROUPS = ["STRv D1 NUDAP eSPN", "STR D1D2 eSPN"]
ICJ_GROUPS = ["OT ICj Granule"]

FIG3A_GROUPS = [
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "OT ICj Granule",
]

FIG3A_SHORT_LABELS = {
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STR D2 SMYD2-HTR7 SPN": "STRd D2 SMYD2",
    "STR D1D2 eSPN": "STR D1D2",
    "STRv D1 NUDAP eSPN": "STRv D1 NUDAP",
    "STRv D1 SPN": "STRv D1",
    "STRv D2 SPN": "STRv D2",
    "OT ICj Granule": "OT ICj",
}

DEFAULT_GROUP_COLORS = {
    "STRd D1 Matrix SPN": "#1f77b4",
    "STRd D2 Matrix SPN": "#aec7e8",
    "STRd D1 Striosome SPN": "#d62728",
    "STRd D2 Striosome SPN": "#ff9896",
    "STR D2 SMYD2-HTR7 SPN": "#5713c3",
    "STR D1D2 eSPN": "#9467bd",
    "STRv D1 NUDAP eSPN": "#e377c2",
    "STRv D1 SPN": "#339933",
    "STRv D2 SPN": "#98df8a",
    "OT ICj Granule": "#ff7f0e",
    "STR TAC3-PLPP4 GABA": "#6ec5d8",
}

SPECIES_META = {
    "marmoset": {
        "prefix": "marmoset_xenium",
        "bnraw": "Xenium-CJ23.56.004-BG-batch-normalized-raw.h5ad",
        "ln": "Xenium-CJ23.56.004-BG-batch-normalized-ln.h5ad",
        "strio_eps_um": 85.0,
        "icj_eps_um": 55.0,
        "nudap_eps_um": 85.0,
        "bin_um": 20.0,
        "far_cutoff_um": 100.0,
        "rostral_z": 11,
        "caudal_z": 22,
    },
    "macaque": {
        "prefix": "macaque_merscope",
        "bnraw": "MERSCOPE-QM23.50.001-BG-batch-normalized-raw.h5ad",
        "ln": "MERSCOPE-QM23.50.001-BG-batch-normalized-ln.h5ad",
        "strio_eps_um": 100.0,
        "icj_eps_um": 130.0,
        "nudap_eps_um": 100.0,
        "bin_um": 50.0,
        "far_cutoff_um": 200.0,
        "rostral_z": 8,
        "caudal_z": 15,
    },
    "human": {
        "prefix": "human_merscope",
        "bnraw": "MERSCOPE-H22.30.001-BG-batch-normalized-raw.h5ad",
        "ln": "MERSCOPE-H22.30.001-BG-batch-normalized-ln.h5ad",
        "strio_eps_um": 185.0,
        "icj_eps_um": 110.0,
        "nudap_eps_um": 125.0,
        "bin_um": 80.0,
        "far_cutoff_um": 400.0,
        "rostral_z": 8,
        "caudal_z": 12,
    },
}


def load_group_colors(data_dir: pathlib.Path) -> dict[str, str]:
    """Read consensus Group colors from annotation_lookup_table_final.csv (UTF-8 BOM safe)."""
    colors = dict(DEFAULT_GROUP_COLORS)
    lut_path = data_dir / "annotation_lookup_table_final.csv"
    if lut_path.exists():
        lut = pd.read_csv(lut_path, encoding="utf-8-sig")
        if {"taxonomy_level", "name", "color_hex_triplet"}.issubset(lut.columns):
            sub = lut[lut["taxonomy_level"] == "Group"]
            for name, hx in zip(sub["name"].astype(str), sub["color_hex_triplet"].astype(str)):
                if hx.startswith("#") and len(hx) in (4, 7):
                    colors[name] = hx
    # Keep distinct sky-cyan for STR TAC3-PLPP4 GABA to match Figure 3C-D legibility
    colors["STR TAC3-PLPP4 GABA"] = "#6ec5d8"
    return colors


def load_species_metadata(
    data_dir: pathlib.Path,
    species: str,
    *,
    use_rotated_marmoset: bool = True,
    include_str: bool = True,
    include_cluster: bool = True,
    include_neighborhood: bool = False,
    apply_entropy_filter: bool = True,
) -> pd.DataFrame:
    """Load QC-filtered per-cell spatial metadata for one species from ABC Atlas 20261101 CSVs.

    Applies mandatory Human-23 reassignment to STRd D1 Matrix SPN per STAR Methods.
    Coordinates x_um, y_um are in microns.
    """
    pref = SPECIES_META[species]["prefix"]
    cm = pd.read_csv(
        data_dir / f"{pref}_cell_metadata.csv",
        usecols=["cell_label", "brain_section_barcode", "abc_atlas_visualization"],
    )
    mmc_cols = ["cell_label", "Group", "Group_entropy"]
    if include_cluster or species == "human":
        mmc_cols.append("Cluster")
    if include_neighborhood:
        mmc_cols.append("Neighborhood")
    mmc = pd.read_csv(data_dir / f"{pref}_mmc_results.csv", usecols=mmc_cols)
    spec = pd.read_csv(
        data_dir / f"{pref}_specimen_metadata.csv",
        usecols=["brain_section_barcode", "slab_z_order"],
    ).drop_duplicates("brain_section_barcode")
    cm["brain_section_barcode"] = cm["brain_section_barcode"].astype(str)
    spec["brain_section_barcode"] = spec["brain_section_barcode"].astype(str)

    df = cm.merge(mmc, on="cell_label", how="inner")
    qc_mask = df["abc_atlas_visualization"].astype(bool)
    if apply_entropy_filter:
        qc_mask = qc_mask & (df["Group_entropy"] <= 0.7)
    df = df.loc[qc_mask].drop(columns=["abc_atlas_visualization"]).copy()

    if species == "human":
        df.loc[df["Cluster"] == "Human-23", "Group"] = "STRd D1 Matrix SPN"

    if include_str:
        ann = pd.read_csv(
            data_dir / f"{pref}_cell_anatomical_annotations.csv",
            usecols=["cell_label", "STR"],
        )
        df = df.merge(ann, on="cell_label", how="inner")

    if species == "marmoset" and use_rotated_marmoset:
        crd = pd.read_csv(
            data_dir / f"{pref}_rotated_coordinates.csv",
            usecols=["cell_label", "x_rotated_centered_mm", "y_rotated_centered_mm"],
        )
        crd["x_um"] = crd["x_rotated_centered_mm"].astype(np.float64) * 1000.0
        crd["y_um"] = crd["y_rotated_centered_mm"].astype(np.float64) * 1000.0
        df = df.merge(crd[["cell_label", "x_um", "y_um"]], on="cell_label", how="inner")
    else:
        crd = pd.read_csv(
            data_dir / f"{pref}_slab_plane_coordinates.csv",
            usecols=["cell_label", "x_slab_mm", "y_slab_mm"],
        )
        crd["x_um"] = crd["x_slab_mm"].astype(np.float64) * 1000.0
        crd["y_um"] = crd["y_slab_mm"].astype(np.float64) * 1000.0
        df = df.merge(crd[["cell_label", "x_um", "y_um"]], on="cell_label", how="inner")

    df = df.merge(spec, on="brain_section_barcode", how="left")
    df["slab_z_order"] = pd.to_numeric(df["slab_z_order"], errors="coerce")
    return df


def clean_gene_mask(gene_symbols: np.ndarray) -> np.ndarray:
    """Boolean mask excluding blank, negative-control, unassigned, and NaN probes."""
    out = np.ones(len(gene_symbols), dtype=bool)
    for idx, raw in enumerate(gene_symbols):
        sym = str(raw).strip()
        if (
            not sym
            or sym.lower() == "nan"
            or sym.startswith("NegControl")
            or sym.startswith("UnassignedCodeword")
            or sym.startswith("Blank-")
            or sym.startswith("BLANK_")
        ):
            out[idx] = False
    return out


def read_h5ad_index_and_symbols(h5ad_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Read obs cell_label strings and var gene_symbol strings safely via backed AnnData."""
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs_names = adata.obs_names.astype(str).to_numpy()
        var_symbols = adata.var["gene_symbol"].astype(str).to_numpy()
    finally:
        adata.file.close()
    return obs_names, var_symbols


def extract_csr_subset(
    h5ad_path: pathlib.Path,
    cell_labels: np.ndarray,
    gene_indices: np.ndarray,
    chunk_rows: int = 200_000,
) -> np.ndarray:
    """Chunk-stream a CSR h5ad matrix by cell_label LUT into a dense float32 array (N x G).

    Never uses backed AnnData fancy indexing or positional assumptions.
    """
    import h5py

    obs_names, _ = read_h5ad_index_and_symbols(h5ad_path)
    n_obs = len(obs_names)
    idx_series = pd.Series(np.arange(n_obs, dtype=np.int64), index=obs_names)
    mapped = idx_series.reindex(cell_labels).to_numpy()
    if np.any(pd.isna(mapped)):
        n_miss = int(np.sum(pd.isna(mapped)))
        raise KeyError(f"{n_miss} cell_labels missing from {h5ad_path.name}")
    row_indices = mapped.astype(np.int64)

    n_sel = len(row_indices)
    n_g = len(gene_indices)
    lut = np.full(n_obs, -1, dtype=np.int32)
    lut[row_indices] = np.arange(n_sel, dtype=np.int32)

    col_lut = np.full(int(gene_indices.max()) + 1, -1, dtype=np.int32)
    for out_j, orig_j in enumerate(gene_indices):
        col_lut[int(orig_j)] = out_j
    max_col = len(col_lut)

    out = np.zeros((n_sel, n_g), dtype=np.float32)
    with h5py.File(h5ad_path, "r") as hf:
        x_grp = hf["X"]
        indptr = x_grp["indptr"][:]
        indices_ds = x_grp["indices"]
        data_ds = x_grp["data"]
        for r0 in range(0, n_obs, chunk_rows):
            r1 = min(n_obs, r0 + chunk_rows)
            chunk_lut = lut[r0:r1]
            active_local = np.flatnonzero(chunk_lut >= 0)
            if len(active_local) == 0:
                continue
            p0 = int(indptr[r0])
            p1 = int(indptr[r1])
            c_idx = indices_ds[p0:p1]
            c_dat = data_ds[p0:p1]
            loc_ptr = indptr[r0 : r1 + 1] - p0
            for loc_r in active_local:
                out_r = int(chunk_lut[loc_r])
                a, b = int(loc_ptr[loc_r]), int(loc_ptr[loc_r + 1])
                if a == b:
                    continue
                cols = c_idx[a:b]
                vals = c_dat[a:b]
                in_bounds = cols < max_col
                if not np.any(in_bounds):
                    continue
                cols = cols[in_bounds]
                vals = vals[in_bounds]
                mapped_c = col_lut[cols]
                valid = mapped_c >= 0
                if np.any(valid):
                    out[out_r, mapped_c[valid]] = vals[valid]
    return out


def compute_csr_gene_means(
    h5ad_path: pathlib.Path,
    cell_labels: np.ndarray,
    chunk_rows: int = 250_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-gene mean across selected cell_labels from a CSR h5ad file."""
    import h5py

    obs_names, var_symbols = read_h5ad_index_and_symbols(h5ad_path)
    n_obs = len(obs_names)
    n_vars = len(var_symbols)
    idx_series = pd.Series(np.arange(n_obs, dtype=np.int64), index=obs_names)
    mapped = idx_series.reindex(cell_labels).to_numpy()
    if np.any(pd.isna(mapped)):
        raise KeyError(f"Missing cell_labels in {h5ad_path.name}")
    keep = np.zeros(n_obs, dtype=bool)
    keep[mapped.astype(np.int64)] = True

    sums = np.zeros(n_vars, dtype=np.float64)
    with h5py.File(h5ad_path, "r") as hf:
        x_grp = hf["X"]
        indptr = x_grp["indptr"][:]
        indices_ds = x_grp["indices"]
        data_ds = x_grp["data"]
        for r0 in range(0, n_obs, chunk_rows):
            r1 = min(n_obs, r0 + chunk_rows)
            active = np.flatnonzero(keep[r0:r1])
            if len(active) == 0:
                continue
            p0 = int(indptr[r0])
            p1 = int(indptr[r1])
            c_idx = indices_ds[p0:p1]
            c_dat = data_ds[p0:p1]
            loc_ptr = indptr[r0 : r1 + 1] - p0
            # Build boolean mask over chunk nnz for active rows
            if len(active) == (r1 - r0):
                np.add.at(sums, c_idx, c_dat)
            else:
                starts = loc_ptr[active]
                ends = loc_ptr[active + 1]
                lens = ends - starts
                tot = int(lens.sum())
                if tot == 0:
                    continue
                row_cols = np.empty(tot, dtype=c_idx.dtype)
                row_vals = np.empty(tot, dtype=np.float64)
                pos = 0
                for a, b in zip(starts, ends):
                    L = int(b - a)
                    if L:
                        row_cols[pos : pos + L] = c_idx[a:b]
                        row_vals[pos : pos + L] = c_dat[a:b]
                        pos += L
                np.add.at(sums, row_cols, row_vals)
    return var_symbols, sums / float(len(cell_labels))


def compute_spn_pcg(
    data_dir: pathlib.Path,
    species: str,
    *,
    use_rotated_marmoset: bool = False,
    min_raw_mean: float = 0.25,
    n_pcs: int = 10,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Compute from-scratch SPN PCA and deterministic PCg (PC_1) from compact ABC 20261101.

    Returns (spn_df_with_PC0..PC9, kept_gene_symbols, pc_loadings_G_by_K, explained_var_ratio).
    Sign of PCg (index 1) is oriented deterministically so CNR1 loading is positive
    (ventromedial negative -> dorsolateral positive), matching Table S9 in all three species.
    """
    df = load_species_metadata(
        data_dir,
        species,
        use_rotated_marmoset=use_rotated_marmoset,
        include_str=False,
        include_cluster=True,
        apply_entropy_filter=False,
    )
    spn = df[df["Group"].isin(CANONICAL_SPN_GROUPS)].reset_index(drop=True).copy()
    labels = spn["cell_label"].to_numpy()

    bnraw_path = data_dir / SPECIES_META[species]["bnraw"]
    ln_path = data_dir / SPECIES_META[species]["ln"]

    var_sym_raw, raw_means = compute_csr_gene_means(bnraw_path, labels)
    clean_mask = clean_gene_mask(var_sym_raw)
    keep_mask = clean_mask & (raw_means > min_raw_mean)
    kept_genes = var_sym_raw[keep_mask]

    _, var_sym_ln = read_h5ad_index_and_symbols(ln_path)
    sym_to_idx = {str(s): i for i, s in enumerate(var_sym_ln)}
    gene_idx_ln = np.array([sym_to_idx[str(g)] for g in kept_genes], dtype=np.int64)

    X = extract_csr_subset(ln_path, labels, gene_idx_ln)
    # Standardize to zero mean, unit variance (StandardScaler equivalent in float64 precision)
    X64 = X.astype(np.float64)
    mu = X64.mean(axis=0)
    sd = X64.std(axis=0)
    sd[sd == 0.0] = 1.0
    X64 -= mu
    X64 /= sd

    # Exact symmetric eigendecomposition on G x G covariance matrix (G <= 256 -> <5 ms, deterministic)
    n_cells = X64.shape[0]
    cov = (X64.T @ X64) / float(n_cells - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    k = min(n_pcs, evecs.shape[1])
    loadings = evecs[:, :k].copy()
    var_ratio = evals[:k] / float(evals.sum())
    scores = X64 @ loadings

    # Orient PCg (index 1) so CNR1 has positive loading (VM -> DL polarity)
    cnr1_pos = np.where(kept_genes == "CNR1")[0]
    if len(cnr1_pos) > 0 and loadings[int(cnr1_pos[0]), 1] < 0:
        loadings[:, 1] *= -1.0
        scores[:, 1] *= -1.0

    for j in range(k):
        spn[f"PC_{j}"] = scores[:, j].astype(np.float64)

    return spn, kept_genes, loadings, var_ratio


def build_compartment_polygons(
    xy: np.ndarray,
    eps_um: float,
    bin_um: float,
    *,
    min_samples: int = 10,
    closing_iters: int = 1,
    knn_z_max: float = 3.0,
    approx_px: float = 0.50,
) -> list:
    """Construct 2D compartment polygon masks from cell coordinates per STAR Methods p. 7349.e7.

    Filters extreme 5-NN spatial outliers, clusters with DBSCAN (min_samples=10), bins to a
    binary raster (20/50/80 um), applies scipy binary_closing + binary_fill_holes, and traces
    external contours via cv2.findContours + approxPolyDP converted to Shapely polygons.
    """
    import cv2
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union
    from sklearn.cluster import DBSCAN

    if len(xy) < min_samples + 1:
        return []
    tree = cKDTree(xy)
    k = min(6, len(xy))
    dists, _ = tree.query(xy, k=k)
    d5 = dists[:, -1]
    xy_f = xy[d5 <= float(d5.mean() + knn_z_max * d5.std())]
    if len(xy_f) < min_samples:
        return []
    labels = DBSCAN(eps=eps_um, min_samples=min_samples).fit_predict(xy_f)
    xy_c = xy_f[labels >= 0]
    if len(xy_c) < min_samples:
        return []

    pad = 3.0 * bin_um
    xmin, ymin = xy_c.min(axis=0) - pad
    xmax, ymax = xy_c.max(axis=0) + pad
    nx = max(4, int(np.ceil((xmax - xmin) / bin_um)) + 1)
    ny = max(4, int(np.ceil((ymax - ymin) / bin_um)) + 1)
    ix = np.clip(np.floor((xy_c[:, 0] - xmin) / bin_um).astype(int), 0, nx - 1)
    iy = np.clip(np.floor((xy_c[:, 1] - ymin) / bin_um).astype(int), 0, ny - 1)
    grid = np.zeros((ny, nx), dtype=bool)
    grid[iy, ix] = True

    closed = ndimage.binary_closing(grid, structure=np.ones((3, 3), dtype=bool), iterations=closing_iters)
    filled = ndimage.binary_fill_holes(closed).astype(np.uint8)

    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[Polygon] = []
    for cnt in contours:
        if approx_px > 0.0:
            cnt = cv2.approxPolyDP(cnt, approx_px, True)
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64)
        wx = xmin + (pts[:, 0] + 0.5) * bin_um
        wy = ymin + (pts[:, 1] + 0.5) * bin_um
        p = Polygon(np.column_stack([wx, wy]))
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 0:
            if isinstance(p, MultiPolygon):
                polys.extend([g for g in p.geoms if g.area > 0])
            else:
                polys.append(p)
    if not polys:
        return []
    merged = unary_union(polys)
    if isinstance(merged, Polygon):
        return [merged]
    if isinstance(merged, MultiPolygon):
        return list(merged.geoms)
    return []


def build_section_compartment_polygons(
    sub_df: pd.DataFrame,
    eps_um: float,
    bin_um: float,
    **kwargs,
) -> list:
    """Build compartment polygons per coverslip (brain_section_barcode) within a slab-plane."""
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union

    if len(sub_df) == 0:
        return []
    if "brain_section_barcode" not in sub_df.columns or sub_df["brain_section_barcode"].nunique() <= 1:
        return build_compartment_polygons(sub_df[["x_um", "y_um"]].to_numpy(), eps_um, bin_um, **kwargs)
    polys: list[Polygon] = []
    for _, bsub in sub_df.groupby("brain_section_barcode"):
        polys.extend(build_compartment_polygons(bsub[["x_um", "y_um"]].to_numpy(), eps_um, bin_um, **kwargs))
    if not polys:
        return []
    merged = unary_union(polys)
    if isinstance(merged, Polygon):
        return [merged]
    if isinstance(merged, MultiPolygon):
        return list(merged.geoms)
    return []


def classify_points_vs_polygons(
    xy: np.ndarray,
    polys: list,
    compute_distance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Shapely 2.x point-in-polygon and boundary distance for (N, 2) coordinates."""
    from shapely import contains_xy, distance as shp_distance, points as shp_points
    from shapely.ops import unary_union

    n = len(xy)
    if n == 0 or not polys:
        return np.zeros(n, dtype=bool), np.full(n, np.inf, dtype=np.float64)
    union = unary_union(polys)
    inside = contains_xy(union, xy[:, 0], xy[:, 1])
    if not compute_distance:
        return inside, np.zeros(n, dtype=np.float64)
    dist = np.zeros(n, dtype=np.float64)
    out_idx = np.flatnonzero(~inside)
    if len(out_idx) > 0:
        pts = shp_points(xy[out_idx, 0], xy[out_idx, 1])
        dist[out_idx] = shp_distance(pts, union)
    return inside, dist


def load_geojson_layer_polygons(geojson_path: pathlib.Path, layer_name: str = "STR") -> list:
    """Load polygons matching layer_name from a manual-annotation FeatureCollection GeoJSON."""
    from shapely.geometry import MultiPolygon, Polygon, shape

    if not geojson_path.exists():
        return []
    obj = json.loads(geojson_path.read_text(encoding="utf-8"))
    out: list[Polygon] = []
    for feat in obj.get("features", []):
        props = feat.get("properties", {}) or {}
        if props.get("layer_name") == layer_name:
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            if isinstance(geom, Polygon):
                out.append(geom)
            elif isinstance(geom, MultiPolygon):
                out.extend(list(geom.geoms))
    return out


def _chaikin_smooth(x: np.ndarray, y: np.ndarray, iters: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Corner-cutting Chaikin smoothing on a closed ring for clean non-staircase contour display."""
    pts = np.column_stack([x[:-1], y[:-1]]).astype(np.float64)
    if len(pts) < 3:
        return x, y
    for _ in range(iters):
        nxt = np.roll(pts, -1, axis=0)
        out = np.empty((2 * len(pts), 2), dtype=np.float64)
        out[0::2] = 0.75 * pts + 0.25 * nxt
        out[1::2] = 0.25 * pts + 0.75 * nxt
        pts = out
    ring = np.vstack([pts, pts[0]])
    return ring[:, 0], ring[:, 1]


def plot_polygons(
    ax: plt.Axes,
    polys: Iterable,
    *,
    facecolor: str = "none",
    edgecolor: str = "black",
    linewidth: float = 0.8,
    alpha: float = 1.0,
    zorder: int = 4,
    smooth: bool = False,
) -> None:
    """Draw polygon exteriors (and fills if facecolor != 'none') on a matplotlib axis."""
    for p in polys:
        if p.is_empty:
            continue
        x_raw, y_raw = p.exterior.xy
        x = np.asarray(x_raw, dtype=np.float64)
        y = np.asarray(y_raw, dtype=np.float64)
        if smooth:
            x, y = _chaikin_smooth(x, y, iters=1)
        if facecolor != "none":
            ax.fill(x, y, facecolor=facecolor, edgecolor="none", alpha=alpha, zorder=zorder)
        if edgecolor != "none" and linewidth > 0:
            ax.plot(x, y, color=edgecolor, linewidth=linewidth, zorder=zorder + 0.1)


def add_scale_bar(
    ax: plt.Axes,
    length_um: float,
    label: str = "2 mm",
    *,
    x_frac: float = 0.72,
    y_frac: float = 0.06,
    color: str = "black",
    lw: float = 2.5,
    fontsize: float = 8.0,
    show_label: bool = True,
) -> None:
    """Place a data-unit horizontal scale bar at fractional axis coordinates."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr = x0 + x_frac * (x1 - x0)
    # Keep bar inside axis right margin
    if x1 > x0:
        bar_x0 = min(xr, x1 - length_um - 0.02 * (x1 - x0))
        bar_x1 = bar_x0 + length_um
    else:
        bar_x0 = xr
        bar_x1 = bar_x0 - length_um
    bar_y = y0 + y_frac * (y1 - y0)
    ax.plot([bar_x0, bar_x1], [bar_y, bar_y], color=color, lw=lw, solid_capstyle="butt", zorder=20)
    if show_label and label:
        va = "top"
        dy = -0.025 * (y1 - y0) if y1 > y0 else 0.025 * (y0 - y1)
        ax.text(
            0.5 * (bar_x0 + bar_x1),
            bar_y + dy,
            label,
            color=color,
            fontsize=fontsize,
            ha="center",
            va=va,
            zorder=20,
        )


def add_dl_compass(ax: plt.Axes, x0: float = 0.04, y0: float = 0.06, length: float = 0.10, fontsize: float = 8.0) -> None:
    """Draw Dorsal (up) and Lateral (right) orientation arrows in axes fraction coordinates."""
    ax.annotate(
        "",
        xy=(x0, y0 + length),
        xytext=(x0, y0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
    )
    ax.annotate(
        "",
        xy=(x0 + length, y0),
        xytext=(x0, y0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
    )
    ax.text(x0, y0 + length + 0.02, "D", transform=ax.transAxes, ha="center", va="bottom", fontsize=fontsize)
    ax.text(x0 + length + 0.02, y0, "L", transform=ax.transAxes, ha="left", va="center", fontsize=fontsize)
