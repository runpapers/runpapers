"""Shared clean-room MIT spatial and multiome utilities for Figures 5, 6, and 7.

Reads compact ABC Atlas 20261101 spatial matrices/tables, HMBA region/hemisphere
GeoJSON and JSON outlines, and the HMBA-10xMultiome-BG-Cross-Species 20261031
log2(CPM+1) matrix directly from a flat RP_DATA_DIR directory.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPECIES_ORDER = ("marmoset", "macaque", "human")
SPECIES_TITLE = {"marmoset": "Marmoset", "macaque": "Macaque", "human": "Human"}

SPN_GROUPS = (
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
)

STRD_GROUPS = (
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
)

STRV_GROUPS = ("STRv D1 SPN", "STRv D2 SPN")

GPE_GROUPS = ("GPe MEIS2-SOX6 GABA", "GPe SOX6-CTXND1 GABA")
GPI_GROUPS = ("GPi Core GABA", "GPi Shell GABA-Glut")
ALL_GP_GROUPS = GPE_GROUPS + GPI_GROUPS

GROUP_COLORS = {
    "STRd D1 Matrix SPN": "#1f77b4",
    "STRd D1 Striosome SPN": "#d62728",
    "STRd D2 Matrix SPN": "#aec7e8",
    "STRd D2 Striosome SPN": "#ff9896",
    "STRv D1 SPN": "#339933",
    "STRv D2 SPN": "#98df8a",
    "STRv D1 NUDAP eSPN": "#e377c2",
    "OT ICj Granule": "#ff7f0e",
    "AMY-SLEA-BNST GABA": "#b69e14",
    "Ependymal": "#564860",
    "STH PVALB-PITX2 Glut": "#f57e20",
    "GPe MEIS2-SOX6 GABA": "#937a2e",
    "GPe SOX6-CTXND1 GABA": "#e9dc4d",
    "GPi Core GABA": "#d3489a",
    "GPi Shell GABA-Glut": "#642265",
    "Adjacent": "#d3d3d3",
}

FIG5_INSET_GROUPS = (
    ("STRd D1 Matrix SPN", "STRd D1 Matrix"),
    ("STRd D1 Striosome SPN", "STRd D1 Striosome"),
    ("STRd D2 Matrix SPN", "STRd D2 Matrix"),
    ("STRd D2 Striosome SPN", "STRd D2 Striosome"),
    ("STRv D1 SPN", "STRv D1"),
    ("STRv D2 SPN", "STRv D2"),
    ("STRv D1 NUDAP eSPN", "STRv D1 NUDAP"),
    ("OT ICj Granule", "OT ICj"),
    ("AMY-SLEA-BNST GABA", "CN GABA"),
    ("Ependymal", "Ependymal"),
)

SPECIES_FILES = {
    "marmoset": {
        "cell_meta": "marmoset_xenium_cell_metadata.csv",
        "mmc": "marmoset_xenium_mmc_results.csv",
        "annot": "marmoset_xenium_cell_anatomical_annotations.csv",
        "coords": "marmoset_xenium_rotated_coordinates.csv",
        "specimen": "marmoset_xenium_specimen_metadata.csv",
        "grid": "marmoset_xenium_cirro_spatial_grid.csv",
        "bnraw": "Xenium-CJ23.56.004-BG-batch-normalized-raw.h5ad",
        "ln": "Xenium-CJ23.56.004-BG-batch-normalized-ln.h5ad",
    },
    "macaque": {
        "cell_meta": "macaque_merscope_cell_metadata.csv",
        "mmc": "macaque_merscope_mmc_results.csv",
        "annot": "macaque_merscope_cell_anatomical_annotations.csv",
        "coords": "macaque_merscope_slab_plane_coordinates.csv",
        "specimen": "macaque_merscope_specimen_metadata.csv",
        "grid": "macaque_merscope_cirro_spatial_grid.csv",
        "bnraw": "MERSCOPE-QM23.50.001-BG-batch-normalized-raw.h5ad",
        "ln": "MERSCOPE-QM23.50.001-BG-batch-normalized-ln.h5ad",
    },
    "human": {
        "cell_meta": "human_merscope_cell_metadata.csv",
        "mmc": "human_merscope_mmc_results.csv",
        "annot": "human_merscope_cell_anatomical_annotations.csv",
        "coords": "human_merscope_slab_plane_coordinates.csv",
        "specimen": "human_merscope_specimen_metadata.csv",
        "grid": "human_merscope_cirro_spatial_grid.csv",
        "bnraw": "MERSCOPE-H22.30.001-BG-batch-normalized-raw.h5ad",
        "ln": "MERSCOPE-H22.30.001-BG-batch-normalized-ln.h5ad",
    },
}

# Exact figure 5 section parameters matching the published rostral and caudal panels.
FIG5_SECTIONS = {
    "rostral": {
        "marmoset": {"z": 11, "xlim": (750.0, 5250.0), "ylim": (900.0, 4900.0)},
        "macaque": {"z": 7, "xlim": (38500.0, 46500.0), "ylim": (36000.0, 29000.0)},
        "human": {"z": 7, "xlim": (13500.0, 29500.0), "ylim": (86000.0, 71000.0)},
    },
    "caudal": {
        "marmoset": {"z": 23, "xlim": (2000.0, 5100.0), "ylim": (-250.0, 2250.0)},
        "macaque": {"z": 15, "xlim": (46000.0, 55000.0), "ylim": (39000.0, 33000.0)},
        "human": {"z": 16, "xlim": (20500.0, 33500.0), "ylim": (95500.0, 82500.0)},
    },
}

# Human z=16 display-space CCW rotation angle (degrees) matching Figure 5F and 5L.
HUMAN_Z16_ROTATE_DEG = 30.0

TAB10 = [mcolors.to_hex(plt.get_cmap("tab10")(i)) for i in range(10)]

FIG5_NACSMD_CLUSTERS = {
    "marmoset": {"Marmoset-95": TAB10[0]},
    "macaque": {"Macaque-9": TAB10[0], "Macaque-10": TAB10[1]},
    "human": {"Human-215": TAB10[1], "Human-216": TAB10[0]},
}

FIG5_ASTR_CLUSTERS = {
    "marmoset": {
        "Marmoset-996": TAB10[3],
        "Marmoset-1008": TAB10[4],
        "Marmoset-1012": TAB10[6],
        "Marmoset-1007": TAB10[2],
        "Marmoset-1006": TAB10[5],
    },
    "macaque": {
        "Macaque-406": TAB10[2],
        "Macaque-407": TAB10[3],
    },
    "human": {
        "Human-332": TAB10[2],
        "Human-335": TAB10[4],
        "Human-508": TAB10[3],
        "Human-334": TAB10[5],
    },
}


def get_paths() -> tuple[Path, Path]:
    """Return (data_dir, out_dir) from RunPapers environment variables."""
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def setup_mpl() -> None:
    """Configure deterministic publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_metrics(out_dir: Path, metrics: dict) -> None:
    """Write metrics.json with plain JSON-native Python types."""
    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            val = float(obj)
            return None if (math.isnan(val) or math.isinf(val)) else round(val, 6)
        return obj

    (out_dir / "metrics.json").write_text(json.dumps(_clean(metrics), indent=2) + "\n")


def is_clean_gene(symbol: object) -> bool:
    """Exclude control, blank, and missing probe symbols."""
    if symbol is None or (isinstance(symbol, float) and math.isnan(symbol)):
        return False
    s = str(symbol).strip()
    if not s or s.lower() == "nan":
        return False
    bad_prefixes = ("NegControl", "UnassignedCodeword", "Blank-", "DeprecatedCodeword")
    return not s.startswith(bad_prefixes)


def load_species_obs(
    data_dir: Path,
    species: str,
    *,
    need_annot: bool = False,
    need_grid: bool = False,
    need_pixel: bool = False,
    entropy_filter: bool = True,
    marmoset_entropy_filter: bool = False,
) -> pd.DataFrame:
    """Load QC-filtered per-cell metadata and coordinates from ABC Atlas 20261101 CSVs.

    Applies mandatory species QC rules and reassigns Human-23 to STRd D1 Matrix SPN.
    Set entropy_filter=False for the Figure 5 SPN PCA cohort (matching the released
    SPNs_with_PCA_batch_log cohort, which filters on abc_atlas_visualization only).
    """
    files = SPECIES_FILES[species]

    cm = pd.read_csv(
        data_dir / files["cell_meta"],
        usecols=["cell_label", "brain_section_barcode", "abc_atlas_visualization"],
    )
    cm = cm[cm["abc_atlas_visualization"].astype(bool)].copy()
    cm["cell_label"] = cm["cell_label"].astype(str)
    cm["brain_section_barcode"] = cm["brain_section_barcode"].astype(str)

    mmc = pd.read_csv(
        data_dir / files["mmc"],
        usecols=["cell_label", "Neighborhood", "Subclass", "Group", "Cluster", "Group_entropy"],
    )
    mmc["cell_label"] = mmc["cell_label"].astype(str)

    df = cm.merge(mmc, on="cell_label", how="inner")
    if entropy_filter and (species != "marmoset" or marmoset_entropy_filter):
        df = df[df["Group_entropy"] <= 0.7].copy()

    # Mandatory post-mapping reassignment documented in STAR Methods (p. e6)
    if species == "human":
        h23 = df["Cluster"] == "Human-23"
        df.loc[h23, "Group"] = "STRd D1 Matrix SPN"

    spec = pd.read_csv(
        data_dir / files["specimen"],
        usecols=["brain_section_barcode", "slab_z_order", "brain_slab_label"],
    )
    spec["brain_section_barcode"] = spec["brain_section_barcode"].astype(str)
    spec = spec.drop_duplicates(subset=["brain_section_barcode"])
    df = df.merge(spec, on="brain_section_barcode", how="inner")
    df.rename(columns={"slab_z_order": "z_order"}, inplace=True)
    df["z_order"] = df["z_order"].astype(int)

    if species == "marmoset":
        coords = pd.read_csv(
            data_dir / files["coords"],
            usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"],
        )
        coords["cell_label"] = coords["cell_label"].astype(str)
        df = df.merge(coords, on="cell_label", how="inner")
        df["x_um"] = df["x_rotated_mm"].astype(np.float64) * 1000.0
        df["y_um"] = df["y_rotated_mm"].astype(np.float64) * 1000.0
        df.drop(columns=["x_rotated_mm", "y_rotated_mm"], inplace=True)
    else:
        coord_cols = ["cell_label", "x_slab_mm", "y_slab_mm"]
        if need_pixel:
            coord_cols.extend(["x_slab_pixel", "y_slab_pixel"])
        coords = pd.read_csv(data_dir / files["coords"], usecols=coord_cols)
        coords["cell_label"] = coords["cell_label"].astype(str)
        df = df.merge(coords, on="cell_label", how="inner")
        df["x_um"] = df["x_slab_mm"].astype(np.float64) * 1000.0
        df["y_um"] = df["y_slab_mm"].astype(np.float64) * 1000.0
        df.drop(columns=["x_slab_mm", "y_slab_mm"], inplace=True)

    if need_annot:
        annot = pd.read_csv(
            data_dir / files["annot"],
            usecols=["cell_label", "STR", "GP", "GPe", "GPi", "STH"],
        )
        annot["cell_label"] = annot["cell_label"].astype(str)
        df = df.merge(annot, on="cell_label", how="inner")
        for col in ("STR", "GP", "GPe", "GPi", "STH"):
            df[col] = df[col].astype(bool)

    if need_grid:
        if species == "marmoset":
            grid = pd.read_csv(
                data_dir / files["grid"],
                usecols=["cell_label", "x_6col", "y_6col"],
            ).rename(columns={"x_6col": "x_grid", "y_6col": "y_grid"})
        else:
            grid = pd.read_csv(
                data_dir / files["grid"],
                usecols=["cell_label", "x", "y"],
            ).rename(columns={"x": "x_grid", "y": "y_grid"})
        grid["cell_label"] = grid["cell_label"].astype(str)
        df = df.merge(grid, on="cell_label", how="inner")

    return df.reset_index(drop=True)


def extract_h5ad_expression(
    h5ad_path: Path,
    cell_labels: Iterable[str],
    genes: list[str] | None = None,
    *,
    clean_only: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract dense float32 expression matrix indexed strictly by cell_label.

    Never uses positional indexing against CSV order. Streams contiguous HDF5 CSR
    blocks when extracting large cell subsets (or per-row CSR slices for small
    subsets) for >50x faster I/O and bounded peak memory.
    """
    import anndata as ad
    import h5py
    import scipy.sparse as sp

    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs_index = pd.Index(adata.obs_names.astype(str))
        var_syms = adata.var["gene_symbol"].astype(str).to_numpy()
        n_total_obs, n_total_vars = adata.shape
    finally:
        adata.file.close()

    target_labels = pd.Index([str(c) for c in cell_labels])
    row_pos = obs_index.get_indexer(target_labels)
    if np.any(row_pos < 0):
        n_miss = int(np.sum(row_pos < 0))
        raise KeyError(f"{n_miss} cell_labels missing from {h5ad_path.name}")

    if genes is not None:
        sym_to_col = {}
        for idx, sym in enumerate(var_syms):
            if (not clean_only or is_clean_gene(sym)) and sym not in sym_to_col:
                sym_to_col[sym] = idx
        col_indices = []
        selected_genes = []
        for g in genes:
            if g in sym_to_col:
                col_indices.append(sym_to_col[g])
                selected_genes.append(g)
    else:
        col_indices = []
        selected_genes = []
        seen = set()
        for idx, sym in enumerate(var_syms):
            if (not clean_only or is_clean_gene(sym)) and sym not in seen:
                col_indices.append(idx)
                selected_genes.append(sym)
                seen.add(sym)

    if not col_indices or len(row_pos) == 0:
        return np.zeros((len(row_pos), len(col_indices)), dtype=np.float32), selected_genes

    order = np.argsort(row_pos)
    sorted_rows = row_pos[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    n_rows = len(sorted_rows)
    n_cols = len(col_indices)
    col_arr = np.asarray(col_indices, dtype=np.int64)
    out = np.zeros((n_rows, n_cols), dtype=np.float32)

    with h5py.File(h5ad_path, "r") as f:
        x_node = f["X"]
        if isinstance(x_node, h5py.Group) and "indptr" in x_node:
            indptr = x_node["indptr"][:]
            x_data = x_node["data"]
            x_indices = x_node["indices"]

            # Direct per-row CSR reads for small sparse queries (e.g., STH/GP subsets)
            if n_rows <= 25_000 and (n_rows / max(n_total_obs, 1)) < 0.05:
                col_lookup = np.full(n_total_vars, -1, dtype=np.int32)
                col_lookup[col_arr] = np.arange(n_cols, dtype=np.int32)
                for out_i, r in enumerate(sorted_rows):
                    p0 = int(indptr[r])
                    p1 = int(indptr[r + 1])
                    if p1 <= p0:
                        continue
                    cols = x_indices[p0:p1]
                    mapped = col_lookup[cols]
                    keep = mapped >= 0
                    if np.any(keep):
                        vals = x_data[p0:p1]
                        out[out_i, mapped[keep]] = vals[keep]
            else:
                # Contiguous block streaming for large subsets (e.g., 500k SPNs)
                block_rows = 400_000
                pos_ptr = 0
                for start in range(0, n_total_obs, block_rows):
                    stop = min(start + block_rows, n_total_obs)
                    # Find sorted_rows falling inside [start, stop)
                    end_ptr = int(np.searchsorted(sorted_rows, stop, side="left"))
                    if end_ptr <= pos_ptr:
                        continue
                    local_rows = sorted_rows[pos_ptr:end_ptr] - start
                    p0 = int(indptr[start])
                    p1 = int(indptr[stop])
                    b_ptr = indptr[start : stop + 1] - p0
                    b_data = x_data[p0:p1]
                    b_idx = x_indices[p0:p1]
                    csr = sp.csr_matrix((b_data, b_idx, b_ptr), shape=(stop - start, n_total_vars))
                    sub = csr[local_rows][:, col_arr]
                    out[pos_ptr:end_ptr] = sub.toarray().astype(np.float32, copy=False)
                    pos_ptr = end_ptr
        else:
            # Dense dataset fallback
            chunk = 100_000
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                out[s:e] = np.asarray(x_node[sorted_rows[s:e], :])[:, col_arr].astype(np.float32, copy=False)

    return out[inv_order], selected_genes


def center_marmoset_spn_coords(df: pd.DataFrame, buffer_frac: float = 0.05) -> pd.DataFrame:
    """Translate per-section marmoset SPN rotated coordinates into a shared positive box."""
    df = df.copy()
    extents_x, extents_y = [], []
    for _, grp in df.groupby("brain_section_barcode", sort=False):
        extents_x.append(grp["x_um"].max() - grp["x_um"].min())
        extents_y.append(grp["y_um"].max() - grp["y_um"].min())
    shift_x = max(extents_x) * (1.0 + buffer_frac) / 2.0
    shift_y = max(extents_y) * (1.0 + buffer_frac) / 2.0

    xc = np.empty(len(df), dtype=np.float64)
    yc = np.empty(len(df), dtype=np.float64)
    for _, idx in df.groupby("brain_section_barcode", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        xv = df["x_um"].to_numpy()[pos]
        yv = df["y_um"].to_numpy()[pos]
        xc[pos] = xv - np.median(xv) + shift_x
        yc[pos] = yv - np.median(yv) + shift_y
    df["x_spn"] = xc
    df["y_spn"] = yc
    return df


def compute_smooth_field(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    res: int = 120,
    sigma_um: float,
    margin_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin scattered cell values onto a 2D grid, Gaussian-smooth, and distance-mask."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from scipy.stats import binned_statistic_2d

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(y.min()), float(y.max())
    sigma_bins = sigma_um / max((x1 - x0) / res, 1e-6)

    x0_pad, x1_pad = x0 - 1.5 * margin_um, x1 + 1.5 * margin_um
    y0_pad, y1_pad = y0 - 1.5 * margin_um, y1 + 1.5 * margin_um

    ex = np.linspace(x0_pad, x1_pad, res + 1)
    ey = np.linspace(y0_pad, y1_pad, res + 1)

    sum_grid, _, _, _ = binned_statistic_2d(x, y, values, statistic="sum", bins=[ex, ey])
    cnt_grid, _, _, _ = binned_statistic_2d(x, y, values, statistic="count", bins=[ex, ey])
    num = gaussian_filter(np.nan_to_num(sum_grid.T, nan=0.0), sigma=sigma_bins)
    den = gaussian_filter(cnt_grid.T.astype(np.float64), sigma=sigma_bins)
    z_grid = num / np.maximum(den, 1e-9)

    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])
    gx, gy = np.meshgrid(cx, cy)

    dists, _ = cKDTree(np.column_stack([x, y])).query(
        np.column_stack([gx.ravel(), gy.ravel()]), k=1
    )
    z_grid[dists.reshape(gx.shape) > margin_um] = np.nan
    return gx, gy, z_grid


def compute_spn_pcg_bundle(data_dir: Path, species: str) -> dict:
    """Compute from-scratch SPN PCg and 12-level shared species contours from ABC Atlas 20261101.

    Uses the no-entropy SPN set (abc_atlas_visualization == True with Human-23 reassigned
    to STRd D1 Matrix SPN), retains all macaque panel features with mean > 0.25 (256 features),
    standardizes ln expression with sample SD (ddof=1), and assigns contour bins via pd.cut.
    """
    from scipy.interpolate import RegularGridInterpolator
    from sklearn.decomposition import PCA

    obs_all = load_species_obs(data_dir, species, entropy_filter=False)
    spn = obs_all[obs_all["Group"].isin(SPN_GROUPS)].copy().reset_index(drop=True)

    # Filter features with mean batch-normalized raw expression > 0.25.
    # Retain all macaque panel features above 0.25 (256 features) matching the SPN PCA pipeline;
    # exclude DRD2 in human if present.
    bnraw_path = data_dir / SPECIES_FILES[species]["bnraw"]
    use_clean = species == "marmoset"
    raw_mat, panel_genes = extract_h5ad_expression(bnraw_path, spn["cell_label"], clean_only=use_clean)
    gene_means = raw_mat.mean(axis=0)
    keep_genes = [
        g for g, m in zip(panel_genes, gene_means)
        if m > 0.25 and not (species == "human" and g == "DRD2")
    ]
    del raw_mat

    # Extract batch-normalized ln expression for retained features, z-score (ddof=1), and run 10-PC PCA
    ln_path = data_dir / SPECIES_FILES[species]["ln"]
    ln_mat, _ = extract_h5ad_expression(ln_path, spn["cell_label"], genes=keep_genes, clean_only=use_clean)
    mean_v = ln_mat.mean(axis=0, dtype=np.float64)
    std_v = ln_mat.std(axis=0, ddof=1, dtype=np.float64)
    std_v[std_v == 0.0] = 1.0
    z_mat = ((ln_mat.astype(np.float64) - mean_v) / std_v).astype(np.float32)
    del ln_mat

    pca = PCA(n_components=10, svd_solver="full", random_state=0)
    scores = pca.fit_transform(z_mat)
    del z_mat

    pcg = scores[:, 1].astype(np.float64)
    # Orient deterministically so dorsal SPNs are positive and ventral SPNs are negative
    mean_strd = float(pcg[spn["Group"].isin(STRD_GROUPS).to_numpy()].mean())
    mean_strv = float(pcg[spn["Group"].isin(STRV_GROUPS).to_numpy()].mean())
    if mean_strd < mean_strv:
        pcg = -pcg
    spn["PCg"] = pcg

    if species == "marmoset":
        spn = center_marmoset_spn_coords(spn)
        # Also align all section observations to the same per-section SPN center for inset plotting
        obs_all = obs_all.copy()
        spn_shift = (
            spn.groupby("brain_section_barcode", sort=False)
            .agg(dx=("x_spn", "first"), rx=("x_um", "first"), dy=("y_spn", "first"), ry=("y_um", "first"))
        )
        spn_shift["off_x"] = spn_shift["dx"] - spn_shift["rx"]
        spn_shift["off_y"] = spn_shift["dy"] - spn_shift["ry"]
        obs_all = obs_all.merge(spn_shift[["off_x", "off_y"]], on="brain_section_barcode", how="left")
        obs_all["x_spn"] = obs_all["x_um"] + obs_all["off_x"].fillna(0.0)
        obs_all["y_spn"] = obs_all["y_um"] + obs_all["off_y"].fillna(0.0)
    else:
        spn["x_spn"] = spn["x_um"]
        spn["y_spn"] = spn["y_um"]
        obs_all["x_spn"] = obs_all["x_um"]
        obs_all["y_spn"] = obs_all["y_um"]

    sigma_um = {"marmoset": 150.0, "macaque": 300.0, "human": 600.0}[species]
    margin_um = {"marmoset": 50.0, "macaque": 100.0, "human": 200.0}[species]

    grids = {}
    pooled_vals = []
    for z_val, grp in spn.groupby("z_order", sort=True):
        gx, gy, z_grid = compute_smooth_field(
            grp["x_spn"].to_numpy(),
            grp["y_spn"].to_numpy(),
            grp["PCg"].to_numpy(),
            res=120,
            sigma_um=sigma_um,
            margin_um=margin_um,
        )
        grids[int(z_val)] = (gx, gy, z_grid)
        finite = z_grid[np.isfinite(z_grid)]
        if finite.size:
            pooled_vals.append(finite)

    pooled = np.concatenate(pooled_vals)
    levels = np.linspace(float(pooled.min()), float(pooled.max()), 13)
    norm = mcolors.BoundaryNorm(levels, ncolors=plt.get_cmap("viridis").N)

    # Interpolate smoothed contour field back to SPN cells and assign 0..11 contour bin
    contour_vals = np.full(len(spn), np.nan, dtype=np.float64)
    for z_val, (gx, gy, z_grid) in grids.items():
        mask = (spn["z_order"] == z_val).to_numpy()
        if not mask.any():
            continue
        interp = RegularGridInterpolator(
            (gy[:, 0], gx[0, :]), z_grid, bounds_error=False, fill_value=np.nan
        )
        pts = np.column_stack([spn["y_spn"].to_numpy()[mask], spn["x_spn"].to_numpy()[mask]])
        contour_vals[mask] = interp(pts)
    spn["contour_coord"] = contour_vals
    bins_cut = pd.cut(contour_vals, bins=levels, include_lowest=True, labels=False)
    bins = np.where(pd.notna(bins_cut), np.nan_to_num(bins_cut, nan=-1).astype(int), -1)
    spn["contour_bin"] = bins

    return {
        "species": species,
        "spn": spn,
        "obs_all": obs_all,
        "n_genes": len(keep_genes),
        "levels": levels,
        "norm": norm,
        "grids": grids,
    }


def rotate_xy_display(
    x: np.ndarray,
    y: np.ndarray,
    angle_deg: float,
    origin: tuple[float, float],
    *,
    y_inverted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate 2D points counter-clockwise in display coordinates by angle_deg."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    ox, oy = origin
    dx = np.asarray(x, dtype=np.float64) - ox
    dy = np.asarray(y, dtype=np.float64) - oy
    if y_inverted:
        # In display coordinates where +y points downward, CCW rotation maps (dx, -dy) -> (dx', -dy')
        dx_r = c * dx + s * dy
        dy_r = -s * dx + c * dy
    else:
        dx_r = c * dx - s * dy
        dy_r = s * dx + c * dy
    return ox + dx_r, oy + dy_r


def rotate_marmoset_polygon(coords_xy: np.ndarray, midline_yx: np.ndarray) -> np.ndarray:
    """Rotate napari Xenium coordinates so the right-hemisphere midline lies vertically at x=0."""
    angle = math.atan2(
        midline_yx[1, 0] - midline_yx[0, 0],
        midline_yx[1, 1] - midline_yx[0, 1],
    ) + math.pi / 2.0
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rot_line = midline_yx[:, ::-1] @ rot
    rot_pts = coords_xy @ rot
    if rot_line[:, 0].mean() > rot_pts[:, 0].mean():
        angle -= math.pi
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        rot_line = midline_yx[:, ::-1] @ rot
        rot_pts = coords_xy @ rot
    rot_pts = rot_pts.copy()
    rot_pts[:, 0] -= rot_line[0, 0]
    return rot_pts


def _extract_feature_polys(feature: dict) -> list[np.ndarray]:
    geom = feature["geometry"]
    gtype = geom["type"]
    if gtype == "Polygon":
        return [np.asarray(geom["coordinates"][0], dtype=np.float64)]
    if gtype == "MultiPolygon":
        return [np.asarray(poly[0], dtype=np.float64) for poly in geom["coordinates"]]
    if gtype == "GeometryCollection":
        polys = []
        for sub in geom["geometries"]:
            if sub["type"] == "Polygon":
                polys.append(np.asarray(sub["coordinates"][0], dtype=np.float64))
        return polys
    if gtype == "LineString":
        return [np.asarray(geom["coordinates"], dtype=np.float64)]
    return []


def load_region_polygons(
    data_dir: Path,
    species: str,
    section_key: str,
    layer_name: str,
) -> list[np.ndarray]:
    """Load manual region outline polygons (in um) from flat GeoJSON files in data_dir."""
    if species == "marmoset":
        matches = sorted(data_dir.glob(f"*{section_key}*manual_annotations*.geojson"))
    elif species == "macaque":
        matches = sorted(data_dir.glob(f"QM23.50.001*{section_key}_manual_annotations*.geojson"))
    else:
        matches = sorted(data_dir.glob(f"H22.30.001*{section_key}_manual_annotations*.geojson"))
    if not matches:
        return []

    obj = json.loads(matches[0].read_text())
    features = obj.get("features", [])
    target = [f for f in features if f.get("properties", {}).get("layer_name") == layer_name]
    if not target:
        return []

    midline_yx = None
    if species == "marmoset":
        mid_feats = [f for f in features if f.get("properties", {}).get("layer_name") == "midline"]
        if mid_feats:
            midline_yx = _extract_feature_polys(mid_feats[0])[0]

    out = []
    scale = 1.0 if species == "marmoset" else 20.0
    for poly in _extract_feature_polys(target[0]):
        arr = poly.copy() * scale
        # Napari manual annotations store (y, x); swap to (x, y)
        arr = arr[:, [1, 0]]
        if species == "marmoset" and midline_yx is not None:
            arr = rotate_marmoset_polygon(arr, midline_yx)
        out.append(arr)
    return out


def load_hemisphere_outline(
    data_dir: Path,
    species: str,
    section_key: str,
) -> np.ndarray | None:
    """Load hemisphere outline polygon (in um) for a section or slab."""
    if species == "marmoset":
        matches = sorted(data_dir.glob(f"marmoset_hemisphere_outline_rotated_coords_*{section_key}*.geojson"))
        if not matches:
            return None
        obj = json.loads(matches[0].read_text())
        if "geometries" in obj and obj["geometries"]:
            return np.asarray(obj["geometries"][0]["coordinates"][0], dtype=np.float64)
        return None
    fn = "QM23.50.001_slab_polygons.json" if species == "macaque" else "H22.30.001_slab_polygons.json"
    obj = json.loads((data_dir / fn).read_text())
    key = section_key.replace(".", "")
    if key.startswith("QM2350001") or key.startswith("H2230001"):
        # Extract slab code like CX45 or CX20
        parts = section_key.split(".")
        key = "".join(parts[-2:])
    if key not in obj:
        return None
    # Slab polygons are in 20 um/px slab-pixel space; convert to um
    return np.asarray(obj[key], dtype=np.float64) * 20.0


def compute_2d_proportion_hist(
    x: np.ndarray,
    y: np.ndarray,
    is_category: np.ndarray,
    binsize: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 2D spatial proportion histogram with NaN for empty bins."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.asarray(is_category, dtype=bool)
    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(y.min()), float(y.max())
    nx = max(1, int((x1 - x0) / binsize))
    ny = max(1, int((y1 - y0) / binsize))
    h_all, xe, ye = np.histogram2d(x, y, bins=[nx, ny], range=[[x0, x1], [y0, y1]])
    h_cat, _, _ = np.histogram2d(x[mask], y[mask], bins=[nx, ny], range=[[x0, x1], [y0, y1]])
    prop = np.full_like(h_all, np.nan, dtype=np.float64)
    occ = h_all > 0
    prop[occ] = h_cat[occ] / h_all[occ]
    return prop, xe, ye


def compute_kde_80_contour(
    x: np.ndarray,
    y: np.ndarray,
    grid_n: int = 200,
    pad_frac: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Compute 2D Gaussian KDE and density threshold enclosing 80% of cells."""
    from scipy.stats import gaussian_kde

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return None
    pts = np.vstack([x, y])
    try:
        kde = gaussian_kde(pts)
    except np.linalg.LinAlgError:
        return None
    cell_dens = kde(pts)
    thresh = float(np.quantile(cell_dens, 0.20))

    dx = max(float(x.max() - x.min()), 100.0) * pad_frac
    dy = max(float(y.max() - y.min()), 100.0) * pad_frac
    gx, gy = np.meshgrid(
        np.linspace(x.min() - dx, x.max() + dx, grid_n),
        np.linspace(y.min() - dy, y.max() + dy, grid_n),
    )
    zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    return gx, gy, zz, thresh


def draw_scalebar(
    ax: plt.Axes,
    length_um: float,
    label: str = "",
    *,
    loc: str = "lower right",
    pad_frac: tuple[float, float] = (0.06, 0.06),
    lw: float = 2.0,
    fontsize: float = 7.0,
    color: str = "black",
) -> None:
    """Draw a clean horizontal scale bar in data coordinates respecting axis orientation."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_span = x1 - x0
    y_span = y1 - y0
    if "right" in loc:
        xb = x1 - x_span * pad_frac[0]
        xa = xb - math.copysign(length_um, x_span)
    else:
        xa = x0 + x_span * pad_frac[0]
        xb = xa + math.copysign(length_um, x_span)

    if "lower" in loc:
        yb = y0 + y_span * pad_frac[1]
        text_y = yb - y_span * 0.04
        va = "top"
    else:
        yb = y1 - y_span * pad_frac[1]
        text_y = yb + y_span * 0.04
        va = "bottom"

    ax.plot([xa, xb], [yb, yb], color=color, linewidth=lw, solid_capstyle="butt", clip_on=False)
    if label:
        ax.text(
            0.5 * (xa + xb),
            text_y,
            label,
            ha="center",
            va=va,
            fontsize=fontsize,
            color=color,
            clip_on=False,
        )


def compute_sth_axes(df: pd.DataFrame, species: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-section centered VM-to-DL major and orthogonal minor axis coordinates (um).

    Centering each coronal section before SVD removes rostral-to-caudal slab drift.
    Major axis increases from ventromedial (low x, ventral) to dorsolateral (high x, dorsal).
    """
    maj = np.zeros(len(df), dtype=np.float64)
    minor = np.zeros(len(df), dtype=np.float64)
    x_all = df["x_um"].to_numpy(dtype=np.float64)
    y_all = df["y_um"].to_numpy(dtype=np.float64)
    if species != "marmoset":
        y_all = -y_all

    for _, idx in df.groupby("z_order", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        x = x_all[pos]
        y = y_all[pos]
        coords = np.column_stack([x - x.mean(), y - y.mean()])
        _, _, vt = np.linalg.svd(coords, full_matrices=False)
        u_maj = vt[0].copy()
        if u_maj[0] < 0:
            u_maj = -u_maj
        u_min = np.array([-u_maj[1], u_maj[0]])
        maj[pos] = coords @ u_maj
        minor[pos] = coords @ u_min
    return maj, minor


def normalize_sth_major_per_section(df: pd.DataFrame, maj: np.ndarray) -> np.ndarray:
    """Normalize per-section STH major-axis positions onto [0, 1] (VM=0, DL=1)."""
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("z_order", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        vals = maj[pos]
        lo, hi = np.quantile(vals, [0.02, 0.98])
        out[pos] = np.clip((vals - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return out
