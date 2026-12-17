# MIT License
"""Clean-room cross-species DL-VM gradient and spatial imputation helpers (Human, Macaque, Marmoset, Mouse)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from _spatial_common import extract_binary_contours, read_h5_cat_or_str, read_h5_str


def load_mgi_1to1_dict(rpt_path: Path) -> Dict[str, str]:
    df = pd.read_csv(rpt_path, sep="\t")
    mm = df[df["Common Organism Name"] == "mouse, laboratory"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    hs = df[df["Common Organism Name"] == "human"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    merged = hs.merge(mm, on="DB Class Key", suffixes=("_human", "_mouse"))
    merged = merged.drop_duplicates("Symbol_human").drop_duplicates("Symbol_mouse")
    return dict(zip(merged["Symbol_human"].values, merged["Symbol_mouse"].values))


def _read_h5_rows_and_cols(
    h5_file: h5py.File,
    row_indices: np.ndarray,
    col_indices: np.ndarray | None = None,
    chunk_rows: int = 80_000,
) -> np.ndarray:
    """Read selected rows (and optional columns) from either dense Dataset or CSR Group f['X']."""
    X = h5_file["X"]
    row_indices = np.asarray(row_indices, dtype=np.int64)
    if isinstance(X, h5py.Dataset):
        order = np.argsort(row_indices)
        sorted_r = row_indices[order]
        n_cols = X.shape[1] if col_indices is None else len(col_indices)
        out_sorted = np.empty((len(sorted_r), n_cols), dtype=np.float32)
        for i0 in range(0, len(sorted_r), 2000):
            i1 = min(i0 + 2000, len(sorted_r))
            blk = X[sorted_r[i0:i1], :]
            if col_indices is not None:
                blk = blk[:, col_indices]
            out_sorted[i0:i1] = blk.astype(np.float32)
        out = np.empty_like(out_sorted)
        out[order] = out_sorted
        return out

    shape = tuple(int(v) for v in X.attrs["shape"])
    n_rows, n_vars = shape
    indptr = X["indptr"][:]
    if col_indices is None:
        n_cols = n_vars
        col_lookup = np.arange(n_vars, dtype=np.int32)
    else:
        col_indices = np.asarray(col_indices, dtype=np.int64)
        n_cols = len(col_indices)
        col_lookup = np.full(n_vars, -1, dtype=np.int32)
        for j, c in enumerate(col_indices):
            col_lookup[c] = j

    row_map = np.full(n_rows, -1, dtype=np.int32)
    row_map[row_indices] = np.arange(len(row_indices), dtype=np.int32)
    out = np.zeros((len(row_indices), n_cols), dtype=np.float32)
    r_min, r_max = int(row_indices.min()), int(row_indices.max()) + 1
    for r0 in range(r_min, r_max, chunk_rows):
        r1 = min(r0 + chunk_rows, r_max)
        if not np.any(row_map[r0:r1] >= 0):
            continue
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p0 == p1:
            continue
        idx = X["indices"][p0:p1]
        mc = col_lookup[idx]
        keep_c = mc >= 0
        if not np.any(keep_c):
            continue
        counts = np.diff(indptr[r0 : r1 + 1])
        rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
        mr = row_map[rows_c]
        keep = keep_c & (mr >= 0)
        if not np.any(keep):
            continue
        dat = X["data"][p0:p1][keep].astype(np.float32)
        out[mr[keep], mc[keep]] = dat
    return out


def compute_mouse_sec50_imputed_dlvm(
    data_dir: Path,
    n_bins: int = 300,
    return_matrix_genes: Sequence[str] | None = None,
) -> dict:
    """Compute Mouse WMB imputed section 50 right-hemisphere CP+ACB DL-VM correlations (8,460 genes)."""
    import nrrd

    ccf = pd.read_csv(data_dir / "ccf_parcellation_to_term_membership.csv")
    ccf_str = ccf[ccf["parcellation_term_set_name"] == "structure"].drop_duplicates("parcellation_label").copy()
    ccf_str["ccf_id"] = ccf_str["parcellation_label"].astype(str).str.rsplit("-", n=1).str[-1].astype(int)
    cp_ids = set(ccf_str[ccf_str["parcellation_term_acronym"] == "CP"]["ccf_id"])
    acb_ids = set(ccf_str[ccf_str["parcellation_term_acronym"] == "ACB"]["ccf_id"])
    idx_to_acr = ccf_str.set_index("ccf_id")["parcellation_term_acronym"].to_dict()

    vol, _ = nrrd.read(str(data_dir / "annotation_25.nrrd"))
    best_ap, best_score = 180, -1
    for ap in range(120, 260, 2):
        sl = vol[ap, :, :]
        n_cp = int(np.isin(sl, list(cp_ids)).sum())
        n_acb = int(np.isin(sl, list(acb_ids)).sum())
        score = min(n_cp, n_acb * 3) + 0.1 * (n_cp + n_acb)
        if score > best_score:
            best_score = score
            best_ap = ap
    sl = vol[best_ap, :, :]
    ys, xs = np.where(sl > 0)
    sl_crop = sl[max(int(ys.min()) - 6, 0) : min(int(ys.max()) + 6, sl.shape[0]),
                 max(int(xs.min()) - 6, 0) : min(int(xs.max()) + 6, sl.shape[1])]

    mf = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["cell_label", "brain_section_label", "x", "y", "class", "subclass", "supertype"],
    )
    sec50 = mf[mf["brain_section_label"] == "C57BL6J-638850.50"].copy()
    sx, sy = sec50["x"].values, sec50["y"].values
    px = np.clip(np.round((sx - sx.min()) / max(sx.max() - sx.min(), 1e-6) * (sl_crop.shape[1] - 1)).astype(int), 0, sl_crop.shape[1] - 1)
    py = np.clip(np.round((sy - sy.min()) / max(sy.max() - sy.min(), 1e-6) * (sl_crop.shape[0] - 1)).astype(int), 0, sl_crop.shape[0] - 1)
    sec50["struct"] = [idx_to_acr.get(int(i), "unassigned") for i in sl_crop[py, px]]

    x_mid = float(np.median(sx))
    right_str = sec50[(sec50["x"] > x_mid) & sec50["struct"].isin(["CP", "ACB"])].copy()
    cell_set = set(right_str["cell_label"].astype(str).values)

    with h5py.File(data_dir / "C57BL6J-638850-imputed-log2.h5ad", "r") as f:
        obs_cells = read_h5_str(f["obs"]["cell_label"])
        var_syms = read_h5_cat_or_str(f["var"], "gene_symbol") if "gene_symbol" in f["var"] else read_h5_str(f["var"]["_index"])
        cell_to_row = {c: i for i, c in enumerate(obs_cells) if c in cell_set}
        right_str = right_str[right_str["cell_label"].astype(str).isin(cell_to_row)].copy()
        row_idx = np.array([cell_to_row[c] for c in right_str["cell_label"].astype(str).values], dtype=np.int64)
        X_sub = _read_h5_rows_and_cols(f, row_idx, col_indices=None)  # (n_cells, ~8460) float32

    # Anatomical DL-VM axis on right hemisphere (matches mouse_gradient_figure.ipynb Cell 15-17)
    rad = np.deg2rad(40.0)
    rx = right_str["x"].values * np.cos(rad) - right_str["y"].values * np.sin(rad)
    _, edges = np.histogram(rx, bins=n_bins)
    bins = np.digitize(rx, edges)
    uniq_b, inv_b = np.unique(bins, return_inverse=True)
    b_cnt = np.bincount(inv_b, minlength=len(uniq_b)).astype(np.float64)
    B = sp.csr_matrix((1.0 / b_cnt[inv_b], (inv_b, np.arange(len(right_str)))), shape=(len(uniq_b), len(right_str)))
    binned = np.asarray(B @ X_sub, dtype=np.float64)

    mu = binned.mean(axis=0)
    sd = binned.std(axis=0, ddof=0)
    valid = sd > 1e-12
    x_idx = np.arange(len(uniq_b), dtype=np.float64)
    x_z = (x_idx - x_idx.mean()) / x_idx.std(ddof=0)
    r_vals = np.full(binned.shape[1], np.nan, dtype=np.float64)
    r_vals[valid] = (x_z[:, None] * ((binned[:, valid] - mu[valid]) / sd[valid])).mean(axis=0)

    corr_ser = pd.Series(r_vals, index=var_syms).groupby(level=0).mean().dropna().sort_values(ascending=False)

    xy = np.column_stack([right_str["x"].values, right_str["y"].values])
    structs = right_str["struct"].astype(str).values
    contours: List[np.ndarray] = []
    for reg in ("CP", "ACB"):
        rm = structs == reg
        if rm.sum() >= 50:
            contours.extend(extract_binary_contours(xy, rm, scale=0.04, close_k=7, erode_k=1, keep_all=False, min_area=15))

    out = {
        "corr": corr_ser,
        "xy": xy,
        "structs": structs,
        "contours": contours,
        "classes": right_str["class"].astype(str).values,
        "subclasses": right_str["subclass"].astype(str).values,
        "n_cells": int(len(right_str)),
        "var_syms": var_syms,
        "X_sub": X_sub if return_matrix_genes is None else None,
    }
    if return_matrix_genes is not None:
        sym_to_j = {}
        for j, s in enumerate(var_syms):
            if s not in sym_to_j:
                sym_to_j[s] = j
        out["gene_expr"] = {
            g: X_sub[:, sym_to_j[g]].astype(np.float64) for g in return_matrix_genes if g in sym_to_j
        }
    return out


def _classify_nhp_anterior_modules(xy_mm: np.ndarray, groups: np.ndarray, is_str: np.ndarray, is_marmoset: bool) -> np.ndarray:
    """Classify anterior Macaque (CX.43.Plane.09) or Marmoset (CX.42.20.07) full slab into anatomical modules for black contours."""
    tree = cKDTree(xy_mm)
    k = min(50, max(10, len(xy_mm) // 1000))
    _, idx = tree.query(xy_mm, k=k, workers=1)
    uniq_g, gid = np.unique(groups.astype(str), return_inverse=True)
    g2i = {g: i for i, g in enumerate(uniq_g)}
    nbr_g = gid[idx]

    def _frac(names: list[str]) -> np.ndarray:
        ids = [g2i[n] for n in names if n in g2i]
        if not ids:
            return np.zeros(len(xy_mm), dtype=np.float64)
        return np.isin(nbr_g, ids).mean(axis=1)

    f_epen = _frac(["Ependymal"])
    f_oligo = _frac(["Oligo OPALIN", "Oligo PLEKHG1", "ImOligo", "COP", "OPC"])
    f_strv = _frac(["STRv D1 SPN", "STRv D2 SPN", "STRv D1 NUDAP eSPN", "STRv D1 MSN", "STRv D2 MSN", "STRv D1 NUDAP MSN"])
    f_strd = _frac(["STRd D1 Matrix SPN", "STRd D2 Matrix SPN", "STRd D1 Striosome SPN", "STRd D2 Striosome SPN",
                    "STRd D1 Matrix MSN", "STRd D2 Matrix MSN", "STRd D1 Striosome MSN", "STRd D2 Striosome MSN"])

    mod = np.full(len(xy_mm), "White_matter", dtype=object)
    mod[f_epen >= 0.08] = "Ependymal_zone"
    in_gm = is_str & (f_oligo < 0.55) & (mod != "Ependymal_zone")
    is_strv_m = in_gm & (f_strv > f_strd * 0.65)
    is_strd_m = in_gm & ~is_strv_m
    mod[is_strv_m] = "STRv"
    if np.any(is_strd_m):
        xs = xy_mm[is_strd_m, 0]
        ys = xy_mm[is_strd_m, 1]
        if not is_marmoset:
            proj = (xs - np.median(xs)) + 0.65 * (ys - np.median(ys))
            thr = float(np.percentile(proj, 52))
            mod[is_strd_m] = np.where(proj <= thr, "Caudate", "Putamen")
        else:
            proj = (xs - np.median(xs)) - 0.55 * (ys - np.median(ys))
            thr = float(np.percentile(proj, 50))
            mod[is_strd_m] = np.where(proj <= thr, "Caudate", "Putamen")
    return mod


def compute_primate_str_imputed_dlvm(
    data_dir: Path,
    species: str,
    genes: Sequence[str],
    n_bins: int = 150,
) -> dict:
    """Impute Cross-Species HMBA snRNA-seq cluster means onto FULL anterior Macaque (CX.43.Plane.09) or Marmoset (CX.42.20.07) section."""
    if species == "Macaque":
        sec_id = "QM23.50.001.CX.43.Plane.09"
        meta = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
        meta = meta[meta["qc_pass"] == True].copy()
        coords = pd.read_csv(
            data_dir / "macaque_merscope_slab_plane_coordinates.csv",
            usecols=["cell_label", "slab_plane_label", "x_slab_mm", "y_slab_mm"],
        )
        coords = coords[coords["slab_plane_label"] == sec_id].rename(columns={"x_slab_mm": "x_mm", "y_slab_mm": "y_mm"})
        ann = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
        mmc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group", "cluster_alias"])
        prefix = "Macaque-"
        inv_y = True
    elif species == "Marmoset":
        sec_id = "CJ23.56.004.CX.42.20.07"
        meta = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
        meta = meta[(meta["brain_section_label"] == sec_id) & (meta["qc_pass"] == True)].copy()
        coords = pd.read_csv(
            data_dir / "marmoset_xenium_rotated_coordinates.csv",
            usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"],
        ).rename(columns={"x_rotated_mm": "x_mm", "y_rotated_mm": "y_mm"})
        ann = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
        mmc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group", "cluster_alias"])
        prefix = "Marmoset-"
        inv_y = False
    else:
        raise ValueError(f"Unsupported species: {species}")

    # Load FULL tissue section (all qc_pass cells, NOT restricted to STR) so 7F & S19C show complete un-eroded sections
    df = coords.merge(meta[["cell_label"]], on="cell_label", how="inner")
    df = df.merge(ann, on="cell_label", how="inner").merge(mmc, on="cell_label", how="inner")

    # Compute Cross-Species HMBA snRNA-seq cluster means for requested genes
    c2c = pd.read_csv(data_dir / "hmba_cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    c2c_sp = c2c[c2c["cluster_alias"].astype(str).str.startswith(prefix)].copy()
    uniq_cl = sorted(c2c_sp["cluster_alias"].unique().tolist())
    cl_to_id = {c: i for i, c in enumerate(uniq_cl)}
    cell_to_cl = dict(zip(c2c_sp["cell_label"].values, [cl_to_id[c] for c in c2c_sp["cluster_alias"].values]))

    genes = list(genes)
    sum_g = np.zeros((len(uniq_cl), len(genes)), dtype=np.float64)
    cnt_g = np.zeros(len(uniq_cl), dtype=np.int64)
    with h5py.File(data_dir / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad", "r") as f:
        obs_cells = read_h5_str(f["obs"]["cell_label"])
        var_syms = read_h5_cat_or_str(f["var"], "gene_symbol")
        sym_to_col = {}
        for i, s in enumerate(var_syms):
            if s not in sym_to_col:
                sym_to_col[s] = i
        col_lookup = np.full(len(var_syms), -1, dtype=np.int32)
        for j, g in enumerate(genes):
            if g in sym_to_col:
                col_lookup[sym_to_col[g]] = j

        row_cl = np.array([cell_to_cl.get(c, -1) for c in obs_cells], dtype=np.int32)
        valid = row_cl >= 0
        cnt_g += np.bincount(row_cl[valid], minlength=len(uniq_cl))
        grp = f["X"]
        indptr = grp["indptr"][:]
        for r0 in range(0, len(obs_cells), 150_000):
            r1 = min(r0 + 150_000, len(obs_cells))
            if not np.any(row_cl[r0:r1] >= 0):
                continue
            p0, p1 = int(indptr[r0]), int(indptr[r1])
            if p0 == p1:
                continue
            idx = grp["indices"][p0:p1]
            mc = col_lookup[idx]
            keep_c = mc >= 0
            if not np.any(keep_c):
                continue
            counts = np.diff(indptr[r0 : r1 + 1])
            rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
            rc = row_cl[rows_c]
            keep = keep_c & (rc >= 0)
            if not np.any(keep):
                continue
            dat = grp["data"][p0:p1][keep].astype(np.float64)
            np.add.at(sum_g, (rc[keep], mc[keep]), dat)

    cl_means = sum_g / np.where(cnt_g[:, None] > 0, cnt_g[:, None], 1.0)
    cl_df = pd.DataFrame(cl_means, index=uniq_cl, columns=genes)

    matched_mask = df["cluster_alias"].isin(cl_df.index).values
    df = df[matched_mask].reset_index(drop=True)
    expr_full = cl_df.loc[df["cluster_alias"].values].values  # (n_full, n_genes)
    xy_full = np.column_stack([df["x_mm"].values, df["y_mm"].values]).astype(np.float64)
    is_str = df["STR"].astype(bool).values

    # Anatomical region contours on FULL section (outer boundary + Caudate, Putamen, STRv, Ependymal_zone)
    mods_full = _classify_nhp_anterior_modules(xy_full, df["Group"].astype(str).values, is_str, is_marmoset=(species == "Marmoset"))
    scale_c = 0.06 if species == "Macaque" else 0.04
    contours: List[np.ndarray] = []
    contours.extend(extract_binary_contours(xy_full, np.ones(len(xy_full), dtype=bool), scale=scale_c, close_k=9, erode_k=1, keep_all=False, min_area=30))
    for mname in ("Caudate", "Putamen", "STRv", "Ependymal_zone"):
        mm = mods_full == mname
        if mm.sum() >= 250:
            contours.extend(extract_binary_contours(xy_full, mm, scale=scale_c, close_k=7, erode_k=1, keep_all=(mname == "Ependymal_zone"), min_area=20))

    # Compute 1D DL-VM correlation strictly on striatal gray matter (Caudate + Putamen + STRv, excluding internal-capsule white matter)
    # along the exact anatomical 45-degree DL-VM diagonal (+x lateral, dorsal up -> [1, -1]/sqrt(2) for inv_y=True, [1, +1]/sqrt(2) for inv_y=False)
    gm_mask = np.isin(mods_full, ["Caudate", "Putamen", "STRv"])
    if gm_mask.sum() < 500:
        gm_mask = is_str
    xy_str = xy_full[gm_mask]
    expr_str = expr_full[gm_mask]
    v_axis = np.array([1.0, -1.0 if inv_y else 1.0], dtype=np.float64) / np.sqrt(2.0)

    proj = xy_str @ v_axis
    _, edges = np.histogram(proj, bins=n_bins)
    bins = np.digitize(proj, edges)
    uniq_b, inv_b = np.unique(bins, return_inverse=True)
    b_cnt = np.bincount(inv_b, minlength=len(uniq_b)).astype(np.float64)
    B = sp.csr_matrix((1.0 / b_cnt[inv_b], (inv_b, np.arange(len(xy_str)))), shape=(len(uniq_b), len(xy_str)))
    binned = np.asarray(B @ expr_str, dtype=np.float64)

    mu = binned.mean(axis=0)
    sd = binned.std(axis=0, ddof=0)
    valid = sd > 1e-12
    x_idx = np.arange(len(uniq_b), dtype=np.float64)
    x_z = (x_idx - x_idx.mean()) / x_idx.std(ddof=0)
    r_vals = np.full(len(genes), np.nan, dtype=np.float64)
    r_vals[valid] = (x_z[:, None] * ((binned[:, valid] - mu[valid]) / sd[valid])).mean(axis=0)

    return {
        "section": sec_id,
        "n_cells": int(is_str.sum()),
        "n_cells_full": int(len(df)),
        "xy": xy_full,
        "inv_y": inv_y,
        "contours": contours,
        "axis_vector": [round(float(v_axis[0]), 4), round(float(v_axis[1]), 4)],
        "corr": pd.Series(r_vals, index=genes),
        "gene_expr": {g: expr_full[:, i] for i, g in enumerate(genes)},
    }
