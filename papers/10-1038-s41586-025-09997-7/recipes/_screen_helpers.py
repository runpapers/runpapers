"""Shared pure-Python helpers for the initial 44-TF cortical Perturb-seq screen recipes."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import openpyxl
import pandas as pd
from scipy import sparse

SUPERVISED_ORDER = [
    "RG_DIV",
    "RG-Astro",
    "IPC_EN",
    "EN_ImN",
    "EN",
    "IPC_IN",
    "IN",
    "OPC-Oligo",
    "Vasc",
    "MG",
    "Technical",
]

# Alphabetical Scanpy/dittoSeq palette used in Fig. 1D
SUPERVISED_COLORS = {
    "EN": "#1F77B4",
    "EN_ImN": "#FF7F0E",
    "IN": "#2CA02C",
    "IPC_EN": "#D62728",
    "IPC_IN": "#9467BD",
    "MG": "#8C564B",
    "OPC-Oligo": "#E377C2",
    "RG-Astro": "#BCBD22",
    "RG_DIV": "#17BECF",
    "Technical": "#AEC7E8",
    "Vasc": "#FFBB78",
}

# ColorBrewer Set3 palette used in Fig. 1B
SET3_HEX = [
    "#8DD3C7",
    "#FFFFB3",
    "#BEBADA",
    "#FB8072",
    "#80B1D3",
    "#FDB462",
    "#B3DE69",
    "#FCCDE5",
    "#D9D9D9",
    "#BC80BD",
    "#CCEBC5",
    "#FFED6F",
]

EN_IN_SEVEN_CELLTYPES = [
    "RG_DIV",
    "RG-Astro",
    "IPC_EN",
    "EN_ImN",
    "EN",
    "IPC_IN",
    "IN",
]

PRIORITIZED_8_TFS = [
    "NR2E1",
    "ARX",
    "SOX2",
    "ZNF219",
    "NEUROD2",
    "PHF21A",
    "SOX9",
    "CTCF",
]

TARGET_44_TFS = [
    "ARX", "ASCL1", "ATF7", "BHLHE22", "CTCF", "DEAF1", "E2F1", "EMX1",
    "FOS", "JUN", "KAT7", "KLF10", "KLF11", "KLF3", "MEF2C", "MEIS2",
    "NEUROD2", "NEUROD6", "NFIA", "NFIB", "NR2E1", "NR4A2", "PHF21A", "POU2F1",
    "POU3F1", "POU3F2", "RFX2", "SATB2", "SOX2", "SOX5", "SOX6", "SOX9",
    "TBR1", "TCF12", "TCF3", "TCF7L1", "TFAP2C", "VEZF1", "ZBTB18", "ZBTB20",
    "ZNF148", "ZNF219", "ZNF281", "ZNF441",
]


def data_out_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def write_metrics(out_dir: Path, metrics: dict) -> None:
    def _clean(v):
        if isinstance(v, (np.bool_,)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, list):
            return [_clean(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _clean(val) for k, val in v.items()}
        return v

    (out_dir / "metrics.json").write_text(
        json.dumps(_clean(metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _decode_array(arr) -> np.ndarray:
    if arr.dtype.kind in ("S", "O"):
        return np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr],
            dtype=object,
        )
    return arr


def _read_h5_col(grp: h5py.Group, name: str):
    obj = grp[name]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_array(obj["categories"][:]).tolist()
        codes = obj["codes"][:]
        return pd.Categorical.from_codes(codes, categories=cats)
    return _decode_array(obj[:])


def read_h5ad_meta(
    h5_path: Path,
    obs_cols: Iterable[str] | None = None,
    obsm_keys: Iterable[str] = (),
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Read obs columns, selected obsm arrays, var_names, and obs_names without loading X."""
    with h5py.File(h5_path, "r") as f:
        obs_grp = f["obs"]
        obs_names = _decode_array(obs_grp["_index"][:])
        cols = list(obs_cols) if obs_cols is not None else [k for k in obs_grp.keys() if k != "_index"]
        data = {c: _read_h5_col(obs_grp, c) for c in cols}
        obs = pd.DataFrame(data, index=obs_names)
        obsm = {k: f["obsm"][k][:] for k in obsm_keys}
        var_names = _decode_array(f["var"]["_index"][:])
    return obs, obsm, var_names, obs_names


def read_h5ad_gene_log1p_norm(
    h5_path: Path,
    genes: list[str],
    target_sum: float = 1e4,
    exclude_highly_expressed: bool = True,
    max_fraction: float = 0.05,
    chunk_rows: int = 25000,
) -> pd.DataFrame:
    """Stream CSR X from an h5ad and compute Scanpy-identical normalize_total + log1p for requested genes."""
    with h5py.File(h5_path, "r") as f:
        var_names = _decode_array(f["var"]["_index"][:])
        obs_names = _decode_array(f["obs"]["_index"][:])
        var_idx = {g: i for i, g in enumerate(var_names)}
        missing = [g for g in genes if g not in var_idx]
        if missing:
            raise KeyError(f"Genes not found in h5ad: {missing}")
        target_col_ids = np.array([var_idx[g] for g in genes], dtype=np.int64)
        col_to_pos = {int(cid): pos for pos, cid in enumerate(target_col_ids)}

        x_grp = f["X"]
        n_cells, n_genes = int(x_grp.attrs["shape"][0]), int(x_grp.attrs["shape"][1])
        indptr = x_grp["indptr"][:]
        indices_ds = x_grp["indices"]
        data_ds = x_grp["data"]

        # Pass 1: total counts per cell + identify highly expressed genes (if requested)
        total_counts = np.zeros(n_cells, dtype=np.float64)
        highly_expr = np.zeros(n_genes, dtype=bool)
        col_lookup = np.full(n_genes, -1, dtype=np.int32)
        col_lookup[target_col_ids] = np.arange(len(genes), dtype=np.int32)
        out = np.zeros((n_cells, len(genes)), dtype=np.float32)

        for start in range(0, n_cells, chunk_rows):
            end = min(n_cells, start + chunk_rows)
            p0, p1 = int(indptr[start]), int(indptr[end])
            ptr = indptr[start : end + 1] - p0
            idx = indices_ds[p0:p1]
            dat = data_ds[p0:p1]
            dat_f = dat.astype(np.float64, copy=False)
            row_ids = np.repeat(np.arange(end - start, dtype=np.int32), np.diff(ptr))
            rs = np.bincount(row_ids, weights=dat_f, minlength=end - start)
            total_counts[start:end] = rs
            if exclude_highly_expressed:
                denom = rs[row_ids]
                hi_mask = (denom > 0) & (dat_f > max_fraction * denom)
                if np.any(hi_mask):
                    highly_expr[idx[hi_mask]] = True
            # Extract target gene raw counts in Pass 1 (O(1) lookup)
            pos = col_lookup[idx]
            m = pos >= 0
            if np.any(m):
                out[start + row_ids[m], pos[m]] = dat[m]

        # Pass 2: subtract highly expressed gene counts from total_counts
        if exclude_highly_expressed and np.any(highly_expr):
            size_factors = total_counts.copy()
            for start in range(0, n_cells, chunk_rows):
                end = min(n_cells, start + chunk_rows)
                p0, p1 = int(indptr[start]), int(indptr[end])
                ptr = indptr[start : end + 1] - p0
                idx = indices_ds[p0:p1]
                hi = highly_expr[idx]
                if np.any(hi):
                    dat_f = data_ds[p0:p1].astype(np.float64, copy=False)
                    row_ids = np.repeat(np.arange(end - start, dtype=np.int32), np.diff(ptr))
                    hi_sum = np.bincount(row_ids[hi], weights=dat_f[hi], minlength=end - start)
                    size_factors[start:end] -= hi_sum
        else:
            size_factors = total_counts

        # Normalize and log1p
        scale = np.where(size_factors > 0, target_sum / size_factors, 0.0)
        out = np.log1p(out * scale[:, None]).astype(np.float32)
    return pd.DataFrame(out, index=obs_names, columns=genes)


def read_h5ad_subset_csr(
    h5_path: Path,
    row_mask: np.ndarray,
    chunk_rows: int = 25000,
) -> sparse.csr_matrix:
    """Stream CSR rows matching boolean row_mask from h5ad X."""
    row_mask = np.asarray(row_mask, dtype=bool)
    with h5py.File(h5_path, "r") as f:
        x_grp = f["X"]
        n_cells, n_genes = int(x_grp.attrs["shape"][0]), int(x_grp.attrs["shape"][1])
        indptr = x_grp["indptr"][:]
        indices_ds = x_grp["indices"]
        data_ds = x_grp["data"]

        blocks = []
        for start in range(0, n_cells, chunk_rows):
            end = min(n_cells, start + chunk_rows)
            sub_mask = row_mask[start:end]
            if not np.any(sub_mask):
                continue
            p0, p1 = int(indptr[start]), int(indptr[end])
            ptr = indptr[start : end + 1] - p0
            idx = indices_ds[p0:p1]
            dat = data_ds[p0:p1]
            mat = sparse.csr_matrix((dat, idx, ptr), shape=(end - start, n_genes))
            blocks.append(mat[sub_mask])
    if not blocks:
        return sparse.csr_matrix((0, n_genes), dtype=np.float32)
    return sparse.vstack(blocks, format="csr")


def load_xlsx_table(xlsx_path: Path, sheet_name: str, header_row: int = 1) -> pd.DataFrame:
    """Load a sheet from an Excel workbook, dropping trailing empty rows."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = []
    for row in ws.iter_rows(values_only=True):
        if any(v is not None for v in row):
            rows.append(row)
    wb.close()
    header = [str(c).strip() if c is not None else "" for c in rows[header_row]]
    # Trim trailing empty header columns
    while header and header[-1] == "":
        header.pop()
    ncol = len(header)
    body = [r[:ncol] for r in rows[header_row + 1 :]]
    return pd.DataFrame(body, columns=header)


def load_inactive_sgrnas(data_dir: Path) -> list[str]:
    """Return the 18 inactive sgRNAs (minimum log2FC > -0.4 across cell classes) from Table S4."""
    df = load_xlsx_table(data_dir / "41586_2025_9997_MOESM1_ESM.xlsx", "TableS4. KD efficiency", header_row=1)
    df["log2FC"] = pd.to_numeric(df["log2FC"], errors="coerce")
    min_df = df.sort_values("log2FC").drop_duplicates("guide", keep="first")
    return sorted(min_df.loc[min_df["log2FC"] > -0.4, "guide"].astype(str).tolist())


def load_disease_sets(data_dir: Path) -> dict[str, set[str]]:
    """Load all 7 disorder gene sets: 6 from disease.csv (UTF-8 BOM) + NDD373 from Fu et al. 2022 Table S11."""
    short_map = {
        "SCZ_Trubetskoy2022": "SCZ",
        "MDD_Howard2019": "MDD",
        "ASD_SFARI_score1": "ASD",
        "BP_Mullins2021": "BP",
        "ADHD_Demontis2023": "ADHD",
        "AD_Bellenguez2022": "AD",
    }
    sets: dict[str, set[str]] = {v: set() for v in short_map.values()}
    with open(data_dir / "disease.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col, short in short_map.items():
                val = (row.get(col) or "").strip()
                if val:
                    sets[short].add(val)

    fu_df = load_xlsx_table(
        data_dir / "41588_2022_1104_MOESM3_ESM.xlsx",
        "Supplementary Table 11",
        header_row=0,
    )
    ndd_mask = pd.to_numeric(fu_df["NDD373"], errors="coerce") == 1
    gene_col = "gene" if "gene" in fu_df.columns else fu_df.columns[0]
    sets["NDD"] = set(fu_df.loc[ndd_mask, gene_col].dropna().astype(str).str.strip().tolist())
    return sets


def load_table_s5(data_dir: Path) -> pd.DataFrame:
    df = load_xlsx_table(data_dir / "41586_2025_9997_MOESM1_ESM.xlsx", "TableS5. DEG-human", header_row=1)
    for col in ("baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["genes"] = df["genes"].astype(str).str.strip()
    df["Target.Gene"] = df["Target.Gene"].astype(str).str.strip()
    df["Cell.Type"] = df["Cell.Type"].astype(str).str.strip()
    return df
