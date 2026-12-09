"""Shared clean-room MIT utilities for joint single-nucleus and Visium HD spatial recipes."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib.patches as patches
import numpy as np
import openpyxl
import pandas as pd
from scipy import sparse, stats


ROI2_BOUNDS = (150, 200, 50, 100)  # HD Caudate De-repressed ROI2 (50 x 50 bins = 400 x 400 um)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def get_env_paths() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "42"))
    return data_dir, out_dir, seed


def write_outputs(
    out_dir: Path,
    recipe_id: str,
    panel: str,
    script_path: Path,
    helper_paths: Iterable[Path],
    metrics: dict,
    elapsed_s: float,
    figures: list[str],
) -> None:
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    code_hashes: dict[str, str] = {}
    script_sha = sha256_file(script_path)
    code_hashes[f"recipes/{script_path.name}"] = script_sha
    for hp in helper_paths:
        code_hashes[f"recipes/{hp.name}"] = sha256_file(hp)
    res = {
        "recipe": recipe_id,
        "panel": panel,
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(float(elapsed_s), 2),
        "peak_rss_mb": peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": figures,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


def load_score_gene_sets(xlsx_path: Path) -> dict[str, list[str]]:
    """Read openxlsx-generated score_gene_sets.xlsx ('genes' long-format sheet) via reset_dimensions()."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["genes"]
    ws.reset_dimensions()
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    name_i = hdr.index("name")
    gene_i = hdr.index("gene")
    gene_sets: dict[str, list[str]] = {}
    for row in rows[1:]:
        if row is None or len(row) <= max(name_i, gene_i):
            continue
        nm = str(row[name_i]).strip() if row[name_i] is not None else ""
        gn = str(row[gene_i]).strip() if row[gene_i] is not None else ""
        if nm and gn and gn.lower() != "nan":
            gene_sets.setdefault(nm, []).append(gn)
    return {k: list(dict.fromkeys(v)) for k, v in gene_sets.items()}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty_like(pv)
    res[order] = adj
    out[ok] = res
    return out


def enrichr_fisher_gmt(query_genes: Iterable[str], gmt_path: Path, background_n: int = 20000) -> pd.DataFrame:
    qset = {g.strip().upper() for g in query_genes if g and str(g).strip()}
    q_n = len(qset)
    rows = []
    with gmt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()}
            if not genes:
                continue
            ov = qset & genes
            k = len(ov)
            if k == 0:
                continue
            m = len(genes)
            d = max(0, background_n - m - q_n + k)
            _, pval = stats.fisher_exact([[k, q_n - k], [m - k, d]], alternative="greater")
            rows.append({"term": term, "overlap": k, "term_size": m, "query_size": q_n, "p_value": float(pval)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["bh_fdr"] = bh_fdr(df["p_value"].to_numpy())
    df["neg_log10_fdr"] = -np.log10(np.maximum(df["bh_fdr"].to_numpy(), 1e-300))
    return df.sort_values(["p_value", "term"]).reset_index(drop=True)


def load_visium_hd_h5ad(path: Path) -> tuple[sparse.csc_matrix, pd.DataFrame, np.ndarray]:
    """Load 8-um Visium HD .h5ad filtered to in_tissue == 1 & nCount > 25, returning CSC (spots x genes)."""
    with h5py.File(path, "r") as f:
        obs_names = f["obs"]["_index"][:].astype(str)
        in_tissue = f["obs"]["in_tissue"][:]
        if in_tissue.dtype.kind in ("S", "U", "O"):
            in_mask = np.isin(in_tissue.astype(str), ["1", "True", "true"])
        else:
            in_mask = in_tissue.astype(int) == 1
        array_row = f["obs"]["array_row"][:].astype(np.int32)
        array_col = f["obs"]["array_col"][:].astype(np.int32)
        var_names = f["var"]["_index"][:].astype(str)
        Xg = f["X"]
        X = sparse.csr_matrix((Xg["data"][:], Xg["indices"][:], Xg["indptr"][:]), shape=tuple(Xg.attrs["shape"]))
    n_umi = np.asarray(X.sum(axis=1)).ravel()
    keep = in_mask & (n_umi > 25)
    X_csc = X[keep].tocsc()
    obs = pd.DataFrame({
        "barcode": obs_names[keep],
        "x": array_row[keep],
        "y": array_col[keep],
        "nUMI": n_umi[keep],
    })
    return X_csc, obs, var_names


def compute_spatial_score(X_csc: sparse.csc_matrix, var_names: np.ndarray, gene_list: list[str]) -> np.ndarray:
    """Exact mean(log1p(counts[genes])) per Visium HD bin."""
    gmap = {g: i for i, g in enumerate(var_names)}
    found = [gmap[g] for g in gene_list if g in gmap]
    sub = X_csc[:, found].copy()
    sub.data = np.log1p(sub.data)
    return np.asarray(sub.sum(axis=1)).ravel() / float(len(found))


def get_spatial_gene_log1p(X_csc: sparse.csc_matrix, var_names: np.ndarray, gene: str) -> np.ndarray:
    idx = np.where(var_names == gene)[0]
    if len(idx) == 0:
        return np.zeros(X_csc.shape[0], dtype=np.float32)
    vec = np.asarray(X_csc[:, idx[0]].todense()).ravel().astype(np.float32)
    return np.log1p(vec)


def make_roi_grid(
    x: np.ndarray,
    y: np.ndarray,
    vals: np.ndarray,
    bounds: tuple[int, int, int, int] = ROI2_BOUNDS,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x0, x1, y0, y1 = bounds
    m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    xs = x[m] - x0
    ys = y[m] - y0
    img = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)
    img[ys, xs] = vals[m]
    return img, bounds


def _cluster_points(xy: np.ndarray, radius: float = 4.0) -> list[tuple[float, float, int]]:
    visited = np.zeros(len(xy), dtype=bool)
    out = []
    for i in range(len(xy)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            d = np.hypot(xy[:, 0] - xy[u, 0], xy[:, 1] - xy[u, 1])
            for v in np.where((d <= radius) & (~visited))[0]:
                visited[v] = True
                stack.append(v)
        pts = xy[comp]
        out.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), len(comp)))
    return out


def detect_roi2_msn_circles(
    obs: pd.DataFrame,
    bounds: tuple[int, int, int, int] = ROI2_BOUNDS,
) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, int]]]:
    """Detect the 2 de-repressed MSN clusters (black circles) and regular MSN somata (grey circles) in ROI2."""
    x0, x1, y0, y1 = bounds
    sub = obs[(obs["x"] >= x0) & (obs["x"] <= x1) & (obs["y"] >= y0) & (obs["y"] <= y1)]
    dr_df = sub[(sub["MSN_gene_score"] >= 0.03) & (sub["HOX_gene_score"] >= 0.03)]
    derep_clusters = _cluster_points(dr_df[["x", "y"]].to_numpy(dtype=np.float64), radius=4.0)

    # Regular MSNs: MSN_gene_score >= 0.035 & HOX < 0.03 (per visualization_spatial.R line 697),
    # separated >= 4.5 bins from de-repressed centers, with greedy score-weighted soma NMS
    reg_df = sub[(sub["MSN_gene_score"] >= 0.035) & (sub["HOX_gene_score"] < 0.03)].copy()
    if reg_df.empty:
        return derep_clusters, []
    rx = reg_df["x"].to_numpy(dtype=np.float64)
    ry = reg_df["y"].to_numpy(dtype=np.float64)
    rs = reg_df["MSN_gene_score"].to_numpy(dtype=np.float64)
    if derep_clusters:
        far_mask = np.ones(len(rx), dtype=bool)
        for dx, dy, _ in derep_clusters:
            far_mask &= np.hypot(rx - dx, ry - dy) >= 4.5
        rx, ry, rs = rx[far_mask], ry[far_mask], rs[far_mask]

    order = np.lexsort((ry, rx, -rs))
    rx, ry, rs = rx[order], ry[order], rs[order]
    active = np.ones(len(rx), dtype=bool)
    reg_clusters: list[tuple[float, float, int]] = []
    for i in range(len(rx)):
        if not active[i]:
            continue
        near = active & (np.hypot(rx - rx[i], ry - ry[i]) <= 2.2)
        w = rs[near]
        cx = float(np.sum(rx[near] * w) / np.sum(w))
        cy = float(np.sum(ry[near] * w) / np.sum(w))
        reg_clusters.append((cx, cy, int(near.sum())))
        active &= np.hypot(rx - cx, ry - cy) > 3.2
    return derep_clusters, reg_clusters


def render_roi2_panel(
    ax,
    obs: pd.DataFrame,
    vals: np.ndarray,
    derep_circles: list[tuple[float, float, int]],
    reg_circles: list[tuple[float, float, int]],
    *,
    vmin: float = 0.0,
    vmax: float = 3.0,
    title: str = "",
    title_italic: bool = True,
    show_scale_label: bool = False,
    bounds: tuple[int, int, int, int] = ROI2_BOUNDS,
):
    """Render one HD ROI2 spatial panel matching published magma_r style, circles, and 100-um scale bar."""
    img, (x0, x1, y0, y1) = make_roi_grid(obs["x"].to_numpy(), obs["y"].to_numpy(), vals, bounds=bounds)
    im = ax.imshow(
        img,
        origin="lower",
        extent=[x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5],
        cmap="magma_r",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    for cx, cy, _ in reg_circles:
        ax.add_patch(patches.Circle((cx, cy), radius=2.3, fill=False, edgecolor="#888888", lw=0.95, zorder=3))
    for cx, cy, _ in derep_circles:
        ax.add_patch(patches.Circle((cx, cy), radius=2.5, fill=False, edgecolor="black", lw=2.0, zorder=4))
    # 100 um scale bar = 12.5 Visium HD 8-um bins
    sb_x0 = x0 + 2.5
    sb_y0 = y0 + 2.8
    ax.add_patch(patches.Rectangle((sb_x0, sb_y0), 12.5, 1.5, facecolor="black", edgecolor="none", zorder=5))
    if show_scale_label:
        ax.text(sb_x0 + 6.25, sb_y0 + 2.6, "100 µm", ha="center", va="bottom", fontsize=7.8, color="black", zorder=5)
    ax.set_xlim(x0 - 0.5, x1 + 0.5)
    ax.set_ylim(y0 - 0.5, y1 + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)
    if title:
        ax.set_title(title, fontsize=9.8, style=("italic" if title_italic else "normal"), loc="left", pad=4)
    return im
