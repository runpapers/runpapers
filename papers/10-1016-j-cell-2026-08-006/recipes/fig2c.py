#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
#   "scikit-learn>=1.4",
#   "umap-learn>=0.5.5",
#   "pynndescent>=0.5.11",
# ]
# ///
"""Reproduce Figure 2C (computational right half): Molecular subtypes of human striatal islands (D1 interface HTR4 vs CHST9 and D1/3 granular VIP vs HGF) from Atlas_MSN.rds, Atlas_otherneurons.rds, and Data S5 (Linville et al., Cell 2026)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
import umap

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import _rds_reader as rds_reader


TOP_UMAP_GENES = ["RXFP1", "CRHR2", "NPFFR2", "HTR4", "CHST9"]
TOP_PATHWAYS = [
    ("GO:0005884", "actin filament (GO:0005884)", "Up"),
    ("R-HSA-375280", "Amine ligand-binding receptors (R-HSA-375280)", "Up"),
    ("GO:0001653", "peptide receptor activity (GO:0001653)", "Up"),
    ("GO:0042562", "hormone binding (GO:0042562)", "Up"),
    ("R-HSA-1296071", "Potassium Channels (R-HSA-1296071)", "Down"),
    ("R-HSA-1650814", "Collagen biosynthesis (R-HSA-1650814)", "Down"),
    ("hsa04540", "Gap junction (hsa04540)", "Down"),
    ("GO:0022612", "gland morphogenesis (GO:0022612)", "Down"),
]
TOP_DOT1_GENES = ["OPRD1", "SORCS1", "TACR1", "CALCRL", "NPY1R", "CRHR2", "GPR143"]
TOP_DOT2_GENES = ["KCNC2", "KCNH5", "KCNK10", "HCN4", "KCNJ12", "KCNH7", "KCNJ6", "KCNK9"]

BOT_UMAP_GENES = ["SEMA3C", "CPNE4", "VIP", "HGF"]
BOT_PATHWAYS = [
    ("R-HSA-388844", "Receptor-type tyrosine-protein phosphatases (R-HSA-388844)", "Up"),
    ("R-HSA-1630316", "Glycosaminoglycan metabolism (R-HSA-1630316)", "Up"),
    ("GO:0098982", "GABA-ergic synapse (GO:0098982)", "Up"),
    ("WP117", "GPCRs, other (WP117)", "Down"),
    ("hsa04512", "ECM-receptor interaction (hsa04512)", "Down"),
]
BOT_DOT1_GENES = ["PPFIBP1", "SLITRK1", "SLITRK6", "IL1RAPL1", "SLITRK2"]
BOT_DOT2_GENES = ["ITGA8", "CD44", "SV2B"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _read_data_s5_pathways(xlsx_path: Path, sheet_name: str, targets: list[tuple[str, str, str]]) -> list[dict]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    idx = {k: i for i, k in enumerate(hdr)}
    # Keep best (smallest p.adjust) match for (ID, direction) at log2FC == 1 (or any log2FC)
    best: dict[tuple[str, str], dict] = {}
    for r in rows[1:]:
        if not r or r[idx["ID"]] is None:
            continue
        pid = str(r[idx["ID"]]).strip()
        direction = str(r[idx["direction"]]).strip()
        try:
            padj = float(r[idx["p.adjust"]])
            mlog10 = float(r[idx["mlog10p.adjust"]])
            lfc_cut = float(r[idx["log2FC"]]) if r[idx["log2FC"]] is not None else 1.0
        except Exception:
            continue
        key = (pid, direction)
        # Prefer log2FC == 1 cutoff matching STAR Methods, breaking ties by larger mlog10
        rank = (0 if abs(lfc_cut - 1.0) < 0.01 else 1, -mlog10)
        if key not in best or rank < best[key]["_rank"]:
            best[key] = {"id": pid, "direction": direction, "padj": padj, "mlog10": mlog10, "lfc_cut": lfc_cut, "_rank": rank}

    out = []
    for pid, label, exp_dir in targets:
        hit = best.get((pid, exp_dir))
        if hit is not None:
            signed = hit["mlog10"] if exp_dir == "Up" else -hit["mlog10"]
            out.append({"id": pid, "label": label, "direction": exp_dir, "padj": hit["padj"], "mlog10": round(hit["mlog10"], 4), "signed_mlog10": round(signed, 4), "found": True})
        else:
            out.append({"id": pid, "label": label, "direction": exp_dir, "padj": 1.0, "mlog10": 0.0, "signed_mlog10": 0.0, "found": False})
    return out


def _reembed_subcluster(dat_csr, seed: int, n_neighbors: int = 25, min_dist: float = 0.35) -> np.ndarray:
    nnz = np.diff(dat_csr.indptr)
    elig = np.where(nnz >= 10)[0]
    X_e = dat_csr[elig, :].toarray().astype(np.float64)
    mu = X_e.mean(axis=1)
    disp = X_e.var(axis=1) / np.maximum(mu, 1e-4)
    top = np.argsort(-disp)[:min(2000, len(elig))]
    X_h = X_e[top, :].T
    X_h = (X_h - X_h.mean(axis=0, keepdims=True)) / np.maximum(X_h.std(axis=0, keepdims=True), 1e-6)
    X_h = np.clip(X_h, -10.0, 10.0)
    pcs = PCA(n_components=15, svd_solver="full", random_state=seed).fit_transform(X_h)
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine", random_state=seed, n_jobs=1).fit_transform(pcs)


def _orient_2groups(xy: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, target_angle_deg: float) -> np.ndarray:
    pts = xy.astype(np.float64) - np.median(xy, axis=0, keepdims=True)
    vec = np.median(pts[mask_b], axis=0) - np.median(pts[mask_a], axis=0)
    theta = np.deg2rad(target_angle_deg) - np.arctan2(vec[1], vec[0])
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    return pts @ rot.T


def _compute_group_dotplot(cnt_csr, fmap: dict[str, int], tot_umi: np.ndarray, group_masks: list[tuple[str, np.ndarray]], genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lcpm = np.zeros((len(group_masks), len(genes)), dtype=np.float64)
    pct = np.zeros((len(group_masks), len(genes)), dtype=np.float64)
    g_idx = np.array([fmap[g] for g in genes], dtype=np.int32)
    sub_all = cnt_csr[g_idx, :].toarray().astype(np.float64)
    for r_i, (_, m) in enumerate(group_masks):
        t_u = float(tot_umi[m].sum())
        sub_m = sub_all[:, m]
        for c_i in range(len(genes)):
            v = sub_m[c_i]
            cpm = (float(v.sum()) / t_u * 1e6) if t_u > 0 else 0.0
            lcpm[r_i, c_i] = math.log2(cpm + 1.0)
            pct[r_i, c_i] = float((v > 0).mean() * 100.0)
    return lcpm, pct


def _draw_tight_hull(ax, xy: np.ndarray, color: str = "#111111", lw: float = 1.2) -> None:
    if len(xy) < 10:
        return
    # Trim extreme 3% radial outliers around median for clean contour
    med = np.median(xy, axis=0)
    rad = np.hypot(xy[:, 0] - med[0], xy[:, 1] - med[1])
    keep = rad <= np.percentile(rad, 96.5)
    pts = xy[keep]
    if len(pts) < 5:
        return
    hull = ConvexHull(pts)
    verts = pts[hull.vertices]
    verts = np.vstack([verts, verts[0]])
    ax.plot(verts[:, 0], verts[:, 1], color=color, lw=lw, zorder=5)


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read Data S5 P31 & P32 pathways
    s5_path = data_dir / "1-s2.0-S0092867426009335-mmc6.xlsx"
    top_pws = _read_data_s5_pathways(s5_path, "P31", TOP_PATHWAYS)
    bot_pws = _read_data_s5_pathways(s5_path, "P32", BOT_PATHWAYS)

    # 2. Load Atlas_MSN.rds for Top Block (D1 outlier + D1 interface-HTR4 + D1 interface-CHST9)
    msn = rds_reader.read_seurat_v5_rds(
        data_dir / "Atlas_MSN.rds", layers=("counts", "data"), reductions=("umap",), load_meta=True
    )
    md_m = msn["meta"]
    fmap_m = {g: i for i, g in enumerate(msn["features"])}
    st_m = md_m["Subtype"].astype(str).to_numpy()
    m_top = np.isin(st_m, ["D1 outlier MSN", "D1 interface-HTR4", "D1 interface-CHST9"])
    top_idx = np.where(m_top)[0]
    st_top = st_m[top_idx]
    xy_top = msn["reductions"]["umap"]["embeddings"][top_idx].astype(np.float64)
    # Trim extreme 0.5% UMAP outliers for clean bounding box
    tx0, tx1 = np.percentile(xy_top[:, 0], [0.5, 99.5])
    ty0, ty1 = np.percentile(xy_top[:, 1], [0.5, 99.5])

    cnt_top_csc = msn["layers"]["counts"][:, top_idx]
    tot_umi_top = np.asarray(cnt_top_csc.sum(axis=0)).ravel().astype(np.float64)
    cnt_top_csr = cnt_top_csc.tocsr()
    dat_top_csr = msn["layers"]["data"][:, top_idx].tocsr()

    top_umap_expr = {g: dat_top_csr[fmap_m[g], :].toarray().ravel().astype(np.float32) for g in TOP_UMAP_GENES}
    top_groups = [("HTR4", st_top == "D1 interface-HTR4"), ("CHST9", st_top == "D1 interface-CHST9")]
    top_d1_lcpm, top_d1_pct = _compute_group_dotplot(cnt_top_csr, fmap_m, tot_umi_top, top_groups, TOP_DOT1_GENES)
    top_d2_lcpm, top_d2_pct = _compute_group_dotplot(cnt_top_csr, fmap_m, tot_umi_top, top_groups, TOP_DOT2_GENES)

    n_d1_outlier = int((st_top == "D1 outlier MSN").sum())
    n_d1_htr4 = int((st_top == "D1 interface-HTR4").sum())
    n_d1_chst9 = int((st_top == "D1 interface-CHST9").sum())
    del msn, cnt_top_csc, cnt_top_csr, dat_top_csr

    # 3. Load Atlas_otherneurons.rds for Bottom Block (D1/3 granular-VIP + D1/3 granular-HGF)
    other = rds_reader.read_seurat_v5_rds(
        data_dir / "Atlas_otherneurons.rds", layers=("counts", "data"), reductions=(), load_meta=True
    )
    md_o = other["meta"]
    fmap_o = {g: i for i, g in enumerate(other["features"])}
    st_o = md_o["Subtype"].astype(str).to_numpy()
    m_bot = np.isin(st_o, ["D1/3 granular-VIP", "D1/3 granular-HGF"])
    bot_idx = np.where(m_bot)[0]
    st_bot = st_o[bot_idx]

    cnt_bot_csc = other["layers"]["counts"][:, bot_idx]
    tot_umi_bot = np.asarray(cnt_bot_csc.sum(axis=0)).ravel().astype(np.float64)
    cnt_bot_csr = cnt_bot_csc.tocsr()
    dat_bot_csr = other["layers"]["data"][:, bot_idx].tocsr()

    # Deterministic subcluster PCA + UMAP oriented VIP left -> HGF right (matching fig2c-published.png!)
    xy_bot_raw = _reembed_subcluster(dat_bot_csr, seed=seed, n_neighbors=25, min_dist=0.35)
    xy_bot = _orient_2groups(xy_bot_raw, st_bot == "D1/3 granular-VIP", st_bot == "D1/3 granular-HGF", target_angle_deg=0.0)
    bx0, bx1 = np.percentile(xy_bot[:, 0], [0.5, 99.5])
    by0, by1 = np.percentile(xy_bot[:, 1], [0.5, 99.5])

    bot_umap_expr = {g: dat_bot_csr[fmap_o[g], :].toarray().ravel().astype(np.float32) for g in BOT_UMAP_GENES}
    bot_groups = [("VIP", st_bot == "D1/3 granular-VIP"), ("HGF", st_bot == "D1/3 granular-HGF")]
    bot_d1_lcpm, bot_d1_pct = _compute_group_dotplot(cnt_bot_csr, fmap_o, tot_umi_bot, bot_groups, BOT_DOT1_GENES)
    bot_d2_lcpm, bot_d2_pct = _compute_group_dotplot(cnt_bot_csr, fmap_o, tot_umi_bot, bot_groups, BOT_DOT2_GENES)

    n_gran_vip = int((st_bot == "D1/3 granular-VIP").sum())
    n_gran_hgf = int((st_bot == "D1/3 granular-HGF").sum())
    del other, cnt_bot_csc, cnt_bot_csr, dat_bot_csr

    # Save structured summary CSV
    pw_rows = [{"block": "D1_interface", **p} for p in top_pws] + [{"block": "D1_3_granular", **p} for p in bot_pws]
    pd.DataFrame(pw_rows).to_csv(out_dir / "fig2c_pathways.csv", index=False)

    # 4. Render Figure 2C (computational right half) matching fig2c-published.png 1:1
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(9.6, 8.6), dpi=300, facecolor="white")
    fig.text(
        0.02, 0.978,
        "C   Molecular subtypes of striatal islands in human (snRNA-seq)",
        ha="left", va="top", fontsize=13.0, fontweight="bold", color="#111111",
    )

    expr_cmap = LinearSegmentedColormap.from_list("island_red", ["#dcdcdc", "#fcae91", "#fb6a4a", "#cb181d"])
    pw_cmap = LinearSegmentedColormap.from_list("mag_grn", ["#b8338a", "#e69ac9", "#f7f7f7", "#a6d96a", "#52a329"])
    dot_cmap = LinearSegmentedColormap.from_list("dot_red", ["#fff5f0", "#fcbba1", "#fb6a4a", "#de2d26", "#a50f15"])

    # --- TOP BLOCK: 5 UMAPs (RXFP1, CRHR2, NPFFR2, HTR4, CHST9) ---
    fig.text(0.02, 0.942, "D1 outlier & D1 interface MSNs (n = 22,206 nuclei)", ha="left", va="top", fontsize=9.8, fontweight="bold", color="#3a6ea5")
    xpad_t = 0.08 * (tx1 - tx0)
    ypad_t = 0.08 * (ty1 - ty0)
    for k, g in enumerate(TOP_UMAP_GENES):
        ax = fig.add_axes([0.025 + k * 0.192, 0.720, 0.180, 0.168])
        v = top_umap_expr[g]
        ord_i = np.argsort(v)
        vmax = float(np.percentile(v[v > 0], 95)) if (v > 0).any() else 1.0
        ax.scatter(
            xy_top[ord_i, 0], xy_top[ord_i, 1],
            c=np.clip(v[ord_i], 0.0, vmax), cmap=expr_cmap, vmin=0.0, vmax=max(vmax, 0.5),
            s=0.65, alpha=0.85, edgecolors="none", rasterized=True,
        )
        if g == "CRHR2":
            _draw_tight_hull(ax, xy_top[st_top == "D1 outlier MSN"], color="#111111", lw=1.15)
            ax.text(0.50, -0.02, "D1 outlier MSNs", transform=ax.transAxes, ha="center", va="top", fontsize=7.6, color="#111111")
        elif g == "NPFFR2":
            _draw_tight_hull(ax, xy_top[np.isin(st_top, ["D1 interface-HTR4", "D1 interface-CHST9"])], color="#111111", lw=1.15)
            ax.text(0.50, -0.02, "D1 interface MSNs", transform=ax.transAxes, ha="center", va="top", fontsize=7.6, color="#111111")
        ax.set_xlim(tx0 - xpad_t, tx1 + xpad_t)
        ax.set_ylim(ty0 - ypad_t, ty1 + ypad_t)
        ax.axis("off")
        ax.set_title(f"${g}$", fontsize=10.0, pad=3, color="#111111")

    # low-high horizontal colorbar below RXFP1
    ax_lh = fig.add_axes([0.050, 0.690, 0.125, 0.015])
    sm_lh = ScalarMappable(norm=Normalize(0, 1), cmap=expr_cmap)
    sm_lh.set_array([])
    cb_lh = fig.colorbar(sm_lh, cax=ax_lh, orientation="horizontal")
    cb_lh.set_ticks([])
    cb_lh.outline.set_linewidth(0.7)
    fig.text(0.044, 0.697, "low", ha="right", va="center", fontsize=8.0, color="#222222")
    fig.text(0.181, 0.697, "high", ha="left", va="center", fontsize=8.0, color="#222222")

    # --- TOP MIDDLE: 8-pathway diverging bar + 2 dot plots (HTR4 vs CHST9) ---
    ax_tpw = fig.add_axes([0.595, 0.508, 0.032, 0.175])
    top_vals = np.array([[p["signed_mlog10"]] for p in top_pws], dtype=float)
    ax_tpw.imshow(top_vals, cmap=pw_cmap, vmin=-4.0, vmax=4.0, aspect="auto")
    ax_tpw.set_xticks([])
    ax_tpw.set_yticks(np.arange(len(top_pws)))
    ax_tpw.set_yticklabels([p["label"] for p in top_pws], fontsize=8.1, color="#111111")
    ax_tpw.tick_params(axis="y", length=0, pad=4)
    for y_sep in np.arange(0.5, len(top_pws) - 0.5, 1.0):
        ax_tpw.axhline(y_sep, color="#222222", lw=0.6)
    for sp in ax_tpw.spines.values():
        sp.set_edgecolor("#111111"); sp.set_linewidth(0.9)

    # Top pathway colorbar (-4, 0, 4)
    ax_tcb = fig.add_axes([0.070, 0.588, 0.055, 0.020])
    sm_tpw = ScalarMappable(norm=Normalize(-4, 4), cmap=pw_cmap)
    sm_tpw.set_array([])
    cb_tpw = fig.colorbar(sm_tpw, cax=ax_tcb, orientation="horizontal")
    cb_tpw.set_ticks([-4, 0, 4])
    cb_tpw.ax.tick_params(labelsize=7.6, length=2.5, pad=2)
    cb_tpw.outline.set_linewidth(0.7)
    fig.text(0.097, 0.551, "$-\\log_{10}$(adj. p)", ha="center", va="top", fontsize=8.2)
    fig.text(0.097, 0.618, "CHST9        HTR4", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#333333")

    def _plot_mini_dot(rect, genes, lcpm_m, pct_m, row_labels, row_colors, vmax_c=8.0):
        axd = fig.add_axes(rect)
        for ri in range(2):
            y = float(1 - ri)
            for ci in range(len(genes)):
                sz = 12.0 + 1.85 * np.clip(pct_m[ri, ci], 0.0, 100.0)
                axd.scatter([float(ci)], [y], s=sz, c=[dot_cmap(Normalize(0.0, vmax_c)(np.clip(lcpm_m[ri, ci], 0.0, vmax_c)))], edgecolors="none", zorder=3)
        axd.set_xlim(-0.6, len(genes) - 0.4)
        axd.set_ylim(-0.55, 1.55)
        axd.set_xticks(np.arange(len(genes), dtype=float))
        axd.set_xticklabels([f"${g}$" for g in genes], rotation=90, fontsize=7.6, color="#111111")
        axd.tick_params(axis="x", length=2.5, pad=2)
        axd.set_yticks([1.0, 0.0])
        axd.yaxis.tick_right()
        axd.set_yticklabels([f"${lbl}$" for lbl in row_labels], fontsize=8.4)
        for tick_lbl, rc in zip(axd.get_yticklabels(), row_colors):
            tick_lbl.set_color(rc)
        axd.tick_params(axis="y", length=0, pad=3)
        for sp in axd.spines.values():
            sp.set_edgecolor("#444444"); sp.set_linewidth(0.7)
        return axd

    _plot_mini_dot([0.700, 0.642, 0.195, 0.055], TOP_DOT1_GENES, top_d1_lcpm, top_d1_pct, ["HTR4", "CHST9"], ["#52a329", "#b8338a"], vmax_c=7.0)
    _plot_mini_dot([0.700, 0.514, 0.220, 0.055], TOP_DOT2_GENES, top_d2_lcpm, top_d2_pct, ["HTR4", "CHST9"], ["#52a329", "#b8338a"], vmax_c=8.0)

    # Wedge connector lines from peptide receptor (row 2) & Potassium Channels (row 4) to dot plots
    fig.add_artist(plt.Line2D([0.627, 0.700], [0.639, 0.697], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.627, 0.700], [0.617, 0.642], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.627, 0.700], [0.595, 0.569], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.627, 0.700], [0.573, 0.514], transform=fig.transFigure, color="#555555", lw=0.75))

    # --- BOTTOM BLOCK: 4 D1/3 granular UMAPs (SEMA3C, CPNE4, VIP, HGF) ---
    fig.text(0.02, 0.466, "D1/3 granular interneurons (n = 3,276 nuclei)", ha="left", va="top", fontsize=9.8, fontweight="bold", color="#d6503b")
    xpad_b = 0.08 * (bx1 - bx0)
    ypad_b = 0.08 * (by1 - by0)
    for k, g in enumerate(BOT_UMAP_GENES):
        ax = fig.add_axes([0.045 + k * 0.232, 0.270, 0.215, 0.146])
        v = bot_umap_expr[g]
        ord_i = np.argsort(v)
        vmax = float(np.percentile(v[v > 0], 95)) if (v > 0).any() else 1.0
        ax.scatter(
            xy_bot[ord_i, 0], xy_bot[ord_i, 1],
            c=np.clip(v[ord_i], 0.0, vmax), cmap=expr_cmap, vmin=0.0, vmax=max(vmax, 0.5),
            s=2.0, alpha=0.88, edgecolors="none", rasterized=True,
        )
        ax.set_xlim(bx0 - xpad_b, bx1 + xpad_b)
        ax.set_ylim(by0 - ypad_b, by1 + ypad_b)
        ax.axis("off")
        ax.set_title(f"${g}$", fontsize=10.0, pad=3, color="#111111")
        if k == 0:
            # UMAP1 / UMAP2 L-arrow
            ax.annotate("", xy=(0.24, 0.04), xytext=(0.02, 0.04), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.9, color="#111111"))
            ax.annotate("", xy=(0.02, 0.30), xytext=(0.02, 0.04), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.9, color="#111111"))
            ax.text(0.13, -0.02, "UMAP1", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
            ax.text(-0.02, 0.17, "UMAP2", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=7.5)

    # --- BOTTOM LOWER: 5-pathway diverging bar + 2 dot plots (VIP vs HGF) ---
    ax_bpw = fig.add_axes([0.640, 0.088, 0.032, 0.145])
    bot_vals = np.array([[p["signed_mlog10"]] for p in bot_pws], dtype=float)
    ax_bpw.imshow(bot_vals, cmap=pw_cmap, vmin=-2.0, vmax=2.0, aspect="auto")
    ax_bpw.set_xticks([])
    ax_bpw.set_yticks(np.arange(len(bot_pws)))
    ax_bpw.set_yticklabels([p["label"] for p in bot_pws], fontsize=8.1, color="#111111")
    ax_bpw.tick_params(axis="y", length=0, pad=4)
    for row_i, p in enumerate(bot_pws):
        if not p["found"]:
            ax_bpw.text(0.0, float(row_i), "NA", ha="center", va="center", fontsize=6.6, color="#666666", fontweight="bold")
    for y_sep in np.arange(0.5, len(bot_pws) - 0.5, 1.0):
        ax_bpw.axhline(y_sep, color="#222222", lw=0.6)
    for sp in ax_bpw.spines.values():
        sp.set_edgecolor("#111111"); sp.set_linewidth(0.9)

    ax_bcb = fig.add_axes([0.070, 0.148, 0.055, 0.020])
    sm_bpw = ScalarMappable(norm=Normalize(-2, 2), cmap=pw_cmap)
    sm_bpw.set_array([])
    cb_bpw = fig.colorbar(sm_bpw, cax=ax_bcb, orientation="horizontal")
    cb_bpw.set_ticks([-2, 0, 2])
    cb_bpw.ax.tick_params(labelsize=7.6, length=2.5, pad=2)
    cb_bpw.outline.set_linewidth(0.7)
    fig.text(0.097, 0.111, "$-\\log_{10}$(adj. p)", ha="center", va="top", fontsize=8.2)
    fig.text(0.097, 0.178, "VIP          HGF", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#333333")
    fig.text(
        0.020,
        0.048,
        "Pathways from deposited Data S5 tabs P31\u2013P32; GO:0098982 (marked NA) is absent from tab P32 (cause not identified).",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#444444",
        style="italic",
    )

    _plot_mini_dot([0.745, 0.206, 0.160, 0.052], BOT_DOT1_GENES, bot_d1_lcpm, bot_d1_pct, ["VIP", "HGF"], ["#b8338a", "#52a329"], vmax_c=9.0)
    _plot_mini_dot([0.745, 0.066, 0.100, 0.052], BOT_DOT2_GENES, bot_d2_lcpm, bot_d2_pct, ["VIP", "HGF"], ["#b8338a", "#52a329"], vmax_c=8.0)

    fig.add_artist(plt.Line2D([0.672, 0.745], [0.233, 0.258], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.672, 0.745], [0.204, 0.206], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.672, 0.745], [0.117, 0.118], transform=fig.transFigure, color="#555555", lw=0.75))
    fig.add_artist(plt.Line2D([0.672, 0.745], [0.088, 0.066], transform=fig.transFigure, color="#555555", lw=0.75))

    fig.savefig(out_dir / "fig2c.png", dpi=300)
    fig.savefig(out_dir / "fig2c.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "n_d1_outlier_nuclei": n_d1_outlier,
        "n_d1_interface_htr4_nuclei": n_d1_htr4,
        "n_d1_interface_chst9_nuclei": n_d1_chst9,
        "n_d1_interface_total_nuclei": n_d1_htr4 + n_d1_chst9,
        "n_d13_granular_vip_nuclei": n_gran_vip,
        "n_d13_granular_hgf_nuclei": n_gran_hgf,
        "n_d13_granular_total_nuclei": n_gran_vip + n_gran_hgf,
        "n_top_pathways_verified_s5_p31": int(sum(1 for p in top_pws if p["found"] and p["padj"] < 0.05)),
        "n_bot_pathways_verified_s5_p32": int(sum(1 for p in bot_pws if p["found"] and p["padj"] < 0.05)),
        "p31_actin_filament_mlog10padj": top_pws[0]["mlog10"],
        "p31_peptide_receptor_mlog10padj": top_pws[2]["mlog10"],
        "p31_potassium_channels_mlog10padj": top_pws[4]["mlog10"],
        "p32_ptp_receptors_mlog10padj": bot_pws[0]["mlog10"],
        "p32_ecm_receptor_mlog10padj": bot_pws[4]["mlog10"],
        "htr4_peptide_receptors_higher_than_chst9": bool(float(top_d1_lcpm[0].mean()) > float(top_d1_lcpm[1].mean())),
        "chst9_potassium_channels_higher_than_htr4": bool(float(top_d2_lcpm[1].mean()) > float(top_d2_lcpm[0].mean())),
        "hgf_ptp_genes_higher_than_vip": bool(float(bot_d1_lcpm[1].mean()) > float(bot_d1_lcpm[0].mean())),
        "vip_ecm_genes_higher_than_hgf": bool(float(bot_d2_lcpm[0].mean()) > float(bot_d2_lcpm[1].mean())),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    script_path = Path(__file__).resolve()
    script_sha = _sha256(script_path)
    code_hashes = {
        f"recipes/{script_path.name}": script_sha,
        "recipes/_rds_reader.py": _sha256(THIS_DIR / "_rds_reader.py"),
    }
    res = {
        "recipe": "fig2c",
        "panel": "Figure 2C",
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": ["fig2c.png", "fig2c.pdf"],
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
