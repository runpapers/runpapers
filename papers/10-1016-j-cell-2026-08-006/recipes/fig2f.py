#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 2F(ii): Comparison of CHAT-NGFR neurons to striatal CHAT interneurons across 10 cholinergic and trophic marker genes from Atlas_otherneurons.rds (Linville et al., Cell 2026)."""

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import _rds_reader as rds_reader


GENES_2F = ["CHAT", "NGFR", "MEPE", "CALB1", "LHX8", "RXRG", "RARB", "DRD2", "GDNF", "GBX2"]
COLS_2F = [
    ("CHAT-$NGFR$", "CHAT-NGFR"),
    ("CHAT Int", "CHAT interneuron"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rds = rds_reader.read_seurat_v5_rds(
        data_dir / "Atlas_otherneurons.rds",
        layers=("counts",),
        reductions=(),
        load_meta=True,
    )
    md = rds["meta"]
    features = rds["features"]
    fmap = {g: i for i, g in enumerate(features)}
    cnt_csc = rds["layers"]["counts"]
    ct_arr = md["Celltype"].astype(str).to_numpy()

    g_idx = np.array([fmap[g] for g in GENES_2F], dtype=np.int32)

    logcpm_mat = np.zeros((len(GENES_2F), len(COLS_2F)), dtype=np.float64)
    pct_mat = np.zeros((len(GENES_2F), len(COLS_2F)), dtype=np.float64)
    n_cells_by_col = {}
    rows_csv = []

    for c_i, (disp_lbl, ct_key) in enumerate(COLS_2F):
        sel = np.where(ct_arr == ct_key)[0]
        n_cells_by_col[ct_key] = int(len(sel))
        sub_csc = cnt_csc[:, sel]
        tot_umi = float(sub_csc.sum())
        sub_genes = sub_csc.tocsr()[g_idx, :].toarray().astype(np.float64)  # (10, n_cells)
        for r_i, g in enumerate(GENES_2F):
            vec = sub_genes[r_i]
            cpm = (float(vec.sum()) / tot_umi * 1e6) if tot_umi > 0 else 0.0
            lcpm = math.log2(cpm + 1.0)
            pct = float((vec > 0).mean() * 100.0)
            logcpm_mat[r_i, c_i] = lcpm
            pct_mat[r_i, c_i] = pct
            rows_csv.append({
                "gene": g,
                "celltype": ct_key,
                "n_cells": int(len(sel)),
                "cpm": round(cpm, 4),
                "log2_cpm_plus_1": round(lcpm, 4),
                "percent_expressing": round(pct, 3),
            })

    pd.DataFrame(rows_csv).to_csv(out_dir / "fig2f_chat_ngfr_vs_chat_int.csv", index=False)

    # Render Figure 2F(ii) matching fig2f-published.png 1:1
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.5,
        "axes.linewidth": 0.9,
    })
    fig = plt.figure(figsize=(3.15, 6.4), dpi=300, facecolor="white")
    fig.text(
        0.50, 0.965,
        "(ii) Comparison to\nCHAT interneurons",
        ha="center", va="top", fontsize=11.8, color="#111111", linespacing=1.18,
    )

    cmap = LinearSegmentedColormap.from_list(
        "paper_reds",
        ["#fff5f0", "#fcbba1", "#fb6a4a", "#de2d26", "#a50f15"],
    )
    norm = Normalize(vmin=0.0, vmax=8.0)

    ax = fig.add_axes([0.45, 0.34, 0.28, 0.40])
    n_rows = len(GENES_2F)
    for r_i in range(n_rows):
        y = float(n_rows - 1 - r_i)
        for c_i in range(2):
            pct = pct_mat[r_i, c_i]
            lcpm = logcpm_mat[r_i, c_i]
            # Area proportional to percent expressing with small nonzero floor matching print
            size = 18.0 + 3.15 * np.clip(pct, 0.0, 100.0)
            ax.scatter(
                [float(c_i)], [y],
                s=size,
                c=[cmap(norm(np.clip(lcpm, 0.0, 8.0)))],
                edgecolors="none",
                zorder=3,
            )

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.60, n_rows - 0.40)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels([c[0] for c in COLS_2F], rotation=90, fontsize=10.2, color="#111111")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=3.5, pad=3)
    ax.set_yticks(np.arange(n_rows - 1, -1, -1, dtype=float))
    ax.set_yticklabels([f"${g}$" for g in GENES_2F], fontsize=10.2, color="#111111")
    ax.tick_params(axis="y", length=3.5, pad=3)
    for sp in ax.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.85)

    # Bottom-left LogCPM colorbar (0, 2, 4, 6, 8)
    ax_cb = fig.add_axes([0.19, 0.075, 0.095, 0.195])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cb, orientation="vertical")
    cb.set_ticks([0, 2, 4, 6, 8])
    cb.ax.tick_params(labelsize=8.8, length=3, pad=3, color="#555555")
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#cccccc")
    fig.text(0.24, 0.286, "LogCPM", ha="center", va="bottom", fontsize=10.0, color="#111111")

    # Bottom-right Percent Expressing size legend (0, 25, 50, 75, 100)
    ax_sz = fig.add_axes([0.51, 0.060, 0.42, 0.225])
    ax_sz.axis("off")
    ax_sz.set_xlim(0.0, 1.0)
    ax_sz.set_ylim(0.0, 1.0)
    ax_sz.text(0.45, 0.99, "Percent\nExpressing", ha="center", va="top", fontsize=9.8, color="#111111", linespacing=1.08)
    pct_levels = [0, 25, 50, 75, 100]
    y_pos = np.linspace(0.71, 0.09, len(pct_levels))
    for yp, pv in zip(y_pos, pct_levels):
        sz = 18.0 + 3.15 * float(pv)
        ax_sz.scatter([0.24], [yp], s=sz, c="#111111", edgecolors="none")
        ax_sz.text(0.54, yp, str(pv), ha="left", va="center", fontsize=8.8, color="#111111")

    fig.savefig(out_dir / "fig2f.png", dpi=300)
    fig.savefig(out_dir / "fig2f.pdf", dpi=300)
    plt.close(fig)

    # Metrics for targets.toml
    g_i = {g: i for i, g in enumerate(GENES_2F)}
    metrics = {
        "n_chat_ngfr_nuclei": n_cells_by_col["CHAT-NGFR"],
        "n_chat_int_nuclei": n_cells_by_col["CHAT interneuron"],
        "n_genes": len(GENES_2F),
        "chat_ngfr_ngfr_logcpm": round(float(logcpm_mat[g_i["NGFR"], 0]), 3),
        "chat_int_ngfr_logcpm": round(float(logcpm_mat[g_i["NGFR"], 1]), 3),
        "chat_ngfr_mepe_logcpm": round(float(logcpm_mat[g_i["MEPE"], 0]), 3),
        "chat_int_mepe_logcpm": round(float(logcpm_mat[g_i["MEPE"], 1]), 3),
        "chat_ngfr_calb1_logcpm": round(float(logcpm_mat[g_i["CALB1"], 0]), 3),
        "chat_int_calb1_logcpm": round(float(logcpm_mat[g_i["CALB1"], 1]), 3),
        "chat_ngfr_drd2_logcpm": round(float(logcpm_mat[g_i["DRD2"], 0]), 3),
        "chat_int_drd2_logcpm": round(float(logcpm_mat[g_i["DRD2"], 1]), 3),
        "chat_ngfr_gdnf_logcpm": round(float(logcpm_mat[g_i["GDNF"], 0]), 3),
        "chat_int_gdnf_logcpm": round(float(logcpm_mat[g_i["GDNF"], 1]), 3),
        "chat_ngfr_gbx2_logcpm": round(float(logcpm_mat[g_i["GBX2"], 0]), 3),
        "chat_int_gbx2_logcpm": round(float(logcpm_mat[g_i["GBX2"], 1]), 3),
        "chat_ngfr_chat_logcpm": round(float(logcpm_mat[g_i["CHAT"], 0]), 3),
        "chat_int_chat_logcpm": round(float(logcpm_mat[g_i["CHAT"], 1]), 3),
        "chat_int_lhx8_logcpm": round(float(logcpm_mat[g_i["LHX8"], 1]), 3),
        "chat_ngfr_ngfr_pct": round(float(pct_mat[g_i["NGFR"], 0]), 2),
        "chat_int_ngfr_pct": round(float(pct_mat[g_i["NGFR"], 1]), 2),
        "chat_ngfr_mepe_pct": round(float(pct_mat[g_i["MEPE"], 0]), 2),
        "chat_int_drd2_pct": round(float(pct_mat[g_i["DRD2"], 1]), 2),
        "ngfr_enriched_in_chat_ngfr": bool(logcpm_mat[g_i["NGFR"], 0] > logcpm_mat[g_i["NGFR"], 1] + 4.0),
        "mepe_enriched_in_chat_ngfr": bool(logcpm_mat[g_i["MEPE"], 0] > logcpm_mat[g_i["MEPE"], 1] + 2.5),
        "drd2_gdnf_gbx2_enriched_in_chat_int": bool(
            (logcpm_mat[g_i["DRD2"], 1] > logcpm_mat[g_i["DRD2"], 0])
            and (logcpm_mat[g_i["GDNF"], 1] > logcpm_mat[g_i["GDNF"], 0])
            and (logcpm_mat[g_i["GBX2"], 1] > logcpm_mat[g_i["GBX2"], 0])
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    script_path = Path(__file__).resolve()
    script_sha = _sha256(script_path)
    code_hashes = {
        f"recipes/{script_path.name}": script_sha,
        "recipes/_rds_reader.py": _sha256(THIS_DIR / "_rds_reader.py"),
    }
    res = {
        "recipe": "fig2f",
        "panel": "Figure 2F(ii)",
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": ["fig2f.png", "fig2f.pdf"],
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
