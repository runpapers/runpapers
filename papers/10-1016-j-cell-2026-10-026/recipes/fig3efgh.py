# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "lz4>=4.3",
#   "matplotlib>=3.8",
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "zstandard>=0.22",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 3E-3H: Slide-tags spatial transcriptomics of gray-matter and white-matter OPCs in donor s5."""

from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _qs_reader  # noqa: E402


def _get_data_dir() -> Path:
    env = os.environ.get("RP_DATA_DIR")
    if not env:
        raise RuntimeError("RP_DATA_DIR environment variable must be set")
    return Path(env)


def _get_out_dir() -> Path:
    env = os.environ.get("RP_OUT_DIR")
    out = Path(env) if env else Path(__file__).resolve().parent.parent / "out" / "fig3efgh"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _purple_cmap() -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "opc_purple",
        [(0.0, "#E5E5E8"), (0.25, "#CCC2DE"), (0.60, "#917CB8"), (1.0, "#5C3A93")],
        N=256,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    data_dir = _get_data_dir()
    out_dir = _get_out_dir()
    qs_path = data_dir / "s5_all_cells.qs"
    if not qs_path.exists():
        raise FileNotFoundError(f"Missing required Slide-tags file: {qs_path}")

    # Load ONLY Seurat 'data' (log1p(1e4*counts/umi)) layer + metadata (skipping counts/reductions for bounded RAM)
    sd = _qs_reader.read_seurat_qs(str(qs_path), load_layers={"data"}, load_reductions=False)
    meta = sd.meta_data.copy()
    feat_idx = {g: i for i, g in enumerate(sd.features)}

    X_data = sd.data
    by_row = X_data.shape[0] == len(sd.features)

    def get_gene_vec(gene: str) -> np.ndarray:
        gi = feat_idx[gene]
        arr = X_data[gi, :].toarray() if by_row else X_data[:, gi].toarray()
        return np.asarray(arr, dtype=np.float32).ravel()

    meta["ln_SHISA6"] = get_gene_vec("SHISA6")
    meta["ln_CDH19"] = get_gene_vec("CDH19")

    # Spatially placed, doublet-removed cells (92,068 nuclei)
    sp_ok = (
        meta["Spatially_Placed"].fillna(False).astype(bool)
        & meta["Passed_Doublet_Removal"].fillna(False).astype(bool)
        & meta["x_position"].notna()
        & meta["y_position"].notna()
    )
    df = meta.loc[sp_ok].copy()

    x_all = df["x_position"].to_numpy(dtype=np.float64)
    y_all = df["y_position"].to_numpy(dtype=np.float64)
    ct = df["celltype"].astype(str)

    m_oligo = (ct == "Oligo").to_numpy()
    m_mat = ct.isin(["STR D1 Matrix SPN", "STR D2 Matrix SPN"]).to_numpy()
    m_str = ct.isin(["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"]).to_numpy()
    m_opc = (ct == "OPC").to_numpy()

    opc_df = df.loc[m_opc].copy()
    gm_opc = opc_df[opc_df["GM_WM_Molecular"].astype(str) == "GM"]
    wm_opc = opc_df[opc_df["GM_WM_Molecular"].astype(str) == "WM"]

    sh_gm = float(gm_opc["ln_SHISA6"].mean())
    sh_wm = float(wm_opc["ln_SHISA6"].mean())
    cd_gm = float(gm_opc["ln_CDH19"].mean())
    cd_wm = float(wm_opc["ln_CDH19"].mean())

    metrics = {
        "n_s5_total_cells": int(len(meta)),
        "n_s5_spatially_placed_singlets": int(len(df)),
        "n_s5_oligo": int(m_oligo.sum()),
        "n_s5_matrix_spn": int(m_mat.sum()),
        "n_s5_striosome_spn": int(m_str.sum()),
        "n_s5_opc": int(m_opc.sum()),
        "n_s5_opc_gm": int(len(gm_opc)),
        "n_s5_opc_wm": int(len(wm_opc)),
        "shisa6_gm_mean": round(sh_gm, 4),
        "shisa6_wm_mean": round(sh_wm, 4),
        "shisa6_gm_wm_ratio": round(sh_gm / max(sh_wm, 1e-9), 3),
        "cdh19_wm_mean": round(cd_wm, 4),
        "cdh19_gm_mean": round(cd_gm, 4),
        "cdh19_wm_gm_ratio": round(cd_wm / max(cd_gm, 1e-9), 3),
        "shisa6_enriched_in_gray_matter": bool(sh_gm > sh_wm),
        "cdh19_enriched_in_white_matter": bool(cd_wm > cd_gm),
        "opcs_present_both_compartments": bool(len(gm_opc) > 100 and len(wm_opc) > 100),
    }

    # Consistent bounding limits across all 4 panels (0-degree raw orientation)
    xmin, xmax = float(x_all.min()), float(x_all.max())
    ymin, ymax = float(y_all.min()), float(y_all.max())
    xpad = 0.04 * (xmax - xmin)
    ypad = 0.04 * (ymax - ymin)

    fig = plt.figure(figsize=(9.8, 8.5), facecolor="white")

    # Top panel E (centered, larger)
    ax_e = fig.add_axes([0.27, 0.43, 0.48, 0.51])
    # Bottom row: F (left), G (middle), H (right)
    ax_f = fig.add_axes([0.02, 0.02, 0.30, 0.36])
    ax_g = fig.add_axes([0.35, 0.02, 0.30, 0.36])
    ax_h = fig.add_axes([0.68, 0.02, 0.30, 0.36])

    def style_spatial(ax):
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad, ymax + ypad)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

    # --- Panel E: Oligodendrocyte (blue), Matrix SPN (orange), Striosome SPN (red) ---
    ax_e.scatter(
        x_all[m_oligo], y_all[m_oligo], s=0.35, color="#3333F7", alpha=0.55, edgecolors="none", rasterized=True, zorder=1
    )
    ax_e.scatter(
        x_all[m_mat], y_all[m_mat], s=1.30, color="#F5BA62", alpha=0.88, edgecolors="none", rasterized=True, zorder=2
    )
    ax_e.scatter(
        x_all[m_str], y_all[m_str], s=2.6, color="#EE5C4F", alpha=0.95, edgecolors="none", rasterized=True, zorder=3
    )
    style_spatial(ax_e)
    # Give extra headroom above E for the ~45-degree D-V / M-L anatomical compass
    ax_e.set_ylim(ymin - ypad, ymax + 0.16 * (ymax - ymin))

    # Draw ~45-degree anatomical compass (D-V pointing down-left, M-L pointing down-right)
    cx = xmin + 0.47 * (xmax - xmin)
    cy = ymax + 0.125 * (ymax - ymin)
    arm = 0.12 * (xmax - xmin)
    ang_dv = np.radians(228.0)
    ang_ml = np.radians(-42.0)
    ax_e.plot(
        [cx + arm * np.cos(ang_dv), cx, cx + arm * np.cos(ang_ml)],
        [cy + arm * np.sin(ang_dv), cy, cy + arm * np.sin(ang_ml)],
        color="#111111",
        linewidth=1.15,
        clip_on=False,
    )
    ax_e.text(
        cx + 0.56 * arm * np.cos(ang_dv) - 0.025 * (xmax - xmin),
        cy + 0.56 * arm * np.sin(ang_dv) + 0.025 * (ymax - ymin),
        "D-V",
        fontsize=8.2,
        rotation=48,
        ha="center",
        va="center",
        color="#111111",
        clip_on=False,
    )
    ax_e.text(
        cx + 0.56 * arm * np.cos(ang_ml) + 0.025 * (xmax - xmin),
        cy + 0.56 * arm * np.sin(ang_ml) + 0.025 * (ymax - ymin),
        "M-L",
        fontsize=8.2,
        rotation=-42,
        ha="center",
        va="center",
        color="#111111",
        clip_on=False,
    )

    leg_e = [
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=6.5, color="#3333F7", label="Oligodendrocyte"),
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=6.5, color="#F5BA62", label="Matrix SPN"),
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=6.5, color="#EE5C4F", label="Striosome SPN"),
    ]
    ax_e.legend(
        handles=leg_e,
        loc="lower right",
        bbox_to_anchor=(1.04, 0.00),
        frameon=False,
        fontsize=8.8,
        handletextpad=0.35,
        labelspacing=0.32,
    )

    # --- Panel F: OPC (black) vs Other (light gray) ---
    ax_f.scatter(
        x_all[~m_opc], y_all[~m_opc], s=0.35, color="#E2E2E6", alpha=0.80, edgecolors="none", rasterized=True, zorder=1
    )
    ax_f.scatter(
        x_all[m_opc], y_all[m_opc], s=1.05, color="#111111", alpha=0.95, edgecolors="none", rasterized=True, zorder=2
    )
    style_spatial(ax_f)
    leg_f = [
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=5.8, color="#111111", label="OPC"),
        mlines.Line2D([], [], marker="o", linestyle="none", markersize=5.8, color="#E2E2E6", label="Other"),
    ]
    ax_f.legend(
        handles=leg_f,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        frameon=False,
        fontsize=8.6,
        handletextpad=0.30,
        labelspacing=0.30,
    )

    # --- Panels G (SHISA6) & H (CDH19): OPC log-normalized expression ---
    cmap_p = _purple_cmap()
    x_opc = opc_df["x_position"].to_numpy(dtype=np.float64)
    y_opc = opc_df["y_position"].to_numpy(dtype=np.float64)

    for ax_gene, col_g, title_g in [
        (ax_g, "ln_SHISA6", "SHISA6"),
        (ax_h, "ln_CDH19", "CDH19"),
    ]:
        vals = opc_df[col_g].to_numpy(dtype=np.float64)
        order = np.argsort(vals, kind="mergesort")
        vmax = float(np.quantile(vals[vals > 0], 0.95)) if (vals > 0).any() else 1.0
        ax_gene.scatter(
            x_opc[order],
            y_opc[order],
            c=np.clip(vals[order], 0.0, vmax),
            cmap=cmap_p,
            vmin=0.0,
            vmax=vmax,
            s=7.2,
            alpha=0.88,
            edgecolors="none",
            rasterized=True,
        )
        style_spatial(ax_gene)
        ax_gene.set_title(title_g, fontsize=11.0, pad=5, color="#111111")

    fig.text(0.285, 0.955, "E", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.395, "F", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.335, 0.395, "G", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.665, 0.395, "H", fontsize=15, fontweight="bold", ha="left", va="top")

    fig.savefig(out_dir / "fig3efgh.png", dpi=300)
    fig.savefig(out_dir / "fig3efgh.pdf")
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
