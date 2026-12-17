#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "pandas>=2.2,<3",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure S12G and S12H (Human #4 AP19 vs Mouse C57BL6J-638850.50 spatial SPN homolog maps)."""
from __future__ import annotations

import io
import os
import sys
import zipfile
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from _spatial_common import SPN_HOMOLOG_COLORS, read_h5_cat_or_str, rotate_xy, save_metrics

MOUSE_SPN_27 = [
    "0262 OT D3 Folh1 Gaba_1", "0263 OT D3 Folh1 Gaba_2", "0264 OT D3 Folh1 Gaba_3",
    "0265 STR D1 Gaba_1", "0266 STR D1 Gaba_2", "0267 STR D1 Gaba_3", "0268 STR D1 Gaba_4",
    "0269 STR D1 Gaba_5", "0270 STR D1 Gaba_6", "0271 STR D1 Gaba_7", "0272 STR D1 Gaba_8",
    "0274 STR D2 Gaba_1", "0275 STR D2 Gaba_2", "0276 STR D2 Gaba_3",
    "0277 STR D2 Gaba_4_A*", "0277 STR D2 Gaba_4_B*",
    "0278 STR D2 Gaba_5", "0279 STR D2 Gaba_6",
    "0281 STR D1 Sema5a Gaba_1", "0282 STR D1 Sema5a Gaba_2", "0283 STR D1 Sema5a Gaba_3", "0284 STR D1 Sema5a Gaba_4",
    "0285 STR-PAL Chst9 Gaba_1", "0286 STR-PAL Chst9 Gaba_2", "0287 STR-PAL Chst9 Gaba_3",
    "0288 STR-PAL Chst9 Gaba_4", "0289 STR-PAL Chst9 Gaba_5",
]

HOMOLOG_PAIRS = [
    ("STRd D1 Striosome MSN", "STRd D1 Striosome SPN", "0268 STR D1 Gaba_4", SPN_HOMOLOG_COLORS["STRd D1 Striosome SPN"]),
    ("STRd D1 Matrix MSN", "STRd D1 Matrix SPN", "0267 STR D1 Gaba_3", SPN_HOMOLOG_COLORS["STRd D1 Matrix SPN"]),
    ("STRd D2 Striosome MSN", "STRd D2 Striosome SPN", "0277 STR D2 Gaba_4_A*", SPN_HOMOLOG_COLORS["STRd D2 Striosome SPN"]),
    ("STRd D2 Matrix MSN", "STRd D2 Matrix SPN", "0277 STR D2 Gaba_4_B*", SPN_HOMOLOG_COLORS["STRd D2 Matrix SPN"]),
]


def load_ap19_frame_and_contours(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load Donor #4 AP19 Group labels from Dryad and matching (x, y) + contours from Zenodo archive."""
    with h5py.File(data_dir / "Donor4_AP19_MERFSIH_adata.h5ad", "r") as f:
        groups = read_h5_cat_or_str(f["obs"], "Group")
        fallback_xy = f["obsm"]["X_spatial"][:].astype(np.float64)

    zip_path = data_dir / "BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025.zip"
    xy = fallback_xy
    contours: list[np.ndarray] = []
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            csv_hits = [n for n in names if "AP19a" in n and n.endswith(".csv") and "__MACOSX" not in n]
            cnt_hits = [n for n in names if "AP19a" in n and "Contourcoord" in n and n.endswith(".npy") and "__MACOSX" not in n]
            if csv_hits:
                with zf.open(csv_hits[0]) as fh:
                    df_csv = pd.read_csv(fh, usecols=lambda c: c in ("x", "y", "X", "Y", "x_coord", "y_coord"))
                xcol = "x" if "x" in df_csv.columns else ("X" if "X" in df_csv.columns else df_csv.columns[0])
                ycol = "y" if "y" in df_csv.columns else ("Y" if "Y" in df_csv.columns else df_csv.columns[1])
                if len(df_csv) == len(groups):
                    xy = np.column_stack([df_csv[xcol].values, df_csv[ycol].values]).astype(np.float64)
            if cnt_hits:
                raw = zf.read(cnt_hits[0])
                obj = np.load(io.BytesIO(raw), allow_pickle=True)
                if obj.ndim == 0 and isinstance(obj.item(), dict):
                    for v in obj.item().values():
                        if isinstance(v, list):
                            for arr in v:
                                a = np.asarray(arr, dtype=np.float64)
                                if a.ndim == 2 and a.shape[1] >= 2:
                                    contours.append(a[:, :2])
                        else:
                            a = np.asarray(v, dtype=np.float64)
                            if a.ndim == 2 and a.shape[1] >= 2:
                                contours.append(a[:, :2])
                elif isinstance(obj, np.ndarray):
                    for arr in obj:
                        a = np.asarray(arr, dtype=np.float64)
                        if a.ndim == 2 and a.shape[1] >= 2:
                            contours.append(a[:, :2])
    return xy, groups, contours


def orient_ap19(pts: np.ndarray) -> np.ndarray:
    """Apply canonical Donor #4 AP19 orientation matching Figure S12G (Caudate top, Putamen right, NAc bottom-left)."""
    r = rotate_xy(pts, -45.0)
    return np.column_stack([-r[:, 1], -r[:, 0]])


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Human #4 AP19 MERFISH+
    hs_xy_raw, hs_groups, hs_contours_raw = load_ap19_frame_and_contours(data_dir)
    hs_xy = orient_ap19(hs_xy_raw)
    hs_contours = [orient_ap19(c) for c in hs_contours_raw]

    # 2. Mouse C57BL6J-638850.50 WMB MERFISH
    mf = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["cell_label", "brain_section_label", "x", "y", "supertype", "cluster"],
    )
    sec50 = mf[mf["brain_section_label"] == "C57BL6J-638850.50"].copy()
    st = sec50["supertype"].astype(str).copy()
    cl = sec50["cluster"].astype(str)
    is_277 = st == "0277 STR D2 Gaba_4"
    st.loc[is_277 & (cl.str.startswith("0979") | cl.str.startswith("0980"))] = "0277 STR D2 Gaba_4_A*"
    st.loc[is_277 & (cl.str.startswith("0981") | cl.str.startswith("0982"))] = "0277 STR D2 Gaba_4_B*"
    sec50["supertype"] = st
    sec50_spn = sec50[sec50["supertype"].isin(MOUSE_SPN_27)].copy()
    mm_xy = np.column_stack([sec50_spn["x"].values, sec50_spn["y"].values]).astype(np.float64)
    mm_st = sec50_spn["supertype"].values

    fig = plt.figure(figsize=(16.5, 8.6), dpi=300)
    gs = gridspec.GridSpec(2, 4, wspace=0.08, hspace=0.18, figure=fig)

    # Deterministic background subsample for human tissue
    bg_step = max(1, len(hs_xy) // 120_000)
    hs_bg = hs_xy[::bg_step]

    hs_counts = {}
    mm_counts = {}
    for col_i, (hs_raw, hs_disp, mm_name, col_hex) in enumerate(HOMOLOG_PAIRS):
        # Row 0: S12G Human
        ax_g = fig.add_subplot(gs[0, col_i])
        ax_g.scatter(hs_bg[:, 0], hs_bg[:, 1], c="#e0e0e0", s=0.15, linewidths=0, rasterized=True)
        m_hs = hs_groups == hs_raw
        hs_counts[hs_disp] = int(m_hs.sum())
        ax_g.scatter(hs_xy[m_hs, 0], hs_xy[m_hs, 1], c=col_hex, s=0.45, linewidths=0, rasterized=True)
        for cnt in hs_contours:
            ax_g.plot(cnt[:, 0], cnt[:, 1], color="black", linewidth=0.55, alpha=0.85)
        ax_g.set_aspect("equal")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_visible(False)
        ax_g.set_title(hs_disp, fontsize=9.5, fontweight="bold", color="black", pad=6)
        ax_g.scatter([0.08], [1.045], transform=ax_g.transAxes, s=55, c=col_hex, clip_on=False)
        if col_i == 0:
            ax_g.text(-0.14, 1.06, "G", transform=ax_g.transAxes, fontsize=16, fontweight="bold", va="top")
            ax_g.text(-0.12, 0.50, "Human\n(#4, AP19)", transform=ax_g.transAxes, fontsize=9.0, fontweight="bold", ha="right", va="center")
        if col_i == 3:
            xmin, xmax = float(hs_xy[:, 0].min()), float(hs_xy[:, 0].max())
            ymin, ymax = float(hs_xy[:, 1].min()), float(hs_xy[:, 1].max())
            bar_len = 10_000.0  # 1 cm = 10,000 um in MERFISH+ um frame
            if bar_len > 0.65 * (xmax - xmin):
                bar_len = 0.25 * (xmax - xmin)
            bx0 = xmax - bar_len - 0.04 * (xmax - xmin)
            by0 = ymin + 0.05 * (ymax - ymin)
            ax_g.plot([bx0, bx0 + bar_len], [by0, by0], color="black", linewidth=1.8)
            ax_g.text(bx0 + bar_len / 2.0, by0 + 0.03 * (ymax - ymin), "1 cm", ha="center", va="bottom", fontsize=7.5)

        # Row 1: S12H Mouse
        ax_h = fig.add_subplot(gs[1, col_i])
        ax_h.scatter(mm_xy[:, 0], mm_xy[:, 1], c="#d0d0d0", s=0.35, linewidths=0, rasterized=True)
        m_mm = mm_st == mm_name
        mm_counts[mm_name] = int(m_mm.sum())
        ax_h.scatter(mm_xy[m_mm, 0], mm_xy[m_mm, 1], c=col_hex, s=1.1, linewidths=0, rasterized=True)
        ax_h.invert_yaxis()
        ax_h.set_aspect("equal")
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_visible(False)
        ax_h.set_title(mm_name, fontsize=9.0, fontweight="bold", pad=4)
        if col_i == 0:
            ax_h.text(-0.14, 1.06, "H", transform=ax_h.transAxes, fontsize=16, fontweight="bold", va="top")
            ax_h.text(-0.12, 0.50, "Mouse\n(sec50)", transform=ax_h.transAxes, fontsize=9.0, fontweight="bold", ha="right", va="center")
        if col_i == 3:
            xmin, xmax = float(mm_xy[:, 0].min()), float(mm_xy[:, 0].max())
            ymin, ymax = float(mm_xy[:, 1].min()), float(mm_xy[:, 1].max())
            bx0 = xmax - 1.0 - 0.04 * (xmax - xmin)
            by0 = ymax - 0.05 * (ymax - ymin)
            ax_h.plot([bx0, bx0 + 1.0], [by0, by0], color="black", linewidth=1.8)
            ax_h.text(bx0 + 0.5, by0 - 0.04 * (ymax - ymin), "1 mm", ha="center", va="bottom", fontsize=7.5)

    fig.savefig(out_dir / "figs12gh.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "recipe": "figs12gh",
            "human_ap19_total_cells": int(len(hs_groups)),
            "human_ap19_n_contours": len(hs_contours),
            "human_spn_counts": hs_counts,
            "mouse_sec50_spn_total_cells": int(len(mm_st)),
            "mouse_spn_counts": mm_counts,
        },
    )


if __name__ == "__main__":
    main()
