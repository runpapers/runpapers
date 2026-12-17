#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S15F-H (Berackey et al., Cell 2026):
  - S15F: #4 AP19 MERFISH+ spatial map of CALB1 (green) and SST (red) transcripts with
          Caudate (1) and Putamen (2) zooms (1 cm / 1 mm scale bars).
  - S15G: MERFISH+ transcript density (1000 counts/mm^2, mean +/- 95% CI across the 6 sections)
          for SST and CALB1 in Striosome vs Matrix compartments.
  - S15H: #1 AP34 Putamen Matrix/Striosome compartments (left) and cell-level Dryad proxy
          for TH (green) and KIRREL3 (orange) (right; raw BIL spot arrays are unreleased 404).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    extract_striosome_contours,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    read_h5_raw_columns,
    save_metrics,
    transform_xy_and_contours,
)


def raster_area_mm2(xy: np.ndarray, resc_um: float = 100.0) -> float:
    """Estimate occupied tissue area (mm^2) via unique 100 um x 100 um pixels."""
    if len(xy) == 0:
        return 0.0
    bins = np.round(xy / resc_um).astype(np.int64)
    uniq = np.unique(bins, axis=0)
    return float(len(uniq)) * ((resc_um / 1000.0) ** 2)


def mean_ci95(vals: np.ndarray):
    vals = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(vals))
    n = len(vals)
    if n <= 1:
        return m, 0.0
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    ci = float(student_t.ppf(0.975, df=n - 1) * se)
    return m, ci


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # 1. Compute S15G transcript density (1000 counts/mm^2) across all 6 MERFISH+ sections
    dens = {k: [] for k in ("SST_Striosome", "SST_Matrix", "CALB1_Striosome", "CALB1_Matrix")}
    ap19_cache = None
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        h5p = data_dir / str(meta["filename"])
        obs, xy_d = read_h5_obs_and_spatial(h5p, ap_level_override=str(meta["ap_level"]))
        raw_cs, _ = read_h5_raw_columns(h5p, gene_names=["SST", "CALB1"], row_mask=None)
        ms = obs["MatrixStriosome_annotation"].astype(str).to_numpy()
        m_str = ms == "Striosome"
        m_mat = ms == "Matrix"
        a_str = raster_area_mm2(xy_d[m_str], resc_um=100.0)
        a_mat = raster_area_mm2(xy_d[m_mat], resc_um=100.0)
        dens["SST_Striosome"].append(float(raw_cs[m_str, 0].sum()) / max(1e-6, a_str) / 1000.0)
        dens["SST_Matrix"].append(float(raw_cs[m_mat, 0].sum()) / max(1e-6, a_mat) / 1000.0)
        dens["CALB1_Striosome"].append(float(raw_cs[m_str, 1].sum()) / max(1e-6, a_str) / 1000.0)
        dens["CALB1_Matrix"].append(float(raw_cs[m_mat, 1].sum()) / max(1e-6, a_mat) / 1000.0)
        if key == "D4_AP19":
            ap19_cache = (obs, raw_cs)

    # 2. Load #4 AP19 spatial coordinates & contours for S15F
    obs19, raw19_cs = ap19_cache
    s19 = HUMAN_MERFISH_SECTIONS["D4_AP19"]
    xy19_raw = load_zenodo_csv_xy(data_dir, "D4_AP19")
    cnt19_raw = load_zenodo_contours(data_dir, "D4_AP19")
    xy19, cnt19 = transform_xy_and_contours(xy19_raw, cnt19_raw, float(s19["rot_deg"]), bool(s19["reverse_coord"]))
    is_str19 = (obs19["MatrixStriosome_annotation"].astype(str) == "Striosome").to_numpy()
    scnts19 = extract_striosome_contours(xy19, is_str19, resc=100.0, min_pts=4)

    # 3. Load #1 AP34 Putamen + TH/KIRREL3 raw counts for S15H (Dryad X_spatial = right-side-up Putamen)
    s34 = HUMAN_MERFISH_SECTIONS["D1_AP34"]
    h34 = data_dir / str(s34["filename"])
    obs34, xy34 = read_h5_obs_and_spatial(h34)
    is_pu34 = (obs34["GlobalSpatialModule_annotation"].astype(str) == "Putamen").to_numpy()
    raw34_tk, _ = read_h5_raw_columns(h34, gene_names=["TH", "KIRREL3"], row_mask=is_pu34)
    xy34_pu = xy34[is_pu34]
    ms34_pu = obs34["MatrixStriosome_annotation"].astype(str).to_numpy()[is_pu34]
    scnts34_pu = extract_striosome_contours(xy34_pu, ms34_pu == "Striosome", resc=100.0, min_pts=4)

    # --- Render composite S15F | S15G | S15H ---
    fig = plt.figure(figsize=(17.5, 6.2), dpi=300)

    # S15F overview (#4 AP19 on black background)
    ax_f0 = fig.add_axes([0.02, 0.08, 0.19, 0.82], facecolor="black")
    sst_pos = raw19_cs[:, 0] > 0
    cal_pos = raw19_cs[:, 1] > 0
    # Draw CALB1 green and SST red scaled by log1p counts
    ax_f0.scatter(xy19[cal_pos, 0], xy19[cal_pos, 1], s=0.12, c="#00e600", alpha=0.45, linewidths=0, rasterized=True)
    ax_f0.scatter(xy19[sst_pos, 0], xy19[sst_pos, 1], s=0.14, c="#ff2a2a", alpha=0.55, linewidths=0, rasterized=True)
    for c in scnts19:
        cc = np.vstack([c, c[0]])
        ax_f0.plot(cc[:, 0], cc[:, 1], c="white", lw=0.45, alpha=0.85)
    xmin, ymin = xy19.min(axis=0)
    xmax, ymax = xy19.max(axis=0)
    # Box 1 (dorsal tip of #4 AP19 Caudate, shifted ~3 mm upward) and Box 2 (Putamen middle) matching Fig S15F
    box1 = (xmax - 0.84 * (xmax - xmin), ymin + 0.005 * (ymax - ymin), 0.28 * (xmax - xmin), 0.24 * (ymax - ymin))
    box2 = (xmax - 0.78 * (xmax - xmin), ymin + 0.48 * (ymax - ymin), 0.28 * (xmax - xmin), 0.24 * (ymax - ymin))
    for bi, (bx, by, bw, bh) in enumerate([box1, box2], start=1):
        ax_f0.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False, ec="white", lw=1.4))
        ax_f0.text(bx - 400, by + 600, str(bi), color="white", fontsize=10, fontweight="bold")
    ax_f0.plot([xmax - 11000, xmax - 1000], [ymax + 1200, ymax + 1200], c="white", lw=2.0)
    ax_f0.text(xmax - 6000, ymax + 600, "1 cm", color="white", ha="center", va="bottom", fontsize=8)
    ax_f0.scatter([], [], c="#00e600", s=35, label="CALB1")
    ax_f0.scatter([], [], c="#ff2a2a", s=35, label="SST")
    ax_f0.legend(frameon=False, loc="upper left", labelcolor="white", fontsize=8.5, handletextpad=0.2)
    ax_f0.set_xlim(xmax + 500, xmin - 500)
    ax_f0.set_ylim(ymax + 2200, ymin - 500)
    ax_f0.set_aspect("equal")
    ax_f0.set_xticks([]); ax_f0.set_yticks([])
    fig.text(0.005, 0.93, "F", fontsize=15, fontweight="bold")

    # S15F zooms: 2 rows (box 1, box 2) x 3 cols (merged, CALB1, SST)
    for row_i, (bx, by, bw, bh) in enumerate([box1, box2]):
        in_b = (xy19[:, 0] >= bx) & (xy19[:, 0] <= bx + bw) & (xy19[:, 1] >= by) & (xy19[:, 1] <= by + bh)
        for col_i, mode in enumerate(["both", "calb1", "sst"]):
            ax_z = fig.add_axes([0.225 + col_i * 0.11, 0.50 - row_i * 0.42, 0.102, 0.39], facecolor="black")
            if mode in ("both", "calb1"):
                m = in_b & cal_pos
                ax_z.scatter(xy19[m, 0], xy19[m, 1], s=0.45, c="#00e600", alpha=0.55, linewidths=0, rasterized=True)
            if mode in ("both", "sst"):
                m = in_b & sst_pos
                ax_z.scatter(xy19[m, 0], xy19[m, 1], s=0.50, c="#ff2a2a", alpha=0.60, linewidths=0, rasterized=True)
            for c in scnts19:
                cc = np.vstack([c, c[0]])
                mb = (cc[:, 0] >= bx) & (cc[:, 0] <= bx + bw) & (cc[:, 1] >= by) & (cc[:, 1] <= by + bh)
                if np.any(mb):
                    ax_z.plot(cc[:, 0], cc[:, 1], c="white", lw=0.6)
            ax_z.plot([bx + 400, bx + 1400], [by + bh - 500, by + bh - 500], c="white", lw=1.8)
            if row_i == 1 and col_i == 2:
                ax_z.text(bx + 900, by + bh - 900, "1 mm", color="white", ha="center", va="bottom", fontsize=7.5)
            if row_i == 0:
                ttl = {"both": "CALB1 + SST", "calb1": "CALB1", "sst": "SST"}[mode]
                ax_z.set_title(ttl, fontsize=8.5, pad=3)
            ax_z.set_xlim(bx + bw, bx)
            ax_z.set_ylim(by + bh, by)
            ax_z.set_aspect("equal")
            ax_z.set_xticks([]); ax_z.set_yticks([])

    # S15G: MERFISH+ density barplot (1000 counts/mm^2, +/- 95% CI)
    ax_g = fig.add_axes([0.59, 0.16, 0.14, 0.64])
    m_sst_s, ci_sst_s = mean_ci95(dens["SST_Striosome"])
    m_sst_m, ci_sst_m = mean_ci95(dens["SST_Matrix"])
    m_cal_s, ci_cal_s = mean_ci95(dens["CALB1_Striosome"])
    m_cal_m, ci_cal_m = mean_ci95(dens["CALB1_Matrix"])

    x_pos = np.array([0.0, 1.0])
    w = 0.36
    ax_g.bar(x_pos - w / 2, [m_sst_s, m_cal_s], width=w, yerr=[ci_sst_s, ci_cal_s],
             color="#1e40af", capsize=4, error_kw={"lw": 1.6}, label="Striosome")
    ax_g.bar(x_pos + w / 2, [m_sst_m, m_cal_m], width=w, yerr=[ci_sst_m, ci_cal_m],
             color="#911eb4", capsize=4, error_kw={"lw": 1.6}, label="Matrix")
    ax_g.set_xticks(x_pos)
    ax_g.set_xticklabels(["SST", "CALB1"], fontsize=10, fontstyle="italic", rotation=30)
    ax_g.set_ylabel("transcript density (1000 counts/mm²)", fontsize=9.5)
    ax_g.set_ylim(0, max(2.8, max(m_sst_m + ci_sst_m, m_cal_m + ci_cal_m) * 1.15))
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.05, 1.18), fontsize=9)
    fig.text(0.555, 0.93, "G", fontsize=15, fontweight="bold")

    # S15H: #1 AP34 Putamen Matrix/Striosome (left) + TH/KIRREL3 cell-level proxy (right)
    puxmin, puymin = xy34_pu.min(axis=0)
    puxmax, puymax = xy34_pu.max(axis=0)
    ax_h1 = fig.add_axes([0.755, 0.08, 0.115, 0.78], facecolor="black")
    m_mat34 = ms34_pu == "Matrix"
    m_str34 = ms34_pu == "Striosome"
    ax_h1.scatter(xy34_pu[m_mat34, 0], xy34_pu[m_mat34, 1], s=0.06, c="#911eb4", linewidths=0, rasterized=True)
    ax_h1.scatter(xy34_pu[m_str34, 0], xy34_pu[m_str34, 1], s=0.06, c="#1e40af", linewidths=0, rasterized=True)
    for c in scnts34_pu:
        cc = np.vstack([c, c[0]])
        ax_h1.plot(cc[:, 0], cc[:, 1], c="white", lw=0.45)
    ax_h1.plot([puxmin + 500, puxmin + 5500], [puymax + 1200, puymax + 1200], c="white", lw=2.0)
    ax_h1.text(puxmin + 3000, puymax + 600, "5 mm", color="white", ha="center", va="bottom", fontsize=7.5)
    ax_h1.set_title("Matrix / Striosome", fontsize=8.5, pad=4)
    ax_h1.set_xlim(puxmin - 500, puxmax + 500)
    ax_h1.set_ylim(puymax + 2000, puymin - 500)
    ax_h1.set_aspect("equal")
    ax_h1.set_xticks([]); ax_h1.set_yticks([])

    ax_h2 = fig.add_axes([0.875, 0.08, 0.115, 0.78], facecolor="black")
    kir_pos = raw34_tk[:, 1] > 0
    th_pos = raw34_tk[:, 0] > 0
    # Draw KIRREL3 orange first, then brighter neon-green TH cleanly z-ordered on top matching Fig S15H
    ax_h2.scatter(xy34_pu[kir_pos, 0], xy34_pu[kir_pos, 1], s=0.12, c="#f59e0b", alpha=0.55, linewidths=0, rasterized=True, zorder=2)
    ax_h2.scatter(xy34_pu[th_pos, 0], xy34_pu[th_pos, 1], s=0.35, c="#39ff14", alpha=0.88, linewidths=0, rasterized=True, zorder=4)
    for c in scnts34_pu:
        cc = np.vstack([c, c[0]])
        ax_h2.plot(cc[:, 0], cc[:, 1], c="white", lw=0.45, zorder=5)
    ax_h2.plot([puxmin + 500, puxmin + 5500], [puymax + 1200, puymax + 1200], c="white", lw=2.0, zorder=6)
    ax_h2.text(puxmin + 3000, puymax + 600, "5 mm", color="white", ha="center", va="bottom", fontsize=7.5, zorder=6)
    ax_h2.scatter([], [], c="#39ff14", s=30, label="TH")
    ax_h2.scatter([], [], c="#f59e0b", s=30, label="KIRREL3")
    ax_h2.legend(frameon=False, loc="upper left", labelcolor="white", fontsize=7.5, handletextpad=0.2)
    ax_h2.set_title("TH / KIRREL3 (cell proxy)", fontsize=8.5, pad=4)
    ax_h2.set_xlim(puxmin - 500, puxmax + 500)
    ax_h2.set_ylim(puymax + 2000, puymin - 500)
    ax_h2.set_aspect("equal")
    ax_h2.set_xticks([]); ax_h2.set_yticks([])
    fig.text(0.745, 0.93, "H", fontsize=15, fontweight="bold")

    fig.savefig(out_dir / "figs15fgh.png", dpi=300)
    plt.close(fig)

    # TH & KIRREL3 Striosome/Matrix enrichment in AP34 Putamen
    th_str_mean = float(raw34_tk[m_str34, 0].mean())
    th_mat_mean = float(raw34_tk[m_mat34, 0].mean())
    kir_str_mean = float(raw34_tk[m_str34, 1].mean())
    kir_mat_mean = float(raw34_tk[m_mat34, 1].mean())

    metrics = {
        "sst_striosome_kcounts_per_mm2": round(m_sst_s, 4),
        "sst_striosome_ci95": round(ci_sst_s, 4),
        "sst_matrix_kcounts_per_mm2": round(m_sst_m, 4),
        "sst_matrix_ci95": round(ci_sst_m, 4),
        "sst_matrix_over_striosome_ratio": round(m_sst_m / max(1e-9, m_sst_s), 4),
        "calb1_striosome_kcounts_per_mm2": round(m_cal_s, 4),
        "calb1_striosome_ci95": round(ci_cal_s, 4),
        "calb1_matrix_kcounts_per_mm2": round(m_cal_m, 4),
        "calb1_matrix_ci95": round(ci_cal_m, 4),
        "calb1_matrix_over_striosome_ratio": round(m_cal_m / max(1e-9, m_cal_s), 4),
        "per_section_densities_kcounts_per_mm2": {k: [round(v, 4) for v in vs] for k, vs in dens.items()},
        "s15h_proxy_note": "Cell-level Dryad MERFISH+ counts in #1 AP34 Putamen (raw BIL subcellular spot .npz arrays unreleased 404)",
        "s15h_ap34_putamen_th_striosome_mean": round(th_str_mean, 4),
        "s15h_ap34_putamen_th_matrix_mean": round(th_mat_mean, 4),
        "s15h_ap34_putamen_th_strio_over_mat": round(th_str_mean / max(1e-9, th_mat_mean), 4),
        "s15h_ap34_putamen_kirrel3_striosome_mean": round(kir_str_mean, 4),
        "s15h_ap34_putamen_kirrel3_matrix_mean": round(kir_mat_mean, 4),
        "s15h_ap34_putamen_kirrel3_mat_over_strio": round(kir_mat_mean / max(1e-9, kir_str_mean), 4),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
