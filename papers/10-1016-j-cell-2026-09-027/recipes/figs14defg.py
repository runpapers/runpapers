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
# ]
# ///
"""Reproduce Figures S14D-G (Berackey et al., Cell 2026):
  - S14D-E: Relative proportion (%, mean +/- SE across sections) of STRd D1 Striosome SPN,
            STRd D2 Striosome SPN, STRd D1 Matrix SPN, and STRd D2 Matrix SPN in the dorsal
            striatum (Caudate + Putamen, excluding STRv) across Human, Macaque, and Marmoset.
  - S14F-G: Cross-species spatial maps of STRd D2 Striosome SPN (teal-green) and
            STRd D1 Matrix SPN (indigo) across Human (#4 AP19), Macaque (CX.43.Plane.09),
            and Marmoset (CX.42.20.07) (2 mm scale bars).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

SPN4_HUMAN = [
    "STRd D1 Striosome MSN",
    "STRd D2 Striosome MSN",
    "STRd D1 Matrix MSN",
    "STRd D2 Matrix MSN",
]
SPN4_NHP = [s.replace("MSN", "SPN") for s in SPN4_HUMAN]
STRV_SPNS = {"STRv D1 SPN", "STRv D2 SPN", "STRv D1 NUDAP eSPN"}
STRD_SPNS = set(SPN4_NHP)


def dorsal_striatum_mask_nhp(xy_mm: np.ndarray, grps: np.ndarray, is_str: np.ndarray) -> np.ndarray:
    """Identify dorsal striatum (Caudate + Putamen, excluding STRv & white-matter fringe) via local K=50 neighborhood."""
    idx_str = np.flatnonzero(is_str)
    if len(idx_str) < 100:
        return np.zeros(len(xy_mm), dtype=bool)
    xy_s = xy_mm[idx_str]
    g_s = grps[idx_str]
    is_strd_spn = np.isin(g_s, list(STRD_SPNS))
    is_strv_spn = np.isin(g_s, list(STRV_SPNS))
    _, nbr = cKDTree(xy_s).query(xy_s, k=min(50, len(xy_s)), workers=1)
    n_d = is_strd_spn[nbr].sum(axis=1)
    n_v = is_strv_spn[nbr].sum(axis=1)
    # Dorsal striatum cells: local STRd SPN neighborhood exceeds STRv SPN and >= 2 STRd SPNs present
    keep_s = (n_d > n_v) & (n_d >= 2)
    out = np.zeros(len(xy_mm), dtype=bool)
    out[idx_str[keep_s]] = True
    return out


def mean_se(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return m, se


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # 1. Human: dorsal striatum (Caudate + Putamen) across all 6 MERFISH+ sections
    # Also compute Matrix+Striosome-only dorsal striatum (excludes striatopallidal fibers)
    h_sec_vals_ca_pu = {s: [] for s in SPN4_NHP}
    h_sec_vals_ms = {s: [] for s in SPN4_NHP}
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, _ = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        m_capu = obs["GlobalSpatialModule_annotation"].astype(str).isin(["Caudate", "Putamen"]).to_numpy()
        m_ms = obs["MatrixStriosome_annotation"].astype(str).isin(["Matrix", "Striosome"]).to_numpy()
        g = obs["Group"].astype(str).to_numpy()
        for sh, sn in zip(SPN4_HUMAN, SPN4_NHP):
            h_sec_vals_ca_pu[sn].append(100.0 * float(np.mean(g[m_capu] == sh)))
            h_sec_vals_ms[sn].append(100.0 * float(np.mean(g[m_ms] == sh)))

    # 2. Macaque: dorsal striatum across slab planes with >= 5,000 STR cells
    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    ms = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label", "x_slab_mm", "y_slab_mm"])
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = mm.merge(ms, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"]].copy()

    mac_sec_vals = {s: [] for s in SPN4_NHP}
    for pl, sub in mdf.groupby("slab_plane_label"):
        is_str = sub["STR"].to_numpy(dtype=bool)
        if int(is_str.sum()) < 5000:
            continue
        xy = sub[["x_slab_mm", "y_slab_mm"]].to_numpy(dtype=np.float64)
        g = sub["Group"].astype(str).to_numpy()
        strd_m = dorsal_striatum_mask_nhp(xy, g, is_str)
        if int(strd_m.sum()) < 1000:
            continue
        for sn in SPN4_NHP:
            mac_sec_vals[sn].append(100.0 * float(np.mean(g[strd_m] == sn)))

    # 3. Marmoset: dorsal striatum across sections with >= 5,000 STR cells
    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xr = pd.read_csv(data_dir / "marmoset_xenium_rotated_coordinates.csv", usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xr, on="cell_label").merge(xa, on="cell_label").merge(xc, on="cell_label")
    xdf = xdf[xdf["qc_pass"]].copy()

    mar_sec_vals = {s: [] for s in SPN4_NHP}
    for sc_id, sub in xdf.groupby("brain_section_label"):
        is_str = sub["STR"].to_numpy(dtype=bool)
        if int(is_str.sum()) < 5000:
            continue
        xy = sub[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64)
        g = sub["Group"].astype(str).to_numpy()
        strd_m = dorsal_striatum_mask_nhp(xy, g, is_str)
        if int(strd_m.sum()) < 1000:
            continue
        for sn in SPN4_NHP:
            mar_sec_vals[sn].append(100.0 * float(np.mean(g[strd_m] == sn)))

    # 4. Prepare spatial maps for S14F (STRd D2 Striosome SPN) and S14G (STRd D1 Matrix SPN)
    s19 = HUMAN_MERFISH_SECTIONS["D4_AP19"]
    obs19, _ = read_h5_obs_and_spatial(data_dir / str(s19["filename"]))
    xy19_raw = load_zenodo_csv_xy(data_dir, "D4_AP19")
    cnt19_raw = load_zenodo_contours(data_dir, "D4_AP19")
    xy19, cnt19 = transform_xy_and_contours(xy19_raw, cnt19_raw, float(s19["rot_deg"]), bool(s19["reverse_coord"]))
    g19 = obs19["Group"].astype(str).to_numpy()

    mac_sub = mdf[mdf["slab_plane_label"] == "QM23.50.001.CX.43.Plane.09"]
    xy_mac_p = mac_sub[["x_slab_mm", "y_slab_mm"]].to_numpy(dtype=np.float64)
    g_mac_p = mac_sub["Group"].astype(str).to_numpy()

    mar_sub = xdf[xdf["brain_section_label"] == "CJ23.56.004.CX.42.20.07"]
    xy_mar_p = mar_sub[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64)
    g_mar_p = mar_sub["Group"].astype(str).to_numpy()

    # --- Render composite S14D, S14E (top) + S14F, S14G (bottom) ---
    fig = plt.figure(figsize=(15.5, 10.2), dpi=300)
    fig.text(0.01, 0.955, "D", fontsize=16, fontweight="bold")
    fig.text(0.51, 0.955, "E", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.49, "F", fontsize=16, fontweight="bold")
    fig.text(0.51, 0.49, "G", fontsize=16, fontweight="bold")

    bar_metrics = {}
    bar_positions = [
        ("STRd D1 Striosome SPN", [0.06, 0.58, 0.16, 0.32], 10.5),
        ("STRd D2 Striosome SPN", [0.29, 0.58, 0.16, 0.32], 10.5),
        ("STRd D1 Matrix SPN", [0.56, 0.58, 0.16, 0.32], 23.0),
        ("STRd D2 Matrix SPN", [0.79, 0.58, 0.16, 0.32], 23.0),
    ]
    for spn_name, rect, ymax_lim in bar_positions:
        ax = fig.add_axes(rect)
        hm, hse = mean_se(h_sec_vals_ca_pu[spn_name])
        mm_v, mse = mean_se(mac_sec_vals[spn_name])
        xm_v, xse = mean_se(mar_sec_vals[spn_name])
        vals = [hm, mm_v, xm_v]
        errs = [hse, mse, xse]
        ax.bar([0, 1, 2], vals, yerr=errs, width=0.72, color="#2e6f9e", edgecolor="k", lw=1.6,
               capsize=5, error_kw={"lw": 1.6, "ecolor": "k"})
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Human", "Macaque", "Marmoset"], rotation=25, ha="right", fontsize=9.5)
        ax.set_ylabel("Percent (%)", fontsize=10)
        ax.set_ylim(0, ymax_lim)
        ax.set_title(spn_name, fontsize=10.5, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        bar_metrics[spn_name] = {
            "Human_mean_pct": round(hm, 3), "Human_se_pct": round(hse, 3),
            "Macaque_mean_pct": round(mm_v, 3), "Macaque_se_pct": round(mse, 3),
            "Marmoset_mean_pct": round(xm_v, 3), "Marmoset_se_pct": round(xse, 3),
            "Human_ms_only_mean_pct": round(mean_se(h_sec_vals_ms[spn_name])[0], 3),
        }

    # Spatial panels F (STRd D2 Striosome SPN, #06b374) & G (STRd D1 Matrix SPN, #3e0aae)
    for col_i, (h_grp, nhp_grp, col_hex, ttl) in enumerate([
        ("STRd D2 Striosome MSN", "STRd D2 Striosome SPN", "#06b374", "STRd D2 Striosome SPN"),
        ("STRd D1 Matrix MSN", "STRd D1 Matrix SPN", "#3e0aae", "STRd D1 Matrix SPN"),
    ]):
        base_x = 0.03 + col_i * 0.50
        ax_hdr = fig.add_axes([base_x + 0.06, 0.475, 0.36, 0.04])
        ax_hdr.scatter([], [], c=col_hex, s=65, label=ttl)
        ax_hdr.legend(frameon=False, loc="center", fontsize=11, handletextpad=0.35, prop={"weight": "bold", "size": 11})
        ax_hdr.axis("off")
        # Human (#4 AP19)
        ax_h = fig.add_axes([base_x, 0.05, 0.26, 0.42])
        ax_h.scatter(xy19[::5, 0], xy19[::5, 1], s=0.05, c="#e2e2e2", linewidths=0, rasterized=True)
        mh = g19 == h_grp
        ax_h.scatter(xy19[mh][::2, 0], xy19[mh][::2, 1], s=0.22, c=col_hex, linewidths=0, rasterized=True)
        if cnt19:
            for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core"):
                if lbl in cnt19:
                    arrs = cnt19[lbl] if isinstance(cnt19[lbl], list) else [cnt19[lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        ax_h.plot(a[:, 0], a[:, 1], c="#444444", lw=0.35)
        xmin, ymin = xy19.min(axis=0); xmax, ymax = xy19.max(axis=0)
        ax_h.plot([xmin + 500, xmin + 2500], [ymax + 1200, ymax + 1200], c="k", lw=2.0)
        ax_h.text(xmin + 1500, ymax + 500, "2 mm", ha="center", va="bottom", fontsize=8)
        ax_h.invert_xaxis(); ax_h.invert_yaxis(); ax_h.set_aspect("equal"); ax_h.axis("off")
        ax_h.set_title("Human", fontsize=9.5, pad=2)

        # Macaque
        ax_m = fig.add_axes([base_x + 0.265, 0.06, 0.13, 0.26])
        ax_m.scatter(xy_mac_p[::3, 0], xy_mac_p[::3, 1], s=0.05, c="#e2e2e2", linewidths=0, rasterized=True)
        mm_m = g_mac_p == nhp_grp
        ax_m.scatter(xy_mac_p[mm_m, 0], xy_mac_p[mm_m, 1], s=0.18, c=col_hex, linewidths=0, rasterized=True)
        xmin, ymin = xy_mac_p.min(axis=0); xmax, ymax = xy_mac_p.max(axis=0)
        ax_m.plot([xmax - 2.2, xmax - 0.2], [ymax + 0.8, ymax + 0.8], c="k", lw=2.0)
        ax_m.invert_yaxis(); ax_m.set_aspect("equal"); ax_m.axis("off")
        ax_m.set_title("Macaque", fontsize=9, pad=2)

        # Marmoset
        ax_x = fig.add_axes([base_x + 0.40, 0.06, 0.075, 0.16])
        ax_x.scatter(xy_mar_p[::2, 0], xy_mar_p[::2, 1], s=0.05, c="#e2e2e2", linewidths=0, rasterized=True)
        mx_m = g_mar_p == nhp_grp
        ax_x.scatter(xy_mar_p[mx_m, 0], xy_mar_p[mx_m, 1], s=0.18, c=col_hex, linewidths=0, rasterized=True)
        xmin, ymin = xy_mar_p.min(axis=0); xmax, ymax = xy_mar_p.max(axis=0)
        ax_x.plot([xmax - 2.2, xmax - 0.2], [ymin - 0.6, ymin - 0.6], c="k", lw=2.0)
        ax_x.set_aspect("equal"); ax_x.axis("off")
        ax_x.set_title("Marmoset", fontsize=9, pad=2)

    fig.savefig(out_dir / "figs14defg.png", dpi=300)
    plt.close(fig)

    metrics = {
        "n_human_sections": 6,
        "n_macaque_planes": int(len(mac_sec_vals[SPN4_NHP[0]])),
        "n_marmoset_sections": int(len(mar_sec_vals[SPN4_NHP[0]])),
        "bars": bar_metrics,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
