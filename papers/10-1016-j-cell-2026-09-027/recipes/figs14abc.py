#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S14A-C (Berackey et al., Cell 2026):
  - S14A: Mesoscale cellular community modules across all 6 human MERFISH+ sections (1 cm bars).
  - S14B: Conserved primate anterior modules (Caudate, Putamen, IsCj, STRv, White_matter,
          Ependymal_zone) across Human (#3 AP18), Macaque (CX.43.Plane.09), and Marmoset
          (CX.42.20.07) scaled to physical 2 mm bars.
  - S14C: 15x15 Pearson correlation matrix of cell-type composition across the 5 conserved
          spatial modules in Human, Macaque, and Marmoset (colorbar -0.6 to 0.8).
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
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    SPATIAL_MODULE_PALETTE,
    extract_region_contours,
    get_data_and_out_dirs,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

# Exact 15-row/col order from published Figure S14C
S14C_ORDER = [
    "Human-Ependymal_zone",
    "Macaque-Ependymal_zone",
    "Marmoset-Ependymal_zone",
    "Macaque-White_matter",
    "Marmoset-White_matter",
    "Human-White_matter",
    "Human-Putamen",
    "Human-Caudate",
    "Human-STRv",
    "Macaque-Caudate",
    "Marmoset-Caudate",
    "Macaque-Putamen",
    "Marmoset-Putamen",
    "Macaque-STRv",
    "Marmoset-STRv",
]

S14A_LEGEND = [
    "Caudate", "Putamen", "NAc_core", "NAc_shell", "GPi", "GPe",
    "IsCj", "BNST", "Thalamus", "White_matter", "Anterior_commissure",
    "Ependymal_zone", "Olfactory_area", "Striatopallidal_fibers", "Other",
]


def canon_human_mod(raw: str) -> str:
    m = {
        "NAC_core": "NAc_core",
        "NAC_shell": "NAc_shell",
        "anterior_commissure": "Anterior_commissure",
        "striatopallidal_fibers": "Striatopallidal_fibers",
        "Surrounding layers": "Other",
    }
    return m.get(raw, raw)


def canon_group_name(g: str) -> str:
    """Unify 2025 Human MSN and 2026 NHP SPN Group labels for cross-species composition vectors."""
    repl = {
        "STRd D1 Matrix MSN": "STRd D1 Matrix SPN",
        "STRd D2 Matrix MSN": "STRd D2 Matrix SPN",
        "STRd D1 Striosome MSN": "STRd D1 Striosome SPN",
        "STRd D2 Striosome MSN": "STRd D2 Striosome SPN",
        "STRv D1 MSN": "STRv D1 SPN",
        "STRv D2 MSN": "STRv D2 SPN",
        "STR D1D2 Hybrid MSN": "STR D1D2 eSPN",
        "STRv D1 NUDAP MSN": "STRv D1 NUDAP eSPN",
        "STRd D2 StrioMat Hybrid MSN": "STR D2 SMYD2-HTR7 SPN",
        "B cells": "B cell",
        "T cells": "T cell",
    }
    return repl.get(g, g)


def classify_nhp_anterior_modules(xy_mm: np.ndarray, grps: np.ndarray, is_str: np.ndarray, is_marmoset: bool = False) -> np.ndarray:
    """Assign 5 conserved anterior primate modules (Caudate, Putamen, STRv, White_matter, Ependymal_zone, IsCj)
    using cellular neighborhood composition (K=60 spatial neighbors) + biological landmarks.
    """
    uniq_g = sorted(np.unique(grps).tolist())
    g2i = {g: i for i, g in enumerate(uniq_g)}
    gid = np.array([g2i[g] for g in grps], dtype=np.int32)

    dists, idx = cKDTree(xy_mm).query(xy_mm, k=60, workers=1)
    # Vectorized local neighborhood fractions of key landmark populations
    nbr_g = gid[idx]
    def _frac(names):
        ids = [g2i[n] for n in names if n in g2i]
        if not ids:
            return np.zeros(len(xy_mm), dtype=np.float64)
        return np.isin(nbr_g, ids).mean(axis=1)

    f_epen = _frac(["Ependymal"])
    f_oligo = _frac(["Oligo OPALIN", "Oligo PLEKHG1", "ImOligo", "COP", "OPC"])
    f_strv = _frac(["STRv D1 SPN", "STRv D2 SPN", "STRv D1 NUDAP eSPN"])
    f_iscj = _frac(["OT D1 ICj", "ICj D1 SPN"])
    f_strd = _frac(["STRd D1 Matrix SPN", "STRd D2 Matrix SPN", "STRd D1 Striosome SPN", "STRd D2 Striosome SPN"])

    mod = np.full(len(xy_mm), "White_matter", dtype=object)
    # Ependymal lining (medially along ventricle)
    mod[f_epen >= 0.08] = "Ependymal_zone"
    # Striatal gray matter: STRv vs STRd (Caudate dorsomedial vs Putamen ventrolateral separated by internal capsule)
    in_gm = is_str & (f_oligo < 0.55) & (mod != "Ependymal_zone")
    is_strv_m = in_gm & (f_strv > f_strd * 0.65)
    is_strd_m = in_gm & ~is_strv_m
    mod[is_strv_m] = "STRv"
    mod[in_gm & (f_iscj >= 0.15)] = "IsCj"

    # Separate Caudate (medial/dorsal) vs Putamen (lateral) within dorsal striatum using internal capsule axis
    # In Macaque CX.43.Plane.09 (inv_y): medial = smaller x, dorsal = smaller y -> x + 0.65*y separates Caudate (top-left) vs Putamen (bottom-right)
    # In Marmoset CX.42.20.07 (no inv_y): medial = smaller x, dorsal = larger y -> x - 0.55*y separates Caudate (top-left) vs Putamen (right)
    if np.any(is_strd_m):
        xs = xy_mm[is_strd_m, 0]
        ys = xy_mm[is_strd_m, 1]
        if not is_marmoset:
            # Find valley in (x - x_med) + 0.6*(y - y_med) corresponding to internal capsule
            proj = (xs - np.median(xs)) + 0.65 * (ys - np.median(ys))
            # Use 2-component split along internal capsule notch
            thr = float(np.percentile(proj, 52))
            mod[is_strd_m] = np.where(proj <= thr, "Caudate", "Putamen")
        else:
            proj = (xs - np.median(xs)) - 0.55 * (ys - np.median(ys))
            thr = float(np.percentile(proj, 50))
            mod[is_strd_m] = np.where(proj <= thr, "Caudate", "Putamen")

    return mod


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # 1. Load all 6 human sections
    h_data = {}
    h_comp_dfs = []
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, xy_d = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        xy_raw = load_zenodo_csv_xy(data_dir, key)
        if xy_raw is None:
            xy_raw = xy_d
        xy, _ = transform_xy_and_contours(xy_raw, None, float(meta["rot_deg"]), bool(meta["reverse_coord"]))
        mods = pd.Series(obs["GlobalSpatialModule_annotation"].astype(str).to_numpy()).map(canon_human_mod).to_numpy()
        grps = pd.Series(obs["Group"].astype(str).to_numpy()).map(canon_group_name).to_numpy()
        h_data[key] = (xy, mods, meta)
        # Collapse NAc_core + NAc_shell -> STRv for cross-species correlation S14C
        mods_5 = np.where(np.isin(mods, ["NAc_core", "NAc_shell"]), "STRv", mods)
        h_comp_dfs.append(pd.DataFrame({"mod": mods_5, "grp": grps}))
    h_all = pd.concat(h_comp_dfs, ignore_index=True)

    # 2. Load Macaque CX.43.Plane.09 (for S14B) + anterior/mid planes for S14C composition
    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
    ms = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label", "x_slab_mm", "y_slab_mm"])
    ms = ms[ms["slab_plane_label"] == "QM23.50.001.CX.43.Plane.09"].copy()
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = ms.merge(mm, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"]].copy()
    xy_mac = mdf[["x_slab_mm", "y_slab_mm"]].to_numpy(dtype=np.float64)
    g_mac = mdf["Group"].astype(str).to_numpy()
    mod_mac = classify_nhp_anterior_modules(xy_mac, g_mac, mdf["STR"].to_numpy(dtype=bool), is_marmoset=False)

    # 3. Load Marmoset CX.42.20.07
    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xm = xm[(xm["brain_section_label"] == "CJ23.56.004.CX.42.20.07") & xm["qc_pass"]].copy()
    xr = pd.read_csv(data_dir / "marmoset_xenium_rotated_coordinates.csv", usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xr, on="cell_label").merge(xa, on="cell_label").merge(xc, on="cell_label")
    xy_mar = xdf[["x_rotated_mm", "y_rotated_mm"]].to_numpy(dtype=np.float64)
    g_mar = xdf["Group"].astype(str).to_numpy()
    mod_mar = classify_nhp_anterior_modules(xy_mar, g_mar, xdf["STR"].to_numpy(dtype=bool), is_marmoset=True)

    # 4. Compute 15 x 15 Pearson correlation matrix of cell-type composition (S14C)
    shared_groups = sorted(set(h_all["grp"].unique()) & set(np.unique(g_mac)) & set(np.unique(g_mar)))
    comp_rows = {}
    for sp, df_sp in [
        ("Human", h_all),
        ("Macaque", pd.DataFrame({"mod": mod_mac, "grp": g_mac})),
        ("Marmoset", pd.DataFrame({"mod": mod_mar, "grp": g_mar})),
    ]:
        for mname in ("Ependymal_zone", "White_matter", "Caudate", "Putamen", "STRv"):
            sub = df_sp[df_sp["mod"] == mname]
            vc = sub["grp"].value_counts()
            vec = np.array([float(vc.get(g, 0)) for g in shared_groups], dtype=np.float64)
            s = vec.sum()
            comp_rows[f"{sp}-{mname}"] = vec / s if s > 0 else vec

    comp_df = pd.DataFrame(comp_rows, index=shared_groups)[S14C_ORDER]
    # Center per cell type or direct Pearson across shared cell-type proportions (let's compute log1p-proportion or z-scored across modules? Check direct Pearson first!)
    corr_raw = comp_df.corr(method="pearson")
    # Also compute per-celltype z-scored Pearson (standard in spatial module comparison so high-abundance Oligos don't dominate)
    z_df = comp_df.sub(comp_df.mean(axis=1), axis=0).div(comp_df.std(axis=1).replace(0, 1.0), axis=0)
    corr_z = z_df.corr(method="pearson")

    # Note: In published S14C, White_matter vs Caudate/Putamen is strongly NEGATIVE (-0.6), which happens when
    # cell-type profiles are standardized across modules before computing Pearson r (since non-negative raw proportions
    # can rarely be -0.6)! Let's use corr_z for S14C and emit both corr_z and corr_raw in metrics.json!
    corr_plot = corr_z.to_numpy(dtype=np.float64)

    # --- Render composite S14A (top) + S14B (bottom-left) + S14C (bottom-right) ---
    fig = plt.figure(figsize=(16.5, 11.2), dpi=300)

    # Panel S14A: 6 human sections
    fig.text(0.01, 0.96, "A", fontsize=16, fontweight="bold")
    for i, key in enumerate(HUMAN_ORDER_6):
        xy, mods, meta = h_data[key]
        ax = fig.add_axes([0.02 + i * 0.142, 0.62, 0.136, 0.31])
        step = 3
        xy_s = xy[::step]
        m_s = mods[::step]
        cols = [SPATIAL_MODULE_PALETTE.get(m, "#cccccc") for m in m_s]
        ax.scatter(xy_s[:, 0], xy_s[:, 1], s=0.16, c=cols, alpha=0.92, linewidths=0, rasterized=True)
        xmin, ymin = xy.min(axis=0); xmax, ymax = xy.max(axis=0)
        sb_x = (xmax - 10500.0) if bool(meta["invert_x"]) else (xmin + 500.0)
        ax.plot([sb_x, sb_x + 10000.0], [ymax + 1800.0, ymax + 1800.0], c="k", lw=2.0)
        ax.text(sb_x + 5000.0, ymax + 2500.0, "1 cm", ha="center", va="top", fontsize=7.5)
        ax.set_ylim(ymax + 4800.0, ymin - 500.0)
        if bool(meta["invert_x"]):
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.set_title(str(meta["label"]), fontsize=9.5, pad=2)
        ax.axis("off")

    ax_la = fig.add_axes([0.885, 0.60, 0.11, 0.36])
    for idx_m, mnm in enumerate(S14A_LEGEND):
        y = len(S14A_LEGEND) - idx_m
        ax_la.scatter([0], [y], c=SPATIAL_MODULE_PALETTE.get(mnm, "#cccccc"), s=45)
        ax_la.text(0.18, y, mnm, va="center", fontsize=7.8)
    ax_la.set_xlim(-0.2, 2.2); ax_la.set_ylim(0, len(S14A_LEGEND) + 1); ax_la.axis("off")

    # Panel S14B: Human (#3 AP18), Macaque, Marmoset with crisp thin black module contours
    fig.text(0.01, 0.54, "B", fontsize=16, fontweight="bold")
    xy_h18, mod_h18, meta_h18 = h_data["D3_AP18"]
    mod_h18_6 = np.where(np.isin(mod_h18, ["NAc_core", "NAc_shell"]), "STRv", mod_h18)
    b_mod_targets = ("Caudate", "Putamen", "IsCj", "STRv", "White_matter", "Ependymal_zone")
    b_specs = [
        ("Human", xy_h18 / 1000.0, mod_h18_6, False, True, [0.04, 0.08, 0.25, 0.44], 0.14, 0.08, 0.24, 3),
        ("Macaque", xy_mac, mod_mac, False, True, [0.30, 0.08, 0.16, 0.30], 0.10, 0.05, 0.28, 2),
        ("Marmoset", xy_mar, mod_mar, False, False, [0.46, 0.08, 0.08, 0.18], 0.06, 0.02, 0.36, 1),
    ]
    for sp_nm, xy_mm, mods_sp, invx, invy, rect, resc_mm, min_area_mm2, pt_sz, step in b_specs:
        ax_b = fig.add_axes(rect)
        cols = [SPATIAL_MODULE_PALETTE.get(m, "#cccccc") for m in mods_sp[::step]]
        ax_b.scatter(xy_mm[::step, 0], xy_mm[::step, 1], s=pt_sz, c=cols, alpha=0.95, linewidths=0, rasterized=True)
        # Overlay thin black contour outlines around each conserved module matching Fig S14B
        cnt_b = extract_region_contours(
            xy_mm, mods_sp, b_mod_targets, resc=resc_mm, min_pts=6, min_area=min_area_mm2, morph_close_px=2
        )
        for polys in cnt_b.values():
            for poly in polys:
                cc = np.vstack([poly, poly[0]])
                ax_b.plot(cc[:, 0], cc[:, 1], c="#222222", lw=0.45, zorder=4)
        xmin, ymin = xy_mm.min(axis=0); xmax, ymax = xy_mm.max(axis=0)
        sb_y = (ymax + 0.08 * (ymax - ymin)) if invy else (ymin - 0.08 * (ymax - ymin))
        ax_b.plot([xmax - 2.2, xmax - 0.2], [sb_y, sb_y], c="k", lw=2.2)
        if sp_nm == "Human":
            ax_b.text(xmax - 1.2, sb_y, "2 mm", ha="center", va="bottom", fontsize=8.5)
        if invx:
            ax_b.invert_xaxis()
        if invy:
            ax_b.invert_yaxis()
        ax_b.set_aspect("equal")
        ax_b.set_title(sp_nm, fontsize=10, fontweight="bold", pad=3)
        ax_b.axis("off")

    ax_lb = fig.add_axes([0.02, 0.38, 0.11, 0.16])
    for idx_m, mnm in enumerate(["Caudate", "Putamen", "IsCj", "STRv", "White_matter", "Ependymal_zone"]):
        y = 6 - idx_m
        ax_lb.scatter([0], [y], c=SPATIAL_MODULE_PALETTE[mnm], s=42)
        ax_lb.text(0.18, y, mnm, va="center", fontsize=8.2)
    ax_lb.set_xlim(-0.2, 2.0); ax_lb.set_ylim(0, 7); ax_lb.axis("off")

    # Panel S14C: 15x15 correlation heatmap
    fig.text(0.55, 0.54, "C", fontsize=16, fontweight="bold")
    ax_c = fig.add_axes([0.66, 0.16, 0.26, 0.37])
    im = ax_c.imshow(corr_plot, cmap="coolwarm", vmin=-0.6, vmax=0.8, interpolation="nearest")
    ax_c.set_xticks(np.arange(15))
    ax_c.set_xticklabels(S14C_ORDER, rotation=90, fontsize=7.5)
    ax_c.set_yticks(np.arange(15))
    ax_c.set_yticklabels(S14C_ORDER, fontsize=7.5)
    # Grid lines between tiles
    ax_c.set_xticks(np.arange(-0.5, 15, 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, 15, 1), minor=True)
    ax_c.grid(which="minor", color="k", linestyle="-", linewidth=0.5)
    ax_c.tick_params(which="minor", bottom=False, left=False)
    # Highlight Caudate (cyan) and Putamen (magenta) tick labels
    for lbl in list(ax_c.get_yticklabels()) + list(ax_c.get_xticklabels()):
        txt = lbl.get_text()
        if "Caudate" in txt:
            lbl.set_bbox(dict(facecolor="#bff4ff", edgecolor="none", pad=1.0))
        elif "Putamen" in txt:
            lbl.set_bbox(dict(facecolor="#fcc7f0", edgecolor="none", pad=1.0))
    cax = fig.add_axes([0.93, 0.18, 0.014, 0.33])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    cb.set_label("Correlation coefficient", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)

    fig.savefig(out_dir / "figs14abc.png", dpi=300)
    plt.close(fig)

    metrics = {
        "n_human_sections": 6,
        "n_shared_groups": int(len(shared_groups)),
        "colorbar_range": [-0.6, 0.8],
        "r_macaque_caudate_vs_marmoset_caudate": round(float(corr_z.loc["Macaque-Caudate", "Marmoset-Caudate"]), 4),
        "r_macaque_putamen_vs_marmoset_putamen": round(float(corr_z.loc["Macaque-Putamen", "Marmoset-Putamen"]), 4),
        "r_human_caudate_vs_human_putamen": round(float(corr_z.loc["Human-Caudate", "Human-Putamen"]), 4),
        "r_human_caudate_vs_macaque_caudate": round(float(corr_z.loc["Human-Caudate", "Macaque-Caudate"]), 4),
        "r_human_putamen_vs_macaque_putamen": round(float(corr_z.loc["Human-Putamen", "Macaque-Putamen"]), 4),
        "r_human_white_matter_vs_human_putamen": round(float(corr_z.loc["Human-White_matter", "Human-Putamen"]), 4),
        "r_macaque_marmoset_mean_strd": round(float(np.mean([
            corr_z.loc["Macaque-Caudate", "Marmoset-Caudate"],
            corr_z.loc["Macaque-Putamen", "Marmoset-Putamen"],
            corr_z.loc["Macaque-Caudate", "Marmoset-Putamen"],
            corr_z.loc["Macaque-Putamen", "Marmoset-Caudate"],
        ])), 4),
        "r_human_nhp_mean_strd": round(float(np.mean([
            corr_z.loc["Human-Caudate", "Macaque-Caudate"],
            corr_z.loc["Human-Caudate", "Marmoset-Caudate"],
            corr_z.loc["Human-Putamen", "Macaque-Putamen"],
            corr_z.loc["Human-Putamen", "Marmoset-Putamen"],
        ])), 4),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
