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
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "umap-learn>=0.5",
#   "opencv-python-headless>=4.9",
# ]
# ///
"""Reproduce Figures S15A-B (Berackey et al., Cell 2026):
  - S15A: SPN cellular community UMAP (Donor #4 AP19 dorsal striatum, 150-um radius
          CN LGE GABA neighborhood composition), colored by Matrix/Striosome (left) and
          4 canonical dorsal SPN subtypes (right).
  - S15B: Spatial maps of Striosome (#143cdb) and Matrix (#911eb4) compartments across all
          6 human MERFISH+ sections (#3 AP18, #1 AP18, #4 AP19, #4 AP26, #3 AP34, #1 AP34).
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
    knn_leiden_umap,
    load_zenodo_contours,
    load_zenodo_csv_xy,
    read_h5_obs_and_spatial,
    save_metrics,
    transform_xy_and_contours,
)

MATRIX_COL = "#911eb4"
STRIO_COL = "#143cdb"
SPN4_COLORS = {
    "STRd D1 Matrix MSN": "#3e0aae",
    "STRd D1 Striosome MSN": "#00f3f7",
    "STRd D2 Matrix MSN": "#8e0537",
    "STRd D2 Striosome MSN": "#06b374",
}


def compute_spn_community_umap(obs: pd.DataFrame, xy: np.ndarray):
    """Build 150-um radius SPN-neighborhood composition matrix (CN LGE GABA neighbors, L1 normalized)
    on dorsal striatum (Matrix + Striosome) cells and embed via deterministic UMAP.
    """
    ref_mask = (obs["Class"].astype(str) == "CN LGE GABA").to_numpy()
    qry_mask = obs["MatrixStriosome_annotation"].astype(str).isin(["Matrix", "Striosome"]).to_numpy()

    ref_xy = xy[ref_mask]
    qry_xy = xy[qry_mask]
    ref_grp = obs["Group"].astype(str).to_numpy()[ref_mask]
    uniq_grps = sorted(np.unique(ref_grp).tolist())
    g2i = {g: i for i, g in enumerate(uniq_grps)}
    ref_gid = np.array([g2i[g] for g in ref_grp], dtype=np.int32)

    n_q = len(qry_xy)
    n_g = len(uniq_grps)

    # Deterministic subsample (up to 60,000 cells) for crisp, fast UMAP while preserving exact topology
    rng = np.random.default_rng(0)
    if n_q > 60000:
        keep_idx = np.sort(rng.choice(n_q, size=60000, replace=False))
    else:
        keep_idx = np.arange(n_q)

    tree = cKDTree(ref_xy)
    nbr_lists = tree.query_ball_point(qry_xy[keep_idx], r=150.0, workers=1)
    comp = np.zeros((len(keep_idx), n_g), dtype=np.float64)
    empty_rows = []
    for i_row, nl in enumerate(nbr_lists):
        if nl:
            cnt = np.bincount(ref_gid[nl], minlength=n_g).astype(np.float64)
            comp[i_row] = cnt / cnt.sum()
        else:
            empty_rows.append(i_row)
    if empty_rows:
        _, nn_idx = tree.query(qry_xy[keep_idx[empty_rows]], k=10, workers=1)
        for pos, i_row in enumerate(empty_rows):
            cnt = np.bincount(ref_gid[nn_idx[pos]], minlength=n_g).astype(np.float64)
            comp[i_row] = cnt / cnt.sum()

    cl_int, umap_xy = knn_leiden_umap(
        comp,
        n_neighbors=50,
        resolution=0.05,
        compute_umap=True,
        min_dist=0.1,
        random_state=0,
    )
    res_df = pd.DataFrame({
        "umap1": umap_xy[:, 0],
        "umap2": umap_xy[:, 1],
        "compartment": obs["MatrixStriosome_annotation"].astype(str).to_numpy()[qry_mask][keep_idx],
        "Group": obs["Group"].astype(str).to_numpy()[qry_mask][keep_idx],
        "leiden": cl_int.astype(str),
    })
    return res_df, int(n_q)


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # Load all 6 sections
    sec_data = {}
    sec_metrics = {}
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, xy_d = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        xy_raw = load_zenodo_csv_xy(data_dir, key)
        if xy_raw is None:
            xy_raw = xy_d
        cnt_raw = load_zenodo_contours(data_dir, key)
        xy, cnt = transform_xy_and_contours(xy_raw, cnt_raw, float(meta["rot_deg"]), bool(meta["reverse_coord"]))
        sec_data[key] = (obs, xy, cnt, meta)

        ms = obs["MatrixStriosome_annotation"].astype(str)
        n_mat = int((ms == "Matrix").sum())
        n_str = int((ms == "Striosome").sum())
        sec_metrics[key] = {
            "label": str(meta["label"]),
            "n_total": int(len(obs)),
            "n_matrix": n_mat,
            "n_striosome": n_str,
            "striosome_frac_of_strd": round(n_str / max(1, n_mat + n_str), 4),
        }

    # Panel A: SPN community UMAP on #4 AP19
    obs19, xy19, _, _ = sec_data["D4_AP19"]
    df_umap, n_strd_19 = compute_spn_community_umap(obs19, xy19)

    # Render composite S15A (top) + S15B (bottom)
    fig = plt.figure(figsize=(16.0, 9.2), dpi=300)

    # S15A left: Matrix vs Striosome
    u = df_umap[["umap1", "umap2"]].to_numpy()
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(u))
    comp_arr = df_umap["compartment"].astype(str).to_numpy()
    grp_arr = df_umap["Group"].astype(str).to_numpy()

    ax_a1 = fig.add_axes([0.14, 0.54, 0.30, 0.36])
    c_comp = np.where(comp_arr == "Striosome", STRIO_COL, MATRIX_COL)
    ax_a1.scatter(u[perm, 0], u[perm, 1], c=c_comp[perm], s=0.35, alpha=0.65, linewidths=0, rasterized=True)
    ax_a1.set_title("Striosome/Matrix module clustering", fontsize=11.5, pad=18)
    ax_a1.scatter([], [], c=MATRIX_COL, s=45, label="Matrix")
    ax_a1.scatter([], [], c=STRIO_COL, s=45, label="Striosome")
    ax_a1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.06), fontsize=9.5, handletextpad=0.3)
    ax_a1.axis("off")

    # S15A right: D1/D2 SPN distribution
    ax_a2 = fig.add_axes([0.49, 0.54, 0.30, 0.36])
    spn4_mask = np.isin(grp_arr, list(SPN4_COLORS.keys()))
    u_spn = u[spn4_mask]
    g_spn = grp_arr[spn4_mask]
    p2 = rng.permutation(len(u_spn))
    c_spn = np.array([SPN4_COLORS[g] for g in g_spn])
    ax_a2.scatter(u_spn[p2, 0], u_spn[p2, 1], c=c_spn[p2], s=1.35, alpha=0.85, linewidths=0, rasterized=True)
    ax_a2.set_title("D1/D2 SPN Distribution", fontsize=11.5, pad=18)
    for k, col in SPN4_COLORS.items():
        ax_a2.scatter([], [], c=col, s=45, label=k.replace(" MSN", " SPN"))
    ax_a2.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.06), fontsize=8.8, handletextpad=0.3)
    ax_a2.axis("off")
    fig.text(0.02, 0.94, "A", fontsize=16, fontweight="bold")

    # S15B: 6 human sections side by side
    fig.text(0.02, 0.46, "B", fontsize=16, fontweight="bold")
    fig.text(0.50, 0.465, "Striosome/Matrix modules", ha="center", fontsize=12.5, fontweight="bold")
    # Legend for B
    ax_leg = fig.add_axes([0.05, 0.42, 0.12, 0.06])
    ax_leg.scatter([0], [1], c=MATRIX_COL, s=55)
    ax_leg.text(0.15, 1, "Matrix", va="center", fontsize=9.5)
    ax_leg.scatter([0], [0], c=STRIO_COL, s=55)
    ax_leg.text(0.15, 0, "Striosome", va="center", fontsize=9.5)
    ax_leg.set_xlim(-0.2, 1.5); ax_leg.set_ylim(-0.6, 1.6); ax_leg.axis("off")

    for i, key in enumerate(HUMAN_ORDER_6):
        obs, xy, cnt, meta = sec_data[key]
        ax = fig.add_axes([0.02 + i * 0.161, 0.04, 0.155, 0.38])
        step = 5
        ax.scatter(xy[::step, 0], xy[::step, 1], s=0.04, c="#e5e5e5", linewidths=0, rasterized=True)
        ms = obs["MatrixStriosome_annotation"].astype(str).to_numpy()
        m_mat = ms == "Matrix"
        m_str = ms == "Striosome"
        ax.scatter(xy[m_mat][::2, 0], xy[m_mat][::2, 1], s=0.06, c=MATRIX_COL, linewidths=0, rasterized=True)
        ax.scatter(xy[m_str][::2, 0], xy[m_str][::2, 1], s=0.06, c=STRIO_COL, linewidths=0, rasterized=True)
        if cnt:
            for lbl in ("Caudate", "Putamen", "NAC_shell", "NAC_core", "Gpi", "Gpe", "Internal_Capsule", "BNST", "Thalamus"):
                if lbl in cnt:
                    arrs = cnt[lbl] if isinstance(cnt[lbl], list) else [cnt[lbl]]
                    for a in arrs:
                        a = np.asarray(a, dtype=np.float64)
                        ax.plot(a[:, 0], a[:, 1], c="#444444", lw=0.3)
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        sb_x = (xmax - 10500.0) if bool(meta["invert_x"]) else (xmin + 500.0)
        ax.plot([sb_x, sb_x + 10000.0], [ymax + 2000.0, ymax + 2000.0], c="k", lw=2.0)
        if i == 0:
            ax.text(sb_x + 5000.0, ymax + 1100.0, "1 cm", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(ymax + 2800.0, ymin - 500.0)
        if bool(meta["invert_x"]):
            ax.invert_xaxis()
        ax.set_aspect("equal")
        ax.set_title(str(meta["label"]), fontsize=10, pad=2)
        ax.axis("off")

    fig.savefig(out_dir / "figs15ab.png", dpi=300)
    plt.close(fig)

    # Check purity of Striosome/Matrix separation in UMAP community clustering
    d1_str_in_str = float(((obs19["Group"] == "STRd D1 Striosome MSN") & (obs19["MatrixStriosome_annotation"] == "Striosome")).sum() / max(1, (obs19["Group"] == "STRd D1 Striosome MSN").sum()))
    d1_mat_in_mat = float(((obs19["Group"] == "STRd D1 Matrix MSN") & (obs19["MatrixStriosome_annotation"] == "Matrix")).sum() / max(1, (obs19["Group"] == "STRd D1 Matrix MSN").sum()))
    metrics = {
        "n_sections": 6,
        "ap19_strd_cells_total": n_strd_19,
        "ap19_umap_cells_plotted": int(len(df_umap)),
        "ap19_d1_striosome_in_striosome_frac": round(d1_str_in_str, 4),
        "ap19_d1_matrix_in_matrix_frac": round(d1_mat_in_mat, 4),
        "sections": sec_metrics,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
