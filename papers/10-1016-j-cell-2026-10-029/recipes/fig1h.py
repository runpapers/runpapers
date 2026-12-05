# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "shapely>=2.0",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 1H: Inhomogeneous pair correlation function g_inhom(r) across SPN subtypes."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import CLUSTERED_SPN_COLORS, get_data_dir, get_out_dir, save_metrics, setup_pub_style


SPN_SIGMAS: dict[str, float] = {
    "STR D1 Matrix SPN": 500.0,
    "STR D2 Matrix SPN": 500.0,
    "STRd D1 Striosome SPN": 570.0,
    "STRd D2 Striosome SPN": 720.0,
    "STR D1D2 eSPN": 500.0,
    "STR D2 SMYD2-HTR7 SPN": 500.0,
    "STRv D1 NUDAP eSPN": 500.0,
    "D1 KCNJ6": 500.0,
}

CLUSTERED_LABELS = [
    ("STRd D1 Striosome SPN", "D1 Striosome"),
    ("STRd D2 Striosome SPN", "D2 Striosome"),
    ("STRv D1 NUDAP eSPN", "D1 NUDAP"),
    ("D1 KCNJ6", "D1 KCNJ6"),
]
DIFFUSE_TYPES = [
    "STR D1 Matrix SPN",
    "STR D2 Matrix SPN",
    "STR D1D2 eSPN",
    "STR D2 SMYD2-HTR7 SPN",
]


def first_crossing_one(r_grid: np.ndarray, g: np.ndarray, r_start: float = 30.0) -> float:
    idx_v = np.where(r_grid >= r_start)[0]
    for k in range(len(idx_v) - 1):
        i0, i1 = idx_v[k], idx_v[k + 1]
        if np.isfinite(g[i0]) and np.isfinite(g[i1]) and g[i0] >= 1.0 and g[i1] < 1.0:
            return float(r_grid[i0] + (g[i0] - 1.0) / (g[i0] - g[i1]) * (r_grid[i1] - r_grid[i0]))
    return float("nan")


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig1h")

    df = pd.read_csv(
        data_dir / "Human_Slidetags_cell_metadata_all_cells.csv.gz",
        usecols=[
            "donor", "Passed_Doublet_Removal", "Spatially_Placed",
            "celltype", "x_position", "y_position",
        ],
        low_memory=False,
    )
    spn_types = list(SPN_SIGMAS.keys())
    spn_dr = df[
        df["Passed_Doublet_Removal"].astype(bool)
        & df["Spatially_Placed"].astype(bool)
        & df["celltype"].isin(spn_types)
        & (df["donor"] != "s20")
    ].copy()

    n_donors = int(spn_dr["donor"].nunique())
    r_grid = np.arange(0.0, 561.0, 10.0)
    curves: dict[str, list[np.ndarray]] = {ct: [] for ct in spn_types}
    n_in_hull = 0

    for donor, grp in spn_dr.groupby("donor"):
        pts_all = grp[["x_position", "y_position"]].to_numpy(float)
        W = MultiPoint(pts_all).convex_hull.buffer(-50.0)
        W_area = float(W.area)
        perim = float(W.length)
        in_W = shapely.contains_xy(W, pts_all[:, 0], pts_all[:, 1])
        sub = grp[in_W]
        n_in_hull += int(len(sub))

        minx, miny, maxx, maxy = W.bounds
        nx, ny = 128, 128
        dx, dy = (maxx - minx) / nx, (maxy - miny) / ny
        pix_area = dx * dy
        gx = minx + (np.arange(nx) + 0.5) * dx
        gy = miny + (np.arange(ny) + 0.5) * dy
        XX, YY = np.meshgrid(gx, gy)
        W_mask = shapely.contains_xy(W, XX, YY).astype(float)

        for ct in spn_types:
            csub = sub[sub["celltype"] == ct]
            n = len(csub)
            if n < 30:
                continue
            xy = csub[["x_position", "y_position"]].to_numpy(float)
            sig = SPN_SIGMAS[ct]

            # 128x128 edge-corrected Gaussian intensity (spatstat::density.ppp equivalent)
            ix = np.clip(((xy[:, 0] - minx) / dx).astype(int), 0, nx - 1)
            iy = np.clip(((xy[:, 1] - miny) / dy).astype(int), 0, ny - 1)
            cnt_grid = np.zeros((ny, nx), dtype=float)
            np.add.at(cnt_grid, (iy, ix), 1.0)
            num = gaussian_filter(cnt_grid, sigma=(sig / dy, sig / dx), mode="constant", cval=0.0) / pix_area
            den = gaussian_filter(W_mask, sigma=(sig / dy, sig / dx), mode="constant", cval=0.0)
            lam_img = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
            lam = np.maximum(lam_img[iy, ix], 1e-12)
            c_renorm = float(np.sum(1.0 / lam) / W_area)

            # Exact Stoyan half-width h = 0.15 / sqrt(n / W_area) with reflection at r=0
            h_half = 0.15 / np.sqrt(n / W_area)
            tree_x = cKDTree(xy)
            pairs = tree_x.query_pairs(r=560.0 + h_half + 10.0, output_type="ndarray")
            if len(pairs) == 0:
                continue
            i_idx, j_idx = pairs[:, 0], pairs[:, 1]
            dvec = xy[i_idx] - xy[j_idx]
            dist = np.hypot(dvec[:, 0], dvec[:, 1])
            pos = dist > 1e-6
            i_idx, j_idx, dist = i_idx[pos], j_idx[pos], dist[pos]
            if len(dist) == 0:
                continue
            edge_corr = np.maximum(1.0 - (perim * dist) / (np.pi * W_area), 0.2)
            w0 = 2.0 / (lam[i_idx] * lam[j_idx] * W_area * edge_corr)

            g_r = np.full(len(r_grid), np.nan)
            for ri, rv in enumerate(r_grid):
                if rv < 25.0:
                    continue
                m1 = np.abs(dist - rv) < h_half
                m2 = np.abs(-dist - rv) < h_half
                s_val = 0.0
                if np.any(m1):
                    u1 = (dist[m1] - rv) / h_half
                    k1 = 0.75 * (1.0 - u1 * u1) / h_half
                    s_val += float(np.sum(w0[m1] * k1))
                if np.any(m2):
                    u2 = (-dist[m2] - rv) / h_half
                    k2 = 0.75 * (1.0 - u2 * u2) / h_half
                    s_val += float(np.sum(w0[m2] * k2))
                g_r[ri] = (s_val / (2.0 * np.pi * rv)) / c_renorm
            curves[ct].append(g_r)

    mean_curves = {}
    for ct in spn_types:
        arr = np.vstack(curves[ct])
        mc = np.full(len(r_grid), np.nan)
        valid_r = r_grid >= 25.0
        mc[valid_r] = np.nanmean(arr[:, valid_r], axis=0)
        mean_curves[ct] = mc
    radii = {ct: first_crossing_one(r_grid, mean_curves[ct]) for ct in spn_types}

    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=250)
    mask_plot = (r_grid >= 30.0) & (r_grid <= 550.0)
    rp = r_grid[mask_plot]

    ax.axhline(1.0, color="#9A9A9A", ls="--", lw=1.0, zorder=1)
    for ct in DIFFUSE_TYPES:
        ax.plot(rp, mean_curves[ct][mask_plot], color="#BDBDBD", lw=1.1, zorder=2)

    for ct, label in CLUSTERED_LABELS:
        ax.plot(
            rp, mean_curves[ct][mask_plot],
            color=CLUSTERED_SPN_COLORS[ct], lw=1.6, label=label, zorder=4,
        )

    # Callout arrows pointing at each computed g_inhom(r)=1 intercept
    callouts = [
        ("STRv D1 NUDAP eSPN", (125, 2.55)),
        ("D1 KCNJ6", (220, 2.20)),
        ("STRd D1 Striosome SPN", (325, 2.15)),
        ("STRd D2 Striosome SPN", (460, 2.85)),
    ]
    for ct, (tx, ty) in callouts:
        r_int = radii[ct]
        if np.isfinite(r_int):
            ax.annotate(
                f"{round(r_int)} μm",
                xy=(r_int, 1.0),
                xytext=(tx, ty),
                ha="center",
                va="bottom",
                fontsize=9.5,
                arrowprops=dict(arrowstyle="-|>", color="#222222", lw=0.75, mutation_scale=7),
                zorder=6,
            )

    ax.set_xlim(15, 560)
    ax.set_ylim(0.25, 5.1)
    ax.set_xticks([100, 200, 300, 400, 500])
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Radius r (μm)", fontsize=11)
    ax.set_ylabel(r"$g_{\mathrm{inhom}}(r)$", fontsize=11)
    ax.legend(
        loc="upper right", frameon=False, fontsize=9.5,
        handlelength=1.6, labelspacing=0.35,
    )
    ax.text(-0.14, 1.04, "H", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.16)
    fig.savefig(out_dir / "fig1h.png", dpi=250)
    plt.close(fig)

    r_nudap = radii["STRv D1 NUDAP eSPN"]
    r_kcnj6 = radii["D1 KCNJ6"]
    r_d1s = radii["STRd D1 Striosome SPN"]
    r_d2s = radii["STRd D2 Striosome SPN"]

    save_metrics(
        out_dir,
        {
            "n_donors_analyzed": n_donors,
            "n_spn_cells_raw_excl_s20": int(len(spn_dr)),
            "n_spn_cells_analyzed": n_in_hull,
            "radius_d1_nudap_um": round(r_nudap, 2),
            "radius_d1_kcnj6_um": round(r_kcnj6, 2),
            "radius_d1_striosome_um": round(r_d1s, 2),
            "radius_d2_striosome_um": round(r_d2s, 2),
            "radius_ordering_preserved": bool(r_nudap < r_kcnj6 < r_d1s < r_d2s),
            "n_donors_per_type": {ct: len(curves[ct]) for ct in spn_types},
            "g_at_30_um": {ct: round(float(mean_curves[ct][3]), 3) for ct in spn_types},
            "g_at_500_um": {ct: round(float(mean_curves[ct][50]), 3) for ct in spn_types},
        },
    )


if __name__ == "__main__":
    main()
