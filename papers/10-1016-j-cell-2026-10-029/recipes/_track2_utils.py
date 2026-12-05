# SPDX-License-Identifier: MIT
"""Shared helpers for Track 2 HPC human Slide-tags recipes (Figures 1CD, 3A-M, 4D)."""

from __future__ import annotations

from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde
from sklearn.neighbors import NearestNeighbors

from _human_utils import align_donor_d1_axes

DCVP_ORDER = ["D", "C", "V", "P"]
DCVP_COLORS = {
    "D": "#F8766D",  # coral red
    "C": "#7CAE00",  # olive green
    "V": "#00BFC4",  # cyan
    "P": "#C77CFF",  # purple
}


def get_d1_ref_axes_by_donor(
    d1_obs: pd.DataFrame,
) -> tuple[dict[str, dict], float, np.ndarray]:
    """Compute per-donor D1-Matrix (origin, u_dv, u_cp, rms_scale) and donor s5 tilt/hull."""
    sp = d1_obs["Spatially_Placed"].astype(bool).to_numpy()
    obs_sp = d1_obs[sp].copy()
    obs_sp["z"] = obs_sp["D1_Matrix_Zone"].astype(int)

    donor_frames: dict[str, dict] = {}
    s5_tilt_rad = float(np.radians(60.0))
    s5_hull_pts = np.zeros((0, 2))

    for donor, grp in obs_sp.groupby("donor", observed=False):
        xy = grp[["x_position", "y_position"]].to_numpy(float)
        z = grp["z"].to_numpy()
        keep, _, _, _, L = align_donor_d1_axes(xy, z)
        xy_k = xy[keep]
        z_k = z[keep]
        cents = {zv: xy_k[z_k == zv].mean(axis=0) for zv in range(1, 7)}
        v = cents[4] - cents[1]
        u_dv = v / float(np.linalg.norm(v))
        u_cp = np.array([-u_dv[1], u_dv[0]])
        if np.dot(cents[2] - cents[1], u_cp) < 0:
            u_cp = -u_cp
        origin = xy_k.mean(axis=0)
        scale = max(float(np.sqrt(np.mean(np.sum((xy_k - origin) ** 2, axis=1)))) * 2.0, 1e-6)
        donor_frames[str(donor)] = {
            "origin": origin,
            "u_dv": u_dv,
            "u_cp": u_cp,
            "scale": scale,
            "L": L,
        }
        if str(donor) == "s5":
            s5_tilt_rad = float(np.arctan2(cents[1][1] - cents[4][1], cents[1][0] - cents[4][0]))
            s5_pts_n = (xy_k - origin) / scale
            hull = ConvexHull(s5_pts_n)
            hv = np.append(hull.vertices, hull.vertices[0])
            s5_hull_pts = s5_pts_n[hv]

    return donor_frames, s5_tilt_rad, s5_hull_pts


def project_centroids_to_s5_frame(
    meta: pd.DataFrame,
    zone_labels: np.ndarray,
    donor_frames: dict[str, dict],
    tilt_rad: float,
    valid_zones: list[str] = DCVP_ORDER,
) -> pd.DataFrame:
    """Compute per-donor zone centroids projected into the D1-Matrix CCF tilted to s5's D-V angle."""
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    sp = meta["Spatially_Placed"].astype(bool).to_numpy()
    rows = []
    for donor, frame in donor_frames.items():
        dm = sp & (meta["donor"].astype(str).to_numpy() == donor)
        if not np.any(dm):
            continue
        xy = meta.loc[dm, ["x_position", "y_position"]].to_numpy(float)
        zl = zone_labels[dm]
        org, u_dv, u_cp, scale = frame["origin"], frame["u_dv"], frame["u_cp"], frame["scale"]
        for zv in valid_zones:
            zm = zl == zv
            if int(zm.sum()) < 3:
                continue
            c = xy[zm].mean(axis=0)
            dv_c = float(np.dot(c - org, u_dv) / scale)
            cp_c = float(np.dot(c - org, u_cp) / scale)
            xp = (-dv_c) * cos_t - cp_c * sin_t
            yp = (-dv_c) * sin_t + cp_c * cos_t
            rows.append({"donor": donor, "zone": zv, "xp": xp, "yp": yp, "dv": dv_c, "cp": cp_c})
    return pd.DataFrame(rows)


def _build_seurat_snn(emb: np.ndarray, k: int = 20, prune: float = 1.0 / 15.0) -> nx.Graph:
    """Exact Seurat v5 FindNeighbors SNN graph: Jaccard = shared / (2k - shared) >= prune."""
    n = len(emb)
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=4).fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = idx.ravel().astype(np.int32)
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    snn = (adj @ adj.T).tocoo()
    mask = snn.row < snn.col
    r, c, sh = snn.row[mask], snn.col[mask], snn.data[mask]
    jacc = sh / (2.0 * k - sh)
    keep = jacc >= prune
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_weighted_edges_from(
        zip(r[keep].tolist(), c[keep].tolist(), jacc[keep].astype(np.float64).tolist())
    )
    return G


def cluster_4zones_unsupervised(
    harmony: np.ndarray,
    umap: np.ndarray,
    spatial_nn_zone: pd.Series,
    use_n_pcs: int = 30,
    filter_nonspatial: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised 4-zone partition (D, C, V, P) via exact Seurat v5 SNN-Louvain on Harmony.

    Clustering uses ONLY stored Harmony embeddings (zero spatial leakage into cluster geometry):
    - When ``filter_nonspatial=False`` (GM Astrocytes): Seurat SNN (k=20, Jaccard >= 1/15 on
      Harmony 1:30) + Louvain (resolution=0.25) with <50-cell singletons merged to nearest
      Harmony centroid (Seurat group.singletons=TRUE), mapped 1-to-1 to {D, C, V, P} via
      Hungarian assignment on ``Spatial_NN_Zone``.
    - When ``filter_nonspatial=True`` (D1/D2 Striosome and D1D2 eSPN): Seurat SNN (k=20,
      Jaccard >= 1/15 on Harmony 1:30) + Louvain (resolution=0.50); clusters with <50 cells or
      peak zone enrichment < 1.50 are excluded as non-spatial, and spatially enriched clusters
      are merged into their peak anatomical domain {D: Z1, C: Z2/3, V: Z4, P: Z5/6}.
    Returns ``(zone_labels_all_cells, keep_mask)`` where excluded cells have label ``"NonSpatial"``.
    """
    n = len(harmony)
    n_dims = min(30, harmony.shape[1])
    H = np.asarray(harmony[:, :n_dims], dtype=np.float32)
    zn = spatial_nn_zone.astype(str).to_numpy()
    valid_z = np.isin(zn, ["1", "2", "3", "4", "5", "6"])
    z_bg = np.array([max(float(np.mean(zn[valid_z] == str(z))), 1e-4) for z in range(1, 7)])

    G = _build_seurat_snn(H, k=20, prune=1.0 / 15.0)
    if filter_nonspatial:
        comms = sorted(
            nx.community.louvain_communities(G, weight="weight", resolution=0.50, seed=seed),
            key=len,
            reverse=True,
        )
        out = np.full(n, "NonSpatial", dtype=object)
        keep_mask = np.zeros(n, dtype=bool)
        for nodes in comms:
            idx = list(nodes)
            if len(idx) < 50:
                continue
            cm = np.zeros(n, dtype=bool)
            cm[idx] = True
            cm_v = cm & valid_z
            if int(cm_v.sum()) < 20:
                continue
            z_enr = [float(np.mean(zn[cm_v] == str(z))) / z_bg[z - 1] for z in range(1, 7)]
            if max(z_enr) < 1.50:
                continue
            dom_scores = [z_enr[0], max(z_enr[1], z_enr[2]), z_enr[3], max(z_enr[4], z_enr[5])]
            dom = DCVP_ORDER[int(np.argmax(dom_scores))]
            out[idx] = dom
            keep_mask[idx] = True
        return out, keep_mask

    keep_mask = np.ones(n, dtype=bool)
    comms = sorted(
        nx.community.louvain_communities(G, weight="weight", resolution=0.25, seed=seed),
        key=len,
        reverse=True,
    )
    major = [c for c in comms if len(c) >= 50]
    raw_lbl = np.full(n, -1, dtype=np.int32)
    centroids = []
    for ci, nodes in enumerate(major):
        n_idx = list(nodes)
        raw_lbl[n_idx] = ci
        centroids.append(H[n_idx].mean(axis=0))
    centroids_arr = np.vstack(centroids)
    minor_idx = np.where(raw_lbl < 0)[0]
    if len(minor_idx) > 0:
        d2 = np.sum((H[minor_idx, None, :] - centroids_arr[None, :, :]) ** 2, axis=2)
        raw_lbl[minor_idx] = np.argmin(d2, axis=1)

    top4 = list(range(min(4, len(major))))
    target_sets = [{"1"}, {"2", "3"}, {"4"}, {"5", "6"}]
    score_mat = np.zeros((len(top4), 4), dtype=np.float64)
    for ci_idx, cid in enumerate(top4):
        cm = (raw_lbl == cid) & valid_z
        tot = max(int(cm.sum()), 1)
        for ti, tset in enumerate(target_sets):
            score_mat[ci_idx, ti] = float(np.isin(zn[cm], list(tset)).sum()) / tot
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    cid_to_name = {int(top4[r]): DCVP_ORDER[int(c)] for r, c in zip(row_ind, col_ind)}

    out = np.array([cid_to_name.get(int(c), "Other") for c in raw_lbl], dtype=object)
    return out, keep_mask


def compute_hdr50_mask(
    xy: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    bw_scale: float = 0.9,
) -> np.ndarray | None:
    """Compute 50%-probability-mass HDR boolean mask on grid (gx, gy) via 0.9*Scott 2D KDE."""
    if len(xy) < 10:
        return None
    try:
        kde = gaussian_kde(xy.T, bw_method="scott")
        kde.set_bandwidth(kde.factor * bw_scale)
        pts = np.vstack([gx.ravel(), gy.ravel()])
        dens = kde(pts).reshape(gx.shape)
    except Exception:
        return None
    flat = dens.ravel()
    tot = float(flat.sum())
    if tot <= 0:
        return None
    order = np.argsort(-flat)
    csum = np.cumsum(flat[order]) / tot
    k_cut = int(np.searchsorted(csum, 0.50))
    thr = float(flat[order[min(k_cut, len(flat) - 1)]])
    return dens >= thr


def compute_contour_overlap_matrix(
    d1_obs: pd.DataFrame,
    pop_meta: pd.DataFrame,
    pop_zones: np.ndarray,
    pop_zone_order: list[str],
    grid_n: int = 80,
    normalize_by: str = "pop_zone",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute per-donor 50%-HDR overlap between pop_zones and D1 Matrix Zones 1..6.

    ``normalize_by="pop_zone"`` computes ``|pop_HDR & D1_HDR| / |pop_HDR|`` (Fig 3C: D1 overlap of D2).
    ``normalize_by="d1_zone"`` computes ``|pop_HDR & D1_HDR| / |D1_HDR|`` (Fig 3F, 3H: coverage of each
    D1 Matrix Zone Contour by each Striosome/eSPN cluster).
    """
    d1_sp = d1_obs[d1_obs["Spatially_Placed"].astype(bool)].copy()
    d1_sp["z"] = d1_sp["D1_Matrix_Zone"].astype(int)
    p_sp = pop_meta["Spatially_Placed"].astype(bool).to_numpy()
    donors = sorted(d1_sp["donor"].astype(str).unique())

    per_donor: dict[str, np.ndarray] = {}
    stack = []
    for donor in donors:
        d1_d = d1_sp[d1_sp["donor"].astype(str) == donor]
        pm = p_sp & (pop_meta["donor"].astype(str).to_numpy() == donor)
        if len(d1_d) < 60 or int(pm.sum()) < 20:
            continue
        xy1 = d1_d[["x_position", "y_position"]].to_numpy(float)
        z1 = d1_d["z"].to_numpy()
        xyp = pop_meta.loc[pm, ["x_position", "y_position"]].to_numpy(float)
        zp = pop_zones[pm]

        all_xy = np.vstack([xy1, xyp])
        xmin, ymin = np.percentile(all_xy, 0.5, axis=0)
        xmax, ymax = np.percentile(all_xy, 99.5, axis=0)
        pad_x = 0.08 * (xmax - xmin)
        pad_y = 0.08 * (ymax - ymin)
        xs = np.linspace(xmin - pad_x, xmax + pad_x, grid_n)
        ys = np.linspace(ymin - pad_y, ymax + pad_y, grid_n)
        gx, gy = np.meshgrid(xs, ys)

        d1_masks = {}
        for z in range(1, 7):
            d1_masks[z] = compute_hdr50_mask(xy1[z1 == z], gx, gy)

        mat = np.full((len(pop_zone_order), 6), np.nan, dtype=np.float64)
        for ri, rz in enumerate(pop_zone_order):
            pmask = compute_hdr50_mask(xyp[zp == rz], gx, gy)
            if pmask is None or int(pmask.sum()) == 0:
                continue
            for z in range(1, 7):
                m1 = d1_masks[z]
                if m1 is not None and int(m1.sum()) > 0:
                    denom = float(pmask.sum()) if normalize_by == "pop_zone" else float(m1.sum())
                    mat[ri, z - 1] = 100.0 * float(np.sum(pmask & m1)) / denom
        per_donor[donor] = mat
        stack.append(mat)

    arr = np.stack(stack, axis=0)
    mean_mat = np.nanmean(arr, axis=0)
    return mean_mat, per_donor


def draw_s5_contour_and_axes(ax, s5_hull_pts: np.ndarray, tilt_rad: float, arm: float = 0.78) -> None:
    """Draw donor s5 subtle grey contour + dashed D-V (~60 deg) and C-P (~150 deg) arrows."""
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    ax.annotate("", xy=(arm * cos_t, arm * sin_t), xytext=(-arm * cos_t, -arm * sin_t),
                arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.2, mutation_scale=9))
    ax.annotate("", xy=(-arm * sin_t, arm * cos_t), xytext=(arm * sin_t, -arm * cos_t),
                arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.2, mutation_scale=9))
    if len(s5_hull_pts) > 2:
        ax.plot(s5_hull_pts[:, 0], s5_hull_pts[:, 1], color="#CCCCCC", lw=1.2, zorder=1)
    ax.set_xlim(-0.88, 0.88)
    ax.set_ylim(-0.92, 0.98)
    ax.set_aspect("equal")
    ax.axis("off")


def orient_umap_2d(
    umap: np.ndarray,
    labels: np.ndarray,
    pos_right: str | int,
    pos_top: str | int,
) -> np.ndarray:
    """Flip UMAP x/y signs deterministically so pos_right has larger x and pos_top has larger y."""
    u = np.asarray(umap[:, :2], dtype=np.float64).copy()
    mr = labels == pos_right
    mt = labels == pos_top
    if np.any(mr):
        if float(u[mr, 0].mean()) < float(u[:, 0].mean()):
            u[:, 0] = -u[:, 0]
    if np.any(mt):
        if float(u[mt, 1].mean()) < float(u[:, 1].mean()):
            u[:, 1] = -u[:, 1]
    return u


def extract_gene_lognorm_from_qs(
    sd,
    genes: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Extract (n_cells x len(found_genes)) dense log1p(CP10k) matrix from SeuratData."""
    g2i = {g: i for i, g in enumerate(sd.features)}
    found = [g for g in genes if g in g2i]
    g_idx = np.array([g2i[g] for g in found], dtype=np.int64)
    if sd.data is not None:
        mat = sd.data.tocsr()[g_idx, :].T.toarray().astype(np.float32)
    else:
        cnt = sd.counts.tocsc()
        col_sums = np.asarray(cnt.sum(axis=0)).ravel().astype(np.float64)
        sub = cnt.tocsr()[g_idx, :].T.toarray().astype(np.float64)
        mat = np.log1p(sub * (1e4 / np.maximum(col_sums[:, None], 1.0))).astype(np.float32)
    return mat, found
