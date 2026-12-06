# SPDX-License-Identifier: MIT
"""Shared helpers for Track 2 HPC human Slide-tags recipes (Figures 1CD, 3A-M, 4D)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import gaussian_kde
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from _human_utils import align_donor_d1_axes

DCVP_ORDER = ["D", "C", "V", "P"]
DCVP_COLORS = {
    "D": "#F8766D",  # coral red
    "C": "#7CAE00",  # olive green
    "V": "#00BFC4",  # cyan
    "P": "#C77CFF",  # purple
}


def filter_spatial_outliers_knn(
    xy: np.ndarray,
    k_nn: int = 10,
    sd_thresh: float = 3.0,
) -> np.ndarray:
    """STAR Methods spatial outlier mask: retain cells with k=10 median NN dist <= mean + 3 SD."""
    if len(xy) <= k_nn + 2:
        return np.ones(len(xy), dtype=bool)
    tree = cKDTree(xy)
    dists, _ = tree.query(xy, k=min(k_nn + 1, len(xy)))
    med_d = np.median(dists[:, 1:], axis=1)
    sd_d = float(med_d.std(ddof=1))
    if sd_d <= 1e-12:
        return np.ones(len(xy), dtype=bool)
    return med_d <= (float(med_d.mean()) + sd_thresh * sd_d)


def get_d1_ref_axes_by_donor(
    d1_obs: pd.DataFrame,
) -> tuple[dict[str, dict], float, np.ndarray]:
    """Compute per-donor D1-Matrix (origin, u_dv, u_cp, L=||c4-c1||) and L-normalized s5 hull."""
    sp_mask = d1_obs["Spatially_Placed"].astype(bool).to_numpy()
    obs_sp = d1_obs[sp_mask].copy()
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
        L_val = max(float(np.linalg.norm(v)), 1e-6)
        u_dv = v / L_val
        u_cp = np.array([-u_dv[1], u_dv[0]])
        if np.dot(cents[2] - cents[1], u_cp) < 0:
            u_cp = -u_cp
        origin = xy_k.mean(axis=0)
        donor_frames[str(donor)] = {
            "origin": origin,
            "u_dv": u_dv,
            "u_cp": u_cp,
            "scale": L_val,
            "L": L_val,
        }
        if str(donor) == "s5":
            s5_tilt_rad = float(np.arctan2(cents[1][1] - cents[4][1], cents[1][0] - cents[4][0]))
            cos_t, sin_t = float(np.cos(s5_tilt_rad)), float(np.sin(s5_tilt_rad))
            dv_5 = ((xy_k - origin) @ u_dv) / L_val
            cp_5 = ((xy_k - origin) @ u_cp) / L_val
            xp_5 = (-dv_5) * cos_t - cp_5 * sin_t
            yp_5 = (-dv_5) * sin_t + cp_5 * cos_t
            pts_5 = np.column_stack([xp_5, yp_5])
            hull = ConvexHull(pts_5)
            hv = np.append(hull.vertices, hull.vertices[0])
            s5_hull_pts = pts_5[hv]

    return donor_frames, s5_tilt_rad, s5_hull_pts


def project_centroids_to_s5_frame(
    meta: pd.DataFrame,
    zone_labels: np.ndarray,
    donor_frames: dict[str, dict],
    tilt_rad: float,
    valid_zones: list[str] = DCVP_ORDER,
) -> pd.DataFrame:
    """Compute per-donor zone centroids (after k=10 3-SD outlier removal) in the L-normalized s5 CCF."""
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    sp_mask = meta["Spatially_Placed"].astype(bool).to_numpy()
    rows = []
    for donor, frame in donor_frames.items():
        dm = sp_mask & (meta["donor"].astype(str).to_numpy() == donor)
        if not np.any(dm):
            continue
        xy_raw = meta.loc[dm, ["x_position", "y_position"]].to_numpy(float)
        zl_raw = zone_labels[dm]
        keep_xy = filter_spatial_outliers_knn(xy_raw, k_nn=10, sd_thresh=3.0)
        xy = xy_raw[keep_xy]
        zl = zl_raw[keep_xy]
        org, u_dv, u_cp, scale = frame["origin"], frame["u_dv"], frame["u_cp"], frame["L"]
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


def reintegrate_harmony_pca(
    data_gxc: sp.csc_matrix,
    donors: np.ndarray,
    n_hvgs: int = 2000,
    n_pcs: int = 30,
    n_iter: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Repeat HVG selection + PCA + Korsunsky Harmony batch correction across donors on a cell subset."""
    X = data_gxc.T.tocsr().astype(np.float32)
    n_c, _ = X.shape
    mu = np.asarray(X.mean(axis=0)).ravel()
    X2 = X.copy()
    X2.data **= 2
    var = np.asarray(X2.mean(axis=0)).ravel() - mu ** 2
    disp = var / np.maximum(mu, 1e-4)
    nnz = np.diff(data_gxc.tocsr().indptr)
    valid_g = nnz >= 20
    score = np.where(valid_g, disp, -1.0)
    top_g = np.argsort(-score)[: min(n_hvgs, int(valid_g.sum()))]

    M = X[:, top_g].toarray().astype(np.float32)
    m_mu = M.mean(axis=0, keepdims=True)
    m_sd = np.maximum(M.std(axis=0, keepdims=True), 1e-6)
    M = np.clip((M - m_mu) / m_sd, -10.0, 10.0)
    svd = TruncatedSVD(n_components=n_pcs, random_state=seed)
    Z = svd.fit_transform(M).astype(np.float64)

    uniq_d, d_inv = np.unique(donors, return_inverse=True)
    B = len(uniq_d)
    Phi = np.zeros((n_c, B), dtype=np.float64)
    Phi[np.arange(n_c), d_inv] = 1.0
    Pr_b = Phi.mean(axis=0)
    K = min(50, max(10, n_c // 250))
    rng = np.random.default_rng(seed)

    Z_corr = Z.copy()
    Z_cos = Z_corr / np.maximum(np.linalg.norm(Z_corr, axis=1, keepdims=True), 1e-8)
    Y = Z_cos[rng.choice(n_c, size=K, replace=False)].copy()
    sigma = 0.1
    theta = 2.0
    lam = 1.0
    Phi_aug = np.hstack([np.ones((n_c, 1)), Phi])
    reg = np.diag([0.0] + [lam] * B)

    for _ in range(n_iter):
        Z_cos = Z_corr / np.maximum(np.linalg.norm(Z_corr, axis=1, keepdims=True), 1e-8)
        dist = 2.0 * (1.0 - Z_cos @ Y.T)
        logits = -dist / sigma
        logits -= logits.max(axis=1, keepdims=True)
        R = np.exp(logits)
        R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)
        for _sub in range(3):
            O = Phi.T @ R
            E_mat = np.outer(Pr_b, R.sum(axis=0))
            omega = ((E_mat + 1.0) / (O + 1.0)) ** theta
            logits = -dist / sigma + np.log(np.maximum(omega[d_inv], 1e-12))
            logits -= logits.max(axis=1, keepdims=True)
            R = np.exp(logits)
            R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)
        Y = R.T @ Z_cos
        Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-8)
        Z_new = Z.copy()
        for k in range(K):
            rk = R[:, k]
            if rk.sum() < 1e-6:
                continue
            WPhi = Phi_aug * rk[:, None]
            coef = np.linalg.solve(Phi_aug.T @ WPhi + reg, WPhi.T @ Z)
            Z_new -= rk[:, None] * (Phi @ coef[1:])
        Z_corr = Z_new
    return Z_corr.astype(np.float32)


def _louvain_exact_k4(
    G: nx.Graph,
    emb: np.ndarray,
    seed: int = 42,
    res_candidates: tuple[float, ...] = (0.25, 0.32, 0.36, 0.20, 0.16, 0.40),
) -> np.ndarray:
    """Unsupervised Louvain search for exact k_major=4 (>=50 cells) without spatial inputs."""
    def _assign(major: list[set]) -> np.ndarray:
        lbl = np.full(len(emb), -1, dtype=np.int32)
        cents = []
        for ci, nodes in enumerate(major):
            ni = list(nodes)
            lbl[ni] = ci
            cents.append(emb[ni].mean(axis=0))
        mi = np.where(lbl < 0)[0]
        if len(mi) > 0:
            d2 = np.sum((emb[mi, None, :] - np.vstack(cents)[None, :, :]) ** 2, axis=2)
            lbl[mi] = np.argmin(d2, axis=1)
        return lbl

    lo, hi = 0.05, 0.60
    best_major = None
    for res in res_candidates:
        comms = sorted(
            nx.community.louvain_communities(G, weight="weight", resolution=res, seed=seed),
            key=len,
            reverse=True,
        )
        major = [c for c in comms if len(c) >= 50]
        if len(major) == 4:
            return _assign(major)
        if best_major is None or abs(len(major) - 4) < abs(len(best_major) - 4):
            best_major = major
        if len(major) < 4:
            lo = max(lo, res)
        else:
            hi = min(hi, res)

    for _ in range(8):
        mid = 0.5 * (lo + hi)
        comms = sorted(
            nx.community.louvain_communities(G, weight="weight", resolution=mid, seed=seed),
            key=len,
            reverse=True,
        )
        major = [c for c in comms if len(c) >= 50]
        if len(major) == 4:
            return _assign(major)
        if abs(len(major) - 4) < abs(len(best_major) - 4):
            best_major = major
        if len(major) < 4:
            lo = mid
        else:
            hi = mid
    return _assign(best_major[:4])


def _hungarian_1to1_dcvp(raw_lbl: np.ndarray, spatial_nn_zone: pd.Series) -> np.ndarray:
    """Strictly 1-to-1 bijection {0,1,2,3} -> {D,C,V,P} applied only after unsupervised k=4 clustering."""
    zn = spatial_nn_zone.astype(str).to_numpy()
    valid = np.isin(zn, ["1", "2", "3", "4", "5", "6"])
    z_bg = np.array([max(float(np.mean(zn[valid] == str(z))), 1e-4) for z in range(1, 7)])
    smat = np.zeros((4, 4), dtype=np.float64)
    for ci in range(4):
        cm = (raw_lbl == ci) & valid
        if int(cm.sum()) == 0:
            continue
        ze = [float(np.mean(zn[cm] == str(z))) / z_bg[z - 1] for z in range(1, 7)]
        smat[ci] = [ze[0], max(ze[1], ze[2]), ze[3], max(ze[4], ze[5])]
    ri, ci = linear_sum_assignment(-smat)
    mp = {int(r): DCVP_ORDER[int(c)] for r, c in zip(ri, ci)}
    return np.array([mp.get(int(x), "Other") for x in raw_lbl], dtype=object)


def cluster_4zones_unsupervised(
    harmony: np.ndarray,
    umap: np.ndarray,
    spatial_nn_zone: pd.Series,
    use_n_pcs: int = 30,
    filter_nonspatial: bool = False,
    min_enr: float = 1.65,
    min_kl: float = 0.20,
    reintegrate_data_gxc: sp.csc_matrix | None = None,
    donors: np.ndarray | None = None,
    seed: int = 42,
    return_step2_emb: bool = False,
) -> tuple:
    """Non-circular unsupervised 4-zone partition (D, C, V, P) following STAR Methods.

    - ``filter_nonspatial=False`` (GM Astrocytes): Seurat SNN (k=20, Jaccard >= 1/15 on
      Harmony 1:30) + Louvain (res=0.25) -> 4 major clusters -> 1-to-1 Hungarian naming.
    - ``filter_nonspatial=True`` (Striosome SPNs & D1D2 eSPNs):
      Step 1: Seurat SNN + Louvain (res=0.50) on stored Harmony 1:30; exclude clusters with
        low spatial segregation (KL < min_kl or peak zone enrichment < min_enr).
      Step 2: Subset retained cells, optionally repeat HVG+PCA+Harmony integration across
        donors, build a fresh Seurat SNN graph, and run unsupervised Louvain at the
        resolution yielding exact k=4 major clusters (zero cluster merging).
      Naming: 1-to-1 Hungarian bijection {0..3} -> {D, C, V, P} applied only after Step 2.
    """
    n = len(harmony)
    n_dims = min(30, harmony.shape[1])
    H = np.asarray(harmony[:, :n_dims], dtype=np.float32)
    zn = spatial_nn_zone.astype(str).to_numpy()
    valid_z = np.isin(zn, ["1", "2", "3", "4", "5", "6"])
    z_bg = np.array([max(float(np.mean(zn[valid_z] == str(z))), 1e-4) for z in range(1, 7)])

    G1 = _build_seurat_snn(H, k=20, prune=1.0 / 15.0)
    if not filter_nonspatial:
        keep_mask = np.ones(n, dtype=bool)
        comms = sorted(
            nx.community.louvain_communities(G1, weight="weight", resolution=0.25, seed=seed),
            key=len,
            reverse=True,
        )
        major = [c for c in comms if len(c) >= 50]
        raw_lbl = np.full(n, -1, dtype=np.int32)
        centroids = []
        for ci, nodes in enumerate(major):
            ni = list(nodes)
            raw_lbl[ni] = ci
            centroids.append(H[ni].mean(axis=0))
        mi = np.where(raw_lbl < 0)[0]
        if len(mi) > 0:
            d2 = np.sum((H[mi, None, :] - np.vstack(centroids)[None, :, :]) ** 2, axis=2)
            raw_lbl[mi] = np.argmin(d2, axis=1)
        out = _hungarian_1to1_dcvp(raw_lbl, spatial_nn_zone)
        return (out, keep_mask, H) if return_step2_emb else (out, keep_mask)

    # Step 1: Identify spatially segregated clusters (drop uniformly distributed / non-spatial clusters)
    comms1 = sorted(
        nx.community.louvain_communities(G1, weight="weight", resolution=0.50, seed=seed),
        key=len,
        reverse=True,
    )
    keep_mask = np.zeros(n, dtype=bool)
    for nodes in comms1:
        idx = list(nodes)
        if len(idx) < 50:
            continue
        cm = np.zeros(n, dtype=bool)
        cm[idx] = True
        cm_v = cm & valid_z
        if int(cm_v.sum()) < 20:
            continue
        p = np.array([max(float(np.mean(zn[cm_v] == str(z))), 1e-6) for z in range(1, 7)])
        p /= p.sum()
        kl = float(np.sum(p * np.log2(p / z_bg)))
        me = float(np.max(p / z_bg))
        if kl >= min_kl and me >= min_enr:
            keep_mask[idx] = True

    # Step 2: Re-cluster retained cells unsupervised into exact k=4 clusters (zero merging)
    if reintegrate_data_gxc is not None and donors is not None:
        H_step2 = reintegrate_harmony_pca(reintegrate_data_gxc[:, keep_mask], donors[keep_mask], seed=seed)
    else:
        H_step2 = H[keep_mask]
    G2 = _build_seurat_snn(H_step2, k=20, prune=1.0 / 15.0)
    raw4 = _louvain_exact_k4(G2, H_step2, seed=seed)
    sub_labels = _hungarian_1to1_dcvp(raw4, spatial_nn_zone.iloc[np.where(keep_mask)[0]])

    out = np.full(n, "NonSpatial", dtype=object)
    out[keep_mask] = sub_labels
    return (out, keep_mask, H_step2) if return_step2_emb else (out, keep_mask)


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
    """Compute per-donor 50%-HDR overlap between pop_zones and D1 Matrix Zones 1..6."""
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


def draw_s5_contour_and_axes(
    ax,
    s5_hull_pts: np.ndarray,
    tilt_rad: float,
    arm: float | None = None,
) -> None:
    """Draw L-normalized donor s5 contour + dashed D-V and C-P arrows extending past the outline."""
    if len(s5_hull_pts) > 2:
        r_hull = float(np.max(np.linalg.norm(s5_hull_pts, axis=1)))
    else:
        r_hull = 1.15
    arm_val = arm if arm is not None else 1.08 * r_hull
    lim = 1.18 * r_hull
    cos_t, sin_t = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    ax.annotate(
        "",
        xy=(arm_val * cos_t, arm_val * sin_t),
        xytext=(-arm_val * cos_t, -arm_val * sin_t),
        arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.2, mutation_scale=9),
    )
    ax.annotate(
        "",
        xy=(-arm_val * sin_t, arm_val * cos_t),
        xytext=(arm_val * sin_t, -arm_val * cos_t),
        arrowprops=dict(arrowstyle="<|-|>", color="#666666", ls="--", lw=1.2, mutation_scale=9),
    )
    if len(s5_hull_pts) > 2:
        ax.plot(s5_hull_pts[:, 0], s5_hull_pts[:, 1], color="#BBBBBB", lw=1.25, zorder=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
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
