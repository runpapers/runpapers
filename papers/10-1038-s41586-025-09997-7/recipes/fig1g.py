# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 1G: 44-TF 5-bin heatmap along D7 NT SimplePPT pseudotime (RG/Astro -> RG-DIV -> IN/EN) + Y-dendrogram."""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.sparse.linalg import eigsh
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import (
    TARGET_44_TFS,
    data_out_dirs,
    read_h5ad_meta,
    read_h5ad_subset_csr,
    write_metrics,
)


def normalize_log1p_csr(x: sparse.csr_matrix, exclude_highly_expressed: bool = True, max_fraction: float = 0.05) -> sparse.csr_matrix:
    """Scanpy-identical normalize_total(target_sum=None, exclude_highly_expressed=True) + log1p."""
    x = x.astype(np.float64, copy=True).tocsr()
    totals = np.asarray(x.sum(axis=1)).ravel()
    if exclude_highly_expressed:
        row_ids = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
        denom = totals[row_ids]
        hi_mask = (denom > 0) & (x.data > max_fraction * denom)
        hi_genes = np.zeros(x.shape[1], dtype=bool)
        if np.any(hi_mask):
            hi_genes[x.indices[hi_mask]] = True
        keep = ~hi_genes[x.indices]
        sf = np.bincount(row_ids[keep], weights=x.data[keep], minlength=x.shape[0])
    else:
        sf = totals
    pos = sf > 0
    target_sum = float(np.median(sf[pos]))
    inv = np.where(pos, target_sum / np.where(pos, sf, 1.0), 0.0)
    x.data = np.log1p(x.data * np.repeat(inv, np.diff(x.indptr)))
    return x


def select_hvg_seurat(x_log: sparse.csr_matrix, n_top_genes: int = 1500) -> np.ndarray:
    """Scanpy Seurat-flavor HVG selection on log1p-normalized data."""
    x_exp = x_log.copy()
    x_exp.data = np.expm1(x_exp.data)
    n = x_exp.shape[0]
    mean = np.asarray(x_exp.mean(axis=0)).ravel()
    sq = x_exp.copy()
    sq.data **= 2
    mean_sq = np.asarray(sq.mean(axis=0)).ravel()
    var = np.maximum(mean_sq - mean ** 2, 0.0) * (n / max(n - 1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.where(mean > 0, var / mean, 0.0)
    log_mean = np.log1p(mean)
    log_disp = np.log(np.where(disp > 0, disp, 1e-12))

    valid = mean > 0
    norm_disp = np.full(x_log.shape[1], -np.inf, dtype=np.float64)
    if np.any(valid):
        bins = pd.cut(log_mean[valid], bins=20, labels=False)
        df_b = pd.DataFrame({"bin": bins, "d": log_disp[valid]})
        b_mean = df_b.groupby("bin")["d"].transform("mean").to_numpy()
        b_std = df_b.groupby("bin")["d"].transform("std").fillna(1.0).replace(0.0, 1.0).to_numpy()
        norm_disp[valid] = (log_disp[valid] - b_mean) / b_std
    top_idx = np.argsort(norm_disp)[::-1][:n_top_genes]
    return np.sort(top_idx)


def palantir_multiscale(x_pca: np.ndarray, knn: int = 30, n_components: int = 10, n_eigs: int = 4) -> np.ndarray:
    """Pure-Python Palantir diffusion maps + multiscale space (n_eigs=4)."""
    n = x_pca.shape[0]
    nbrs = NearestNeighbors(n_neighbors=knn, metric="euclidean").fit(x_pca)
    dists, indices = nbrs.kneighbors(x_pca)
    ka = max(1, knn // 3)
    sigma = np.maximum(dists[:, ka], 1e-12)
    weights = np.exp(-((dists / sigma[:, None]) ** 2))
    rows = np.repeat(np.arange(n), knn)
    cols = indices.ravel()
    w = sparse.csr_matrix((weights.ravel(), (rows, cols)), shape=(n, n))
    w = (w + w.T) * 0.5
    d = np.asarray(w.sum(axis=1)).ravel()
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    s_mat = sparse.diags(d_inv_sqrt) @ w @ sparse.diags(d_inv_sqrt)
    evals, evecs = eigsh(s_mat, k=n_components, which="LA")
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    phi = evecs * d_inv_sqrt[:, None]
    phi /= np.maximum(np.linalg.norm(phi, axis=0, keepdims=True), 1e-12)
    for k in range(phi.shape[1]):
        if phi[np.argmax(np.abs(phi[:, k])), k] < 0:
            phi[:, k] *= -1.0
    lam = np.clip(evals[1 : n_eigs + 1], 0.0, 0.9999)
    scale = lam / (1.0 - lam)
    return phi[:, 1 : n_eigs + 1] * scale[None, :]


def simple_ppt(
    x: np.ndarray,
    n_nodes: int = 50,
    ppt_lambda: float = 300.0,
    ppt_sigma: float = 0.025,
    n_steps: int = 600,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SimplePPT principal tree learning (Mao et al. 2015 / scFates algorithm)."""
    rng = np.random.default_rng(seed)
    n, _ = x.shape
    init_idx = rng.choice(n, size=n_nodes, replace=False)
    f_nodes = x[init_idx].copy()

    d2_sample = np.sum((x[:500, None, :] - f_nodes[None, :, :]) ** 2, axis=2)
    med_d2 = float(np.median(d2_sample))
    sigma = ppt_sigma if med_d2 < 2.0 else ppt_sigma * med_d2

    r_mat = np.zeros((n, n_nodes), dtype=np.float64)
    for _ in range(n_steps):
        diff_ff = f_nodes[:, None, :] - f_nodes[None, :, :]
        dist2_ff = np.sum(diff_ff ** 2, axis=2)
        mst = minimum_spanning_tree(dist2_ff).toarray()
        b_adj = ((mst > 0) | (mst.T > 0)).astype(np.float64)
        lap = np.diag(b_adj.sum(axis=1)) - b_adj

        dist2_xf = (
            np.sum(x ** 2, axis=1, keepdims=True)
            + np.sum(f_nodes ** 2, axis=1)[None, :]
            - 2.0 * (x @ f_nodes.T)
        )
        dist2_xf = np.maximum(dist2_xf, 0.0)
        logits = -dist2_xf / max(sigma, 1e-8)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        r_mat = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)

        col_sum = r_mat.sum(axis=0)
        lhs = np.diag(col_sum) + (ppt_lambda / 2.0) * lap + 1e-8 * np.eye(n_nodes)
        rhs = r_mat.T @ x
        f_new = np.linalg.solve(lhs, rhs)
        delta = float(np.max(np.abs(f_new - f_nodes)))
        f_nodes = f_new
        if delta < 1e-5:
            break

    dist_ff = np.sqrt(np.maximum(np.sum((f_nodes[:, None, :] - f_nodes[None, :, :]) ** 2, axis=2), 0.0))
    mst_w = minimum_spanning_tree(dist_ff).toarray()
    adj_w = mst_w + mst_w.T
    return f_nodes, adj_w, r_mat


def smooth_binned(t: np.ndarray, y: np.ndarray, grid: np.ndarray, bandwidth: float = 0.22) -> np.ndarray:
    """Gaussian kernel smoother evaluated at discrete pseudotime bin centers (matching scFates 5-bin GAM matrix)."""
    if len(t) == 0:
        return np.zeros_like(grid)
    span = max(float(grid.max() - grid.min()), 1e-6)
    h = bandwidth * span
    diff = (grid[:, None] - t[None, :]) / h
    w = np.exp(-0.5 * diff ** 2)
    denom = np.maximum(w.sum(axis=1), 1e-12)
    return (w @ y) / denom


def draw_gradient_bar(ax, col_left: str, col_right: str) -> None:
    cmap = mcolors.LinearSegmentedColormap.from_list("grad", [col_left, col_right])
    grad = np.linspace(0.0, 1.0, 64)[None, :]
    ax.imshow(grad, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    h5_path = data_dir / "GSE284197_screen.h5ad"

    obs, _, var_names, _ = read_h5ad_meta(
        h5_path,
        obs_cols=["timepoint", "Gene_target_single", "supervised_name", "class"],
    )
    nt_mask = (
        (obs["timepoint"].astype(str) == "D7")
        & (obs["Gene_target_single"].astype(str) == "non-targeting")
    ).to_numpy()
    nt_obs = obs.loc[nt_mask].reset_index(drop=True)
    x_raw = read_h5ad_subset_csr(h5_path, nt_mask)

    x_log = normalize_log1p_csr(x_raw, exclude_highly_expressed=True)
    hvg_idx = select_hvg_seurat(x_log, n_top_genes=1500)
    x_hvg = x_log[:, hvg_idx].toarray()
    x_hvg -= x_hvg.mean(axis=0, keepdims=True)
    x_pca = PCA(n_components=50, svd_solver="arpack", random_state=0).fit_transform(x_hvg)

    x_pal = palantir_multiscale(x_pca, knn=30, n_components=10, n_eigs=4)
    f_nodes, adj_w, r_mat = simple_ppt(x_pal, n_nodes=50, ppt_lambda=300.0, ppt_sigma=0.025, n_steps=600, seed=1)

    cell_node = np.argmax(r_mat, axis=1)
    sn = nt_obs["supervised_name"].astype(str).to_numpy()
    n_nodes = f_nodes.shape[0]
    deg = (adj_w > 0).sum(axis=1)

    def node_frac(label_set: set[str], min_cells: int = 8) -> np.ndarray:
        out_f = np.zeros(n_nodes)
        for u in range(n_nodes):
            m = cell_node == u
            if m.sum() >= min_cells:
                out_f[u] = np.isin(sn[m], list(label_set)).mean()
        return out_f

    rg_astro_frac = node_frac({"RG-Astro"})
    rg_div_frac = node_frac({"RG_DIV"})
    en_frac = node_frac({"EN", "EN_ImN"})
    in_frac = node_frac({"IN"})

    # Root at the RG/Astro tip (matching scf.tl.root(adata, 18) in pseudotime_scfates.py L102 & Fig. 1g)
    dist_tree = shortest_path(adj_w, directed=False)
    tips = np.where(deg == 1)[0]
    # Prefer a degree-1 tip enriched in RG-Astro (or highest RG-Astro node if no tip has >= 15% RG-Astro)
    rg_astro_tips = rg_astro_frac[tips]
    if len(tips) > 0 and rg_astro_tips.max() >= 0.15:
        root = int(tips[np.argmax(rg_astro_tips)])
    else:
        root = int(np.argmax(rg_astro_frac))

    # Identify EN and IN terminal tips farthest along pseudotime from RG/Astro root
    t_node = dist_tree[root]
    t_scale = max(float(t_node.max()), 1e-6)
    en_tip = int(np.argmax(en_frac * (t_node / t_scale)))
    in_tip = int(np.argmax(in_frac * (t_node / t_scale)))

    def tree_path(u0: int, u1: int) -> list[int]:
        q = deque([(u0, [u0])])
        seen = {u0}
        while q:
            u, p = q.popleft()
            if u == u1:
                return p
            for v in np.where(adj_w[u] > 0)[0]:
                vi = int(v)
                if vi not in seen:
                    seen.add(vi)
                    q.append((vi, p + [vi]))
        return [u0]

    path_in = tree_path(root, in_tip)
    path_en = tree_path(root, en_tip)
    # Shared progenitor trunk (RG/Astro -> RG-DIV bifurcation)
    common = [u for u in path_en if u in set(path_in)]
    bif_node = common[-1]
    set_trunk = set(common)
    set_in_branch = set(path_in) - set_trunk
    set_en_branch = set(path_en) - set_trunk

    node_seg = {}
    for u in range(n_nodes):
        if u in set_trunk:
            node_seg[u] = "trunk"
        elif u in set_in_branch:
            node_seg[u] = "IN"
        elif u in set_en_branch:
            node_seg[u] = "EN"
        else:
            p_u = tree_path(u, root)
            assigned = "trunk"
            for w_u in p_u:
                if w_u in set_in_branch:
                    assigned = "IN"
                    break
                if w_u in set_en_branch:
                    assigned = "EN"
                    break
                if w_u in set_trunk:
                    assigned = "trunk"
                    break
            node_seg[u] = assigned

    # Normalized cell pseudotime from RG/Astro root
    t_cell = r_mat @ t_node
    t_cell = (t_cell - t_cell.min()) / max(float(t_cell.max() - t_cell.min()), 1e-6)
    t_bif = float(t_node[bif_node] / t_scale)
    cell_seg = np.array([node_seg[u] for u in cell_node])

    # Extract 44 TF expression
    var_idx = {g: i for i, g in enumerate(var_names)}
    tf_cols = [var_idx[g] for g in TARGET_44_TFS]
    tf_expr = x_log[:, tf_cols].toarray()

    # Build 3 segments x 5 discrete pseudotime bins matching scf.pl.matrix in Fig. 1g:
    # Col 1: RG/Astro -> RG-DIV trunk (5 bins)
    # Col 2: RG-DIV -> IN branch (5 bins)
    # Col 3: RG-DIV -> EN branch (5 bins)
    n_bins = 5
    m_trunk = cell_seg == "trunk"
    m_in = cell_seg == "IN"
    m_en = cell_seg == "EN"

    # Include boundary neighborhood around bifurcation so smooth branch onset matches trunk end
    t_tr_lo, t_tr_hi = float(np.quantile(t_cell[m_trunk], 0.02)), float(np.quantile(t_cell[m_trunk], 0.98))
    t_in_lo, t_in_hi = float(np.quantile(t_cell[m_in], 0.02)), float(np.quantile(t_cell[m_in], 0.98))
    t_en_lo, t_en_hi = float(np.quantile(t_cell[m_en], 0.02)), float(np.quantile(t_cell[m_en], 0.98))

    grid_tr = np.linspace(t_tr_lo, t_tr_hi, n_bins)
    grid_in = np.linspace(t_in_lo, t_in_hi, n_bins)
    grid_en = np.linspace(t_en_lo, t_en_hi, n_bins)

    mat_tr = np.zeros((len(TARGET_44_TFS), n_bins))
    mat_in = np.zeros((len(TARGET_44_TFS), n_bins))
    mat_en = np.zeros((len(TARGET_44_TFS), n_bins))

    m_in_lin = m_trunk | m_in
    m_en_lin = m_trunk | m_en
    for i in range(len(TARGET_44_TFS)):
        y_all = tf_expr[:, i]
        mat_tr[i] = smooth_binned(t_cell[m_trunk], y_all[m_trunk], grid_tr, bandwidth=0.28)
        mat_in[i] = smooth_binned(t_cell[m_in_lin], y_all[m_in_lin], grid_in, bandwidth=0.24)
        mat_en[i] = smooth_binned(t_cell[m_en_lin], y_all[m_en_lin], grid_en, bandwidth=0.24)

    # Min-max normalize each TF across all 15 bins (scf.pl.matrix norm="minmax")
    combined = np.hstack([mat_tr, mat_in, mat_en])
    r_min = combined.min(axis=1, keepdims=True)
    r_max = combined.max(axis=1, keepdims=True)
    denom = np.where(r_max > r_min, r_max - r_min, 1.0)
    comb_n = (combined - r_min) / denom
    mat_tr_n = comb_n[:, 0:n_bins]
    mat_in_n = comb_n[:, n_bins : 2 * n_bins]
    mat_en_n = comb_n[:, 2 * n_bins : 3 * n_bins]

    # scf.pl.trends(..., ordering="max") across the 15-bin [RG/Astro->RG-DIV | IN | EN] trajectory
    # Primary key = bin of maximum (0..14); tie-break smoothly by weighted mean position in that segment
    bin_pos = np.arange(3 * n_bins, dtype=float)
    peak_key = np.zeros(len(TARGET_44_TFS))
    for i in range(len(TARGET_44_TFS)):
        row = comb_n[i]
        arg = int(np.argmax(row))
        # Fine sub-bin peak position using soft-weighted centroid near top values (row > 0.7)
        top_w = np.maximum(row - 0.5, 0.0) ** 2
        com = float((top_w @ bin_pos) / max(top_w.sum(), 1e-8))
        peak_key[i] = arg + 0.05 * com
    gene_order = np.argsort(peak_key)
    ordered_tfs = [TARGET_44_TFS[i] for i in gene_order]

    # Export TF pseudotime trend table
    trend_rows = []
    for i, tf in enumerate(TARGET_44_TFS):
        trend_rows.append({
            "tf": tf,
            "peak_bin_0_14": int(np.argmax(comb_n[i])),
            "trunk_mean": float(mat_tr_n[i].mean()),
            "early_rg_mean": float(mat_tr_n[i, :3].mean()),
            "in_mean": float(mat_in_n[i].mean()),
            "late_in_mean": float(mat_in_n[i, -3:].mean()),
            "en_mean": float(mat_en_n[i].mean()),
            "late_en_mean": float(mat_en_n[i, -3:].mean()),
        })
    trend_df = pd.DataFrame(trend_rows).set_index("tf")
    trend_df.to_csv(out_dir / "fig1g_tf_pseudotime_trends.csv")

    # Plot matching Fig. 1g layout:
    # Row 0: bracket arrows connecting right end of Col 1 to left starts of Col 2 (IN) and Col 3 (EN)
    # Row 1: gradient header bars (orange->blue, blue->green, blue->red)
    # Row 2: 3 x 5-bin RdBu_r heatmaps (left) + Y-tree dendrogram (upper-right) + colorbar (lower-right)
    fig = plt.figure(figsize=(5.5, 8.8), dpi=300)
    gs = gridspec.GridSpec(
        3, 4,
        height_ratios=[0.045, 0.022, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.25],
        hspace=0.02,
        wspace=0.14,
    )

    # Top step-bracket arrows spanning Col 0..2
    ax_arr = fig.add_subplot(gs[0, 0:3])
    ax_arr.set_xlim(0.0, 3.28)
    ax_arr.set_ylim(0.0, 1.0)
    ax_arr.axis("off")
    # Trunk end x ~ 0.92; IN start x ~ 1.18; EN start x ~ 2.32
    ax_arr.plot([0.92, 0.92, 1.18], [0.05, 0.45, 0.45], color="black", linewidth=0.9)
    ax_arr.annotate("", xy=(1.18, 0.05), xytext=(1.18, 0.48), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=7))
    ax_arr.plot([0.92, 0.92, 2.32], [0.45, 0.85, 0.85], color="black", linewidth=0.9)
    ax_arr.annotate("", xy=(2.32, 0.05), xytext=(2.32, 0.88), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, mutation_scale=7))

    # Gradient header bars matching scFates milestones: orange (RG/Astro) -> cyan-blue (RG-DIV) -> green (IN) / red (EN)
    draw_gradient_bar(fig.add_subplot(gs[1, 0]), "#D97A2B", "#17BECF")
    draw_gradient_bar(fig.add_subplot(gs[1, 1]), "#17BECF", "#2CA02C")
    draw_gradient_bar(fig.add_subplot(gs[1, 2]), "#17BECF", "#D62728")

    ax_c1 = fig.add_subplot(gs[2, 0])
    ax_c2 = fig.add_subplot(gs[2, 1])
    ax_c3 = fig.add_subplot(gs[2, 2])

    im = ax_c1.imshow(mat_tr_n[gene_order], aspect="auto", cmap="RdBu_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_c2.imshow(mat_in_n[gene_order], aspect="auto", cmap="RdBu_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_c3.imshow(mat_en_n[gene_order], aspect="auto", cmap="RdBu_r", vmin=0.0, vmax=1.0, interpolation="nearest")

    ax_c1.set_yticks(range(len(ordered_tfs)))
    ax_c1.set_yticklabels(ordered_tfs, fontsize=7.0)
    ax_c1.tick_params(axis="y", length=2, pad=2)
    for ax_m in (ax_c1, ax_c2, ax_c3):
        ax_m.set_xticks([])
        for sp in ax_m.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#444444")
    ax_c2.set_yticks([])
    ax_c3.set_yticks([])

    ax_c1.text(-0.85, 1.07, "g", transform=ax_c1.transAxes, fontsize=12, fontweight="bold", va="top")

    # Right-hand Y-dendrogram (upper ~50% of right column, matching scf.pl.dendrogram in Fig. 1g):
    # Top = RG/Astro (orange) -> mid trunk = RG-DIV (cyan-blue) -> splits downward to EN (left, red) & IN (right, green)
    ax_tr = fig.add_subplot(gs[1:3, 3])
    rng_p = np.random.default_rng(0)

    # Map cells onto the scFates orthogonal Y-dendrogram:
    # Trunk: x=0, y from 1.0 (RG/Astro root) down to y_bif
    # EN branch (left): x=-0.55, y from y_bif down to 0.0
    # IN branch (right): x=+0.55, y from y_bif down to 0.0
    y_bif = 0.72
    y_cell = np.zeros(len(t_cell))
    x_cell = np.zeros(len(t_cell))
    c_cell = []

    t_tr_span = max(t_tr_hi - t_tr_lo, 1e-6)
    t_in_span = max(t_in_hi - t_in_lo, 1e-6)
    t_en_span = max(t_en_hi - t_en_lo, 1e-6)

    for i in range(len(t_cell)):
        seg_i = cell_seg[i]
        if seg_i == "trunk":
            frac = np.clip((t_cell[i] - t_tr_lo) / t_tr_span, 0.0, 1.0)
            y_cell[i] = 1.0 - frac * (1.0 - y_bif)
            x_cell[i] = rng_p.normal(0.0, 0.06)
            # Color gradient from orange/brown (RG/Astro) to cyan-blue (RG-DIV)
            c_cell.append("#A66A38" if frac < 0.45 else "#17BECF")
        elif seg_i == "EN":
            frac = np.clip((t_cell[i] - t_en_lo) / t_en_span, 0.0, 1.0)
            y_cell[i] = y_bif - frac * y_bif
            x_cell[i] = -0.52 + rng_p.normal(0.0, 0.055)
            c_cell.append("#17BECF" if frac < 0.2 else "#C94C4C")
        else:  # IN
            frac = np.clip((t_cell[i] - t_in_lo) / t_in_span, 0.0, 1.0)
            y_cell[i] = y_bif - frac * y_bif
            x_cell[i] = +0.52 + rng_p.normal(0.0, 0.055)
            c_cell.append("#17BECF" if frac < 0.2 else "#2E9A57")

    # Orthogonal tree backbone matching scf.pl.dendrogram
    ax_tr.plot([0.0, 0.0], [1.0, y_bif], color="#444444", linewidth=1.1, zorder=1)
    ax_tr.plot([-0.52, 0.52], [y_bif, y_bif], color="#444444", linewidth=1.1, zorder=1)
    ax_tr.plot([-0.52, -0.52], [y_bif, 0.0], color="#444444", linewidth=1.1, zorder=1)
    ax_tr.plot([0.52, 0.52], [y_bif, 0.0], color="#444444", linewidth=1.1, zorder=1)

    ax_tr.scatter(x_cell, y_cell, c=c_cell, s=3.0, alpha=0.65, linewidths=0, rasterized=True, zorder=2)

    for txt, xy, col_hex in [
        ("RG/Astro", (0.0, 1.04), "#6B4423"),
        ("RG-DIV", (0.0, y_bif + 0.045), "#0F7F8C"),
        ("EN", (-0.52, -0.045), "#A62626"),
        ("IN", (0.52, -0.045), "#1F7A3E"),
    ]:
        ax_tr.text(
            xy[0], xy[1], txt,
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=col_hex,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            zorder=4,
        )

    # Keep tree in upper ~45% of right column, leaving generous white space above bottom colorbar
    ax_tr.set_xlim(-0.92, 0.92)
    ax_tr.set_ylim(-1.15, 1.12)
    ax_tr.axis("off")

    # Bottom-right colorbar cleanly placed with zero overlap
    cax = fig.add_axes([0.74, 0.13, 0.17, 0.017])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["0", "Maximum"])
    cbar.ax.tick_params(labelsize=7.5, length=0)
    cbar.ax.set_title("Maximum\nnormalized\nexpression", fontsize=7.5, pad=4)

    fig.savefig(out_dir / "fig1g.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    has_en_in = (en_tip != in_tip) and (en_frac[en_tip] > 0.3) and (in_frac[in_tip] > 0.3)
    neurod2_en = bool(
        trend_df.loc["NEUROD2", "late_en_mean"] > trend_df.loc["NEUROD2", "late_in_mean"]
        and trend_df.loc["NEUROD2", "late_en_mean"] > trend_df.loc["NEUROD2", "early_rg_mean"]
    )
    arx_in = bool(trend_df.loc["ARX", "late_in_mean"] > trend_df.loc["ARX", "late_en_mean"])
    sox2_rg = bool(
        trend_df.loc["SOX2", "early_rg_mean"] > trend_df.loc["SOX2", "late_en_mean"]
        and trend_df.loc["SOX2", "early_rg_mean"] > trend_df.loc["SOX2", "late_in_mean"]
    )

    write_metrics(
        out_dir,
        {
            "n_d7_nt_cells": int(nt_mask.sum()),
            "n_tfs_plotted": len(TARGET_44_TFS),
            "root_rg_astro_fraction": round(float(rg_astro_frac[root]), 3),
            "bifurcation_rg_div_fraction": round(float(rg_div_frac[bif_node]), 3),
            "en_tip_en_fraction": round(float(en_frac[en_tip]), 3),
            "in_tip_in_fraction": round(float(in_frac[in_tip]), 3),
            "has_en_and_in_branches": bool(has_en_in),
            "neurod2_peaks_on_en_branch": neurod2_en,
            "arx_peaks_on_in_branch": arx_in,
            "sox2_peaks_early_rg": sox2_rg,
            "top5_ordered_tfs": ordered_tfs[:5],
            "bottom5_ordered_tfs": ordered_tfs[-5:],
        },
    )


if __name__ == "__main__":
    main()
