"""Deterministic pure-Python Monocle3-style clonal pseudotime helper for Figure 4B-G.

Implements Monocle 3's exact workflow from lineage_pseudotime_monocles.Rmd:
1. Coarse Leiden CPM clustering (k=20 directed->undirected preserving mutual edge
   multiplicity, resolution_parameter=0.0005) on clones.obsm["X_umap"], identifying
   the top-left RG-biased root cluster (~1,593 clones).
2. SimplePPT principal tree contraction (ncenter = cal_ncenter(N) = 133),
   short-branch pruning (minimal_branch_len=2), leaf-pair loop closing
   (close_loop=True), and Laplacian spine smoothing (alpha=0.35) to remove 2D
   centroid zig-zags while preserving the closed-loop topology.
3. Multi-root geodesic shortest path from all unique principal graph vertices
   assigned to the coarse root cluster (exact monocle3::order_cells semantics).
"""

from __future__ import annotations

import numpy as np

DONORS_8 = [
    "GW16#161-F",
    "GW17#136-F",
    "GW18#183-M",
    "GW19#139-M",
    "GW19#153-F",
    "GW21#143-F",
    "GW21#154-F",
    "GW22#147-M",
]

STAGES_6 = ["GW16", "GW17", "GW18", "GW19", "GW21", "GW22"]

CLUSTER_ORDER = [
    "RG-biased",
    "EN-biased",
    "EN/IN-biased",
    "IN-biased",
    "Oligo-biased",
]

CLUSTER_DISPLAY = {
    "RG-biased": "RG-biased",
    "EN-biased": "EN-biased",
    "EN/IN-biased": "EN/IN-biased",
    "IN-biased": "IN-biased",
    "Oligo-biased": "Oligodendrocyte-biased",
}

# Inferno (viridis option B) discrete palette matching published Figures 4A and 4C
CLUSTER_COLORS = {
    "RG-biased": "#000004",
    "EN-biased": "#51127c",
    "EN/IN-biased": "#b73779",
    "IN-biased": "#fb8861",
    "Oligo-biased": "#fcfdbf",
}


def compute_clonal_pseudotime(
    umap_xy: np.ndarray,
    clonal_clusters: np.ndarray,
    *,
    ncenter: int | None = None,
    leiden_k: int = 20,
    leiden_resolution: float = 0.0005,
    gamma: float = 0.5,
    sigma: float = 0.01,
    min_branch_len: int = 2,
    euclid_ratio: float = 1.8,
    geo_ratio: float = 1.0 / 3.0,
    spine_alpha: float = 0.35,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute clonal pseudotime along a Monocle3-faithful SimplePPT principal graph.

    Parameters
    ----------
    umap_xy:
        Array of shape (n_clones, 2) containing 2D clone UMAP coordinates.
    clonal_clusters:
        String array of length n_clones with scLiTr clonal cluster labels.
    ncenter:
        Number of principal graph centroids (defaults to Monocle 3 cal_ncenter).

    Returns
    -------
    pseudotime:
        Geodesic pseudotime per clone (length n_clones), with coarse root cluster at 0.
    vertices:
        Principal graph vertex coordinates of shape (n_vertices, 2).
    adj:
        Symmetric weighted adjacency matrix of shape (n_vertices, n_vertices).
    """
    import igraph as ig
    import leidenalg as la
    from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
    from scipy.spatial.distance import cdist
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors

    x = np.asarray(umap_xy, dtype=np.float64)
    cl_arr = np.asarray(clonal_clusters, dtype=str)
    n_cells = x.shape[0]

    # 1. Coarse Leiden CPM clustering matching monocle3::cluster_cells(resolution=0.0005)
    nn = NearestNeighbors(n_neighbors=leiden_k + 1).fit(x)
    nbr_idx = nn.kneighbors(x, return_distance=False)[:, 1:]
    knn_edges = [(int(i), int(j)) for i in range(n_cells) for j in nbr_idx[i]]
    graph = ig.Graph(n=n_cells, edges=knn_edges, directed=True).as_undirected(mode="each")
    part = la.find_partition(
        graph,
        la.CPMVertexPartition,
        resolution_parameter=leiden_resolution,
        seed=seed,
    )
    membership = np.asarray(part.membership, dtype=int)
    rg_cluster_id = max(
        np.unique(membership),
        key=lambda cid: int(np.sum((membership == cid) & (cl_arr == "RG-biased"))),
    )
    root_cells = membership == rg_cluster_id

    # 2. SimplePPT principal tree contraction on 2D clone UMAP
    if ncenter is None:
        # Monocle 3 cal_ncenter(N, ncells_limit=100) -> 133 for 8,937 clones
        ncenter = int(round(2.0 * 100.0 * np.log(n_cells) / (np.log(n_cells) + np.log(100.0))))

    km = KMeans(n_clusters=ncenter, random_state=seed, n_init=10)
    km.fit(x)
    y = km.cluster_centers_.copy()

    for _ in range(10):
        d_yy = cdist(y, y)
        mst = minimum_spanning_tree(d_yy).toarray()
        a_mat = ((mst + mst.T) > 0).astype(np.float64)
        lap = np.diag(a_mat.sum(axis=1)) - a_mat
        d2 = cdist(x, y, "sqeuclidean")
        d2 -= d2.min(axis=1, keepdims=True)
        r_mat = np.exp(-d2 / sigma)
        r_mat /= r_mat.sum(axis=1, keepdims=True)
        weights = r_mat.sum(axis=0) + 1e-6
        y = np.linalg.solve(np.diag(weights) + gamma * lap, r_mat.T @ x)

    d_yy = cdist(y, y)
    mst = minimum_spanning_tree(d_yy).toarray()
    adj = mst + mst.T

    # 3. Prune leaf branches shorter than min_branch_len edges
    active = np.ones(len(y), dtype=bool)
    changed = True
    while changed:
        changed = False
        deg = (adj > 0).sum(axis=1)
        leaves = np.where((deg == 1) & active)[0]
        for leaf in leaves:
            if not active[leaf] or (adj[leaf] > 0).sum() != 1:
                continue
            path = [int(leaf)]
            curr, prev = int(leaf), -1
            while True:
                nxt = [int(n) for n in np.where(adj[curr] > 0)[0] if int(n) != prev]
                if len(nxt) != 1:
                    break
                prev, curr = curr, nxt[0]
                if (adj[curr] > 0).sum() > 2:
                    break
                path.append(curr)
            if len(path) < min_branch_len:
                for node in path:
                    adj[node, :] = 0.0
                    adj[:, node] = 0.0
                    active[node] = False
                changed = True

    keep = np.where(active)[0]
    y = y[keep]
    adj = adj[np.ix_(keep, keep)]
    d_yy = cdist(y, y)

    # 4. Close loops between nearby leaf pairs separated by long tree detours
    geo = shortest_path(adj, directed=False)
    diam = float(geo.max())
    max_edge = float(adj[adj > 0].max())
    leaves = np.where((adj > 0).sum(axis=1) == 1)[0]
    for i in range(len(leaves)):
        for j in range(i + 1, len(leaves)):
            u, v = int(leaves[i]), int(leaves[j])
            if (
                adj[u, v] == 0.0
                and d_yy[u, v] < euclid_ratio * max_edge
                and geo[u, v] > geo_ratio * diam
            ):
                adj[u, v] = adj[v, u] = d_yy[u, v]

    # 5. Laplacian spine smoothing on fixed topology to remove 2D centroid zig-zag
    a_bin = (adj > 0).astype(np.float64)
    if spine_alpha > 0.0:
        lap_graph = np.diag(a_bin.sum(axis=1)) - a_bin
        y = np.linalg.solve(np.eye(len(y)) + spine_alpha * lap_graph, y)
    d_smooth = cdist(y, y)
    adj_smooth = np.where(a_bin > 0, d_smooth, 0.0)

    # 6. Multi-root geodesic pseudotime from all vertices mapped by coarse root cluster
    nearest = np.argmin(cdist(x, y), axis=1)
    root_nodes = np.unique(nearest[root_cells])
    node_pt = shortest_path(adj_smooth, directed=False, indices=root_nodes).min(axis=0)
    pseudotime = node_pt[nearest]

    return pseudotime, y, adj_smooth
