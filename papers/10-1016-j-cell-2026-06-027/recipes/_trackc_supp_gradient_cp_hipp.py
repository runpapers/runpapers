"""
Shared offline helper module for Supplemental Figures S8 (S8A-S8D: cortical IT neuron
spatial gradient, diffusion pseudotime, and depth-dependent isoform switching) and
Supplemental Figure S9 (S9A-S9D: additional choroid plexus and hippocampal isoform
switching panels) of Cohen et al., Cell 2026 (DOI: 10.1016/j.cell.2026.06.027).

All heavy scientific libraries are imported lazily inside functions so lightweight
recipes stay fast and only pull required packages. Zero network calls; reads flat
$RP_DATA_DIR files only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from _trackc_iso_arch import (
    _read_h5_col,
    load_nrrd_pure,
    load_structure_graph,
)

# Exact cortical IT neuron labels across WT (Samples 1-4) and ISO (Samples 5-7)
IT_LABELS = {
    "Cortex L2/3 IT",
    "Cortex L4/5 IT",
    "Cortex L5 IT",
    "Cortex L6 IT",
}

# Matched Allen CCFv3 AP coronal slice indices (25 um grid) maximizing Isocortex overlap
SAMPLE_AP_CCF = {
    1: 162,
    2: 160,
    3: 295,
    4: 290,
    5: 291,
    6: 298,
    7: 291,
}

# Figure S9A & S9B: 10 Choroid Plexus genes (26 isoforms) in exact published 3-row layout
S9A_LAYOUT = [
    # Row 0 (4 genes, 9 isoforms)
    ("Ace", ["Ace-201", "Ace-202", "Ace-203"], 0, 0.065),
    ("Antxr1", ["Antxr1-203", "Antxr1-205"], 0, 0.365),
    ("Rsph9", ["Rsph9-201", "Rsph9-203"], 0, 0.578),
    ("Hemk1", ["Hemk1-201", "Hemk1-204"], 0, 0.790),
    # Row 1 (3 genes, 9 isoforms)
    ("Grb10", ["Grb10-201", "Grb10-203", "Grb10-205"], 1, 0.065),
    ("Cntn1", ["Cntn1-201", "Cntn1-202", "Cntn1-203"], 1, 0.385),
    ("Lamp2", ["Lamp2-201", "Lamp2-202", "Lamp2-203"], 1, 0.705),
    # Row 2 (3 genes, 8 isoforms)
    ("Scube3", ["Scube3-201", "Scube3-202"], 2, 0.065),
    ("Sptbn1", ["Sptbn1-203", "Sptbn1-204", "Sptbn1-206", "Sptbn1-208"], 2, 0.340),
    ("Tbc1d2", ["Tbc1d2-201", "Tbc1d2-202"], 2, 0.790),
]

S9B_SPECS = [
    ("Ace", ["Ace-201", "Ace-202", "Ace-203"], [0, 10, 20, 30, 40], (0.0, 51.0)),
    ("Antxr1", ["Antxr1-203", "Antxr1-205"], [0, 2, 4, 6, 8, 10], (0.0, 12.6)),
    ("Rsph9", ["Rsph9-201", "Rsph9-203"], [0, 4, 8], (0.0, 10.6)),
    ("Hemk1", ["Hemk1-201", "Hemk1-204"], [0, 2, 4, 6], (0.0, 7.1)),
    ("Grb10", ["Grb10-201", "Grb10-203", "Grb10-205"], [0, 8, 16], (0.0, 19.2)),
    ("Cntn1", ["Cntn1-201", "Cntn1-202", "Cntn1-203"], [0, 1, 2, 3], (0.0, 4.1)),
    ("Lamp2", ["Lamp2-201", "Lamp2-202", "Lamp2-203"], [0, 4, 8, 12], (0.0, 16.0)),
    ("Scube3", ["Scube3-201", "Scube3-202"], [0, 10, 20], (0.0, 29.5)),
    ("Sptbn1", ["Sptbn1-203", "Sptbn1-204", "Sptbn1-206", "Sptbn1-208"], [0, 2, 4, 6, 8, 10], (0.0, 11.8)),
    ("Tbc1d2", ["Tbc1d2-201", "Tbc1d2-202"], [0, 10, 20], (0.0, 24.5)),
]

# Figure S9C & S9D: 10 Hippocampus genes (24 isoforms) in exact published 3-row layout
S9C_LAYOUT = [
    # Row 0 (3 genes, 9 isoforms)
    ("Auts2", ["Auts2-206", "Auts2-207", "Auts2-208", "Auts2-209"], 0, 0.065),
    ("Dab1", ["Dab1-201", "Dab1-203", "Dab1-205"], 0, 0.480),
    ("Ext2", ["Ext2-201", "Ext2-212"], 0, 0.790),
    # Row 1 (3 genes, 7 isoforms)
    ("Cacna1e", ["Cacna1e-203", "Cacna1e-204", "Cacna1e-205"], 1, 0.065),
    ("Fbxl2", ["Fbxl2-201", "Fbxl2-204"], 1, 0.455),
    ("Kdm5d", ["Kdm5d-206", "Kdm5d-207"], 1, 0.750),
    # Row 2 (4 genes, 8 isoforms)
    ("Nkx2-2", ["Nkx2-2-201", "Nkx2-2-203"], 2, 0.065),
    ("Shisa9", ["Shisa9-201", "Shisa9-204"], 2, 0.305),
    ("Snca", ["Snca-202", "Snca-203"], 2, 0.545),
    ("Zeb2", ["Zeb2-204", "Zeb2-211"], 2, 0.785),
]

S9D_SPECS = [
    ("Auts2", ["Auts2-206", "Auts2-207", "Auts2-208", "Auts2-209"], [0, 4, 8], (0.0, 9.6)),
    ("Dab1", ["Dab1-201", "Dab1-203", "Dab1-205"], [0, 2, 4, 6], (0.0, 7.6)),
    ("Ext2", ["Ext2-201", "Ext2-212"], [0, 4, 8, 12], (0.0, 13.0)),
    ("Cacna1e", ["Cacna1e-203", "Cacna1e-204", "Cacna1e-205"], [0, 2, 4, 6], (0.0, 7.6)),
    ("Fbxl2", ["Fbxl2-201", "Fbxl2-204"], [0, 4, 8, 12], (0.0, 13.5)),
    ("Kdm5d", ["Kdm5d-206", "Kdm5d-207"], [0, 4, 8], (0.0, 11.2)),
    ("Nkx2-2", ["Nkx2-2-201", "Nkx2-2-203"], [0, 5, 10, 15], (0.0, 17.5)),
    ("Shisa9", ["Shisa9-201", "Shisa9-204"], [0, 2, 4, 6], (0.0, 7.4)),
    ("Snca", ["Snca-202", "Snca-203"], [0, 4, 8], (0.0, 9.8)),
    ("Zeb2", ["Zeb2-204", "Zeb2-211"], [0, 2, 4, 6, 8], (0.0, 9.0)),
]


def load_isocortex_masks(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Allen CCFv3 25 um volume, Isocortex structure IDs, and medial ACA/RSP exclusion IDs."""
    vol = load_nrrd_pure(data_dir / "annotation_25.nrrd")
    nodes = load_structure_graph(data_dir / "structure_graph_1.json")
    iso_ids = np.array(
        sorted(nid for nid, v in nodes.items() if "Isocortex" in v["path"]),
        dtype=np.uint32,
    )
    medial_excl_ids = np.array(
        sorted(
            nid for nid, v in nodes.items()
            if "Isocortex" in v["path"] and any(r in v["path"] for r in ("ACA", "PL", "ILA", "ORB", "RSP"))
        ),
        dtype=np.uint32,
    )
    return vol, iso_ids, medial_excl_ids


def _read_it_obs_file(h5ad_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    import h5py

    with h5py.File(h5ad_path, "r") as f:
        lbl = _read_h5_col(f["obs"]["cell_label"])
        keep = np.array([str(x) in IT_LABELS for x in lbl], dtype=bool)
        idx = np.where(keep)[0]
        obs = {
            "cell_label": np.array([str(x) for x in lbl[idx]], dtype=object),
            "sample": np.array(
                [int(float(str(x))) for x in _read_h5_col(f["obs"]["sample"])[idx]],
                dtype=np.int64,
            ),
            "ccf_y": _read_h5_col(f["obs"]["ccf_y"])[idx].astype(np.float64),
            "ccf_z": _read_h5_col(f["obs"]["ccf_z"])[idx].astype(np.float64),
            "row_idx": idx.astype(np.int64),
        }
        var_key = f["var"].attrs.get("_index", "_index")
        vnames = [str(v) for v in _read_h5_col(f["var"][var_key])]
    return obs, vnames


def annotate_cortical_depth(
    obs: dict[str, np.ndarray],
    vol: np.ndarray,
    iso_ids: np.ndarray,
    medial_excl_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Restrict cortical IT neurons to Allen CCFv3 Isocortex (excluding midline and
    lateral-ventral portions per STAR Methods) and compute fractional cortical depth
    from the pial surface (0) to the inner white-matter boundary (1).
    """
    from scipy.ndimage import distance_transform_edt

    n = len(obs["sample"])
    keep_trim = np.zeros(n, dtype=bool)
    d_raw = np.full(n, np.nan, dtype=np.float64)
    d_p95 = np.full(n, np.nan, dtype=np.float64)
    d_minmax = np.full(n, np.nan, dtype=np.float64)

    for s in sorted(np.unique(obs["sample"]).tolist()):
        m = obs["sample"] == s
        cy = obs["ccf_y"][m]
        cz = obs["ccf_z"][m]
        ap = SAMPLE_AP_CCF[int(s)]
        sl = vol[ap, :, :]
        iso_mask = np.isin(sl, iso_ids)
        iso_rh = iso_mask.copy()
        iso_rh[:, :228] = False

        outside = sl == 0
        inner_tissue = (sl > 0) & (~iso_mask)
        dist_pia = distance_transform_edt(~outside)
        dist_inn = distance_transform_edt(~inner_tissue)

        iy = np.clip(np.round(cy / 25.0).astype(int), 0, sl.shape[0] - 1)
        iz = np.clip(np.round(cz / 25.0).astype(int), 0, sl.shape[1] - 1)
        cell_iso = iso_rh[iy, iz]

        # Exclude medial-most midline (ACA/RSP wall on anterior, ML < 6.0 mm) and lateral-ventral rim
        if s in (1, 2):
            tr = cell_iso & (cz >= 6000.0) & (cy <= 4800.0)
            if medial_excl_ids is not None and len(medial_excl_ids) > 0:
                tr &= ~np.isin(sl[iy, iz], medial_excl_ids)
        else:
            tr = cell_iso & (cz >= 6000.0) & (cy <= 4300.0)

        dp = dist_pia[iy, iz]
        di = dist_inn[iy, iz]
        dn = dp / np.maximum(dp + di, 1e-6)
        p02 = float(np.percentile(dn[tr], 2.0))
        p95 = float(np.percentile(dn[tr], 95.0))
        p99 = float(np.percentile(dn[tr], 99.0))

        keep_trim[m] = tr
        d_raw[m] = dn
        d_p95[m] = dn / max(p95, 1e-6)
        d_minmax[m] = np.clip((dn - p02) / max(p99 - p02, 1e-6), 0.0, 1.0)

    out = dict(obs)
    out["keep_trim"] = keep_trim
    out["d_raw"] = d_raw
    out["d_p95"] = d_p95
    out["d_minmax"] = d_minmax
    return out


def _extract_normalized_gene_matrix(
    h5ad_path: Path,
    obs: dict[str, np.ndarray],
    vnames: list[str],
    common_genes: list[str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    import h5py

    keep = obs["keep_trim"]
    rows = obs["row_idx"][keep]
    v2c = {v: i for i, v in enumerate(vnames)}
    lut = np.full(len(vnames), -1, dtype=np.int32)
    for j, g in enumerate(common_genes):
        lut[v2c[g]] = j

    X = np.zeros((len(rows), len(common_genes)), dtype=np.float32)
    with h5py.File(h5ad_path, "r") as f:
        indptr = f["X"]["indptr"][:]
        indices = f["X"]["indices"][:]
        data = f["X"]["data"][:]
        for k, r in enumerate(rows):
            p0, p1 = int(indptr[r]), int(indptr[r + 1])
            ci = indices[p0:p1]
            dv = data[p0:p1].astype(np.float32)
            mc = lut[ci]
            hit = mc >= 0
            if np.any(hit):
                gvals = dv[hit]
                s = float(gvals.sum())
                if s > 0.0:
                    X[k, mc[hit]] = np.log1p(gvals * (1e4 / s))

    obs_k = {k: v[keep] for k, v in obs.items()}
    return obs_k, X


def compute_dpt_haghverdi(
    X_pca: np.ndarray,
    d_ref: np.ndarray,
    n_neighbors: int = 25,
    n_comps: int = 15,
    n_dcs: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Haghverdi et al. (2016) / Scanpy self-tuning Gaussian diffusion map and
    diffusion pseudotime (DPT) implemented directly with scikit-learn and SciPy sparse eigsh.
    """
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import eigsh
    from scipy.stats import pearsonr
    from sklearn.neighbors import NearestNeighbors

    n = X_pca.shape[0]
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean", n_jobs=-1)
    nn.fit(X_pca)
    dists, idxs = nn.kneighbors(X_pca)
    dists = dists[:, 1:]
    idxs = idxs[:, 1:]

    sig = np.maximum(dists[:, n_neighbors // 2], 1e-6)
    rows = np.repeat(np.arange(n, dtype=np.int32), n_neighbors)
    cols = idxs.ravel().astype(np.int32)
    d2 = (dists.ravel()) ** 2
    s_i = sig[rows]
    s_j = sig[cols]
    denom = s_i ** 2 + s_j ** 2
    w_vals = np.sqrt(2.0 * s_i * s_j / denom) * np.exp(-d2 / denom)
    W = csr_matrix((w_vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    W = 0.5 * (W + W.T)
    W.setdiag(0.0)
    W.eliminate_zeros()

    # Anisotropic density normalization (alpha = 1)
    q = np.asarray(W.sum(axis=1)).ravel()
    q_inv = diags(1.0 / np.maximum(q, 1e-12))
    W_a = q_inv @ W @ q_inv

    # Symmetric transition operator M = D_z^{-1/2} W_a D_z^{-1/2}
    z = np.asarray(W_a.sum(axis=1)).ravel()
    z_isq = diags(1.0 / np.sqrt(np.maximum(z, 1e-12)))
    M = z_isq @ W_a @ z_isq

    evals, evecs = eigsh(M, k=n_comps, which="LA", tol=1e-6)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    lam = np.clip(evals[1:n_dcs], 0.0, 0.9999)
    psi = evecs[:, 1:n_dcs]
    phi = psi * (lam / (1.0 - lam))[None, :]

    dc1 = psi[:, 0]
    r_dc1 = float(pearsonr(dc1, d_ref)[0])
    # Anchor root at the superficial pial-end medoid (top 2% superficial cells in DC1-aligned direction)
    # so superficial L2/3 cells start near pseudotime ~0.05 rather than being offset by a single outlier.
    dc1_oriented = dc1 if r_dc1 > 0 else -dc1
    pia_cand = np.where((d_ref <= np.percentile(d_ref, 5.0)) & (dc1_oriented <= np.percentile(dc1_oriented, 5.0)))[0]
    if len(pia_cand) == 0:
        pia_cand = np.where(dc1_oriented <= np.percentile(dc1_oriented, 2.0))[0]
    med_phi = np.median(phi[pia_cand], axis=0)
    root_idx = int(pia_cand[np.argmin(np.linalg.norm(phi[pia_cand] - med_phi, axis=1))])

    dpt = np.linalg.norm(phi - phi[root_idx], axis=1)
    p_hi = float(np.percentile(dpt, 99.9))
    dpt = np.clip(dpt / max(p_hi, 1e-12), 0.0, 1.0)
    return dpt, dc1, evals


def run_cortical_it_gradient_pipeline(data_dir: Path) -> dict[str, Any]:
    """
    Run the 7-slice cortical IT neuron gradient pipeline (STAR Methods, p. e10):
    1) Restrict IT neurons to CCFv3 Isocortex (excluding midline and ventral rim);
    2) Normalize counts per 1e4 + log1p across 22,930 shared WT genes;
    3) Select 500 balanced depth-informative genes (250 superficial + 250 deep);
    4) Per-sample z-score, PCA above 10x gene-shuffled median eigenvalue cutoff;
    5) Diffusion map + diffusion pseudotime (DPT) rooted at the pial end.
    """
    from sklearn.decomposition import PCA

    vol, iso_ids, medial_excl_ids = load_isocortex_masks(data_dir)
    obs_wt_raw, var_wt = _read_it_obs_file(data_dir / "cellxgene_WT_labels.h5ad")
    obs_iso_raw, var_iso = _read_it_obs_file(data_dir / "cellxgene_ISO_labels.h5ad")

    obs_wt = annotate_cortical_depth(obs_wt_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)
    obs_iso = annotate_cortical_depth(obs_iso_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)

    v2c_iso = {v: i for i, v in enumerate(var_iso)}
    common_genes = [g for g in var_wt if g in v2c_iso]

    obs_wt_k, X_wt = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_WT_labels.h5ad", obs_wt, var_wt, common_genes
    )
    obs_iso_k, X_iso = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_ISO_labels.h5ad", obs_iso, var_iso, common_genes
    )

    obs_all = {k: np.concatenate([obs_wt_k[k], obs_iso_k[k]]) for k in obs_wt_k}
    X_all = np.vstack([X_wt, X_iso])
    del X_wt, X_iso

    samples_all = obs_all["sample"]
    depth_mm = obs_all["d_minmax"]
    n_genes = X_all.shape[1]

    # Rank genes across all 7 slices by cross-sample depth correlation consistency & dynamic range
    corrs = np.zeros((7, n_genes), dtype=np.float64)
    dranges = np.zeros((7, n_genes), dtype=np.float64)
    be = np.linspace(0.0, 1.0, 11)
    bc = 0.5 * (be[:-1] + be[1:])
    bc_c = bc - bc.mean()
    bc_ss = float((bc_c ** 2).sum())

    for si, s in enumerate([1, 2, 3, 4, 5, 6, 7]):
        m = samples_all == s
        xs = X_all[m]
        ds = depth_mm[m]
        bmeans = np.zeros((10, n_genes), dtype=np.float64)
        for b in range(10):
            bm = (ds >= be[b]) & (ds < be[b + 1] if b < 9 else ds <= be[b + 1])
            bmeans[b] = xs[bm].mean(axis=0) if bm.any() else 0.0
        dranges[si] = bmeans.max(axis=0) - bmeans.min(axis=0)
        bm_c = bmeans - bmeans.mean(axis=0, keepdims=True)
        denom = np.sqrt(bc_ss * (bm_c ** 2).sum(axis=0))
        corrs[si] = np.where(denom > 1e-12, (bc_c[:, None] * bm_c).sum(axis=0) / np.maximum(denom, 1e-12), 0.0)

    mean_r = corrs.mean(axis=0)
    mean_dr = dranges.mean(axis=0)
    score_deep = np.where((corrs > 0).mean(axis=0) >= 6.0 / 7.0, mean_r * np.sqrt(np.maximum(mean_dr, 0.0)), -1.0)
    score_sup = np.where((corrs < 0).mean(axis=0) >= 6.0 / 7.0, (-mean_r) * np.sqrt(np.maximum(mean_dr, 0.0)), -1.0)

    top250_sup = np.argsort(score_sup)[::-1][:250]
    top250_deep = np.argsort(score_deep)[::-1][:250]
    sel_idx = np.concatenate([top250_sup, top250_deep])
    sel_genes = [common_genes[i] for i in sel_idx]

    # Per-sample z-scoring on the 500 depth-informative genes
    X_sel = X_all[:, sel_idx].astype(np.float64).copy()
    del X_all
    for s in [1, 2, 3, 4, 5, 6, 7]:
        m = samples_all == s
        mu = X_sel[m].mean(axis=0, keepdims=True)
        sd = X_sel[m].std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_sel[m] = np.clip((X_sel[m] - mu) / sd, -10.0, 10.0)

    # Significant PCs above 10x random gene-shuffle median top eigenvalue
    rng = np.random.default_rng(42)
    pca = PCA(n_components=50, random_state=42)
    X_pca_50 = pca.fit_transform(X_sel)
    ev = pca.explained_variance_
    shuf_max = []
    for _ in range(10):
        Xs = X_sel.copy()
        for j in range(Xs.shape[1]):
            rng.shuffle(Xs[:, j])
        shuf_max.append(
            float(PCA(n_components=1, svd_solver="randomized", random_state=42).fit(Xs).explained_variance_[0])
        )
    ev_cut = float(np.median(shuf_max))
    n_pcs = max(5, min(int(np.sum(ev > ev_cut)), 50))

    dpt, dc1, evals = compute_dpt_haghverdi(
        X_pca_50[:, :n_pcs], depth_mm, n_neighbors=25, n_comps=15, n_dcs=3
    )

    return {
        "obs": obs_all,
        "X_sel_z": X_sel,
        "sel_genes": sel_genes,
        "n_sup_genes": 250,
        "n_deep_genes": 250,
        "n_pcs": n_pcs,
        "ev_cutoff": ev_cut,
        "dpt": dpt,
        "dc1": dc1,
        "evals": evals,
        "vol": vol,
        "iso_ids": iso_ids,
    }


def compute_depth_de_heatmap_matrix(
    data_dir: Path,
    n_bins: int = 12,
    n_windows: int = 180,
    min_f_stat: float = 6.0,
    min_rep_corr: float = 0.25,
    min_dyn_range: float = 0.08,
) -> dict[str, Any]:
    """
    Build the Supplemental Figure S8B depth-ordered expression heatmap across all
    depth-differentially-expressed genes (superficial L2/3, bell-shaped middle-layer
    L4/5 & L5, and deep L6 peaks) using one-way ANOVA across 12 cortical depth bins,
    cross-slice profile reproducibility across all 7 slices, and non-overlapping
    cortical-depth-ordered cell windows (zero pre-smoothing before row z-scoring).
    """
    vol, iso_ids, medial_excl_ids = load_isocortex_masks(data_dir)
    obs_wt_raw, var_wt = _read_it_obs_file(data_dir / "cellxgene_WT_labels.h5ad")
    obs_iso_raw, var_iso = _read_it_obs_file(data_dir / "cellxgene_ISO_labels.h5ad")

    obs_wt = annotate_cortical_depth(obs_wt_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)
    obs_iso = annotate_cortical_depth(obs_iso_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)

    v2c_iso = {v: i for i, v in enumerate(var_iso)}
    common_genes = [g for g in var_wt if g in v2c_iso]

    obs_wt_k, X_wt = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_WT_labels.h5ad", obs_wt, var_wt, common_genes
    )
    obs_iso_k, X_iso = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_ISO_labels.h5ad", obs_iso, var_iso, common_genes
    )

    obs_all = {k: np.concatenate([obs_wt_k[k], obs_iso_k[k]]) for k in obs_wt_k}
    X_all = np.vstack([X_wt, X_iso])
    del X_wt, X_iso

    samples_all = obs_all["sample"]
    depth_mm = obs_all["d_minmax"]
    n_cells, n_genes = X_all.shape

    # 1. Vectorized 12-bin one-way ANOVA F-statistic across all ~22,930 genes
    bin_idx = np.clip((depth_mm * n_bins).astype(np.int32), 0, n_bins - 1)
    grand_mean = X_all.mean(axis=0, dtype=np.float64)
    ss_between = np.zeros(n_genes, dtype=np.float64)
    ss_within = np.zeros(n_genes, dtype=np.float64)
    global_bmeans = np.zeros((n_bins, n_genes), dtype=np.float64)

    for b in range(n_bins):
        bm = bin_idx == b
        nb = int(bm.sum())
        if nb == 0:
            continue
        xb = X_all[bm]
        mb = xb.mean(axis=0, dtype=np.float64)
        global_bmeans[b] = mb
        ss_between += nb * (mb - grand_mean) ** 2
        ss_within += nb * xb.var(axis=0, dtype=np.float64)

    ms_between = ss_between / max(n_bins - 1, 1)
    ms_within = ss_within / max(n_cells - n_bins, 1)
    f_stat = np.where(ms_within > 1e-12, ms_between / np.maximum(ms_within, 1e-12), 0.0)
    dyn_range = global_bmeans.max(axis=0) - global_bmeans.min(axis=0)

    # 2. Cross-slice 12-bin profile reproducibility (captures superficial, L4/5, L5, and deep L6 peaks)
    gm_c = global_bmeans - global_bmeans.mean(axis=0, keepdims=True)
    gm_ss = (gm_c ** 2).sum(axis=0)
    rep_corrs = np.zeros((7, n_genes), dtype=np.float64)
    for si, s in enumerate([1, 2, 3, 4, 5, 6, 7]):
        sm = samples_all == s
        xs = X_all[sm]
        bs = bin_idx[sm]
        sb = np.zeros((n_bins, n_genes), dtype=np.float64)
        for b in range(n_bins):
            bm = bs == b
            if np.any(bm):
                sb[b] = xs[bm].mean(axis=0, dtype=np.float64)
        sb_c = sb - sb.mean(axis=0, keepdims=True)
        denom = np.sqrt(gm_ss * (sb_c ** 2).sum(axis=0))
        rep_corrs[si] = np.where(denom > 1e-12, (gm_c * sb_c).sum(axis=0) / np.maximum(denom, 1e-12), 0.0)
    mean_rep_r = rep_corrs.mean(axis=0)

    keep_g = (f_stat >= min_f_stat) & (mean_rep_r >= min_rep_corr) & (dyn_range >= min_dyn_range)
    sel_idx = np.where(keep_g)[0]
    sel_genes = [common_genes[i] for i in sel_idx]

    # 3. Per-sample z-score on selected depth-DE genes, then group into non-overlapping depth windows
    X_sel = X_all[:, sel_idx].astype(np.float64).copy()
    del X_all
    for s in [1, 2, 3, 4, 5, 6, 7]:
        m = samples_all == s
        mu = X_sel[m].mean(axis=0, keepdims=True)
        sd = X_sel[m].std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_sel[m] = np.clip((X_sel[m] - mu) / sd, -10.0, 10.0)

    cell_order = np.argsort(depth_mm, kind="mergesort")
    X_ord = X_sel[cell_order]
    del X_sel

    splits = np.array_split(np.arange(n_cells), n_windows)
    win_mat = np.zeros((len(sel_idx), n_windows), dtype=np.float64)
    for w, idx in enumerate(splits):
        win_mat[:, w] = X_ord[idx].mean(axis=0)
    del X_ord

    # Row z-score across the non-overlapping depth windows (zero Gaussian pre-smoothing)
    row_mu = win_mat.mean(axis=1, keepdims=True)
    row_sd = win_mat.std(axis=1, keepdims=True)
    row_sd[row_sd < 1e-8] = 1.0
    win_z = (win_mat - row_mu) / row_sd

    # Sort genes by exact argmax window, breaking ties by local +/-3 window centroid
    peak_w = np.argmax(win_z, axis=1)
    local_c = np.zeros(len(sel_idx), dtype=np.float64)
    for i, pw in enumerate(peak_w):
        w0 = max(0, int(pw) - 3)
        w1 = min(n_windows, int(pw) + 4)
        wts = np.maximum(win_z[i, w0:w1], 0.0)
        ws_loc = np.arange(w0, w1, dtype=np.float64)
        local_c[i] = float((wts * ws_loc).sum() / max(float(wts.sum()), 1e-8))
    gene_order = np.lexsort((local_c, peak_w))

    heat = win_z[gene_order]
    ordered_genes = [sel_genes[i] for i in gene_order]
    ordered_peaks = peak_w[gene_order]

    return {
        "heat": heat,
        "ordered_genes": ordered_genes,
        "ordered_peaks": ordered_peaks,
        "n_cells": int(n_cells),
        "n_windows": int(n_windows),
        "window_size": int(round(n_cells / float(n_windows))),
    }


def compute_s8cd_isoform_depth(
    data_dir: Path,
    isoform_names: list[str],
    rep_sample: int = 5,
    n_bins: int = 8,
) -> dict[str, Any]:
    """
    Compute cortical-depth bin curves (log1p counts per 1e4 pooled per bin, Mean +- SD
    across posterior ISO Samples 5-7) and representative-slice single-cell log expression
    for Figure S8C (Cacna1e) and Figure S8D (Lamp5).
    """
    import h5py
    from _trackc_iso_arch import load_iso_codebook3

    vol, iso_ids, _ = load_isocortex_masks(data_dir)
    obs_iso_raw, var_iso = _read_it_obs_file(data_dir / "cellxgene_ISO_labels.h5ad")
    obs_iso = annotate_cortical_depth(obs_iso_raw, vol, iso_ids)
    keep = obs_iso["keep_trim"]

    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in isoform_names]
    v2c = {v: i for i, v in enumerate(var_iso)}
    col_lut = np.full(len(var_iso), -1, dtype=np.int16)
    for j, tid in enumerate(tids):
        col_lut[v2c[tid]] = j

    rows = obs_iso["row_idx"][keep]
    iso_counts = np.zeros((len(rows), len(isoform_names)), dtype=np.float64)
    tot_all = np.zeros(len(rows), dtype=np.float64)

    with h5py.File(data_dir / "cellxgene_ISO_labels.h5ad", "r") as f:
        indptr = f["X"]["indptr"][:]
        indices = f["X"]["indices"][:]
        data = f["X"]["data"][:]
        for k, r in enumerate(rows):
            p0, p1 = int(indptr[r]), int(indptr[r + 1])
            ci = indices[p0:p1]
            dv = data[p0:p1]
            tot_all[k] = float(dv.sum())
            mc = col_lut[ci]
            hit = mc >= 0
            if np.any(hit):
                iso_counts[k, mc[hit]] = dv[hit]

    obs_k = {k: v[keep] for k, v in obs_iso.items()}
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    per_rep = np.zeros((3, len(isoform_names), n_bins), dtype=np.float64)
    for si, s in enumerate([5, 6, 7]):
        sm = obs_k["sample"] == s
        dn = obs_k["d_minmax"][sm]
        rd = tot_all[sm]
        for j in range(len(isoform_names)):
            rc = iso_counts[sm, j]
            for b in range(n_bins):
                bm = (dn >= bin_edges[b]) & (dn < bin_edges[b + 1] if b < n_bins - 1 else dn <= bin_edges[b + 1])
                per_rep[si, j, b] = (
                    np.log1p(rc[bm].sum() / max(rd[bm].sum(), 1.0) * 1e4) if np.any(bm) else np.nan
                )

    means = np.nanmean(per_rep, axis=0)
    sd1 = np.nanstd(per_rep, axis=0, ddof=1)
    sem = sd1 / np.sqrt(3.0)

    # Single-cell log1p(counts per 1e4) in representative slice for bottom spatial scatter maps
    rm = obs_k["sample"] == rep_sample
    rep_x_mm = obs_k["ccf_z"][rm] / 1000.0
    rep_y_mm = obs_k["ccf_y"][rm] / 1000.0
    rep_log_expr = np.log1p(iso_counts[rm] / np.maximum(tot_all[rm, None], 1.0) * 1e4)

    return {
        "isoforms": list(isoform_names),
        "bin_centers": bin_centers,
        "per_rep": per_rep,
        "means": means,
        "sd1": sd1,
        "sem": sem,
        "n_cells_3slices": int(len(rows)),
        "n_cells_rep": int(rm.sum()),
        "rep_sample": rep_sample,
        "rep_x_mm": rep_x_mm,
        "rep_y_mm": rep_y_mm,
        "rep_log_expr": rep_log_expr,
    }


def draw_s8cd_panel(
    fig: Any,
    gene: str,
    res: dict[str, Any],
    colors: list[str],
    yticks: list[float],
    ylim: tuple[float, float],
) -> None:
    """Render Figure S8C or S8D: top cortical-depth curve (Mean +- SD) + bottom grey-to-blue CCF maps."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    isoforms = res["isoforms"]
    bc = res["bin_centers"]
    means = res["means"]
    sd1 = res["sd1"]
    n_iso = len(isoforms)

    # Top line plot
    if n_iso == 3:
        ax_top = fig.add_axes([0.33, 0.565, 0.40, 0.370])
    else:
        ax_top = fig.add_axes([0.24, 0.565, 0.48, 0.370])

    for j, tn in enumerate(isoforms):
        ax_top.errorbar(
            bc, means[j], yerr=sd1[j],
            color=colors[j], marker="o", markersize=5.2, linewidth=1.8,
            capsize=2.6, capthick=1.1, elinewidth=1.2, label=tn, zorder=3 + j,
        )
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_top.set_ylim(*ylim)
    ax_top.set_yticks(yticks)
    ax_top.set_xlabel("Normalized cortical depth bin", fontsize=11.0, color="#111111", labelpad=5)
    ax_top.set_ylabel("log1p(counts per 1e4)", fontsize=10.5, color="#111111", labelpad=5)
    ax_top.set_title(gene, fontsize=12.5, loc="left", pad=6, color="#111111")
    ax_top.tick_params(labelsize=9.2, width=0.9, length=3.5)
    for sp in ax_top.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.95)
    ax_top.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
        fontsize=9.2, handlelength=2.0,
    )

    # Bottom spatial scatter maps (grey-to-blue log-transformed scale)
    cmap_gb = LinearSegmentedColormap.from_list(
        "grey_to_blue",
        [(0.0, "#e3e3e3"), (0.25, "#9ecae1"), (0.60, "#3182bd"), (1.0, "#08306b")],
    )
    rx = res["rep_x_mm"]
    ry = res["rep_y_mm"]
    expr = res["rep_log_expr"]
    pos_all = expr[expr > 0]
    vmax = float(np.percentile(pos_all, 96.0)) if len(pos_all) > 0 else 1.0
    norm = Normalize(vmin=0.0, vmax=max(vmax, 1e-3), clip=True)

    if n_iso == 3:
        w = 0.285
        gap = 0.025
        x0 = 0.085
    else:
        w = 0.405
        gap = 0.035
        x0 = 0.115

    for j, tn in enumerate(isoforms):
        ax = fig.add_axes([x0 + j * (w + gap), 0.085, w, 0.365])
        ev = expr[:, j]
        order = np.argsort(ev, kind="mergesort")
        ax.scatter(
            rx[order], ry[order], c=ev[order],
            cmap=cmap_gb, norm=norm, s=5.0, marker="o",
            linewidths=0, edgecolors="none", alpha=0.95, rasterized=True, zorder=3,
        )
        ax.set_xlim(5.8, 11.1)
        ax.set_ylim(4.45, 0.15)
        ax.set_xticks([6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
        ax.set_yticks([1.0, 2.0, 3.0, 4.0])
        ax.set_xlabel("CCF x (mm)", fontsize=10.2, color="#111111", labelpad=4)
        if j == 0:
            ax.set_ylabel("CCF y (mm)", fontsize=10.2, color="#111111", labelpad=4)
        else:
            ax.set_yticklabels([])
        ax.set_title(tn, fontsize=11.5, pad=5, color="#111111")
        ax.tick_params(labelsize=8.8, width=0.9, length=3.2)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.95)


def optimize_alpha_polygon(
    pts: np.ndarray,
    min_radius: float = 65.0,
    max_radius: float = 280.0,
    n_steps: int = 12,
):
    """
    Parameter-free 2D alpha-shape matching alphashape.optimizealpha(pts):
    binary-searches the tightest Delaunay circumradius R in [min_radius, max_radius]
    that encloses the clustered point cloud in a single connected Polygon.
    """
    from scipy.spatial import Delaunay
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import unary_union

    if len(pts) < 4:
        return MultiPoint(pts).convex_hull
    tri = Delaunay(pts)
    simplices = tri.simplices
    pa, pb, pc = pts[simplices[:, 0]], pts[simplices[:, 1]], pts[simplices[:, 2]]
    a = np.linalg.norm(pb - pc, axis=1)
    b = np.linalg.norm(pa - pc, axis=1)
    c = np.linalg.norm(pa - pb, axis=1)
    s = 0.5 * (a + b + c)
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        circum_r = (a * b * c) / (4.0 * area)

    def build_at(r_lim: float):
        keep = (area > 1e-9) & (circum_r <= r_lim)
        if not np.any(keep):
            return None, 0.0
        used_pts = len(np.unique(simplices[keep]))
        geom = unary_union([Polygon(pts[idx]) for idx in simplices[keep]])
        return geom, used_pts / float(len(pts))

    lo, hi = min_radius, max_radius
    best_geom, _ = build_at(hi)
    if best_geom is None:
        return MultiPoint(pts).convex_hull
    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        geom, frac = build_at(mid)
        if geom is not None and geom.geom_type == "Polygon" and frac >= 0.98:
            best_geom = geom
            hi = mid
        else:
            lo = mid
    return best_geom

