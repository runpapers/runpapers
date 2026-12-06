# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "networkx>=3.2",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "pydeseq2>=0.4",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
#   "zstandard>=0.22",
#   "lz4>=4.3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 5E-H: De novo Astrocyte dorsal-vs-ventral GSEA, TGFB/SMO UCell, and marker genes."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    ZONE_COLORS,
    _fast_desc_avg_ranks_int,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
)
from _qs_reader import read_seurat_qs

HIGHLIGHT_TERMS = {
    "GOBP_ATP_SYNTHESIS_COUPLED_ELECTRON_TRANSPORT": "ATP Synthesis Coupled\nElectron Transport",
    "GOBP_REGULATION_OF_CELLULAR_RESPONSE_TO_TRANSFORMING_GROWTH_FACTOR_BETA_STIMULUS": "Regulation of Cellular\nResponse to TGFB Stimulus",
    "GOBP_SMOOTHENED_SIGNALING_PATHWAY": "Smoothened\nSignaling",
}
GENES_5H = ["TGFB2", "TGFBR3", "SMO", "PTCH1"]
DCVP_ORDER = ["D", "C", "V", "P"]


def parse_gmt(path: Path) -> dict[str, list[str]]:
    gs: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            gs[parts[0]] = parts[2:]
    return gs


def cluster_astrocytes_snn_louvain(
    harmony_emb: np.ndarray,
    spatial_nn_zone: pd.Series,
    k: int = 20,
    prune: float = 1.0 / 15.0,
    resolution: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    """Seurat SNN (k=20, Jaccard >= 1/15 on Harmony 1:30) + Louvain 4-cluster D/C/V/P assignment."""
    n = len(harmony_emb)
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=4).fit(harmony_emb)
    idx = nn.kneighbors(harmony_emb, return_distance=False)
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = idx.ravel().astype(np.int32)
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    snn = (adj @ adj.T).tocoo()
    mask = snn.row < snn.col
    r, c, shared = snn.row[mask], snn.col[mask], snn.data[mask]
    jacc = shared / (2.0 * k - shared)
    keep = jacc >= prune
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_weighted_edges_from(
        zip(r[keep].tolist(), c[keep].tolist(), jacc[keep].astype(np.float64).tolist())
    )
    comms = sorted(
        nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed),
        key=len,
        reverse=True,
    )
    # Merge <50-cell singletons into nearest major cluster centroid (Seurat group.singletons=TRUE)
    major = [comm for comm in comms if len(comm) >= 50]
    lbl = np.full(n, -1, dtype=np.int32)
    centroids = []
    for ci, nodes in enumerate(major):
        n_idx = list(nodes)
        lbl[n_idx] = ci
        centroids.append(harmony_emb[n_idx].mean(axis=0))
    centroids_arr = np.vstack(centroids)
    minor_idx = np.where(lbl < 0)[0]
    if len(minor_idx) > 0:
        d2 = np.sum((harmony_emb[minor_idx, None, :] - centroids_arr[None, :, :]) ** 2, axis=2)
        lbl[minor_idx] = np.argmin(d2, axis=1)

    # Map the 4 major clusters to D (Z1), C (Z2+Z3), V (Z4), P (Z5+Z6) via optimal spatial enrichment
    zn = spatial_nn_zone.astype(str).to_numpy()
    valid_z = np.isin(zn, ["1", "2", "3", "4", "5", "6"])
    top4 = list(range(min(4, len(major))))
    target_sets = [{"1"}, {"2", "3"}, {"4"}, {"5", "6"}]
    smat = np.zeros((len(top4), 4), dtype=np.float64)
    for ci_idx, cid in enumerate(top4):
        cm = (lbl == cid) & valid_z
        tot = max(int(cm.sum()), 1)
        for ti, tset in enumerate(target_sets):
            smat[ci_idx, ti] = float(np.isin(zn[cm], list(tset)).sum()) / tot
    ri, ci = linear_sum_assignment(-smat)
    cid_map = {int(top4[row_i]): DCVP_ORDER[int(col_i)] for row_i, col_i in zip(ri, ci)}
    return np.array([cid_map.get(int(cid), "Other") for cid in lbl], dtype=object)


def _multilevel_es_pval(
    abs_w: np.ndarray,
    k: int,
    es_obs: float,
    positive: bool,
    n_samples: int = 400,
    n_steps: int = 35,
    max_levels: int = 150,
    seed: int = 42,
) -> float:
    """Adaptive multilevel splitting (fgseaMultilevel-equivalent) for extreme GSEA tail p-values."""
    rng = np.random.default_rng(seed)
    n_tot = len(abs_w)
    inv_miss = 1.0 / (n_tot - k)
    target = es_obs if positive else -es_obs

    def calc_es_batch(H: np.ndarray) -> np.ndarray:
        Hs = np.sort(H, axis=1)
        hw = abs_w[Hs]
        nr = np.maximum(hw.sum(axis=1, keepdims=True), 1e-12)
        cum_hit = np.cumsum(hw, axis=1) / nr
        miss_before = (Hs - np.arange(k)[None, :]) * inv_miss
        if positive:
            return np.max(cum_hit - miss_before, axis=1)
        prev_hit = np.concatenate([np.zeros((len(H), 1)), cum_hit[:, :-1]], axis=1)
        return np.max(miss_before - prev_hit, axis=1)

    H = np.empty((n_samples, k), dtype=np.int32)
    for i in range(n_samples):
        H[i] = rng.choice(n_tot, size=k, replace=False)
    es = calc_es_batch(H)

    log_p = 0.0
    half = n_samples // 2
    row_arange = np.arange(n_samples)
    for _ in range(max_levels):
        n_ge = int(np.sum(es >= target))
        if n_ge >= half:
            # Conditional-on-sign fgsea convention: multiply unconditional tail by 2 (capped at 1)
            return float(min(1.0, 2.0 * np.exp(log_p) * (n_ge / n_samples)))
        thr = float(np.median(es))
        keep = np.where(es >= thr)[0]
        if len(keep) < 10:
            break
        log_p += np.log(len(keep) / n_samples)
        pick = keep[rng.integers(0, len(keep), size=n_samples)]
        H = H[pick].copy()
        es = es[pick].copy()
        for _step in range(n_steps):
            slot = rng.integers(0, k, size=n_samples)
            new_g = rng.integers(0, n_tot, size=n_samples, dtype=np.int32)
            dup = np.any(H == new_g[:, None], axis=1)
            H_prop = H.copy()
            H_prop[row_arange, slot] = new_g
            es_prop = calc_es_batch(H_prop)
            acc = (~dup) & (es_prop >= thr)
            H[acc] = H_prop[acc]
            es[acc] = es_prop[acc]
    n_ge = int(np.sum(es >= target))
    return float(min(1.0, max(1e-50, 2.0 * np.exp(log_p) * max(n_ge, 0.5) / n_samples)))


def run_preranked_gsea(
    ranked_genes: np.ndarray,
    ranked_stats: np.ndarray,
    gene_sets: dict[str, list[str]],
    n_perm: int = 25000,
    seed: int = 42,
) -> pd.DataFrame:
    """Weighted preranked GSEA (p=1, fgseaMultilevel-equivalent) with STAR Methods 50-230 GMT filter."""
    n_tot = len(ranked_genes)
    abs_w = np.abs(ranked_stats)
    g2r = {g: i for i, g in enumerate(ranked_genes)}

    set_hits: dict[str, np.ndarray] = {}
    for gs, glist in gene_sets.items():
        if not (50 <= len(glist) <= 230):
            continue
        hits = np.sort([g2r[g] for g in glist if g in g2r])
        if len(hits) >= 50:
            set_hits[gs] = hits

    obs_rows = {}
    for gs, hits in set_hits.items():
        nh = len(hits)
        hw = abs_w[hits]
        nr = float(hw.sum())
        if nr <= 0.0:
            continue
        inc = np.full(n_tot, -1.0 / (n_tot - nh), dtype=np.float64)
        inc[hits] = hw / nr
        cs = np.cumsum(inc)
        i_max = int(np.argmax(cs))
        i_min = int(np.argmin(cs))
        mx, mn = float(cs[i_max]), float(cs[i_min])
        if abs(mx) >= abs(mn):
            es = mx
            le_hits = hits[hits <= i_max]
        else:
            es = mn
            le_hits = hits[hits >= i_min]
        obs_rows[gs] = (es, nh, [str(ranked_genes[i]) for i in le_hits])

    rng = np.random.default_rng(seed)
    null_cache: dict[int, tuple[np.ndarray, float, float]] = {}

    def get_null(sz: int) -> tuple[np.ndarray, float, float]:
        bin_sz = max(15, int(round(sz / 5.0) * 5))
        if bin_sz in null_cache:
            return null_cache[bin_sz]
        h = np.sort(rng.integers(0, n_tot, size=(n_perm, bin_sz)), axis=1)
        hw = abs_w[h]
        nr = np.maximum(hw.sum(axis=1, keepdims=True), 1e-12)
        cum_hit = np.cumsum(hw, axis=1) / nr
        prev_hit = np.concatenate([np.zeros((n_perm, 1)), cum_hit[:, :-1]], axis=1)
        inv_miss = 1.0 / (n_tot - bin_sz)
        miss_before = (h - np.arange(bin_sz)[None, :]) * inv_miss
        mx = np.max(cum_hit - miss_before, axis=1)
        mn = np.min(prev_hit - miss_before, axis=1)
        es_null = np.where(np.abs(mx) >= np.abs(mn), mx, mn)
        pos_mean = float(np.mean(es_null[es_null > 0])) if np.any(es_null > 0) else 1.0
        neg_mean = float(np.mean(np.abs(es_null[es_null < 0]))) if np.any(es_null < 0) else 1.0
        null_cache[bin_sz] = (es_null, pos_mean, neg_mean)
        return null_cache[bin_sz]

    records = []
    for idx_gs, (gs, (es, nh, le_genes)) in enumerate(obs_rows.items()):
        es_null, pos_mean, neg_mean = get_null(nh)
        if es >= 0.0:
            nes = es / max(pos_mean, 1e-8)
            pos_null = es_null[es_null > 0]
            k_ext = int(np.sum(pos_null >= es))
            if k_ext >= 10:
                pval = (k_ext + 1.0) / (len(pos_null) + 1.0)
            else:
                pval = _multilevel_es_pval(abs_w, nh, es, positive=True, seed=seed + idx_gs)
            direction = "positive"
        else:
            nes = es / max(neg_mean, 1e-8)
            neg_null = np.abs(es_null[es_null < 0])
            aes = abs(es)
            k_ext = int(np.sum(neg_null >= aes))
            if k_ext >= 10:
                pval = (k_ext + 1.0) / (len(neg_null) + 1.0)
            else:
                pval = _multilevel_es_pval(abs_w, nh, es, positive=False, seed=seed + idx_gs)
            direction = "negative"
        records.append(
            {
                "gs_name": gs,
                "ES": es,
                "NES": nes,
                "pval": pval,
                "size": nh,
                "LE_size": len(le_genes),
                "direction": direction,
                "LE_genes": le_genes,
            }
        )

    out_df = pd.DataFrame(records)
    _, out_df["padj"], _, _ = multipletests(out_df["pval"].to_numpy(), method="fdr_bh")
    return out_df


def prune_leading_edge(df: pd.DataFrame) -> pd.DataFrame:
    """STAR Methods LE overlap network consolidation with iterative batch hub (degree > 12) removal."""
    status = {gs: "not_significant" for gs in df["gs_name"]}
    sig = df[(df["padj"] < 0.05) & (df["NES"].abs() >= 1.0)]
    for direction in ("positive", "negative"):
        sub = sig[sig["direction"] == direction]
        if len(sub) == 0:
            continue
        le_map = {r["gs_name"]: set(r["LE_genes"]) for _, r in sub.iterrows()}
        meta = sub.set_index("gs_name").to_dict(orient="index")
        G = nx.Graph()
        for g in le_map:
            G.add_node(g)
        names = list(le_map.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                ov = len(le_map[a] & le_map[b]) / max(min(len(le_map[a]), len(le_map[b])), 1)
                if ov > 0.21:
                    G.add_edge(a, b)
        while True:
            hubs = [n for n, d in G.degree() if d > 12]
            if not hubs:
                break
            for h in hubs:
                status[h] = "hub"
            G.remove_nodes_from(hubs)
        for comp_nodes in nx.connected_components(G):
            winner = sorted(
                comp_nodes,
                key=lambda n: (-G.degree(n), meta[n]["padj"], -abs(meta[n]["NES"])),
            )[0]
            for n in comp_nodes:
                status[n] = "kept" if n == winner else "pruned"
    out = df.copy()
    out["pruning_status"] = out["gs_name"].map(status)
    return out


def compute_ucell_exact(
    counts_gxc: sp.csc_matrix,
    features: list[str],
    sigs: dict[str, list[str]],
    max_rank: int = 1500,
) -> pd.DataFrame:
    """Exact UCell v2.6.2 u_stat on sparse integer counts (genes x cells)."""
    f2i = {g: i for i, g in enumerate(features)}
    sig_idx = {
        k: np.array([f2i[g] for g in v if g in f2i], dtype=np.int64) for k, v in sigs.items()
    }
    x_csr = counts_gxc.T.tocsr()
    n_cells = x_csr.shape[0]
    out = {k: np.zeros(n_cells, dtype=np.float64) for k in sigs}
    indptr, indices, data = x_csr.indptr, x_csr.indices, x_csr.data
    cap = float(max_rank + 1)

    for ci in range(n_cells):
        s, e = indptr[ci], indptr[ci + 1]
        if e == s:
            continue
        cols = indices[s:e]
        vals = data[s:e]
        rks = _fast_desc_avg_ranks_int(vals)
        keep = rks <= max_rank
        if not np.any(keep):
            continue
        rk_map = dict(zip(cols[keep].tolist(), rks[keep].tolist()))
        for k, sidx in sig_idx.items():
            n_g = len(sidx)
            if n_g == 0:
                continue
            r_sum = 0.0
            any_sig = False
            for gi in sidx:
                r = rk_map.get(int(gi))
                if r is not None:
                    r_sum += r
                    any_sig = True
                else:
                    r_sum += cap
            if any_sig:
                r_min = n_g * (n_g + 1.0) / 2.0
                out[k][ci] = max(0.0, 1.0 - (r_sum - r_min) / (n_g * float(max_rank)))
    return pd.DataFrame(out)


def holm_15_stars_vs_z1(piv: pd.DataFrame) -> dict[int, str]:
    all_p, keys = [], []
    for z1 in range(1, 7):
        for z2 in range(z1 + 1, 7):
            pair = piv[[z1, z2]].dropna()
            _, p = stats.ttest_rel(pair[z1], pair[z2])
            all_p.append(float(p))
            keys.append((z1, z2))
    _, qvals, _, _ = multipletests(all_p, method="holm")
    qmap = dict(zip(keys, qvals))
    return {
        z: ("***" if qmap[(1, z)] < 1e-3 else "**" if qmap[(1, z)] < 1e-2 else "*" if qmap[(1, z)] < 0.05 else "")
        for z in range(2, 7)
    }


def p_to_stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def map_double_broken_x_5e(nes: np.ndarray) -> np.ndarray:
    """Double-broken x mapping: [-2.0..-1.5] | gap | [1.5..2.15] | gap | [2.80..3.15]."""
    out = np.empty_like(nes, dtype=np.float64)
    for i, v in enumerate(nes):
        if v <= -1.5:
            out[i] = v + 1.38
        elif v <= 1.5:
            out[i] = v * 0.08
        elif v <= 2.15:
            out[i] = v - 1.38
        elif v <= 2.80:
            out[i] = 0.77 + (v - 2.15) * (0.14 / 0.65)
        else:
            out[i] = 0.91 + (v - 2.80)
    return out


def map_broken_y_5e(neglog10: np.ndarray, top_min: float = 22.5, top_max: float = 26.5) -> np.ndarray:
    """Broken y mapping: [0..6.2] linear | gap | [top_min..top_max] -> [6.7..7.95]."""
    out = np.empty_like(neglog10, dtype=np.float64)
    for i, v in enumerate(neglog10):
        if v <= 6.2:
            out[i] = v
        else:
            frac = np.clip((v - top_min) / max(top_max - top_min, 1.0), 0.14, 0.94)
            out[i] = 6.7 + frac * 1.25
    return out


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig5efgh")

    # 1. Load Astrocyte_GM.qs (all 54,929 GM astrocytes + Harmony embedding)
    sd = read_seurat_qs(
        data_dir / "Astrocyte_GM.qs",
        load_layers={"counts", "data"},
        load_reductions=True,
        skip_misc=True,
    )
    md = sd.meta_data
    harmony_30 = np.asarray(sd.reductions["harmony"][0][:, :30], dtype=np.float32)
    donors_all = md["donor"].astype(str).to_numpy()
    z_num_all = pd.to_numeric(md["Spatial_NN_Zone"], errors="coerce")
    counts_all = sd.counts
    data_all = sd.data
    features = sd.features
    f2i = {g: i for i, g in enumerate(features)}

    # 2. Reconstruct 4 intrinsic astrocyte subtypes (D, C, V, P) via Seurat SNN-Louvain
    dcvp_all = cluster_astrocytes_snn_louvain(
        harmony_30, md["Spatial_NN_Zone"], k=20, prune=1.0 / 15.0, resolution=0.25, seed=42
    )
    del sd, md, harmony_30
    gc.collect()

    # 3. De novo Dorsal (D) vs Ventral (V) PyDESeq2 (~ donor + zone_cat across 38 pseudobulks)
    dv_mask = np.isin(dcvp_all, ["D", "V"])
    dv_idx = np.where(dv_mask)[0]
    donors_dv = donors_all[dv_idx]
    clusters_dv = dcvp_all[dv_idx]
    dz = np.array([f"{d}_{c}" for d, c in zip(donors_dv, clusters_dv)])
    grps = sorted(np.unique(dz).tolist())
    g2i = {g: i for i, g in enumerate(grps)}
    rg = np.array([g2i[x] for x in dz], dtype=np.int32)
    g_mat = sp.csr_matrix(
        (np.ones(len(rg), dtype=np.float64), (np.arange(len(rg)), rg)),
        shape=(len(rg), len(grps)),
    )
    pb_counts = np.asarray((counts_all[:, dv_idx] @ g_mat).todense(), dtype=np.int64).T
    pb_df = pd.DataFrame(pb_counts, index=grps, columns=features)
    pb_meta = pd.DataFrame(
        {
            "donor": [g.rsplit("_", 1)[0] for g in grps],
            "zone_cat": [g.rsplit("_", 1)[1] for g in grps],
        },
        index=grps,
    )
    keep_genes = (np.asarray(counts_all.sum(axis=1)).ravel() >= 50) & (pb_df.sum(axis=0).to_numpy() > 0)
    pb_f = pb_df.loc[:, keep_genes]
    dds = DeseqDataSet(
        counts=pb_f,
        metadata=pb_meta,
        design="~ donor + zone_cat",
        inference=DefaultInference(n_cpus=4),
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(
        dds,
        contrast=["zone_cat", "D", "V"],
        inference=DefaultInference(n_cpus=4),
        quiet=True,
    )
    ds.summary()
    res_df = ds.results_df.dropna(subset=["stat"]).sort_values("stat", ascending=False)

    # 4. De novo GSEA on MSigDB v2025.1.Hs (50-230 GMT filter) + multilevel tail + LE pruning
    gmt = parse_gmt(data_dir / "c5.go.bp.v2025.1.Hs.symbols.gmt")
    gsea_raw = run_preranked_gsea(
        res_df.index.to_numpy(),
        res_df["stat"].to_numpy(dtype=np.float64),
        gmt,
        n_perm=25000,
        seed=42,
    )
    gsea_df = prune_leading_edge(gsea_raw)

    # 5. Subset to the 43,274 Spatial_NN_Zone 1-6 astrocytes for Panels F, G, H
    keep_z = z_num_all.isin([1, 2, 3, 4, 5, 6]).to_numpy()
    keep_idx = np.where(keep_z)[0]
    donors = donors_all[keep_idx]
    zones = z_num_all.iloc[keep_idx].to_numpy(dtype=np.int32)
    counts_z = counts_all[:, keep_idx]
    data_z = data_all[:, keep_idx]
    del counts_all, data_all
    gc.collect()

    # 6. De novo UCell v2.6.2 (maxRank=1500) on GSEA LE genes of TGFB & SMO
    tgfb_gs = "GOBP_REGULATION_OF_CELLULAR_RESPONSE_TO_TRANSFORMING_GROWTH_FACTOR_BETA_STIMULUS"
    smo_gs = "GOBP_SMOOTHENED_SIGNALING_PATHWAY"
    atp_gs = "GOBP_ATP_SYNTHESIS_COUPLED_ELECTRON_TRANSPORT"

    tgfb_row = gsea_df[gsea_df["gs_name"] == tgfb_gs].iloc[0]
    smo_row = gsea_df[gsea_df["gs_name"] == smo_gs].iloc[0]
    atp_row = gsea_df[gsea_df["gs_name"] == atp_gs].iloc[0]

    uc_df = compute_ucell_exact(
        counts_z,
        features,
        {"TGFB": list(tgfb_row["LE_genes"]), "SMO": list(smo_row["LE_genes"])},
        max_rank=1500,
    )
    uc_df["donor"] = donors
    uc_df["zone"] = zones

    # STAR Methods: median UCell per donor and zone requiring >= 10 cells (excludes s20 in Z4)
    dz_counts = uc_df.groupby(["donor", "zone"]).size().unstack(fill_value=0)
    valid_dz = dz_counts >= 10
    piv_tgfb = uc_df.groupby(["donor", "zone"])["TGFB"].median().unstack().where(valid_dz)
    piv_smo = uc_df.groupby(["donor", "zone"])["SMO"].median().unstack().where(valid_dz)
    stars_tgfb = holm_15_stars_vs_z1(piv_tgfb)
    stars_smo = holm_15_stars_vs_z1(piv_smo)

    # 7. Panel 5H: Paired Z1 vs Z4 donor mean log-normalized expression (>= 5 nuclei per donor x zone)
    d_csr = data_z.tocsr()
    h_pivs: dict[str, pd.DataFrame] = {}
    h_stats: dict[str, dict[str, float]] = {}
    for gene in GENES_5H:
        vals = np.asarray(d_csr[f2i[gene], :].todense(), dtype=np.float64).ravel()
        df_g = pd.DataFrame({"donor": donors, "zone": zones, "val": vals})
        sub_g = df_g[df_g["zone"].isin([1, 4])]
        cnt_g = sub_g.groupby(["donor", "zone"]).size().unstack(fill_value=0)
        piv = sub_g.groupby(["donor", "zone"])["val"].mean().unstack().where(cnt_g >= 5).dropna()
        _, pv = stats.ttest_rel(piv[1], piv[4])
        h_pivs[gene] = piv
        h_stats[gene] = {
            "z1_mean": round(float(piv[1].mean()), 4),
            "z4_mean": round(float(piv[4].mean()), 4),
            "pval": float(pv),
        }

    # --- Render publication-grade Figure 5E-H ---
    fig = plt.figure(figsize=(15.4, 4.4), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(
        1, 4, width_ratios=[1.85, 1.05, 1.05, 0.95], wspace=0.28,
        left=0.055, right=0.985, top=0.88, bottom=0.16,
    )

    # Panel E: Double-broken X, broken Y volcano plot
    ax_e = fig.add_subplot(gs[0])
    plot_df = gsea_df[gsea_df["pruning_status"].isin(["not_significant", "kept"])].copy()
    plot_df["neglog10"] = -np.log10(np.maximum(plot_df["padj"].to_numpy(dtype=np.float64), 1e-50))
    atp_nl = float(-np.log10(max(float(atp_row["padj"]), 1e-50)))
    top_min_y = max(7.0, atp_nl - 2.0)
    top_max_y = atp_nl + 1.2

    xs_e = map_double_broken_x_5e(plot_df["NES"].to_numpy(dtype=np.float64))
    ys_e = map_broken_y_5e(plot_df["neglog10"].to_numpy(dtype=np.float64), top_min_y, top_max_y)
    is_sig = plot_df["pruning_status"].to_numpy() == "kept"
    is_pos = plot_df["NES"].to_numpy() > 0

    ax_e.scatter(xs_e[~is_sig], ys_e[~is_sig], s=14, color="#d9d9d9", alpha=0.85, edgecolors="none", zorder=2)
    ax_e.scatter(xs_e[is_sig & is_pos], ys_e[is_sig & is_pos], s=22, color="#F8766D", alpha=0.9, edgecolors="none", zorder=3)
    ax_e.scatter(xs_e[is_sig & (~is_pos)], ys_e[is_sig & (~is_pos)], s=22, color="#00BFC4", alpha=0.9, edgecolors="none", zorder=3)

    annot_offsets = {
        atp_gs: (-0.42, -0.05, "right"),
        tgfb_gs: (0.04, 2.08, "center"),
        smo_gs: (0.04, 1.45, "center"),
    }
    for gs_key, lbl_txt in HIGHLIGHT_TERMS.items():
        sub_r = gsea_df[gsea_df["gs_name"] == gs_key]
        if len(sub_r) == 0:
            continue
        r0 = sub_r.iloc[0]
        xv = float(map_double_broken_x_5e(np.array([float(r0["NES"])]))[0])
        nlv = float(-np.log10(max(float(r0["padj"]), 1e-50)))
        yv = float(map_broken_y_5e(np.array([nlv]), top_min_y, top_max_y)[0])
        col = "#F8766D" if float(r0["NES"]) > 0 else "#00BFC4"
        ax_e.scatter([xv], [yv], s=68, color=col, edgecolors="none", zorder=5)
        dx, dy, ha = annot_offsets[gs_key]
        ax_e.annotate(
            lbl_txt,
            xy=(xv, yv),
            xytext=(xv + dx, yv + dy),
            fontsize=8.2,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#222222", "lw": 0.75, "shrinkA": 2, "shrinkB": 5},
            zorder=6,
        )

    ax_e.axhline(-np.log10(0.05), color="#888888", linestyle="--", lw=0.8, zorder=1)
    xt_vals = np.array([-2.0, -1.5, 1.5, 2.0, 2.9, 3.0])
    xt_pos = map_double_broken_x_5e(xt_vals)
    ax_e.set_xticks(xt_pos)
    ax_e.set_xticklabels(["-2.0", "-1.5", "1.5", "2.0", "2.9", "3.0"], fontsize=8)
    ax_e.set_xlim(-0.68, 1.24)

    if atp_nl > 7.2:
        top_hi = int(round(atp_nl))
        top_lo = max(top_hi - 1, 8)
        y_top_lo = float(map_broken_y_5e(np.array([float(top_lo)]), top_min_y, top_max_y)[0])
        y_top_hi = float(map_broken_y_5e(np.array([float(top_hi)]), top_min_y, top_max_y)[0])
        yt_pos = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, y_top_lo, y_top_hi]
        yt_lbls = [
            "1e-1", "1e-2", "1e-3", "1e-4", "1e-5", "1e-6",
            f"1e-{top_lo}", f"1e-{top_hi}",
        ]
        ax_e.set_ylim(0.0, 8.2)
        ax_e.text(-0.015, 6.45, "//", transform=ax_e.get_yaxis_transform(), ha="center", va="center", fontsize=9, rotation=90, color="#333333", clip_on=False)
    else:
        yt_pos = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        yt_lbls = ["1e-1", "1e-2", "1e-3", "1e-4", "1e-5", "1e-6", "1e-7"]
        ax_e.set_ylim(0.0, 7.5)
    ax_e.set_yticks(yt_pos)
    ax_e.set_yticklabels(yt_lbls, fontsize=8)

    # Double x-axis break slashes
    ax_e.text(0.0, -0.02, "//", transform=ax_e.get_xaxis_transform(), ha="center", va="center", fontsize=9, color="#333333", clip_on=False)
    ax_e.text(0.84, -0.02, "//", transform=ax_e.get_xaxis_transform(), ha="center", va="center", fontsize=9, color="#333333", clip_on=False)

    ax_e.set_xlabel("Normalized Enrichment Score", fontsize=9.5)
    ax_e.set_ylabel("FDR", fontsize=9.5)
    ax_e.spines["top"].set_visible(True)
    ax_e.spines["right"].set_visible(True)
    ax_e.spines["top"].set_color("#555555")
    ax_e.spines["right"].set_color("#555555")

    # Panels F & G: Donor-level median UCell boxplots across Z1-Z6
    rng = np.random.default_rng(42)
    for ax_u, piv_u, st_u, sub_lbl in [
        (fig.add_subplot(gs[1]), piv_tgfb, stars_tgfb, "ASTRO TGFB SIGNALING"),
        (fig.add_subplot(gs[2]), piv_smo, stars_smo, "ASTRO SMO SIGNALING"),
    ]:
        data_boxes = [piv_u[z].dropna().to_numpy() for z in range(1, 7)]
        bp = ax_u.boxplot(
            data_boxes,
            positions=np.arange(1, 7),
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "lw": 1.6},
            whiskerprops={"color": "#444444", "lw": 0.9},
            capprops={"color": "#444444", "lw": 0.9},
            boxprops={"edgecolor": "#333333", "lw": 0.8},
        )
        for z_i, patch in enumerate(bp["boxes"], start=1):
            patch.set_facecolor(ZONE_COLORS[z_i])
        y_hi = max(float(np.max(arr)) for arr in data_boxes)
        y_lo = min(float(np.min(arr)) for arr in data_boxes)
        span = max(y_hi - y_lo, 1e-3)
        for z_i, arr in enumerate(data_boxes, start=1):
            jit = rng.uniform(-0.14, 0.14, size=len(arr))
            ax_u.scatter(z_i + jit, arr, s=11, color="#222222", alpha=0.68, edgecolors="none", zorder=4)
            if z_i >= 2 and st_u.get(z_i):
                ax_u.text(z_i, float(arr.max()) + 0.045 * span, st_u[z_i], ha="center", va="bottom", color="#e41a1c", fontsize=11, fontweight="bold")
        ax_u.set_xticks(np.arange(1, 7))
        ax_u.set_xticklabels([f"Z{z}" for z in range(1, 7)], fontsize=9)
        ax_u.set_ylim(y_lo - 0.08 * span, y_hi + 0.18 * span)
        ax_u.set_ylabel("UCell Score", fontsize=9.5)
        ax_u.set_xlabel(sub_lbl, fontsize=8.5, labelpad=6)

    # Panel H: 2x2 paired Z1 vs Z4 gene boxplots
    gs_h = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[3], hspace=0.50, wspace=0.42)
    for g_i, gene in enumerate(GENES_5H):
        ax_g = fig.add_subplot(gs_h[g_i // 2, g_i % 2])
        piv = h_pivs[gene]
        arrs = [piv[1].to_numpy(), piv[4].to_numpy()]
        bp = ax_g.boxplot(
            arrs,
            positions=[1, 2],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "lw": 1.4},
            whiskerprops={"color": "#444444", "lw": 0.8},
            capprops={"color": "#444444", "lw": 0.8},
            boxprops={"edgecolor": "#333333", "lw": 0.7},
        )
        bp["boxes"][0].set_facecolor(ZONE_COLORS[1])
        bp["boxes"][1].set_facecolor(ZONE_COLORS[4])
        for xi, arr in zip([1, 2], arrs):
            jit = rng.uniform(-0.12, 0.12, size=len(arr))
            ax_g.scatter(xi + jit, arr, s=8, color="#222222", alpha=0.72, edgecolors="none", zorder=4)
        y_hi = max(float(arrs[0].max()), float(arrs[1].max()))
        y_lo = min(float(arrs[0].min()), float(arrs[1].min()))
        sp_g = max(y_hi - y_lo, 1e-3)
        st_g = p_to_stars(h_stats[gene]["pval"])
        ax_g.text(1.5, y_hi + 0.04 * sp_g, st_g, ha="center", va="bottom", color="#e41a1c", fontsize=10, fontweight="bold")
        ax_g.set_ylim(y_lo - 0.10 * sp_g, y_hi + 0.24 * sp_g)
        ax_g.set_xticks([1, 2])
        ax_g.set_xticklabels(["Z1", "Z4"], fontsize=8)
        ax_g.set_title(gene, fontsize=9.5, style="italic", pad=3)
        ax_g.tick_params(axis="y", labelsize=7.5)
        if g_i == 2:
            ax_g.set_ylabel("Mean expression", fontsize=8.5)

    fig.text(0.012, 0.965, "E", fontsize=15, fontweight="bold", va="top")
    fig.text(0.390, 0.965, "F", fontsize=15, fontweight="bold", va="top")
    fig.text(0.605, 0.965, "G", fontsize=15, fontweight="bold", va="top")
    fig.text(0.815, 0.965, "H", fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig5efgh.png", dpi=220, facecolor="white")
    plt.close(fig)

    kept_pos = gsea_df[(gsea_df["pruning_status"] == "kept") & (gsea_df["NES"] > 0)]
    max_kept_pos_nes = float(kept_pos["NES"].max()) if len(kept_pos) > 0 else 0.0
    dcvp_counts = pd.Series(dcvp_all).value_counts().to_dict()

    metrics = {
        "n_gm_astrocytes": int(len(dcvp_all)),
        "n_zoned_astrocytes": int(len(donors)),
        "snn_louvain_cluster_counts": {k: int(v) for k, v in dcvp_counts.items()},
        "n_gsea_terms_tested": int(len(gsea_df)),
        "n_gsea_kept": int((gsea_df["pruning_status"] == "kept").sum()),
        "n_gsea_hubs": int((gsea_df["pruning_status"] == "hub").sum()),
        "atp_synthesis_top_positive_pathway": bool(
            float(atp_row["NES"]) >= max_kept_pos_nes
            and float(atp_row["NES"]) > 2.2
            and float(atp_row["padj"]) < 1e-15
        ),
        "atp_synthesis_nes": round(float(atp_row["NES"]), 4),
        "atp_synthesis_es": round(float(atp_row["ES"]), 4),
        "atp_synthesis_padj": float(atp_row["padj"]),
        "atp_synthesis_neglog10_padj": round(atp_nl, 2),
        "atp_synthesis_status": str(atp_row["pruning_status"]),
        "tgfb_nes": round(float(tgfb_row["NES"]), 4),
        "tgfb_es": round(float(tgfb_row["ES"]), 4),
        "tgfb_padj": float(tgfb_row["padj"]),
        "tgfb_le_size": int(tgfb_row["LE_size"]),
        "smo_nes": round(float(smo_row["NES"]), 4),
        "smo_es": round(float(smo_row["ES"]), 4),
        "smo_padj": float(smo_row["padj"]),
        "smo_le_size": int(smo_row["LE_size"]),
        "ucell_tgfb_z1_median": round(float(piv_tgfb[1].median()), 4),
        "ucell_tgfb_z4_median": round(float(piv_tgfb[4].median()), 4),
        "ucell_tgfb_z1_gt_z4_sig": bool(piv_tgfb[1].median() > piv_tgfb[4].median() and stars_tgfb[4] == "***"),
        "ucell_smo_z1_median": round(float(piv_smo[1].median()), 4),
        "ucell_smo_z4_median": round(float(piv_smo[4].median()), 4),
        "ucell_smo_z4_gt_z1_sig": bool(piv_smo[4].median() > piv_smo[1].median() and stars_smo[4] == "***"),
        "panel_5h_stats": h_stats,
        "panel_5h_all_4_genes_concordant": bool(
            h_stats["TGFB2"]["z1_mean"] > h_stats["TGFB2"]["z4_mean"]
            and h_stats["TGFB2"]["pval"] < 1e-3
            and h_stats["TGFBR3"]["z1_mean"] > h_stats["TGFBR3"]["z4_mean"]
            and h_stats["TGFBR3"]["pval"] < 1e-3
            and h_stats["SMO"]["z4_mean"] > h_stats["SMO"]["z1_mean"]
            and h_stats["SMO"]["pval"] < 0.05
            and h_stats["PTCH1"]["z4_mean"] > h_stats["PTCH1"]["z1_mean"]
            and h_stats["PTCH1"]["pval"] < 1e-3
        ),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
