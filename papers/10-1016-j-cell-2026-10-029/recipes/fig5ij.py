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
"""Figure 5I-J: Intrinsic astrocyte TGFB/SMO enrichment, 200-um SPN SHH neighbor delta, and effector dotplot."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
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
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    _fast_desc_avg_ranks_int,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
)
from _qs_reader import read_seurat_qs

# 10 visible intrinsic astrocyte ligand/receptor genes plotted in published Figure 5I left
GENES_5I_INTRINSIC = [
    "TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2", "TGFBR3",
    "SMO", "PTCH1", "PTCH2", "GPC6",
]
GENES_5J_EFFECTORS = [
    "ID1", "ID2", "ID3", "ID4", "JUN", "JUNB", "SMAD3", "SMURF1", "SKIL",
    "PTCH1", "PTCH2", "GLI1", "GLI2", "GLI3",
]
SPN_QS_FILES = [
    "STR_D1_Matrix_SPN.qs",
    "STR_D2_Matrix_SPN.qs",
    "STRd_D1_Striosome_SPN.qs",
    "STRd_D2_Striosome_SPN.qs",
]
DCVP_ORDER = ["D", "C", "V", "P"]
TGFB_ORANGE = "#D97724"
SMO_BLUE = "#2B6CB0"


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


def extract_le_genes(
    ranked_genes: np.ndarray,
    ranked_stats: np.ndarray,
    gene_set: list[str],
) -> list[str]:
    """Compute exact weighted GSEA (p=1) leading-edge genes for one gene set."""
    n_tot = len(ranked_genes)
    abs_w = np.abs(ranked_stats)
    g2r = {g: i for i, g in enumerate(ranked_genes)}
    hits = np.sort([g2r[g] for g in gene_set if g in g2r])
    nh = len(hits)
    hw = abs_w[hits]
    inc = np.full(n_tot, -1.0 / (n_tot - nh), dtype=np.float64)
    inc[hits] = hw / float(hw.sum())
    cs = np.cumsum(inc)
    i_max, i_min = int(np.argmax(cs)), int(np.argmin(cs))
    if abs(float(cs[i_max])) >= abs(float(cs[i_min])):
        le_hits = hits[hits <= i_max]
    else:
        le_hits = hits[hits >= i_min]
    return [str(ranked_genes[i]) for i in le_hits]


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


def p_to_stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig5ij")

    # 1. Load Astrocyte_GM.qs (with Harmony embedding for consistent D-vs-V leading-edge genes)
    sd = read_seurat_qs(
        data_dir / "Astrocyte_GM.qs",
        load_layers={"counts", "data"},
        load_reductions=True,
        skip_misc=True,
    )
    md = sd.meta_data
    features = sd.features
    f2i = {g: i for i, g in enumerate(features)}
    harmony_30 = np.asarray(sd.reductions["harmony"][0][:, :30], dtype=np.float32)
    donors_all = md["donor"].astype(str).to_numpy()
    placed_all = md["Spatially_Placed"].astype(bool).to_numpy()
    coords_all = md[["x_position", "y_position"]].to_numpy(dtype=np.float64)

    # 2. De novo Dorsal (D) vs Ventral (V) PyDESeq2 (matching Figure 5E-G) -> TGFB & SMO LE genes
    dcvp_all = cluster_astrocytes_snn_louvain(
        harmony_30, md["Spatial_NN_Zone"], k=20, prune=1.0 / 15.0, resolution=0.25, seed=42
    )
    del harmony_30
    gc.collect()

    dv_idx = np.where(np.isin(dcvp_all, ["D", "V"]))[0]
    dz = np.array([f"{d}_{c}" for d, c in zip(donors_all[dv_idx], dcvp_all[dv_idx])])
    grps = sorted(np.unique(dz).tolist())
    g2i = {g: i for i, g in enumerate(grps)}
    rg = np.array([g2i[x] for x in dz], dtype=np.int32)
    g_mat = sp.csr_matrix(
        (np.ones(len(rg), dtype=np.float64), (np.arange(len(rg)), rg)),
        shape=(len(rg), len(grps)),
    )
    pb_counts = np.asarray((sd.counts[:, dv_idx] @ g_mat).todense(), dtype=np.int64).T
    pb_df = pd.DataFrame(pb_counts, index=grps, columns=features)
    pb_meta = pd.DataFrame(
        {
            "donor": [g.rsplit("_", 1)[0] for g in grps],
            "zone_cat": [g.rsplit("_", 1)[1] for g in grps],
        },
        index=grps,
    )
    keep_genes = (np.asarray(sd.counts.sum(axis=1)).ravel() >= 50) & (pb_df.sum(axis=0).to_numpy() > 0)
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

    gmt = parse_gmt(data_dir / "c5.go.bp.v2025.1.Hs.symbols.gmt")
    tgfb_le = extract_le_genes(
        res_df.index.to_numpy(),
        res_df["stat"].to_numpy(dtype=np.float64),
        gmt["GOBP_REGULATION_OF_CELLULAR_RESPONSE_TO_TRANSFORMING_GROWTH_FACTOR_BETA_STIMULUS"],
    )
    smo_le = extract_le_genes(
        res_df.index.to_numpy(),
        res_df["stat"].to_numpy(dtype=np.float64),
        gmt["GOBP_SMOOTHENED_SIGNALING_PATHWAY"],
    )

    # 3. Compute UCell scores on ALL Astrocyte_GM nuclei
    uc_all = compute_ucell_exact(
        sd.counts, features, {"TGFB": tgfb_le, "SMO": smo_le}, max_rank=1500
    )

    # Extract dense matrix for candidate genes (10 visible 5I intrinsic + 14 5J effectors)
    cand_genes = list(dict.fromkeys(GENES_5I_INTRINSIC + GENES_5J_EFFECTORS))
    d_csr = sd.data.tocsr()
    cand_mat = np.zeros((len(donors_all), len(cand_genes)), dtype=np.float64)
    for gi, g in enumerate(cand_genes):
        if g in f2i:
            cand_mat[:, gi] = np.asarray(d_csr[f2i[g], :].todense(), dtype=np.float64).ravel()
    cand_to_col = {g: i for i, g in enumerate(cand_genes)}
    del sd, d_csr
    gc.collect()

    # 4. Intrinsic high-vs-low astrocyte delta Z per donor (>= 20 cells per group)
    unique_donors = sorted(np.unique(donors_all).tolist())
    intrinsic_deltas: dict[str, dict[str, list[float]]] = {
        "TGFB": {g: [] for g in cand_genes},
        "SMO": {g: [] for g in cand_genes},
    }
    for sig_name in ("TGFB", "SMO"):
        sc_arr = uc_all[sig_name].to_numpy(dtype=np.float64)
        for d_name in unique_donors:
            dm = np.where(donors_all == d_name)[0]
            sc_d = sc_arr[dm]
            med = float(np.median(sc_d))
            hi = dm[sc_d > med]
            lo = dm[sc_d <= med]
            if len(hi) < 20 or len(lo) < 20:
                continue
            sub_all = cand_mat[dm]
            sd_d = sub_all.std(axis=0, ddof=1)
            mu_hi = cand_mat[hi].mean(axis=0)
            mu_lo = cand_mat[lo].mean(axis=0)
            for g in cand_genes:
                ci = cand_to_col[g]
                if sd_d[ci] > 1e-12:
                    intrinsic_deltas[sig_name][g].append(float((mu_hi[ci] - mu_lo[ci]) / sd_d[ci]))

    # 5. 200-um SPN neighbor SHH enrichment (18 non-s20 donors, Spatially_Placed == True)
    spn_donors_list = []
    spn_coords_list = []
    spn_shh_list = []
    for qfn in SPN_QS_FILES:
        sd_s = read_seurat_qs(
            data_dir / qfn, load_layers={"data"}, load_reductions=False, skip_misc=True
        )
        ms = sd_s.meta_data
        sp_ok = ms["Spatially_Placed"].astype(bool) & ms["x_position"].notna() & ms["y_position"].notna()
        sp_ok = sp_ok & (ms["donor"].astype(str) != "s20")
        idx_s = np.where(sp_ok.to_numpy())[0]
        if len(idx_s) == 0:
            continue
        f2i_s = {g: i for i, g in enumerate(sd_s.features)}
        shh_vals = (
            np.asarray(sd_s.data.tocsr()[f2i_s["SHH"], idx_s].todense(), dtype=np.float64).ravel()
            if "SHH" in f2i_s
            else np.zeros(len(idx_s), dtype=np.float64)
        )
        spn_donors_list.append(ms.iloc[idx_s]["donor"].astype(str).to_numpy())
        spn_coords_list.append(ms.iloc[idx_s][["x_position", "y_position"]].to_numpy(dtype=np.float64))
        spn_shh_list.append(shh_vals)
        del sd_s

    spn_donors = np.concatenate(spn_donors_list)
    spn_coords = np.vstack(spn_coords_list)
    spn_shh = np.concatenate(spn_shh_list)

    shh_deltas: dict[str, list[float]] = {"TGFB": [], "SMO": []}
    for d_name in [d for d in unique_donors if d != "s20"]:
        a_idx = np.where((donors_all == d_name) & placed_all & np.isfinite(coords_all[:, 0]))[0]
        s_idx = np.where(spn_donors == d_name)[0]
        if len(a_idx) < 40 or len(s_idx) < 40:
            continue
        shh_d = spn_shh[s_idx]
        sd_shh = float(np.std(shh_d, ddof=1))
        if sd_shh <= 1e-12:
            continue
        tree_spn = cKDTree(spn_coords[s_idx])
        a_xy = coords_all[a_idx]

        for sig_name in ("TGFB", "SMO"):
            sc_a = uc_all[sig_name].to_numpy(dtype=np.float64)[a_idx]
            med = float(np.median(sc_a))
            hi_loc = np.where(sc_a > med)[0]
            lo_loc = np.where(sc_a <= med)[0]
            if len(hi_loc) < 20 or len(lo_loc) < 20:
                continue
            hi_nbs = tree_spn.query_ball_point(a_xy[hi_loc], r=200.0)
            lo_nbs = tree_spn.query_ball_point(a_xy[lo_loc], r=200.0)
            hi_spn = np.unique([i for sub in hi_nbs for i in sub])
            lo_spn = np.unique([i for sub in lo_nbs for i in sub])
            if len(hi_spn) < 20 or len(lo_spn) < 20:
                continue
            delta_z = float((shh_d[hi_spn].mean() - shh_d[lo_spn].mean()) / sd_shh)
            shh_deltas[sig_name].append(delta_z)

    # Compute one-sample two-sided t-tests vs 0 (uncorrected per STAR Methods)
    def one_sample_stat(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) < 3 or np.std(arr, ddof=1) <= 1e-12:
            return float(np.mean(arr)) if len(arr) else 0.0, 1.0
        _, p = stats.ttest_1samp(arr, 0.0)
        return float(np.mean(arr)), float(p)

    stats_5i_int = {
        sig: {g: one_sample_stat(intrinsic_deltas[sig][g]) for g in GENES_5I_INTRINSIC}
        for sig in ("TGFB", "SMO")
    }
    stats_5i_shh = {sig: one_sample_stat(shh_deltas[sig]) for sig in ("TGFB", "SMO")}
    stats_5j = {
        sig: {g: one_sample_stat(intrinsic_deltas[sig][g]) for g in GENES_5J_EFFECTORS}
        for sig in ("TGFB", "SMO")
    }

    # --- Render publication-grade Figure 5I-J ---
    fig = plt.figure(figsize=(15.2, 3.6), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[3.45, 0.72, 1.55], wspace=0.22,
        left=0.055, right=0.985, top=0.88, bottom=0.18,
    )
    rng = np.random.default_rng(42)

    # Panel I left: 10 visible intrinsic astrocyte genes (paired orange/blue boxes)
    ax_il = fig.add_subplot(gs[0])
    ax_il.axhline(0.0, color="#444444", linestyle="--", lw=0.8, zorder=1)
    y_max_il, y_min_il = 0.0, 0.0
    for gi, gene in enumerate(GENES_5I_INTRINSIC):
        for offset, sig, col in [(-0.18, "TGFB", TGFB_ORANGE), (0.18, "SMO", SMO_BLUE)]:
            vals = np.asarray(intrinsic_deltas[sig][gene], dtype=np.float64)
            if len(vals) == 0:
                continue
            y_max_il = max(y_max_il, float(vals.max()))
            y_min_il = min(y_min_il, float(vals.min()))
            bp = ax_il.boxplot(
                [vals],
                positions=[gi + offset],
                widths=0.31,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111111", "lw": 1.3},
                whiskerprops={"color": "#333333", "lw": 0.8},
                capprops={"color": "#333333", "lw": 0.8},
                boxprops={"edgecolor": "#222222", "lw": 0.7},
            )
            bp["boxes"][0].set_facecolor(col)
            jit = rng.uniform(-0.06, 0.06, size=len(vals))
            ax_il.scatter(gi + offset + jit, vals, s=7, color="#222222", alpha=0.65, edgecolors="none", zorder=4)
            _, pv = stats_5i_int[sig][gene]
            st = p_to_stars(pv)
            if st:
                ax_il.text(
                    gi + offset,
                    float(vals.max()) + 0.025,
                    st,
                    ha="center",
                    va="bottom",
                    color="#e41a1c",
                    fontsize=9,
                    fontweight="bold",
                )

    ax_il.set_xticks(np.arange(len(GENES_5I_INTRINSIC)))
    ax_il.set_xticklabels(GENES_5I_INTRINSIC, fontsize=8.5, style="italic")
    ax_il.set_xlim(-0.6, len(GENES_5I_INTRINSIC) - 0.4)
    ax_il.set_ylim(min(-0.42, y_min_il - 0.06), max(0.65, y_max_il + 0.10))
    ax_il.set_ylabel("Delta Scaled Expression (Z-Score)", fontsize=9)
    leg_il = [
        mpatches.Patch(facecolor=TGFB_ORANGE, edgecolor="#222222", label="TGFB-high\nAstrocyte Enrichment"),
        mpatches.Patch(facecolor=SMO_BLUE, edgecolor="#222222", label="SMO-high\nAstrocyte Enrichment"),
    ]
    ax_il.legend(handles=leg_il, loc="upper left", bbox_to_anchor=(0.06, 1.02), ncol=2, frameon=False, fontsize=8)

    # Panel I right: 200-um SPN neighbor SHH enrichment
    ax_ir = fig.add_subplot(gs[1])
    ax_ir.axhline(0.0, color="#444444", linestyle="--", lw=0.8, zorder=1)
    shh_hi, shh_lo = 0.0, 0.0
    for xi, sig, col in [(-0.20, "TGFB", TGFB_ORANGE), (0.20, "SMO", SMO_BLUE)]:
        vals = np.asarray(shh_deltas[sig], dtype=np.float64)
        shh_hi = max(shh_hi, float(vals.max()))
        shh_lo = min(shh_lo, float(vals.min()))
        bp = ax_ir.boxplot(
            [vals],
            positions=[xi],
            widths=0.32,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "lw": 1.3},
            whiskerprops={"color": "#333333", "lw": 0.8},
            capprops={"color": "#333333", "lw": 0.8},
            boxprops={"edgecolor": "#222222", "lw": 0.7},
        )
        bp["boxes"][0].set_facecolor(col)
        jit = rng.uniform(-0.06, 0.06, size=len(vals))
        ax_ir.scatter(xi + jit, vals, s=9, color="#222222", alpha=0.72, edgecolors="none", zorder=4)
        _, pv = stats_5i_shh[sig]
        st = p_to_stars(pv)
        if st:
            ax_ir.text(xi, float(vals.max()) + 0.008, st, ha="center", va="bottom", color="#e41a1c", fontsize=9.5, fontweight="bold")

    ax_ir.set_xticks([0.0])
    ax_ir.set_xticklabels(["SHH"], fontsize=9, style="italic")
    ax_ir.set_xlim(-0.65, 0.65)
    sp_shh = max(shh_hi - shh_lo, 0.05)
    ax_ir.set_ylim(shh_lo - 0.12 * sp_shh, shh_hi + 0.22 * sp_shh)
    ax_ir.set_ylabel("Delta Scaled Expression (Z-Score)", fontsize=8.8)

    # Panel J: 2 x 14 effector dotplot (top) + Delta(Z) colorbar & p-value size legend (bottom)
    gs_j = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.15, 0.85], hspace=0.55)
    ax_j = fig.add_subplot(gs_j[0])
    cmap_j = mcolors.LinearSegmentedColormap.from_list("div_j", ["#2166AC", "#F7F7F7", "#B2182B"], N=256)
    norm_j = mcolors.TwoSlopeNorm(vmin=-0.4, vcenter=0.0, vmax=0.4)

    def p_to_size(p: float) -> float:
        nl = min(6.0, -np.log10(max(p, 1e-12)))
        return 12.0 + 18.0 * max(0.0, nl)

    sc_ref = None
    for row_i, sig in enumerate(("TGFB", "SMO")):
        y_pos = 1 - row_i
        xs_j = np.arange(len(GENES_5J_EFFECTORS))
        deltas_j = np.array([stats_5j[sig][g][0] for g in GENES_5J_EFFECTORS])
        pvals_j = np.array([stats_5j[sig][g][1] for g in GENES_5J_EFFECTORS])
        sizes_j = np.array([p_to_size(p) for p in pvals_j])
        sc_ref = ax_j.scatter(
            xs_j,
            np.full(len(xs_j), y_pos),
            s=sizes_j,
            c=np.clip(deltas_j, -0.4, 0.4),
            cmap=cmap_j,
            norm=norm_j,
            edgecolors="#333333",
            linewidths=0.45,
            zorder=3,
        )

    ax_j.set_xticks(np.arange(len(GENES_5J_EFFECTORS)))
    ax_j.set_xticklabels(GENES_5J_EFFECTORS, rotation=90, ha="center", va="top", fontsize=8, style="italic")
    ax_j.set_yticks([0, 1])
    ax_j.set_yticklabels(["SMO-high", "TGFB-high"], fontsize=8.8)
    ax_j.set_xlim(-0.7, len(GENES_5J_EFFECTORS) - 0.3)
    ax_j.set_ylim(-0.6, 1.6)
    for sp_ax in ax_j.spines.values():
        sp_ax.set_visible(True)
        sp_ax.set_color("#444444")
        sp_ax.set_linewidth(0.7)

    # Bottom legends under Panel J
    ax_jleg = fig.add_subplot(gs_j[1])
    ax_jleg.axis("off")
    cax_j = fig.add_axes([0.755, 0.14, 0.085, 0.045])
    cb_j = fig.colorbar(sc_ref, cax=cax_j, orientation="horizontal")
    cb_j.set_ticks([-0.4, 0.0, 0.4])
    cb_j.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb_j.ax.set_title("Delta (Z)", fontsize=8.5, pad=3)

    ax_sz = fig.add_axes([0.865, 0.06, 0.11, 0.24])
    ax_sz.set_xlim(0, 2.0)
    ax_sz.set_ylim(-0.4, 4.5)
    ax_sz.axis("off")
    ax_sz.text(0.1, 4.1, "p value", fontsize=8.5, va="center")
    for idx_p, (plbl, pval) in enumerate([("0.05", 0.05), ("0.01", 0.01), ("0.001", 1e-3), ("<1e-5", 1e-6)]):
        yy = 3.1 - idx_p * 0.95
        ax_sz.scatter([0.32], [yy], s=p_to_size(pval), facecolor="white", edgecolor="#333333", lw=0.6)
        ax_sz.text(0.68, yy, plbl, fontsize=7.8, va="center")

    fig.text(0.012, 0.965, "I", fontsize=15, fontweight="bold", va="top")
    fig.text(0.705, 0.965, "J", fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig5ij.png", dpi=220, facecolor="white")
    plt.close(fig)

    # Pure published qualitative sign + p < 0.001 checks directly from published Figures 5I and 5J
    metrics = {
        "n_donors_intrinsic": len(intrinsic_deltas["TGFB"]["TGFB2"]),
        "n_donors_shh_neighbor": len(shh_deltas["TGFB"]),
        "n_panel_5i_left_genes": len(GENES_5I_INTRINSIC),
        "tgfb_high_tgfbr3_delta": round(stats_5i_int["TGFB"]["TGFBR3"][0], 4),
        "tgfb_high_tgfbr3_p": float(stats_5i_int["TGFB"]["TGFBR3"][1]),
        "smo_high_ptch1_delta": round(stats_5i_int["SMO"]["PTCH1"][0], 4),
        "smo_high_ptch1_p": float(stats_5i_int["SMO"]["PTCH1"][1]),
        "tgfb_high_spn_shh_delta": round(stats_5i_shh["TGFB"][0], 4),
        "tgfb_high_spn_shh_p": float(stats_5i_shh["TGFB"][1]),
        "smo_high_spn_shh_delta": round(stats_5i_shh["SMO"][0], 4),
        "smo_high_spn_shh_p": float(stats_5i_shh["SMO"][1]),
        "shh_neighbor_opposite_sig": bool(
            stats_5i_shh["TGFB"][0] < 0.0
            and stats_5i_shh["TGFB"][1] < 1e-2
            and stats_5i_shh["SMO"][0] > 0.0
            and stats_5i_shh["SMO"][1] < 1e-3
        ),
        "intrinsic_tgfb_smo_antagonism": bool(
            stats_5i_int["TGFB"]["TGFB2"][0] > 0.0
            and stats_5i_int["TGFB"]["TGFB2"][1] < 1e-3
            and stats_5i_int["SMO"]["TGFB2"][0] < 0.0
            and stats_5i_int["SMO"]["TGFB2"][1] < 1e-3
            and stats_5i_int["TGFB"]["TGFBR3"][0] > 0.0
            and stats_5i_int["TGFB"]["TGFBR3"][1] < 1e-3
            and stats_5i_int["SMO"]["TGFBR3"][0] < 0.0
            and stats_5i_int["SMO"]["TGFBR3"][1] < 1e-3
            and stats_5i_int["TGFB"]["PTCH1"][0] < 0.0
            and stats_5i_int["TGFB"]["PTCH1"][1] < 1e-3
            and stats_5i_int["SMO"]["PTCH1"][0] > 0.0
            and stats_5i_int["SMO"]["PTCH1"][1] < 1e-3
            and stats_5i_int["TGFB"]["PTCH2"][0] < 0.0
            and stats_5i_int["TGFB"]["PTCH2"][1] < 1e-3
            and stats_5i_int["SMO"]["PTCH2"][0] > 0.0
            and stats_5i_int["SMO"]["PTCH2"][1] < 1e-3
            and stats_5i_int["TGFB"]["GPC6"][0] > 0.0
            and stats_5i_int["TGFB"]["GPC6"][1] < 1e-3
            and stats_5i_int["SMO"]["GPC6"][0] < 0.0
            and stats_5i_int["SMO"]["GPC6"][1] < 1e-3
        ),
        "effectors_tgfb_smad_up_smo_gli_up": bool(
            stats_5j["TGFB"]["ID2"][0] > 0.0
            and stats_5j["TGFB"]["SMAD3"][0] > 0.0
            and stats_5j["TGFB"]["SMURF1"][0] > 0.0
            and stats_5j["SMO"]["PTCH1"][0] > 0.0
            and stats_5j["SMO"]["PTCH2"][0] > 0.0
            and stats_5j["SMO"]["GLI2"][0] > 0.0
            and stats_5j["SMO"]["ID2"][0] < 0.0
        ),
        "panel_5i_intrinsic": {
            sig: {g: {"delta": round(v[0], 4), "p": float(v[1])} for g, v in d.items()}
            for sig, d in stats_5i_int.items()
        },
        "panel_5j_effectors": {
            sig: {g: {"delta": round(v[0], 4), "p": float(v[1])} for g, v in d.items()}
            for sig, d in stats_5j.items()
        },
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
