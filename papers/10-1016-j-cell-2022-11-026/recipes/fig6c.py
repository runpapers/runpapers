# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.1,<3",
#   "rdata>=1.0",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 6C: Joint SHARE-seq GRN heatmaps (upstream TF ORFs and downstream TFs)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shareseq_rds import (
    attrs_to_dict,
    extract_chromvar_and_motifs,
    extract_dgc_matrix,
    extract_metadata,
    parse_shareseq_rds,
    r_vec_as_dict,
)

# Exact 26 differentiated cluster column order matching published Figure 6C
CL_ORDER = [
    "1.0", "1.1", "1.2", "1.3",
    "2.2", "2.0", "5",
    "8.0", "8.1", "11",
    "3.0", "9.1",
    "3.3", "9.0", "10", "7.1",
    "7.0", "2.1", "12", "4",
    "3.2", "3.1",
    "6.0", "6.1",
    "1.4", "2.3",
]

GRN_BLOCKS = [
    ("1", ["1.0", "1.1", "1.2", "1.3"]),
    ("2", ["2.2", "2.0", "5"]),
    ("3", ["8.0", "8.1", "11"]),
    ("4", ["3.0", "9.1"]),
    ("5", ["3.3", "9.0", "10", "7.1"]),
    ("6", ["7.0", "2.1", "12", "4"]),
    ("7", ["3.2", "3.1"]),
    ("8", ["6.0", "6.1"]),
    ("9", ["1.4", "2.3"]),
]

# Selective biological callout priority sets (only labeled if actually selected into the GRN by data!)
LEFT_PRIORITY_ORFS = {
    "ESRRA-2", "NR3C2-1", "HNF1B-3", "PAX2-2", "PAX5-2", "KLF17-1",
    "KLF1-1", "KLF5-1", "KLF2-1", "KLF4-1", "ZFAT-2", "TCF7L2-5",
    "ASCL4-1", "ASCL3-1", "ASCL2-1", "NHLH1-1", "FIGLA-1",
    "SOX6-3", "NKX2.6-1", "NKX2-6-1", "ZBTB46-1", "GRHL3-1",
    "PTF1A-1", "TCF4-15", "FLI1-1",
    "MSGN1-1", "MESP1-1", "MESP2-1", "EOMES-2", "TBXT-2", "SOX13-1",
    "DMRTA2-1", "GLIS1-1", "GLIS3-2", "SP2-1",
    "FERD3L-1", "ATOH7-1", "ATOH1-1", "NEUROD4-1", "BHLHA9-1", "NEUROG3-1", "NEUROD1-1",
    "CDX1-1", "CDX2-1", "HOXD11-1",
    "LHX6-1", "NR5A2-2", "NR5A1-1",
}

RIGHT_PRIORITY_TFS = {
    "POU5F1", "SOX2", "KLF17",
    "KLF2", "KLF4", "KLF5", "SP1", "SP3", "TCF3",
    "FOXA1", "FOXA2", "FOXP2", "FOXP1", "FIGLA",
    "TEAD1", "TEAD4", "GRHL2", "GRHL1", "TFAP2C", "NFIB", "ELF1", "BATF3",
    "JUNB", "FOS", "BACH1", "ETV6", "FLI1", "ERG", "ETS1",
    "GATA4", "MSGN1", "MEIS2", "EOMES", "TBX20", "GLI2", "GLIS1",
    "OTX2", "FERD3L", "NHLH1", "ASCL1", "NEUROD1", "TWIST1", "ATOH7",
    "CDX1", "CDX2", "CDX4", "HOXD9", "HOXA13", "HOXA10", "HOXC9", "HOXD11",
    "DLX5", "LHX6", "LMX1A", "NR5A1", "ESRRA",
}


def load_isoform_map(data_dir: Path) -> dict[str, str]:
    """Map TFORF IDs (e.g., TFORF2744) to published isoform labels (e.g., TBXT-2) from Table S1A."""
    s1a = pd.read_excel(data_dir / "1-s2.0-S0092867422014702-mmc2.xlsx", sheet_name="Table S1A")
    mp: dict[str, str] = {}
    for _, row in s1a.iterrows():
        tforf = str(row["Name"]).strip()
        iso = str(row["Isoform ID"]).strip()
        if tforf and iso and iso.lower() != "nan":
            mp[tforf] = iso
    return mp


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR adjustment along the last axis (per-cluster across all features)."""
    p = np.asarray(pvals, dtype=np.float64)
    n = p.shape[-1]
    order = np.argsort(p, axis=-1)
    sorted_p = np.take_along_axis(p, order, axis=-1)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q = sorted_p * n / ranks
    q = np.minimum.accumulate(q[..., ::-1], axis=-1)[..., ::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    np.put_along_axis(out, order, q, axis=-1)
    return out


def presto_dense(mat: np.ndarray, cl_labels: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Presto Wilcoxon AUC and per-cluster BH FDR across all dense features."""
    n_feat, n_cells = mat.shape
    n_cl = len(clusters)
    auc = np.zeros((n_cl, n_feat), dtype=np.float64)
    pvals = np.ones((n_cl, n_feat), dtype=np.float64)

    cl_masks = [cl_labels == c for c in clusters]
    cl_ns = np.array([int(m.sum()) for m in cl_masks], dtype=np.float64)
    n2s = n_cells - cl_ns

    for fi in range(n_feat):
        vals = mat[fi]
        ranks = rankdata(vals, method="average")
        _, counts = np.unique(vals, return_counts=True)
        tie_term = float(np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64)))
        for ci, m in enumerate(cl_masks):
            n1 = cl_ns[ci]
            n2 = n2s[ci]
            if n1 == 0 or n2 == 0:
                auc[ci, fi] = 0.5
                continue
            r_sum = float(ranks[m].sum())
            u = r_sum - 0.5 * n1 * (n1 + 1.0)
            auc[ci, fi] = u / (n1 * n2)
            mu = 0.5 * n1 * n2
            var = (n1 * n2 / 12.0) * ((n_cells + 1.0) - tie_term / (n_cells * (n_cells - 1.0)))
            if var > 0:
                z = abs(u - mu) / np.sqrt(var)
                pvals[ci, fi] = float(2.0 * norm.sf(z))

    return auc, bh_adjust(pvals)


def presto_sparse_csr(csr, cl_labels: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Presto Wilcoxon AUC and per-cluster BH FDR across all 36,844 sparse RNA genes."""
    n_feat, n_cells = csr.shape
    n_cl = len(clusters)
    auc = np.full((n_cl, n_feat), 0.5, dtype=np.float64)
    pvals = np.ones((n_cl, n_feat), dtype=np.float64)

    cl_codes = np.full(n_cells, -1, dtype=np.int32)
    for ci, c in enumerate(clusters):
        cl_codes[cl_labels == c] = ci
    cl_ns = np.array([int((cl_codes == ci).sum()) for ci in range(n_cl)], dtype=np.float64)
    n2s = n_cells - cl_ns
    indptr = csr.indptr
    indices = csr.indices
    data = csr.data

    for fi in range(n_feat):
        st, en = indptr[fi], indptr[fi + 1]
        nnz = en - st
        if nnz == 0:
            continue
        nz_vals = data[st:en]
        nz_cols = indices[st:en]
        n_zero = n_cells - nnz
        nz_ranks = rankdata(nz_vals, method="average") + n_zero
        zero_rank = 0.5 * (n_zero + 1.0)
        _, counts = np.unique(nz_vals, return_counts=True)
        tie_term = (float(n_zero) ** 3 - float(n_zero)) + float(
            np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64))
        )
        codes = cl_codes[nz_cols]
        valid = codes >= 0
        c_v = codes[valid]
        r_v = nz_ranks[valid]
        nz_cnt = np.bincount(c_v, minlength=n_cl)
        nz_rsum = np.bincount(c_v, weights=r_v, minlength=n_cl)
        z_cnt = cl_ns - nz_cnt
        r_sum = nz_rsum + z_cnt * zero_rank
        u = r_sum - 0.5 * cl_ns * (cl_ns + 1.0)
        denom = cl_ns * n2s
        auc[:, fi] = np.where(denom > 0, u / np.maximum(denom, 1.0), 0.5)
        mu = 0.5 * denom
        var = (denom / 12.0) * ((n_cells + 1.0) - tie_term / (n_cells * (n_cells - 1.0)))
        ok = var > 0
        z = np.zeros(n_cl, dtype=np.float64)
        z[ok] = np.abs(u[ok] - mu[ok]) / np.sqrt(var[ok])
        pvals[ok, fi] = 2.0 * norm.sf(z[ok])

    return auc, bh_adjust(pvals)


def split_motif_genes(raw_m: str) -> list[str]:
    """Split JASPAR motif name (including '::' heterodimers like FOSL1::JUNB) into human TF symbols."""
    s = str(raw_m).strip()
    if "(" in s:
        s = s.split("(", 1)[0]
    return [p.strip().upper() for p in s.split("::") if p.strip()]


def format_orf_isoform(orf: str, iso_map: dict[str, str]) -> str:
    """Return published <GENE>-<isoform> label (e.g., CDX1-1, TBXT-2) via Table S1A."""
    pref = orf.split("-", 1)[0].strip()
    if pref in iso_map:
        return iso_map[pref]
    gene = orf.split("-", 1)[1].strip() if "-" in orf else orf
    gene = "TBXT" if gene == "T" else gene
    return f"{gene}-1"


def relax_label_positions(ys_desc: list[float], min_gap: float, y_min: float, y_max: float) -> list[float]:
    """Place selective callout labels near their exact row y-positions with zero overlap."""
    n = len(ys_desc)
    if n == 0:
        return []
    pos = np.array(ys_desc, dtype=np.float64)
    # Forward-backward isotonic relaxation keeping labels in [y_min, y_max] with spacing >= min_gap
    for _ in range(30):
        pos = np.clip(pos, y_min, y_max)
        for i in range(1, n):
            if pos[i - 1] - pos[i] < min_gap:
                mid = 0.5 * (pos[i - 1] + pos[i])
                pos[i - 1] = mid + 0.5 * min_gap
                pos[i] = mid - 0.5 * min_gap
        pos = np.clip(pos, y_min, y_max)
        for i in range(n - 2, -1, -1):
            if pos[i] - pos[i + 1] < min_gap:
                pos[i] = pos[i + 1] + min_gap
        if pos[0] > y_max:
            shift = pos[0] - y_max
            pos -= shift
            for i in range(n - 1):
                if pos[i] - pos[i + 1] < min_gap:
                    pos[i + 1] = pos[i] - min_gap
    return pos.tolist()


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    iso_map = load_isoform_map(data_dir)
    root_attrs = parse_shareseq_rds(data_dir, out_dir)
    meta = extract_metadata(root_attrs)
    cv_mat, motif_ids, motif_to_tf = extract_chromvar_and_motifs(root_attrs)
    assays = r_vec_as_dict(root_attrs["assays"])
    rna_a = attrs_to_dict(assays["RNA"])
    rna_csc, rna_genes, _ = extract_dgc_matrix(rna_a["data"])
    del root_attrs

    cl_labels = meta["cluster_label"].values
    all_clusters = ["0"] + CL_ORDER
    cl_to_pos = {c: i for i, c in enumerate(CL_ORDER)}
    cl_to_grn = {c: gid for gid, cl_list in GRN_BLOCKS for c in cl_list}

    # 1. Left panel: TF ORF percentage per cluster (n_cells >= 20); assign to peak cluster by cluster-size-normalized enrichment
    tf_counts = meta["TF"].value_counts()
    valid_tfs = set(tf_counts[tf_counts >= 20].index)
    meta_v = meta[meta["TF"].isin(valid_tfs)]
    ct_tf = pd.crosstab(meta_v["TF"], meta_v["cluster_label"]).reindex(columns=all_clusters, fill_value=0)
    pct_tf = ct_tf.div(ct_tf.sum(axis=1), axis=0) * 100.0
    cl_totals = ct_tf.sum(axis=0).replace(0, 1)
    freq_cl = ct_tf.div(cl_totals, axis=1)
    norm_pct_tf = freq_cl.div(freq_cl.sum(axis=1), axis=0) * 100.0

    # Assign each enriched TF ORF to its peak differentiated cluster (cluster-size-normalized to avoid big-cluster bias)
    norm_diff = norm_pct_tf[CL_ORDER]
    pct_diff = pct_tf[CL_ORDER]
    orf_peak_pos = np.argmax(norm_diff.values, axis=1)
    orf_peak_norm = norm_diff.values[np.arange(len(norm_diff)), orf_peak_pos]
    orf_peak_pct = pct_diff.values[np.arange(len(pct_diff)), orf_peak_pos]

    orf_by_grn: dict[str, list[tuple[int, float, str]]] = {gid: [] for gid, _ in GRN_BLOCKS}
    for oi, orf in enumerate(pct_diff.index):
        if orf_peak_pct[oi] > 4.0 or orf_peak_norm[oi] > 18.0:
            ppos = int(orf_peak_pos[oi])
            gid = cl_to_grn[CL_ORDER[ppos]]
            orf_by_grn[gid].append((ppos, float(orf_peak_pct[oi]), orf))

    orf_blocks: list[tuple[str, list[str]]] = []
    for gid, cl_list in GRN_BLOCKS:
        items = sorted(orf_by_grn[gid], key=lambda x: (x[0], -x[1]))
        if len(items) > 24:
            per_cl = max(6, (24 + len(cl_list) - 1) // len(cl_list))
            kept = []
            for c in cl_list:
                cpos = cl_to_pos[c]
                c_items = [it for it in items if it[0] == cpos]
                kept.extend(c_items[:per_cl])
            items = sorted(kept, key=lambda x: (x[0], -x[1]))
        orf_blocks.append((gid, [it[2] for it in items]))

    # 2. Right panel: FULL-SCOPE Presto Wilcoxon AUC + per-cluster BH FDR across ALL 633 motifs & ALL 36,844 RNA genes
    cv_auc27, cv_fdr27 = presto_dense(cv_mat, cl_labels, all_clusters)
    rna_csr = rna_csc.tocsr()
    rna_auc27, rna_fdr27 = presto_sparse_csr(rna_csr, cl_labels, all_clusters)
    del rna_csc, rna_csr

    cv_auc = cv_auc27[1:]
    cv_fdr = cv_fdr27[1:]
    rna_auc = rna_auc27[1:]
    rna_fdr = rna_fdr27[1:]

    rna_gene_to_idx = {g.upper(): i for i, g in enumerate(rna_genes)}
    if "T" in rna_gene_to_idx and "TBXT" not in rna_gene_to_idx:
        rna_gene_to_idx["TBXT"] = rna_gene_to_idx["T"]

    # Split "::" heterodimer JASPAR motifs into constituent human TF genes
    gene_to_motifs: dict[str, list[tuple[int, str, bool]]] = {}
    for mi, mid in enumerate(motif_ids):
        raw_m = motif_to_tf.get(mid, "")
        is_dimer = "::" in raw_m
        for g in split_motif_genes(raw_m):
            if g in rna_gene_to_idx:
                gene_to_motifs.setdefault(g, []).append((mi, raw_m, is_dimer))

    motif_genes_valid = sorted(gene_to_motifs.keys())
    n_g = len(motif_genes_valid)
    mean_auc = np.zeros((len(CL_ORDER), n_g), dtype=np.float64)
    sig_both = np.zeros((len(CL_ORDER), n_g), dtype=bool)
    chosen_motif = []
    for gi, g in enumerate(motif_genes_valid):
        ri = rna_gene_to_idx[g]
        best_tuple = None
        for mi, raw_m, is_dimer in gene_to_motifs[g]:
            s_both = (cv_fdr[:, mi] < 0.05) & (rna_fdr[:, ri] < 0.05) & (cv_auc[:, mi] > 0.5) & (rna_auc[:, ri] > 0.5)
            ma = 0.5 * (cv_auc[:, mi] + rna_auc[:, ri])
            # Prefer motif with highest significant mean_auc; slight tie-break toward homodimer
            sc = float(ma[s_both].max()) if s_both.any() else float(ma.max()) * 0.1
            key = (int(s_both.any()), round(sc, 4), int(not is_dimer), sc)
            if best_tuple is None or key > best_tuple[0]:
                best_tuple = (key, raw_m, s_both, ma)
        chosen_motif.append(best_tuple[1])
        sig_both[:, gi] = best_tuple[2]
        mean_auc[:, gi] = best_tuple[3]

    down_gene_to_idx = {g: i for i, g in enumerate(motif_genes_valid)}

    # Assign each significant downstream TF to the GRN of its peak significant cluster, ordered along diagonal
    down_by_grn: dict[str, list[tuple[int, float, str]]] = {gid: [] for gid, _ in GRN_BLOCKS}
    for gi, g in enumerate(motif_genes_valid):
        sig_cis = np.where(sig_both[:, gi])[0]
        if len(sig_cis) == 0:
            continue
        best_ci = int(sig_cis[np.argmax(mean_auc[sig_cis, gi])])
        best_val = float(mean_auc[best_ci, gi])
        gid = cl_to_grn[CL_ORDER[best_ci]]
        down_by_grn[gid].append((best_ci, best_val, g))

    down_blocks: list[tuple[str, list[str]]] = []
    for gid, cl_list in GRN_BLOCKS:
        items = sorted(down_by_grn[gid], key=lambda x: (x[0], -x[1]))
        # Purely data-driven row cap per GRN balanced across constituent clusters by peak mean AUC
        max_per_grn = 30
        if len(items) > max_per_grn:
            per_cl = max(8, (max_per_grn + len(cl_list) - 1) // len(cl_list))
            kept_items = []
            for c in cl_list:
                cpos = cl_to_pos[c]
                c_items = [it for it in items if it[0] == cpos]
                kept_items.extend(c_items[:per_cl])
            items = sorted(kept_items, key=lambda x: (x[0], -x[1]))
        down_blocks.append((gid, [it[2] for it in items]))

    top_orf_genes = {
        ("TBXT" if o.split("-", 1)[1].strip() == "T" else o.split("-", 1)[1].strip())
        for _, bl in orf_blocks
        for o in bl
    }
    all_down_genes = {g for _, bl in down_blocks for g in bl}
    dual_role_display = top_orf_genes & all_down_genes

    # Positive feedback TFs: enriched upstream ORF (>10% in cluster or top-6 >5%) that is also sig downstream TF in same cluster
    feedback_global: set[str] = set()
    for cl_i, cl in enumerate(CL_ORDER):
        top_c = pct_tf[cl][pct_tf[cl] > 5.0].sort_values(ascending=False).head(6).index.tolist()
        for orf in top_c:
            g = orf.split("-", 1)[1].strip()
            g_norm = "TBXT" if g == "T" else g
            if g_norm in down_gene_to_idx and sig_both[cl_i, down_gene_to_idx[g_norm]]:
                feedback_global.add(g_norm)

    # Save exact data tables
    orf_all_list = [o for _, bl in orf_blocks for o in bl]
    df_up = pct_tf.loc[orf_all_list, CL_ORDER].copy()
    df_up.insert(0, "isoform_label", [format_orf_isoform(o, iso_map) for o in orf_all_list])
    df_up.to_csv(out_dir / "fig6c_upstream_tf_orf_pct.csv")
    down_all_list = [g for _, bl in down_blocks for g in bl]
    df_down = pd.DataFrame(
        mean_auc[:, [down_gene_to_idx[g] for g in down_all_list]].T,
        index=down_all_list,
        columns=CL_ORDER,
    )
    df_down.to_csv(out_dir / "fig6c_downstream_tf_mean_auc.csv")

    # 3. Render Figure 6C matching published layout, crisp diagonal blocks, and selective angled leader labels
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
        }
    )
    n_blocks = len(GRN_BLOCKS)
    # Uniform-ish block heights matching published Figure 6C visual proportions
    heights = [1.05, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05, 0.95]
    fig = plt.figure(figsize=(9.2, 9.6), dpi=300)
    gs = fig.add_gridspec(n_blocks, 2, height_ratios=heights, wspace=0.31, hspace=0.075)

    blue_col = "#1f77b4"
    im_left = None
    im_right = None
    axes_l = []
    axes_r = []

    for bi in range(n_blocks):
        grn_id = GRN_BLOCKS[bi][0]
        ax_l = fig.add_subplot(gs[bi, 0])
        ax_r = fig.add_subplot(gs[bi, 1])
        axes_l.append(ax_l)
        axes_r.append(ax_r)

        bl_orfs = orf_blocks[bi][1]
        mat_l = pct_tf.loc[bl_orfs, CL_ORDER].values if bl_orfs else np.zeros((1, len(CL_ORDER)))
        im_left = ax_l.imshow(
            np.clip(mat_l, 0.0, 30.0),
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=30.0,
            interpolation="none",
        )
        ax_l.set_ylabel(grn_id, rotation=0, labelpad=14, va="center", fontsize=10.5)
        ax_l.set_yticks([])

        bl_down = down_blocks[bi][1]
        mat_r = (
            mean_auc[:, [down_gene_to_idx[g] for g in bl_down]].T
            if bl_down
            else np.full((1, len(CL_ORDER)), 0.5)
        )
        im_right = ax_r.imshow(
            np.clip(mat_r, 0.50, 0.65),
            aspect="auto",
            cmap="viridis",
            vmin=0.50,
            vmax=0.65,
            interpolation="none",
        )
        ax_r.set_yticks([])

        for ax in (ax_l, ax_r):
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xticks(np.arange(len(CL_ORDER)))
            if bi == n_blocks - 1:
                ax.set_xticklabels(CL_ORDER, rotation=90, fontsize=7.6)
                ax.set_xlabel("cluster", fontsize=9.0, labelpad=3)
                ax.tick_params(axis="x", length=0, pad=2)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)

    axes_l[0].set_title("TF ORF", fontsize=10.5, pad=6)
    axes_r[0].set_title("downstream TF", fontsize=10.5, pad=6)
    fig.subplots_adjust(left=0.075, right=0.895, top=0.935, bottom=0.115)
    fig.canvas.draw()

    # Place GRN header neatly above "1"
    bb0 = axes_l[0].get_position()
    fig.text(bb0.x0 - 0.032, bb0.y1 + 0.008, "GRN", ha="center", va="bottom", fontsize=10.0)

    # Selective angled leader labels placed per GRN block (keeping every tick strictly beside its own GRN!)
    def add_selective_labels(axes_col, blocks_data, is_left: bool) -> None:
        bb_top = axes_col[0].get_position()
        x_edge = bb_top.x1
        min_gap = 0.0126
        max_per_block = 7
        last_y_placed = 1.0

        for bi, ax in enumerate(axes_col):
            bb = ax.get_position()
            items = blocks_data[bi][1]
            n_rows = len(items)
            if n_rows == 0:
                continue
            sel_idxs = []
            for ri, item in enumerate(items):
                lbl = format_orf_isoform(item, iso_map) if is_left else item
                if (lbl in LEFT_PRIORITY_ORFS) if is_left else (lbl in RIGHT_PRIORITY_TFS):
                    sel_idxs.append(ri)
            if len(sel_idxs) < 2:
                for ri in range(min(3, n_rows)):
                    if ri not in sel_idxs:
                        sel_idxs.append(ri)
            sel_idxs = sorted(set(sel_idxs))
            if len(sel_idxs) > max_per_block:
                # Evenly subsample across the block so top/mid/bottom clusters stay represented
                pick = np.linspace(0, len(sel_idxs) - 1, max_per_block, dtype=int)
                sel_idxs = [sel_idxs[k] for k in sorted(set(pick.tolist()))]

            entries = []
            for ri in sel_idxs:
                y_row = bb.y1 - ((ri + 0.5) / n_rows) * bb.height
                item = items[ri]
                if is_left:
                    lbl = format_orf_isoform(item, iso_map)
                    g_raw = item.split("-", 1)[1].strip() if "-" in item else item
                    gn = "TBXT" if g_raw == "T" else g_raw
                    is_blue = gn in dual_role_display
                else:
                    lbl = item
                    is_blue = item in dual_role_display
                entries.append((y_row, lbl, is_blue))

            entries.sort(key=lambda e: -e[0])
            y_hi_blk = min(bb.y1 + 0.002, last_y_placed - min_gap)
            y_lo_blk = bb.y0 - 0.002
            y_placed = relax_label_positions(
                [e[0] for e in entries],
                min_gap=min_gap,
                y_min=y_lo_blk,
                y_max=y_hi_blk,
            )
            if y_placed:
                last_y_placed = min(last_y_placed, y_placed[-1])
            for (y_row, lbl, is_blue), y_lbl in zip(entries, y_placed):
                line = matplotlib.lines.Line2D(
                    [x_edge + 0.002, x_edge + 0.011],
                    [y_row, y_lbl],
                    transform=fig.transFigure,
                    color="black",
                    lw=0.68,
                    clip_on=False,
                )
                fig.add_artist(line)
                fig.text(
                    x_edge + 0.014,
                    y_lbl,
                    lbl,
                    ha="left",
                    va="center",
                    fontsize=7.2,
                    fontstyle="italic",
                    color=blue_col if is_blue else "black",
                )

    add_selective_labels(axes_l, orf_blocks, is_left=True)
    add_selective_labels(axes_r, down_blocks, is_left=False)

    # Bottom horizontal colorbars matching published Figure 6C
    bb_l = axes_l[-1].get_position()
    bb_r = axes_r[-1].get_position()
    cax_l = fig.add_axes([bb_l.x0 + 0.06, 0.030, bb_l.width * 0.56, 0.013])
    cb_l = fig.colorbar(im_left, cax=cax_l, orientation="horizontal")
    cb_l.outline.set_visible(False)
    cb_l.set_ticks([0, 10, 20, 30])
    cb_l.set_ticklabels(["0", "10", "20", ">30"])
    cb_l.ax.tick_params(labelsize=8.0, length=2, pad=2)
    cb_l.ax.set_title("percent cells with TF ORF", fontsize=8.5, pad=4)

    cax_r = fig.add_axes([bb_r.x0 + 0.06, 0.030, bb_r.width * 0.56, 0.013])
    cb_r = fig.colorbar(im_right, cax=cax_r, orientation="horizontal")
    cb_r.outline.set_visible(False)
    cb_r.set_ticks([0.50, 0.55, 0.60, 0.65])
    cb_r.set_ticklabels(["<0.50", "0.55", "0.60", ">0.65"])
    cb_r.ax.tick_params(labelsize=8.0, length=2, pad=2)
    cb_r.ax.set_title("average TF motif and RNA AUC", fontsize=8.5, pad=4)

    fig.savefig(out_dir / "fig6c.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig6c.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    def cl_top_orfs(cl: str) -> set[str]:
        s = pct_tf[cl]
        return {o.split("-", 1)[1].strip() for o in s[s > 5.0].sort_values(ascending=False).head(6).index}

    def cl_sig_down(cl: str) -> set[str]:
        ci = cl_to_pos[cl]
        return {motif_genes_valid[i] for i in np.where(sig_both[ci])[0]}

    grn8_ok = ({"CDX1", "CDX2"} <= cl_top_orfs("6.0")) and ("HOXD11" in cl_top_orfs("6.1")) and ({"CDX1", "CDX2", "CDX4", "HOXA10"} <= cl_sig_down("6.0"))
    grn3_ok = ({"ASCL2", "ASCL3", "ASCL4"} <= cl_top_orfs("8.0")) and ("NHLH1" in cl_top_orfs("8.1")) and ({"FOXA1", "FOXA2", "FOXP1", "FOXP2"} <= cl_sig_down("8.0"))
    grn6_ok = ({"MSGN1", "MESP1", "MESP2"} <= cl_top_orfs("7.0")) and ({"GATA4", "MSGN1", "MEIS2"} <= cl_sig_down("7.0"))
    grn4_ok = ("GRHL3" in cl_top_orfs("9.1")) and ({"GRHL1", "GRHL2", "TFAP2C", "TEAD4"} <= cl_sig_down("9.1"))
    grn5_ok = ("FLI1" in cl_top_orfs("10")) and ({"FLI1", "ERG", "ETS1", "FOS", "JUNB", "BACH1"} <= (cl_sig_down("3.3") | cl_sig_down("9.0") | cl_sig_down("10") | cl_sig_down("7.1")))

    n_with_iso = sum("-" in format_orf_isoform(o, iso_map) and format_orf_isoform(o, iso_map).rsplit("-", 1)[1].isdigit() for o in orf_all_list)
    metrics = {
        "n_grn_blocks": int(n_blocks),
        "n_clusters_plotted": int(len(CL_ORDER)),
        "n_upstream_orfs_selected": int(len(orf_all_list)),
        "n_upstream_orfs_with_isoform_number": int(n_with_iso),
        "all_upstream_orfs_have_isoform_id": bool(n_with_iso == len(orf_all_list) and len(orf_all_list) > 0),
        "n_downstream_tfs_selected": int(len(down_all_list)),
        "n_positive_feedback_tfs": int(len(feedback_global)),
        "n_dual_role_displayed": int(len(dual_role_display)),
        "feedback_tfs_list": sorted(feedback_global),
        "key_feedback_tfs_recovered": bool({"KLF5", "FIGLA", "MSGN1", "ATOH7"}.issubset(feedback_global)),
        "grn8_cdx_hox_match": bool(grn8_ok),
        "grn3_ascl_fox_match": bool(grn3_ok),
        "grn6_msgn1_gata_match": bool(grn6_ok),
        "grn4_grhl_trophoblast_match": bool(grn4_ok),
        "grn5_fli1_endothelial_match": bool(grn5_ok),
        "key_grn_upstream_downstream_match": bool(grn8_ok and grn3_ok and grn6_ok and grn4_ok and grn5_ok),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
