#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure 5F: Distribution of distinct Hotspot spatial modules per multi-isoform gene."""

from __future__ import annotations

import gzip
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import bh_adjust, data_path, get_dirs, read_xlsx_sheet, write_metrics


def denovo_bernoulli_hotspot_iso_check(binned_iso_path: Path, sample_id: int = 5) -> dict[str, int]:
    """Run vectorized Bernoulli Hotspot autocorrelation (k=36, FDR<0.01) on posterior ISO bins."""
    iso_b = ad.read_h5ad(binned_iso_path, backed="r")
    vnames = iso_b.var_names.astype(str).values
    iso_cols = np.where([v.startswith("ENSMUST") for v in vnames])[0]
    ms = (iso_b.obs["sample"].values == sample_id)
    xy = np.asarray(iso_b.obsm["spatial"][ms], dtype=np.float64)
    n_bins = int(ms.sum())

    # Gaussian k=36 spatial weights (same formula as Hotspot)
    tree = cKDTree(xy)
    dists, nbrs = tree.query(xy, k=37)
    dists, nbrs = dists[:, 1:], nbrs[:, 1:]
    sigma = np.maximum(dists[:, 11], 1e-6)[:, None]
    w = np.exp(-0.5 * (dists / sigma) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(n_bins, dtype=np.int32), 36)
    W = csr_matrix((w.ravel(), (rows, nbrs.ravel())), shape=(n_bins, n_bins))
    w_sym_sq_sum = float(W.multiply(W).sum() + W.multiply(W.T).sum())

    # Stream binary CSR for ISO columns directly via h5py (keeps peak RAM < 600 MB)
    import h5py

    iso_b.file.close()
    row_idx = np.where(ms)[0]
    col_map = np.full(len(vnames), -1, dtype=np.int32)
    col_map[iso_cols] = np.arange(len(iso_cols), dtype=np.int32)
    with h5py.File(binned_iso_path, "r") as f:
        indptr = f["X/indptr"][:]
        ds_idx = f["X/indices"]
        ds_dat = f["X/data"]
        r0, r1 = int(row_idx[0]), int(row_idx[-1])
        assert len(row_idx) == (r1 - r0 + 1), "Expected contiguous Sample 5 rows"
        p0, p1 = int(indptr[r0]), int(indptr[r1 + 1])
        raw_idx = ds_idx[p0:p1]
        raw_dat = ds_dat[p0:p1]
        mapped = col_map[raw_idx]
        keep_nz = (mapped >= 0) & (raw_dat > 0)
        sub_ip = indptr[r0 : r1 + 2] - p0
        row_ids = np.repeat(np.arange(n_bins, dtype=np.int32), np.diff(sub_ip))
        X_sp = csr_matrix(
            (np.ones(int(keep_nz.sum()), dtype=np.float32), (row_ids[keep_nz], mapped[keep_nz])),
            shape=(n_bins, len(iso_cols)),
            dtype=np.float32,
        )

    p = np.asarray(X_sp.mean(axis=0)).ravel().astype(np.float64)
    var = p * (1.0 - p)
    valid = (p > 0.0) & (p < 1.0)
    z_scores = np.zeros(len(iso_cols), dtype=np.float64)
    # Process in 1000-column blocks to keep RAM bounded
    X_csc = X_sp.tocsc()
    for c0 in range(0, len(iso_cols), 1000):
        c1 = min(len(iso_cols), c0 + 1000)
        Xc = X_csc[:, c0:c1].toarray() - p[c0:c1]
        WX = W.dot(Xc)
        num = np.sum(Xc * WX, axis=0, dtype=np.float64)
        denom = np.sqrt(np.maximum(var[c0:c1] ** 2 * w_sym_sq_sum, 1e-30))
        z_scores[c0:c1] = np.where(valid[c0:c1], num / denom, 0.0)

    pvals = norm.sf(z_scores)
    padj = bh_adjust(pvals)
    sig_set = set(vnames[iso_cols[padj < 0.01]])
    return {"n_bins_s5": n_bins, "n_iso_tested": int(len(iso_cols)), "n_iso_fdr_lt_0p01": int(len(sig_set)), "sig_set": sig_set}


def parse_gtf_transcript_to_gene(gtf_gz_path: Path, target_tids: set[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Map ENSMUST transcript_id -> (gene_id, gene_name) from Ensembl GRCm38.102 GTF."""
    tid_to_gid: dict[str, str] = {}
    tid_to_gname: dict[str, str] = {}
    re_tid = re.compile(r'transcript_id "([^"]+)"')
    re_gid = re.compile(r'gene_id "([^"]+)"')
    re_gn = re.compile(r'gene_name "([^"]+)"')
    with gzip.open(gtf_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or "\ttranscript\t" not in line:
                continue
            mt = re_tid.search(line)
            if not mt:
                continue
            tid = mt.group(1)
            if tid in target_tids:
                mg = re_gid.search(line)
                gid = mg.group(1) if mg else tid
                mn = re_gn.search(line)
                gname = mn.group(1) if mn else gid
                tid_to_gid[tid] = gid
                tid_to_gname[tid] = gname
    return tid_to_gid, tid_to_gname


def count_modules_by_grouping(
    s3_pairs: list[tuple[str, str]], tid_to_key: dict[str, str]
) -> tuple[Counter[int], Counter[int], list[dict[str, object]]]:
    """STAR Methods p. e7 rule: >= 2 Hotspot-passing isoforms AND >= 1 assigned to a module (!= -1.0)."""
    gene_mods_all: dict[str, list[str]] = defaultdict(list)
    for fid, mod in s3_pairs:
        key = tid_to_key.get(fid, "")
        if key:
            gene_mods_all[key].append(mod)

    dist_incl: Counter[int] = Counter()
    dist_excl: Counter[int] = Counter()
    rows: list[dict[str, object]] = []
    for key, mods in sorted(gene_mods_all.items()):
        if len(mods) < 2:
            continue
        assigned = [m for m in mods if m not in ("-1", "-1.0", "None", "")]
        if len(assigned) < 1:
            continue
        n_incl = len(set(mods))
        n_excl = len(set(assigned))
        dist_incl[n_incl] += 1
        dist_excl[n_excl] += 1
        rows.append(
            {
                "gene_key": key,
                "n_hotspot_isoforms": len(mods),
                "n_distinct_modules_incl_neg1": n_incl,
                "n_distinct_modules_excl_neg1": n_excl,
            }
        )
    return dist_incl, dist_excl, rows


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    # Load Table S3 Posterior Hotspot module assignments (mmc4.xlsx Sheet1, Posterior columns)
    s1_rows = read_xlsx_sheet(data_path(data_dir, "mmc4"), "Sheet1")
    post_col = next(i for i, v in enumerate(s1_rows[0]) if v and "Posterior" in str(v))
    s3_pairs: list[tuple[str, str]] = []
    s3_iso_ids: set[str] = set()
    for r in s1_rows[3:]:
        if not r or len(r) <= post_col + 1 or not r[post_col]:
            continue
        fid = str(r[post_col]).strip()
        mod = str(r[post_col + 1]).strip()
        if fid.startswith("ENSMUST"):
            s3_iso_ids.add(fid)
            s3_pairs.append((fid, mod))

    # Map all 3,754 Posterior ENSMUST isoforms via Ensembl GRCm38.102 GTF (both gene_id and gene_name)
    gtf_path = data_dir / "Mus_musculus.GRCm38.102.gtf.gz"
    if not gtf_path.exists():
        raise FileNotFoundError(f"Missing Ensembl GTF: {gtf_path}")
    tid_to_gid, tid_to_gname = parse_gtf_transcript_to_gene(gtf_path, s3_iso_ids)

    dist_gid_incl, dist_gid_excl, rows_gid = count_modules_by_grouping(s3_pairs, tid_to_gid)
    dist_gn_incl, dist_gn_excl, rows_gn = count_modules_by_grouping(s3_pairs, tid_to_gname)

    df_elig = pd.DataFrame(rows_gid)
    df_elig.to_csv(out_dir / "fig5f_modules_per_gene.csv", index=False)

    # Cross-check de novo Bernoulli Hotspot autocorrelation on binned_ISO_ccf.h5ad Sample 5
    dn = denovo_bernoulli_hotspot_iso_check(data_path(data_dir, "binned_iso"), sample_id=5)
    s3_recall = len(s3_iso_ids & dn["sig_set"]) / max(len(s3_iso_ids), 1)

    # Plot Figure 5F (Ensembl gene_id grouping including -1.0 matches ISO_Codebook_3 1:1: {1:214, 2:627, 3:60, 4:9, 5:1})
    xs = [1, 2, 3, 4, 5]
    heights = [dist_gid_incl.get(k, 0) for k in xs]

    fig, ax = plt.subplots(figsize=(3.1, 3.2), dpi=300)
    ax.bar(xs, heights, width=1.0, color="#a4ccf0", edgecolor="#222222", linewidth=0.85)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 800)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.tick_params(labelsize=11, length=5, width=0.9)
    ax.set_xlabel("modules per gene", fontsize=13.5, labelpad=4)
    ax.set_ylabel("number of genes", fontsize=13.5, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5f.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "fig5f",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_posterior_hotspot_isoforms_s3": int(len(s3_iso_ids)),
        "n_gtf_matched_isoforms": int(len(tid_to_gid)),
        "n_eligible_genes": int(len(rows_gid)),
        "n_eligible_genes_gtf_gene_name": int(len(rows_gn)),
        "genes_with_1_module": int(dist_gid_incl.get(1, 0)),
        "genes_with_2_modules": int(dist_gid_incl.get(2, 0)),
        "genes_with_3_modules": int(dist_gid_incl.get(3, 0)),
        "genes_with_4_modules": int(dist_gid_incl.get(4, 0)),
        "counts_incl_neg1": {str(k): int(dist_gid_incl.get(k, 0)) for k in xs},
        "counts_excl_neg1": {str(k): int(dist_gid_excl.get(k, 0)) for k in xs},
        "counts_gtf_gene_name_incl_neg1": {str(k): int(dist_gn_incl.get(k, 0)) for k in xs},
        "counts_gtf_gene_name_excl_neg1": {str(k): int(dist_gn_excl.get(k, 0)) for k in xs},
        "denovo_hotspot_s5_fdr_lt_0p01": dn["n_iso_fdr_lt_0p01"],
        "denovo_hotspot_s5_recall_of_s3_isoforms": round(float(s3_recall), 4),
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
