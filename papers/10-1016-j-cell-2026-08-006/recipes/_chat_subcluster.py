#!/usr/bin/env python3
"""Track-V2-only deterministic CHAT interneuron subcluster UMAP helper shared by fig2ei.py and fig2eii.py."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
from sklearn.decomposition import PCA
import umap

import _rds_reader as rds_reader


def _orient_chat_umap(
    xy: np.ndarray,
    is_pth2r: np.ndarray,
    gnrh1_expr: np.ndarray,
) -> np.ndarray:
    """Deterministically rotate/reflect 2D CHAT UMAP so CHAT-PTH2R is upper-right and GNRH1+ is upper-left."""
    pts = xy.astype(np.float64) - np.median(xy, axis=0, keepdims=True)
    c_pth = np.median(pts[is_pth2r], axis=0)
    c_drd = np.median(pts[~is_pth2r], axis=0)
    vec = c_pth - c_drd
    # Rotate so vec points at +45 degrees (upper-right: CHAT-DRD2 lower-left, CHAT-PTH2R upper-right)
    ang_cur = np.arctan2(vec[1], vec[0])
    ang_tgt = np.deg2rad(42.0)
    theta = ang_tgt - ang_cur
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    pts = pts @ rot.T

    # Reflect across the diagonal y = x if GNRH1+ hotspot lies below-right of the diagonal instead of upper-left
    m_gnrh = gnrh1_expr > 0
    if m_gnrh.sum() >= 5:
        c_g = np.median(pts[m_gnrh], axis=0)
        # Upper-left of diagonal means y - x > 0
        if (c_g[1] - c_g[0]) < 0:
            pts = pts[:, [1, 0]]
    return pts


def compute_chat_subcluster_umap(
    otherneurons_rds_path: Path,
    genes: Iterable[str],
    seed: int = 42,
) -> dict:
    """Load CHAT interneurons (n=1,080) from Atlas_otherneurons.rds and compute deterministic PCA+UMAP."""
    rds = rds_reader.read_seurat_v5_rds(
        otherneurons_rds_path,
        layers=("counts", "data"),
        reductions=(),
        load_meta=True,
    )
    md = rds["meta"]
    features = rds["features"]
    fmap = {g: i for i, g in enumerate(features)}
    cnt_csc = rds["layers"]["counts"]
    dat_csc = rds["layers"]["data"]

    ct = md["Celltype"].astype(str).to_numpy()
    m_chat = ct == "CHAT interneuron"
    chat_idx = np.where(m_chat)[0]
    subtypes = md.iloc[chat_idx]["Subtype"].astype(str).to_numpy()
    donors = md.iloc[chat_idx]["donor_id"].astype(str).to_numpy()

    sub_cnt = cnt_csc[:, chat_idx].tocsr()
    sub_dat = dat_csc[:, chat_idx].tocsr()

    # Select top 2,000 variable genes expressed in >= 10 CHAT nuclei
    nnz_per_gene = np.diff(sub_dat.indptr)
    elig = np.where(nnz_per_gene >= 10)[0]
    X_elig = sub_dat[elig, :].toarray().astype(np.float64)  # (n_elig, 1080)
    mu = X_elig.mean(axis=1)
    var = X_elig.var(axis=1)
    disp = var / np.maximum(mu, 1e-4)
    n_hvg = min(2000, len(elig))
    top_local = np.argsort(-disp)[:n_hvg]
    X_hvg = X_elig[top_local, :].T  # (1080, n_hvg)
    X_hvg = (X_hvg - X_hvg.mean(axis=0, keepdims=True)) / np.maximum(X_hvg.std(axis=0, keepdims=True), 1e-6)
    X_hvg = np.clip(X_hvg, -10.0, 10.0)

    pca = PCA(n_components=15, svd_solver="full", random_state=seed)
    pcs = pca.fit_transform(X_hvg)

    reducer = umap.UMAP(
        n_neighbors=80,
        min_dist=0.60,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
    )
    xy_raw = reducer.fit_transform(pcs)

    req_genes = sorted(set(list(genes) + ["GNRH1", "ADCYAP1", "DRD2", "PTH2R"]))
    gene_data = {}
    gene_counts = {}
    for g in req_genes:
        if g in fmap:
            gi = fmap[g]
            gene_data[g] = sub_dat[gi, :].toarray().ravel().astype(np.float32)
            gene_counts[g] = sub_cnt[gi, :].toarray().ravel().astype(np.float32)

    is_pth2r = subtypes == "CHAT-PTH2R"
    xy = _orient_chat_umap(xy_raw, is_pth2r, gene_data["GNRH1"])

    gnrh_pos = gene_counts["GNRH1"] > 0
    adcy_pos = gene_counts["ADCYAP1"] > 0
    is_drd2 = subtypes == "CHAT-DRD2"

    return {
        "xy": xy,
        "subtypes": subtypes,
        "donors": donors,
        "features": features,
        "sub_cnt_csr": sub_cnt,
        "gene_data": gene_data,
        "gene_counts": gene_counts,
        "stats": {
            "n_chat_total": int(len(chat_idx)),
            "n_chat_drd2": int(is_drd2.sum()),
            "n_chat_pth2r": int(is_pth2r.sum()),
            "gnrh1_pos_n": int(gnrh_pos.sum()),
            "adcyap1_pos_n": int(adcy_pos.sum()),
            "both_pos_n": int((gnrh_pos & adcy_pos).sum()),
            "neither_n": int((~gnrh_pos & ~adcy_pos).sum()),
            "gnrh1_pos_pct": round(100.0 * float(gnrh_pos.mean()), 2),
            "adcyap1_pos_pct": round(100.0 * float(adcy_pos.mean()), 2),
            "both_pos_pct": round(100.0 * float((gnrh_pos & adcy_pos).mean()), 2),
            "adcyap1_drd2_pct": round(100.0 * float(adcy_pos[is_drd2].mean()), 2),
            "adcyap1_pth2r_pct": round(100.0 * float(adcy_pos[is_pth2r].mean()), 2),
            "gnrh1_drd2_pct": round(100.0 * float(gnrh_pos[is_drd2].mean()), 2),
            "gnrh1_pth2r_pct": round(100.0 * float(gnrh_pos[is_pth2r].mean()), 2),
        },
    }
