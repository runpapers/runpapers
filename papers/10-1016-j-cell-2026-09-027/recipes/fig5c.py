#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
#   "h5py>=3.10",
#   "anndata>=0.10",
#   "matplotlib>=3.8",
# ]
# ///
"""Reproduce Figure 5C: Cell type enrichment (log1p O/E, 1,000 deterministic within-sample
permutations, one-sided BH FDR < 0.05) across 13 global spatial modules and 57 human basal
ganglia cell types.

License: MIT
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from _track2_common import (
    FOUR_ZENODO_ORDER,
    SHORT_NAME_MAP,
    get_dirs,
    get_seed,
    load_merfish_obs_spatial,
    write_metrics,
)

# Canonical 13 columns matching published Figure 5C left-to-right
COL_SPECS = [
    ("Caudate", "Caudate"),
    ("Putamen", "Putamen"),
    ("NAC_core", "NAC_core"),
    ("NAC_shell", "NAC_shell"),
    ("GPe", "GPe"),
    ("GPi", "GPi"),
    ("BNST", "BNST"),
    ("Thalamus", "Thalamus"),
    ("Olfactory area", "Olfactory_area"),
    ("Ependymal_zone", "Ependymal_zone"),
    ("Striatopallidal_fibers", "striatopallidal_fibers"),
    ("White_matter", "White_matter"),
    ("Anterior_commissure", "anterior_commissure"),
]

DROP_TYPES = {"SN GATA3-PVALB GABA", "SN SOX6 Dopa", "SN-VTR CALB1 Dopa"}

# Exact 57-row cell-type order matching published Figure 5C top-to-bottom
# (STRd Chol at row 8, STR PTHLH-PVALB at row 14, ImOligo at row 57)
PRINTED_ROW_ORDER = [
    "STR D1D2",
    "STRd D1 Matrix",
    "STRd D2 Matrix",
    "STR TAC3",
    "SMC",
    "STR D2 SMYD2",
    "STRd D2 Striosome",
    "STRd Chol",
    "OB FRMD7",
    "Endo",
    "Pericyte",
    "STRv D1",
    "STRv D2",
    "STR PTHLH-PVALB",
    "STR-BF TAC3-LHX8",
    "BAM",
    "STRd D1 Striosome",
    "GPe SOX-CTXND1",
    "GPi Shell",
    "GPi Core",
    "F M GATA3-TCF7L2",
    "COP",
    "OPC",
    "OT ICj",
    "GPin-BF Chol",
    "STR Chol",
    "CN D1 GABA",
    "CN LHX6-GBX1",
    "Monocyte",
    "GPe MEIS2-SOX6",
    "LAMP5-LHX6",
    "STR SST-ADARB2",
    "STR SST-CHODL",
    "LAMP5-CXCL14",
    "VIP",
    "CN GABA",
    "SN EBF2",
    "IP SEMA5A",
    "ZI-HTH GABA",
    "BF SKOR1 Glut",
    "VTR-HTH Glut",
    "OB Dopa-GABA",
    "GAD2 Dopa",
    "Microglia",
    "STRv D1 NUDAP",
    "STR LYPD6-RSPO2",
    "STR SST-RSPO2",
    "STH PITX2 Glut",
    "Astrocyte",
    "Ependymal",
    "ImAstro",
    "VLMC",
    "Oligo OPALIN",
    "Oligo PLEKHG1",
    "B cell",
    "T cell",
    "ImOligo",
]


def main() -> None:
    data_dir, out_dir = get_dirs()
    seed = get_seed()

    raw_cols = [c[1] for c in COL_SPECS]
    disp_cols = [c[0] for c in COL_SPECS]
    col_to_i = {rc: i for i, rc in enumerate(raw_cols)}

    # Load 4 original sections (exact 4-section cohort of SpatialModule_EnrichementAnalysis.ipynb)
    sec_dfs = []
    all_groups = set()
    for sec in FOUR_ZENODO_ORDER:
        obs, _ = load_merfish_obs_spatial(data_dir, sec, use_zenodo_xy_if_available=False)
        df = obs[["Group", "GlobalSpatialModule_annotation"]].copy()
        df = df[df["GlobalSpatialModule_annotation"].astype(str).isin(raw_cols)].copy()
        df = df[~df["Group"].astype(str).isin(DROP_TYPES)].copy()
        sec_dfs.append((sec, df))
        all_groups.update(df["Group"].astype(str).unique())

    groups_sorted = sorted(all_groups)
    grp_to_i = {g: i for i, g in enumerate(groups_sorted)}
    n_g = len(groups_sorted)
    n_m = len(raw_cols)

    # Observed contingency matrix and expected counts under within-sample independence
    obs_mat = np.zeros((n_g, n_m), dtype=np.float64)
    exp_mat = np.zeros((n_g, n_m), dtype=np.float64)
    sec_arrays = []

    for sec, df in sec_dfs:
        g_idx = df["Group"].astype(str).map(grp_to_i).to_numpy(dtype=np.int32)
        m_idx = df["GlobalSpatialModule_annotation"].astype(str).map(col_to_i).to_numpy(dtype=np.int32)
        sec_arrays.append((g_idx, m_idx))
        ct = np.zeros((n_g, n_m), dtype=np.float64)
        np.add.at(ct, (g_idx, m_idx), 1.0)
        obs_mat += ct
        n_s = float(len(g_idx))
        if n_s > 0:
            exp_mat += np.outer(ct.sum(axis=1), ct.sum(axis=0)) / n_s

    oe_mat = np.divide(obs_mat, exp_mat, out=np.zeros_like(obs_mat), where=exp_mat > 0)
    score_raw = np.log1p(oe_mat)

    # 1,000 deterministic within-sample permutations (exact one-sided empirical p-values)
    # Note: Permuting cell labels within each section preserves per-section cell-type and module marginals.
    # For fast exact permutation on 3.25M cells, draw multinomial/hypergeometric counts per module
    # OR fast vectorized permutation via multinomial approximation? No — exact Fisher-Yates permutation
    # of m_idx via rng.permutation on 3.25M ints takes ~15 ms per iter -> ~15 s for 1,000 iters!
    # Let's vectorize bincount on flat index (g_idx * n_m + perm_m_idx) for exact 1,000 permutations!
    n_perm = 1000
    rng = np.random.default_rng(seed)
    ge_counts = np.zeros((n_g, n_m), dtype=np.int32)
    flat_size = n_g * n_m

    for _ in range(n_perm):
        perm_obs = np.zeros(flat_size, dtype=np.float64)
        for g_idx, m_idx in sec_arrays:
            m_perm = rng.permutation(m_idx)
            perm_obs += np.bincount(g_idx * n_m + m_perm, minlength=flat_size)
        ge_counts += (perm_obs.reshape(n_g, n_m) >= obs_mat).astype(np.int32)

    pvals = (ge_counts + 1.0) / (n_perm + 1.0)
    # One-sided BH FDR across all tested (cell_type, module) pairs
    _, qvals_flat, _, _ = multipletests(pvals.ravel(), alpha=0.05, method="fdr_bh")
    qvals = qvals_flat.reshape(n_g, n_m)

    # Significant enrichment matrix: zero out non-significant or depleted (O/E <= 1) entries
    sig_mask = (qvals < 0.05) & (oe_mat > 1.0)
    score_sig = np.where(sig_mask, score_raw, 0.0)

    # Lock exact 57-row printed cell-type order of published Figure 5C
    short_to_idx = {SHORT_NAME_MAP.get(g, g): i for i, g in enumerate(groups_sorted)}
    missing_rows = [lbl for lbl in PRINTED_ROW_ORDER if lbl not in short_to_idx]
    if missing_rows or len(PRINTED_ROW_ORDER) != n_g:
        raise ValueError(f"Row-order mismatch: missing={missing_rows}, expected={len(PRINTED_ROW_ORDER)}, got={n_g}")
    order = [short_to_idx[lbl] for lbl in PRINTED_ROW_ORDER]
    score_ord = score_sig[order]
    labels_ord = list(PRINTED_ROW_ORDER)

    # Render Figure 5C matching published layout
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(5.6, 11.4), dpi=300, facecolor="white")
    im = ax.imshow(score_ord, cmap="Oranges", vmin=0.0, vmax=2.5, aspect="auto", interpolation="nearest")

    ax.set_yticks(np.arange(len(labels_ord)))
    ax.set_yticklabels(labels_ord, fontsize=8.0)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(disp_cols)))
    ax.set_xticklabels(disp_cols, rotation=90, fontsize=8.5, ha="center")
    ax.tick_params(axis="x", length=2, pad=2)
    ax.tick_params(axis="y", length=2, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Highlight STRd Chol (purple) and STR PTHLH-PVALB (teal) y-tick labels
    for tick_lbl in ax.get_yticklabels():
        txt = tick_lbl.get_text()
        if txt == "STRd Chol":
            tick_lbl.set_bbox(dict(facecolor="#a982ff", edgecolor="none", pad=1.2))
        elif txt == "STR PTHLH-PVALB":
            tick_lbl.set_bbox(dict(facecolor="#46a3c7", edgecolor="none", pad=1.2))

    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.05, shrink=0.42)
    cbar.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cbar.set_label("Enrichment score", fontsize=11, labelpad=8)
    cbar.outline.set_visible(False)

    ax.set_title("Cell type enrichment\nin spatial modules", fontsize=12, pad=18)
    ax.text(-0.82, 1.21, "C", transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    fig.tight_layout()
    fig.savefig(out_dir / "fig5c.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Extract key verifiable enrichment metrics
    def _get(g_full: str, mod_raw: str) -> dict:
        gi = grp_to_i[g_full]
        mi = col_to_i[mod_raw]
        return {
            "oe": float(oe_mat[gi, mi]),
            "log1p_oe": float(score_raw[gi, mi]),
            "sig_score": float(score_sig[gi, mi]),
            "qval": float(qvals[gi, mi]),
        }

    metrics = {
        "n_cell_types": n_g,
        "n_modules": n_m,
        "n_permutations": n_perm,
        "n_significant_pairs": int(np.sum(sig_mask)),
        "key_enrichments": {
            "STR_PTHLH_PVALB_Caudate": _get("STR FS PTHLH-PVALB GABA", "Caudate"),
            "STR_PTHLH_PVALB_Putamen": _get("STR FS PTHLH-PVALB GABA", "Putamen"),
            "STRd_Chol_Caudate": _get("STRd Cholinergic GABA", "Caudate"),
            "STRd_Chol_Putamen": _get("STRd Cholinergic GABA", "Putamen"),
            "GPi_Core_GPi": _get("GPi Core", "GPi"),
            "GPi_Shell_GPi": _get("GPi Shell", "GPi"),
            "STRv_D1_NAc_core": _get("STRv D1 MSN", "NAC_core"),
            "STRv_D2_NAc_core": _get("STRv D2 MSN", "NAC_core"),
            "Ependymal_Ependymal_zone": _get("Ependymal", "Ependymal_zone"),
            "Oligo_PLEKHG1_White_matter": _get("Oligo PLEKHG1", "White_matter"),
        },
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
