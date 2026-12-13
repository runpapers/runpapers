#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.9,<4",
#   "anndata>=0.10,<1",
#   "h5py>=3.10,<4",
# ]
# ///
"""Reproduce Figure 5E: Normalized Shannon entropy distribution across six-probe multi-isoform genes."""

from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _trackb_de_lr_iso import (
    data_path,
    get_dirs,
    load_iso_codebook_and_probes,
    sum_h5ad_csr_by_sample,
    write_metrics,
)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir = get_dirs()

    iso2gene, _, probe_cnt = load_iso_codebook_and_probes(data_path(data_dir, "mmc2"), data_path(data_dir, "mmc3"))

    iso_path = data_path(data_dir, "binned_iso")
    iso_b = ad.read_h5ad(iso_path, backed="r")
    vnames = iso_b.var_names.astype(str).values
    b_samp = iso_b.obs["sample"].values
    n_vars = iso_b.shape[1]
    iso_b.file.close()
    v2i = {v: i for i, v in enumerate(vnames)}

    # Pool raw isoform counts across all 3 ISO slices (Samples 5, 6, 7) via h5py CSR (<300 MB RAM)
    per_s = sum_h5ad_csr_by_sample(iso_path, b_samp, n_vars, target_samples=None)
    tot_counts = sum(per_s.values())

    g2isos: dict[str, list[int]] = defaultdict(list)
    for eid, gname in iso2gene.items():
        if gname and probe_cnt.get(eid, 0) == 6 and eid in v2i:
            g2isos[gname].append(v2i[eid])

    rows = []
    for gname, idxs in sorted(g2isos.items()):
        if len(idxs) < 2:
            continue
        vals = tot_counts[idxs]
        s = float(vals.sum())
        if s <= 0.0:
            continue
        p = vals / s
        p_nz = p[p > 0.0]
        norm_h = -float(np.sum(p_nz * np.log2(p_nz))) / math.log2(len(idxs))
        rows.append({"gene": gname, "n_6probe_isoforms": len(idxs), "total_counts": s, "normalized_entropy": round(norm_h, 6)})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fig5e_normalized_entropy.csv", index=False)

    ents = df["normalized_entropy"].values
    hist, edges = np.histogram(ents, bins=20, range=(0.0, 1.0))

    fig, ax = plt.subplots(figsize=(3.8, 3.1), dpi=300)
    ax.bar(edges[:-1], hist, width=0.05, align="edge", color="#a4ccf0", edgecolor="#222222", linewidth=0.75)
    ax.set_xlim(0.0, 1.08)
    ax.set_ylim(0, 600)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0, 200, 400, 600])
    ax.tick_params(labelsize=11, length=5, width=0.85)
    ax.set_xlabel("normalized entropy", fontsize=13.5, labelpad=4)
    ax.set_ylabel("number of genes", fontsize=13.5, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5e.png", dpi=300)
    plt.close(fig)

    metrics = {
        "recipe": "fig5e",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "source_matrix": "binned_ISO_ccf.h5ad",
        "n_multi_isoform_6probe_genes": int(len(df)),
        "median_normalized_entropy": round(float(np.median(ents)), 4),
        "mean_normalized_entropy": round(float(np.mean(ents)), 4),
        "bin_0p00_0p05_count": int(hist[0]),
        "bin_0p05_0p10_count": int(hist[1]),
        "bin_0p10_0p15_count": int(hist[2]),
        "bin_0p15_0p20_count": int(hist[3]),
        "bin_0p20_0p25_count": int(hist[4]),
        "bin_0p25_0p30_count": int(hist[5]),
        "bin_0p30_0p35_count": int(hist[6]),
        "bin_0p35_0p40_count": int(hist[7]),
        "bin_0p40_0p45_count": int(hist[8]),
        "bin_0p45_0p50_count": int(hist[9]),
        "bin_0p50_0p55_count": int(hist[10]),
        "bin_0p55_0p60_count": int(hist[11]),
        "bin_0p60_0p65_count": int(hist[12]),
        "bin_0p65_0p70_count": int(hist[13]),
        "bin_0p70_0p75_count": int(hist[14]),
        "bin_0p75_0p80_count": int(hist[15]),
        "bin_0p80_0p85_count": int(hist[16]),
        "bin_0p85_0p90_count": int(hist[17]),
        "bin_0p90_0p95_count": int(hist[18]),
        "bin_0p95_1p00_count": int(hist[19]),
        "top_bin_0p95_1p00_count": int(hist[-1]),
        "frac_genes_above_0p80": round(float((ents >= 0.80).mean()), 4),
        "histogram_20bins": [int(x) for x in hist],
    }
    write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
