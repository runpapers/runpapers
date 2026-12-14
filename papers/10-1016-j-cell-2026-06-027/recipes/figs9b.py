# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "pyarrow>=15.0",
#   "scikit-learn>=1.4",
#   "scipy>=1.11",
#   "shapely>=2.0",
# ]
# ///
"""Reproduce Supplemental Figure S9B: Choroid Plexus area-density enrichment bars across ten genes (26 isoforms, Mean +- SEM across 3 ISO slices, baseline y=1.0)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from _trackc_iso_arch import (
    alpha_shape_polygon,
    fast_contains,
    load_cellxgene_iso_columns,
    load_iso_codebook3,
    load_raw_barcodes_iso_subset,
    write_metrics,
)
from _trackc_supp_gradient_cp_hipp import S9B_SPECS


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_isos = [tn for _, tns, _, _ in S9B_SPECS for tn in tns]
    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in all_isos]

    obs, _ = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", target_tids=None)
    raw_by_s = load_raw_barcodes_iso_subset(data_dir / "raw_barcodes_ccf_isoform_samples.parquet", tids)

    samples = [5, 6, 7]
    enr_s = np.zeros((3, len(all_isos)), dtype=np.float64)

    # Exact Choroid Plexus segmentation matching Figure 7B (CCF coordinates, DBSCAN eps=60 min=5 largest cluster)
    for si, s in enumerate(samples):
        sm = obs["sample"].to_numpy() == s
        pts_all = np.column_stack([
            obs.loc[sm, "ccf_z"].to_numpy(dtype=np.float64),
            obs.loc[sm, "ccf_y"].to_numpy(dtype=np.float64),
        ])
        sec_poly = alpha_shape_polygon(pts_all, 150.0)

        cm = sm & (obs["cell_label"].to_numpy() == "Choroid Plexus")
        pts_cp = np.column_stack([
            obs.loc[cm, "ccf_z"].to_numpy(dtype=np.float64),
            obs.loc[cm, "ccf_y"].to_numpy(dtype=np.float64),
        ])
        lbl = DBSCAN(eps=60.0, min_samples=5).fit_predict(pts_cp)
        u, cnts = np.unique(lbl[lbl >= 0], return_counts=True)
        cp_pts = pts_cp[lbl == u[np.argmax(cnts)]]
        cp_poly = alpha_shape_polygon(cp_pts, 1e9)

        rd = raw_by_s[s]
        in_cp = fast_contains(cp_poly, rd["cx"], rd["cy"])
        tot_bc = np.bincount(rd["gidx"], minlength=len(all_isos)).astype(np.float64)
        reg_bc = np.bincount(rd["gidx"][in_cp], minlength=len(all_isos)).astype(np.float64)
        enr_s[si] = (reg_bc / cp_poly.area) / np.maximum(tot_bc / sec_poly.area, 1e-12)

    means = enr_s.mean(axis=0)
    sd1 = enr_s.std(axis=0, ddof=1)
    sd0 = enr_s.std(axis=0, ddof=0)
    sem = sd1 / np.sqrt(3.0)

    # Save tabular CSV
    rows_csv = []
    for i, tn in enumerate(all_isos):
        rows_csv.append({
            "isoform": tn,
            "sample5": round(float(enr_s[0, i]), 4),
            "sample6": round(float(enr_s[1, i]), 4),
            "sample7": round(float(enr_s[2, i]), 4),
            "mean": round(float(means[i]), 4),
            "sem": round(float(sem[i]), 4),
            "sd_ddof1": round(float(sd1[i]), 4),
            "sd_ddof0": round(float(sd0[i]), 4),
        })
    pd.DataFrame(rows_csv).to_csv(out_dir / "figs9b_enrichment.csv", index=False)

    # Plot 1x10 bar charts anchored at baseline y = 1.0 (proportional widths by isoform count)
    fig = plt.figure(figsize=(14.4, 3.25), dpi=300, facecolor="white")
    counts_per_gene = [len(tns) for _, tns, _, _ in S9B_SPECS]
    total_units = sum(counts_per_gene)
    left_margin = 0.062
    right_margin = 0.015
    gap = 0.032
    usable_w = 1.0 - left_margin - right_margin - gap * (len(S9B_SPECS) - 1)
    y0, h = 0.305, 0.565

    x_cur = left_margin
    idx = 0
    for gi, (gene, tnames, yticks, ylim) in enumerate(S9B_SPECS):
        k = len(tnames)
        w = usable_w * (k / total_units)
        ax = fig.add_axes([x_cur, y0, w, h])
        x_cur += w + gap

        xs = np.arange(k, dtype=np.float64)
        ms = means[idx:idx + k]
        es = sem[idx:idx + k]
        idx += k

        ax.bar(xs, ms - 1.0, bottom=1.0, width=0.68, color="#2c71a1", edgecolor="none", zorder=2)
        ax.errorbar(
            xs, ms, yerr=es, fmt="none", ecolor="#111111",
            elinewidth=1.15, capsize=2.8, capthick=1.1, zorder=4,
        )
        ax.axhline(1.0, color="#111111", linewidth=0.95, zorder=3)
        ax.set_xlim(-0.62, k - 0.38)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelsize=9.0, length=3.0, pad=2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(tnames, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.4, color="#111111")
        ax.tick_params(axis="x", length=3.0, pad=2.0)
        ax.set_title(gene, fontsize=11.0, fontweight="bold", pad=5, color="#111111")
        if gi == 0:
            ax.set_ylabel("Enrichment", fontsize=11.5, color="#111111", labelpad=4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.90)

    metrics: dict[str, object] = {
        "panel": "Supplemental Figure S9B",
        "n_genes": len(S9B_SPECS),
        "n_isoforms": len(all_isos),
        "n_replicates": 3,
        "bar_baseline": 1.0,
        "error_bar_statistic": "SEM (ddof=1 SD / sqrt(3); legend states SD while printed S9B error bars match SEM as in Figure 7B)",
    }
    for i, tn in enumerate(all_isos):
        key = tn.lower().replace("-", "_")
        metrics[f"{key}_mean"] = round(float(means[i]), 3)
        metrics[f"{key}_sem"] = round(float(sem[i]), 3)
        metrics[f"{key}_sd1"] = round(float(sd1[i]), 3)

    metrics["all_10_cp_genes_strong_enrichment"] = bool(
        metrics["ace_201_mean"] > 30.0
        and metrics["antxr1_205_mean"] > 8.0
        and metrics["rsph9_201_mean"] > 7.0
        and metrics["hemk1_201_mean"] > 5.0
        and metrics["grb10_201_mean"] > 14.0
        and metrics["cntn1_202_mean"] > 3.0
        and metrics["lamp2_201_mean"] > 12.0
        and metrics["scube3_201_mean"] > 18.0
        and metrics["sptbn1_203_mean"] > 7.0
        and metrics["tbc1d2_201_mean"] > 16.0
    )

    out_png = out_dir / "figs9b.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, figs9b_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
