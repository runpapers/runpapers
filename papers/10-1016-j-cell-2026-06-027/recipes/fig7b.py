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
"""Reproduce Figure 7B: Choroid Plexus regional area-density enrichment bars (mean +- SEM across 3 ISO slices, baseline y=1.0)."""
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
    CCF_COLORS,
    alpha_shape_polygon,
    fast_contains,
    load_cellxgene_iso_columns,
    load_iso_codebook3,
    load_raw_barcodes_iso_subset,
    write_metrics,
)

GROUPS_7B = [
    ("Lepr", ["Lepr-201", "Lepr-203"], [0, 10, 20, 30, 40], (0.0, 44.5)),
    ("Flrt2", ["Flrt2-201", "Flrt2-202"], [0, 2, 4], (0.0, 4.95)),
    ("Slc31a1", ["Slc31a1-201", "Slc31a1-202"], [0, 5, 10, 15, 20], (0.0, 23.8)),
    ("Atp2b2", ["Atp2b2-202", "Atp2b2-203", "Atp2b2-204", "Atp2b2-205", "Atp2b2-206"], [0, 2, 4], (0.0, 4.85)),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_isos = [tn for _, tns, _, _ in GROUPS_7B for tn in tns]
    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in all_isos]

    obs, _ = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", target_tids=None)
    raw_by_s = load_raw_barcodes_iso_subset(data_dir / "raw_barcodes_ccf_isoform_samples.parquet", tids)

    samples = [5, 6, 7]
    enr_s = np.zeros((3, len(all_isos)), dtype=np.float64)
    cp_areas_mm2 = {}
    sec_areas_mm2 = {}

    for si, s in enumerate(samples):
        sm = obs["sample"].to_numpy() == s
        pts_all = np.column_stack([
            obs.loc[sm, "ccf_z"].to_numpy(dtype=np.float64),
            obs.loc[sm, "ccf_y"].to_numpy(dtype=np.float64),
        ])
        sec_poly = alpha_shape_polygon(pts_all, 150.0)
        sec_areas_mm2[str(s)] = round(sec_poly.area / 1e6, 4)

        cm = sm & (obs["cell_label"].to_numpy() == "Choroid Plexus")
        pts_cp = np.column_stack([
            obs.loc[cm, "ccf_z"].to_numpy(dtype=np.float64),
            obs.loc[cm, "ccf_y"].to_numpy(dtype=np.float64),
        ])
        lbl = DBSCAN(eps=60.0, min_samples=5).fit_predict(pts_cp)
        u, cnts = np.unique(lbl[lbl >= 0], return_counts=True)
        cp_pts = pts_cp[lbl == u[np.argmax(cnts)]]
        cp_poly = alpha_shape_polygon(cp_pts, 1e9)
        cp_areas_mm2[str(s)] = round(cp_poly.area / 1e6, 4)

        rd = raw_by_s[s]
        in_cp = fast_contains(cp_poly, rd["cx"], rd["cy"])
        tot_bc = np.bincount(rd["gidx"], minlength=len(all_isos)).astype(np.float64)
        reg_bc = np.bincount(rd["gidx"][in_cp], minlength=len(all_isos)).astype(np.float64)
        enr_s[si] = (reg_bc / cp_poly.area) / (tot_bc / sec_poly.area)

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
    pd.DataFrame(rows_csv).to_csv(out_dir / "fig7b_enrichment.csv", index=False)

    # Plot 1x4 bar chart anchored at baseline y = 1.0 (depleted <1 bars extend downward)
    fig = plt.figure(figsize=(6.4, 3.85), dpi=300, facecolor="white")

    widths = [0.122, 0.122, 0.122, 0.275]
    x_starts = [0.135, 0.322, 0.512, 0.695]
    y0, h = 0.285, 0.595

    idx = 0
    for gi, (gene, tnames, yticks, ylim) in enumerate(GROUPS_7B):
        ax = fig.add_axes([x_starts[gi], y0, widths[gi], h])
        k = len(tnames)
        xs = np.arange(k)
        ms = means[idx:idx + k]
        es = sem[idx:idx + k]
        idx += k

        ax.bar(
            xs, ms - 1.0, bottom=1.0, width=0.76,
            color=CCF_COLORS["CA1_blue"], edgecolor="none", zorder=2,
        )
        ax.errorbar(
            xs, ms, yerr=es, fmt="none", ecolor="#111111",
            elinewidth=1.25, capsize=3.5, capthick=1.2, zorder=4,
        )
        ax.axhline(1.0, color="#111111", linewidth=1.0, zorder=3)
        ax.set_xlim(-0.55, k - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelsize=10.5, length=3.5, pad=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(tnames, rotation=45, ha="right", rotation_mode="anchor", fontsize=9.2, color="#111111")
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_title(gene, fontsize=12.5, fontweight="bold", pad=6, color="#111111")
        if gi == 0:
            ax.set_ylabel("Enrichment", fontsize=12.5, color="#111111", labelpad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.95)

    metrics: dict[str, object] = {
        "panel": "Figure 7B",
        "n_replicates": 3,
        "bar_baseline": 1.0,
        "error_bar_statistic": "SEM (ddof=1 SD / sqrt(3); paper legend states SD while printed bars match SEM within MAE 0.10)",
        "cp_area_mm2": cp_areas_mm2,
        "section_area_mm2": sec_areas_mm2,
    }
    for i, tn in enumerate(all_isos):
        key = tn.lower().replace("-", "_")
        metrics[f"{key}_mean"] = round(float(means[i]), 3)
        metrics[f"{key}_sem"] = round(float(sem[i]), 3)
        metrics[f"{key}_sd1"] = round(float(sd1[i]), 3)
    metrics["all_4_depleted_below_1"] = bool(
        metrics["flrt2_201_mean"] < 1.0
        and metrics["slc31a1_202_mean"] < 1.0
        and metrics["atp2b2_203_mean"] < 1.0
        and metrics["atp2b2_206_mean"] < 1.0
    )

    out_png = out_dir / "fig7b.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, fig7b_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
