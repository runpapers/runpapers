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
"""Reproduce Figure 7D: Hippocampal CA1, CA2/3, and DG regional area-density enrichment bars (mean +- SEM across 3 ISO slices, baseline y=1.0)."""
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

SUBREGIONS = [
    ("CA1", "Hippocampus_CA1", CCF_COLORS["CA1_blue"]),
    ("CA2_3", "Hippocampus_CA2-CA3", CCF_COLORS["CA23_orange"]),
    ("DG", "Hippocampus_DG", CCF_COLORS["DG_green"]),
]

GROUPS_7D = [
    ("Tafa1", ["Tafa1-201", "Tafa1-202"], [0, 2, 4, 6, 8], (0.0, 8.7), (0, 0)),
    ("Cd34", ["Cd34-202", "Cd34-204"], [0, 2, 4], (0.0, 5.25), (0, 1)),
    ("Cadm3", ["Cadm3-202", "Cadm3-204", "Cadm3-205"], [0, 2, 4, 6], (0.0, 6.25), (1, 0)),
    ("Ifitm10", ["Ifitm10-202", "Ifitm10-205"], [0, 2, 4], (0.0, 4.75), (1, 1)),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_isos = [tn for _, tns, _, _, _ in GROUPS_7D for tn in tns]
    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in all_isos]

    obs, _ = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", target_tids=None)
    raw_by_s = load_raw_barcodes_iso_subset(data_dir / "raw_barcodes_ccf_isoform_samples.parquet", tids)

    samples = [5, 6, 7]
    enr_s = np.zeros((3, len(all_isos), 3), dtype=np.float64)

    for si, s in enumerate(samples):
        sm = obs["sample"].to_numpy() == s
        pts_all = np.column_stack([
            obs.loc[sm, "global_x"].to_numpy(dtype=np.float64),
            obs.loc[sm, "global_y"].to_numpy(dtype=np.float64),
        ])
        sec_poly = alpha_shape_polygon(pts_all, 150.0)
        rd = raw_by_s[s]
        tot_bc = np.bincount(rd["gidx"], minlength=len(all_isos)).astype(np.float64)

        for sri, (_, lbl_name, _) in enumerate(SUBREGIONS):
            cm = sm & (obs["cell_label"].to_numpy() == lbl_name)
            pts_reg = np.column_stack([
                obs.loc[cm, "global_x"].to_numpy(dtype=np.float64),
                obs.loc[cm, "global_y"].to_numpy(dtype=np.float64),
            ])
            cl = DBSCAN(eps=150.0, min_samples=20).fit_predict(pts_reg)
            pts_keep = pts_reg[cl >= 0] if np.any(cl >= 0) else pts_reg
            reg_poly = alpha_shape_polygon(pts_keep, 250.0)
            in_reg = fast_contains(reg_poly, rd["gx"], rd["gy"])
            reg_bc = np.bincount(rd["gidx"][in_reg], minlength=len(all_isos)).astype(np.float64)
            enr_s[si, :, sri] = (reg_bc / reg_poly.area) / (tot_bc / sec_poly.area)

    means = enr_s.mean(axis=0)
    sd1 = enr_s.std(axis=0, ddof=1)
    sd0 = enr_s.std(axis=0, ddof=0)
    sem = sd1 / np.sqrt(3.0)

    # Save tabular CSV
    rows_csv = []
    for i, tn in enumerate(all_isos):
        for sri, (sr_key, _, _) in enumerate(SUBREGIONS):
            rows_csv.append({
                "isoform": tn,
                "subregion": sr_key,
                "sample5": round(float(enr_s[0, i, sri]), 4),
                "sample6": round(float(enr_s[1, i, sri]), 4),
                "sample7": round(float(enr_s[2, i, sri]), 4),
                "mean": round(float(means[i, sri]), 4),
                "sem": round(float(sem[i, sri]), 4),
                "sd_ddof1": round(float(sd1[i, sri]), 4),
                "sd_ddof0": round(float(sd0[i, sri]), 4),
            })
    pd.DataFrame(rows_csv).to_csv(out_dir / "fig7d_enrichment.csv", index=False)

    # Plot 2x2 grouped bar chart anchored at baseline y = 1.0 (compact vertical spacing matching Fig 7D)
    fig = plt.figure(figsize=(5.3, 6.7), dpi=300, facecolor="white")

    pos_map = {
        (0, 0): [0.195, 0.595, 0.285, 0.320],
        (0, 1): [0.640, 0.595, 0.285, 0.320],
        (1, 0): [0.195, 0.145, 0.305, 0.320],
        (1, 1): [0.640, 0.145, 0.285, 0.320],
    }

    idx = 0
    for gene, tnames, yticks, ylim, rc in GROUPS_7D:
        ax = fig.add_axes(pos_map[rc])
        k = len(tnames)
        xs = np.arange(k, dtype=np.float64)
        bw = 0.26
        offsets = [-bw, 0.0, bw]

        for sri, (sr_key, _, col) in enumerate(SUBREGIONS):
            ms = means[idx:idx + k, sri]
            es = sem[idx:idx + k, sri]
            ax.bar(
                xs + offsets[sri], ms - 1.0, bottom=1.0, width=bw,
                color=col, edgecolor="none", zorder=2,
            )
            ax.errorbar(
                xs + offsets[sri], ms, yerr=es, fmt="none", ecolor="#111111",
                elinewidth=1.15, capsize=2.8, capthick=1.1, zorder=4,
            )
        idx += k

        ax.axhline(1.0, color="#111111", linewidth=1.0, zorder=3)
        ax.set_xlim(-0.55, k - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelsize=11.0, length=3.5, pad=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(tnames, rotation=45, ha="right", rotation_mode="anchor", fontsize=9.8, color="#111111")
        ax.tick_params(axis="x", length=0, pad=3)
        ax.set_title(gene, fontsize=13.0, fontweight="bold", pad=6, color="#111111")
        if rc[1] == 0:
            ax.set_ylabel("Enrichment", fontsize=12.8, color="#111111", labelpad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.95)

    metrics: dict[str, object] = {
        "panel": "Figure 7D",
        "n_replicates": 3,
        "bar_baseline": 1.0,
        "error_bar_statistic": "SEM (ddof=1 SD / sqrt(3); paper legend states SD while printed bars match SEM within MAE 0.07)",
    }
    for i, tn in enumerate(all_isos):
        for sri, (sr_key, _, _) in enumerate(SUBREGIONS):
            key = f"{tn.lower().replace('-', '_')}_{sr_key.lower()}"
            metrics[f"{key}_mean"] = round(float(means[i, sri]), 3)
            metrics[f"{key}_sem"] = round(float(sem[i, sri]), 3)
            metrics[f"{key}_sd1"] = round(float(sd1[i, sri]), 3)

    metrics["tafa1_ca1_vs_ca23_switch"] = bool(
        metrics["tafa1_201_ca1_mean"] > metrics["tafa1_201_ca2_3_mean"]
        and metrics["tafa1_202_ca2_3_mean"] > metrics["tafa1_202_ca1_mean"]
    )
    metrics["cadm3_202_ca23_peak_gt_5"] = bool(metrics["cadm3_202_ca2_3_mean"] > 5.0)
    metrics["ifitm10_202_ca1_gt_dg_switch"] = bool(
        metrics["ifitm10_202_ca1_mean"] > 3.5 and metrics["ifitm10_205_dg_mean"] > 1.5
    )

    out_png = out_dir / "fig7d.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, fig7d_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
