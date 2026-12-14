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
"""Reproduce Supplemental Figure S9D: Hippocampal CA1, CA2/3, and DG area-density enrichment bars across ten genes (24 isoforms, Mean +- SEM across 3 ISO slices, baseline y=1.0)."""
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
from _trackc_supp_gradient_cp_hipp import S9D_SPECS

SUBREGIONS = [
    ("CA1", "Hippocampus_CA1", CCF_COLORS["CA1_blue"]),
    ("CA2_3", "Hippocampus_CA2-CA3", CCF_COLORS["CA23_orange"]),
    ("DG", "Hippocampus_DG", CCF_COLORS["DG_green"]),
]


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_isos = [tn for _, tns, _, _ in S9D_SPECS for tn in tns]
    name_to_ens, _ = load_iso_codebook3(data_dir)
    tids = [name_to_ens[tn] for tn in all_isos]

    obs, _ = load_cellxgene_iso_columns(data_dir / "cellxgene_ISO_labels.h5ad", target_tids=None)
    raw_by_s = load_raw_barcodes_iso_subset(data_dir / "raw_barcodes_ccf_isoform_samples.parquet", tids)

    samples = [5, 6, 7]
    enr_s = np.zeros((3, len(all_isos), 3), dtype=np.float64)

    for si, s in enumerate(samples):
        sm = obs["sample"].to_numpy() == s
        pts_all = np.column_stack([
            obs.loc[sm, "ccf_z"].to_numpy(dtype=np.float64),
            obs.loc[sm, "ccf_y"].to_numpy(dtype=np.float64),
        ])
        sec_poly = alpha_shape_polygon(pts_all, 150.0)
        rd = raw_by_s[s]
        tot_bc = np.bincount(rd["gidx"], minlength=len(all_isos)).astype(np.float64)

        for sri, (_, lbl_name, _) in enumerate(SUBREGIONS):
            cm = sm & (obs["cell_label"].to_numpy() == lbl_name)
            pts_reg = np.column_stack([
                obs.loc[cm, "ccf_z"].to_numpy(dtype=np.float64),
                obs.loc[cm, "ccf_y"].to_numpy(dtype=np.float64),
            ])
            cl = DBSCAN(eps=150.0, min_samples=20).fit_predict(pts_reg)
            pts_keep = pts_reg[cl >= 0] if np.any(cl >= 0) else pts_reg
            reg_poly = alpha_shape_polygon(pts_keep, 250.0)
            in_reg = fast_contains(reg_poly, rd["cx"], rd["cy"])
            reg_bc = np.bincount(rd["gidx"][in_reg], minlength=len(all_isos)).astype(np.float64)
            enr_s[si, :, sri] = (reg_bc / reg_poly.area) / np.maximum(tot_bc / sec_poly.area, 1e-12)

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
    pd.DataFrame(rows_csv).to_csv(out_dir / "figs9d_enrichment.csv", index=False)

    # Plot 1x10 grouped bar charts anchored at baseline y = 1.0
    fig = plt.figure(figsize=(14.6, 3.35), dpi=300, facecolor="white")
    counts_per_gene = [len(tns) for _, tns, _, _ in S9D_SPECS]
    total_units = sum(counts_per_gene)
    left_margin = 0.056
    right_margin = 0.015
    gap = 0.030
    usable_w = 1.0 - left_margin - right_margin - gap * (len(S9D_SPECS) - 1)
    y0, h = 0.320, 0.545

    x_cur = left_margin
    idx = 0
    for gi, (gene, tnames, yticks, ylim) in enumerate(S9D_SPECS):
        k = len(tnames)
        w = usable_w * (k / total_units)
        ax = fig.add_axes([x_cur, y0, w, h])
        x_cur += w + gap

        xs = np.arange(k, dtype=np.float64)
        bw = 0.255
        offsets = [-bw, 0.0, bw]
        for sri, (_, _, col) in enumerate(SUBREGIONS):
            ms = means[idx:idx + k, sri]
            es = sem[idx:idx + k, sri]
            ax.bar(
                xs + offsets[sri], ms - 1.0, bottom=1.0, width=bw,
                color=col, edgecolor="none", zorder=2,
            )
            ax.errorbar(
                xs + offsets[sri], ms, yerr=es, fmt="none", ecolor="#111111",
                elinewidth=0.95, capsize=2.0, capthick=0.9, zorder=4,
            )
        idx += k

        ax.axhline(1.0, color="#111111", linewidth=0.95, zorder=3)
        ax.set_xlim(-0.56, k - 0.44)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.tick_params(axis="y", labelsize=8.8, length=3.0, pad=2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(tnames, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.0, color="#111111")
        ax.tick_params(axis="x", length=3.0, pad=2.0)
        ax.set_title(gene, fontsize=11.0, fontweight="bold", pad=5, color="#111111")
        if gi == 0:
            ax.set_ylabel("Enrichment", fontsize=11.5, color="#111111", labelpad=4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(0.90)

    metrics: dict[str, object] = {
        "panel": "Supplemental Figure S9D",
        "n_genes": len(S9D_SPECS),
        "n_isoforms": len(all_isos),
        "n_replicates": 3,
        "bar_baseline": 1.0,
        "error_bar_statistic": "SEM (ddof=1 SD / sqrt(3); legend states SD while printed S9D error bars match SEM as in Figure 7D)",
    }
    for i, tn in enumerate(all_isos):
        for sri, (sr_key, _, _) in enumerate(SUBREGIONS):
            key = f"{tn.lower().replace('-', '_')}_{sr_key.lower()}"
            metrics[f"{key}_mean"] = round(float(means[i, sri]), 3)
            metrics[f"{key}_sem"] = round(float(sem[i, sri]), 3)
            metrics[f"{key}_sd1"] = round(float(sd1[i, sri]), 3)

    metrics["auts2_208_dg_dominant"] = bool(
        metrics["auts2_208_dg_mean"] > 5.0
        and metrics["auts2_208_dg_mean"] > metrics["auts2_208_ca1_mean"] * 3.0
    )
    metrics["cacna1e_ca1_vs_ca23_switch"] = bool(
        metrics["cacna1e_203_ca1_mean"] > metrics["cacna1e_203_ca2_3_mean"]
        and metrics["cacna1e_204_ca2_3_mean"] > metrics["cacna1e_204_ca1_mean"]
    )
    metrics["snca_202_ca23_dominant"] = bool(metrics["snca_202_ca2_3_mean"] > 5.0)
    metrics["zeb2_204_dg_gt_zeb2_211_dg"] = bool(
        metrics["zeb2_204_dg_mean"] > metrics["zeb2_211_dg_mean"] + 2.0
    )
    metrics["dab1_205_dg_gt_ca1"] = bool(
        metrics["dab1_205_dg_mean"] > metrics["dab1_205_ca1_mean"]
    )
    metrics["zeb2_204_dg_gt_ca1"] = bool(
        metrics["zeb2_204_dg_mean"] > metrics["zeb2_204_ca1_mean"]
    )

    out_png = out_dir / "figs9d.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png}, figs9d_enrichment.csv, and metrics.json")


if __name__ == "__main__":
    main()
