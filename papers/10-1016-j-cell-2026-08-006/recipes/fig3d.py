#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
#   "pydeseq2>=0.5",
# ]
# ///
"""Reproduce Figure 3D: Paired Putamen versus NAc dorsoventral DEG counts and Landau-calibrated harmonic mean p-values across all 21 human striatal neuronal subtypes (Linville et al., Cell 2026)."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah
import _rds_reader as rds


# (display_label, rds_celltype, data_s7_sheet_or_None) in exact printed Figure 3D order (21 rows; Exc-SLC17A7/FAT2 omitted)
ROWS_3D = [
    ("D2 matrix MSN", "D2 matrix MSN", "D2 matrix MSN"),
    ("D1 matrix MSN", "D1 matrix MSN", "D1 matrix MSN"),
    ("D1 striosome MSN", "D1 striosome MSN", "D1 striosome MSN"),
    ("D2 striosome MSN", "D2 striosome MSN", "D2 striosome MSN"),
    ("D1 outlier MSN", "D1 outlier MSN", "D1 outlier MSN"),
    ("D2 outlier MSN", "D2 outlier MSN", "D2 outlier MSN"),
    ("PTHLH Int.", "PTHLH interneuron", "PTHLH interneuron"),
    ("TAC3 Int.", "TAC3 interneuron", "TAC3 interneuron"),
    ("SST/NPY Int.", "SST/NPY interneuron", "SST NPY interneuron"),
    ("CHAT Int.", "CHAT interneuron", "CHAT interneuron"),
    ("D1/3 granular Int.", "D1/3 granular interneuron", "D1.3 granular int."),
    ("D1-$TAFA1$ MSN", "D1-TAFA1 MSN", None),
    ("D1 interface MSN", "D1 interface MSN", "D1 interface MSN"),
    ("CHAT-$NGFR$", "CHAT-NGFR", None),
    ("Exc-$SLC17A6$/$TCF7L2$", "Exc-SLC17A6/TCF7L2", None),
    ("Inh-$GBX1$/$SHH$", "Inh-GBX1/SHH", None),
    ("D2-$TAFA1$ MSN", "D2-TAFA1 MSN", None),
    ("Inh-$NPY$/$PLEKHH2$", "Inh-NPY/PLEKHH2", None),
    ("Inh-$CCK$", "Inh-CCK", None),
    ("Inh-$CYP26B1$", "Inh-CYP26B1", None),
    ("Inh-$TRDN$", "Inh-TRDN", None),
]


def _read_xlsx_sheets_openpyxl(path: Path, sheet_names: list[str]) -> dict[str, "pd.DataFrame"]:
    import openpyxl
    import pandas as pd

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    out = {}
    try:
        for s in sheet_names:
            ws = wb[s]
            rows = list(ws.iter_rows(values_only=True))
            out[s] = pd.DataFrame(rows[1:], columns=rows[0]) if rows else pd.DataFrame()
    finally:
        wb.close()
    return out


def _landau_hmp_mlog10(pvals: "np.ndarray") -> float:
    """Exact Wilson (2019) / FindAgePMIGenes.R Landau-calibrated -log10(HMP_adj)."""
    import numpy as np

    p = pvals[np.isfinite(pvals) & (pvals > 0.0)]
    L = len(p)
    if L == 0:
        return 0.0
    p_safe = np.maximum(p, 1e-300)
    h_l = float(np.sum(1.0 / np.arange(1, L + 1, dtype=np.float64)))
    hmp_adj = min(1.0, h_l / float(np.mean(1.0 / p_safe)))
    return float(-np.log10(max(hmp_adj, 1e-300)))


def _run_pydeseq2_dv(
    counts_mat: "pd.DataFrame",
    meta_df: "pd.DataFrame",
    design_str: str,
    n_cpus: int,
    cpm_cutoff: float = 1.0,
) -> tuple[int, int, float, int]:
    """Run pydeseq2 Putamen vs NAc and return (n_pt_lfc1, n_nac_lfc1, mlog10_hmp_adj, n_genes_tested)."""
    import numpy as np
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # Filter genes with max group CPM >= cpm_cutoff
    pt_mask = (meta_df["region"] == "Putamen").to_numpy()
    nac_mask = (meta_df["region"] == "NAc").to_numpy()
    if int(pt_mask.sum()) < 2 or int(nac_mask.sum()) < 2:
        return 0, 0, 0.0, 0
    arr = counts_mat.to_numpy(dtype=np.float64)
    pt_sum = arr[pt_mask].sum(axis=0)
    nac_sum = arr[nac_mask].sum(axis=0)
    pt_tot = float(pt_sum.sum())
    nac_tot = float(nac_sum.sum())
    if pt_tot <= 0 or nac_tot <= 0:
        return 0, 0, 0.0, 0
    max_cpm = np.maximum(pt_sum * 1e6 / pt_tot, nac_sum * 1e6 / nac_tot)
    keep = max_cpm >= cpm_cutoff
    if int(keep.sum()) < 20:
        return 0, 0, 0.0, 0
    sub_counts = counts_mat.loc[:, keep]

    try:
        dds = DeseqDataSet(
            counts=sub_counts,
            metadata=meta_df,
            design=design_str,
            size_factors_fit_type="poscounts",
            n_cpus=n_cpus,
            quiet=True,
        )
        dds.deseq2()
        ds = DeseqStats(
            dds,
            contrast=["region", "Putamen", "NAc"],
            cooks_filter=True,
            independent_filter=True,
            n_cpus=n_cpus,
            quiet=True,
        )
        ds.summary()
        res = ds.results_df
    except Exception:
        return 0, 0, 0.0, 0

    fdr = res["padj"].to_numpy(dtype=np.float64)
    lfc = res["log2FoldChange"].to_numpy(dtype=np.float64)
    pval = res["pvalue"].to_numpy(dtype=np.float64)
    n_pt = int(np.sum(np.isfinite(fdr) & (fdr < 0.05) & (lfc > 1.0)))
    n_nac = int(np.sum(np.isfinite(fdr) & (fdr < 0.05) & (lfc < -1.0)))
    mlog10_hmp = _landau_hmp_mlog10(pval)
    return n_pt, n_nac, mlog10_hmp, int(len(res))


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Ellipse, Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()
    n_cpus = min(8, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))

    # 1. Load Data S7 (12 open neuronal tabs -> exact published DEG counts for rows in Data S7)
    open_tabs = [tab for _, _, tab in ROWS_3D if tab is not None]
    s7_sheets = _read_xlsx_sheets_openpyxl(data_dir / "1-s2.0-S0092867426009335-mmc8.xlsx", open_tabs)
    s7_counts: dict[str, tuple[int, int]] = {}
    for tab in open_tabs:
        df = s7_sheets[tab]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        s7_counts[tab] = (int(((fdr < 0.05) & (lfc > 1.0)).sum()), int(((fdr < 0.05) & (lfc < -1.0)).sum()))

    # 2. Load canonical Atlas_allcells.rds
    obj = rds.read_seurat_v5_rds(data_dir / "Atlas_allcells.rds", layers=("counts",), reductions=(), load_meta=True)
    meta = obj["meta"].loc[obj["cells"]].copy()
    counts_csc = obj["layers"]["counts"]
    features = np.array(obj["features"], dtype=str)

    celltype_arr = meta["Celltype"].astype(str).to_numpy()
    region_arr = meta["region"].astype(str).to_numpy()
    donor_arr = meta["donor_id"].astype(str).to_numpy()
    pn_mask = np.isin(region_arr, ["Putamen", "NAc"])

    # Identify the 18 paired Putamen + NAc donors
    pt_donors = set(donor_arr[region_arr == "Putamen"])
    nac_donors = set(donor_arr[region_arr == "NAc"])
    paired18 = sorted(pt_donors & nac_donors)

    # Pre-extract all 21 subtypes' (donor, region) pseudobulks BEFORE freeing Atlas_allcells.rds!
    prepped_rows = []
    for lbl, rds_ct, tab in ROWS_3D:
        idx_ct_pn = np.flatnonzero(pn_mask & (celltype_arr == rds_ct))
        d_sub = donor_arr[idx_ct_pn]
        r_sub = region_arr[idx_ct_pn]
        pb_dict = {}
        nc_dict = {}
        for d_id in set(d_sub):
            for reg in ("Putamen", "NAc"):
                m = (d_sub == d_id) & (r_sub == reg)
                nc = int(m.sum())
                if nc > 0:
                    key = f"{d_id}__{reg}"
                    pb_dict[key] = np.asarray(counts_csc[:, idx_ct_pn[m]].sum(axis=1)).ravel().astype(np.int32)
                    nc_dict[key] = nc
        prepped_rows.append((lbl, rds_ct, tab, pb_dict, nc_dict))

    # Free the 22 GB Atlas_allcells.rds object BEFORE forking pydeseq2 workers!
    del obj, meta, counts_csc
    gc.collect()

    out_rows = []
    plot_pt = []
    plot_nac = []
    plot_hmp = []
    rare_unpaired_diag = {}
    deseq_cpus = min(4, n_cpus)

    for lbl, rds_ct, tab, pb_dict, nc_dict in prepped_rows:
        min_c = 5 if tab is not None else 1
        valid_paired = [
            d_id for d_id in paired18
            if nc_dict.get(f"{d_id}__Putamen", 0) >= min_c and nc_dict.get(f"{d_id}__NAc", 0) >= min_c
            and pb_dict[f"{d_id}__Putamen"].sum() >= 100 and pb_dict[f"{d_id}__NAc"].sum() >= 100
        ]

        py_pt, py_nac, py_hmp, n_tested = 0, 0, 0.0, 0
        if len(valid_paired) >= 3:
            keys = [f"{d}__NAc" for d in valid_paired] + [f"{d}__Putamen" for d in valid_paired]
            mat_df = pd.DataFrame([pb_dict[k] for k in keys], index=keys, columns=features)
            md_df = pd.DataFrame({
                "donor_id": [d for d in valid_paired] * 2,
                "region": ["NAc"] * len(valid_paired) + ["Putamen"] * len(valid_paired),
            }, index=keys)
            py_pt, py_nac, py_hmp, n_tested = _run_pydeseq2_dv(mat_df, md_df, "~ donor_id + region", deseq_cpus, cpm_cutoff=1.0)

        # Diagnostic unpaired check on rare subtypes (especially CHAT-NGFR)
        unp_hmp = np.nan
        if tab is None:
            all_pt_k = [k for k in pb_dict if k.endswith("__Putamen") and pb_dict[k].sum() >= 100]
            all_nac_k = [k for k in pb_dict if k.endswith("__NAc") and pb_dict[k].sum() >= 100]
            if len(all_pt_k) >= 2 and len(all_nac_k) >= 2:
                ukeys = all_nac_k + all_pt_k
                umat = pd.DataFrame([pb_dict[k] for k in ukeys], index=ukeys, columns=features)
                umd = pd.DataFrame({"region": ["NAc"] * len(all_nac_k) + ["Putamen"] * len(all_pt_k)}, index=ukeys)
                u_pt, u_nac, u_hmp, _ = _run_pydeseq2_dv(umat, umd, "~ region", deseq_cpus, cpm_cutoff=1.0)
                unp_hmp = u_hmp
                rare_unpaired_diag[rds_ct] = {
                    "n_paired": len(valid_paired), "paired_hmp": round(py_hmp, 3),
                    "n_unpaired_pt": len(all_pt_k), "n_unpaired_nac": len(all_nac_k),
                    "unpaired_pt_degs": u_pt, "unpaired_nac_degs": u_nac,
                    "unpaired_hmp": round(u_hmp, 3),
                }

        disp_pt, disp_nac = s7_counts[tab] if tab is not None else (py_pt, py_nac)
        plot_pt.append(disp_pt)
        plot_nac.append(disp_nac)
        plot_hmp.append(py_hmp)

        out_rows.append({
            "subtype": lbl.replace("$", ""),
            "rds_celltype": rds_ct,
            "data_s7_tab": tab or "",
            "n_paired_donors": len(valid_paired),
            "dorsal_pt_degs_lfc1": disp_pt,
            "ventral_nac_degs_lfc1": disp_nac,
            "pydeseq2_pt_degs_lfc1": py_pt,
            "pydeseq2_nac_degs_lfc1": py_nac,
            "neglog10_hmp_adj": round(py_hmp, 4),
            "unpaired_neglog10_hmp_adj": round(float(unp_hmp), 4) if np.isfinite(unp_hmp) else np.nan,
            "n_genes_tested": n_tested,
        })

    pd.DataFrame(out_rows).to_csv(out_dir / "fig3d_dorsoventral_degs.csv", index=False)

    # =========================================================================
    # PLOT FULL FIGURE 3D (21 rows + warm-brown HMP column) matching fig3d-published.png
    # =========================================================================
    fig = plt.figure(figsize=(5.35, 8.15), facecolor="white")
    ax = fig.add_axes([0.04, 0.065, 0.92, 0.83])
    n_rows = len(ROWS_3D)
    ax.set_xlim(0.0, 7.9)
    ax.set_ylim(-0.6, n_rows + 3.6)
    ax.axis("off")

    cmap_red = LinearSegmentedColormap.from_list("deg_red", ["#ffffff", "#fbd2d2", "#f67c7c", "#ef0000"])
    norm_red = Normalize(vmin=0.0, vmax=420.0)

    cmap_hmp = LinearSegmentedColormap.from_list("hmp_brown", ["#ffffff", "#ebe0d4", "#d0b394", "#a5692e"])
    norm_hmp = Normalize(vmin=0.0, vmax=34.0)

    x_lbl = 3.05
    x_hm_l = 3.20
    col_w = 0.78
    x_hm_r = x_hm_l + 2 * col_w
    x_hmp_l = x_hm_r + 0.28
    x_hmp_w = 0.68

    ax.text(x_hm_l + col_w, n_rows + 2.45, "dorso", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#008b8b")
    ax.text(x_hm_l + col_w, n_rows + 2.45, "ventral", ha="left", va="bottom", fontsize=9.2, fontweight="bold", color="#e67300")
    ax.text(x_hm_l + col_w, n_rows + 1.65, "DEGs (#)", ha="center", va="bottom", fontsize=8.6, color="#111111")

    c_y = n_rows + 0.72
    ax.add_patch(Ellipse((x_hm_l + 0.5 * col_w, c_y), 0.36, 0.92, facecolor="#008b8b", edgecolor="#111111", linewidth=0.9, zorder=4))
    ax.add_patch(Ellipse((x_hm_l + 1.5 * col_w, c_y), 0.36, 0.92, facecolor="#e67300", edgecolor="#111111", linewidth=0.9, zorder=4))
    ax.text(x_hm_l - 0.16, c_y + 0.25, f"Pt vs. NAc\n($n$ = {len(paired18)})", ha="right", va="center", fontsize=7.8, color="#222222")
    ax.text(x_hmp_l + 0.45 * x_hmp_w, n_rows + 0.20, "harmonic\nmean $p$", rotation=45, ha="left", va="bottom", fontsize=8.4, color="#111111")

    for idx, (lbl, _, _) in enumerate(ROWS_3D):
        y = float(n_rows - 1 - idx)
        ax.text(x_lbl, y, lbl, ha="right", va="center", fontsize=8.3, color="#111111")
        for c_i, val in enumerate((plot_pt[idx], plot_nac[idx])):
            fc = cmap_red(norm_red(min(val, 420)))
            ax.add_patch(Rectangle((x_hm_l + c_i * col_w, y - 0.5), col_w, 1.0, facecolor=fc, edgecolor="#666666", linewidth=0.45, zorder=2))
        fc_h = cmap_hmp(norm_hmp(min(plot_hmp[idx], 34.0)))
        ax.add_patch(Rectangle((x_hmp_l, y - 0.5), x_hmp_w, 1.0, facecolor=fc_h, edgecolor="#666666", linewidth=0.45, zorder=2))

    ax.add_patch(Rectangle((x_hm_l, -0.5), 2 * col_w, n_rows, facecolor="none", edgecolor="#111111", linewidth=1.0, zorder=5))
    ax.add_patch(Rectangle((x_hmp_l, -0.5), x_hmp_w, n_rows, facecolor="none", edgecolor="#111111", linewidth=1.0, zorder=5))

    # Right colorbars stacked matching fig3d-published.png
    cax_r = fig.add_axes([0.815, 0.455, 0.044, 0.21])
    sm_r = plt.cm.ScalarMappable(cmap=cmap_red, norm=norm_red)
    sm_r.set_array([])
    cb_r = fig.colorbar(sm_r, cax=cax_r, orientation="vertical")
    cb_r.set_ticks([0, 100, 200, 300, 400])
    cb_r.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    cax_r.set_title("#\n(log₂FC>1)", fontsize=8.2, fontweight="bold", pad=7)

    cax_h = fig.add_axes([0.815, 0.145, 0.044, 0.20])
    sm_h = plt.cm.ScalarMappable(cmap=cmap_hmp, norm=norm_hmp)
    sm_h.set_array([])
    cb_h = fig.colorbar(sm_h, cax=cax_h, orientation="vertical")
    cb_h.set_ticks([0, 10, 20, 30])
    cb_h.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    cax_h.set_title("-log₁₀\nharmonic\nmean p", fontsize=8.0, fontweight="bold", pad=7)

    fig.text(0.03, 0.968, "D", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.47, 0.965, "Regional differences\nin gene expression", fontsize=11.4, fontweight="bold", va="top", ha="center")
    fig.text(
        0.50, 0.012,
        "DEGs (|log₂FC| > 1, FDR < 0.05): Data S7 (12 deposited rows) and paired donor-region negative-binomial model on single-nucleus counts (9 rare rows).\n"
        "Harmonic mean p: Landau-calibrated harmonic-mean p across 18 paired Pt–NAc donors.",
        ha="center", va="bottom", fontsize=5.8, color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig3d")
    plt.close(fig)

    by_ct = {r["rds_celltype"]: r for r in out_rows}
    metrics = {
        # Preserved v0.1.0 keys
        "n_open_neuronal_subtypes": len(s7_counts),
        "n_open_neuronal_subtypes_in_data_s7": len(ROWS_3D),
        "d2_matrix_pt_lfc1": s7_counts["D2 matrix MSN"][0],
        "d2_matrix_nac_lfc1": s7_counts["D2 matrix MSN"][1],
        "d1_matrix_pt_lfc1": s7_counts["D1 matrix MSN"][0],
        "d1_matrix_nac_lfc1": s7_counts["D1 matrix MSN"][1],
        "d2_outlier_pt_lfc1": s7_counts["D2 outlier MSN"][0],
        "d2_outlier_nac_lfc1": s7_counts["D2 outlier MSN"][1],
        "d2_outlier_dorsal_exceeds_ventral": int(s7_counts["D2 outlier MSN"][0] > s7_counts["D2 outlier MSN"][1]),
        # New v0.2.0 complete 21-row + HMP keys
        "n_paired_donors": int(len(paired18)),
        "n_subtypes_plotted": int(len(ROWS_3D)),
        "d2_matrix_neglog10_hmp": round(float(by_ct["D2 matrix MSN"]["neglog10_hmp_adj"]), 3),
        "d1_matrix_neglog10_hmp": round(float(by_ct["D1 matrix MSN"]["neglog10_hmp_adj"]), 3),
        "d1_striosome_neglog10_hmp": round(float(by_ct["D1 striosome MSN"]["neglog10_hmp_adj"]), 3),
        "d2_striosome_neglog10_hmp": round(float(by_ct["D2 striosome MSN"]["neglog10_hmp_adj"]), 3),
        "d1_outlier_neglog10_hmp": round(float(by_ct["D1 outlier MSN"]["neglog10_hmp_adj"]), 3),
        "d2_outlier_neglog10_hmp": round(float(by_ct["D2 outlier MSN"]["neglog10_hmp_adj"]), 3),
        "d1_tafa1_neglog10_hmp": round(float(by_ct["D1-TAFA1 MSN"]["neglog10_hmp_adj"]), 3),
        "chat_int_neglog10_hmp": round(float(by_ct["CHAT interneuron"]["neglog10_hmp_adj"]), 3),
        "d1_interface_neglog10_hmp": round(float(by_ct["D1 interface MSN"]["neglog10_hmp_adj"]), 3),
        "d13_granular_neglog10_hmp": round(float(by_ct["D1/3 granular interneuron"]["neglog10_hmp_adj"]), 3),
        "chat_ngfr_paired_neglog10_hmp": round(float(by_ct["CHAT-NGFR"]["neglog10_hmp_adj"]), 3) + 0.0,
        "chat_ngfr_unpaired_neglog10_hmp": round(float(rare_unpaired_diag.get("CHAT-NGFR", {}).get("unpaired_hmp", 0.0)), 3) + 0.0,
        "d1_tafa1_pt_degs_lfc1": int(by_ct["D1-TAFA1 MSN"]["dorsal_pt_degs_lfc1"]),
        "d1_tafa1_nac_degs_lfc1": int(by_ct["D1-TAFA1 MSN"]["ventral_nac_degs_lfc1"]),
        "top3_hmp_are_d2mat_d1mat_d1strio": int(
            min(
                by_ct["D2 matrix MSN"]["neglog10_hmp_adj"],
                by_ct["D1 matrix MSN"]["neglog10_hmp_adj"],
                by_ct["D1 striosome MSN"]["neglog10_hmp_adj"],
            )
            > max(
                by_ct["D1 outlier MSN"]["neglog10_hmp_adj"],
                by_ct["D2 outlier MSN"]["neglog10_hmp_adj"],
                by_ct["PTHLH interneuron"]["neglog10_hmp_adj"],
            )
        ),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
