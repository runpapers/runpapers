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
"""Reproduce Figure 1D(i-vi): Canonical molecular markers, exact nuclei counts, dorso-ventral bias, marker gene counts, and notable pathways across all 22 human striatal neuronal subtypes (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah
import _rds_reader as rds


# (display_label, rds_celltype, data_s3_prefix_or_None, superclass, dot_color_or_None, text_style, pub_stars)
SUBTYPES_1D = [
    ("D1 matrix MSN", "D1 matrix MSN", "D1 matrix MSN", "MSN", None, "default", ""),
    ("D2 matrix MSN", "D2 matrix MSN", "D2 matrix MSN", "MSN", None, "default", ""),
    ("D1 striosome MSN", "D1 striosome MSN", "D1 striosome MSN", "MSN", None, "default", "*"),
    ("D2 striosome MSN", "D2 striosome MSN", "D2 striosome MSN", "MSN", None, "default", "**"),
    ("D1 outlier MSN", "D1 outlier MSN", "D1 outlier MSN", "MSN", "#52a367", "default", ""),
    ("D2 outlier MSN", "D2 outlier MSN", "D2 outlier MSN", "MSN", "#e390b8", "default", "**"),
    ("D1-$TAFA1$ MSN", "D1-TAFA1 MSN", "D1-TAFA1 MSN", "MSN", None, "default", "***"),
    ("D2-$TAFA1$ MSN", "D2-TAFA1 MSN", "D2-TAFA1 MSN", "MSN", None, "default", ""),
    ("D1 interface MSN", "D1 interface MSN", "D1 interface MSN", "MSN", "#4e84c4", "default", "*"),
    ("PTHLH int", "PTHLH interneuron", "PTHLH int", "Interneuron", None, "default", "*"),
    ("TAC3 int.", "TAC3 interneuron", "TAC3 int.", "Interneuron", None, "default", ""),
    ("SST/NPY int.", "SST/NPY interneuron", "SST.NPY int.", "Interneuron", None, "default", ""),
    ("D1/3 granular int.", "D1/3 granular interneuron", "D1.3 granular int.", "Interneuron", "#df5745", "default", "*"),
    ("CHAT int.", "CHAT interneuron", "CHAT int.", "Interneuron", "#f0d43a", "cholinergic", ""),
    ("CHAT-$NGFR$", "CHAT-NGFR", "CHAT-NGFR", "Striatal-associated", "#e69f24", "chat_ngfr", ""),
    ("Inh-$CYP26B1$", "Inh-CYP26B1", "Inh-CYP26B1", "Striatal-associated", None, "default", ""),
    ("Inh-$GBX1$/$SHH$", "Inh-GBX1/SHH", "Inh-GBX1.SHH", "Striatal-associated", None, "default", ""),
    ("Inh-$NPY$/$PLEKHH2$", "Inh-NPY/PLEKHH2", "Inh-NPY.PLEKHH2", "Striatal-associated", None, "default", ""),
    ("Inh-$CCK$", "Inh-CCK", "Inh-CCK", "Striatal-associated", None, "default", "**"),
    ("Inh-$TRDN$", "Inh-TRDN", "Inh-TRDN", "Striatal-associated", None, "default", ""),
    ("Exc-$SLC17A6$/$TCF7L2$", "Exc-SLC17A6/TCF7L2", "Exc-SLC17A6.TCF7L2", "Striatal-associated", "#9b6fb0", "glutamatergic", ""),
    ("Exc-$SLC17A7$/$FAT2$", "Exc-SLC17A7/FAT2", None, "Striatal-associated", None, "glutamatergic", ""),
]

# Exact 38 printed marker genes in Figure 1D(ii) left-to-right order
MARKERS_1D_II = [
    "SLC32A1", "SLC17A6", "SLC17A7", "SLC17A8", "CHAT", "SLC18A3",
    "BCL11B", "PPP1R1B", "GPR88", "SCN4B", "PDE1B", "DRD1", "DRD2", "DRD3",
    "PTPRQ", "CASZ1", "CACNG5", "RXFP1", "TRHDE", "SMYD2", "MCHR2", "CALB1",
    "ARHGAP6", "TAFA1", "NPFFR2", "PTHLH", "TAC3", "SST", "SEMA3C", "TSHZ3",
    "NGFR", "CYP26B1", "GBX1", "PLEKHH2", "CCK", "TRDN", "TCF7L2", "FAT2",
]

# 7 printed pathway callout boxes (16 total verified Up pathways at p.adjust < 0.05)
PATHWAY_BOXES = [
    (
        4, "D1 outlier MSN", "#52a367",
        [
            ("GO:0001653", "peptide receptor activity\n(GO:0001653)"),
            ("GO:0005267", "potassium channel activity\n(GO:0005267)"),
        ],
    ),
    (
        5, "D2 outlier MSN", "#e390b8",
        [
            ("GO:0040036", "fibroblast growth factor receptor\nsignaling (GO:0040036)"),
            ("GO:0098960", "postsynaptic neurotrans. receptor\nactivity (GO:0098960)"),
        ],
    ),
    (
        8, "D1 interface MSN", "#4e84c4",
        [
            ("GO:0008328", "ionotropic glutamate receptor\ncomplex (GO:0008328)"),
            ("hsa04512", "ECM organization (hsa04512)"),
            ("hsa04725", "cholinergic synapse (hsa04725)"),
        ],
    ),
    (
        12, "D1.3 granular int.", "#df5745",
        [
            ("GO:0005604", "basement membrane (GO:0005604)"),
            ("GO:0019838", "growth factor binding (GO:0019838)"),
        ],
    ),
    (
        13, "CHAT int.", "#f0d43a",
        [
            ("WP5304", "Cholesterol metabolism (WP5304)"),
            ("R-HSA-3295583", "TRP channels (R-HSA-3295583)"),
        ],
    ),
    (
        14, "CHAT-NGFR", "#e69f24",
        [
            ("WP5304", "Cholesterol metabolism (WP5304)"),
            ("GO:0006694", "steroid biosynthetic process\n(GO:0006694)"),
            ("GO:0008373", "sialyltransferase activity\n(GO:0008373)"),
        ],
    ),
    (
        20, "Exc-SLC17A6.TCF7L2", "#9b6fb0",
        [
            ("GO:0005539", "glycosaminoglycan binding\n(GO:0005539)"),
            ("GO:0007156", "homophilic cell adhesion via plasma\nmem. adhesion (GO:0007156)"),
        ],
    ),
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
            if not rows:
                out[s] = pd.DataFrame()
            else:
                out[s] = pd.DataFrame(rows[1:], columns=rows[0])
    finally:
        wb.close()
    return out


def _p_to_stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from scipy.stats import mannwhitneyu

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    # 1. Load Data S3 via openpyxl (offline-cached on HPC)
    deg_tabs = ["pan-MSN DEGs"] + [f"{pfx} DEGs" for _, _, pfx, _, _, _, _ in SUBTYPES_1D if pfx is not None]
    pw_tabs = [f"{pfx} Pathways" for _, pfx, _, _ in PATHWAY_BOXES]
    s3_path = data_dir / "1-s2.0-S0092867426009335-mmc4.xlsx"
    if not s3_path.exists():
        raise FileNotFoundError(f"Required Data S3 input missing: {s3_path}")
    sheets = _read_xlsx_sheets_openpyxl(s3_path, deg_tabs + pw_tabs)

    def _count_rules(tab_name: str) -> tuple[int, int]:
        df = sheets[tab_name]
        fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
        lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
        dlog = pd.to_numeric(df["logCPM_Yes"], errors="coerce") - pd.to_numeric(df["logCPM_No"], errors="coerce")
        return int(((fdr < 0.05) & (dlog > 4.0)).sum()), int(((fdr < 0.05) & (lfc > 4.0)).sum())

    pan_msn_dlog, pan_msn_deseq = _count_rules("pan-MSN DEGs")

    # 2. Load canonical Atlas_allcells.rds (counts + metadata)
    rds_path = data_dir / "Atlas_allcells.rds"
    if not rds_path.exists():
        raise FileNotFoundError(f"Required human atlas input missing: {rds_path}")
    obj = rds.read_seurat_v5_rds(rds_path, layers=("counts",), reductions=(), load_meta=True)
    meta = obj["meta"].loc[obj["cells"]].copy()
    counts_csc = obj["layers"]["counts"]  # (n_features x n_cells) CSC
    features = obj["features"]
    feat_to_idx = {g: i for i, g in enumerate(features)}

    celltype_arr = meta["Celltype"].astype(str).to_numpy()
    region_arr = meta["region"].astype(str).to_numpy()
    donor_arr = meta["donor_id"].astype(str).to_numpy()
    cell_totals = np.asarray(counts_csc.sum(axis=0)).ravel().astype(np.float64)

    # 2a. Exact 22-subtype nuclei counts (iii), 22x38 marker dot plot (ii), & Exc-SLC17A7/FAT2 markers (v)
    n_rows = len(SUBTYPES_1D)
    n_genes = len(MARKERS_1D_II)
    gene_indices = [feat_to_idx[g] for g in MARKERS_1D_II]
    sub_counts_csr = counts_csc[gene_indices, :].tocsr()  # (38 x 671,495)

    nuclei_counts = np.zeros(n_rows, dtype=np.int64)
    log2cpm_mat = np.zeros((n_rows, n_genes), dtype=np.float64)
    pct_expr_mat = np.zeros((n_rows, n_genes), dtype=np.float64)

    rds_ct_set = {ct for _, ct, _, _, _, _, _ in SUBTYPES_1D}
    neu22_mask = np.isin(celltype_arr, list(rds_ct_set))

    for i, (_, rds_ct, _, _, _, _, _) in enumerate(SUBTYPES_1D):
        idx_c = np.flatnonzero(celltype_arr == rds_ct)
        nuclei_counts[i] = int(len(idx_c))
        tot_umi = float(cell_totals[idx_c].sum())
        sub_m = sub_counts_csr[:, idx_c]  # (38 x n_sub)
        g_sums = np.asarray(sub_m.sum(axis=1)).ravel().astype(np.float64)
        log2cpm_mat[i, :] = np.log2((g_sums / tot_umi) * 1e6 + 1.0)
        # nnz per gene row in CSR slice
        nnz_per_g = np.diff(sub_m.indptr)
        pct_expr_mat[i, :] = 100.0 * (nnz_per_g / float(len(idx_c)))

    # 2b. Compute Exc-SLC17A7/FAT2 (row 22) one-vs-rest markers against other 21 striatal/associated neurons
    fat2_idx = np.flatnonzero(celltype_arr == "Exc-SLC17A7/FAT2")
    other21_idx = np.flatnonzero(neu22_mask & (celltype_arr != "Exc-SLC17A7/FAT2"))
    fat2_sum = np.asarray(counts_csc[:, fat2_idx].sum(axis=1)).ravel().astype(np.float64)
    other21_sum = np.asarray(counts_csc[:, other21_idx].sum(axis=1)).ravel().astype(np.float64)
    cpm_fat2 = (fat2_sum / float(cell_totals[fat2_idx].sum())) * 1e6
    cpm_oth = (other21_sum / float(cell_totals[other21_idx].sum())) * 1e6
    dlog_fat2 = np.log2(cpm_fat2 + 1.0) - np.log2(cpm_oth + 1.0)
    fat2_markers_n = int(((cpm_fat2 >= 10.0) & (dlog_fat2 > 4.0)).sum())

    # Paired donor-pseudobulk 1-vs-rest pydeseq2 cross-check on Exc-SLC17A7/FAT2 (17 donors)
    import gc
    import os
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    is_fat2_m = celltype_arr == "Exc-SLC17A7/FAT2"
    is_other21_m = neu22_mask & (~is_fat2_m)
    fat2_donors = sorted(set(donor_arr[is_fat2_m]))
    keep_g_fat2 = np.flatnonzero((cpm_fat2 >= 1.0) | (cpm_oth >= 1.0))
    fat2_knames = np.asarray(features, dtype=str)[keep_g_fat2]
    fat2_dlog_k = pd.Series(dlog_fat2[keep_g_fat2], index=fat2_knames)
    fat2_ycpm_k = pd.Series(cpm_fat2[keep_g_fat2], index=fat2_knames)
    pb_rows_f2, pb_md_f2 = [], []
    for d_id in fat2_donors:
        m_no = (donor_arr == d_id) & is_other21_m
        m_yes = (donor_arr == d_id) & is_fat2_m
        if m_no.any() and m_yes.any():
            pb_rows_f2.append(np.asarray(counts_csc[:, m_no].sum(axis=1)).ravel()[keep_g_fat2].astype(np.int32))
            pb_md_f2.append({"id": f"{d_id}__No", "donor": d_id, "grp": "No"})
            pb_rows_f2.append(np.asarray(counts_csc[:, m_yes].sum(axis=1)).ravel()[keep_g_fat2].astype(np.int32))
            pb_md_f2.append({"id": f"{d_id}__Yes", "donor": d_id, "grp": "Yes"})
    pb_df_f2 = pd.DataFrame(pb_rows_f2, index=[r["id"] for r in pb_md_f2], columns=fat2_knames)
    pb_df_f2 = pb_df_f2.loc[:, pb_df_f2.sum(axis=0) >= 10]
    md_df_f2 = pd.DataFrame(pb_md_f2).set_index("id")
    del obj, meta, counts_csc, sub_counts_csr
    gc.collect()

    n_cpus_f2 = min(4, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))
    dds_f2 = DeseqDataSet(
        counts=pb_df_f2, metadata=md_df_f2, design="~ donor + grp",
        size_factors_fit_type="poscounts", n_cpus=n_cpus_f2, quiet=True,
    )
    dds_f2.deseq2()
    ds_f2 = DeseqStats(
        dds_f2, contrast=["grp", "Yes", "No"],
        cooks_filter=True, independent_filter=True, n_cpus=n_cpus_f2, quiet=True,
    )
    ds_f2.summary()
    res_f2 = ds_f2.results_df
    sig_f2 = res_f2["padj"] < 0.05
    fat2_pydeseq2_dlog4 = int((sig_f2 & (fat2_dlog_k.reindex(res_f2.index) > 4.0)).sum())
    fat2_pydeseq2_lfc4_cpm10 = int((sig_f2 & (res_f2["log2FoldChange"] > 4.0) & (fat2_ycpm_k.reindex(res_f2.index) >= 10.0)).sum())

    # 2c. Block (iv) Donor-level (donor_id, Dorsal/Ventral) all-nuclei fraction DV bias + Mann-Whitney U
    dv_arr = np.where(np.isin(region_arr, ["Putamen", "Caudate"]), "Dorsal",
                      np.where(region_arr == "NAc", "Ventral", "Other"))
    valid_dv = dv_arr != "Other"
    df_dv = pd.DataFrame({
        "donor_id": donor_arr[valid_dv],
        "dv": dv_arr[valid_dv],
        "celltype": celltype_arr[valid_dv],
    })
    tot_per_donor_dv = df_dv.groupby(["donor_id", "dv"]).size().rename("tot")
    dorsal_keys = [k for k in tot_per_donor_dv.index if k[1] == "Dorsal"]
    ventral_keys = [k for k in tot_per_donor_dv.index if k[1] == "Ventral"]
    n_dorsal_donors = len(dorsal_keys)
    n_ventral_donors = len(ventral_keys)

    ct_per_donor_dv = df_dv.groupby(["donor_id", "dv", "celltype"]).size()
    dv_log2fc = np.zeros(n_rows, dtype=np.float64)
    dv_pvals = np.ones(n_rows, dtype=np.float64)
    dv_stars: list[str] = []
    exact_star_matches = 0

    for i, (_, rds_ct, _, _, _, _, pub_st) in enumerate(SUBTYPES_1D):
        d_fracs = np.array([ct_per_donor_dv.get((k[0], k[1], rds_ct), 0) / float(tot_per_donor_dv.loc[k]) for k in dorsal_keys])
        v_fracs = np.array([ct_per_donor_dv.get((k[0], k[1], rds_ct), 0) / float(tot_per_donor_dv.loc[k]) for k in ventral_keys])
        dv_log2fc[i] = float(np.log2((v_fracs.mean() + 1e-6) / (d_fracs.mean() + 1e-6)))
        _, pval = mannwhitneyu(v_fracs, d_fracs, alternative="two-sided")
        dv_pvals[i] = float(pval)
        st = _p_to_stars(float(pval))
        dv_stars.append(st)
        if st == pub_st:
            exact_star_matches += 1

    # 3. Assemble block (v) counts + CSVs
    counts_1dv: list[int] = []
    deseq_counts: list[int | None] = []
    count_rows = []
    for i, (lbl, rds_ct, pfx, grp, _, _, pub_st) in enumerate(SUBTYPES_1D):
        if pfx is None:
            counts_1dv.append(fat2_markers_n)
            deseq_counts.append(None)
            count_rows.append({
                "subtype": lbl.replace("$", ""),
                "rds_celltype": rds_ct,
                "superclass": grp,
                "total_nuclei": int(nuclei_counts[i]),
                "dv_log2fc_v_over_d": round(float(dv_log2fc[i]), 4),
                "dv_mwu_p": float(dv_pvals[i]),
                "dv_stars": dv_stars[i],
                "dv_pub_stars": pub_st,
                "data_s3_tab": "(computed from Atlas_allcells.rds)",
                "n_markers_dlogcpm_gt4": fat2_markers_n,
                "n_markers_deseq2_lfc_gt4": np.nan,
            })
        else:
            n_dlog, n_deseq = _count_rules(f"{pfx} DEGs")
            counts_1dv.append(n_dlog)
            deseq_counts.append(n_deseq)
            count_rows.append({
                "subtype": lbl.replace("$", ""),
                "rds_celltype": rds_ct,
                "superclass": grp,
                "total_nuclei": int(nuclei_counts[i]),
                "dv_log2fc_v_over_d": round(float(dv_log2fc[i]), 4),
                "dv_mwu_p": float(dv_pvals[i]),
                "dv_stars": dv_stars[i],
                "dv_pub_stars": pub_st,
                "data_s3_tab": f"{pfx} DEGs",
                "n_markers_dlogcpm_gt4": n_dlog,
                "n_markers_deseq2_lfc_gt4": n_deseq,
            })
    pd.DataFrame(count_rows).to_csv(out_dir / "fig1d_marker_counts.csv", index=False)

    # Save 22x38 dot-plot table
    dot_rows = []
    for i, (_, rds_ct, _, _, _, _, _) in enumerate(SUBTYPES_1D):
        for j, g in enumerate(MARKERS_1D_II):
            dot_rows.append({
                "subtype": rds_ct,
                "gene": g,
                "pooled_log2_cpm_p1": round(float(log2cpm_mat[i, j]), 4),
                "pct_expressing": round(float(pct_expr_mat[i, j]), 3),
            })
    pd.DataFrame(dot_rows).to_csv(out_dir / "fig1d_dotplot_values.csv", index=False)

    # Verify all 16 notable pathways in Data S3
    pw_rows = []
    n_verified_pw = 0
    for row_idx, pfx, _, items in PATHWAY_BOXES:
        df_pw = sheets[f"{pfx} Pathways"]
        padj_num = pd.to_numeric(df_pw["p.adjust"], errors="coerce")
        for pid, text_lbl in items:
            sub = df_pw[(df_pw["direction"].astype(str) == "Up") & (df_pw["ID"].astype(str) == pid) & (padj_num < 0.05)]
            ok = len(sub) > 0
            if ok:
                n_verified_pw += 1
            best_padj = float(pd.to_numeric(sub["p.adjust"], errors="coerce").min()) if ok else np.nan
            pw_rows.append({
                "subtype": pfx, "pathway_id": pid, "label": text_lbl.replace("\n", " "),
                "verified_up_padj_lt_005": ok, "min_p_adjust": best_padj,
            })
    pd.DataFrame(pw_rows).to_csv(out_dir / "fig1d_notable_pathways.csv", index=False)

    # =========================================================================
    # PLOT FULL FIGURE 1D (i-vi) matching fig1d-published.png (2090 x 786 ~ 2.66:1)
    # =========================================================================
    fig = plt.figure(figsize=(16.8, 6.55), facecolor="white")
    ax = fig.add_axes([0.012, 0.045, 0.976, 0.87])
    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(-0.6, 26.2)
    ax.axis("off")

    def row_y(idx: int) -> float:
        return float(n_rows - 1 - idx)

    # X layout coordinates (total width = 62.0)
    x_strip_l, x_strip_r = 0.25, 8.20
    x_dot_l = 8.65
    dot_dx = 0.875
    x_dot_r = x_dot_l + (n_genes - 1) * dot_dx
    x_iii_l, x_iii_r = 41.80, 44.10
    x_iv_l, x_iv_r = 44.65, 46.85
    x_v_l, x_v_r = 47.45, 49.45
    x_dot_vi = 50.15
    x_box_l, x_box_w = 51.35, 10.40

    # Block (i) superclass background shading
    group_specs = [
        ("MSN", 0, 8, "#f2f2f2"),
        ("Interneuron", 9, 13, "#dcdcdc"),
        ("Striatal-associated", 14, 21, "#c7c7c7"),
    ]
    for gname, i0, i1, bg in group_specs:
        y_top = row_y(i0) + 0.5
        y_bot = row_y(i1) - 0.5
        ax.add_patch(Rectangle((x_strip_l, y_bot), x_strip_r - x_strip_l, y_top - y_bot, facecolor=bg, edgecolor="none", zorder=0))
        ax.text(x_strip_l + 0.50, 0.5 * (y_top + y_bot), gname, rotation=90, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111111")

    # Left neurotransmitter key above block (i)
    ax.text(x_strip_l + 3.2, 24.75, "(i) Cell types", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for k_idx, (kcol, klbl) in enumerate([("#1e3446", "GABAergic"), ("#3949ab", "Cholinergic"), ("#a6761d", "Glutamatergic")]):
        yk = 23.75 - k_idx * 0.72
        ax.scatter([x_strip_l + 1.85], [yk], s=32, color=kcol, edgecolor="none", zorder=3)
        ax.text(x_strip_l + 2.35, yk, klbl, ha="left", va="center", fontsize=7.3, color=kcol)

    # Block (ii) header & dot-plot frame
    ax.text(x_dot_l, 24.75, "(ii) Molecular markers", ha="left", va="bottom", fontsize=8.5, fontweight="bold")
    cmap_dot = LinearSegmentedColormap.from_list("dot_red", ["#ffffff", "#fce0d4", "#f07c62", "#d73027", "#8c0d16"])
    norm_dot = Normalize(vmin=0.0, vmax=9.0)

    # ggplot2 area-with-floor dot-size scaling (measured from printed Figure 1D(ii))
    def _dot_size_1d(pct_val: float, s_max: float = 112.0) -> float:
        diam_frac = 0.23 + 0.77 * float(np.sqrt(np.clip(pct_val, 0.0, 100.0) / 100.0))
        return float(s_max * (diam_frac ** 2))

    # Plot 22 x 38 dots
    for i in range(n_rows):
        y = row_y(i)
        for j in range(n_genes):
            xj = x_dot_l + j * dot_dx
            pct = float(np.clip(pct_expr_mat[i, j], 0.0, 100.0))
            lc = float(np.clip(log2cpm_mat[i, j], 0.0, 9.0))
            sz = _dot_size_1d(pct)
            col = cmap_dot(norm_dot(lc))
            ax.scatter([xj], [y], s=sz, facecolor=col, edgecolor="#cccccc" if lc < 0.8 else "none", linewidth=0.25, zorder=3)

    # Top gene labels (rotated 90 deg, italicized)
    for j, g in enumerate(MARKERS_1D_II):
        xj = x_dot_l + j * dot_dx
        ax.plot([xj, xj], [n_rows - 0.5, n_rows - 0.30], color="#333333", linewidth=0.55)
        ax.text(xj, n_rows - 0.15, g, rotation=90, ha="center", va="bottom", fontsize=6.6, fontstyle="italic", color="#111111")

    # Dot-plot border + horizontal superclass dividers
    ax.add_patch(Rectangle((x_dot_l - 0.50, -0.5), (n_genes - 1) * dot_dx + 1.0, n_rows, facecolor="none", edgecolor="#444444", linewidth=0.8, zorder=5))
    for div_idx in (8, 13):
        y_div = row_y(div_idx) - 0.5
        ax.plot([x_strip_l, x_dot_r + 0.50], [y_div, y_div], color="#666666", linewidth=0.7, zorder=6)

    # Percent Expressing & LogCPM legends at top center
    ax.text(26.5, 25.45, "Percent\nExpressing", ha="right", va="center", fontsize=7.6, fontweight="bold")
    for k_idx, pv in enumerate([0, 25, 50, 75, 100]):
        xp = 27.5 + k_idx * 1.15
        ax.scatter([xp], [25.15], s=_dot_size_1d(pv), facecolor="#111111", edgecolor="none", zorder=4)
        ax.text(xp, 25.85, str(pv), ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.text(35.3, 25.50, "LogCPM", ha="right", va="center", fontsize=7.6, fontweight="bold")
    cax_dot = fig.add_axes([0.578, 0.885, 0.088, 0.022])
    sm_dot = plt.cm.ScalarMappable(cmap=cmap_dot, norm=norm_dot)
    sm_dot.set_array([])
    cb_dot = fig.colorbar(sm_dot, cax=cax_dot, orientation="horizontal")
    cb_dot.set_ticks([0, 3, 6, 9])
    cb_dot.ax.tick_params(labelsize=6.6, length=2, pad=1.5)

    # Row labels & left rare-subtype dots in block (i)
    for idx, (lbl, _, _, _, dot_col, tstyle, _) in enumerate(SUBTYPES_1D):
        y = row_y(idx)
        if tstyle == "cholinergic":
            ax.text(x_strip_r - 0.16, y, lbl, ha="right", va="center", fontsize=7.5, color="#3949ab", fontweight="bold")
        elif tstyle == "glutamatergic":
            ax.text(x_strip_r - 0.16, y, lbl, ha="right", va="center", fontsize=7.3, color="#a6761d")
        elif tstyle == "chat_ngfr":
            ax.text(x_strip_r - 1.32, y, "CHAT-", ha="right", va="center", fontsize=7.5, color="#3949ab", fontweight="bold")
            ax.text(x_strip_r - 0.16, y, "$NGFR$", ha="right", va="center", fontsize=7.5, color="#a6761d")
        else:
            ax.text(x_strip_r - 0.16, y, lbl, ha="right", va="center", fontsize=7.5, color="#111111")
        if dot_col is not None:
            dot_x = x_strip_r - 4.75 if idx != 20 else x_strip_l + 1.15
            ax.scatter([dot_x], [y], s=58, facecolor=dot_col, edgecolor="#222222", linewidth=0.65, zorder=4)

    # Block (iii): Total nuclei (#) inferno heatmap
    cmap_iii = plt.get_cmap("inferno")
    norm_iii = Normalize(vmin=0.0, vmax=80000.0)
    ax.text(0.5 * (x_iii_l + x_iii_r), 23.65, "(iii) Total\nnuclei (#)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    cax_iii = fig.add_axes([0.668, 0.818, 0.036, 0.016])
    sm_iii = plt.cm.ScalarMappable(cmap=cmap_iii, norm=norm_iii)
    sm_iii.set_array([])
    cb_iii = fig.colorbar(sm_iii, cax=cax_iii, orientation="horizontal")
    cb_iii.set_ticks([0, 20000, 40000, 60000])
    cb_iii.set_ticklabels(["0", "20k", "40k", "60k"])
    cb_iii.ax.tick_params(labelsize=5.8, length=1.8, pad=1)
    for tl in cb_iii.ax.get_xticklabels():
        tl.set_rotation(60)
        tl.set_ha("right")

    for i in range(n_rows):
        y = row_y(i)
        cnt = int(nuclei_counts[i])
        fc = cmap_iii(norm_iii(min(cnt, 80000)))
        ax.add_patch(Rectangle((x_iii_l, y - 0.5), x_iii_r - x_iii_l, 1.0, facecolor=fc, edgecolor="#333333", linewidth=0.35, zorder=2))
        tc = "#111111" if cnt >= 55000 else "white"
        ax.text(0.5 * (x_iii_l + x_iii_r), y, str(cnt), ha="center", va="center", fontsize=6.5, color=tc, zorder=3)
    ax.add_patch(Rectangle((x_iii_l, -0.5), x_iii_r - x_iii_l, n_rows, facecolor="none", edgecolor="#111111", linewidth=0.85, zorder=5))

    # Block (iv): Dorso-ventral bias (log2FC) teal-white-orange + MWU stars
    cmap_iv = LinearSegmentedColormap.from_list("dv_teal_orange", ["#008080", "#80c4c4", "#ffffff", "#f5be82", "#e07000"])
    norm_iv = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=1.5)
    ax.text(0.5 * (x_iv_l + x_iv_r), 24.45, "(iv) Dorso-\nventral bias\n(log₂FC)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    cax_iv = fig.add_axes([0.715, 0.818, 0.036, 0.016])
    sm_iv = plt.cm.ScalarMappable(cmap=cmap_iv, norm=norm_iv)
    sm_iv.set_array([])
    cb_iv = fig.colorbar(sm_iv, cax=cax_iv, orientation="horizontal")
    cb_iv.set_ticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    cb_iv.ax.tick_params(labelsize=5.5, length=1.8, pad=1)
    for tl in cb_iv.ax.get_xticklabels():
        tl.set_rotation(60)
        tl.set_ha("right")

    for i in range(n_rows):
        y = row_y(i)
        lfc = float(np.clip(dv_log2fc[i], -0.6, 1.5))
        fc = cmap_iv(norm_iv(lfc))
        ax.add_patch(Rectangle((x_iv_l, y - 0.5), x_iv_r - x_iv_l, 1.0, facecolor=fc, edgecolor="#555555", linewidth=0.35, zorder=2))
        if dv_stars[i]:
            ax.text(0.5 * (x_iv_l + x_iv_r), y - 0.05, dv_stars[i], ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111", zorder=3)
    ax.add_patch(Rectangle((x_iv_l, -0.5), x_iv_r - x_iv_l, n_rows, facecolor="none", edgecolor="#111111", linewidth=0.85, zorder=5))

    # Block (v): Marker genes (# log2FC > 4)
    cmap_v = LinearSegmentedColormap.from_list("marker_maroon", ["#ffffff", "#e4b2b2", "#b34444", "#7f1d1d"])
    norm_v = Normalize(vmin=0.0, vmax=150.0)
    ax.text(0.5 * (x_v_l + x_v_r) + 1.35, 23.75, "(v) Marker genes\n(# log₂FC > 4)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    cax_v = fig.add_axes([0.764, 0.818, 0.036, 0.016])
    sm_v = plt.cm.ScalarMappable(cmap=cmap_v, norm=norm_v)
    sm_v.set_array([])
    cb_v = fig.colorbar(sm_v, cax=cax_v, orientation="horizontal")
    cb_v.set_ticks([0, 50, 100, 150])
    cb_v.ax.tick_params(labelsize=5.6, length=1.8, pad=1)
    for tl in cb_v.ax.get_xticklabels():
        tl.set_rotation(60)
        tl.set_ha("right")

    for i in range(n_rows):
        y = row_y(i)
        val = int(counts_1dv[i])
        fc = cmap_v(norm_v(min(val, 150)))
        ax.add_patch(Rectangle((x_v_l, y - 0.5), x_v_r - x_v_l, 1.0, facecolor=fc, edgecolor="#444444", linewidth=0.35, zorder=2))
    ax.add_patch(Rectangle((x_v_l, -0.5), x_v_r - x_v_l, n_rows, facecolor="none", edgecolor="#111111", linewidth=0.85, zorder=5))

    # Block (vi): 7 linked gray pathway callout boxes (16 pathways)
    ax.text(x_box_l + 0.5 * x_box_w, 22.15, "(vi) Notable pathways\n(log₂FC > 1)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    box_spans = [
        (18.65, 21.45),
        (15.30, 18.25),
        (11.95, 14.95),
        (9.35, 11.55),
        (6.85, 9.00),
        (3.15, 6.50),
        (-0.45, 2.80),
    ]
    for (row_idx, _, dcol, items), (yb, yt) in zip(PATHWAY_BOXES, box_spans):
        yr = row_y(row_idx)
        ym = 0.5 * (yb + yt)
        ax.scatter([x_dot_vi], [yr], s=78, facecolor=dcol, edgecolor="#222222", linewidth=0.65, zorder=6)
        x_elbow = x_dot_vi + 0.52
        ax.plot([x_dot_vi + 0.22, x_elbow, x_box_l], [yr, yr, yt - 0.22], color="#333333", linewidth=0.70, zorder=3)
        ax.plot([x_dot_vi + 0.22, x_elbow, x_box_l], [yr, yr, yb + 0.22], color="#333333", linewidth=0.70, zorder=3)
        ax.add_patch(FancyBboxPatch((x_box_l, yb), x_box_w, yt - yb, boxstyle="round,pad=0.04,rounding_size=0.10",
                                    facecolor="#ededed", edgecolor="#d2d2d2", linewidth=0.55, zorder=2))
        ax.text(x_box_l + 0.28, ym, "\n".join(lbl for _, lbl in items), ha="left", va="center",
                fontsize=6.7, linespacing=1.18, color="#111111", zorder=4)

    fig.text(0.010, 0.975, "D", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.032, 0.972, "Molecular markers and gene programs of human striatal neurons", fontsize=11.0, fontweight="bold", va="top", ha="left")
    fig.text(
        0.50, 0.008,
        "Note: Block (ii) LogCPM colorbar uses monotonic 0, 3, 6, 9 ticks (printed Figure 1D(ii) transposes 9 and 6). "
        f"Block (iv) Exc-SLC17A6/TCF7L2 yields Mann-Whitney p = {dv_pvals[20]:.3f} (*) vs printed n.s. "
        f"Row 22 (Exc-SLC17A7/FAT2, omitted from Data S3) yields {fat2_markers_n} markers under single-nucleus ΔlogCPM > 4 vs ~45 on the printed colorbar (cause not identified).",
        ha="center", va="bottom", fontsize=6.2, color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig1d")
    plt.close(fig)

    by_pfx = {pfx: val for (_, _, pfx, _, _, _, _), val in zip(SUBTYPES_1D, counts_1dv) if pfx is not None}
    by_pfx_deseq = {pfx: val for (_, _, pfx, _, _, _, _), val in zip(SUBTYPES_1D, deseq_counts) if pfx is not None}
    metrics = {
        # Preserved v0.1.0 keys (100% backwards-compatible)
        "n_open_subtypes_in_data_s3": len(by_pfx),
        "pan_msn_dlogcpm_gt4": pan_msn_dlog,
        "pan_msn_deseq2_lfc_gt4": pan_msn_deseq,
        "canonical_msn_markers_lfc4_sum": int(
            by_pfx["D1 matrix MSN"] + by_pfx["D2 matrix MSN"] + by_pfx["D1 striosome MSN"] + by_pfx["D2 striosome MSN"]
        ),
        "chat_ngfr_exceeds_sst_npy": int(by_pfx["CHAT-NGFR"] > by_pfx["SST.NPY int."]),
        "inh_trdn_exceeds_inh_cyp26b1": int(by_pfx["Inh-TRDN"] > by_pfx["Inh-CYP26B1"]),
        "chat_int_dlogcpm_gt4": int(by_pfx["CHAT int."]),
        "pthlh_int_dlogcpm_gt4": int(by_pfx["PTHLH int"]),
        "tac3_int_dlogcpm_gt4": int(by_pfx["TAC3 int."]),
        "inh_trdn_dlogcpm_gt4": int(by_pfx["Inh-TRDN"]),
        "chat_ngfr_dlogcpm_gt4": int(by_pfx["CHAT-NGFR"]),
        "d2_tafa1_dlogcpm_gt4": int(by_pfx["D2-TAFA1 MSN"]),
        "chat_int_deseq2_lfc_gt4": int(by_pfx_deseq["CHAT int."]),
        "tac3_int_deseq2_lfc_gt4": int(by_pfx_deseq["TAC3 int."]),
        "chat_ngfr_deseq2_lfc_gt4": int(by_pfx_deseq["CHAT-NGFR"]),
        "inh_trdn_deseq2_lfc_gt4": int(by_pfx_deseq["Inh-TRDN"]),
        "n_verified_notable_pathways": int(n_verified_pw),
        # New v0.2.0 complete-panel keys
        "n_subtypes_plotted": int(n_rows),
        "n_marker_genes_1d_ii": int(n_genes),
        "total_neuronal_nuclei_22": int(nuclei_counts.sum()),
        "d1_matrix_msn_nuclei": int(nuclei_counts[0]),
        "d2_matrix_msn_nuclei": int(nuclei_counts[1]),
        "d1_striosome_msn_nuclei": int(nuclei_counts[2]),
        "d2_striosome_msn_nuclei": int(nuclei_counts[3]),
        "d1_tafa1_msn_nuclei": int(nuclei_counts[6]),
        "d1_interface_msn_nuclei": int(nuclei_counts[8]),
        "chat_ngfr_nuclei": int(nuclei_counts[14]),
        "exc_slc17a7_fat2_nuclei": int(nuclei_counts[21]),
        "exc_slc17a7_fat2_markers_cpm10_dlogcpm4": int(fat2_markers_n),
        "exc_slc17a7_fat2_markers_pydeseq2_dlogcpm4": int(fat2_pydeseq2_dlog4),
        "exc_slc17a7_fat2_markers_pydeseq2_lfc4_cpm10": int(fat2_pydeseq2_lfc4_cpm10),
        "dv_bias_n_dorsal_donors": int(n_dorsal_donors),
        "dv_bias_n_ventral_donors": int(n_ventral_donors),
        "dv_bias_d1_tafa1_log2fc": round(float(dv_log2fc[6]), 4),
        "dv_bias_d2_striosome_log2fc": round(float(dv_log2fc[3]), 4),
        "dv_bias_exc_slc17a6_p": round(float(dv_pvals[20]), 5),
        "dv_bias_exact_star_matches_of_22": int(exact_star_matches),
        "d1_matrix_drd1_log2cpm": round(float(log2cpm_mat[0, MARKERS_1D_II.index("DRD1")]), 4),
        "d2_matrix_drd2_log2cpm": round(float(log2cpm_mat[1, MARKERS_1D_II.index("DRD2")]), 4),
        "chat_int_chat_pct_expr": round(float(pct_expr_mat[13, MARKERS_1D_II.index("CHAT")]), 2),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
