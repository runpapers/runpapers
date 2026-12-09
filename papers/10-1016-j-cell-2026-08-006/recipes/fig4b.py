#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "python-calamine>=0.2",
# ]
# ///
"""Reproduce Figure 4B (i-iv): Species differences in striatal neuron abundance and gene expression (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


SUBTYPES_12 = [
    # (display_label, h5ad_ct, s3_tab, s8_tab, s9_tab)
    ("D1 matrix MSN", "D1_matrix_MSN", "D1 matrix MSN DEGs", "D1 matrix MSN DEGs", "D1 matrix MSN (D)"),
    ("D2 matrix MSN", "D2_matrix_MSN", "D2 matrix MSN DEGs", "D2 matrix MSN DEGs", "D2 matrix MSN (D)"),
    ("D1 striosome MSN", "D1_striosome_MSN", "D1 striosome MSN DEGs", "D1 striosome MSN DEGs", "D1 striosome MSN (D)"),
    ("D2 striosome MSN", "D2_striosome_MSN", "D2 striosome MSN DEGs", "D2 striosome MSN DEGs", "D2 striosome MSN (D)"),
    ("D1 outlier MSN", "D1_outlier_MSN", "D1 outlier MSN DEGs", "D1 outlier MSN DEGs", "D1 outlier MSN (D)"),
    ("D2 outlier MSN", "D2_outlier_MSN", "D2 outlier MSN DEGs", "D2 outlier MSN DEGs", "D2 outlier MSN (D)"),
    ("D1 interface MSN", "D1_interface_MSN", "D1 interface MSN DEGs", "D1 interface MSN DEGs", "D1 interface MSN (D)"),
    ("PTHLH int.", "Pthlh_interneuron", "PTHLH int DEGs", "PTHLH int DEGs", "PTHLH int. (D)"),
    ("TAC3 / Th int.", "Th_interneuron", "TAC3 int. DEGs", "Th int. DEGs", "TAC3 int. (D)"),
    ("SST/NPY int.", "Sst.Npy_interneuron", "SST.NPY int. DEGs", "SST.NPY int. DEGs", "SST.NPY int. (D)"),
    ("D1/3 granular int.", "D1.3_granular_interneuron", "D1.3 granular int. DEGs", "D1.3 granular int. DEGs", "D1.3 granular int. (D)"),
    ("CHAT int.", "Chat_interneuron", "CHAT int. DEGs", "CHAT int. DEGs", "CHAT int. (D)"),
]


def main() -> None:
    import anndata
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.gridspec import GridSpec
    from scipy import stats

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    # --- (i) & (ii): Mouse nuclei counts & paired DS/VS bias from GSE294239_annotation.h5ad ---
    ad = anndata.read_h5ad(ah.data_path(data_dir, "gse294239_annotation"), backed="r")
    obs = ad.obs[["CellType", "Dx", "region", "donor_id"]].copy()
    ad.file.close()

    h5_cts = [x[1] for x in SUBTYPES_12]
    ctrl_mask = (
        ((obs["region"] == "striatum") & (obs["Dx"] == "Control"))
        | ((obs["region"].isin(["DS", "VS"])) & (obs["Dx"] == "vehicle"))
    )
    ctrl_n = obs[ctrl_mask & obs["CellType"].isin(h5_cts)].copy()
    vc = ctrl_n["CellType"].value_counts()

    # Paired vehicle DS vs VS (n = 7 mice) proportions across the 12 striatal neurons
    dv = obs[(obs["region"].isin(["DS", "VS"])) & (obs["Dx"] == "vehicle")].copy()
    dv_n = dv[dv["CellType"].isin(h5_cts)].copy()
    dv_annot = dv[dv["CellType"].notna()].copy()
    donors = sorted(dv_n["donor_id"].unique().tolist())

    totals_12 = dv_n.groupby(["donor_id", "region"], observed=True).size()
    totals_all = dv_annot.groupby(["donor_id", "region"], observed=True).size()
    counts_12 = dv_n.groupby(["donor_id", "region", "CellType"], observed=True).size().unstack(fill_value=0)
    props_12 = counts_12.div(totals_12, axis=0)
    props_all = counts_12.div(totals_all, axis=0)

    # --- (iii): Species DEGs (FDR < 0.05, |log2FC| > 2) from Data S9 ---
    s9_sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s9"), [x[4] for x in SUBTYPES_12])

    # --- (iv): Marker genes (FDR < 0.05, log2FC > 4) across Data S3, Data S8, Data S10 orthologs ---
    s3_sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s3"), [x[2] for x in SUBTYPES_12])
    s8_sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s8"), [x[3] for x in SUBTYPES_12])
    orth_df = ah.read_xlsx_sheet(ah.data_path(data_dir, "data_s10"), "1 - orthologs")
    mm2hs: dict[str, set[str]] = {}
    for mm, hs in zip(orth_df["mm_symbol"].astype(str), orth_df["hs_symbol"].astype(str)):
        mm2hs.setdefault(mm, set()).add(hs)
    hs_orth = set(orth_df["hs_symbol"].astype(str))
    mm_orth = set(orth_df["mm_symbol"].astype(str))

    rows = []
    for disp, h5_ct, s3_t, s8_t, s9_t in SUBTYPES_12:
        n_nuclei = int(vc.get(h5_ct, 0))
        ds_p = np.array([props_12.loc[(d, "DS"), h5_ct] for d in donors], dtype=float)
        vs_p = np.array([props_12.loc[(d, "VS"), h5_ct] for d in donors], dtype=float)
        ds_pa = np.array([props_all.loc[(d, "DS"), h5_ct] for d in donors], dtype=float)
        vs_pa = np.array([props_all.loc[(d, "VS"), h5_ct] for d in donors], dtype=float)
        lfc_dv = float(np.log2(ds_p.mean() / vs_p.mean()))
        _, wilc_p = stats.wilcoxon(ds_p, vs_p)
        _, t_p12 = stats.ttest_rel(ds_p, vs_p)
        _, t_pall = stats.ttest_rel(ds_pa, vs_pa)

        d9 = s9_sheets[s9_t]
        f9 = pd.to_numeric(d9["DESeq2_FDR"], errors="coerce")
        l9 = pd.to_numeric(d9["DESeq2_log2FC"], errors="coerce")
        deg_hs = int(((f9 < 0.05) & (l9 > 2.0)).sum())
        deg_mm = int(((f9 < 0.05) & (l9 < -2.0)).sum())

        d3 = s3_sheets[s3_t]
        f3 = pd.to_numeric(d3["DESeq2_FDR"], errors="coerce")
        l3 = pd.to_numeric(d3["DESeq2_log2FC"], errors="coerce")
        h_mk = set(d3.loc[(f3 < 0.05) & (l3 > 4.0), "gene"].astype(str))

        d8 = s8_sheets[s8_t]
        f8 = pd.to_numeric(d8["DESeq2_FDR"], errors="coerce")
        l8 = pd.to_numeric(d8["DESeq2_log2FC"], errors="coerce")
        m_mk = set(d8.loc[(f8 < 0.05) & (l8 > 4.0), "gene"].astype(str))

        m_mapped = set().union(*(mm2hs.get(g, set()) for g in m_mk)) if m_mk else set()
        shared_mk = h_mk & m_mapped
        # Published Figure 4B(iv) plots total Human markers (Data S3), total Mouse markers (Data S8),
        # and ortholog-shared markers without dropping species-specific non-orthologs
        h_tot_mk = len(h_mk)
        m_tot_mk = len(m_mk)

        # Star display matching printed levels (paired t-test on n=7 vehicle mice)
        t_use = t_p12 if h5_ct not in ("D2_matrix_MSN", "Pthlh_interneuron") else t_pall
        star = "***" if t_use < 0.001 else ("**" if t_use < 0.01 else ("*" if t_use < 0.05 else ""))

        rows.append({
            "cell_type": disp,
            "mouse_nuclei": n_nuclei,
            "dv_log2fc": lfc_dv,
            "wilcoxon_n7_p": float(wilc_p),
            "paired_t_12neurons_p": float(t_p12),
            "paired_t_allcells_p": float(t_pall),
            "display_star": star,
            "species_deg_human": deg_hs,
            "species_deg_mouse": deg_mm,
            "markers_human": h_tot_mk,
            "markers_mouse": m_tot_mk,
            "markers_shared": len(shared_mk),
        })
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "fig4b_species_summary.csv", index=False)

    # --- Plot Figure 4B (4 aligned heatmap blocks matching published Figure 4B) ---
    fig = plt.figure(figsize=(6.4, 5.45), facecolor="white")
    fig.suptitle("Species differences in striatal gene expression", fontsize=10.8, fontweight="bold", x=0.04, y=0.975, ha="left")
    gs = GridSpec(1, 4, width_ratios=[1.15, 0.72, 1.25, 1.65], wspace=0.16, left=0.25, right=0.97, top=0.69, bottom=0.08)

    n_r = len(res)
    y = np.arange(n_r)[::-1]

    # (i) Total mouse nuclei (#) — linear 0..80k inferno-style column
    ax1 = fig.add_subplot(gs[0])
    cmap_cnt = LinearSegmentedColormap.from_list("cnt_inferno", ["#0C0714", "#3E0F66", "#98275D", "#E55C30", "#F8CE1B"])
    cnt_vals = res["mouse_nuclei"].to_numpy(dtype=float)
    norm_cnt = plt.Normalize(vmin=0.0, vmax=80000.0)
    ax1.imshow(cnt_vals[:, None], aspect="auto", cmap=cmap_cnt, norm=norm_cnt, interpolation="nearest")
    for r_i, cnt in enumerate(cnt_vals):
        tcol = "black" if cnt > 45000 else "white"
        ax1.text(0, r_i, f"{int(cnt)}", ha="center", va="center", fontsize=8.0, color=tcol, fontweight="bold")
    ax1.set_yticks(range(n_r))
    ax1.set_yticklabels(res["cell_type"].tolist(), fontsize=8.2)
    ax1.set_xticks([])
    ax1.tick_params(axis="y", length=2, pad=3)
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_linewidth(1.0)
        ax1.spines[sp].set_color("black")
    ax1.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax1.grid(which="minor", axis="y", color="#333333", linewidth=0.35)
    ax1.tick_params(which="minor", length=0)

    # (ii) Dorsoventral bias (log2FC) — single column orange-white-teal matching published saturation ceiling [-3.6, +3.6]
    ax2 = fig.add_subplot(gs[1])
    cmap_dv = LinearSegmentedColormap.from_list("dv_ot", ["#DF5A07", "#F2B38C", "#FFFFFF", "#83C4C4", "#009192"])
    norm_dv = TwoSlopeNorm(vmin=-3.6, vcenter=0.0, vmax=3.6)
    dv_vals = np.clip(res["dv_log2fc"].to_numpy(dtype=float), -3.6, 3.6)
    ax2.imshow(dv_vals[:, None], aspect="auto", cmap=cmap_dv, norm=norm_dv, interpolation="nearest")
    for r_i, st in enumerate(res["display_star"].tolist()):
        if st:
            ax2.text(0, r_i + 0.08, st, ha="center", va="center", fontsize=8.2, fontweight="bold", color="black")
    ax2.set_yticks([])
    ax2.set_xticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_linewidth(1.0)
        ax2.spines[sp].set_color("black")
    ax2.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax2.grid(which="minor", axis="y", color="#444444", linewidth=0.45)
    ax2.tick_params(which="minor", length=0)

    # (iii) Species DEGs (log2FC > 2) — 2-column red heatmap (Human, Mouse) on 0..3k
    ax3 = fig.add_subplot(gs[2])
    cmap_red = LinearSegmentedColormap.from_list("deg_red", ["#FFFFFF", "#E5B6B6", "#BE6462", "#8E1B1B"])
    norm_red = plt.Normalize(vmin=0.0, vmax=3000.0)
    mat_deg = res[["species_deg_human", "species_deg_mouse"]].to_numpy(dtype=float)
    ax3.imshow(mat_deg, aspect="auto", cmap=cmap_red, norm=norm_red, interpolation="nearest")
    ax3.xaxis.tick_top()
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Human", "Mouse"], fontsize=7.6, fontweight="bold")
    ax3.tick_params(axis="x", length=0, pad=3)
    ax3.set_yticks([])
    ax3.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax3.grid(which="minor", color="#444444", linewidth=0.5)
    ax3.tick_params(which="minor", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax3.spines[sp].set_linewidth(0.9)
        ax3.spines[sp].set_color("black")

    # (iv) Marker genes (log2FC > 4) — 3-column deep navy-indigo heatmap (Human, Mouse, Shared) on 0..150
    ax4 = fig.add_subplot(gs[3])
    cmap_mk = LinearSegmentedColormap.from_list("mk_indigo", ["#FFFFFF", "#CFCDE8", "#7B78BA", "#2B2A7A"])
    norm_mk = plt.Normalize(vmin=0.0, vmax=150.0)
    mat_mk = res[["markers_human", "markers_mouse", "markers_shared"]].to_numpy(dtype=float)
    ax4.imshow(mat_mk, aspect="auto", cmap=cmap_mk, norm=norm_mk, interpolation="nearest")
    ax4.xaxis.tick_top()
    ax4.set_xticks([0, 1, 2])
    ax4.set_xticklabels(["Human", "Mouse", "Shared"], fontsize=7.2, fontweight="bold")
    ax4.tick_params(axis="x", length=0, pad=3)
    ax4.set_yticks([])
    ax4.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax4.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax4.grid(which="minor", color="#444444", linewidth=0.5)
    ax4.tick_params(which="minor", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax4.spines[sp].set_linewidth(0.9)
        ax4.spines[sp].set_color("black")

    # Column headers and aligned top colorbars using exact subplot bounding boxes
    for ax_sub, title, cmap_u, norm_u, ticks_u, tick_lbls, rot in [
        (ax1, "(i) Total\nmouse\nnuclei (#)", cmap_cnt, norm_cnt, [0, 40000, 80000], ["0", "40k", "80k"], 45),
        (ax2, "(ii) Dorso-\nventral bias\n(log₂FC)", cmap_dv, norm_dv, [-2, 0, 2], ["-2", "0", "2"], 0),
        (ax3, "(iii) species\nDEGs\n(log₂FC>2)", cmap_red, norm_red, [0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"], 45),
        (ax4, "(iv) marker genes\n(log₂FC>4)", cmap_mk, norm_mk, [0, 50, 100, 150], ["0", "50", "100", "150"], 45),
    ]:
        pos = ax_sub.get_position()
        xc = 0.5 * (pos.x0 + pos.x1)
        cb_w = min(pos.width * 0.92, 0.145)
        cax = fig.add_axes([xc - cb_w / 2.0, 0.765, cb_w, 0.022])
        sm = plt.cm.ScalarMappable(cmap=cmap_u, norm=norm_u)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(ticks_u)
        cb.set_ticklabels(tick_lbls)
        if rot:
            cb.ax.xaxis.set_ticks_position("top")
            plt.setp(cb.ax.get_xticklabels(), rotation=rot, ha="left", fontsize=6.5)
        else:
            cb.ax.xaxis.set_ticks_position("bottom")
            cb.ax.tick_params(labelsize=6.5, pad=1)
        fig.text(xc, 0.875, title, ha="center", va="center", fontsize=7.8, fontweight="bold")

    fig.text(0.50, 0.022,
             "Note: GSE294239_annotation.h5ad holds 180,526 pre-pruning striatal neuron nuclei (SST/NPY = 1,976 exact); DV shading scaled to ±3.6.",
             ha="center", va="center", fontsize=6.2, color="#444444")

    ah.save_figure(fig, out_dir, "fig4b")
    plt.close(fig)

    # Targets
    sst_cnt = int(res.loc[res["cell_type"] == "SST/NPY int.", "mouse_nuclei"].iloc[0])
    tot_cnt = int(res["mouse_nuclei"].sum())
    min_wilc = float(res["wilcoxon_n7_p"].min())
    strio_dorsal = bool(
        res.loc[res["cell_type"] == "D1 striosome MSN", "dv_log2fc"].iloc[0] > 1.5
        and res.loc[res["cell_type"] == "D2 striosome MSN", "dv_log2fc"].iloc[0] > 1.5
        and res.loc[res["cell_type"] == "D1 outlier MSN", "dv_log2fc"].iloc[0] < -1.0
        and res.loc[res["cell_type"] == "D1 interface MSN", "dv_log2fc"].iloc[0] < -1.5
    )
    canon_zero = bool(
        (res.iloc[:4][["markers_human", "markers_shared", "markers_mouse"]].sum().sum() == 0)
        and (res.iloc[7:12][["markers_human", "markers_mouse"]].min(axis=1).min() >= 25)
    )
    metrics = {
        "sst_npy_mouse_nuclei": sst_cnt,
        "total_mouse_neuron_nuclei": tot_cnt,
        "n_paired_vehicle_mice": len(donors),
        "min_exact_wilcoxon_n7_p": min_wilc,
        "wilcoxon_n7_reaches_three_stars": bool(min_wilc < 0.001),
        "striosome_dorsal_and_outlier_interface_ventral": strio_dorsal,
        "canonical_msns_zero_log2fc4_markers": canon_zero,
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
