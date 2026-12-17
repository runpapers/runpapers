#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "seaborn>=0.13",
# ]
# ///
"""Reproduce Figure S7B, S7C, S7D (Allen snRNA-seq + MERFISH+ nuclear), and S7E."""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _track1_common as tc

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns


# Exact 9 SPN column order matching published Figure S7C (left to right)
S7C_SPN_ORDER = [
    "STR D1D2 Hybrid MSN",
    "STRd D2 StrioMat Hybrid MSN",
    "STRv D1 NUDAP MSN",
    "STRd D1 Matrix MSN",
    "STRd D1 Striosome MSN",
    "STRd D2 Matrix MSN",
    "STRd D2 Striosome MSN",
    "STRv D1 MSN",
    "STRv D2 MSN",
]

# Exact 53 SPN marker genes top-to-bottom from published Figure S7C
S7C_GENES = [
    "CACNG5", "TSHZ1", "GFRA1", "SEMA5B", "CPNE4", "SCN5A", "CRHR2", "FOXP2", "TRHDE", "SHROOM3",
    "GRIK1", "KCNIP1", "LOXHD1", "SVIL", "HS3ST4", "SULF2", "NRGN", "GRIK3", "CUX2", "TESPA1",
    "GRM1", "GLI3", "SYT2", "ADAM12", "CNR1", "DRD1", "NTRK3", "GALNT18", "KIRREL3", "SYT6",
    "TNFRSF8", "RELN", "LAMP5", "GPR88", "DRD2", "OPRD1", "CHRM3", "NOS1", "GPR6", "THSD4",
    "VGF", "BAIAP3", "WFS1", "CRYM", "HUNK", "PRLR", "PTK2B", "PDYN", "CBLN4", "PENK",
    "RGS6", "SLC24A4", "DIRAS3",
]
S7C_RED_GENES = {"GRIK1", "DRD1", "RELN", "DRD2", "PENK"}

S7D_GENES = ["DRD1", "DRD2", "PENK", "RELN", "GRIK1"]

# Exact 6 GP rows top-to-bottom matching published Figure S7E
S7E_GP_ORDER = [
    "GPin-BF Cholinergic GABA",
    "GPe-NDB-SI LHX6-LHX8-GBX1 GABA",
    "GPe SOX6-CTXND1 GABA",
    "GPe MEIS2-SOX6 GABA",
    "GPi Shell",
    "GPi Core",
]
# Exact 29 GP marker genes left-to-right from published Figure S7E
S7E_GENES = [
    "GFRA1", "FOXP2", "GRM1", "FRMPD1", "SYT2", "RGS6", "RELN", "CBLN1", "NOS1", "NPTX2",
    "CNR1", "SLC17A6", "SLIT2", "CUX2", "CACNG5", "NXPH1", "CHRNA2", "LYPD1", "SCN4B", "GRIK3",
    "INSYN2A", "BAIAP3", "ELFN1", "RAB3B", "CPNE9", "ECEL1", "SV2C", "OPRD1", "SLC5A7",
]
S7E_RED_GENES = {"GFRA1", "CBLN1", "CHRNA2", "RAB3B"}

STRIATAL_GSM = {"Putamen", "Caudate", "NAC_shell", "NAC_core"}


def load_hmba_spn_boxen_data(data_dir: Path, genes: list[str]) -> pd.DataFrame:
    """Stream HMBA human snRNA-seq log2(CPM+1) for SPN subclasses across the 5 S7D genes."""
    ann = tc.load_hmba_human_annotations(data_dir).set_index("cell_label")
    fp = data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad"
    rng = np.random.default_rng(0)
    target_subs = ["STR D1 SPN", "STR D2 SPN", "STR Eccentric SPN"]

    with h5py.File(fp, "r") as f:
        obs_ids = tc.read_h5_col(f["obs"], "cell_label")
        var_syms = tc.read_h5_col(f["var"], "gene_symbol")
        sym_to_idx = {}
        for i, s in enumerate(var_syms):
            if s not in sym_to_idx:
                sym_to_idx[s] = i
        col_indices = np.array([sym_to_idx[g] for g in genes], dtype=np.int64)
        lut = np.full(len(var_syms), -1, dtype=np.int32)
        lut[col_indices] = np.arange(len(genes), dtype=np.int32)

        subs = ann["Subclass"].reindex(obs_ids).to_numpy(dtype=object)
        grps = ann["Group"].reindex(obs_ids).to_numpy(dtype=object)
        # Deterministic subsample up to 15,000 cells per SPN track:
        # STR D1 SPN, STR D2 SPN, and STR D1D2 eSPN (the GRIK1+ eccentric SPN population in Figure S7D)
        sel_rows = []
        sel_subs = []
        for sc_name in target_subs:
            if sc_name == "STR Eccentric SPN":
                idx = np.where(grps == "STR D1D2 eSPN")[0]
            else:
                idx = np.where(subs == sc_name)[0]
            if len(idx) > 15000:
                idx = np.sort(rng.choice(idx, size=15000, replace=False))
            sel_rows.append(idx)
            sel_subs.append(np.full(len(idx), sc_name, dtype=object))
        all_rows = np.concatenate(sel_rows)
        all_subs = np.concatenate(sel_subs)
        order = np.argsort(all_rows)
        all_rows = all_rows[order]
        all_subs = all_subs[order]

        X_grp = f["X"]
        indptr = X_grp["indptr"][:]
        indices_ds = X_grp["indices"]
        data_ds = X_grp["data"]
        n_obs = len(obs_ids)

        # Stream contiguous 40,000-row blocks so peak RAM stays under ~2 GB
        row_to_out = {int(r): i for i, r in enumerate(all_rows)}
        mat = np.zeros((len(all_rows), len(genes)), dtype=np.float64)
        for b0 in range(0, n_obs, 40000):
            b1 = min(n_obs, b0 + 40000)
            i0 = int(np.searchsorted(all_rows, b0, side="left"))
            i1 = int(np.searchsorted(all_rows, b1, side="left"))
            if i0 == i1:
                continue
            r_blk = all_rows[i0:i1]
            p_min = int(indptr[r_blk[0]])
            p_max = int(indptr[r_blk[-1] + 1])
            idx_blk = indices_ds[p_min:p_max]
            dat_blk = data_ds[p_min:p_max]
            for orig_r in r_blk:
                a = int(indptr[orig_r]) - p_min
                b = int(indptr[orig_r + 1]) - p_min
                if a == b:
                    continue
                m = lut[idx_blk[a:b]]
                v = m >= 0
                if np.any(v):
                    cpm = np.expm1(dat_blk[a:b][v].astype(np.float64) * np.log(2.0))
                    mat[row_to_out[int(orig_r)], m[v]] = np.log1p(cpm / 100.0)

    df = pd.DataFrame(mat, columns=genes)
    df["Subclass"] = all_subs
    return df


def main() -> None:
    data_dir, out_dir = tc.get_dirs()
    rng = np.random.default_rng(0)

    all_genes = tc.load_merfish_gene_names(data_dir, "d4_ap19")
    s7c_valid = [g for g in S7C_GENES if g in all_genes]
    s7e_valid = [g for g in S7E_GENES if g in all_genes]
    needed_genes = sorted(set(s7c_valid) | set(s7e_valid) | set(S7D_GENES))
    need_idx = np.array([all_genes.index(g) for g in needed_genes], dtype=np.int64)
    gpos = {g: i for i, g in enumerate(needed_genes)}

    # =========================================================================
    # 1. Stream 6 MERFISH+ sections for S7B proportions, S7C/S7E means, and S7D nuclear boxen
    # =========================================================================
    spn_sec_all = []
    spn_sec_str = []
    spn_pooled_str_counts = pd.Series(0, index=tc.SPN_GROUPS, dtype=np.int64)
    spn_sums = np.zeros((len(S7C_SPN_ORDER), len(needed_genes)), dtype=np.float64)
    spn_cnts = np.zeros(len(S7C_SPN_ORDER), dtype=np.int64)
    gp_sums = np.zeros((len(S7E_GP_ORDER), len(needed_genes)), dtype=np.float64)
    gp_cnts = np.zeros(len(S7E_GP_ORDER), dtype=np.int64)

    mf_boxen_rows = []
    spn_g2i = {g: i for i, g in enumerate(S7C_SPN_ORDER)}
    gp_g2i = {g: i for i, g in enumerate(S7E_GP_ORDER)}
    d_sub_map = {
        "STR D1 MSN": "STR D1 SPN",
        "STR D2 MSN": "STR D2 SPN",
        "STR Hybrid MSN": "STR Eccentric SPN",
    }
    s7d_gidx = np.array([gpos[g] for g in S7D_GENES], dtype=np.int64)

    for s in tc.MERFISH_SAMPLES:
        sk = str(s["key"])
        fp = data_dir / str(s["filename"])
        with h5py.File(fp, "r") as f:
            grp = tc.read_h5_col(f["obs"], "Group")
            sub = tc.read_h5_col(f["obs"], "Subclass")
            gsm = tc.read_h5_col(f["obs"], "GlobalSpatialModule_annotation")
            X_ds = f["X"]
            n_obs = len(grp)

            # S7B proportions per section (all cells & striatal-restricted)
            m_spn_all = np.isin(grp, tc.SPN_GROUPS)
            vc_all = pd.Series(grp[m_spn_all]).value_counts(normalize=True).reindex(tc.SPN_GROUPS, fill_value=0.0) * 100.0
            spn_sec_all.append(vc_all)

            m_spn_str = m_spn_all & np.isin(gsm, list(STRIATAL_GSM))
            if np.any(m_spn_str):
                vc_str = pd.Series(grp[m_spn_str]).value_counts(normalize=True).reindex(tc.SPN_GROUPS, fill_value=0.0) * 100.0
                spn_sec_str.append(vc_str)
                spn_pooled_str_counts += pd.Series(grp[m_spn_str]).value_counts().reindex(tc.SPN_GROUPS, fill_value=0)

            # Chunked expression accumulation for SPNs and GP neurons
            for i0 in range(0, n_obs, 80000):
                i1 = min(n_obs, i0 + 80000)
                g_c = grp[i0:i1]
                m_need = np.isin(g_c, S7C_SPN_ORDER) | np.isin(g_c, S7E_GP_ORDER)
                if not np.any(m_need):
                    continue
                loc_i = np.where(m_need)[0]
                blk = X_ds[i0:i1][loc_i][:, need_idx].astype(np.float64)
                g_sel = g_c[loc_i]
                for gname, gi in spn_g2i.items():
                    mg = g_sel == gname
                    if np.any(mg):
                        spn_sums[gi] += blk[mg].sum(axis=0)
                        spn_cnts[gi] += int(mg.sum())
                if bool(s["posterior"]):
                    for gname, gi in gp_g2i.items():
                        mg = g_sel == gname
                        if np.any(mg):
                            gp_sums[gi] += blk[mg].sum(axis=0)
                            gp_cnts[gi] += int(mg.sum())

            # Subsample nuclear MERFISH+ cells for S7D boxen plots (2,500 per subclass per section)
            for pre_sub, fin_sub in d_sub_map.items():
                idx = np.where(sub == pre_sub)[0]
                if len(idx) > 2500:
                    idx = np.sort(rng.choice(idx, size=2500, replace=False))
                if len(idx) > 0:
                    vals = X_ds[idx][:, need_idx[s7d_gidx]].astype(np.float64)
                    sub_df = pd.DataFrame(vals, columns=S7D_GENES)
                    sub_df["Subclass"] = fin_sub
                    mf_boxen_rows.append(sub_df)

    # =========================================================================
    # 2. Panel S7B: Allen snRNA-seq vs MERFISH+ nuclear SPN proportions
    # =========================================================================
    ann = tc.load_hmba_human_annotations(data_dir)
    ann["Group_pre"] = ann["Group"].map(lambda x: tc.FINAL_TO_PREPRINT_GROUP.get(x, x))
    ann_spn = ann[ann["Group_pre"].isin(tc.SPN_GROUPS)]
    sn_by_donor = ann_spn.groupby("donor_label")["Group_pre"].value_counts(normalize=True).unstack(fill_value=0.0) * 100.0
    sn_by_donor = sn_by_donor.reindex(columns=tc.SPN_GROUPS, fill_value=0.0)
    # Pooled Allen HMBA SPN proportions match published Figure S7B y-axis (donor SEM for error bars)
    sn_mean = ann_spn["Group_pre"].value_counts(normalize=True).reindex(tc.SPN_GROUPS, fill_value=0.0) * 100.0
    sn_se = sn_by_donor.sem(axis=0)

    mf_str_df = pd.DataFrame(spn_sec_str)
    mf_str_mean = mf_str_df.mean(axis=0)
    mf_str_se = mf_str_df.sem(axis=0)
    mf_pooled_str = 100.0 * spn_pooled_str_counts / max(int(spn_pooled_str_counts.sum()), 1)
    mf_all_df = pd.DataFrame(spn_sec_all)
    mf_all_mean = mf_all_df.mean(axis=0)
    mf_all_se = mf_all_df.sem(axis=0)

    r_s7b_str_lin = float(stats.pearsonr(mf_str_mean.to_numpy(), sn_mean.to_numpy()).statistic)
    r_s7b_str_log = float(stats.pearsonr(np.log10(mf_str_mean.to_numpy()), np.log10(sn_mean.to_numpy())).statistic)
    r_s7b_pooled_str_lin = float(stats.pearsonr(mf_pooled_str.to_numpy(), sn_mean.to_numpy()).statistic)
    r_s7b_pooled_str_log = float(stats.pearsonr(np.log10(mf_pooled_str.to_numpy()), np.log10(sn_mean.to_numpy())).statistic)
    r_s7b_all_lin = float(stats.pearsonr(mf_all_mean.to_numpy(), sn_mean.to_numpy()).statistic)
    r_s7b_all_log = float(stats.pearsonr(np.log10(mf_all_mean.to_numpy()), np.log10(sn_mean.to_numpy())).statistic)

    # =========================================================================
    # 3. Panels S7C & S7E z-scored mean heatmaps
    # =========================================================================
    spn_mean_all = np.divide(spn_sums, np.maximum(spn_cnts[:, None], 1))
    s7c_cols = [gpos[g] for g in s7c_valid]
    spn_sub = spn_mean_all[:, s7c_cols].T  # (n_genes, 9)
    spn_z = (spn_sub - spn_sub.mean(axis=1, keepdims=True)) / np.maximum(spn_sub.std(axis=1, keepdims=True), 1e-8)

    gp_mean_all = np.divide(gp_sums, np.maximum(gp_cnts[:, None], 1))
    s7e_cols = [gpos[g] for g in s7e_valid]
    gp_sub = gp_mean_all[:, s7e_cols]  # (6, n_genes)
    gp_z = (gp_sub - gp_sub.mean(axis=0, keepdims=True)) / np.maximum(gp_sub.std(axis=0, keepdims=True), 1e-8)

    # =========================================================================
    # 4. Panel S7D boxen data (Allen snRNA-seq + MERFISH+ nuclear)
    # =========================================================================
    sn_box_df = load_hmba_spn_boxen_data(data_dir, S7D_GENES)
    mf_box_df = pd.concat(mf_boxen_rows, ignore_index=True)

    # =========================================================================
    # 5. Render composite 4-panel figure matching S7B, S7C, S7D (2 reproducible rows), S7E
    # =========================================================================
    fig = plt.figure(figsize=(17.0, 12.6), dpi=300, facecolor="white")

    # --- Panel S7B (top-left) ---
    ax_b = fig.add_axes([0.06, 0.57, 0.25, 0.35])
    for grp in tc.SPN_GROUPS:
        xv, xerr = float(mf_str_mean[grp]), float(mf_str_se[grp])
        yv, yerr = float(sn_mean[grp]), float(sn_se[grp])
        col = tc.CLUSTER_CMAP[grp]
        ax_b.errorbar(xv, yv, xerr=xerr, yerr=yerr, fmt="o", color=col, ecolor=col, mec="k", ms=7.0, lw=1.4, zorder=4)
    ax_b.plot([2.5, 45], [2.5, 45], "--", color="k", lw=1.3, zorder=2)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlim(2.5, 50)
    ax_b.set_ylim(1.2, 48)
    ax_b.set_xlabel("SPN subtype proportions:\nMERFISH+ (nuclear)", fontsize=10)
    ax_b.set_ylabel("SPN subtype proportions:\nAllen snRNA-seq", fontsize=10)
    ax_b.set_title(f"correlation: {r_s7b_str_lin:.2f}", loc="right", fontsize=11.5)
    ax_b.annotate(
        "STR D1D2 eSPN",
        xy=(float(mf_str_mean["STR D1D2 Hybrid MSN"]), float(sn_mean["STR D1D2 Hybrid MSN"])),
        xytext=(float(mf_str_mean["STR D1D2 Hybrid MSN"]) * 1.1, float(sn_mean["STR D1D2 Hybrid MSN"]) * 0.72),
        fontsize=9.5,
    )
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    fig.text(0.01, 0.96, "B", fontsize=17, fontweight="bold", va="top")

    # S7B Legend below ax_b
    ax_bl = fig.add_axes([0.03, 0.37, 0.30, 0.13])
    ax_bl.set_xlim(0, 10)
    ax_bl.set_ylim(0, 6.2)
    ax_bl.axis("off")
    ax_bl.text(0.0, 5.8, "SPN subtypes (group level)", fontsize=9.5, fontweight="semibold")
    for idx, grp in enumerate(tc.SPN_GROUPS):
        col_i = idx // 5
        row_i = idx % 5
        x0 = 0.0 if col_i == 0 else 5.2
        y0 = 4.6 - row_i * 0.95
        ax_bl.add_patch(patches.Rectangle((x0, y0 - 0.30), 0.55, 0.60, color=tc.CLUSTER_CMAP[grp]))
        ax_bl.text(x0 + 0.72, y0, tc.to_final_group(grp), va="center", ha="left", fontsize=7.8)

    # --- Panel S7C (center column: 53 genes x 9 SPNs) ---
    fig.text(0.355, 0.96, "C", fontsize=17, fontweight="bold", va="top")
    ax_ctop = fig.add_axes([0.41, 0.905, 0.175, 0.025])
    top_colors = [mpl.colors.to_rgb(tc.CLUSTER_CMAP[g]) for g in S7C_SPN_ORDER]
    ax_ctop.imshow([top_colors], aspect="auto")
    ax_ctop.axvline(0.5, color="k", lw=3.0)
    ax_ctop.axis("off")

    ax_c = fig.add_axes([0.41, 0.12, 0.175, 0.785])
    im_c = ax_c.imshow(spn_z, aspect="auto", cmap="bwr", vmin=-1.0, vmax=1.0, interpolation="nearest")
    for xsep in range(len(S7C_SPN_ORDER) - 1):
        ax_c.axvline(xsep + 0.5, color="k", lw=3.0 if xsep == 0 else 0.7)
    ax_c.set_xticks([])
    ax_c.set_yticks(np.arange(len(s7c_valid)))
    ax_c.set_yticklabels(s7c_valid, fontsize=7.0, style="italic")
    for lbl_obj, gn in zip(ax_c.get_yticklabels(), s7c_valid):
        if gn in S7C_RED_GENES:
            lbl_obj.set_color("red")
            lbl_obj.set_fontweight("bold")
    for spine in ax_c.spines.values():
        spine.set_visible(False)

    ax_ccb = fig.add_axes([0.43, 0.06, 0.135, 0.018])
    cb_c = fig.colorbar(im_c, cax=ax_ccb, orientation="horizontal")
    cb_c.set_ticks([-1.0, 0.0, 1.0])
    cb_c.set_label("log1p z-score", fontsize=9.5)

    # --- Panel S7D (top-right: Allen snRNA-seq + MERFISH+ nuclear boxen plots) ---
    fig.text(0.615, 0.96, "D", fontsize=17, fontweight="bold", va="top")
    fig.text(0.80, 0.955, "Marker gene expression across SPN subtypes", fontsize=12, ha="center", va="top")
    hue_order = ["STR D1 SPN", "STR D2 SPN", "STR Eccentric SPN"]
    box_pal = {"STR D1 SPN": "#2b7bba", "STR D2 SPN": "#e6842a", "STR Eccentric SPN": "#3a9a3a"}

    for row_i, (df_src, subtitle, y_bot) in enumerate([
        (sn_box_df, "Allen snRNA-seq", 0.71),
        (mf_box_df, "MERFISH+ (nuclear count)", 0.48),
    ]):
        melted = df_src.melt(id_vars="Subclass", value_vars=S7D_GENES, var_name="Gene", value_name="Expr")
        ax_d = fig.add_axes([0.65, y_bot, 0.33, 0.19])
        sns.boxenplot(
            data=melted,
            x="Gene",
            y="Expr",
            hue="Subclass",
            order=S7D_GENES,
            hue_order=hue_order,
            palette=box_pal,
            showfliers=False,
            linewidth=0.7,
            ax=ax_d,
        )
        ax_d.set_ylim(-0.2, 6.2)
        ax_d.set_yticks([0, 1, 2, 3, 4, 5, 6])
        ax_d.set_xlabel("")
        ax_d.set_ylabel("log1p (count)", fontsize=9.5)
        ax_d.set_xticklabels(S7D_GENES, fontsize=9.5, style="italic")
        ax_d.text(0.02, 0.94, subtitle, transform=ax_d.transAxes, fontsize=10, va="top", ha="left")
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)
        if row_i == 0:
            ax_d.get_legend().remove()
        else:
            ax_d.legend(
                title="SPN subtypes",
                loc="upper right",
                fontsize=7.5,
                title_fontsize=8.0,
                frameon=False,
            )

    fig.text(
        0.65,
        0.43,
        "Note: Bottom S7D row (somatic-dilated MERFISH+ counts) requires unreleased BIL raw spots.",
        fontsize=8.0,
        style="italic",
        color="#444444",
    )

    # --- Panel S7E (bottom-right: 6 GP subtypes x 29 genes) ---
    fig.text(0.615, 0.37, "E", fontsize=17, fontweight="bold", va="top")
    ax_el = fig.add_axes([0.72, 0.14, 0.018, 0.20])
    gp_cols_rgb = [[mpl.colors.to_rgb(tc.CLUSTER_CMAP[g])] for g in S7E_GP_ORDER]
    ax_el.imshow(gp_cols_rgb, aspect="auto")
    ax_el.set_yticks(np.arange(len(S7E_GP_ORDER)))
    ax_el.set_yticklabels([tc.to_short_group(g) for g in S7E_GP_ORDER], fontsize=8.5)
    ax_el.set_xticks([])
    for spine in ax_el.spines.values():
        spine.set_visible(False)

    ax_e = fig.add_axes([0.74, 0.14, 0.215, 0.20])
    im_e = ax_e.imshow(gp_z, aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5, interpolation="nearest")
    for rsep in range(len(S7E_GP_ORDER) - 1):
        ax_e.axhline(rsep + 0.5, color="k", lw=0.8)
    ax_e.set_yticks([])
    ax_e.set_xticks(np.arange(len(s7e_valid)))
    ax_e.set_xticklabels(s7e_valid, rotation=90, fontsize=7.5, style="italic")
    for lbl_obj, gn in zip(ax_e.get_xticklabels(), s7e_valid):
        if gn in S7E_RED_GENES:
            lbl_obj.set_color("red")
            lbl_obj.set_fontweight("bold")
    for spine in ax_e.spines.values():
        spine.set_visible(False)

    ax_ecb = fig.add_axes([0.962, 0.14, 0.011, 0.20])
    cb_e = fig.colorbar(im_e, cax=ax_ecb)
    cb_e.set_ticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    cb_e.set_label("log1p z-score", fontsize=9)
    cb_e.ax.tick_params(labelsize=8)

    tc.save_figure(out_dir, "figs7bcde", fig)

    metrics: dict[str, object] = {
        "s7b_striatal_linear_pearson_r": round(r_s7b_str_lin, 4),
        "s7b_striatal_log_pearson_r": round(r_s7b_str_log, 4),
        "s7b_pooled_striatal_linear_pearson_r": round(r_s7b_pooled_str_lin, 4),
        "s7b_pooled_striatal_log_pearson_r": round(r_s7b_pooled_str_log, 4),
        "s7b_allsection_linear_pearson_r": round(r_s7b_all_lin, 4),
        "s7b_allsection_log_pearson_r": round(r_s7b_all_log, 4),
        "s7c_n_genes": len(s7c_valid),
        "s7c_n_spn_subtypes": len(S7C_SPN_ORDER),
        "s7c_colorbar_range": [-1.0, 1.0],
        "s7d_reproduced_tracks": ["Allen snRNA-seq", "MERFISH+ (nuclear count)"],
        "s7d_omitted_track": "MERFISH+ (somatic count) - unreleased BIL raw spots",
        "s7d_snrna_grik1_eccentric_median": round(float(sn_box_df[sn_box_df["Subclass"] == "STR Eccentric SPN"]["GRIK1"].median()), 4),
        "s7d_snrna_grik1_d1_median": round(float(sn_box_df[sn_box_df["Subclass"] == "STR D1 SPN"]["GRIK1"].median()), 4),
        "s7d_snrna_grik1_d2_median": round(float(sn_box_df[sn_box_df["Subclass"] == "STR D2 SPN"]["GRIK1"].median()), 4),
        "s7d_merfish_grik1_eccentric_median": round(float(mf_box_df[mf_box_df["Subclass"] == "STR Eccentric SPN"]["GRIK1"].median()), 4),
        "s7d_merfish_drd1_d1_median": round(float(mf_box_df[mf_box_df["Subclass"] == "STR D1 SPN"]["DRD1"].median()), 4),
        "s7d_merfish_drd2_d2_median": round(float(mf_box_df[mf_box_df["Subclass"] == "STR D2 SPN"]["DRD2"].median()), 4),
        "s7e_n_genes": len(s7e_valid),
        "s7e_n_gp_subtypes": len(S7E_GP_ORDER),
        "s7e_colorbar_range": [-1.5, 1.5],
        "s7e_gfra1_gpi_core_z": round(float(gp_z[S7E_GP_ORDER.index("GPi Core"), s7e_valid.index("GFRA1")]), 4),
        "s7e_cbln1_gpi_shell_z": round(float(gp_z[S7E_GP_ORDER.index("GPi Shell"), s7e_valid.index("CBLN1")]), 4),
        "s7e_chrna2_gpe_sox6_z": round(float(gp_z[S7E_GP_ORDER.index("GPe SOX6-CTXND1 GABA"), s7e_valid.index("CHRNA2")]), 4),
        "s7e_rab3b_cn_lhx6_z": round(float(gp_z[S7E_GP_ORDER.index("GPe-NDB-SI LHX6-LHX8-GBX1 GABA"), s7e_valid.index("RAB3B")]), 4),
    }
    tc.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
