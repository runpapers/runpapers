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
"""Reproduce Figure 1E: Top-50 marker gene expression across human donor metadata (Age, PMI, Sex, and brain bank Source) for seven rare striatal neuronal subtypes (Linville et al., Cell 2026)."""

from __future__ import annotations

import gc
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah
import _rds_reader as rds


# (short_header, rds_celltype, data_s3_tab, data_s4_sheet_or_None, circle_color, printed_bottom_4)
RARE7_SPECS = [
    ("D1 outlier", "D1 outlier MSN", "D1 outlier MSN DEGs", "D1.outlier.MSN", "#52a367", ["CNTN5", "FOXP2", "LUZP2", "SLC35F1"]),
    ("D2 outlier", "D2 outlier MSN", "D2 outlier MSN DEGs", "D2.outlier.MSN", "#e390b8", ["SEMA6D", "CNTN5", "GRIK1", "KCNT2"]),
    ("D1 interface", "D1 interface MSN", "D1 interface MSN DEGs", None, "#4e84c4", ["FOXP2", "LUZP2", "ZNF804B", "PCDH11Y"]),
    ("D1/3\ngranular Int", "D1/3 granular interneuron", "D1.3 granular int. DEGs", None, "#df5745", ["PCDH15", "NELL1", "PDE1A", "ARHGAP6"]),
    ("CHAT Int", "CHAT interneuron", "CHAT int. DEGs", None, "#f0d43a", ["NEAT1", "CLSTN2", "TRPC3", "LHFPL6"]),
    ("CHAT-$NGFR$", "CHAT-NGFR", "CHAT-NGFR DEGs", None, "#e69f24", ["KCNC2", "SPHKAP", "NCALD", "CD36"]),
    ("Exc-\n$SLC17A6$\n/$TCF7L2$", "Exc-SLC17A6/TCF7L2", "Exc-SLC17A6.TCF7L2 DEGs", None, "#9b6fb0", ["SDK1", "NR2F2-AS1", "CA10", "PDZRN4"]),
]

CLONE_RE = re.compile(r"^(AC|AL|AP|AF)\d+", re.IGNORECASE)
SEX_ROWS = [("Male", "M"), ("Female", "F")]
SOURCE_ROWS = ["Nova", "NNTC", "NBB", "Mayo", "Douglas"]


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


def _run_pydeseq2_continuous(
    counts_df: "pd.DataFrame",
    meta_df: "pd.DataFrame",
    var_col: str,
    n_cpus: int,
) -> dict[str, float]:
    """Run pydeseq2 Wald test for continuous var_col adjusted for CNR1_CRYM (per FindAgePMIGenes.R)."""
    import numpy as np
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    if len(counts_df) < 6 or float(meta_df[var_col].std()) < 1e-6:
        return {}
    use_cc = bool(np.isfinite(meta_df["CNR1_CRYM"].std()) and float(meta_df["CNR1_CRYM"].std()) > 1e-6)
    design_str = f"~ {var_col} + CNR1_CRYM" if use_cc else f"~ {var_col}"

    try:
        dds = DeseqDataSet(
            counts=counts_df,
            metadata=meta_df,
            design=design_str,
            size_factors_fit_type="poscounts",
            n_cpus=n_cpus,
            quiet=True,
        )
        dds.deseq2()
        cols = list(dds.obsm["design_matrix"].columns)
        assert var_col in cols, f"{var_col} missing from design_matrix columns {cols}"
        contrast_vec = np.zeros(len(cols), dtype=np.float64)
        contrast_vec[cols.index(var_col)] = 1.0
        ds = DeseqStats(
            dds,
            contrast=contrast_vec,
            alpha=0.1,
            cooks_filter=True,
            independent_filter=True,
            n_cpus=n_cpus,
            quiet=True,
        )
        ds.summary()
        res = ds.results_df
    except Exception:
        return {}

    signed_mlog10: dict[str, float] = {}
    for g, row in res.iterrows():
        padj = row["padj"]
        lfc = row["log2FoldChange"]
        if np.isfinite(padj) and np.isfinite(lfc) and padj > 0:
            val = float(np.sign(lfc) * (-np.log10(max(float(padj), 1e-300))))
            signed_mlog10[str(g)] = 0.0 if abs(val) < 1e-12 else val
    return signed_mlog10


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Circle, Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()
    n_cpus = min(8, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))))

    # 1. Load Data S3 (top-50 marker selection) and Data S4 (D1/D2 outlier aging cross-check)
    s3_tabs = [t for _, _, t, _, _, _ in RARE7_SPECS]
    s3_sheets = _read_xlsx_sheets_openpyxl(data_dir / "1-s2.0-S0092867426009335-mmc4.xlsx", s3_tabs)
    s4_sheets = _read_xlsx_sheets_openpyxl(
        data_dir / "1-s2.0-S0092867426009335-mmc5.xlsx",
        ["D1.outlier.MSN", "D2.outlier.MSN"],
    )

    # 2. Load canonical Atlas_allcells.rds
    obj = rds.read_seurat_v5_rds(data_dir / "Atlas_allcells.rds", layers=("counts",), reductions=(), load_meta=True)
    meta = obj["meta"].loc[obj["cells"]].copy()
    counts_csc = obj["layers"]["counts"]  # (n_features x n_cells)
    features = np.array(obj["features"], dtype=str)
    feat_to_idx = {g: i for i, g in enumerate(features)}

    celltype_arr = meta["Celltype"].astype(str).to_numpy()
    donor_arr = meta["donor_id"].astype(str).to_numpy()
    sex_arr = meta["Sex"].astype(str).to_numpy()
    source_arr = meta["source"].astype(str).to_numpy()
    age_arr = pd.to_numeric(meta["Age"], errors="coerce").to_numpy(dtype=np.float64)
    pmi_arr = pd.to_numeric(meta["PMI"], errors="coerce").to_numpy(dtype=np.float64)
    cell_totals = np.asarray(counts_csc.sum(axis=0)).ravel().astype(np.float64)

    cnr1_idx = feat_to_idx["CNR1"]
    crym_idx = feat_to_idx["CRYM"]

    # 3. Extract all 7 blocks' pseudobulks + Sex/Source pooled log2(CPM+1) BEFORE freeing Atlas_allcells.rds
    prepped_blocks = []
    n_printed_28_present = 0

    for short_lbl, rds_ct, s3_tab, s4_sh, bcol, bottom4 in RARE7_SPECS:
        df_s3 = s3_sheets[s3_tab].copy()
        df_s3["gene"] = df_s3["gene"].astype(str)
        df_s3["fdr"] = pd.to_numeric(df_s3["DESeq2_FDR"], errors="coerce")
        df_s3["lfc"] = pd.to_numeric(df_s3["DESeq2_log2FC"], errors="coerce")
        df_s3["lcpm"] = pd.to_numeric(df_s3["logCPM_Yes"], errors="coerce")
        cand = df_s3[(df_s3["fdr"] < 0.05) & (~df_s3["gene"].str.match(CLONE_RE)) & (df_s3["gene"].isin(feat_to_idx))]
        top50 = cand.sort_values("lfc", ascending=False).head(50).sort_values("lcpm", ascending=False)
        genes50 = list(top50["gene"])
        g50_idx = [feat_to_idx[g] for g in genes50]
        n_printed_28_present += sum(1 for g in bottom4 if g in genes50)

        idx_ct = np.flatnonzero(celltype_arr == rds_ct)
        ct_csc = counts_csc[:, idx_ct]
        sub_50_csr = ct_csc[g50_idx, :].tocsr()
        tot_ct = cell_totals[idx_ct]
        sex_ct = sex_arr[idx_ct]
        src_ct = source_arr[idx_ct]
        don_ct = donor_arr[idx_ct]
        age_ct = age_arr[idx_ct]
        pmi_ct = pmi_arr[idx_ct]
        # Per-cell CNR1 - CRYM on subtype slice (avoids CSC->CSR conversion on 671k cells)
        cnr1_ct = np.asarray(ct_csc[cnr1_idx, :].todense()).ravel().astype(np.float64)
        crym_ct = np.asarray(ct_csc[crym_idx, :].todense()).ravel().astype(np.float64)
        scale10k_ct = np.where(tot_ct > 0, 10000.0 / tot_ct, 0.0)
        cc_ct = np.log1p(cnr1_ct * scale10k_ct) - np.log1p(crym_ct * scale10k_ct)

        # Bottom 7 rows: Sex (Male, Female) + Source (Nova, NNTC, NBB, Mayo, Douglas)
        bot_mat = np.full((7, 50), np.nan, dtype=np.float64)
        bot_counts = {}
        for r_i, (s_lbl, s_code) in enumerate(SEX_ROWS):
            m = sex_ct == s_code
            nc = int(m.sum())
            bot_counts[s_lbl] = nc
            if nc >= 1:
                gsum = np.asarray(sub_50_csr[:, m].sum(axis=1)).ravel().astype(np.float64)
                bot_mat[r_i, :] = np.log2((gsum / float(tot_ct[m].sum())) * 1e6 + 1.0)
        for r_j, src_name in enumerate(SOURCE_ROWS):
            m = src_ct == src_name
            nc = int(m.sum())
            bot_counts[src_name] = nc
            if nc >= 1:
                gsum = np.asarray(sub_50_csr[:, m].sum(axis=1)).ravel().astype(np.float64)
                bot_mat[2 + r_j, :] = np.log2((gsum / float(tot_ct[m].sum())) * 1e6 + 1.0)

        # Build donor-pseudobulk matrix for Age/PMI regression (all expressed genes >= 10 total counts,
        # without pre-cutting at CPM >= 1 so DESeq2 independent filtering mirrors FindAgePMIGenes.R)
        uniq_d = sorted(set(don_ct))
        ct_all_sums = np.asarray(ct_csc.sum(axis=1)).ravel().astype(np.float64)
        keep_g_mask = ct_all_sums >= 10.0
        keep_g_idx = np.flatnonzero(keep_g_mask)
        keep_g_names = features[keep_g_idx]
        ct_sub_csc = ct_csc[keep_g_idx, :]

        d_rows = []
        d_meta = []
        for d_id in uniq_d:
            md = don_ct == d_id
            if int(md.sum()) < 1:
                continue
            d_rows.append(np.asarray(ct_sub_csc[:, md].sum(axis=1)).ravel().astype(np.int32))
            d_meta.append({
                "donor_id": d_id,
                "n_cells": int(md.sum()),
                "Age_raw": float(age_ct[md][0]),
                "PMI_raw": float(pmi_ct[md][0]),
                "CNR1_CRYM": float(np.mean(cc_ct[md])),
            })
        pb_df = pd.DataFrame(d_rows, index=[m["donor_id"] for m in d_meta], columns=keep_g_names)
        # Drop 1-donor singleton noise; keep multi-donor expressed genes for DESeq2 independent filtering
        keep_cols = pb_df.gt(0).sum(axis=0) >= 2
        pb_df = pb_df.loc[:, keep_cols]
        md_df = pd.DataFrame(d_meta).set_index("donor_id")
        prepped_blocks.append({
            "short_lbl": short_lbl, "rds_ct": rds_ct, "s4_sh": s4_sh, "circle_color": bcol,
            "genes50": genes50, "bottom4": bottom4, "bot_mat": bot_mat, "bot_counts": bot_counts,
            "n_cells": int(len(idx_ct)), "n_donors": int(len(uniq_d)),
            "pb_df": pb_df, "md_df": md_df,
        })

    # Free the multi-GB Atlas_allcells.rds object BEFORE forking pydeseq2 workers!
    del obj, meta, counts_csc
    gc.collect()

    # 4. Run Age & PMI pydeseq2 models cleanly in low-RAM state
    block_results = []
    export_rows = []
    s4_corrs = {}

    for blk in prepped_blocks:
        pb_df = blk.pop("pb_df")
        md_df = blk.pop("md_df")
        genes50 = blk["genes50"]
        s4_sh = blk.pop("s4_sh")
        rds_ct = blk["rds_ct"]

        age_valid = md_df["Age_raw"].notna()
        age_map: dict[str, float] = {}
        pmi_map: dict[str, float] = {}
        if int(age_valid.sum()) >= 10:
            sub_pb = pb_df.loc[age_valid]
            sub_md = md_df.loc[age_valid].copy()
            sub_md["Age"] = (sub_md["Age_raw"] - sub_md["Age_raw"].mean()) / sub_md["Age_raw"].std()
            pmi_s = (sub_md["PMI_raw"] - sub_md["PMI_raw"].mean()) / sub_md["PMI_raw"].std()
            sub_md["PMI"] = pmi_s.fillna(0.0)
            age_map = _run_pydeseq2_continuous(sub_pb, sub_md, "Age", min(4, n_cpus))
            pmi_map = _run_pydeseq2_continuous(sub_pb, sub_md, "PMI", min(4, n_cpus))

        top_mat = np.full((2, 50), np.nan, dtype=np.float64)
        for j, g in enumerate(genes50):
            if g in age_map:
                top_mat[0, j] = age_map[g]
            if g in pmi_map:
                top_mat[1, j] = pmi_map[g]

        if s4_sh is not None:
            d4 = s4_sheets[s4_sh].copy()
            gcol = [c for c in d4.columns if str(c).lower() in ("gene", "unnamed: 0")][0]
            d4 = d4.rename(columns={gcol: "gene"}).set_index("gene")
            xs, ys = [], []
            for j, g in enumerate(genes50):
                if g in d4.index and np.isfinite(top_mat[0, j]):
                    p4 = pd.to_numeric(d4.loc[g, "padj"], errors="coerce")
                    l4 = pd.to_numeric(d4.loc[g, "log2FoldChange"], errors="coerce")
                    if np.isfinite(p4) and np.isfinite(l4) and p4 > 0:
                        xs.append(top_mat[0, j])
                        ys.append(float(np.sign(l4) * (-np.log10(max(float(p4), 1e-300)))))
            if len(xs) >= 5:
                s4_corrs[rds_ct] = round(float(np.corrcoef(xs, ys)[0, 1]), 4)

        blk["top_mat"] = top_mat
        block_results.append(blk)
        bot_mat = blk["bot_mat"]
        for j, g in enumerate(genes50):
            export_rows.append({
                "subtype": rds_ct, "rank_lcpm": j + 1, "gene": g,
                "age_signed_mlog10padj": round(float(top_mat[0, j]), 4) if np.isfinite(top_mat[0, j]) else np.nan,
                "pmi_signed_mlog10padj": round(float(top_mat[1, j]), 4) if np.isfinite(top_mat[1, j]) else np.nan,
                "Male_log2cpm": round(float(bot_mat[0, j]), 4) if np.isfinite(bot_mat[0, j]) else np.nan,
                "Female_log2cpm": round(float(bot_mat[1, j]), 4) if np.isfinite(bot_mat[1, j]) else np.nan,
                "Nova_log2cpm": round(float(bot_mat[2, j]), 4) if np.isfinite(bot_mat[2, j]) else np.nan,
                "NNTC_log2cpm": round(float(bot_mat[3, j]), 4) if np.isfinite(bot_mat[3, j]) else np.nan,
                "NBB_log2cpm": round(float(bot_mat[4, j]), 4) if np.isfinite(bot_mat[4, j]) else np.nan,
                "Mayo_log2cpm": round(float(bot_mat[5, j]), 4) if np.isfinite(bot_mat[5, j]) else np.nan,
                "Douglas_log2cpm": round(float(bot_mat[6, j]), 4) if np.isfinite(bot_mat[6, j]) else np.nan,
            })

    pd.DataFrame(export_rows).to_csv(out_dir / "fig1e_metadata_markers.csv", index=False)

    # =========================================================================
    # PLOT FIGURE 1E matching fig1e-published.png (862 x 487 ~ 1.77:1)
    # =========================================================================
    fig = plt.figure(figsize=(10.6, 5.95), facecolor="white")
    cmap_ap = LinearSegmentedColormap.from_list(
        "age_pmi_div",
        [(0.0, "#1d3b8b"), (0.25, "#7b68b8"), (0.50, "#fdf8c8"), (0.75, "#f18c4e"), (1.0, "#c51b1b")],
    )
    cmap_ap.set_bad("#c8c8c8")
    norm_ap = Normalize(vmin=-5.0, vmax=5.0)

    cmap_lc = LinearSegmentedColormap.from_list("lcpm_red", ["#ffffff", "#fcd8c7", "#f28e6b", "#e33925", "#cc0000"])
    cmap_lc.set_bad("#c8c8c8")
    norm_lc = Normalize(vmin=0.0, vmax=15.0)

    # Grid layout for 7 blocks
    x0 = 0.235
    total_w = 0.745
    gap = 0.008
    blk_w = (total_w - 6 * gap) / 7.0
    y_bot_start, y_bot_h = 0.20, 0.38
    y_top_start, y_top_h = 0.615, 0.115

    for b_i, blk in enumerate(block_results):
        bx = x0 + b_i * (blk_w + gap)
        # Top 2 rows (Age, PMI)
        ax_t = fig.add_axes([bx, y_top_start, blk_w, y_top_h])
        ax_t.imshow(np.clip(blk["top_mat"], -5.0, 5.0), aspect="auto", cmap=cmap_ap, norm=norm_ap, interpolation="nearest")
        ax_t.set_xticks([])
        if b_i == 0:
            ax_t.set_yticks([0, 1])
            ax_t.set_yticklabels(["Age", "PMI"], fontsize=9.0)
            ax_t.tick_params(axis="y", length=0, pad=5)
        else:
            ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_visible(False)
        ax_t.axhline(0.5, color="white", linewidth=1.2)

        # Colored circle + angled header above each block
        ax_hdr = fig.add_axes([bx, y_top_start + y_top_h + 0.008, blk_w, 0.175])
        ax_hdr.set_xlim(0, 1)
        ax_hdr.set_ylim(0, 1)
        ax_hdr.axis("off")
        ax_hdr.scatter([0.5], [0.22], s=210, facecolor=blk["circle_color"], edgecolor="#333333", linewidth=1.0, zorder=4)
        ax_hdr.text(0.42, 0.44, blk["short_lbl"], rotation=42, ha="left", va="bottom", fontsize=8.4, color="#111111", linespacing=0.95)

        # Bottom 7 rows (Male, Female, Nova, NNTC, NBB, Mayo, Douglas)
        ax_b = fig.add_axes([bx, y_bot_start, blk_w, y_bot_h])
        ax_b.imshow(np.clip(blk["bot_mat"], 0.0, 15.0), aspect="auto", cmap=cmap_lc, norm=norm_lc, interpolation="nearest")
        ax_b.axhline(1.5, color="white", linewidth=1.8)
        ax_b.set_xticks([])
        if b_i == 0:
            ax_b.set_yticks(range(7))
            ax_b.set_yticklabels(["Male", "Female", "Nova", "NNTC", "NBB", "Mayo", "Douglas"], fontsize=8.8)
            ax_b.tick_params(axis="y", length=0, pad=5)
        else:
            ax_b.set_yticks([])
        for sp in ax_b.spines.values():
            sp.set_visible(False)

        # Bottom 4 printed marker gene labels below leftmost columns
        ax_g = fig.add_axes([bx, 0.035, blk_w, 0.155])
        ax_g.set_xlim(0, 1)
        ax_g.set_ylim(0, 1)
        ax_g.axis("off")
        ax_g.plot([0.01, 0.10], [0.97, 0.97], color="#111111", linewidth=1.6)
        for g_k, gname in enumerate(blk["bottom4"]):
            ax_g.text(0.05 + g_k * 0.145, 0.90, gname, rotation=90, ha="center", va="top", fontsize=7.6, fontstyle="italic", color="#111111")

    # Left vertical brackets for Sex & Source
    ax_brk = fig.add_axes([0.115, y_bot_start, 0.055, y_bot_h])
    ax_brk.set_xlim(0, 1)
    ax_brk.set_ylim(0, 7)
    ax_brk.axis("off")
    ax_brk.plot([0.78, 0.78], [5.15, 6.85], color="#111111", linewidth=1.3)
    ax_brk.text(0.55, 6.0, "Sex", rotation=90, ha="center", va="center", fontsize=9.2)
    ax_brk.plot([0.78, 0.78], [0.15, 4.85], color="#111111", linewidth=1.3)
    ax_brk.text(0.55, 2.5, "Source", rotation=90, ha="center", va="center", fontsize=9.2)

    # Left-side colorbars: -log10(adj. p) horizontal + logCPM vertical with gray NA chip
    cax_ap = fig.add_axes([0.055, 0.650, 0.088, 0.045])
    sm_ap = plt.cm.ScalarMappable(cmap=cmap_ap, norm=norm_ap)
    sm_ap.set_array([])
    cb_ap = fig.colorbar(sm_ap, cax=cax_ap, orientation="horizontal")
    cb_ap.set_ticks([-5, 0, 5])
    cb_ap.ax.tick_params(labelsize=7.5, length=2, pad=2)
    cax_ap.set_title("-log₁₀(adj. p)", fontsize=8.6, pad=5)
    fig.text(0.043, 0.672, "↓", fontsize=11, fontweight="bold", ha="center", va="center")
    fig.text(0.155, 0.672, "↑", fontsize=11, fontweight="bold", ha="center", va="center")

    cax_lc = fig.add_axes([0.062, 0.275, 0.024, 0.215])
    sm_lc = plt.cm.ScalarMappable(cmap=cmap_lc, norm=norm_lc)
    sm_lc.set_array([])
    cb_lc = fig.colorbar(sm_lc, cax=cax_lc, orientation="vertical")
    cb_lc.set_ticks([0, 5, 10, 15])
    cb_lc.ax.yaxis.set_ticks_position("left")
    cb_lc.ax.tick_params(labelsize=7.6, length=2, pad=2)
    cax_lc.set_title("logCPM", fontsize=8.6, pad=6)
    ax_na = fig.add_axes([0.062, 0.245, 0.024, 0.024])
    ax_na.add_patch(Rectangle((0, 0), 1, 1, facecolor="#c8c8c8", edgecolor="#666666", linewidth=0.5))
    ax_na.axis("off")
    fig.text(0.056, 0.257, "NA", ha="right", va="center", fontsize=6.8, color="#444444")

    fig.text(0.015, 0.968, "E", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.052, 0.963, "Marker gene expression across human metadata", fontsize=11.5, fontweight="bold", va="top", ha="left")
    fig.text(
        0.52, 0.006,
        "Top 2 rows: donor-pseudobulk Age and PMI signed -log₁₀(adj. p) adjusted for CNR1-CRYM (gray: NA or filtered). "
        "Bottom 7 rows: pooled log₂(CPM + 1) across Sex and Source (gray: 0 nuclei).",
        ha="center", va="bottom", fontsize=5.8, color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig1e")
    plt.close(fig)

    # Metrics
    chat_ngfr_blk = block_results[5]
    exc_blk = block_results[6]
    d1_out_blk = block_results[0]
    d1_age_corr = float(s4_corrs.get("D1 outlier MSN", np.nan))
    d2_age_corr = float(s4_corrs.get("D2 outlier MSN", np.nan))
    metrics = {
        "n_rare_subtypes": len(block_results),
        "n_markers_per_subtype": 50,
        "n_printed_28_genes_in_top50": int(n_printed_28_present),
        "chat_ngfr_nbb_nuclei": int(chat_ngfr_blk["bot_counts"]["NBB"]),
        "exc_slc17a6_nbb_nuclei": int(exc_blk["bot_counts"]["NBB"]),
        "exc_slc17a6_mayo_nuclei": int(exc_blk["bot_counts"]["Mayo"]),
        "d1_outlier_n_donors": int(d1_out_blk["n_donors"]),
        "d1_outlier_cntn5_male_log2cpm": round(float(d1_out_blk["bot_mat"][0, d1_out_blk["genes50"].index("CNTN5")]), 4),
        "d1_outlier_cntn5_female_log2cpm": round(float(d1_out_blk["bot_mat"][1, d1_out_blk["genes50"].index("CNTN5")]), 4),
        "d1_outlier_age_corr_vs_data_s4": d1_age_corr,
        "d2_outlier_age_corr_vs_data_s4": d2_age_corr,
        "d1_outlier_age_corr_ge_0p95": bool(np.isfinite(d1_age_corr) and d1_age_corr >= 0.95),
        "d2_outlier_age_corr_ge_0p95": bool(np.isfinite(d2_age_corr) and d2_age_corr >= 0.95),
        "n_grey_na_source_rows": int(
            sum(1 for blk in block_results for src in SOURCE_ROWS if blk["bot_counts"][src] == 0)
        ),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
