#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 3G: Dorsal and ventral single-nucleus expression, percent expressing, Pt-NAc significance, and ventromedial gradient outlines of eight feeding and reward peptide receptors across human MSN subtypes (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah
import _rds_reader as rds


GENES_3G = ["GLP2R", "GHSR", "HCRTR2", "NPFFR1", "GIPR", "CALCR", "TRHR", "NPY2R"]

# (display_label, rds_celltype, data_s7_tab_or_None, is_matrix)
DORSAL_ROWS = [
    ("D1 matrix", "D1 matrix MSN", "D1 matrix MSN CPM0.1", True),
    ("D2 matrix", "D2 matrix MSN", "D2 matrix MSN CPM0.1", True),
    ("D1 strio", "D1 striosome MSN", "D1 striosome MSN", False),
    ("D2 strio", "D2 striosome MSN", "D2 striosome MSN", False),
    ("D1 outlier", "D1 outlier MSN", "D1 outlier MSN", False),
    ("D2 outlier", "D2 outlier MSN", "D2 outlier MSN", False),
]

VENTRAL_ROWS = DORSAL_ROWS + [
    ("D1-$TAFA1$", "D1-TAFA1 MSN", None, False),
    ("D2-$TAFA1$", "D2-TAFA1 MSN", None, False),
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


def _stars_from_fdr(lfc: float, fdr: float) -> str:
    if lfc >= 0 or fdr >= 0.05:
        return ""
    if fdr < 1e-3:
        return "***"
    if fdr < 1e-2:
        return "**"
    return "*"


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    # 1. Load Atlas_MSN.rds (counts + metadata)
    msn_path = data_dir / "Atlas_MSN.rds"
    if not msn_path.exists():
        raise FileNotFoundError(f"Required human MSN input missing: {msn_path}")
    obj = rds.read_seurat_v5_rds(msn_path, layers=("counts",), reductions=(), load_meta=True)
    meta = obj["meta"].loc[obj["cells"]].copy()
    counts_csc = obj["layers"]["counts"]  # (features x cells)
    feat_to_idx = {g: i for i, g in enumerate(obj["features"])}

    celltype_arr = meta["Celltype"].astype(str).to_numpy()
    region_arr = meta["region"].astype(str).to_numpy()
    cell_totals = np.asarray(counts_csc.sum(axis=0)).ravel().astype(np.float64)

    gene_idx = [feat_to_idx[g] for g in GENES_3G]
    sub_csr = counts_csc[gene_idx, :].tocsr()  # (8 x 218,761)

    dorsal_mask = np.isin(region_arr, ["Putamen", "Caudate"])
    ventral_mask = region_arr == "NAc"

    def _compute_grid(rows_spec, reg_mask):
        n_r = len(rows_spec)
        n_g = len(GENES_3G)
        lc_mat = np.zeros((n_r, n_g), dtype=np.float64)
        pct_mat = np.zeros((n_r, n_g), dtype=np.float64)
        n_cells_r = np.zeros(n_r, dtype=np.int64)
        for i, (_, rds_ct, _, _) in enumerate(rows_spec):
            idx_c = np.flatnonzero(reg_mask & (celltype_arr == rds_ct))
            n_cells_r[i] = int(len(idx_c))
            if len(idx_c) == 0:
                lc_mat[i, :] = np.nan
                pct_mat[i, :] = np.nan
                continue
            tot_u = float(cell_totals[idx_c].sum())
            sl = sub_csr[:, idx_c]
            gsums = np.asarray(sl.sum(axis=1)).ravel().astype(np.float64)
            lc_mat[i, :] = np.log2((gsums / tot_u) * 1e6 + 1.0)
            pct_mat[i, :] = 100.0 * (np.diff(sl.indptr) / float(len(idx_c)))
        return lc_mat, pct_mat, n_cells_r

    dorsal_lc, dorsal_pct, dorsal_n = _compute_grid(DORSAL_ROWS, dorsal_mask)
    ventral_lc, ventral_pct, ventral_n = _compute_grid(VENTRAL_ROWS, ventral_mask)

    # 2. Load Data S7 (stars + backwards-compatible table metrics) and Data S6 (6 ventromedial rings)
    s7_tabs = [
        "D1 matrix MSN CPM0.1", "D2 matrix MSN CPM0.1",
        "D1 striosome MSN", "D2 striosome MSN",
        "D1 outlier MSN", "D2 outlier MSN",
    ]
    s7_sheets = _read_xlsx_sheets_openpyxl(data_dir / "1-s2.0-S0092867426009335-mmc8.xlsx", s7_tabs)
    s6_sheets = _read_xlsx_sheets_openpyxl(data_dir / "1-s2.0-S0092867426009335-mmc7.xlsx", ["4", "5"])

    s7_idx = {}
    for t, df in s7_sheets.items():
        d = df.copy()
        d["gene"] = d["gene"].astype(str)
        s7_idx[t] = d.drop_duplicates("gene").set_index("gene")

    vm_flags: dict[tuple[str, str], bool] = {}
    for st_lbl, s6_tab in [("D1 matrix", "4"), ("D2 matrix", "5")]:
        d6 = s6_sheets[s6_tab].copy()
        d6["gene"] = d6["gene"].astype(str)
        d6 = d6.drop_duplicates("gene").set_index("gene")
        for g in GENES_3G:
            if g in d6.index:
                est = float(d6.loc[g, "Estimate"])
                bonf = float(d6.loc[g, "Bonf"])
                vm_flags[(st_lbl, g)] = bool(est < -0.2 and bonf < 0.05)
            else:
                vm_flags[(st_lbl, g)] = False

    star_mat = [["" for _ in GENES_3G] for _ in VENTRAL_ROWS]
    vm_mat = [[False for _ in GENES_3G] for _ in VENTRAL_ROWS]
    n_matrix_sig = 0
    n_vm_outlined = 0
    for i, (lbl, _, tab, is_mat) in enumerate(VENTRAL_ROWS):
        if not is_mat or tab is None:
            continue
        d = s7_idx[tab]
        for j, g in enumerate(GENES_3G):
            if g in d.index:
                lfc = float(d.loc[g, "DESeq2_log2FC"])
                fdr = float(d.loc[g, "DESeq2_FDR"])
                st = _stars_from_fdr(lfc, fdr)
                vm = vm_flags.get((lbl, g), False)
                star_mat[i][j] = st
                vm_mat[i][j] = vm
                if st:
                    n_matrix_sig += 1
                if vm:
                    n_vm_outlined += 1

    # Save structured CSV covering all 112 dots (48 dorsal + 64 ventral)
    csv_rows = []
    for reg_name, rows_spec, lc_m, pct_m, n_c in [
        ("Dorsal", DORSAL_ROWS, dorsal_lc, dorsal_pct, dorsal_n),
        ("Ventral", VENTRAL_ROWS, ventral_lc, ventral_pct, ventral_n),
    ]:
        for i, (lbl, rds_ct, tab, is_mat) in enumerate(rows_spec):
            for j, g in enumerate(GENES_3G):
                csv_rows.append({
                    "region_group": reg_name,
                    "subtype": rds_ct,
                    "n_nuclei": int(n_c[i]),
                    "gene": g,
                    "pooled_log2_cpm_p1": round(float(lc_m[i, j]), 4),
                    "pct_expressing": round(float(pct_m[i, j]), 3),
                    "ventral_sig_stars": star_mat[i][j] if reg_name == "Ventral" else "",
                    "ventromedial_outlined": vm_mat[i][j] if reg_name == "Ventral" else False,
                })
    pd.DataFrame(csv_rows).to_csv(out_dir / "fig3g_peptide_receptors.csv", index=False)

    # =========================================================================
    # PLOT FULL FIGURE 3G matching fig3g-published.png (580 x 705)
    # =========================================================================
    cmap_lc = LinearSegmentedColormap.from_list(
        "logcpm_crimson",
        [(0.0, "#fff5f0"), (0.18, "#fcbba1"), (0.45, "#fb6a4a"), (0.75, "#de2d26"), (1.0, "#a50f15")],
    )
    norm_lc = Normalize(vmin=0.0, vmax=4.2)

    fig = plt.figure(figsize=(6.3, 7.2), facecolor="white")
    ax_d = fig.add_axes([0.27, 0.54, 0.45, 0.255])
    ax_v = fig.add_axes([0.27, 0.145, 0.45, 0.340])

    n_g = len(GENES_3G)

    def _dot_size(pct: float) -> float:
        # 0% -> 14, 5% -> 72, 10% -> 145, 15% -> 225 (matching fig3g-published.png scale)
        p = float(np.clip(pct, 0.0, 18.0))
        return 14.0 + 14.2 * p

    # Top panel: Dorsal (Putamen + Caudate, 6 rows)
    n_d = len(DORSAL_ROWS)
    for i in range(n_d):
        y = n_d - 1 - i
        for j in range(n_g):
            val = float(np.clip(dorsal_lc[i, j], 0.0, 4.2))
            pct = float(dorsal_pct[i, j])
            col = cmap_lc(norm_lc(val))
            ax_d.scatter([j], [y], s=_dot_size(pct), facecolor=col, edgecolor="none", zorder=3)

    ax_d.set_xlim(-0.6, n_g - 0.4)
    ax_d.set_ylim(-0.6, n_d - 0.4)
    ax_d.xaxis.tick_top()
    ax_d.set_xticks(range(n_g))
    ax_d.set_xticklabels(GENES_3G, rotation=90, fontsize=8.8, fontstyle="italic")
    ax_d.set_yticks(range(n_d))
    ax_d.set_yticklabels([lbl for lbl, _, _, _ in reversed(DORSAL_ROWS)], fontsize=8.6)
    ax_d.tick_params(axis="x", length=3, pad=3)
    ax_d.tick_params(axis="y", length=3, pad=3)
    ax_d.add_patch(Rectangle((-0.6, n_d - 2.5), n_g + 0.2, 2.1, facecolor="none", edgecolor="#008b8b", linewidth=2.3, clip_on=False, zorder=6))

    # Bottom panel: Ventral (NAc, all 8 MSN rows including D1-TAFA1 and D2-TAFA1)
    n_v = len(VENTRAL_ROWS)
    for i in range(n_v):
        y = n_v - 1 - i
        for j in range(n_g):
            val = float(np.clip(ventral_lc[i, j], 0.0, 4.2))
            pct = float(ventral_pct[i, j])
            col = cmap_lc(norm_lc(val))
            vm = vm_mat[i][j]
            ec = "#111111" if vm else "none"
            lw = 1.9 if vm else 0.0
            ax_v.scatter([j], [y], s=_dot_size(pct), facecolor=col, edgecolor=ec, linewidth=lw, zorder=4 if vm else 3)
            st = star_mat[i][j]
            if st:
                ax_v.text(j, y - 0.05, st, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111", zorder=5)

    ax_v.set_xlim(-0.6, n_g - 0.4)
    ax_v.set_ylim(-0.6, n_v - 0.4)
    ax_v.set_xticks([])
    ax_v.set_yticks(range(n_v))
    ax_v.set_yticklabels([lbl for lbl, _, _, _ in reversed(VENTRAL_ROWS)], fontsize=8.6)
    ax_v.tick_params(axis="y", length=3, pad=3)
    ax_v.add_patch(Rectangle((-0.6, n_v - 2.5), n_g + 0.2, 2.1, facecolor="none", edgecolor="#e67300", linewidth=2.3, clip_on=False, zorder=6))

    # Left region badges
    fig.text(
        0.068, 0.67, "Dorsal\n(Pt + Cd)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#008b8b", "edgecolor": "#005f5f", "linewidth": 0.8},
    )
    fig.text(
        0.068, 0.315, "Ventral\n(NAc)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#e67300", "edgecolor": "#a65100", "linewidth": 0.8},
    )

    # Top-left legends matching fig3g-published.png
    fig.text(0.145, 0.875, "*, **, ***: significance in\nPt–NAc comparison", ha="center", va="center", fontsize=7.4, color="#111111")
    ax_vm_leg = fig.add_axes([0.03, 0.795, 0.22, 0.05])
    ax_vm_leg.axis("off")
    ax_vm_leg.scatter([0.14], [0.5], s=115, facecolor="white", edgecolor="#111111", linewidth=1.9)
    ax_vm_leg.text(0.30, 0.5, ": ventromedial", ha="left", va="center", fontsize=7.8, color="#111111")
    ax_vm_leg.set_xlim(0, 1)
    ax_vm_leg.set_ylim(0, 1)

    # Right colorbar (LogCPM 0-4) and Percent Exp. (0, 5, 10, 15) legend
    cax = fig.add_axes([0.78, 0.52, 0.044, 0.23])
    sm = plt.cm.ScalarMappable(cmap=cmap_lc, norm=norm_lc)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks([0, 1, 2, 3, 4])
    cb.ax.tick_params(labelsize=7.8, length=2.5, pad=2)
    cax.set_title("LogCPM", fontsize=8.5, fontweight="bold", pad=7)

    ax_pct = fig.add_axes([0.76, 0.19, 0.20, 0.25])
    ax_pct.axis("off")
    ax_pct.text(0.05, 0.94, "Percent\nExp.", ha="left", va="top", fontsize=8.4, fontweight="bold", color="#111111")
    for k_idx, pv in enumerate([0, 5, 10, 15]):
        yp = 0.68 - k_idx * 0.20
        ax_pct.scatter([0.26], [yp], s=_dot_size(pv), facecolor="#111111", edgecolor="none")
        ax_pct.text(0.56, yp, str(pv), ha="left", va="center", fontsize=8.0, color="#111111")
    ax_pct.set_xlim(0, 1)
    ax_pct.set_ylim(0, 1)

    fig.text(0.025, 0.970, "G", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.text(0.092, 0.967, "Rare ventral enriched feeding and\nreward-related peptide receptors", fontsize=10.8, fontweight="bold", va="top", ha="left")
    fig.text(
        0.50, 0.015,
        "Colors: pooled 69-donor log₂(CPM + 1) from single-nucleus MSN atlas (Dorsal = Putamen + Caudate; Ventral = NAc). Dot size: single-nucleus Percent Exp.\n"
        "Asterisks: Data S7 paired Putamen–NAc DESeq2 FDR (CPM ≥ 0.1). Bold rings: Data S6 ventromedial gradient genes (Bonf < 0.05, Estimate < -0.2).",
        ha="center", va="bottom", fontsize=5.8, color="#444444",
    )

    ah.save_figure(fig, out_dir, "fig3g")
    plt.close(fig)

    # Metrics: preserve all v0.1.0 keys + add single-nucleus pooled/percent metrics
    d1m = s7_idx["D1 matrix MSN CPM0.1"]
    d2o_calcr_v_s7 = float(s7_idx["D2 outlier MSN"].loc["CALCR", "logCPM_Ventral_D2_outlier_MSN"])
    d1m_npffr1_v_s7 = float(d1m.loc["NPFFR1", "logCPM_Ventral_D1_matrix_MSN"])
    d1m_calcr_d_s7 = float(d1m.loc["CALCR", "logCPM_Dorsal_D1_matrix_MSN"])
    d1m_calcr_v_s7 = float(d1m.loc["CALCR", "logCPM_Ventral_D1_matrix_MSN"])
    d1m_calcr_lfc = float(d1m.loc["CALCR", "DESeq2_log2FC"])

    metrics = {
        # Preserved v0.1.0 keys
        "n_matrix_ventral_sig_receptors": int(n_matrix_sig),
        "n_ventromedial_outlined_cells": int(n_vm_outlined),
        "d2_outlier_calcr_ventral_logcpm": round(d2o_calcr_v_s7, 4),
        "d1_matrix_npffr1_ventral_logcpm": round(d1m_npffr1_v_s7, 4),
        "d1_matrix_gipr_dorsal_logcpm": round(float(dorsal_lc[0, GENES_3G.index("GIPR")]), 4),
        "d1_matrix_glp2r_dorsal_logcpm": round(float(dorsal_lc[0, GENES_3G.index("GLP2R")]), 4),
        "d1_matrix_calcr_dorsal_minus_ventral_logcpm": round(d1m_calcr_d_s7 - d1m_calcr_v_s7, 4),
        "d1_matrix_calcr_deseq2_lfc": round(d1m_calcr_lfc, 4),
        "n_present_6msn_dots": int(np.isfinite(dorsal_lc).sum() + np.isfinite(ventral_lc[: len(DORSAL_ROWS)]).sum()),
        "n_open_msn_subtypes_in_3g": len(DORSAL_ROWS),
        "n_open_ventral_msn_subtypes_in_data_s7": len(VENTRAL_ROWS),
        # New v0.2.0 complete single-nucleus keys
        "n_total_dots_plotted": int(np.isfinite(dorsal_lc).sum() + np.isfinite(ventral_lc).sum()),
        "d1_matrix_npffr1_ventral_pooled_log2cpm": round(float(ventral_lc[0, GENES_3G.index("NPFFR1")]), 4),
        "d1_matrix_npffr1_ventral_pct_expr": round(float(ventral_pct[0, GENES_3G.index("NPFFR1")]), 3),
        "d1_matrix_hcrtr2_ventral_pooled_log2cpm": round(float(ventral_lc[0, GENES_3G.index("HCRTR2")]), 4),
        "d1_matrix_hcrtr2_ventral_pct_expr": round(float(ventral_pct[0, GENES_3G.index("HCRTR2")]), 3),
        "d2_outlier_calcr_ventral_pooled_log2cpm": round(float(ventral_lc[5, GENES_3G.index("CALCR")]), 4),
        "d2_outlier_calcr_ventral_pct_expr": round(float(ventral_pct[5, GENES_3G.index("CALCR")]), 3),
        "d1_tafa1_npffr1_ventral_pooled_log2cpm": round(float(ventral_lc[6, GENES_3G.index("NPFFR1")]), 4),
        "d1_tafa1_npffr1_ventral_pct_expr": round(float(ventral_pct[6, GENES_3G.index("NPFFR1")]), 3),
        "d2_tafa1_calcr_ventral_pooled_log2cpm": round(float(ventral_lc[7, GENES_3G.index("CALCR")]), 4),
        "d2_tafa1_npffr1_ventral_pooled_log2cpm": round(float(ventral_lc[7, GENES_3G.index("NPFFR1")]), 4),
        "d2_tafa1_npffr1_ventral_pct_expr": round(float(ventral_pct[7, GENES_3G.index("NPFFR1")]), 3),
        "d2_tafa1_ventral_nuclei": int(ventral_n[7]),
        "d1_tafa1_ventral_nuclei": int(ventral_n[6]),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
