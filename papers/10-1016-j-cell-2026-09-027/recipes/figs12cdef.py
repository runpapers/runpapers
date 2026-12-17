#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "pandas>=2.2,<3",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure S12C, S12D, S12E, and S12F (SPN homolog marker heatmaps)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from _spatial_common import SPN_HOMOLOG_COLORS, read_h5_cat_or_str, read_h5_str, save_metrics

HUMAN_SPN_10 = [
    "OT ICj Granule",
    "STR D1D2 eSPN",
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D1 NUDAP eSPN",
    "STRv D2 SPN",
]

MOUSE_SPN_27 = [
    "0262 OT D3 Folh1 Gaba_1", "0263 OT D3 Folh1 Gaba_2", "0264 OT D3 Folh1 Gaba_3",
    "0265 STR D1 Gaba_1", "0266 STR D1 Gaba_2", "0267 STR D1 Gaba_3", "0268 STR D1 Gaba_4",
    "0269 STR D1 Gaba_5", "0270 STR D1 Gaba_6", "0271 STR D1 Gaba_7", "0272 STR D1 Gaba_8",
    "0274 STR D2 Gaba_1", "0275 STR D2 Gaba_2", "0276 STR D2 Gaba_3",
    "0277 STR D2 Gaba_4_A*", "0277 STR D2 Gaba_4_B*",
    "0278 STR D2 Gaba_5", "0279 STR D2 Gaba_6",
    "0281 STR D1 Sema5a Gaba_1", "0282 STR D1 Sema5a Gaba_2", "0283 STR D1 Sema5a Gaba_3", "0284 STR D1 Sema5a Gaba_4",
    "0285 STR-PAL Chst9 Gaba_1", "0286 STR-PAL Chst9 Gaba_2", "0287 STR-PAL Chst9 Gaba_3",
    "0288 STR-PAL Chst9 Gaba_4", "0289 STR-PAL Chst9 Gaba_5",
]

# Exact marker lists from published Figure S12C, S12D, S12E, S12F
PANEL_SPECS = [
    (
        "C",
        "STRd D1 Striosome SPN",
        "STRd D1 Striosome SPN",
        SPN_HOMOLOG_COLORS["STRd D1 Striosome SPN"],
        [
            "PDYN", "RELN", "TAC1", "PTPRQ", "ABO", "MCTP2", "TH", "EBF1", "SEMA3C", "MCOLN3",
            "SEMA5B", "SPATA22", "LOXHD1", "FKBP5", "BLM", "FAM163A", "ADGRD1", "OPN4", "SEMA3D",
            "LGR6", "ETV1", "SERPINI2", "SLCO5A1", "SEMA3E", "TRPC6", "GPC4", "THSD7B", "NNAT",
            "IL1RAPL2", "PDE4C", "COL24A1", "TMEM44", "RSPO3", "KIAA2012", "SLC7A2", "LZTS1",
            "BICC1", "COL4A2", "PENK",
        ],
    ),
    (
        "D",
        "STRd D1 Matrix SPN",
        "STRd D1 Matrix SPN",
        SPN_HOMOLOG_COLORS["STRd D1 Matrix SPN"],
        [
            "EBF1", "TAC1", "RELN", "DRD1", "GLI3", "SOX1-OT", "TRPC6", "ADAM12", "MEIS1", "EYA1",
            "FAM163A", "GREM2", "TSPAN2", "COCH", "EPB41L4A", "RGS9", "MCTP2", "TMEM44", "FRMPD1",
            "SEC14L5", "TMEM179", "ACOXL", "ATP2A3", "PROX1", "AGBL1", "SNTG2", "PLCH1", "MRAP2",
            "TSIX", "XIST", "PNN", "PDYN", "CRYM", "TRHDE", "SLC22A10", "PRLR", "SEMA5B", "KCNH5",
        ],
    ),
    (
        "E",
        "STRd D2 Striosome SPN",
        "STRd D2 Striosome SPN",
        SPN_HOMOLOG_COLORS["STRd D2 Striosome SPN"],
        [
            "DRD2", "GRIK3", "SEC16B", "ADORA2A", "PENK", "OPRD1", "GPR6", "LOXHD1", "OCA2",
            "RBM20", "KCNK2", "SLC38A11", "LGR6", "FKBP5", "SLC7A2", "GPC4", "M1AP", "FAT1",
            "CA12", "OPRM1", "LGR5", "CLMP", "PTPRQ", "THSD7B", "SPATA22", "ACOXL", "SLC22A10",
            "TNFRSF8", "ETV5", "SYT12", "RASGRP1", "RELN", "ATP10A", "CPB1", "SEMA3D", "ENPEP",
            "SLC22A25", "ARHGAP10", "CORO6", "TRPC6", "FGFR2", "SLC24A4", "NDST4", "PTH2R",
        ],
    ),
    (
        "F",
        "STRd D2 Matrix SPN",
        "STRd D2 Matrix SPN",
        SPN_HOMOLOG_COLORS["STRd D2 Matrix SPN"],
        [
            "DRD2", "ADORA2A", "PENK", "OPRD1", "GRIK3", "GPR6", "HS3ST4", "THSD4", "NOS1",
            "GPR88", "TESPA1", "CCDC39", "GLI3", "CNKSR3", "EYA1", "ADAM12", "SNTG2", "SMOC2",
            "DDO", "COCH", "KITLG", "ARHGAP10", "SPHKAP", "STRIT1", "YPEL1", "OTOF", "KCNAB1",
            "SH3RF2", "CALB1", "RMRP", "TMEM179", "SYT10", "ATP2A3", "NDST4", "COL26A1", "LOXHD1",
            "GRB14", "SLC24A4", "XIST", "PNN", "CALCRL", "THSD7B", "FAT1", "TSIX", "SDK2", "CRYM",
            "SLC22A10", "RBM20", "NNAT", "PCED1B", "OPRM1", "OCA2", "GDA",
        ],
    ),
]


def load_mgi_1to1(rpt_path: Path) -> dict[str, str]:
    df = pd.read_csv(rpt_path, sep="\t")
    mm = df[df["Common Organism Name"] == "mouse, laboratory"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    hs = df[df["Common Organism Name"] == "human"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    merged = hs.merge(mm, on="DB Class Key", suffixes=("_human", "_mouse"))
    merged = merged.drop_duplicates("Symbol_human").drop_duplicates("Symbol_mouse")
    return dict(zip(merged["Symbol_human"].values, merged["Symbol_mouse"].values))


def compute_csr_group_zmeans(
    h5_paths: list[Path],
    cell_to_group: dict[str, int],
    n_groups: int,
    gene_symbols: list[str],
    chunk_rows: int = 100_000,
) -> np.ndarray:
    n_genes = len(gene_symbols)
    sum_g = np.zeros((n_groups, n_genes), dtype=np.float64)
    cnt_g = np.zeros(n_groups, dtype=np.int64)
    sum_all = np.zeros(n_genes, dtype=np.float64)
    sumsq_all = np.zeros(n_genes, dtype=np.float64)
    n_tot = 0

    for h5_path in h5_paths:
        with h5py.File(h5_path, "r") as f:
            obs_cells = read_h5_str(f["obs"]["cell_label"])
            var_syms = read_h5_cat_or_str(f["var"], "gene_symbol")
            sym_to_col = {}
            for i, s in enumerate(var_syms):
                if s not in sym_to_col:
                    sym_to_col[s] = i
            col_lookup = np.full(len(var_syms), -1, dtype=np.int32)
            for j, g in enumerate(gene_symbols):
                if g in sym_to_col:
                    col_lookup[sym_to_col[g]] = j

            row_grp = np.array([cell_to_group.get(c, -1) for c in obs_cells], dtype=np.int32)
            valid = row_grp >= 0
            if not np.any(valid):
                continue
            n_tot += int(valid.sum())
            cnt_g += np.bincount(row_grp[valid], minlength=n_groups)

            grp = f["X"]
            indptr = grp["indptr"][:]
            n_rows = len(obs_cells)
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, n_rows)
                if not np.any(row_grp[r0:r1] >= 0):
                    continue
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                if p0 == p1:
                    continue
                idx = grp["indices"][p0:p1]
                mc = col_lookup[idx]
                keep_c = mc >= 0
                if not np.any(keep_c):
                    continue
                counts = np.diff(indptr[r0 : r1 + 1])
                rows_c = np.repeat(np.arange(r0, r1, dtype=np.int64), counts)
                rg = row_grp[rows_c]
                keep = keep_c & (rg >= 0)
                if not np.any(keep):
                    continue
                dat = grp["data"][p0:p1][keep].astype(np.float64)
                gc = mc[keep]
                rc = rg[keep]
                np.add.at(sum_g, (rc, gc), dat)
                np.add.at(sum_all, gc, dat)
                np.add.at(sumsq_all, gc, dat * dat)

    mean_all = sum_all / max(n_tot, 1)
    var_all = np.maximum((sumsq_all - n_tot * mean_all * mean_all) / max(n_tot - 1, 1), 0.0)
    std_all = np.sqrt(var_all)
    group_means = sum_g / np.where(cnt_g[:, None] > 0, cnt_g[:, None], 1.0)
    return np.where(std_all[None, :] > 1e-8, (group_means - mean_all[None, :]) / np.where(std_all[None, :] > 1e-8, std_all[None, :], 1.0), 0.0)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    hs_to_mm = load_mgi_1to1(data_dir / "HOM_MouseHumanSequence.rpt")

    # Gather union of all genes across S12C-F present in both HMBA Human and WMB Mouse 10Xv3
    with h5py.File(data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad", "r") as f:
        hs_vars = set(read_h5_cat_or_str(f["var"], "gene_symbol"))
    with h5py.File(data_dir / "WMB-10Xv3-STR-log2.h5ad", "r") as f:
        mm_vars = set(read_h5_cat_or_str(f["var"], "gene_symbol"))

    # Case-insensitive fallback if MGI lacks a lncRNA (e.g. XIST->Xist, TSIX->Tsix, RMRP->Rmrp)
    mm_lower_map = {g.lower(): g for g in mm_vars}
    def map_to_mouse(hg: str) -> str | None:
        m = hs_to_mm.get(hg)
        if m and m in mm_vars:
            return m
        cand = mm_lower_map.get(hg.lower())
        return cand

    union_hs = []
    for _, _, _, _, glist in PANEL_SPECS:
        for g in glist:
            if g in hs_vars and map_to_mouse(g) is not None and g not in union_hs:
                union_hs.append(g)
    union_mm = [map_to_mouse(g) for g in union_hs]

    # Human SPN 10-group cell map
    c2c = pd.read_csv(data_dir / "hmba_cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    c2t = pd.read_csv(
        data_dir / "hmba_cluster_to_cluster_annotation_membership.csv",
        usecols=["cluster_alias", "cluster_annotation_term_set_name", "cluster_annotation_term_name"],
    )
    cl_to_grp = (
        c2t[c2t["cluster_annotation_term_set_name"] == "Group"]
        .drop_duplicates("cluster_alias")
        .set_index("cluster_alias")["cluster_annotation_term_name"]
    )
    c2c["Group"] = c2c["cluster_alias"].map(cl_to_grp)
    c2c_spn = c2c[c2c["Group"].isin(HUMAN_SPN_10)].copy()
    hs_id_map = {g: i for i, g in enumerate(HUMAN_SPN_10)}
    hs_cell_map = dict(zip(c2c_spn["cell_label"].values, [hs_id_map[g] for g in c2c_spn["Group"].values]))

    # Mouse SPN 27-supertype cell map (splitting 0277 into A*/B*)
    wmb_mem = pd.read_csv(data_dir / "wmb_cluster_to_cluster_annotation_membership.csv")
    wmb_piv = wmb_mem.pivot_table(
        index="cluster_alias",
        columns="cluster_annotation_term_set_name",
        values="cluster_annotation_term_name",
        aggfunc="first",
    )
    meta10x = pd.read_csv(
        data_dir / "wmb_10xv3_cell_metadata.csv",
        usecols=["cell_label", "cluster_alias", "feature_matrix_label"],
    )
    meta10x = meta10x[meta10x["feature_matrix_label"].isin(["WMB-10Xv3-STR", "WMB-10Xv3-PAL"])].copy()
    meta10x = meta10x.merge(wmb_piv[["supertype", "cluster"]], left_on="cluster_alias", right_index=True, how="left")
    st = meta10x["supertype"].astype(str).copy()
    cl = meta10x["cluster"].astype(str)
    is_277 = st == "0277 STR D2 Gaba_4"
    st.loc[is_277 & (cl.str.startswith("0979") | cl.str.startswith("0980"))] = "0277 STR D2 Gaba_4_A*"
    st.loc[is_277 & (cl.str.startswith("0981") | cl.str.startswith("0982"))] = "0277 STR D2 Gaba_4_B*"
    meta10x["supertype"] = st
    meta_spn = meta10x[meta10x["supertype"].isin(MOUSE_SPN_27)].copy()
    mm_id_map = {s: i for i, s in enumerate(MOUSE_SPN_27)}
    mm_cell_map = dict(zip(meta_spn["cell_label"].values, [mm_id_map[s] for s in meta_spn["supertype"].values]))

    hs_z = pd.DataFrame(
        compute_csr_group_zmeans([data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad"], hs_cell_map, len(HUMAN_SPN_10), union_hs),
        index=HUMAN_SPN_10,
        columns=union_hs,
    )
    mm_z = pd.DataFrame(
        compute_csr_group_zmeans(
            [data_dir / "WMB-10Xv3-STR-log2.h5ad", data_dir / "WMB-10Xv3-PAL-log2.h5ad"],
            mm_cell_map,
            len(MOUSE_SPN_27),
            union_mm,
        ),
        index=MOUSE_SPN_27,
        columns=union_hs,  # aligned by human ortholog symbol
    )

    fig = plt.figure(figsize=(21.0, 12.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.44, figure=fig)

    panel_metrics = {}
    for idx_p, (letter, hs_raw, hs_disp, badge_col, raw_genes) in enumerate(PANEL_SPECS):
        ax = fig.add_subplot(gs[idx_p // 2, idx_p % 2])
        genes_ok = [g for g in raw_genes if g in union_hs]
        hs_vec = hs_z.loc[hs_raw, genes_ok].sort_values(ascending=False)
        genes_ord = hs_vec.index.tolist()
        mm_sub = mm_z.loc[MOUSE_SPN_27, genes_ord].copy()

        corrs = {}
        for st_name in MOUSE_SPN_27:
            corrs[st_name] = float(np.corrcoef(mm_sub.loc[st_name].values, hs_vec.values)[0, 1])
        mm_sub.insert(0, "Correlation", pd.Series(corrs))
        mm_sub = mm_sub.sort_values("Correlation", ascending=False)

        hs_row = pd.Series([1.0] + hs_vec.tolist(), index=mm_sub.columns, name=hs_disp)
        sep_row = pd.Series([0.0] * len(mm_sub.columns), index=mm_sub.columns, name="Separator Line")
        mat_df = pd.concat([hs_row.to_frame().T, sep_row.to_frame().T, mm_sub])

        im = ax.imshow(mat_df.values.astype(np.float64), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto", interpolation="nearest")
        for x_e in np.arange(-0.5, mat_df.shape[1], 1.0):
            ax.axvline(x_e, color="white", linewidth=0.5)
        for y_e in np.arange(-0.5, mat_df.shape[0], 1.0):
            ax.axhline(y_e, color="white", linewidth=0.5)

        ax.set_xticks(np.arange(mat_df.shape[1]))
        ax.set_xticklabels(mat_df.columns, rotation=90, fontsize=5.8)
        ax.get_xticklabels()[0].set_color("#cc0000")
        ax.get_xticklabels()[0].set_fontweight("bold")

        ax.set_yticks(np.arange(mat_df.shape[0]))
        ax.set_yticklabels(mat_df.index, fontsize=6.0)
        # Highlight row 0 label with species-homolog color box
        yl0 = ax.get_yticklabels()[0]
        yl0.set_fontweight("bold")
        yl0.set_bbox({"facecolor": badge_col, "alpha": 0.45, "edgecolor": "none", "pad": 1.2})

        ax.text(-0.24, 1.18, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

        # Horizontal colorbar above each heatmap matching S12C-F, with title cleanly above colorbar
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", location="top", fraction=0.04, pad=0.05, shrink=0.38)
        cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=6.5)
        cb.ax.set_title(f"{hs_disp} — conserved markers in mouse SPNs", fontsize=9.5, fontweight="bold", pad=16)

        top5 = [(str(k), round(float(v), 4)) for k, v in mm_sub["Correlation"].head(5).items()]
        panel_metrics[letter] = {
            "human_group": hs_disp,
            "n_markers_matched": len(genes_ord),
            "n_markers_printed": len(raw_genes),
            "top5_mouse_supertypes": top5,
            "top1_mouse_supertype": top5[0][0],
            "top1_r": top5[0][1],
            "top2_mouse_supertype": top5[1][0],
            "top2_r": top5[1][1],
        }

    fig.savefig(out_dir / "figs12cdef.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_metrics(
        out_dir,
        {
            "recipe": "figs12cdef",
            "n_human_spn_cells": int(len(c2c_spn)),
            "n_mouse_spn_cells": int(len(meta_spn)),
            "panels": panel_metrics,
        },
    )


if __name__ == "__main__":
    main()
