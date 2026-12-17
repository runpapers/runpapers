#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py",
#   "matplotlib",
#   "numpy",
#   "pandas>=2.2,<3",
#   "pynrrd",
#   "scipy",
# ]
# ///
# MIT License
"""Clean-room reproduction of Figure S12A and S12B (Mouse CCFv3/MERFISH section + 60x163 Human-Mouse correlation matrix)."""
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
from matplotlib.patches import Patch, Rectangle
import nrrd
import numpy as np
import pandas as pd

from _spatial_common import read_h5_cat_or_str, read_h5_str, save_metrics

OUTLIER_SUPERTYPES = {
    "0014 L6 IT CTX Glut_2",
    "0045 L2/3 IT PIR-ENTl Glut_7",
    "0062 LA-BLA-BMA-PA Glut_3",
    "0118 L6 CT CTX Glut_5",
    "0136 DG Glut_1",
}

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

HUMAN_SPN_10 = {
    "OT ICj Granule", "STR D1D2 eSPN", "STRd D1 Matrix SPN", "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN", "STR D2 SMYD2-HTR7 SPN", "STRd D2 Striosome SPN",
    "STRv D1 SPN", "STRv D1 NUDAP eSPN", "STRv D2 SPN",
}


def load_mgi_1to1(rpt_path: Path) -> pd.DataFrame:
    df = pd.read_csv(rpt_path, sep="\t")
    mm = df[df["Common Organism Name"] == "mouse, laboratory"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    hs = df[df["Common Organism Name"] == "human"][["DB Class Key", "Symbol"]].drop_duplicates("DB Class Key")
    merged = hs.merge(mm, on="DB Class Key", suffixes=("_human", "_mouse"))
    merged = merged.drop_duplicates("Symbol_human").drop_duplicates("Symbol_mouse")
    return merged[["Symbol_human", "Symbol_mouse"]].reset_index(drop=True)


def split_0277_supertype(stype: pd.Series, cluster: pd.Series) -> pd.Series:
    out = stype.astype(str).copy()
    is_277 = out == "0277 STR D2 Gaba_4"
    cl_str = cluster.astype(str)
    is_a = is_277 & (cl_str.str.startswith("0979") | cl_str.str.startswith("0980"))
    is_b = is_277 & (cl_str.str.startswith("0981") | cl_str.str.startswith("0982"))
    out.loc[is_a] = "0277 STR D2 Gaba_4_A*"
    out.loc[is_b] = "0277 STR D2 Gaba_4_B*"
    return out


def compute_csr_group_means_zscored(
    h5_paths: list[Path],
    cell_to_group: dict[str, int],
    n_groups: int,
    gene_symbols_wanted: list[str],
    gene_col_name: str = "gene_symbol",
    chunk_rows: int = 100_000,
) -> np.ndarray:
    """Stream 1 or more CSR h5ad files -> compute per-gene global mean/std across matched cells -> per-group Z-scored means."""
    n_genes = len(gene_symbols_wanted)
    sum_g = np.zeros((n_groups, n_genes), dtype=np.float64)
    cnt_g = np.zeros(n_groups, dtype=np.int64)
    sum_all = np.zeros(n_genes, dtype=np.float64)
    sumsq_all = np.zeros(n_genes, dtype=np.float64)
    n_tot = 0

    for h5_path in h5_paths:
        with h5py.File(h5_path, "r") as f:
            obs_cells = read_h5_str(f["obs"]["cell_label"])
            var_syms = read_h5_cat_or_str(f["var"], gene_col_name) if gene_col_name in f["var"] else read_h5_str(f["var"]["_index"])
            sym_to_col = {}
            for i, s in enumerate(var_syms):
                if s not in sym_to_col:
                    sym_to_col[s] = i
            col_lookup = np.full(len(var_syms), -1, dtype=np.int32)
            for j, g in enumerate(gene_symbols_wanted):
                if g in sym_to_col:
                    col_lookup[sym_to_col[g]] = j

            row_grp = np.array([cell_to_group.get(c, -1) for c in obs_cells], dtype=np.int32)
            valid_rows = row_grp >= 0
            n_file_matched = int(valid_rows.sum())
            if n_file_matched == 0:
                continue
            n_tot += n_file_matched
            cnt_g += np.bincount(row_grp[valid_rows], minlength=n_groups)

            grp = f["X"]
            indptr = grp["indptr"][:]
            n_rows = len(obs_cells)
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, n_rows)
                rg = row_grp[r0:r1]
                if not np.any(rg >= 0):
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
                rg_entry = row_grp[rows_c]
                keep = keep_c & (rg_entry >= 0)
                if not np.any(keep):
                    continue
                dat = grp["data"][p0:p1][keep].astype(np.float64)
                gc = mc[keep]
                rc = rg_entry[keep]
                np.add.at(sum_g, (rc, gc), dat)
                np.add.at(sum_all, gc, dat)
                np.add.at(sumsq_all, gc, dat * dat)

    # Exact scanpy sc.pp.scale (ddof=1) on sparse-stored data, then average per group
    mean_all = sum_all / max(n_tot, 1)
    var_all = np.maximum((sumsq_all - n_tot * mean_all * mean_all) / max(n_tot - 1, 1), 0.0)
    std_all = np.sqrt(var_all)
    group_means = sum_g / np.where(cnt_g[:, None] > 0, cnt_g[:, None], 1.0)
    z_group = np.where(std_all[None, :] > 1e-8, (group_means - mean_all[None, :]) / np.where(std_all[None, :] > 1e-8, std_all[None, :], 1.0), 0.0)
    return z_group


def hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = str(h).lstrip("#")
    if len(h) != 6:
        return (0.85, 0.85, 0.85)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def build_panel_s12a(ax_ccf, ax_mf, ax_leg, data_dir: Path) -> dict:
    ccf = pd.read_csv(data_dir / "ccf_parcellation_to_term_membership.csv")
    ccf_str = ccf[ccf["parcellation_term_set_name"] == "structure"].drop_duplicates("parcellation_label").copy()
    ccf_str["ccf_id"] = ccf_str["parcellation_label"].astype(str).str.rsplit("-", n=1).str[-1].astype(int)
    idx_to_acr = ccf_str.set_index("ccf_id")["parcellation_term_acronym"].to_dict()
    idx_to_col = ccf_str.set_index("ccf_id")["color_hex_triplet"].to_dict()

    vol, _ = nrrd.read(str(data_dir / "annotation_25.nrrd"))
    # Select anterior striatal coronal slice where both CP and ACB are prominent (matching C57BL6J-638850.50, ~bregma +1.1 mm)
    cp_ids = set(ccf_str[ccf_str["parcellation_term_acronym"] == "CP"]["ccf_id"])
    acb_ids = set(ccf_str[ccf_str["parcellation_term_acronym"] == "ACB"]["ccf_id"])
    best_ap, best_score = 180, -1
    for ap in range(120, 260, 2):
        sl = vol[ap, :, :]
        n_cp = int(np.isin(sl, list(cp_ids)).sum())
        n_acb = int(np.isin(sl, list(acb_ids)).sum())
        score = min(n_cp, n_acb * 3) + 0.1 * (n_cp + n_acb)
        if score > best_score:
            best_score = score
            best_ap = ap

    sl = vol[best_ap, :, :]  # (DV=320, LR=456)
    h, w = sl.shape
    rgb = np.ones((h, w, 3), dtype=np.float32)
    uniq_ids = np.unique(sl)
    for uid in uniq_ids:
        if uid == 0:
            continue
        rgb[sl == uid] = hex_to_rgb01(idx_to_col.get(int(uid), "#dddddd"))

    # Crop non-empty tissue bounding box
    ys, xs = np.where(sl > 0)
    y0, y1 = max(int(ys.min()) - 6, 0), min(int(ys.max()) + 6, h)
    x0, x1 = max(int(xs.min()) - 6, 0), min(int(xs.max()) + 6, w)
    rgb_crop = rgb[y0:y1, x0:x1]
    sl_crop = sl[y0:y1, x0:x1]

    ax_ccf.imshow(rgb_crop, aspect="equal")
    # Two separate left- and right-hemisphere red rectangles around CP + ACB (skipping midline septum)
    bg_mask = np.isin(sl_crop, list(cp_ids | acb_ids))
    ccf_mid_x = sl_crop.shape[1] / 2.0
    by_all, bx_all = np.where(bg_mask)
    if len(bx_all):
        pad_x, pad_y = 4, 6
        y_top = max(int(by_all.min()) - pad_y, 0)
        y_bot = min(int(by_all.max()) + pad_y, sl_crop.shape[0] - 1)
        for hemi_cond in (bx_all < ccf_mid_x - 3, bx_all > ccf_mid_x + 3):
            bx_h = bx_all[hemi_cond]
            if len(bx_h):
                x_l = max(int(bx_h.min()) - pad_x, 0)
                x_r = min(int(bx_h.max()) + pad_x, sl_crop.shape[1] - 1)
                # Ensure boxes do not cross midline septum
                if x_r < ccf_mid_x:
                    x_r = min(x_r, int(ccf_mid_x) - 4)
                else:
                    x_l = max(x_l, int(ccf_mid_x) + 4)
                ax_ccf.add_patch(
                    Rectangle(
                        (x_l, y_top),
                        max(x_r - x_l, 1),
                        max(y_bot - y_top, 1),
                        fill=False, edgecolor="red", linewidth=1.4,
                    )
                )
    # 1 mm scale bar (= 40 voxels at 25 um/voxel)
    ax_ccf.plot([12, 52], [rgb_crop.shape[0] - 12, rgb_crop.shape[0] - 12], color="black", linewidth=2.0)
    ax_ccf.text(32, rgb_crop.shape[0] - 16, "1 mm", ha="center", va="bottom", fontsize=7.0)
    ax_ccf.set_xticks([])
    ax_ccf.set_yticks([])
    for sp in ax_ccf.spines.values():
        sp.set_visible(False)
    ax_ccf.set_title(f"Mouse CCFv3 atlas (AP slice {best_ap})", fontsize=9.0, fontweight="bold", pad=3)

    # Load WMB MERFISH section 50 cells and assign CCFv3 structure by bounding-box alignment to the coronal template
    mf = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["cell_label", "brain_section_label", "x", "y", "supertype", "cluster"],
    )
    sec50 = mf[mf["brain_section_label"] == "C57BL6J-638850.50"].copy()
    # Map section (x, y) linearly into sl_crop pixel frame (x->col, y->row)
    sx, sy = sec50["x"].values, sec50["y"].values
    px = np.clip(np.round((sx - sx.min()) / max(sx.max() - sx.min(), 1e-6) * (sl_crop.shape[1] - 1)).astype(int), 0, sl_crop.shape[1] - 1)
    py = np.clip(np.round((sy - sy.min()) / max(sy.max() - sy.min(), 1e-6) * (sl_crop.shape[0] - 1)).astype(int), 0, sl_crop.shape[0] - 1)
    cell_ccf_id = sl_crop[py, px]
    sec50["struct"] = [idx_to_acr.get(int(i), "unassigned") for i in cell_ccf_id]
    sec50["col"] = [idx_to_col.get(int(i), "#cccccc") for i in cell_ccf_id]

    ax_mf.scatter(sx, sy, c=sec50["col"].values, s=0.18, linewidths=0, rasterized=True)
    ax_mf.invert_yaxis()
    ax_mf.set_aspect("equal")
    # Two separate left- and right-hemisphere red boxes framing STR SPNs (skipping midline septum)
    spn_mask = sec50["supertype"].isin(MOUSE_SPN_27).values
    if spn_mask.any():
        sx_mid = float(np.median(sx))
        sx_spn, sy_spn = sx[spn_mask], sy[spn_mask]
        ry0, ry1 = float(sy_spn.min()) - 0.12, float(sy_spn.max()) + 0.12
        for hemi_cond in (sx_spn < sx_mid - 0.20, sx_spn > sx_mid + 0.20):
            hx = sx_spn[hemi_cond]
            if len(hx):
                hx0, hx1 = float(hx.min()) - 0.10, float(hx.max()) + 0.10
                if hx1 < sx_mid:
                    hx1 = min(hx1, sx_mid - 0.18)
                else:
                    hx0 = max(hx0, sx_mid + 0.18)
                ax_mf.add_patch(Rectangle((hx0, ry0), max(hx1 - hx0, 0.1), max(ry1 - ry0, 0.1), fill=False, edgecolor="red", linewidth=1.4))
    # 1 mm scale bar
    ax_mf.plot([sx.min() + 0.3, sx.min() + 1.3], [sy.max() - 0.2, sy.max() - 0.2], color="black", linewidth=2.0)
    ax_mf.text(sx.min() + 0.8, sy.max() - 0.35, "1 mm", ha="center", va="bottom", fontsize=7.0)
    ax_mf.set_xticks([])
    ax_mf.set_yticks([])
    for sp in ax_mf.spines.values():
        sp.set_visible(False)
    ax_mf.set_title("Mouse MERFISH section C57BL6J-638850.50", fontsize=9.0, fontweight="bold", pad=3)

    # Top structures legend (3 columns)
    top_structs = sec50["struct"].value_counts().head(24).index.tolist()
    struct_color_map = sec50.drop_duplicates("struct").set_index("struct")["col"].to_dict()
    handles = [Patch(facecolor=struct_color_map.get(s, "#cccccc"), label=s) for s in top_structs]
    ax_leg.axis("off")
    ax_leg.legend(handles=handles, ncol=3, loc="center left", frameon=False, fontsize=6.5, handlelength=0.9, columnspacing=0.8)

    return {
        "ccfv3_ap_slice_index": int(best_ap),
        "sec50_total_cells": int(len(sec50)),
        "sec50_spn_cells": int(spn_mask.sum()),
        "sec50_cp_cells": int((sec50["struct"] == "CP").sum()),
        "sec50_acb_cells": int((sec50["struct"] == "ACB").sum()),
    }


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. MGI 1:1 mouse-human ortholog table
    orth = load_mgi_1to1(data_dir / "HOM_MouseHumanSequence.rpt")

    # 2. Human HMBA taxonomy & 2026 display names
    ann_lookup = pd.read_csv(data_dir / "annotation_lookup_table_final.csv")
    pre_to_final = (
        ann_lookup[ann_lookup["taxonomy_level"] == "Group"]
        .set_index("pre-print_nomenclature")["final_nomenclature"]
        .to_dict()
    )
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
    c2c = c2c.dropna(subset=["Group"])
    human_groups = sorted(c2c["Group"].unique().tolist())
    hs_grp_to_id = {g: i for i, g in enumerate(human_groups)}
    hs_cell_to_grp = dict(zip(c2c["cell_label"].values, [hs_grp_to_id[g] for g in c2c["Group"].values]))

    # 3. Mouse WMB 10Xv3 STR+PAL metadata + exact 163-supertype filter (>200 cells in STR+PAL minus 5 cortical/DG/BLA outliers, split 0277 into A*/B*)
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
    meta10x["supertype"] = split_0277_supertype(meta10x["supertype"], meta10x["cluster"])
    # Keep supertypes with > 200 cells in WMB 10Xv3 STR+PAL (and always include the 27 SPN supertypes), excluding the 5 outliers
    st_counts = meta10x["supertype"].value_counts()
    keep_st = sorted([s for s, cnt in st_counts.items() if (cnt > 200 or s in MOUSE_SPN_27) and s not in OUTLIER_SUPERTYPES and pd.notna(s)])
    meta10x = meta10x[meta10x["supertype"].isin(keep_st)].copy()
    mm_st_to_id = {s: i for i, s in enumerate(keep_st)}
    mm_cell_to_st = dict(zip(meta10x["cell_label"].values, [mm_st_to_id[s] for s in meta10x["supertype"].values]))

    # 4. Identify cross-species marker genes (~800 highly group-specific 1:1 orthologs from HMBA Human snRNA-seq)
    with h5py.File(data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad", "r") as f:
        hs_vars = set(read_h5_cat_or_str(f["var"], "gene_symbol"))
    with h5py.File(data_dir / "WMB-10Xv3-STR-log2.h5ad", "r") as f:
        mm_vars = set(read_h5_cat_or_str(f["var"], "gene_symbol"))
    orth_valid = orth[orth["Symbol_human"].isin(hs_vars) & orth["Symbol_mouse"].isin(mm_vars)].reset_index(drop=True)

    # First pass on all valid 1:1 orthologs (~15k) in Human to pick top-20 specific markers per Human Group (~800 unique genes)
    hs_z_all = compute_csr_group_means_zscored(
        [data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad"],
        hs_cell_to_grp,
        len(human_groups),
        orth_valid["Symbol_human"].tolist(),
    )
    selected_idx = set()
    for gi in range(len(human_groups)):
        row = hs_z_all[gi]
        others_mean = (hs_z_all.sum(axis=0) - row) / max(len(human_groups) - 1, 1)
        spec = row - others_mean
        top_k = np.argsort(spec)[-18:]
        selected_idx.update(int(i) for i in top_k)
    sel_idx = sorted(selected_idx)
    sel_hs_genes = orth_valid["Symbol_human"].iloc[sel_idx].tolist()
    sel_mm_genes = orth_valid["Symbol_mouse"].iloc[sel_idx].tolist()

    hs_z = hs_z_all[:, sel_idx]
    mm_z = compute_csr_group_means_zscored(
        [data_dir / "WMB-10Xv3-STR-log2.h5ad", data_dir / "WMB-10Xv3-PAL-log2.h5ad"],
        mm_cell_to_st,
        len(keep_st),
        sel_mm_genes,
    )

    # 5. Compute 60 x N_mouse Pearson correlation matrix
    hs_c = hs_z - hs_z.mean(axis=1, keepdims=True)
    mm_c = mm_z - mm_z.mean(axis=1, keepdims=True)
    hs_n = np.where(np.linalg.norm(hs_c, axis=1, keepdims=True) > 1e-8, np.linalg.norm(hs_c, axis=1, keepdims=True), 1.0)
    mm_n = np.where(np.linalg.norm(mm_c, axis=1, keepdims=True) > 1e-8, np.linalg.norm(mm_c, axis=1, keepdims=True), 1.0)
    corr_mat = (hs_c / hs_n) @ (mm_c / mm_n).T

    # Diagonal row ordering matching author map_DRD_cell_types.ipynb Cell 5
    max_cols = np.argmax(corr_mat, axis=1)
    row_orders = np.argsort(max_cols)
    ordered_hs = [human_groups[i] for i in row_orders]
    ordered_hs_disp = [pre_to_final.get(g, g.replace("MSN", "SPN")) for g in ordered_hs]
    corr_ord = corr_mat[row_orders, :]

    # Figure layout: Top = S12A (CCFv3 + MERFISH + legend), Bottom = S12B (60 x N heatmap + colorbar)
    fig = plt.figure(figsize=(20.0, 12.5), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.72, 1.35], hspace=0.20, figure=fig)

    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.06, subplot_spec=outer[0])
    ax_ccf = fig.add_subplot(gs_a[0])
    ax_mf = fig.add_subplot(gs_a[1])
    ax_leg = fig.add_subplot(gs_a[2])
    s12a_stats = build_panel_s12a(ax_ccf, ax_mf, ax_leg, data_dir)
    ax_ccf.text(-0.08, 1.08, "A", transform=ax_ccf.transAxes, fontsize=16, fontweight="bold", va="top")

    ax_b = fig.add_subplot(outer[1])
    im = ax_b.imshow(corr_ord, cmap="coolwarm", vmin=0.0, vmax=0.5, aspect="auto", interpolation="nearest")
    ax_b.set_yticks(np.arange(len(ordered_hs_disp)))
    ax_b.set_yticklabels(ordered_hs_disp, fontsize=5.2)
    for lbl, raw_g in zip(ax_b.get_yticklabels(), ordered_hs):
        if raw_g in HUMAN_SPN_10:
            lbl.set_color("#cc0000")
            lbl.set_fontweight("bold")
    ax_b.set_xticks(np.arange(len(keep_st)))
    ax_b.set_xticklabels(keep_st, rotation=90, fontsize=3.8)
    for lbl in ax_b.get_xticklabels():
        if lbl.get_text() in MOUSE_SPN_27:
            lbl.set_color("#cc0000")
            lbl.set_fontweight("bold")
    ax_b.set_ylabel("Human HMBA cell types (Groups)", fontsize=9.5, fontweight="bold")
    ax_b.set_xlabel("Mouse WMB basal ganglia cell types (Supertypes)", fontsize=9.5, fontweight="bold")
    ax_b.set_title(f"Cross-species transcriptomic correlation ({len(human_groups)} human groups × {len(keep_st)} mouse supertypes; {len(sel_hs_genes)} ortholog markers)", fontsize=10.0, fontweight="bold", pad=6)
    ax_b.text(-0.07, 1.06, "B", transform=ax_b.transAxes, fontsize=16, fontweight="bold", va="top")

    cb = fig.colorbar(im, ax=ax_b, fraction=0.015, pad=0.01)
    cb.set_ticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("Pearson correlation (r)", fontsize=8.5)

    fig.savefig(out_dir / "figs12ab.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Top mouse homolog for key human groups
    top_matches = {}
    for g in ["STRd D1 Matrix SPN", "STRd D1 Striosome SPN", "STRd D2 Matrix SPN", "STRd D2 Striosome SPN", "GPi Core GABA", "GPi Shell GABA-Glut", "Microglia", "Astrocyte", "Oligo OPALIN"]:
        if g in hs_grp_to_id:
            r_vec = corr_mat[hs_grp_to_id[g]]
            best_j = int(np.argmax(r_vec))
            top_matches[g] = {"top_mouse_supertype": keep_st[best_j], "r": round(float(r_vec[best_j]), 4)}

    save_metrics(
        out_dir,
        {
            "recipe": "figs12ab",
            **s12a_stats,
            "n_human_groups": len(human_groups),
            "n_mouse_supertypes": len(keep_st),
            "n_ortholog_markers": len(sel_hs_genes),
            "n_wmb_strpal_cells": int(len(meta10x)),
            "corr_max": round(float(corr_mat.max()), 4),
            "corr_min": round(float(corr_mat.min()), 4),
            "top_homolog_matches": top_matches,
        },
    )


if __name__ == "__main__":
    main()
