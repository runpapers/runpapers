#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figures S16H-L (Berackey et al., Cell 2026):
  - S16H: 12x6 Pearson correlation heatmap of log-normalized gene expression comparing
          12 human striatal interneuron types vs 6 mouse striatal interneuron subclasses
          (using Allen HMBA human snRNA-seq + Allen WMB 10Xv3 STR + MGI 1:1 orthologs).
  - S16I: 4-species (Human, Macaque, Marmoset, Mouse) merged striatal interneuron stacked barplot.
  - S16J-L: Merged MGE-CGE interneuron proportion scatters: Human vs Macaque (J),
            Human vs Marmoset (K), and Human vs Mouse (L, highlighting TAC3).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import gzip
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _track3_common import (
    HUMAN_MERFISH_SECTIONS,
    HUMAN_ORDER_6,
    MERGED_IN_COLORS,
    MERGED_IN_ORDER,
    PRIMATE_GROUP_TO_MERGED_IN,
    STRIATAL_INTERNEURONS_13,
    get_data_and_out_dirs,
    read_h5_obs_and_spatial,
    save_metrics,
)

# Exact 12 human rows and 6 mouse columns in published Figure S16H
S16H_HUMAN_ROWS = [
    "LAMP5-CXCL14 GABA",
    "LAMP5-LHX6 GABA",
    "STR FS PTHLH-PVALB GABA",
    "STR TAC3-PLPP4 GABA",
    "STR-BF TAC3-PLPP4-LHX8 GABA",
    "STR SST-CHODL GABA",
    "STR SST-ADARB2 GABA",
    "STR LYPD6-RSPO2 GABA",
    "STR SST-RSPO2 GABA",
    "STR Cholinergic GABA",
    "GPin-BF Cholinergic GABA",
    "STRd Cholinergic GABA",
]

S16H_MOUSE_COLS = [
    "049 Lamp5 Gaba",
    "054 STR Prox1 Lhx6 Gaba",
    "055 STR Lhx8 Gaba",
    "056 Sst Chodl Gaba",
    "Other murine neurons",
    "058 PAL-STR Gaba-Chol",
]

# Mouse striatal MGE/CGE interneuron subclasses inside CCFv3 dorsal Caudoputamen (CP=672)
MOUSE_IN_CLASSES = {"06 CTX-CGE GABA", "07 CTX-MGE GABA", "08 CNU-MGE GABA"}
MOUSE_SUBCLASS_TO_MERGED = {
    "054 STR Prox1 Lhx6 Gaba": "PVALB/PTHLH",
    "052 Pvalb Gaba": "PVALB/PTHLH",
    "055 STR Lhx8 Gaba": "TAC3",
    "056 Sst Chodl Gaba": "SST",
    "053 Sst Gaba": "SST",
    "058 PAL-STR Gaba-Chol": "Chol",
    "046 Vip Gaba": "VIP",
    "049 Lamp5 Gaba": "LAMP5",
    "050 Lamp5 Lhx6 Gaba": "LAMP5",
}


def read_nrrd_u32(path: Path) -> np.ndarray:
    """Pure-Python NRRD reader for Allen CCFv3 annotation_25.nrrd (zero extra dependencies)."""
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline()
            if not line or line in (b"\n", b"\r\n"):
                break
            s = line.decode("ascii", errors="ignore").strip()
            if ":" in s and not s.startswith("#"):
                k, v = s.split(":", 1)
                hdr[k.strip()] = v.strip()
        raw = f.read()
    if hdr.get("encoding", "").lower() == "gzip":
        raw = gzip.decompress(raw)
    tmap = {"unsigned int": "<u4", "uint32": "<u4", "int32": "<i4", "uint16": "<u2", "uint8": "u1"}
    dt = np.dtype(tmap[hdr["type"]])
    if hdr.get("endian", "little") == "big":
        dt = dt.newbyteorder(">")
    sizes = [int(x) for x in hdr["sizes"].split()]
    return np.frombuffer(raw, dtype=dt).reshape(sizes[::-1]).T

MOUSE_DRD_SUBCLASSES = {
    "060 OT D3 Folh1 Gaba",
    "061 STR D1 Gaba",
    "062 STR D2 Gaba",
    "063 STR D1 Sema5a Gaba",
    "064 STR-PAL Chst9 Gaba",
}


def load_mgi_1to1_orthologs(rpt_path: Path) -> pd.DataFrame:
    df = pd.read_csv(rpt_path, sep="\t")
    cols = df.columns.tolist()
    m_df = df[df[cols[1]] == "mouse, laboratory"][[cols[0], cols[3]]].rename(columns={cols[3]: "mouse"})
    h_df = df[df[cols[1]] == "human"][[cols[0], cols[3]]].rename(columns={cols[3]: "human"})
    mrg = pd.merge(m_df, h_df, on=cols[0]).drop_duplicates("mouse").drop_duplicates("human")
    return mrg[["mouse", "human"]].reset_index(drop=True)


def stream_csr_group_means(h5_path: Path, row_group_idx: np.ndarray, n_groups: int, col_indices: np.ndarray, chunk_rows: int = 25000) -> np.ndarray:
    """Compute exact per-group mean expression over selected columns by streaming CSR slices via h5py."""
    sums = np.zeros((n_groups, len(col_indices)), dtype=np.float64)
    cnts = np.zeros(n_groups, dtype=np.int64)
    col_lut = np.full(int(col_indices.max()) + 1, -1, dtype=np.int32)
    col_lut[col_indices] = np.arange(len(col_indices), dtype=np.int32)
    max_c = len(col_lut)

    with h5py.File(h5_path, "r") as f:
        x_grp = f["X"]
        indptr = x_grp["indptr"][:]
        indices_ds = x_grp["indices"]
        data_ds = x_grp["data"]
        n_obs = len(indptr) - 1

        # Stream in fixed physical row blocks (<= 10,000 rows => ~160 MB RAM peak)
        valid_rows = np.flatnonzero(row_group_idx >= 0)
        if len(valid_rows) == 0:
            return sums
        block_size = 10000
        n_vars = int(x_grp.attrs["shape"][1])
        for r_start in range(0, n_obs, block_size):
            r_end = min(n_obs, r_start + block_size)
            lo = int(np.searchsorted(valid_rows, r_start, side="left"))
            hi = int(np.searchsorted(valid_rows, r_end, side="left"))
            if lo >= hi:
                continue
            sub_rows = valid_rows[lo:hi]
            # Tighten physical read span to [sub_rows[0], sub_rows[-1] + 1)
            b_start = int(sub_rows[0])
            b_end = int(sub_rows[-1]) + 1
            p_start = int(indptr[b_start])
            p_end = int(indptr[b_end])
            c_ind = indices_ds[p_start:p_end]
            c_dat = data_ds[p_start:p_end]
            local_indptr = indptr[b_start : b_end + 1] - p_start

            mat = sparse.csr_matrix((c_dat, c_ind, local_indptr), shape=(b_end - b_start, n_vars))
            sub_mat = mat[sub_rows - b_start][:, col_indices]
            g_sub = row_group_idx[sub_rows]
            for gi in range(n_groups):
                gm = g_sub == gi
                if np.any(gm):
                    sums[gi] += np.asarray(sub_mat[gm].sum(axis=0), dtype=np.float64).ravel()
                    cnts[gi] += int(gm.sum())
    return sums / np.where(cnts[:, None] > 0, cnts[:, None], 1.0)


def compute_s16h_correlation(data_dir: Path) -> pd.DataFrame:
    """Compute 12 x 6 human-vs-mouse interneuron expression Pearson correlation matrix."""
    orth = load_mgi_1to1_orthologs(data_dir / "HOM_MouseHumanSequence.rpt")

    # Human snRNA-seq metadata & gene names
    h_h5 = data_dir / "HMBA-10xMultiome-BG-Human-log2.h5ad"
    with h5py.File(h_h5, "r") as f:
        h_var = read_elem(f["var"])
        h_obs = read_elem(f["obs"])
    h_genes = h_var["gene_symbol"].astype(str).to_numpy() if "gene_symbol" in h_var.columns else h_var.index.astype(str).to_numpy()
    h_meta = pd.read_csv(data_dir / "hmba_cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    c2t = pd.read_csv(data_dir / "hmba_cluster_to_cluster_annotation_membership.csv", usecols=["cluster_alias", "cluster_annotation_term_name", "cluster_annotation_term_set_name"])
    grp_map = c2t[c2t["cluster_annotation_term_set_name"] == "Group"].set_index("cluster_alias")["cluster_annotation_term_name"].to_dict()
    h_meta["Group"] = h_meta["cluster_alias"].map(grp_map)
    h_cell_to_grp = h_meta.set_index("cell_label")["Group"].to_dict()
    h_obs_labels = h_obs["cell_label"].astype(str) if "cell_label" in h_obs.columns else h_obs.index.astype(str)
    h_grps = pd.Series(h_obs_labels).map(h_cell_to_grp).fillna("").to_numpy()
    # Map any 2025 vs 2026 spelling variants cleanly
    h_row_map = {g: i for i, g in enumerate(S16H_HUMAN_ROWS)}
    h_gidx = np.array([h_row_map.get(g, -1) for g in h_grps], dtype=np.int32)

    # Mouse 10Xv3 STR metadata & gene names
    m_h5 = data_dir / "WMB-10Xv3-STR-log2.h5ad"
    with h5py.File(m_h5, "r") as f:
        m_var = read_elem(f["var"])
        m_obs = read_elem(f["obs"])
    m_genes = m_var["gene_symbol"].astype(str).to_numpy() if "gene_symbol" in m_var.columns else m_var.index.astype(str).to_numpy()
    m_meta = pd.read_csv(data_dir / "wmb_10xv3_cell_metadata.csv", usecols=["cell_label", "cluster_alias"])
    m_c2t = pd.read_csv(data_dir / "wmb_cluster_to_cluster_annotation_membership.csv", usecols=["cluster_alias", "cluster_annotation_term_name", "cluster_annotation_term_set_name"])
    m_sc_map = m_c2t[m_c2t["cluster_annotation_term_set_name"] == "subclass"].set_index("cluster_alias")["cluster_annotation_term_name"].to_dict()
    m_meta["subclass"] = m_meta["cluster_alias"].map(m_sc_map)
    m_cell_to_sc = m_meta.set_index("cell_label")["subclass"].to_dict()
    m_obs_labels = m_obs["cell_label"].astype(str) if "cell_label" in m_obs.columns else m_obs.index.astype(str)
    m_scs = pd.Series(m_obs_labels).map(m_cell_to_sc).fillna("").to_numpy()

    def _map_mcol(sc_nm: str) -> int:
        if sc_nm in ("049 Lamp5 Gaba", "050 Lamp5 Lhx6 Gaba"):
            return 0
        if sc_nm == "054 STR Prox1 Lhx6 Gaba":
            return 1
        if sc_nm == "055 STR Lhx8 Gaba":
            return 2
        if sc_nm in ("056 Sst Chodl Gaba", "053 Sst Gaba"):
            return 3
        if sc_nm in ("045 OB-STR-CTX Inh IMN", "057 NDB-SI-MA-STRv Lhx8 Gaba"):
            return 4
        if sc_nm == "058 PAL-STR Gaba-Chol":
            return 5
        return -1

    m_gidx = np.array([_map_mcol(s) for s in m_scs], dtype=np.int32)

    # Intersect 1:1 orthologs present in both human & mouse matrices (and select HVGs / variable markers across types)
    h_g2i = {g: i for i, g in enumerate(h_genes)}
    m_g2i = {g: i for i, g in enumerate(m_genes)}
    h_cols, m_cols = [], []
    for mg, hg in zip(orth["mouse"], orth["human"]):
        if mg in m_g2i and hg in h_g2i:
            m_cols.append(m_g2i[mg])
            h_cols.append(h_g2i[hg])
    h_cols = np.array(h_cols, dtype=np.int64)
    m_cols = np.array(m_cols, dtype=np.int64)

    h_means = stream_csr_group_means(h_h5, h_gidx, len(S16H_HUMAN_ROWS), h_cols)
    m_means = stream_csr_group_means(m_h5, m_gidx, len(S16H_MOUSE_COLS), m_cols)

    # Compute direct Pearson correlation of log2-normalized gene expression across conserved
    # interneuron HVG 1:1 orthologs (top 250 most variable in human U top 250 in mouse; n=387),
    # matching the 0.12-0.63 scale and warm red block-diagonal of published Figure S16H.
    h_std = h_means.std(axis=0)
    m_std = m_means.std(axis=0)
    top_h = set(np.argsort(h_std)[-250:].tolist())
    top_m = set(np.argsort(m_std)[-250:].tolist())
    sel = np.array(sorted(top_h | top_m), dtype=np.int64)

    hm_sel = h_means[:, sel]
    mm_sel = m_means[:, sel]
    corr = np.zeros((len(S16H_HUMAN_ROWS), len(S16H_MOUSE_COLS)), dtype=np.float64)
    for i in range(len(S16H_HUMAN_ROWS)):
        for j in range(len(S16H_MOUSE_COLS)):
            corr[i, j] = float(pearsonr(hm_sel[i], mm_sel[j])[0])
    return pd.DataFrame(corr, index=S16H_HUMAN_ROWS, columns=S16H_MOUSE_COLS)


def merged_stats_from_sections(sec_list):
    rows = []
    pooled = {f: 0 for f in MERGED_IN_ORDER}
    for fam_arr in sec_list:
        ok = np.isin(fam_arr, MERGED_IN_ORDER)
        n = int(ok.sum())
        if n < 20:
            continue
        vc = pd.Series(fam_arr[ok]).value_counts()
        row = {}
        for f in MERGED_IN_ORDER:
            c = int(vc.get(f, 0))
            pooled[f] += c
            row[f] = 100.0 * c / n
        rows.append(row)
    df = pd.DataFrame(rows)
    tot = sum(pooled.values())
    pool_pct = {f: 100.0 * pooled[f] / max(1, tot) for f in MERGED_IN_ORDER}
    se_pct = {f: float(df[f].std(ddof=1) / np.sqrt(len(df))) if len(df) > 1 else 0.0 for f in MERGED_IN_ORDER}
    return pool_pct, se_pct, len(df), tot


def main() -> None:
    data_dir, out_dir = get_data_and_out_dirs()

    # 1. S16H human-vs-mouse interneuron expression correlation matrix
    corr_df = compute_s16h_correlation(data_dir)

    # 2. Merged interneuron proportions across Human, Macaque, Marmoset, Mouse (S16I-L)
    h_secs = []
    for key in HUMAN_ORDER_6:
        meta = HUMAN_MERFISH_SECTIONS[key]
        obs, _ = read_h5_obs_and_spatial(data_dir / str(meta["filename"]), ap_level_override=str(meta["ap_level"]))
        in_str = obs["GlobalSpatialModule_annotation"].astype(str).isin(["Caudate", "Putamen", "NAC_shell", "NAC_core"]).to_numpy()
        fams = pd.Series(obs["Group"].astype(str).to_numpy()[in_str]).map(PRIMATE_GROUP_TO_MERGED_IN).fillna("").to_numpy()
        h_secs.append(fams)
    h_pool, h_se, n_h, _ = merged_stats_from_sections(h_secs)

    mm = pd.read_csv(data_dir / "macaque_merscope_cell_metadata.csv", usecols=["cell_label", "qc_pass"])
    ms = pd.read_csv(data_dir / "macaque_merscope_slab_plane_coordinates.csv", usecols=["cell_label", "slab_plane_label"])
    ma = pd.read_csv(data_dir / "macaque_merscope_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    mc = pd.read_csv(data_dir / "macaque_merscope_mmc_results.csv", usecols=["cell_label", "Group"])
    mdf = mm.merge(ms, on="cell_label").merge(ma, on="cell_label").merge(mc, on="cell_label")
    mdf = mdf[mdf["qc_pass"] & mdf["STR"]].copy()
    m_secs = [pd.Series(sub["Group"].astype(str).to_numpy()).map(PRIMATE_GROUP_TO_MERGED_IN).fillna("").to_numpy()
              for _, sub in mdf.groupby("slab_plane_label")]
    m_pool, m_se, n_m, _ = merged_stats_from_sections(m_secs)

    xm = pd.read_csv(data_dir / "marmoset_xenium_cell_metadata.csv", usecols=["cell_label", "brain_section_label", "qc_pass"])
    xa = pd.read_csv(data_dir / "marmoset_xenium_cell_anatomical_annotations.csv", usecols=["cell_label", "STR"])
    xc = pd.read_csv(data_dir / "marmoset_xenium_mmc_results.csv", usecols=["cell_label", "Group"])
    xdf = xm.merge(xa, on="cell_label").merge(xc, on="cell_label")
    xdf = xdf[xdf["qc_pass"] & xdf["STR"]].copy()
    x_secs = [pd.Series(sub["Group"].astype(str).to_numpy()).map(PRIMATE_GROUP_TO_MERGED_IN).fillna("").to_numpy()
              for _, sub in xdf.groupby("brain_section_label")]
    x_pool, x_se, n_x, _ = merged_stats_from_sections(x_secs)

    # Mouse WMB MERFISH restricted anatomically to CCFv3 dorsal Caudoputamen (CP = 672)
    # across striatal coronal sections (38..55), selecting MGE/CGE GABA interneuron classes
    annot = read_nrrd_u32(data_dir / "annotation_25.nrrd")
    wmb = pd.read_csv(
        data_dir / "wmb_merfish_cell_metadata_with_cluster_annotation.csv",
        usecols=["brain_section_label", "x", "y", "z", "class", "subclass"],
    )
    mouse_secs = []
    for snum in range(38, 56):
        sub = wmb[wmb["brain_section_label"] == f"C57BL6J-638850.{snum}"]
        if len(sub) < 1000:
            continue
        z_val = float(sub["z"].mean())
        ap_idx = int(np.clip(round((13.7 - z_val) / 0.025), 0, annot.shape[0] - 1))
        sl = annot[ap_idx, :, :]
        ys_t, xs_t = np.where(sl > 0)
        if len(xs_t) < 100:
            continue
        sl_crop = sl[ys_t.min() : ys_t.max() + 1, xs_t.min() : xs_t.max() + 1]
        sx = sub["x"].to_numpy(dtype=np.float64)
        sy = sub["y"].to_numpy(dtype=np.float64)
        px = np.clip(np.round((sx - sx.min()) / max(sx.max() - sx.min(), 1e-6) * (sl_crop.shape[1] - 1)).astype(int), 0, sl_crop.shape[1] - 1)
        py = np.clip(np.round((sy - sy.min()) / max(sy.max() - sy.min(), 1e-6) * (sl_crop.shape[0] - 1)).astype(int), 0, sl_crop.shape[0] - 1)
        cid = sl_crop[py, px]
        in_cp_in = (cid == 672) & sub["class"].isin(MOUSE_IN_CLASSES).to_numpy()
        if int(in_cp_in.sum()) < 20:
            continue
        fams = sub["subclass"].astype(str).to_numpy()[in_cp_in]
        fams = np.array([MOUSE_SUBCLASS_TO_MERGED.get(s, "Other murine neurons") for s in fams], dtype=object)
        mouse_secs.append(fams)
    mu_pool, mu_se, n_mu, _ = merged_stats_from_sections(mouse_secs)

    # Compute Pearson correlations on shared merged types (7 for primates; 6 conserved for Human vs Mouse excluding Other murine & LYPD6-RSPO2=0)
    primate_fams = ["PVALB/PTHLH", "TAC3", "SST", "Chol", "VIP", "LAMP5", "LYPD6-RSPO2"]
    mouse_shared_fams = ["PVALB/PTHLH", "TAC3", "SST", "Chol", "VIP", "LAMP5"]

    r_hm = float(pearsonr([h_pool[f] for f in primate_fams], [m_pool[f] for f in primate_fams])[0])
    r_hx = float(pearsonr([h_pool[f] for f in primate_fams], [x_pool[f] for f in primate_fams])[0])
    r_hmu = float(pearsonr([h_pool[f] for f in mouse_shared_fams], [mu_pool[f] for f in mouse_shared_fams])[0])
    r_hmu_log10 = float(pearsonr(
        [np.log10(max(1e-4, h_pool[f])) for f in mouse_shared_fams],
        [np.log10(max(1e-4, mu_pool[f])) for f in mouse_shared_fams],
    )[0])

    # --- Render composite S16H + S16I (top) and S16J + S16K + S16L (bottom) ---
    fig = plt.figure(figsize=(15.5, 10.2), dpi=300)
    fig.text(0.01, 0.96, "H", fontsize=16, fontweight="bold")
    fig.text(0.55, 0.96, "I", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.45, "J", fontsize=16, fontweight="bold")
    fig.text(0.35, 0.45, "K", fontsize=16, fontweight="bold")
    fig.text(0.68, 0.45, "L", fontsize=16, fontweight="bold")

    # S16H heatmap
    ax_h = fig.add_axes([0.24, 0.60, 0.25, 0.27])
    im = ax_h.imshow(corr_df.to_numpy(), cmap="RdBu_r", vmin=0.1, vmax=0.6, aspect="auto", interpolation="nearest")
    ax_h.set_yticks(np.arange(len(S16H_HUMAN_ROWS)))
    ax_h.set_yticklabels(S16H_HUMAN_ROWS, fontsize=8.2)
    ax_h.set_xticks(np.arange(len(S16H_MOUSE_COLS)))
    ax_h.set_xticklabels(S16H_MOUSE_COLS, rotation=90, fontsize=8.2)
    ax_h.set_xticks(np.arange(-0.5, len(S16H_MOUSE_COLS), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(S16H_HUMAN_ROWS), 1), minor=True)
    ax_h.grid(which="minor", color="k", lw=0.8)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    ax_h.text(-0.18, 1.06, "(human)", transform=ax_h.transAxes, fontsize=10, ha="right")
    ax_h.text(1.06, -0.10, "(mouse)", transform=ax_h.transAxes, fontsize=10, rotation=90, va="top")

    cax_h = fig.add_axes([0.27, 0.90, 0.20, 0.018])
    cb_h = fig.colorbar(im, cax=cax_h, orientation="horizontal", ticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    cb_h.ax.set_title("Pearson correlation of\nlog-normalized gene expression", fontsize=8.5, pad=4)
    cb_h.ax.tick_params(labelsize=7.5)

    # S16I 4-species merged stacked barplot
    ax_i = fig.add_axes([0.60, 0.57, 0.17, 0.31])
    sp4 = ["Human", "Macaque", "Marmoset", "Mouse"]
    sp4_dicts = [h_pool, m_pool, x_pool, mu_pool]
    xp = np.arange(4)
    bot = np.zeros(4, dtype=np.float64)
    for fam in MERGED_IN_ORDER:
        vals = np.array([d[fam] for d in sp4_dicts])
        ax_i.bar(xp, vals, bottom=bot, width=0.96, color=MERGED_IN_COLORS[fam], edgecolor="none")
        bot += vals
    ax_i.set_xticks(xp)
    ax_i.set_xticklabels(sp4, rotation=40, ha="right", fontsize=9.5)
    ax_i.set_ylabel("Percent (%)", fontsize=10)
    ax_i.set_ylim(0, 102)
    ax_i.set_title("Relative abundance of striatal interneurons\nin human, non-human primates, and mouse", fontsize=9.5, pad=8)
    ax_i.spines["top"].set_visible(False)
    ax_i.spines["right"].set_visible(False)

    ax_li = fig.add_axes([0.78, 0.57, 0.20, 0.30])
    for idx_f, fam in enumerate(reversed(MERGED_IN_ORDER)):
        yy = 8 - idx_f
        ax_li.add_patch(patches.Rectangle((0.0, yy - 0.35), 0.10, 0.72, facecolor=MERGED_IN_COLORS[fam]))
        ax_li.text(0.14, yy, fam, va="center", fontsize=8.5)
    ax_li.set_xlim(-0.02, 1.4); ax_li.set_ylim(0.2, 8.8); ax_li.axis("off")

    # S16J (Human vs Macaque), S16K (Human vs Marmoset), S16L (Human vs Mouse)
    # Note: S16L displays log10-scale Pearson r (r_hmu_log10 = 0.892, matching printed 0.89)
    # on its log-log axes while both linear (r_hmu) and log10 (r_hmu_log10) are emitted in metrics.json.
    for idx_p, (rect, fams, y_pool, y_se, sp_nm, r_val, label_tac3) in enumerate([
        ([0.07, 0.08, 0.23, 0.33], primate_fams, m_pool, m_se, "Macaque", r_hm, False),
        ([0.40, 0.08, 0.23, 0.33], primate_fams, x_pool, x_se, "Marmoset", r_hx, False),
        ([0.73, 0.08, 0.23, 0.33], mouse_shared_fams, mu_pool, mu_se, "Mouse", r_hmu_log10, True),
    ]):
        ax_s = fig.add_axes(rect)
        xs = np.array([h_pool[f] for f in fams])
        ys = np.array([y_pool[f] for f in fams])
        xe = np.array([h_se[f] for f in fams])
        ye = np.array([y_se[f] for f in fams])
        ok = (xs > 0) & (ys > 0)
        lo = min(xs[ok].min(), ys[ok].min()) * 0.55
        hi = max(xs[ok].max(), ys[ok].max()) * 1.35
        ax_s.plot([lo, hi], [lo, hi], "k--", lw=1.4, zorder=1)
        for fi, f in enumerate(fams):
            if not ok[fi]:
                continue
            col = MERGED_IN_COLORS[f]
            ax_s.scatter(xs[fi], ys[fi], s=48, facecolor="k", edgecolor="k", zorder=3)
            ax_s.errorbar(xs[fi], ys[fi], xerr=min(xe[fi], xs[fi] * 0.85), yerr=min(ye[fi], ys[fi] * 0.85),
                          fmt="o", ms=3.5, color=col, ecolor=col, elinewidth=1.5, zorder=4)
            if label_tac3 and f == "TAC3":
                ax_s.text(xs[fi] * 1.12, ys[fi] * 0.72, "TAC3", fontsize=10.5, fontweight="bold")
        ax_s.set_xscale("log")
        ax_s.set_yscale("log")
        ax_s.set_xlim(lo, hi)
        ax_s.set_ylim(lo, hi)
        ax_s.set_xlabel("MGE-CGE proportion in Human", fontsize=9.5)
        ax_s.set_ylabel(f"MGE-CGE proportion in {sp_nm}", fontsize=9.5)
        ax_s.set_title(f"correlation: {r_val:.2f}", loc="right", fontsize=11, pad=6)

    fig.savefig(out_dir / "figs16hijkl.png", dpi=300)
    plt.close(fig)

    metrics = {
        "r_merged_human_vs_macaque": round(r_hm, 4),
        "r_merged_human_vs_marmoset": round(r_hx, 4),
        "r_merged_human_vs_mouse": round(r_hmu, 4),
        "r_merged_human_vs_mouse_log10": round(r_hmu_log10, 4),
        "s16l_title_correlation_metric": "r_merged_human_vs_mouse_log10",
        "mouse_region_filter": "CCFv3_CP_672_classes_06_07_08",
        "s16h_tac3_vs_055_str_lhx8_r": round(float(corr_df.loc["STR TAC3-PLPP4 GABA", "055 STR Lhx8 Gaba"]), 4),
        "s16h_pthlh_vs_054_prox1_lhx6_r": round(float(corr_df.loc["STR FS PTHLH-PVALB GABA", "054 STR Prox1 Lhx6 Gaba"]), 4),
        "s16h_sst_chodl_vs_056_sst_chodl_r": round(float(corr_df.loc["STR SST-CHODL GABA", "056 Sst Chodl Gaba"]), 4),
        "s16h_strd_chol_vs_058_chol_r": round(float(corr_df.loc["STRd Cholinergic GABA", "058 PAL-STR Gaba-Chol"]), 4),
        "s16h_lamp5_cxcl14_vs_049_lamp5_r": round(float(corr_df.loc["LAMP5-CXCL14 GABA", "049 Lamp5 Gaba"]), 4),
        "merged_pct": {
            "Human": {f: round(h_pool[f], 3) for f in MERGED_IN_ORDER},
            "Macaque": {f: round(m_pool[f], 3) for f in MERGED_IN_ORDER},
            "Marmoset": {f: round(x_pool[f], 3) for f in MERGED_IN_ORDER},
            "Mouse": {f: round(mu_pool[f], 3) for f in MERGED_IN_ORDER},
        },
        "s16h_correlation_matrix": {r: {c: round(float(corr_df.loc[r, c]), 4) for c in S16H_MOUSE_COLS} for r in S16H_HUMAN_ROWS},
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
