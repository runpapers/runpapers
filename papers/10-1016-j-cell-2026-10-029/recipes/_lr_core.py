# SPDX-License-Identifier: MIT
"""Clean-room pure-Python spatial ligand-receptor engine (Zone 1 vs Zone 4, r = 200 um).

Implements the spatially constrained CellChat v2 ligand-receptor pipeline from
Kraft, Lee, Gao et al., Cell 2026 (DOI 10.1016/j.cell.2026.10.029):
- Parses CellChatDB.human.rda via pure-Python rdata (Secreted Signaling +
  Cell-Cell Contact) supplemented with curated TGFB2_TGFBR3 and
  TGFB2_TGFBR1_TGFBR3 interactions.
- Streams the required ~800 genes from the high-quality cell-type .qs files
  via _qs_reader (zero R runtime).
- Computes exact R mean(x, trim = 0.10) receiver potentials within 200 um
  (self-excluded), geometric-mean multi-subunit receptor expression,
  paired donor t-tests with BH FDR, and 200-permutation within-donor sender
  zone-label nulls (Robust_95 >= 0.5) across the 18 non-s20 donors.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import rdata
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

from _qs_reader import read_seurat_qs

CELL_TYPES = ("MSN", "Astrocyte", "Microglia", "OPC", "Oligo", "Vascular")
DISPLAY_NAMES = {
    "MSN": "SPN",
    "Astrocyte": "Astrocyte",
    "Microglia": "Microglia",
    "OPC": "OPC",
    "Oligo": "Oligo",
    "Vascular": "Vascular",
}
CELL_COLORS = {
    "MSN": "#E74C3C",
    "Astrocyte": "#3498DB",
    "Microglia": "#27AE60",
    "OPC": "#F1C40F",
    "Oligo": "#9B59B6",
    "Vascular": "#E67E22",
}

# Mapping from the 6 LR analysis classes to zoned high_quality_by_celltype/*.qs files
# (All *_WM.qs files carry 0 Spatial_NN_Zone 1-6 nuclei; MSN strictly uses the 4 main SPN types.)
LR_QS_FILES: dict[str, list[str]] = {
    "MSN": [
        "STR_D1_Matrix_SPN.qs",
        "STR_D2_Matrix_SPN.qs",
        "STRd_D1_Striosome_SPN.qs",
        "STRd_D2_Striosome_SPN.qs",
    ],
    "Astrocyte": ["Astrocyte_GM.qs"],
    "Microglia": ["Microglia_GM.qs"],
    "OPC": ["OPC_GM.qs"],
    "Oligo": ["Oligo_GM.qs"],
    "Vascular": [
        "Vascular_Endo_GM.qs",
        "Vascular_Mural_GM.qs",
    ],
}


def load_cellchat_db(rda_path: Path) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """Parse CellChatDB.human.rda and supplement curated TGFB2-TGFBR3 pairs."""
    parsed = rdata.parser.parse_file(rda_path)
    conv = rdata.conversion.convert(parsed)
    db = conv["CellChatDB.human"]
    inter = db["interaction"].copy()
    comp = db["complex"].copy()

    # Retain Secreted Signaling and Cell-Cell Contact only
    inter = inter[inter["annotation"].isin(["Secreted Signaling", "Cell-Cell Contact"])].copy()
    inter = inter[["interaction_name", "ligand", "receptor", "pathway_name", "annotation"]].copy()
    for col in inter.columns:
        inter[col] = inter[col].astype(str)

    # Extract multi-subunit complex map
    sub_cols = [c for c in comp.columns if str(c).startswith("subunit")]
    complex_map: dict[str, list[str]] = {}
    for cname, row in comp.iterrows():
        subs = [
            str(row[c]).strip()
            for c in sub_cols
            if pd.notna(row[c]) and str(row[c]).strip() not in ("", "NA", "nan")
        ]
        if subs:
            complex_map[str(cname)] = subs

    # Add curated TGFB2_TGFBR3 and TGFB2_TGFBR1_TGFBR3 interactions
    complex_map["TGFBR1_TGFBR3"] = ["TGFBR1", "TGFBR3"]
    existing = set(inter["interaction_name"].tolist())
    extra_rows = []
    for iname, lig, rec in (
        ("TGFB2_TGFBR3", "TGFB2", "TGFBR3"),
        ("TGFB2_TGFBR1_TGFBR3", "TGFB2", "TGFBR1_TGFBR3"),
    ):
        if iname not in existing:
            extra_rows.append(
                {
                    "interaction_name": iname,
                    "ligand": lig,
                    "receptor": rec,
                    "pathway_name": "TGFb",
                    "annotation": "Secreted Signaling",
                }
            )
    if extra_rows:
        inter = pd.concat([inter, pd.DataFrame(extra_rows)], ignore_index=True)

    # Map every ligand/receptor entity to its required gene symbols
    entities = sorted(set(inter["ligand"].tolist()) | set(inter["receptor"].tolist()))
    entity_to_genes: dict[str, list[str]] = {}
    for e in entities:
        if e in complex_map:
            entity_to_genes[e] = list(dict.fromkeys(complex_map[e]))
        else:
            entity_to_genes[e] = [e]
    required_genes = sorted({g for gl in entity_to_genes.values() for g in gl})
    return inter, entity_to_genes, required_genes


def compute_entity_expr(
    entities: list[str],
    gene_expr_csc: sp.csc_matrix,
    gene_to_row: dict[str, int],
    entity_to_genes: dict[str, list[str]],
) -> np.ndarray:
    """Compute (n_entities, n_cells) float32 expression with geometric mean for complexes."""
    n_cells = gene_expr_csc.shape[1]
    out = np.zeros((len(entities), n_cells), dtype=np.float32)
    gene_csr = gene_expr_csc.tocsr()
    for i, ent in enumerate(entities):
        subs = entity_to_genes.get(ent, [ent])
        if not all(g in gene_to_row for g in subs):
            continue
        if len(subs) == 1:
            out[i] = np.asarray(gene_csr[gene_to_row[subs[0]], :].todense(), dtype=np.float32).ravel()
        else:
            prod = np.ones(n_cells, dtype=np.float64)
            for g in subs:
                prod *= np.asarray(gene_csr[gene_to_row[g], :].todense(), dtype=np.float64).ravel()
            nz = prod > 0.0
            if np.any(nz):
                out[i, nz] = np.power(prod[nz], 1.0 / len(subs)).astype(np.float32)
    return out


def trimmed_mean_potentials(
    nn_lists: list[list[int]],
    r_mat: np.ndarray,
    trim: float = 0.10,
) -> np.ndarray:
    """Exact R mean(x, trim=0.10) over receiver neighbor lists for each receptor.

    Parameters
    ----------
    nn_lists : list of length n_senders, each a list of local receiver indices.
    r_mat : float32 array of shape (n_receptors, n_receivers).
    Returns float64 array of shape (n_senders, n_receptors).
    """
    n_s = len(nn_lists)
    n_rec, n_r = r_mat.shape
    out = np.zeros((n_s, n_rec), dtype=np.float64)
    if n_s == 0 or n_rec == 0:
        return out

    lengths = np.array([len(v) for v in nn_lists], dtype=np.int32)
    # Fast exact path 1: senders with 0 < n < 10 (or trim == 0) have lo == 0 -> plain mean via sparse matmul
    if trim <= 0.0:
        plain_mask = lengths > 0
        trim_idx = np.empty(0, dtype=np.int32)
    else:
        thr = int(math.ceil(1.0 / trim))
        plain_mask = (lengths > 0) & (lengths < thr)
        trim_idx = np.where(lengths >= thr)[0]

    plain_idx = np.where(plain_mask)[0]
    if len(plain_idx) > 0:
        rows = np.repeat(plain_idx, lengths[plain_idx])
        cols = np.concatenate([np.asarray(nn_lists[i], dtype=np.int32) for i in plain_idx])
        vals = np.repeat(1.0 / lengths[plain_idx], lengths[plain_idx])
        S = sp.csr_matrix((vals, (rows, cols)), shape=(n_s, n_r), dtype=np.float64)
        out[plain_idx] = (S[plain_idx] @ r_mat.T.astype(np.float64))

    if len(trim_idx) > 0:
        # Build flat CSR-style neighbor arrays for senders needing trimming (m >= 10)
        m_arr = lengths[trim_idx]
        lo_arr = np.floor(m_arr * trim).astype(np.int32)
        denom_arr = (m_arr - 2 * lo_arr).astype(np.float64)
        nbr_arrs = [np.asarray(nn_lists[i], dtype=np.int32) for i in trim_idx]
        # Precompute CSR indicator matrix for trim_idx so we can count nonzeros per (sender, receptor) fast!
        rows_t = np.repeat(np.arange(len(trim_idx), dtype=np.int32), m_arr)
        cols_t = np.concatenate(nbr_arrs)
        B = sp.csr_matrix(
            (np.ones(len(rows_t), dtype=np.int32), (rows_t, cols_t)),
            shape=(len(trim_idx), n_r),
        )
        # Active receptor columns (skip all-zero receptors)
        rec_nz = (r_mat > 0.0)
        for ri in range(n_rec):
            r_vec = r_mat[ri]
            nz_r = rec_nz[ri]
            if not np.any(nz_r):
                continue
            # Count positive neighbors for every trim sender in one sparse matvec!
            pos_cnt = B @ nz_r.astype(np.int32)
            # If pos_cnt <= lo, trimming top lo removes ALL positives -> exact 0.0!
            active_s = np.where(pos_cnt > lo_arr)[0]
            if len(active_s) == 0:
                continue
            for si_loc in active_s:
                m = int(m_arr[si_loc])
                lo = int(lo_arr[si_loc])
                vals_n = r_vec[nbr_arrs[si_loc]]
                pos = vals_n[vals_n > 0.0]
                k = len(pos)
                pos.sort()
                n_zero = m - k
                start = max(0, lo - n_zero)
                end = k - lo
                if end > start:
                    out[trim_idx[si_loc], ri] = float(pos[start:end].sum()) / denom_arr[si_loc]
    return out


def load_all_donors_lr_data(
    data_dir: Path,
    required_genes: list[str],
    exclude_donors: set[str] | None = None,
    include_wm: bool = True,
) -> dict[str, dict]:
    """Stream required ~800 genes from the 16 cell-type .qs files and assemble per-donor bundles."""
    if exclude_donors is None:
        exclude_donors = {"s20"}
    req_upper = {g.upper(): i for i, g in enumerate(required_genes)}
    n_req = len(required_genes)

    # Collect per-donor chunks across cell types
    donor_chunks: dict[str, list[tuple[str, np.ndarray, np.ndarray, sp.csc_matrix]]] = {}

    for ctype, qfiles in LR_QS_FILES.items():
        for qfn in qfiles:
            if (not include_wm) and qfn.endswith("_WM.qs"):
                continue
            qpath = data_dir / qfn
            if not qpath.exists():
                continue
            sd = read_seurat_qs(qpath, load_layers={"data"}, load_reductions=False, skip_misc=True)
            md = sd.meta_data
            if "Spatial_NN_Zone" not in md.columns:
                continue
            z_num = pd.to_numeric(md["Spatial_NN_Zone"], errors="coerce")
            has_xy = md["x_position"].notna() & md["y_position"].notna()
            if "Spatially_Placed" in md.columns:
                has_xy = has_xy & md["Spatially_Placed"].astype(bool)
            donors_col = md["donor"].astype(str)
            keep_mask = (
                has_xy
                & z_num.isin([1, 2, 3, 4, 5, 6])
                & (~donors_col.isin(exclude_donors))
            ).to_numpy()
            if not np.any(keep_mask):
                continue

            keep_idx = np.where(keep_mask)[0]
            # Map features (case-insensitive per author build_data_use) to required_genes indices
            src_rows = []
            dst_rows = []
            seen_dst = set()
            for fi, fname in enumerate(sd.features):
                di = req_upper.get(fname.upper())
                if di is not None and di not in seen_dst:
                    src_rows.append(fi)
                    dst_rows.append(di)
                    seen_dst.add(di)
            # Extract compact (n_req, n_keep) sparse matrix
            sub_csr = sd.data[:, keep_idx].tocsr()[src_rows, :]
            P = sp.csr_matrix(
                (np.ones(len(src_rows), dtype=np.float32), (dst_rows, np.arange(len(src_rows)))),
                shape=(n_req, len(src_rows)),
            )
            aligned_csc = (P @ sub_csr).tocsc()

            coords_k = md.iloc[keep_idx][["x_position", "y_position"]].to_numpy(dtype=np.float64)
            zones_k = z_num.iloc[keep_idx].to_numpy(dtype=np.int32)
            donors_k = donors_col.iloc[keep_idx].to_numpy()

            for d_name in np.unique(donors_k):
                dm = np.where(donors_k == d_name)[0]
                donor_chunks.setdefault(str(d_name), []).append(
                    (ctype, coords_k[dm], zones_k[dm], aligned_csc[:, dm])
                )
            del sd, aligned_csc

    donors_out: dict[str, dict] = {}
    for d_name in sorted(donor_chunks.keys()):
        chunks = donor_chunks[d_name]
        coords = np.vstack([c[1] for c in chunks])
        zones = np.concatenate([c[2] for c in chunks])
        mat = sp.hstack([c[3] for c in chunks], format="csc")
        ctypes_arr = np.concatenate([np.full(len(c[2]), c[0], dtype=object) for c in chunks])
        if len(zones) < 100:
            continue
        type_indices = {ct: np.where(ctypes_arr == ct)[0] for ct in CELL_TYPES}
        type_indices = {ct: idx for ct, idx in type_indices.items() if len(idx) > 0}
        donors_out[d_name] = {
            "coords": coords,
            "zones": zones,
            "data": mat,
            "type_indices": type_indices,
        }
    return donors_out


def run_spatial_lr_pipeline(
    data_dir: Path,
    radius_um: float = 200.0,
    trim: float = 0.10,
    min_pct_expr: float = 0.05,
    min_senders_per_zone: int = 5,
    n_shuffles: int = 200,
    shuffle_seed: int = 42,
    include_wm: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete 18-donor Zone 1 vs Zone 4 spatial LR pipeline.

    Returns ``(validated_df, stats_df, raw_df)`` where ``validated_df`` contains
    all robust interactions with ``FDR < 0.05`` and ``Robust_95 >= 0.5``.
    """
    inter_db, entity_to_genes, req_genes = load_cellchat_db(data_dir / "CellChatDB.human.rda")
    gene_to_row = {g: i for i, g in enumerate(req_genes)}
    donors_data = load_all_donors_lr_data(data_dir, req_genes, include_wm=include_wm)
    donor_names = sorted(donors_data.keys())

    # Pre-cache KD-trees and filtered DB per donor so the permutation null reuses them cleanly!
    donor_filtered_db: dict[str, pd.DataFrame] = {}
    donor_neighbors: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]]]] = {}
    donor_ent_expr: dict[str, tuple[list[str], dict[str, int], np.ndarray]] = {}

    raw_records: list[dict] = []

    for d_name in donor_names:
        dd = donors_data[d_name]
        zones = dd["zones"]
        coords = dd["coords"]
        mat = dd["data"]
        t_idx = dd["type_indices"]

        # Per-donor >= 5% detection filter across all 6 zones x 6 cell types (group size > 10)
        det = (mat > 0).tocsr()
        gene_max_pct = np.zeros(len(req_genes), dtype=np.float64)
        for ct, idx in t_idx.items():
            for z in (1, 2, 3, 4, 5, 6):
                iz = idx[zones[idx] == z]
                if len(iz) > 10:
                    pct = np.asarray(det[:, iz].mean(axis=1)).ravel()
                    gene_max_pct = np.maximum(gene_max_pct, pct)
        valid_genes = {req_genes[i] for i in np.where(gene_max_pct >= min_pct_expr)[0]}
        ent_ok = {e: all(g in valid_genes for g in gl) for e, gl in entity_to_genes.items()}
        f_mask = inter_db["ligand"].map(ent_ok).fillna(False) & inter_db["receptor"].map(ent_ok).fillna(False)
        db_d = inter_db[f_mask].reset_index(drop=True)
        donor_filtered_db[d_name] = db_d
        if len(db_d) == 0:
            continue

        all_ents = sorted(set(db_d["ligand"].tolist()) | set(db_d["receptor"].tolist()))
        ent_to_row = {e: i for i, e in enumerate(all_ents)}
        ent_expr = compute_entity_expr(all_ents, mat, gene_to_row, entity_to_genes)
        donor_ent_expr[d_name] = (all_ents, ent_to_row, ent_expr)

        # Build receiver cKDTrees once per donor
        r_trees = {
            ct: cKDTree(coords[idx]) for ct, idx in t_idx.items() if len(idx) >= 10
        }

        for s_type in CELL_TYPES:
            if s_type not in t_idx or len(t_idx[s_type]) < 10:
                continue
            s_all = t_idx[s_type]
            # Ligand nonzero mask over ALL senders of this type (matching [P2])
            lig_unique = db_d["ligand"].unique().tolist()
            lig_nz = {
                lg: bool(np.any(ent_expr[ent_to_row[lg], s_all] > 0.0)) for lg in lig_unique
            }
            s_zoned = s_all[(zones[s_all] == 1) | (zones[s_all] == 4)]
            if len(s_zoned) < 2:
                continue
            is_a = zones[s_zoned] == 1
            is_b = zones[s_zoned] == 4
            n_a, n_b = int(is_a.sum()), int(is_b.sum())
            has_a = n_a >= min_senders_per_zone
            has_b = n_b >= min_senders_per_zone
            if not (has_a or has_b):
                continue

            keep_db = db_d[db_d["ligand"].map(lig_nz)].reset_index(drop=True)
            if len(keep_db) == 0:
                continue
            lig_rows = np.array([ent_to_row[lg] for lg in keep_db["ligand"]], dtype=np.int32)
            rec_unique = keep_db["receptor"].unique().tolist()
            rec_u_to_col = {rc: i for i, rc in enumerate(rec_unique)}
            rec_cols = np.array([rec_u_to_col[rc] for rc in keep_db["receptor"]], dtype=np.int32)
            rec_ent_rows = np.array([ent_to_row[rc] for rc in rec_unique], dtype=np.int32)

            lk = ent_expr[lig_rows][:, s_zoned].astype(np.float64)  # (K, n_s)
            s_coords = coords[s_zoned]

            for r_type in CELL_TYPES:
                if r_type not in r_trees:
                    continue
                r_rows = t_idx[r_type]
                nn_raw = r_trees[r_type].query_ball_point(s_coords, r=radius_um)
                if s_type == r_type:
                    # Self-exclude sender cell from its own neighborhood
                    r_g2l = {int(g): loc for loc, g in enumerate(r_rows)}
                    nn_local = [
                        [nb for nb in nbs if nb != r_g2l.get(int(sg), -1)]
                        for sg, nbs in zip(s_zoned, nn_raw)
                    ]
                else:
                    nn_local = nn_raw

                donor_neighbors[(d_name, s_type, r_type)] = (s_zoned, is_a, is_b, nn_local)

                r_mat = ent_expr[rec_ent_rows][:, r_rows]
                pot = trimmed_mean_potentials(nn_local, r_mat, trim=trim)  # (n_s, n_rec_u)
                t_pk = pot[:, rec_cols].T  # (K, n_s)
                scores = lk * t_pk
                mean_a = scores[:, is_a].mean(axis=1) if has_a else np.full(len(keep_db), np.nan)
                mean_b = scores[:, is_b].mean(axis=1) if has_b else np.full(len(keep_db), np.nan)

                for k_i in range(len(keep_db)):
                    row_k = keep_db.iloc[k_i]
                    ma_v = float(mean_a[k_i])
                    mb_v = float(mean_b[k_i])
                    raw_records.append(
                        {
                            "Donor": d_name,
                            "Sender": s_type,
                            "Receiver": r_type,
                            "Interaction": row_k["interaction_name"],
                            "Ligand": row_k["ligand"],
                            "Receptor": row_k["receptor"],
                            "Pathway": row_k["pathway_name"],
                            "Annotation": row_k["annotation"],
                            "Mean_ZA": ma_v,
                            "Mean_ZB": mb_v,
                            "Delta_ZA_ZB": ma_v - mb_v,
                        }
                    )

    raw_df = pd.DataFrame(raw_records)

    # Paired t-tests across donors + BH FDR
    valid_raw = raw_df.dropna(subset=["Mean_ZA", "Mean_ZB"]).copy()
    grp_cols = ["Sender", "Receiver", "Interaction", "Ligand", "Receptor", "Pathway", "Annotation"]
    stat_rows = []
    for key, g in valid_raw.groupby(grp_cols, sort=False):
        n_d = len(g)
        za = g["Mean_ZA"].to_numpy(dtype=np.float64)
        zb = g["Mean_ZB"].to_numpy(dtype=np.float64)
        dl = za - zb
        if n_d >= 3 and np.std(dl, ddof=1) > 0.0:
            _, pval = stats.ttest_rel(za, zb)
            pval = float(pval)
        else:
            pval = np.nan
        stat_rows.append(
            dict(
                zip(grp_cols, key),
                N_Donors=n_d,
                Avg_ZA=float(za.mean()),
                Avg_ZB=float(zb.mean()),
                Mean_Delta=float(dl.mean()),
                SD_Delta=float(dl.std(ddof=1)) if n_d > 1 else np.nan,
                P_Value=pval,
            )
        )
    stats_df = pd.DataFrame(stat_rows)
    ok_p = stats_df["P_Value"].notna().to_numpy()
    stats_df["FDR"] = np.nan
    if np.any(ok_p):
        _, fdr_vals, _, _ = multipletests(stats_df.loc[ok_p, "P_Value"].to_numpy(), method="fdr_bh")
        stats_df.loc[ok_p, "FDR"] = fdr_vals

    # Step 2: Targeted 200-permutation within-donor null on all FDR < 0.05 pairs
    sig_df = stats_df[stats_df["FDR"] < 0.05].copy()
    if len(sig_df) == 0:
        return sig_df.assign(Donors_Tested=0, Pass_95=0, Robust_95=0.0), stats_df, raw_df

    sig_by_pair: dict[tuple[str, str], pd.DataFrame] = {
        (s, r): g.reset_index(drop=True) for (s, r), g in sig_df.groupby(["Sender", "Receiver"])
    }
    sender_list = sorted(sig_df["Sender"].unique().tolist())

    null_pass_counts: dict[tuple[str, str, str], list[int]] = {}
    for d_idx, d_name in enumerate(donor_names):
        if d_name not in donor_ent_expr:
            continue
        dd = donors_data[d_name]
        t_idx = dd["type_indices"]
        _, ent_to_row, ent_expr = donor_ent_expr[d_name]
        db_d_set = set(donor_filtered_db[d_name]["interaction_name"].tolist())

        for s_type in sender_list:
            if s_type not in t_idx:
                continue
            s_all = t_idx[s_type]
            # Check if we have a cached neighbor entry for any receiver of this sender
            any_key = next(
                (k for k in donor_neighbors if k[0] == d_name and k[1] == s_type), None
            )
            if any_key is None:
                continue
            s_zoned, is_a, is_b, _ = donor_neighbors[any_key]
            n_a, n_b = int(is_a.sum()), int(is_b.sum())
            if n_a < min_senders_per_zone or n_b < min_senders_per_zone:
                continue
            n_z = len(s_zoned)

            # One permutation matrix W (n_shuffles x n_zoned) per (donor, sender_type)
            rng = np.random.default_rng(shuffle_seed + (d_idx + 1) * 1000 + sender_list.index(s_type) + 1)
            W = np.full((n_shuffles, n_z), -1.0 / n_b, dtype=np.float64)
            for p_i in range(n_shuffles):
                perm_a = rng.choice(n_z, size=n_a, replace=False)
                W[p_i, perm_a] = 1.0 / n_a

            for r_type in CELL_TYPES:
                if (s_type, r_type) not in sig_by_pair:
                    continue
                if (d_name, s_type, r_type) not in donor_neighbors:
                    continue
                pair_df = sig_by_pair[(s_type, r_type)]
                # Apply same per-donor detection + nonzero ligand filter ([B4])
                keep_rows = []
                for idx_r, row_r in pair_df.iterrows():
                    if row_r["Interaction"] not in db_d_set:
                        continue
                    lg = row_r["Ligand"]
                    if lg not in ent_to_row:
                        continue
                    if not np.any(ent_expr[ent_to_row[lg], s_all] > 0.0):
                        continue
                    keep_rows.append(idx_r)
                if not keep_rows:
                    continue
                p_sub = pair_df.iloc[keep_rows].reset_index(drop=True)
                _, _, _, nn_local = donor_neighbors[(d_name, s_type, r_type)]
                r_rows = t_idx[r_type]

                rec_u = p_sub["Receptor"].unique().tolist()
                rec_u_map = {rc: i for i, rc in enumerate(rec_u)}
                rec_cols = np.array([rec_u_map[rc] for rc in p_sub["Receptor"]], dtype=np.int32)
                rec_ent_rows = np.array([ent_to_row[rc] for rc in rec_u], dtype=np.int32)
                lig_ent_rows = np.array([ent_to_row[lg] for lg in p_sub["Ligand"]], dtype=np.int32)

                r_mat = ent_expr[rec_ent_rows][:, r_rows]
                pot = trimmed_mean_potentials(nn_local, r_mat, trim=trim)  # (n_z, n_rec_u)
                lk_t = ent_expr[lig_ent_rows][:, s_zoned].T.astype(np.float64)  # (n_z, K)
                score_mat = lk_t * pot[:, rec_cols]  # (n_z, K)

                real_delta = score_mat[is_a].mean(axis=0) - score_mat[is_b].mean(axis=0)
                null_deltas = W @ score_mat  # (n_shuffles, K)
                null_95 = np.quantile(np.abs(null_deltas), 0.95, axis=0)
                passed = np.abs(real_delta) > null_95

                for k_i in range(len(p_sub)):
                    k_id = (s_type, r_type, str(p_sub.iloc[k_i]["Interaction"]))
                    rec_c = null_pass_counts.setdefault(k_id, [0, 0])
                    rec_c[0] += 1
                    rec_c[1] += int(passed[k_i])

    donors_tested = []
    pass_95 = []
    robust_95 = []
    for _, row in sig_df.iterrows():
        k_id = (str(row["Sender"]), str(row["Receiver"]), str(row["Interaction"]))
        nt, np95 = null_pass_counts.get(k_id, [0, 0])
        donors_tested.append(nt)
        pass_95.append(np95)
        robust_95.append(float(np95 / nt) if nt > 0 else 0.0)
    sig_df["Donors_Tested"] = donors_tested
    sig_df["Pass_95"] = pass_95
    sig_df["Robust_95"] = robust_95
    validated_df = sig_df[sig_df["Robust_95"] >= 0.5].copy().reset_index(drop=True)
    return validated_df, stats_df, raw_df
