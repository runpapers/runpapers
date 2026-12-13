# SPDX-License-Identifier: MIT
"""Shared clean-room helpers for Track B recipes (Figures 4C-4H, 5A-5F) of 10.1016/j.cell.2026.06.027."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Exact flat filenames inside $RP_DATA_DIR
FILES: dict[str, str] = {
    "wt_h5ad": "cellxgene_WT_labels.h5ad",
    "iso_h5ad": "cellxgene_ISO_labels.h5ad",
    "binned_iso": "binned_ISO_ccf.h5ad",
    "iso_barcodes": "raw_barcodes_ccf_isoform_samples.parquet",
    "cell_boundaries": "cell_boundaries.parquet",
    "mmc2": "1-s2.0-S0092867426007476-mmc2.xlsx",
    "mmc3": "1-s2.0-S0092867426007476-mmc3.xlsx",
    "mmc4": "1-s2.0-S0092867426007476-mmc4.xlsx",
    "mmc5": "1-s2.0-S0092867426007476-mmc5.xlsx",
    "mmc6": "1-s2.0-S0092867426007476-mmc6.csv",
    "bulk_gene_fpkm": "GSM9183702_gene_fpkm.xlsx",
    "bulk_tx_tpm": "GSM9797113_transcript_fpkm.csv.gz",
    "structure_graph": "structure_graph_1.json",
    "mgi_gaf": "mgi_2026-03-25.gaf.gz",
    "go_obo": "go-basic_2026-03-25.obo",
}

# Exact 22-cell-type order for Figures 4G and 4H dot plots (11 neuronal + 11 non-neuronal)
LR_CELLTYPE_ORDER: list[str] = [
    "Cortex IT Exc Neu",
    "Cortex non-IT Exc Neu",
    "Cortical subplate Neu",
    "Olfactory Area Neu",
    "Hippocampus Neu",
    "Thalamus Neu",
    "Hypothalamus Neu",
    "Midbrain Neu",
    "Cholinergic Neu",
    "Striatum Neu",
    "Inhibitory Neu",
    "Astrocytes",
    "Oligodendrocytes",
    "NFOLs",
    "OPCs",
    "Microglia",
    "Endothelial",
    "Pericytes",
    "SMCs",
    "VLMCs",
    "Ependymal",
    "Choroid Plexus",
]

# Mapping from cellxgene_WT_labels.h5ad obs['cell_label'] to the 22 LR cell-type groups
CELL_LABEL_TO_LR22: dict[str, str] = {
    "Cortex L2/3 IT": "Cortex IT Exc Neu",
    "Cortex L4/5 IT": "Cortex IT Exc Neu",
    "Cortex L5 IT": "Cortex IT Exc Neu",
    "Cortex L6 IT": "Cortex IT Exc Neu",
    "Cortex L2/3 RSP": "Cortex IT Exc Neu",
    "Cortex L4 RSP": "Cortex IT Exc Neu",
    "Cortex L5 ET": "Cortex non-IT Exc Neu",
    "Cortex L5 NP": "Cortex non-IT Exc Neu",
    "Cortex L6 CT": "Cortex non-IT Exc Neu",
    "Cortex 6b": "Cortex non-IT Exc Neu",
    "Cortex Subplate & Amygdalar Areas": "Cortical subplate Neu",
    "Cortex Olfactory Areas": "Olfactory Area Neu",
    "Hippocampus_CA1": "Hippocampus Neu",
    "Hippocampus_CA2-CA3": "Hippocampus Neu",
    "Hippocampus_DG": "Hippocampus Neu",
    "Hippocampus_IG": "Hippocampus Neu",
    "Thalamus": "Thalamus Neu",
    "Hypothalamus": "Hypothalamus Neu",
    "Midbrain": "Midbrain Neu",
    "Cholinergic_TH": "Cholinergic Neu",
    "Cholinergic_STR-HY": "Cholinergic Neu",
    "Striatum_D1": "Striatum Neu",
    "Striatum_D2": "Striatum Neu",
    "Striatum_LSr": "Striatum Neu",
    "Striatum_OT": "Striatum Neu",
    "Inhibitory_Pvalb": "Inhibitory Neu",
    "Inhibitory_Sst": "Inhibitory Neu",
    "Inhibitory_Lamp5": "Inhibitory Neu",
    "Inhibitory_Vip": "Inhibitory Neu",
    "Astrocytes": "Astrocytes",
    "Oligodendrocytes": "Oligodendrocytes",
    "NFOLs": "NFOLs",
    "OPCs": "OPCs",
    "Microglia": "Microglia",
    "Endothelial": "Endothelial",
    "Pericytes": "Pericytes",
    "SMCs": "SMCs",
    "VLMCs": "VLMCs",
    "Ependymal": "Ependymal",
    "Choroid Plexus": "Choroid Plexus",
}


def get_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).expanduser().resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def data_path(data_dir: Path, key: str) -> Path:
    p = data_dir / FILES[key]
    if not p.exists():
        raise FileNotFoundError(f"Required input {key!r} not found at {p}")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_metrics(out_dir: Path, metrics: dict[str, Any]) -> None:
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def read_xlsx_sheet(path: Path, sheet_name: str) -> list[list[Any]]:
    """Dependency-free pure-Python XLSX sheet reader via stdlib zipfile + XML."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{ns}si"):
                ss.append("".join(t.text or "" for t in si.iter(f"{ns}t")))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))}
        target = None
        for s in wb.findall(f".//{ns}sheet"):
            if s.attrib["name"] == sheet_name:
                rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                target = "xl/" + rmap[rid].lstrip("/")
                break
        if target is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {path.name}")
        def _col_idx(cell_ref: str) -> int:
            idx = 0
            for ch in cell_ref:
                if "A" <= ch <= "Z":
                    idx = idx * 26 + (ord(ch) - 64)
                elif "a" <= ch <= "z":
                    idx = idx * 26 + (ord(ch) - 96)
                else:
                    break
            return idx - 1

        rows: list[list[Any]] = []
        with zf.open(target) as sf:
            for _, elem in ET.iterparse(sf, events=("end",)):
                if elem.tag == f"{ns}row":
                    row: list[Any] = []
                    for c in elem.findall(f"{ns}c"):
                        ref = c.attrib.get("r", "")
                        ci = _col_idx(ref) if ref else len(row)
                        if ci > len(row):
                            row.extend([None] * (ci - len(row)))
                        t = c.attrib.get("t", "")
                        v = c.find(f"{ns}v")
                        val = v.text if v is not None else None
                        if t == "s" and val is not None:
                            val = ss[int(val)]
                        elif t == "inlineStr":
                            val = "".join(x.text or "" for x in c.iter(f"{ns}t"))
                        if ci < len(row):
                            row[ci] = val
                        else:
                            row.append(val)
                    rows.append(row)
                    elem.clear()
        return rows


def decode_isocortex_mask(annot_vals: np.ndarray, structure_graph_path: Path) -> np.ndarray:
    """Decode 1-based obs['annot'] into Allen CCFv3 IDs and return boolean Isocortex mask."""
    sg = json.loads(structure_graph_path.read_text(encoding="utf-8"))
    all_ids: list[int] = []
    iso_ids: set[int] = set()

    def walk(node: dict[str, Any], in_iso: bool = False) -> None:
        nid = int(node["id"])
        all_ids.append(nid)
        now_iso = in_iso or (nid == 315)
        if now_iso:
            iso_ids.add(nid)
        for ch in node.get("children", []):
            walk(ch, now_iso)

    walk(sg["msg"][0])
    sorted_ids = sorted(set(all_ids))
    n_ids = len(sorted_ids)
    annot_int = np.asarray(annot_vals, dtype=np.int64)
    return np.array(
        [(sorted_ids[a - 1] in iso_ids) if 1 <= a <= n_ids else False for a in annot_int],
        dtype=bool,
    )


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    idx = np.argsort(p)
    sp = p[idx]
    adj = np.minimum.accumulate((sp * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[idx] = np.minimum(adj, 1.0)
    return out


def scanpy_wilcoxon_de(
    X_log1p: Any,
    group_mask: np.ndarray,
    gene_names: np.ndarray,
    *,
    use_scanpy_lfc: bool = True,
    chunk_size: int = 1024,
) -> pd.DataFrame:
    """Exact Scanpy rank_genes_groups Wilcoxon (tie_correct=False) + BH adjustment.

    Accepts dense or scipy.sparse matrices and streams in gene chunks to keep peak RAM < 1.5 GB.
    Scanpy computes log2FC from expm1(mean(X_log1p)) per group (base e, pseudocount 1e-9).
    """
    from scipy import sparse
    from scipy.stats import norm, rankdata

    m1 = np.asarray(group_mask, dtype=bool)
    m2 = ~m1
    n1, n2 = int(m1.sum()), int(m2.sum())
    n_genes = X_log1p.shape[1]
    is_sp = sparse.issparse(X_log1p)
    if is_sp:
        X1_src = X_log1p[m1].tocsc()
        X2_src = X_log1p[m2].tocsc()
    else:
        X1_src = X_log1p[m1]
        X2_src = X_log1p[m2]

    lfc = np.empty(n_genes, dtype=np.float64)
    z = np.empty(n_genes, dtype=np.float64)
    mean_u = n1 * n2 / 2.0
    std_u = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)

    for start in range(0, n_genes, chunk_size):
        end = min(start + chunk_size, n_genes)
        if is_sp:
            c1 = X1_src[:, start:end].toarray().astype(np.float64, copy=False)
            c2 = X2_src[:, start:end].toarray().astype(np.float64, copy=False)
        else:
            c1 = np.asarray(X1_src[:, start:end], dtype=np.float64)
            c2 = np.asarray(X2_src[:, start:end], dtype=np.float64)
        if use_scanpy_lfc:
            mu1 = np.expm1(c1.mean(axis=0))
            mu2 = np.expm1(c2.mean(axis=0))
        else:
            mu1 = np.expm1(c1).mean(axis=0)
            mu2 = np.expm1(c2).mean(axis=0)
        lfc[start:end] = np.log2((mu1 + 1e-9) / (mu2 + 1e-9))

        c_ord = np.vstack([c1, c2])
        ranks = np.apply_along_axis(rankdata, 0, c_ord)
        r1 = ranks[:n1].sum(axis=0)
        u1 = r1 - n1 * (n1 + 1) / 2.0
        z[start:end] = (u1 - mean_u) / std_u

    pvals = 2.0 * norm.sf(np.abs(z))
    padj = bh_adjust(pvals)
    return pd.DataFrame(
        {
            "names": np.asarray(gene_names, dtype=str),
            "logfoldchanges": lfc,
            "scores": z,
            "pvals": pvals,
            "pvals_adj": padj,
        }
    )


def load_offline_go(obo_path: Path, gaf_path: Path) -> tuple[dict[str, dict[str, set[str]]], dict[str, set[str]]]:
    """Load immutable CC-BY-4.0 GO graph (is_a + part_of + *regulates*) and MGI annotations."""
    go_name: dict[str, str] = {}
    go_ns: dict[str, str] = {}
    alt_map: dict[str, str] = {}
    parents: dict[str, set[str]] = defaultdict(set)
    ns_map = {
        "biological_process": "GO:BP",
        "molecular_function": "GO:MF",
        "cellular_component": "GO:CC",
    }
    cur_id: str | None = None
    cur_obs = False
    with obo_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "[Term]":
                cur_id, cur_obs = None, False
            elif line.startswith("id: GO:"):
                cur_id = line[4:].strip()
            elif line.startswith("alt_id: GO:") and cur_id:
                alt_map[line[8:].strip()] = cur_id
            elif line.startswith("name: ") and cur_id:
                go_name[cur_id] = line[6:].strip().lower()
            elif line.startswith("namespace: ") and cur_id:
                go_ns[cur_id] = ns_map.get(line[11:].strip(), "")
            elif line == "is_obsolete: true":
                cur_obs = True
            elif line.startswith("is_a: GO:") and cur_id and not cur_obs:
                parents[cur_id].add(line[6:].split("!")[0].strip())
            elif line.startswith("relationship: ") and cur_id and not cur_obs:
                parts = line[14:].split()
                if len(parts) >= 2 and (parts[0] == "part_of" or "regulates" in parts[0]):
                    parents[cur_id].add(parts[1])

    anc: dict[str, set[str]] = {}

    def get_anc(gid: str) -> set[str]:
        if gid in anc:
            return anc[gid]
        s = {gid}
        for p in parents.get(gid, ()):
            s |= get_anc(p)
        anc[gid] = s
        return s

    for gid in go_name:
        get_anc(gid)

    direct: dict[str, set[str]] = defaultdict(set)
    with gzip.open(gaf_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("!"):
                continue
            cols = line.split("\t")
            if len(cols) < 9:
                continue
            if "NOT" in cols[3].split("|") or cols[6] == "ND":
                continue
            sym = cols[2].strip().upper()
            gid = alt_map.get(cols[4].strip(), cols[4].strip())
            if sym and gid in go_name:
                direct[gid].add(sym)

    terms_by_dom: dict[str, dict[str, set[str]]] = defaultdict(dict)
    dom_genes: dict[str, set[str]] = defaultdict(set)
    for gid, gs in direct.items():
        for a in anc.get(gid, (gid,)):
            dom = go_ns.get(a, "")
            nm = go_name.get(a, "")
            if dom and nm:
                if nm not in terms_by_dom[dom]:
                    terms_by_dom[dom][nm] = set()
                terms_by_dom[dom][nm] |= gs
                dom_genes[dom] |= gs
    return terms_by_dom, dom_genes


def offline_go_enrichment(
    query_genes: list[str],
    terms_by_dom: dict[str, dict[str, set[str]]],
    dom_genes: dict[str, set[str]],
    *,
    max_term_size: int = 3500,
    method: str = "gscs",
    n_sim: int = 400,
    seed: int = 0,
    null_min_size: int = 5,
    null_max_size: int = 2000,
) -> dict[str, dict[str, Any]]:
    """Run hypergeometric overrepresentation with deterministic vectorized g:SCS (or BH) per GO aspect.

    In g:SCS mode (Reimand et al. 2007 / Kolberg et al. 2023), for each GO aspect (BP, MF, CC),
    a seeded Monte Carlo null of `n_sim` random annotated-gene queries of size Q estimates the 5th
    percentile t_05 of min_t p_raw(t) across terms in [null_min_size, null_max_size), yielding
    effective independent test count M_eff = 0.05 / t_05 and p_adj = min(1.0, p_raw * M_eff).
    """
    from scipy import sparse
    from scipy.stats import hypergeom

    qu = {g.upper() for g in query_genes}
    results: dict[str, dict[str, Any]] = {}
    for dom in ("GO:BP", "GO:MF", "GO:CC"):
        U_sorted = sorted(dom_genes[dom])
        N = len(U_sorted)
        g2i = {g: i for i, g in enumerate(U_sorted)}
        Qs = qu & dom_genes[dom]
        Q = len(Qs)
        nms: list[str] = []
        Ts: list[int] = []
        ks: list[int] = []
        rows: list[int] = []
        cols: list[int] = []
        for nm, gs in terms_by_dom[dom].items():
            T = len(gs)
            if T == 0 or T >= N:
                continue
            ti = len(nms)
            nms.append(nm)
            Ts.append(T)
            ks.append(len(Qs & gs))
            if method == "gscs" and null_min_size <= T < null_max_size:
                for g in gs:
                    rows.append(g2i[g])
                    cols.append(ti)
        T_arr = np.asarray(Ts, dtype=np.int64)
        k_arr = np.asarray(ks, dtype=np.int64)
        p_raw = np.ones(len(k_arr), dtype=np.float64)
        nz = k_arr > 0
        if nz.any():
            p_raw[nz] = hypergeom.sf(k_arr[nz] - 1, N, T_arr[nz], Q)

        p_bh = np.ones_like(p_raw)
        if nz.any():
            p_bh[nz] = bh_adjust(p_raw[nz])

        m_eff = float(int(nz.sum()))
        if method == "gscs" and Q > 0 and len(rows) > 0:
            # Restrict sparse incidence matrix to non-empty null terms in [null_min_size, null_max_size)
            keep_null = (T_arr >= null_min_size) & (T_arr < null_max_size)
            M_full = sparse.csc_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(N, len(T_arr)))
            M_null = M_full[:, keep_null]
            T_null = T_arr[keep_null]
            rng = np.random.default_rng(seed)
            q_rows = np.repeat(np.arange(n_sim, dtype=np.int32), Q)
            q_cols = np.concatenate([rng.choice(N, size=Q, replace=False).astype(np.int32) for _ in range(n_sim)])
            Q_mat = sparse.csr_matrix((np.ones(len(q_rows), dtype=np.int32), (q_rows, q_cols)), shape=(n_sim, N))
            K_mat = (Q_mat @ M_null).tocsr()
            min_ps = np.ones(n_sim, dtype=np.float64)
            for s in range(n_sim):
                p0, p1 = K_mat.indptr[s], K_mat.indptr[s + 1]
                if p1 > p0:
                    ci = K_mat.indices[p0:p1]
                    kv = K_mat.data[p0:p1]
                    t_sub = T_null[ci]
                    exp_k = Q * t_sub / N
                    cand = (kv >= 2) & (kv > exp_k + 2.0 * np.sqrt(np.maximum(exp_k, 0.05)))
                    if cand.any():
                        min_ps[s] = float(hypergeom.sf(kv[cand] - 1, N, t_sub[cand], Q).min())
                    else:
                        min_ps[s] = float(hypergeom.sf(kv - 1, N, t_sub, Q).min())
            t05 = float(np.quantile(min_ps, 0.05))
            m_eff = 0.05 / max(t05, 1e-300)
            p_adj = np.minimum(1.0, p_raw * m_eff)
        else:
            p_adj = p_bh

        for nm, T_i, k_i, pr, pa, pbh in zip(nms, T_arr, k_arr, p_raw, p_adj, p_bh):
            results[nm] = {
                "domain": dom,
                "term_size": int(T_i),
                "intersection_size": int(k_i),
                "query_size": Q,
                "domain_size": N,
                "m_eff_domain": round(float(m_eff), 2),
                "p_raw": float(pr),
                "p_adj": float(pa),
                "p_adj_bh": float(pbh),
                "neg_log10_padj": round(-math.log10(max(float(pa), 1e-300)), 4),
                "passes_lt2000": bool(int(T_i) < 2000),
                "passes_lt_max": bool(int(T_i) < max_term_size),
            }
    return results


def compute_lr_neighbors_per_sample(
    obs_df: pd.DataFrame,
    lig_expr: np.ndarray,
    rec_expr: np.ndarray,
    radius_um: float = 100.0,
) -> dict[str, Any]:
    """Compute exact 100-um ligand-receptor colocalization per sample excluding self-pairs."""
    from scipy.spatial import cKDTree

    lig_pos = np.asarray(lig_expr, dtype=np.float64) > 0.0
    rec_pos = np.asarray(rec_expr, dtype=np.float64) > 0.0
    n_cells = len(obs_df)
    rec_lig_nb_count = np.zeros(n_cells, dtype=np.int32)

    total_l2r = 0
    total_r2l = 0
    pairs_rec_idx: list[int] = []
    pairs_lig_idx: list[int] = []

    samples = obs_df["sample"].values
    xy = obs_df[["global_x", "global_y"]].values.astype(np.float64)

    for s in np.unique(samples):
        m_s = samples == s
        idx_s = np.where(m_s)[0]
        l_idx = idx_s[lig_pos[idx_s]]
        r_idx = idx_s[rec_pos[idx_s]]
        if len(l_idx) == 0 or len(r_idx) == 0:
            continue
        t_l = cKDTree(xy[l_idx])
        t_r = cKDTree(xy[r_idx])

        # For each receptor+ cell, find ligand+ neighbors within 100 um (excluding self!)
        nbs_l = t_l.query_ball_point(xy[r_idx], r=radius_um)
        for ri_local, nl in enumerate(nbs_l):
            r_glob = int(r_idx[ri_local])
            kept_l = [int(l_idx[j]) for j in nl if int(l_idx[j]) != r_glob]
            cnt = len(kept_l)
            rec_lig_nb_count[r_glob] = cnt
            if cnt > 0:
                total_r2l += 1
            if cnt >= 5:
                for lg in kept_l:
                    pairs_rec_idx.append(r_glob)
                    pairs_lig_idx.append(lg)

        # For each ligand+ cell, check if >= 1 receptor+ neighbor exists (excluding self!)
        nbs_r = t_r.query_ball_point(xy[l_idx], r=radius_um)
        for li_local, nr in enumerate(nbs_r):
            l_glob = int(l_idx[li_local])
            if any(int(r_idx[j]) != l_glob for j in nr):
                total_l2r += 1

    tot_l = int(lig_pos.sum())
    tot_r = int(rec_pos.sum())
    score = (total_l2r + total_r2l) / (tot_l + tot_r) if (tot_l + tot_r) > 0 else 0.0
    return {
        "total_ligand_cells": tot_l,
        "total_receptor_cells": tot_r,
        "total_l_to_r": total_l2r,
        "total_r_to_l": total_r2l,
        "colocalization_score": score,
        "rec_lig_nb_count": rec_lig_nb_count,
        "pairs_rec_idx": np.asarray(pairs_rec_idx, dtype=np.int64),
        "pairs_lig_idx": np.asarray(pairs_lig_idx, dtype=np.int64),
    }


def load_iso_codebook_and_probes(mmc2_path: Path, mmc3_path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """Return (iso2gene, iso2tname, probe_count) for non-blank ISO_Codebook_3 transcripts."""
    cb3 = read_xlsx_sheet(mmc2_path, "ISO_Codebook_3")
    iso2tname: dict[str, str] = {}
    iso2gene: dict[str, str] = {}
    for r in cb3[1:]:
        if r and r[0] and str(r[0]).startswith("ENSMUST"):
            eid = str(r[0]).strip()
            iso2tname[eid] = str(r[1] or "").strip() if len(r) > 1 else ""
            iso2gene[eid] = str(r[2] or "").strip() if len(r) > 2 else ""

    p3 = read_xlsx_sheet(mmc3_path, "Codebook_3 encoding ISO")
    col_iso = next(i for i, v in enumerate(p3[1]) if v and "ENSMUST" in str(v))
    probe_cnt: dict[str, int] = defaultdict(int)
    for r in p3[1:]:
        if len(r) > col_iso and r[col_iso]:
            eid = str(r[col_iso]).split("_")[0].split(".")[0].strip()
            probe_cnt[eid] += 1
    return iso2gene, iso2tname, dict(probe_cnt)


def sum_h5ad_csr_by_sample(
    h5_path: Path,
    sample_values: np.ndarray,
    n_vars: int,
    target_samples: list[int] | None = None,
    row_chunk: int = 20000,
) -> dict[int, np.ndarray]:
    """Stream CSR X from an h5ad file via h5py and return per-sample gene totals (<300 MB RAM)."""
    import h5py

    uniq = sorted({int(x) for x in sample_values}) if target_samples is None else sorted(set(target_samples))
    sums = {s: np.zeros(n_vars, dtype=np.float64) for s in uniq}
    samp_int = np.asarray(sample_values, dtype=np.int64)
    n_obs = len(samp_int)

    with h5py.File(h5_path, "r") as f:
        indptr = f["X/indptr"][:]
        ds_data = f["X/data"]
        ds_indices = f["X/indices"]
        for s in uniq:
            rows = np.where(samp_int == s)[0]
            if len(rows) == 0:
                continue
            # Group contiguous row spans or process in chunks of row_chunk
            for k0 in range(0, len(rows), row_chunk):
                r_blk = rows[k0 : k0 + row_chunk]
                # Fast path if contiguous (samples in binned_ISO_ccf.h5ad are stored contiguously!)
                if len(r_blk) == (r_blk[-1] - r_blk[0] + 1):
                    p0, p1 = int(indptr[r_blk[0]]), int(indptr[r_blk[-1] + 1])
                    if p1 > p0:
                        idx = ds_indices[p0:p1]
                        dat = ds_data[p0:p1].astype(np.float64, copy=False)
                        sums[s] += np.bincount(idx, weights=dat, minlength=n_vars)
                else:
                    for r_i in r_blk:
                        p0, p1 = int(indptr[r_i]), int(indptr[r_i + 1])
                        if p1 > p0:
                            idx = ds_indices[p0:p1]
                            dat = ds_data[p0:p1].astype(np.float64, copy=False)
                            sums[s] += np.bincount(idx, weights=dat, minlength=n_vars)
    return sums
