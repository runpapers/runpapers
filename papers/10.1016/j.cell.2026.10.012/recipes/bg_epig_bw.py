"""Pure-Python bigWig, 447-way Cactus conservation, and UCSC chain liftover helpers
for Figure 4D, 4E, and 4G recipes of Johansen et al., Cell 2026 (DOI: 10.1016/j.cell.2026.10.012).

Imported ONLY by fig4d.py, fig4e.py, and fig4g.py so bg_epig.py remains unchanged.
Reads all inputs from a flat $RP_DATA_DIR with zero external host CLI binaries."""
from __future__ import annotations

import concurrent.futures
import gzip
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

from bg_epig import PUBLISHED_GROUP_ORDER, calc_gini_2d, canon_group

# Five human bigWigs already declared with unprefixed filenames in pack.toml
EXISTING_HUMAN_BW_FILES: tuple[str, ...] = (
    "STR_D2_SMYD2-HTR7_SPN.bw",
    "STRd_D2_Striosome_SPN.bw",
    "STRd_D2_Matrix_SPN.bw",
    "STR_D1D2_eSPN.bw",
    "GPe_MEIS2-SOX6_GABA.bw",
)


def find_species_bigwigs(species: str, d: Path) -> list[tuple[str, Path]]:
    """Discover flat species ATAC Group bigWigs in $RP_DATA_DIR.

    Returns sorted list of (original_stem, path) pairs.
    For human: combines the 5 existing unprefixed pack.toml bigWigs with all
    atac_human_<Stem>.bw files. For macaque/marmoset: collects atac_<species>_<Stem>.bw."""
    prefix = f"atac_{species}_"
    by_stem: dict[str, Path] = {}
    if species == "human":
        for fname in EXISTING_HUMAN_BW_FILES:
            p = d / fname
            if p.exists():
                by_stem[fname[:-3]] = p
    for p in sorted(d.glob(f"{prefix}*.bw")):
        stem = p.name[len(prefix) : -3]
        if stem not in by_stem:
            by_stem[stem] = p

    expected_min = {"human": 59, "macaque": 58, "marmoset": 51}.get(species, 1)
    if len(by_stem) < expected_min:
        raise FileNotFoundError(
            f"Expected at least {expected_min} flat {species} ATAC bigWigs in {d} "
            f"(matching {prefix}<Stem>.bw"
            + (" plus the 5 existing human bigWigs" if species == "human" else "")
            + f"), found {len(by_stem)}."
        )
    return sorted(by_stem.items())


def _prep_chrom_groups(
    peaks_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group peak indices, starts, and ends by chromosome sorted by start coordinate."""
    groups: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    p_s = peaks_df["start"].values.astype(np.int64)
    p_e = peaks_df["end"].values.astype(np.int64)
    for ch, idx in peaks_df.groupby("chrom", sort=False).indices.items():
        s = p_s[idx]
        ord_i = np.argsort(s, kind="mergesort")
        groups[str(ch)] = (idx[ord_i].astype(np.int64), s[ord_i], p_e[idx[ord_i]])
    return groups


def _extract_single_bw_worker(
    args: tuple[str, str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], int, int],
) -> tuple[str, np.ndarray]:
    """Compute exact mean0 over all peaks in a bigWig via chunked bw.values(numpy=True) + cumsum."""
    stem, bw_path, chrom_groups, n_peaks, chunk_bp = args
    out = np.zeros(n_peaks, dtype=np.float64)
    with pyBigWig.open(bw_path) as bw:
        bw_ch = bw.chroms()
        for ch, (ridx, p_s, p_e) in chrom_groups.items():
            clen = bw_ch.get(ch)
            if clen is None:
                continue
            cs = np.minimum(p_s, clen - 1)
            ce = np.minimum(p_e, clen)
            valid = ce > cs
            if not valid.any():
                continue
            ridx_v = ridx[valid]
            cs_v = cs[valid]
            ce_v = ce[valid]
            plen = (ce_v - cs_v).astype(np.float64)
            max_w = int((ce_v - cs_v).max()) + 1
            min_pos = int(cs_v[0])
            max_pos = int(ce_v.max())

            for c0 in range(min_pos, max_pos, chunk_bp):
                c1 = min(c0 + chunk_bp, max_pos)
                hi = int(np.searchsorted(cs_v, c1, side="left"))
                lo = int(np.searchsorted(cs_v, max(0, c0 - max_w), side="left"))
                if hi <= lo:
                    continue
                sub_s = cs_v[lo:hi]
                sub_e = ce_v[lo:hi]
                sub_r = ridx_v[lo:hi]
                sub_l = plen[lo:hi]
                as_ = np.maximum(sub_s, c0)
                ae_ = np.minimum(sub_e, c1)
                ov_m = ae_ > as_
                if not ov_m.any():
                    continue
                as_ = as_[ov_m]
                ae_ = ae_[ov_m]
                sub_r = sub_r[ov_m]
                sub_l = sub_l[ov_m]

                arr = bw.values(ch, c0, c1, numpy=True)
                if arr is None or len(arr) == 0:
                    continue
                np.nan_to_num(arr, copy=False, nan=0.0)
                pref = np.empty(len(arr) + 1, dtype=np.float64)
                pref[0] = 0.0
                np.cumsum(arr, dtype=np.float64, out=pref[1:])
                integ = pref[ae_ - c0] - pref[as_ - c0]
                np.add.at(out, sub_r, integ / sub_l)
    return stem, out.astype(np.float32)


def crested_normalize_peaks(
    mat: np.ndarray,
    top_k_percent: float = 0.03,
    gini_std_threshold: float = 1.0,
) -> np.ndarray:
    """Exact vectorized crested.pp.normalize_peaks(top_k_percent=0.03, gini_std_threshold=1.0)."""
    M = np.nan_to_num(mat, nan=0.0).astype(np.float64)
    gini_all = calc_gini_2d(M)
    gini_thr = float(gini_all.mean() - gini_std_threshold * gini_all.std())
    top_means = np.empty(M.shape[1], dtype=np.float64)
    for ci in range(M.shape[1]):
        col = M[:, ci]
        pos = np.where(col > 0.0)[0]
        k = int(len(pos) * top_k_percent)
        if k < 1:
            top_means[ci] = 1.0
            continue
        top_idx = pos[np.argpartition(col[pos], -k)[-k:]]
        low = gini_all[top_idx] < gini_thr
        top_means[ci] = (
            float(col[top_idx[low]].mean())
            if low.sum() > 0
            else float(col[top_idx].mean())
        )
    weights = float(top_means.max()) / np.maximum(top_means, 1e-12)
    return (M * weights[None, :]).astype(np.float32)


def extract_species_crested_matrix(
    species: str,
    peaks_df: pd.DataFrame,
    d: Path,
    drop_groups: set[str] | None = None,
    max_workers: int | None = None,
    chunk_bp: int = 20_000_000,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract continuous CREsted-normalized accessibility and Gini across all species bigWigs.

    Returns (groups_ordered, norm_X [n_peaks x n_groups float32], gini [n_peaks float32])."""
    bw_items = find_species_bigwigs(species, d)
    drop = drop_groups or set()
    filtered = [(stem, p) for stem, p in bw_items if canon_group(stem) not in drop]
    chrom_groups = _prep_chrom_groups(peaks_df)
    n_peaks = len(peaks_df)
    n_w = max_workers or min(12, os.cpu_count() or 4)
    tasks = [(stem, str(p), chrom_groups, n_peaks, chunk_bp) for stem, p in filtered]

    raw_cols: dict[str, np.ndarray] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        for stem, vals in ex.map(_extract_single_bw_worker, tasks):
            raw_cols[canon_group(stem)] = vals

    # Spot-check exactness on first bigWig against direct pyBigWig.values() on 200 random peaks
    chk_stem, chk_path = filtered[0]
    chk_vals = raw_cols[canon_group(chk_stem)]
    rng = np.random.default_rng(0)
    with pyBigWig.open(str(chk_path)) as bw0:
        bw_ch = bw0.chroms()
        v_idx = np.where(peaks_df["chrom"].isin(bw_ch).values)[0]
        samp = rng.choice(v_idx, size=min(200, len(v_idx)), replace=False)
        ref = np.zeros(len(samp), dtype=np.float64)
        for j, idx in enumerate(samp):
            ch = str(peaks_df["chrom"].iat[idx])
            s = int(peaks_df["start"].iat[idx])
            e = min(int(peaks_df["end"].iat[idx]), bw_ch[ch])
            if e > s:
                ref[j] = float(np.nan_to_num(bw0.values(ch, s, e, numpy=True), nan=0.0).mean())
    r_chk = float(np.corrcoef(chk_vals[samp].astype(np.float64), ref)[0, 1])
    if r_chk < 0.9999:
        raise RuntimeError(f"BigWig extraction self-check failed ({chk_stem}): r={r_chk:.6f}")

    groups = [g for g in PUBLISHED_GROUP_ORDER if g in raw_cols]
    raw_X = np.column_stack([raw_cols[g] for g in groups]).astype(np.float32)
    norm_X = crested_normalize_peaks(raw_X, top_k_percent=0.03, gini_std_threshold=1.0)
    gini = calc_gini_2d(norm_X).astype(np.float32)
    return groups, norm_X, gini


# ---------------------------------------------------------------------------
# Pure-Python 447-mammal Cactus phylogenetic evolutionary distance
# (matching phylo_tree_full_traversal.py on cactus447waySummary.bb + hg38.447way.nh.txt)
# ---------------------------------------------------------------------------
def parse_newick_447way(
    nh_path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse UCSC hg38.447way.nh.txt into normalized leaf + internal branch weights and clade masks."""
    txt = nh_path.read_text().strip()
    pos = [0]
    nodes: list[dict] = []

    def skip_ws() -> None:
        while pos[0] < len(txt) and txt[pos[0]] in " \t\n\r":
            pos[0] += 1

    def parse_node() -> int:
        skip_ws()
        children = []
        if pos[0] < len(txt) and txt[pos[0]] == "(":
            pos[0] += 1
            while True:
                children.append(parse_node())
                skip_ws()
                if pos[0] < len(txt) and txt[pos[0]] == ",":
                    pos[0] += 1
                elif pos[0] < len(txt) and txt[pos[0]] == ")":
                    pos[0] += 1
                    break
                else:
                    break
        skip_ws()
        s0 = pos[0]
        while pos[0] < len(txt) and txt[pos[0]] not in ":,(); \t\n\r":
            pos[0] += 1
        name = txt[s0:pos[0]]
        skip_ws()
        bl = 0.0
        if pos[0] < len(txt) and txt[pos[0]] == ":":
            pos[0] += 1
            skip_ws()
            b0 = pos[0]
            while pos[0] < len(txt) and txt[pos[0]] not in ",(); \t\n\r":
                pos[0] += 1
            try:
                bl = float(txt[b0:pos[0]])
            except ValueError:
                bl = 0.0
        nid = len(nodes)
        nodes.append({"name": name, "bl": bl, "children": children})
        return nid

    parse_node()
    leaves: list[str] = []
    leaf_bls: list[float] = []
    nid_to_leaf: dict[int, int] = {}
    for nid, nd in enumerate(nodes):
        if not nd["children"]:
            nid_to_leaf[nid] = len(leaves)
            leaves.append(nd["name"])
            leaf_bls.append(nd["bl"])

    n_leaves = len(leaves)
    hg38_idx = leaves.index("hg38") if "hg38" in leaves else leaves.index("Homo_sapiens")

    def get_desc(nid: int) -> list[int]:
        nd = nodes[nid]
        if not nd["children"]:
            return [nid_to_leaf[nid]]
        res = []
        for ch in nd["children"]:
            res.extend(get_desc(ch))
        return res

    tot_bl = sum(nd["bl"] for nd in nodes)
    leaf_bl_norm = np.array(leaf_bls, dtype=np.float64) / tot_bl
    int_bls, int_mat_rows, int_has_hg38 = [], [], []
    for nid, nd in enumerate(nodes):
        if nd["children"] and nd["bl"] > 0:
            desc = get_desc(nid)
            row = np.zeros(n_leaves, dtype=np.int16)
            row[desc] = 1
            int_bls.append(nd["bl"] / tot_bl)
            int_mat_rows.append(row)
            int_has_hg38.append(bool(row[hg38_idx]))

    return (
        leaves,
        leaf_bl_norm,
        np.array(int_bls, dtype=np.float64),
        np.vstack(int_mat_rows),
        np.array(int_has_hg38, dtype=bool),
        hg38_idx,
    )


def _score_cactus447_chunk(
    args: tuple[
        list[tuple[str, int, int]],
        str,
        dict[str, int],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
    ],
) -> np.ndarray:
    """Compute branch-length-weighted 447-mammal Steiner-tree evo_distance on a chunk of hg38 intervals."""
    coords, bb_path, sp_to_i, leaf_bl_norm, int_bl_norm, int_mat, int_has_hg38, hg38_idx = args
    n = len(coords)
    n_leaves = len(leaf_bl_norm)
    out = np.full(n, float(leaf_bl_norm[hg38_idx]), dtype=np.float32)

    with pyBigWig.open(bb_path) as bb:
        bb_ch = set(bb.chroms().keys())
        for i, (ch, s, e) in enumerate(coords):
            if ch not in bb_ch:
                continue
            ents = bb.entries(ch, int(s), int(e))
            if not ents:
                continue
            plen = max(int(e) - int(s), 1)
            thr = 0.90 * plen
            cov: dict[int, int] = defaultdict(int)
            for es, ee, rest in ents:
                ov = min(ee, e) - max(es, s)
                if ov <= 0:
                    continue
                parts = rest.split("\t")
                # Exclude missing/unsequenced gap ('n'/'N') bridging entries; keep unweighted syntenic span
                if len(parts) >= 4 and (parts[2].lower() == "n" or parts[3].lower() == "n"):
                    continue
                si = sp_to_i.get(parts[0])
                if si is not None:
                    cov[si] += ov

            mask = np.zeros(n_leaves, dtype=bool)
            mask[hg38_idx] = True
            for si, bp in cov.items():
                if bp >= thr:
                    mask[si] = True
            total_al = int(mask.sum())
            if total_al <= 1:
                continue
            in_cnt = int_mat @ mask.astype(np.int16)
            spanned = np.where(int_has_hg38, (total_al - in_cnt) > 0, in_cnt > 0)
            out[i] = float(leaf_bl_norm[mask].sum() + int_bl_norm[spanned].sum())
    return out


def score_cactus447_evodist(
    bb_path: Path,
    nh_path: Path,
    coords: list[tuple[str, int, int]],
    max_workers: int | None = None,
) -> np.ndarray:
    """Score 447-mammal phylogenetic evo_distance across leaf + internal branches from cactus447waySummary.bb."""
    leaves, leaf_bl_norm, int_bl_norm, int_mat, int_has_hg38, hg38_idx = parse_newick_447way(nh_path)
    sp_to_i = {s: i for i, s in enumerate(leaves)}
    n = len(coords)
    n_w = min(max_workers or min(16, os.cpu_count() or 4), max(1, n // 500))
    if n_w <= 1:
        return _score_cactus447_chunk(
            (coords, str(bb_path), sp_to_i, leaf_bl_norm, int_bl_norm, int_mat, int_has_hg38, hg38_idx)
        ).astype(np.float64)

    chunks = [coords[i::n_w] for i in range(n_w)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        res_chunks = list(
            ex.map(
                _score_cactus447_chunk,
                [
                    (c, str(bb_path), sp_to_i, leaf_bl_norm, int_bl_norm, int_mat, int_has_hg38, hg38_idx)
                    for c in chunks
                ],
            )
        )
    out = np.empty(n, dtype=np.float64)
    for w_i, rc in enumerate(res_chunks):
        out[w_i::n_w] = rc
    return out


# ---------------------------------------------------------------------------
# Pure-Python / NumPy UCSC .over.chain.gz coordinate liftover (zero CLI binaries)
# ---------------------------------------------------------------------------
def _parse_chain_by_tchrom(
    chain_gz: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    """Parse UCSC .over.chain.gz into per-source-chrom gapless alignment block arrays sorted by tStart."""
    qchr_to_id: dict[str, int] = {}
    qchr_list: list[str] = []
    per_t: dict[str, list[tuple[int, int, int, int, int, int, int, int]]] = defaultdict(list)
    chain_idx = 0
    with gzip.open(chain_gz, "rt") as f:
        in_chain = False
        t_name = ""
        t_pos = 0
        q_pos = 0
        q_size = 0
        q_neg = 0
        q_cid = 0
        score = 0
        for line in f:
            if not line or line[0] == "\n" or line[0] == "#":
                continue
            if line.startswith("chain "):
                p = line.split()
                score = int(p[1])
                t_name = p[2]
                t_pos = int(p[5])
                q_name = p[7]
                q_size = int(p[8])
                q_neg = 1 if p[9] == "-" else 0
                q_pos = int(p[10])
                q_cid = qchr_to_id.get(q_name)
                if q_cid is None:
                    q_cid = len(qchr_list)
                    qchr_to_id[q_name] = q_cid
                    qchr_list.append(q_name)
                chain_idx += 1
                in_chain = True
            elif in_chain:
                p = line.split()
                sz = int(p[0])
                per_t[t_name].append((t_pos, t_pos + sz, q_pos, q_size, q_neg, q_cid, chain_idx, score))
                if len(p) == 3:
                    t_pos += sz + int(p[1])
                    q_pos += sz + int(p[2])
                else:
                    in_chain = False

    out = {}
    for t_name, blks in per_t.items():
        blks.sort(key=lambda x: x[0])
        n = len(blks)
        b_ts = np.fromiter((b[0] for b in blks), dtype=np.int64, count=n)
        b_te = np.fromiter((b[1] for b in blks), dtype=np.int64, count=n)
        b_qp = np.fromiter((b[2] for b in blks), dtype=np.int64, count=n)
        b_qsz = np.fromiter((b[3] for b in blks), dtype=np.int64, count=n)
        b_qneg = np.fromiter((b[4] for b in blks), dtype=np.int8, count=n)
        b_qcid = np.fromiter((b[5] for b in blks), dtype=np.int32, count=n)
        b_cid = np.fromiter((b[6] for b in blks), dtype=np.int32, count=n)
        b_score = np.fromiter((b[7] for b in blks), dtype=np.int64, count=n)
        b_max_te = np.maximum.accumulate(b_te)
        out[t_name] = (b_ts, b_te, b_qp, b_qsz, b_qneg, b_qcid, b_cid, b_score, b_max_te, qchr_list)
    return out


def liftover_peaks_to_hg38(
    species: str,
    sp_peaks: pd.DataFrame,
    h_peaks: pd.DataFrame,
    chain_gz: Path,
    alias_file: Path,
    min_match: float = 0.5,
    min_overlap_bp: int = 250,
) -> pd.DataFrame:
    """Pure-Python/NumPy UCSC .over.chain.gz liftover (-minMatch=0.5) + >=250 bp overlap with hg38 cCREs."""
    alias = pd.read_csv(alias_file, sep="\t", comment="#", header=None)
    lut: dict[str, str] = {}
    for _, r in alias.iterrows():
        t_ch = str(r.iloc[0])
        lut[t_ch] = t_ch
        for v in r.iloc[1:]:
            if pd.notna(v):
                lut[str(v)] = t_ch

    def _map(c: str) -> str:
        s = str(c)
        if s in lut:
            return lut[s]
        if species == "marmoset" and "NW_" in s:
            m = re.search(r"(NW_\d+)v(\d+)", s)
            if m:
                return f"{m.group(1)}.{m.group(2)}"
        return s

    chain_chroms = sp_peaks["chrom"].map(_map).values
    p_s = sp_peaks["start"].values.astype(np.int64)
    p_e = sp_peaks["end"].values.astype(np.int64)
    p_ids = sp_peaks["peak_id"].values
    chains = _parse_chain_by_tchrom(chain_gz)

    h_by_ch: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    hs_all = h_peaks["start"].values.astype(np.int64)
    he_all = h_peaks["end"].values.astype(np.int64)
    hids_all = h_peaks["peak_id"].values
    for ch, idx in h_peaks.groupby("chrom", sort=False).indices.items():
        s = hs_all[idx]
        ord_i = np.argsort(s, kind="mergesort")
        h_by_ch[str(ch)] = (s[ord_i], he_all[idx[ord_i]], hids_all[idx[ord_i]], int((he_all[idx] - s).max()) + 1)

    lifted_qchr: list[str] = []
    lifted_qs: list[int] = []
    lifted_qe: list[int] = []
    lifted_sid: list[str] = []

    by_tc: dict[str, list[int]] = defaultdict(list)
    for i, tc in enumerate(chain_chroms):
        if tc in chains:
            by_tc[tc].append(i)

    for tc, row_list in by_tc.items():
        b_ts, b_te, b_qp, b_qsz, b_qneg, b_qcid, b_cid, b_score, b_max_te, qchr_list = chains[tc]
        ridx = np.array(row_list, dtype=np.int64)
        qs_arr = p_s[ridx]
        qe_arr = p_e[ridx]
        hi_arr = np.searchsorted(b_ts, qe_arr, side="left")
        lo_arr = np.searchsorted(b_max_te, qs_arr, side="right")

        one_m = (hi_arr - lo_arr) == 1
        if one_m.any():
            i1 = np.where(one_m)[0]
            bi = lo_arr[i1]
            ps1 = qs_arr[i1]
            pe1 = qe_arr[i1]
            os_ = np.maximum(ps1, b_ts[bi])
            oe_ = np.minimum(pe1, b_te[bi])
            ok = (oe_ - os_) >= min_match * (pe1 - ps1)
            if ok.any():
                i1 = i1[ok]
                bi = bi[ok]
                os_ = os_[ok]
                oe_ = oe_[ok]
                qp_s = b_qp[bi] + (os_ - b_ts[bi])
                qp_e = b_qp[bi] + (oe_ - b_ts[bi])
                neg = b_qneg[bi] == 1
                gs = np.where(neg, b_qsz[bi] - qp_e, qp_s)
                ge = np.where(neg, b_qsz[bi] - qp_s, qp_e)
                qcids = b_qcid[bi]
                sids = p_ids[ridx[i1]]
                for k in range(len(i1)):
                    lifted_qchr.append(qchr_list[int(qcids[k])])
                    lifted_qs.append(int(gs[k]))
                    lifted_qe.append(int(ge[k]))
                    lifted_sid.append(str(sids[k]))

        for ii in np.where((hi_arr - lo_arr) >= 2)[0]:
            ps0 = int(qs_arr[ii])
            pe0 = int(qe_arr[ii])
            need = min_match * (pe0 - ps0)
            best_chains: dict[int, list] = {}
            for bi in range(int(lo_arr[ii]), int(hi_arr[ii])):
                te_b = int(b_te[bi])
                if te_b <= ps0:
                    continue
                ts_b = int(b_ts[bi])
                os0 = ps0 if ps0 > ts_b else ts_b
                oe0 = pe0 if pe0 < te_b else te_b
                ov = oe0 - os0
                if ov <= 0:
                    continue
                qp_s = int(b_qp[bi]) + (os0 - ts_b)
                qp_e = int(b_qp[bi]) + (oe0 - ts_b)
                if b_qneg[bi]:
                    qsz = int(b_qsz[bi])
                    gs, ge = qsz - qp_e, qsz - qp_s
                else:
                    gs, ge = qp_s, qp_e
                cid = int(b_cid[bi])
                rec = best_chains.get(cid)
                if rec is None:
                    best_chains[cid] = [int(b_score[bi]), int(b_qcid[bi]), ov, gs, ge]
                else:
                    rec[2] += ov
                    if gs < rec[3]:
                        rec[3] = gs
                    if ge > rec[4]:
                        rec[4] = ge
            chosen = None
            for rec in best_chains.values():
                if rec[2] >= need and (chosen is None or rec[0] > chosen[0]):
                    chosen = rec
            if chosen is not None:
                lifted_qchr.append(qchr_list[chosen[1]])
                lifted_qs.append(chosen[3])
                lifted_qe.append(chosen[4])
                lifted_sid.append(str(p_ids[ridx[ii]]))

    ov_recs = []
    l_by_ch: dict[str, list[int]] = defaultdict(list)
    for k, qc in enumerate(lifted_qchr):
        if qc in h_by_ch:
            l_by_ch[qc].append(k)

    for qc, klist in l_by_ch.items():
        hs, he, hids, hmax = h_by_ch[qc]
        ls = np.array([lifted_qs[k] for k in klist], dtype=np.int64)
        le = np.array([lifted_qe[k] for k in klist], dtype=np.int64)
        hi_h = np.searchsorted(hs, le, side="left")
        lo_h = np.maximum(0, np.searchsorted(hs, ls - hmax, side="left"))
        for idx_k in range(len(klist)):
            lo = int(lo_h[idx_k])
            hi = int(hi_h[idx_k])
            if hi <= lo:
                continue
            s0 = int(ls[idx_k])
            e0 = int(le[idx_k])
            for hj in range(lo, hi):
                ov = min(int(he[hj]), e0) - max(int(hs[hj]), s0)
                if ov >= min_overlap_bp:
                    ov_recs.append((str(hids[hj]), lifted_sid[klist[idx_k]], ov))

    ov_df = pd.DataFrame(ov_recs, columns=["human_ID", f"{species}_ID", "overlap_bp"])
    ov_df = ov_df.sort_values("overlap_bp", ascending=False)
    ov_df = ov_df.drop_duplicates("human_ID").drop_duplicates(f"{species}_ID").reset_index(drop=True)
    return ov_df
