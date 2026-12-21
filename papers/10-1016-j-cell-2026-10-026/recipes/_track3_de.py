# SPDX-License-Identifier: MIT
"""Shared pure-Python streaming pseudobulk, voomWithDreamWeights, Woodbury REML dream with analytical Satterthwaite df,
robust trended empirical Bayes, CIE Lab D65 colormap, and univariate ASH TRADE helpers for Figure 4."""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MOST_SPECIFIC_TO_CANON = {
    "STR_D1_matrix_SPN": "SPN_D1_matrix",
    "STR_D1_striosome_SPN": "SPN_D1_striosome",
    "STR_D2_matrix_SPN": "SPN_D2_matrix",
    "STR_D2_striosome_SPN": "SPN_D2_striosome",
    "DFC_L23_IT_glut": "glut_L23_IT",
    "DFC_L4_IT_glut": "glut_L4_IT",
    "DFC_L5_IT_glut": "glut_L5_IT",
    "DFC_L6_IT_glut": "glut_L6_IT",
    "TAC3-PLPP4_GABA": "GABA_TAC3-PLPP4",
    "FS_PTHLH-PVALB_GABA": "GABA_PTHLH-PVALB",
    "DFC_PVALB_GABA": "GABA_PVALB",
    "DFC_SST_GABA": "GABA_SST",
    "DFC_VIP_GABA": "GABA_VIP",
    "DFC_LAMP5_GABA": "GABA_LAMP5",
    "astrocyte": "astrocyte",
    "OPC": "OPC",
    "oligodendrocyte": "oligodendrocyte",
    "microglia": "microglia",
}

CELLTYPES_18 = [
    "SPN_D1_matrix",
    "SPN_D1_striosome",
    "SPN_D2_matrix",
    "SPN_D2_striosome",
    "glut_L23_IT",
    "glut_L4_IT",
    "glut_L5_IT",
    "glut_L6_IT",
    "GABA_TAC3-PLPP4",
    "GABA_PTHLH-PVALB",
    "GABA_PVALB",
    "GABA_SST",
    "GABA_VIP",
    "GABA_LAMP5",
    "astrocyte",
    "OPC",
    "oligodendrocyte",
    "microglia",
]

CORTICAL_8 = frozenset({
    "glut_L23_IT", "glut_L4_IT", "glut_L5_IT", "glut_L6_IT",
    "GABA_PVALB", "GABA_SST", "GABA_VIP", "GABA_LAMP5",
})

STRIATAL_6 = frozenset({
    "SPN_D1_matrix", "SPN_D1_striosome", "SPN_D2_matrix", "SPN_D2_striosome",
    "GABA_TAC3-PLPP4", "GABA_PTHLH-PVALB",
})

GLIA_4 = frozenset({"astrocyte", "OPC", "oligodendrocyte", "microglia"})

DISPLAY_CT = {ct: ct.replace("_", " ") for ct in CELLTYPES_18}


def get_dirs() -> tuple[Path, Path]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir


def get_n_workers(default_cap: int = 16) -> int:
    raw = os.environ.get("RP_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK") or str(os.cpu_count() or 1)
    try:
        n = int(raw)
    except ValueError:
        n = 1
    return max(1, min(n, default_cap))


def write_metrics(out_dir: Path, metrics: dict) -> None:
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (np.floating, float)):
            clean[k] = float(v)
        elif isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            clean[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            clean[k] = bool(v)
        else:
            clean[k] = v
    (out_dir / "metrics.json").write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n")


def is_true_flag(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=bool)
    return series.astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(dtype=bool)


def load_gencode_v43_chr(gtf_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    gid_re = re.compile(r'gene_id "([^"]+)"')
    gname_re = re.compile(r'gene_name "([^"]+)"')
    gid_to_chr: dict[str, str] = {}
    sym_to_chr: dict[str, str] = {}
    with gzip.open(gtf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            attrs = parts[8]
            mg = gid_re.search(attrs)
            if mg:
                gid_base = mg.group(1).split(".")[0]
                if gid_base not in gid_to_chr:
                    gid_to_chr[gid_base] = chrom
            mn = gname_re.search(attrs)
            if mn:
                sym = mn.group(1)
                if sym not in sym_to_chr:
                    sym_to_chr[sym] = chrom
    return gid_to_chr, sym_to_chr


def _allowed_region(ct: str, reg: str) -> bool:
    if ct in CORTICAL_8:
        return reg == "DFC"
    if ct in STRIATAL_6:
        return reg in ("CaH", "Pu", "NAC")
    return True


def stream_pseudobulk_from_h5ads(
    data_dir: Path,
    target_cell_types: Iterable[str],
    gtf_path: Path,
    chunk_rows: int = 10000,
) -> tuple[dict[str, np.ndarray], dict[str, pd.DataFrame], pd.DataFrame]:
    """Stream all 68 .h5ad files via h5py CSR chunks and build per-cell-type pseudobulk count matrices and metadata."""
    import h5py
    from anndata.io import read_elem

    target_set = set(target_cell_types)
    ms_wanted = {k: v for k, v in MOST_SPECIFIC_TO_CANON.items() if v in target_set}

    h5ads = sorted(data_dir.glob("*.h5ad"), key=lambda p: p.name)
    if len(h5ads) == 0:
        raise RuntimeError(f"No .h5ad files found in {data_dir}")

    # Pass 1: Unified Ensembl gene index across all h5ad files
    gene_id_to_sym: dict[str, str] = {}
    for p in h5ads:
        with h5py.File(p, "r") as f:
            v = read_elem(f["var"])
            gids = v.index.astype(str).tolist()
            gsyms = v["gene_symbol"].astype(str).tolist() if "gene_symbol" in v.columns else gids
            for gid, gsym in zip(gids, gsyms):
                if gid not in gene_id_to_sym:
                    gene_id_to_sym[gid] = gsym

    all_gids = sorted(gene_id_to_sym.keys())
    gid_to_idx = {g: i for i, g in enumerate(all_gids)}
    n_genes = len(all_gids)

    gid_to_chr, sym_to_chr = load_gencode_v43_chr(gtf_path)
    gene_df = pd.DataFrame({
        "gene_id": all_gids,
        "gene_symbol": [gene_id_to_sym[g] for g in all_gids],
        "chr": [gid_to_chr.get(g.split(".")[0], sym_to_chr.get(gene_id_to_sym[g], "UNMAPPED")) for g in all_gids],
    })

    # Pass 2: Chunked CSR streaming per file
    pb_counts: dict[tuple, np.ndarray] = {}
    pb_meta: dict[tuple, dict] = {}
    checked_integers = False

    for p in h5ads:
        with h5py.File(p, "r") as f:
            obs = read_elem(f["obs"])
            v = read_elem(f["var"])

            keep = (
                (~is_true_flag(obs["ctp_outlier_donor"]))
                & (~is_true_flag(obs["ctp_outlier_sample"]))
                & (~is_true_flag(obs["gex_outlier_donor"]))
                & (~is_true_flag(obs["gex_outlier_donor_cell_type"]))
                & (obs["n_nuclei_donor_village_exclude"].astype(str).to_numpy() == "NA")
            )
            ms = obs["annotation_most_specific"].astype(str).to_numpy()
            reg_raw = obs["brain_region_abbreviation"].astype(str).to_numpy()
            reg_simple = np.where((reg_raw == "NACc") | (reg_raw == "NACs"), "NAC", reg_raw)

            # Filter to target cell types AND strict region scope
            active = np.zeros(len(obs), dtype=bool)
            for ms_name, ct_canon in ms_wanted.items():
                m_ct = keep & (ms == ms_name)
                if ct_canon in CORTICAL_8:
                    m_ct = m_ct & (reg_simple == "DFC")
                elif ct_canon in STRIATAL_6:
                    m_ct = m_ct & np.isin(reg_simple, ["CaH", "Pu", "NAC"])
                active |= m_ct
            if not np.any(active):
                continue

            file_gids = v.index.astype(str).tolist()
            col_map = np.array([gid_to_idx[g] for g in file_gids], dtype=np.int32)

            donors_arr = obs["donor_internal_id"].astype(str).to_numpy()
            vil_arr = obs["village"].astype(str).to_numpy()
            assay_arr = obs["single_cell_assay"].astype(str).to_numpy()
            age_arr = obs["age"].to_numpy(dtype=np.float64)
            sex_arr = obs["sex"].astype(str).to_numpy()
            bio_arr = obs["biobank"].astype(str).to_numpy()
            pmi_arr = obs["pmi_hr"].to_numpy(dtype=np.float64)
            pc1_arr = obs["ancestry_pc1"].to_numpy(dtype=np.float64)
            pc2_arr = obs["ancestry_pc2"].to_numpy(dtype=np.float64)
            pc3_arr = obs["ancestry_pc3"].to_numpy(dtype=np.float64)
            pc4_arr = obs["ancestry_pc4"].to_numpy(dtype=np.float64)
            pc5_arr = obs["ancestry_pc5"].to_numpy(dtype=np.float64)
            intr_arr = obs["pct_intronic"].to_numpy(dtype=np.float64)
            cont_arr = obs["frac_contamination"].to_numpy(dtype=np.float64)

            x_grp = f["X"]
            indptr = x_grp["indptr"][:]
            data_ds = x_grp["data"]
            indices_ds = x_grp["indices"]
            n_obs = len(obs)

            for r0 in range(0, n_obs, chunk_rows):
                r1 = min(r0 + chunk_rows, n_obs)
                chunk_act = np.where(active[r0:r1])[0]
                if len(chunk_act) == 0:
                    continue
                p0 = int(indptr[r0])
                p1 = int(indptr[r1])
                c_data = data_ds[p0:p1]
                c_indices = indices_ds[p0:p1]
                if not checked_integers and len(c_data) > 0:
                    sv = c_data[: min(len(c_data), 10000)]
                    if not np.all(sv == np.floor(sv)):
                        raise ValueError(f"Non-integer counts detected in {p.name}")
                    checked_integers = True

                local_indptr = indptr[r0 : r1 + 1] - p0
                for lr in chunk_act:
                    gr = r0 + int(lr)
                    ct_canon = ms_wanted[ms[gr]]
                    key = (donors_arr[gr], reg_simple[gr], vil_arr[gr], assay_arr[gr], ct_canon)
                    buf = pb_counts.get(key)
                    if buf is None:
                        buf = np.zeros(n_genes, dtype=np.int64)
                        pb_counts[key] = buf
                        pb_meta[key] = {
                            "donor": donors_arr[gr],
                            "region": reg_simple[gr],
                            "village": vil_arr[gr],
                            "single_cell_assay": assay_arr[gr],
                            "cell_type": ct_canon,
                            "age": float(age_arr[gr]),
                            "sex": sex_arr[gr],
                            "biobank": bio_arr[gr],
                            "pmi_hr": float(pmi_arr[gr]),
                            "PC1": float(pc1_arr[gr]),
                            "PC2": float(pc2_arr[gr]),
                            "PC3": float(pc3_arr[gr]),
                            "PC4": float(pc4_arr[gr]),
                            "PC5": float(pc5_arr[gr]),
                            "n_nuclei": 0,
                            "sum_pct_intronic": 0.0,
                            "sum_frac_contamination": 0.0,
                        }
                    a0 = int(local_indptr[lr])
                    a1 = int(local_indptr[lr + 1])
                    if a0 < a1:
                        buf[col_map[c_indices[a0:a1]]] += np.rint(c_data[a0:a1]).astype(np.int64)
                    m = pb_meta[key]
                    m["n_nuclei"] += 1
                    m["sum_pct_intronic"] += float(intr_arr[gr])
                    m["sum_frac_contamination"] += float(cont_arr[gr])

    counts_by_ct: dict[str, np.ndarray] = {}
    meta_by_ct: dict[str, pd.DataFrame] = {}
    for ct in sorted(target_set):
        keys = sorted(k for k in pb_counts.keys() if k[4] == ct)
        mat = np.zeros((n_genes, len(keys)), dtype=np.float64)
        rows = []
        for j, k in enumerate(keys):
            mat[:, j] = pb_counts[k]
            m = dict(pb_meta[k])
            n_nuc = max(m["n_nuclei"], 1)
            m["pct_intronic"] = m.pop("sum_pct_intronic") / n_nuc
            m["frac_contamination"] = m.pop("sum_frac_contamination") / n_nuc
            m["lib_size"] = float(mat[:, j].sum())
            rows.append(m)
        counts_by_ct[ct] = mat
        meta_by_ct[ct] = pd.DataFrame(rows)

    return counts_by_ct, meta_by_ct, gene_df


def calc_tmm_norm_factors(counts: np.ndarray) -> np.ndarray:
    from scipy import stats

    counts = np.asarray(counts, dtype=np.float64)
    lib_sizes = counts.sum(axis=0)
    keep = counts.sum(axis=1) > 0
    Y = counts[keep, :]
    n_samp = Y.shape[1]
    f75 = np.quantile(Y / lib_sizes[None, :], 0.75, axis=0)
    if np.median(f75) < 1e-20:
        ref_col = int(np.argmax(np.sqrt(Y).sum(axis=0)))
    else:
        ref_col = int(np.argmin(np.abs(f75 - np.mean(f75))))
    ref, n_ref = Y[:, ref_col], lib_sizes[ref_col]
    f = np.ones(n_samp, dtype=np.float64)
    for j in range(n_samp):
        if j == ref_col:
            continue
        obs, n_obs = Y[:, j], lib_sizes[j]
        fin = (obs > 0) & (ref > 0)
        if fin.sum() < 10:
            continue
        o_f, r_f = obs[fin], ref[fin]
        logR = np.log2((o_f / n_obs) / (r_f / n_ref))
        absE = 0.5 * (np.log2(o_f / n_obs) + np.log2(r_f / n_ref))
        v = (n_obs - o_f) / (n_obs * o_f) + (n_ref - r_f) / (n_ref * r_f)
        ok = np.isfinite(logR) & np.isfinite(absE) & (absE > -1e10)
        logR, absE, v = logR[ok], absE[ok], v[ok]
        n_ok = len(logR)
        if n_ok < 10:
            continue
        lo_m = int(np.floor(n_ok * 0.30)) + 1
        hi_m = n_ok + 1 - lo_m
        lo_a = int(np.floor(n_ok * 0.05)) + 1
        hi_a = n_ok + 1 - lo_a
        r_m = stats.rankdata(logR, method="average")
        r_a = stats.rankdata(absE, method="average")
        kt = (r_m >= lo_m) & (r_m <= hi_m) & (r_a >= lo_a) & (r_a <= hi_a)
        if kt.sum() < 5:
            continue
        f[j] = 2.0 ** (np.sum(logR[kt] / v[kt]) / np.sum(1.0 / v[kt]))
    f /= np.exp(np.mean(np.log(f)))
    return f


def build_design(meta: pd.DataFrame, region_slopes: bool = False):
    df = meta.copy().reset_index(drop=True)
    df["age_dec"] = df["age"] / 10.0
    l10n = np.log10(df["n_nuclei"].clip(lower=1))
    df["z_log10_nuclei"] = (l10n - l10n.mean()) / max(l10n.std(ddof=1), 1e-8)
    for pc in ["PC1", "PC2", "PC3", "PC4", "PC5"]:
        sd = df[pc].std(ddof=1)
        df[pc] = (df[pc] - df[pc].mean()) / (sd if sd > 1e-12 else 1.0)

    req = [
        "age_dec", "z_log10_nuclei", "PC1", "PC2", "PC3", "PC4", "PC5",
        "pct_intronic", "frac_contamination", "sex", "single_cell_assay",
        "region", "biobank", "pmi_hr", "donor", "village",
    ]
    ok = df[req].notna().all(axis=1).to_numpy()
    df = df.loc[ok].reset_index(drop=True)

    cols = [np.ones(len(df), dtype=np.float64)]
    col_names = ["Intercept"]
    if region_slopes:
        for r in sorted(df["region"].unique()):
            cols.append(((df["region"] == r).astype(float) * df["age_dec"]).to_numpy())
            col_names.append(f"age_region{r}")
    else:
        cols.append(df["age_dec"].to_numpy())
        col_names.append("age")

    for cv in ["z_log10_nuclei", "PC1", "PC2", "PC3", "PC4", "PC5", "pct_intronic", "frac_contamination", "pmi_hr"]:
        vals = df[cv].to_numpy(dtype=np.float64)
        if np.std(vals) > 1e-10:
            cols.append(vals)
            col_names.append(cv)

    # PLINK sex coding: 1=Male, 2=Female -> sex_female_vs_male is (sex == 2)
    if df["sex"].nunique() > 1:
        cols.append((df["sex"].astype(int) == 2).astype(np.float64).to_numpy())
        col_names.append("sex_female_vs_male")

    for cat in ["single_cell_assay", "region", "biobank"]:
        levs = sorted(df[cat].astype(str).unique())
        if len(levs) > 1:
            for lv in levs[1:]:
                cols.append((df[cat].astype(str) == lv).astype(np.float64).to_numpy())
                col_names.append(f"{cat}_{lv}")

    X = np.column_stack(cols)
    keep_c = []
    cur = np.empty((len(df), 0), dtype=np.float64)
    for j in range(X.shape[1]):
        cand = np.column_stack([cur, X[:, j]])
        if np.linalg.matrix_rank(cand) > cur.shape[1]:
            cur = cand
            keep_c.append(j)
    X = cur
    col_names = [col_names[j] for j in keep_c]

    # Prune random effects with <2 replicated levels or <10% replicated observations
    Z_blocks = []
    n_levels = []
    re_names = []
    re_codes = []
    for rv in ["donor", "village"]:
        vc = df[rv].value_counts()
        rep = vc[vc >= 2]
        if len(rep) >= 2 and (rep.sum() / len(df)) >= 0.10:
            _, inv = np.unique(df[rv].astype(str), return_inverse=True)
            nl = int(inv.max()) + 1
            Zg = np.zeros((len(df), nl), dtype=np.float64)
            Zg[np.arange(len(df)), inv] = 1.0
            Z_blocks.append(Zg)
            n_levels.append(nl)
            re_names.append(rv)
            re_codes.append(inv.astype(np.int32))
    Z = np.hstack(Z_blocks) if Z_blocks else np.zeros((len(df), 0), dtype=np.float64)
    return ok, df, X, col_names, Z, n_levels, re_names, re_codes


# Shared worker globals
_W_X = _W_Z = _W_NL = _W_CODES = _W_TC = None
_V_XtX = _V_ZtX = _V_ZtZ = None


def _init_voom_worker(X, Z, n_levels, re_codes, XtX, ZtX, ZtZ):
    global _W_X, _W_Z, _W_NL, _W_CODES, _V_XtX, _V_ZtX, _V_ZtZ
    _W_X, _W_Z, _W_NL, _W_CODES = X, Z, n_levels, re_codes
    _V_XtX, _V_ZtX, _V_ZtZ = XtX, ZtX, ZtZ


def _init_dream_worker(X, Z, n_levels, re_codes, target_cols):
    global _W_X, _W_Z, _W_NL, _W_CODES, _W_TC
    _W_X, _W_Z, _W_NL, _W_CODES, _W_TC = X, Z, n_levels, re_codes, target_cols


def _eval_reml_schur(
    N: int,
    p: int,
    n_levels: list[int],
    XtWX: np.ndarray,
    XtWy: np.ndarray,
    ytWy: float,
    sum_log_w: float,
    ZtWX: np.ndarray,
    ZtWZ: np.ndarray,
    ZtWy: np.ndarray,
    taus: list[float],
) -> float:
    """Fast exact Woodbury REML NLL using block Schur complement for 1 or 2 one-hot random effects."""
    from scipy.linalg import solve_triangular

    active = [(i, tau) for i, tau in enumerate(taus) if tau > 1e-8]
    if not active:
        try:
            L_x = np.linalg.cholesky(XtWX)
        except np.linalg.LinAlgError:
            return 1e12
        ty = solve_triangular(L_x, XtWy, lower=True)
        rss = max(ytWy - float(np.dot(ty, ty)), 1e-12)
        s2 = rss / (N - p)
        return float(0.5 * (-sum_log_w + 2.0 * float(np.sum(np.log(np.diag(L_x)))) + (N - p) * np.log(s2)))

    if len(active) == 1:
        ri, tau = active[0]
        off = sum(n_levels[:ri])
        q = n_levels[ri]
        sl = slice(off, off + q)
        # Single one-hot RE -> ZtWZ[sl, sl] is strictly DIAGONAL!
        a = np.diag(ZtWZ[sl, sl]) + (1.0 / tau)
        a_inv = 1.0 / a
        R1_x = ZtWX[sl, :]
        R1_y = ZtWy[sl]
        XtVinvX = XtWX - (R1_x.T * a_inv) @ R1_x
        XtVinvy = XtWy - R1_x.T @ (a_inv * R1_y)
        ytVinvy = ytWy - float(np.dot(R1_y * a_inv, R1_y))
        try:
            L_x = np.linalg.cholesky(XtVinvX)
        except np.linalg.LinAlgError:
            return 1e12
        ty = solve_triangular(L_x, XtVinvy, lower=True)
        rss = max(ytVinvy - float(np.dot(ty, ty)), 1e-12)
        s2 = rss / (N - p)
        logdet_V = -sum_log_w + q * np.log(tau) + float(np.sum(np.log(a)))
        return float(0.5 * (logdet_V + 2.0 * float(np.sum(np.log(np.diag(L_x)))) + (N - p) * np.log(s2)))

    # Two active one-hot REs: block Schur complement reduces (q1+q2)x(q1+q2) Cholesky to q2xq2!
    q1, q2 = n_levels[0], n_levels[1]
    t1, t2 = taus[0], taus[1]
    a = np.diag(ZtWZ[:q1, :q1]) + (1.0 / t1)
    d = np.diag(ZtWZ[q1:, q1:]) + (1.0 / t2)
    B = ZtWZ[:q1, q1:]  # (q1, q2)
    a_inv = 1.0 / a
    aB = a_inv[:, None] * B
    S = np.diag(d) - B.T @ aB  # (q2, q2)
    try:
        L_s = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return 1e12

    R1_x, R2_x = ZtWX[:q1, :], ZtWX[q1:, :]
    R1_y, R2_y = ZtWy[:q1], ZtWy[q1:]
    rhs2_x = R2_x - aB.T @ R1_x
    rhs2_y = R2_y - aB.T @ R1_y
    A2_x = solve_triangular(L_s, rhs2_x, lower=True)
    A2_y = solve_triangular(L_s, rhs2_y, lower=True)

    XtVinvX = XtWX - (R1_x.T * a_inv) @ R1_x - A2_x.T @ A2_x
    XtVinvy = XtWy - R1_x.T @ (a_inv * R1_y) - A2_x.T @ A2_y
    ytVinvy = ytWy - float(np.dot(R1_y * a_inv, R1_y)) - float(np.dot(A2_y, A2_y))
    try:
        L_x = np.linalg.cholesky(XtVinvX)
    except np.linalg.LinAlgError:
        return 1e12
    ty = solve_triangular(L_x, XtVinvy, lower=True)
    rss = max(ytVinvy - float(np.dot(ty, ty)), 1e-12)
    s2 = rss / (N - p)
    logdet_M = float(np.sum(np.log(a))) + 2.0 * float(np.sum(np.log(np.diag(L_s))))
    logdet_V = -sum_log_w + q1 * np.log(t1) + q2 * np.log(t2) + logdet_M
    return float(0.5 * (logdet_V + 2.0 * float(np.sum(np.log(np.diag(L_x)))) + (N - p) * np.log(s2)))


def _fit_voom_reml_sigma(y_vec: np.ndarray) -> tuple[float, np.ndarray]:
    """Unweighted REML residual SD + BLUP fitted values for voomWithDreamWeights."""
    from scipy import optimize
    from scipy.linalg import solve_triangular

    X, Z, n_levels = _W_X, _W_Z, _W_NL
    XtX, ZtX, ZtZ = _V_XtX, _V_ZtX, _V_ZtZ
    N, p = X.shape
    n_re = len(n_levels)
    Xty = X.T @ y_vec
    yty = float(np.dot(y_vec, y_vec))

    if n_re == 0:
        L_x = np.linalg.cholesky(XtX)
        beta = solve_triangular(L_x.T, solve_triangular(L_x, Xty, lower=True), lower=False)
        s = float(np.sqrt(max(yty - float(np.dot(Xty, beta)), 1e-12) / (N - p)))
        return s, X @ beta

    Zty = Z.T @ y_vec

    def obj(taus):
        return _eval_reml_schur(N, p, n_levels, XtX, Xty, yty, 0.0, ZtX, ZtZ, Zty, taus)

    if n_re == 1:
        res = optimize.minimize_scalar(lambda u: obj([u * u]), bounds=(0.0, 5.0), method="bounded", options={"xatol": 2e-2, "maxiter": 14})
        bt = [float(res.x * res.x)]
    else:
        res = optimize.minimize(
            lambda u: obj((np.maximum(u, 0.0) ** 2).tolist()),
            np.array([0.3, 0.2]),
            method="Nelder-Mead",
            options={"maxiter": 18, "xatol": 2e-2, "fatol": 1e-3},
        )
        bt = (np.maximum(res.x, 0.0) ** 2).tolist()

    chosen = [0.0] * n_re if obj([0.0] * n_re) < obj(bt) else bt
    act_idx, d_inv = [], []
    off = 0
    for nl, tau in zip(n_levels, chosen):
        if tau > 1e-8:
            act_idx.append(np.arange(off, off + nl))
            d_inv.append(np.full(nl, 1.0 / tau))
        off += nl

    if not act_idx:
        L_x = np.linalg.cholesky(XtX)
        beta = solve_triangular(L_x.T, solve_triangular(L_x, Xty, lower=True), lower=False)
        s = float(np.sqrt(max(yty - float(np.dot(Xty, beta)), 1e-12) / (N - p)))
        return s, X @ beta

    idx = np.concatenate(act_idx)
    G_inv = np.concatenate(d_inv)
    M = ZtZ[np.ix_(idx, idx)].copy()
    M[np.diag_indices(len(idx))] += G_inv
    L_m = np.linalg.cholesky(M)
    Ax = solve_triangular(L_m, ZtX[idx, :], lower=True)
    Ay = solve_triangular(L_m, Zty[idx], lower=True)
    L_x = np.linalg.cholesky(XtX - Ax.T @ Ax)
    XtVinvy = Xty - Ax.T @ Ay
    ytVinvy = yty - float(np.dot(Ay, Ay))
    beta = solve_triangular(L_x.T, solve_triangular(L_x, XtVinvy, lower=True), lower=False)
    s = float(np.sqrt(max(ytVinvy - float(np.dot(XtVinvy, beta)), 1e-12) / (N - p)))
    u_hat = solve_triangular(L_m.T, solve_triangular(L_m, Zty[idx] - ZtX[idx, :] @ beta, lower=True), lower=False)
    return s, X @ beta + Z[:, idx] @ u_hat


def _fit_gene_dream_satt(args: tuple[np.ndarray, np.ndarray]):
    """Weighted Woodbury REML (block Schur complement) + exact analytical Satterthwaite df + rdf.merMod."""
    from scipy import optimize
    from scipy.linalg import solve_triangular

    y, w = args
    X, Z, n_levels, re_codes, target_cols = _W_X, _W_Z, _W_NL, _W_CODES, _W_TC
    N, p = X.shape
    n_re = len(n_levels)
    n_tc = len(target_cols)

    WX = X * w[:, None]
    XtWX = X.T @ WX
    XtWy = WX.T @ y
    ytWy = float(np.dot(y * w, y))
    sum_log_w = float(np.sum(np.log(w)))

    if n_re == 0:
        L_x = np.linalg.cholesky(XtWX)
        beta = solve_triangular(L_x.T, solve_triangular(L_x, XtWy, lower=True), lower=False)
        rss = max(ytWy - float(np.dot(XtWy, beta)), 1e-12)
        s2 = rss / (N - p)
        L_x_inv = solve_triangular(L_x, np.eye(p), lower=True)
        cov_u = L_x_inv.T @ L_x_inv
        return beta[target_cols], np.diag(cov_u)[target_cols], s2, float(N - p), np.full(n_tc, float(N - p))

    # Fast indicator-based construction of ZtWZ, ZtWX, ZtWy (no dense Z^T W Z matmul!)
    q_tot = sum(n_levels)
    ZtWZ = np.zeros((q_tot, q_tot), dtype=np.float64)
    ZtWX = np.zeros((q_tot, p), dtype=np.float64)
    ZtWy = np.zeros(q_tot, dtype=np.float64)
    wy = w * y
    off = 0
    for ri, (nl, code) in enumerate(zip(n_levels, re_codes)):
        sl = slice(off, off + nl)
        ZtWZ[sl, sl] = np.diag(np.bincount(code, weights=w, minlength=nl))
        ZtWy[sl] = np.bincount(code, weights=wy, minlength=nl)
        np.add.at(ZtWX[sl, :], code, WX)
        off += nl
    if n_re == 2:
        q1, q2 = n_levels[0], n_levels[1]
        c0, c1 = re_codes[0], re_codes[1]
        B = np.bincount(c0 * q2 + c1, weights=w, minlength=q1 * q2).reshape(q1, q2)
        ZtWZ[:q1, q1:] = B
        ZtWZ[q1:, :q1] = B.T

    def obj(taus):
        return _eval_reml_schur(N, p, n_levels, XtWX, XtWy, ytWy, sum_log_w, ZtWX, ZtWZ, ZtWy, taus)

    if n_re == 1:
        res = optimize.minimize_scalar(lambda u: obj([u * u]), bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-2, "maxiter": 18})
        bt = [float(res.x * res.x)]
    else:
        res = optimize.minimize(
            lambda u: obj((np.maximum(u, 0.0) ** 2).tolist()),
            np.array([0.3, 0.2]),
            method="Nelder-Mead",
            options={"maxiter": 22, "xatol": 1e-2, "fatol": 1e-4},
        )
        bt = (np.maximum(res.x, 0.0) ** 2).tolist()

    chosen = [0.0] * n_re if obj([0.0] * n_re) < obj(bt) else bt

    # Final exact evaluation with analytical Satterthwaite df + rdf.merMod
    act_re, act_idx, d_inv = [], [], []
    off = 0
    for ri, (nl, tau) in enumerate(zip(n_levels, chosen)):
        if tau > 1e-8:
            act_re.append((ri, tau, nl))
            act_idx.append(np.arange(off, off + nl))
            d_inv.append(np.full(nl, 1.0 / tau))
        off += nl

    if not act_re:
        L_x = np.linalg.cholesky(XtWX)
        beta = solve_triangular(L_x.T, solve_triangular(L_x, XtWy, lower=True), lower=False)
        rss = max(ytWy - float(np.dot(XtWy, beta)), 1e-12)
        s2 = rss / (N - p)
        L_x_inv = solve_triangular(L_x, np.eye(p), lower=True)
        cov_u = L_x_inv.T @ L_x_inv
        return beta[target_cols], np.diag(cov_u)[target_cols], s2, float(N - p), np.full(n_tc, float(N - p))

    idx = np.concatenate(act_idx)
    G_inv = np.concatenate(d_inv)
    M = ZtWZ[np.ix_(idx, idx)].copy()
    M[np.diag_indices(len(idx))] += G_inv
    try:
        L_m = np.linalg.cholesky(M)
        A_x = solve_triangular(L_m, ZtWX[idx, :], lower=True)
        A_y = solve_triangular(L_m, ZtWy[idx], lower=True)
        XtVinvX = XtWX - A_x.T @ A_x
        XtVinvy = XtWy - A_x.T @ A_y
        ytVinvy = ytWy - float(np.dot(A_y, A_y))
        L_x = np.linalg.cholesky(XtVinvX)
    except np.linalg.LinAlgError:
        L_x = np.linalg.cholesky(XtWX)
        beta = solve_triangular(L_x.T, solve_triangular(L_x, XtWy, lower=True), lower=False)
        rss = max(ytWy - float(np.dot(XtWy, beta)), 1e-12)
        s2 = rss / (N - p)
        L_x_inv = solve_triangular(L_x, np.eye(p), lower=True)
        cov_u = L_x_inv.T @ L_x_inv
        return beta[target_cols], np.diag(cov_u)[target_cols], s2, float(N - p), np.full(n_tc, float(N - p))

    beta = solve_triangular(L_x.T, solve_triangular(L_x, XtVinvy, lower=True), lower=False)
    rss = max(ytVinvy - float(np.dot(XtVinvy, beta)), 1e-12)
    s2 = rss / (N - p)
    L_x_inv = solve_triangular(L_x, np.eye(p), lower=True)
    cov_u = L_x_inv.T @ L_x_inv

    K_z = solve_triangular(L_m, np.diag(G_inv), lower=True)
    ZtVinvZ = np.diag(G_inv) - K_z.T @ K_z
    ZtVinvX = K_z.T @ A_x
    ZtP0Z = ZtVinvZ - (ZtVinvX @ cov_u) @ ZtVinvX.T

    m_act = len(act_re)
    act_slices = []
    pos = 0
    for _, tau, sz in act_re:
        act_slices.append((pos, pos + sz, tau))
        pos += sz

    F0 = np.zeros((1 + m_act, 1 + m_act), dtype=np.float64)
    traces_a = np.zeros(m_act, dtype=np.float64)
    frob_ab = np.zeros((m_act, m_act), dtype=np.float64)
    for ia, (sa, ea, _) in enumerate(act_slices):
        traces_a[ia] = float(np.trace(ZtP0Z[sa:ea, sa:ea]))
        for ib in range(ia, m_act):
            sb, eb, _ = act_slices[ib]
            blk = ZtP0Z[sa:ea, sb:eb]
            val = float(np.sum(blk * blk))
            frob_ab[ia, ib] = frob_ab[ib, ia] = val
            F0[1 + ia, 1 + ib] = F0[1 + ib, 1 + ia] = val

    taus_act = np.array([t for _, _, t in act_slices], dtype=np.float64)
    for ia in range(m_act):
        val = traces_a[ia] - float(np.dot(taus_act, frob_ab[ia]))
        F0[0, 1 + ia] = F0[1 + ia, 0] = val
    rdf_exact = (N - p) - 2.0 * float(np.dot(taus_act, traces_a)) + float(taus_act @ frob_ab @ taus_act)
    F0[0, 0] = max(rdf_exact, 1.0)
    I0 = 0.5 * F0
    try:
        I0_inv = np.linalg.inv(I0)
    except np.linalg.LinAlgError:
        I0_inv = np.linalg.pinv(I0)

    d_all = ZtVinvX @ cov_u[:, target_cols]
    df_satt = np.empty(n_tc, dtype=np.float64)
    for k_i, col_idx in enumerate(target_cols):
        v0 = float(cov_u[col_idx, col_idx])
        g = np.empty(1 + m_act, dtype=np.float64)
        sum_tg = 0.0
        for ia, (sa, ea, ta) in enumerate(act_slices):
            dk = d_all[sa:ea, k_i]
            ga = float(np.dot(dk, dk))
            g[1 + ia] = ga
            sum_tg += ta * ga
        g[0] = v0 - sum_tg
        denom = float(g @ I0_inv @ g)
        df_k = 2.0 * (v0 * v0) / denom if (denom > 1e-18 and np.isfinite(denom)) else float(N - p)
        df_satt[k_i] = float(np.clip(df_k, 2.0, float(N - p)))

    rdf_clamped = float(np.clip(rdf_exact, 2.0, float(N - p)))
    return beta[target_cols], np.diag(cov_u)[target_cols], s2, rdf_clamped, df_satt


def voom_weights_dream(
    counts: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    n_levels: list[int],
    re_codes: list[np.ndarray],
    span: float = 0.3,
    n_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute variancePartition::voomWithDreamWeights(span=0.3) precision weights."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    lib = counts.sum(axis=0).astype(np.float64)
    nf = calc_tmm_norm_factors(counts)
    eff_lib = lib * nf
    E = np.log2((counts + 0.5) / (eff_lib[None, :] + 1.0) * 1e6)

    if len(n_levels) > 0:
        XtX = X.T @ X
        ZtX = Z.T @ X
        ZtZ = Z.T @ Z
        if n_workers <= 1:
            _init_voom_worker(X, Z, n_levels, re_codes, XtX, ZtX, ZtZ)
            res = [_fit_voom_reml_sigma(E[i]) for i in range(E.shape[0])]
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_voom_worker,
                initargs=(X, Z, n_levels, re_codes, XtX, ZtX, ZtZ),
            ) as ex:
                res = list(ex.map(_fit_voom_reml_sigma, [E[i] for i in range(E.shape[0])], chunksize=300))
        s = np.array([r[0] for r in res], dtype=np.float64)
        fitted = np.array([r[1] for r in res], dtype=np.float64)
    else:
        Q, R = np.linalg.qr(X, mode="reduced")
        beta = np.linalg.solve(R, Q.T @ E.T)
        fitted = (X @ beta).T
        resid = E - fitted
        s = np.sqrt(np.sum(resid ** 2, axis=1) / max(X.shape[0] - X.shape[1], 1))

    sx = E.mean(axis=1) + np.mean(np.log2(eff_lib + 1.0)) - np.log2(1e6)
    sy = np.sqrt(np.maximum(s, 1e-12))
    lo = lowess(sy, sx, frac=span, it=3, return_sorted=True)
    ux, idx = np.unique(lo[:, 0], return_index=True)
    uy = lo[idx, 1]
    fitted_log2_count = fitted + np.log2(eff_lib[None, :] + 1.0) - np.log2(1e6)
    interp_sd = np.interp(fitted_log2_count, ux, uy, left=uy[0], right=uy[-1])
    W = np.maximum(interp_sd, 1e-6) ** (-4.0)
    return E, W


def smyth_ebayes_robust(
    s2: np.ndarray,
    df_res: np.ndarray,
    Amean: np.ndarray,
    trend: bool = True,
    robust: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Smyth (2004) + Phipson et al. (2016) limma::eBayes(trend=TRUE, robust=TRUE)."""
    from scipy import optimize, special, stats
    from statsmodels.nonparametric.smoothers_lowess import lowess

    s2 = np.maximum(np.asarray(s2, dtype=np.float64), 1e-12)
    df1 = np.maximum(np.asarray(df_res, dtype=np.float64), 1.0)
    z = np.log(s2)
    e = z - special.digamma(0.5 * df1) + np.log(0.5 * df1)

    if trend and len(s2) > 50:
        lo = lowess(e, Amean, frac=0.3, it=1, return_sorted=False)
        e_res = e - lo
        trend_log_s0 = lo
    else:
        med0 = float(np.median(e))
        e_res = e - med0
        trend_log_s0 = np.full_like(e, med0)

    if robust:
        q_lo, q_hi = np.quantile(e_res, [0.05, 0.90])
        ew = np.clip(e_res, q_lo, q_hi)
        z_lo = float(stats.norm.ppf(0.05))
        z_hi = float(stats.norm.ppf(0.90))
        phi_lo, phi_hi = float(stats.norm.pdf(z_lo)), float(stats.norm.pdf(z_hi))
        ew_mean = 0.05 * z_lo + 0.10 * z_hi + (phi_lo - phi_hi)
        ew_m2 = 0.05 * (z_lo ** 2) + 0.10 * (z_hi ** 2) + (0.85 + z_lo * phi_lo - z_hi * phi_hi)
        win_factor = max(ew_m2 - ew_mean ** 2, 0.1)
        var_w = float(np.var(ew, ddof=1)) / win_factor
        var_e = var_w - float(np.mean(special.polygamma(1, 0.5 * df1)))
        mean_shift = float(np.mean(ew)) - ew_mean * np.sqrt(max(var_w, 1e-12))
    else:
        var_e = float(np.var(e_res, ddof=1)) - float(np.mean(special.polygamma(1, 0.5 * df1)))
        mean_shift = float(np.mean(e_res))

    if var_e <= 1e-6:
        df0_global = 1e6
    else:
        try:
            sol = optimize.brentq(
                lambda ld: float(special.polygamma(1, 0.5 * np.exp(ld))) - var_e,
                np.log(0.1),
                np.log(1e5),
            )
            df0_global = float(np.exp(sol))
        except ValueError:
            df0_global = 10.0

    corr_dig = float(special.digamma(0.5 * df0_global) - np.log(0.5 * df0_global)) if df0_global < 1e5 else 0.0
    s0_sq = np.exp(trend_log_s0 + mean_shift + corr_dig)

    if robust and df0_global < 1e5:
        F_stat = s2 / s0_sq
        p_upper = stats.f.sf(F_stat, df1, df0_global)
        p_adj = np.minimum(1.0, p_upper * len(s2))
        df_prior = np.full(len(s2), df0_global, dtype=np.float64)
        target_p = max(0.5 / len(s2), 1e-12)
        for gi in np.where(p_adj < 0.5)[0]:
            f_val = float(F_stat[gi])
            d1_val = float(df1[gi])

            def _ftail(log_d: float) -> float:
                return float(stats.f.sf(f_val, d1_val, np.exp(log_d))) - target_p

            if _ftail(np.log(df0_global)) < 0.0 and _ftail(np.log(0.25)) > 0.0:
                try:
                    df_prior[gi] = float(np.exp(optimize.brentq(_ftail, np.log(0.25), np.log(df0_global))))
                except ValueError:
                    df_prior[gi] = min(df0_global, 1.0)
            elif _ftail(np.log(0.25)) <= 0.0:
                df_prior[gi] = 0.25
    else:
        df_prior = np.full(len(s2), df0_global, dtype=np.float64)

    s2_post = np.where(df_prior > 1e5, s0_sq, (df_prior * s0_sq + df1 * s2) / (df_prior + df1))
    return s2_post, df_prior


def fit_cell_type_dream(
    C_full: np.ndarray,
    m_ct: pd.DataFrame,
    genes_df: pd.DataFrame,
    region_slopes: bool = False,
    n_workers: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """Fit author voomWithDreamWeights(span=0.3) + Woodbury REML dream + Satterthwaite df + eBayes(trend,robust)."""
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    # Donor-collapsed median TPM in CaH and DFC (exact match to read_metacells + summarize_metacells)
    n_g_all = C_full.shape[0]
    med_tpm_cah = np.zeros(n_g_all, dtype=np.float64)
    med_tpm_dfc = np.zeros(n_g_all, dtype=np.float64)
    for reg, arr in (("CaH", med_tpm_cah), ("DFC", med_tpm_dfc)):
        rm = m_ct["region"].values == reg
        if rm.any():
            dons = sorted(m_ct.loc[rm, "donor"].unique())
            dmap = {d: i for i, d in enumerate(dons)}
            Cd = np.zeros((n_g_all, len(dons)), dtype=np.float64)
            for j in np.where(rm)[0]:
                Cd[:, dmap[m_ct.at[j, "donor"]]] += C_full[:, j]
            cs = np.maximum(Cd.sum(axis=0, keepdims=True), 1.0)
            arr[:] = np.median(Cd / cs * 1e6, axis=1)

    ok_cc, m_cc, _, _, _, _, _, _ = build_design(m_ct, region_slopes=region_slopes)
    C = C_full[:, ok_cc]

    lib = C.sum(axis=0)
    l10 = np.log10(np.maximum(lib, 1.0))
    keep_s = l10 > (l10.mean() - 1.96 * l10.std(ddof=1))
    C = C[:, keep_s]
    m_f = m_cc.loc[keep_s].reset_index(drop=True)

    _, m_f, X, col_names, Z, n_levels, re_names, re_codes = build_design(m_f, region_slopes=region_slopes)

    tot_g = C.sum(axis=1)
    top75 = np.argsort(-tot_g, kind="mergesort")[: int(np.floor(0.75 * C.shape[0]))]
    top75.sort()
    C = C[top75, :]
    g_sub = genes_df.iloc[top75].reset_index(drop=True)
    mt_cah = med_tpm_cah[top75]
    mt_dfc = med_tpm_dfc[top75]

    lib2 = C.sum(axis=0)
    nf2 = calc_tmm_norm_factors(C)
    cpm = C / (lib2 * nf2)[None, :] * 1e6
    keep_cpm = (cpm >= 1.0).sum(axis=1) >= max(1, int(np.floor(0.10 * C.shape[1])))
    C = C[keep_cpm, :]
    g_sub = g_sub.iloc[keep_cpm].reset_index(drop=True)
    mt_cah = mt_cah[keep_cpm]
    mt_dfc = mt_dfc[keep_cpm]

    _, W1 = voom_weights_dream(C, X, Z, n_levels, re_codes, span=0.3, n_workers=n_workers)
    max_w = W1.max(axis=1)
    keep_w = max_w < float(np.quantile(max_w, 0.999))
    C = C[keep_w, :]
    g_sub = g_sub.iloc[keep_w].reset_index(drop=True)
    mt_cah = mt_cah[keep_w]
    mt_dfc = mt_dfc[keep_w]
    E, W = voom_weights_dream(C, X, Z, n_levels, re_codes, span=0.3, n_workers=n_workers)

    if region_slopes:
        target_names = [c for c in col_names if c.startswith("age_region")]
    else:
        target_names = [c for c in ("age", "sex_female_vs_male") if c in col_names]
    target_cols = [col_names.index(c) for c in target_names]

    n_g = E.shape[0]
    if n_workers <= 1:
        _init_dream_worker(X, Z, n_levels, re_codes, target_cols)
        res_list = [_fit_gene_dream_satt((E[i], W[i])) for i in range(n_g)]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_dream_worker,
            initargs=(X, Z, n_levels, re_codes, target_cols),
        ) as ex:
            res_list = list(ex.map(_fit_gene_dream_satt, [(E[i], W[i]) for i in range(n_g)], chunksize=250))

    betas = np.array([r[0] for r in res_list], dtype=np.float64)
    var_u = np.array([r[1] for r in res_list], dtype=np.float64)
    s2 = np.array([r[2] for r in res_list], dtype=np.float64)
    rdf = np.array([r[3] for r in res_list], dtype=np.float64)
    df_satt = np.array([r[4] for r in res_list], dtype=np.float64)

    s2_post, df_prior = smyth_ebayes_robust(s2, rdf, E.mean(axis=1), trend=True, robust=True)

    out = g_sub.copy()
    out["med_tpm_cah"] = mt_cah
    out["med_tpm_dfc"] = mt_dfc
    out["med_tpm_max_CaH_DFC"] = np.maximum(mt_cah, mt_dfc)
    for k, cname in enumerate(target_names):
        se_k = np.sqrt(np.maximum(var_u[:, k] * s2_post, 1e-18))
        t_k = betas[:, k] / se_k
        df_tot = df_satt[:, k] + df_prior
        p_k = 2.0 * stats.t.sf(np.abs(t_k), df=df_tot)
        _, fdr_k, _, _ = multipletests(p_k, method="fdr_bh")
        out[f"{cname}_logFC"] = betas[:, k]
        out[f"{cname}_se"] = se_k
        out[f"{cname}_t"] = t_k
        out[f"{cname}_df"] = df_tot
        out[f"{cname}_P"] = p_k
        out[f"{cname}_FDR"] = fdr_k

    info = {
        "n_samples": int(len(m_f)),
        "n_donors": int(m_f["donor"].nunique()),
        "n_genes": int(n_g),
        "re_names": re_names,
        "med_rdf": float(np.median(rdf)),
        "med_df_prior": float(np.median(df_prior)),
    }
    return out, info


def run_trade_ash_univariate(
    beta: np.ndarray,
    se: np.ndarray,
    p_val: np.ndarray | None = None,
    nullweight: float = 10.0,
) -> float:
    """Pure-Python univariate ASH/TRADE empirical-Bayes half-uniform unimodal mixture MLE for transcriptome_wide_impact.

    When p_val is supplied (matching TRADEtools::TRADE(..., pvalue='p_value')), converts Student-t p-values
    to Gaussian-equivalent standard errors se_z = |beta / qnorm(p/2)| before fitting the half-uniform ASH prior.
    """
    from scipy import special, stats

    beta = np.asarray(beta, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    if p_val is not None:
        p = np.asarray(p_val, dtype=np.float64)
        ok = np.isfinite(beta) & np.isfinite(se) & (se > 0) & np.isfinite(p) & (p > 0) & (p <= 1.0)
        b, s_raw, pv = beta[ok], se[ok], np.clip(p[ok], 1e-300, 1.0 - 1e-16)
        z = np.abs(stats.norm.isf(pv / 2.0))
        s = np.where(z > 1e-12, np.abs(b) / z, s_raw)
    else:
        ok = np.isfinite(beta) & np.isfinite(se) & (se > 0)
        b, s = beta[ok], se[ok]

    s_min = float(np.min(s)) / 10.0
    diff_sq = np.maximum(b ** 2 - s ** 2, 0.0)
    s_max = max(2.0 * float(np.sqrt(np.max(diff_sq))) if np.max(diff_sq) > 0 else 8.0 * s_min, 8.0 * s_min)
    grid = []
    cur = s_min
    while cur < s_max:
        grid.append(cur)
        cur *= np.sqrt(2.0)
    grid.append(cur)
    a_arr = np.array(grid, dtype=np.float64)

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    L0 = stats.norm.pdf(b, loc=0.0, scale=s)[:, None]
    u_hi_p = (a_arr[None, :] - b[:, None]) / s[:, None]
    u_lo_p = (-b[:, None]) / s[:, None]
    L_p = np.maximum(0.5 * (special.erf(u_hi_p * inv_sqrt2) - special.erf(u_lo_p * inv_sqrt2)) / a_arr[None, :], 1e-300)
    u_lo_n = (-a_arr[None, :] - b[:, None]) / s[:, None]
    L_n = np.maximum(0.5 * (special.erf(u_lo_p * inv_sqrt2) - special.erf(u_lo_n * inv_sqrt2)) / a_arr[None, :], 1e-300)
    L = np.hstack([L0, L_p, L_n])
    L /= np.maximum(L.max(axis=1, keepdims=True), 1e-300)

    K = L.shape[1]
    pi = np.full(K, 0.5 / (K - 1), dtype=np.float64)
    pi[0] = 0.5
    for _ in range(500):
        P = L * pi[None, :]
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        pi_new = P.sum(axis=0)
        pi_new[0] += (nullweight - 1.0)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < 1e-9:
            pi = pi_new
            break
        pi = pi_new

    second_k = np.concatenate([[0.0], (a_arr ** 2) / 3.0, (a_arr ** 2) / 3.0])
    means_k = np.concatenate([[0.0], 0.5 * a_arr, -0.5 * a_arr])
    mean_tot = float(np.sum(pi * means_k))
    sec_tot = float(np.sum(pi * second_k))
    return float(max(sec_tot - mean_tot ** 2, 0.0))


def signed_spearman_rho2(
    df1: pd.DataFrame, col1_lfc: str, col1_fdr: str,
    df2: pd.DataFrame, col2_lfc: str, col2_fdr: str,
    fdr_cutoff: float = 0.05,
) -> tuple[float, int]:
    from scipy import stats

    common = df1.index.intersection(df2.index)
    sig = (df1.loc[common, col1_fdr] < fdr_cutoff) | (df2.loc[common, col2_fdr] < fdr_cutoff)
    g_use = common[sig]
    if len(g_use) < 3:
        return 0.0, int(len(g_use))
    rho = float(stats.spearmanr(df1.loc[g_use, col1_lfc], df2.loc[g_use, col2_lfc]).statistic)
    return float(np.sign(rho) * rho * rho), int(len(g_use))


def cie_lab_d65_diverging_cmap(
    neg_hex: str = "#4682B4",
    mid_hex: str = "#FFFFFF",
    pos_hex: str = "#FF8C00",
    n_bins: int = 256,
):
    """Exact CIE Lab (D65) linear interpolation matching circlize::colorRamp2(c(-1, 0, 1), ..., space='LAB')."""
    from matplotlib.colors import ListedColormap

    def hex_to_srgb(h: str) -> np.ndarray:
        h = h.lstrip("#")
        return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)

    def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        M = np.array([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ])
        xyz = M @ lin
        ref = np.array([0.95047, 1.00000, 1.08883])
        t = xyz / ref
        eps = 216.0 / 24389.0
        kappa = 24389.0 / 27.0
        f = np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)
        return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])])

    def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
        fy = (lab[0] + 16.0) / 116.0
        fx = lab[1] / 500.0 + fy
        fz = fy - lab[2] / 200.0
        eps = 216.0 / 24389.0
        kappa = 24389.0 / 27.0
        xr = fx ** 3 if fx ** 3 > eps else (116.0 * fx - 16.0) / kappa
        yr = ((lab[0] + 16.0) / 116.0) ** 3 if lab[0] > kappa * eps else lab[0] / kappa
        zr = fz ** 3 if fz ** 3 > eps else (116.0 * fz - 16.0) / kappa
        xyz = np.array([xr * 0.95047, yr * 1.00000, zr * 1.08883])
        M_inv = np.array([
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ])
        lin = np.clip(M_inv @ xyz, 0.0, 1.0)
        srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
        return np.clip(srgb, 0.0, 1.0)

    lab_neg = srgb_to_lab(hex_to_srgb(neg_hex))
    lab_mid = srgb_to_lab(hex_to_srgb(mid_hex))
    lab_pos = srgb_to_lab(hex_to_srgb(pos_hex))

    xs = np.linspace(-1.0, 1.0, n_bins)
    colors = np.zeros((n_bins, 3), dtype=np.float64)
    for i, x in enumerate(xs):
        if x <= 0.0:
            t = x + 1.0
            lab = (1.0 - t) * lab_neg + t * lab_mid
        else:
            t = x
            lab = (1.0 - t) * lab_mid + t * lab_pos
        colors[i] = lab_to_srgb(lab)
    return ListedColormap(colors, name="cie_lab_d65_bwo")
