# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "h5py>=3.10", "pyfaidx>=0.8", "torch>=2.3", "keras>=3.5",
# ]
# ///
"""Figure 7B-C: Stacked composite of (B) 6-trait human basal ganglia cell-type genetic risk
enrichment via MAGMA v1.10 (run as a subprocess) across all 453 human clusters
(HMBA-10xMultiome-BG-Human-raw.h5ad, log1p(raw UMI), Bioconductor org.Hs.eg.db v3.12.0 SQLite
strict 1-to-1 NCBI protein-coding non-ambiguous Ensembl-to-Entrez map, --annotate window=35,10,
per-SNP ncol=NEFF) intersected cluster-by-cluster with GPU-vectorized 453-cluster TDEP-LDSC
following Yao et al. (2025) / Bryois et al. (2020) (linear CPM top 10% specific autosomal
protein-coding genes +-100 kb, 1000G Phase 3 EUR baseline_v1.2 + All_expressed_genes control
annotation + well-conditioned O(1) intercept, Schur-complement 200-block jackknife, one-sided
Coefficient Z-score, per-trait BH FDR < 0.05 across 453 clusters) on the four psychiatric
disorders (SCZ, MDD, BD, PTSD) and MAGMA-only on the two non-neuronal benchmarks (AD and
Ancient DNA), aligned directly above (C) DeepHumanBG (finetune_epoch_12.keras) allele-specific
chromatin accessibility predictions for the 8 genome-wide significant SCZ SNPs.

Methodological notes:
1. Public European summary statistics for MDD (PGC 2025 no23andMe, N<=2.00M) and BD (PGC 2025
   no23andMe, N<=0.84M) match Table S19 sample counts; STAR Methods notes additional METAL
   meta-analysis with restricted 23andMe Research Institute summary statistics that cannot be
   redistributed. Public PGC3 SCZ Wave 3 (53,386 cases / 77,258 controls, N=130,644) has fewer
   controls than Table S19 (55,365 cases / 219,884 controls, N=275,249).
2. DeepHumanBG Panel 7C plots the published author sign convention (Ref - Alt, where positive red
   indicates that the alternate allele decreases predicted accessibility, e.g. rs1883123 C>T in
   GPe MEIS2-SOX6 GABA); both true biological Alt - Ref and author Ref - Alt tables are saved.
   On the S3-released finetune_epoch_12.keras checkpoint, 7 of 8 SNPs match Table S20 top-Group
   sign; rs700670 (chr2:197822560 T>C, PLCL1) flips relative to the unreleased pre-finetuned
   99.keras checkpoint used to generate Table S20.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
import tarfile
import time
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from bg_epig import (
    NONNEURON_GROUPS,
    calibrate_deephumanbg_channels,
    canon_group,
    data_dir,
    load_deephumanbg,
    one_hot_seq,
    open_hg38_fasta,
    out_dir,
    rp_seed,
    write_metrics,
)

# Exact published Figure 7B-C neuronal column layout (15 labeled Groups + 2-column pallidal gap)
NEURONAL_SLOTS: list[tuple[int, str | None]] = [
    # Dorsal SPNs (cols 0..3)
    (0, "STRd D1 Striosome SPN"),
    (1, "STRd D2 Matrix SPN"),
    (2, "STRd D2 Striosome SPN"),
    (3, "STR D2 SMYD2-HTR7 SPN"),
    # Ventral SPNs (cols 4..6)
    (4, "STRv D1 SPN"),
    (5, "STRv D2 SPN"),
    (6, "STRv D1 NUDAP eSPN"),
    # Interneurons (GABA) (cols 7..16, with 2-column gap at 9..10)
    (7, "GPe MEIS2-SOX6 GABA"),
    (8, "OB FRMD7 GABA"),
    (9, None),
    (10, None),
    (11, "VIP GABA"),
    (12, "LAMP5-CXCL14 GABA"),
    (13, "STR SST-RSPO2 GABA"),
    (14, "STR LYPD6-RSPO2 GABA"),
    (15, "LAMP5-LHX6 GABA"),
    (16, "STRd Cholinergic GABA"),
]

NONNEURON_SLOTS: list[tuple[int, str, str]] = [
    (0, "ImOligo", "ImOligo"),
    (1, "ImAstro", "ImAstro"),
    (2, "Microglia", "Microglia"),
    (3, "BAM", "BAM"),
    (4, "T cell", "T cells"),
    (5, "Endo", "Endo"),
]

# Exact published consensus Group palette (HMBA_BG_consensus_annotation)
PUBLISHED_GROUP_COLORS: dict[str, str] = {
    "STRd D1 Striosome SPN": "#d62728",
    "STRd D2 Matrix SPN": "#aec7e8",
    "STRd D2 Striosome SPN": "#ff9896",
    "STR D2 SMYD2-HTR7 SPN": "#5713c3",
    "STRv D1 SPN": "#339933",
    "STRv D2 SPN": "#98df8a",
    "STRv D1 NUDAP eSPN": "#e377c2",
    "GPe MEIS2-SOX6 GABA": "#937a2e",
    "OB FRMD7 GABA": "#cd0753",
    "VIP GABA": "#fc2b80",
    "LAMP5-CXCL14 GABA": "#f6b5d1",
    "STR SST-RSPO2 GABA": "#f3b79b",
    "STR LYPD6-RSPO2 GABA": "#488edc",
    "LAMP5-LHX6 GABA": "#00af88",
    "STRd Cholinergic GABA": "#a9f266",
    "ImOligo": "#CC915C",
    "ImAstro": "#401e66",
    "Microglia": "#995C60",
    "BAM": "#CC887A",
    "T cell": "#5A662E",
    "Endo": "#66493D",
}

# Exact 8 SCZ GWAS SNPs in published Figure 7C top-to-bottom row order (hg38 coordinates & alleles)
FIG7C_SNPS: list[tuple[str, str, str, int, str, str]] = [
    ("rs700670", "PLCL1", "chr2", 197822560, "T", "C"),
    ("rs118134308", "TCF4", "chr18", 55623646, "A", "G"),
    ("rs13262595", "TSNARE1", "chr8", 142235609, "A", "G"),
    ("rs7587598", "PLCL1", "chr2", 197977520, "A", "G"),
    ("rs1113736", "MAD1L1", "chr7", 1953357, "T", "C"),
    ("rs2711117", "PALS2", "chr7", 24550450, "T", "A"),
    ("rs1610602", "HLA-F", "chr6", 29734284, "C", "A"),
    ("rs1883123", "CACNA1I", "chr22", 39600877, "C", "T"),
]

# 18 MAGMA-enriched neuronal Groups from Table S20.SCZ_SNPs (recorded in summary CSVs)
GROUPS_18_TABLE_S20 = [
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STRv D1 NUDAP eSPN",
    "OT ICj Granule",
    "GPe MEIS2-SOX6 GABA",
    "AMY-SLEA-BNST GABA",
    "OB FRMD7 GABA",
    "VIP GABA",
    "LAMP5-CXCL14 GABA",
    "STR SST-RSPO2 GABA",
    "STR LYPD6-RSPO2 GABA",
    "LAMP5-LHX6 GABA",
    "STR-BF TAC3-PLPP4-LHX8 GABA",
    "STRd Cholinergic GABA",
]

VALID_AUTOSOMES = {str(c) for c in range(1, 23)}


def iter_gzip_lines_tolerant(gz_path: Path):
    """Pure-Python streaming gzip reader resilient to concatenated streams and EBI trailing EOF bytes."""
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""
    with open(gz_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            while chunk:
                try:
                    data = decomp.decompress(chunk)
                except zlib.error:
                    chunk = b""
                    break
                if data:
                    buf += data.decode("utf-8", errors="replace")
                    lines = buf.split("\n")
                    buf = lines.pop()
                    for ln in lines:
                        yield ln
                if decomp.eof:
                    unused = decomp.unused_data
                    if unused and len(unused) >= 2 and unused[0] == 0x1F and unused[1] == 0x8B:
                        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        chunk = unused
                    else:
                        chunk = b""
                        break
                else:
                    chunk = b""
        try:
            tail = decomp.flush()
            if tail:
                buf += tail.decode("utf-8", errors="replace")
        except zlib.error:
            pass
    if buf:
        yield buf


def ensure_magma_binary(d: Path, work: Path) -> Path:
    """Extract MAGMA v1.10 Linux static binary from $RP_DATA_DIR/magma_v1.10_static.zip."""
    dst = work / "magma"
    if dst.exists() and os.access(dst, os.X_OK):
        return dst
    with zipfile.ZipFile(d / "magma_v1.10_static.zip") as zf:
        for nm in zf.namelist():
            if nm.endswith("/magma") or nm == "magma":
                with zf.open(nm) as src, open(dst, "wb") as f_out:
                    shutil.copyfileobj(src, f_out)
                break
    dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return dst


def ensure_g1000_eur(d: Path, work: Path) -> Path:
    """Extract 1000G EUR PLINK reference for MAGMA from $RP_DATA_DIR/g1000_eur.zip."""
    ref_dir = work / "g1000_eur_ref"
    ref_dir.mkdir(exist_ok=True)
    if not (ref_dir / "g1000_eur.bed").exists():
        with zipfile.ZipFile(d / "g1000_eur.zip") as zf:
            zf.extractall(ref_dir)
    return ref_dir / "g1000_eur"


def ensure_ldsc_refs(d: Path, work: Path) -> tuple[Path, Path, Path]:
    """Extract Zenodo 7768714 1000G Phase 3 EUR LDSC archives into work/ldsc_ref."""
    ldsc_dir = work / "ldsc_ref"
    ldsc_dir.mkdir(exist_ok=True)
    archives = [
        ("1000G_Phase3_baseline_v1.2_ldscores.tgz", "baseline.22.l2.ldscore.gz"),
        ("1000G_Phase3_weights_hm3_no_MHC.tgz", "weights.hm3_noMHC.22.l2.ldscore.gz"),
        ("1000G_Phase3_plinkfiles.tgz", "1000G.EUR.QC.22.bed"),
    ]
    found_dirs = []
    for arc, sentinel in archives:
        hits = list(ldsc_dir.rglob(sentinel))
        if not hits:
            with tarfile.open(d / arc, "r:gz") as tf:
                try:
                    tf.extractall(ldsc_dir, filter="data")
                except TypeError:
                    tf.extractall(ldsc_dir)
            hits = list(ldsc_dir.rglob(sentinel))
        if not hits:
            raise FileNotFoundError(f"Expected {sentinel} after extracting {arc}")
        found_dirs.append(hits[0].parent)
    return found_dirs[0], found_dirs[1], found_dirs[2]


def load_org_hs_eg_db_1to1(d: Path, work: Path) -> dict[str, str]:
    """Pure-Python replica of STAR Methods p.e11 gene filtering using Bioconductor
    org.Hs.eg.db_3.12.0.tar.gz SQLite: strict 1-to-1 Ensembl gene_id <-> Entrez gene_id
    restricted to NCBI protein-coding genes (RefSeq NP_* protein accession) with
    non-empty, non-ambiguous symbols (excluding LOC* uncharacterized loci)."""
    sqlite_p = work / "org.Hs.eg.sqlite"
    if not sqlite_p.exists():
        with tarfile.open(d / "org.Hs.eg.db_3.12.0.tar.gz", "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("inst/extdata/org.Hs.eg.sqlite"):
                    f_in = tf.extractfile(member)
                    assert f_in is not None
                    with f_in, open(sqlite_p, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    break
    con = sqlite3.connect(str(sqlite_p))
    rows = con.execute("SELECT g.gene_id, e.ensembl_id FROM genes g JOIN ensembl e ON g._id = e._id").fetchall()
    has_np = {
        str(r[0])
        for r in con.execute(
            "SELECT DISTINCT g.gene_id FROM genes g JOIN refseq r ON g._id = r._id WHERE r.accession LIKE 'NP_%'"
        ).fetchall()
    }
    ok_sym = {
        str(r[0])
        for r in con.execute(
            "SELECT g.gene_id FROM genes g JOIN gene_info i ON g._id = i._id "
            "WHERE i.symbol IS NOT NULL AND i.symbol != '' AND i.symbol NOT LIKE 'LOC%'"
        ).fetchall()
    }
    con.close()
    entrez_cnt: dict[str, int] = defaultdict(int)
    ens_cnt: dict[str, int] = defaultdict(int)
    for gid, eid in rows:
        entrez_cnt[str(gid)] += 1
        ens_cnt[str(eid)] += 1
    pc_ok = has_np & ok_sym
    ensg2entrez = {
        str(eid): str(gid)
        for gid, eid in rows
        if entrez_cnt[str(gid)] == 1 and ens_cnt[str(eid)] == 1 and str(gid) in pc_ok
    }
    print(
        f"[org.Hs.eg.db v3.12.0] total pairs={len(rows):,}, strict 1-to-1 NCBI protein-coding non-LOC={len(ensg2entrez):,}",
        flush=True,
    )
    return ensg2entrez


def load_gene_loc(loc_path: Path) -> dict[str, tuple[str, int, int]]:
    loc: dict[str, tuple[str, int, int]] = {}
    with open(loc_path) as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) >= 4:
                loc[p[0]] = (p[1], int(p[2]), int(p[3]))
    return loc


def _read_h5_str_array(obj) -> list[str]:
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in obj["categories"][:]]
        codes = obj["codes"][:]
        return [cats[c] if c >= 0 else "" for c in codes]
    raw = obj[:]
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw]


def compute_human_453_expression(d: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str], dict[str, str]]:
    """Stream HMBA-10xMultiome-BG-Human-raw.h5ad contiguously in 60k-row HDF5 chunks,
    accumulating both per-cluster mean log1p(raw_UMI) (for Duncan et al. 2025 MAGMA)
    and per-cluster raw UMI sums (for Yao et al. 2025 / Bryois et al. 2020 linear-CPM TDEP-LDSC)."""
    t0 = time.time()
    mem = pd.read_csv(d / "cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    ann = pd.read_csv(d / "cluster_to_cluster_annotation_membership.csv")
    piv = ann.pivot_table(
        index="cluster_alias",
        columns="cluster_annotation_term_set_name",
        values="cluster_annotation_term_name",
        aggfunc="first",
    ).reset_index()
    clust2grp = dict(zip(piv["Cluster"].astype(str), piv["Group"].astype(str)))

    ann_cl = ann[ann["cluster_annotation_term_set_name"] == "Cluster"][["cluster_alias", "cluster_annotation_term_name"]]
    cm = mem.merge(ann_cl, on="cluster_alias", how="left").set_index("cell_label")["cluster_annotation_term_name"]

    h5_path = d / "HMBA-10xMultiome-BG-Human-raw.h5ad"
    with h5py.File(h5_path, "r") as f:
        obs_key = "cell_label" if "cell_label" in f["obs"] else "_index"
        obs_names = _read_h5_str_array(f["obs"][obs_key])
        var_id_key = "gene_identifier" if "gene_identifier" in f["var"] else "_index"
        h_ensg = _read_h5_str_array(f["var"][var_id_key])
        n_obs = len(obs_names)
        n_vars = len(h_ensg)

        h_cl = cm.reindex(obs_names).fillna("").astype(str).values
        uniq_cl = sorted([c for c in set(h_cl) if c.startswith("Human-")])
        cl2i = {c: i for i, c in enumerate(uniq_cl)}
        all_ci = np.array([cl2i.get(c, -1) for c in h_cl], dtype=np.int64)

        indptr = f["X/indptr"][:]
        x_indices = f["X/indices"]
        x_data = f["X/data"]

        cl_sum = np.zeros((len(uniq_cl), n_vars), dtype=np.float64)
        cl_umi = np.zeros((len(uniq_cl), n_vars), dtype=np.float64)
        cl_cnt = np.zeros(len(uniq_cl), dtype=np.int64)

        chunk = 60000
        for s0 in range(0, n_obs, chunk):
            s1 = min(s0 + chunk, n_obs)
            c_arr = all_ci[s0:s1]
            ok = c_arr >= 0
            if not ok.any():
                continue
            p0, p1 = int(indptr[s0]), int(indptr[s1])
            local_indptr = indptr[s0 : s1 + 1] - p0
            local_idx = x_indices[p0:p1]
            raw_dat = x_data[p0:p1].astype(np.float64)
            X_raw = sp.csr_matrix((raw_dat, local_idx, local_indptr), shape=(s1 - s0, n_vars))[ok]
            X_log = sp.csr_matrix((np.log1p(raw_dat), local_idx, local_indptr), shape=(s1 - s0, n_vars))[ok]
            ca = c_arr[ok]
            n_ok = len(ca)
            M_cl = sp.csr_matrix(
                (np.ones(n_ok, dtype=np.float64), (ca, np.arange(n_ok))),
                shape=(len(uniq_cl), n_ok),
            )
            cl_umi += (M_cl @ X_raw).toarray()
            cl_sum += (M_cl @ X_log).toarray()
            cl_cnt += np.bincount(ca, minlength=len(uniq_cl))

    cl_mean = cl_sum / np.maximum(cl_cnt[:, None], 1)
    print(
        f"[RNA] Streamed {h5_path.name}: {int(cl_cnt.sum()):,} nuclei -> "
        f"{len(uniq_cl)} human clusters (log1p mean + raw UMI sum) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return cl_mean, cl_umi, uniq_cl, h_ensg, clust2grp


def build_magma_specificity(
    cl_mean: np.ndarray,
    uniq_cl: list[str],
    h_ensg: list[str],
    ensg2e: dict[str, str],
    loc_dict: dict[str, tuple[str, int, int]],
    out_tsv: Path,
) -> tuple[pd.DataFrame, list[int], list[str]]:
    """Exact get_continuous_matrix_input.R specificity: unique Ensembl IDs, strict 1-to-1
    org.Hs.eg.db v3.12.0 inner-joined with extended-MHC-excluded gene.loc, drop sum==0,
    scale each cluster column to sum 1,000, and compute per-gene specificity."""
    ens_cnt: dict[str, int] = defaultdict(int)
    for e in h_ensg:
        ens_cnt[e] += 1
    keep_gi, eids = [], []
    for gi, ensg in enumerate(h_ensg):
        if ens_cnt[ensg] != 1:
            continue
        eid = ensg2e.get(ensg)
        if eid and eid in loc_dict and cl_mean[:, gi].sum() > 0:
            keep_gi.append(gi)
            eids.append(eid)
    sub = cl_mean[:, np.array(keep_gi)]
    scaled = sub * (1000.0 / np.maximum(sub.sum(axis=1, keepdims=True), 1e-12))
    spec = scaled / np.maximum(scaled.sum(axis=0, keepdims=True), 1e-12)
    df = pd.DataFrame(spec.T, index=eids, columns=uniq_cl)
    df.index.name = "GENE"
    df.to_csv(out_tsv, sep="\t", float_format="%.6f")
    return df, keep_gi, eids


def run_magma_trait(
    magma_bin: Path,
    ref_bed: Path,
    gene_loc: Path,
    covar_path: Path,
    work: Path,
    sumstats_gz: Path,
    trait_slug: str,
    rs_col: str,
    chr_col: str,
    pos_col: str,
    p_col: str,
    neff_col: str | None = None,
    neff_mult: float = 1.0,
    fixed_n: int | None = None,
    sep: str | None = "\t",
) -> tuple[pd.DataFrame, Path, int]:
    """Stream gzipped GWAS summary stats in pure Python and execute 3-step MAGMA v1.10
    (--annotate window=35,10; per-SNP ncol=NEFF when available; direction-covar=greater)."""
    t0 = time.time()
    pval_p = work / f"{trait_slug}_pval.txt"
    loc_p = work / f"{trait_slug}_snploc.txt"
    pref = work / f"magma_{trait_slug}"
    gsa_out = Path(f"{pref}_celltype.gsa.out")

    seen_rs: set[str] = set()
    n_kept = 0
    with open(pval_p, "w") as fp, open(loc_p, "w") as fl:
        fp.write("SNP\tP\tNEFF\n" if neff_col is not None else "SNP\tP\n")
        header = None
        idx_rs = idx_ch = idx_pos = idx_p = idx_n = -1
        max_idx = 0
        for line in iter_gzip_lines_tolerant(sumstats_gz):
            if not line or line.startswith("##"):
                continue
            if header is None:
                h = line.lstrip("#").strip()
                header = h.split(sep) if sep else h.split()
                col_i = {c: i for i, c in enumerate(header)}
                idx_rs = col_i[rs_col]
                idx_ch = col_i[chr_col]
                idx_pos = col_i[pos_col]
                idx_p = col_i[p_col]
                idx_n = col_i[neff_col] if neff_col else -1
                max_idx = max(idx_rs, idx_ch, idx_pos, idx_p, idx_n)
                continue
            s = line.strip()
            parts = s.split(sep) if sep else s.split()
            if len(parts) <= max_idx:
                continue
            ch = parts[idx_ch].replace("chr", "")
            if ch not in VALID_AUTOSOMES:
                continue
            rs = parts[idx_rs]
            if not rs or rs == "." or rs == "NA" or rs in seen_rs:
                continue
            try:
                pv = float(parts[idx_p])
                pos_i = int(float(parts[idx_pos]))
                if idx_n >= 0:
                    nv = float(parts[idx_n]) * neff_mult
                    if not (nv > 0.0) or nv != nv:
                        continue
            except ValueError:
                continue
            if not (0.0 <= pv <= 1.0) or pv != pv:
                continue
            if pv == 0.0:
                pv = 1e-300
            seen_rs.add(rs)
            if idx_n >= 0:
                fp.write(f"{rs}\t{pv}\t{nv:.2f}\n")
            else:
                fp.write(f"{rs}\t{pv}\n")
            fl.write(f"{rs}\t{ch}\t{pos_i}\n")
            n_kept += 1

    res1 = subprocess.run(
        [str(magma_bin), "--annotate", "window=35,10", "--snp-loc", str(loc_p), "--gene-loc", str(gene_loc), "--out", str(pref)],
        capture_output=True, text=True,
    )
    if res1.returncode != 0:
        raise RuntimeError(f"MAGMA annotate ({trait_slug}) failed:\n{res1.stdout[-400:]}\n{res1.stderr[-400:]}")

    pval_arg = ["ncol=NEFF"] if neff_col is not None else [f"N={fixed_n}"]
    n_workers = max(1, min(os.cpu_count() or 1, 8))
    if n_workers > 1:
        procs = []
        for bi in range(1, n_workers + 1):
            cmd = [
                str(magma_bin), "--bfile", str(ref_bed), "--pval", str(pval_p), *pval_arg,
                "--gene-annot", f"{pref}.genes.annot", "--batch", str(bi), str(n_workers),
                "--out", str(pref),
            ]
            procs.append((bi, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        for bi, p in procs:
            so, se = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"MAGMA batch {bi}/{n_workers} ({trait_slug}) failed:\n{so[-400:]}\n{se[-400:]}")
        resm = subprocess.run([str(magma_bin), "--merge", str(pref), "--out", str(pref)], capture_output=True, text=True)
        if resm.returncode != 0:
            raise RuntimeError(f"MAGMA merge ({trait_slug}) failed:\n{resm.stdout[-400:]}\n{resm.stderr[-400:]}")
    else:
        resg = subprocess.run(
            [str(magma_bin), "--bfile", str(ref_bed), "--pval", str(pval_p), *pval_arg, "--gene-annot", f"{pref}.genes.annot", "--out", str(pref)],
            capture_output=True, text=True,
        )
        if resg.returncode != 0:
            raise RuntimeError(f"MAGMA gene analysis ({trait_slug}) failed:\n{resg.stdout[-400:]}\n{resg.stderr[-400:]}")

    resc = subprocess.run(
        [str(magma_bin), "--gene-results", f"{pref}.genes.raw", "--gene-covar", str(covar_path), "--model", "direction-covar=greater", "--out", f"{pref}_celltype"],
        capture_output=True, text=True,
    )
    if resc.returncode != 0:
        raise RuntimeError(f"MAGMA cell-type ({trait_slug}) failed:\n{resc.stdout[-400:]}\n{resc.stderr[-400:]}")

    gsa = pd.read_csv(gsa_out, comment="#", sep=r"\s+")
    print(f"[MAGMA {trait_slug}] {n_kept:,} SNPs, {int(gsa['NGENES'].iloc[0])} genes, {int((gsa['P']<1e-4).sum())} clusters P<1e-4 in {time.time()-t0:.1f}s", flush=True)
    return gsa, pval_p, n_kept


def run_tdep_ldsc_453clusters(
    cl_umi: np.ndarray,
    uniq_cl: list[str],
    keep_gi_37: list[int],
    eids_37: list[str],
    loc37: dict[str, tuple[str, int, int]],
    base_dir: Path,
    weights_dir: Path,
    plink_dir: Path,
    trait_pval_paths: dict[str, Path],
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """GPU-vectorized pure-Python 453-cluster TDEP-LDSC following Yao et al. (2025) /
    Bryois et al. (2020): linear CPM across autosomal NCBI protein-coding non-ambiguous
    genes (max_cpm >= 10), top 10% specificity +-100 kb, 1000G Phase 3 EUR 1 cM unbiased
    LD scores, 53-category baseline_v1.2 + 54th All_expressed_genes control annotation +
    well-conditioned O(1) intercept, exact Schur-complement 200-block jackknife,
    one-sided Coefficient Z-score, per-trait BH FDR < 0.05 across 453 clusters."""
    import torch

    t0 = time.time()
    K = len(uniq_cl)
    aut_gi, aut_coords = [], []
    for gi, eid in zip(keep_gi_37, eids_37):
        ch, s, e = loc37[eid]
        if ch in VALID_AUTOSOMES:
            aut_gi.append(gi)
            aut_coords.append((int(ch), s, e))

    # Linear CPM per cluster across all genes (Yao et al. 2025 / Bryois et al. 2020)
    cl_cpm_full = cl_umi * (1e6 / np.maximum(cl_umi.sum(axis=1, keepdims=True), 1.0))
    cpm = cl_cpm_full[:, np.array(aut_gi)]  # (453, n_aut)
    elig_mask = cpm.max(axis=0) >= 10.0
    sub = cpm[:, elig_mask]
    elig_coords = [c for c, ok in zip(aut_coords, elig_mask) if ok]
    spec = sub / np.maximum(sub.sum(axis=0, keepdims=True), 1e-12)
    n_elig = len(elig_coords)
    n_top = max(1, int(round(0.10 * n_elig)))

    # Columns 0..K-1 = 453 cell-type top-decile annotations; column K = All_expressed_genes control
    gene_in_ann = np.zeros((n_elig, K + 1), dtype=np.uint8)
    gene_in_ann[:, K] = 1
    for k in range(K):
        top_idx = np.argpartition(-spec[k], n_top - 1)[:n_top]
        gene_in_ann[top_idx, k] = 1

    pad_bp = 100_000
    chr_genes: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for idx_g, (ch, s, e) in enumerate(elig_coords):
        chr_genes[ch].append((max(0, s - pad_bp), e + pad_bp, idx_g))

    code_map = np.array([0.0, np.nan, 1.0, 2.0], dtype=np.float32)
    lut = np.empty((256, 4), dtype=np.float32)
    for b in range(256):
        lut[b, 0] = code_map[(b >> 0) & 3]
        lut[b, 1] = code_map[(b >> 2) & 3]
        lut[b, 2] = code_map[(b >> 4) & 3]
        lut[b, 3] = code_map[(b >> 6) & 3]

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    snps_list, base_list, w_list, cts_list, ctrl_expr_list = [], [], [], [], []
    for ch in range(1, 23):
        w_df = pd.read_csv(weights_dir / f"weights.hm3_noMHC.{ch}.l2.ldscore.gz", sep="\t")
        b_df = pd.read_csv(base_dir / f"baseline.{ch}.l2.ldscore.gz", sep="\t")
        wb = w_df.merge(b_df, on=["CHR", "SNP", "BP"], how="inner")
        base_cols = [c for c in b_df.columns if c not in ("CHR", "SNP", "BP")]

        bim = pd.read_csv(
            plink_dir / f"1000G.EUR.QC.{ch}.bim",
            sep="\t", header=None, names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
        )
        n_ind = sum(1 for _ in open(plink_dir / f"1000G.EUR.QC.{ch}.fam"))
        n_snp = len(bim)
        bp = bim["BP"].values
        cm_v = bim["CM"].values.astype(np.float64)

        A_ref = np.zeros((n_snp, K + 1), dtype=np.float32)
        for s_bp, e_bp, idx_g in chr_genes[ch]:
            i0 = int(np.searchsorted(bp, s_bp, side="left"))
            i1 = int(np.searchsorted(bp, e_bp, side="right"))
            if i1 > i0:
                A_ref[i0:i1] = np.maximum(A_ref[i0:i1], gene_in_ann[idx_g])

        snp2idx = dict(zip(bim["SNP"].values, np.arange(n_snp)))
        wb = wb.loc[wb["SNP"].isin(snp2idx).values].reset_index(drop=True)
        reg_idx = np.array([snp2idx[s] for s in wb["SNP"].values], dtype=np.int64)

        bed_bytes = (plink_dir / f"1000G.EUR.QC.{ch}.bed").read_bytes()
        n_bps = (n_ind + 3) // 4
        raw = np.frombuffer(bed_bytes[3:], dtype=np.uint8).reshape(n_snp, n_bps)
        G = lut[raw].reshape(n_snp, n_bps * 4)[:, :n_ind]
        nan_m = np.isnan(G)
        if nan_m.any():
            means = np.nanmean(G, axis=1, keepdims=True)
            G = np.where(nan_m, means, G)
        else:
            means = G.mean(axis=1, keepdims=True)
        G -= means
        stds = G.std(axis=1, keepdims=True)
        ok_s = stds[:, 0] > 0
        G[ok_s] /= stds[ok_s]
        G[~ok_s] = 0.0

        ann_ch = np.zeros((len(reg_idx), K + 1), dtype=np.float32)
        cm_max_prefix = np.maximum.accumulate(cm_v)
        cm_min_suffix = np.minimum.accumulate(cm_v[::-1])[::-1]
        blk = 2000
        inv_n = 1.0 / float(n_ind)
        inv_nm2 = 1.0 / float(n_ind - 2)
        if use_cuda:
            G_t = torch.from_numpy(G).to(dev)
            A_t = torch.from_numpy(A_ref).to(dev)
            cm_t = torch.from_numpy(cm_v).to(dev)
            for b0 in range(0, len(reg_idx), blk):
                b1 = min(b0 + blk, len(reg_idx))
                q_idx = reg_idx[b0:b1]
                q_cm = cm_v[q_idx]
                j_lo = int(np.searchsorted(cm_max_prefix, q_cm.min() - 1.0, side="left"))
                j_hi = int(np.searchsorted(cm_min_suffix, q_cm.max() + 1.0, side="right"))
                q_idx_t = torch.from_numpy(q_idx).to(dev)
                R = torch.mm(G_t[q_idx_t], G_t[j_lo:j_hi].T) * inv_n
                R2 = R * R
                R2_adj = R2 - (1.0 - R2) * inv_nm2
                mask = (torch.abs(cm_t[q_idx_t, None] - cm_t[None, j_lo:j_hi]) <= 1.0).to(torch.float32)
                ann_ch[b0:b1] = torch.mm(R2_adj * mask, A_t[j_lo:j_hi]).cpu().numpy()
            del G_t, A_t, cm_t
            torch.cuda.empty_cache()
        else:
            for b0 in range(0, len(reg_idx), blk):
                b1 = min(b0 + blk, len(reg_idx))
                q_idx = reg_idx[b0:b1]
                q_cm = cm_v[q_idx]
                j_lo = int(np.searchsorted(cm_max_prefix, q_cm.min() - 1.0, side="left"))
                j_hi = int(np.searchsorted(cm_min_suffix, q_cm.max() + 1.0, side="right"))
                R = (G[q_idx] @ G[j_lo:j_hi].T) * inv_n
                R2 = R * R
                R2_adj = R2 - (1.0 - R2) * inv_nm2
                mask = (np.abs(q_cm[:, None] - cm_v[None, j_lo:j_hi]) <= 1.0).astype(np.float32)
                ann_ch[b0:b1] = (R2_adj * mask) @ A_ref[j_lo:j_hi]

        snps_list.append(wb["SNP"].values)
        w_list.append(wb["L2"].values.astype(np.float64))
        base_list.append(wb[base_cols].values.astype(np.float64))
        cts_list.append(ann_ch[:, :K])
        ctrl_expr_list.append(ann_ch[:, K].astype(np.float64))

    all_snps = np.concatenate(snps_list)
    all_w = np.concatenate(w_list)
    all_base = np.vstack(base_list)
    all_cts = np.vstack(cts_list)  # float32 (1.18M, 453)
    all_ctrl_expr = np.concatenate(ctrl_expr_list)  # float64 (1.18M,)
    snp_index = dict(zip(all_snps, np.arange(len(all_snps))))
    print(
        f"[LDSC-453] Computed 1 cM LD scores ({len(all_snps):,} HM3 SNPs x {K} clusters + All_expressed_genes, "
        f"top {n_top}/{n_elig} genes +-100kb, linear CPM, device={dev}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    ldsc_results: dict[str, pd.DataFrame] = {}
    ldsc_intercepts: dict[str, float] = {}
    for slug, pval_p in trait_pval_paths.items():
        t1 = time.time()
        df_p = pd.read_csv(pval_p, sep="\t")
        df_p["ld_idx"] = df_p["SNP"].map(snp_index)
        df_p = df_p.dropna(subset=["ld_idx"]).copy()
        df_p["ld_idx"] = df_p["ld_idx"].astype(np.int64)
        df_p = df_p.sort_values("ld_idx").reset_index(drop=True)

        chi2 = stats.chi2.isf(np.clip(df_p["P"].values, 1e-300, 1.0), 1)
        n_arr = df_p["NEFF"].values.astype(np.float64)
        chisq_max = max(80.0, 0.001 * float(np.max(n_arr)))
        ok = np.isfinite(chi2) & (chi2 <= chisq_max) & (n_arr > 0)
        chi2, n_arr, li = chi2[ok], n_arr[ok], df_p["ld_idx"].values[ok]

        # 53-category baseline_v1.2 + 54th All_expressed_genes control annotation
        B_use = np.column_stack([all_base[li], all_ctrl_expr[li]])
        w_ld = np.fmax(all_w[li], 1.0)
        n_m, p_b = B_use.shape

        # O(1) column scaling matching bulik/ldsc so intercept is strictly well-conditioned
        n_mean = float(np.mean(n_arr))
        n_sc = n_arr / n_mean
        ld_sc = 0.01
        X_ctrl = np.empty((n_m, p_b + 1), dtype=np.float64)
        X_ctrl[:, :p_b] = (B_use * ld_sc) * n_sc[:, None]
        X_ctrl[:, p_b] = 1.0

        w0 = 1.0 / w_ld
        Xw0 = X_ctrl * w0[:, None]
        theta0 = np.linalg.lstsq(Xw0.T @ X_ctrl, Xw0.T @ chi2, rcond=None)[0]
        c_hat = np.clip(X_ctrl @ theta0, 1.0, None)
        w = (1.0 / (2.0 * c_hat * c_hat)) / w_ld

        n_blocks = 200
        edges = np.linspace(0, n_m, n_blocks + 1, dtype=np.int64)
        p_ctrl = p_b + 1
        A_blk = np.zeros((n_blocks, p_ctrl, p_ctrl), dtype=np.float64)
        v_blk = np.zeros((n_blocks, p_ctrl), dtype=np.float64)
        a_blk = np.zeros((n_blocks, K), dtype=np.float64)
        c_blk = np.zeros((n_blocks, K, p_ctrl), dtype=np.float64)
        u_blk = np.zeros((n_blocks, K), dtype=np.float64)

        wXc = X_ctrl * w[:, None]
        wy = w * chi2
        for b in range(n_blocks):
            s0, s1 = edges[b], edges[b + 1]
            Xc_b = X_ctrl[s0:s1]
            A_blk[b] = wXc[s0:s1].T @ Xc_b
            v_blk[b] = Xc_b.T @ wy[s0:s1]
            Xg_b = (all_cts[li[s0:s1]].astype(np.float64) * ld_sc) * n_sc[s0:s1, None]
            wXg_b = w[s0:s1, None] * Xg_b
            a_blk[b] = np.einsum("ik,ik->k", wXg_b, Xg_b)
            c_blk[b] = wXg_b.T @ Xc_b
            u_blk[b] = wXg_b.T @ chi2[s0:s1]

        A_tot = A_blk.sum(axis=0)
        v_tot = v_blk.sum(axis=0)
        a_tot = a_blk.sum(axis=0)
        c_tot = c_blk.sum(axis=0)
        u_tot = u_blk.sum(axis=0)

        try:
            A_inv = np.linalg.inv(A_tot)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(A_tot)
        th_wls = A_inv @ v_tot
        ic_wls = float(th_wls[-1])
        ldsc_intercepts[slug] = ic_wls
        num_full = u_tot - c_tot @ th_wls
        den_full = a_tot - np.einsum("kp,pq,kq->k", c_tot, A_inv, c_tot)
        tau_full = num_full / np.where(np.abs(den_full) > 1e-30, den_full, 1e-30)

        jk_taus = np.empty((n_blocks, K), dtype=np.float64)
        for b in range(n_blocks):
            Dm = A_tot - A_blk[b]
            try:
                D_inv = np.linalg.inv(Dm)
            except np.linalg.LinAlgError:
                D_inv = np.linalg.pinv(Dm)
            cm_b = c_tot - c_blk[b]
            den = (a_tot - a_blk[b]) - np.einsum("kp,pq,kq->k", cm_b, D_inv, cm_b)
            num = (u_tot - u_blk[b]) - cm_b @ (D_inv @ (v_tot - v_blk[b]))
            jk_taus[b] = num / np.where(np.abs(den) > 1e-30, den, 1e-30)

        jk_se = np.sqrt(((n_blocks - 1.0) / n_blocks) * np.sum((jk_taus - jk_taus.mean(axis=0, keepdims=True)) ** 2, axis=0))
        z_vals = tau_full / np.maximum(jk_se, 1e-30)
        p_vals = stats.norm.sf(z_vals)
        ord_i = np.argsort(p_vals)
        q_sorted = np.minimum.accumulate((p_vals[ord_i] * K / np.arange(1, K + 1))[::-1])[::-1]
        q_vals = np.empty_like(p_vals)
        q_vals[ord_i] = np.clip(q_sorted, 0.0, 1.0)

        # Convert scaled regression coefficients back to natural per-SNP heritability units
        nat_scale = ld_sc / n_mean
        rdf = pd.DataFrame({
            "VARIABLE": uniq_cl,
            "Coefficient": tau_full * nat_scale,
            "SE": jk_se * nat_scale,
            "Z": z_vals,
            "P": p_vals,
            "FDR": q_vals,
        }).sort_values("P").reset_index(drop=True)
        ldsc_results[slug] = rdf
        print(
            f"[LDSC-453 {slug}] {n_m:,} HM3 SNPs, intercept={ic_wls:.4f} -> "
            f"{int((rdf['FDR']<0.05).sum())}/453 clusters FDR<0.05 in {time.time()-t1:.1f}s",
            flush=True,
        )

    return ldsc_results, ldsc_intercepts


def score_fig7c_deephumanbg(d: Path, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Run DeepHumanBG (finetune_epoch_12.keras) Ref - Alt & Alt - Ref scoring across all 59 calibrated Groups."""
    t0 = time.time()
    model, _ = load_deephumanbg()
    win = int(model.input_shape[1])
    half = win // 2
    fasta = open_hg38_fasta()

    peaks_df = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
    peaks_df.columns = [canon_group(c) for c in peaks_df.columns]
    idx_to_group, group_to_idx = calibrate_deephumanbg_channels(model, fasta, peaks_df=peaks_df, seed=seed)

    bed = pd.read_csv(
        d / "atac_human_consensus_peaks.bed", sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"]
    )

    rows_ra_all: dict[str, dict[str, float]] = {}
    rows_ar_all: dict[str, dict[str, float]] = {}
    snp_meta = []
    for rs, gene, ch, pos, a1, a2 in FIG7C_SNPS:
        hit = bed[(bed["chr"] == ch) & (bed["start"] <= pos) & (bed["end"] >= pos)]
        ctr = int((hit.iloc[0]["start"] + hit.iloc[0]["end"]) // 2) if len(hit) else pos
        ws = ctr - half
        s_ref = str(fasta[ch][ws : ws + win]).upper()
        rel = (pos - 1) - ws
        rb = s_ref[rel]
        ab = a2 if rb == a1 else (a1 if rb == a2 else a2)
        s_alt = s_ref[:rel] + ab + s_ref[rel + 1 :]
        p_ref = np.squeeze(model.predict(one_hot_seq(s_ref)[None, :, :], verbose=0))
        p_alt = np.squeeze(model.predict(one_hot_seq(s_alt)[None, :, :], verbose=0))
        d_ra = p_ref - p_alt
        d_ar = p_alt - p_ref
        rows_ra_all[rs] = {g: float(d_ra[group_to_idx[g]]) for g in idx_to_group}
        rows_ar_all[rs] = {g: float(d_ar[group_to_idx[g]]) for g in idx_to_group}
        top_g = max(GROUPS_18_TABLE_S20, key=lambda g: abs(rows_ra_all[rs][g]))
        snp_meta.append({
            "rsid": rs,
            "gene": gene,
            "coord": f"{ch}:{pos}",
            "ref": rb,
            "alt": ab,
            "in_consensus_ccre": bool(len(hit) > 0),
            "top_group_18": top_g,
            "top_delta_alt_minus_ref": rows_ar_all[rs][top_g],
            "top_delta_ref_minus_alt": rows_ra_all[rs][top_g],
        })

    mat_ra_59 = pd.DataFrame.from_dict(rows_ra_all, orient="index")[idx_to_group]
    mat_ar_59 = pd.DataFrame.from_dict(rows_ar_all, orient="index")[idx_to_group]
    try:
        fasta.close()
    except Exception:
        pass
    z_ra_59 = mat_ra_59.sub(mat_ra_59.mean(axis=1), axis=0).div(mat_ra_59.std(axis=1).replace(0, 1.0), axis=0).clip(-1.0, 1.0)
    print(f"[DeepHumanBG] Scored {len(FIG7C_SNPS)} SCZ SNPs across {len(idx_to_group)} Groups in {time.time()-t0:.1f}s", flush=True)
    return mat_ra_59, mat_ar_59, z_ra_59, snp_meta


def make_squircle_marker(n: float = 3.2, n_pts: int = 48) -> mpath.Path:
    """Create a smooth rounded-square (superellipse) marker normalized to [-0.5, 0.5]
    so its diameter matches matplotlib built-in 'o' and 's' markers at the same scatter s."""
    t = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    x = 0.5 * np.sign(ct) * (np.abs(ct) ** (2.0 / n))
    y = 0.5 * np.sign(st) * (np.abs(st) ** (2.0 / n))
    verts = np.column_stack([np.append(x, x[0]), np.append(y, y[0])])
    codes = [mpath.Path.MOVETO] + [mpath.Path.LINETO] * (len(verts) - 2) + [mpath.Path.CLOSEPOLY]
    return mpath.Path(verts, codes)


def plot_stacked_fig7bc(
    plot_counts: dict[str, dict[str, int]],
    mat_ra_59: pd.DataFrame,
    z_ra_59: pd.DataFrame,
    out_png: Path,
) -> None:
    """Render the exact stacked Figure 7B (top) + Figure 7C (bottom) composite matching main-16.png
    with exact published Panel 7B marker diameters and whitespace proportions."""
    fig = plt.figure(figsize=(10.8, 8.3), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.16, 1.0],
        width_ratios=[17.0, 6.0],
        hspace=0.0,
        wspace=0.0,
        left=0.255, right=0.955, top=0.885, bottom=0.215,
    )
    ax_b_left = fig.add_subplot(gs[0, 0])
    ax_b_right = fig.add_subplot(gs[0, 1])
    ax_c_left = fig.add_subplot(gs[1, 0])
    ax_c_right = fig.add_subplot(gs[1, 1])

    y_rows_b = [0.0, 1.0, 2.0, 3.0, 4.9, 5.9]
    y_dash = 4.02
    y_top_b, y_bot_b = -0.65, 6.55
    traits_b = [
        ("SCZ", "Schizophrenia", True),
        ("MDD", "Depression", True),
        ("BD", "Bipolar Disorder", True),
        ("PTSD", "PTSD", True),
        ("AD", "Alzheimer Disease", False),
        ("AncientDNA", "Ancient DNA", False),
    ]

    squircle = make_squircle_marker(n=3.2)

    def _size_7b(cnt: int) -> float:
        # Calibrated to fig7bc-published.png pixel diameters (cnt=1 ~ 5.5pt, cnt=7 ~ 12.2pt, cnt=15 ~ 19.2pt)
        return float(12.0 + 22.0 * cnt)

    # Panel B Left (15 neuronal Groups + 2-column white gap at 9..10)
    for ri, (slug, _label, _use_ldsc) in enumerate(traits_b):
        yc = y_rows_b[ri]
        vc = plot_counts[slug]
        for ci, gname in NEURONAL_SLOTS:
            if gname is None:
                continue
            cnt = int(vc.get(gname, 0))
            if cnt <= 0:
                continue
            ax_b_left.scatter(
                [ci], [yc],
                s=_size_7b(cnt),
                marker=squircle,
                c=[PUBLISHED_GROUP_COLORS.get(gname, "#555555")],
                edgecolors="none",
                zorder=4,
            )

    # Panel B Right (6 Non-neuronal Groups)
    for ri, (slug, _label, _use_ldsc) in enumerate(traits_b):
        yc = y_rows_b[ri]
        vc = plot_counts[slug]
        for ci, gname, _disp in NONNEURON_SLOTS:
            cnt = int(vc.get(gname, 0))
            if cnt <= 0:
                continue
            ax_b_right.scatter(
                [ci], [yc],
                s=_size_7b(cnt),
                marker=squircle,
                c=[PUBLISHED_GROUP_COLORS.get(gname, "#555555")],
                edgecolors="none",
                zorder=4,
            )

    ax_b_left.set_xlim(-0.5, 16.5)
    ax_b_left.set_ylim(y_bot_b, y_top_b)
    ax_b_left.axhline(y_dash, color="#444444", ls="--", lw=0.85, zorder=2)
    for xdiv in (3.5, 6.5):
        ax_b_left.axvline(xdiv, color="#333333", lw=0.8, zorder=2)
    for spn in ("top", "right"):
        ax_b_left.spines[spn].set_visible(False)
    for spn in ("left", "bottom"):
        ax_b_left.spines[spn].set_color("#333333")
        ax_b_left.spines[spn].set_linewidth(0.85)
    ax_b_left.set_xticks([])
    ax_b_left.set_yticks([])

    ax_b_left.text(1.5, y_top_b - 0.12, "Dorsal\nSPNs", ha="center", va="bottom", fontsize=11.0, fontweight="medium")
    ax_b_left.text(5.0, y_top_b - 0.12, "Ventral\nSPNs", ha="center", va="bottom", fontsize=11.0, fontweight="medium")
    ax_b_left.text(11.5, y_top_b - 0.12, "Interneurons\n(GABA)", ha="center", va="bottom", fontsize=11.0, fontweight="medium")

    for ri, (_slug, label, use_ldsc) in enumerate(traits_b):
        yc = y_rows_b[ri]
        ax_b_left.text(
            -1.0, yc - 0.14, label,
            ha="right", va="center", fontsize=10.5, color="#111111", clip_on=False,
        )
        if use_ldsc:
            ax_b_left.text(
                -1.05, yc + 0.30, "LDSC",
                ha="right", va="center", fontsize=7.6, fontweight="bold", color="white", clip_on=False,
                bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.25", fc="#7c6fb0", ec="none"),
            )
            ax_b_left.text(
                -2.65, yc + 0.30, "MAGMA",
                ha="right", va="center", fontsize=7.6, fontweight="bold", color="white", clip_on=False,
                bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.25", fc="#1c64a6", ec="none"),
            )
        else:
            ax_b_left.text(
                -1.05, yc + 0.30, "MAGMA",
                ha="right", va="center", fontsize=7.6, fontweight="bold", color="white", clip_on=False,
                bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.25", fc="#1c64a6", ec="none"),
            )

    ax_b_right.set_xlim(-0.5, 5.5)
    ax_b_right.set_ylim(y_bot_b, y_top_b)
    ax_b_right.axhline(y_dash, color="#444444", ls="--", lw=0.85, zorder=2)
    ax_b_right.text(
        2.5, y_dash, "Non-neuronal",
        ha="center", va="center", fontsize=10.5, color="#111111", zorder=5,
        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"),
    )
    ax_b_right.spines["top"].set_visible(False)
    for spn in ("left", "right", "bottom"):
        ax_b_right.spines[spn].set_color("#333333")
        ax_b_right.spines[spn].set_linewidth(0.85)
    ax_b_right.set_yticks([])
    ax_b_right.set_xticks([c for c, _, _ in NONNEURON_SLOTS])
    ax_b_right.set_xticklabels([disp for _, _, disp in NONNEURON_SLOTS], rotation=90, ha="center", va="top", fontsize=8.8)
    ax_b_right.tick_params(axis="x", length=0, pad=4)

    # Boxed legend ("No. of significant clusters": 1, 7, 15) using the exact same _size_7b scale
    leg_box = mpatches.FancyBboxPatch(
        (0.32, 0.08), 4.36, 2.75,
        boxstyle="square,pad=0.0", fc="white", ec="#333333", lw=0.75, zorder=5,
    )
    ax_b_right.add_patch(leg_box)
    ax_b_right.text(2.5, 0.62, "No. of significant\nclusters", ha="center", va="center", fontsize=8.0, zorder=6)
    for y_l, val_l in [(1.30, 1), (1.76, 7), (2.36, 15)]:
        ax_b_right.scatter([2.15], [y_l], s=_size_7b(val_l), marker="o", c="#7f7f7f", edgecolors="none", zorder=6)
        ax_b_right.text(2.90, y_l, str(val_l), ha="left", va="center", fontsize=8.2, zorder=6)

    # Panel C Left
    ax_c_left.set_xlim(-0.5, 16.5)
    ax_c_left.set_ylim(len(FIG7C_SNPS) - 0.35, -0.65)
    ax_c_left.axvspan(8.5, 10.5, facecolor="#d9d9d9", edgecolor="none", zorder=1)
    for xdiv in (3.5, 6.5):
        ax_c_left.axvline(xdiv, color="#333333", lw=0.8, zorder=2)

    def _size_7c(mag_val: float) -> float:
        m_clip = min(float(mag_val), 100.0)
        return float(3.5 + 2.85 * m_clip)

    for ri, (rs, _gene, *_rest) in enumerate(FIG7C_SNPS):
        for ci, gname in NEURONAL_SLOTS:
            if gname is None:
                continue
            vz = float(z_ra_59.loc[rs, gname])
            vm = abs(float(mat_ra_59.loc[rs, gname]))
            ax_c_left.scatter(
                [ci], [ri],
                s=_size_7c(vm),
                c=[vz], cmap="coolwarm", vmin=-1.0, vmax=1.0,
                edgecolors="none", zorder=4,
            )

    for spn in ("top", "right", "left", "bottom"):
        ax_c_left.spines[spn].set_color("#333333")
        ax_c_left.spines[spn].set_linewidth(0.85)

    tick_pos = [ci for ci, gname in NEURONAL_SLOTS if gname is not None]
    tick_lbl = [gname for _, gname in NEURONAL_SLOTS if gname is not None]
    ax_c_left.set_xticks(tick_pos)
    ax_c_left.set_xticklabels(tick_lbl, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.8)
    ax_c_left.tick_params(axis="x", length=0, pad=3)

    ax_c_left.set_yticks(range(len(FIG7C_SNPS)))
    ax_c_left.set_yticklabels([f"{rs} ({gene})" for rs, gene, *_ in FIG7C_SNPS], fontsize=9.2)
    ax_c_left.tick_params(axis="y", length=0, pad=5)
    ax_c_left.set_ylabel("Schizophrenia\nGWAS SNPs", fontsize=10.5, labelpad=14)

    # Panel C Right (colorbar + |Change in prediction| dot-size legend)
    ax_c_right.axis("off")
    pos_cr = ax_c_right.get_position()

    cax = fig.add_axes([pos_cr.x0 + pos_cr.width * 0.20, pos_cr.y0 - 0.01, pos_cr.width * 0.17, pos_cr.height * 0.56])
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(-1.0, 1.0))
    cb = fig.colorbar(sm, cax=cax, ticks=[-1.0, 0.0, 1.0])
    cb.ax.set_yticklabels(["-1.0", "0.0", "1.0"], fontsize=9.0)
    cb.outline.set_edgecolor("#222222")
    cb.outline.set_linewidth(0.9)
    cb.set_label("Scaled change in\nPrediction Score", rotation=270, labelpad=24, fontsize=9.5, va="bottom")

    lax = fig.add_axes([pos_cr.x0 + pos_cr.width * 0.14, pos_cr.y0 - 0.165, pos_cr.width * 0.72, 0.135])
    lax.set_xlim(0.0, 1.0)
    lax.set_ylim(0.0, 1.0)
    lax.axis("off")
    for yl, sz_v in [(0.78, 10), (0.50, 50), (0.16, 100)]:
        lax.scatter([0.16], [yl], s=_size_7c(sz_v), marker="o", c="#7f7f7f", edgecolors="none")
        lax.text(0.32, yl, str(sz_v), ha="left", va="center", fontsize=9.2)
    lax.text(0.76, 0.48, "|Change in\nprediction|", ha="center", va="center", rotation=270, fontsize=9.5)

    fig.text(0.025, 0.915, "B", fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.025, 0.500, "C", fontsize=17, fontweight="bold", ha="left", va="top")

    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    d = data_dir()
    out = out_dir()
    seed = rp_seed()
    work = out / "_fig7bc_work"
    work.mkdir(parents=True, exist_ok=True)

    # 1. Stream raw human snRNA-seq UMI matrix once -> 453-cluster log1p(raw_UMI) means + raw UMI sums
    cl_mean, cl_umi, uniq_cl, h_ensg, clust2grp = compute_human_453_expression(d)

    # 2. Bioconductor org.Hs.eg.db v3.12.0 SQLite strict 1-to-1 NCBI protein-coding non-LOC mapping
    ensg2e = load_org_hs_eg_db_1to1(d, work)
    loc37_p = d / "NCBI37.3.gene.loc.extendedMHCexcluded"
    loc38_p = d / "NCBI38.3.gene.loc.extendedMHCexcluded"
    loc37 = load_gene_loc(loc37_p)
    loc38 = load_gene_loc(loc38_p)

    cov37 = work / "human_453_spec_orgdb_ncbi37.txt"
    cov38 = work / "human_453_spec_orgdb_ncbi38.txt"
    _, keep_gi_37, eids_37 = build_magma_specificity(cl_mean, uniq_cl, h_ensg, ensg2e, loc37, cov37)
    build_magma_specificity(cl_mean, uniq_cl, h_ensg, ensg2e, loc38, cov38)

    # 3. Run MAGMA v1.10 subprocesses across all 6 open GWAS traits (window=35,10; ncol=NEFF where available)
    magma_bin = ensure_magma_binary(d, work)
    ref_bed = ensure_g1000_eur(d, work)

    trait_specs = [
        ("SCZ", d / "PGC3_SCZ_wave3.european.autosome.public.v3.vcf.tsv.gz", loc37_p, cov37, "ID", "CHROM", "POS", "PVAL", "NEFF", 1.0, None, "\t"),
        ("MDD", d / "pgc-mdd2025_no23andMe_eur_v3-49-24-11.tsv.gz", loc37_p, cov37, "ID", "CHROM", "POS", "PVAL", "NEFF", 1.0, None, "\t"),
        ("BD", d / "bip2024_eur_no23andMe.gz", loc37_p, cov37, "SNP", "CHR", "BP", "P", "Neff_half", 2.0, None, None),
        ("PTSD", d / "eur_ptsd_pcs_v4_aug3_2021.vcf.gz", loc37_p, cov37, "ID", "CHROM", "POS", "P", "NEFF", 1.0, None, "\t"),
        ("AD", d / "GCST90027158_buildGRCh38.tsv.gz", loc38_p, cov38, "variant_id", "chromosome", "base_pair_location", "p_value", None, 1.0, 487511, "\t"),
        ("AncientDNA", d / "Selection_Summary_Statistics_01OCT2025.tsv.gz", loc37_p, cov37, "RSID", "CHROM", "POS", "P_X", None, 1.0, 14943, "\t"),
    ]

    magma_dfs: dict[str, pd.DataFrame] = {}
    magma_counts: dict[str, dict[str, int]] = {}
    trait_pvals: dict[str, Path] = {}
    n_snps_map: dict[str, int] = {}

    for slug, gz_p, loc_p, cov_p, rsc, chc, poc, pvc, nec, nem, fn, sep in trait_specs:
        gsa, pval_p, n_kept = run_magma_trait(
            magma_bin, ref_bed, loc_p, cov_p, work, gz_p, slug,
            rs_col=rsc, chr_col=chc, pos_col=poc, p_col=pvc,
            neff_col=nec, neff_mult=nem, fixed_n=fn, sep=sep,
        )
        gsa["Group"] = gsa["VARIABLE"].map(clust2grp)
        gsa.to_csv(out / f"fig7b_magma_{slug.lower()}.csv", index=False)
        magma_dfs[slug] = gsa
        magma_counts[slug] = gsa[gsa["P"] < 1e-4]["Group"].value_counts().to_dict()
        trait_pvals[slug] = pval_p
        n_snps_map[slug] = n_kept

    # 4. Run GPU-vectorized 453-cluster Yao et al. (2025) TDEP-LDSC (linear CPM + All_expressed_genes + O(1) intercept)
    base_dir, weights_dir, plink_dir = ensure_ldsc_refs(d, work)
    ldsc_dfs, ldsc_intercepts = run_tdep_ldsc_453clusters(
        cl_umi, uniq_cl, keep_gi_37, eids_37, loc37,
        base_dir, weights_dir, plink_dir,
        {k: trait_pvals[k] for k in ("SCZ", "MDD", "BD", "PTSD")},
    )

    both_counts: dict[str, dict[str, int]] = {}
    ldsc_sig_cl_counts: dict[str, int] = {}
    for slug, rdf in ldsc_dfs.items():
        rdf["Group"] = rdf["VARIABLE"].map(clust2grp)
        rdf.to_csv(out / f"fig7b_tdep_ldsc_453cl_{slug.lower()}.csv", index=False)
        ldsc_sig_cl_counts[slug] = int((rdf["FDR"] < 0.05).sum())
        mg = magma_dfs[slug][["VARIABLE", "P", "Group"]].rename(columns={"P": "P_magma"})
        comb = rdf.merge(mg, on=["VARIABLE", "Group"])
        both_sig = comb[(comb["P_magma"] < 1e-4) & (comb["FDR"] < 0.05)]
        both_counts[slug] = both_sig["Group"].value_counts().to_dict()

    # Panel B plots cluster-by-cluster MAGMA & LDSC intersection for the 4 psychiatric traits, MAGMA-only for AD & Ancient DNA
    plot_counts = {
        "SCZ": both_counts["SCZ"],
        "MDD": both_counts["MDD"],
        "BD": both_counts["BD"],
        "PTSD": both_counts["PTSD"],
        "AD": magma_counts["AD"],
        "AncientDNA": magma_counts["AncientDNA"],
    }

    # 5. Run DeepHumanBG 8-SNP Ref - Alt & Alt - Ref scoring (Panel 7C)
    mat_ra_59, mat_ar_59, z_ra_59, snp_meta = score_fig7c_deephumanbg(d, seed)
    mat_ar_59[GROUPS_18_TABLE_S20].to_csv(out / "fig7c_deephumanbg_8snps_alt_minus_ref.csv")
    mat_ra_59[GROUPS_18_TABLE_S20].to_csv(out / "fig7c_deephumanbg_8snps_ref_minus_alt_author_conv.csv")
    mat_ra_59.to_csv(out / "fig7c_deephumanbg_8snps_59groups_ref_minus_alt.csv")
    pd.DataFrame(snp_meta).to_csv(out / "fig7c_8snps_summary.csv", index=False)

    # 6. Render stacked composite Figure 7B-C
    plot_stacked_fig7bc(plot_counts, mat_ra_59, z_ra_59, out / "fig7bc.png")

    # 7. Compute comprehensive verification metrics
    ad_sig = magma_dfs["AD"][magma_dfs["AD"]["P"] < 1e-4]
    ad_vc = magma_counts["AD"]
    ad_neuronal_fp = int((~ad_sig["Group"].isin(NONNEURON_GROUPS)).sum())

    anc_sig = magma_dfs["AncientDNA"][magma_dfs["AncientDNA"]["P"] < 1e-4]
    anc_vc = magma_counts["AncientDNA"]
    anc_neuronal_fp = int((~anc_sig["Group"].isin(NONNEURON_GROUPS)).sum())

    scz_vc = magma_counts["SCZ"]
    mdd_vc = magma_counts["MDD"]
    bd_vc = magma_counts["BD"]
    ptsd_vc = magma_counts["PTSD"]

    scz_ok = (
        scz_vc.get("STRv D1 NUDAP eSPN", 0) >= 10
        and scz_vc.get("STRv D2 SPN", 0) >= 5
        and scz_vc.get("VIP GABA", 0) >= 10
    )

    neuronal_15 = [g for _, g in NEURONAL_SLOTS if g is not None]
    nonneur_6 = [g for _, g, _ in NONNEURON_SLOTS]
    scz_pub_15 = set(neuronal_15)
    mdd_pub_7 = {"STRd D2 Striosome SPN", "STRv D2 SPN", "STRv D1 NUDAP eSPN", "GPe MEIS2-SOX6 GABA", "OB FRMD7 GABA", "VIP GABA", "STR SST-RSPO2 GABA"}
    bd_pub_8 = {"STRd D1 Striosome SPN", "STRd D2 Matrix SPN", "STRv D1 SPN", "STRv D2 SPN", "STRv D1 NUDAP eSPN", "GPe MEIS2-SOX6 GABA", "LAMP5-CXCL14 GABA", "STR SST-RSPO2 GABA"}
    ptsd_pub_1 = {"GPe MEIS2-SOX6 GABA"}
    ad_pub_5 = {"ImOligo", "ImAstro", "Microglia", "BAM", "T cell"}
    anc_pub_4 = {"ImOligo", "Microglia", "BAM", "Endo"}

    scz_obs_15 = {g for g in neuronal_15 if both_counts["SCZ"].get(g, 0) > 0}
    mdd_obs_15 = {g for g in neuronal_15 if both_counts["MDD"].get(g, 0) > 0}
    bd_obs_15 = {g for g in neuronal_15 if both_counts["BD"].get(g, 0) > 0}
    ptsd_obs_15 = {g for g in neuronal_15 if both_counts["PTSD"].get(g, 0) > 0}
    ad_obs_6 = {g for g in nonneur_6 if ad_vc.get(g, 0) > 0}
    anc_obs_6 = {g for g in nonneur_6 if anc_vc.get(g, 0) > 0}

    ptsd_ldsc_gpe = ldsc_dfs["PTSD"][ldsc_dfs["PTSD"]["Group"] == "GPe MEIS2-SOX6 GABA"]
    ptsd_gpe_max_z = float(ptsd_ldsc_gpe["Z"].max()) if len(ptsd_ldsc_gpe) else 0.0
    ptsd_gpe_min_p = float(ptsd_ldsc_gpe["P"].min()) if len(ptsd_ldsc_gpe) else 1.0
    ptsd_gpe_min_fdr = float(ptsd_ldsc_gpe["FDR"].min()) if len(ptsd_ldsc_gpe) else 1.0

    rs188_gpe_ra = float(mat_ra_59.loc["rs1883123", "GPe MEIS2-SOX6 GABA"])
    rs188_gpe_ar = float(mat_ar_59.loc["rs1883123", "GPe MEIS2-SOX6 GABA"])
    rs188_top_g = max(GROUPS_18_TABLE_S20, key=lambda g: abs(float(mat_ra_59.loc["rs1883123", g])))

    # Table S20 largest-|effect| Group and sign (author Ref - Alt convention) for all 8 Figure 7C SNPs
    table_s20_top_signs = [
        ("rs700670", "STR D2 SMYD2-HTR7 SPN", -1),
        ("rs118134308", "GPe MEIS2-SOX6 GABA", -1),
        ("rs13262595", "LAMP5-LHX6 GABA", 1),
        ("rs7587598", "OB FRMD7 GABA", -1),
        ("rs1113736", "OB FRMD7 GABA", -1),
        ("rs2711117", "STRd D2 Matrix SPN", 1),
        ("rs1610602", "STRd D1 Striosome SPN", -1),
        ("rs1883123", "GPe MEIS2-SOX6 GABA", 1),
    ]
    snp_sign_metrics: dict[str, object] = {}
    n_snps_sign_match = 0
    for rs, s20_top_g, s20_sgn in table_s20_top_signs:
        val = float(mat_ra_59.loc[rs, s20_top_g])
        matched = bool((val > 0.0 and s20_sgn > 0) or (val < 0.0 and s20_sgn < 0))
        if matched:
            n_snps_sign_match += 1
        snp_sign_metrics[f"fig7c_{rs}_s20_top_val"] = round(val, 4)
        snp_sign_metrics[f"fig7c_{rs}_sign_matches_s20"] = matched
    snp_sign_metrics["fig7c_n_snps_matching_s20_sign"] = int(n_snps_sign_match)

    metrics = {
        "n_human_clusters_tested": int(len(magma_dfs["AD"])),
        "n_traits_tested": 6,
        "orgdb_1to1_genes_ncbi37_tested_scz": int(magma_dfs["SCZ"]["NGENES"].iloc[0]),
        "orgdb_1to1_genes_ncbi38_tested_ad": int(magma_dfs["AD"]["NGENES"].iloc[0]),
        # LDSC intercepts (well-conditioned O(1) design matrix verification)
        "scz_ldsc_intercept": round(ldsc_intercepts["SCZ"], 4),
        "mdd_ldsc_intercept": round(ldsc_intercepts["MDD"], 4),
        "bd_ldsc_intercept": round(ldsc_intercepts["BD"], 4),
        "ptsd_ldsc_intercept": round(ldsc_intercepts["PTSD"], 4),
        # Alzheimer Disease (MAGMA)
        "ad_magma_n_snps": int(n_snps_map["AD"]),
        "ad_magma_total_sig_clusters": int(len(ad_sig)),
        "ad_magma_microglia_sig_clusters": int(ad_vc.get("Microglia", 0)),
        "ad_magma_bam_sig_clusters": int(ad_vc.get("BAM", 0)),
        "ad_magma_imastro_sig_clusters": int(ad_vc.get("ImAstro", 0)),
        "ad_magma_imoligo_sig_clusters": int(ad_vc.get("ImOligo", 0)),
        "ad_magma_tcell_sig_clusters": int(ad_vc.get("T cell", 0)),
        "ad_magma_neuronal_false_positives": ad_neuronal_fp,
        "ad_magma_zero_neuronal_false_positives": bool(ad_neuronal_fp == 0),
        "ad_magma_pub5_groups_matched": int(len(ad_obs_6 & ad_pub_5)),
        "ad_magma_nonneur6_false_positives": int(len(ad_obs_6 - ad_pub_5)),
        "ad_magma_pub5_exact_match": bool(ad_obs_6 == ad_pub_5),
        # Ancient DNA (MAGMA)
        "ancient_dna_magma_n_snps": int(n_snps_map["AncientDNA"]),
        "ancient_dna_magma_total_sig_clusters": int(len(anc_sig)),
        "ancient_dna_magma_microglia_sig_clusters": int(anc_vc.get("Microglia", 0)),
        "ancient_dna_magma_bam_sig_clusters": int(anc_vc.get("BAM", 0)),
        "ancient_dna_magma_imoligo_sig_clusters": int(anc_vc.get("ImOligo", 0)),
        "ancient_dna_magma_endo_sig_clusters": int(anc_vc.get("Endo", 0)),
        "ancient_dna_magma_zero_neuronal_false_positives": bool(anc_neuronal_fp == 0),
        "ancient_dna_magma_pub4_groups_matched": int(len(anc_obs_6 & anc_pub_4)),
        "ancient_dna_magma_nonneur6_total_groups": int(len(anc_obs_6)),
        "ancient_dna_magma_nonneur6_false_positives": int(len(anc_obs_6 - anc_pub_4)),
        "ancient_dna_magma_pub4_exact_match": bool(anc_obs_6 == anc_pub_4),
        # Schizophrenia (MAGMA + 453-cluster TDEP-LDSC)
        "scz_magma_n_snps": int(n_snps_map["SCZ"]),
        "scz_magma_total_sig_clusters": int(sum(scz_vc.values())),
        "scz_magma_strv_d1_nudap_sig": int(scz_vc.get("STRv D1 NUDAP eSPN", 0)),
        "scz_magma_strv_d2_sig": int(scz_vc.get("STRv D2 SPN", 0)),
        "scz_magma_vip_sig": int(scz_vc.get("VIP GABA", 0)),
        "scz_magma_gpe_meis2_sox6_sig": int(scz_vc.get("GPe MEIS2-SOX6 GABA", 0)),
        "scz_magma_lamp5_cxcl14_sig": int(scz_vc.get("LAMP5-CXCL14 GABA", 0)),
        "scz_magma_ob_frmd7_sig": int(scz_vc.get("OB FRMD7 GABA", 0)),
        "scz_magma_strv_d1_sig": int(scz_vc.get("STRv D1 SPN", 0)),
        "scz_magma_str_d2_smyd2_sig": int(scz_vc.get("STR D2 SMYD2-HTR7 SPN", 0)),
        "scz_magma_ventral_spn_and_vip_enriched": bool(scz_ok),
        "scz_ldsc_n_clusters_fdr_lt_005": ldsc_sig_cl_counts["SCZ"],
        "scz_both_fig7b_neuronal_groups": int(len(scz_obs_15)),
        "scz_both_pub15_groups_matched": int(len(scz_obs_15 & scz_pub_15)),
        "scz_both_pub15_false_positives": int(len(scz_obs_15 - scz_pub_15)),
        "scz_both_str_d2_smyd2_sig": int(both_counts["SCZ"].get("STR D2 SMYD2-HTR7 SPN", 0)),
        "scz_both_strv_d1_sig": int(both_counts["SCZ"].get("STRv D1 SPN", 0)),
        "scz_both_str_lypd6_rspo2_sig": int(both_counts["SCZ"].get("STR LYPD6-RSPO2 GABA", 0)),
        "scz_both_total_sig_clusters": int(sum(both_counts["SCZ"].values())),
        # Depression / MDD (MAGMA + 453-cluster TDEP-LDSC)
        "mdd_magma_n_snps": int(n_snps_map["MDD"]),
        "mdd_magma_total_sig_clusters": int(sum(mdd_vc.values())),
        "mdd_magma_strv_d2_sig": int(mdd_vc.get("STRv D2 SPN", 0)),
        "mdd_magma_strv_d1_nudap_sig": int(mdd_vc.get("STRv D1 NUDAP eSPN", 0)),
        "mdd_magma_strd_d2_striosome_sig": int(mdd_vc.get("STRd D2 Striosome SPN", 0)),
        "mdd_magma_gpe_meis2_sox6_sig": int(mdd_vc.get("GPe MEIS2-SOX6 GABA", 0)),
        "mdd_magma_ventral_spn_enriched": bool(mdd_vc.get("STRv D2 SPN", 0) >= 8 and mdd_vc.get("STRv D1 NUDAP eSPN", 0) >= 6),
        "mdd_ldsc_n_clusters_fdr_lt_005": ldsc_sig_cl_counts["MDD"],
        "mdd_both_pub7_groups_matched": int(len(mdd_obs_15 & mdd_pub_7)),
        "mdd_both_neuronal15_total_groups": int(len(mdd_obs_15)),
        "mdd_both_pub7_false_positives": int(len(mdd_obs_15 - mdd_pub_7)),
        "mdd_both_pub7_exact_match": bool(mdd_obs_15 == mdd_pub_7),
        "mdd_both_strv_d2_sig": int(both_counts["MDD"].get("STRv D2 SPN", 0)),
        # Bipolar Disorder / BD (MAGMA + 453-cluster TDEP-LDSC)
        "bd_magma_n_snps": int(n_snps_map["BD"]),
        "bd_magma_total_sig_clusters": int(sum(bd_vc.values())),
        "bd_magma_strv_d2_sig": int(bd_vc.get("STRv D2 SPN", 0)),
        "bd_magma_strv_d1_nudap_sig": int(bd_vc.get("STRv D1 NUDAP eSPN", 0)),
        "bd_magma_ventral_spn_enriched": bool(bd_vc.get("STRv D2 SPN", 0) >= 4 and bd_vc.get("STRv D1 NUDAP eSPN", 0) >= 2),
        "bd_ldsc_n_clusters_fdr_lt_005": ldsc_sig_cl_counts["BD"],
        "bd_both_pub8_groups_matched": int(len(bd_obs_15 & bd_pub_8)),
        "bd_both_neuronal15_total_groups": int(len(bd_obs_15)),
        "bd_both_pub8_false_positives": int(len(bd_obs_15 - bd_pub_8)),
        "bd_both_pub8_exact_match": bool(bd_obs_15 == bd_pub_8),
        "bd_both_strv_d2_sig": int(both_counts["BD"].get("STRv D2 SPN", 0)),
        # PTSD (MAGMA + 453-cluster TDEP-LDSC)
        "ptsd_magma_n_snps": int(n_snps_map["PTSD"]),
        "ptsd_magma_total_sig_clusters": int(sum(ptsd_vc.values())),
        "ptsd_magma_gpe_meis2_sox6_sig": int(ptsd_vc.get("GPe MEIS2-SOX6 GABA", 0)),
        "ptsd_ldsc_n_clusters_fdr_lt_005": ldsc_sig_cl_counts["PTSD"],
        "ptsd_ldsc_gpe_meis2_sox6_max_z": round(ptsd_gpe_max_z, 4),
        "ptsd_ldsc_gpe_meis2_sox6_min_p": round(ptsd_gpe_min_p, 6),
        "ptsd_ldsc_gpe_meis2_sox6_min_fdr": round(ptsd_gpe_min_fdr, 6),
        "ptsd_both_gpe_meis2_sox6_sig": int(both_counts["PTSD"].get("GPe MEIS2-SOX6 GABA", 0)),
        "ptsd_both_pub1_groups_matched": int(len(ptsd_obs_15 & ptsd_pub_1)),
        "ptsd_both_neuronal15_total_groups": int(len(ptsd_obs_15)),
        "ptsd_both_pub1_false_positives": int(len(ptsd_obs_15 - ptsd_pub_1)),
        "ptsd_both_pub1_exact_match": bool(ptsd_obs_15 == ptsd_pub_1),
        "ptsd_gpe_meis2_sox6_both_magma_and_ldsc": bool(both_counts["PTSD"].get("GPe MEIS2-SOX6 GABA", 0) >= 1),
        # Panel 7C DeepHumanBG 8-SNP metrics
        "n_scz_snps_scored": len(FIG7C_SNPS),
        "n_bg_groups_plotted": 15,
        "n_bg_groups_table_s20": len(GROUPS_18_TABLE_S20),
        "rs1883123_top_group": rs188_top_g,
        "rs1883123_top_group_is_gpe_meis2_sox6": bool(rs188_top_g == "GPe MEIS2-SOX6 GABA"),
        "rs1883123_gpe_delta_alt_minus_ref": round(rs188_gpe_ar, 4),
        "rs1883123_gpe_delta_ref_minus_alt_table_s20": round(rs188_gpe_ra, 4),
        "rs1883123_alt_decreases_gpe_accessibility": bool(rs188_gpe_ar < 0.0),
        "rs1610602_ob_frmd7_delta_ref_minus_alt": round(float(mat_ra_59.loc["rs1610602", "OB FRMD7 GABA"]), 4),
        "rs13262595_lamp5_cxcl14_delta_ref_minus_alt": round(float(mat_ra_59.loc["rs13262595", "LAMP5-CXCL14 GABA"]), 4),
        **snp_sign_metrics,
    }
    write_metrics(metrics)
    print("FINAL METRICS:", metrics, flush=True)

    # Clean up large temporary unpacked archives / FASTA from $RP_OUT_DIR
    shutil.rmtree(work, ignore_errors=True)
    for tmp_fa in out.glob("_tmp_hg38.fa*"):
        try:
            tmp_fa.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
