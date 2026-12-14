# SPDX-License-Identifier: MIT
"""
Shared offline Ensembl release 102 cDNA + ncRNA transcript sequence length and
GC-content helper for Supplemental Figures S2B and S2C of Cohen et al.,
Cell 189(19), 6189-6207 (2026), DOI 10.1016/j.cell.2026.06.027.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

from _wt_spatial import load_binned_wt

_RE_GENE = re.compile(r"gene:(ENSMUSG\d+)")
_RE_SYM = re.compile(r"gene_symbol:(\S+)")
_RE_TBIO = re.compile(r"transcript_biotype:(\S+)")


def _resolve_fasta(data_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found in {data_dir}")


def parse_ensembl_length_gc(data_dir: Path) -> tuple[dict[str, tuple[int, float]], dict[str, tuple[int, float]]]:
    """
    Stream Ensembl GRCm38 release 102 cDNA and ncRNA gzipped FASTA files and return
    (by_ensmusg, by_symbol) mapping each gene to its canonical/longest transcript's
    (sequence_length_nt, gc_percent). Prefers protein_coding transcripts when available.
    """
    cdna_path = _resolve_fasta(
        data_dir,
        ["Mus_musculus.GRCm38.102.cdna.all.fa.gz", "Mus_musculus.GRCm38.cdna.all.fa.gz"],
    )
    ncrna_path = _resolve_fasta(
        data_dir,
        ["Mus_musculus.GRCm38.102.ncrna.fa.gz", "Mus_musculus.GRCm38.ncrna.fa.gz"],
    )

    # Track (is_protein_coding_int, seq_len, gc_pct) per gene
    by_gid: dict[str, tuple[int, int, float]] = {}
    by_sym: dict[str, tuple[int, int, float]] = {}

    for fpath in (cdna_path, ncrna_path):
        with gzip.open(fpath, "rt", encoding="utf-8", errors="ignore") as fh:
            gid: str | None = None
            sym: str | None = None
            is_pc = 0
            seq_len = 0
            gc_cnt = 0

            def _flush() -> None:
                if gid is not None and seq_len > 0:
                    gc_pct = 100.0 * gc_cnt / seq_len
                    cand = (is_pc, seq_len, gc_pct)
                    prev = by_gid.get(gid)
                    if prev is None or (cand[0], cand[1]) > (prev[0], prev[1]):
                        by_gid[gid] = cand
                    if sym is not None:
                        prev_s = by_sym.get(sym)
                        if prev_s is None or (cand[0], cand[1]) > (prev_s[0], prev_s[1]):
                            by_sym[sym] = cand

            for line in fh:
                if line.startswith(">"):
                    _flush()
                    m_g = _RE_GENE.search(line)
                    m_s = _RE_SYM.search(line)
                    m_b = _RE_TBIO.search(line)
                    gid = m_g.group(1) if m_g else None
                    sym = m_s.group(1) if m_s else None
                    is_pc = 1 if (m_b and m_b.group(1) == "protein_coding") else 0
                    seq_len = 0
                    gc_cnt = 0
                else:
                    s = line.strip().upper()
                    seq_len += len(s)
                    gc_cnt += s.count("G") + s.count("C")
            _flush()

    out_gid = {k: (v[1], v[2]) for k, v in by_gid.items()}
    out_sym = {k: (v[1], v[2]) for k, v in by_sym.items()}
    return out_gid, out_sym


def build_merfish_bulk_seq_table(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return:
      - targeted_df: all ~22,930 targeted MERFISH genes matched to Ensembl 102 (gene, length_nt, gc_pct)
      - paired_df: jointly positive MERFISH Sample 2 counts & GEO bulk RNA-seq FPKM genes
                   (gene, fpkm, merfish_counts, length_nt, gc_pct)
    """
    X, genes, sample, _ = load_binned_wt(data_dir / "binned_WT_ccf.h5ad")
    c2 = np.asarray(X[sample == "2"].sum(axis=0)).ravel().astype(np.float64)

    fp_raw = pd.read_excel(data_dir / "GSM9183702_gene_fpkm.xlsx")
    # Preserve exact Figure 2C FPKM aggregation by gene_name while keeping first Ensembl gene_id
    fp_sum = fp_raw.groupby("gene_name", sort=False)["Sample_1"].sum()
    fp_gid = fp_raw.groupby("gene_name", sort=False)["gene_id"].first().astype(str).str.split(".").str[0]

    by_gid, by_sym = parse_ensembl_length_gc(data_dir)

    targeted_rows = []
    paired_rows = []
    for g, cnt in zip(genes, c2):
        gid = fp_gid.get(g)
        rec = by_gid.get(gid) if (gid is not None and gid in by_gid) else by_sym.get(g)
        if rec is None:
            continue
        seq_len, gc_pct = rec
        targeted_rows.append((str(g), int(seq_len), float(gc_pct)))
        if g in fp_sum.index:
            fpkm = float(fp_sum[g])
            if fpkm > 0.0 and cnt > 0.0:
                paired_rows.append((str(g), fpkm, float(cnt), int(seq_len), float(gc_pct)))

    targeted_df = pd.DataFrame(targeted_rows, columns=["gene", "length_nt", "gc_pct"])
    paired_df = pd.DataFrame(paired_rows, columns=["gene", "fpkm", "merfish_counts", "length_nt", "gc_pct"])
    return targeted_df, paired_df
