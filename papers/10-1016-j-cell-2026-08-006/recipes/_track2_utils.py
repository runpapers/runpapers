"""Shared clean-room MIT utilities for early-grade HD single-nucleus and repeat-sizing recipes."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from typing import Iterable

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB on Linux."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return round(ru.ru_maxrss / 1024.0, 2)


def get_env_paths() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "42"))
    return data_dir, out_dir, seed


def write_outputs(
    out_dir: Path,
    recipe_id: str,
    panel: str,
    script_path: Path,
    helper_paths: Iterable[Path],
    metrics: dict,
    elapsed_s: float,
    figures: list[str],
) -> None:
    """Write metrics.json and result.json with exact runtime code_hashes."""
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    code_hashes: dict[str, str] = {}
    script_sha = sha256_file(script_path)
    code_hashes[f"recipes/{script_path.name}"] = script_sha
    for hp in helper_paths:
        code_hashes[f"recipes/{hp.name}"] = sha256_file(hp)

    res = {
        "recipe": recipe_id,
        "panel": panel,
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(float(elapsed_s), 2),
        "peak_rss_mb": peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": figures,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


def load_score_gene_sets(xlsx_path: Path) -> dict[str, list[str]]:
    """Read openxlsx-generated score_gene_sets.xlsx ('genes' long-format sheet) via reset_dimensions()."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["genes"]
    ws.reset_dimensions()
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    name_i = hdr.index("name")
    gene_i = hdr.index("gene")
    gene_sets: dict[str, list[str]] = {}
    for row in rows[1:]:
        if row is None or len(row) <= max(name_i, gene_i):
            continue
        nm = str(row[name_i]).strip() if row[name_i] is not None else ""
        gn = str(row[gene_i]).strip() if row[gene_i] is not None else ""
        if nm and gn and gn.lower() != "nan":
            gene_sets.setdefault(nm, []).append(gn)
    return {k: list(dict.fromkeys(v)) for k, v in gene_sets.items()}


def load_repeat_sizing(csv_gz_path: Path) -> pd.DataFrame:
    """Load GSE327439_percell_repeat_sizing.csv.gz indexed by Seurat barcode."""
    df = pd.read_csv(csv_gz_path, low_memory=False)
    df["seurat_barcode"] = df["snRNA_library"].astype(str) + "#" + df["rna_barcode"].astype(str) + "-1"
    return df.drop_duplicates(subset=["seurat_barcode"]).set_index("seurat_barcode")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment handling NaNs cleanly."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty_like(pv)
    res[order] = adj
    out[ok] = res
    return out


def enrichr_fisher_gmt(
    query_genes: Iterable[str],
    gmt_path: Path,
    background_n: int = 20000,
) -> pd.DataFrame:
    """Offline Fisher exact + BH enrichment against a static Enrichr GMT library."""
    qset = {g.strip().upper() for g in query_genes if g and str(g).strip()}
    q_n = len(qset)
    rows = []
    with gmt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()}
            if not genes:
                continue
            ov = qset & genes
            k = len(ov)
            if k == 0:
                continue
            m = len(genes)
            # 2x2 table: [[k, q_n - k], [m - k, max(0, background_n - m - q_n + k)]]
            d = max(0, background_n - m - q_n + k)
            _, pval = stats.fisher_exact([[k, q_n - k], [m - k, d]], alternative="greater")
            rows.append(
                {
                    "term": term,
                    "overlap": k,
                    "term_size": m,
                    "query_size": q_n,
                    "p_value": float(pval),
                    "genes": ";".join(sorted(ov)),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["bh_fdr"] = bh_fdr(df["p_value"].to_numpy())
    df["neg_log10_fdr"] = -np.log10(np.maximum(df["bh_fdr"].to_numpy(), 1e-300))
    return df.sort_values(["p_value", "term"]).reset_index(drop=True)
