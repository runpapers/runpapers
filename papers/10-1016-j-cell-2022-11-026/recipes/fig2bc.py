# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scipy>=1.11",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figures 2B-C of Joung, Ma, Tay et al. (Cell 2023): Zoomed co-functional TF modules & GO enrichment.

Slices the exact published Table S3 NMF Order intervals for Panel B (NMF Order 1..180, NMF Clusters 1..12)
and Panel C (NMF Order 1214..1431, NMF Clusters 68..79), displays the TF family bar, pseudotime bar,
zoomed pairwise Pearson correlation matrices, and highlighted NMF program heatmaps with all 12 Panel B
and 9 Panel C nested-border TF callout boxes. Reconstructs the 50 enriched NMF gene-program loadings H
by non-negative least squares against clamped positive scaled HVGs (max(X, 0) ~ W_0..49 H), runs offline
ordered-query minimum hypergeometric (mHG) GO:BP enrichment via Bioconductor 3.20 GO.db and org.Hs.eg.db,
and displays each program's own computed top enriched GO:BP term alongside its BH-adjusted FDR.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


PANEL_B_PROGRAMS = [
    (11, "kidney development", ("kidney", "renal", "nephron")),
    (5, "heart, limb, and muscle dev.", ("heart", "cardiac", "muscle", "limb")),
    (29, "connective tissue dev.", ("connective tissue", "collagen", "extracellular matrix", "cartilage")),
    (3, "TGF\u03b2 response", ("transforming growth factor beta", "tgf")),
    (20, "neural development", ("neuron", "neural", "nervous system", "brain")),
    (23, "chondrocyte and cartilage dev.", ("chondrocyte", "cartilage")),
    (38, "axonogenesis", ("axon",)),
    (9, "Wnt signaling", ("wnt",)),
]

PANEL_C_PROGRAMS = [
    (37, "tooth mineralization", ("tooth", "biomineral", "odontogenesis")),
    (27, "synapse and cell junction", ("synapse", "synaptic", "cell junction")),
    (19, "gland morphogenesis", ("gland",)),
    (22, "acetylcholine response", ("acetylcholine", "cholinergic")),
    (4, "metal ion response", ("metal ion", "copper ion", "zinc ion", "cadmium")),
    (14, "forskolin response", ("forskolin", "camp")),
    (25, "cell size regulation", ("cell size",)),
]

LIM_HD_GENES = {"LHX1", "LHX2", "LHX3", "LHX4", "LHX5", "LHX6", "LHX8", "LHX9", "LMX1A", "LMX1B"}
POST_HOX_GENES = {"HOXA7", "HOXA10", "HOXA11", "HOXB8", "HOXB9", "HOXC12", "HOXD8"}
NUC_REC_GENES = {"NR1H2", "NR1H3", "NR1I2", "NR1I3", "PPARD", "ESRRA"}

FAMILY_COLORS = {
    "ZF-C2H2": "#f6d5c8",
    "ZF-other": "#cde8f4",
    "Homeobox": "#22a84a",
    "MYB": "#f5b67c",
    "bZIP": "#ec6a70",
    "ARID": "#587d8b",
    "Forkhead": "#f4b9a4",
    "ZBTB": "#8b72b0",
    "Nuclear Receptor": "#44b7ec",
    "HMG": "#66a979",
    "bHLH": "#a23e8f",
    "T-box": "#599ad3",
    "ETS": "#69bfa8",
    "SMAD": "#255033",
    "E2F": "#d5e4a5",
    "THAP": "#e7d2e7",
    "RHD": "#6a4c70",
    "Misc": "#c7bfb1",
    "Ctrl": "#555555",
}

ANN_RED = "#d62728"
ANN_BLUE = "#1f77b4"
ANN_GREEN = "#2ca02c"
ANN_ORANGE = "#e69f00"
ANN_GREY = "#888888"


def classify_tf_family(gene: str) -> str:
    g = gene.upper()
    if g in ("GFP", "MCHERRY"):
        return "Ctrl"
    if g.startswith(("ZBTB",)):
        return "ZBTB"
    if g.startswith(("ZNF", "ZFP", "ZSCAN", "ZKSCAN", "KLF", "GLI", "SP1", "SP2", "SP3", "SP4", "SP5", "SP6", "SP7", "SP8", "SP9", "EGR", "PRDM", "OSR", "SNAI", "SCRT", "SALL", "IKZF", "BCL11", "ZEB", "WT1", "YY1", "YY2", "CTCF", "CTCFL", "MAZ", "PATZ", "ZIC", "OVOL", "HIC1", "HIC2")):
        return "ZF-C2H2"
    if g.startswith(("GATA", "ZFHX", "ZFAT", "ZMYM", "ZC3H", "ZC4H", "ZBED", "ZRANB", "GATAD", "TRPS", "MYT1", "INSM")):
        return "ZF-other"
    if g.startswith(("HOX", "LHX", "LMX", "PAX", "POU", "OTX", "PITX", "IRX", "NKX", "CDX", "HDX", "EMX", "DLX", "MSX", "BARX", "MEIS", "PBX", "SIX", "EN1", "EN2", "GBX", "GSX", "EVX", "HMX", "ISL", "NANOG", "CRX", "RAX", "VSX", "SHOX", "ARX", "ALX", "PRRX", "SATB", "CUX", "ONECUT", "HHEX", "PROX", "TGIF", "PKNOX", "UNCX", "VENTX", "DRGX", "PROP1", "HESX", "ESX1", "DUX", "LBX", "TLX", "VAX", "MNX", "PDX", "BSX", "DBX", "NOBOX")):
        return "Homeobox"
    if g.startswith(("MYB", "DMTF", "TERF", "SNAPC")):
        return "MYB"
    if g.startswith(("ATF", "BATF", "FOS", "JUN", "MAF", "CREB", "CEBP", "NFE", "NRL", "XBP", "DDIT3", "BACH", "DBP", "HLF", "TEF")):
        return "bZIP"
    if g.startswith("ARID"):
        return "ARID"
    if g.startswith("FOX"):
        return "Forkhead"
    if g.startswith(("NR0", "NR1", "NR2", "NR3", "NR4", "NR5", "NR6", "ESR", "PPAR", "RARA", "RARB", "RARG", "RXR", "ROR", "HNF4", "VDR", "THRA", "THRB", "PGR", "AR")):
        return "Nuclear Receptor"
    if g.startswith(("SOX", "TCF7", "LEF1", "HMG", "TOX", "BBX", "CIC", "SRY")):
        return "HMG"
    if g.startswith(("ASCL", "NEUROD", "NEUROG", "MYOG", "MYF", "MYOD", "TWIST", "HAND", "MSGN", "MESP", "BHLH", "HES", "HEY", "ID1", "ID2", "ID3", "ID4", "MITF", "TFE", "MYC", "MAX", "MXD", "MXI", "OLIG", "HELT", "FERD3L", "NHLH", "TCF3", "TCF4", "TCF12", "TCF15", "TCF21", "TCF23", "MSC", "PTF1A", "ATOH", "TAL", "LYL", "USF", "SREBF", "ARNT", "AHR", "HIF", "EPAS", "NPAS", "CLOCK", "SIM", "NCOA")):
        return "bHLH"
    if g in ("T", "TBXT", "EOMES", "MGA") or g.startswith("TBX"):
        return "T-box"
    if g.startswith(("ETS", "ETV", "ERG", "FLI1", "ELK", "ELF", "SPI1", "SPIB", "SPIC", "FEV", "GABPA", "ERF", "EHF", "SPDEF")):
        return "ETS"
    if g.startswith("SMAD"):
        return "SMAD"
    if g.startswith(("E2F", "TFDP")):
        return "E2F"
    if g.startswith("THAP"):
        return "THAP"
    if g.startswith(("NFKB", "REL", "NFATC", "NFAT5")):
        return "RHD"
    return "Misc"


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def load_table_s3_nmf_order(xlsx_path: Path) -> list[str]:
    """Read published Table S3 (mmc4.xlsx) TF ORF ordering along NMF Order 1..3,266."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        sst = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)
        ]
        rows: list[tuple[int, str]] = []
        for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:sheetData/m:row", ns)[1:]:
            vals = []
            for c in r.findall("m:c", ns):
                v = c.find("m:v", ns)
                if v is None:
                    vals.append("")
                elif c.attrib.get("t") == "s":
                    vals.append(sst[int(v.text)])
                else:
                    vals.append(v.text)
            if len(vals) >= 2 and vals[0] and vals[1]:
                rows.append((int(vals[1]), vals[0].strip()))
    rows.sort(key=lambda x: x[0])
    return [tf for _, tf in rows]


def extract_sqlite(tar_gz: Path, suffix: str, out_dir: Path) -> Path:
    with tarfile.open(tar_gz, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(suffix):
                dst = out_dir / Path(m.name).name
                with tf.extractfile(m) as src_f, open(dst, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                return dst
    raise FileNotFoundError(f"Could not find {suffix} in {tar_gz}")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p[order] * n / ranks)[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def load_go_bp(data_dir: Path, tmpdir: Path) -> tuple[dict[str, set[str]], dict[str, str], set[str]]:
    go_sqlite = extract_sqlite(data_dir / "GO.db_3.20.0.tar.gz", "GO.sqlite", tmpdir)
    org_sqlite = extract_sqlite(data_dir / "org.Hs.eg.db_3.20.0.tar.gz", "org.Hs.eg.sqlite", tmpdir)
    term_names: dict[str, str] = {}
    with sqlite3.connect(go_sqlite) as con:
        for go_id, term in con.execute("SELECT go_id, term FROM go_term WHERE ontology = 'BP'"):
            term_names[go_id] = term
    go_to_genes: dict[str, set[str]] = {}
    universe: set[str] = set()
    with sqlite3.connect(org_sqlite) as con:
        for go_id, sym in con.execute(
            "SELECT DISTINCT g.go_id, i.symbol FROM go_bp_all g JOIN gene_info i ON g._id = i._id"
        ).fetchall():
            if sym and go_id in term_names:
                go_to_genes.setdefault(go_id, set()).add(sym)
                universe.add(sym)
    return go_to_genes, term_names, universe


def nnls_coordinate_descent(G: np.ndarray, B: np.ndarray, n_iter: int = 100) -> np.ndarray:
    """Solve min_{H >= 0} ||X_pos - W H||_F^2 from Gram matrix G = W^T W and B = W^T X_pos."""
    K, _ = B.shape
    H = np.maximum(np.linalg.lstsq(G + 1e-6 * np.eye(K), B, rcond=None)[0], 0.0)
    diag = np.maximum(np.diag(G), 1e-12)
    for _ in range(n_iter):
        for k in range(K):
            grad_k = G[k] @ H - B[k]
            H[k] = np.maximum(H[k] - grad_k / diag[k], 0.0)
    return H


def ordered_go_bp_top(
    ranked_genes: list[str],
    go_to_genes: dict[str, set[str]],
    term_names: dict[str, str],
    universe: set[str],
    min_hits: int = 2,
) -> list[dict]:
    """Ordered-query minimum hypergeometric (mHG) GO:BP enrichment returning top terms with BH FDR."""
    seen: set[str] = set()
    q_list: list[str] = []
    for g in ranked_genes:
        if g in universe and g not in seen:
            seen.add(g)
            q_list.append(g)
    M = len(universe)
    if len(q_list) < 3:
        return []
    q_rank = {g: idx + 1 for idx, g in enumerate(q_list)}
    q_set = set(q_list)

    recs = []
    for go_id, gset in go_to_genes.items():
        K = len(gset)
        if K < 5 or K > 500:
            continue
        ov = q_set & gset
        if len(ov) < min_hits:
            continue
        hit_ranks = sorted(q_rank[g] for g in ov)
        best_p = 1.0
        best_k = 0
        for k_idx, n_pref in enumerate(hit_ranks, start=1):
            if k_idx < min_hits:
                continue
            p = float(stats.hypergeom.sf(k_idx - 1, M, K, n_pref))
            if p < best_p:
                best_p = p
                best_k = k_idx
        recs.append({"go_id": go_id, "term": term_names[go_id], "p_value": best_p, "overlap": best_k, "term_size": K})

    if not recs:
        return []
    qvals = bh_fdr(np.array([r["p_value"] for r in recs], dtype=np.float64))
    for r, q in zip(recs, qvals):
        r["fdr"] = float(q)
    recs.sort(key=lambda r: (r["fdr"], r["p_value"], r["term_size"]))
    return recs[:5]


def shorten_go_label(term: str, max_len: int = 33) -> str:
    replacements = [
        ("cellular response to transforming growth factor beta stimulus", "TGF\u03b2 stimulus response"),
        ("phospholipase C-activating G protein-coupled acetylcholine receptor signaling pathway", "ACh receptor signaling"),
        ("central nervous system neuron development", "CNS neuron development"),
        ("positive regulation of Wnt signaling pathway", "pos. reg. Wnt signaling"),
        ("regulation of neuron projection development", "reg. neuron projection dev."),
    ]
    for src, dst in replacements:
        if term.lower() == src.lower():
            return dst
    return term if len(term) <= max_len else term[: max_len - 1] + "\u2026"


def mean_within_group_r(z_mat: np.ndarray, genes: list[str], target_set: set[str]) -> float:
    idxs = [i for i, g in enumerate(genes) if g in target_set]
    if len(idxs) < 2:
        return 0.0
    sub = z_mat[idxs]
    zc = sub - sub.mean(axis=1, keepdims=True)
    zn = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-12)
    cmat = zn @ zn.T
    tri = cmat[np.triu_indices(len(idxs), k=1)]
    return float(tri.mean())


def draw_callout_box(
    ax: plt.Axes,
    x_left: float,
    y_top: float,
    width: float,
    lines: list[str],
    outer_color: str,
    inner_boxes: list[tuple[int, int, str, float]] | None = None,
    line_h: float = 0.080,
    fontsize: float = 7.1,
    pad_x: float = 3.0,
) -> tuple[float, float, float]:
    """Draw a stacked italic TF callout box with optional nested colored inner borders.

    Returns (center_x, y_top, y_bot).
    """
    pad_y = 0.024
    total_h = len(lines) * line_h + 2 * pad_y
    y_bot = y_top - total_h
    ax.add_patch(
        Rectangle(
            (x_left, y_bot),
            width,
            total_h,
            facecolor="white",
            edgecolor=outer_color,
            lw=1.05,
            zorder=3,
            clip_on=False,
        )
    )
    if inner_boxes:
        for r0, r1, col, inset in inner_boxes:
            iy_top = y_top - pad_y - r0 * line_h + 0.009
            iy_bot = y_top - pad_y - (r1 + 1) * line_h - 0.009
            ax.add_patch(
                Rectangle(
                    (x_left + inset, iy_bot),
                    width - 2 * inset,
                    iy_top - iy_bot,
                    facecolor="none",
                    edgecolor=col,
                    lw=0.90,
                    zorder=4,
                    clip_on=False,
                )
            )
    for i, txt in enumerate(lines):
        cy = y_top - pad_y - (i + 0.5) * line_h
        ax.text(
            x_left + pad_x,
            cy,
            txt,
            ha="left",
            va="center",
            fontsize=fontsize,
            fontstyle="italic",
            color="#111111",
            zorder=5,
            clip_on=False,
        )
    return x_left + 0.5 * width, y_top, y_bot


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"
    s3_xlsx = data_dir / "1-s2.0-S0092867422014702-mmc4.xlsx"
    tf_ord = load_table_s3_nmf_order(s3_xlsx)
    all_prog_specs = PANEL_B_PROGRAMS + PANEL_C_PROGRAMS

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_path = Path(tmpdir)
        go_to_genes, term_names, universe = load_go_bp(data_dir, tmp_path)

        tmp_h5 = tmp_path / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)

        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            obs = adata.obs[["TF", "dpt_pseudotime"]].copy()
            var_names = list(map(str, adata.var_names))
            nmf = np.asarray(adata.obsm["NMF"], dtype=np.float64)
        finally:
            adata.file.close()

        # Reconstruct 50 enriched NMF program gene loadings H via NNLS against max(X, 0) ~ W_0..49 H
        w50 = nmf[:, :50]
        g50 = w50.T @ w50
        b50 = np.zeros((50, len(var_names)), dtype=np.float64)
        with h5py.File(tmp_h5, "r") as hf:
            x_h5 = hf["X"]
            n_obs = x_h5.shape[0]
            for start in range(0, n_obs, 25000):
                end = min(start + 25000, n_obs)
                blk = np.maximum(np.asarray(x_h5[start:end, :], dtype=np.float64), 0.0)
                b50 += w50[start:end].T @ blk

    h50 = nnls_coordinate_descent(g50, b50, n_iter=100)

    # Ordered-query mHG GO:BP enrichment on top 100 NNLS-loaded genes per program
    prog_go: dict[int, dict] = {}
    for pid, plabel, match_kws in all_prog_specs:
        top_idx = np.argsort(-h50[pid])[:100]
        top_genes = [var_names[j] for j in top_idx]
        top_terms = ordered_go_bp_top(top_genes, go_to_genes, term_names, universe)
        best = top_terms[0] if top_terms else {"go_id": "", "term": "n/a", "p_value": 1.0, "fdr": 1.0, "overlap": 0}
        top1_match = any(kw in best["term"].lower() for kw in match_kws)
        top2_match = any(any(kw in t["term"].lower() for kw in match_kws) for t in top_terms[:2])
        prog_go[pid] = {
            "paper_label": f"{pid}: {plabel}",
            "best_go_id": best["go_id"],
            "best_go_term": best["term"],
            "display_label": f"{pid}: {shorten_go_label(best['term'])}",
            "p_value": best["p_value"],
            "fdr": best["fdr"],
            "top1_matches_paper": bool(top1_match),
            "top2_matches_paper": bool(top2_match),
            "top3_terms": [{"go_id": t["go_id"], "term": t["term"], "p_value": t["p_value"], "fdr": t["fdr"]} for t in top_terms[:3]],
            "top5_genes": top_genes[:5],
        }

    # Aggregate TF ORF mean NMF profiles along Table S3 NMF Order (1..3,266)
    tf_arr = obs["TF"].astype(str).to_numpy()
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
    n_tfs = len(tf_ord)
    tf_to_idx = {tf: i for i, tf in enumerate(tf_ord)}
    cell_tf_idx = np.array([tf_to_idx[t] for t in tf_arr], dtype=np.int32)
    tf_counts = np.bincount(cell_tf_idx, minlength=n_tfs).astype(np.float64)

    tf_nmf = np.zeros((n_tfs, nmf.shape[1]), dtype=np.float64)
    np.add.at(tf_nmf, cell_tf_idx, nmf)
    tf_nmf /= tf_counts[:, None]

    tf_dpt = np.zeros(n_tfs, dtype=np.float64)
    np.add.at(tf_dpt, cell_tf_idx, dpt)
    tf_dpt /= tf_counts

    z_all = (tf_nmf - tf_nmf.mean(axis=0, keepdims=True)) / (tf_nmf.std(axis=0, keepdims=True) + 1e-12)
    all_genes = [t.split("-", 1)[1] for t in tf_ord]

    def slice_panel(lo: int, hi_excl: int, programs: list[tuple[int, str, tuple[str, ...]]]) -> dict:
        prog_ids = [p for p, _, _ in programs]
        sub_z = z_all[lo:hi_excl]
        zc = sub_z - sub_z.mean(axis=1, keepdims=True)
        zn = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-12)
        cmat = zn @ zn.T
        nmf_sub = sub_z[:, prog_ids].T
        return {
            "lo": lo,
            "hi_excl": hi_excl,
            "tfs": tf_ord[lo:hi_excl],
            "genes": all_genes[lo:hi_excl],
            "dpt": tf_dpt[lo:hi_excl],
            "corr": cmat,
            "nmf": nmf_sub,
            "z_full": sub_z,
        }

    # Exact published Table S3 NMF Order intervals:
    # Panel B = NMF Order 1..180 (NMF Clusters 1..12); Panel C = NMF Order 1214..1431 (NMF Clusters 68..79)
    data_b = slice_panel(0, 180, PANEL_B_PROGRAMS)
    data_c = slice_panel(1213, 1431, PANEL_C_PROGRAMS)

    lim_r = mean_within_group_r(data_b["z_full"], data_b["genes"], LIM_HD_GENES)
    hox_r = mean_within_group_r(data_b["z_full"], data_b["genes"], POST_HOX_GENES)
    nr_r = mean_within_group_r(data_c["z_full"], data_c["genes"], NUC_REC_GENES)

    panel_b_sig_go = sum(1 for p, _, _ in PANEL_B_PROGRAMS if prog_go[p]["fdr"] < 0.05)
    panel_c_sig_go = sum(1 for p, _, _ in PANEL_C_PROGRAMS if prog_go[p]["fdr"] < 0.05)
    n_matching_paper_label = sum(1 for p, _, _ in all_prog_specs if prog_go[p]["top1_matches_paper"])
    n_matching_paper_top2 = sum(1 for p, _, _ in all_prog_specs if prog_go[p]["top2_matches_paper"])

    # --- Plot matching published Figures 2B-C side-by-side with HONEST computed GO labels and FDR ---
    red_cmap = LinearSegmentedColormap.from_list("dpt_red", ["#fff5f0", "#fc9272", "#de2d26", "#67000d"])
    dpt_vmax = float(np.percentile(tf_dpt, 99.0))
    dpt_vmin = float(np.percentile(tf_dpt, 5.0))

    fig = plt.figure(figsize=(17.2, 9.6), dpi=220)
    outer = fig.add_gridspec(1, 2, wspace=0.08, left=0.018, right=0.988, top=0.948, bottom=0.028)

    def draw_top_and_heat(spec, panel_letter: str, pdata: dict, programs: list[tuple[int, str, tuple[str, ...]]]):
        gs = spec.subgridspec(
            5, 2,
            height_ratios=[0.065, 0.065, 1.0, 0.72, 1.24],
            width_ratios=[1.0, 1.02],
            hspace=0.025, wspace=0.02,
        )
        genes = pdata["genes"]

        ax_fam = fig.add_subplot(gs[0, 0])
        fam_rgb = np.array([matplotlib.colors.to_rgb(FAMILY_COLORS[classify_tf_family(g)]) for g in genes], dtype=np.float32)[None, :, :]
        ax_fam.imshow(fam_rgb, aspect="auto", interpolation="none")
        ax_fam.set_xticks([])
        ax_fam.set_yticks([])
        for sp in ax_fam.spines.values():
            sp.set_visible(False)
        ax_fam.text(-0.07, 2.25, panel_letter, transform=ax_fam.transAxes, fontsize=15, fontweight="bold", va="top")

        ax_dpt = fig.add_subplot(gs[1, 0])
        ax_dpt.imshow(pdata["dpt"][None, :], aspect="auto", cmap=red_cmap, vmin=dpt_vmin, vmax=dpt_vmax, interpolation="none")
        ax_dpt.set_xticks([])
        ax_dpt.set_yticks([])
        for sp in ax_dpt.spines.values():
            sp.set_visible(False)

        ax_cor = fig.add_subplot(gs[2, 0])
        ax_cor.imshow(pdata["corr"], aspect="auto", cmap="viridis", vmin=0.0, vmax=0.4, interpolation="none")
        ax_cor.set_xticks([])
        ax_cor.set_yticks([])
        for sp in ax_cor.spines.values():
            sp.set_linewidth(0.6)

        ax_nmf = fig.add_subplot(gs[3, 0])
        ax_nmf.imshow(pdata["nmf"], aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0, interpolation="none")
        ax_nmf.set_xticks([])
        ax_nmf.set_yticks([])
        for sp in ax_nmf.spines.values():
            sp.set_linewidth(0.6)

        # Right-side HONEST computed top GO:BP term + BH-adjusted FDR
        ax_txt = fig.add_subplot(gs[3, 1])
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(len(programs) - 0.5, -0.5)
        ax_txt.axis("off")
        ax_txt.text(0.01, -0.78, "gene program (top GO:BP)", fontsize=9.6, fontweight="bold", va="bottom")
        ax_txt.text(0.81, -0.78, "FDR", fontsize=9.6, fontweight="bold", va="bottom")
        for row_i, (pid, _, _) in enumerate(programs):
            info = prog_go[pid]
            qv = info["fdr"]
            q_str = f"{qv:.1E}" if qv < 0.1 else f"{qv:.2f}"
            ax_txt.text(0.01, row_i, info["display_label"], fontsize=8.5, va="center", ha="left")
            ax_txt.text(0.81, row_i, q_str, fontsize=8.5, va="center", ha="left")

        # Dedicated full-width bottom annotation axis aligned to heatmap columns on the left
        ax_bot = fig.add_subplot(gs[4, :])
        ax_bot.axis("off")
        return ax_nmf, ax_bot

    # --- Panel B: exact 12 published callout boxes (NMF Order 1..180 -> 0..179) ---
    ax_nmf_b, ax_bot_b = draw_top_and_heat(outer[0], "B", data_b, PANEL_B_PROGRAMS)
    # Match heatmap column coordinate scale so x in [0, 179] aligns exactly beneath ax_nmf_b!
    # Since width_ratios=[1.0, 1.02] + wspace=0.02, full width = 180 * (1 + 1.02 + 0.02) = 367.2
    ax_bot_b.set_xlim(-0.5, 367.5)
    ax_bot_b.set_ylim(-0.22, 1.02)

    def link_b(col_1based: float, bx: float, by: float) -> None:
        ax_bot_b.plot([col_1based - 1.0, bx], [1.02, by], color="black", lw=0.65, zorder=2)

    # Col 1 (far left): GATA1/TCF7L2, TBXT/DMRTA2, SOX5/13/6, GLIS1(2)/GLIS3
    cx, yt, yb = draw_callout_box(ax_bot_b, 0, 0.92, 46, ["GATA1", "TCF7L2"], ANN_GREEN, line_h=0.086, fontsize=8.1, pad_x=2.4)
    link_b(17.5, cx, yt)
    cx, yt, yb = draw_callout_box(ax_bot_b, 0, yb - 0.032, 46, ["TBXT", "DMRTA2"], ANN_GREY, line_h=0.086, fontsize=8.1, pad_x=2.4)
    link_b(37.5, cx + 10, yt)
    cx, yt, yb = draw_callout_box(ax_bot_b, 4, yb - 0.032, 43, ["SOX5", "SOX13", "SOX6"], ANN_ORANGE, line_h=0.084, fontsize=8.1, pad_x=2.4)
    link_b(39.5, cx + 8, yt)
    cx, yt, yb = draw_callout_box(ax_bot_b, 4, yb - 0.032, 45, ["GLIS1 (2)", "GLIS3"], ANN_ORANGE, line_h=0.086, fontsize=8.1, pad_x=2.4)
    link_b(43.0, cx + 14, yt)

    # Col 2: FLI1/BHLHA9/MSGN1/MESP1/HAND1 + NEUROD4/NEUROG1
    cx, yt, yb = draw_callout_box(ax_bot_b, 51, 0.92, 49, ["FLI1", "BHLHA9", "MSGN1", "MESP1", "HAND1"], ANN_GREY, line_h=0.085, fontsize=8.1, pad_x=2.4)
    link_b(101.0, cx, yt)
    cx, yt, yb = draw_callout_box(ax_bot_b, 51, yb - 0.036, 50, ["NEUROD4", "NEUROG1"], ANN_ORANGE, inner_boxes=[(0, 1, ANN_RED, 2.0)], line_h=0.086, fontsize=8.1, pad_x=3.8)
    link_b(108.5, cx + 16, yt)

    # Col 3: MSC/TCF21/ASCL2/MYOG/MYF5/MYF6/TWIST2
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 104, 0.92, 47,
        ["MSC", "TCF21", "ASCL2", "MYOG", "MYF5", "MYF6", "TWIST2"],
        ANN_GREY,
        inner_boxes=[(0, 5, ANN_BLUE, 1.8), (4, 5, ANN_ORANGE, 3.4)],
        line_h=0.085, fontsize=8.0, pad_x=4.4,
    )
    link_b(113.0, cx, yt)

    # Col 4: NKX2.5/2.6, ASCL3/4/1, FERD3L/NEUROD1
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 154, 0.92, 49,
        ["NKX2.5", "NKX2.6", "ASCL3", "ASCL4", "ASCL1", "FERD3L", "NEUROD1"],
        ANN_GREY,
        inner_boxes=[(0, 1, ANN_ORANGE, 1.8), (2, 4, ANN_ORANGE, 1.8)],
        line_h=0.085, fontsize=8.0, pad_x=3.4,
    )
    link_b(132.0, cx, yt)

    # Col 5: LHX9(2)..LHX6(3) (10 lines)
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 206, 0.92, 52,
        ["LHX9 (2)", "LHX2", "LMX1B (3)", "LMX1A", "LHX1", "LHX5", "LHX3 (3)", "LHX4", "LHX8 (2)", "LHX6 (3)"],
        ANN_ORANGE,
        line_h=0.083, fontsize=7.9, pad_x=2.4,
    )
    link_b(148.0, cx, yt)

    # Col 6: HOXA10..CDX4 (8 lines)
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 261, 0.92, 53,
        ["HOXA10", "HOXA11", "HOXC12", "HOXB8 (2)", "HOXD8 (2)", "HOXA7", "HOXB9", "CDX4"],
        ANN_ORANGE,
        inner_boxes=[(0, 1, ANN_RED, 1.8), (3, 4, ANN_RED, 1.8), (5, 7, ANN_RED, 1.8)],
        line_h=0.085, fontsize=7.9, pad_x=3.4,
    )
    link_b(163.5, cx, yt)

    # Col 7: EBF1..4 + GRHL1/GRHL3(3)/TFAP2A(2)/TFAP2B
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 318, 0.92, 46,
        ["EBF1", "EBF3", "EBF2", "EBF4"],
        ANN_ORANGE,
        line_h=0.085, fontsize=8.0, pad_x=2.4,
    )
    link_b(171.5, cx, yt)
    cx, yt, yb = draw_callout_box(
        ax_bot_b, 316, yb - 0.036, 51,
        ["GRHL1", "GRHL3 (3)", "TFAP2A (2)", "TFAP2B"],
        ANN_ORANGE,
        inner_boxes=[(0, 1, ANN_RED, 1.8), (1, 2, ANN_GREEN, 3.3)],
        line_h=0.085, fontsize=7.9, pad_x=4.4,
    )
    link_b(177.5, cx, yt)

    # --- Panel C: exact 9 published callout boxes (NMF Order 1214..1431 -> 0..217) ---
    ax_nmf_c, ax_bot_c = draw_top_and_heat(outer[1], "C", data_c, PANEL_C_PROGRAMS)
    # Full width = 218 * (1 + 1.02 + 0.02) = 444.7
    ax_bot_c.set_xlim(-0.5, 444.5)
    ax_bot_c.set_ylim(-0.22, 1.02)

    def link_c(nmf_order_1based: float, bx: float, by: float) -> None:
        ax_bot_c.plot([nmf_order_1based - 1214.0, bx], [1.02, by], color="black", lw=0.65, zorder=2)

    # Col 1 (stacked 3): NR5A2(3)/NR5A1, MITF(6)/TFEC(2)/TFEB, PAX2(3)/PAX5(8)/PAX8(2)
    cx, yt, yb = draw_callout_box(ax_bot_c, 0, 0.92, 70, ["NR5A2 (3)", "NR5A1"], ANN_ORANGE, line_h=0.086, fontsize=8.2, pad_x=3.5)
    link_c(1226.5, cx, yt)
    cx, yt, yb = draw_callout_box(ax_bot_c, 14, yb - 0.036, 66, ["MITF (6)", "TFEC (2)", "TFEB"], ANN_ORANGE, line_h=0.086, fontsize=8.2, pad_x=3.5)
    link_c(1239.0, cx + 12, yt)
    cx, yt, yb = draw_callout_box(
        ax_bot_c, 24, yb - 0.036, 68,
        ["PAX2 (3)", "PAX5 (8)", "PAX8 (2)"],
        ANN_ORANGE,
        inner_boxes=[(0, 1, ANN_RED, 2.4)],
        line_h=0.086, fontsize=8.2, pad_x=5.0,
    )
    link_c(1260.0, cx + 18, yt)

    # Col 2: KLF5(2)/KLF1/KLF2/KLF4/KLF17
    cx, yt, yb = draw_callout_box(ax_bot_c, 98, 0.92, 64, ["KLF5 (2)", "KLF1", "KLF2", "KLF4", "KLF17"], ANN_ORANGE, line_h=0.085, fontsize=8.2, pad_x=3.5)
    link_c(1318.5, cx, yt)

    # Col 3: ETV4/ETV1(4)/FOXP2(2)/FOXP1(3)/FOXP3(2)/FOXP4(3)/ISL1/ISL2
    cx, yt, yb = draw_callout_box(
        ax_bot_c, 166, 0.92, 75,
        ["ETV4", "ETV1 (4)", "FOXP2 (2)", "FOXP1 (3)", "FOXP3 (2)", "FOXP4 (3)", "ISL1", "ISL2"],
        ANN_ORANGE,
        inner_boxes=[(1, 2, ANN_BLUE, 2.4), (5, 7, ANN_GREEN, 2.4)],
        line_h=0.085, fontsize=8.1, pad_x=5.0,
    )
    link_c(1367.0, cx, yt)

    # Col 4 (stacked 3): FOSB(2)/FOS, ESRRG(3)/ESRRB/NANOG(2), HNF4A(5)/HNF4G(2)
    cx, yt, yb = draw_callout_box(ax_bot_c, 246, 0.92, 70, ["FOSB (2)", "FOS"], ANN_ORANGE, line_h=0.086, fontsize=8.2, pad_x=3.5)
    link_c(1372.0, cx, yt)
    cx, yt, yb = draw_callout_box(
        ax_bot_c, 246, yb - 0.036, 80,
        ["ESRRG (3)", "ESRRB", "NANOG (2)"],
        ANN_ORANGE,
        inner_boxes=[(1, 2, ANN_BLUE, 2.3), (1, 2, ANN_RED, 4.4)],
        line_h=0.086, fontsize=8.2, pad_x=6.4,
    )
    link_c(1382.5, cx + 10, yt)
    cx, yt, yb = draw_callout_box(ax_bot_c, 264, yb - 0.036, 78, ["HNF4A (5)", "HNF4G (2)"], ANN_ORANGE, line_h=0.086, fontsize=8.2, pad_x=3.5)
    link_c(1398.0, cx + 14, yt)

    # Col 5 (far right): NR1H3/NR1I2/NR1H2(2)/NR1I3/PPARD/ESRRA(2)
    cx, yt, yb = draw_callout_box(
        ax_bot_c, 348, 0.92, 86,
        ["NR1H3", "NR1I2", "NR1H2 (2)", "NR1I3", "PPARD", "ESRRA (2)"],
        ANN_ORANGE,
        line_h=0.085, fontsize=8.2, pad_x=3.5,
    )
    link_c(1426.5, cx, yt)

    fig.savefig(out_dir / "plot.png", dpi=220, pad_inches=0.12)
    plt.close(fig)

    metrics = {
        "panel_b_n_programs": len(PANEL_B_PROGRAMS),
        "panel_c_n_programs": len(PANEL_C_PROGRAMS),
        "panel_b_n_isoforms": len(data_b["tfs"]),
        "panel_c_n_isoforms": len(data_c["tfs"]),
        "lim_homeodomain_positively_correlated": bool(lim_r > 0.2),
        "posterior_hox_positively_correlated": bool(hox_r > 0.2),
        "nuclear_receptor_positively_correlated": bool(nr_r > 0.2),
        "lim_homeodomain_mean_r": round(lim_r, 4),
        "posterior_hox_mean_r": round(hox_r, 4),
        "nuclear_receptor_mean_r": round(nr_r, 4),
        "panel_b_sig_go_programs": int(panel_b_sig_go),
        "panel_c_sig_go_programs": int(panel_c_sig_go),
        "n_programs_matching_paper_label": int(n_matching_paper_label),
        "n_programs_matching_paper_top2": int(n_matching_paper_top2),
        "program_go_enrichment": {str(pid): prog_go[pid] for pid, _, _ in all_prog_specs},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
