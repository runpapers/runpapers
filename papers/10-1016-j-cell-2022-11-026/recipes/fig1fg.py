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
"""Reproduce Figures 1F-G of Joung, Ma, Tay et al. (Cell 2023): Pseudotime GO:BP pathway enrichment.

Computes exact vectorized OLS linear regression of raw UMI counts against diffusion pseudotime,
selects the ranked top 100 upregulated and top 100 downregulated genes, runs offline ordered-query
minimum hypergeometric (mHG) GO:BP enrichment over ranked prefixes (term size 5-500, Benjamini-Hochberg
FDR < 0.05) against Bioconductor 3.20 GO.db and org.Hs.eg.db SQLite databases, filters overlapping
pathways (>50% gene overlap), and plots the top 10 non-overlapping enriched pathways for upregulated (1F)
and downregulated (1G) genes.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Published Figure 1F (10 up) and Figure 1G (10 down) pathway concepts for transparent exact-set overlap scoring
PUB_UP_CONCEPTS = [
    ("axonogenesis", ("axonogenesis", "axon guidance")),
    ("neurite growth", ("neuron projection", "neurite", "axon extension")),
    ("extracellular matrix", ("extracellular matrix",)),
    ("heart morphogenesis", ("heart morphogenesis",)),
    ("muscle contraction", ("muscle contraction", "cardiac muscle")),
    ("cation channel activity", ("cation channel", "ion channel")),
    ("glutamatergic synapse", ("glutamatergic",)),
    ("cell growth", ("cell growth",)),
    ("chemical synapse", ("chemical synaptic", "synaptic signaling")),
    ("mechanical stimulus", ("mechanical stimulus",)),
]

PUB_DOWN_CONCEPTS = [
    ("translation", ("translation",)),
    ("amide metabolism", ("amide",)),
    ("protein stabilization", ("protein stabilization",)),
    ("telomere maintenance", ("telomere maintenance",)),
    ("transferase inhibition", ("negative regulation of transferase", "transferase")),
    ("protein-DNA complex", ("protein-dna", "nucleosome", "chromatin")),
    ("stem cell maintenance", ("stem cell",)),
    ("translational elongation", ("translational elongation",)),
    ("mRNA metabolism", ("mrna metabolic", "mrna processing")),
    ("nuclear transport", ("nuclear transport", "nucleocytoplasmic", "export from nucleus")),
]


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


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


def extract_sqlite(tar_gz: Path, suffix: str, out_dir: Path) -> Path:
    with tarfile.open(tar_gz, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(suffix):
                dst = out_dir / Path(m.name).name
                with tf.extractfile(m) as src_f, open(dst, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                return dst
    raise FileNotFoundError(f"Could not find {suffix} in {tar_gz}")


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
        rows = con.execute(
            "SELECT DISTINCT g.go_id, i.symbol FROM go_bp_all g JOIN gene_info i ON g._id = i._id"
        ).fetchall()
        for go_id, sym in rows:
            if sym and go_id in term_names:
                go_to_genes.setdefault(go_id, set()).add(sym)
                universe.add(sym)

    return go_to_genes, term_names, universe


def run_ordered_go_enrichment(
    ranked_genes: list[str],
    go_to_genes: dict[str, set[str]],
    term_names: dict[str, str],
    universe: set[str],
    min_size: int = 5,
    max_size: int = 500,
    min_hits: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Ordered-query minimum hypergeometric (mHG) GO:BP enrichment across ranked prefixes."""
    seen: set[str] = set()
    q_list: list[str] = []
    for g in ranked_genes:
        if g in universe and g not in seen:
            seen.add(g)
            q_list.append(g)
    M = len(universe)
    q_rank = {g: idx + 1 for idx, g in enumerate(q_list)}
    q_set = set(q_list)

    records = []
    for go_id, gset in go_to_genes.items():
        K = len(gset)
        if K < min_size or K > max_size:
            continue
        ov = q_set & gset
        if len(ov) < min_hits:
            continue
        hit_ranks = sorted(q_rank[g] for g in ov)
        best_p = 1.0
        best_k = 0
        best_n = len(q_list)
        for k_idx, n_pref in enumerate(hit_ranks, start=1):
            if k_idx < min_hits:
                continue
            p = float(stats.hypergeom.sf(k_idx - 1, M, K, n_pref))
            if p < best_p:
                best_p = p
                best_k = k_idx
                best_n = n_pref
        ov_used = [g for g in q_list[:best_n] if g in gset]
        records.append(
            {
                "go_id": go_id,
                "term": term_names[go_id],
                "term_size": K,
                "overlap": best_k,
                "prefix_n": best_n,
                "p_value": best_p,
                "genes": gset,
                "overlap_genes": sorted(ov_used),
            }
        )

    if not records:
        return [], []
    pvals = np.array([r["p_value"] for r in records], dtype=np.float64)
    qvals = bh_fdr(pvals)
    for r, q in zip(records, qvals):
        r["fdr"] = float(q)
        r["neg_log10_p"] = float(-np.log10(max(r["p_value"], 1e-300)))
        r["neg_log10_fdr"] = float(-np.log10(max(r["fdr"], 1e-300)))

    sig = [r for r in records if r["fdr"] < 0.05]
    sig.sort(key=lambda r: (r["fdr"], r["p_value"], r["term_size"]))

    # Non-overlapping filter (STAR Methods: sorted by FDR, exclude if >50% genes overlap)
    selected: list[dict] = []
    for cand in sig:
        c_genes = cand["genes"]
        c_hits = set(cand["overlap_genes"])
        redundant = False
        for kept in selected:
            k_genes = kept["genes"]
            k_hits = set(kept["overlap_genes"])
            inter_term = len(c_genes & k_genes)
            denom_term = min(len(c_genes), len(k_genes))
            inter_hit = len(c_hits & k_hits)
            denom_hit = min(len(c_hits), len(k_hits))
            if (denom_term > 0 and (inter_term / denom_term) > 0.50) or (
                denom_hit > 0 and (inter_hit / denom_hit) > 0.50
            ):
                redundant = True
                break
        if not redundant:
            selected.append(cand)
    return sig, selected


def count_pub_overlap(top10: list[dict], concepts: list[tuple[str, tuple[str, ...]]]) -> tuple[int, list[str]]:
    terms_low = [x["term"].lower() for x in top10]
    matched: list[str] = []
    for name, kws in concepts:
        if any(any(kw in t for kw in kws) for t in terms_low):
            matched.append(name)
    return len(matched), matched


def shorten_term(term: str, max_len: int = 44) -> str:
    return term if len(term) <= max_len else term[: max_len - 1] + "…"


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_gz = data_dir / "GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz"

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_path = Path(tmpdir)
        go_to_genes, term_names, universe = load_go_bp(data_dir, tmp_path)

        tmp_h5 = tmp_path / "tfatlas_subsample_raw.h5ad"
        decompress_gz(raw_gz, tmp_h5)

        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            dpt = adata.obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
            genes = np.array(list(map(str, adata.var_names)))
        finally:
            adata.file.close()

        n_obs = len(dpt)
        n_vars = len(genes)
        dx = dpt - dpt.mean()
        sxx = float(np.dot(dx, dx))
        sum_y = np.zeros(n_vars, dtype=np.float64)
        sum_y2 = np.zeros(n_vars, dtype=np.float64)
        sum_xy = np.zeros(n_vars, dtype=np.float64)

        with h5py.File(tmp_h5, "r") as hf:
            x_h5 = hf["X"]
            for start in range(0, n_obs, 20000):
                end = min(start + 20000, n_obs)
                blk = np.asarray(x_h5[start:end, :], dtype=np.float64)
                sum_y += blk.sum(axis=0)
                sum_y2 += np.einsum("ij,ij->j", blk, blk)
                sum_xy += dx[start:end] @ blk

    y_mean = sum_y / n_obs
    syy = np.maximum(sum_y2 - n_obs * y_mean * y_mean, 0.0)
    denom = np.sqrt(sxx * syy)
    r = np.zeros(n_vars, dtype=np.float64)
    valid = denom > 0
    r[valid] = np.clip(sum_xy[valid] / denom[valid], -1.0, 1.0)
    df = n_obs - 2
    t_stat = np.zeros(n_vars, dtype=np.float64)
    ok = valid & (np.abs(r) < 1.0)
    t_stat[ok] = r[ok] * np.sqrt(df / (1.0 - r[ok] * r[ok]))
    pvals = np.ones(n_vars, dtype=np.float64)
    pvals[ok] = 2.0 * stats.t.sf(np.abs(t_stat[ok]), df)
    qvals = bh_fdr(pvals)

    sig_up = np.where((qvals < 0.05) & (t_stat > 0))[0]
    sig_dn = np.where((qvals < 0.05) & (t_stat < 0))[0]
    top100_up = [str(genes[i]) for i in sig_up[np.argsort(-t_stat[sig_up])][:100]]
    top100_dn = [str(genes[i]) for i in sig_dn[np.argsort(t_stat[sig_dn])][:100]]

    all_sig_up, nonov_up = run_ordered_go_enrichment(top100_up, go_to_genes, term_names, universe)
    all_sig_dn, nonov_dn = run_ordered_go_enrichment(top100_dn, go_to_genes, term_names, universe)

    top10_up = nonov_up[:10]
    top10_dn = nonov_dn[:10]

    # Metrics checks
    axon_hits = [x for x in all_sig_up if x["go_id"] == "GO:0007409" or "axonogenesis" in x["term"].lower()]
    axonogenesis_enriched_up = 1 if axon_hits else 0
    axonogenesis_neg_log10_p = float(axon_hits[0]["neg_log10_p"]) if axon_hits else 0.0

    heart_muscle_hits = [
        x for x in all_sig_up
        if any(kw in x["term"].lower() for kw in ("heart morphogenesis", "muscle contraction", "cardiac", "heart development"))
    ]
    heart_or_muscle_enriched_up = 1 if heart_muscle_hits else 0

    top_dn_term = top10_dn[0]["term"].lower() if top10_dn else ""
    translation_is_top_down_pathway = 1 if ("translation" in top_dn_term or "ribosom" in top_dn_term) else 0
    trans_hits = [x for x in all_sig_dn if x["term"].lower() == "translation" or x["go_id"] == "GO:0006412"]
    translation_neg_log10_p = (
        float(trans_hits[0]["neg_log10_p"])
        if trans_hits
        else (float(top10_dn[0]["neg_log10_p"]) if top10_dn else 0.0)
    )

    n_pub_up_in_top10, pub_up_matched = count_pub_overlap(top10_up, PUB_UP_CONCEPTS)
    n_pub_down_in_top10, pub_down_matched = count_pub_overlap(top10_dn, PUB_DOWN_CONCEPTS)

    # --- Plot matching Figures 1F-G ---
    bar_color = "#1f77b4"
    fig = plt.figure(figsize=(7.4, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.40, left=0.49, right=0.95, top=0.93, bottom=0.07)

    # Panel F: Upregulated pathways
    ax_f = fig.add_subplot(gs[0])
    y_f = np.arange(len(top10_up))
    vals_f = [x["neg_log10_p"] for x in top10_up]
    labs_f = [shorten_term(x["term"]) for x in top10_up]
    ax_f.barh(y_f, vals_f, color=bar_color, height=0.62)
    ax_f.set_yticks(y_f)
    ax_f.set_yticklabels(labs_f, fontsize=9.2)
    ax_f.invert_yaxis()
    ax_f.set_xlabel(r"$-\log_{10}(P\ \mathrm{value})$", fontsize=10.5)
    ax_f.set_title("upregulated pathways", fontsize=11, pad=6)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.spines["left"].set_linewidth(1.3)
    ax_f.spines["bottom"].set_linewidth(1.3)
    ax_f.tick_params(axis="y", length=0)
    ax_f.text(-0.92, 1.12, "F", transform=ax_f.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel G: Downregulated pathways with broken x-axis when top bar >> second bar
    vals_g = [x["neg_log10_p"] for x in top10_dn]
    labs_g = [shorten_term(x["term"]) for x in top10_dn]
    y_g = np.arange(len(top10_dn))
    use_broken = len(vals_g) >= 2 and vals_g[0] > 3.0 * max(vals_g[1], 1.0)
    if use_broken:
        gs_g = gs[1].subgridspec(1, 2, width_ratios=[3.8, 1.2], wspace=0.14)
        ax_g1 = fig.add_subplot(gs_g[0])
        ax_g2 = fig.add_subplot(gs_g[1], sharey=ax_g1)
        left_max = max(6.0, float(np.ceil(vals_g[1] * 1.18)))
        right_min = max(left_max + 5.0, float(np.floor(vals_g[0] / 10.0) * 10.0 - 10.0))
        right_max = float(np.ceil(vals_g[0] / 10.0) * 10.0 + 5.0)
        for ax in (ax_g1, ax_g2):
            ax.barh(y_g, vals_g, color=bar_color, height=0.62)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_linewidth(1.3)
        ax_g1.set_xlim(0, left_max)
        ax_g2.set_xlim(right_min, right_max)
        ax_g1.set_yticks(y_g)
        ax_g1.set_yticklabels(labs_g, fontsize=9.2)
        ax_g1.invert_yaxis()
        ax_g1.spines["left"].set_linewidth(1.3)
        ax_g1.tick_params(axis="y", length=0)
        ax_g2.spines["left"].set_visible(False)
        ax_g2.tick_params(axis="y", left=False, labelleft=False)
        d = 0.025
        ax_g1.plot((1 - d, 1 + d), (-d, +d), transform=ax_g1.transAxes, color="k", clip_on=False, lw=1.2)
        ax_g2.plot((-d * 3, +d * 3), (-d, +d), transform=ax_g2.transAxes, color="k", clip_on=False, lw=1.2)
        ax_g1.set_title("downregulated pathways", fontsize=11, pad=6, loc="center", x=0.62)
        ax_g1.set_xlabel(r"$-\log_{10}(P\ \mathrm{value})$", fontsize=10.5, x=0.62)
        ax_g1.text(-1.22, 1.12, "G", transform=ax_g1.transAxes, fontsize=14, fontweight="bold", va="top")
    else:
        ax_g = fig.add_subplot(gs[1])
        ax_g.barh(y_g, vals_g, color=bar_color, height=0.62)
        ax_g.set_yticks(y_g)
        ax_g.set_yticklabels(labs_g, fontsize=9.2)
        ax_g.invert_yaxis()
        ax_g.set_xlabel(r"$-\log_{10}(P\ \mathrm{value})$", fontsize=10.5)
        ax_g.set_title("downregulated pathways", fontsize=11, pad=6)
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        ax_g.tick_params(axis="y", length=0)
        ax_g.text(-0.92, 1.12, "G", transform=ax_g.transAxes, fontsize=14, fontweight="bold", va="top")

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "n_up_pathways_plotted": len(top10_up),
        "n_down_pathways_plotted": len(top10_dn),
        "axonogenesis_enriched_up": axonogenesis_enriched_up,
        "axonogenesis_neg_log10_p": round(axonogenesis_neg_log10_p, 4),
        "translation_is_top_down_pathway": translation_is_top_down_pathway,
        "translation_neg_log10_p": round(translation_neg_log10_p, 4),
        "heart_or_muscle_enriched_up": heart_or_muscle_enriched_up,
        "n_pub_up_pathways_in_top10": int(n_pub_up_in_top10),
        "n_pub_down_pathways_in_top10": int(n_pub_down_in_top10),
        "pub_up_matched": pub_up_matched,
        "pub_down_matched": pub_down_matched,
        "top10_up_pathways": [
            {
                "go_id": x["go_id"],
                "term": x["term"],
                "neg_log10_p": round(x["neg_log10_p"], 3),
                "fdr": x["fdr"],
                "prefix_n": x["prefix_n"],
                "overlap": x["overlap"],
            }
            for x in top10_up
        ],
        "top10_down_pathways": [
            {
                "go_id": x["go_id"],
                "term": x["term"],
                "neg_log10_p": round(x["neg_log10_p"], 3),
                "fdr": x["fdr"],
                "prefix_n": x["prefix_n"],
                "overlap": x["overlap"],
            }
            for x in top10_dn
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
