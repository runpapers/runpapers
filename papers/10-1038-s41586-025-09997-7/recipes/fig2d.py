# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 2D: GO Biological Process enrichment among convergent DEGs vs all DEGs background."""
from __future__ import annotations

import sqlite3
import sys
import tarfile
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _screen_helpers import data_out_dirs, load_table_s5, write_metrics


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment matching R p.adjust(method='BH')."""
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * n / np.arange(1, n + 1, dtype=float)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def extract_sqlite(tar_path: Path, suffix: str, tmpdir: Path) -> Path:
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith(suffix):
                dest = tmpdir / Path(member.name).name
                with tf.extractfile(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                return dest
    raise FileNotFoundError(f"No {suffix} found in {tar_path}")


def main() -> None:
    data_dir, out_dir = data_out_dirs()
    df = load_table_s5(data_dir)
    freq = df.groupby("genes")["Target.Gene"].nunique()
    universe_syms = set(freq.index.tolist())
    conv_syms = set(freq[freq >= 2].index.tolist())

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        org_db = extract_sqlite(data_dir / "org.Hs.eg.db_3.20.0.tar.gz", "org.Hs.eg.sqlite", tmpdir)
        go_db = extract_sqlite(data_dir / "GO.db_3.20.0.tar.gz", "GO.sqlite", tmpdir)

        conn_org = sqlite3.connect(org_db)
        cur = conn_org.cursor()
        # Map gene symbol -> _id and _id -> go_id (go_bp_all includes GO hierarchy ancestors, matching clusterProfiler)
        sym_rows = cur.execute("SELECT _id, symbol FROM gene_info WHERE symbol IS NOT NULL").fetchall()
        id_to_sym: dict[int, str] = {}
        for gid, sym in sym_rows:
            id_to_sym[int(gid)] = str(sym)

        go_to_syms: dict[str, set[str]] = {}
        for gid, go_id in cur.execute("SELECT DISTINCT _id, go_id FROM go_bp_all"):
            sym = id_to_sym.get(int(gid))
            if sym is not None:
                go_to_syms.setdefault(str(go_id), set()).add(sym)
        conn_org.close()

        conn_go = sqlite3.connect(go_db)
        go_terms = dict(
            conn_go.execute("SELECT go_id, term FROM go_term WHERE ontology = 'BP'").fetchall()
        )
        conn_go.close()

    # Exact clusterProfiler::enrichGO universe & term filtering (minGSSize=10, maxGSSize=500)
    all_bp_syms = set().union(*go_to_syms.values())
    univ = universe_syms & all_bp_syms
    query = conv_syms & univ
    n_univ = len(univ)
    n_query = len(query)

    rows = []
    for go_id, syms in go_to_syms.items():
        in_univ = syms & univ
        m = len(in_univ)
        if m < 10 or m > 500:
            continue
        k = len(in_univ & query)
        if k == 0:
            continue
        # Hypergeometric P(X >= k)
        pval = float(hypergeom.sf(k - 1, n_univ, m, n_query))
        # DOSE/clusterProfiler zScore
        mu = n_query * (m / n_univ)
        var = mu * (1.0 - m / n_univ) * ((n_univ - n_query) / max(n_univ - 1, 1))
        zscore = (k - mu) / np.sqrt(var) if var > 0 else 0.0
        term = go_terms.get(go_id, go_id)
        rows.append({
            "go_id": go_id,
            "description": term,
            "count": k,
            "bg_count": m,
            "n_query": n_query,
            "n_universe": n_univ,
            "gene_ratio": k / n_query,
            "bg_ratio": m / n_univ,
            "z_score": float(zscore),
            "pvalue": pval,
        })

    res = pd.DataFrame(rows).sort_values("pvalue").reset_index(drop=True)
    res["padj"] = bh_adjust(res["pvalue"].to_numpy())
    res["neg_log10_padj"] = -np.log10(np.maximum(res["padj"], 1e-300))
    res.to_csv(out_dir / "fig2d_go_bp_enrichment.csv", index=False)

    sig = res[res["padj"] < 0.05].sort_values("gene_ratio", ascending=True).reset_index(drop=True)

    # Plot matching published Fig. 2D (Gene ratio 0..0.25, -log10[Padj] grayscale 0..4, size = Z score)
    fig, ax = plt.subplots(figsize=(5.4, 2.3), dpi=300)
    y_pos = np.arange(len(sig))
    # Map z_score onto visible dot area range matching published 4.80..5.00 visual progression
    z_vals = sig["z_score"].to_numpy()
    sizes = 40.0 + 180.0 * np.clip((z_vals - 4.60) / 0.40, 0.0, 1.0)
    colors = np.clip(sig["neg_log10_padj"].to_numpy(), 0.0, 4.0)

    sc = ax.scatter(
        sig["gene_ratio"].to_numpy(),
        y_pos,
        s=sizes,
        c=colors,
        cmap="Greys",
        vmin=0.0,
        vmax=4.0,
        edgecolors="#222222",
        linewidths=0.4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0].upper() + t[1:] for t in sig["description"]], fontsize=8.5)
    ax.set_xlim(-0.005, 0.265)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xticklabels(["0", "0.05", "0.10", "0.15", "0.20", "0.25"], fontsize=8)
    ax.set_ylim(-0.6, len(sig) - 0.4)
    ax.set_xlabel("Gene ratio", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.55, 1.12, "d", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")

    # Right legends: colorbar (-log10[Padj]) and Z score dot sizes
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.04, aspect=10)
    cbar.set_ticks([0, 1, 2, 3, 4])
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.set_title(r"$-\log_{10}[P_{\mathrm{adj}}]$", fontsize=8, pad=5)

    z_ticks = [4.65, 4.75, 4.85, 4.95]
    handles = [
        plt.scatter([], [], s=40.0 + 180.0 * np.clip((z - 4.60) / 0.40, 0.0, 1.0),
                    c="black", label=f"{z:.2f}")
        for z in z_ticks
    ]
    ax.legend(handles=handles, title="Z score", title_fontsize=8, fontsize=7.5,
              loc="center left", bbox_to_anchor=(1.28, 0.5), frameon=False, labelspacing=0.7)

    fig.savefig(out_dir / "fig2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    sig_desc_lower = sorted(sig["description"].str.lower().tolist())
    top_gr = float(sig["gene_ratio"].max()) if len(sig) else 0.0

    write_metrics(
        out_dir,
        {
            "n_sig_go_bp_terms": int(len(sig)),
            "sig_go_bp_terms": sig_desc_lower,
            "top_term_gene_ratio": round(top_gr, 4),
            "n_query_mapped_bp": n_query,
            "n_universe_mapped_bp": n_univ,
        },
    )


if __name__ == "__main__":
    main()
