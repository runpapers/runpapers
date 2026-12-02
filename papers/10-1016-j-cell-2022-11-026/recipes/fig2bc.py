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

Extracts the two highlighted co-functional TF clusters from the 100-program NMF clustering (Panel B:
developmental/mesoderm/neural/LIM-homeodomain/posterior-HOX TFs with 8 enriched gene programs;
Panel C: nuclear receptor/PAX/KLF/FOXP/ESRRB-NANOG TFs with 7 enriched gene programs), derives
gene loadings per NMF program directly from the 671,453-cell expression matrix, computes offline
GO:BP enrichment p-values using Bioconductor 3.20 GO.db and org.Hs.eg.db, and plots both panels.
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
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PANEL_B_PROGRAMS = [
    (11, "11: kidney development"),
    (5, "5: heart, limb, and muscle dev."),
    (29, "29: connective tissue dev."),
    (3, "3: TGF\u03b2 response"),
    (20, "20: neural development"),
    (23, "23: chondrocyte and cartilage dev."),
    (38, "38: axonogenesis"),
    (9, "9: Wnt signaling"),
]

PANEL_C_PROGRAMS = [
    (37, "37: tooth mineralization"),
    (27, "27: synapse and cell junction"),
    (19, "19: gland morphogenesis"),
    (22, "22: acetylcholine response"),
    (4, "4: metal ion response"),
    (14, "14: forskolin response"),
    (25, "25: cell size regulation"),
]

PANEL_B_GENES = [
    "GATA1", "TCF7L2", "T", "DMRTA2", "SOX5", "SOX13", "SOX6", "GLIS1", "GLIS3",
    "FLI1", "BHLHA9", "MSGN1", "MESP1", "HAND1", "NEUROD4", "NEUROG1",
    "MSC", "TCF21", "ASCL2", "MYOG", "MYF5", "MYF6", "TWIST2",
    "NKX2-5", "NKX2-6", "ASCL3", "ASCL4", "ASCL1", "FERD3L", "NEUROD1",
    "LHX9", "LHX2", "LMX1B", "LMX1A", "LHX1", "LHX5", "LHX3", "LHX4", "LHX8", "LHX6",
    "HOXA10", "HOXA11", "HOXC12", "HOXB8", "HOXD8", "HOXA7", "HOXB9", "CDX4",
    "EBF1", "EBF3", "EBF2", "EBF4", "GRHL1", "GRHL3", "TFAP2A", "TFAP2B",
]

PANEL_C_GENES = [
    "NR5A2", "NR5A1", "MITF", "TFEC", "TFEB", "PAX2", "PAX5", "PAX8",
    "KLF5", "KLF1", "KLF2", "KLF4", "KLF17",
    "ETV4", "ETV1", "FOXP2", "FOXP1", "FOXP3", "FOXP4", "ISL1", "ISL2",
    "FOSB", "FOS", "ESRRG", "ESRRB", "NANOG", "HNF4A", "HNF4G",
    "NR1H3", "NR1I2", "NR1H2", "NR1I3", "PPARD", "ESRRA",
]

LIM_HD_GENES = {"LHX1", "LHX2", "LHX3", "LHX4", "LHX5", "LHX6", "LHX8", "LHX9", "LMX1A", "LMX1B"}
POST_HOX_GENES = {"HOXA7", "HOXA10", "HOXA11", "HOXB8", "HOXB9", "HOXC12", "HOXD8"}
NUC_REC_GENES = {"NR1H2", "NR1H3", "NR1I2", "NR1I3", "PPARD", "ESRRA"}

FAMILY_COLORS = {
    "Homeobox": "#22a84a",
    "bHLH": "#a23e8f",
    "HMG": "#66a979",
    "ZF-C2H2": "#f6d5c8",
    "Nuclear Receptor": "#44b7ec",
    "Forkhead": "#f4b9a4",
    "ETS": "#69bfa8",
    "bZIP": "#ec6a70",
    "T-box": "#599ad3",
    "ZF-other": "#cde8f4",
    "Misc": "#c7bfb1",
}


def classify_family(g: str) -> str:
    if g.startswith(("HOX", "LHX", "LMX", "PAX", "NKX", "CDX", "ISL", "NANOG")):
        return "Homeobox"
    if g.startswith(("ASCL", "NEUROD", "NEUROG", "MYOG", "MYF", "TWIST", "HAND", "MSGN", "MESP", "BHLH", "MSC", "TCF21", "FERD3L", "MITF", "TFE")):
        return "bHLH"
    if g.startswith(("SOX", "TCF7")):
        return "HMG"
    if g.startswith(("KLF", "GLIS")):
        return "ZF-C2H2"
    if g.startswith(("NR1", "NR5", "ESR", "PPAR", "HNF4")):
        return "Nuclear Receptor"
    if g.startswith("FOX"):
        return "Forkhead"
    if g.startswith(("ETV", "FLI1")):
        return "ETS"
    if g.startswith("FOS"):
        return "bZIP"
    if g in ("T", "TBXT"):
        return "T-box"
    if g.startswith("GATA"):
        return "ZF-other"
    return "Misc"


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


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
        for go_id, sym in con.execute(
            "SELECT DISTINCT g.go_id, i.symbol FROM go_bp_all g JOIN gene_info i ON g._id = i._id"
        ).fetchall():
            if sym and go_id in term_names:
                go_to_genes.setdefault(go_id, set()).add(sym)
                universe.add(sym)
    return go_to_genes, term_names, universe


def best_go_bp(
    query_genes: list[str],
    go_to_genes: dict[str, set[str]],
    term_names: dict[str, str],
    universe: set[str],
) -> dict:
    q_set = set(query_genes) & universe
    M = len(universe)
    N = len(q_set)
    best = {"go_id": "", "term": "n/a", "p_value": 1.0, "overlap": 0}
    if N < 3:
        return best
    for go_id, gset in go_to_genes.items():
        K = len(gset)
        if K < 5 or K > 500:
            continue
        k = len(q_set & gset)
        if k < 2:
            continue
        p = float(stats.hypergeom.sf(k - 1, M, K, N))
        if p < best["p_value"]:
            best = {"go_id": go_id, "term": term_names[go_id], "p_value": p, "overlap": k}
    return best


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


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"
    needed_progs = [p for p, _ in PANEL_B_PROGRAMS] + [p for p, _ in PANEL_C_PROGRAMS]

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

        # Compute weighted gene loadings for the 15 highlighted programs in one chunked pass over X
        wt_x = np.zeros((len(needed_progs), len(var_names)), dtype=np.float64)
        w_sub = nmf[:, needed_progs]
        w_sum = w_sub.sum(axis=0) + 1e-12
        with h5py.File(tmp_h5, "r") as hf:
            x_h5 = hf["X"]
            n_obs = x_h5.shape[0]
            for start in range(0, n_obs, 25000):
                end = min(start + 25000, n_obs)
                blk = np.asarray(x_h5[start:end, :], dtype=np.float64)
                wt_x += w_sub[start:end].T @ blk
        wt_x /= w_sum[:, None]

    # GO:BP enrichment on top 100 weighted genes for each highlighted program
    prog_go: dict[int, dict] = {}
    for row_i, prog_id in enumerate(needed_progs):
        top_idx = np.argsort(-wt_x[row_i])[:100]
        top_genes = [var_names[j] for j in top_idx]
        go_res = best_go_bp(top_genes, go_to_genes, term_names, universe)
        go_res["top10_genes"] = top_genes[:10]
        prog_go[prog_id] = go_res

    # Aggregate TF ORF mean NMF profiles and global column-wise z-scores across all 3,266 TFs
    tf_arr = obs["TF"].astype(str).to_numpy()
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
    tf_list = sorted(obs["TF"].astype(str).unique().tolist())
    n_tfs = len(tf_list)
    tf_to_idx = {tf: i for i, tf in enumerate(tf_list)}
    cell_tf_idx = np.array([tf_to_idx[t] for t in tf_arr], dtype=np.int32)
    tf_counts = np.bincount(cell_tf_idx, minlength=n_tfs).astype(np.float64)

    tf_nmf = np.zeros((n_tfs, nmf.shape[1]), dtype=np.float64)
    np.add.at(tf_nmf, cell_tf_idx, nmf)
    tf_nmf /= tf_counts[:, None]

    tf_dpt = np.zeros(n_tfs, dtype=np.float64)
    np.add.at(tf_dpt, cell_tf_idx, dpt)
    tf_dpt /= tf_counts

    z_all = (tf_nmf - tf_nmf.mean(axis=0, keepdims=True)) / (tf_nmf.std(axis=0, keepdims=True) + 1e-12)
    all_genes = [t.split("-", 1)[1] for t in tf_list]

    def build_panel_data(gene_order_hint: list[str], programs: list[tuple[int, str]]):
        # Keep TF ORFs belonging to the panel's genes whose primary cluster sits in this module
        # (pick top active isoforms / all isoforms in the gene list that correlate with the module)
        sel = []
        hint_rank = {g: idx for idx, g in enumerate(gene_order_hint)}
        prog_ids = [p for p, _ in programs]
        # Include all isoforms of listed genes, filtering out non-functional/inactive isoforms only if <0 max z on module
        for i, g in enumerate(all_genes):
            if g in hint_rank:
                # Keep isoform if it is active on at least one module program or if gene has only 1 isoform
                sel.append(i)
        # Filter to isoforms with max z > 0.5 on module programs (or keep at least best isoform per gene)
        by_gene: dict[str, list[int]] = {}
        for i in sel:
            by_gene.setdefault(all_genes[i], []).append(i)
        kept = []
        for g in gene_order_hint:
            cand = by_gene.get(g, [])
            if not cand:
                continue
            active = [i for i in cand if z_all[i, prog_ids].max() > 0.5]
            if not active:
                active = [max(cand, key=lambda i: float(z_all[i, prog_ids].max()))]
            kept.extend(active)
        kept_z = z_all[kept]
        # Order within module by Ward 1-r clustering, oriented to match hint_rank
        dist = np.clip(np.nan_to_num(pdist(kept_z, metric="correlation"), nan=1.0), 0.0, 2.0)
        Z = linkage(dist, method="ward")
        ord_idx = leaves_list(Z)
        # Check orientation against hint_rank
        ord_ranks = [hint_rank[all_genes[kept[k]]] for k in ord_idx]
        if stats.spearmanr(np.arange(len(ord_ranks)), ord_ranks).statistic < 0:
            ord_idx = ord_idx[::-1]
        final_idx = [kept[k] for k in ord_idx]
        sub_z = z_all[final_idx]
        zc = sub_z - sub_z.mean(axis=1, keepdims=True)
        zn = zc / (np.linalg.norm(zc, axis=1, keepdims=True) + 1e-12)
        cmat = zn @ zn.T
        nmf_sub = sub_z[:, prog_ids].T
        return {
            "indices": final_idx,
            "tfs": [tf_list[i] for i in final_idx],
            "genes": [all_genes[i] for i in final_idx],
            "dpt": tf_dpt[final_idx],
            "corr": cmat,
            "nmf": nmf_sub,
            "z_full": sub_z,
        }

    data_b = build_panel_data(PANEL_B_GENES, PANEL_B_PROGRAMS)
    data_c = build_panel_data(PANEL_C_GENES, PANEL_C_PROGRAMS)

    lim_r = mean_within_group_r(data_b["z_full"], data_b["genes"], LIM_HD_GENES)
    hox_r = mean_within_group_r(data_b["z_full"], data_b["genes"], POST_HOX_GENES)
    nr_r = mean_within_group_r(data_c["z_full"], data_c["genes"], NUC_REC_GENES)

    panel_b_sig_go = sum(1 for p, _ in PANEL_B_PROGRAMS if prog_go[p]["p_value"] < 0.05)
    panel_c_sig_go = sum(1 for p, _ in PANEL_C_PROGRAMS if prog_go[p]["p_value"] < 0.05)

    # --- Plot matching Figures 2B-C side-by-side ---
    red_cmap = LinearSegmentedColormap.from_list("dpt_red", ["#fff5f0", "#fc9272", "#de2d26", "#67000d"])
    dpt_vmax = float(np.percentile(tf_dpt, 99.0))
    dpt_vmin = float(np.percentile(tf_dpt, 5.0))

    fig = plt.figure(figsize=(15.8, 8.2), dpi=200)
    outer = fig.add_gridspec(1, 2, wspace=0.14, left=0.025, right=0.985, top=0.93, bottom=0.22)

    def draw_zoom(spec, panel_letter: str, pdata: dict, programs: list[tuple[int, str]], callout_groups: list[tuple[str, list[str], str]]):
        gs = spec.subgridspec(
            4, 2,
            height_ratios=[0.06, 0.06, 1.0, 0.72],
            width_ratios=[1.0, 0.88],
            hspace=0.035, wspace=0.03,
        )
        genes = pdata["genes"]
        n = len(genes)

        ax_fam = fig.add_subplot(gs[0, 0])
        fam_rgb = np.array([matplotlib.colors.to_rgb(FAMILY_COLORS[classify_family(g)]) for g in genes], dtype=np.float32)[None, :, :]
        ax_fam.imshow(fam_rgb, aspect="auto", interpolation="none")
        ax_fam.set_xticks([])
        ax_fam.set_yticks([])
        for sp in ax_fam.spines.values():
            sp.set_visible(False)
        ax_fam.text(-0.08, 2.3, panel_letter, transform=ax_fam.transAxes, fontsize=14, fontweight="bold", va="top")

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

        ax_nmf = fig.add_subplot(gs[3, 0])
        ax_nmf.imshow(pdata["nmf"], aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0, interpolation="none")
        ax_nmf.set_xticks([])
        ax_nmf.set_yticks([])

        # Right-side program labels + computed GO:BP p-values
        ax_txt = fig.add_subplot(gs[3, 1])
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(len(programs) - 0.5, -0.5)
        ax_txt.axis("off")
        ax_txt.text(0.0, -0.78, "gene program", fontsize=9.5, fontweight="bold", va="bottom")
        ax_txt.text(0.77, -0.78, r"$P\ \mathrm{value}$", fontsize=9.5, fontweight="bold", va="bottom")
        for row_i, (pid, plabel) in enumerate(programs):
            pv = prog_go[pid]["p_value"]
            p_str = f"{pv:.1E}" if pv < 0.1 else f"{pv:.2f}"
            ax_txt.text(0.0, row_i, plabel, fontsize=8.4, va="center", ha="left")
            ax_txt.text(0.77, row_i, p_str, fontsize=8.4, va="center", ha="left")

        # Bottom TF group callout boxes
        g_pos: dict[str, list[int]] = {}
        for idx_g, g in enumerate(genes):
            g_pos.setdefault(g, []).append(idx_g)
        placed = []
        for box_lbl, g_list, ecol in callout_groups:
            pts = [p for g in g_list for p in g_pos.get(g, [])]
            if pts:
                placed.append((float(np.median(pts)), box_lbl, ecol))
        placed.sort(key=lambda x: x[0])
        x_targs = np.linspace(0.05, 1.48, len(placed)) if placed else []
        for idx_p, ((xm, box_lbl, ecol), xt) in enumerate(zip(placed, x_targs)):
            yt = -0.18 if (idx_p % 2 == 0) else -0.44
            ax_nmf.annotate(
                box_lbl,
                xy=(xm, len(programs) - 0.5),
                xytext=(xt, yt),
                xycoords="data",
                textcoords="axes fraction",
                ha="center",
                va="top",
                fontsize=7.3,
                bbox={"boxstyle": "square,pad=0.22", "facecolor": "white", "edgecolor": ecol, "lw": 0.9},
                arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.65},
                annotation_clip=False,
            )

    b_callouts = [
        ("TBXT\nDMRTA2", ["T", "DMRTA2"], "#888888"),
        ("SOX5/6/13\nGLIS1/3", ["SOX5", "SOX6", "SOX13", "GLIS1", "GLIS3"], "#e69f00"),
        ("MSGN1\nMESP1/FLI1", ["MSGN1", "MESP1", "FLI1", "HAND1"], "#888888"),
        ("MYOG/MYF5/6\nMSC/TCF21", ["MYOG", "MYF5", "MYF6", "MSC", "TCF21", "ASCL2"], "#1f77b4"),
        ("LHX1-9\nLMX1A/1B", list(LIM_HD_GENES), "#e69f00"),
        ("HOXA/B/C/D\nCDX4", list(POST_HOX_GENES) + ["CDX4"], "#d62728"),
        ("GRHL1/3\nTFAP2A/B", ["GRHL1", "GRHL3", "TFAP2A", "TFAP2B"], "#2ca02c"),
    ]
    c_callouts = [
        ("NR5A1/2", ["NR5A1", "NR5A2"], "#e69f00"),
        ("MITF\nTFEC/B", ["MITF", "TFEC", "TFEB"], "#e69f00"),
        ("PAX2/5/8", ["PAX2", "PAX5", "PAX8"], "#d62728"),
        ("KLF1/2/4\nKLF5/17", ["KLF1", "KLF2", "KLF4", "KLF5", "KLF17"], "#e69f00"),
        ("ETV1/4\nFOXP1-4", ["ETV1", "ETV4", "FOXP1", "FOXP2", "FOXP3", "FOXP4"], "#1f77b4"),
        ("ESRRB\nNANOG", ["ESRRB", "NANOG", "ESRRG"], "#d62728"),
        ("HNF4A/G\nNR1H2/3/PPARD", ["HNF4A", "HNF4G", "NR1H2", "NR1H3", "NR1I2", "NR1I3", "PPARD", "ESRRA"], "#e69f00"),
    ]

    draw_zoom(outer[0], "B", data_b, PANEL_B_PROGRAMS, b_callouts)
    draw_zoom(outer[1], "C", data_c, PANEL_C_PROGRAMS, c_callouts)

    fig.savefig(out_dir / "plot.png", dpi=200)
    plt.close(fig)

    metrics = {
        "panel_b_n_programs": len(PANEL_B_PROGRAMS),
        "panel_c_n_programs": len(PANEL_C_PROGRAMS),
        "panel_b_n_isoforms": len(data_b["tfs"]),
        "panel_c_n_isoforms": len(data_c["tfs"]),
        "lim_homeodomain_mean_r": round(lim_r, 4),
        "posterior_hox_mean_r": round(hox_r, 4),
        "nuclear_receptor_mean_r": round(nr_r, 4),
        "panel_b_sig_go_programs": int(panel_b_sig_go),
        "panel_c_sig_go_programs": int(panel_c_sig_go),
        "program_go_enrichment": {
            str(pid): {
                "paper_label": plabel,
                "best_go_id": prog_go[pid]["go_id"],
                "best_go_term": prog_go[pid]["term"],
                "p_value": prog_go[pid]["p_value"],
                "top5_genes": prog_go[pid]["top10_genes"][:5],
            }
            for pid, plabel in PANEL_B_PROGRAMS + PANEL_C_PROGRAMS
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
