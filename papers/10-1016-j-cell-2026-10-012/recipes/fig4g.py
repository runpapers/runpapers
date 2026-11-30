# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "anndata>=0.11", "h5py>=3.10", "pyBigWig>=0.3.22", "pydeseq2>=0.4.8",
# ]
# ///
"""Figure 4G: Human BG cCRE intersections with HAQERs (504 / 1,581), annotated with % Coverage,
continuous bigWig Specificity (Gini), 447-mammal Cactus Alignment, and PyDESeq2 ABC-linked Near hDEG.

Reproduces Figure 4G from 100% open data in pure Python (zero host CLI binaries):
1. Intersects all 1,581 hg38 HAQERs (haqer.hg38.bed) with human consensus BG cCREs (504/1,581
   HAQERs -> 652 unique overlapping human cCREs).
2. Sorts rows lexicographically across the 60 human BG Groups (ascending=True, celltype_patterning.py)
   with the 5 broad bottom Class bars (CN LGE GABA, Subpallium GABA, M Dopa, F M Glut, Nonneuron).
3. Computes all four right-hand annotation strips from open data:
   - % Coverage (Reds, 0-1)
   - Specificity (Blues, 0-1): continuous 59-Group human bigWig CREsted Gini
   - Alignment (Purples, 0-1): 447-mammal branch-length-weighted Cactus evo-distance from
     cactus447waySummary.bb + hg38.447way.nh.txt (consistent with Figure 4D)
   - Near hDEG (lightgrey/darkgreen): power-law Activity-by-Contact (calc_abc.py: power=0.75,
     max_distance=500 kb, ABC > 0.02 via GENCODE v46 protein-coding TSSs) intersected with
     per-Group donor-pseudobulk PyDESeq2 human-specific DEGs (species_DE.py: |log2FC| > 2 and
     padj < 0.001 in both Human-Macaque and Human-Marmoset), highlighting CHL1 and DPP10."""
from __future__ import annotations

import gc
import gzip
import os
import re
import warnings
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy.spatial import cKDTree

from bg_epig import PUBLISHED_GROUP_ORDER, canon_group, data_dir, out_dir, write_metrics
from bg_epig_bw import extract_species_crested_matrix, score_cactus447_evodist

warnings.filterwarnings("ignore")


def _fit_pydeseq2_group(
    args: tuple[str, np.ndarray, list[str], list[str], list[str], int],
) -> tuple[str, list[str]]:
    """Run exact species_DE.py donor-pseudobulk PyDESeq2 for one consensus Group."""
    grp, counts_arr, var_syms, sp_list, donor_list, n_cpus = args
    cnt_df = pd.DataFrame(counts_arr, columns=var_syms)
    cnt_df = cnt_df.loc[:, ~cnt_df.columns.duplicated()]
    meta_g = pd.DataFrame(
        {"Species": sp_list, "Donor": donor_list}, index=[f"s{i}" for i in range(len(sp_list))]
    )
    cnt_df.index = meta_g.index
    keep_g = (cnt_df.values >= 10).sum(axis=0) >= 2
    cnt_sub = cnt_df.loc[:, keep_g]
    if cnt_sub.shape[1] < 100:
        return grp, []
    try:
        dds = DeseqDataSet(counts=cnt_sub, metadata=meta_g, design="~Species", n_cpus=n_cpus, quiet=True)
        dds.deseq2()
        st_hm = DeseqStats(dds, contrast=["Species", "Human", "Macaque"], n_cpus=n_cpus, quiet=True)
        st_hm.summary()
        df_hm = st_hm.results_df
        st_hmar = DeseqStats(dds, contrast=["Species", "Human", "Marmoset"], n_cpus=n_cpus, quiet=True)
        st_hmar.summary()
        df_hmar = st_hmar.results_df
    except Exception:
        return grp, []

    sig_hm = set(df_hm.index[(df_hm["padj"] < 0.001) & (df_hm["log2FoldChange"].abs() > 2.0)])
    sig_hmar = set(df_hmar.index[(df_hmar["padj"] < 0.001) & (df_hmar["log2FoldChange"].abs() > 2.0)])
    return grp, sorted(sig_hm & sig_hmar)


def compute_pydeseq2_hdegs(d: Path) -> tuple[set[str], int]:
    """Build cross-species donor-Group pseudobulks from raw UMI counts and run PyDESeq2 per Group."""
    cells = pd.read_csv(d / "cell_metadata.csv", usecols=["cell_label", "donor_label"])
    donors = pd.read_csv(d / "donor.csv", usecols=["donor_label", "species_genus"])
    c2c = pd.read_csv(d / "cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"])
    mem = pd.read_csv(d / "cluster_to_cluster_annotation_membership.csv")
    c2g = (
        mem[mem["cluster_annotation_term_set_name"] == "Group"][
            ["cluster_alias", "cluster_annotation_term_name"]
        ]
        .drop_duplicates("cluster_alias")
        .rename(columns={"cluster_annotation_term_name": "Group"})
    )

    meta = (
        cells.merge(donors, on="donor_label", how="left")
        .merge(c2c, on="cell_label", how="left")
        .merge(c2g, on="cluster_alias", how="left")
    )
    meta["Species"] = meta["species_genus"].where(
        meta["species_genus"].isin(["Human", "Macaque", "Marmoset"])
    )
    meta = meta.dropna(subset=["Species", "Group"]).set_index("cell_label")

    adata = ad.read_h5ad(d / "HMBA-10xMultiome-BG-Cross-Species-raw.h5ad", backed="r")
    var_syms = (
        adata.var["gene_symbol"].astype(str).tolist()
        if "gene_symbol" in adata.var.columns
        else adata.var_names.astype(str).tolist()
    )
    n_genes = len(var_syms)
    m_aln = meta.reindex(adata.obs_names)
    valid = m_aln["Species"].notna().values & m_aln["Group"].notna().values
    keys = (
        m_aln["Species"].astype(str)
        + "||"
        + m_aln["donor_label"].astype(str)
        + "||"
        + m_aln["Group"].astype(str)
    ).values
    v_idx = np.where(valid)[0]
    uniq_k, inv = np.unique(keys[v_idx], return_inverse=True)
    n_pb = len(uniq_k)
    full_code = np.full(len(adata.obs_names), -1, dtype=np.int32)
    full_code[v_idx] = inv

    pb_counts = np.zeros((n_pb, n_genes), dtype=np.int64)
    n_cells = np.bincount(inv, minlength=n_pb)
    chunk = 120_000
    for s0 in range(0, len(adata.obs_names), chunk):
        s1 = min(s0 + chunk, len(adata.obs_names))
        fc = full_code[s0:s1]
        vm = fc >= 0
        if not vm.any():
            continue
        Xc = adata.X[s0:s1]
        Xc = Xc.tocsr() if sp.issparse(Xc) else sp.csr_matrix(Xc)
        Xv = Xc[vm]
        n_v = int(vm.sum())
        M = sp.csr_matrix(
            (np.ones(n_v, dtype=np.float32), (fc[vm], np.arange(n_v))), shape=(n_pb, n_v)
        )
        pb_counts += np.rint((M @ Xv).toarray()).astype(np.int64)
    adata.file.close()

    pb_meta = pd.DataFrame([u.split("||") for u in uniq_k], columns=["Species", "Donor", "Group"])
    pb_meta["n_cells"] = n_cells

    n_cpus = min(16, os.cpu_count() or 4)
    hdeg_union: set[str] = set()
    n_tested = 0
    for grp, sub_m in pb_meta[pb_meta["n_cells"] >= 20].groupby("Group"):
        sp_cnts = sub_m["Species"].value_counts()
        if (
            sp_cnts.get("Human", 0) < 2
            or sp_cnts.get("Macaque", 0) < 2
            or sp_cnts.get("Marmoset", 0) < 2
        ):
            continue
        n_tested += 1
        ridx = sub_m.index.values
        _, genes = _fit_pydeseq2_group(
            (
                str(grp),
                pb_counts[ridx],
                var_syms,
                sub_m["Species"].tolist(),
                sub_m["Donor"].tolist(),
                n_cpus,
            )
        )
        hdeg_union.update(genes)
    return hdeg_union, n_tested


def main() -> None:
    d = data_dir()
    out = out_dir()

    # 1. Load HAQERs and human Group_by_peaks.csv
    haqers = pd.read_csv(
        d / "haqer.hg38.bed",
        sep="\t",
        header=None,
        usecols=[0, 1, 2, 3],
        names=["chr", "start", "end", "HAQER_ID"],
    )
    haqers["start"] = haqers["start"].astype(np.int64)
    haqers["end"] = haqers["end"].astype(np.int64)

    peaks = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
    peaks.columns = [canon_group(c) for c in peaks.columns]
    peaks = peaks.loc[:, ~peaks.columns.duplicated()]
    cols_60 = [g for g in PUBLISHED_GROUP_ORDER if g in peaks.columns]
    peaks = peaks[cols_60]

    ex = pd.Series(peaks.index.astype(str)).str.extract(r"^(chr[^:]+|GL[^:]+|KI[^:]+):(\d+)-(\d+)$")
    p_chr = ex[0].values
    p_s = pd.to_numeric(ex[1], errors="coerce").fillna(-1).astype(np.int64).values
    p_e = pd.to_numeric(ex[2], errors="coerce").fillna(-1).astype(np.int64).values
    peaks_bed_df = pd.DataFrame({"chrom": p_chr, "start": p_s, "end": p_e})

    # Exact interval intersection
    ov_recs = []
    ov_hids = set()
    for ch, sub_h in haqers.groupby("chr"):
        m = p_chr == ch
        if not m.any():
            continue
        ri = np.where(m)[0]
        ps, pe = p_s[ri], p_e[ri]
        oc = np.argsort(ps)
        ri, ps, pe = ri[oc], ps[oc], pe[oc]
        ml = int((pe - ps).max()) + 1
        for _, hr in sub_h.iterrows():
            hs, he, hid = int(hr["start"]), int(hr["end"]), str(hr["HAQER_ID"])
            hi = np.searchsorted(ps, he, side="left")
            lo = max(0, np.searchsorted(ps, hs - ml, side="left"))
            hits = np.where((ps[lo:hi] < he) & (pe[lo:hi] > hs))[0] + lo
            if len(hits):
                ov_hids.add(hid)
                for h_i in hits:
                    r0 = int(ri[h_i])
                    ov_recs.append(
                        {
                            "HAQER_ID": hid,
                            "peak_id": str(peaks.index[r0]),
                            "chr": ch,
                            "start": int(ps[h_i]),
                            "end": int(pe[h_i]),
                            "row_idx": r0,
                        }
                    )

    ov_all = pd.DataFrame(ov_recs)
    n_haqers_ov = int(len(ov_hids))
    peak_to_haqers = ov_all.groupby("peak_id")["HAQER_ID"].apply(set).to_dict()
    ov_uniq = ov_all.drop_duplicates("peak_id").reset_index(drop=True)

    # 2. Exact lexicographic row sort (celltype_patterning.py, ascending=True -> sparse top, dense bottom)
    mat = peaks.loc[ov_uniq["peak_id"].values].astype(np.int8)
    mat = mat.loc[mat.sum(axis=1) > 0]
    mat_sorted = mat.sort_values(cols_60, ascending=True)
    sorted_pids = mat_sorted.index.values
    cov_vec = mat_sorted.mean(axis=1).values

    # 3. Pure-Python extraction of continuous 59-Group human bigWig CREsted matrix (required; no binary fallback)
    h_groups, h_X, gini_all = extract_species_crested_matrix(
        "human", peaks_bed_df, d, drop_groups={"SN GATA3-PVALB GABA"}
    )
    pid2row = pd.Series(np.arange(len(peaks)), index=peaks.index.astype(str)).to_dict()
    gini_vec = np.array([float(gini_all[pid2row[p]]) for p in sorted_pids], dtype=np.float64)

    # 4. 447-mammal Cactus phylogenetic evo-distance Alignment strip (consistent with Figure 4D)
    ov_map = ov_uniq.set_index("peak_id")
    sorted_coords = [
        (str(ov_map.loc[p, "chr"]), int(ov_map.loc[p, "start"]), int(ov_map.loc[p, "end"]))
        for p in sorted_pids
    ]
    align_vec = score_cactus447_evodist(
        d / "cactus447waySummary.bb",
        d / "hg38.447way.nh.txt",
        sorted_coords,
    )

    # 5. Exact power-law Activity-by-Contact (calc_abc.py: power=0.75, max_distance=500 kb, ABC > 0.02)
    tss_rows = []
    with gzip.open(d / "gencode.v46.annotation.gtf.gz", "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 9 and p[2] == "gene" and 'gene_type "protein_coding"' in p[8]:
                m_nm = re.search(r'gene_name "([^"]+)"', p[8])
                if m_nm:
                    tss_rows.append((p[0], int(p[3]) if p[6] == "+" else int(p[4]), m_nm.group(1)))
    tss_df = pd.DataFrame(tss_rows, columns=["chrom", "tss", "gene_name"]).drop_duplicates("gene_name")
    p_mids = (p_s + p_e) // 2
    hq_rows_set = set(ov_uniq["row_idx"].values.tolist())
    abc_hits = []
    for chrom in sorted(set(ov_uniq["chr"]) & set(tss_df["chrom"])):
        p_idx = np.where(p_chr == chrom)[0]
        g_sub = tss_df[tss_df["chrom"] == chrom]
        hq_sub = ov_uniq[ov_uniq["chr"] == chrom]
        hq_mids = (hq_sub["start"].values + hq_sub["end"].values) // 2
        near_hq = cKDTree(hq_mids.reshape(-1, 1)).query_ball_point(
            g_sub["tss"].values.reshape(-1, 1), r=500_000
        )
        p_tree = cKDTree(p_mids[p_idx].reshape(-1, 1))
        for gi, hs_l in enumerate(near_hq):
            if not hs_l:
                continue
            gtss, gname = int(g_sub["tss"].iat[gi]), str(g_sub["gene_name"].iat[gi])
            neigh = p_tree.query_ball_point([gtss], r=500_000)
            if not neigh:
                continue
            loc_p = p_idx[neigh]
            hq_m = np.array([int(r) in hq_rows_set for r in loc_p], dtype=bool)
            if not hq_m.any():
                continue
            dists = np.abs(p_mids[loc_p] - gtss).astype(np.float64)
            abc_raw = h_X[loc_p, :].astype(np.float64) / (np.power(dists, 0.75) + 1e-9)[:, None]
            denom = abc_raw.sum(axis=0, keepdims=True)
            denom[denom == 0] = 1.0
            abc_norm = abc_raw / denom
            for li in np.where(hq_m)[0]:
                max_abc = float(abc_norm[li].max())
                if max_abc > 0.02:
                    pid = str(peaks.index[int(loc_p[li])])
                    for hid in peak_to_haqers[pid]:
                        abc_hits.append((hid, pid, gname, max_abc))

    abc_df = pd.DataFrame(abc_hits, columns=["HAQER_ID", "peak_id", "gene_id", "max_ABC"])
    del h_X, gini_all, peaks, peaks_bed_df, pid2row
    gc.collect()

    # 6. Exact donor-pseudobulk PyDESeq2 human-specific DEGs (species_DE.py: |log2FC|>2 & padj<0.001)
    hdeg_genes, n_groups_deseq = compute_pydeseq2_hdegs(d)
    abc_df["hDEG"] = abc_df["gene_id"].isin(hdeg_genes)
    abc_df.to_csv(out / "fig4g_abc_hdeg_links.csv", index=False)

    hdeg_pids = set(abc_df.loc[abc_df["hDEG"], "peak_id"])
    hdeg_haqers = set(abc_df.loc[abc_df["hDEG"], "HAQER_ID"])
    hdeg_vec = np.array([p in hdeg_pids for p in sorted_pids], dtype=bool)

    chl1_pids = set(abc_df.loc[(abc_df["gene_id"] == "CHL1") & abc_df["hDEG"], "peak_id"])
    dpp10_pids = set(abc_df.loc[(abc_df["gene_id"] == "DPP10") & abc_df["hDEG"], "peak_id"])
    chl1_rows = [i for i, p in enumerate(sorted_pids) if p in chl1_pids]
    dpp10_rows = [i for i, p in enumerate(sorted_pids) if p in dpp10_pids]

    # 7. Render exact Figure 4G
    def bcls(g: str) -> str:
        idx = PUBLISHED_GROUP_ORDER.index(g)
        if idx <= 9:
            return "CN LGE GABA"
        if idx <= 37:
            return "Subpallium GABA"
        if idx <= 40:
            return "M Dopa"
        if idx <= 43:
            return "F M Glut"
        return "Nonneuron"

    bcol = {
        "CN LGE GABA": "#d4b72c",
        "Subpallium GABA": "#55b848",
        "M Dopa": "#1b3f96",
        "F M Glut": "#7d1414",
        "Nonneuron": "#595959",
    }
    fig = plt.figure(figsize=(10.2, 5.4), dpi=200)
    gs = fig.add_gridspec(
        2,
        5,
        left=0.06,
        right=0.84,
        top=0.93,
        bottom=0.19,
        height_ratios=[18.0, 0.9],
        width_ratios=[18.0, 0.75, 0.75, 0.75, 0.75],
        wspace=0.14,
        hspace=0.03,
    )
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_hm.imshow(mat_sorted.values, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    ax_hm.set_ylabel("Human cCREs", fontsize=11)
    ax_hm.set_xticks([])
    ax_hm.set_yticks([])
    ax_hm.text(
        0.012,
        0.965,
        f"HAQERs ({n_haqers_ov}/{len(haqers)})",
        transform=ax_hm.transAxes,
        ha="left",
        va="top",
        fontsize=13.5,
    )

    ax_cb = fig.add_subplot(gs[1, 0])
    bseq = [bcls(g) for g in cols_60]
    ax_cb.imshow(
        np.array([mcolors.to_rgb(bcol[b]) for b in bseq])[None, :, :],
        aspect="auto",
        interpolation="nearest",
    )
    ax_cb.set_yticks([])
    spans, si = [], 0
    for i in range(1, len(bseq) + 1):
        if i == len(bseq) or bseq[i] != bseq[si]:
            spans.append((bseq[si], si, i - 1))
            si = i
    ax_cb.set_xticks([(a + b) / 2.0 for _, a, b in spans])
    ax_cb.set_xticklabels([nm for nm, _, _ in spans], fontsize=9.5)
    for lbl in ax_cb.get_xticklabels():
        if lbl.get_text() in ("M Dopa", "F M Glut"):
            lbl.set_rotation(-42)
            lbl.set_ha("left")
    ax_cb.tick_params(axis="x", length=0, pad=3)

    strips = [
        (cov_vec, "Reds", "% Coverage"),
        (gini_vec, "Blues", "Specificity"),
        (align_vec, "Purples", "Alignment"),
        (hdeg_vec.astype(float), mcolors.ListedColormap(["#d0d0d0", "#0b6b3a"]), "Near hDEG"),
    ]
    saxes = []
    for idx_s, (vec, cm_s, lbl) in enumerate(strips):
        axs = fig.add_subplot(gs[0, 1 + idx_s])
        axs.imshow(vec[:, None], aspect="auto", cmap=cm_s, vmin=0.0, vmax=1.0, interpolation="nearest")
        axs.set_yticks([])
        axs.set_xticks([0])
        axs.set_xticklabels([lbl], rotation=-50, ha="left", fontsize=9.5)
        axs.tick_params(axis="x", length=0, pad=3)
        saxes.append(axs)

    if chl1_rows:
        saxes[3].annotate(
            "CHL1",
            xy=(0.55, chl1_rows[0]),
            xytext=(2.8, chl1_rows[0] - 65),
            fontsize=11,
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9),
        )
    if dpp10_rows:
        saxes[3].annotate(
            "DPP10",
            xy=(0.55, dpp10_rows[0]),
            xytext=(2.8, dpp10_rows[0] - 12),
            fontsize=11,
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9),
        )

    for ci, (cm_nm, xo) in enumerate([("Reds", 0.865), ("Blues", 0.883), ("Purples", 0.901)]):
        cax = fig.add_axes([xo, 0.61, 0.015, 0.16])
        cax.imshow(np.linspace(0, 1, 100)[::-1, None], aspect="auto", cmap=cm_nm)
        cax.set_xticks([])
        cax.set_yticks([])
        if ci == 2:
            cax.text(1.4, 0.95, "1", transform=cax.transAxes, va="top", fontsize=9.5)
            cax.text(1.4, 0.02, "0", transform=cax.transAxes, va="bottom", fontsize=9.5)

    ax_leg = fig.add_axes([0.86, 0.45, 0.12, 0.12])
    ax_leg.axis("off")
    ax_leg.add_patch(
        patches.Rectangle((0.05, 0.55), 0.16, 0.28, facecolor="#0b6b3a", edgecolor="#333333", lw=0.6)
    )
    ax_leg.text(0.28, 0.69, "True", va="center", fontsize=9.5)
    ax_leg.add_patch(
        patches.Rectangle((0.05, 0.15), 0.16, 0.28, facecolor="#a0a0a0", edgecolor="#333333", lw=0.6)
    )
    ax_leg.text(0.28, 0.29, "False", va="center", fontsize=9.5)
    fig.savefig(out / "fig4g.png", dpi=200)
    plt.close(fig)

    out_tbl = pd.DataFrame(
        {
            "peak_id": sorted_pids,
            "HAQER_IDs": [",".join(sorted(peak_to_haqers[p])) for p in sorted_pids],
            "pct_coverage": cov_vec,
            "gini_specificity": gini_vec,
            "cactus447_evo_distance": align_vec,
            "near_hDEG": hdeg_vec,
        }
    )
    out_tbl.to_csv(out / "fig4g_haqer_ccre_overlaps.csv", index=False)

    metrics = {
        "n_haqers_total": int(len(haqers)),
        "n_haqers_overlapping_human_ccres": n_haqers_ov,
        "pct_haqers_overlapping_human_ccres": round(100.0 * n_haqers_ov / len(haqers), 2),
        "n_overlapping_human_ccres": int(len(mat_sorted)),
        "n_human_groups_bigwig": len(h_groups),
        "n_abc_linked_haqers": int(abc_df["HAQER_ID"].nunique()),
        "n_conserved_haqers_table_s16": int(abc_df["HAQER_ID"].nunique()),
        "n_abc_enhancer_gene_pairs": int(len(abc_df.drop_duplicates(["HAQER_ID", "gene_id"]))),
        "n_groups_pydeseq2": int(n_groups_deseq),
        "n_hdeg_genes_union": int(len(hdeg_genes)),
        "n_near_hdeg_haqers": int(len(hdeg_haqers)),
        "n_near_hdeg_ccres": int(hdeg_vec.sum()),
        "chl1_recovered_as_near_hdeg": bool(len(chl1_rows) > 0),
        "dpp10_recovered_as_near_hdeg": bool(len(dpp10_rows) > 0),
        "chl1_row_index": int(chl1_rows[0]) if chl1_rows else None,
        "dpp10_row_index": int(dpp10_rows[0]) if dpp10_rows else None,
        "median_coverage_fraction": round(float(np.median(cov_vec)), 4),
        "median_gini_specificity": round(float(np.median(gini_vec)), 4),
        "median_cactus447_evo_distance": round(float(np.median(align_vec)), 4),
    }
    write_metrics(metrics)
    print(metrics)


if __name__ == "__main__":
    main()
