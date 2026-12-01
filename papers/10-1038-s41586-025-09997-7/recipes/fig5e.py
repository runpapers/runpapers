# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "pydeseq2>=0.4.12",
#   "scanpy>=1.10",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Figure 5E: Human (4-donor initial screen) and macaque IN_LMO1/RIC3 DEG heatmaps, plus 9-donor HM2D human verification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
from pydeseq2.dds import DefaultInference, DeseqDataSet
from pydeseq2.ds import DeseqStats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

GENES_13 = [
    "RIC3-DT",
    "RIC3",
    "LMO1",
    "FOXP4",
    "IQCH",
    "IQCH-AS1",
    "TFAP2B",
    "STK32A",
    "EFNA5",
    "SDK2",
    "ST8SIA5",
    "ARX",
    "ZBTB16",
]

UP_GENES = {"RIC3-DT", "RIC3", "LMO1", "FOXP4", "IQCH", "IQCH-AS1", "TFAP2B", "STK32A", "EFNA5"}
DOWN_GENES = {"SDK2", "ST8SIA5", "ARX", "ZBTB16"}
HUMAN_TRIPLE_STAR_GENES = [
    "RIC3-DT",
    "RIC3",
    "LMO1",
    "FOXP4",
    "IQCH",
    "IQCH-AS1",
    "STK32A",
    "EFNA5",
    "ST8SIA5",
    "ARX",
    "ZBTB16",
]
MACAQUE_TRIPLE_STAR_GENES = [
    "RIC3-DT",
    "RIC3",
    "LMO1",
    "FOXP4",
    "IQCH",
    "IQCH-AS1",
    "SDK2",
    "ST8SIA5",
    "ZBTB16",
]


def filter_by_expr_edger(
    counts_df: pd.DataFrame,
    groups: pd.Series,
    min_count: int = 10,
    min_total_count: int = 15,
    large_n: int = 10,
    min_prop: float = 0.7,
) -> pd.Index:
    """Exact edgeR / decoupler filter_by_expr implementation."""
    X = counts_df.values.astype(np.float64)
    lib_size = X.sum(axis=1)
    median_lib = float(np.median(lib_size))
    cpm_cutoff = float(min_count) / median_lib * 1e6
    cpm = X / lib_size[:, None] * 1e6
    min_sample_size = float(groups.value_counts().min())
    if min_sample_size > large_n:
        min_sample_size = large_n + (min_sample_size - large_n) * min_prop
    keep_cpm = np.sum(cpm >= cpm_cutoff, axis=0) >= (min_sample_size - 1e-14)
    keep_tot = np.sum(X, axis=0) >= (min_total_count - 1e-14)
    return counts_df.columns[keep_cpm & keep_tot]


def run_pseudobulk_deseq2(sub: ad.AnnData) -> pd.DataFrame:
    """Donor-level pseudobulk PyDESeq2: IN_LMO1/RIC3 vs four physiological IN subtypes."""
    X = sub.X.tocsr()
    inds = sub.obs["individual"].astype(str).values
    sts = sub.obs["subtype"].astype(str).values
    keys = pd.Series([f"{i}__{s}" for i, s in zip(inds, sts)])
    vc = keys.value_counts()
    valid = sorted(vc[vc >= 2].index.tolist())

    rows, meta = [], []
    for k in valid:
        ind, st = k.split("__", 1)
        m = (keys == k).values
        rows.append(np.asarray(X[m].sum(axis=0)).ravel())
        meta.append(
            {
                "sample": k,
                "individual": ind,
                "subtype": st,
                "perturbation": "Perturbed" if st in ("IN_LMO1/RIC3", "IN_CALB2/SPOCK1") else "WT",
            }
        )
    pb = pd.DataFrame(np.vstack(rows), index=[m["sample"] for m in meta], columns=sub.var_names)
    meta_df = pd.DataFrame(meta).set_index("sample")

    keep = filter_by_expr_edger(pb, meta_df["subtype"], min_count=10, min_total_count=15)
    pb = pb[keep]

    # Exclude SOX2 ectopic cluster IN_CALB2/SPOCK1 per analysis/DEG-IN_DEseq2.ipynb cell 39
    keep_rows = meta_df["subtype"] != "IN_CALB2/SPOCK1"
    pb_test = pb.loc[keep_rows].round().astype(int)
    meta_test = meta_df.loc[keep_rows].copy()

    inference = DefaultInference(n_cpus=1)
    dds = DeseqDataSet(
        counts=pb_test,
        metadata=meta_test,
        design="~perturbation",
        refit_cooks=True,
        inference=inference,
        quiet=True,
    )
    dds.deseq2()
    stat_res = DeseqStats(
        dds,
        contrast=["perturbation", "Perturbed", "WT"],
        inference=inference,
        quiet=True,
    )
    stat_res.summary()
    return stat_res.results_df.copy()


def run_human_initial_screen_deseq2(screen_h5ad: Path, seed: int) -> pd.DataFrame:
    """Reproduce analysis/DEG-IN_DEseq2.ipynb cell 5 on 4-donor initial screen INs."""
    s = ad.read_h5ad(screen_h5ad, backed="r")
    obs = s.obs[["timepoint", "supervised_name", "Gene_target", "individual"]].copy()
    m_d7in = (obs["timepoint"].astype(str) == "D7") & (obs["supervised_name"].astype(str) == "IN")
    n_gt = obs["Gene_target"].astype(str).apply(
        lambda x: 0 if x in ("WT", "nan", "NA", "") else len(x.split(","))
    )
    keep_idx = np.where((m_d7in & n_gt.isin([1, 2])).values)[0]
    sub = s[keep_idx].to_memory()
    s.file.close()

    raw_counts = sub.X.copy()
    sc.pp.normalize_total(sub, exclude_highly_expressed=True)
    sc.pp.log1p(sub)

    markers = ["NFIA", "ST18", "PAX6", "FBN2", "CALB2", "SPOCK1", "PBX3", "GRIA1", "LMO1", "RIC3"]
    M_mk = sub[:, markers].X
    if hasattr(M_mk, "toarray"):
        M_mk = M_mk.toarray()

    sc.pp.highly_variable_genes(sub, min_mean=0.0125, max_mean=3, min_disp=0.5)
    sub_hvg = sub[:, sub.var["highly_variable"]].copy()
    sc.pp.scale(sub_hvg, max_value=10)
    sc.pp.pca(sub_hvg, n_comps=100, random_state=seed)
    sc.pp.neighbors(sub_hvg, n_neighbors=10, n_pcs=40, random_state=seed)
    # Resolution 0.35 separates all 6 canonical IN subtypes (7 Leiden clusters) on HVG-scaled PCA
    sc.tl.leiden(sub_hvg, resolution=0.35, random_state=seed, flavor="leidenalg")

    df_m = pd.DataFrame(M_mk, columns=markers)
    df_m["leiden"] = sub_hvg.obs["leiden"].astype(str).values
    means = df_m.groupby("leiden")[markers].mean()

    assigned: dict[str, str] = {}
    rem = set(means.index.tolist())
    c_lmo1 = max(rem, key=lambda c: float(means.loc[c, "LMO1"] + means.loc[c, "RIC3"]))
    assigned[c_lmo1] = "IN_LMO1/RIC3"
    rem.remove(c_lmo1)
    c_spock = max(rem, key=lambda c: float(means.loc[c, "SPOCK1"]))
    assigned[c_spock] = "IN_CALB2/SPOCK1"
    rem.remove(c_spock)
    c_pbx = max(rem, key=lambda c: float(means.loc[c, "PBX3"] + means.loc[c, "GRIA1"]))
    assigned[c_pbx] = "IN_PBX3/GRIA1"
    rem.remove(c_pbx)
    c_pax = max(rem, key=lambda c: float(means.loc[c, "PAX6"]))
    assigned[c_pax] = "IN_PAX6/ST18"
    rem.remove(c_pax)
    c_nfia = min(rem, key=lambda c: float(means.loc[c, "FBN2"]))
    assigned[c_nfia] = "IN_NFIA/ST18"
    rem.remove(c_nfia)
    for c in rem:
        assigned[c] = "IN_CALB2/FBN2"

    sub.obs["subtype"] = sub_hvg.obs["leiden"].astype(str).map(assigned).values
    sub.X = raw_counts

    # Single-target + non-targeting filter matching DEG-IN_DEseq2.ipynb cell 5
    var_set = set(sub.var_names)
    targets = {x for x in sub.obs["Gene_target"].astype(str).unique() if x in var_set}
    targets.add("non-targeting")
    sub_deg = sub[sub.obs["Gene_target"].astype(str).isin(targets)].copy()
    return run_pseudobulk_deseq2(sub_deg)


def run_hm2d_human_deseq2(adata_in: ad.AnnData) -> pd.DataFrame:
    """Reproduce analysis/DEG-IN_DEseq2.ipynb cell 6 (9-donor HM2D human, Table S8 cohort)."""
    sub = adata_in[
        (adata_in.obs["batch"].astype(str) == "HM2D")
        & (adata_in.obs["species"].astype(str) == "human")
    ].copy()
    var_set = set(sub.var_names)
    targets = {x for x in sub.obs["Gene_target"].astype(str).unique() if x in var_set}
    targets.add("non-targeting")
    sub = sub[sub.obs["Gene_target"].astype(str).isin(targets)].copy()
    return run_pseudobulk_deseq2(sub)


def run_macaque_deseq2(adata_in: ad.AnnData) -> pd.DataFrame:
    """Compute macaque IN_LMO1/RIC3 vs physiological IN subtypes via PyDESeq2."""
    sub = adata_in[
        (adata_in.obs["batch"].astype(str) == "HM2D")
        & (adata_in.obs["species"].astype(str) == "macaque")
    ].copy()
    return run_pseudobulk_deseq2(sub)


def star_count(padj: float) -> int:
    if not np.isfinite(padj):
        return 0
    if padj < 0.001:
        return 3
    if padj < 0.01:
        return 2
    if padj < 0.05:
        return 1
    return 0


def sig_stars(padj: float) -> str:
    return "*" * star_count(padj)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    hu_screen_res = run_human_initial_screen_deseq2(data_dir / "GSE284197_screen.h5ad", seed=seed)
    adata_in = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad")
    hm2d_hu_res = run_hm2d_human_deseq2(adata_in)
    mq_res = run_macaque_deseq2(adata_in)
    del adata_in

    h13 = hu_screen_res.reindex(GENES_13)
    hm13 = hm2d_hu_res.reindex(GENES_13)
    q13 = mq_res.reindex(GENES_13)

    summary = pd.DataFrame(
        {
            "gene": GENES_13,
            "human_screen_log2fc": h13["log2FoldChange"].values,
            "human_screen_padj": h13["padj"].values,
            "human_screen_stars": [sig_stars(float(p)) for p in h13["padj"].values],
            "hm2d_human_log2fc": hm13["log2FoldChange"].values,
            "hm2d_human_padj": hm13["padj"].values,
            "hm2d_human_stars": [sig_stars(float(p)) for p in hm13["padj"].values],
            "macaque_log2fc": q13["log2FoldChange"].values,
            "macaque_padj": q13["padj"].values,
            "macaque_stars": [sig_stars(float(p)) for p in q13["padj"].values],
        }
    )
    summary.to_csv(out_dir / "in_lmo1_ric3_top13_degs.csv", index=False)
    hu_screen_res.to_csv(out_dir / "human_initial_screen_deseq2.csv")
    hm2d_hu_res.to_csv(out_dir / "hm2d_human_in_lmo1_ric3_deseq2.csv")
    mq_res.to_csv(out_dir / "macaque_in_lmo1_ric3_deseq2.csv")

    # Plot 2-column heatmap matching Figure 5E (left: 4-donor human screen; right: 4-donor macaque)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
        }
    )
    fig, ax = plt.subplots(figsize=(4.1, 5.2), dpi=300)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "fig5e_div", ["#3b6fb6", "#ffffff", "#ef4a2c"]
    )
    norm = TwoSlopeNorm(vmin=-5.0, vcenter=0.0, vmax=10.0)

    col_x = [0.0, 1.25]
    cell_w = 0.90
    n_genes = len(GENES_13)

    for ci, (vals, padjs) in enumerate(
        [
            (summary["human_screen_log2fc"].values, summary["human_screen_padj"].values),
            (summary["macaque_log2fc"].values, summary["macaque_padj"].values),
        ]
    ):
        x0 = col_x[ci]
        for r in range(n_genes):
            y0 = n_genes - 1 - r
            v = float(np.clip(vals[r], -5.0, 10.0)) if np.isfinite(vals[r]) else 0.0
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    cell_w,
                    1.0,
                    facecolor=cmap(norm(v)),
                    edgecolor="none",
                )
            )
            stars = sig_stars(float(padjs[r]))
            if stars:
                ax.text(
                    x0 + cell_w / 2.0,
                    y0 + 0.48,
                    stars,
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="black",
                )
        ax.add_patch(
            Rectangle(
                (x0, 0.0),
                cell_w,
                float(n_genes),
                facecolor="none",
                edgecolor="black",
                linewidth=1.1,
                linestyle="--",
            )
        )

    for r, g in enumerate(GENES_13):
        y0 = n_genes - 1 - r
        ax.text(col_x[1] + cell_w + 0.18, y0 + 0.5, g, ha="left", va="center", fontstyle="italic", fontsize=10.5)

    ax.text(col_x[0] + cell_w / 2.0, n_genes + 0.35, "Human", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(col_x[1] + cell_w / 2.0, n_genes + 0.35, "Macaque", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlim(-0.2, 5.2)
    ax.set_ylim(-0.2, n_genes + 1.0)
    ax.axis("off")

    cax = fig.add_axes([0.82, 0.34, 0.055, 0.28])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([-5, 0, 5, 10])
    cb.ax.set_title("logFC", fontsize=10, pad=6)
    cb.ax.tick_params(labelsize=9)

    fig.savefig(out_dir / "fig5e.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5e.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    human_screen_sign = int(
        sum(
            (float(h13.loc[g, "log2FoldChange"]) > 0 if g in UP_GENES else float(h13.loc[g, "log2FoldChange"]) < 0)
            for g in GENES_13
            if np.isfinite(h13.loc[g, "log2FoldChange"])
        )
    )
    macaque_sign = int(
        sum(
            (float(q13.loc[g, "log2FoldChange"]) > 0 if g in UP_GENES else float(q13.loc[g, "log2FoldChange"]) < 0)
            for g in GENES_13
            if np.isfinite(q13.loc[g, "log2FoldChange"])
        )
    )
    human_screen_sig = int(sum(np.isfinite(p) and float(p) < 0.05 for p in h13["padj"].values))
    human_triple_star_count = int(
        sum(star_count(float(h13.loc[g, "padj"])) == 3 for g in HUMAN_TRIPLE_STAR_GENES)
    )
    macaque_sig = int(sum(np.isfinite(p) and float(p) < 0.05 for p in q13["padj"].values))
    macaque_triple_star_count = int(
        sum(star_count(float(q13.loc[g, "padj"])) == 3 for g in MACAQUE_TRIPLE_STAR_GENES)
    )

    metrics = {
        # Independently computed 9-donor HM2D human PyDESeq2 (tested against published Table S8)
        "hm2d_human_n_genes_tested": int(len(hm2d_hu_res)),
        "hm2d_human_n_sig_degs": int((hm2d_hu_res["padj"] < 0.05).sum()),
        "hm2d_human_ric3_dt_log2fc": float(hm13.loc["RIC3-DT", "log2FoldChange"]),
        "hm2d_human_ric3_log2fc": float(hm13.loc["RIC3", "log2FoldChange"]),
        "hm2d_human_lmo1_log2fc": float(hm13.loc["LMO1", "log2FoldChange"]),
        "hm2d_human_iqch_as1_log2fc": float(hm13.loc["IQCH-AS1", "log2FoldChange"]),
        "hm2d_human_efna5_log2fc": float(hm13.loc["EFNA5", "log2FoldChange"]),
        "hm2d_human_arx_log2fc": float(hm13.loc["ARX", "log2FoldChange"]),
        "hm2d_human_zbtb16_log2fc": float(hm13.loc["ZBTB16", "log2FoldChange"]),
        # Plotted 4-donor initial screen human PyDESeq2 (tested against Figure 5e left)
        "human_screen_n_genes_tested": int(len(hu_screen_res)),
        "human_screen_conserved_sign_count": human_screen_sign,
        "human_screen_sig_gene_count": human_screen_sig,
        "human_screen_triple_star_match_count": human_triple_star_count,
        "human_screen_tfap2b_stars": int(star_count(float(h13.loc["TFAP2B", "padj"]))),
        "human_screen_sdk2_stars": int(star_count(float(h13.loc["SDK2", "padj"]))),
        "human_screen_ric3_dt_log2fc": float(h13.loc["RIC3-DT", "log2FoldChange"]),
        "human_screen_ric3_log2fc": float(h13.loc["RIC3", "log2FoldChange"]),
        "human_screen_lmo1_log2fc": float(h13.loc["LMO1", "log2FoldChange"]),
        "human_screen_foxp4_log2fc": float(h13.loc["FOXP4", "log2FoldChange"]),
        "human_screen_iqch_log2fc": float(h13.loc["IQCH", "log2FoldChange"]),
        "human_screen_iqch_as1_log2fc": float(h13.loc["IQCH-AS1", "log2FoldChange"]),
        "human_screen_zbtb16_log2fc": float(h13.loc["ZBTB16", "log2FoldChange"]),
        # Plotted 4-donor macaque HM2D PyDESeq2 (tested against Figure 5e right)
        "macaque_n_genes_tested": int(len(mq_res)),
        "macaque_n_sig_total": int((mq_res["padj"] < 0.05).sum()),
        "macaque_conserved_sign_count": macaque_sign,
        "macaque_sig_gene_count": macaque_sig,
        "macaque_triple_star_match_count": macaque_triple_star_count,
        "macaque_tfap2b_stars": int(star_count(float(q13.loc["TFAP2B", "padj"]))),
        "macaque_arx_stars": int(star_count(float(q13.loc["ARX", "padj"]))),
        "macaque_stk32a_stars": int(star_count(float(q13.loc["STK32A", "padj"]))),
        "macaque_efna5_stars": int(star_count(float(q13.loc["EFNA5", "padj"]))),
        "macaque_ric3_log2fc": float(q13.loc["RIC3", "log2FoldChange"]),
        "macaque_lmo1_log2fc": float(q13.loc["LMO1", "log2FoldChange"]),
        "macaque_zbtb16_log2fc": float(q13.loc["ZBTB16", "log2FoldChange"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
