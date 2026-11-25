# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "anndata>=0.11", "scanpy>=1.10", "pydeseq2>=0.4.12", "statsmodels>=0.14", "scikit-posthocs>=0.9", "matplotlib>=3.8"]
# ///
"""Figure 2G: evolutionary divergence across three striatal SPN axes (Dorsal-Ventral, Striosome-Matrix,
and D1-D2) compared against the 5,000 most highly variable genes (HVG) across the five dorsal SPN Groups.

Computes everything from scratch from the open ABC Atlas raw & log2 expression matrices following
STAR Methods p.29:
  1. D1-D2 and Striosome-Matrix DEGs via per-species Wilcoxon rank-sum tests (Bonferroni p < 0.01,
     |LFC| > 1.0 for D1-D2 and |LFC| > 1.5 for Striosome-Matrix; also records both thresholds).
  2. Dorsal-Ventral CNR1-correlated genes using memento-style binomial/Poisson shot-noise-corrected
     correlation on raw UMI counts (q = 0.07, mean >= 0.07, |r_mom| > 0.3 in any species) evaluated
     within each of the 5 dorsal SPN Groups (up to 10,000 nuclei per species-Group).
  3. 5,000 most highly variable genes ranked by variance of Group-mean expression across the 5 dorsal
     SPN Groups pooled across species (STAR Methods p.29), filtered to >20% expression in >=1 Group.
  4. Per-Group cross-species PyDESeq2 |log2FC| across Human, Macaque, and Marmoset donor pseudobulks
     within each of the 5 dorsal SPN Groups, LOWESS-adjusted for expression level (log2 DESeq2 baseMean),
     with Kruskal-Wallis and Bonferroni-adjusted Dunn's post-hoc tests."""
import gc
import os

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scikit_posthocs as sp_ph
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from bg_atlas import (
    SPECIES,
    data_dir,
    group_order,
    load_cells,
    load_pseudobulk_log2,
    out_dir,
    write_metrics,
)

DORSAL_5 = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
    "STR D2 SMYD2-HTR7 SPN",
]
CLASSICAL_DORSAL = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D2 Striosome SPN",
]
CLASSICAL_ALL = CLASSICAL_DORSAL + ["STRv D1 SPN", "STRv D2 SPN"]
PAIRS = [("Human", "Macaque"), ("Human", "Marmoset"), ("Macaque", "Marmoset")]

seed = int(os.environ.get("RP_SEED", "0"))
rng = np.random.default_rng(seed)

pb = load_pseudobulk_log2()
var_names = pb["var_names"]
sp_group_mean = pb["sp_group_mean"]
sp_group_pct = pb["sp_group_pct"]
n_genes = len(var_names)

cells, _ = load_cells()
_, grp_colors = group_order()
grp_colors = dict(grp_colors)
grp_colors["STR D2 SMYD2-HTR7 SPN"] = "#54278f"

# 1. Identify D1-D2 and Striosome-Matrix DEGs from Cross-Species-log2.h5ad (contiguous streaming)
adata_log2 = ad.read_h5ad(data_dir() / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad", backed="r")
meta_idx = cells.set_index("cell_label").reindex(adata_log2.obs_names)
species_arr = meta_idx["species_genus"].astype(str).values
group_arr = meta_idx["Group"].astype(str).values
donor_arr = meta_idx["donor_label"].astype(str).values

# Pre-select up to 10,000 nuclei per species x classical SPN Group for Wilcoxon DE
deg_sel_mask = np.zeros(len(species_arr), dtype=bool)
for sp_name in SPECIES:
    for grp in CLASSICAL_ALL:
        idx = np.where((species_arr == sp_name) & (group_arr == grp))[0]
        if len(idx) > 10000:
            idx = rng.choice(idx, size=10000, replace=False)
        deg_sel_mask[idx] = True

deg_blocks = []
for s0 in range(0, len(species_arr), 60000):
    s1 = min(s0 + 60000, len(species_arr))
    lm = deg_sel_mask[s0:s1]
    if not lm.any():
        continue
    Xs = adata_log2.X[s0:s1]
    Xs = Xs.tocsr() if sp.issparse(Xs) else sp.csr_matrix(Xs)
    deg_blocks.append(Xs[lm].astype(np.float32))
adata_log2.file.close()
X_deg_all = sp.vstack(deg_blocks, format="csr")
del deg_blocks
deg_idx_all = np.where(deg_sel_mask)[0]
deg_sp_all = species_arr[deg_idx_all]
deg_grp_all = group_arr[deg_idx_all]

deg_sets = {
    "D1_vs_D2_LFC1": set(),
    "D1_vs_D2_LFC1.5": set(),
    "Strio_vs_Mat_LFC1": set(),
    "Strio_vs_Mat_LFC1.5": set(),
}
for sp_name in SPECIES:
    sm = deg_sp_all == sp_name
    obs_sp = pd.DataFrame({"Group": deg_grp_all[sm]}, index=[f"c{i}" for i in range(int(sm.sum()))])
    sub_ad = ad.AnnData(X=X_deg_all[sm], obs=obs_sp, var=pd.DataFrame(index=var_names))

    sub_ad.obs["pathway"] = np.where(sub_ad.obs["Group"].str.contains("D1"), "D1", "D2")
    sc.tl.rank_genes_groups(sub_ad, groupby="pathway", method="wilcoxon", corr_method="benjamini-hochberg")
    df_d12 = sc.get.rank_genes_groups_df(sub_ad, group="D1")
    df_d12["p_bonf"] = np.minimum(df_d12["pvals"] * n_genes, 1.0)
    deg_sets["D1_vs_D2_LFC1"].update(df_d12.loc[(df_d12["p_bonf"] < 0.01) & (df_d12["logfoldchanges"].abs() > 1.0), "names"])
    deg_sets["D1_vs_D2_LFC1.5"].update(df_d12.loc[(df_d12["p_bonf"] < 0.01) & (df_d12["logfoldchanges"].abs() > 1.5), "names"])

    dors = sub_ad[sub_ad.obs["Group"].isin(CLASSICAL_DORSAL)].copy()
    dors.obs["comp"] = np.where(dors.obs["Group"].str.contains("Striosome"), "Striosome", "Matrix")
    sc.tl.rank_genes_groups(dors, groupby="comp", method="wilcoxon", corr_method="benjamini-hochberg")
    df_sm = sc.get.rank_genes_groups_df(dors, group="Striosome")
    df_sm["p_bonf"] = np.minimum(df_sm["pvals"] * n_genes, 1.0)
    deg_sets["Strio_vs_Mat_LFC1"].update(df_sm.loc[(df_sm["p_bonf"] < 0.01) & (df_sm["logfoldchanges"].abs() > 1.0), "names"])
    deg_sets["Strio_vs_Mat_LFC1.5"].update(df_sm.loc[(df_sm["p_bonf"] < 0.01) & (df_sm["logfoldchanges"].abs() > 1.5), "names"])
    del sub_ad, dors
del X_deg_all
gc.collect()

# Genes expressed in >20% of cells in at least one dorsal SPN Group (averaged across species)
spn_pct_avg = sum(sp_group_pct[s].loc[DORSAL_5] for s in SPECIES) / 3.0
expressed_20pct = set(var_names[(spn_pct_avg.max(axis=0) > 0.20).values])

# 5,000 most highly variable genes ranked by variance of Group-mean expression across dorsal SPN Groups
# pooled across species (STAR Methods p.29), then filtered to >20% expression.
pooled_d5_means = pd.concat([sp_group_mean[s].loc[DORSAL_5] for s in SPECIES], axis=0)
hvg_5000 = set(pooled_d5_means.var(axis=0).nlargest(5000).index) & expressed_20pct

# 2. Single contiguous streaming pass over Cross-Species-raw.h5ad for:
#    (a) Donor-by-Group raw pseudobulks for all 5 dorsal SPN Groups (for PyDESeq2)
#    (b) Subsampled nuclei (up to 10,000 per species x dorsal SPN Group) for memento-style CNR1 correlation
adata_raw = ad.read_h5ad(data_dir() / "HMBA-10xMultiome-BG-Cross-Species-raw.h5ad", backed="r")
dors_mask_all = np.isin(group_arr, DORSAL_5)
mom_sel_mask = np.zeros(len(species_arr), dtype=bool)
for sp_name in SPECIES:
    for grp in DORSAL_5:
        idx = np.where((species_arr == sp_name) & (group_arr == grp))[0]
        if len(idx) > 10000:
            idx = rng.choice(idx, size=10000, replace=False)
        mom_sel_mask[idx] = True

dors_keys = pd.Series(species_arr[dors_mask_all]) + "||" + pd.Series(donor_arr[dors_mask_all]) + "||" + pd.Series(group_arr[dors_mask_all])
rcodes_dors, runiq = pd.factorize(dors_keys)
n_r = len(runiq)
rcodes_full = np.full(len(species_arr), -1, dtype=np.int32)
rcodes_full[dors_mask_all] = rcodes_dors

raw_pb = np.zeros((n_r, n_genes), dtype=np.int64)
mom_blocks = []
for s0 in range(0, len(species_arr), 60000):
    s1 = min(s0 + 60000, len(species_arr))
    dm = dors_mask_all[s0:s1]
    if not dm.any():
        continue
    Xr = adata_raw.X[s0:s1]
    Xr = Xr.tocsr() if sp.issparse(Xr) else sp.csr_matrix(Xr)
    c_sub = rcodes_full[s0:s1][dm]
    Xr_d = Xr[dm]
    M = sp.csr_matrix((np.ones(len(c_sub), dtype=np.float64), (c_sub, np.arange(len(c_sub)))), shape=(n_r, len(c_sub)))
    raw_pb += np.rint((M @ Xr_d).toarray()).astype(np.int64)
    mm = mom_sel_mask[s0:s1]
    if mm.any():
        mom_blocks.append(Xr[mm])
adata_raw.file.close()

X_mom_all = sp.vstack(mom_blocks, format="csr")
del mom_blocks
mom_idx_all = np.where(mom_sel_mask)[0]
mom_sp_all = species_arr[mom_idx_all]
mom_grp_all = group_arr[mom_idx_all]

# Method-of-moments (memento-style, q = 0.07 capture rate) CNR1 correlation within each species x dorsal SPN Group
cnr1_idx = int(np.where(var_names == "CNR1")[0][0])
q_cap = 0.07
dv_memento = set()
dv_raw_pearson = set()

for sp_name in SPECIES:
    for grp in DORSAL_5:
        sm = (mom_sp_all == sp_name) & (mom_grp_all == grp)
        if int(sm.sum()) < 200:
            continue
        Xr = X_mom_all[sm]
        lib = np.asarray(Xr.sum(axis=1)).ravel().astype(np.float64)
        keep_c = lib > 500.0
        if int(keep_c.sum()) < 200:
            continue
        Xr = Xr[keep_c]
        lib = lib[keep_c]
        n_c = len(lib)
        raw_mean = np.asarray(Xr.mean(axis=0)).ravel()
        scale = float(lib.mean())
        inv = 1.0 / lib
        Xn = sp.diags(scale * inv) @ Xr
        mean_g = np.asarray(Xn.mean(axis=0)).ravel()
        Xn_sq = Xn.copy()
        Xn_sq.data = Xn_sq.data ** 2
        var_obs = np.maximum(np.asarray(Xn_sq.mean(axis=0)).ravel() - mean_g ** 2, 0.0)
        shot = (1.0 - q_cap) * float(np.mean(scale * inv))
        var_true = var_obs - mean_g * shot
        y = Xn[:, cnr1_idx].toarray().ravel().astype(np.float64)
        cov_y = np.asarray(Xn.T @ y).ravel() / n_c - mean_g * mean_g[cnr1_idx]
        v_cnr1 = var_true[cnr1_idx]
        valid_g = (var_true > 0.02 * var_obs) & (var_true > 1e-6) & (raw_mean >= 0.07) & (v_cnr1 > 1e-6)
        r_mom = np.zeros(n_genes, dtype=np.float64)
        r_mom[valid_g] = np.clip(cov_y[valid_g] / np.sqrt(var_true[valid_g] * v_cnr1), -1.0, 1.0)
        dv_memento.update(var_names[valid_g & (np.abs(r_mom) > 0.3)])

        # Unadjusted raw-rate Pearson control
        v_obs_cnr1 = var_obs[cnr1_idx]
        valid_obs = (var_obs > 1e-6) & (v_obs_cnr1 > 1e-6) & (raw_mean >= 0.07)
        r_obs = np.zeros(n_genes, dtype=np.float64)
        r_obs[valid_obs] = np.clip(cov_y[valid_obs] / np.sqrt(var_obs[valid_obs] * v_obs_cnr1), -1.0, 1.0)
        dv_raw_pearson.update(var_names[valid_obs & (np.abs(r_obs) > 0.3)])
        del Xr, Xn, Xn_sq
del X_mom_all
gc.collect()

raw_meta = pd.DataFrame([u.split("||") for u in runiq], columns=["Species", "Donor", "Group"])
raw_meta["n_cells"] = np.bincount(rcodes_dors, minlength=n_r)
keep_pb = raw_meta["n_cells"] >= 20
raw_pb = raw_pb[keep_pb]
raw_meta = raw_meta.loc[keep_pb].reset_index(drop=True)

# 3. PyDESeq2 within each of the 5 dorsal SPN Groups across the 3 species pairs
per_group_lfc = {}
per_group_basemean = {}
for grp in DORSAL_5:
    gm = (raw_meta["Group"] == grp).values
    cnt_df = pd.DataFrame(raw_pb[gm], columns=var_names)
    meta_g = raw_meta.loc[gm, ["Species", "Donor"]].copy()
    meta_g.index = [f"s{i}" for i in range(len(meta_g))]
    cnt_df.index = meta_g.index
    gene_keep = cnt_df.sum(axis=0) >= 10
    cnt_sub = cnt_df.loc[:, gene_keep]
    dds = DeseqDataSet(counts=cnt_sub, metadata=meta_g, design="~Species", n_cpus=8, quiet=True)
    dds.deseq2()
    pair_lfcs = []
    bm = None
    for s1, s2 in PAIRS:
        st = DeseqStats(dds, contrast=["Species", s1, s2], n_cpus=8, quiet=True)
        st.summary()
        pair_lfcs.append(st.results_df["log2FoldChange"].abs().reindex(var_names))
        if bm is None:
            bm = st.results_df["baseMean"].reindex(var_names)
    per_group_lfc[grp] = pd.concat(pair_lfcs, axis=1).mean(axis=1, skipna=True)
    per_group_basemean[grp] = bm

# 4. LOWESS expression-level-adjusted residual |log2FC| per dorsal SPN Group (against log2(DESeq2 baseMean + 1))
gene_sets = {
    "5000 HVG": hvg_5000,
    "Dorsal-Ventral": dv_memento & expressed_20pct,
    "Striosome-Matrix": deg_sets["Strio_vs_Mat_LFC1.5"] & expressed_20pct,
    "D1-D2": deg_sets["D1_vs_D2_LFC1"] & expressed_20pct,
}

rows_long = []
for grp in DORSAL_5:
    grp_expr = np.log2(per_group_basemean[grp].fillna(0.0) + 1.0)
    grp_lfc = per_group_lfc[grp]
    union_g = sorted(set().union(*gene_sets.values()))
    valid_u = [g for g in union_g if pd.notna(grp_lfc.get(g, np.nan))]
    x_e = np.array([float(grp_expr[g]) for g in valid_u])
    y_l = np.array([float(grp_lfc[g]) for g in valid_u])
    lw = lowess(y_l, x_e, frac=0.3, return_sorted=False)
    resid_map = dict(zip(valid_u, y_l - lw))
    for set_name, gset in gene_sets.items():
        for g in sorted(gset):
            if g in resid_map:
                rows_long.append({
                    "Group": grp,
                    "set": set_name,
                    "gene": g,
                    "log2_baseMean": round(float(grp_expr[g]), 4),
                    "abs_lfc": round(float(grp_lfc[g]), 4),
                    "resid_lfc": round(float(resid_map[g]), 4),
                })

df_long = pd.DataFrame(rows_long)
df_long.to_csv(out_dir() / "fig2g_spn_axes_residuals.csv", index=False)

# Gene-level median across the 5 dorsal SPN Groups + pooled across all gene x Group observations
df_gene = df_long.groupby(["set", "gene"], as_index=False)["resid_lfc"].mean()
set_order = ["5000 HVG", "Dorsal-Ventral", "Striosome-Matrix", "D1-D2"]
kw_stat, kw_p = stats.kruskal(*[df_gene.loc[df_gene["set"] == s, "resid_lfc"].values for s in set_order])
dunn = sp_ph.posthoc_dunn(df_gene, val_col="resid_lfc", group_col="set", p_adjust="bonferroni")
kw_stat_all, kw_p_all = stats.kruskal(*[df_long.loc[df_long["set"] == s, "resid_lfc"].values for s in set_order])
dunn_all = sp_ph.posthoc_dunn(df_long, val_col="resid_lfc", group_col="set", p_adjust="bonferroni")

meds = {s: round(float(df_gene.loc[df_gene["set"] == s, "resid_lfc"].median()), 4) for s in set_order}
p_dv_hvg = float(dunn.loc["Dorsal-Ventral", "5000 HVG"])
p_sm_hvg = float(dunn.loc["Striosome-Matrix", "5000 HVG"])
p_d12_hvg = float(dunn.loc["D1-D2", "5000 HVG"])

# Sensitivity check: unadjusted raw-rate Pearson CNR1 genes
raw_dv_set = dv_raw_pearson & expressed_20pct
raw_dv_vals = df_gene.loc[df_gene["gene"].isin(raw_dv_set), "resid_lfc"]
raw_dv_med = round(float(raw_dv_vals.median()), 4) if len(raw_dv_vals) > 0 else None

m = {
    "n_genes_5000_hvg": int(len(gene_sets["5000 HVG"])),
    "n_genes_dv_memento": int(len(gene_sets["Dorsal-Ventral"])),
    "n_genes_dv_raw_pearson": int(len(raw_dv_set)),
    "n_genes_strio_mat_lfc15": int(len(deg_sets["Strio_vs_Mat_LFC1.5"] & expressed_20pct)),
    "n_genes_strio_mat_lfc10": int(len(deg_sets["Strio_vs_Mat_LFC1"] & expressed_20pct)),
    "n_genes_d1_d2_lfc10": int(len(deg_sets["D1_vs_D2_LFC1"] & expressed_20pct)),
    "n_genes_d1_d2_lfc15": int(len(deg_sets["D1_vs_D2_LFC1.5"] & expressed_20pct)),
    "median_resid_hvg": meds["5000 HVG"],
    "median_resid_dv": meds["Dorsal-Ventral"],
    "median_resid_dv_raw_pearson": raw_dv_med,
    "median_resid_strio_mat": meds["Striosome-Matrix"],
    "median_resid_d1_d2": meds["D1-D2"],
    "kruskal_p_gene_level": float(kw_p),
    "kruskal_p_all_dorsal_groups": float(kw_p_all),
    "dunn_p_strio_mat_vs_hvg": p_sm_hvg,
    "dunn_p_d1_d2_vs_hvg": p_d12_hvg,
    "dunn_p_dv_vs_hvg": p_dv_hvg,
    "dunn_p_dv_vs_hvg_all_groups": float(dunn_all.loc["Dorsal-Ventral", "5000 HVG"]),
    "strio_mat_and_d1_d2_more_diverged_than_hvg": bool(
        meds["Striosome-Matrix"] > meds["5000 HVG"]
        and meds["D1-D2"] > meds["5000 HVG"]
        and p_sm_hvg < 0.01
        and p_d12_hvg < 0.01
    ),
    "dv_less_diverged_than_strio_mat_and_d1_d2": bool(
        meds["Dorsal-Ventral"] < meds["Striosome-Matrix"]
        and meds["Dorsal-Ventral"] < meds["D1-D2"]
    ),
    "dv_less_diverged_than_hvg": bool(meds["Dorsal-Ventral"] < meds["5000 HVG"] and p_dv_hvg < 0.01),
}

# 5. Plot matching published Figure 2G: 5 dorsal SPN Group colored boxes per axis category (15th/50th/85th)
fig, ax = plt.subplots(figsize=(8.4, 4.4))
n_g = len(DORSAL_5)
box_w = 0.145
offsets = (np.arange(n_g) - (n_g - 1) / 2.0) * (box_w + 0.008)

for ci, set_name in enumerate(set_order):
    for gi, grp in enumerate(DORSAL_5):
        vals = df_long.loc[(df_long["set"] == set_name) & (df_long["Group"] == grp), "resid_lfc"].values
        if len(vals) == 0:
            continue
        q15, q25, q50, q75, q85 = np.percentile(vals, [15, 25, 50, 75, 85])
        x = ci + offsets[gi]
        ax.add_patch(
            mpatches.Rectangle((x - box_w / 2.0, q25), box_w, q75 - q25,
                               facecolor=grp_colors[grp], edgecolor="#222222", lw=0.75, zorder=3)
        )
        ax.plot([x - box_w / 2.0, x + box_w / 2.0], [q50, q50], color="#111111", lw=1.1, zorder=4)
        ax.plot([x, x], [q15, q25], color="#222222", lw=0.75, zorder=2)
        ax.plot([x, x], [q75, q85], color="#222222", lw=0.75, zorder=2)
        ax.plot([x - box_w * 0.3, x + box_w * 0.3], [q15, q15], color="#222222", lw=0.75, zorder=2)
        ax.plot([x - box_w * 0.3, x + box_w * 0.3], [q85, q85], color="#222222", lw=0.75, zorder=2)

ax.axhline(0.0, color="#222222", lw=0.8, zorder=1)


def _stars(p):
    if p < 1e-4:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


for yb, target_x, pval in [
    (1.22, 1, p_dv_hvg),
    (1.39, 2, p_sm_hvg),
    (1.56, 3, p_d12_hvg),
]:
    ax.plot([0, target_x], [yb, yb], color="#222222", lw=0.85)
    ax.text((0 + target_x) / 2.0, yb + 0.015, _stars(pval), ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax.set_xticks(range(len(set_order)))
ax.set_xticklabels([
    f"5000 HVG\n(n={m['n_genes_5000_hvg']})",
    f"Dorsal-Ventral\n(n={m['n_genes_dv_memento']})",
    f"Striosome-Matrix\n(n={m['n_genes_strio_mat_lfc15']})",
    f"D1-D2\n(n={m['n_genes_d1_d2_lfc10']})",
], fontsize=8.8)
ax.set_ylabel("mean |LFC| (LOWESS residual)", fontsize=9.5)
ax.set_ylim(-1.05, 1.80)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

handles = [mpatches.Patch(facecolor=grp_colors[g], edgecolor="#222222", lw=0.5, label=g.replace(" SPN", "")) for g in DORSAL_5]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=7.8)
ax.set_title(
    f"Figure 2G: SPN axis evolutionary divergence across 5 dorsal SPN Groups (KW p = {kw_p:.2e})",
    fontsize=9.8,
    fontweight="bold",
    pad=8,
)
fig.tight_layout()
fig.savefig(out_dir() / "fig2g.png", dpi=180, bbox_inches="tight")
write_metrics(m)
print(m)
