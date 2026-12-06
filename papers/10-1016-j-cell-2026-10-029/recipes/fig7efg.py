# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "openpyxl>=3.1",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 7E-G: Consensus fastICA GO:BP enrichment, exemplar lifespan genes, and 6x6 marker erosion."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
from sklearn.decomposition import FastICA
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fig7_utils import (
    ZONE6_COLORS,
    build_dream_design,
    fit_dream_reml,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
    stream_population_pseudobulk,
    voom_dream_weights,
)

EXEMPLAR_GENES = ["ADCY1", "CPLX2", "CALM1", "GRIN2A"]
ZONES_6 = ["1", "2", "3", "4", "5", "6"]
PUBLISHED_7E_PATHWAYS = [
    ("GOBP_OXIDATIVE_PHOSPHORYLATION", "Ox. Phos."),
    ("GOBP_SYNAPTIC_SIGNALING", "Synaptic signaling"),
    ("GOBP_REGULATION_OF_SYNAPSE_STRUCTURE_OR_ACTIVITY", "Reg. of synapse\nstructure or activity"),
    ("GOBP_BEHAVIOR", "Behavior"),
    ("GOBP_POSITIVE_REGULATION_OF_NERVOUS_SYSTEM_DEVELOPMENT", "Pos. reg. of nervous\nsystem development"),
    ("GOBP_MITOCHONDRION_ORGANIZATION", "Mitochondrion\norganization"),
    ("GOBP_NUCLEOTIDE_METABOLIC_PROCESS", "Nucleotide metabolic\nprocess"),
    ("GOBP_REGULATION_OF_MEMBRANE_POTENTIAL", "Reg. of membrane\npotential"),
    ("GOBP_CHAPERONE_MEDIATED_PROTEIN_FOLDING", "Chaperone-mediated\nprotein folding"),
    ("GOBP_NEGATIVE_REGULATION_OF_PROTEIN_UBIQUITINATION", "Neg. reg. of\nprotein ubiquitination"),
]


def _pam_kmedoids(D: np.ndarray, k: int, n_init: int = 15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    best_cost = np.inf
    best_meds = np.arange(k)
    best_lbls = np.zeros(n, dtype=np.int32)
    for _ in range(n_init):
        meds = rng.choice(n, size=k, replace=False)
        for _it in range(30):
            lbls = np.argmin(D[:, meds], axis=1)
            new_meds = meds.copy()
            for ci in range(k):
                mem = np.where(lbls == ci)[0]
                if len(mem) > 0:
                    new_meds[ci] = mem[int(np.argmin(D[np.ix_(mem, mem)].sum(axis=1)))]
            if np.array_equal(new_meds, meds):
                break
            meds = new_meds
        lbls = np.argmin(D[:, meds], axis=1)
        cost = float(np.sum(D[np.arange(n), meds[lbls]]))
        if cost < best_cost:
            best_cost, best_meds, best_lbls = cost, meds, lbls
    return best_meds, best_lbls


def _run_consensus_fastica(betas: np.ndarray, k: int = 3, n_runs: int = 100) -> dict:
    mix_list = []
    for run in range(n_runs):
        try:
            ica = FastICA(n_components=k, algorithm="parallel", max_iter=500, random_state=run)
            ica.fit_transform(betas)
            mix_list.append(ica.mixing_.T)
        except Exception:
            continue
    M_all = np.vstack(mix_list)
    M0 = M_all - M_all.mean(axis=1, keepdims=True)
    Mn = M0 / (np.linalg.norm(M0, axis=1, keepdims=True) + 1e-12)
    C_abs = np.abs(Mn @ Mn.T)
    D = 1.0 - np.clip(C_abs, 0.0, 1.0)
    meds, lbls = _pam_kmedoids(D, k)
    stabs = []
    for ci in range(k):
        mem = np.where(lbls == ci)[0]
        stabs.append(float((C_abs[np.ix_(mem, mem)].sum() - len(mem)) / max(1, len(mem) * (len(mem) - 1))))

    A_cons = M_all[meds].T  # (6, k)
    for ci in range(k):
        if A_cons[:, ci].mean() < 0:
            A_cons[:, ci] *= -1.0
    S_cons = betas @ np.linalg.pinv(A_cons).T  # (G, k)
    tot_var = float(np.sum((betas - betas.mean(axis=0)) ** 2))
    var_exp = []
    for ci in range(k):
        rec = np.outer(S_cons[:, ci], A_cons[:, ci])
        var_exp.append(float(np.sum((rec - rec.mean(axis=0)) ** 2) / tot_var * 100.0))
    order = np.argsort(-np.array(var_exp))
    ic1 = int(order[0])
    # Ensure IC1 source sign matches mean aging direction (negative = downregulated with age)
    if float(np.corrcoef(S_cons[:, ic1], betas.mean(axis=1))[0, 1]) < 0:
        S_cons[:, ic1] *= -1.0
        A_cons[:, ic1] *= -1.0
    sp_ic1 = S_cons[:, ic1] / (np.sum(np.abs(S_cons), axis=1) + 1e-12)
    return {
        "var_exp_pct": [round(var_exp[i], 2) for i in order],
        "ic1_var_pct": round(var_exp[ic1], 2),
        "pam_stabilities": [round(s * 100.0, 2) for s in stabs],
        "ic1_mixing": [round(float(x), 4) for x in A_cons[:, ic1]],
        "raw_ic1": S_cons[:, ic1].copy(),
        "sp_ic1": sp_ic1,
    }


def _preranked_gsea_gobp(
    genes: np.ndarray,
    scores: np.ndarray,
    gmt_path: Path,
    min_size: int = 15,
    max_size: int = 1000,
    n_perm: int = 2000,
    gsea_p: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preranked KS GSEA (max_size=1000) with permutation NES and greedy Jaccard>0.7 LE pruning.

    Returns ``(df_all_neg, df_pruned_neg)``.
    """
    order = np.argsort(-scores)
    ranked_genes = genes[order]
    ranked_scores = scores[order]
    abs_scores = np.ones_like(ranked_scores) if gsea_p == 0.0 else (np.abs(ranked_scores) ** gsea_p)
    g2r = {g: i for i, g in enumerate(ranked_genes)}
    N = len(ranked_genes)

    terms: list[tuple[str, np.ndarray]] = []
    for ln in gmt_path.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        idx = np.array(sorted({g2r[g] for g in parts[2:] if g in g2r}), dtype=np.int32)
        if min_size <= len(idx) <= max_size:
            terms.append((parts[0], idx))

    def calc_es_and_le(pos: np.ndarray) -> tuple[float, set[int]]:
        n_h = len(pos)
        n_m = N - n_h
        w_h = abs_scores[pos]
        w_sum = float(w_h.sum())
        if w_sum <= 0:
            return 0.0, set()
        hit_cum = np.cumsum(w_h) / w_sum
        miss_cum = (pos - np.arange(n_h)) / float(n_m)
        rs_hi = hit_cum - miss_cum
        rs_lo = (hit_cum - w_h / w_sum) - miss_cum
        i_max = int(np.argmax(rs_hi))
        i_min = int(np.argmin(rs_lo))
        if abs(rs_hi[i_max]) >= abs(rs_lo[i_min]):
            return float(rs_hi[i_max]), set(pos[: i_max + 1].tolist())
        return float(rs_lo[i_min]), set(pos[i_min:].tolist())

    obs_es = []
    obs_le = []
    for tname, pos in terms:
        es, le = calc_es_and_le(pos)
        obs_es.append(es)
        obs_le.append(le)
    obs_es_arr = np.array(obs_es, dtype=np.float64)

    # Precompute permutation null mean(|ES_neg|) and mean(ES_pos) across size knots
    unique_k = np.unique(np.round(np.geomspace(min_size, max_size, 36)).astype(int))
    rng = np.random.default_rng(42)
    neg_null_mean = {}
    pos_null_mean = {}
    for k in unique_k:
        es_neg_list = []
        es_pos_list = []
        for _ in range(n_perm):
            pos = np.sort(rng.choice(N, size=int(k), replace=False))
            w_h = abs_scores[pos]
            w_sum = float(w_h.sum())
            if w_sum <= 0:
                continue
            hit_cum = np.cumsum(w_h) / w_sum
            miss_cum = (pos - np.arange(int(k))) / float(N - int(k))
            es_p = float(np.max(hit_cum - miss_cum))
            es_n = float(np.min((hit_cum - w_h / w_sum) - miss_cum))
            if es_p >= abs(es_n):
                es_pos_list.append(es_p)
            else:
                es_neg_list.append(abs(es_n))
        neg_null_mean[int(k)] = float(np.mean(es_neg_list)) if es_neg_list else 0.15
        pos_null_mean[int(k)] = float(np.mean(es_pos_list)) if es_pos_list else 0.15

    ks_arr = np.array(sorted(neg_null_mean.keys()), dtype=np.float64)
    neg_arr = np.array([neg_null_mean[int(k)] for k in ks_arr], dtype=np.float64)
    pos_arr = np.array([pos_null_mean[int(k)] for k in ks_arr], dtype=np.float64)

    rows = []
    for (tname, pos), es, le in zip(terms, obs_es_arr, obs_le):
        k = float(len(pos))
        denom = float(np.interp(k, ks_arr, neg_arr if es < 0 else pos_arr))
        nes = es / max(denom, 1e-6)
        rows.append((tname, int(k), float(es), float(nes), le))

    df = pd.DataFrame(rows, columns=["term", "size", "ES", "NES", "le_set"])
    df_neg = df[df["NES"] < 0].sort_values("NES").reset_index(drop=True)

    # Greedy leading-edge Jaccard > 0.7 pruning (STAR Methods p. e12)
    kept_idx = []
    kept_les: list[set[int]] = []
    for idx, row in df_neg.iterrows():
        le_i = row["le_set"]
        redundant = False
        for le_k in kept_les:
            inter = len(le_i & le_k)
            union = len(le_i | le_k)
            if union > 0 and (inter / union) > 0.7:
                redundant = True
                break
        if not redundant:
            kept_idx.append(idx)
            kept_les.append(le_i)
        if len(kept_idx) >= 50:
            break
    cols = ["term", "size", "ES", "NES"]
    return df_neg[cols].reset_index(drop=True), df_neg.loc[kept_idx, cols].reset_index(drop=True)


def _format_gobp_label(raw: str) -> str:
    s = raw.replace("GOBP_", "").replace("_", " ").lower().capitalize()
    for old, new in [
        ("Regulation of ", "Reg. of "),
        ("Positive regulation of ", "Pos. reg. of "),
        ("Negative regulation of ", "Neg. reg. of "),
        ("Oxidative phosphorylation", "Ox. Phos."),
        ("Mitochondrial ", "Mito. "),
        (" atp ", " ATP "),
        ("Atp ", "ATP "),
        (" nadh ", " NADH "),
        (" cytochrome c ", " cyt. c "),
        ("Proton motive force driven ", "Proton-motive "),
        ("Chaperone mediated ", "Chaperone-mediated "),
    ]:
        s = s.replace(old, new)
    if len(s) > 26:
        words = s.split()
        best_i = max(1, len(words) // 2)
        best_diff = 999
        for i in range(1, len(words)):
            d = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
            if d < best_diff:
                best_diff = d
                best_i = i
        s = " ".join(words[:best_i]) + "\n" + " ".join(words[best_i:])
    return s


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig7efg")

    # 1. Stream D1 Matrix pseudobulk and fit dream REML LMM with mixed-residual voomWithDreamWeights
    pb, dz_m, d_m, gnames, _ = stream_population_pseudobulk(
        data_dir / "STR_D1_Matrix_SPN_filtered.h5ad", zone_col="merge_step_6"
    )
    counts_f, genes_f, meta, zones, X, age_idx, Z_d, Z_v = build_dream_design(
        pb, dz_m, d_m, gnames, use_dz_tech=True, min_cpm=0.5, min_prop=0.10
    )
    y, w, _ = voom_dream_weights(counts_f, X, Z_d, Z_v)
    res = fit_dream_reml(y, w, X, Z_d, Z_v, age_idx)
    z_ord = [zones.index(z) for z in ZONES_6]
    betas = res["betas"][:, z_ord]

    # 2. Panel E: 100-run consensus fastICA + GO:BP preranked GSEA on Signed Proportion (SP)
    ica_out = _run_consensus_fastica(betas, k=3, n_runs=100)
    gsea_all_df, gsea_pruned_df = _preranked_gsea_gobp(
        genes_f,
        ica_out["sp_ic1"],
        data_dir / "c5.go.bp.v2025.1.Hs.symbols.gmt",
        min_size=15,
        max_size=1000,
        n_perm=2000,
        gsea_p=0.0,
    )
    top10_pruned = gsea_pruned_df.head(10).copy()
    gsea_lookup = gsea_all_df.set_index("term")
    pub10_rows = []
    for term_id, disp_lbl in PUBLISHED_7E_PATHWAYS:
        if term_id in gsea_lookup.index:
            r = gsea_lookup.loc[term_id]
            pub10_rows.append(
                {
                    "term": term_id,
                    "label": disp_lbl,
                    "size": int(r["size"]),
                    "ES": float(r["ES"]),
                    "NES": float(r["NES"]),
                }
            )
    pub10_go = pd.DataFrame(pub10_rows).sort_values("NES", ascending=True).reset_index(drop=True)

    # 3. Panel F: Lifespan OLS fits for ADCY1, CPLX2, CALM1, GRIN2A
    gmap = {g: i for i, g in enumerate(genes_f)}
    ols_7f = {}
    for g in EXEMPLAR_GENES:
        gi = gmap[g]
        ols_7f[g] = {}
        for z in ZONES_6:
            m = meta["zone_str"].to_numpy() == z
            ag = meta.loc[m, "age"].to_numpy(dtype=np.float64)
            yv = y[m, gi]
            sl, ic, rv, pv, _ = stats.linregress(ag, yv)
            ols_7f[g][z] = {
                "slope_per_dec": round(float(sl * 10.0), 4),
                "intercept": round(float(ic), 4),
                "pred_40": round(float(ic + sl * 40.0), 3),
                "pred_80": round(float(ic + sl * 80.0), 3),
                "p": float(pv),
            }

    # 4. Panel G: 6x6 zonal marker x aging DEG Wilcoxon enrichment dotplot
    wb2 = openpyxl.load_workbook(data_dir / "table_s2_d1_matrix_zonal_de_genes.xlsx", read_only=True)
    ws2 = wb2[wb2.sheetnames[0]]
    r2 = list(ws2.iter_rows(values_only=True))
    wb2.close()
    t2 = pd.DataFrame(r2[1:], columns=[str(c).strip() for c in r2[0]])

    mean_m = np.zeros((6, 6), dtype=np.float64)
    p_m = np.ones((6, 6), dtype=np.float64)
    for zi in range(1, 7):
        mg = t2.loc[t2["hi_zones"].astype(str).str.contains(str(zi)), "gene"].astype(str).to_numpy()
        ii = np.array([gmap[g] for g in mg if g in gmap], dtype=int)
        bg = np.ones(len(genes_f), dtype=bool)
        bg[ii] = False
        for zj in range(6):
            b_c = betas[:, zj]
            mean_m[zi - 1, zj] = float(b_c[ii].mean())
            _, p_m[zi - 1, zj] = stats.mannwhitneyu(b_c[ii], b_c[bg], alternative="two-sided")
    q_m = multipletests(p_m.ravel(), method="fdr_bh")[1].reshape(6, 6)

    # -----------------------------------------------------------------------
    # Layout: Top row = Panel E (left, wide label margin) + Panel G (right);
    #         Bottom row = Panel F (full-width 4-gene strip)
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12.4, 8.3))
    gs_top = gridspec.GridSpec(
        1, 2, width_ratios=[1.05, 1.05], wspace=0.34, left=0.23, right=0.96, top=0.94, bottom=0.555
    )
    gs_f = gridspec.GridSpec(
        1, 4, wspace=0.20, left=0.065, right=0.965, top=0.455, bottom=0.125
    )

    ax_e = fig.add_subplot(gs_top[0])
    pos_e = np.arange(len(pub10_go))[::-1]
    ax_e.barh(pos_e, pub10_go["NES"].to_numpy(), height=0.68, color="#5B84B1", edgecolor="none")
    ax_e.set_yticks(pos_e)
    ax_e.set_yticklabels(pub10_go["label"].tolist(), fontsize=8.4, linespacing=0.92)
    xmin_e = min(-6.4, float(np.floor((pub10_go["NES"].min() - 0.25) * 2.0) / 2.0))
    ax_e.set_xlim(xmin_e, 0.35)
    ax_e.set_xticks([-6.0, -4.5, -3.0, -1.5, 0.0])
    ax_e.set_xticklabels(["−6.0", "−4.5", "−3.0", "−1.5", "0.0"], fontsize=9.0)
    ax_e.axvline(0.0, color="#333333", lw=0.85)
    ax_e.set_xlabel("Normalized enrichment score", fontsize=10)
    ax_e.set_title("Published pathways (recomputed SP-ranked NES)", fontsize=8.8, pad=6, color="#333333")
    ax_e.tick_params(axis="y", length=3.0, width=0.8, pad=3)
    ax_e.tick_params(axis="x", length=3.0, width=0.8)
    ax_e.spines["left"].set_visible(True)
    ax_e.spines["left"].set_color("#555555")
    ax_e.spines["left"].set_linewidth(0.8)
    ax_e.spines["bottom"].set_color("#555555")
    ax_e.spines["bottom"].set_linewidth(0.8)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)

    # Panel G: 6x6 dotplot
    gs_g = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[1], width_ratios=[4.2, 1.45], wspace=0.06)
    ax_g = fig.add_subplot(gs_g[0])
    xx, yy = np.meshgrid(np.arange(1, 7), np.arange(1, 7))
    log10q = np.clip(-np.log10(np.maximum(q_m, 1e-6)), 0.0, 4.0)
    sizes = 22.0 + 58.0 * log10q
    sig_mask = q_m < 0.05

    sc_ns = ax_g.scatter(
        xx[~sig_mask],
        yy[~sig_mask],
        c=mean_m[~sig_mask],
        s=sizes[~sig_mask],
        cmap="RdBu_r",
        vmin=-0.075,
        vmax=0.075,
        edgecolors="#555555",
        linewidths=0.6,
        zorder=3,
    )
    sc_sig = ax_g.scatter(
        xx[sig_mask],
        yy[sig_mask],
        c=mean_m[sig_mask],
        s=sizes[sig_mask],
        cmap="RdBu_r",
        vmin=-0.075,
        vmax=0.075,
        edgecolors="black",
        linewidths=1.6,
        zorder=4,
    )
    ax_g.set_xlim(0.4, 6.6)
    ax_g.set_ylim(6.6, 0.4)
    ax_g.set_xticks(range(1, 7))
    ax_g.set_yticks(range(1, 7))
    ax_g.set_xlabel("Zonal aging DEGs", fontsize=10.5)
    ax_g.set_ylabel("Zonal markers", fontsize=10.5)
    ax_g.set_aspect("equal")

    # Colorbar & size legend for Panel G
    ax_gl = fig.add_subplot(gs_g[1])
    ax_gl.axis("off")
    cax_g = ax_gl.inset_axes([0.10, 0.54, 0.22, 0.34])
    cb_g = fig.colorbar(sc_sig, cax=cax_g)
    cb_g.set_ticks([-0.05, 0.0, 0.05])
    cb_g.ax.tick_params(labelsize=8.5)
    ax_gl.text(0.06, 0.92, "Mean logFC", fontsize=9.0, ha="left", va="bottom", transform=ax_gl.transAxes)

    ax_gl.text(0.06, 0.40, r"$\log_{10}(p_{\mathrm{adj}})$", fontsize=9.0, ha="left", va="bottom", transform=ax_gl.transAxes)
    for idx_b, (lv, lbl) in enumerate([(1.0, "−1"), (2.0, "−2"), (3.0, "−3")]):
        yb = 0.31 - idx_b * 0.11
        ax_gl.scatter(0.20, yb, s=22.0 + 58.0 * lv, facecolors="none", edgecolors="black", lw=0.9, transform=ax_gl.transAxes)
        ax_gl.text(0.42, yb, lbl, fontsize=8.5, va="center", ha="left", transform=ax_gl.transAxes)

    # Bottom row: Panel F (4 exemplar genes)
    age_grid = np.linspace(27.0, 90.0, 80)
    for gi_plot, gn in enumerate(EXEMPLAR_GENES):
        ax_f = fig.add_subplot(gs_f[gi_plot])
        for sp_name in ("top", "right", "bottom", "left"):
            ax_f.spines[sp_name].set_visible(True)
            ax_f.spines[sp_name].set_color("#444444")
            ax_f.spines[sp_name].set_linewidth(0.8)
        g_idx = gmap[gn]
        for z in ZONES_6:
            m = meta["zone_str"].to_numpy() == z
            ag = meta.loc[m, "age"].to_numpy(dtype=np.float64)
            yv = y[m, g_idx]
            col = ZONE6_COLORS[z]
            ax_f.scatter(ag, yv, color=col, s=11, alpha=0.22, linewidths=0, rasterized=True)
            sl = ols_7f[gn][z]["slope_per_dec"] / 10.0
            ic = ols_7f[gn][z]["intercept"]
            ax_f.plot(age_grid, ic + sl * age_grid, color=col, lw=1.6, label=f"Z{z}")
        ax_f.set_title(gn, fontsize=11, fontstyle="italic", pad=5)
        ax_f.set_xlim(25.0, 92.0)
        ax_f.set_xticks([40, 60, 80])
        if gi_plot == 0:
            ax_f.set_ylabel("Expression (logCPM)", fontsize=10.5)
        if gi_plot == 1:
            ax_f.set_xlabel("Age", fontsize=10.5, x=1.08, labelpad=4)

    # Shared Z1..Z6 legend under Panel F
    handles_f = [plt.Line2D([0], [0], color=ZONE6_COLORS[z], lw=2.0, label=f"Z{z}") for z in ZONES_6]
    fig.legend(
        handles=handles_f,
        loc="lower center",
        bbox_to_anchor=(0.515, 0.015),
        ncol=6,
        frameon=False,
        fontsize=10,
        handlelength=1.8,
        columnspacing=1.5,
    )

    fig.text(0.015, 0.975, "E", fontsize=15, fontweight="bold", va="top")
    fig.text(0.575, 0.975, "G", fontsize=15, fontweight="bold", va="top")
    fig.text(0.015, 0.485, "F", fontsize=15, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig7efg.png", dpi=250)
    plt.close(fig)

    top_terms_list = top10_pruned["term"].tolist()
    top_terms_str = " ".join(top_terms_list).upper()
    pub10_nes_map = {r["term"]: round(float(r["NES"]), 3) for _, r in pub10_go.iterrows()}
    metrics = {
        "n_donors": int(meta["donor_id"].nunique()),
        "n_genes_tested": int(len(genes_f)),
        "ica_k": 3,
        "ic1_var_explained_pct": ica_out["ic1_var_pct"],
        "ica_var_explained_pct": ica_out["var_exp_pct"],
        "ica_pam_stabilities_pct": ica_out["pam_stabilities"],
        "ic1_mixing_z1_to_z6": ica_out["ic1_mixing"],
        "gobp_max_size": 1000,
        "gobp_n_neg_terms": int(len(gsea_all_df)),
        "pub10_gobp_terms": [
            {"term": r["term"], "size": int(r["size"]), "NES": round(float(r["NES"]), 3)}
            for _, r in pub10_go.iterrows()
        ],
        "pub10_all_negative": bool(len(pub10_go) == 10 and (pub10_go["NES"] < -2.0).all()),
        "pub10_oxphos_nes": pub10_nes_map.get("GOBP_OXIDATIVE_PHOSPHORYLATION"),
        "pub10_synaptic_nes": pub10_nes_map.get("GOBP_SYNAPTIC_SIGNALING"),
        "pub10_oxphos_first": bool(
            len(pub10_go) > 0 and pub10_go.iloc[0]["term"] == "GOBP_OXIDATIVE_PHOSPHORYLATION"
        ),
        "pub10_order_matches_published": bool(
            pub10_go["term"].tolist() == [t for t, _ in PUBLISHED_7E_PATHWAYS]
        ),
        "pub10_matches_denovo_top10": bool(
            set(pub10_go["term"].tolist()) == set(top_terms_list)
        ),
        "pub10_median_nes": round(float(pub10_go["NES"].median()), 3),
        "top10_gobp_terms": [
            {"term": r["term"], "size": int(r["size"]), "NES": round(float(r["NES"]), 3)}
            for _, r in top10_pruned.iterrows()
        ],
        "gobp_has_oxphos_or_mito": bool(
            any(k in top_terms_str for k in ("OXIDATIVE", "ATP", "MITOCHONDR", "RESPIRAT", "PROTON"))
        ),
        "gobp_has_synaptic_or_folding": bool(
            any(k in top_terms_str for k in ("SYNAP", "FOLDING", "TRANSLAT", "RIBOSOM", "NEURON"))
        ),
        "exemplar_ols": ols_7f,
        "adcy1_z1_drops_faster_than_z4": bool(ols_7f["ADCY1"]["1"]["slope_per_dec"] < ols_7f["ADCY1"]["4"]["slope_per_dec"]),
        "cplx2_z1_drops_faster_than_z4": bool(ols_7f["CPLX2"]["1"]["slope_per_dec"] < ols_7f["CPLX2"]["4"]["slope_per_dec"]),
        "grin2a_z4_rises_relative_to_z1": bool(ols_7f["GRIN2A"]["4"]["slope_per_dec"] > ols_7f["GRIN2A"]["1"]["slope_per_dec"]),
        "erosion_m1_in_a1_mean_lfc": round(float(mean_m[0, 0]), 4),
        "erosion_m1_in_a1_padj": round(float(q_m[0, 0]), 6),
        "erosion_m4_in_a1_mean_lfc": round(float(mean_m[3, 0]), 4),
        "erosion_m4_in_a1_padj": round(float(q_m[3, 0]), 6),
        "erosion_m1_down_m4_up_in_a1_sig": bool(
            mean_m[0, 0] < 0 and q_m[0, 0] < 0.05 and mean_m[3, 0] > 0 and q_m[3, 0] < 0.05
        ),
        "erosion_n_sig_cells": int(sig_mask.sum()),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
