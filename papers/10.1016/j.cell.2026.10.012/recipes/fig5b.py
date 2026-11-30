# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "scikit-learn>=1.5", "umap-learn>=0.5.6", "scanpy>=1.10", "anndata>=0.10",
#   "pyfaidx>=0.8", "pyBigWig>=0.3.22", "logomaker>=0.8", "torch>=2.3",
#   "keras>=3.5", "crested>=1.4",
# ]
# ///
"""Figure 5B: UMAP of DeepHumanBG latent embeddings (global_average_pooling1d) for the top 100
most specific cCREs per human Group (59 Groups, continuous bigWig coverage normalized per
crested.pp.normalize_peaks(top_k_percent=0.03), method='proportion', Nonneuron excluded), paired
with 5 central-300-bp Integrated Gradients sequence-logo tracks, strictly verified (exact
uniform-background DP PWM p < 1e-3 and positive IG) basal ganglia TF motif boxes, non-overlapping
dense-core KDE contours, and 5 UMAP-to-IG dashed leader lines."""
from __future__ import annotations

import gc
import os

os.environ["KERAS_BACKEND"] = "torch"

import anndata as ad
import crested
import keras
import logomaker
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from matplotlib.patches import ConnectionPatch
from scipy.stats import gaussian_kde
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

torch.backends.cudnn.enabled = False

from bg_epig import (
    calc_gini_2d,
    calibrate_deephumanbg_channels,
    canon_group,
    data_dir,
    integrated_gradients,
    load_deephumanbg,
    load_group_metadata,
    one_hot_batch,
    open_hg38_fasta,
    out_dir,
    parse_jaspar_meme,
    rp_seed,
    scan_sequence_pwm,
    write_metrics,
)
from bg_epig_bw import extract_species_crested_matrix

d = data_dir()
out = out_dir()
seed = rp_seed()
group_colors, group_to_class, group_to_subclass, _ = load_group_metadata()

# Build Group -> Neighborhood mapping from ABC taxonomy membership table
mem_df = pd.read_csv(d / "cluster_to_cluster_annotation_membership.csv")
piv_tax = mem_df.pivot_table(
    index="cluster_alias",
    columns="cluster_annotation_term_set_name",
    values="cluster_annotation_term_name",
    aggfunc="first",
).dropna(subset=["Group"])
group_to_nbh = dict(zip(piv_tax["Group"], piv_tax["Neighborhood"]))

# 1. Load canonical human consensus peaks (chr1-22, X, Y: 1,360,262 peaks)
valid_chrs = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
raw_bed = pd.read_csv(
    d / "atac_human_consensus_peaks.bed",
    sep="\t",
    header=None,
    usecols=[0, 1, 2],
    names=["chrom", "start", "end"],
)
peaks_df = raw_bed[raw_bed["chrom"].isin(valid_chrs)].reset_index(drop=True)
peaks_df["peak_id"] = (
    peaks_df["chrom"] + ":" + peaks_df["start"].astype(str) + "-" + peaks_df["end"].astype(str)
)

# 2. Extract continuous CREsted-normalized 59-Group bigWig coverage (dropping SN GATA3-PVALB GABA)
bw_groups, norm_X_pub, _ = extract_species_crested_matrix(
    "human",
    peaks_df,
    d,
    drop_groups={"SN GATA3-PVALB GABA"},
    max_workers=min(16, os.cpu_count() or 4),
)

# 3. Load DeepHumanBG (12.keras) and calibrate all 59 output heads
model, device = load_deephumanbg()
model.trainable = False
win = int(model.input_shape[1])
half = win // 2
fasta = open_hg38_fasta()

peaks_bin = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
peaks_bin.columns = [canon_group(c) for c in peaks_bin.columns]
idx_to_group, group_to_idx = calibrate_deephumanbg_channels(
    model, fasta, peaks_df=peaks_bin, seed=seed
)
del peaks_bin
gc.collect()

pd.DataFrame({"channel_idx": range(len(idx_to_group)), "Group": idx_to_group}).to_csv(
    out / "deephumanbg_59channels_calibrated.csv", index=False
)

# Align normalized ATAC matrix to calibrated model channel order
bw_g2i = {g: i for i, g in enumerate(bw_groups)}
norm_X_ch = np.column_stack([norm_X_pub[:, bw_g2i[g]] for g in idx_to_group]).astype(np.float32)

# 4. Select top_k=100 per Group with CREsted method='proportion' -> 5,900 peaks
adata_5b = ad.AnnData(
    X=norm_X_ch.T,
    obs=pd.DataFrame(index=idx_to_group),
    var=peaks_df.set_index("peak_id"),
)
crested.pp.sort_and_filter_regions_on_specificity(adata_5b, top_k=100, method="proportion")

chrom_lens = {ch: len(fasta[ch]) for ch in valid_chrs}
peak_id_to_row = {pid: i for i, pid in enumerate(peaks_df["peak_id"].values)}
chrs_arr = peaks_df["chrom"].values
mids_arr = ((peaks_df["start"].values + peaks_df["end"].values) // 2).astype(np.int64)


def fetch_2114(indices: np.ndarray) -> list[str]:
    seqs = []
    for idx in indices:
        ch = str(chrs_arr[idx])
        s0 = int(mids_arr[idx] - half)
        e0 = s0 + win
        clen = chrom_lens[ch]
        if s0 < 0 or e0 > clen:
            sq = ("N" * max(0, -s0)) + str(fasta[ch][max(0, s0) : min(clen, e0)]).upper() + ("N" * max(0, e0 - clen))
        else:
            sq = str(fasta[ch][s0:e0]).upper()
        seqs.append(sq)
    return seqs


sel_rows = np.array([peak_id_to_row[pid] for pid in adata_5b.var_names], dtype=np.int64)
oh_sel = one_hot_batch(fetch_2114(sel_rows))

# 5. Extract global_average_pooling1d embeddings (512D) and 59-Group predictions on GPU (no VRAM leak)
gap_layer = [l.name for l in model.layers if "global_average_pooling" in l.name][0]
emb_model = keras.Model(inputs=model.input, outputs=model.get_layer(gap_layer).output)
emb_model.trainable = False

N_sel = len(oh_sel)
embs_all = np.empty((N_sel, int(emb_model.output_shape[-1])), dtype=np.float32)
preds_all = np.empty((N_sel, len(idx_to_group)), dtype=np.float32)
with torch.no_grad():
    for b0 in range(0, N_sel, 128):
        b1 = min(b0 + 128, N_sel)
        xb = torch.from_numpy(oh_sel[b0:b1]).to(device)
        embs_all[b0:b1] = emb_model(xb, training=False).detach().cpu().numpy()
        preds_all[b0:b1] = model(xb, training=False).detach().cpu().numpy()
        del xb
torch.cuda.empty_cache()

gini_all = calc_gini_2d(preds_all)
pred_grp = [idx_to_group[i] for i in np.argmax(preds_all, axis=1)]
gt_grp = list(adata_5b.var["Class name"].values)

emb_ad = ad.AnnData(
    X=preds_all,
    obs=pd.DataFrame(
        {
            "peak_id": list(adata_5b.var_names),
            "celltype": gt_grp,
            "celltype_prediction": pred_grp,
            "celltype_prediction_gini": gini_all,
            "proportion_score": adata_5b.var["proportion_score"].values,
            "neighborhood": [group_to_nbh.get(g, "Unknown") for g in gt_grp],
            "neighborhood_pred": [group_to_nbh.get(g, "Unknown") for g in pred_grp],
            "subclass": [group_to_subclass.get(g, "Other") for g in gt_grp],
            "class": [group_to_class.get(g, "Other") for g in gt_grp],
        }
    ),
    var=pd.DataFrame(index=idx_to_group),
    obsm={"X_embedding": embs_all},
)
emb_ad.obs_names_make_unique()

# Exclude Nonneuron peaks (ground-truth OR predicted Neighborhood == 'Nonneuron') matching top500_embedding_UMAP.py
plot_ad = emb_ad[
    ~((emb_ad.obs["neighborhood"] == "Nonneuron") | (emb_ad.obs["neighborhood_pred"] == "Nonneuron"))
].copy()
sc.pp.neighbors(plot_ad, use_rep="X_embedding", n_neighbors=15)
sc.tl.umap(plot_ad, min_dist=0.3, random_state=42)

u5b = plot_ad.obsm["X_umap"].copy()
# Reflect vertical axis (UMAP axes are sign-invariant) so LGE fan runs SMYD2 (top) -> OT ICj (bottom)
# matching published Figure 5B and allowing non-crossing leader lines to the 5 right-side IG boxes
plot_x = u5b[:, 0]
plot_y = -u5b[:, 1]
plot_ad.obs["umap1"] = plot_x
plot_ad.obs["umap2"] = plot_y
plot_ad.obs.to_csv(out / "fig5b_embeddings_umap.csv", index=False)

# 6. Quantitative metrics (5-fold kNN & RF accuracy + D1/D2 compartment embedding similarity)
embs_p = plot_ad.obsm["X_embedding"]
preds_p = plot_ad.X
knn_grp_all = float(cross_val_score(KNeighborsClassifier(n_neighbors=15), embs_p, plot_ad.obs["celltype"], cv=5).mean())
knn_sub_all = float(cross_val_score(KNeighborsClassifier(n_neighbors=15), embs_p, plot_ad.obs["subclass"], cv=5).mean())
knn_cls_all = float(cross_val_score(KNeighborsClassifier(n_neighbors=15), embs_p, plot_ad.obs["class"], cv=5).mean())
spec_mask = ((plot_ad.obs["proportion_score"] > 0.12) & (plot_ad.obs["celltype_prediction_gini"] > 0.4)).values
knn_sub_spec = float(
    cross_val_score(KNeighborsClassifier(n_neighbors=15), embs_p[spec_mask], plot_ad.obs["subclass"].values[spec_mask], cv=5).mean()
)
rf_sub = float(
    cross_val_score(RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1), preds_p, plot_ad.obs["subclass"], cv=5).mean()
)


def mean_emb(grp_name: str) -> np.ndarray:
    m = (plot_ad.obs["celltype"] == grp_name).values
    v = embs_p[m].mean(axis=0)
    return v / max(float(np.linalg.norm(v)), 1e-8)


cos_d1m_d2m = float(np.dot(mean_emb("STRd D1 Matrix SPN"), mean_emb("STRd D2 Matrix SPN")))
cos_d1s_d2s = float(np.dot(mean_emb("STRd D1 Striosome SPN"), mean_emb("STRd D2 Striosome SPN")))
cos_vd1_vd2 = float(np.dot(mean_emb("STRv D1 SPN"), mean_emb("STRv D2 SPN")))
cos_d1m_d1s = float(np.dot(mean_emb("STRd D1 Matrix SPN"), mean_emb("STRd D1 Striosome SPN")))
cos_d1m_vd1 = float(np.dot(mean_emb("STRd D1 Matrix SPN"), mean_emb("STRv D1 SPN")))
d1_d2_within_gt_across = (
    (cos_d1m_d2m > cos_d1m_d1s) and (cos_d1m_d2m > cos_d1m_vd1) and (cos_vd1_vd2 > cos_d1m_vd1)
)

# 7. Exact uniform-background PWM p-value calibration + verified IG motif detection
pwms = parse_jaspar_meme(d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")


def build_pwm_dp(pwm: np.ndarray, res: int = 200):
    """Exact uniform-[0.25]*4 PWM scorer returning `scan_pvalues(oh300) -> (logodds_f64, exact_p_f64)`.

    - For motif widths w <= 10 (4^w <= 1,048,576): enumerates all 4^w k-mers in float64 on the
      unrounded PWM so site scores and survival p-values are mathematically exact (zero rounding).
    - For w > 10: builds an integer-rounded matrix M = round(pwm * res), runs exact integer DP
      on M, and scores every candidate window using that exact same integer matrix M so the
      site score and null distribution share the identical discrete scale.
    """
    pwm64 = np.asarray(pwm, dtype=np.float64)
    w = pwm64.shape[1]
    if w <= 10:
        scores = np.array([0.0], dtype=np.float64)
        for j in range(w):
            scores = (scores[:, None] + pwm64[:, j][None, :]).ravel()
        scores.sort()
        n_total = float(scores.size)

        def scan_pvalues(oh_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            oh64 = np.asarray(oh_win, dtype=np.float64)
            sc_f64 = scan_sequence_pwm(oh64, pwm64)
            idx = np.searchsorted(scores, sc_f64 - 1e-12, side="left")
            pvals = (n_total - idx) / n_total
            return sc_f64, pvals

        return scan_pvalues

    M = np.round(pwm64 * res).astype(np.int64)
    M_f64 = M.astype(np.float64)
    dist: dict[int, float] = {0: 1.0}
    for j in range(w):
        nd: dict[int, float] = {}
        for sc, pr in dist.items():
            for b in range(4):
                k = sc + int(M[b, j])
                nd[k] = nd.get(k, 0.0) + pr * 0.25
        dist = nd
    ks = np.array(sorted(dist.keys()), dtype=np.int64)
    probs = np.array([dist[int(k)] for k in ks], dtype=np.float64)
    sf_asc = np.cumsum(probs[::-1])[::-1]

    def scan_pvalues(oh_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        oh64 = np.asarray(oh_win, dtype=np.float64)
        sc_f64 = scan_sequence_pwm(oh64, pwm64)
        sc_int = np.round(scan_sequence_pwm(oh64, M_f64)).astype(np.int64)
        idx = np.searchsorted(ks, sc_int, side="left")
        pvals = np.where(idx < ks.size, sf_asc[np.minimum(idx, ks.size - 1)], 0.0)
        return sc_f64, pvals

    return scan_pvalues


# Basal ganglia lineage TF panel (JASPAR2024 CORE vertebrates) — boxes are drawn ONLY when
# an actual DNA match passes exact uniform-background p < 1e-3 AND strong positive IG.
POU_KEY = "POU3F1" if "POU3F1" in pwms else "POU2F2"
BG_TF_PANEL = [
    ("NFIB", "NFIB", "#b7dbb0"),
    ("LHX8", "LHX8", "#cde7d8"),
    ("NKX2-1", "NKX2-1", "#c5d9ec"),
    ("DLX6", "DLX6", "#f9d6a6"),
    ("POU", POU_KEY, "#d6c4dc"),
    ("SMAD3", "SMAD3", "#b6c5e5"),
    ("MEIS1", "MEIS1", "#d5c6bc"),
    ("SOX2", "SOX2", "#f6b2c6"),
    ("SOX", "SOX4", "#f6b2c6"),
    ("ISL1", "ISL1", "#b2b0d8"),
    ("EGR1", "EGR1", "#e6d8a8"),
    ("MEF2D", "MEF2D", "#d8c8b0"),
    ("ZIC3", "ZIC3", "#cbe2cf"),
]
BG_TF_PANEL = [(lbl, jk, col) for lbl, jk, col in BG_TF_PANEL if jk in pwms]
MOTIF_BOX_COLOR = {lbl: col for lbl, _, col in BG_TF_PANEL}
PWM_DP = {jk: build_pwm_dp(pwms[jk]) for _, jk, _ in BG_TF_PANEL}

SHOWCASE_GROUPS = [
    ("STR-BF TAC3-PLPP4-LHX8 GABA", "#4dbbd5"),
    ("STR D2 SMYD2-HTR7 SPN", "#54278f"),
    ("STR D1D2 eSPN", "#9467bd"),
    ("STRv D1 NUDAP eSPN", "#e377c2"),
    ("OT ICj Granule", "#ff7f0e"),
]

PVAL_MAX = 1e-3
MIN_LOGODDS = 5.0
MIN_IG_FRAC = 0.045
MIN_IG_ENRICH = 2.0
MAX_BOXES_PER_TRACK = 4

showcase_tracks = []
all_motif_box_rows = []
obs_df = plot_ad.obs.reset_index(drop=True)

for sg, frame_hex in SHOWCASE_GROUPS:
    # Deterministic top celltype_prediction_gini own-predicted peak per Group
    sub_own = obs_df[(obs_df["celltype"] == sg) & (obs_df["celltype_prediction"] == sg)]
    sub_use = sub_own if len(sub_own) > 0 else obs_df[obs_df["celltype"] == sg]
    top_row = sub_use.sort_values("celltype_prediction_gini", ascending=False).iloc[0]
    pk = str(top_row["peak_id"])
    sq = fetch_2114(np.array([peak_id_to_row[pk]]))[0]
    oh_1 = one_hot_batch([sq])[0]
    ig_full = integrated_gradients(model, oh_1, group_to_idx[sg], device, steps=40)
    c0, c1 = half - 150, half + 150
    ig300 = ig_full[c0:c1]
    oh300 = oh_1[c0:c1]
    seq300 = sq[c0:c1]
    ig300_pos = np.maximum(ig300.sum(axis=1), 0.0)
    tot_pos_ig = float(ig300_pos.sum())
    mean_pos_ig = tot_pos_ig / 300.0

    # Scan central 300 bp across BG TF panel and retain ONLY verified (p < 1e-3 AND positive IG) sites
    candidates = []
    for lbl, jk, _ in BG_TF_PANEL:
        pwm = pwms[jk]
        w = pwm.shape[1]
        scan_pvalues = PWM_DP[jk]
        sc_arr, pval_arr = scan_pvalues(oh300)
        for p_idx in np.where((pval_arr < PVAL_MAX) & (sc_arr >= MIN_LOGODDS))[0]:
            sc_val = float(sc_arr[p_idx])
            pval = float(pval_arr[p_idx])
            if sc_val < MIN_LOGODDS or pval >= PVAL_MAX:
                continue
            ig_w = float(ig300_pos[p_idx : p_idx + w].sum())
            ig_frac = ig_w / max(tot_pos_ig, 1e-8)
            ig_enrich = (ig_w / w) / max(mean_pos_ig, 1e-8)
            if ig_w <= 0.0 or ig_frac < MIN_IG_FRAC or ig_enrich < MIN_IG_ENRICH:
                continue
            rank_score = (ig_w / w) * float(-np.log10(max(pval, 1e-12)))
            candidates.append(
                {
                    "group": sg,
                    "peak_id": pk,
                    "motif_label": lbl,
                    "jaspar_motif": jk,
                    "start_300bp": int(p_idx),
                    "end_300bp": int(p_idx + w),
                    "width_bp": int(w),
                    "dna_seq": seq300[p_idx : p_idx + w],
                    "pwm_logodds": round(sc_val, 4),
                    "exact_pvalue": pval,
                    "pos_ig_sum": round(ig_w, 4),
                    "pos_ig_frac": round(ig_frac, 4),
                    "ig_enrichment_vs_bg": round(ig_enrich, 3),
                    "_rank_score": rank_score,
                }
            )

    # Greedily keep highest width-normalized IG * (-log10 p) non-overlapping verified motif instances
    candidates.sort(key=lambda r: (-r["_rank_score"], r["exact_pvalue"]))
    selected_boxes = []
    for cand in candidates:
        ps, pe = cand["start_300bp"], cand["end_300bp"]
        if all(pe + 1 <= b["start_300bp"] or ps >= b["end_300bp"] + 1 for b in selected_boxes):
            cand_clean = {k: v for k, v in cand.items() if k != "_rank_score"}
            selected_boxes.append(cand_clean)
            if len(selected_boxes) >= MAX_BOXES_PER_TRACK:
                break
    selected_boxes.sort(key=lambda r: r["start_300bp"])

    all_motif_box_rows.extend(selected_boxes)
    showcase_tracks.append(
        {
            "group": sg,
            "frame_hex": frame_hex,
            "peak_id": pk,
            "gini": float(top_row["celltype_prediction_gini"]),
            "umap1": float(top_row["umap1"]),
            "umap2": float(top_row["umap2"]),
            "ig300": ig300,
            "boxes": selected_boxes,
        }
    )

pd.DataFrame(all_motif_box_rows).to_csv(out / "fig5b_motif_boxes.csv", index=False)
pd.DataFrame(
    [
        {
            "group": tr["group"],
            "peak_id": tr["peak_id"],
            "celltype_prediction_gini": round(tr["gini"], 4),
            "umap1": round(tr["umap1"], 4),
            "umap2": round(tr["umap2"], 4),
            "n_motif_boxes": len(tr["boxes"]),
            "motifs": ",".join(b["motif_label"] for b in tr["boxes"]),
            "max_box_pvalue": max((b["exact_pvalue"] for b in tr["boxes"]), default=1.0),
        }
        for tr in showcase_tracks
    ]
).to_csv(out / "fig5b_showcase_peaks.csv", index=False)


def draw_kde_core_contour(
    ax,
    pts: np.ndarray,
    facecolor: str,
    edgecolor: str,
    mass_frac: float = 0.55,
    alpha: float = 0.28,
    bw_scale: float = 1.0,
) -> None:
    """Draw a smooth translucent pastel dashed contour enclosing the densest `mass_frac` KDE core."""
    if len(pts) < 12:
        return
    try:
        kde = gaussian_kde(pts.T)
        if bw_scale != 1.0:
            kde.set_bandwidth(kde.factor * bw_scale)
    except np.linalg.LinAlgError:
        return
    x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    pad_x = max(0.35 * (x1 - x0), 0.5)
    pad_y = max(0.35 * (y1 - y0), 0.5)
    gx = np.linspace(x0 - pad_x, x1 + pad_x, 120)
    gy = np.linspace(y0 - pad_y, y1 + pad_y, 120)
    xx, yy = np.meshgrid(gx, gy)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    z_flat = np.sort(zz.ravel())[::-1]
    csum = np.cumsum(z_flat)
    csum /= max(float(csum[-1]), 1e-12)
    idx_thr = int(np.searchsorted(csum, mass_frac))
    level = float(z_flat[min(idx_thr, len(z_flat) - 1)])
    zmax = float(zz.max())
    if level >= zmax * 0.999:
        return
    ax.contourf(xx, yy, zz, levels=[level, zmax * 1.05], colors=[facecolor], alpha=alpha, zorder=1)
    ax.contour(
        xx,
        yy,
        zz,
        levels=[level],
        colors=[edgecolor],
        linestyles="--",
        linewidths=1.05,
        alpha=0.88,
        zorder=3,
    )


# 8. Plot published Figure 5B layout with dense-core KDE contours & verified motif highlights
fig = plt.figure(figsize=(13.6, 7.2), dpi=220, facecolor="white")
ax_u = fig.add_axes([0.02, 0.05, 0.49, 0.90])

OUTER_HULLS = [
    ("TAC3/\nPVALB", ["STR-BF TAC3-PLPP4-LHX8 GABA", "STR TAC3-PLPP4 GABA", "STR FS PTHLH-PVALB GABA"], "#bce0f5", "#3b8ec2", 0.58),
    ("LAMP5/\nVIP", ["VIP GABA", "LAMP5-CXCL14 GABA", "LAMP5-LHX6 GABA"], "#c6ebd8", "#4ea885", 0.62),
    ("Cholinergic", ["STR Cholinergic GABA", "STRd Cholinergic GABA", "GPin-BF Cholinergic GABA"], "#ecd0e4", "#b06c9b", 0.52),
    ("SST", ["STR SST-CHODL GABA", "STR SST-RSPO2 GABA", "STR SST-ADARB2 GABA", "STR LYPD6-RSPO2 GABA"], "#faf1be", "#d4be52", 0.60),
]
LGE_SUBHULLS = [
    (["STR D2 SMYD2-HTR7 SPN"], "#c7b6dc", "#54278f", 0.48),
    (["STR D1D2 eSPN"], "#d5c2e8", "#9467bd", 0.45),
    (["STRv D1 NUDAP eSPN"], "#f4c6de", "#e377c2", 0.48),
    (["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"], "#f7ccc8", "#d62728", 0.45),
    (["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"], "#cce0f5", "#1f77b4", 0.45),
    (["STRv D1 SPN", "STRv D2 SPN"], "#ccead0", "#339933", 0.52),
    (["OT ICj Granule"], "#fde0c2", "#ff7f0e", 0.58),
]

for _, grps, fc, ec, mf in OUTER_HULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    draw_kde_core_contour(ax_u, sub[["umap1", "umap2"]].values, fc, ec, mass_frac=mf, alpha=0.30, bw_scale=0.85)

for grps, fc, ec, mf in LGE_SUBHULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    draw_kde_core_contour(ax_u, sub[["umap1", "umap2"]].values, fc, ec, mass_frac=mf, alpha=0.28, bw_scale=0.85)

# Group-hex scatter (s=12, alpha=0.80 matching top500_embedding_UMAP.py)
cols_u = [group_colors.get(g, "#888888") for g in obs_df["celltype"]]
ax_u.scatter(
    obs_df["umap1"],
    obs_df["umap2"],
    c=cols_u,
    s=12,
    alpha=0.80,
    edgecolors="none",
    rasterized=True,
    zorder=2,
)

xmin, xmax = float(obs_df["umap1"].min()), float(obs_df["umap1"].max())
ymin, ymax = float(obs_df["umap2"].min()), float(obs_df["umap2"].max())
xr, yr = xmax - xmin, ymax - ymin
ax_u.set_xlim(xmin - 0.14 * xr, xmax + 0.08 * xr)
ax_u.set_ylim(ymin - 0.10 * yr, ymax + 0.08 * yr)

for lbl, grps, _, _, _ in OUTER_HULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    qx15, qx50, qx85 = [float(sub["umap1"].quantile(q)) for q in (0.15, 0.50, 0.85)]
    qy15, qy50, qy85 = [float(sub["umap2"].quantile(q)) for q in (0.15, 0.50, 0.85)]
    if lbl == "Cholinergic":
        ax_u.text(qx15 - 0.04 * xr, qy50, "Cholinergic", fontsize=11.5, rotation=90, ha="right", va="center", color="#111111", zorder=5)
    elif "TAC3" in lbl:
        ax_u.text(qx50 + 0.05 * xr, qy85 + 0.05 * yr, lbl, fontsize=11.0, ha="left", va="bottom", color="#111111", zorder=5)
    elif "LAMP5" in lbl:
        ax_u.text(qx15 - 0.03 * xr, qy50, lbl, fontsize=11.0, ha="right", va="center", color="#111111", zorder=5)
    else:
        ax_u.text(qx50 + 0.07 * xr, qy15 - 0.03 * yr, lbl, fontsize=11.5, ha="left", va="top", color="#111111", zorder=5)

lge_all = obs_df[obs_df["celltype"].isin([g for grps, _, _, _ in LGE_SUBHULLS for g in grps])]
ax_u.text(
    float(lge_all["umap1"].median()) - 0.03 * xr,
    float(lge_all["umap2"].min()) - 0.04 * yr,
    "LGE",
    fontsize=12.0,
    ha="center",
    va="top",
    color="#111111",
    zorder=5,
)

# Minimal bottom-left L-shaped UMAP-1 / UMAP-2 axes (zero box frame)
ax_u.axis("off")
lx0 = xmin - 0.11 * xr
ly0 = ymin - 0.06 * yr
ax_u.plot([lx0, lx0 + 0.16 * xr], [ly0, ly0], color="#111111", lw=1.0, zorder=5)
ax_u.plot([lx0, lx0], [ly0, ly0 + 0.16 * yr], color="#111111", lw=1.0, zorder=5)
ax_u.text(lx0 + 0.08 * xr, ly0 - 0.025 * yr, "UMAP-1", ha="center", va="top", fontsize=9.5, color="#111111")
ax_u.text(lx0 - 0.022 * xr, ly0 + 0.08 * yr, "UMAP-2", ha="right", va="center", rotation=90, fontsize=9.5, color="#111111")

# Right-side 5 central-300-bp IG sequence-logo boxes with Group-colored frames & verified motif boxes
ig_y_positions = [0.815, 0.625, 0.435, 0.245, 0.055]
ig_x_positions = [0.515, 0.560, 0.560, 0.560, 0.505]
ig_width = 0.415
ig_height = 0.112

for idx, tr in enumerate(showcase_tracks):
    ax_t = fig.add_axes([ig_x_positions[idx], ig_y_positions[idx], ig_width, ig_height])
    for b in tr["boxes"]:
        bs = max(0, b["start_300bp"] - 1)
        be = min(300, b["end_300bp"] + 1)
        ax_t.axvspan(bs - 0.5, be - 0.5, color=MOTIF_BOX_COLOR.get(b["motif_label"], "#dddddd"), alpha=0.68, lw=0, zorder=0)
    logomaker.Logo(
        pd.DataFrame(tr["ig300"], columns=["A", "C", "G", "T"]),
        ax=ax_t,
        color_scheme="classic",
        vpad=0.01,
        width=0.92,
        flip_below=False,
        zorder=2,
    )
    ax_t.axhline(0.0, color="#222222", lw=0.6, zorder=3)
    ax_t.set_xlim(-2, 301)
    ylo, yhi = ax_t.get_ylim()
    ax_t.set_ylim(min(ylo * 1.15, -0.15 * yhi), yhi * 1.12)
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    for sp_nm in ("top", "bottom", "left", "right"):
        ax_t.spines[sp_nm].set_color(tr["frame_hex"])
        ax_t.spines[sp_nm].set_linewidth(1.5)
    ax_t.set_title(tr["group"], loc="left", fontsize=11.0, pad=4, color="#111111")
    # Place italic motif labels below boxes with mild horizontal repulsion so adjacent labels never overlap
    lbl_xs = [0.5 * (b["start_300bp"] + b["end_300bp"]) for b in tr["boxes"]]
    for _ in range(6):
        for j in range(len(lbl_xs) - 1):
            gap = lbl_xs[j + 1] - lbl_xs[j]
            if gap < 24.0:
                shift = 0.5 * (24.0 - gap)
                lbl_xs[j] -= shift
                lbl_xs[j + 1] += shift
    for lx, b in zip(lbl_xs, tr["boxes"]):
        ax_t.text(
            lx,
            -0.06,
            b["motif_label"],
            transform=ax_t.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.5,
            style="italic",
            color="#111111",
        )
    con = ConnectionPatch(
        xyA=(tr["umap1"], tr["umap2"]),
        coordsA=ax_u.transData,
        xyB=(0.0, 0.5),
        coordsB=ax_t.transAxes,
        linestyle="--",
        linewidth=0.9,
        color="#222222",
        zorder=6,
    )
    fig.add_artist(con)
    ax_u.scatter([tr["umap1"]], [tr["umap2"]], c=tr["frame_hex"], edgecolors="#111111", linewidths=0.7, s=26, zorder=7)

fig.savefig(out / "fig5b.png", dpi=220, facecolor="white")
plt.close(fig)

# Clean temporary unpacked hg38 FASTA in $RP_OUT_DIR
for tmp_nm in ("_tmp_hg38.fa", "_tmp_hg38.fa.fai"):
    tp = out / tmp_nm
    if tp.exists():
        tp.unlink()

all_box_pvals = [float(b["exact_pvalue"]) for b in all_motif_box_rows]
max_box_p = max(all_box_pvals) if all_box_pvals else 1.0
all_pos_ig = bool(all_motif_box_rows and all(b["pos_ig_sum"] > 0.0 for b in all_motif_box_rows))

metrics = {
    "n_consensus_peaks_scored": int(len(peaks_df)),
    "n_selected_top100_all59": int(N_sel),
    "n_neuronal_ccres": int(len(obs_df)),
    "n_neuronal_groups": int(obs_df["celltype"].nunique()),
    "embedding_dim": int(embs_p.shape[1]),
    "knn_5fold_group_accuracy": round(knn_grp_all, 4),
    "knn_5fold_subclass_accuracy_all": round(knn_sub_all, 4),
    "knn_5fold_subclass_accuracy": round(knn_sub_spec, 4),
    "subclass_knn_gt_070": bool(knn_sub_spec >= 0.70),
    "knn_5fold_class_accuracy": round(knn_cls_all, 4),
    "rf_5fold_subclass_accuracy": round(rf_sub, 4),
    "emb_cos_d1mat_d2mat": round(cos_d1m_d2m, 4),
    "emb_cos_d1strio_d2strio": round(cos_d1s_d2s, 4),
    "emb_cos_strvd1_strvd2": round(cos_vd1_vd2, 4),
    "emb_cos_d1mat_d1strio": round(cos_d1m_d1s, 4),
    "emb_cos_d1mat_strvd1": round(cos_d1m_vd1, 4),
    "d1_d2_within_compartment_overlap_higher_than_across": bool(d1_d2_within_gt_across),
    "n_showcase_ig_tracks": int(len(showcase_tracks)),
    "n_motif_boxes_highlighted": int(len(all_motif_box_rows)),
    "min_boxes_per_showcase_track": int(min((len(tr["boxes"]) for tr in showcase_tracks), default=0)),
    "max_drawn_motif_box_pvalue": round(max_box_p, 6),
    "all_drawn_motif_boxes_p_lt_1e3": bool(len(all_motif_box_rows) > 0 and max_box_p < 1e-3),
    "all_drawn_motif_boxes_positive_ig": all_pos_ig,
    "drawn_motif_box_pvalues": [
        {
            "group": b["group"],
            "motif": b["motif_label"],
            "jaspar": b["jaspar_motif"],
            "start": b["start_300bp"],
            "end": b["end_300bp"],
            "dna": b["dna_seq"],
            "pvalue": round(float(b["exact_pvalue"]), 6),
        }
        for b in all_motif_box_rows
    ],
}
for i_tr, tr in enumerate(showcase_tracks):
    metrics[f"track_{i_tr}_n_boxes"] = int(len(tr["boxes"]))
    metrics[f"track_{i_tr}_max_box_pvalue"] = round(
        max((float(b["exact_pvalue"]) for b in tr["boxes"]), default=1.0), 6
    )

write_metrics(metrics)
print(metrics)
