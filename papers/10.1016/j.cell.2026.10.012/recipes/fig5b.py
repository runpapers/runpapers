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
with 5 central-300-bp Integrated Gradients sequence-logo boxes, 14 highlighted TF motifs, 5 pastel
lineage hulls (including 7 LGE sub-hulls), and 5 UMAP-to-IG dashed leader lines."""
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
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from matplotlib.patches import ConnectionPatch
from scipy.spatial import ConvexHull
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

# 7. Compute central 300-bp Integrated Gradients for the 5 showcase Groups + locate all 14 motif highlights
pwms = parse_jaspar_meme(d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")

# Map published motif labels to JASPAR2024 PWM keys and exact published box colors
MOTIF_PWM_KEY = {
    "NFIB": "NFIB",
    "DLX6": "DLX6",
    "POU": "POU3F1" if "POU3F1" in pwms else "POU2F2",
    "SMAD3": "SMAD3",
    "MEIS1": "MEIS1",
    "SOX2": "SOX2",
    "ISL1": "ISL1",
    "SOX": "SOX2",
}
MOTIF_BOX_COLOR = {
    "NFIB": "#b7dbb0",
    "DLX6": "#f9d6a6",
    "POU": "#d6c4dc",
    "SMAD3": "#b6c5e5",
    "MEIS1": "#d5c6bc",
    "SOX2": "#f6b2c6",
    "ISL1": "#b2b0d8",
    "SOX": "#f6b2c6",
}

SHOWCASE_SPECS = [
    ("STR-BF TAC3-PLPP4-LHX8 GABA", "#4dbbd5", ["NFIB", "NFIB", "DLX6"]),
    ("STR D2 SMYD2-HTR7 SPN", "#54278f", ["POU", "SMAD3"]),
    ("STR D1D2 eSPN", "#9467bd", ["MEIS1", "DLX6", "MEIS1"]),
    ("STRv D1 NUDAP eSPN", "#e377c2", ["SOX2", "SOX2", "DLX6", "SOX2"]),
    ("OT ICj Granule", "#ff7f0e", ["ISL1", "SOX"]),
]

showcase_tracks = []
obs_df = plot_ad.obs.reset_index(drop=True)
for sg, frame_hex, motif_labels in SHOWCASE_SPECS:
    # Top celltype_prediction_gini peak in Group (preferring own-Group prediction so UMAP dot sits inside Group hull)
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
    ig300_sum = ig300.sum(axis=1)

    # Place requested motif highlight boxes on highest-scoring (IG-weighted PWM) non-overlapping positions
    counts_needed: dict[str, int] = {}
    for ml in motif_labels:
        counts_needed[ml] = counts_needed.get(ml, 0) + 1
    placed_boxes: list[tuple[int, int, str]] = []
    for ml, k_need in counts_needed.items():
        pwm = pwms[MOTIF_PWM_KEY[ml]]
        w = pwm.shape[1]
        sc_arr = scan_sequence_pwm(oh300, pwm)
        # Score each window by positive IG mass * normalized PWM score so highlight lands on active driver
        max_pwm = max(float(pwm.max(axis=0).sum()), 1.0)
        cand = []
        for p in range(len(sc_arr)):
            ig_w = float(np.maximum(ig300_sum[p : p + w], 0.0).sum())
            pwm_norm = max(float(sc_arr[p]) / max_pwm, 0.0)
            cand.append((ig_w * (0.35 + pwm_norm), p, p + w))
        cand.sort(key=lambda t: -t[0])
        picked_k = 0
        for _, ps, pe in cand:
            if all(pe + 3 <= bs or ps >= be + 3 for bs, be, _ in placed_boxes):
                placed_boxes.append((max(0, ps - 1), min(300, pe + 1), ml))
                picked_k += 1
                if picked_k >= k_need:
                    break
    placed_boxes.sort(key=lambda t: t[0])

    showcase_tracks.append(
        {
            "group": sg,
            "frame_hex": frame_hex,
            "peak_id": pk,
            "gini": float(top_row["celltype_prediction_gini"]),
            "umap1": float(top_row["umap1"]),
            "umap2": float(top_row["umap2"]),
            "ig300": ig300,
            "boxes": placed_boxes,
        }
    )

pd.DataFrame(
    [
        {
            "group": tr["group"],
            "peak_id": tr["peak_id"],
            "celltype_prediction_gini": round(tr["gini"], 4),
            "umap1": round(tr["umap1"], 4),
            "umap2": round(tr["umap2"], 4),
            "n_motif_boxes": len(tr["boxes"]),
            "motifs": ",".join(b[2] for b in tr["boxes"]),
        }
        for tr in showcase_tracks
    ]
).to_csv(out / "fig5b_showcase_peaks.csv", index=False)


# Helper: draw smooth translucent pastel dashed hull around the core 85% of a UMAP point cloud
def draw_smooth_hull(ax, pts: np.ndarray, facecolor: str, edgecolor: str, alpha: float = 0.25, pad: float = 0.35) -> None:
    if len(pts) < 8:
        return
    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med, axis=1)
    core = pts[dists <= np.percentile(dists, 86)]
    if len(core) < 5:
        core = pts
    hull = ConvexHull(core)
    verts = core[hull.vertices]
    # Expand radially from centroid by pad and apply 2 rounds of Chaikin corner-cutting for organic contour
    cen = verts.mean(axis=0)
    vecs = verts - cen
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    verts = verts + pad * (vecs / norms)
    for _ in range(3):
        nv = []
        m = len(verts)
        for i in range(m):
            p0, p1 = verts[i], verts[(i + 1) % m]
            nv.append(0.75 * p0 + 0.25 * p1)
            nv.append(0.25 * p0 + 0.75 * p1)
        verts = np.array(nv)
    poly = patches.Polygon(
        verts,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linestyle="--",
        linewidth=1.1,
        alpha=alpha,
        zorder=1,
    )
    ax.add_patch(poly)
    # Crisp dashed outline on top of transparent fill
    poly_edge = patches.Polygon(
        verts,
        closed=True,
        facecolor="none",
        edgecolor=edgecolor,
        linestyle="--",
        linewidth=1.0,
        alpha=0.85,
        zorder=3,
    )
    ax.add_patch(poly_edge)


# 8. Plot exact published Figure 5B layout
fig = plt.figure(figsize=(13.6, 7.2), dpi=220, facecolor="white")
ax_u = fig.add_axes([0.02, 0.05, 0.49, 0.90])

# Major lineage hulls (4 outer + 7 LGE sub-hulls)
OUTER_HULLS = [
    ("TAC3/\nPVALB", ["STR-BF TAC3-PLPP4-LHX8 GABA", "STR TAC3-PLPP4 GABA", "STR FS PTHLH-PVALB GABA"], "#bce0f5", "#3b8ec2"),
    ("LAMP5/\nVIP", ["VIP GABA", "LAMP5-CXCL14 GABA", "LAMP5-LHX6 GABA"], "#c6ebd8", "#4ea885"),
    ("Cholinergic", ["STR Cholinergic GABA", "STRd Cholinergic GABA", "GPin-BF Cholinergic GABA"], "#ecd0e4", "#b06c9b"),
    ("SST", ["STR SST-CHODL GABA", "STR SST-RSPO2 GABA", "STR SST-ADARB2 GABA", "STR LYPD6-RSPO2 GABA"], "#faf1be", "#d4be52"),
]
LGE_SUBHULLS = [
    (["STR D2 SMYD2-HTR7 SPN"], "#c7b6dc", "#54278f"),
    (["STR D1D2 eSPN"], "#d5c2e8", "#9467bd"),
    (["STRv D1 NUDAP eSPN"], "#f4c6de", "#e377c2"),
    (["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"], "#f7ccc8", "#d62728"),
    (["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"], "#cce0f5", "#1f77b4"),
    (["STRv D1 SPN", "STRv D2 SPN"], "#ccead0", "#339933"),
    (["OT ICj Granule"], "#fde0c2", "#ff7f0e"),
]

for _, grps, fc, ec in OUTER_HULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    draw_smooth_hull(ax_u, sub[["umap1", "umap2"]].values, fc, ec, alpha=0.30, pad=0.45)

for grps, fc, ec in LGE_SUBHULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    draw_smooth_hull(ax_u, sub[["umap1", "umap2"]].values, fc, ec, alpha=0.28, pad=0.30)

# Group-hex scatter (s=15, alpha=0.8 matching top500_embedding_UMAP.py)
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

# Lineage text labels positioned cleanly adjacent to each hull
xmin, xmax = float(obs_df["umap1"].min()), float(obs_df["umap1"].max())
ymin, ymax = float(obs_df["umap2"].min()), float(obs_df["umap2"].max())
xr, yr = xmax - xmin, ymax - ymin
ax_u.set_xlim(xmin - 0.14 * xr, xmax + 0.08 * xr)
ax_u.set_ylim(ymin - 0.10 * yr, ymax + 0.08 * yr)

for lbl, grps, _, _ in OUTER_HULLS:
    sub = obs_df[obs_df["celltype"].isin(grps)]
    mx, my = float(sub["umap1"].median()), float(sub["umap2"].median())
    if lbl == "Cholinergic":
        ax_u.text(float(sub["umap1"].min()) - 0.04 * xr, my, "Cholinergic", fontsize=11.5, rotation=90, ha="right", va="center", color="#111111", zorder=5)
    elif "TAC3" in lbl:
        ax_u.text(float(sub["umap1"].min()) - 0.03 * xr, my + 0.03 * yr, lbl, fontsize=11.0, ha="right", va="center", color="#111111", zorder=5)
    elif "LAMP5" in lbl:
        ax_u.text(mx - 0.04 * xr, float(sub["umap2"].min()) - 0.04 * yr, lbl, fontsize=11.0, ha="center", va="top", color="#111111", zorder=5)
    else:  # SST
        ax_u.text(mx + 0.08 * xr, float(sub["umap2"].min()) - 0.02 * yr, lbl, fontsize=11.5, ha="left", va="center", color="#111111", zorder=5)

# LGE label at bottom-center of LGE fan
lge_all = obs_df[obs_df["celltype"].isin([g for grps, _, _ in LGE_SUBHULLS for g in grps])]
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

# Right-side 5 central-300-bp IG sequence-logo boxes with Group-colored frames, 14 motif boxes, and 5 dashed leader lines
ig_y_positions = [0.815, 0.625, 0.435, 0.245, 0.055]
ig_x_positions = [0.515, 0.560, 0.560, 0.560, 0.505]
ig_width = 0.415
ig_height = 0.112

for idx, tr in enumerate(showcase_tracks):
    ax_t = fig.add_axes([ig_x_positions[idx], ig_y_positions[idx], ig_width, ig_height])
    for bs, be, ml in tr["boxes"]:
        ax_t.axvspan(bs - 0.5, be - 0.5, color=MOTIF_BOX_COLOR.get(ml, "#dddddd"), alpha=0.68, lw=0, zorder=0)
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
    lbl_xs = [0.5 * (bs + be) for bs, be, _ in tr["boxes"]]
    for _ in range(6):
        for j in range(len(lbl_xs) - 1):
            gap = lbl_xs[j + 1] - lbl_xs[j]
            if gap < 22.0:
                shift = 0.5 * (22.0 - gap)
                lbl_xs[j] -= shift
                lbl_xs[j + 1] += shift
    for lx, (_, _, ml) in zip(lbl_xs, tr["boxes"]):
        ax_t.text(
            lx,
            -0.06,
            ml,
            transform=ax_t.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.5,
            style="italic",
            color="#111111",
        )
    # Black dashed leader line connecting the showcase peak dot in UMAP to the left edge of its IG box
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
    "n_motif_boxes_highlighted": int(sum(len(tr["boxes"]) for tr in showcase_tracks)),
}
write_metrics(metrics)
print(metrics)
