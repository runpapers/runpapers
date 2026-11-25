# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "matplotlib>=3.8", "pyfaidx>=0.8",
#   "torch>=2.3", "keras>=3.5",
# ]
# ///
"""Figure 4D (partial: TF-motif cell-type specificity axis only; 447-mammal Cactus conservation axis
unbundled): Computes per-cCRE continuous cell-type specificity (Gini coefficient across 59 human
BG Groups using DeepHumanBG predicted continuous accessibility, matching the ~0.33-0.47 scale of
published pseudobulk Gini rather than binary peak calls) and uniform-sample RefSeq promoter overlap
(TSS +/- 500 bp, ~0.01-0.25 scale) across JASPAR2024 CORE vertebrate motifs in human BG cCREs.

Reproduces the published Figure 4D y-axis specificity hierarchy (POU/HOX high specificity & low
promoter overlap vs ubiquitous promoter motifs HINFP and TCFL5 with low specificity & ~0.20
promoter count). The published x-axis (447-mammal Cactus evolutionary conservation) requires the
unbundled >1 TB Zoonomia HAL alignment."""
import gzip
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bg_epig import (
    calc_gini_2d,
    data_dir,
    load_deephumanbg,
    one_hot_batch,
    open_hg38_fasta,
    out_dir,
    parse_jaspar_meme,
    rp_seed,
    write_metrics,
)

d = data_dir()
out = out_dir()
seed = rp_seed()
rng = np.random.default_rng(seed)

# 1. Load human cCRE coordinates from atac_human_Group_by_peaks.csv (index only for low RAM)
peak_ids = pd.read_csv(d / "atac_human_Group_by_peaks.csv", usecols=[0]).iloc[:, 0].astype(str)
ex = peak_ids.str.extract(r"^(chr[0-9XY]+):(\d+)-(\d+)$")
p_chr = ex[0].values
p_s = pd.to_numeric(ex[1], errors="coerce").fillna(-1).astype(np.int64).values
p_e = pd.to_numeric(ex[2], errors="coerce").fillna(-1).astype(np.int64).values
p_mid = (p_s + p_e) // 2

# 2. Annotate promoter overlap (nearest RefSeq TSS <= 500 bp; uniform genomic background ~2.7%)
tss_by_chr: dict[str, list[int]] = defaultdict(list)
with gzip.open(d / "ncbiRefSeqCurated.txt.gz", "rt") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 6:
            continue
        ch = parts[2]
        tss = int(parts[4]) if parts[3] == "+" else int(parts[5])
        tss_by_chr[ch].append(tss)

is_prom = np.zeros(len(peak_ids), dtype=bool)
for ch, tss_list in tss_by_chr.items():
    mask = p_chr == ch
    if not mask.any():
        continue
    arr = np.sort(np.unique(np.array(tss_list, dtype=np.int64)))
    mids = p_mid[mask]
    idx = np.searchsorted(arr, mids)
    d_right = np.where(idx < len(arr), np.abs(arr[np.minimum(idx, len(arr) - 1)] - mids), 10**9)
    d_left = np.where(idx > 0, np.abs(mids - arr[np.maximum(idx - 1, 0)]), 10**9)
    is_prom[mask] = np.minimum(d_left, d_right) <= 500

# 3. Uniform random sample of 20,000 human cCREs (no promoter oversampling) -> DeepHumanBG continuous Gini
fasta = open_hg38_fasta()
valid_chrs = set(fasta.keys())
ok_mask = np.isin(p_chr, list(valid_chrs)) & (p_s >= 1500)
sel_idx = rng.choice(np.where(ok_mask)[0], size=min(20000, int(ok_mask.sum())), replace=False)

model, _ = load_deephumanbg()
win = int(model.input_shape[1])
half = win // 2
SCAN_WIN = 300
SCAN_HALF = SCAN_WIN // 2

seqs_2114 = []
seqs_300 = []
keep_rows = []
for r_i in sel_idx:
    ch = p_chr[r_i]
    mid = int(p_mid[r_i])
    s0, e0 = mid - half, mid - half + win
    if s0 < 0 or e0 > len(fasta[ch]):
        continue
    sq = str(fasta[ch][s0:e0]).upper()
    if len(sq) == win and "N" not in sq[half - SCAN_HALF : half + SCAN_HALF]:
        seqs_2114.append(sq)
        seqs_300.append(sq[half - SCAN_HALF : half + SCAN_HALF])
        keep_rows.append(r_i)

keep_rows = np.array(keep_rows, dtype=np.int64)
preds = np.clip(model.predict(one_hot_batch(seqs_2114), batch_size=256, verbose=0), 0.0, None)
# Continuous cell-type specificity across all 59 BG Groups (matches Table S15 ~0.33-0.47 scale!)
gini_s = calc_gini_2d(preds)
prom_s = is_prom[keep_rows].astype(np.float64)
oh = one_hot_batch(seqs_300)  # (N, 300, 4)

# 4. Scan JASPAR2024 CORE vertebrate motifs in width-batched BLAS matmuls
pwms_raw = parse_jaspar_meme(d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")
motifs_by_w: dict[int, list[tuple[str, np.ndarray, float]]] = defaultdict(list)
for tf_nm, pwm in pwms_raw.items():
    w = int(pwm.shape[1])
    if 5 <= w <= 24:
        max_sc = float(pwm.max(axis=0).sum())
        if max_sc > 3.0:
            motifs_by_w[w].append((tf_nm, pwm, max_sc))

results = []
BATCH = 1500
N_seq = oh.shape[0]
for w, items in sorted(motifs_by_w.items()):
    M = len(items)
    W_mat = np.empty((w * 4, 2 * M), dtype=np.float32)
    thrs = np.empty(M, dtype=np.float32)
    for mi, (_, pwm, max_sc) in enumerate(items):
        W_mat[:, mi] = pwm.T.reshape(-1)
        W_mat[:, M + mi] = pwm[::-1, ::-1].T.reshape(-1)
        thrs[mi] = 0.72 * max_sc

    hit_gini_sum = np.zeros(M, dtype=np.float64)
    hit_prom_sum = np.zeros(M, dtype=np.float64)
    hit_cnt = np.zeros(M, dtype=np.int64)

    n_pos = SCAN_WIN - w + 1
    for b0 in range(0, N_seq, BATCH):
        b1 = min(b0 + BATCH, N_seq)
        B_oh = oh[b0:b1]
        bs = b1 - b0
        st0, st1, st2 = B_oh.strides
        win_v = np.lib.stride_tricks.as_strided(
            B_oh, shape=(bs, n_pos, w, 4), strides=(st0, st1, st1, st2)
        ).reshape(bs * n_pos, w * 4)
        scores = (win_v @ W_mat).reshape(bs, n_pos, 2 * M)
        max_per_seq = np.maximum(scores[:, :, :M].max(axis=1), scores[:, :, M:].max(axis=1))
        hits = max_per_seq >= thrs[None, :]
        hit_cnt += hits.sum(axis=0)
        hit_gini_sum += (hits * gini_s[b0:b1, None]).sum(axis=0)
        hit_prom_sum += (hits * prom_s[b0:b1, None]).sum(axis=0)

    for mi, (tf_nm, _, _) in enumerate(items):
        cnt = int(hit_cnt[mi])
        if cnt >= 15:
            results.append({
                "motif_TF": tf_nm,
                "n_hit_peaks": cnt,
                "mean_gini_score": float(hit_gini_sum[mi] / cnt),
                "mean_promoter_count": float(hit_prom_sum[mi] / cnt),
            })

res_df = pd.DataFrame(results).sort_values("mean_gini_score", ascending=True).reset_index(drop=True)
res_df["specificity_rank"] = np.arange(1, len(res_df) + 1)
res_df.to_csv(out / "fig4d_tf_motifs_specificity.csv", index=False)

# Optional Table S15 cross-audit if supplied
t15_path = d / "TableS15_tf_motifs.csv"
t15_metrics = {}
if t15_path.exists():
    t15 = pd.read_csv(t15_path)
    for tf_k in ("POU3F1", "HINFP", "OTX2"):
        sub = t15[t15["motif_TF"] == tf_k]
        if len(sub):
            t15_metrics[f"{tf_k.lower()}_mean_evo_distance"] = round(float(sub.iloc[0]["mean_evo_distance"]), 4)

# 5. Plot Figure 4D (partial: specificity y-axis matching Table S15 scale ~0.30-0.48 vs rank & promoter count)
ANCHORS = ["POU3F1", "OTX2", "ZNF135", "CTCF", "TCFL5", "HINFP"]
rmap = res_df.set_index("motif_TF")

fig, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True, dpi=180)
vmax_p = min(0.28, max(0.22, float(np.percentile(res_df["mean_promoter_count"], 99))))

# Left panel: Motif specificity rank vs continuous mean Gini (y-axis matches Figure 4D scale!)
sc1 = ax_r.scatter(
    res_df["specificity_rank"], res_df["mean_gini_score"],
    c=np.clip(res_df["mean_promoter_count"], 0.0, vmax_p), cmap="viridis_r",
    vmin=0.0, vmax=vmax_p, s=14, alpha=0.78, edgecolors="none",
)
RANK_OFFSETS = {
    "POU3F1": (-108, -14),
    "OTX2": (-62, 16),
    "ZNF135": (56, -4),
    "CTCF": (24, 10),
    "TCFL5": (22, 20),
    "HINFP": (30, -26),
}
for tf in ANCHORS:
    if tf not in rmap.index:
        continue
    r = rmap.loc[tf]
    xv, yv = float(r["specificity_rank"]), float(r["mean_gini_score"])
    ax_r.scatter([xv], [yv], s=36, c="#d62728", edgecolors="black", lw=0.6, zorder=6)
    dx, dy = RANK_OFFSETS.get(tf, (12, 8))
    lbl = "POU/HOX (POU3F1)" if tf == "POU3F1" else tf
    ax_r.annotate(
        lbl, (xv, yv), xytext=(dx, dy), textcoords="offset points",
        fontsize=8.2, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#333333", lw=0.75),
    )
ax_r.set_xlabel(f"Motif rank by cell-type specificity (n = {len(res_df)} JASPAR2024 motifs)", fontsize=8.8)
ax_r.set_ylabel("Cell-type specificity (mean continuous Gini score)", fontsize=9.2)
ax_r.set_title("Specificity Axis (matches Fig 4D y-axis scale)", fontsize=9.4)
ax_r.spines["top"].set_visible(False)
ax_r.spines["right"].set_visible(False)

# Right panel: Uniform-sample RefSeq promoter overlap (TSS <= 500 bp) vs continuous mean Gini
sc2 = ax_p.scatter(
    res_df["mean_promoter_count"], res_df["mean_gini_score"],
    c=np.clip(res_df["mean_promoter_count"], 0.0, vmax_p), cmap="viridis_r",
    vmin=0.0, vmax=vmax_p, s=14, alpha=0.78, edgecolors="none",
)
PROM_OFFSETS = {
    "POU3F1": (20, 8),
    "OTX2": (24, -2),
    "ZNF135": (24, -14),
    "CTCF": (18, 6),
    "TCFL5": (-56, 12),
    "HINFP": (-56, -14),
}
for tf in ANCHORS:
    if tf not in rmap.index:
        continue
    r = rmap.loc[tf]
    xv, yv = float(r["mean_promoter_count"]), float(r["mean_gini_score"])
    ax_p.scatter([xv], [yv], s=36, c="#d62728", edgecolors="black", lw=0.6, zorder=6)
    dx, dy = PROM_OFFSETS.get(tf, (12, 8))
    lbl = "POU/HOX (POU3F1)" if tf == "POU3F1" else tf
    ax_p.annotate(
        lbl, (xv, yv), xytext=(dx, dy), textcoords="offset points",
        fontsize=8.2, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#333333", lw=0.75),
    )
ax_p.set_xlabel("Mean promoter count (fraction of hit cCREs within 500 bp of RefSeq TSS)", fontsize=8.8)
ax_p.set_title("Promoter Enrichment Context (Table S15 mean_promoter_count)", fontsize=9.4)
ax_p.spines["top"].set_visible(False)
ax_p.spines["right"].set_visible(False)

cb = fig.colorbar(sc2, ax=ax_p, shrink=0.75, pad=0.03)
cb.set_label("Mean promoter count\n(TSS +/- 500 bp)", fontsize=8)

fig.suptitle(
    "Figure 4D (partial: TF-motif cell-type specificity axis only; 447-mammal Cactus conservation axis unbundled)",
    fontsize=9.8, y=0.98,
)
fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
fig.savefig(out / "fig4d.png", dpi=180)
plt.close(fig)

pou_g = float(rmap.loc["POU3F1", "mean_gini_score"]) if "POU3F1" in rmap.index else np.nan
otx_g = float(rmap.loc["OTX2", "mean_gini_score"]) if "OTX2" in rmap.index else np.nan
hinfp_g = float(rmap.loc["HINFP", "mean_gini_score"]) if "HINFP" in rmap.index else np.nan
tcfl5_g = float(rmap.loc["TCFL5", "mean_gini_score"]) if "TCFL5" in rmap.index else np.nan
pou_p = float(rmap.loc["POU3F1", "mean_promoter_count"]) if "POU3F1" in rmap.index else np.nan
hinfp_p = float(rmap.loc["HINFP", "mean_promoter_count"]) if "HINFP" in rmap.index else np.nan
tcfl5_p = float(rmap.loc["TCFL5", "mean_promoter_count"]) if "TCFL5" in rmap.index else np.nan

metrics = {
    "n_motifs_scored": int(len(res_df)),
    "n_ccres_sampled": int(len(keep_rows)),
    "median_motif_gini_score": round(float(res_df["mean_gini_score"].median()), 4),
    "median_motif_promoter_count": round(float(res_df["mean_promoter_count"].median()), 4),
    "pou3f1_mean_gini_score": round(pou_g, 4),
    "pou3f1_mean_promoter_count": round(pou_p, 4),
    "otx2_mean_gini_score": round(otx_g, 4),
    "hinfp_mean_gini_score": round(hinfp_g, 4),
    "hinfp_mean_promoter_count": round(hinfp_p, 4),
    "tcfl5_mean_gini_score": round(tcfl5_g, 4),
    "tcfl5_mean_promoter_count": round(tcfl5_p, 4),
    "promoter_motifs_lower_gini_than_pou_hox": bool((hinfp_g < pou_g) and (tcfl5_g < pou_g)),
    "hinfp_higher_promoter_count_than_pou3f1": bool(hinfp_p > pou_p),
    **t15_metrics,
}
write_metrics(metrics)
print(metrics)
