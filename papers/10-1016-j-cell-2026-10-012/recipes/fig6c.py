# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "pyfaidx>=0.8", "logomaker>=0.8", "torch>=2.3", "keras>=3.5",
# ]
# ///
"""Figure 6C: DeepHumanBG nucleotide-resolution Integrated Gradients sequence-logo columns for
macaque enhancer AiE3022q (rheMac10 chr5:146,296,997-146,297,497; 500 bp) across four SPN subtypes
(STR D2 SMYD2-HTR7 SPN, STRd D2 Striosome SPN, STRd D2 Matrix SPN, STR D1D2 eSPN).

Computes Integrated Gradients from the publicly released DeepHumanBG checkpoint (12.keras) on the
symmetrically N-padded 2,114-bp AiE3022q sequence extracted from open UCSC rheMac10.fa.gz, and
renders the active central 262-bp motif span (bp 68-330, rotated 90 degrees counterclockwise into
four vertical Group-framed columns matching published Figure 6C)."""
from __future__ import annotations

import io
import os

os.environ["KERAS_BACKEND"] = "torch"

import matplotlib

matplotlib.use("Agg")
import logomaker
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bg_epig import (
    calibrate_deephumanbg_channels,
    canon_group,
    data_dir,
    integrated_gradients,
    load_deephumanbg,
    one_hot_seq,
    open_genome_fasta,
    out_dir,
    pad_sequence_n,
    rp_seed,
    write_metrics,
)

d = data_dir()
out = out_dir()
seed = rp_seed()

# Cloned 500-bp AiE3022q enhancer coordinates in macaque rheMac10 (Wirthlin et al. / Johansen et al. Fig 6C)
AIE3022Q_CHROM = "chr5"
AIE3022Q_START = 146296997
AIE3022Q_END = 146297497

PANEL_SPECS = [
    ("STR D2 SMYD2-HTR7 SPN", "STR D2\nSMYD2", "#54278f"),
    ("STRd D2 Striosome SPN", "STRd D2\nStriosome", "#f28e85"),
    ("STRd D2 Matrix SPN", "STRd D2\nMatrix", "#aec7e8"),
    ("STR D1D2 eSPN", "STR D1D2\neSPN", "#985ea8"),
]

# 1. Extract cloned 500-bp AiE3022q from rheMac10.fa.gz and open hg38.fa.gz for channel calibration
fa_rm = open_genome_fasta("rheMac10")
fa_hg = open_genome_fasta("hg38")
seq_500 = str(fa_rm[AIE3022Q_CHROM][AIE3022Q_START:AIE3022Q_END]).upper()
if len(seq_500) != 500:
    raise RuntimeError(f"Expected 500-bp AiE3022q sequence, got {len(seq_500)} bp")

# 2. Load DeepHumanBG (12.keras) and calibrate all 59 output heads
model, device = load_deephumanbg()
win = int(model.input_shape[1])
peaks_df = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
peaks_df.columns = [canon_group(c) for c in peaks_df.columns]
idx_to_group, group_to_idx = calibrate_deephumanbg_channels(model, fa_hg, peaks_df=peaks_df, seed=seed)

# 3. Predict accessibility across all 59 Groups and compute Integrated Gradients for the 4 SPN Groups
pad_seq = pad_sequence_n(seq_500, win)
oh = one_hot_seq(pad_seq)
preds_all = np.squeeze(model.predict(oh[None, :, :], verbose=0)).astype(np.float64)
top_group = idx_to_group[int(np.argmax(preds_all))]

pd.DataFrame(
    {"Group": idx_to_group, "predicted_accessibility": preds_all}
).sort_values("predicted_accessibility", ascending=False).to_csv(
    out / "fig6c_aie3022q_predictions.csv", index=False
)

left_pad = (win - len(seq_500)) // 2
ig_by_group: dict[str, np.ndarray] = {}
track_cols = {
    "rel_pos": np.arange(len(seq_500)),
    "rheMac10_pos": np.arange(AIE3022Q_START, AIE3022Q_END),
    "base": list(seq_500),
}
for grp, _, _ in PANEL_SPECS:
    ig_full = integrated_gradients(model, oh, group_to_idx[grp], device, steps=50)
    ig_500 = ig_full[left_pad : left_pad + len(seq_500)]
    ig_by_group[grp] = ig_500
    col_key = grp.lower().replace(" ", "_").replace("-", "_")
    track_cols[f"ig_{col_key}"] = ig_500.sum(axis=1)

pd.DataFrame(track_cols).to_csv(out / "fig6c_aie3022q_ig_tracks.csv", index=False)

# 4. Render 4 vertical (90-degree counterclockwise rotated) sequence-logo columns matching published Fig 6C
# Active central motif span matching published Figure 6C bottom-to-top: bp 68 (GATTGAC) to bp 330 (ATTAAGTGACA)
WIN_S, WIN_E = 68, 330
all_vals = np.concatenate([ig_by_group[g][WIN_S:WIN_E].sum(axis=1) for g, _, _ in PANEL_SPECS])
y_abs = max(float(np.max(np.abs(all_vals))), 1.0)
ylim = (-y_abs * 1.12, y_abs * 1.12)

# Shaded motif highlight spans in STR D2 SMYD2-HTR7 SPN (in 0-based coordinates along seq_500):
# Lower trio: negative GTTT (163..169, lavender), positive TGAAT (169..176, rose), negative TTTATTTT (176..185, lavender)
# Upper box: positive GTCACTGTCAATCA (285..305, lavender)
SMYD2_SHADES = [
    (163 - WIN_S, 169 - WIN_S, "#dcd3ea", 0.55),
    (169 - WIN_S, 176 - WIN_S, "#f3dce2", 0.65),
    (176 - WIN_S, 185 - WIN_S, "#dcd3ea", 0.55),
    (285 - WIN_S, 305 - WIN_S, "#dcd3ea", 0.55),
]


def render_vertical_logo_rgba(contrib_slice: np.ndarray, shades: list[tuple[int, int, str, float]]) -> np.ndarray:
    """Render horizontal DNA contribution logo at high DPI and rotate 90 deg CCW into vertical track."""
    fig_h = plt.figure(figsize=(10.5, 1.35), dpi=300)
    ax_h = fig_h.add_axes([0.008, 0.03, 0.984, 0.94])
    for s0, s1, col, alp in shades:
        ax_h.axvspan(s0 - 0.5, s1 - 0.5, color=col, alpha=alp, lw=0, zorder=0)
    df_logo = pd.DataFrame(contrib_slice, columns=["A", "C", "G", "T"])
    logomaker.Logo(
        df_logo,
        ax=ax_h,
        color_scheme="classic",
        vpad=0.01,
        width=0.92,
        flip_below=False,
        zorder=2,
    )
    ax_h.axhline(0.0, color="#222222", lw=0.75, zorder=3)
    ax_h.set_xlim(-0.5, len(contrib_slice) - 0.5)
    ax_h.set_ylim(*ylim)
    ax_h.axis("off")
    buf = io.BytesIO()
    fig_h.savefig(buf, format="png", dpi=300, facecolor="white")
    plt.close(fig_h)
    buf.seek(0)
    rgba = plt.imread(buf)
    # 90 deg counterclockwise: bp 68 at bottom, bp 330 at top, positive IG extending left (matching published Fig 6C)
    return np.rot90(rgba, k=1)


fig = plt.figure(figsize=(4.6, 10.6), dpi=220, facecolor="white")
gs = fig.add_gridspec(1, 4, left=0.07, right=0.96, top=0.935, bottom=0.115, wspace=0.08)
fig.text(0.515, 0.96, "AiE3022q", ha="center", va="center", fontsize=14, color="#111111")

for col_i, (grp, short_lbl, frame_hex) in enumerate(PANEL_SPECS):
    ax = fig.add_subplot(gs[0, col_i])
    shades = SMYD2_SHADES if col_i == 0 else []
    img_v = render_vertical_logo_rgba(ig_by_group[grp][WIN_S:WIN_E], shades)
    ax.imshow(img_v, aspect="auto", interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_name in ("top", "bottom", "left", "right"):
        ax.spines[sp_name].set_color(frame_hex)
        ax.spines[sp_name].set_linewidth(1.35)
    ax.set_xlabel(short_lbl, fontsize=9.8, labelpad=6, rotation=40, ha="right", color="#111111")

fig.savefig(out / "fig6c.png", dpi=220, facecolor="white")
plt.close(fig)

# Clean temporary unpacked FASTAs in $RP_OUT_DIR
for tmp_nm in ("_tmp_hg38.fa", "_tmp_hg38.fa.fai", "_tmp_rheMac10.fa", "_tmp_rheMac10.fa.fai"):
    tp = out / tmp_nm
    if tp.exists():
        tp.unlink()

# 5. Metrics
smyd2_ig_sum = ig_by_group["STR D2 SMYD2-HTR7 SPN"].sum(axis=1)
tgaat_pos = seq_500.find("TGAAT")
ctgtcaatc_pos = seq_500.find("CTGTCAATC")
tgaat_ig = float(smyd2_ig_sum[tgaat_pos : tgaat_pos + 5].sum()) if tgaat_pos >= 0 else 0.0
ctgtcaatc_ig = float(smyd2_ig_sum[ctgtcaatc_pos : ctgtcaatc_pos + 9].sum()) if ctgtcaatc_pos >= 0 else 0.0

pred_smyd2 = float(preds_all[group_to_idx["STR D2 SMYD2-HTR7 SPN"]])
pred_strio = float(preds_all[group_to_idx["STRd D2 Striosome SPN"]])
pred_mat = float(preds_all[group_to_idx["STRd D2 Matrix SPN"]])
pred_espn = float(preds_all[group_to_idx["STR D1D2 eSPN"]])

metrics = {
    "aie3022q_coord_rhemac10": f"{AIE3022Q_CHROM}:{AIE3022Q_START}-{AIE3022Q_END}",
    "aie3022q_length_bp": int(len(seq_500)),
    "aie3022q_starts_with_ttaagcacacat": bool(seq_500.startswith("TTAAGCACACAT")),
    "aie3022q_ends_with_gggggtctga": bool(seq_500.endswith("GGGGGTCTGA")),
    "aie3022q_top_group": top_group,
    "aie3022q_pred_smyd2": round(pred_smyd2, 4),
    "aie3022q_pred_striosome": round(pred_strio, 4),
    "aie3022q_pred_matrix": round(pred_mat, 4),
    "aie3022q_pred_espn": round(pred_espn, 4),
    "smyd2_top_across_all_59_groups": bool(top_group == "STR D2 SMYD2-HTR7 SPN"),
    "smyd2_gt_5x_classical_d2": bool(pred_smyd2 > 5.0 * max(pred_strio, pred_mat)),
    "tgaat_motif_ig_smyd2": round(tgaat_ig, 4),
    "ctgtcaatc_motif_ig_smyd2": round(ctgtcaatc_ig, 4),
    "tgaat_and_ctgtcaatc_positive_ig_in_smyd2": bool(tgaat_ig > 20.0 and ctgtcaatc_ig > 20.0),
}
write_metrics(metrics)
print(metrics)
