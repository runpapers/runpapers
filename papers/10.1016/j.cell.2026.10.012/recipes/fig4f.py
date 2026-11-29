# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8"]
# ///
"""Figure 4F: Human snATAC-seq spiny projection neuron (SPN) Harmony UMAP and cCRE Jaccard dendrogram.

Reproduces Figure 4F faithfully from the released human snATAC-seq Harmony UMAP
(atac_human_concatenated_peakmat_UMAP_harmony.csv) and Group-by-peaks matrix
(atac_human_Group_by_peaks.csv) in pure Python:
- Cells are randomly shuffled before plotting (matching singlecell_UMAP.py) so intermingled
  Matrix and Striosome D1/D2 nuclei are not hidden by Group-sequential overplotting.
- The SPN UMAP island is rotated 90 degrees clockwise ((UMAP2, -UMAP1), a rigid isometry) to
  match the published visual orientation alongside the neighboring OT ICj Granule tail.
- The UPGMA (average-linkage) Jaccard distance dendrogram is rendered with leaves ordered
  top-to-bottom matching published Figure 4F (STRv D1 NUDAP eSPN at top down to
  STRd D1/D2 Matrix SPN at bottom) with explicit canonical Group labels."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from bg_epig import (
    SPN_GROUPS,
    canon_group,
    data_dir,
    load_group_metadata,
    out_dir,
    rp_seed,
    write_metrics,
)

d = data_dir()
out = out_dir()
group_colors, _, _, _ = load_group_metadata()

# 1. Load only the 9 SPN columns from atac_human_Group_by_peaks.csv
hdr = pd.read_csv(d / "atac_human_Group_by_peaks.csv", nrows=0).columns.tolist()
spn_set = set(SPN_GROUPS)
spn_raw_cols = [c for c in hdr[1:] if canon_group(c) in spn_set]
peaks = pd.read_csv(d / "atac_human_Group_by_peaks.csv", usecols=spn_raw_cols)
peaks.columns = [canon_group(c) for c in peaks.columns]

PUB_4F_ORDER = [
    "STRd D1 Matrix SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D2 Striosome SPN",
    "STRv D1 SPN",
    "STRv D2 SPN",
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
]
spn_avail = [g for g in PUB_4F_ORDER if g in peaks.columns]

B = peaks[spn_avail].values.astype(bool)
jacc = pd.DataFrame(index=spn_avail, columns=spn_avail, dtype=float)
for i, gi in enumerate(spn_avail):
    for j, gj in enumerate(spn_avail):
        both = int(np.logical_and(B[:, i], B[:, j]).sum())
        either = int(np.logical_or(B[:, i], B[:, j]).sum())
        jacc.loc[gi, gj] = both / either if either > 0 else np.nan
jacc.to_csv(out / "fig4f_spn_jaccard.csv")

# 2. Compute UPGMA dendrogram on Jaccard distance (1 - Jaccard)
dist_mat = np.clip(1.0 - jacc.values, 0.0, 1.0)
np.fill_diagonal(dist_mat, 0.0)
Z = linkage(squareform(dist_mat), method="average")

n_spn = len(spn_avail)
name_of = {i: g for i, g in enumerate(spn_avail)}
first_pairs = set()
for step_i in range(len(Z)):
    c1, c2 = int(Z[step_i, 0]), int(Z[step_i, 1])
    if c1 < n_spn and c2 < n_spn:
        first_pairs.add(frozenset([name_of[c1], name_of[c2]]))

expected_pairs = {
    frozenset(["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"]),
    frozenset(["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"]),
    frozenset(["STRv D1 SPN", "STRv D2 SPN"]),
}
d1_d2_pair_within = expected_pairs.issubset(first_pairs)
j_smyd2_strio = float(jacc.loc["STR D2 SMYD2-HTR7 SPN", "STRd D2 Striosome SPN"])
j_smyd2_mat = float(jacc.loc["STR D2 SMYD2-HTR7 SPN", "STRd D2 Matrix SPN"])
j_smyd2_espn = float(jacc.loc["STR D2 SMYD2-HTR7 SPN", "STR D1D2 eSPN"])
smyd2_bridges = (j_smyd2_strio > j_smyd2_mat) and (j_smyd2_espn > 0.50)

# 3. Load Human snATAC-seq Harmony UMAP
umap_df = pd.read_csv(d / "atac_human_concatenated_peakmat_UMAP_harmony.csv")
grp_col = [c for c in umap_df.columns if "group" in c.lower()][0]
u1_col = [c for c in umap_df.columns if "umap" in c.lower() and ("1" in c or "_0" in c)][0]
u2_col = [c for c in umap_df.columns if "umap" in c.lower() and ("2" in c or "_1" in c)][0]
umap_df["Group_canon"] = umap_df[grp_col].astype(str).map(canon_group)
spn_u_full = umap_df[umap_df["Group_canon"].isin(spn_set)].copy()
n_total_atac = int(len(umap_df))
n_spn_atac = int(len(spn_u_full))

x_lo, x_hi = np.percentile(spn_u_full[u1_col], [0.5, 99.6])
y_lo, y_hi = np.percentile(spn_u_full[u2_col], [0.5, 99.6])
plot_groups = spn_set | {"OT ICj Granule"}
spn_u = umap_df[
    umap_df["Group_canon"].isin(plot_groups)
    & umap_df[u1_col].between(x_lo, x_hi)
    & umap_df[u2_col].between(y_lo, y_hi)
].copy()

spn_u = spn_u.sample(frac=1.0, random_state=rp_seed())

ux = spn_u[u2_col].values
uy = -spn_u[u1_col].values
ucols = spn_u["Group_canon"].map(lambda g: group_colors.get(g, "#c8963e")).values

# 4. Plot side-by-side UMAP + Dendrogram matching Figure 4F orientation & top-to-bottom leaf order
fig = plt.figure(figsize=(11.2, 5.2), dpi=200)
gs = fig.add_gridspec(
    1, 2, left=0.04, right=0.97, top=0.90, bottom=0.11, width_ratios=[1.25, 1.0], wspace=0.52
)
ax_u = fig.add_subplot(gs[0, 0])
ax_d = fig.add_subplot(gs[0, 1])

ax_u.scatter(ux, uy, c=ucols, s=0.14, alpha=0.58, edgecolors="none", rasterized=True)
ax_u.set_aspect("equal", adjustable="datalim")
ax_u.set_xticks([])
ax_u.set_yticks([])
for sp in ("top", "right", "left", "bottom"):
    ax_u.spines[sp].set_visible(False)

xl, xr = ax_u.get_xlim()
yb, yt = ax_u.get_ylim()
dx_l = 0.16 * (xr - xl)
dy_l = 0.22 * (yt - yb)
x0_a, y0_a = xl + 0.03 * (xr - xl), yb + 0.04 * (yt - yb)
ax_u.plot([x0_a, x0_a, x0_a + dx_l], [y0_a + dy_l, y0_a, y0_a], color="#333333", lw=1.0)
ax_u.text(x0_a + dx_l * 0.5, y0_a - 0.03 * (yt - yb), "UMAP-1", ha="center", va="top", fontsize=8.5)
ax_u.text(
    x0_a - 0.03 * (xr - xl),
    y0_a + dy_l * 0.5,
    "UMAP-2",
    ha="right",
    va="center",
    rotation=90,
    fontsize=8.5,
)

spn_only = spn_u[spn_u["Group_canon"].isin(spn_set)]
med_xy = spn_only.groupby("Group_canon").apply(
    lambda df: pd.Series({"x": float(df[u2_col].median()), "y": float(-df[u1_col].median())}),
    include_groups=False,
)
lobe_labels = [
    ("STRv D1 NUDAP eSPN", "STRv D1 NUDAP", (16, 18)),
    ("STR D1D2 eSPN", "STR D1D2 eSPN", (-24, -22)),
    ("STR D2 SMYD2-HTR7 SPN", "STR D2 SMYD2", (-14, 24)),
    ("STRv D1 SPN", "Ventral (D1+D2)", (-95, -4)),
    ("STRd D1 Matrix SPN", "STRd D1 (Mat+Strio)", (10, 26)),
    ("STRd D2 Matrix SPN", "STRd D2 (Mat+Strio)", (22, -10)),
]
for gkey, lbl, (ox, oy) in lobe_labels:
    if gkey in med_xy.index:
        mx, my = float(med_xy.loc[gkey, "x"]), float(med_xy.loc[gkey, "y"])
        ax_u.scatter([mx], [my], s=14, color="#111111", zorder=8)
        ax_u.annotate(
            lbl,
            (mx, my),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#111111",
            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=1.0),
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.7),
            zorder=9,
        )
ax_u.set_title(f"Human snATAC-seq SPN Harmony UMAP (n = {n_spn_atac:,})", fontsize=9.8)

Z_plot = Z.copy()
for row_i in range(len(Z_plot)):
    c1, c2 = int(Z_plot[row_i, 0]), int(Z_plot[row_i, 1])
    if {c1, c2} == {7, 8}:
        Z_plot[row_i, 0], Z_plot[row_i, 1] = 8, 7
    if c1 == 9 and c2 == 11:
        Z_plot[row_i, 0], Z_plot[row_i, 1] = 11, 9
dendrogram(
    Z_plot,
    labels=spn_avail,
    orientation="right",
    ax=ax_d,
    color_threshold=0.0,
    above_threshold_color="#222222",
    leaf_font_size=8.8,
)
ax_d.invert_yaxis()
leaf_labels = [lbl.get_text() for lbl in ax_d.get_yticklabels()]
yticks = ax_d.get_yticks()
xlim = ax_d.get_xlim()
ax_d.set_xlim(-0.06 * xlim[1], xlim[1] * 1.06)
ax_d.tick_params(axis="y", pad=18, length=0)
for yt_v, g in zip(yticks, leaf_labels):
    ax_d.scatter(
        [-0.025 * xlim[1]],
        [yt_v],
        s=110,
        marker="s",
        color=group_colors.get(g, "#888888"),
        edgecolors="#222222",
        lw=0.6,
        clip_on=False,
        zorder=6,
    )
ax_d.set_xlabel("Jaccard distance (1 - Jaccard)", fontsize=8.8)
ax_d.set_title("Human SPN cCRE Jaccard Dendrogram (UPGMA)", fontsize=9.8)
for sp in ("top", "right", "left"):
    ax_d.spines[sp].set_visible(False)

fig.savefig(out / "fig4f.png", dpi=200)
plt.close(fig)

metrics = {
    "n_spn_groups": len(spn_avail),
    "n_human_peaks": int(len(peaks)),
    "n_total_atac_nuclei": n_total_atac,
    "n_spn_atac_nuclei": n_spn_atac,
    "jaccard_d1mat_d2mat": round(float(jacc.loc["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"]), 4),
    "jaccard_d1strio_d2strio": round(
        float(jacc.loc["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"]), 4
    ),
    "jaccard_strvd1_strvd2": round(float(jacc.loc["STRv D1 SPN", "STRv D2 SPN"]), 4),
    "jaccard_d1mat_d1strio": round(
        float(jacc.loc["STRd D1 Matrix SPN", "STRd D1 Striosome SPN"]), 4
    ),
    "jaccard_smyd2_d2strio": round(j_smyd2_strio, 4),
    "jaccard_smyd2_d2mat": round(j_smyd2_mat, 4),
    "jaccard_smyd2_espn": round(j_smyd2_espn, 4),
    "d1_d2_pair_within_compartments_in_dendrogram": bool(d1_d2_pair_within),
    "smyd2_bridges_striosome_and_espn": bool(smyd2_bridges),
}
write_metrics(metrics)
print(metrics)
