# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8"]
# ///
"""Figure 6F (Macaque): Patch-seq intrinsic electrophysiology across six striatal SPN Groups.

Reproduces the macaque Rheobase (pA) and 3 dB cutoff frequency (Hz) boxplots from published Figure 6F
using the open Allen Brain Cell Atlas HMBA-Macaque-PatchSeq (20260228) feature tables. Preprint Group
labels in mmc_results.csv are joined by stable CS20250428_GROUP_* accession IDs to the Cell 2026
nomenclature in cluster_annotation_term.csv. Mouse BG Patch-seq recordings shown alongside macaque in
published Figure 6F (Budzillo et al. 2026, DANDI:001971) currently have 0 publicly released files."""
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon
from matplotlib.ticker import LogLocator, NullFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from bg_atlas import data_dir, group_id_to_name, group_order, out_dir, write_metrics

SPN6 = [
    "STR D2 SMYD2-HTR7 SPN",
    "STR D1D2 eSPN",
    "STRd D2 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D1 Matrix SPN",
]
SHORT_LABELS = {
    "STR D2 SMYD2-HTR7 SPN": "STR D2 SMYD2",
    "STR D1D2 eSPN": "STR D1D2 eSPN",
    "STRd D2 Striosome SPN": "STRd D2 Striosome",
    "STRd D2 Matrix SPN": "STRd D2 Matrix",
    "STRd D1 Striosome SPN": "STRd D1 Striosome",
    "STRd D1 Matrix SPN": "STRd D1 Matrix",
}
CANONICAL = [
    "STRd D2 Striosome SPN",
    "STRd D2 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRd D1 Matrix SPN",
]

# Stylized walking macaque silhouette polygon in normalized [0, 1] x [0, 1] icon coordinates
MACAQUE_SILHOUETTE = np.array([
    [0.14, 0.85], [0.18, 0.92], [0.25, 0.93], [0.33, 0.88], [0.43, 0.83],
    [0.54, 0.78], [0.65, 0.73], [0.76, 0.67], [0.85, 0.61], [0.91, 0.52],
    [0.95, 0.40], [0.96, 0.28], [0.94, 0.16], [0.90, 0.08], [0.87, 0.09],
    [0.90, 0.19], [0.91, 0.31], [0.89, 0.43], [0.84, 0.51], [0.76, 0.56],
    [0.72, 0.53], [0.73, 0.41], [0.76, 0.27], [0.81, 0.14], [0.83, 0.06],
    [0.78, 0.05], [0.74, 0.13], [0.68, 0.26], [0.64, 0.39], [0.60, 0.46],
    [0.57, 0.36], [0.58, 0.22], [0.61, 0.12], [0.57, 0.11], [0.52, 0.21],
    [0.51, 0.36], [0.52, 0.48], [0.44, 0.51], [0.36, 0.54], [0.32, 0.47],
    [0.34, 0.34], [0.35, 0.20], [0.31, 0.14], [0.27, 0.16], [0.29, 0.27],
    [0.26, 0.42], [0.23, 0.53], [0.18, 0.44], [0.12, 0.32], [0.06, 0.22],
    [0.03, 0.24], [0.08, 0.35], [0.15, 0.49], [0.20, 0.60], [0.18, 0.68],
    [0.14, 0.72], [0.11, 0.76], [0.13, 0.80],
], dtype=float)


def draw_macaque_icon(ax, bounds=(0.74, 0.78, 0.24, 0.20)):
    """Draw a clean vector macaque silhouette in the top-right corner of a panel."""
    iax = ax.inset_axes(bounds, transform=ax.transAxes)
    iax.add_patch(Polygon(MACAQUE_SILHOUETTE, closed=True, facecolor="#111111", edgecolor="none"))
    iax.set_xlim(0.0, 1.0)
    iax.set_ylim(0.0, 1.0)
    iax.set_aspect("equal")
    iax.axis("off")


d = data_dir()
pm = pd.read_csv(d / "macaque_patchseq_cell_metadata.csv")
mmc = pd.read_csv(d / "macaque_patchseq_mmc_results.csv")
lsq = pd.read_csv(d / "macaque_patchseq_cross_sweep_long_square_features.csv")
chp = pd.read_csv(d / "macaque_patchseq_chrip_features.csv")

id2name = group_id_to_name()
_, grp_colors = group_order()
grp_colors = dict(grp_colors)
grp_colors["STR D2 SMYD2-HTR7 SPN"] = "#54278f"

df = pm.merge(mmc[["cell_label", "Group_label", "Group_name"]], on="cell_label", how="left", validate="one_to_one")
df["Group"] = df["Group_label"].map(id2name)
if df["Group"].isna().any():
    raise ValueError(f"Unmapped Group_label values in macaque Patch-seq: {df.loc[df['Group'].isna(), 'Group_label'].unique()}")
df = df.merge(lsq[["cell_label", "rheobase_i", "input_resistance_ss"]], on="cell_label", how="left", validate="one_to_one")
df = df.merge(chp[["cell_label", "3db_freq_chirp"]], on="cell_label", how="left", validate="one_to_one")

sub = df[df["Group"].isin(SPN6)].copy()
sub[["cell_label", "donor_label", "Group_label", "Group", "rheobase_i", "3db_freq_chirp", "input_resistance_ss"]].to_csv(
    out_dir() / "fig6f_macaque_patchseq.csv", index=False
)

summary_rows = []
for g in SPN6:
    sg = sub[sub["Group"] == g]
    rv = sg["rheobase_i"].dropna()
    cv = sg["3db_freq_chirp"].dropna()
    summary_rows.append({
        "Group": g,
        "n_mapped": int(len(sg)),
        "n_donors": int(sg["donor_label"].nunique()),
        "n_rheobase": int(len(rv)),
        "median_rheobase_pA": round(float(rv.median()), 2),
        "n_3db": int(len(cv)),
        "median_3db_Hz": round(float(cv.median()), 3),
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(out_dir() / "fig6f_summary.csv", index=False)

smyd = sub[sub["Group"] == "STR D2 SMYD2-HTR7 SPN"]
canon = sub[sub["Group"].isin(CANONICAL)]
_, p_rheo = stats.mannwhitneyu(smyd["rheobase_i"].dropna(), canon["rheobase_i"].dropna(), alternative="less")
_, p_3db = stats.mannwhitneyu(smyd["3db_freq_chirp"].dropna(), canon["3db_freq_chirp"].dropna(), alternative="less")

med_rheo = dict(zip(summary_df["Group"], summary_df["median_rheobase_pA"]))
med_3db = dict(zip(summary_df["Group"], summary_df["median_3db_Hz"]))

m = {
    "n_smyd2_mapped": int(len(smyd)),
    "n_smyd2_donors": int(smyd["donor_label"].nunique()),
    "n_smyd2_rheobase": int(smyd["rheobase_i"].notna().sum()),
    "n_smyd2_3db": int(smyd["3db_freq_chirp"].notna().sum()),
    "median_rheobase_smyd2_pa": float(med_rheo["STR D2 SMYD2-HTR7 SPN"]),
    "median_rheobase_espn_pa": float(med_rheo["STR D1D2 eSPN"]),
    "median_rheobase_canonical_min_pa": float(min(med_rheo[g] for g in CANONICAL)),
    "median_3db_smyd2_hz": float(med_3db["STR D2 SMYD2-HTR7 SPN"]),
    "median_3db_espn_hz": float(med_3db["STR D1D2 eSPN"]),
    "median_3db_canonical_min_hz": float(min(med_3db[g] for g in CANONICAL)),
    "smyd2_lowest_rheobase": bool(min(med_rheo, key=med_rheo.get) == "STR D2 SMYD2-HTR7 SPN"),
    "smyd2_lowest_3db": bool(min(med_3db, key=med_3db.get) == "STR D2 SMYD2-HTR7 SPN"),
    "mw_p_rheobase_smyd2_vs_canonical": float(p_rheo),
    "mw_p_3db_smyd2_vs_canonical": float(p_3db),
    "rheobase_sig_lt_005": bool(p_rheo < 0.05),
    "cutoff_3db_sig_lt_005": bool(p_3db < 0.05),
}

# Plot matching published Figure 6F layout (Macaque Rheobase and 3dB Cutoff columns)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
y_pos = np.arange(len(SPN6))

for ax_idx, (col, title, is_log) in enumerate([
    ("rheobase_i", "Rheobase (pA)", False),
    ("3db_freq_chirp", "3dB Cutoff (Hz)", True),
]):
    ax = axes[ax_idx]
    ax.set_facecolor("#f7f7f7")
    for i, g in enumerate(SPN6):
        vals = sub.loc[sub["Group"] == g, col].dropna().values
        color = grp_colors[g]
        bp_kwargs = (
            {"orientation": "horizontal"}
            if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
            else {"vert": False}
        )
        ax.boxplot(
            vals,
            positions=[i],
            widths=0.62,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor="none", edgecolor=color, linewidth=1.35),
            medianprops=dict(color=color, linewidth=1.5),
            whiskerprops=dict(color=color, linewidth=1.15),
            capprops=dict(color=color, linewidth=1.15),
            zorder=4,
            **bp_kwargs,
        )
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(
            vals, np.full(len(vals), i) + jitter,
            s=12, color="#4a4a4a", alpha=0.52, edgecolors="none", zorder=3,
        )
    if is_log:
        ax.set_xscale("log")
        ax.set_xlim(3.5, 45.0)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlim(-25, 650)
        ax.set_xticks([0, 200, 400, 600])
    ax.set_ylim(len(SPN6) - 0.35, -0.65)
    ax.set_title(title, fontsize=11.0, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="both", labelsize=10.0, length=3.5, width=0.9)
    draw_macaque_icon(ax, bounds=(0.73, 0.77, 0.25, 0.21))

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([SHORT_LABELS[g] for g in SPN6], fontsize=10.2)
for tick, g in zip(axes[0].get_yticklabels(), SPN6):
    if g == "STR D2 SMYD2-HTR7 SPN":
        tick.set_color("#54278f")
        tick.set_fontweight("bold")
    elif g == "STRd D2 Matrix SPN":
        tick.set_color("#5b8fc9")
        tick.set_fontweight("bold")

fig.subplots_adjust(left=0.27, right=0.97, top=0.87, bottom=0.18, wspace=0.20)
fig.text(
    0.50, 0.020,
    "Macaque Patch-seq: ABC Atlas HMBA-Macaque-PatchSeq (20260228; 1 STRd D1 Matrix outlier at 1020 pA above 650 pA axis).\n"
    "Mouse BG Patch-seq (Budzillo et al. 2026, DANDI:001971) has 0 publicly released files and is omitted.",
    ha="center", va="bottom", fontsize=7.0, color="#555555",
)
fig.savefig(out_dir() / "fig6f.png", dpi=200)
plt.close(fig)
write_metrics(m)
print(m)
