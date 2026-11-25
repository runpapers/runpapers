# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "anndata>=0.10", "matplotlib>=3.8"]
# ///
"""Figure 3A: Primate vs. mouse basal ganglia cell sampling distributions, 44-Group x mouse
supertype homology heatmap, and 57-gene macaque-mouse conserved marker dot-pie chart.

Streams HMBA-10xMultiome-BG-Cross-Species-log2.h5ad (1.90M nuclei) and Mouse WMB-10Xv3
STR/PAL/MB/OLF expression matrices (4.04M cells) to compute:
  1. Per-library primate-to-mouse BG sampling fold-change distributions across all 44 neuronal
     Groups (an open-data library-replicate analogue of Milo's design="~study" analysis).
  2. Diagonally ordered 44-Group x mouse WMB supertype cross-species similarity heatmap
     (z-scored 2,000-HVG ortholog Pearson correlation, including OB and IP Groups).
  3. 57-gene macaque vs. matched-mouse conserved marker split-semicircle dot-pie chart.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr

from bg_spatial import (
    ALL_GROUP_ORDER,
    CLASSICAL_SPN_GROUPS,
    FIG3A_MARKER_GENES,
    FIG3B_MOUSE_SPN_SUPERTYPES,
    NEURONAL_GROUP_ORDER,
    TABLE_S12_CURATED_MOUSE,
    compute_primate_mouse_homology,
    load_group_colors,
    out_dir,
    write_metrics,
)

res = compute_primate_mouse_homology()
sim_df = res["sim_df"]
primate_cnt = res["primate_cnt"]
mouse_cnt = res["mouse_cnt"]
mouse_bg_cnt = res["mouse_bg_cnt"]
mouse_bg_total = int(res["mouse_bg_total_cells"])
pg_lib = res["primate_group_lib_counts"]
p_lib_tot = res["primate_lib_totals"]
mac_mean = res["macaque_marker_mean"]
mac_pct = res["macaque_marker_pct"]
mus_mean = res["mouse_marker_mean"]
mus_pct = res["mouse_marker_pct"]
st_to_sub = res["mouse_st_to_subclass"]
group_colors = load_group_colors()

# Save full 61-Group similarity matrix
sim_df.to_csv(out_dir() / "fig3a_primate_mouse_similarity.csv")

# Evaluate Table S12 concordance and per-library primate-vs-mouse BG sampling fold changes across all 61 Groups
top_all = sim_df.idxmax(axis=1)
n_curated = 0
n_exact_st = 0
n_concordant = 0
hom_rows = []
lib_fc_by_group: dict[str, np.ndarray] = {}

for g in ALL_GROUP_ORDER:
    best_st = str(top_all[g])
    best_r = float(sim_df.loc[g, best_st])
    best_sub = str(st_to_sub.get(best_st, ""))
    p_n = int(primate_cnt[g])
    m_n_all = int(mouse_cnt.get(best_st, 0))
    m_n_bg = int(mouse_bg_cnt.get(best_st, 0))

    # Per-library sampling fold change: primate library proportion of Group g divided by
    # Mouse WMB BG (STR+PAL+MB) global proportion of its top-1 matched mouse supertype.
    m_bg_prop = float(m_n_bg + 1) / float(max(mouse_bg_total, 1))
    if g in pg_lib.index.get_level_values(0):
        sub_g = pg_lib.loc[g]
        sub_g_filt = sub_g[sub_g >= 5]
        if len(sub_g_filt) < 3:
            sub_g_filt = sub_g
        lib_props = sub_g_filt / p_lib_tot.reindex(sub_g_filt.index)
        fc_vals = (lib_props.values / m_bg_prop).astype(np.float64)
    else:
        fc_vals = np.array([float(p_n) / float(max(m_n_bg, 1))], dtype=np.float64)
    lib_fc_by_group[g] = fc_vals

    med_lib_fc = float(np.median(fc_vals))
    q25_lib_fc = float(np.percentile(fc_vals, 25))
    q75_lib_fc = float(np.percentile(fc_vals, 75))
    raw_fc_bg = float(p_n / max(m_n_bg, 1))

    cur_subs, cur_sts = TABLE_S12_CURATED_MOUSE.get(g, ([], []))
    exact_hit = False
    sub_hit = False
    if cur_subs or cur_sts:
        n_curated += 1
        exact_hit = any(best_st == s or s in best_st for s in cur_sts)
        sub_hit = any(s.lower() in best_sub.lower() for s in cur_subs)
        if exact_hit:
            n_exact_st += 1
        if exact_hit or sub_hit:
            n_concordant += 1

    hom_rows.append(
        {
            "Group": g,
            "best_mouse_supertype": best_st,
            "best_mouse_subclass": best_sub,
            "similarity_r": round(best_r, 4),
            "primate_cells": p_n,
            "n_primate_libraries": int(len(fc_vals)),
            "mouse_bg_cells_top_supertype": m_n_bg,
            "mouse_all_cells_top_supertype": m_n_all,
            "median_library_fc_primate_vs_mouse_bg": round(med_lib_fc, 3),
            "q25_library_fc_primate_vs_mouse_bg": round(q25_lib_fc, 3),
            "q75_library_fc_primate_vs_mouse_bg": round(q75_lib_fc, 3),
            "raw_cell_ratio_primate_vs_mouse_bg": round(raw_fc_bg, 3),
            "table_s12_exact_supertype": exact_hit,
            "table_s12_concordant": bool(exact_hit or sub_hit),
        }
    )

hom_df = pd.DataFrame(hom_rows).set_index("Group")
hom_df.to_csv(out_dir() / "fig3a_homology_and_sampling.csv")
concordance_pct = round(100.0 * n_concordant / max(n_curated, 1), 2)

# ---- Middle heatmap: ALL 44 neuronal Groups (including OB and IP) x diagonally ordered mouse supertypes ----
sim_neur = sim_df.loc[NEURONAL_GROUP_ORDER].copy()
spn_cols = [c for c in FIG3B_MOUSE_SPN_SUPERTYPES if c in sim_neur.columns]
spn_set = set(spn_cols)

# Collect top matched non-SPN mouse supertypes (top-2 per Group plus up to top-4 with r >= 0.30)
cand_non_spn: set[str] = set()
for g in NEURONAL_GROUP_ORDER:
    row_non_spn = sim_neur.loc[g].drop(labels=spn_cols, errors="ignore")
    cand_non_spn.update(row_non_spn.nlargest(2).index.tolist())
    cand_non_spn.update([c for c in row_non_spn.nlargest(4).index.tolist() if row_non_spn[c] >= 0.30])


def _col_diag_key(col_name: str) -> tuple[int, float]:
    vals = sim_neur[col_name].values
    best_row = int(np.argmax(vals))
    return (best_row, -float(vals[best_row]))


ordered_cols = spn_cols + sorted(cand_non_spn, key=_col_diag_key)
sim_plot = sim_neur[ordered_cols].copy()
peak_col_idx = [int(np.argmax(sim_plot.iloc[i].values)) for i in range(len(NEURONAL_GROUP_ORDER))]
diag_rho = float(spearmanr(np.arange(len(NEURONAL_GROUP_ORDER)), peak_col_idx).statistic)

# ---- Right panel: 57-gene Macaque vs. matched-Mouse dot-pie across ALL 44 neuronal Groups ----
marker_rows = []
mac_vals_all, mus_vals_all = [], []
mac_norm_mat = np.zeros((len(NEURONAL_GROUP_ORDER), len(FIG3A_MARKER_GENES)), dtype=np.float64)
mac_pct_mat = np.zeros_like(mac_norm_mat)
mus_norm_mat = np.full_like(mac_norm_mat, np.nan)
mus_pct_mat = np.full_like(mac_norm_mat, np.nan)

mac_sub_mean = mac_mean.loc[NEURONAL_GROUP_ORDER, FIG3A_MARKER_GENES].fillna(0.0)
mac_sub_pct = mac_pct.loc[NEURONAL_GROUP_ORDER, FIG3A_MARKER_GENES].fillna(0.0)

mus_matched_mean = pd.DataFrame(
    [mus_mean.loc[top_all[g], FIG3A_MARKER_GENES].values for g in NEURONAL_GROUP_ORDER],
    index=NEURONAL_GROUP_ORDER,
    columns=FIG3A_MARKER_GENES,
)
mus_matched_pct = pd.DataFrame(
    [mus_pct.loc[top_all[g], FIG3A_MARKER_GENES].values for g in NEURONAL_GROUP_ORDER],
    index=NEURONAL_GROUP_ORDER,
    columns=FIG3A_MARKER_GENES,
)

for j, gene in enumerate(FIG3A_MARKER_GENES):
    m_col = mac_sub_mean[gene].values
    m_max = max(float(np.nanmax(m_col)), 1e-6)
    mac_norm_mat[:, j] = m_col / m_max
    mac_pct_mat[:, j] = mac_sub_pct[gene].values

    u_col = mus_matched_mean[gene].values
    if np.isfinite(u_col).any() and np.nanmax(u_col) > 0:
        u_max = float(np.nanmax(u_col))
        mus_norm_mat[:, j] = u_col / u_max
        mus_pct_mat[:, j] = mus_matched_pct[gene].values
        ok = np.isfinite(mus_norm_mat[:, j])
        mac_vals_all.extend(mac_norm_mat[ok, j].tolist())
        mus_vals_all.extend(mus_norm_mat[ok, j].tolist())

    for i, g in enumerate(NEURONAL_GROUP_ORDER):
        marker_rows.append(
            {
                "Group": g,
                "gene": gene,
                "macaque_mean_log2": round(float(mac_sub_mean.iloc[i, j]), 4),
                "macaque_pct": round(float(mac_pct_mat[i, j]), 4),
                "mouse_supertype": str(top_all[g]),
                "mouse_mean_log2": (
                    round(float(mus_matched_mean.iloc[i, j]), 4)
                    if np.isfinite(mus_matched_mean.iloc[i, j])
                    else np.nan
                ),
                "mouse_pct": (
                    round(float(mus_pct_mat[i, j]), 4)
                    if np.isfinite(mus_pct_mat[i, j])
                    else np.nan
                ),
            }
        )

pd.DataFrame(marker_rows).to_csv(out_dir() / "fig3a_conserved_markers_macaque_mouse.csv", index=False)
marker_corr = float(np.corrcoef(mac_vals_all, mus_vals_all)[0, 1])

# ---- Render 3-column Figure 3A matching Cell VoR layout ----
fig = plt.figure(figsize=(19.8, 12.0), dpi=200)
gs = gridspec.GridSpec(
    2,
    3,
    height_ratios=[0.07, 0.93],
    width_ratios=[1.22, 3.0, 4.35],
    wspace=0.05,
    hspace=0.06,
)

ax_vio = fig.add_subplot(gs[1, 0])
ax_hm = fig.add_subplot(gs[1, 1], sharey=ax_vio)
ax_dot = fig.add_subplot(gs[1, 2], sharey=ax_vio)

n_rows = len(NEURONAL_GROUP_ORDER)
y_pos = np.arange(n_rows)
x_cap = 35.5

# 1. Left panel: Per-library horizontal violins of primate vs. mouse BG sampling fold change
# Subtle orange shading behind the 7 classical SPN Groups matching Figure 3B highlight
ax_vio.axhspan(-0.5, len(CLASSICAL_SPN_GROUPS) - 0.5, color="#fdebd0", alpha=0.65, zorder=0)
ax_vio.axvline(1.0, color="#c0392b", lw=0.95, ls="-", zorder=1)

for i, g in enumerate(NEURONAL_GROUP_ORDER):
    vals = lib_fc_by_group[g]
    col = group_colors.get(g, "#666666")
    med_v = float(np.median(vals))
    q25_v = float(np.percentile(vals, 25))
    q75_v = float(np.percentile(vals, 75))

    # Draw smooth horizontal violin from log1p-domain KDE mapped back to linear fold-change space
    # (evaluates unclipped distribution over [lo, hi] <= x_cap to avoid artificial boundary spikes)
    lo = max(0.0, float(np.percentile(vals, 2)))
    hi = min(x_cap, float(np.percentile(vals, 95)))
    if len(vals) >= 3 and np.std(np.log1p(vals)) > 1e-4 and hi > lo + 0.15:
        kde = gaussian_kde(np.log1p(vals))
        xg = np.linspace(lo, hi, 100)
        dens = kde(np.log1p(xg)) / (1.0 + xg)
        dmax = float(np.max(dens))
        if dmax > 0:
            half_h = 0.39 * (dens / dmax)
            ax_vio.fill_between(
                xg,
                i - half_h,
                i + half_h,
                facecolor=col,
                edgecolor="#333333",
                linewidth=0.45,
                alpha=0.92,
                zorder=3,
            )
    else:
        # Fallback compact bar when a Group has too few libraries for a KDE
        x_draw = min(med_v, x_cap)
        ax_vio.plot([max(0.0, q25_v), min(q75_v, x_cap)], [i, i], color="#333333", lw=1.4, zorder=3)
        ax_vio.scatter([x_draw], [i], s=22, color=col, edgecolor="#333333", linewidth=0.5, zorder=4)

    # Mark IQR and median inside violin; annotate exact median if > x_cap
    if med_v <= x_cap:
        ax_vio.plot([min(q25_v, x_cap), min(q75_v, x_cap)], [i, i], color="#222222", lw=0.85, zorder=4)
        ax_vio.plot([med_v, med_v], [i - 0.22, i + 0.22], color="#111111", lw=1.25, zorder=5)
    else:
        ax_vio.text(
            x_cap - 0.4,
            i,
            f"med {med_v:.0f}x >",
            ha="right",
            va="center",
            fontsize=5.8,
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.5},
            zorder=6,
        )

ax_vio.set_yticks(y_pos)
ax_vio.set_yticklabels(NEURONAL_GROUP_ORDER, fontsize=7.5)
ax_vio.set_xlim(-0.8, 36.5)
ax_vio.set_xticks([0, 10, 20, 30])
ax_vio.xaxis.tick_top()
ax_vio.xaxis.set_label_position("top")
ax_vio.set_xlabel("Primate vs. mouse BG\nsampling (per-library FC)", fontsize=8.4, labelpad=6)
ax_vio.spines["right"].set_visible(False)
ax_vio.spines["bottom"].set_visible(False)
ax_vio.set_ylim(-0.6, n_rows - 0.4)

# 2. Center panel: Diagonally ordered Similarity heatmap (Greys, Pearson r in [0, 0.65])
hm_vmax = 0.65
hm_vals = np.clip(sim_plot.values, 0.0, hm_vmax)
cmap_hm = plt.get_cmap("Greys")
im = ax_hm.imshow(
    hm_vals,
    aspect="auto",
    origin="lower",
    cmap=cmap_hm,
    vmin=0.0,
    vmax=hm_vmax,
    interpolation="nearest",
)
# Orange highlight box around the 7 classical SPN Groups x 14 mouse SPN supertypes (zoomed in Figure 3B)
n_spn_cols = len(spn_cols)
rect = patches.Rectangle(
    (-0.5, -0.5),
    n_spn_cols,
    len(CLASSICAL_SPN_GROUPS),
    linewidth=1.6,
    edgecolor="#e67e22",
    facecolor="none",
)
ax_hm.add_patch(rect)
ax_hm.set_xlabel(f"Mouse Supertype (n = {len(ordered_cols)}, ordered by best match)", fontsize=8.8, labelpad=6)
ax_hm.set_xticks([])
plt.setp(ax_hm.get_yticklabels(), visible=False)
ax_hm.tick_params(axis="y", length=0)

# Similarity colorbar in top-center slot (honest numeric ticks)
ax_c1 = fig.add_subplot(gs[0, 1])
ax_c1.axis("off")
cax_sim = ax_c1.inset_axes([0.58, 0.15, 0.36, 0.32])
cb_sim = fig.colorbar(im, cax=cax_sim, orientation="horizontal")
cb_sim.set_ticks([0.0, 0.325, hm_vmax])
cb_sim.set_ticklabels(["0", "0.33", f"{hm_vmax:.2f}"])
cb_sim.ax.tick_params(labelsize=7.3)
cax_sim.set_title("Similarity (Pearson r)", fontsize=8.3, pad=3)

# 3. Right panel: Split-semicircle dot-pie chart (Bottom = Macaque Blues, Top = Mouse Oranges)
cmap_mac = matplotlib.colormaps["Blues"]
cmap_mus = matplotlib.colormaps["Oranges"]
n_genes = len(FIG3A_MARKER_GENES)

fig.subplots_adjust(left=0.145, right=0.985, top=0.95, bottom=0.09)
bbox_dot = ax_dot.get_position()
fig_w, fig_h = fig.get_size_inches()
px_per_x = (bbox_dot.width * fig_w) / (n_genes + 0.4)
px_per_y = (bbox_dot.height * fig_h) / (n_rows + 0.2)
r_y_max = 0.42
r_x_max = r_y_max * (px_per_y / px_per_x)
angles_top = np.linspace(0.0, np.pi, 24)
angles_bot = np.linspace(np.pi, 2.0 * np.pi, 24)

for i in range(n_rows):
    for j in range(n_genes):
        p_mac = float(mac_pct_mat[i, j])
        if p_mac >= 0.05:
            scale = np.sqrt(min(p_mac, 1.0))
            rx, ry = r_x_max * scale, r_y_max * scale
            verts = np.column_stack([j + rx * np.cos(angles_bot), i + ry * np.sin(angles_bot)])
            col_mac = cmap_mac(0.15 + 0.85 * float(mac_norm_mat[i, j]))
            ax_dot.add_patch(patches.Polygon(verts, closed=True, facecolor=col_mac, edgecolor="none"))
        p_mus = float(mus_pct_mat[i, j]) if np.isfinite(mus_pct_mat[i, j]) else 0.0
        if p_mus >= 0.05 and np.isfinite(mus_norm_mat[i, j]):
            scale = np.sqrt(min(p_mus, 1.0))
            rx, ry = r_x_max * scale, r_y_max * scale
            verts = np.column_stack([j + rx * np.cos(angles_top), i + ry * np.sin(angles_top)])
            col_mus = cmap_mus(0.15 + 0.85 * float(mus_norm_mat[i, j]))
            ax_dot.add_patch(patches.Polygon(verts, closed=True, facecolor=col_mus, edgecolor="none"))

ax_dot.set_xlim(-0.7, n_genes - 0.3)
ax_dot.set_xticks(np.arange(n_genes))
ax_dot.set_xticklabels(FIG3A_MARKER_GENES, rotation=90, fontsize=6.5)
plt.setp(ax_dot.get_yticklabels(), visible=False)
ax_dot.tick_params(axis="y", length=0)
ax_dot.set_facecolor("white")

# Legends in top-right slot (explicit 0..1 limits so Proportion never overlaps colorbars)
ax_c2 = fig.add_subplot(gs[0, 2])
ax_c2.set_xlim(0.0, 1.0)
ax_c2.set_ylim(0.0, 1.0)
ax_c2.axis("off")
for idx_p, prop_v in enumerate([0.25, 0.5, 1.0]):
    ax_c2.scatter([0.08], [0.72 - idx_p * 0.28], s=(prop_v * 58), color="#888888")
    ax_c2.text(0.12, 0.72 - idx_p * 0.28, f"{prop_v}", va="center", fontsize=7.5)
ax_c2.text(0.10, 0.96, "Proportion", ha="center", va="bottom", fontsize=8.5)

cax_mac = ax_c2.inset_axes([0.30, 0.18, 0.26, 0.30])
sm_mac = cm.ScalarMappable(cmap=cmap_mac, norm=plt.Normalize(0, 1))
cb_mac = fig.colorbar(sm_mac, cax=cax_mac, orientation="horizontal")
cb_mac.set_ticks([0, 1])
cb_mac.ax.tick_params(labelsize=7.5)
cax_mac.set_title("Macaque (bottom half)", fontsize=8, pad=3)

cax_mus = ax_c2.inset_axes([0.66, 0.18, 0.26, 0.30])
sm_mus = cm.ScalarMappable(cmap=cmap_mus, norm=plt.Normalize(0, 1))
cb_mus = fig.colorbar(sm_mus, cax=cax_mus, orientation="horizontal")
cb_mus.set_ticks([0, 1])
cb_mus.ax.tick_params(labelsize=7.5)
cax_mus.set_title("Mouse (top half)", fontsize=8, pad=3)

fig.savefig(out_dir() / "fig3a.png", dpi=200)
plt.close(fig)

med_fc = float(hom_df["median_library_fc_primate_vs_mouse_bg"].median())
med_fc_neuronal = float(hom_df.loc[NEURONAL_GROUP_ORDER, "median_library_fc_primate_vs_mouse_bg"].median())

metrics = {
    "n_shared_orthologs": int(res["n_shared_orthologs"]),
    "n_mouse_supertypes_ge50": int(sim_df.shape[1]),
    "n_mouse_supertypes_plotted": int(len(ordered_cols)),
    "n_neuronal_groups_plotted": int(len(NEURONAL_GROUP_ORDER)),
    "n_marker_genes_plotted": int(len(FIG3A_MARKER_GENES)),
    "heatmap_diagonal_spearman_rho": round(diag_rho, 4),
    "median_primate_vs_mouse_sampling_fc": round(med_fc, 4),
    "median_primate_vs_mouse_sampling_fc_neuronal": round(med_fc_neuronal, 4),
    "primate_exceeds_mouse_sampling_depth": bool(med_fc > 1.0 and med_fc_neuronal > 1.0),
    "n_curated_groups_table_s12": int(n_curated),
    "n_exact_supertype_matches_table_s12": int(n_exact_st),
    "n_concordant_groups_table_s12": int(n_concordant),
    "homology_concordance_pct_with_table_s12": concordance_pct,
    "homology_concordance_ge_85pct_table_s12": bool(concordance_pct >= 85.0),
    "conserved_marker_macaque_mouse_pearson_r": round(marker_corr, 4),
    "conserved_marker_macaque_mouse_corr_positive": bool(marker_corr > 0.5),
}
write_metrics(metrics)
print(metrics)
