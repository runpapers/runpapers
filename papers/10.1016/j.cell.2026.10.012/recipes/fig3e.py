# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Figure 3E: Four-species spatial localization of OB FRMD7 GABA and OB Dopa-GABA
across Human MERSCOPE, Macaque MERSCOPE, Marmoset Xenium, and Mouse MERFISH
(anterior striatal hemisphere plus Mouse Olfactory Bulb inset).

Follows the authors' spatial QC and mapping filter (BG_HMBA_Spatial data_utils.py):
  abc_atlas_visualization == True & Group_entropy <= 0.7 & hierarchy_consistent == True
Uses rotated midline-left / dorsal-up coordinates (marmoset_xenium_rotated_coordinates.csv,
invert_y=False) for Marmoset Xenium, faint grey backdrop (#ebebeb) for any QC-passing
non-BG / unmapped slide tissue behind muted official taxonomy colors across all four species,
and exact coronal planes matched to published Figure 3E (Human H22.30.001.CX.16.Plane.05,
Macaque QM23.50.001.CX.43.Plane.05, Marmoset CJ23.56.004.CX.42.Plane.03, Mouse .52/.69).
Note: The public ABC Atlas 20261101 primate spatial releases pre-crop non-BG outer cortical
tissue (qc_pass == True & ~abc_atlas_visualization == 0 across all three primate releases).
"""
import gc
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bg_spatial import canon_group, data_dir, load_group_colors, out_dir, write_metrics

RP_SEED = int(os.environ.get("RP_SEED", "0"))

OB_PRIMATE_COLORS = {
    "OB FRMD7 GABA": "#3b73b9",
    "OB Dopa-GABA": "#b84094",
}

OB_MOUSE_SUBCLASSES = [
    ("044 OB Dopa-Gaba", "OB Dopa-GABA", "#b84094"),
    ("042 OB-out Frmd7 Gaba", "OB-out FRMD7 GABA", "#2c3e99"),
    ("041 OB-in Frmd7 Gaba", "OB-in FRMD7 GABA", "#4b86c5"),
    ("043 OB-mi Frmd7 Gaba", "OB-mi FRMD7 GABA", "#9ecae1"),
]

# Author spatial mapping filter (BG_HMBA_Spatial data_utils.py)
GROUP_ENTROPY_MAX = 0.70

# Exact coronal planes matching published Figure 3E
PUBLISHED_PRIMATE_PLANES = {
    "Human": "H22.30.001.CX.16.Plane.05",
    "Macaque": "QM23.50.001.CX.43.Plane.05",
    "Marmoset": "CJ23.56.004.CX.42.Plane.03",
}
PUBLISHED_MOUSE_STR_SECTION = "C57BL6J-638850.52"
PUBLISHED_MOUSE_OB_SECTION = "C57BL6J-638850.69"


def mute_hex(hex_color: str, blend: float = 0.62) -> str:
    """Desaturate/lighten a hex color toward white for muted anatomical backdrop."""
    try:
        rgb = np.array(mcolors.to_rgb(hex_color))
    except Exception:
        rgb = np.array([0.82, 0.82, 0.82])
    muted = rgb * (1.0 - blend) + np.ones(3) * blend
    return mcolors.to_hex(np.clip(muted, 0.0, 1.0))


def load_primate_spatial_3e(prefix: str, use_rotated: bool = False) -> pd.DataFrame:
    """Load primate spatial metadata with ABC visualization, entropy, and coordinates."""
    d = data_dir()
    mm = pd.read_csv(
        d / f"{prefix}_mmc_results.csv",
        usecols=[
            "cell_label",
            "Group",
            "Group_entropy",
            "hierarchy_consistent",
        ],
        low_memory=False,
    )
    mm["Group"] = mm["Group"].map(canon_group)
    sl = pd.read_csv(
        d / f"{prefix}_slab_plane_coordinates.csv",
        usecols=["cell_label", "x_slab_mm", "y_slab_mm", "slab_plane_label"],
        low_memory=False,
    )
    cm = pd.read_csv(
        d / f"{prefix}_cell_metadata.csv",
        usecols=["cell_label", "brain_section_label", "qc_pass", "abc_atlas_visualization"],
        low_memory=False,
    )
    an = pd.read_csv(
        d / f"{prefix}_cell_anatomical_annotations.csv",
        usecols=["cell_label", "STR", "parcellation_term_symbol"],
        low_memory=False,
    )
    df = (
        mm.merge(sl, on="cell_label", how="left")
        .merge(cm, on="cell_label", how="left")
        .merge(an, on="cell_label", how="left")
    )
    if use_rotated:
        rot = pd.read_csv(
            d / "marmoset_xenium_rotated_coordinates.csv",
            usecols=["cell_label", "x_rotated_mm", "y_rotated_mm"],
            low_memory=False,
        )
        df = df.merge(rot, on="cell_label", how="left")
    return df


def find_interbulb_valley(x_vals: np.ndarray) -> float:
    """Locate the empty midline gap between left and right mouse olfactory bulbs."""
    q30, q70 = np.quantile(x_vals, [0.30, 0.70])
    mid = x_vals[(x_vals >= q30) & (x_vals <= q70)]
    if len(mid) < 10:
        return float(np.median(x_vals))
    hist, edges = np.histogram(mid, bins=80)
    idx = int(np.argmin(hist))
    return float(0.5 * (edges[idx] + edges[idx + 1]))


def densest_local_cluster_rel_y(
    fg_xy: np.ndarray,
    all_y: np.ndarray,
    radius_mm: float = 0.15,
) -> tuple[int, float]:
    """Find the densest local foreground cluster within radius_mm and return (count, relative_y in [0, 1])."""
    if len(fg_xy) == 0 or len(all_y) == 0:
        return 0, float("nan")
    dmat = np.sqrt(((fg_xy[:, None, :] - fg_xy[None, :, :]) ** 2).sum(axis=2))
    nbr_counts = (dmat <= radius_mm).sum(axis=1)
    best_idx = int(np.argmax(nbr_counts))
    best_count = int(nbr_counts[best_idx])
    cluster_y = float(fg_xy[dmat[best_idx] <= radius_mm, 1].mean())
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    rel_y = (cluster_y - y_min) / max(y_max - y_min, 1e-9)
    return best_count, rel_y


group_colors_raw = load_group_colors()
group_colors_muted = {canon_group(k): mute_hex(v, 0.62) for k, v in group_colors_raw.items()}
group_colors_muted["Adjacent"] = "#dcdcdc"

summary_rows = []
primate_panels = {}
marmoset_cluster_n_150um = 0
marmoset_cluster_rel_y = float("nan")
marmoset_outer_nonbg_n = 0

for sp_name, prefix, use_rot, invert_y in [
    ("Human", "human_merscope", False, True),
    ("Macaque", "macaque_merscope", False, True),
    ("Marmoset", "marmoset_xenium", True, False),
]:
    df = load_primate_spatial_3e(prefix, use_rotated=use_rot)
    xcol = "x_rotated_mm" if use_rot else "x_slab_mm"
    ycol = "y_rotated_mm" if use_rot else "y_slab_mm"

    viz_mask = df["abc_atlas_visualization"] == True
    filt_mask = viz_mask & (df["Group_entropy"] <= GROUP_ENTROPY_MAX) & (df["hierarchy_consistent"] == True)

    viz = df[viz_mask]
    filt = df[filt_mask].copy()

    ob_viz = viz[viz["Group"].isin(["OB Dopa-GABA", "OB FRMD7 GABA"])]
    ob = filt[filt["Group"].isin(["OB Dopa-GABA", "OB FRMD7 GABA"])]

    n_viz = int(len(viz))
    n_filt = int(len(filt))
    n_dopa_viz = int((ob_viz["Group"] == "OB Dopa-GABA").sum())
    n_frmd7_viz = int((ob_viz["Group"] == "OB FRMD7 GABA").sum())
    n_dopa = int((ob["Group"] == "OB Dopa-GABA").sum())
    n_frmd7 = int((ob["Group"] == "OB FRMD7 GABA").sum())
    n_str = int((ob["parcellation_term_symbol"] == "STR").sum())
    n_adj = int((ob["parcellation_term_symbol"] == "Basal ganglia and adjacent").sum())

    target_slab = PUBLISHED_PRIMATE_PLANES[sp_name]
    sec_mask = (df["slab_plane_label"] == target_slab) & df[xcol].notna() & df[ycol].notna()
    sec = df[sec_mask & filt_mask].copy()

    # Any QC-passing slide cells excluded from filtered BG cells (non-BG outer tissue or high-entropy)
    sec_outer_nonbg = df[sec_mask & (df["qc_pass"] == True) & (~viz_mask)]
    sec_backdrop = df[sec_mask & (df["qc_pass"] == True) & (~filt_mask)][[xcol, ycol]].copy()

    rng = np.random.default_rng(RP_SEED)
    if len(sec) > 140000:
        bg_idx = rng.choice(len(sec), size=140000, replace=False)
        bg = sec.iloc[bg_idx][[xcol, ycol, "Group"]].copy()
    else:
        bg = sec[[xcol, ycol, "Group"]].copy()

    if len(sec_backdrop) > 80000:
        bd_idx = rng.choice(len(sec_backdrop), size=80000, replace=False)
        sec_backdrop = sec_backdrop.iloc[bd_idx].copy()

    sec_ob = sec[sec["Group"].isin(["OB Dopa-GABA", "OB FRMD7 GABA"])][[xcol, ycol, "Group"]].copy()

    if sp_name == "Marmoset":
        marmoset_outer_nonbg_n = int(len(sec_outer_nonbg))
        frmd7_sec = sec_ob[sec_ob["Group"] == "OB FRMD7 GABA"]
        fg_xy = np.column_stack([
            frmd7_sec[xcol].values,
            -frmd7_sec[ycol].values if invert_y else frmd7_sec[ycol].values,
        ])
        sec_all_y = -sec[ycol].values if invert_y else sec[ycol].values
        marmoset_cluster_n_150um, marmoset_cluster_rel_y = densest_local_cluster_rel_y(
            fg_xy, sec_all_y, radius_mm=0.15
        )

    primate_panels[sp_name] = {
        "slab": target_slab,
        "backdrop": sec_backdrop,
        "bg": bg,
        "ob": sec_ob,
        "xcol": xcol,
        "ycol": ycol,
        "invert_y": invert_y,
    }

    summary_rows.append(
        {
            "species": sp_name,
            "total_viz_cells": n_viz,
            "total_filtered_cells": n_filt,
            "ob_dopa_gaba_viz": n_dopa_viz,
            "ob_frmd7_gaba_viz": n_frmd7_viz,
            "ob_dopa_gaba": n_dopa,
            "ob_frmd7_gaba": n_frmd7,
            "ob_total": n_dopa + n_frmd7,
            "ob_pct_of_total": round(100.0 * (n_dopa + n_frmd7) / max(n_filt, 1), 4),
            "ob_in_str_or_adjacent_pct": round(100.0 * (n_str + n_adj) / max(n_dopa + n_frmd7, 1), 2),
            "plotted_section": target_slab,
            "plotted_ob_dopa": int((sec_ob["Group"] == "OB Dopa-GABA").sum()),
            "plotted_ob_frmd7": int((sec_ob["Group"] == "OB FRMD7 GABA").sum()),
            "plotted_outer_nonbg_cells": int(len(sec_outer_nonbg)),
            "plotted_unmapped_qc_backdrop_cells": int(len(sec_backdrop)),
        }
    )
    del df, viz, filt, ob_viz, ob, sec, sec_outer_nonbg
    gc.collect()

# Mouse MERFISH (with official subclass_color for anatomical backdrop)
m_df = pd.read_csv(
    data_dir() / "mouse_merfish_cell_metadata.csv",
    usecols=["brain_section_label", "x", "y", "subclass", "subclass_color"],
    low_memory=False,
)
mouse_ob_keys = [k for k, _, _ in OB_MOUSE_SUBCLASSES]
m_ob = m_df[m_df["subclass"].isin(mouse_ob_keys)].copy()

# Identify striatal sections (>= 2,000 STR D1/D2 SPNs) vs olfactory bulb sections (>= 2,000 OB homologous cells)
spn_per_sec = m_df[m_df["subclass"].isin(["061 STR D1 Gaba", "062 STR D2 Gaba"])].groupby("brain_section_label").size()
str_secs = set(spn_per_sec[spn_per_sec >= 2000].index)
ob_per_sec = m_ob.groupby("brain_section_label").size()
ob_secs = set(ob_per_sec[ob_per_sec >= 2000].index)

m_ob_in_str = m_ob[m_ob["brain_section_label"].isin(str_secs)]
m_ob_in_ob = m_ob[m_ob["brain_section_label"].isin(ob_secs)]
n_mouse_ob_total = int(len(m_ob))
n_mouse_ob_str = int(len(m_ob_in_str))
n_mouse_ob_bulb = int(len(m_ob_in_ob))
mouse_ob_pct_str = 100.0 * n_mouse_ob_str / max(n_mouse_ob_total, 1)

tot_in_str_secs = int(m_df["brain_section_label"].isin(str_secs).sum())
tot_in_ob_secs = int(m_df["brain_section_label"].isin(ob_secs).sum())
frac_in_str = n_mouse_ob_str / max(tot_in_str_secs, 1)
frac_in_ob = n_mouse_ob_bulb / max(tot_in_ob_secs, 1)
mouse_ob_vs_str_fc = frac_in_ob / max(frac_in_str, 1e-12)

sc_color_map = m_df.drop_duplicates("subclass").set_index("subclass")["subclass_color"].to_dict()
mouse_muted_colors = {k: mute_hex(v, 0.70) for k, v in sc_color_map.items()}

msec_all = m_df[m_df["brain_section_label"] == PUBLISHED_MOUSE_STR_SECTION]
x_mid = float(0.5 * (msec_all["x"].min() + msec_all["x"].max()))
mh_all = msec_all[msec_all["x"] >= x_mid]
mh_ob = mh_all[mh_all["subclass"].isin(mouse_ob_keys)]

n_mouse_dopa = int((m_ob["subclass"] == "044 OB Dopa-Gaba").sum())
n_mouse_frmd7 = int(
    m_ob["subclass"].isin(["041 OB-in Frmd7 Gaba", "042 OB-out Frmd7 Gaba", "043 OB-mi Frmd7 Gaba"]).sum()
)
summary_rows.append(
    {
        "species": "Mouse",
        "total_viz_cells": int(len(m_df)),
        "total_filtered_cells": int(len(m_df)),
        "ob_dopa_gaba_viz": n_mouse_dopa,
        "ob_frmd7_gaba_viz": n_mouse_frmd7,
        "ob_dopa_gaba": n_mouse_dopa,
        "ob_frmd7_gaba": n_mouse_frmd7,
        "ob_total": n_mouse_ob_total,
        "ob_pct_of_total": round(100.0 * n_mouse_ob_total / max(len(m_df), 1), 4),
        "ob_in_str_or_adjacent_pct": round(mouse_ob_pct_str, 2),
        "plotted_section": f"{PUBLISHED_MOUSE_STR_SECTION} (STR) + {PUBLISHED_MOUSE_OB_SECTION} (OB inset)",
        "plotted_ob_dopa": int((mh_ob["subclass"] == "044 OB Dopa-Gaba").sum()),
        "plotted_ob_frmd7": int(
            mh_ob["subclass"].isin(["041 OB-in Frmd7 Gaba", "042 OB-out Frmd7 Gaba", "043 OB-mi Frmd7 Gaba"]).sum()
        ),
        "plotted_outer_nonbg_cells": 0,
        "plotted_unmapped_qc_backdrop_cells": 0,
    }
)
pd.DataFrame(summary_rows).to_csv(out_dir() / "fig3e_4species_ob_summary.csv", index=False)

# ---- Render 2x2 four-species Figure 3E matching Cell 2026 layout ----
fig, axes = plt.subplots(2, 2, figsize=(11.8, 11.4), dpi=200)
panel_order = [("Human", axes[0, 0]), ("Macaque", axes[0, 1]), ("Marmoset", axes[1, 0])]

for sp_name, ax in panel_order:
    p = primate_panels[sp_name]
    bd = p["backdrop"]
    bg = p["bg"]
    ob_pts = p["ob"]
    xcol, ycol, inv_y = p["xcol"], p["ycol"], p["invert_y"]

    if len(bd) > 0:
        bdx = bd[xcol].values
        bdy = -bd[ycol].values if inv_y else bd[ycol].values
        ax.scatter(
            bdx,
            bdy,
            s=0.18 if sp_name != "Marmoset" else 0.90,
            c="#ebebeb",
            alpha=0.80,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )

    bx = bg[xcol].values
    by = -bg[ycol].values if inv_y else bg[ycol].values
    bcol = bg["Group"].map(group_colors_muted).fillna("#dcdcdc").values
    ax.scatter(
        bx,
        by,
        s=0.22 if sp_name != "Marmoset" else 1.25,
        c=bcol,
        alpha=0.84,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    for grp, col in [
        ("OB FRMD7 GABA", OB_PRIMATE_COLORS["OB FRMD7 GABA"]),
        ("OB Dopa-GABA", OB_PRIMATE_COLORS["OB Dopa-GABA"]),
    ]:
        sub = ob_pts[ob_pts["Group"] == grp]
        gx = sub[xcol].values
        gy = -sub[ycol].values if inv_y else sub[ycol].values
        ax.scatter(
            gx,
            gy,
            s=9.5 if sp_name == "Marmoset" else (5.5 if sp_name == "Macaque" else 6.0),
            c=col,
            alpha=0.95,
            linewidths=0,
            label=f"{grp} (n={len(sub):,})",
            zorder=4,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    if sp_name == "Marmoset":
        ax.set_title(
            f"Marmoset ({p['slab']})\n"
            f"Ventral-tip FRMD7 cluster: rel_y={marmoset_cluster_rel_y:.2f} (n={marmoset_cluster_n_150um} within 150 um)",
            fontsize=9.4,
            fontweight="bold",
            pad=4,
        )
    else:
        ax.set_title(f"{sp_name} ({p['slab']})", fontsize=10, fontweight="bold", pad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=8.0, markerscale=1.6)

# Bottom-right: Mouse MERFISH anterior striatal hemisphere + rostral pure-OB inset
ax_m = axes[1, 1]
m_bcol = mh_all["subclass"].map(mouse_muted_colors).fillna("#e6e6e6").values
ax_m.scatter(mh_all["x"], -mh_all["y"], s=0.30, c=m_bcol, alpha=0.85, linewidths=0, rasterized=True)
for sc_key, sc_lbl, col in OB_MOUSE_SUBCLASSES:
    sub = mh_ob[mh_ob["subclass"] == sc_key]
    ax_m.scatter(sub["x"], -sub["y"], s=11.0, c=col, alpha=0.95, linewidths=0, label=sc_lbl, zorder=4)

xr = float(mh_all["x"].max() - mh_all["x"].min())
ax_m.set_xlim(float(mh_all["x"].min()) - 0.25, float(mh_all["x"].max()) + 0.62 * xr)
ax_m.set_aspect("equal")
ax_m.axis("off")
ax_m.set_title(
    f"Mouse STR ({PUBLISHED_MOUSE_STR_SECTION}) & OB inset ({PUBLISHED_MOUSE_OB_SECTION})\n"
    f"STR sections: {mouse_ob_pct_str:.2f}% of OB cells ({mouse_ob_vs_str_fc:.0f}x enriched in OB)",
    fontsize=9.2,
    fontweight="bold",
    pad=4,
)
ax_m.legend(loc="lower right", frameon=False, fontsize=7.8, markerscale=1.5)

# Mouse Olfactory Bulb inset (complete right olfactory bulb split at inter-bulb valley)
ins = ax_m.inset_axes([0.62, 0.28, 0.36, 0.36])
mob_sec = m_df[m_df["brain_section_label"] == PUBLISHED_MOUSE_OB_SECTION]
x_valley = find_interbulb_valley(mob_sec["x"].values)
mob_hemi = mob_sec[mob_sec["x"] >= x_valley]
ins_bcol = mob_hemi["subclass"].map(mouse_muted_colors).fillna("#ebebeb").values
ins.scatter(mob_hemi["x"], -mob_hemi["y"], s=0.22, c=ins_bcol, alpha=0.85, linewidths=0, rasterized=True)
for sc_key, _, col in [
    ("041 OB-in Frmd7 Gaba", "", "#4b86c5"),
    ("043 OB-mi Frmd7 Gaba", "", "#9ecae1"),
    ("042 OB-out Frmd7 Gaba", "", "#2c3e99"),
    ("044 OB Dopa-Gaba", "", "#b84094"),
]:
    sub = mob_hemi[mob_hemi["subclass"] == sc_key]
    ins.scatter(sub["x"], -sub["y"], s=0.85, c=col, alpha=0.90, linewidths=0, rasterized=True)
ins.set_aspect("equal")
ins.axis("off")
ins.set_title("Mouse OB inset", fontsize=8.2, pad=2)

fig.suptitle(
    "Peri-striatal distribution of OB Groups across primates (viz & Group_entropy <= 0.7) vs. mouse OB (Figure 3E)",
    fontsize=10.3,
    y=0.985,
)
fig.text(
    0.50,
    0.008,
    "Note: Public ABC Atlas 20261101 primate spatial releases pre-crop non-BG outer cortical tissue (qc_pass & ~abc_atlas_visualization = 0).",
    ha="center",
    va="bottom",
    fontsize=7.6,
    color="#555555",
)
fig.tight_layout(rect=(0, 0.022, 1, 0.965))
fig.savefig(out_dir() / "fig3e.png", dpi=200)
plt.close(fig)

row_by_sp = {r["species"]: r for r in summary_rows}
metrics = {
    "n_species_plotted": 4,
    "primate_filter": "abc_atlas_visualization == True & Group_entropy <= 0.7 & hierarchy_consistent == True",
    "primate_group_entropy_max": GROUP_ENTROPY_MAX,
    "human_plotted_section": row_by_sp["Human"]["plotted_section"],
    "macaque_plotted_section": row_by_sp["Macaque"]["plotted_section"],
    "marmoset_plotted_section": row_by_sp["Marmoset"]["plotted_section"],
    "marmoset_plotted_ob_frmd7": int(row_by_sp["Marmoset"]["plotted_ob_frmd7"]),
    "marmoset_plotted_ob_dopa": int(row_by_sp["Marmoset"]["plotted_ob_dopa"]),
    "marmoset_outer_nonbg_cells": int(marmoset_outer_nonbg_n),
    "marmoset_ob_frmd7_cluster_n_within_150um": int(marmoset_cluster_n_150um),
    "marmoset_ob_frmd7_densest_cluster_rel_y": round(float(marmoset_cluster_rel_y), 4),
    "marmoset_ob_frmd7_densest_cluster_in_ventral_third": bool(
        np.isfinite(marmoset_cluster_rel_y) and marmoset_cluster_rel_y < 0.33
    ),
    "mouse_str_plotted_section": PUBLISHED_MOUSE_STR_SECTION,
    "mouse_ob_plotted_section": PUBLISHED_MOUSE_OB_SECTION,
    "human_ob_dopa": int(row_by_sp["Human"]["ob_dopa_gaba"]),
    "human_ob_frmd7": int(row_by_sp["Human"]["ob_frmd7_gaba"]),
    "macaque_ob_dopa": int(row_by_sp["Macaque"]["ob_dopa_gaba"]),
    "macaque_ob_frmd7": int(row_by_sp["Macaque"]["ob_frmd7_gaba"]),
    "marmoset_ob_dopa": int(row_by_sp["Marmoset"]["ob_dopa_gaba"]),
    "marmoset_ob_frmd7": int(row_by_sp["Marmoset"]["ob_frmd7_gaba"]),
    "ob_groups_present_in_all_three_primates": bool(
        all(row_by_sp[s]["ob_dopa_gaba"] > 0 and row_by_sp[s]["ob_frmd7_gaba"] > 0 for s in ("Human", "Macaque", "Marmoset"))
    ),
    "mouse_ob_total_cells": n_mouse_ob_total,
    "mouse_ob_cells_in_striatal_sections": n_mouse_ob_str,
    "mouse_ob_pct_in_striatal_sections": round(mouse_ob_pct_str, 4),
    "mouse_ob_pct_in_striatal_sections_lt_5": bool(mouse_ob_pct_str < 5.0),
    "mouse_ob_vs_str_density_fold_enrichment": round(mouse_ob_vs_str_fc, 2),
    "mouse_ob_strongly_enriched_in_ob_over_striatum": bool(mouse_ob_vs_str_fc > 10.0),
}
write_metrics(metrics)
print(metrics)
