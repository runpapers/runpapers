# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1E: Cross-species neuronal Group radar plot and 6x6 correlation matrix."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from _bg_spatial_t1 import (
    GROUP_COLORS,
    GROUP_DISPLAY_ORDER,
    GROUP_SHORT_NAMES,
    load_species_obs,
    write_metrics,
)

# Published 6x6 correlation reference values (rows/cols = Marm/Mac/Hum RNAseq, Marm/Mac/Hum Spatial)
PUBLISHED_NEURON_LOWER: dict[tuple[int, int], float] = {
    (1, 0): 0.94,
    (2, 0): 0.95,
    (2, 1): 0.99,
    (3, 0): 0.91,
    (3, 1): 0.96,
    (3, 2): 0.98,
    (4, 0): 0.91,
    (4, 1): 0.98,
    (4, 2): 0.99,
    (4, 3): 0.98,
    (5, 0): 0.88,
    (5, 1): 0.96,
    (5, 2): 0.95,
    (5, 3): 0.94,
    (5, 4): 0.95,
}
PUBLISHED_NONNEURON_UPPER: dict[tuple[int, int], float] = {
    (0, 1): 0.73,
    (0, 2): 0.88,
    (0, 3): 0.79,
    (0, 4): 0.96,
    (0, 5): 0.73,
    (1, 2): 0.93,
    (1, 3): 0.66,
    (1, 4): 0.71,
    (1, 5): 0.72,
    (2, 3): 0.82,
    (2, 4): 0.86,
    (2, 5): 0.72,
    (3, 4): 0.90,
    (3, 5): 0.85,
    (4, 5): 0.85,
}

BG_REGION_COLS = ("STR", "GP", "GPe", "GPi", "SN", "STH")
SPECIES_LIST = ["Marmoset", "Macaque", "Human"]
SPECIES_LINE_COLORS = {"Marmoset": "#0000e6", "Macaque": "#c71585", "Human": "#ff8c00"}


def _rename_rnaseq_groups(rnaseq_df: pd.DataFrame, lookup_path: Path) -> pd.DataFrame:
    lookup = pd.read_csv(lookup_path, encoding="utf-8-sig")
    grp_lut = lookup[lookup["taxonomy_level"] == "Group"]
    mapping = dict(zip(grp_lut["pre-print_nomenclature"], grp_lut["final_nomenclature"]))
    out = rnaseq_df.copy()
    out["Group"] = out["Group"].replace(mapping)
    return out


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load snRNA-seq reference counts and harmonize Group names
    rnaseq = pd.read_csv(data_dir / "group_counts_per_species.csv")
    rnaseq = rnaseq.rename(columns={"n_cells_group_per_organism": "count"})
    rnaseq = _rename_rnaseq_groups(rnaseq, data_dir / "annotation_lookup_table_final.csv")

    # 2. Load spatial metadata per species (Marmoset: no entropy filter; Macaque/Human: Group_entropy <= 0.7)
    spatial_maps: dict[str, pd.DataFrame] = {}
    neuron_counts_sp: dict[str, pd.Series] = {}
    nn_counts_sp: dict[str, pd.Series] = {}

    for sp in SPECIES_LIST:
        ent_max = None if sp == "Marmoset" else 0.7
        obs = load_species_obs(
            data_dir,
            sp.lower(),
            qc=True,
            entropy_max=ent_max,
            need_coords=False,
            need_specimen=False,
            annot_cols=BG_REGION_COLS,
            mmc_cols=("Group", "Neighborhood"),
        )
        spatial_maps[sp] = obs[["Group", "Neighborhood"]].drop_duplicates()

        # Boolean union across core BG structures for neuronal proportions
        in_bg = np.zeros(len(obs), dtype=bool)
        for col in BG_REGION_COLS:
            if col in obs.columns:
                in_bg |= obs[col].to_numpy()
        neuron_counts_sp[sp] = obs.loc[in_bg, "Group"].value_counts()
        nn_counts_sp[sp] = obs["Group"].value_counts()
        del obs
        gc.collect()

    # Shared neuronal and non-neuronal Groups present across all three species
    shared = spatial_maps["Marmoset"].merge(spatial_maps["Macaque"], on=["Group", "Neighborhood"], how="inner")
    shared = shared.merge(spatial_maps["Human"], on=["Group", "Neighborhood"], how="inner")

    neur_set = set(shared.loc[shared["Neighborhood"] != "Nonneuron", "Group"]) - {"Adjacent"}
    nn_set = set(shared.loc[shared["Neighborhood"] == "Nonneuron", "Group"])
    neur_order = [g for g in GROUP_DISPLAY_ORDER if g in neur_set]
    nn_order = [g for g in GROUP_DISPLAY_ORDER if g in nn_set]

    # Build linear proportion tables (rows = Groups, cols = 6 species x modality)
    cols_6 = [f"{s}_RNAseq" for s in SPECIES_LIST] + [f"{s}_Spatial" for s in SPECIES_LIST]
    neur_df = pd.DataFrame(index=neur_order, columns=cols_6, dtype=float)
    nn_df = pd.DataFrame(index=nn_order, columns=cols_6, dtype=float)

    for sp in SPECIES_LIST:
        rsub = rnaseq[rnaseq["organism"] == sp].groupby("Group")["count"].sum()
        rn_vals = rsub.reindex(neur_order, fill_value=0.0)
        neur_df[f"{sp}_RNAseq"] = rn_vals / rn_vals.sum()

        rnn_vals = rsub.reindex(nn_order, fill_value=0.0)
        nn_df[f"{sp}_RNAseq"] = rnn_vals / rnn_vals.sum()

        sn_vals = neuron_counts_sp[sp].reindex(neur_order, fill_value=0.0)
        neur_df[f"{sp}_Spatial"] = sn_vals / sn_vals.sum()

        snn_vals = nn_counts_sp[sp].reindex(nn_order, fill_value=0.0)
        nn_df[f"{sp}_Spatial"] = snn_vals / snn_vals.sum()

    neur_corr = neur_df.corr(method="pearson").to_numpy()
    nn_corr = nn_df.corr(method="pearson").to_numpy()

    # Combine lower triangle (Neuronal) and upper triangle (Non-neuronal)
    combined = np.full((6, 6), np.nan, dtype=float)
    for r in range(6):
        for c in range(6):
            if r > c:
                combined[r, c] = neur_corr[r, c]
            elif r < c:
                combined[r, c] = nn_corr[r, c]

    # Measure maximum deviation across all 30 published entries
    diffs = []
    for (r, c), exp in PUBLISHED_NEURON_LOWER.items():
        diffs.append(abs(float(combined[r, c]) - exp))
    for (r, c), exp in PUBLISHED_NONNEURON_UPPER.items():
        diffs.append(abs(float(combined[r, c]) - exp))
    max_diff = float(max(diffs))

    # 3. Render publication Figure 1E (left: Spatial neuronal radar, right: 6x6 correlation matrix)
    fig = plt.figure(figsize=(15.2, 6.4), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.48)

    # Left: Polar radar plot of spatial neuronal proportions (dynamic log10 floor matching published 0.001 at ~0.56R)
    ax_rad = fig.add_subplot(gs[0, 0], polar=True)
    n_g = len(neur_order)
    angles = np.linspace(0.0, 2.0 * np.pi, n_g, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])

    sp_vals_all = np.concatenate([neur_df[f"{sp}_Spatial"].to_numpy() for sp in SPECIES_LIST])
    pos_vals = sp_vals_all[sp_vals_all > 0]
    r_min = float(np.floor(np.min(np.log10(pos_vals)))) if len(pos_vals) else -6.0
    r_min = min(r_min, -6.0)
    r_max = 0.0
    for sp in SPECIES_LIST:
        vals = np.log10(np.maximum(neur_df[f"{sp}_Spatial"].to_numpy(), 10.0**r_min))
        vals_closed = np.concatenate([vals, [vals[0]]])
        col = SPECIES_LINE_COLORS[sp]
        ax_rad.plot(angles_closed, vals_closed, color=col, lw=1.7, label=sp, zorder=3)
        ax_rad.fill(angles_closed, vals_closed, color=col, alpha=0.14, zorder=2)

    # Colored Group rim dots at r = 0 (outer circle)
    rim_colors = [GROUP_COLORS.get(g, "#888888") for g in neur_order]
    ax_rad.scatter(angles, np.zeros(n_g), c=rim_colors, s=34, edgecolors="black", linewidths=0.6, clip_on=False, zorder=5)

    ax_rad.set_ylim(r_min, r_max)
    ax_rad.set_yticks([-3.0, -2.0, -1.0, 0.0])
    ax_rad.set_yticklabels(["0.001", "0.01", "0.1", "1"], fontsize=8.0)
    ax_rad.set_rlabel_position(332)
    ax_rad.set_xticks(angles)
    ax_rad.set_xticklabels([])
    ax_rad.grid(color="#bdbdbd", linewidth=0.55)
    ax_rad.spines["polar"].set_linewidth(0.9)

    # Place short Group labels outside rim with bold highlight on STR D2 SMYD2
    label_r = 0.08 * (r_max - r_min)
    for ang, grp in zip(angles, neur_order):
        short = GROUP_SHORT_NAMES.get(grp, grp)
        deg = np.degrees(ang) % 360.0
        ha = "left" if (deg < 85 or deg > 275) else ("right" if 95 < deg < 265 else "center")
        va = "bottom" if 20 < deg < 160 else ("top" if 200 < deg < 340 else "center")
        fw = "bold" if grp == "STR D2 SMYD2-HTR7 SPN" else "normal"
        fs = 7.4 if grp == "STR D2 SMYD2-HTR7 SPN" else 6.8
        ax_rad.text(ang, label_r, short, fontsize=fs, fontweight=fw, ha=ha, va=va, color="#111111")

    ax_rad.set_title("Neuron Groups", fontsize=16, pad=36)
    ax_rad.legend(loc="upper left", bbox_to_anchor=(-0.22, 1.15), frameon=True, fontsize=9.0)

    # Right: 6x6 correlation heatmap
    ax_hm = fig.add_subplot(gs[0, 1])
    cmap_v = plt.get_cmap("viridis").copy()
    cmap_v.set_bad(color="white")
    im = ax_hm.imshow(combined, cmap=cmap_v, vmin=0.5, vmax=1.0, aspect="equal")

    for r in range(6):
        for c in range(6):
            if np.isnan(combined[r, c]):
                continue
            val = combined[r, c]
            txt_col = "black" if val >= 0.82 else "white"
            ax_hm.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8.8, color=txt_col)

    # Dashed boxes for within-species cross-modality cells
    for k in range(3):
        ax_hm.add_patch(Rectangle((k - 0.5, k + 3 - 0.5), 1, 1, fill=False, ec="black", lw=1.6, ls=":", zorder=4))
        ax_hm.add_patch(Rectangle((k + 3 - 0.5, k - 0.5), 1, 1, fill=False, ec="black", lw=1.6, ls=":", zorder=4))

    # Solid black L-borders around cross-species spatial triangles
    # Lower triangle spatial block: (4,3), (5,3), (5,4)
    ax_hm.plot([2.5, 3.5, 3.5, 4.5, 4.5, 2.5, 2.5], [3.5, 3.5, 4.5, 4.5, 5.5, 5.5, 3.5], color="black", lw=1.8, zorder=5)
    # Upper triangle spatial block: (3,4), (3,5), (4,5)
    ax_hm.plot([3.5, 5.5, 5.5, 4.5, 4.5, 3.5, 3.5], [2.5, 2.5, 4.5, 4.5, 3.5, 3.5, 2.5], color="black", lw=1.8, zorder=5)

    sp_labels = SPECIES_LIST + SPECIES_LIST
    ax_hm.set_xticks(range(6))
    ax_hm.set_xticklabels(sp_labels, fontsize=8.8, rotation=45, ha="left")
    ax_hm.xaxis.tick_top()
    ax_hm.set_yticks(range(6))
    ax_hm.set_yticklabels(sp_labels, fontsize=8.8)
    for sp_obj in ax_hm.spines.values():
        sp_obj.set_visible(False)

    ax_hm.text(1.0, -1.65, "RNAseq", ha="center", va="center", fontsize=10.5)
    ax_hm.text(4.0, -1.65, "Spatial", ha="center", va="center", fontsize=10.5)
    ax_hm.text(-1.65, 1.0, "RNAseq", ha="center", va="center", fontsize=10.5, rotation=90)
    ax_hm.text(-1.65, 4.0, "Spatial", ha="center", va="center", fontsize=10.5, rotation=90)
    ax_hm.text(2.1, 6.05, "Neuronal", ha="center", va="top", fontsize=11)
    ax_hm.text(5.85, 2.5, "Non-neuronal", ha="left", va="center", fontsize=11, rotation=270)

    cbar = fig.colorbar(im, ax=ax_hm, orientation="horizontal", fraction=0.055, pad=0.14, shrink=0.72)
    cbar.set_label("Correlation", fontsize=9.5, labelpad=4)
    cbar.ax.tick_params(labelsize=8.5)

    fig.text(0.02, 0.94, "E", fontsize=22, fontweight="bold")
    fig.savefig(out_dir / "fig1e.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    smyd = "STR D2 SMYD2-HTR7 SPN"
    write_metrics(
        out_dir,
        {
            "n_shared_neuronal_groups": len(neur_order),
            "n_shared_nonneuronal_groups": len(nn_order),
            "r_neuron_marm_spatial_vs_rnaseq": round(float(combined[3, 0]), 4),
            "r_neuron_mac_spatial_vs_rnaseq": round(float(combined[4, 1]), 4),
            "r_neuron_hum_spatial_vs_rnaseq": round(float(combined[5, 2]), 4),
            "r_neuron_marm_vs_mac_spatial": round(float(combined[4, 3]), 4),
            "r_neuron_marm_vs_hum_spatial": round(float(combined[5, 3]), 4),
            "r_neuron_mac_vs_hum_spatial": round(float(combined[5, 4]), 4),
            "r_nonneuron_marm_spatial_vs_rnaseq": round(float(combined[0, 3]), 4),
            "r_nonneuron_mac_spatial_vs_rnaseq": round(float(combined[1, 4]), 4),
            "r_nonneuron_hum_spatial_vs_rnaseq": round(float(combined[2, 5]), 4),
            "r_nonneuron_marm_vs_mac_spatial": round(float(combined[3, 4]), 4),
            "r_nonneuron_marm_vs_hum_spatial": round(float(combined[3, 5]), 4),
            "r_nonneuron_mac_vs_hum_spatial": round(float(combined[4, 5]), 4),
            "corr_matrix_max_abs_diff_all30": round(max_diff, 5),
            "smyd2_spn_prop_marmoset_pct": round(float(neur_df.loc[smyd, "Marmoset_Spatial"] * 100.0), 3),
            "smyd2_spn_prop_macaque_pct": round(float(neur_df.loc[smyd, "Macaque_Spatial"] * 100.0), 3),
            "smyd2_spn_prop_human_pct": round(float(neur_df.loc[smyd, "Human_Spatial"] * 100.0), 3),
        },
    )


if __name__ == "__main__":
    main()
