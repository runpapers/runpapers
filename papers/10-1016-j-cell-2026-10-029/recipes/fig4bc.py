# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 4B-C: Broad cell-class proportions, neuronal composition, and D1/D2 ratios across zones."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import ZONE_COLORS, get_data_dir, get_out_dir, save_metrics, setup_pub_style


CLASSES_4B = [
    "SPN", "MGE", "Astrocyte", "OPC", "Oligodendrocyte", "Microglia", "Vascular",
]
TOP_SPN_4C = [
    ("STR D1 Matrix SPN", "D1 Matrix"),
    ("STRd D1 Striosome SPN", "D1 Striosome"),
    ("STR D2 Matrix SPN", "D2 Matrix"),
    ("STRd D2 Striosome SPN", "D2 Striosome"),
]
BOT_NEUR_4C = [
    ("STR D1D2 eSPN", "D1D2 eSPN"),
    ("STR D2 SMYD2-HTR7 SPN", "D2 SMYD2-HTR7"),
    ("STRv D1 NUDAP eSPN", "D1 NUDAP"),
    ("PVALB", "PVALB"),
    ("SST", "SST"),
    ("TAC3", "TAC3"),
    ("Chol", "Chol"),
]


def paired_panel_holm_vs_z1(
    piv_dict: dict[str, pd.DataFrame],
    group_labels: list[str],
) -> dict[str, dict[int, float]]:
    """Paired two-sided t-test for Zones 2..6 vs Zone 1 across donors, Holm-corrected within subplot panel."""
    keys: list[tuple[str, int]] = []
    pvals: list[float] = []
    for grp_name in group_labels:
        piv = piv_dict[grp_name]
        for z in range(2, 7):
            pair = piv[[1, z]].dropna() if (1 in piv.columns and z in piv.columns) else pd.DataFrame()
            if len(pair) >= 3:
                _, p = stats.ttest_rel(pair[z], pair[1])
            else:
                p = np.nan
            keys.append((grp_name, z))
            pvals.append(float(p))
    valid = [i for i, p in enumerate(pvals) if np.isfinite(p)]
    q_all: dict[str, dict[int, float]] = {g: {} for g in group_labels}
    if valid:
        _, qv, _, _ = multipletests([pvals[i] for i in valid], method="holm")
        for idx, q in zip(valid, qv):
            g, z = keys[idx]
            q_all[g][z] = float(q)
    return q_all


def draw_grouped_zone_boxplots(
    ax: plt.Axes,
    piv_dict: dict[str, pd.DataFrame],
    group_labels: list[str],
    rng: np.random.Generator,
    star_pad: float,
    box_w: float = 0.115,
    span: float = 0.72,
) -> dict[str, dict[int, float]]:
    """Draw 6 zone-colored boxplots per category with jittered donor dots & red panel-Holm stars."""
    offs = np.linspace(-span / 2, span / 2, 6)
    q_all = paired_panel_holm_vs_z1(piv_dict, group_labels)
    for gi, grp_name in enumerate(group_labels):
        piv = piv_dict[grp_name]
        qmap = q_all[grp_name]
        for zi, z in enumerate(range(1, 7)):
            vals = piv[z].dropna().to_numpy(float) if z in piv.columns else np.array([])
            if len(vals) == 0:
                continue
            pos = gi + offs[zi]
            ax.boxplot(
                [vals], positions=[pos], widths=box_w, patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=ZONE_COLORS[z], edgecolor="#222222", lw=0.7),
                medianprops=dict(color="#111111", lw=1.0),
                whiskerprops=dict(color="#222222", lw=0.7),
                capprops=dict(color="#222222", lw=0.0),
            )
            jit = rng.normal(0, 0.012, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos) + jit, vals,
                s=5.0, c="#111111", alpha=0.78, linewidths=0, zorder=4,
            )
            if z > 1 and qmap.get(z, 1.0) < 0.05:
                y_star = float(np.max(vals)) + star_pad
                ax.text(pos, y_star, "*", ha="center", va="bottom", color="#E41A1C", fontsize=11, fontweight="bold")

    ax.set_xticks(range(len(group_labels)))
    ax.set_xticklabels(group_labels, fontsize=9.0)
    ax.set_xlim(-0.55, len(group_labels) - 0.45)
    return q_all


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig4bc")

    df = pd.read_csv(
        data_dir / "Human_Slidetags_cell_metadata_all_cells.csv.gz",
        usecols=[
            "donor", "Passed_Doublet_Removal", "Spatially_Placed",
            "Neighborhood_name", "Class_name", "Subclass_name", "celltype",
            "Spatial_NN_Zone", "x_position", "y_position",
        ],
        low_memory=False,
    )
    dr = df[df["Passed_Doublet_Removal"].astype(bool) & df["Spatially_Placed"].astype(bool)].copy()

    # Propagate HQ Spatial_NN_Zone to unannotated doublet-removed spatial cells via k=5 nearest HQ neighbors
    # (max distance 750 um; scaled to 2.5 for s20's ~1/420 coordinate scale)
    propagated = pd.Series(index=dr.index, dtype="object")
    for donor, grp in dr.groupby("donor"):
        xy = grp[["x_position", "y_position"]].to_numpy(float)
        hq_mask = grp["Spatial_NN_Zone"].notna().to_numpy()
        out = grp["Spatial_NN_Zone"].to_numpy(dtype=object).copy()
        nan_idx = np.where(~hq_mask)[0]
        if len(nan_idx) > 0 and np.any(hq_mask):
            hq_xy = xy[hq_mask]
            hq_z = grp.loc[grp["Spatial_NN_Zone"].notna(), "Spatial_NN_Zone"].to_numpy(dtype=object)
            tree = cKDTree(hq_xy)
            max_d = 750.0 if donor != "s20" else 2.5
            dists, idx5 = tree.query(xy[nan_idx], k=5)
            for ii, ni in enumerate(nan_idx):
                valid = dists[ii] <= max_d
                if np.any(valid):
                    zs = hq_z[idx5[ii][valid]]
                    vals, cnts = np.unique(zs, return_counts=True)
                    out[ni] = vals[np.argmax(cnts)]
        propagated.loc[grp.index] = out

    zsub = dr[propagated.isin(["1", "2", "3", "4", "5", "6"])].copy()
    zsub["z"] = propagated.loc[zsub.index].astype(int)

    # Panel 4B: % of All Cells in Zone across 7 broad classes
    c = zsub["Class_name"].fillna("")
    sc = zsub["Subclass_name"].fillna("")
    zsub["cls4b"] = np.where(
        c == "CN LGE GABA", "SPN",
        np.where(
            c == "CN MGE GABA", "MGE",
            np.where(
                c == "Astro-Epen", "Astrocyte",
                np.where(
                    (c == "OPC-Oligo") & (sc.isin(["OPC", "COP"])), "OPC",
                    np.where(
                        (c == "OPC-Oligo") & (sc == "Oligodendrocyte"), "Oligodendrocyte",
                        np.where(
                            c == "Immune", "Microglia",
                            np.where(c == "Vascular", "Vascular", "Other"),
                        ),
                    ),
                ),
            ),
        ),
    )
    tot_dz = zsub.groupby(["donor", "z"]).size()
    cnt_4b = zsub.groupby(["donor", "z", "cls4b"]).size().unstack(fill_value=0)
    pct_4b = cnt_4b.div(tot_dz, axis=0) * 100.0
    piv_4b = {cls: pct_4b[cls].unstack("z") for cls in CLASSES_4B}

    # Panel 4C: % of All Neurons in Zone & Matrix / Striosome D1/D2 ratio
    neur = zsub[zsub["Neighborhood_name"] == "Subpallium GABA"].copy()
    tot_n = neur.groupby(["donor", "z"]).size()
    cnt_ct = neur.groupby(["donor", "z", "celltype"]).size().unstack(fill_value=0)
    chol_cols = [col for col in cnt_ct.columns if "Cholinergic" in col]
    cnt_ct["Chol"] = cnt_ct[chol_cols].sum(axis=1)
    pct_n = cnt_ct.div(tot_n, axis=0) * 100.0

    piv_4c_top = {label: pct_n[col].unstack("z") for col, label in TOP_SPN_4C}
    piv_4c_bot = {label: pct_n[col].unstack("z") for col, label in BOT_NEUR_4C}
    piv_4c_rat = {
        "Matrix": (cnt_ct["STR D1 Matrix SPN"] / cnt_ct["STR D2 Matrix SPN"]).replace([np.inf, -np.inf], np.nan).unstack("z"),
        "Striosome": (cnt_ct["STRd D1 Striosome SPN"] / cnt_ct["STRd D2 Striosome SPN"]).replace([np.inf, -np.inf], np.nan).unstack("z"),
    }

    # ------------------------------------------------------------------
    # Plot composite Figure 4B-C
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    fig = plt.figure(figsize=(10.5, 8.6), dpi=250)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.0, 1.05], hspace=0.32)
    ax_b = fig.add_subplot(gs[0, 0])
    gs_mid = gs[1, 0].subgridspec(1, 2, width_ratios=[1.55, 0.95], wspace=0.22)
    ax_c1 = fig.add_subplot(gs_mid[0, 0])
    ax_c2 = fig.add_subplot(gs_mid[0, 1])
    ax_c3 = fig.add_subplot(gs[2, 0])

    # Keep full box frames matching published 4B/4C
    for ax in (ax_b, ax_c1, ax_c2, ax_c3):
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for sp_n in ("top", "right", "bottom", "left"):
            ax.spines[sp_n].set_linewidth(0.7)

    q_4b = draw_grouped_zone_boxplots(ax_b, piv_4b, CLASSES_4B, rng, star_pad=1.2)
    ax_b.set_ylim(-1, 67)
    ax_b.set_yticks([0, 20, 40, 60])
    ax_b.set_ylabel("% of All\nCells in Zone", fontsize=10)
    leg_z = [
        mpatches.Patch(facecolor=ZONE_COLORS[z], edgecolor="#222222", lw=0.6, label=str(z))
        for z in range(1, 7)
    ]
    ax_b.legend(
        handles=leg_z, title="Zone", title_fontsize=9,
        loc="upper right", bbox_to_anchor=(0.99, 0.99),
        ncol=6, frameon=True, facecolor="white", edgecolor="#DDDDDD",
        fontsize=8.5, handlelength=0.9, columnspacing=0.6, handletextpad=0.3,
    )
    ax_b.text(-0.08, 1.06, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top")

    q_4c_top = draw_grouped_zone_boxplots(ax_c1, piv_4c_top, [lbl for _, lbl in TOP_SPN_4C], rng, star_pad=0.9)
    ax_c1.set_ylim(0, 46)
    ax_c1.set_yticks([10, 20, 30, 40])
    ax_c1.set_ylabel("% of All\nNeurons in Zone", fontsize=10)
    ax_c1.text(-0.14, 1.06, "C", transform=ax_c1.transAxes, fontsize=14, fontweight="bold", va="top")

    q_4c_rat = draw_grouped_zone_boxplots(ax_c2, piv_4c_rat, ["Matrix", "Striosome"], rng, star_pad=0.08, box_w=0.11, span=0.68)
    ax_c2.set_ylim(0.55, 4.6)
    ax_c2.set_yticks([1, 2, 3, 4])
    ax_c2.set_ylabel("D1/D2 Ratio", fontsize=10)

    q_4c_bot = draw_grouped_zone_boxplots(ax_c3, piv_4c_bot, [lbl for _, lbl in BOT_NEUR_4C], rng, star_pad=0.22)
    ax_c3.set_ylim(-0.3, 10.8)
    ax_c3.set_yticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ax_c3.set_ylabel("% of All\nNeurons in Zone", fontsize=10)

    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.06)
    fig.savefig(out_dir / "fig4bc.png", dpi=250)
    plt.close(fig)

    spn_meds = {z: round(float(piv_4b["SPN"][z].median()), 2) for z in range(1, 7)}
    oli_meds = {z: round(float(piv_4b["Oligodendrocyte"][z].median()), 2) for z in range(1, 7)}
    ast_meds = {z: round(float(piv_4b["Astrocyte"][z].median()), 2) for z in range(1, 7)}
    mat_r_meds = {z: round(float(piv_4c_rat["Matrix"][z].median()), 3) for z in range(1, 7)}
    str_r_meds = {z: round(float(piv_4c_rat["Striosome"][z].median()), 3) for z in range(1, 7)}

    def _sig_zones(q_dict: dict[str, dict[int, float]]) -> dict[str, list[int]]:
        return {k: sorted(z for z, q in qm.items() if q < 0.05) for k, qm in q_dict.items()}

    stars_4b = _sig_zones(q_4b)
    stars_4c_top = _sig_zones(q_4c_top)
    stars_4c_rat = _sig_zones(q_4c_rat)
    stars_4c_bot = _sig_zones(q_4c_bot)

    pub_4b = {
        "SPN": [4, 5, 6],
        "MGE": [2, 3, 4],
        "Astrocyte": [3, 4, 5],
        "OPC": [4],
        "Oligodendrocyte": [3, 4, 5, 6],
        "Microglia": [4, 5],
        "Vascular": [2, 3, 4, 5],
    }
    pub_4c_bot = {
        "D1D2 eSPN": [],
        "D2 SMYD2-HTR7": [2, 4, 5, 6],
        "D1 NUDAP": [],
        "PVALB": [2, 3, 6],
        "SST": [],
        "TAC3": [2, 3, 6],
        "Chol": [6],
    }
    stars_4b_five = all(
        stars_4b[k] == pub_4b[k]
        for k in ("SPN", "MGE", "Astrocyte", "Oligodendrocyte", "Vascular")
    )
    stars_4c_bot_five = all(
        stars_4c_bot[k] == pub_4c_bot[k]
        for k in ("D1D2 eSPN", "D2 SMYD2-HTR7", "D1 NUDAP", "SST", "Chol")
    )

    save_metrics(
        out_dir,
        {
            "n_donors": int(zsub["donor"].nunique()),
            "n_zoned_dr_cells": int(len(zsub)),
            "spn_pct_medians": {str(k): v for k, v in spn_meds.items()},
            "oligo_pct_medians": {str(k): v for k, v in oli_meds.items()},
            "astro_pct_medians": {str(k): v for k, v in ast_meds.items()},
            "matrix_d1_d2_ratio_medians": {str(k): v for k, v in mat_r_meds.items()},
            "striosome_d1_d2_ratio_medians": {str(k): v for k, v in str_r_meds.items()},
            "z4_highest_spn_and_lowest_oligo": bool(
                spn_meds[4] == max(spn_meds.values()) and oli_meds[4] == min(oli_meds.values())
            ),
            "z4_astrocyte_exceeds_z1": bool(ast_meds[4] > ast_meds[1] + 2.0),
            "matrix_d1_d2_ratio_z2_z3_gt_z1": bool(mat_r_meds[2] > mat_r_meds[1] and mat_r_meds[3] > mat_r_meds[1]),
            "striosome_d1_d2_ratio_z3_gt_1_5": bool(str_r_meds[3] > 1.5),
            "stars_4b": stars_4b,
            "stars_4c_top": stars_4c_top,
            "stars_4c_ratio": stars_4c_rat,
            "stars_4c_bot": stars_4c_bot,
            "stars_4b_spn_exact_z4_z5_z6": bool(stars_4b["SPN"] == [4, 5, 6]),
            "stars_4b_five_classes_exact_match": bool(stars_4b_five),
            "stars_4b_exact_match": bool(stars_4b == pub_4b),
            "stars_4c_top_exact_match": bool(
                stars_4c_top == {"D1 Matrix": [3], "D1 Striosome": [], "D2 Matrix": [], "D2 Striosome": [3, 4]}
            ),
            "stars_4c_ratio_exact_match": bool(
                stars_4c_rat == {"Matrix": [2, 3, 4], "Striosome": [2, 3, 4, 5]}
            ),
            "stars_4c_bot_no_spurious_espn_nudap_sst": bool(
                stars_4c_bot["D1D2 eSPN"] == [] and stars_4c_bot["D1 NUDAP"] == [] and stars_4c_bot["SST"] == []
            ),
            "stars_4c_bot_five_subtypes_exact_match": bool(stars_4c_bot_five),
            "stars_4c_bot_exact_match": bool(stars_4c_bot == pub_4c_bot),
            "stars_five_mismatched_qvals": {
                "OPC_Z5": round(float(q_4b["OPC"][5]), 4),
                "OPC_Z6": round(float(q_4b["OPC"][6]), 4),
                "Microglia_Z5": round(float(q_4b["Microglia"][5]), 4),
                "PVALB_Z6": round(float(q_4c_bot["PVALB"][6]), 4),
                "TAC3_Z6": round(float(q_4c_bot["TAC3"][6]), 4),
            },
            "stars_4b_total_count": int(sum(len(v) for v in stars_4b.values())),
            "stars_4c_total_count": int(
                sum(len(v) for v in stars_4c_top.values())
                + sum(len(v) for v in stars_4c_rat.values())
                + sum(len(v) for v in stars_4c_bot.values())
            ),
        },
    )


if __name__ == "__main__":
    main()
