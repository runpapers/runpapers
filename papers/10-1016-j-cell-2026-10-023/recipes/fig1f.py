# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 1F: 4-level consensus taxonomy dendrogram with per-species counts and region proportions."""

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
from matplotlib.patches import Patch

from _bg_spatial_t1 import (
    GROUP_COLORS,
    GROUP_DENDROGRAM_ORDER,
    REGION_COLORS,
    REGION_ORDER,
    load_species_obs,
    write_metrics,
)

SPECIES_LIST = ["Marmoset", "Macaque", "Human"]


def _build_taxonomy_tree(terms_df: pd.DataFrame, group_order: list[str]) -> dict[str, dict[str, str]]:
    """Map each Group to its parent Subclass, Class, and Neighborhood from cluster_annotation_term.csv."""
    by_label = terms_df.set_index("label").to_dict(orient="index")
    g_rows = terms_df[terms_df["cluster_annotation_term_set_name"] == "Group"]
    tree: dict[str, dict[str, str]] = {}
    for _, row in g_rows.iterrows():
        gname = str(row["name"])
        sub_lbl = row["parent_term_label"]
        sub_info = by_label.get(sub_lbl, {})
        cls_lbl = sub_info.get("parent_term_label")
        cls_info = by_label.get(cls_lbl, {})
        nei_lbl = cls_info.get("parent_term_label")
        nei_info = by_label.get(nei_lbl, {})
        tree[gname] = {
            "Subclass": str(sub_info.get("name", "")),
            "Class": str(cls_info.get("name", "")),
            "Neighborhood": str(nei_info.get("name", "")),
        }
    return tree


def _draw_taxonomy_dendrogram(ax: plt.Axes, tree: dict[str, dict[str, str]], group_order: list[str]) -> None:
    """Draw a 4-level orthogonal rectangular tree with black node markers (matching published Figure 1F)."""
    n = len(group_order)
    y_levels = {"Root": 4.0, "Neighborhood": 3.0, "Class": 2.0, "Subclass": 1.0, "Group": 0.0}

    x_group = {g: float(i) for i, g in enumerate(group_order)}

    def _group_children(level: str) -> dict[str, list[float]]:
        buckets: dict[str, list[float]] = {}
        for g in group_order:
            k = tree[g][level]
            buckets.setdefault(k, []).append(x_group[g])
        return buckets

    sub_xs = {k: float(np.mean(v)) for k, v in _group_children("Subclass").items()}
    cls_xs = {k: float(np.mean(v)) for k, v in _group_children("Class").items()}
    nei_xs = {k: float(np.mean(v)) for k, v in _group_children("Neighborhood").items()}
    root_x = float(np.mean(list(nei_xs.values())))

    def _draw_orthogonal_parent(px: float, py: float, child_xs: list[float], cy: float) -> None:
        # Vertical stem from parent down to branching bar, horizontal bar spanning children, vertical drops to children
        ymid = 0.55 * py + 0.45 * cy
        ax.plot([px, px], [py, ymid], color="#222222", lw=0.85, zorder=2)
        if len(child_xs) > 1:
            ax.plot([min(child_xs), max(child_xs)], [ymid, ymid], color="#222222", lw=0.85, zorder=2)
        for cx in child_xs:
            ax.plot([cx, cx], [ymid, cy], color="#222222", lw=0.85, zorder=2)

    # Root -> Neighborhood
    _draw_orthogonal_parent(root_x, y_levels["Root"], list(nei_xs.values()), y_levels["Neighborhood"])

    # Neighborhood -> Class
    nc_map: dict[str, list[float]] = {}
    for g in group_order:
        nk, ck = tree[g]["Neighborhood"], tree[g]["Class"]
        nc_map.setdefault(nk, [])
        if cls_xs[ck] not in nc_map[nk]:
            nc_map[nk].append(cls_xs[ck])
    for nk, cxs in nc_map.items():
        _draw_orthogonal_parent(nei_xs[nk], y_levels["Neighborhood"], cxs, y_levels["Class"])

    # Class -> Subclass
    cs_map: dict[str, list[float]] = {}
    for g in group_order:
        ck, sk = tree[g]["Class"], tree[g]["Subclass"]
        cs_map.setdefault(ck, [])
        if sub_xs[sk] not in cs_map[ck]:
            cs_map[ck].append(sub_xs[sk])
    for ck, sxs in cs_map.items():
        _draw_orthogonal_parent(cls_xs[ck], y_levels["Class"], sxs, y_levels["Subclass"])

    # Subclass -> Group
    sg_map: dict[str, list[float]] = {}
    for g in group_order:
        sk = tree[g]["Subclass"]
        sg_map.setdefault(sk, []).append(x_group[g])
    for sk, gxs in sg_map.items():
        _draw_orthogonal_parent(sub_xs[sk], y_levels["Subclass"], gxs, y_levels["Group"])

    # Small black circular node dots at every internal and leaf node
    node_xs = [root_x] + list(nei_xs.values()) + list(cls_xs.values()) + list(sub_xs.values()) + list(x_group.values())
    node_ys = (
        [y_levels["Root"]]
        + [y_levels["Neighborhood"]] * len(nei_xs)
        + [y_levels["Class"]] * len(cls_xs)
        + [y_levels["Subclass"]] * len(sub_xs)
        + [y_levels["Group"]] * len(x_group)
    )
    ax.scatter(node_xs, node_ys, c="#111111", s=7.5, zorder=4)

    # Horizontal dotted level guides and level labels on the left
    for lvl in ("Neighborhood", "Class", "Subclass", "Group"):
        yv = y_levels[lvl]
        ax.axhline(yv, color="#cccccc", lw=0.5, ls=":", zorder=1)
        ax.text(-0.9, yv, lvl, ha="right", va="center", fontsize=8.5, color="#333333")

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.15, 4.25)
    ax.axis("off")


def _compute_first_true_region_proportions(obs: pd.DataFrame, group_order: list[str]) -> pd.DataFrame:
    """Assign each cell to the first True structure in REGION_ORDER and compute per-Group proportions."""
    mat = np.column_stack([obs[col].to_numpy(dtype=bool) for col in REGION_ORDER])
    has_any = mat.any(axis=1)
    first_idx = np.argmax(mat, axis=1)
    reg_arr = np.where(has_any, np.asarray(REGION_ORDER, dtype=object)[first_idx], None)

    tmp = pd.DataFrame({"Group": obs["Group"].to_numpy(), "Region": reg_arr})
    tmp = tmp.dropna(subset=["Region"])
    ct = pd.crosstab(tmp["Group"], tmp["Region"]).reindex(index=group_order, columns=REGION_ORDER, fill_value=0)
    row_sums = ct.sum(axis=1).replace(0, np.nan)
    props = ct.div(row_sums, axis=0).fillna(0.0)
    return props


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    terms = pd.read_csv(
        data_dir / "cluster_annotation_term.csv",
        usecols=["label", "name", "cluster_annotation_term_set_name", "parent_term_label"],
    )
    tree = _build_taxonomy_tree(terms, GROUP_DENDROGRAM_ORDER)

    counts_by_sp: dict[str, pd.Series] = {}
    props_by_sp: dict[str, pd.DataFrame] = {}

    for sp in SPECIES_LIST:
        obs = load_species_obs(
            data_dir,
            sp.lower(),
            qc=True,
            need_coords=False,
            need_specimen=False,
            annot_cols=REGION_ORDER,
            mmc_cols=("Group",),
        )
        counts_by_sp[sp] = obs["Group"].value_counts().reindex(GROUP_DENDROGRAM_ORDER, fill_value=0)
        props_by_sp[sp] = _compute_first_true_region_proportions(obs, GROUP_DENDROGRAM_ORDER)
        del obs
        gc.collect()

    # Render Figure 1F: dendrogram + Group labels + 3 species x (log10 count bar + stacked region prop bar)
    n_g = len(GROUP_DENDROGRAM_ORDER)
    x = np.arange(n_g)
    bar_colors = [GROUP_COLORS.get(g, "#888888") for g in GROUP_DENDROGRAM_ORDER]

    fig = plt.figure(figsize=(15.5, 11.5), dpi=300)
    gs = fig.add_gridspec(
        8,
        1,
        height_ratios=[1.35, 2.35, 1.05, 0.85, 1.05, 0.85, 1.05, 0.85],
        hspace=0.12,
    )

    # Row 0: 4-level dendrogram (tightly coupled to vertical dotted guides below)
    ax_tree = fig.add_subplot(gs[0, 0])
    _draw_taxonomy_dendrogram(ax_tree, tree, GROUP_DENDROGRAM_ORDER)

    # Row 1: Vertical Group names with vertical dotted guide lines dropping from dendrogram leaves
    ax_lbl = fig.add_subplot(gs[1, 0])
    ax_lbl.set_xlim(-0.5, n_g - 0.5)
    ax_lbl.set_ylim(0.0, 1.0)
    max_len = max(len(g) for g in GROUP_DENDROGRAM_ORDER)
    for xi, grp in enumerate(GROUP_DENDROGRAM_ORDER):
        ax_lbl.text(xi, 0.02, grp, rotation=90, ha="center", va="bottom", fontsize=7.6, color="#111111")
        # Estimate vertical extent of rotated text so dotted guide stops cleanly above the top letter
        top_y = min(0.95, 0.05 + (len(grp) / max_len) * 0.80)
        if top_y < 0.98:
            ax_lbl.plot([xi, xi], [top_y + 0.02, 1.0], linestyle=":", lw=0.85, color="#333333", clip_on=False)
    ax_lbl.axis("off")

    # Rows 2..7: Per-species count + region proportion pairs
    for sp_idx, sp in enumerate(SPECIES_LIST):
        ax_cnt = fig.add_subplot(gs[2 + 2 * sp_idx, 0])
        ax_reg = fig.add_subplot(gs[3 + 2 * sp_idx, 0])

        cnt_vals = counts_by_sp[sp].to_numpy(dtype=float)
        ax_cnt.bar(x, cnt_vals, width=0.92, color=bar_colors, edgecolor="black", linewidth=0.35)
        ax_cnt.set_yscale("log")
        ax_cnt.set_ylim(0.5, 2.5e6)
        ax_cnt.set_yticks([1e2, 1e4, 1e6])
        ax_cnt.set_xlim(-0.5, n_g - 0.5)
        ax_cnt.set_xticks([])
        ax_cnt.set_ylabel("Cell count", fontsize=8.5)
        ax_cnt.tick_params(axis="y", labelsize=7.5)
        ax_cnt.spines["top"].set_visible(False)
        ax_cnt.spines["right"].set_visible(False)
        ax_cnt.text(1.01, 0.5, sp, transform=ax_cnt.transAxes, fontsize=10, fontweight="bold", va="center", ha="left")

        pdf = props_by_sp[sp]
        bottom = np.zeros(n_g, dtype=float)
        for reg in REGION_ORDER:
            vals = pdf[reg].to_numpy(dtype=float)
            ax_reg.bar(x, vals, bottom=bottom, width=0.92, color=REGION_COLORS[reg], edgecolor="black", linewidth=0.25)
            bottom += vals
        ax_reg.set_ylim(0.0, 1.0)
        ax_reg.set_yticks([0.0, 0.5, 1.0])
        ax_reg.set_xlim(-0.5, n_g - 0.5)
        ax_reg.set_xticks([])
        ax_reg.set_ylabel("Region\nproportion", fontsize=8.0)
        ax_reg.tick_params(axis="y", labelsize=7.5)
        ax_reg.spines["top"].set_visible(False)
        ax_reg.spines["right"].set_visible(False)

        if sp_idx == 2:
            ax_reg.set_xlabel("Groups", fontsize=10, labelpad=6)

    # Region legend in top-right margin
    legend_handles = [
        Patch(facecolor=REGION_COLORS[r], edgecolor="black", lw=0.4, label=("BG & adjacent" if r.startswith("Basal") else r))
        for r in REGION_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        title="Region",
        loc="upper right",
        bbox_to_anchor=(0.985, 0.94),
        frameon=False,
        fontsize=8.2,
        title_fontsize=9.0,
    )

    fig.text(0.02, 0.94, "F", fontsize=22, fontweight="bold")
    fig.savefig(out_dir / "fig1f.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Emit de novo per-species Group counts and STR proportions for independent Table S4/S5/S6 verification
    write_metrics(
        out_dir,
        {
            "n_dendrogram_groups": len(GROUP_DENDROGRAM_ORDER),
            "n_taxonomy_levels": 4,
            "n_annotated_regions": len(REGION_ORDER),
            "marmoset_strd_d1_matrix_count": int(counts_by_sp["Marmoset"]["STRd D1 Matrix SPN"]),
            "marmoset_strd_d1_matrix_str_prop": round(float(props_by_sp["Marmoset"].loc["STRd D1 Matrix SPN", "STR"]), 6),
            "marmoset_astrocyte_count": int(counts_by_sp["Marmoset"]["Astrocyte"]),
            "marmoset_astrocyte_str_prop": round(float(props_by_sp["Marmoset"].loc["Astrocyte", "STR"]), 6),
            "marmoset_oligo_opalin_count": int(counts_by_sp["Marmoset"]["Oligo OPALIN"]),
            "marmoset_oligo_opalin_str_prop": round(float(props_by_sp["Marmoset"].loc["Oligo OPALIN", "STR"]), 6),
            "macaque_strd_d1_matrix_count": int(counts_by_sp["Macaque"]["STRd D1 Matrix SPN"]),
            "macaque_strd_d1_matrix_str_prop": round(float(props_by_sp["Macaque"].loc["STRd D1 Matrix SPN", "STR"]), 6),
            "macaque_astrocyte_count": int(counts_by_sp["Macaque"]["Astrocyte"]),
            "macaque_astrocyte_str_prop": round(float(props_by_sp["Macaque"].loc["Astrocyte", "STR"]), 6),
            "macaque_oligo_opalin_count": int(counts_by_sp["Macaque"]["Oligo OPALIN"]),
            "macaque_oligo_opalin_str_prop": round(float(props_by_sp["Macaque"].loc["Oligo OPALIN", "STR"]), 6),
            "macaque_strd_cholinergic_count": int(counts_by_sp["Macaque"]["STRd Cholinergic GABA"]),
            "macaque_strd_cholinergic_str_prop": round(float(props_by_sp["Macaque"].loc["STRd Cholinergic GABA", "STR"]), 6),
            "human_strd_d1_matrix_count": int(counts_by_sp["Human"]["STRd D1 Matrix SPN"]),
            "human_strd_d1_matrix_str_prop": round(float(props_by_sp["Human"].loc["STRd D1 Matrix SPN", "STR"]), 6),
            "human_astrocyte_count": int(counts_by_sp["Human"]["Astrocyte"]),
            "human_astrocyte_str_prop": round(float(props_by_sp["Human"].loc["Astrocyte", "STR"]), 6),
            "human_oligo_opalin_count": int(counts_by_sp["Human"]["Oligo OPALIN"]),
            "human_oligo_opalin_str_prop": round(float(props_by_sp["Human"].loc["Oligo OPALIN", "STR"]), 6),
        },
    )


if __name__ == "__main__":
    main()
