# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "shapely>=2.0",
#   "statsmodels>=0.14",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 1I-K: SPN compartment composition, interneuron enrichment, and donor s12 hulls."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy import stats
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint
from sklearn.cluster import DBSCAN
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import (
    COMPARTMENT_COLORS,
    add_scalebar,
    get_data_dir,
    get_out_dir,
    save_metrics,
    setup_pub_style,
)

SPN_TYPES = {
    "STR D1 Matrix SPN", "STR D2 Matrix SPN",
    "STRd D1 Striosome SPN", "STRd D2 Striosome SPN",
    "STR D1D2 eSPN", "STR D2 SMYD2-HTR7 SPN",
    "STRv D1 NUDAP eSPN", "D1 KCNJ6",
}
MATRIX_TYPES = {"STR D1 Matrix SPN", "STR D2 Matrix SPN"}
STRIO_TYPES = {"STRd D1 Striosome SPN", "STRd D2 Striosome SPN"}

COMP_SPECS = [
    ("Striosome", STRIO_TYPES, 5, 902.0),           # 2 * 451 um
    ("D1 NUDAP", {"STRv D1 NUDAP eSPN"}, 3, 234.0),  # 2 * 117 um
    ("D1 KCNJ6", {"D1 KCNJ6"}, 3, 408.0),            # 2 * 204 um
]

INTERNEURON_ORDER = [
    "FS PVALB", "TAC3-PLPP4", "SST-CHODL", "VIP",
    "TAC3-LHX8", "LAMP5-CXCL14", "ChAT",
]


def build_hulls(pts: np.ndarray, eps: float, min_pts: int) -> list:
    if len(pts) < min_pts:
        return []
    labels = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(pts)
    hulls = []
    for lab in set(labels):
        if lab < 0:
            continue
        cpts = pts[labels == lab]
        if len(cpts) < 3:
            continue
        poly = MultiPoint(cpts).convex_hull
        if poly.geom_type == "Polygon" and poly.area > 0:
            hulls.append(poly.buffer(1e-3))  # boundary-inclusive (matches sp::point.in.polygon)
    return hulls


def calibrate_eps(
    target_pts: np.ndarray,
    all_spn_pts: np.ndarray,
    all_spn_is_target: np.ndarray,
    min_pts: int,
    max_eps: float,
    step: float = 10.0,
) -> tuple[float | None, list]:
    best_eps, best_hulls = None, []
    first_eps, first_hulls = None, []
    for eps in np.arange(20.0, max_eps + 1e-6, step):
        hulls = build_hulls(target_pts, float(eps), min_pts)
        if not hulls:
            continue
        if first_eps is None:
            first_eps, first_hulls = float(eps), hulls
        union_poly = shapely.unary_union(hulls)
        inside = shapely.contains_xy(union_poly, all_spn_pts[:, 0], all_spn_pts[:, 1])
        n_in = int(inside.sum())
        if n_in == 0:
            continue
        if float(all_spn_is_target[inside].sum()) / n_in >= 0.90:
            best_eps, best_hulls = float(eps), hulls
    if best_eps is not None:
        return best_eps, best_hulls
    return first_eps, first_hulls


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig1ijk")

    df = pd.read_csv(
        data_dir / "Human_Slidetags_cell_metadata_all_cells.csv.gz",
        usecols=[
            "donor", "Passed_Doublet_Removal", "High_Quality", "Spatially_Placed",
            "Spatial_NN_Zone", "Class_name", "Group_name", "celltype", "x_position", "y_position",
        ],
        low_memory=False,
    )
    dr = df[
        df["Passed_Doublet_Removal"].astype(bool)
        & df["Spatially_Placed"].astype(bool)
        & (df["donor"] != "s20")
    ].copy()

    donors18 = sorted(dr["donor"].unique())
    frac_rows = []
    enrich_rows = []
    s12_cache: dict = {}

    for donor in donors18:
        grp = dr[dr["donor"] == donor].reset_index(drop=True)
        pts = grp[["x_position", "y_position"]].to_numpy(float)
        ct = grp["celltype"].to_numpy()
        is_spn = np.isin(ct, list(SPN_TYPES))
        spn_pts, spn_ct = pts[is_spn], ct[is_spn]

        all_hulls = []
        donor_hulls_by_comp: dict[str, list] = {"Striosome": [], "D1 NUDAP": [], "D1 KCNJ6": []}
        for cname, tset, mpts, meps in COMP_SPECS:
            t_mask = np.isin(spn_ct, list(tset))
            if t_mask.sum() < mpts:
                continue
            _, hulls = calibrate_eps(spn_pts[t_mask], spn_pts, t_mask, mpts, meps, step=10.0)
            donor_hulls_by_comp[cname] = hulls
            for p in hulls:
                all_hulls.append((p.area, cname, p))

        # Assign overlapping hulls to smallest area first
        all_hulls.sort(key=lambda x: x[0])
        comp = np.full(len(grp), "None", dtype=object)
        for _, cname, poly in all_hulls:
            u_idx = np.where(comp == "None")[0]
            if len(u_idx) == 0:
                break
            in_p = shapely.contains_xy(poly, pts[u_idx, 0], pts[u_idx, 1])
            comp[u_idx[in_p]] = cname

        rem_idx = np.where(comp == "None")[0]
        mat_pts = pts[np.isin(ct, list(MATRIX_TYPES))]
        if len(mat_pts) >= 3 and len(rem_idx) > 0:
            tree_m = cKDTree(mat_pts)
            dists, _ = tree_m.query(pts[rem_idx], k=3)
            is_mat = (dists[:, 0] <= 150.0) & (dists[:, 2] <= 250.0)
            comp[rem_idx[is_mat]] = "Matrix"

        grp["comp"] = comp
        if donor == "s12":
            s12_cache["df"] = grp.copy()
            s12_cache["hulls"] = donor_hulls_by_comp

        broad = np.where(
            is_spn, "SPN",
            np.where(
                grp["Class_name"].isin(["CN MGE GABA", "CN CGE GABA"]), "Interneuron",
                np.where(
                    grp["Class_name"] == "Astro-Epen", "Astrocyte",
                    np.where(grp["Class_name"].isin(["OPC-Oligo", "Immune"]), "Other Glia", "Vascular"),
                ),
            ),
        )
        grp["broad"] = broad
        for cname in ["Matrix", "Striosome", "D1 NUDAP", "D1 KCNJ6"]:
            sub = grp[grp["comp"] == cname]
            if len(sub) < 5:
                continue
            vc = sub["broad"].value_counts(normalize=True) * 100.0
            frac_rows.append(
                {
                    "donor": donor,
                    "comp": cname,
                    "SPN": float(vc.get("SPN", 0.0)),
                    "Interneuron": float(vc.get("Interneuron", 0.0)),
                    "Astrocyte": float(vc.get("Astrocyte", 0.0)),
                    "Other Glia": float(vc.get("Other Glia", 0.0)),
                }
            )

        base_df = grp[grp["comp"].isin(["Matrix", "Striosome"])]
        gn = base_df["Group_name"].fillna("")
        in_masks = {
            "FS PVALB": gn == "STR FS PTHLH-PVALB GABA",
            "TAC3-PLPP4": gn == "STR TAC3-PLPP4 GABA",
            "SST-CHODL": gn == "STR SST-CHODL GABA",
            "VIP": gn == "VIP GABA",
            "TAC3-LHX8": gn == "STR-BF TAC3-PLPP4-LHX8 GABA",
            "LAMP5-CXCL14": gn == "LAMP5-CXCL14 GABA",
            "ChAT": gn.str.contains("Cholinergic", case=False),
        }
        for iname, mask in in_masks.items():
            p_all = float(mask.mean())
            if p_all <= 0:
                continue
            for cname in ["Matrix", "Striosome"]:
                cm = base_df["comp"] == cname
                p_c = float(mask[cm].mean()) if cm.sum() > 0 else 0.0
                if p_c > 0:
                    enrich_rows.append(
                        {
                            "donor": donor,
                            "interneuron": iname,
                            "comp": cname,
                            "log2fc": float(np.log2(p_c / p_all)),
                        }
                    )

    fdf = pd.DataFrame(frac_rows)
    edf = pd.DataFrame(enrich_rows)

    # ------------------------------------------------------------------
    # Plot composite Figure 1I, 1J, 1K
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(11.2, 6.4), dpi=250)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.02], wspace=0.14, hspace=0.30)
    ax_i = fig.add_subplot(gs[0, 0])
    ax_j = fig.add_subplot(gs[1, 0])
    gs_k = gs[:, 1].subgridspec(2, 1, hspace=0.06)
    ax_k1 = fig.add_subplot(gs_k[0, 0])
    ax_k2 = fig.add_subplot(gs_k[1, 0])

    # Panel I: Fraction of cells in compartment
    classes_1i = ["SPN", "Interneuron", "Astrocyte", "Other Glia"]
    comps_1i = ["Matrix", "Striosome", "D1 NUDAP", "D1 KCNJ6"]
    offsets = [-0.27, -0.09, 0.09, 0.27]
    rng = np.random.default_rng(42)

    # Paired Wilcoxon tests vs Matrix, BH-corrected across 12 tests
    test_keys, test_pvals = [], []
    for cls in classes_1i:
        piv = fdf.pivot(index="donor", columns="comp", values=cls)
        for comp_name in comps_1i[1:]:
            pair = piv[["Matrix", comp_name]].dropna()
            if len(pair) >= 5:
                _, p = stats.wilcoxon(pair[comp_name], pair["Matrix"])
            else:
                p = np.nan
            test_keys.append((cls, comp_name))
            test_pvals.append(p)
    valid_idx = [i for i, p in enumerate(test_pvals) if np.isfinite(p)]
    q_map: dict[tuple[str, str], float] = {}
    if valid_idx:
        _, qv, _, _ = multipletests([test_pvals[i] for i in valid_idx], method="fdr_bh")
        for idx, q in zip(valid_idx, qv):
            q_map[test_keys[idx]] = float(q)

    for ci, cls in enumerate(classes_1i):
        for ki, cname in enumerate(comps_1i):
            vals = fdf.loc[fdf["comp"] == cname, cls].to_numpy(float)
            pos = ci + offsets[ki]
            bp = ax_i.boxplot(
                [vals], positions=[pos], widths=0.15, patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=COMPARTMENT_COLORS[cname], edgecolor="#222222", lw=0.85),
                medianprops=dict(color="#111111", lw=1.2),
                whiskerprops=dict(color="#222222", lw=0.85),
                capprops=dict(color="#222222", lw=0.0),
            )
            jit = rng.normal(0, 0.015, size=len(vals))
            ax_i.scatter(np.full(len(vals), pos) + jit, vals, s=4.5, c="#333333", alpha=0.55, linewidths=0, zorder=4)
            if cname != "Matrix":
                stars = p_to_stars(q_map.get((cls, cname), np.nan))
                if stars:
                    y_top = float(np.max(vals)) if len(vals) else 0.0
                    ax_i.text(pos, min(y_top + 2.5, 102.0), stars, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_i.set_xticks(range(len(classes_1i)))
    ax_i.set_xticklabels(classes_1i, fontsize=9.5)
    ax_i.set_ylim(-2, 108)
    ax_i.set_yticks([0, 30, 60, 90])
    ax_i.set_yticklabels(["0%", "30%", "60%", "90%"], fontsize=9)
    ax_i.set_ylabel("Fraction of cells in compartment", fontsize=10)
    leg_i = [
        mpatches.Patch(facecolor=COMPARTMENT_COLORS[c], edgecolor="#222222", lw=0.8, label=c)
        for c in comps_1i
    ]
    ax_i.legend(handles=leg_i, loc="upper right", bbox_to_anchor=(0.98, 0.99), ncol=2, frameon=False, fontsize=9)
    ax_i.text(-0.13, 1.05, "I", transform=ax_i.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel J: Interneuron log2(compartment / overall)
    ax_j.axhline(0.0, color="#444444", ls="--", lw=0.9, zorder=1)
    pvals_j = []
    for iname in INTERNEURON_ORDER:
        vals_s = edf.loc[(edf["interneuron"] == iname) & (edf["comp"] == "Striosome"), "log2fc"].to_numpy(float)
        if len(vals_s) >= 5:
            _, p = stats.wilcoxon(vals_s)
        else:
            p = np.nan
        pvals_j.append(p)
    vj_idx = [i for i, p in enumerate(pvals_j) if np.isfinite(p)]
    qj_map = {}
    if vj_idx:
        _, qv, _, _ = multipletests([pvals_j[i] for i in vj_idx], method="fdr_bh")
        for idx, q in zip(vj_idx, qv):
            qj_map[INTERNEURON_ORDER[idx]] = float(q)

    for ii, iname in enumerate(INTERNEURON_ORDER):
        for ki, (cname, off) in enumerate([("Matrix", -0.17), ("Striosome", 0.17)]):
            vals = edf.loc[(edf["interneuron"] == iname) & (edf["comp"] == cname), "log2fc"].to_numpy(float)
            pos = ii + off
            ax_j.boxplot(
                [vals], positions=[pos], widths=0.28, patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=COMPARTMENT_COLORS[cname], edgecolor="#222222", lw=0.85),
                medianprops=dict(color="#111111", lw=1.2),
                whiskerprops=dict(color="#222222", lw=0.85),
                capprops=dict(color="#222222", lw=0.0),
            )
            jit = rng.normal(0, 0.02, size=len(vals))
            ax_j.scatter(np.full(len(vals), pos) + jit, vals, s=4.5, c="#333333", alpha=0.55, linewidths=0, zorder=4)
            if cname == "Striosome":
                stars = p_to_stars(qj_map.get(iname, np.nan))
                if stars:
                    y_top = float(np.max(vals)) if len(vals) else 0.0
                    ax_j.text(pos, y_top + 0.18, stars, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_j.set_xticks(range(len(INTERNEURON_ORDER)))
    ax_j.set_xticklabels(INTERNEURON_ORDER, rotation=42, ha="right", fontsize=9)
    ax_j.set_ylim(-6.4, 2.8)
    ax_j.set_yticks([-6, -4, -2, 0, 2])
    ax_j.set_ylabel("log2(compartment / overall)", fontsize=10)
    leg_j = [
        mpatches.Patch(facecolor=COMPARTMENT_COLORS["Matrix"], edgecolor="#222222", lw=0.8, label="Matrix"),
        mpatches.Patch(facecolor=COMPARTMENT_COLORS["Striosome"], edgecolor="#222222", lw=0.8, label="Striosome"),
    ]
    ax_j.legend(handles=leg_j, loc="upper left", bbox_to_anchor=(0.01, 1.03), ncol=2, frameon=False, fontsize=9)
    ax_j.text(-0.13, 1.05, "J", transform=ax_j.transAxes, fontsize=14, fontweight="bold", va="top")

    # Panel K: Donor s12 TAC3-PLPP4 (top) and VIP (bottom) with Striosome & NUDAP hulls
    # Published Panel K plots High_Quality GM-zoned background (Spatial_NN_Zone 1..6) and
    # High_Quality interneurons (excluding the non-HQ ventral/claustrum VIP edge band).
    s12_df = s12_cache["df"]
    s12_hq = s12_df[s12_df["High_Quality"].astype(bool)].copy()
    s12_bg = s12_hq[s12_hq["Spatial_NN_Zone"].astype(str).isin(["1", "2", "3", "4", "5", "6"])]
    s12_hulls = s12_cache["hulls"]
    for ax_k, gname, label, dot_col, show_bar in [
        (ax_k1, "STR TAC3-PLPP4 GABA", "TAC3-PLPP4", "#984EA3", False),
        (ax_k2, "VIP GABA", "VIP", "#8C510A", True),
    ]:
        ax_k.scatter(
            s12_bg["x_position"], s12_bg["y_position"],
            s=0.45, c="#C6DBEF", alpha=0.60, linewidths=0, rasterized=True,
        )
        for poly in s12_hulls.get("Striosome", []):
            x_e, y_e = poly.exterior.xy
            ax_k.fill(x_e, y_e, facecolor="#F4A582", alpha=0.18, edgecolor="none", zorder=3)
            ax_k.plot(x_e, y_e, color="#B2182B", lw=0.95, alpha=0.95, zorder=4)
        for poly in s12_hulls.get("D1 NUDAP", []):
            x_e, y_e = poly.exterior.xy
            ax_k.fill(x_e, y_e, facecolor="#A1D99B", alpha=0.22, edgecolor="none", zorder=3)
            ax_k.plot(x_e, y_e, color="#238B45", lw=0.95, alpha=0.95, zorder=4)
        sub_in = s12_hq[s12_hq["Group_name"] == gname]
        ax_k.scatter(
            sub_in["x_position"], sub_in["y_position"],
            s=12.0, c=dot_col, alpha=0.88, edgecolors="#222222", linewidths=0.25, zorder=5, rasterized=True,
        )
        ax_k.set_aspect("equal")
        ax_k.axis("off")
        ax_k.scatter([0.36], [1.04], transform=ax_k.transAxes, s=26, c=dot_col, edgecolors="#222222", lw=0.4, clip_on=False)
        ax_k.text(0.41, 1.04, label, transform=ax_k.transAxes, fontsize=9.5, va="center", ha="left", color="#222222", clip_on=False)
        if show_bar:
            add_scalebar(ax_k, 5000.0, "5 mm", loc=(0.76, 0.02), lw=1.6, fontsize=8.5)

    ax_k1.text(-0.08, 1.06, "K", transform=ax_k1.transAxes, fontsize=14, fontweight="bold", va="top")
    leg_k = [
        mpatches.Patch(facecolor="#F4A582", edgecolor="#B2182B", lw=0.9, label="Striosome"),
        mlines.Line2D([], [], marker="^", linestyle="None", markersize=7,
                      markerfacecolor="#E5F5E0", markeredgecolor="#238B45", markeredgewidth=1.0, label="NUDAP"),
    ]
    ax_k2.legend(handles=leg_k, loc="upper center", bbox_to_anchor=(0.45, -0.02), ncol=1, frameon=False, fontsize=8.8)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.14)
    fig.savefig(out_dir / "fig1ijk.png", dpi=250)
    plt.close(fig)

    # Metrics
    tac3_s = edf.loc[(edf["interneuron"] == "TAC3-PLPP4") & (edf["comp"] == "Striosome"), "log2fc"].to_numpy(float)
    vip_s = edf.loc[(edf["interneuron"] == "VIP") & (edf["comp"] == "Striosome"), "log2fc"].to_numpy(float)
    lamp5_s = edf.loc[(edf["interneuron"] == "LAMP5-CXCL14") & (edf["comp"] == "Striosome"), "log2fc"].to_numpy(float)
    spn_meds = fdf.groupby("comp")["SPN"].median().to_dict()
    og_meds = fdf.groupby("comp")["Other Glia"].median().to_dict()
    s12_vip_hq_n = int((s12_hq["Group_name"] == "VIP GABA").sum())
    s12_tac3_hq_n = int((s12_hq["Group_name"] == "STR TAC3-PLPP4 GABA").sum())

    save_metrics(
        out_dir,
        {
            "n_donors": len(donors18),
            "s12_striosome_hulls": len(s12_hulls.get("Striosome", [])),
            "s12_nudap_hulls": len(s12_hulls.get("D1 NUDAP", [])),
            "s12_vip_hq_count": s12_vip_hq_n,
            "s12_tac3_plpp4_hq_count": s12_tac3_hq_n,
            "s12_bg_hq_zoned_count": int(len(s12_bg)),
            "tac3_plpp4_striosome_log2fc_mean": round(float(np.mean(tac3_s)), 4),
            "tac3_plpp4_striosome_log2fc_se": round(float(np.std(tac3_s, ddof=1) / np.sqrt(len(tac3_s))), 4),
            "vip_striosome_log2fc_mean": round(float(np.mean(vip_s)), 4),
            "lamp5_striosome_log2fc_mean": round(float(np.mean(lamp5_s)), 4),
            "vip_striosome_enriched": bool(np.mean(vip_s) > 0.5),
            "lamp5_striosome_enriched": bool(np.mean(lamp5_s) > 0.5),
            "spn_pct_medians": {k: round(float(v), 2) for k, v in spn_meds.items()},
            "other_glia_pct_medians": {k: round(float(v), 2) for k, v in og_meds.items()},
            "spn_pct_ordering_matrix_lt_strio_lt_nudap_kcnj6": bool(
                spn_meds["Matrix"] < spn_meds["Striosome"] < spn_meds["D1 NUDAP"] <= spn_meds["D1 KCNJ6"]
            ),
        },
    )


if __name__ == "__main__":
    main()
