# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "opencv-python-headless>=4.10",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figure 3F: Cross-validated L2 logistic regression striosome-like scores and exo-patch SPNs."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

N_CV_FOLDS = 5
ROSTRAL_Z_3F = {"marmoset": 12, "macaque": 8, "human": 8}
CURATED_MARKERS = {
    "marmoset": ["KCNIP1", "BACH2", "SPON1", "GRIN3A", "PHACTR2"],
    "macaque": ["KCNIP1", "BACH2", "SPON1", "TSHZ1", "BRINP3", "GALNTL6"],
    "human": ["KCNIP1", "BACH2", "LOXHD1"],
}


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get("RP_SEED", "0"))

    species_order = ["marmoset", "macaque", "human"]
    species_titles = {"marmoset": "Marmoset", "macaque": "Macaque", "human": "Human"}

    metrics: dict[str, object] = {"n_cv_folds": N_CV_FOLDS}
    summary_rows = []
    per_z_rows = []
    plot_cache = {}

    strio_gt_mat = True

    for sp in species_order:
        meta = t2.SPECIES_META[sp]
        df = t2.load_species_metadata(data_dir, sp, use_rotated_marmoset=True, include_str=True)

        # Exact Table S10 population: all QC-passed dorsal SPNs (NO STR mask filter)
        spn_mask = df["Group"].isin(t2.DORSAL_SPN_GROUPS)
        spn = df.loc[spn_mask].reset_index(drop=True).copy()
        y = spn["Group"].isin(t2.STRIOSOME_GROUPS).to_numpy(dtype=np.int32)
        n_strio = int(y.sum())
        n_mat = int((y == 0).sum())
        metrics[f"n_striosome_spns_{sp}"] = n_strio

        ln_path = data_dir / meta["ln"]
        _, var_symbols = t2.read_h5ad_index_and_symbols(ln_path)
        clean_idx = np.flatnonzero(t2.clean_gene_mask(var_symbols))
        clean_syms = [str(var_symbols[i]) for i in clean_idx]
        X_all = t2.extract_csr_subset(ln_path, spn["cell_label"].to_numpy(), clean_idx)

        # Global L2 model (C=10, saga, max_iter=500) across all slab-planes to select top 20 positive
        # and top 20 negative markers unioned with STAR Methods curated species-specific markers
        clf_global = LogisticRegression(C=10.0, solver="saga", max_iter=500, random_state=seed)
        clf_global.fit(X_all, y)
        coefs = clf_global.coef_[0]
        top_pos = list(np.argsort(coefs)[::-1][:20])
        top_neg = list(np.argsort(coefs)[:20])
        cur_local = [clean_syms.index(g) for g in CURATED_MARKERS[sp] if g in clean_syms]
        selected_local = sorted(set(top_pos + top_neg + cur_local))
        X_sel = X_all[:, selected_local]
        del X_all

        # 5-fold StratifiedGroupKFold out-of-fold log-odds decision scores grouped by slab_z_order
        cv = StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
        clf_cv = LogisticRegression(C=10.0, solver="saga", max_iter=500, random_state=seed)
        scores = cross_val_predict(
            clf_cv,
            X_sel,
            y,
            groups=spn["slab_z_order"].to_numpy(),
            cv=cv,
            method="decision_function",
        ).astype(np.float64)
        del X_sel

        spn["score"] = scores
        strio_scores = scores[y == 1]
        mat_scores = scores[y == 0]
        strio_cutoff = float(strio_scores.mean() + strio_scores.std(ddof=0))
        mat_cutoff = float(mat_scores.mean() + 3.0 * mat_scores.std(ddof=0))
        if not (strio_cutoff > mat_cutoff):
            strio_gt_mat = False

        metrics[f"strio_cutoff_{sp}"] = round(strio_cutoff, 3)
        metrics[f"matrix_cutoff_{sp}"] = round(mat_cutoff, 3)

        # Build striosome masks per section and compute inside/outside + distance to nearest mask
        strio_inside = np.zeros(len(spn), dtype=bool)
        strio_dist = np.full(len(spn), np.inf, dtype=np.float64)
        rostral_polys = []

        for z_val, idx_arr in spn.groupby("slab_z_order").groups.items():
            idx_np = np.asarray(idx_arr, dtype=np.int64)
            is_strio_z = y[idx_np] == 1
            strio_sub = spn.loc[idx_np[is_strio_z]]
            polys = t2.build_section_compartment_polygons(strio_sub, meta["strio_eps_um"], meta["bin_um"])
            if int(z_val) == ROSTRAL_Z_3F[sp]:
                rostral_polys = polys
            if not polys:
                continue
            xy_z = spn.loc[idx_np, ["x_um", "y_um"]].to_numpy()
            ins_z, dist_z = t2.classify_points_vs_polygons(xy_z, polys, compute_distance=True)
            strio_inside[idx_np] = ins_z
            strio_dist[idx_np] = dist_z

        spn["inside_mask"] = strio_inside
        spn["outside_dist_um"] = strio_dist
        spn["high_score"] = spn["score"] >= strio_cutoff
        spn["far_outside"] = (~spn["inside_mask"]) & (spn["outside_dist_um"] >= meta["far_cutoff_um"])
        spn["exo_candidate"] = (y == 1) & spn["far_outside"] & spn["high_score"]

        strio_only = spn.loc[y == 1]
        n_outside = int((~strio_only["inside_mask"]).sum())
        outside_pct = 100.0 * n_outside / float(n_strio)
        n_near_of_out = int(((~strio_only["inside_mask"]) & (strio_only["outside_dist_um"] < meta["far_cutoff_um"])).sum())
        near_of_out_pct = 100.0 * n_near_of_out / float(n_outside) if n_outside > 0 else 0.0
        n_exo = int(spn["exo_candidate"].sum())
        exo_pct_of_strio = 100.0 * n_exo / float(n_strio)

        metrics[f"n_exopatch_candidates_{sp}"] = n_exo
        metrics[f"exopatch_pct_{sp}"] = round(exo_pct_of_strio, 3)
        metrics[f"outside_mask_pct_{sp}"] = round(outside_pct, 2)
        metrics[f"near_of_outside_pct_{sp}"] = round(near_of_out_pct, 2)
        z_show = ROSTRAL_Z_3F[sp]
        metrics[f"exopatch_showcase_{sp}_z{z_show}"] = int(
            strio_only.loc[strio_only["slab_z_order"] == z_show, "exo_candidate"].sum()
        )

        summary_rows.append(
            {
                "species": sp,
                "n_matrix_spns": n_mat,
                "n_striosome_spns": n_strio,
                "strio_cutoff_mean_p1sd": round(strio_cutoff, 4),
                "matrix_cutoff_mean_p3sd": round(mat_cutoff, 4),
                "outside_mask_pct": round(outside_pct, 2),
                "near_of_outside_pct": round(near_of_out_pct, 2),
                "n_exopatch_candidates": n_exo,
                "exopatch_pct_of_strio": round(exo_pct_of_strio, 3),
            }
        )

        for z_val, sub_z in strio_only.groupby("slab_z_order"):
            per_z_rows.append(
                {
                    "species": sp,
                    "slab_plane_z_order": int(z_val),
                    "all_striosome_SPNs": len(sub_z),
                    "all_exo_patch_candidates": int(sub_z["exo_candidate"].sum()),
                    "D1_striosome_SPNs": int((sub_z["Group"] == "STRd D1 Striosome SPN").sum()),
                    "D1_exo_patch_candidates": int(((sub_z["Group"] == "STRd D1 Striosome SPN") & sub_z["exo_candidate"]).sum()),
                    "D2_striosome_SPNs": int((sub_z["Group"] == "STRd D2 Striosome SPN").sum()),
                    "D2_exo_patch_candidates": int(((sub_z["Group"] == "STRd D2 Striosome SPN") & sub_z["exo_candidate"]).sum()),
                }
            )

        # Cache rostral STR section for plotting (left column shows ONLY Striosome-Group SPNs per Figure 3F)
        z_rost = ROSTRAL_Z_3F[sp]
        sec_str = df[(df["slab_z_order"] == z_rost) & (df["STR"].astype(bool))]
        spn_rost = spn[(spn["slab_z_order"] == z_rost) & (spn["STR"].astype(bool))].copy()
        strio_rost = spn_rost[spn_rost["Group"].isin(t2.STRIOSOME_GROUPS)].sort_values("score", ascending=True)
        high_in_near = spn_rost[(spn_rost["Group"].isin(t2.STRIOSOME_GROUPS)) & spn_rost["high_score"] & (~spn_rost["far_outside"])]
        high_away = spn_rost[spn_rost["exo_candidate"]]

        plot_cache[sp] = {
            "bg_xy": sec_str[["x_um", "y_um"]].to_numpy(),
            "score_xy": strio_rost[["x_um", "y_um"]].to_numpy(),
            "score_val": strio_rost["score"].to_numpy(),
            "in_near_xy": high_in_near[["x_um", "y_um"]].to_numpy(),
            "away_xy": high_away[["x_um", "y_um"]].to_numpy(),
            "polys": rostral_polys,
        }

    metrics["strio_cutoff_gt_matrix_cutoff_all_species"] = strio_gt_mat
    pd.DataFrame(summary_rows).to_csv(out_dir / "fig3f_exopatch_summary.csv", index=False)
    pd.DataFrame(per_z_rows).to_csv(out_dir / "fig3f_exopatch_by_plane.csv", index=False)

    # Render Figure 3F (3 rows = species, 2 columns = score map + high-score away vs in/near)
    fig = plt.figure(figsize=(6.8, 11.4), dpi=300)
    gs = fig.add_gridspec(3, 2, wspace=0.05, hspace=0.08)

    norm = Normalize(vmin=-15.0, vmax=15.0)
    cmap = plt.get_cmap("RdYlBu_r")
    pt_s = {"marmoset": 0.6, "macaque": 0.4, "human": 0.3}

    for row_i, sp in enumerate(species_order):
        pc = plot_cache[sp]
        invert_y = sp != "marmoset"

        # Left column: Striosome-like score
        ax_l = fig.add_subplot(gs[row_i, 0])
        ax_l.scatter(pc["bg_xy"][:, 0], pc["bg_xy"][:, 1], c="#e4e4e4", s=pt_s[sp] * 0.7, lw=0, rasterized=True, zorder=1)
        ax_l.scatter(
            pc["score_xy"][:, 0],
            pc["score_xy"][:, 1],
            c=pc["score_val"],
            cmap=cmap,
            norm=norm,
            s=pt_s[sp],
            lw=0,
            rasterized=True,
            zorder=2,
        )
        t2.plot_polygons(ax_l, pc["polys"], facecolor="none", edgecolor="black", linewidth=0.65, zorder=3, smooth=True)
        ax_l.set_aspect("equal")
        if invert_y:
            ax_l.invert_yaxis()
        ax_l.axis("off")
        ax_l.text(-0.04, 0.99, species_titles[sp], transform=ax_l.transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold")

        # Right column: High striosome score cells (away from masks vs in or near masks)
        ax_r = fig.add_subplot(gs[row_i, 1])
        ax_r.scatter(pc["bg_xy"][:, 0], pc["bg_xy"][:, 1], c="#dedede", s=pt_s[sp] * 0.7, lw=0, rasterized=True, zorder=1)
        t2.plot_polygons(ax_r, pc["polys"], facecolor="none", edgecolor="#555555", linewidth=0.55, zorder=2, smooth=True)
        if len(pc["in_near_xy"]):
            ax_r.scatter(pc["in_near_xy"][:, 0], pc["in_near_xy"][:, 1], c="#333333", s=pt_s[sp] * 1.4, lw=0, rasterized=True, zorder=3)
        if len(pc["away_xy"]):
            ax_r.scatter(pc["away_xy"][:, 0], pc["away_xy"][:, 1], c="#c94da1", s=8.5, lw=0.25, edgecolors="white", rasterized=True, zorder=4)
        ax_r.set_aspect("equal")
        if invert_y:
            ax_r.invert_yaxis()
        ax_r.axis("off")

    # Bottom-left horizontal colorbar
    cax = fig.add_axes([0.08, 0.055, 0.38, 0.018])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-15, 0, 15])
    cb.ax.tick_params(labelsize=9.5)
    cb.set_label("Striosome-like score", fontsize=10.5)

    # Bottom-right legend
    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#c94da1", markeredgecolor="none", markersize=8.5, label="Away from masks"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333", markeredgecolor="none", markersize=8.5, label="In or near masks"),
    ]
    fig.legend(
        handles=leg_handles,
        title="High striosome score cells",
        title_fontsize=10.0,
        loc="lower right",
        bbox_to_anchor=(0.97, 0.012),
        frameon=False,
        fontsize=9.5,
    )

    fig.text(0.015, 0.985, "F", fontsize=14, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.96, bottom=0.11)
    fig.savefig(out_dir / "fig3f.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
