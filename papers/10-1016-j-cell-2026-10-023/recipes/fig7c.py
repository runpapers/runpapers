# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""Reproduce Figure 7C: GPi Core/Shell spatial marker maps, spatial dot plot, and snRNA-seq expressologs."""

from __future__ import annotations

import math

import anndata as ad
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy.stats import rankdata

from _bg_spatial_t3 import (
    ALL_GP_GROUPS,
    GPI_GROUPS,
    GROUP_COLORS,
    SPECIES_FILES,
    SPECIES_ORDER,
    SPECIES_TITLE,
    draw_scalebar,
    extract_h5ad_expression,
    get_paths,
    load_region_polygons,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

SECTION_Z = {"marmoset": 22, "macaque": 15, "human": 12}
MAP_GENES = ["TAFA4", "SLC17A6"]
DOT_GENES = ["MEIS1", "SLC17A6", "FOXP2", "TAFA4"]
SNRNA_GROUPS_4 = [
    "GPe MEIS2-SOX6 GABA",
    "GPi Shell GABA-Glut",
    "GPi Core GABA",
    "GPe SOX6-CTXND1 GABA",
]
SNRNA_SHORT_4 = [
    "GPe MEIS2-\nSOX6",
    "GPi Shell",
    "GPi Core",
    "GPe SOX6-\nCTXND1",
]
SNRNA_SP_COLORS = {"human": "#1f77b4", "macaque": "#2ca02c", "marmoset": "#e15759"}


def _compute_snrna_expressologs(data_dir) -> dict:
    """Compute per-species per-Group mean ln(CPM+1) and 3-primate Spearman expressolog AUROCs."""
    ccm = pd.read_csv(
        data_dir / "cell_to_cluster_membership.csv",
        usecols=["cell_label", "cluster_alias"],
    )
    ct = pd.read_csv(
        data_dir / "cluster_to_cluster_annotation_membership.csv",
        usecols=["cluster_alias", "cluster_annotation_term_set_name", "cluster_annotation_term_name"],
    )
    ct_g = ct[ct["cluster_annotation_term_set_name"] == "Group"][
        ["cluster_alias", "cluster_annotation_term_name"]
    ].drop_duplicates(subset=["cluster_alias"])

    meta = ccm.merge(ct_g, on="cluster_alias", how="inner")
    meta["species"] = meta["cluster_alias"].str.split("-").str[0].str.lower()
    meta.rename(columns={"cluster_annotation_term_name": "Group"}, inplace=True)
    meta = meta[meta["species"].isin(SPECIES_ORDER)].copy()

    # Find Groups present in all 3 primates
    sp_groups = {sp: set(meta.loc[meta["species"] == sp, "Group"]) for sp in SPECIES_ORDER}
    shared_groups = sorted(set.intersection(*sp_groups.values()))
    group_to_idx = {g: i for i, g in enumerate(shared_groups)}
    sp_to_idx = {sp: i for i, sp in enumerate(SPECIES_ORDER)}
    n_g = len(shared_groups)

    meta = meta[meta["Group"].isin(group_to_idx)].copy()
    meta["sg_idx"] = meta["species"].map(sp_to_idx) * n_g + meta["Group"].map(group_to_idx)

    h5_path = data_dir / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad"
    adata = ad.read_h5ad(h5_path, backed="r")
    try:
        obs_names = pd.Index(adata.obs_names.astype(str))
        var_syms = adata.var["gene_symbol"].astype(str).to_numpy()
        n_cells, n_genes = adata.shape
    finally:
        adata.file.close()

    sg_by_obs = pd.Series(meta["sg_idx"].to_numpy(), index=meta["cell_label"].astype(str))
    sg_aligned = sg_by_obs.reindex(obs_names).fillna(-1).to_numpy(dtype=np.int64)

    n_sg = 3 * n_g
    sums = np.zeros((n_sg, n_genes), dtype=np.float64)
    counts = np.zeros(n_sg, dtype=np.int64)

    import h5py

    chunk = 100_000
    with h5py.File(h5_path, "r") as f:
        x_node = f["X"]
        indptr = x_node["indptr"][:]
        x_data = x_node["data"]
        x_indices = x_node["indices"]
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            sg_c = sg_aligned[start:stop]
            valid = sg_c >= 0
            if not valid.any():
                continue
            p0 = int(indptr[start])
            p1 = int(indptr[stop])
            b_ptr = indptr[start : stop + 1] - p0
            block = sps.csr_matrix((x_data[p0:p1], x_indices[p0:p1], b_ptr), shape=(stop - start, n_genes))
            rows = np.flatnonzero(valid)
            ind = sps.csr_matrix(
                (np.ones(len(rows), dtype=np.float64), (sg_c[valid], rows)),
                shape=(n_sg, stop - start),
            )
            sums += (ind @ block).toarray()
            counts += np.bincount(sg_c[valid], minlength=n_sg)

    means_log2 = sums / np.maximum(counts[:, None], 1)
    means_ln = means_log2 * math.log(2.0)

    # Reshape into (3, n_g, n_genes)
    mat_ln = means_ln.reshape(3, n_g, n_genes)
    sym_to_col = {s: i for i, s in enumerate(var_syms)}

    # Extract 4 GP group profiles for the 4 target genes
    gp_profiles = {}
    for g in DOT_GENES:
        ci = sym_to_col[g]
        gp_profiles[g] = {}
        for sp in SPECIES_ORDER:
            si = sp_to_idx[sp]
            gp_profiles[g][sp] = {
                grp: float(mat_ln[si, group_to_idx[grp], ci]) for grp in SNRNA_GROUPS_4
            }

    # Compute 3-primate Spearman expressolog AUROCs across all shared Groups
    stds = mat_ln.std(axis=1)  # (3, n_genes)
    valid_gene_mask = np.all(stds > 1e-12, axis=0)
    valid_cols = np.flatnonzero(valid_gene_mask)
    valid_syms = var_syms[valid_cols]
    col_in_valid = {s: i for i, s in enumerate(valid_syms)}

    # Rank-standardize each gene column across the shared Groups per species
    z_ranks = []
    for si in range(3):
        sub = mat_ln[si][:, valid_cols]  # (n_g, n_valid)
        rk = np.apply_along_axis(rankdata, 0, sub)
        rk -= rk.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(rk, axis=0, keepdims=True)
        norms[norms == 0.0] = 1.0
        z_ranks.append((rk / norms).astype(np.float64))

    aurocs = {}
    n_valid = len(valid_cols)
    for g in DOT_GENES:
        gi = col_in_valid[g]
        pair_scores = []
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                corrs = z_ranks[a][:, gi] @ z_ranks[b]  # correlation of g in spA vs all genes in spB
                ranks = rankdata(corrs, method="average")
                auroc = float((ranks[gi] - 1.0) / (n_valid - 1.0))
                pair_scores.append(auroc)
        aurocs[g] = float(np.mean(pair_scores))

    return {
        "n_shared_groups": n_g,
        "n_valid_genes": n_valid,
        "gp_profiles_lncpm": gp_profiles,
        "spearman_auroc_3primate": aurocs,
    }


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    # Load spatial GP cells and expression for all 3 species
    sp_sec_data = {}
    sp_dot_means = {}
    sp_dot_fracs = {}
    global_min, global_max = float("inf"), float("-inf")

    for sp in SPECIES_ORDER:
        obs = load_species_obs(data_dir, sp, need_annot=True)
        ln_path = data_dir / SPECIES_FILES[sp]["ln"]

        # Section GP cells for spatial maps (TAFA4 & SLC17A6)
        z = SECTION_Z[sp]
        sec_gp = obs[(obs["z_order"] == z) & obs["Group"].isin(ALL_GP_GROUPS) & (obs["GPi"] | obs["GPe"])].copy().reset_index(drop=True)
        sec_mat, sec_genes = extract_h5ad_expression(ln_path, sec_gp["cell_label"], genes=MAP_GENES, clean_only=True)
        sec_gmap = {g: sec_mat[:, i] for i, g in enumerate(sec_genes)}
        for g in sec_genes:
            global_min = min(global_min, float(sec_gmap[g].min()))
            global_max = max(global_max, float(sec_gmap[g].max()))
        sec_key = str(sec_gp["brain_section_barcode"].iloc[0]) if sp == "marmoset" else f"zpos-{z}"
        sp_sec_data[sp] = {
            "df": sec_gp,
            "expr": sec_gmap,
            "gpi_polys": load_region_polygons(data_dir, sp, sec_key, "GPi"),
            "gpe_polys": load_region_polygons(data_dir, sp, sec_key, "GPe"),
        }

        # All GPi Core / GPi Shell cells in GPi == True for spatial dot plot (matches figure_7.ipynb cell 7 & 22)
        gpi_all = obs[obs["GPi"] & obs["Group"].isin(GPI_GROUPS)].copy().reset_index(drop=True)
        dot_mat, dot_found = extract_h5ad_expression(ln_path, gpi_all["cell_label"], genes=DOT_GENES, clean_only=True)
        dot_idx = {g: i for i, g in enumerate(dot_found)}
        for grp in GPI_GROUPS:
            m = (gpi_all["Group"] == grp).to_numpy()
            for g in DOT_GENES:
                if g in dot_idx and m.any():
                    vals = dot_mat[m, dot_idx[g]]
                    sp_dot_means[(sp, grp, g)] = float(vals.mean())
                    sp_dot_fracs[(sp, grp, g)] = float((vals > 0.0).mean())
                else:
                    sp_dot_means[(sp, grp, g)] = float("nan")
                    sp_dot_fracs[(sp, grp, g)] = float("nan")

    # Compute cross-species snRNA-seq expressolog profiles and 3-primate AUROCs
    snrna = _compute_snrna_expressologs(data_dir)

    # Render Figure 7C (Left: 2x3 spatial maps; Middle: spatial dotplot; Right: 4 snRNA-seq curves)
    fig = plt.figure(figsize=(13.6, 4.3), dpi=220)
    outer = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.48, 0.96, 1.06], wspace=0.20)

    # Left: 2x3 spatial TAFA4 / SLC17A6 maps + shared YlGnBu colorbar
    gs_l = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[0, 0], width_ratios=[1.0, 1.15, 1.0, 0.10], wspace=0.06, hspace=0.18)
    norm_sp = mcolors.Normalize(vmin=global_min, vmax=global_max)
    sm_sp = plt.cm.ScalarMappable(cmap="YlGnBu", norm=norm_sp)
    sm_sp.set_array([])

    subpanel_max_lncpm = {}
    for r_i, g in enumerate(MAP_GENES):
        for c_i, sp in enumerate(SPECIES_ORDER):
            ax = fig.add_subplot(gs_l[r_i, c_i])
            sd = sp_sec_data[sp]
            df = sd["df"]
            vals = sd["expr"][g]
            subpanel_max_lncpm[f"{sp}_{g}"] = float(vals.max())
            # Reproduce published per-subpanel autoscaling (sns.scatterplot ignoring vmin/vmax
            # without hue_norm) while retaining the shared 0..5.7 colorbar on the right.
            norm_panel = mcolors.Normalize(vmin=float(vals.min()), vmax=max(float(vals.max()), 1e-6))
            order = np.argsort(vals)
            ax.scatter(
                df["x_um"].to_numpy()[order],
                df["y_um"].to_numpy()[order],
                c=vals[order],
                cmap="YlGnBu",
                norm=norm_panel,
                s=11.0 if sp != "human" else 13.0,
                edgecolors="#cccccc",
                linewidths=0.25,
                rasterized=True,
            )
            for poly in sd["gpi_polys"]:
                p_cl = np.vstack([poly, poly[0]])
                ax.plot(p_cl[:, 0], p_cl[:, 1], color="#1f8a2c", linewidth=0.7)
            for poly in sd["gpe_polys"]:
                p_cl = np.vstack([poly, poly[0]])
                ax.plot(p_cl[:, 0], p_cl[:, 1], color="#f2a21b", linewidth=0.7)
            ax.set_aspect("equal", adjustable="box")
            if sp != "marmoset":
                ax.invert_yaxis()
            ax.axis("off")
            if r_i == 0 and c_i == 1:
                ax.set_title("TAFA4", fontsize=9.5, pad=18)
            if r_i == 1 and c_i == 1:
                ax.set_title("SLC17A6", fontsize=9.5, pad=3)
            if r_i == 0:
                ax.text(0.50, 1.04, SPECIES_TITLE[sp], transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            if r_i == 1:
                draw_scalebar(ax, 1000.0, "1 mm", loc="lower left", pad_frac=(0.06, -0.06), lw=1.2, fontsize=7.0)

    cax_sp = fig.add_subplot(gs_l[:, 3])
    cb_sp = fig.colorbar(sm_sp, cax=cax_sp)
    cb_sp.set_label("log1p batch normalized", rotation=270, labelpad=11, fontsize=7.5)
    cb_sp.ax.tick_params(labelsize=7.0)

    # Middle: Spatial expression dot plot (MEIS1, SLC17A6, FOXP2, TAFA4 x [GPi Core | GPi Shell] x 3 species)
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.0, 0.28], hspace=0.18)
    ax_dot = fig.add_subplot(gs_m[0, 0])
    dot_means_valid = [v for v in sp_dot_means.values() if not math.isnan(v)]
    dot_vmax = max(dot_means_valid) if dot_means_valid else 3.0
    dot_norm = mcolors.Normalize(vmin=0.0, vmax=dot_vmax)
    dot_cmap = plt.get_cmap("Reds")
    max_s = 135.0

    def _xpos(gi: int, si: int) -> float:
        return gi * 4.0 + si

    for gi in range(2):
        for si in range(3):
            ax_dot.axvline(_xpos(gi, si), color="#e2e2e2", linewidth=0.55, zorder=0)
    ax_dot.axvline(3.0, color="#a8a8a8", linewidth=0.9, zorder=1)

    for r_i, g in enumerate(DOT_GENES):
        y = len(DOT_GENES) - 1 - r_i
        for gi, grp in enumerate(GPI_GROUPS):
            for si, sp in enumerate(SPECIES_ORDER):
                mv = sp_dot_means[(sp, grp, g)]
                fv = sp_dot_fracs[(sp, grp, g)]
                if math.isnan(mv):
                    continue
                ax_dot.scatter(
                    _xpos(gi, si),
                    y,
                    s=max(fv * max_s, 1.5),
                    color=dot_cmap(dot_norm(mv)),
                    edgecolors="#666666",
                    linewidths=0.45,
                    zorder=3,
                )

    ax_dot.set_xlim(-0.6, 6.6)
    ax_dot.set_ylim(-0.6, len(DOT_GENES) - 0.4)
    ax_dot.set_yticks([len(DOT_GENES) - 1 - i for i in range(len(DOT_GENES))])
    ax_dot.set_yticklabels(DOT_GENES, fontsize=8.5)
    ax_dot.set_xticks([1.0, 5.0])
    ax_dot.set_xticklabels(["GPi Core", "GPi Shell"], fontsize=9.0)
    ax_dot.xaxis.tick_top()
    for tick, grp in zip(ax_dot.get_xticklabels(), GPI_GROUPS):
        tick.set_color(GROUP_COLORS[grp])
    ax_dot.tick_params(length=0)
    ax_dot.set_frame_on(False)
    ax_dot.set_title("Spatial Expression", fontsize=10.5, pad=18)

    # Species sub-column initials below dots
    for gi in range(2):
        for si, lbl in enumerate(("Mm", "Mc", "Hs")):
            ax_dot.text(_xpos(gi, si), -0.95, lbl, ha="center", va="top", fontsize=6.5, color="#444444")

    ax_dleg = fig.add_subplot(gs_m[1, 0])
    ax_dleg.axis("off")
    cax_d = ax_dleg.inset_axes([0.02, 0.40, 0.42, 0.22])
    sm_d = plt.cm.ScalarMappable(cmap=dot_cmap, norm=dot_norm)
    sm_d.set_array([])
    cb_d = fig.colorbar(sm_d, cax=cax_d, orientation="horizontal")
    cb_d.set_label("Mean log1p batch normalized", fontsize=6.8, labelpad=2)
    cb_d.ax.tick_params(labelsize=6.8)

    ax_dleg.text(0.75, 0.92, "Fraction expressing", transform=ax_dleg.transAxes, ha="center", va="top", fontsize=7.5)
    for xl, fr, lbl in zip(np.linspace(0.54, 0.96, 4), (0.25, 0.50, 0.75, 1.0), ("25%", "50%", "75%", "100%")):
        ax_dleg.scatter(xl, 0.52, s=fr * max_s, color="#8c8c8c", edgecolors="#555555", linewidths=0.4, transform=ax_dleg.transAxes, clip_on=False)
        ax_dleg.text(xl, 0.16, lbl, transform=ax_dleg.transAxes, ha="center", va="top", fontsize=6.8)

    # Right: 4 stacked snRNA-seq expressolog profiles (ln(CPM+1))
    gs_r = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0, 2], hspace=0.14)
    xs = np.arange(4)
    y_max_cfg = {"MEIS1": 6.5, "SLC17A6": 5.2, "FOXP2": 8.5, "TAFA4": 6.3}
    y_ticks_cfg = {"MEIS1": [0, 6], "SLC17A6": [0, 4], "FOXP2": [0, 8], "TAFA4": [0, 4]}

    for r_i, g in enumerate(DOT_GENES):
        ax_r = fig.add_subplot(gs_r[r_i, 0])
        for sp in ("human", "macaque", "marmoset"):
            ys = [snrna["gp_profiles_lncpm"][g][sp][grp] for grp in SNRNA_GROUPS_4]
            ax_r.plot(xs, ys, color=SNRNA_SP_COLORS[sp], marker="o", markersize=2.6, linewidth=1.1, label=sp)
        auroc_3p = snrna["spearman_auroc_3primate"][g]
        ax_r.text(
            0.03,
            0.94,
            f"{g}: {auroc_3p:.4f} (3-primate AUROC)",
            transform=ax_r.transAxes,
            ha="left",
            va="top",
            fontsize=7.3,
        )
        ax_r.set_xlim(-0.2, 3.2)
        ax_r.set_ylim(-0.3, y_max_cfg[g])
        ax_r.set_yticks(y_ticks_cfg[g])
        ax_r.tick_params(axis="y", labelsize=7.5)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)
        ax_r.set_xticks(xs)
        if r_i < 3:
            ax_r.set_xticklabels([])
        else:
            ax_r.set_xticklabels(SNRNA_SHORT_4, fontsize=7.0)
        if r_i == 0:
            ax_r.set_title("RNAseq Expression", fontsize=10.5, pad=6)
            ax_r.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.2, labelspacing=0.2)
        if r_i == 1:
            ax_r.set_ylabel("Mean logCPM (ln)", fontsize=8.5, labelpad=4)

    fig.text(0.008, 0.96, "C", fontsize=12, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.12)
    fig.savefig(out_dir / "fig7c.png", dpi=220)
    plt.close(fig)

    # Compute target metrics
    prof = snrna["gp_profiles_lncpm"]
    shell_snrna_ok = all(
        prof[g][sp]["GPi Shell GABA-Glut"] > prof[g][sp]["GPi Core GABA"]
        for g in ("MEIS1", "SLC17A6")
        for sp in SPECIES_ORDER
    )
    core_snrna_ok = all(
        prof[g][sp]["GPi Core GABA"] > prof[g][sp]["GPi Shell GABA-Glut"]
        for g in ("FOXP2", "TAFA4")
        for sp in SPECIES_ORDER
    )
    spatial_ok = (
        all(sp_dot_means[(sp, "GPi Shell GABA-Glut", g)] > sp_dot_means[(sp, "GPi Core GABA", g)] for g in ("MEIS1", "SLC17A6") for sp in SPECIES_ORDER)
        and all(sp_dot_means[(sp, "GPi Core GABA", "TAFA4")] > sp_dot_means[(sp, "GPi Shell GABA-Glut", "TAFA4")] for sp in SPECIES_ORDER)
        and all(sp_dot_means[(sp, "GPi Core GABA", "FOXP2")] > sp_dot_means[(sp, "GPi Shell GABA-Glut", "FOXP2")] for sp in ("macaque", "human"))
    )

    # Measure GPi Core TAFA4 max and mean on marmoset z22 and human z12
    tafa4_core_stats = {}
    for sp in ("marmoset", "human"):
        df_s = sp_sec_data[sp]["df"]
        vals_t = sp_sec_data[sp]["expr"]["TAFA4"]
        is_core = (df_s["Group"] == "GPi Core GABA").to_numpy()
        tafa4_core_stats[sp] = {
            "max": float(vals_t[is_core].max()),
            "mean": float(vals_t[is_core].mean()),
            "n_core": int(is_core.sum()),
        }

    metrics = {
        "gpi_shell_markers_enriched_snrna": bool(shell_snrna_ok),
        "gpi_core_markers_enriched_snrna": bool(core_snrna_ok),
        "gpi_spatial_markers_concordant": bool(spatial_ok),
        "snrna_meis1_gpi_shell_mean_lncpm": float(np.mean([prof["MEIS1"][sp]["GPi Shell GABA-Glut"] for sp in SPECIES_ORDER])),
        "snrna_slc17a6_gpi_shell_mean_lncpm": float(np.mean([prof["SLC17A6"][sp]["GPi Shell GABA-Glut"] for sp in SPECIES_ORDER])),
        "snrna_foxp2_gpi_core_mean_lncpm": float(np.mean([prof["FOXP2"][sp]["GPi Core GABA"] for sp in SPECIES_ORDER])),
        "snrna_tafa4_gpi_core_mean_lncpm": float(np.mean([prof["TAFA4"][sp]["GPi Core GABA"] for sp in SPECIES_ORDER])),
        "meis1_conservation_auroc": snrna["spearman_auroc_3primate"]["MEIS1"],
        "slc17a6_conservation_auroc": snrna["spearman_auroc_3primate"]["SLC17A6"],
        "foxp2_conservation_auroc": snrna["spearman_auroc_3primate"]["FOXP2"],
        "tafa4_conservation_auroc": snrna["spearman_auroc_3primate"]["TAFA4"],
        "marmoset_z22_gpi_core_tafa4_max": tafa4_core_stats["marmoset"]["max"],
        "marmoset_z22_gpi_core_tafa4_mean": tafa4_core_stats["marmoset"]["mean"],
        "human_z12_gpi_core_tafa4_max": tafa4_core_stats["human"]["max"],
        "human_z12_gpi_core_tafa4_mean": tafa4_core_stats["human"]["mean"],
        "spatial_map_global_vmax": float(global_max),
        "spatial_subpanel_max_lncpm": subpanel_max_lncpm,
        "snrna_n_shared_groups": snrna["n_shared_groups"],
        "snrna_gp_profiles_lncpm": prof,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
