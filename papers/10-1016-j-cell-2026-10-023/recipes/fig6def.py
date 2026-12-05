# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scikit-learn>=1.4",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
# ]
# ///
"""Reproduce Figure 6D-F: STH scaled PCA, longitudinal LOWESS gene gradients, and spatial ADCYAP1."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

from _bg_spatial_t3 import (
    SPECIES_FILES,
    SPECIES_ORDER,
    SPECIES_TITLE,
    compute_sth_axes,
    draw_scalebar,
    extract_h5ad_expression,
    get_paths,
    load_species_obs,
    save_metrics,
    setup_mpl,
)

STH_PLANES = {
    "marmoset": [29, 30, 31, 32],
    "macaque": [18, 19, 20, 21, 22],
    "human": [14, 15],
}

# 0-based PC indices shown in Figure 6D (top = longitudinal, bottom = transverse + R-C)
FIG6D_PCS = {
    "marmoset": (2, 3),
    "macaque": (2, 4),
    "human": (3, 2),
}

FIG6E_GENES = {
    "marmoset": [
        ("SCN9A", "#1f9ad6"),
        ("TNNT1", "#9acd32"),
        ("SCN4B", "#ec7fb4"),
        ("SLIT2", "#7a1647"),
        ("ADCYAP1", "#d62728"),
        ("CALB2", "#7a5195"),
        ("DRD2", "#2ca02c"),
    ],
    "macaque": [
        ("HTR2C", "#e69f00"),
        ("TACR1", "#6b3e1e"),
        ("GPC5", "#1b786c"),
        ("SYT2", "#3b4992"),
        ("ADCYAP1", "#d62728"),
        ("CALB2", "#7a5195"),
        ("DRD2", "#2ca02c"),
    ],
    "human": [
        ("DCC", "#66c2a5"),
        ("SORCS3", "#9b6b5c"),
    ],
}


def _plot_sth_scalar_strip(
    ax: plt.Axes,
    sth_df,
    values: np.ndarray,
    species: str,
    planes: list[int],
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    label_tl: str = "",
    sort_high_on_top: bool = False,
) -> plt.cm.ScalarMappable:
    invert_y = species != "marmoset"
    spans_x, spans_y = [], []
    centers = {}
    for z in planes:
        sub = sth_df[sth_df["z_order"] == z]
        x = sub["x_um"].to_numpy()
        y = sub["y_um"].to_numpy()
        spans_x.append(float(x.max() - x.min()))
        spans_y.append(float(y.max() - y.min()))
        centers[z] = (float(0.5 * (x.min() + x.max())), float(0.5 * (y.min() + y.max())))

    half_x = 0.5 * max(spans_x) * 1.25
    half_y = 0.5 * max(spans_y) * 1.32
    step_x = 2.0 * half_x * 0.92
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for idx, z in enumerate(planes):
        m = (sth_df["z_order"] == z).to_numpy()
        cx, cy = centers[z]
        sx = sth_df["x_um"].to_numpy()[m] - cx + idx * step_x
        sy = sth_df["y_um"].to_numpy()[m] - cy
        sv = values[m]
        if sort_high_on_top:
            order = np.argsort(sv)
            sx, sy, sv = sx[order], sy[order], sv[order]
        ax.scatter(sx, sy, c=sv, cmap=cmap, norm=norm, s=2.2, linewidths=0, rasterized=True)

    ax.set_xlim(-half_x * 1.05, (len(planes) - 1) * step_x + half_x * 1.05)
    ax.set_ylim((half_y, -half_y) if invert_y else (-half_y, half_y))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_side in ax.spines.values():
        sp_side.set_linewidth(0.75)
        sp_side.set_edgecolor("#333333")
    if label_tl:
        ax.text(0.02, 0.92, label_tl, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, style="italic")
    draw_scalebar(ax, 1000.0, "", loc="lower left", pad_frac=(0.04, 0.08), lw=2.8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return sm


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    sp_data = {}
    for sp in SPECIES_ORDER:
        obs = load_species_obs(data_dir, sp, need_annot=True)
        planes = STH_PLANES[sp]
        sth = obs[(obs["Group"] == "STH PVALB-PITX2 Glut") & (obs["STH"]) & (obs["z_order"].isin(planes))].copy().reset_index(drop=True)
        maj, minor = compute_sth_axes(sth, sp)
        maj_norm = (maj - float(maj.min())) / max(float(maj.max() - maj.min()), 1e-6)
        sth["maj"] = maj
        sth["maj_norm"] = maj_norm
        sth["minor"] = minor

        ln_path = data_dir / SPECIES_FILES[sp]["ln"]
        expr, clean_genes = extract_h5ad_expression(ln_path, sth["cell_label"], clean_only=True)
        raw_path = data_dir / SPECIES_FILES[sp]["bnraw"]
        raw_expr, raw_genes = extract_h5ad_expression(raw_path, sth["cell_label"], clean_only=True)

        # StandardScaler-scaled non-spatial PCA with 0-based PC indices matching Figure 6D
        scaled = StandardScaler().fit_transform(expr.astype(np.float64))
        pca = PCA(n_components=10, svd_solver="full", random_state=0)
        pcs = pca.fit_transform(scaled)

        pc_long_idx, pc_trans_idx = FIG6D_PCS[sp]
        pc_long = pcs[:, pc_long_idx].copy()
        pc_trans = pcs[:, pc_trans_idx].copy()

        # Orient deterministically to match Figure 6D: longitudinal high-red at VM (low major axis),
        # transverse/R-C high-red at caudal (high z_order)
        r_long_maj = float(pearsonr(pc_long, maj).statistic)
        if r_long_maj > 0:
            pc_long = -pc_long
            r_long_maj = -r_long_maj

        r_trans_z = float(pearsonr(pc_trans, sth["z_order"].to_numpy()).statistic)
        if r_trans_z < 0:
            pc_trans = -pc_trans
            r_trans_z = -r_trans_z
        r_trans_min = float(pearsonr(pc_trans, minor).statistic)

        sp_data[sp] = {
            "sth": sth,
            "expr": expr,
            "gene_idx": {g: i for i, g in enumerate(clean_genes)},
            "raw_expr": raw_expr,
            "raw_idx": {g: i for i, g in enumerate(raw_genes)},
            "pc_long": pc_long,
            "pc_trans": pc_trans,
            "r_long_maj": r_long_maj,
            "r_trans_z": r_trans_z,
            "r_trans_min": r_trans_min,
        }

    # Build Figure 6D-F layout
    fig = plt.figure(figsize=(13.2, 6.8), dpi=220)

    # Row D (two sub-rows: top longitudinal PC, bottom transverse + R-C PC)
    gs_d = gridspec.GridSpec(
        2, 4, figure=fig, left=0.03, right=0.95, top=0.93, bottom=0.58,
        width_ratios=[1.25, 1.55, 0.62, 0.055], wspace=0.06, hspace=0.14
    )
    fig.text(0.01, 0.96, "D", fontsize=12, fontweight="bold", va="top")

    sm_pc = None
    for idx, sp in enumerate(SPECIES_ORDER):
        d = sp_data[sp]
        p1, p2 = FIG6D_PCS[sp]
        ax1 = fig.add_subplot(gs_d[0, idx])
        ax2 = fig.add_subplot(gs_d[1, idx])
        sm_pc = _plot_sth_scalar_strip(
            ax1, d["sth"], d["pc_long"], sp, STH_PLANES[sp],
            cmap="coolwarm", vmin=-5.0, vmax=5.0, label_tl=f"PC{p1}",
        )
        _plot_sth_scalar_strip(
            ax2, d["sth"], d["pc_trans"], sp, STH_PLANES[sp],
            cmap="coolwarm", vmin=-5.0, vmax=5.0, label_tl=f"PC{p2}",
        )
        ax1.set_title(SPECIES_TITLE[sp], fontsize=9.0, fontweight="bold", loc="left", pad=3)

    for r_i in (0, 1):
        cax = fig.add_subplot(gs_d[r_i, 3])
        cb = fig.colorbar(sm_pc, cax=cax, ticks=[-5, 0, 5])
        cb.set_label("PC", fontsize=8.0)
        cb.ax.tick_params(labelsize=7.5)

    # Row E (left schematic oval + 3 species LOWESS smoothed gene curves)
    vm_dl_cmap = mcolors.LinearSegmentedColormap.from_list("vm_dl", ["#d6d6d6", "#9fa9d4", "#5568b0"])
    gs_e = gridspec.GridSpec(
        1, 4, figure=fig, left=0.03, right=0.91, top=0.48, bottom=0.27,
        width_ratios=[0.50, 1.15, 1.15, 0.92], wspace=0.44
    )
    fig.text(0.01, 0.525, "E", fontsize=12, fontweight="bold", va="top")

    # Schematic STH major axis oval with grey-to-blue VM->DL gradient
    ax_sch = fig.add_subplot(gs_e[0, 0])
    ell_clip = mpatches.Ellipse((0.52, 0.52), 0.78, 0.30, angle=38, facecolor="none", edgecolor="none")
    ax_sch.add_patch(ell_clip)
    gx_s, gy_s = np.meshgrid(np.linspace(0.0, 1.0, 128), np.linspace(0.0, 1.0, 128))
    rad_ang = np.deg2rad(38.0)
    proj = (gx_s - 0.52) * np.cos(rad_ang) + (gy_s - 0.52) * np.sin(rad_ang)
    im_ell = ax_sch.imshow(
        proj,
        extent=[0.0, 1.0, 0.0, 1.0],
        origin="lower",
        cmap=vm_dl_cmap,
        vmin=-0.39,
        vmax=0.39,
        aspect="auto",
        zorder=1,
    )
    im_ell.set_clip_path(ell_clip)
    ell_edge = mpatches.Ellipse((0.52, 0.52), 0.78, 0.30, angle=38, facecolor="none", edgecolor="#333333", linewidth=0.9, zorder=2)
    ax_sch.add_patch(ell_edge)
    ax_sch.annotate(
        "", xy=(0.80, 0.76), xytext=(0.24, 0.28),
        arrowprops={"arrowstyle": "<->", "lw": 1.3, "color": "black"},
        zorder=3,
    )
    ax_sch.annotate("", xy=(0.14, 0.38), xytext=(0.14, 0.16), arrowprops={"arrowstyle": "->", "lw": 0.9})
    ax_sch.annotate("", xy=(0.30, 0.16), xytext=(0.14, 0.16), arrowprops={"arrowstyle": "->", "lw": 0.9})
    ax_sch.text(0.14, 0.40, "D", ha="center", va="bottom", fontsize=7.5)
    ax_sch.text(0.32, 0.16, "L", ha="left", va="center", fontsize=7.5)
    ax_sch.text(0.50, 0.92, "STH major axis", ha="center", va="bottom", fontsize=8.0)
    ax_sch.set_xlim(0, 1)
    ax_sch.set_ylim(0, 1)
    ax_sch.axis("off")

    gene_corrs = {}
    curve_diag = {}
    for idx, sp in enumerate(SPECIES_ORDER):
        ax = fig.add_subplot(gs_e[0, idx + 1])
        d = sp_data[sp]
        t_anat = d["sth"]["maj_norm"].to_numpy()
        # Orient plotted human axis in the published Figure 6E direction (1 - t_anat);
        # correlations in metrics.json remain anchored to anatomical VM->DL t_anat.
        t_plot = (1.0 - t_anat) if sp == "human" else t_anat
        t_grid = np.linspace(0.0, 1.0, 100)

        sp_corrs = {}
        sp_curves = {}
        for gname, gcol in FIG6E_GENES[sp]:
            vals_ln = d["expr"][:, d["gene_idx"][gname]].astype(np.float64)
            sp_corrs[gname] = float(pearsonr(vals_ln, t_anat).statistic)
            vals_raw = d["raw_expr"][:, d["raw_idx"][gname]].astype(np.float64)
            sm_xy = lowess(vals_raw, t_plot, frac=0.25, it=3, return_sorted=True)
            y_interp = np.interp(t_grid, sm_xy[:, 0], sm_xy[:, 1])
            ymax = float(np.max(y_interp))
            y_norm = y_interp / max(ymax, 1e-9)
            sp_curves[gname] = {
                "start": float(y_norm[0]),
                "at_0p7": float(np.interp(0.7, t_grid, y_norm)),
                "end": float(y_norm[-1]),
                "min": float(np.min(y_norm)),
            }
            ax.plot(t_grid, y_norm, color=gcol, linewidth=1.35, label=gname)

        # Also record ADCYAP1 & CALB2 anatomical VM->DL correlations even when not plotted (human)
        for extra_g in ("ADCYAP1", "CALB2"):
            if extra_g in d["gene_idx"] and extra_g not in sp_corrs:
                vals = d["expr"][:, d["gene_idx"][extra_g]].astype(np.float64)
                sp_corrs[extra_g] = float(pearsonr(vals, t_anat).statistic)
        gene_corrs[sp] = sp_corrs
        curve_diag[sp] = sp_curves

        ax.set_xlim(0.0, 1.0)
        ax.autoscale(axis="y")
        ax.margins(y=0.05)
        ax.set_xticks([])
        if idx == 0:
            ax.set_yticks([0.0, 1.0])
            ax.set_ylabel("Gene expression\n(LOWESS smoothed,\nnormalized)", fontsize=7.5)
        else:
            ax.set_yticks([])
        ax.set_title(SPECIES_TITLE[sp], fontsize=8.5, fontweight="bold", loc="left", pad=3)

        # Horizontal grey-to-blue VM->DL gradient arrow bar below each 6E axis
        bar_ax = ax.inset_axes([0.0, -0.175, 1.0, 0.088], clip_on=False)
        arrow_verts = np.array([
            [0.0, 0.24],
            [0.945, 0.24],
            [0.945, 0.04],
            [1.0, 0.50],
            [0.945, 0.96],
            [0.945, 0.76],
            [0.0, 0.76],
        ])
        arrow_clip = mpatches.Polygon(arrow_verts, closed=True, facecolor="none", edgecolor="none")
        bar_ax.add_patch(arrow_clip)
        im_bar = bar_ax.imshow(
            np.linspace(0.0, 1.0, 256)[None, :],
            extent=[0.0, 1.0, 0.0, 1.0],
            origin="lower",
            cmap=vm_dl_cmap,
            aspect="auto",
            zorder=1,
        )
        im_bar.set_clip_path(arrow_clip)
        bar_ax.add_patch(mpatches.Polygon(arrow_verts, closed=True, facecolor="none", edgecolor="#555555", linewidth=0.55, zorder=2))
        bar_ax.set_xlim(0.0, 1.0)
        bar_ax.set_ylim(0.0, 1.0)
        bar_ax.axis("off")

        ax.set_xlabel("Position along major axis of STH", fontsize=7.5, labelpad=18)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            fontsize=7.2,
            handlelength=0.9,
            labelspacing=0.35,
        )

    # Row F: Spatial ADCYAP1 expression (0..4, YlGnBu)
    gs_f = gridspec.GridSpec(
        1, 4, figure=fig, left=0.03, right=0.95, top=0.16, bottom=0.03,
        width_ratios=[1.25, 1.55, 0.62, 0.055], wspace=0.06
    )
    fig.text(0.01, 0.19, "F", fontsize=12, fontweight="bold", va="top")

    sm_ad = None
    for idx, sp in enumerate(SPECIES_ORDER):
        d = sp_data[sp]
        ax = fig.add_subplot(gs_f[0, idx])
        vals = d["expr"][:, d["gene_idx"]["ADCYAP1"]].astype(np.float64)
        sm_ad = _plot_sth_scalar_strip(
            ax, d["sth"], vals, sp, STH_PLANES[sp],
            cmap="YlGnBu", vmin=0.0, vmax=4.0, sort_high_on_top=True,
        )
        ax.set_title(SPECIES_TITLE[sp], fontsize=8.5, fontweight="bold", loc="left", pad=3)

    cax_f = fig.add_subplot(gs_f[0, 3])
    cb_f = fig.colorbar(sm_ad, cax=cax_f, ticks=[0, 2, 4])
    cb_f.set_label("ADCYAP1", fontsize=8.0, style="italic")
    cb_f.ax.tick_params(labelsize=7.5)

    fig.savefig(out_dir / "fig6def.png", dpi=220)
    plt.close(fig)

    long_pc_ok = (
        abs(sp_data["marmoset"]["r_long_maj"]) > 0.5
        and abs(sp_data["macaque"]["r_long_maj"]) > 0.35
        and abs(sp_data["human"]["r_long_maj"]) > 0.08
    )
    adcyap1_ok = all(gene_corrs[sp]["ADCYAP1"] < 0.0 for sp in SPECIES_ORDER)
    calb2_ok = gene_corrs["marmoset"]["CALB2"] < 0.0 and gene_corrs["macaque"]["CALB2"] < 0.0
    hum_dcc_sorcs3_ok = gene_corrs["human"]["DCC"] > 0.0 and gene_corrs["human"]["SORCS3"] > 0.0

    metrics = {
        "longitudinal_pc_tracks_major_axis": bool(long_pc_ok),
        "adcyap1_vm_high_dl_low_all_species": bool(adcyap1_ok),
        "calb2_vm_high_dl_low_nhp": bool(calb2_ok),
        "human_dcc_sorcs3_increase_dl": bool(hum_dcc_sorcs3_ok),
        "marmoset_scn4b_right_endpoint": float(curve_diag["marmoset"]["SCN4B"]["end"]),
        "fig6e_curve_diagnostics": curve_diag,
        "pca_spatial_corrs": {
            sp: {
                "r_long_major": sp_data[sp]["r_long_maj"],
                "r_trans_z": sp_data[sp]["r_trans_z"],
                "r_trans_minor": sp_data[sp]["r_trans_min"],
            }
            for sp in SPECIES_ORDER
        },
        "major_axis_gene_corrs": gene_corrs,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
