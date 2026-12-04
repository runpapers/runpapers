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
"""Reproduce Figure 6C: cross-species snRNA-seq 15-gene differential expression dot plot for STH clusters."""

from __future__ import annotations

import math

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _bg_spatial_t3 import (
    extract_h5ad_expression,
    get_paths,
    save_metrics,
    setup_mpl,
)

GENES = [
    "SLC17A6",
    "PITX2",
    "FOXP2",
    "NXPH1",
    "GAD1",
    "GAD2",
    "SLC32A1",
    "PVALB",
    "SYT2",
    "ADCYAP1",
    "CALB2",
    "DRD2",
    "BAIAP3",
    "HTR2C",
    "TNNT1",
]

GENE_GROUPS = [
    ("a", 0, 0),
    ("b", 1, 3),
    ("c", 4, 6),
    ("d", 7, 8),
    ("e", 9, 12),
    ("f", 13, 14),
]

PANELS = [
    ("Marmoset", [("Marmoset-1470", "1470", "#1b7837"), ("Marmoset-1469", "1469", "#a6d96a")]),
    ("Macaque", [("Macaque-471", "471", "#4a64a8"), ("Macaque-474", "474", "#b8e1ee"), ("Macaque-473", "473", "#d6524c")]),
    ("Human", [("Human-549", "549", "#df9ed0"), ("Human-395", "395", "#7b1f7b")]),
]


def main() -> None:
    setup_mpl()
    data_dir, out_dir = get_paths()

    target_aliases = [alias for _, rows in PANELS for alias, _, _ in rows]
    ccm = pd.read_csv(
        data_dir / "cell_to_cluster_membership.csv",
        usecols=["cell_label", "cluster_alias"],
    )
    sub = ccm[ccm["cluster_alias"].isin(target_aliases)].copy().reset_index(drop=True)

    # Extract log2(CPM+1) for only the 3,052 STH cluster nuclei and 15 genes, convert to ln(CPM+1)
    h5ad_path = data_dir / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad"
    mat_log2, found_genes = extract_h5ad_expression(h5ad_path, sub["cell_label"], genes=GENES, clean_only=False)
    assert found_genes == GENES, f"Missing genes: {set(GENES) - set(found_genes)}"
    mat_ln = mat_log2.astype(np.float64) * math.log(2.0)

    mean_tbl = {}
    frac_tbl = {}
    n_nuclei = {}
    for alias in target_aliases:
        m = (sub["cluster_alias"] == alias).to_numpy()
        n_nuclei[alias] = int(m.sum())
        block = mat_ln[m]
        mean_tbl[alias] = {g: float(block[:, gi].mean()) for gi, g in enumerate(GENES)}
        frac_tbl[alias] = {g: float((block[:, gi] > 0.0).mean()) for gi, g in enumerate(GENES)}

    # Render Figure 6C
    fig = plt.figure(figsize=(13.0, 2.55), dpi=220)
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 0.42], wspace=0.30)
    cmap = plt.get_cmap("Reds")
    norm = mcolors.Normalize(vmin=0.0, vmax=6.0, clip=True)
    max_s = 135.0

    for p_idx, (sp_label, rows) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, p_idx])
        n_rows = len(rows)
        for r_idx, (alias, short_id, cl_col) in enumerate(rows):
            y = n_rows - 1 - r_idx
            for g_idx, g in enumerate(GENES):
                m_val = mean_tbl[alias][g]
                f_val = frac_tbl[alias][g]
                size = max(f_val * max_s, 1.5)
                ax.scatter(
                    g_idx,
                    y,
                    s=size,
                    color=cmap(norm(m_val)),
                    edgecolors="#222222",
                    linewidths=0.45,
                    zorder=3,
                )
            # Colored cluster bullet cleanly between panels to the left of y-tick label
            x_dot = -0.17 if len(short_id) >= 4 else -0.14
            ax.scatter(
                x_dot,
                y,
                s=54,
                color=cl_col,
                edgecolors="none",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
                zorder=5,
            )

        ax.set_xlim(-0.7, len(GENES) - 0.3)
        ax.set_ylim(-0.65, n_rows - 0.35)
        ax.set_xticks(range(len(GENES)))
        ax.set_xticklabels(GENES, rotation=90, fontsize=7.5, style="italic")
        ax.set_yticks([n_rows - 1 - i for i in range(n_rows)])
        ax.set_yticklabels([short_id for _, short_id, _ in rows], fontsize=8.0)
        ax.tick_params(axis="x", length=2.5, pad=2)
        ax.tick_params(axis="y", length=2.5, pad=3)

        # Draw top gene-group brackets a..f
        y_brk = n_rows - 0.22
        h_brk = 0.20 if n_rows == 2 else 0.26
        for grp_lbl, i0, i1 in GENE_GROUPS:
            xl, xr = i0 - 0.32, i1 + 0.32
            ax.plot(
                [xl, xl, xr, xr],
                [y_brk, y_brk + h_brk, y_brk + h_brk, y_brk],
                color="#333333",
                linewidth=0.75,
                clip_on=False,
            )
            ax.text(
                0.5 * (xl + xr),
                y_brk + h_brk + 0.08,
                grp_lbl,
                ha="center",
                va="bottom",
                fontsize=8.0,
                clip_on=False,
            )
        ax.text(
            0.5,
            1.33,
            sp_label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.text(0.008, 0.94, "C", fontsize=12, fontweight="bold", va="top")

    # Right legend column: dot sizes + horizontal Reds colorbar
    leg_ax = fig.add_subplot(gs[0, 3])
    leg_ax.axis("off")
    leg_ax.text(0.5, 0.96, "Fraction of cells\n(%)", transform=leg_ax.transAxes, ha="center", va="top", fontsize=8.0)
    xs_leg = np.linspace(0.10, 0.90, 5)
    for xl, pct in zip(xs_leg, (20, 40, 60, 80, 100)):
        leg_ax.scatter(
            xl,
            0.66,
            s=(pct / 100.0) * max_s,
            color="#969696",
            edgecolors="#222222",
            linewidths=0.45,
            transform=leg_ax.transAxes,
            clip_on=False,
        )
        leg_ax.text(xl, 0.50, str(pct), transform=leg_ax.transAxes, ha="center", va="top", fontsize=7.2)

    leg_ax.text(0.5, 0.39, "Mean expression\n(lnCPM)", transform=leg_ax.transAxes, ha="center", va="top", fontsize=8.0)
    cax = leg_ax.inset_axes([0.12, 0.04, 0.76, 0.11])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 2, 4, 6])
    cb.ax.tick_params(labelsize=7.5)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.28)
    fig.savefig(out_dir / "fig6c.png", dpi=220)
    plt.close(fig)

    glut_ok = all(
        mean_tbl[a][g] > 3.5 and frac_tbl[a][g] > 0.85
        for a in target_aliases
        for g in ("SLC17A6", "PITX2", "FOXP2", "NXPH1")
    )
    gaba_ok = all(
        mean_tbl[a][g] < 0.5
        for a in target_aliases
        for g in ("GAD1", "GAD2", "SLC32A1")
    )
    pvalb_ok = (
        mean_tbl["Marmoset-1470"]["PVALB"] > mean_tbl["Marmoset-1469"]["PVALB"]
        and mean_tbl["Macaque-471"]["PVALB"] > mean_tbl["Macaque-473"]["PVALB"]
        and mean_tbl["Human-549"]["PVALB"] > mean_tbl["Human-395"]["PVALB"]
    )
    adcyap1_ok = (
        mean_tbl["Marmoset-1469"]["ADCYAP1"] > mean_tbl["Marmoset-1470"]["ADCYAP1"]
        and mean_tbl["Macaque-473"]["ADCYAP1"] > mean_tbl["Macaque-471"]["ADCYAP1"]
        and mean_tbl["Macaque-474"]["ADCYAP1"] > mean_tbl["Macaque-471"]["ADCYAP1"]
        and mean_tbl["Human-395"]["ADCYAP1"] > mean_tbl["Human-549"]["ADCYAP1"]
    )

    metrics = {
        "glut_markers_expressed_all_clusters": bool(glut_ok),
        "gaba_markers_absent_all_clusters": bool(gaba_ok),
        "pvalb_dl_enriched_all_species": bool(pvalb_ok),
        "adcyap1_vm_enriched_all_species": bool(adcyap1_ok),
        "n_nuclei_per_cluster": n_nuclei,
        "mean_lncpm": mean_tbl,
        "frac_expressing": frac_tbl,
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
