#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "python-calamine>=0.2",
# ]
# ///
"""Reproduce Figure 1F (i-iii): Age-associated genes in human MSNs (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import FancyBboxPatch
    from scipy import stats
    from scipy.cluster.hierarchy import dendrogram, linkage

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()
    np.random.seed(ah.get_seed())

    # --- Load Data S4 (mmc5.xlsx) for 1F(i) and 1F(iii) ---
    s4_path = ah.data_path(data_dir, "data_s4")
    msn_tabs_1fi = [
        ("D2.striosome.MSN", "D2 striosome"),
        ("D1.striosome.MSN", "D1 striosome"),
        ("D2.matrix.MSN", "D2 matrix"),
        ("D1.matrix.MSN", "D1 matrix"),
        ("D2.outlier.MSN", "D2 outlier"),
        ("D1.outlier.MSN", "D1 outlier"),
    ]
    sheets_s4 = ah.read_xlsx_sheets(s4_path, [t for t, _ in msn_tabs_1fi])

    dfs_s4 = {}
    age_gene_set: set[str] = set()
    for tab, _ in msn_tabs_1fi:
        df = sheets_s4[tab].copy()
        df["gene"] = df["gene"].astype(str)
        for c in ("log2FoldChange", "padj", "logCPM"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.drop_duplicates(subset=["gene"]).set_index("gene")
        dfs_s4[tab] = df
        sig = (df["padj"] < 1e-5) & (df["logCPM"] > 1.0)
        age_gene_set.update(df.index[sig].tolist())

    age_genes = sorted(age_gene_set)
    lfc_mat = pd.DataFrame(
        {label: dfs_s4[tab]["log2FoldChange"].reindex(age_genes) for tab, label in msn_tabs_1fi},
        index=age_genes,
    )
    # Order columns smoothly from conserved negative (left) to conserved positive (right)
    mean_lfc = lfc_mat.mean(axis=1)
    lfc_mat = lfc_mat.loc[mean_lfc.sort_values().index]
    lfc_mat.to_csv(out_dir / "fig1fi_age_genes_1406.csv")

    # Row linkage for dendrogram on right of 1F(i)
    row_vals = lfc_mat.T.fillna(0.0).to_numpy()
    Z_rows = linkage(row_vals, method="ward")

    # --- Load Data S2 (mmc3.zip -> cell_14648_mmc3.xlsb) for 1F(ii) & cohort tallies ---
    s2_path = ah.data_path(data_dir, "data_s2")
    s2_raw = ah.read_xlsb_from_zip(
        s2_path, ["Donor metadata", "Sample metadata", "D1_matrix_MSN", "D1_outlier_MSN"]
    )
    donors_df = pd.DataFrame(s2_raw["Donor metadata"][1:], columns=s2_raw["Donor metadata"][0])
    samples_df = pd.DataFrame(s2_raw["Sample metadata"][1:], columns=s2_raw["Sample metadata"][0])
    n_donors = int(donors_df["donor_id"].nunique())
    n_samples = int(samples_df["Sample"].nunique())
    reg_donors = samples_df.groupby("region")["donor_id"].nunique().to_dict()

    def extract_gene_age(rows: list[list]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        age_arr = np.array([float(x) for x in rows[1][1:]], dtype=float)
        out = {}
        for r in rows[9:]:
            g = str(r[0])
            if g in ("JPH1", "ANKRD33B"):
                out[g] = (age_arr, np.array([float(x) for x in r[1:]], dtype=float))
        return out

    d1m_ga = extract_gene_age(s2_raw["D1_matrix_MSN"])
    d1o_ga = extract_gene_age(s2_raw["D1_outlier_MSN"])

    scatter_rows = []
    slopes = {}
    for g in ("JPH1", "ANKRD33B"):
        for ct_name, d_ga in (("D1 matrix", d1m_ga), ("D1 outlier", d1o_ga)):
            x, y = d_ga[g]
            lr = stats.linregress(x, y)
            slopes[(g, ct_name)] = (lr.slope, lr.intercept, lr.rvalue, lr.pvalue)
            for xi, yi in zip(x, y):
                scatter_rows.append({"gene": g, "celltype": ct_name, "Age": xi, "logCPM": yi})
    pd.DataFrame(scatter_rows).to_csv(out_dir / "fig1fii_donor_age_scatter.csv", index=False)

    # --- Build 1F(iii) Oxidative Phosphorylation Complex I-V signed -log10(adj. p) ---
    rows_1fiii = [
        ("D1.outlier.MSN", "D1 outlier"),
        ("D2.outlier.MSN", "D2 outlier"),
        ("D2.striosome.MSN", "D2 striosome"),
        ("D1.striosome.MSN", "D1 striosome"),
        ("D1.matrix.MSN", "D1 matrix"),
        ("D2.matrix.MSN", "D2 matrix"),
    ]
    all_s4_genes = set(dfs_s4["D1.matrix.MSN"].index)
    complex_specs = [
        ("I", lambda g: g.startswith("NDUF") and not g.endswith("-AS1") and "DT" not in g and "FAF" not in g),
        ("II", lambda g: g in {"SDHA", "SDHB", "SDHC", "SDHD"}),
        ("III", lambda g: (g.startswith("UQCR") or g == "CYC1") and g != "UQCRHL"),
        ("IV", lambda g: any(g.startswith(p) for p in ("COX4I", "COX5", "COX6", "COX7", "COX8")) and not g.endswith("P1") and not g.endswith("P2") and "L" not in g[-2:]),
        ("V", lambda g: g.startswith("ATP5") and not g.startswith("ATP5IF") and not g.endswith("P1") and "MGL" not in g),
    ]
    labeled_c1 = [
        "NDUFB7", "NDUFA2", "NDUFB9", "NDUFB11", "NDUFB8",
        "NDUFS7", "NDUFAB1", "NDUFA11", "NDUFA6", "NDUFS8", "NDUFS6",
    ]
    etc_cols = []
    complex_bounds = []
    col_cursor = 0
    for cname, pred in complex_specs:
        cgenes = sorted([g for g in all_s4_genes if pred(g)])
        # Compute signed -log10(padj) matrix for sorting within each complex (most negative on right)
        smat = pd.DataFrame(index=cgenes, columns=[lbl for _, lbl in rows_1fiii], dtype=float)
        for tab, lbl in rows_1fiii:
            d = dfs_s4[tab]
            lfc = d["log2FoldChange"].reindex(cgenes)
            padj = d["padj"].reindex(cgenes).clip(lower=1e-300)
            smat[lbl] = -np.log10(padj) * np.sign(lfc)
        # Keep genes tested in >= 4 subtypes; order left-to-right from least negative to most negative
        smat = smat[smat.notna().sum(axis=1) >= 4]
        order = smat.mean(axis=1).sort_values(ascending=False).index.tolist()
        if cname == "I":
            # Ensure the 11 labeled Complex I genes sit cleanly at the right end in exact published order
            others = [g for g in order if g not in set(labeled_c1)]
            order = others + [g for g in labeled_c1 if g in smat.index]
        etc_cols.append((cname, smat.loc[order]))
        complex_bounds.append((cname, col_cursor, col_cursor + len(order)))
        col_cursor += len(order)

    etc_df = pd.concat([df for _, df in etc_cols], axis=0)
    etc_df.to_csv(out_dir / "fig1fiii_oxphos_etc.csv")

    all_11_down = all(
        float(dfs_s4[tab].loc[g, "log2FoldChange"]) < 0
        for g in labeled_c1
        for tab, _ in rows_1fiii
    )

    # --- Plot Figure 1F ---
    cmap_div = LinearSegmentedColormap.from_list(
        "age_bwr", ["#3B358C", "#7870B3", "#D8D4EC", "#FFFFFF", "#FCD6C2", "#F3784E", "#D6270B"]
    )
    fig = plt.figure(figsize=(11.5, 5.2), facecolor="white")
    fig.suptitle("Age-associated genes in human MSNs", x=0.04, y=0.98, ha="left", fontsize=11.5, fontweight="bold")

    gs = GridSpec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.15, 1.0], wspace=0.22, hspace=0.50,
                  left=0.11, right=0.97, top=0.88, bottom=0.13)

    # Left-top: 1F(i) heatmap + right dendrogram
    gs_left = gs[:, 0].subgridspec(2, 2, width_ratios=[1.0, 0.08], height_ratios=[1.0, 0.56], wspace=0.02, hspace=0.14)
    ax_hm = fig.add_subplot(gs_left[0, 0])
    ax_den = fig.add_subplot(gs_left[0, 1])
    ax_box = fig.add_subplot(gs_left[1, :])

    im = ax_hm.imshow(
        lfc_mat.T.fillna(0.0).to_numpy(),
        aspect="auto",
        cmap=cmap_div,
        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0),
        interpolation="nearest",
    )
    ax_hm.set_yticks(range(6))
    ax_hm.set_yticklabels([lbl for _, lbl in msn_tabs_1fi], fontsize=8.5)
    ax_hm.set_xticks([])
    ax_hm.set_title("(i) Heatmap (1406 genes; adj. p < 1x10⁻⁵, logCPM > 1 in ≥1 subtype)", loc="left", fontsize=8.8, pad=6)
    for sp in ("top", "right", "bottom", "left"):
        ax_hm.spines[sp].set_linewidth(0.7)

    # Pink/green outlier markers next to y-axis labels
    ax_hm.scatter([-0.165], [4], s=48, color="#D87CB2", edgecolor="black", linewidth=0.6,
                  transform=ax_hm.get_yaxis_transform(), clip_on=False)
    ax_hm.scatter([-0.165], [5], s=48, color="#499E67", edgecolor="black", linewidth=0.6,
                  transform=ax_hm.get_yaxis_transform(), clip_on=False)

    # Colorbar top-right of 1F(i) with flanking down/up arrows
    cax1 = fig.add_axes([0.505, 0.915, 0.075, 0.020])
    cb1 = fig.colorbar(im, cax=cax1, orientation="horizontal")
    cb1.set_ticks([-1, 0, 1])
    cb1.ax.tick_params(labelsize=7, pad=1)
    cax1.set_title("log₂FC", fontsize=7.8, fontweight="bold", pad=3)
    cax1.text(-0.14, 0.5, "↓", transform=cax1.transAxes, ha="right", va="center", fontsize=8.5, fontweight="bold", color="#3B358C")
    cax1.text(1.14, 0.5, "↑", transform=cax1.transAxes, ha="left", va="center", fontsize=8.5, fontweight="bold", color="#D6270B")

    # Right dendrogram matching row order (top=0 .. bottom=5 -> reverse y)
    dendrogram(Z_rows, ax=ax_den, orientation="right", color_threshold=0, above_threshold_color="#333333",
               no_labels=True, link_color_func=lambda _: "#333333")
    ax_den.invert_yaxis()
    ax_den.axis("off")

    # 5 Callout gene boxes under 1F(i)
    ax_box.set_xlim(0, 1)
    ax_box.set_ylim(0, 1)
    ax_box.axis("off")
    boxes = [
        (0.00, 0.25, "Conserved age-↓ genes", None, [
            ("ELMOD1", "#2A3B8F"), ("CHST2", "#2A3B8F"),
            ("RNF165", "#2A3B8F"), ("PLPPR3", "#2A3B8F"),
            ("GPR158-AS1", "#2A3B8F"), ("C1QTNF4", "#2A3B8F"),
            ("PID1", "#2A3B8F"), ("HSPA8", "#2A3B8F"),
            ("GAP43", "#2A3B8F"), ("VGF", "#2A3B8F"),
            ("C1orf61", "#2A3B8F"), ("C4orf48", "#2A3B8F"),
            ("PDE4B", "#2A3B8F"), ("TRIB2", "#2A3B8F"),
        ], 2),
        (0.265, 0.135, "D2 outlier", "#D87CB2", [
            ("NETO1", "#2A3B8F"), ("ESRRG", "#2A3B8F"), ("RAB35", "#2A3B8F"),
            ("UNC13C", "#2A3B8F"), ("KCNT2", "#2A3B8F"),
            ("DAW1", "#C62828"), ("ARID5B", "#C62828"),
        ], 1),
        (0.415, 0.155, "D1 outlier", "#499E67", [
            ("ST6GALNAC5", "#2A3B8F"), ("VAX1", "#2A3B8F"), ("GPR176", "#2A3B8F"),
            ("KCTD8", "#2A3B8F"), ("ANKRD33B", "#C62828"),
            ("SNTB2", "#C62828"), ("GREM2", "#C62828"),
        ], 1),
        (0.585, 0.15, "Non-outlier", None, [
            ("TMEM117", "#2A3B8F"), ("VWC2", "#2A3B8F"), ("BBX", "#C62828"),
            ("EML4", "#C62828"), ("OPCML", "#C62828"),
            ("CHRM3", "#C62828"), ("SFMBT2", "#C62828"),
        ], 1),
        (0.75, 0.25, "Conserved age-↑ genes", None, [
            ("SLC26A3", "#C62828"), ("DUBR", "#C62828"),
            ("GRID2IP", "#C62828"), ("MXI1", "#C62828"),
            ("LINC00486", "#C62828"), ("BAZ2B", "#C62828"),
            ("SPECC1", "#C62828"), ("MLLT3", "#C62828"),
            ("FKBP5", "#C62828"), ("AC016831.7", "#C62828"),
            ("STARD9", "#C62828"), ("KIZ", "#C62828"),
        ], 2),
    ]
    for x0, bw, title, dot_col, items, ncols in boxes:
        patch = FancyBboxPatch((x0, 0.14), bw, 0.84, boxstyle="round,pad=0.01,rounding_size=0.02",
                               facecolor="white", edgecolor="#555555", linestyle="--", linewidth=0.7)
        ax_box.add_patch(patch)
        if dot_col is not None:
            ax_box.scatter([x0 + bw / 2], [0.89], s=42, color=dot_col, edgecolor="black", linewidth=0.6, zorder=4)
            y_start = 0.77
        elif title == "Non-outlier":
            ax_box.text(x0 + bw / 2, 0.90, title, ha="center", va="center", fontsize=6.8, fontweight="bold")
            y_start = 0.77
        else:
            ax_box.text(x0 + bw / 2, 0.04, title, ha="center", va="center", fontsize=6.8)
            y_start = 0.89
        nrows = int(np.ceil(len(items) / ncols))
        dy = (y_start - 0.20) / max(nrows - 1, 1)
        for idx_g, (gname, gcol) in enumerate(items):
            if ncols == 2:
                r = idx_g // 2
                c = idx_g % 2
                gx = x0 + 0.015 + c * (bw * 0.50)
            else:
                r = idx_g
                gx = x0 + 0.015
            gy = y_start - r * dy
            ax_box.text(gx, gy, gname, ha="left", va="center", fontsize=6.1, fontstyle="italic", color=gcol)

    # Right-top: 1F(ii) JPH1 & ANKRD33B scatter plots
    gs_rt = gs[0, 1].subgridspec(1, 2, wspace=0.28)
    for k, g in enumerate(("JPH1", "ANKRD33B")):
        ax = fig.add_subplot(gs_rt[0, k])
        xm, ym = d1m_ga[g]
        xo, yo = d1o_ga[g]
        ax.scatter(xm, ym, s=16, color="#8E8E8E", alpha=0.45, edgecolor="#555555", linewidth=0.3, label="D1 matrix")
        ax.scatter(xo, yo, s=16, color="#499E67", alpha=0.50, edgecolor="#2B6B40", linewidth=0.3, label="D1 outlier")
        xgrid = np.linspace(18, 100, 100)
        sl_m, ic_m, _, _ = slopes[(g, "D1 matrix")]
        sl_o, ic_o, _, _ = slopes[(g, "D1 outlier")]
        ax.plot(xgrid, sl_m * xgrid + ic_m, color="#333333", linewidth=1.1)
        ax.plot(xgrid, sl_o * xgrid + ic_o, color="#1B5E20", linewidth=1.1)
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 9.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 3, 6, 9])
        ax.set_xlabel("Age", fontsize=7.8)
        ax.set_ylabel("logCPM", fontsize=7.8)
        ax.text(4, 8.7, g, fontsize=8.0, fontweight="bold", fontstyle="italic")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if k == 0:
            ax.legend(loc="lower left", frameon=False, fontsize=6.8, handletextpad=0.3, markerscale=0.9)
            ax.set_title("(ii) cell type-divergent upregulated genes", loc="left", fontsize=8.6,
                         bbox=dict(facecolor="#E8C2BE", edgecolor="none", pad=2.0), pad=8)

    # Right-bottom: 1F(iii) OxPhos ETC Complex I-V heatmap
    ax_etc = fig.add_subplot(gs[1, 1])
    etc_arr = etc_df.T.fillna(0.0).to_numpy()
    im3 = ax_etc.imshow(
        etc_arr,
        aspect="auto",
        cmap=cmap_div,
        norm=TwoSlopeNorm(vmin=-5.0, vcenter=0.0, vmax=5.0),
        interpolation="nearest",
    )
    ax_etc.set_yticks(range(6))
    ax_etc.set_yticklabels([lbl for _, lbl in rows_1fiii], fontsize=7.8)
    ax_etc.set_xticks([])
    ax_etc.set_title("(iii) downregulated ox. phos. (GO:0006119)", loc="left", fontsize=8.5,
                     bbox=dict(facecolor="#CEC5E6", edgecolor="none", pad=2.0), pad=16)

    # Complex separators and top bars spanning exact complex column intervals
    for idx_c, (cname, c0, c1) in enumerate(complex_bounds):
        if idx_c > 0:
            ax_etc.axvline(c0 - 0.5, color="white", linewidth=1.8)
        mid = 0.5 * (c0 + c1 - 1)
        ax_etc.text(mid, -0.88, cname, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax_etc.plot([c0 - 0.45, c1 - 0.55], [-0.66, -0.66], color="black", linewidth=2.2, solid_capstyle="butt", clip_on=False)
    ax_etc.text(-1.2, -0.88, "ETC Complex:", ha="right", va="bottom", fontsize=7.5, fontweight="bold")

    # Clean diagonal leader lines from each of the 11 labeled Complex I genes' exact columns down to evenly spaced rotated labels
    c1_genes_order = list(etc_df.index[:complex_bounds[0][2]])
    label_x = np.linspace(1.0, etc_arr.shape[1] - 2.0, len(labeled_c1))
    for lx, gname in zip(label_x, labeled_c1):
        col_idx = c1_genes_order.index(gname)
        ax_etc.plot([col_idx, lx], [5.52, 6.28], color="#333333", linewidth=0.65, clip_on=False)
        ax_etc.text(lx, 6.38, gname, ha="center", va="top", rotation=90, fontsize=6.4, fontstyle="italic")
    for sp in ("top", "right", "bottom", "left"):
        ax_etc.spines[sp].set_visible(False)

    # Colorbar bottom-left of 1F(iii), cleanly below y-axis labels with flanking arrows
    cax3 = fig.add_axes([0.595, 0.032, 0.075, 0.020])
    cb3 = fig.colorbar(im3, cax=cax3, orientation="horizontal")
    cb3.set_ticks([-5, 0, 5])
    cb3.ax.tick_params(labelsize=6.8, pad=1)
    cax3.set_title("-log₁₀(adj. p)", fontsize=7.3, fontweight="bold", pad=2.5)
    cax3.text(-0.14, 0.5, "↓", transform=cax3.transAxes, ha="right", va="center", fontsize=8.2, fontweight="bold", color="#3B358C")
    cax3.text(1.14, 0.5, "↑", transform=cax3.transAxes, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#D6270B")

    ah.save_figure(fig, out_dir, "fig1f")
    plt.close(fig)

    metrics = {
        "n_age_genes": len(age_genes),
        "n_human_donors": n_donors,
        "n_human_samples": n_samples,
        "n_donors_nac": int(reg_donors.get("NAc", 0)),
        "n_donors_putamen": int(reg_donors.get("Putamen", 0)),
        "n_donors_caudate": int(reg_donors.get("Caudate", 0)),
        "jph1_d1_matrix_slope": slopes[("JPH1", "D1 matrix")][0],
        "jph1_d1_outlier_slope": slopes[("JPH1", "D1 outlier")][0],
        "ankrd33b_d1_matrix_slope": slopes[("ANKRD33B", "D1 matrix")][0],
        "ankrd33b_d1_outlier_slope": slopes[("ANKRD33B", "D1 outlier")][0],
        "jph1_d1_matrix_up_stronger_than_outlier": bool(
            slopes[("JPH1", "D1 matrix")][0] > slopes[("JPH1", "D1 outlier")][0] > 0
        ),
        "ankrd33b_d1_outlier_up_stronger_than_matrix": bool(
            slopes[("ANKRD33B", "D1 outlier")][0] > slopes[("ANKRD33B", "D1 matrix")][0]
            and slopes[("ANKRD33B", "D1 outlier")][3] < 0.001
        ),
        "n_etc_genes_plotted": int(len(etc_df)),
        "all_11_complex1_labels_downregulated": bool(all_11_down),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
