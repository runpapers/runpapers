# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "zstandard>=0.22",
#   "lz4>=4.3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 4E-F: Cell-type zone-specific marker heatmaps and 35-gene core SPN zonal signature."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _qs_reader import read_seurat_qs

# Panel 4E: 6 cell types and their exact published zone-specific marker lists
PANEL_4E_SPECS: list[tuple[str, str, list[str]]] = [
    (
        "D1 Striosome",
        "STRd_D1_Striosome_SPN.qs",
        [
            "CHRM3", "LINC01967", "ENSG00000287976", "ENSG00000251199",
            "PHLDB2", "ENSG00000285961", "ENSG00000237626", "IL20RA",
            "ZNF608", "DGKK", "ENSG00000289899", "ARHGAP6", "RXFP2",
            "MIR31HG", "LINC02624", "MAML2", "FAM163A", "BLM",
        ],
    ),
    (
        "D1D2 eSPN",
        "STR_D1D2_eSPN.qs",
        [
            "GLI3", "SDK2", "ELL2", "ENSG00000251293", "EPHA3", "CALCRL",
            "ENSG00000285971", "HTR7", "PRKG1", "PDE1A", "FAM163A", "CCND2",
            "ENSG00000272642", "LINC02712", "ENSG00000255087", "TESPA1",
            "ZMAT4", "NRP2",
        ],
    ),
    (
        "Astrocyte",
        "Astrocyte_GM.qs",
        [
            "BNC2", "GULP1", "DYNC1I1", "NR2F2-AS1", "DPP10", "HAUS7",
            "RALY", "DNAH14", "ASXL3", "FMO2", "SEMA3D", "PDE10A",
            "LINC01727", "COL4A2", "WFDC1", "ENSG00000258416", "VAV3", "PDE3B",
        ],
    ),
    (
        "PVALB",
        "PVALB.qs",
        [
            "GASK1B-AS1", "GLRA1", "ADAMTS17", "TRIM7", "CCND2", "AP1S2",
            "EPB41L4A", "PXDN", "ENSG00000291132", "SOX11", "TPH2", "CACNG4",
            "VGF", "GNG4", "PDE10A", "NPPC", "TMEM233", "KCNMB4",
        ],
    ),
    (
        "TAC3",
        "TAC3.qs",
        [
            "CHST9", "COL15A1", "ADAMTS17", "NPY1R", "NGF", "ATF5",
            "RELN", "HS3ST4", "SYT10", "CHRM3", "FBN2", "PCDH11Y",
            "DNTT", "GRIK3", "KCNIP4-IT1", "CNTN6", "RERG", "EXPH5",
        ],
    ),
    (
        "Oligo",
        "Oligo_GM.qs",
        [
            "DTNA", "ENSG00000241345", "SLC5A11", "ENSG00000286625", "RELN",
            "EPHA3", "ABCA1", "MT-ATP6", "ZIC1", "DTX4", "ENSG00000286749",
            "BCAN", "CTNNA2", "ARHGAP24", "XYLT1", "ABHD2", "TBC1D8",
        ],
    ),
]

# Panel 4F: 35 core SPN zone-specific genes across 5 SPN subtypes x 6 zones
PANEL_4F_GENES: list[str] = [
    "SOHLH1", "LINC02543", "LINC01967", "WLS", "ENSG00000287923",
    "ENSG00000286780", "ENSG00000272180", "EPHA5", "STXBP6", "EPHA4",
    "ENSG00000237626", "S100Z", "MEF2C", "FXYD6", "JAG1",
    "ENSG00000285961", "TIMP2", "PLCXD3", "BAIAP3", "ENSG00000287215",
    "PCSK9", "NPFFR1", "DGKK", "CSGALNACT1", "LINC01484",
    "MIR924HG", "SLC26A4", "ENSG00000228566", "OCA2", "PCDH17",
    "PCDH9", "ENSG00000288765", "NTM", "ASTN2", "GRIK4",
]

PANEL_4F_SUBTYPES: list[tuple[str, str, str]] = [
    ("D1 Matrix", "STR_D1_Matrix_SPN.qs", "#E41A1C"),
    ("D2 Matrix", "STR_D2_Matrix_SPN.qs", "#377EB8"),
    ("D1 Striosome", "STRd_D1_Striosome_SPN.qs", "#FF7F00"),
    ("D2 Striosome", "STRd_D2_Striosome_SPN.qs", "#984EA3"),
    ("D1D2 eSPN", "STR_D1D2_eSPN.qs", "#4DAF4A"),
]


def zone_zscore_matrix(qpath: Path, genes: list[str]) -> tuple[np.ndarray, list[str], int]:
    """Load Seurat .qs data layer and return (6, n_genes) zone-mean z-scored expression."""
    sd = read_seurat_qs(qpath, load_layers={"data"}, load_reductions=False, skip_misc=True)
    md = sd.meta_data
    z_num = pd.to_numeric(md["Spatial_NN_Zone"], errors="coerce")
    valid = z_num.isin([1, 2, 3, 4, 5, 6]).to_numpy()
    zones = z_num[valid].to_numpy(dtype=np.int32)
    donors = md.loc[valid, "donor"].astype(str).to_numpy()

    f2i = {g: i for i, g in enumerate(sd.features)}
    d_csr = sd.data[:, valid].tocsr()

    raw_means = np.zeros((6, len(genes)), dtype=np.float64)
    present_genes = []
    for gi, g in enumerate(genes):
        fi = f2i.get(g)
        if fi is None:
            continue
        present_genes.append(g)
        vals = np.asarray(d_csr[fi, :].todense(), dtype=np.float64).ravel()
        # Donor-balanced mean per zone (mean across donors with >=1 cell in zone)
        df_tmp = pd.DataFrame({"donor": donors, "zone": zones, "val": vals})
        d_means = df_tmp.groupby(["zone", "donor"])["val"].mean()
        z_means = d_means.groupby(level=0).mean()
        for z in range(1, 7):
            if z in z_means.index:
                raw_means[z - 1, gi] = float(z_means.loc[z])

    # Z-score each gene across the 6 zones (ddof=1 matching R scale())
    mu = raw_means.mean(axis=0, keepdims=True)
    sd_v = raw_means.std(axis=0, ddof=1, keepdims=True)
    zmat = np.where(sd_v > 1e-12, (raw_means - mu) / sd_v, 0.0)
    del sd
    return zmat, present_genes, int(valid.sum())


def make_bwr_cmap() -> mcolors.Colormap:
    """Blue-white-red palette matching published Figure 4E-F Scaled Exp. (Z) [-2, 2]."""
    return mcolors.LinearSegmentedColormap.from_list(
        "striatum_bwr", ["#4575B4", "#91BFDB", "#F7F7F7", "#FC8D59", "#D73027"], N=256
    )


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig4ef")

    # Compute Panel 4E matrices (caching SPN subtypes reused in 4F!)
    needed_by_file: dict[str, set[str]] = {}
    for _, qfn, glist in PANEL_4E_SPECS:
        needed_by_file.setdefault(qfn, set()).update(glist)
    for _, qfn, _ in PANEL_4F_SUBTYPES:
        needed_by_file.setdefault(qfn, set()).update(PANEL_4F_GENES)

    file_zcache: dict[str, tuple[dict[str, np.ndarray], int]] = {}
    for qfn, gset in needed_by_file.items():
        glist = sorted(gset)
        zmat, present, n_cells = zone_zscore_matrix(data_dir / qfn, glist)
        file_zcache[qfn] = ({g: zmat[:, i] for i, g in enumerate(glist) if g in present}, n_cells)

    # Assemble Panel 4E arrays & compute diagonal monotonicity metrics
    mats_4e: list[tuple[str, list[str], np.ndarray]] = []
    diag_corr_4e: dict[str, float] = {}
    n_found_4e: dict[str, int] = {}
    for label, qfn, glist in PANEL_4E_SPECS:
        gmap, _ = file_zcache[qfn]
        mat = np.zeros((6, len(glist)), dtype=np.float64)
        peaks = []
        for ci, g in enumerate(glist):
            if g in gmap:
                mat[:, ci] = gmap[g]
                peaks.append(int(np.argmax(gmap[g])) + 1)
        mats_4e.append((label, glist, mat))
        n_found_4e[label] = len(peaks)
        # Spearman correlation between gene column order and peak zone (diagonal progression Z1->Z6)
        from scipy.stats import spearmanr

        r_diag = float(spearmanr(np.arange(len(peaks)), peaks).statistic) if len(peaks) > 2 else 0.0
        diag_corr_4e[label] = round(r_diag, 4)

    # Assemble Panel 4F matrix: (35 genes x 30 columns: Z1[5 subtypes], ..., Z6[5 subtypes])
    n_g4f = len(PANEL_4F_GENES)
    mat_4f = np.zeros((n_g4f, 30), dtype=np.float64)
    subtype_peaks: list[np.ndarray] = []
    for s_i, (_, qfn, _) in enumerate(PANEL_4F_SUBTYPES):
        gmap, _ = file_zcache[qfn]
        pk = np.zeros(n_g4f, dtype=np.int32)
        for gi, g in enumerate(PANEL_4F_GENES):
            if g in gmap:
                vec = gmap[g]
                pk[gi] = int(np.argmax(vec)) + 1
                for z_i in range(6):
                    mat_4f[gi, z_i * 5 + s_i] = vec[z_i]
        subtype_peaks.append(pk)

    # Cross-subtype concordance across the 35 core SPN genes (mean pairwise Pearson r of 35x6 profiles)
    flat_profiles = []
    for s_i in range(5):
        cols = [z_i * 5 + s_i for z_i in range(6)]
        flat_profiles.append(mat_4f[:, cols].ravel())
    pair_rs = []
    for a in range(5):
        for b in range(a + 1, 5):
            pair_rs.append(float(np.corrcoef(flat_profiles[a], flat_profiles[b])[0, 1]))
    mean_cross_spn_r = float(np.mean(pair_rs))

    # --- Render publication-grade Figure 4E (bottom) + Figure 4F (top-right / side-by-side) ---
    # Match published layout: 4E as 6 wide horizontal panels on left/bottom and 4F vertical on right!
    cmap = make_bwr_cmap()
    fig = plt.figure(figsize=(16.5, 9.8), dpi=220, facecolor="white")

    # Side-by-side: Panel E (6 cell-type heatmaps stacked in a crisp 2x3 grid on the left, 62% width) + Panel F (tall 35x30 vertical heatmap on the right, 35% width).
    # Check aspect: 2x3 grid on left has 3 heatmaps per row (~18 cols each -> plenty of horizontal room for crisp 7.5pt gene labels, zero overlap!), and Panel F on right matches published tall aspect 1:1!
    gs_outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.85, 1.0], wspace=0.22,
        left=0.045, right=0.985, top=0.935, bottom=0.145,
    )

    # Left: Panel E (2 rows x 3 cols of the 6 cell-type heatmaps)
    gs_e = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[0], hspace=0.68, wspace=0.10)
    im_ref = None
    for idx_e, (label, glist, mat) in enumerate(mats_4e):
        ax = fig.add_subplot(gs_e[idx_e // 3, idx_e % 3])
        im_ref = ax.imshow(
            np.clip(mat, -2.0, 2.0),
            aspect="auto",
            cmap=cmap,
            vmin=-2.0,
            vmax=2.0,
            interpolation="nearest",
        )
        ax.set_title(label, fontsize=10.5, pad=4)
        ax.set_xticks(np.arange(len(glist)))
        ax.set_xticklabels(glist, rotation=90, ha="center", va="top", fontsize=6.6, style="italic")
        ax.set_yticks(np.arange(6))
        if idx_e % 3 == 0:
            ax.set_yticklabels([f"Z{z}" for z in range(1, 7)], fontsize=8.5)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, pad=2)
        for sp_ax in ax.spines.values():
            sp_ax.set_visible(False)

    # Right: Panel F (top subtype color strip + 35x30 vertical heatmap + bottom legend/colorbar)
    gs_f = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_outer[1], height_ratios=[0.025, 1.0], hspace=0.015
    )
    ax_fbar = fig.add_subplot(gs_f[0])
    ax_fhm = fig.add_subplot(gs_f[1])

    # Top subtype annotation bar (30 columns = 6 zones x 5 subtypes)
    bar_rgb = np.zeros((1, 30, 3), dtype=np.float32)
    for z_i in range(6):
        for s_i, (_, _, hex_c) in enumerate(PANEL_4F_SUBTYPES):
            bar_rgb[0, z_i * 5 + s_i] = mcolors.to_rgb(hex_c)
    ax_fbar.imshow(bar_rgb, aspect="auto", interpolation="nearest")
    for z_i in range(1, 6):
        ax_fbar.axvline(z_i * 5 - 0.5, color="white", lw=1.8)
    ax_fbar.set_xticks([z_i * 5 + 2.0 for z_i in range(6)])
    ax_fbar.set_xticklabels([f"Z{z}" for z in range(1, 7)], fontsize=10)
    ax_fbar.xaxis.tick_top()
    ax_fbar.tick_params(axis="x", length=0, pad=4)
    ax_fbar.set_yticks([])
    for sp_ax in ax_fbar.spines.values():
        sp_ax.set_visible(False)

    # Main 35x30 heatmap
    im_f = ax_fhm.imshow(
        np.clip(mat_4f, -2.0, 2.0),
        aspect="auto",
        cmap=cmap,
        vmin=-2.0,
        vmax=2.0,
        interpolation="nearest",
    )
    for z_i in range(1, 6):
        ax_fhm.axvline(z_i * 5 - 0.5, color="white", lw=1.8)
    ax_fhm.set_xticks([])
    ax_fhm.set_yticks(np.arange(n_g4f))
    ax_fhm.set_yticklabels(PANEL_4F_GENES, fontsize=7.5, style="italic")
    ax_fhm.tick_params(axis="y", length=0, pad=3)
    for sp_ax in ax_fhm.spines.values():
        sp_ax.set_visible(False)

    # Bottom-right legend for 5 SPN subtypes + horizontal Scaled Exp. (Z) colorbar
    leg_patches = [mpatches.Patch(color=c, label=nm) for nm, _, c in PANEL_4F_SUBTYPES]
    fig.legend(
        handles=leg_patches,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.082),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=1.0,
        columnspacing=0.9,
    )
    cax = fig.add_axes([0.84, 0.048, 0.12, 0.016])
    cb = fig.colorbar(im_f, cax=cax, orientation="horizontal")
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.set_label("Scaled Exp. (Z)", fontsize=8.5, labelpad=2)
    cb.outline.set_linewidth(0.5)

    fig.text(0.012, 0.972, "E", fontsize=16, fontweight="bold", va="top")
    fig.text(0.620, 0.972, "F", fontsize=16, fontweight="bold", va="top")

    fig.savefig(out_dir / "fig4ef.png", dpi=220, facecolor="white")
    plt.close(fig)

    metrics = {
        "n_panel_4e_celltypes": len(PANEL_4E_SPECS),
        "n_panel_4e_genes_found": n_found_4e,
        "panel_4e_diagonal_spearman_r": diag_corr_4e,
        "panel_4e_all_diagonal_positive": bool(all(v > 0.65 for v in diag_corr_4e.values()) and np.mean(list(diag_corr_4e.values())) > 0.85),
        "n_panel_4f_genes": n_g4f,
        "n_panel_4f_spn_subtypes": len(PANEL_4F_SUBTYPES),
        "panel_4f_mean_cross_spn_r": round(mean_cross_spn_r, 4),
        "panel_4f_min_cross_spn_r": round(float(min(pair_rs)), 4),
        "panel_4f_core_spn_concordant": bool(mean_cross_spn_r > 0.75 and min(pair_rs) > 0.65),
        "n_zoned_cells_by_file": {k: v[1] for k, v in file_zcache.items()},
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
