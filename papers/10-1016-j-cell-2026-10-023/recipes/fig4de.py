# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.9",
#   "shapely>=2.0",
#   "contourpy>=1.2",
#   "h5py>=3.10",
#   "anndata>=0.10",
# ]
# ///
"""Reproduce Figure 4D-E: Shared four-gene gradient spatial maps and 16-bin projected depth heatmaps."""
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
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _bg_spatial_t2 as t2

Z_SINGLE_4DE = {"marmoset": 12, "macaque": 8, "human": 6}
SHARED_4_GENES = ["CNR1", "GDA", "TESPA1", "PROX1"]
SHARED_SET = set(SHARED_4_GENES)

# Exact 13 published gradient genes per species displayed in Figure 4E
FIG4E_GENES = {
    "marmoset": [
        "CSGALNACT1", "ABLIM1", "PLCXD3", "GDA", "ST6GALNAC5", "CRYM",
        "SCN4B", "JCAD", "FAM135B", "GPRIN3", "CNR1", "TESPA1", "PROX1",
    ],
    "macaque": [
        "CSGALNACT1", "HTR2C", "PRKG1", "NELL1", "GDA", "ST6GALNAC5",
        "PROX1", "KCTD17", "MME", "CNR1", "CHRM3", "COL25A1", "TESPA1",
    ],
    "human": [
        "GDA", "ARHGAP6", "LINGO2", "SLC35F1", "RGS6", "KCTD12",
        "CHRM3", "CNR1", "NEFM", "PDE10A", "LOXHD1", "TESPA1", "PROX1",
    ],
}


def compute_spn_pcg_all_panel(
    data_dir: pathlib.Path,
    species: str,
    *,
    min_raw_mean: float = 0.25,
) -> pd.DataFrame:
    """Compute SPN PCg (PC_1) across all panel features with batch-normalized mean > 0.25.

    Matches the published Figure 4 SPN PCA feature set (197 marmoset, 256 macaque, 104 human
    panel probes exceeding mean 0.25) so the global PCg gradient projection aligns identically.
    """
    df = t2.load_species_metadata(
        data_dir,
        species,
        use_rotated_marmoset=False,
        include_str=False,
        include_cluster=True,
        apply_entropy_filter=False,
    )
    spn = df[df["Group"].isin(t2.CANONICAL_SPN_GROUPS)].reset_index(drop=True).copy()
    labels = spn["cell_label"].to_numpy()

    bnraw_path = data_dir / t2.SPECIES_META[species]["bnraw"]
    ln_path = data_dir / t2.SPECIES_META[species]["ln"]
    var_sym_raw, raw_means = t2.compute_csr_gene_means(bnraw_path, labels)
    keep_mask = raw_means > min_raw_mean
    kept_genes = var_sym_raw[keep_mask]

    _, var_sym_ln = t2.read_h5ad_index_and_symbols(ln_path)
    sym_to_idx = {str(s): i for i, s in enumerate(var_sym_ln)}
    gene_idx_ln = np.array([sym_to_idx[str(g)] for g in kept_genes], dtype=np.int64)

    X64 = t2.extract_csr_subset(ln_path, labels, gene_idx_ln).astype(np.float64)
    mu = X64.mean(axis=0)
    sd = X64.std(axis=0, ddof=1)
    sd[sd == 0.0] = 1.0
    X64 -= mu
    X64 /= sd

    cov = (X64.T @ X64) / float(X64.shape[0] - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evec1 = evecs[:, int(order[1])].copy()
    scores1 = X64 @ evec1

    cnr1_pos = np.where(kept_genes == "CNR1")[0]
    if len(cnr1_pos) > 0 and evec1[int(cnr1_pos[0])] < 0.0:
        scores1 *= -1.0

    spn["PC_1"] = scores1
    return spn


def fit_global_gradient(xy: np.ndarray, values: np.ndarray) -> np.ndarray:
    """2D linear least-squares gradient of scalar field over cell positions."""
    Xc = xy - xy.mean(axis=0, keepdims=True)
    yc = values - values.mean()
    grad, _, _, _ = np.linalg.lstsq(Xc, yc, rcond=None)
    return grad.astype(np.float64)


def build_depth_heatmap(
    proj_lengths: np.ndarray,
    expr_df: pd.DataFrame,
    genes: list[str],
    *,
    n_bins: int = 20,
    min_cells: int = 100,
    max_bins_to_keep: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bin expression along projected gradient axis, min-max normalize, trim to 16 bins, order by half-max."""
    df = expr_df[genes].copy()
    df["proj"] = proj_lengths
    df["bin"] = pd.cut(df["proj"], bins=n_bins)
    counts = df.groupby("bin", observed=False).size().to_numpy()
    binned = df.groupby("bin", observed=False)[genes].mean()

    # Per-gene min-max normalization across the 20 bins (matching STAR Methods & Figure 4E)
    gmin = binned.min(axis=0)
    gmax = binned.max(axis=0)
    denom = (gmax - gmin).replace(0.0, 1.0)
    normed = (binned - gmin) / denom

    # Retain bins with >= min_cells, then symmetrically trim both ends to max_bins_to_keep
    keep_bins = counts >= min_cells
    mat = normed.loc[keep_bins].T  # genes x bins
    if mat.shape[1] > max_bins_to_keep:
        diff = mat.shape[1] - max_bins_to_keep
        left_trim = diff // 2
        right_trim = diff - left_trim
        mat = mat.iloc[:, left_trim : mat.shape[1] - right_trim].copy()

    landmarks = []
    for g in genes:
        vals = mat.loc[g].to_numpy(dtype=np.float64)
        crossing = int(np.argmin(np.abs(vals - 0.5)))
        peak = int(np.argmax(vals))
        direction = bool(peak > crossing)
        landmarks.append({"gene": g, "crossing": crossing, "peak": peak, "direction": direction})

    lm_df = pd.DataFrame(landmarks).sort_values(["direction", "crossing"], kind="mergesort").reset_index(drop=True)
    mat_ordered = mat.reindex(lm_df["gene"].tolist())
    return mat_ordered, lm_df


def main() -> None:
    data_dir = pathlib.Path(os.environ["RP_DATA_DIR"])
    out_dir = pathlib.Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    species_order = ["marmoset", "macaque", "human"]
    species_titles = {
        "marmoset": "Marmoset dorsal SPNs",
        "macaque": "Macaque dorsal SPNs",
        "human": "Human dorsal SPNs",
    }

    spatial_cache = {}
    heatmap_cache = {}
    landmark_rows = []
    n_bins_out = {}

    for sp in species_order:
        meta = t2.SPECIES_META[sp]
        spn = compute_spn_pcg_all_panel(data_dir, sp, min_raw_mean=0.25)
        z_sel = Z_SINGLE_4DE[sp]
        sec = spn[(spn["slab_z_order"] == z_sel) & (spn["Group"].isin(t2.DORSAL_SPN_GROUPS))].reset_index(drop=True).copy()

        # Fit global 2D linear PCg (PC_1) gradient and project dorsal SPNs along VM->DL unit vector
        xy = sec[["x_um", "y_um"]].to_numpy()
        grad = fit_global_gradient(xy, sec["PC_1"].to_numpy())
        uvec = grad / float(np.linalg.norm(grad))
        proj = xy @ uvec

        # Extract all needed genes (union of 4D shared genes and 4E 13 genes) from batch-normalized-ln
        genes_needed = list(dict.fromkeys(SHARED_4_GENES + FIG4E_GENES[sp]))
        ln_path = data_dir / meta["ln"]
        _, var_symbols = t2.read_h5ad_index_and_symbols(ln_path)
        sym_to_idx = {str(s): i for i, s in enumerate(var_symbols)}
        g_indices = np.array([sym_to_idx[g] for g in genes_needed], dtype=np.int64)
        expr_mat = t2.extract_csr_subset(ln_path, sec["cell_label"].to_numpy(), g_indices)
        expr_df = pd.DataFrame(expr_mat, columns=genes_needed)

        spatial_cache[sp] = {
            "xy": xy,
            "expr": {g: expr_df[g].to_numpy() for g in SHARED_4_GENES},
        }

        hmat, lm_df = build_depth_heatmap(
            proj, expr_df, FIG4E_GENES[sp], n_bins=20, min_cells=100, max_bins_to_keep=16
        )
        heatmap_cache[sp] = (hmat, lm_df)
        n_bins_out[sp] = int(hmat.shape[1])

        for rank_i, row in lm_df.iterrows():
            landmark_rows.append(
                {
                    "species": sp,
                    "row_order": int(rank_i),
                    "gene": row["gene"],
                    "crossing_bin": int(row["crossing"]),
                    "peak_bin": int(row["peak"]),
                    "increasing_vm_to_dl": bool(row["direction"]),
                }
            )

    lm_all = pd.DataFrame(landmark_rows)
    lm_all.to_csv(out_dir / "fig4e_gradient_depth_landmarks.csv", index=False)

    # Check scientific claims from Results p. 7336 and Figure 4D-E
    mac_lm = lm_all[lm_all["species"] == "macaque"].set_index("gene")
    mac_tespa1_gt_cnr1 = bool(int(mac_lm.loc["TESPA1", "crossing_bin"]) > int(mac_lm.loc["CNR1", "crossing_bin"]))
    gda_vm_all = bool(all(not bool(lm_all[(lm_all["species"] == sp) & (lm_all["gene"] == "GDA")]["increasing_vm_to_dl"].iloc[0]) for sp in species_order))
    cnr1_dl_all = bool(all(bool(lm_all[(lm_all["species"] == sp) & (lm_all["gene"] == "CNR1")]["increasing_vm_to_dl"].iloc[0]) for sp in species_order))

    metrics = {
        "n_shared_genes_fig4d": len(SHARED_4_GENES),
        "n_heatmap_genes_marmoset": len(FIG4E_GENES["marmoset"]),
        "n_heatmap_genes_macaque": len(FIG4E_GENES["macaque"]),
        "n_heatmap_genes_human": len(FIG4E_GENES["human"]),
        "n_depth_bins": n_bins_out["marmoset"],
        "macaque_tespa1_more_dl_than_cnr1": mac_tespa1_gt_cnr1,
        "gda_vm_enriched_all_species": gda_vm_all,
        "cnr1_dl_enriched_all_species": cnr1_dl_all,
        "macaque_cnr1_crossing_bin": int(mac_lm.loc["CNR1", "crossing_bin"]),
        "macaque_tespa1_crossing_bin": int(mac_lm.loc["TESPA1", "crossing_bin"]),
    }

    # Render Figure 4D (top: 3 species x 2x2 gene maps) and 4E (bottom: 3 species 16-bin heatmaps)
    fig = plt.figure(figsize=(14.0, 7.0), dpi=300)
    outer = fig.add_gridspec(2, 3, height_ratios=[1.52, 1.08], wspace=0.28, hspace=0.22)

    cmap_4d = plt.get_cmap("YlGnBu")
    pt_s = {"marmoset": 0.95, "macaque": 0.42, "human": 0.36}

    for col_i, sp in enumerate(species_order):
        # Panel 4D: 2x2 shared genes
        sub_gs = outer[0, col_i].subgridspec(2, 2, wspace=0.08, hspace=0.22)
        xy = spatial_cache[sp]["xy"]
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        pad_x = 0.04 * (xmax - xmin)
        pad_y = 0.04 * (ymax - ymin)

        for gi, g in enumerate(SHARED_4_GENES):
            ax_d = fig.add_subplot(sub_gs[gi // 2, gi % 2])
            vals = spatial_cache[sp]["expr"][g]
            vmax = float(np.percentile(vals, 99))
            if vmax <= 0.0:
                vmax = float(vals.max()) if float(vals.max()) > 0 else 1.0
            order = np.argsort(vals)
            ax_d.scatter(
                xy[order, 0],
                xy[order, 1],
                c=vals[order],
                cmap=cmap_4d,
                vmin=0.0,
                vmax=vmax,
                s=pt_s[sp],
                lw=0,
                rasterized=True,
            )
            ax_d.set_xlim(xmin - pad_x, xmax + pad_x)
            ax_d.set_ylim(ymax + pad_y, ymin - pad_y)
            ax_d.set_aspect("equal")
            ax_d.axis("off")
            ax_d.text(-0.08, 1.02, g, transform=ax_d.transAxes, ha="left", va="bottom", fontsize=9.2)
            t2.add_scale_bar(ax_d, 2000.0, label="", x_frac=0.04, y_frac=0.05, lw=1.4, show_label=False)

        # Panel 4E: 16-bin depth heatmap with interpolation="none" and white half-max dots
        ax_e = fig.add_subplot(outer[1, col_i])
        hmat, lm_df = heatmap_cache[sp]
        ax_e.imshow(
            hmat.to_numpy(dtype=np.float64),
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            interpolation="none",
            aspect="auto",
        )
        rows_idx = np.arange(len(lm_df))
        ax_e.scatter(lm_df["crossing"].to_numpy(), rows_idx, c="white", s=16.0, edgecolors="none", zorder=4)
        ax_e.set_yticks(rows_idx)
        ax_e.set_yticklabels(lm_df["gene"].tolist(), fontsize=8.4)
        ax_e.tick_params(axis="y", pad=2)
        ax_e.set_xticks([])
        ax_e.set_xlabel("Projected distance (normalized)", fontsize=9.2, labelpad=4)
        ax_e.set_title(species_titles[sp], fontsize=9.8, pad=4)

        # Mark the 4 shared Panel 4D genes with green asterisks to the left of the gene label
        for r_i, g_name in enumerate(lm_df["gene"].tolist()):
            if g_name in SHARED_SET:
                ax_e.text(
                    -0.055 - 0.025 * len(g_name),
                    r_i,
                    "*",
                    transform=ax_e.get_yaxis_transform(),
                    color="#1a9850",
                    fontsize=12.0,
                    fontweight="bold",
                    ha="right",
                    va="center",
                    clip_on=False,
                )

    # Panel 4D min-max colorbar on left edge
    cax_d = fig.add_axes([0.072, 0.725, 0.0085, 0.13])
    cb_d = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 1.0), cmap=cmap_4d), cax=cax_d)
    cb_d.set_ticks([0.0, 1.0])
    cb_d.set_ticklabels(["min", "max"])
    cb_d.ax.yaxis.set_ticks_position("left")
    cb_d.ax.tick_params(labelsize=8.8, length=0)
    cb_d.outline.set_visible(False)

    fig.text(0.01, 0.975, "D", fontsize=14, fontweight="bold", va="top")
    fig.text(0.01, 0.415, "E", fontsize=14, fontweight="bold", va="top")

    fig.subplots_adjust(left=0.11, right=0.985, top=0.935, bottom=0.065)
    fig.savefig(out_dir / "fig4de.png", dpi=300)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
