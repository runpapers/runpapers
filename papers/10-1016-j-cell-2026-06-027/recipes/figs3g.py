#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
# ]
# ///
"""
Reproduce Supplemental Figure S3G of Cohen et al., Cell 189(19), 6189-6207 (2026),
DOI 10.1016/j.cell.2026.06.027.

Renders the complete 9-row x 8-column (72-tile, 68 unique genes + 4 printed duplicates:
Cd24a, Stard8, Sv2c, Elfn1) side-by-side comparison of 200-um-binned RT&T-AMP-MERFISH
(RT&T) and Allen Brain Atlas coronal ISH Grid Energy (Allen) slices ordered exactly as
in the published figure, printing each gene symbol and computed Pearson correlation r.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _s3_ccf_allen_ish import (
    ANTERIOR_AP_200,
    BG_DARK,
    S3G_PRINTED_ORDER,
    compute_spatial_corr_200um,
    get_io_dirs,
    load_binned_wt_200um_rh,
    read_allen_grid_energy_zip,
    write_metrics,
)


def load_s3g_allen_slices(data_dir: Path, unique_genes: list[str]) -> dict[str, np.ndarray]:
    """Load AP=21 right-hemisphere 200-um Grid Energy slices for the 68 unique S3G genes."""
    out: dict[str, np.ndarray] = {}
    npz_path = data_dir / "allen_ish_coronal_ap21_rh_200um.npz"
    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        g_arr = z["genes"].astype(str).tolist()
        e_arr = z["energy_ap21_rh"].astype(np.float32)
        g_map = {g: i for i, g in enumerate(g_arr)}
        for g in unique_genes:
            if g in g_map:
                out[g] = e_arr[g_map[g]]
        if len(out) == len(unique_genes):
            return out

    # Fallback: scan flat or directory zip files matching <Gene>_ds*_energy.zip or allen_ish_<Gene>_*_energy.zip
    search_dirs = [data_dir, data_dir / "allen_ish_coronal_grid_energy"]
    for g in unique_genes:
        if g in out:
            continue
        found = None
        for sd in search_dirs:
            if not sd.exists():
                continue
            if g == "Thbs4":
                cands = list(sd.glob("*Thbs4*77874596*energy.zip")) or list(sd.glob(f"*{g}_*energy.zip"))
            else:
                cands = list(sd.glob(f"{g}_ds*_energy.zip")) + list(sd.glob(f"allen_ish_{g}_*_energy.zip"))
            if cands:
                found = cands[0]
                break
        if found is not None:
            out[g] = read_allen_grid_energy_zip(found)[ANTERIOR_AP_200, :, 29:]
    return out


def main() -> None:
    data_dir, out_dir, _ = get_io_dirs()

    unique_genes = list(dict.fromkeys(g for g, _ in S3G_PRINTED_ORDER))
    G_merf, sup_rh, matched = load_binned_wt_200um_rh(
        data_dir / "binned_WT_ccf.h5ad", target_genes=unique_genes, sample_id="1"
    )
    merf_map = {g: G_merf[i] for i, g in enumerate(matched)}
    allen_map = load_s3g_allen_slices(data_dir, unique_genes)

    # Compute correlation and smoothed 200-um image pairs for all 68 unique genes
    computed: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    dv0, dv1 = 2, 39
    ml0, ml1 = 0, 23
    for g in unique_genes:
        r_val, m_sm, a_sm = compute_spatial_corr_200um(merf_map[g], allen_map[g], sup_rh, sigma=1.0)
        computed[g] = (r_val, np.maximum(m_sm[dv0:dv1, ml0:ml1], 0.0), np.maximum(a_sm[dv0:dv1, ml0:ml1], 0.0))

    # Build figure: 9 rows x 8 columns, each cell containing a tight side-by-side (RT&T, Allen) pair
    n_rows, n_cols = 9, 8
    fig = plt.figure(figsize=(12.0, 14.4), facecolor="white")
    outer = fig.add_gridspec(n_rows, n_cols, left=0.015, right=0.985, top=0.975, bottom=0.01, wspace=0.22, hspace=0.46)

    for idx, (gene, pub_r) in enumerate(S3G_PRINTED_ORDER):
        r_idx = idx // n_cols
        c_idx = idx % n_cols
        comp_r, m_img, a_img = computed[gene]

        inner = outer[r_idx, c_idx].subgridspec(1, 2, wspace=0.08)
        ax_l = fig.add_subplot(inner[0, 0])
        ax_r = fig.add_subplot(inner[0, 1])

        m_hi = float(np.percentile(m_img[m_img > 0], 99.0)) if np.any(m_img > 0) else 1.0
        a_hi = float(np.percentile(a_img[a_img > 0], 99.0)) if np.any(a_img > 0) else 1.0

        for ax_sub, img_sub, hi_sub, sub_lbl in [
            (ax_l, m_img, m_hi, "RT&T"),
            (ax_r, a_img, a_hi, "Allen"),
        ]:
            ax_sub.set_facecolor(BG_DARK)
            ax_sub.imshow(img_sub, cmap="gray", vmin=0.0, vmax=hi_sub, interpolation="bilinear", aspect="equal")
            ax_sub.set_title(sub_lbl, fontsize=6.6, pad=1.5, color="#111111")
            ax_sub.set_xticks([])
            ax_sub.set_yticks([])
            for sp in ax_sub.spines.values():
                sp.set_visible(False)

        # Center gene name + computed r cleanly above the pair without touching sub-titles
        pos_l = ax_l.get_position()
        pos_r = ax_r.get_position()
        cx = 0.5 * (pos_l.x0 + pos_r.x1)
        ty = pos_l.y1 + 0.011
        g_font = 6.8 if len(gene) > 10 else 7.8
        fig.text(cx, ty + 0.0085, gene, ha="center", va="bottom", fontsize=g_font, color="#111111")
        fig.text(cx, ty, f"r={comp_r:.2f}", ha="center", va="bottom", fontsize=7.2, color="#222222")

    fig.savefig(out_dir / "figs3g.png", dpi=300, facecolor="white")
    plt.close(fig)

    # Quantitative summary against all 68 unique printed r values
    rows = []
    pub_list, comp_list = [], []
    seen = set()
    for g, pub_r in S3G_PRINTED_ORDER:
        if g in seen:
            continue
        seen.add(g)
        cr = computed[g][0]
        pub_list.append(pub_r)
        comp_list.append(cr)
        rows.append({
            "gene": g,
            "published_r": pub_r,
            "computed_r": round(cr, 4),
            "diff": round(cr - pub_r, 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "figs3g_correlations.csv", index=False)

    pub_arr = np.array(pub_list, dtype=np.float64)
    comp_arr = np.array(comp_list, dtype=np.float64)
    mae = float(np.mean(np.abs(comp_arr - pub_arr)))
    pearson_across = float(np.corrcoef(comp_arr, pub_arr)[0, 1])

    per_gene_metrics = {
        f"r_{g}": round(computed[g][0], 4)
        for g in unique_genes
    }
    write_metrics(
        out_dir,
        {
            "sample": "1",
            "ccf_ap_index_200um": ANTERIOR_AP_200,
            "n_tiles_plotted": len(S3G_PRINTED_ORDER),
            "n_unique_genes": len(unique_genes),
            "printed_duplicate_genes": ["Cd24a", "Stard8", "Sv2c", "Elfn1"],
            "s3g_mae_vs_published": round(mae, 4),
            "s3g_pearson_vs_published": round(pearson_across, 4),
            "s3g_mean_bias": round(float(np.mean(comp_arr - pub_arr)), 4),
            **per_gene_metrics,
        },
    )


if __name__ == "__main__":
    main()
