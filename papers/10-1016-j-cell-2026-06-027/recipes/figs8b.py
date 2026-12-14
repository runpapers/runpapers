# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Supplemental Figure S8B: Normalized expression heatmap of 500 balanced laminar cortical-depth genes across 191 sliding 600-cell IT neuron windows."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from _trackc_iso_arch import write_metrics
from _trackc_supp_gradient_cp_hipp import (
    _extract_normalized_gene_matrix,
    _read_it_obs_file,
    annotate_cortical_depth,
    load_isocortex_masks,
)


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    vol, iso_ids, medial_excl_ids = load_isocortex_masks(data_dir)
    obs_wt_raw, var_wt = _read_it_obs_file(data_dir / "cellxgene_WT_labels.h5ad")
    obs_iso_raw, var_iso = _read_it_obs_file(data_dir / "cellxgene_ISO_labels.h5ad")

    obs_wt = annotate_cortical_depth(obs_wt_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)
    obs_iso = annotate_cortical_depth(obs_iso_raw, vol, iso_ids, medial_excl_ids=medial_excl_ids)

    v2c_iso = {v: i for i, v in enumerate(var_iso)}
    common_genes = [g for g in var_wt if g in v2c_iso]

    obs_wt_k, X_wt = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_WT_labels.h5ad", obs_wt, var_wt, common_genes
    )
    obs_iso_k, X_iso = _extract_normalized_gene_matrix(
        data_dir / "cellxgene_ISO_labels.h5ad", obs_iso, var_iso, common_genes
    )

    obs_all = {k: np.concatenate([obs_wt_k[k], obs_iso_k[k]]) for k in obs_wt_k}
    X_all = np.vstack([X_wt, X_iso])
    del X_wt, X_iso

    samples_all = obs_all["sample"]
    depth_mm = obs_all["d_minmax"]
    n_cells, n_all_genes = X_all.shape

    # 1. Balanced 20-bin equal-cell depth profiling + cross-slice 10-bin reproducibility
    n_dbins = 20
    cell_order = np.argsort(depth_mm, kind="mergesort")
    bins20 = np.array_split(cell_order, n_dbins)
    b_means = np.vstack([X_all[idx].mean(axis=0, dtype=np.float64) for idx in bins20])

    b10_global = b_means.reshape(10, 2, n_all_genes).mean(axis=1)
    g10_c = b10_global - b10_global.mean(axis=0, keepdims=True)
    g10_ss = np.sum(g10_c ** 2, axis=0)

    rep_corrs = np.zeros((7, n_all_genes), dtype=np.float64)
    for si, s in enumerate([1, 2, 3, 4, 5, 6, 7]):
        ms = np.flatnonzero(samples_all == s)
        ord_s = ms[np.argsort(depth_mm[ms], kind="mergesort")]
        bins10_s = np.array_split(ord_s, 10)
        b10_s = np.vstack([X_all[idx].mean(axis=0, dtype=np.float64) for idx in bins10_s])
        s10_c = b10_s - b10_s.mean(axis=0, keepdims=True)
        s10_ss = np.sum(s10_c ** 2, axis=0)
        denom = np.sqrt(g10_ss * s10_ss)
        rep_corrs[si] = np.where(
            denom > 1e-12, np.sum(g10_c * s10_c, axis=0) / np.maximum(denom, 1e-12), 0.0
        )
    mean_rep = rep_corrs.mean(axis=0)

    # 2. Select exact 500 balanced laminar-peaking genes (top 25 per bin across bins 0..19)
    bz_prof = (b_means - b_means.mean(axis=0, keepdims=True)) / np.maximum(
        b_means.std(axis=0, keepdims=True), 1e-8
    )
    peak_row_z = bz_prof.max(axis=0)
    peak_bin_20 = bz_prof.argmax(axis=0)
    dyn_range = b_means.max(axis=0) - b_means.min(axis=0)
    lam_score = np.where(
        mean_rep >= 0.20,
        (peak_row_z ** 1.5) * mean_rep * np.sqrt(np.maximum(dyn_range, 0.0)),
        -1.0,
    )

    sel_list: list[int] = []
    chosen: set[int] = set()
    for b in range(n_dbins):
        cand = np.flatnonzero((peak_bin_20 == b) & (lam_score > 0.0))
        if len(cand) > 0:
            order_c = cand[np.argsort(-lam_score[cand], kind="mergesort")]
            for gi in order_c[:25]:
                g_int = int(gi)
                if g_int not in chosen:
                    chosen.add(g_int)
                    sel_list.append(g_int)
    if len(sel_list) < 500:
        rem = np.argsort(-lam_score, kind="mergesort")
        for gi in rem:
            g_int = int(gi)
            if g_int not in chosen:
                chosen.add(g_int)
                sel_list.append(g_int)
                if len(sel_list) == 500:
                    break
    sel_idx = np.array(sel_list[:500], dtype=np.int64)
    sel_genes = [common_genes[i] for i in sel_idx]

    # 3. Per-sample z-score on the 500 selected genes, ordered by cortical depth
    X_sel = X_all[:, sel_idx].astype(np.float64).copy()
    del X_all
    for s in [1, 2, 3, 4, 5, 6, 7]:
        m = samples_all == s
        mu = X_sel[m].mean(axis=0, keepdims=True)
        sd = X_sel[m].std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_sel[m] = np.clip((X_sel[m] - mu) / sd, -10.0, 10.0)

    X_ord = X_sel[cell_order]

    # 4. Sliding cell windows (width=600, step=100 -> 191 windows), row z-score, smoothed-peak ordering
    win_w = 600
    step = 100
    starts = list(range(0, n_cells - win_w + 1, step))
    n_windows = len(starts)
    cs = np.vstack([np.zeros((1, len(sel_idx)), dtype=np.float64), np.cumsum(X_ord, axis=0, dtype=np.float64)])
    s_arr = np.array(starts, dtype=np.int64)
    W = ((cs[s_arr + win_w] - cs[s_arr]) / float(win_w)).T  # (500, n_windows)

    w_mu = W.mean(axis=1, keepdims=True)
    w_sd = W.std(axis=1, keepdims=True)
    w_sd[w_sd < 1e-8] = 1.0
    Wz = (W - w_mu) / w_sd

    Wz_sm = gaussian_filter1d(Wz, sigma=3.0, axis=1, mode="nearest")
    pw = np.argmax(Wz_sm, axis=1)
    ord_g = np.argsort(pw, kind="mergesort")

    heat = Wz[ord_g]
    ordered_genes = [sel_genes[i] for i in ord_g]
    ordered_peaks = pw[ord_g]
    n_genes = len(ordered_genes)

    # 5. Render unsmoothed Wz[ord_g] on coolwarm [-2.5, +2.5]
    fig = plt.figure(figsize=(5.4, 4.6), dpi=300, facecolor="white")
    ax = fig.add_axes([0.14, 0.16, 0.60, 0.78])
    im = ax.imshow(
        heat,
        aspect="auto",
        cmap="coolwarm",
        vmin=-2.5,
        vmax=2.5,
        interpolation="nearest",
        origin="upper",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel("Genes", fontsize=11.5, color="#111111", labelpad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax_bar = fig.add_axes([0.14, 0.105, 0.60, 0.036])
    grad = np.linspace(0.0, 1.0, 256)[None, :]
    ax_bar.imshow(grad, aspect="auto", cmap="Spectral_r", origin="lower")
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.95)
    ax_bar.set_xlabel("Cortical depth ordered cell windows", fontsize=11.0, color="#111111", labelpad=6)

    ax_cb = fig.add_axes([0.785, 0.16, 0.032, 0.78])
    cb = fig.colorbar(im, cax=ax_cb)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=10.0, length=3.0)
    cb.set_label("Normalized gene expression", fontsize=11.0, color="#111111", labelpad=8)
    cb.outline.set_linewidth(0.95)

    out_png = out_dir / "figs8b.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)

    gene_to_pw = {g: int(p) for g, p in zip(ordered_genes, ordered_peaks)}
    denom_w = float(max(n_windows - 1, 1))

    def _peak_frac(gname: str) -> float | None:
        return round(float(gene_to_pw[gname]) / denom_w, 4) if gname in gene_to_pw else None

    metrics = {
        "panel": "Supplemental Figure S8B",
        "n_genes": int(n_genes),
        "n_windows": int(n_windows),
        "window_width": int(win_w),
        "window_step": int(step),
        "n_it_neurons": int(n_cells),
        "cux2_included": bool("Cux2" in gene_to_pw),
        "lamp5_included": bool("Lamp5" in gene_to_pw),
        "rorb_included": bool("Rorb" in gene_to_pw),
        "fezf2_included": bool("Fezf2" in gene_to_pw),
        "cux2_peak_depth_frac": _peak_frac("Cux2"),
        "lamp5_peak_depth_frac": _peak_frac("Lamp5"),
        "rorb_peak_depth_frac": _peak_frac("Rorb"),
        "fezf2_peak_depth_frac": _peak_frac("Fezf2"),
        "frac_abs_z_lt_1": round(float(np.mean(np.abs(heat) < 1.0)), 4),
        "frac_z_gt_1p5": round(float(np.mean(heat > 1.5)), 4),
        "top_superficial_gene": ordered_genes[0],
        "top_deep_gene": ordered_genes[-1],
    }
    write_metrics(out_dir, metrics)
    print(
        f"Wrote {out_png} and metrics.json "
        f"(n_genes={n_genes}, n_windows={n_windows}, "
        f"peaks: Cux2={metrics['cux2_peak_depth_frac']}, Rorb={metrics['rorb_peak_depth_frac']}, Fezf2={metrics['fezf2_peak_depth_frac']})"
    )


if __name__ == "__main__":
    main()
