# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "scikit-learn>=1.4",
#   "scipy>=1.11",
# ]
# ///
"""Reproduce Supplemental Figure S8A: Cortical IT neuron spatial diffusion pseudotime maps (anterior and posterior) and 7-slice pseudotime vs normalized cortical depth correlation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr

from _trackc_iso_arch import write_metrics
from _trackc_supp_gradient_cp_hipp import (
    SAMPLE_AP_CCF,
    run_cortical_it_gradient_pipeline,
)


def _draw_cortex_slice(
    ax: plt.Axes,
    obs: dict[str, np.ndarray],
    dpt: np.ndarray,
    vol: np.ndarray,
    iso_ids: np.ndarray,
    sample_id: int,
    title: str,
    show_scalebar: bool = False,
) -> None:
    ap = SAMPLE_AP_CCF[sample_id]
    sl = vol[ap, :, :]
    iso_rh = np.isin(sl, iso_ids)
    iso_rh[:, :228] = False

    m = obs["sample"] == sample_id
    cx = obs["ccf_z"][m] / 25.0
    cy = obs["ccf_y"][m] / 25.0
    pt = dpt[m]

    # Crop tightly around dorsal-lateral cortical arch (keeping empty medial ACA/RSP outline visible)
    iso_ys, iso_xs = np.where(iso_rh)
    x_min = max(228, int(iso_xs.min()) - 4) if sample_id in (1, 2) else max(228, int(np.floor(cx.min())) - 12)
    x_max = min(sl.shape[1] - 1, int(np.ceil(cx.max())) + 8)
    y_min = max(0, int(np.floor(cy.min())) - 8)
    y_max = min(sl.shape[0] - 1, int(np.ceil(cy.max())) + 10)

    sub_mask = iso_rh[y_min:y_max + 1, x_min:x_max + 1].astype(float)
    sm = gaussian_filter(sub_mask, sigma=0.9)
    ax.contour(sm, levels=[0.5], colors=["#1c1a17"], linewidths=1.35, zorder=5)

    order = np.argsort(pt, kind="mergesort")
    ax.scatter(
        cx[order] - x_min,
        cy[order] - y_min,
        c=pt[order],
        cmap="viridis",
        vmin=0.0,
        vmax=0.95,
        s=3.4,
        marker="o",
        linewidths=0,
        edgecolors="none",
        alpha=0.92,
        rasterized=True,
        zorder=3,
    )

    if show_scalebar:
        # 0.5 mm = 500 um = 20 voxels (25 um/voxel)
        sb_x0 = 4.0
        sb_y = (y_max - y_min) - 6.0
        ax.plot([sb_x0, sb_x0 + 20.0], [sb_y, sb_y], color="#111111", lw=1.8, zorder=10)
        ax.text(sb_x0 + 10.0, sb_y - 4.0, "0.5 mm", ha="center", va="bottom", fontsize=10.0, color="#111111")

    ax.set_xlim(0, x_max - x_min)
    ax.set_ylim(y_max - y_min, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.76, 0.94, title, transform=ax.transAxes, ha="center", va="top", fontsize=11.0, color="#111111")


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    res = run_cortical_it_gradient_pipeline(data_dir)
    obs = res["obs"]
    dpt = res["dpt"]
    d_p95 = obs["d_p95"]
    d_raw = obs["d_raw"]
    d_mm = obs["d_minmax"]

    r_raw = float(pearsonr(dpt, d_raw)[0])
    rho_raw = float(spearmanr(dpt, d_raw)[0])
    r_p95 = float(pearsonr(dpt, d_p95)[0])
    r_mm = float(pearsonr(dpt, d_mm)[0])

    fig = plt.figure(figsize=(10.2, 3.55), dpi=300, facecolor="white")
    fig.text(0.025, 0.92, "CTX", fontsize=11.5, color="#111111", ha="left", va="top")

    ax_ant = fig.add_axes([0.02, 0.07, 0.255, 0.80])
    _draw_cortex_slice(ax_ant, obs, dpt, res["vol"], res["iso_ids"], sample_id=1, title="Anterior", show_scalebar=True)

    ax_post = fig.add_axes([0.30, 0.07, 0.275, 0.80])
    _draw_cortex_slice(ax_post, obs, dpt, res["vol"], res["iso_ids"], sample_id=5, title="Posterior", show_scalebar=False)

    # Right: 7-slice scatter of Pseudotime vs Normalized spatial coordinate
    ax_sc = fig.add_axes([0.665, 0.175, 0.235, 0.72])
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(dpt))
    ax_sc.scatter(
        dpt[perm],
        d_p95[perm],
        c=dpt[perm],
        cmap="viridis",
        vmin=0.0,
        vmax=0.95,
        s=1.4,
        marker="o",
        linewidths=0,
        alpha=0.55,
        rasterized=True,
    )
    ax_sc.set_xlim(-0.04, 1.04)
    ax_sc.set_ylim(-0.06, 1.50)
    ax_sc.set_xticks([0.0, 0.5, 1.0])
    ax_sc.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax_sc.set_xlabel("Pseudotime", fontsize=11.0, color="#111111", labelpad=4)
    ax_sc.set_ylabel("Normalized spatial coordinate", fontsize=10.5, color="#111111", labelpad=4)
    ax_sc.text(0.06, 0.92, f"$r$ = {r_raw:.3f}", transform=ax_sc.transAxes, fontsize=10.8, color="#111111", va="top")
    ax_sc.tick_params(labelsize=8.8, width=0.9, length=3.2)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)
    ax_sc.spines["left"].set_linewidth(1.0)
    ax_sc.spines["bottom"].set_linewidth(1.0)

    # Vertical Pseudotime colorbar
    ax_cb = fig.add_axes([0.925, 0.175, 0.015, 0.72])
    sm_cb = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    cb = fig.colorbar(sm_cb, cax=ax_cb)
    cb.set_ticks([])
    cb.set_label("Pseudotime", fontsize=10.5, color="#111111", labelpad=6)
    cb.outline.set_linewidth(1.0)

    out_png = out_dir / "figs8a.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)

    metrics = {
        "panel": "Supplemental Figure S8A",
        "n_slices": 7,
        "n_it_neurons": int(len(dpt)),
        "n_depth_genes": 500,
        "n_pcs_retained": int(res["n_pcs"]),
        "pearson_r_dpt_vs_depth": round(r_raw, 4),
        "spearman_rho_dpt_vs_depth": round(rho_raw, 4),
        "pearson_r_dpt_vs_d_p95": round(r_p95, 4),
        "pearson_r_dpt_vs_d_minmax": round(r_mm, 4),
        "anterior_sample": 1,
        "posterior_sample": 5,
    }
    write_metrics(out_dir, metrics)
    print(f"Wrote {out_png} and metrics.json (r={r_raw:.4f}, n={len(dpt)})")


if __name__ == "__main__":
    main()
