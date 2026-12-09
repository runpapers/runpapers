#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 7F(i) (Visium HD spatial maps of HOX gene score, NEFL, UCHL1, and PRNP in HD ROI2)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _track3a_utils import (
    ROI2_BOUNDS,
    compute_spatial_score,
    detect_roi2_msn_circles,
    get_env_paths,
    get_spatial_gene_log1p,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    render_roi2_panel,
    write_outputs,
)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    X_hd, obs_hd, var_hd = load_visium_hd_h5ad(data_dir / "GSM9848654_BG_13_008um.h5ad")
    obs_hd["MSN_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["MSN_gene_score"])
    obs_hd["HOX_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["HOX_gene_score"])

    derep_circles, reg_circles = detect_roi2_msn_circles(obs_hd)

    hox_log = np.log1p(obs_hd["HOX_gene_score"].to_numpy(dtype=np.float32))
    nefl = get_spatial_gene_log1p(X_hd, var_hd, "NEFL")
    uchl1 = get_spatial_gene_log1p(X_hd, var_hd, "UCHL1")
    prnp = get_spatial_gene_log1p(X_hd, var_hd, "PRNP")

    # Compute whole-slice de-repressed vs regular MSN enrichment for the 3 biomarkers
    m_msn = obs_hd["MSN_gene_score"].to_numpy() > 0.03
    m_dr = m_msn & (obs_hd["HOX_gene_score"].to_numpy() > 0.03)
    m_reg = m_msn & (~m_dr)

    x0, x1, y0, y1 = ROI2_BOUNDS
    m_roi = (obs_hd["x"] >= x0) & (obs_hd["x"] <= x1) & (obs_hd["y"] >= y0) & (obs_hd["y"] <= y1)
    roi_sub = obs_hd.loc[m_roi]
    peak_row = roi_sub.loc[roi_sub["HOX_gene_score"].idxmax()]
    roi2_hox_max = float(peak_row["HOX_gene_score"])
    peak_in_derep = (roi2_hox_max > 0.03) and any(
        np.hypot(float(peak_row["x"]) - cx, float(peak_row["y"]) - cy) <= 3.5
        for cx, cy, _ in derep_circles
    )

    stats_rows = []
    for nm, vec in [("HOX_gene_score", obs_hd["HOX_gene_score"].to_numpy()), ("NEFL", nefl), ("UCHL1", uchl1), ("PRNP", prnp)]:
        mdr = float(vec[m_dr].mean())
        mrg = float(vec[m_reg].mean())
        stats_rows.append({
            "feature": nm,
            "mean_derep_msn": mdr,
            "mean_other_msn": mrg,
            "diff": mdr - mrg,
            "roi2_max": float(vec[m_roi.to_numpy()].max()),
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "fig7fi_biomarker_stats.csv", index=False)

    # Render 2x2 grid matching fig7fi-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(6.4, 6.0), dpi=300, facecolor="white")
    fig.suptitle("(i) De-repressed MSN markers by spatial", fontsize=11.0, fontweight="bold", y=0.975)

    ax_cb = fig.add_axes([0.07, 0.34, 0.038, 0.28])
    gs = fig.add_gridspec(2, 2, wspace=0.07, hspace=0.18, left=0.18, right=0.96, top=0.90, bottom=0.04)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    render_roi2_panel(ax1, obs_hd, hox_log, derep_circles, reg_circles, vmin=0.0, vmax=0.14,
                      title="HOX gene score", title_italic=False, show_scale_label=True)
    im_ref = render_roi2_panel(ax2, obs_hd, nefl, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                               title="NEFL", title_italic=True, show_scale_label=False)
    render_roi2_panel(ax3, obs_hd, uchl1, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                      title="UCHL1", title_italic=True, show_scale_label=False)
    render_roi2_panel(ax4, obs_hd, prnp, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                      title="PRNP", title_italic=True, show_scale_label=False)

    cb = fig.colorbar(im_ref, cax=ax_cb)
    cb.set_ticks([0, 1, 2, 3])
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.tick_params(labelsize=8.5, pad=2)
    fig.text(0.088, 0.645, "log\nexp.", ha="center", va="bottom", fontsize=9.0)

    fig.savefig(out_dir / "fig7fi.png", dpi=300)
    fig.savefig(out_dir / "fig7fi.pdf", dpi=300)
    plt.close(fig)

    all_enriched = all(
        float(stats_df.loc[stats_df["feature"] == g, "diff"].iloc[0]) > 0.0
        for g in ("NEFL", "UCHL1", "PRNP")
    )
    metrics = {
        "n_roi2_derep_clusters": int(len(derep_circles)),
        "n_roi2_reg_msn_clusters": int(len(reg_circles)),
        "roi2_hox_max": round(roi2_hox_max, 4),
        "roi2_hox_peak_in_derep_circles": bool(peak_in_derep),
        "nefl_derep_mean": round(float(nefl[m_dr].mean()), 4),
        "uchl1_derep_mean": round(float(uchl1[m_dr].mean()), 4),
        "prnp_derep_mean": round(float(prnp[m_dr].mean()), 4),
        "all_3_biomarkers_enriched_in_derep": bool(all_enriched),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7fi",
        panel="Figure 7F(i)",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_track3a_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7fi.png", "fig7fi.pdf"],
    )


if __name__ == "__main__":
    main()
