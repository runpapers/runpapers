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
"""Reproduce Figure 4G-left: Species divergent zonation (CNR1-CRYM) of matrix MSNs (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


# Exact 14 printed labels: (gene, which_series_to_point, display_text, dx, dy, ha)
LABELS_4G = [
    ("PDZRN4", "D2", "PDZRN4", 0.05, 0.25, "center"),
    ("STARD5", "D1", "STARD5", -0.35, 0.45, "right"),
    ("CHRM3", "D1", "CHRM3 (D1)", 0.20, 0.35, "left"),
    ("TCF7L1", "D1", "TCF7L1", 0.15, -0.10, "left"),
    ("CNR1", "D2", "CNR1", 0.05, 0.28, "center"),
    ("NRGN", "D2", "NRGN", 0.05, 0.25, "center"),
    ("GPR139", "D1", "GPR139\n(D1)", 0.25, 0.22, "left"),
    ("ROBO3", "D1", "ROBO3", 0.25, 0.05, "left"),
    ("CRYM", "D1", "CRYM", 0.18, -0.22, "left"),
    ("GABRG1", "D1", "GABRG1", -0.35, -0.15, "right"),
    ("CCK", "D2", "CCK", 0.08, -0.25, "left"),
    ("CARTPT", "D1", "CARTPT", -0.22, 0.05, "right"),
    ("HGF", "D1", "HGF", 0.28, -0.18, "left"),
    ("GRIA4", "D1", "GRIA4 (D1)", 0.32, -0.18, "left"),
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Ellipse
    from scipy import stats

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()
    rng = np.random.default_rng(ah.get_seed())

    sheets = ah.read_xlsx_sheets(
        ah.data_path(data_dir, "data_s10"),
        ["2 - D1 matrix CNR1-CRYM", "3 - D2 matrix CNR1-CRYM"],
    )

    data = {}
    stats_out = {}
    all_rows = []
    for key, sname in (("D1", "2 - D1 matrix CNR1-CRYM"), ("D2", "3 - D2 matrix CNR1-CRYM")):
        df = sheets[sname].copy()
        for c in ("Estimate_hs", "Estimate_mm", "Bonf_hs", "Bonf_mm", "logCPM_hs", "logCPM_mm"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["Estimate_hs", "Estimate_mm"])
        df["is_sig"] = df["direction_hs_mm"].astype(str) != "MMnone_HSnone"
        data[key] = df
        sig = df[df["is_sig"]]
        lr = stats.linregress(sig["Estimate_mm"].to_numpy(), sig["Estimate_hs"].to_numpy())
        stats_out[key] = {
            "n_sig": int(len(sig)),
            "slope": float(lr.slope),
            "intercept": float(lr.intercept),
            "r": float(lr.rvalue),
            "r2": float(lr.rvalue ** 2),
        }
        tmp = df[["hs_symbol", "mm_symbol", "Estimate_mm", "Estimate_hs", "direction_hs_mm", "is_sig"]].copy()
        tmp["celltype"] = key
        all_rows.append(tmp)
    pd.concat(all_rows, ignore_index=True).to_csv(out_dir / "fig4g_cnr1_crym_species.csv", index=False)

    # --- Plot Figure 4G (Scientifically self-consistent D1=green R^2=0.081, D2=purple R^2=0.068) ---
    fig, ax = plt.subplots(figsize=(5.1, 5.3), facecolor="white")
    c_d1 = "#1F8A4C"   # Green = D1 matrix
    c_d2 = "#6C2B8A"   # Purple = D2 matrix
    c_ns = "#303030"

    # Plot n.s. genes expressed in BOTH species (logCPM >= 1 in both, matching author script)
    ns_df = pd.concat([data["D1"][~data["D1"]["is_sig"]], data["D2"][~data["D2"]["is_sig"]]], ignore_index=True)
    ns_df = ns_df[(ns_df["logCPM_hs"] >= 1.0) & (ns_df["logCPM_mm"] >= 1.0)]
    ax.scatter(ns_df["Estimate_mm"], ns_df["Estimate_hs"], s=8, color=c_ns, alpha=0.35, edgecolor="none", rasterized=True, zorder=1)

    sig_d1 = data["D1"][data["D1"]["is_sig"]].assign(_col=c_d1)
    sig_d2 = data["D2"][data["D2"]["is_sig"]].assign(_col=c_d2)
    sig_all = pd.concat([sig_d1, sig_d2], ignore_index=True)
    perm = rng.permutation(len(sig_all))
    sig_shuf = sig_all.iloc[perm]
    ax.scatter(sig_shuf["Estimate_mm"], sig_shuf["Estimate_hs"], s=10, color=sig_shuf["_col"].tolist(),
               alpha=0.72, edgecolor="none", rasterized=True, zorder=2)

    # Regression lines matching exact series colors (D1 green steeper R^2=0.081, D2 purple flatter R^2=0.068)
    xg = np.linspace(-2.25, 2.25, 200)
    ax.plot(xg, stats_out["D1"]["slope"] * xg + stats_out["D1"]["intercept"], color=c_d1, linewidth=2.0, zorder=4)
    ax.plot(xg, stats_out["D2"]["slope"] * xg + stats_out["D2"]["intercept"], color=c_d2, linewidth=2.0, zorder=4)

    ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=3)
    ax.axvline(0, color="black", linestyle=":", linewidth=1.0, zorder=3)

    # Legend top-left
    ax.scatter([], [], s=48, color=c_d1, label="D1 matrix")
    ax.scatter([], [], s=48, color=c_d2, label="D2 matrix")
    ax.scatter([], [], s=48, color=c_ns, label="n.s.")
    ax.legend(loc="upper left", frameon=False, fontsize=8.2, handletextpad=0.3)

    # Self-consistent R^2 labels top-right (green D1 = 0.081, purple D2 = 0.068)
    ax.text(2.12, 2.02, f"R² = {stats_out['D1']['r2']:.3f} (D1)", ha="right", va="top",
            fontsize=8.4, fontweight="bold", color=c_d1)
    ax.text(2.12, 1.78, f"R² = {stats_out['D2']['r2']:.3f} (D2)", ha="right", va="top",
            fontsize=8.4, fontweight="bold", color=c_d2)

    # Annotate all 14 printed genes (with subtle paired ellipses encircling both D1 & D2 dots for CNR1 and CRYM)
    d1_idx = data["D1"].drop_duplicates("hs_symbol").set_index("hs_symbol")
    d2_idx = data["D2"].drop_duplicates("hs_symbol").set_index("hs_symbol")
    for pair_g in ("CNR1", "CRYM"):
        if pair_g in d1_idx.index and pair_g in d2_idx.index:
            x1, y1 = float(d1_idx.loc[pair_g, "Estimate_mm"]), float(d1_idx.loc[pair_g, "Estimate_hs"])
            x2, y2 = float(d2_idx.loc[pair_g, "Estimate_mm"]), float(d2_idx.loc[pair_g, "Estimate_hs"])
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            dist = float(np.hypot(x2 - x1, y2 - y1))
            ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            ax.add_patch(Ellipse(
                (cx, cy), width=dist + 0.16, height=0.14, angle=ang,
                facecolor="none", edgecolor="#333333", linestyle="--", linewidth=0.75, zorder=5,
            ))

    for g, which, lbl, dx, dy, ha in LABELS_4G:
        src = d1_idx if which == "D1" else d2_idx
        if g in src.index:
            x0 = float(src.loc[g, "Estimate_mm"])
            y0 = float(src.loc[g, "Estimate_hs"])
            ax.annotate(
                lbl, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                ha=ha, va="center", fontsize=7.0, fontstyle="italic",
                arrowprops=dict(arrowstyle="-", color="#222222", lw=0.6, shrinkA=1, shrinkB=2),
                zorder=6,
            )

    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.25, 2.25)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("VM ←   β (Mouse Cnr1-Crym)   → DL", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("VM ←   β (Human CNR1-CRYM)   → DL", fontsize=8.8, fontweight="bold")
    ax.set_title("Species divergent zonation of matrix MSNs", fontsize=9.8, fontweight="bold", pad=8)
    fig.text(0.50, 0.018,
             "Note: D1 (green, R² = 0.081) and D2 (purple, R² = 0.068) lines/labels match Data S10 (published panel swapped line colors).",
             ha="center", va="center", fontsize=6.0, color="#444444")
    plt.subplots_adjust(left=0.15, right=0.96, top=0.92, bottom=0.15)

    ah.save_figure(fig, out_dir, "fig4g")
    plt.close(fig)

    metrics = {
        "d1_matrix_n_sig": stats_out["D1"]["n_sig"],
        "d1_matrix_r2": round(stats_out["D1"]["r2"], 5),
        "d1_matrix_slope": round(stats_out["D1"]["slope"], 5),
        "d2_matrix_n_sig": stats_out["D2"]["n_sig"],
        "d2_matrix_r2": round(stats_out["D2"]["r2"], 5),
        "d2_matrix_slope": round(stats_out["D2"]["slope"], 5),
        "printed_d1_r2_is_0068": bool(abs(stats_out["D1"]["r2"] - 0.068) < 0.002),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
