#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
# ]
# ///
"""Reproduce Figure 1C: UMAP of human non-MSN striatal neurons (~23,500 nuclei) and unified 31-subtype legend."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5

# Exact 31 fine-subtype RGB hex codes sampled from published Figure 1C legend
MSN_LEGEND_COLORS: dict[str, str] = {
    "D1 matrix": "#126F39",
    "D1 striosome": "#59B36A",
    "D1 outlier": "#E50048",
    "D1-TAFA1": "#30461F",
    "D2 matrix": "#A0509A",
    "D2 striosome": "#D9A0C8",
    "D2 outlier": "#BD4693",
    "D2-TAFA1": "#643167",
    "CHST9": "#E35556",
    "HTR4": "#A91411",
}

OTHER_SUBTYPE_COLORS: dict[str, str] = {
    # Interneurons (12 fine subtypes)
    "PTHLH-PPP1R1C": "#DC9354",
    "PTHLH-NR5A2": "#EC6300",
    "PTHLH-SST/GRIK3": "#D7A200",
    "SST/NPY-LINC00348": "#B13F90",
    "SST/NPY-HTR2C": "#D9A1C9",
    "SST/NPY-TRPC6": "#7E1F74",
    "TAC3-SLC22A3": "#CB1B60",
    "TAC3-LINC00457": "#E17C7E",
    "D1/3 granular-VIP": "#706F20",
    "D1/3 granular-HGF": "#D9D600",
    "CHAT-DRD2": "#509DD6",
    "CHAT-PTH2R": "#B9D5E4",
    # Striatal-associated (9 fine subtypes)
    "CHAT-NGFR": "#292667",
    "Inh-CYP26B1": "#663D29",
    "Inh-GBX1/SHH/SOX6": "#8C6A3F",
    "Inh-GBX1/SHH/GPC3": "#91430F",
    "Inh-CCK": "#E3C0B2",
    "Inh-NPY/PLEKHH2": "#6F6EB1",
    "Inh-TRDN": "#E99BBC",
    "Exc-SLC17A6/TCF7L2": "#2B4C5D",
    "Exc-SLC17A7/FAT2": "#1B8866",
}


def _get_env() -> tuple[Path, Path, int]:
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, out_dir, seed


def _draw_umap_arrows(ax: plt.Axes) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = (x1 - x0) * 0.13
    dy = (y1 - y0) * 0.14
    ox = x0 + (x1 - x0) * 0.045
    oy = y0 + (y1 - y0) * 0.055
    ax.annotate(
        "",
        xy=(ox + dx, oy),
        xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(ox, oy + dy),
        xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=10),
    )
    ax.text(ox + dx * 0.48, oy - (y1 - y0) * 0.015, "UMAP1", ha="center", va="top", fontsize=9.2)
    ax.text(
        ox - (x1 - x0) * 0.015,
        oy + dy * 0.50,
        "UMAP2",
        ha="right",
        va="center",
        rotation=90,
        fontsize=9.2,
    )


def _draw_kde_dashed_contour(
    ax: plt.Axes,
    pts: np.ndarray,
    *,
    mass_frac: float = 0.94,
    sigma: float = 3.2,
    lw: float = 2.4,
    dashes: tuple[float, float] = (3.0, 2.5),
) -> None:
    """Draw a smooth organic dashed iso-density contour enclosing ~mass_frac of pts."""
    x, y = pts[:, 0], pts[:, 1]
    pad_x = max(1.5, 0.28 * (np.percentile(x, 98) - np.percentile(x, 2)))
    pad_y = max(1.5, 0.28 * (np.percentile(y, 98) - np.percentile(y, 2)))
    xmin, xmax = float(np.percentile(x, 1) - pad_x), float(np.percentile(x, 99) + pad_x)
    ymin, ymax = float(np.percentile(y, 1) - pad_y), float(np.percentile(y, 99) + pad_y)
    nx, ny = 120, 120
    H, xe, ye = np.histogram2d(x, y, bins=[nx, ny], range=[[xmin, xmax], [ymin, ymax]])
    Z = gaussian_filter(H.T, sigma=sigma)
    flat = np.sort(Z.ravel())[::-1]
    csum = np.cumsum(flat) / max(flat.sum(), 1e-12)
    thr = float(flat[np.searchsorted(csum, mass_frac)])
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    ax.contour(xc, yc, Z, levels=[thr], colors=["#111111"], linewidths=lw, linestyles=[(0, dashes)], zorder=6)


def _draw_unified_legend(ax_leg: plt.Axes) -> None:
    """Draw the three rounded dashed legend boxes covering all 31 fine neuronal subclusters."""
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.axis("off")

    def add_box(y0: float, y1: float, title: str) -> None:
        rect = FancyBboxPatch(
            (0.03, y0),
            0.94,
            y1 - y0,
            boxstyle="round,pad=0.012,rounding_size=0.045",
            facecolor="none",
            edgecolor="#222222",
            linewidth=0.9,
            linestyle=(0, (3.2, 2.2)),
        )
        ax_leg.add_patch(rect)
        ax_leg.text(0.50, y1 + 0.018, title, ha="center", va="bottom", fontsize=10.8, fontweight="bold", color="#111111")

    def dot_label(x: float, y: float, color: str, text: str, fs: float = 9.2) -> None:
        ax_leg.scatter([x], [y], s=88, color=color, edgecolors="none", zorder=4)
        ax_leg.text(x + 0.045, y, text, ha="left", va="center", fontsize=fs, color="#111111")

    # --- Box 1: MSNs (10 swatches) ---
    add_box(0.715, 0.955, "MSNs:")
    msn_left = [
        ("D1 matrix", MSN_LEGEND_COLORS["D1 matrix"]),
        ("D1 striosome", MSN_LEGEND_COLORS["D1 striosome"]),
        ("D1 outlier", MSN_LEGEND_COLORS["D1 outlier"]),
        (r"D1-$\it{TAFA1}$", MSN_LEGEND_COLORS["D1-TAFA1"]),
    ]
    msn_right = [
        ("D2 matrix", MSN_LEGEND_COLORS["D2 matrix"]),
        ("D2 striosome", MSN_LEGEND_COLORS["D2 striosome"]),
        ("D2 outlier", MSN_LEGEND_COLORS["D2 outlier"]),
        (r"D2-$\it{TAFA1}$", MSN_LEGEND_COLORS["D2-TAFA1"]),
    ]
    ys_msn = [0.928, 0.892, 0.856, 0.820]
    for y, (lbl, col) in zip(ys_msn, msn_left):
        dot_label(0.09, y, col, lbl, fs=9.4)
    for y, (lbl, col) in zip(ys_msn, msn_right):
        dot_label(0.53, y, col, lbl, fs=9.4)
    # D1 interface bracket to CHST9 & HTR4
    ax_leg.text(0.45, 0.761, "D1 interface", ha="right", va="center", fontsize=9.4, color="#111111")
    ax_leg.plot([0.465, 0.498], [0.761, 0.781], color="#111111", lw=1.0)
    ax_leg.plot([0.465, 0.498], [0.761, 0.741], color="#111111", lw=1.0)
    dot_label(0.53, 0.781, MSN_LEGEND_COLORS["CHST9"], r"$\it{CHST9}$", fs=9.4)
    dot_label(0.53, 0.741, MSN_LEGEND_COLORS["HTR4"], r"$\it{HTR4}$", fs=9.4)

    # --- Box 2: Interneurons (12 swatches) ---
    add_box(0.320, 0.655, "Interneurons:")
    # Left column: PTHLH Int & SST/NPY Int
    ax_leg.text(0.06, 0.625, "PTHLH Int", ha="left", va="center", fontsize=9.4, color="#111111")
    for y, lbl, key in [
        (0.592, r"$\it{PPP1R1C}$", "PTHLH-PPP1R1C"),
        (0.562, r"$\it{NR5A2}$", "PTHLH-NR5A2"),
        (0.532, r"$\it{SST/GRIK3}$", "PTHLH-SST/GRIK3"),
    ]:
        dot_label(0.10, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=9.1)

    ax_leg.text(0.06, 0.474, "SST/NPY Int", ha="left", va="center", fontsize=9.4, color="#111111")
    for y, lbl, key in [
        (0.442, r"$\it{LINC00348}$", "SST/NPY-LINC00348"),
        (0.412, r"$\it{HTR2C}$", "SST/NPY-HTR2C"),
        (0.382, r"$\it{TRPC6}$", "SST/NPY-TRPC6"),
    ]:
        dot_label(0.10, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=9.1)

    # Right column: TAC3 Int, D1/3 granular Int, CHAT Int
    ax_leg.text(0.51, 0.625, "TAC3 Int", ha="left", va="center", fontsize=9.4, color="#111111")
    for y, lbl, key in [
        (0.592, r"$\it{SLC22A3}$", "TAC3-SLC22A3"),
        (0.562, r"$\it{LINC00457}$", "TAC3-LINC00457"),
    ]:
        dot_label(0.55, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=9.1)

    ax_leg.text(0.51, 0.510, "D1/3 granular Int", ha="left", va="center", fontsize=9.4, color="#111111")
    for y, lbl, key in [
        (0.478, r"$\it{VIP}$", "D1/3 granular-VIP"),
        (0.448, r"$\it{HGF}$", "D1/3 granular-HGF"),
    ]:
        dot_label(0.55, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=9.1)

    ax_leg.text(0.51, 0.398, "CHAT Int", ha="left", va="center", fontsize=9.4, color="#111111")
    for y, lbl, key in [
        (0.368, r"$\it{DRD2}$", "CHAT-DRD2"),
        (0.338, r"$\it{PTH2R}$", "CHAT-PTH2R"),
    ]:
        dot_label(0.55, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=9.1)

    # --- Box 3: Striatal-associated (9 swatches) ---
    add_box(0.015, 0.248, "Striatal-associated:")
    sa_left = [
        (0.223, r"CHAT-$\it{NGFR}$", "CHAT-NGFR"),
        (0.186, r"Inh-$\it{CYP26B1}$", "Inh-CYP26B1"),
        (0.138, "Inh-$\\it{GBX1}$/\n$\\it{SHH/SOX6}$", "Inh-GBX1/SHH/SOX6"),
        (0.082, "Inh-$\\it{GBX1}$/\n$\\it{SHH/GPC3}$", "Inh-GBX1/SHH/GPC3"),
        (0.036, r"Inh-$\it{CCK}$", "Inh-CCK"),
    ]
    sa_right = [
        (0.214, "Inh-$\\it{NPY}$/\n$\\it{PLEKHH2}$", "Inh-NPY/PLEKHH2"),
        (0.165, r"Inh-$\it{TRDN}$", "Inh-TRDN"),
        (0.114, "Exc-$\\it{SLC17A6}$/\n$\\it{TCF7L2}$", "Exc-SLC17A6/TCF7L2"),
        (0.052, "Exc-$\\it{SLC17A7}$/\n$\\it{FAT2}$", "Exc-SLC17A7/FAT2"),
    ]
    for y, lbl, key in sa_left:
        dot_label(0.075, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=8.8)
    for y, lbl, key in sa_right:
        dot_label(0.515, y, OTHER_SUBTYPE_COLORS[key], lbl, fs=8.8)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = _get_env()
    rng = np.random.default_rng(seed)

    rds_path = data_dir / "Atlas_otherneurons.rds"
    obj = load_seurat_v5(rds_path, layers=(), load_umap=True, load_meta=True)
    meta: pd.DataFrame = obj["meta"]
    umap = np.asarray(obj["umap"], dtype=np.float64)
    n_cells = len(meta)

    subtypes = meta["Subtype"].astype(str).to_numpy()
    celltypes = meta["Celltype"].astype(str).to_numpy()
    classes = meta["Class"].astype(str).to_numpy()

    colors = np.array([OTHER_SUBTYPE_COLORS[s] for s in subtypes], dtype=object)

    # Export subtype summary CSV
    ct_counts = meta["Celltype"].astype(str).value_counts().to_dict()
    st_counts = meta["Subtype"].astype(str).value_counts().to_dict()
    cls_counts = meta["Class"].astype(str).value_counts().to_dict()

    sub_rows = []
    for st in OTHER_SUBTYPE_COLORS:
        m = subtypes == st
        xm, ym = float(np.median(umap[m, 0])), float(np.median(umap[m, 1]))
        sub_rows.append(
            {
                "Subtype": st,
                "Celltype": str(meta.loc[m, "Celltype"].iloc[0]),
                "Class": str(meta.loc[m, "Class"].iloc[0]),
                "n_nuclei": int(m.sum()),
                "umap1_median": round(xm, 4),
                "umap2_median": round(ym, 4),
            }
        )
    pd.DataFrame(sub_rows).to_csv(out_dir / "fig1c_otherneurons_summary.csv", index=False)

    # Render Figure 1C matching published aspect ratio (1067 x 680 -> 11.2 x 7.1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "none"})
    fig = plt.figure(figsize=(11.2, 7.1))
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.03, 0.03, 0.61, 0.89])
    ax_leg = fig.add_axes([0.645, 0.02, 0.345, 0.94])
    ax.set_facecolor("white")

    perm = rng.permutation(n_cells)
    ax.scatter(
        umap[perm, 0],
        umap[perm, 1],
        c=colors[perm],
        s=2.6,
        alpha=1.0,
        linewidths=0,
        rasterized=True,
    )

    # Bold black dashed circular contour around Inh-CCK (2,408 nuclei)
    cck_pts = umap[celltypes == "Inh-CCK"]
    _draw_kde_dashed_contour(ax, cck_pts, mass_frac=0.92, sigma=7.5, lw=2.3, dashes=(2.8, 2.2))

    ax.set_xlim(-6.8, 22.8)
    ax.set_ylim(-6.8, 17.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Compute exact cluster medians for precise pointer targets
    def med_st(name: str) -> tuple[float, float]:
        m = subtypes == name
        return float(np.median(umap[m, 0])), float(np.median(umap[m, 1]))

    def med_ct(name: str) -> tuple[float, float]:
        m = celltypes == name
        return float(np.median(umap[m, 0])), float(np.median(umap[m, 1]))

    # Exact 14 cluster labels matching published Figure 1C
    annotations = [
        ("PTHLH Int", (0.7, 12.6), (-1.4, 15.2), "center", "bottom"),
        ("NPY/SST Int", (10.7, 15.2), (13.8, 14.7), "left", "center"),
        ("D1/3\ngranular Int", (16.8, 10.6), (14.4, 10.6), "right", "center"),
        ("Exc-$\\it{SLC17A7}$/\n$\\it{FAT2}$", med_ct("Exc-SLC17A7/FAT2"), (-5.5, 2.2), "left", "top"),
        (r"CHAT-$\it{NGFR}$", med_ct("CHAT-NGFR"), (1.2, 6.2), "center", "bottom"),
        (r"Inh-$\it{TRDN}$", med_ct("Inh-TRDN"), (6.7, 7.6), "center", "bottom"),
        ("Exc-$\\it{SLC17A6}$/\n$\\it{TCF7L2}$", med_ct("Exc-SLC17A6/TCF7L2"), (12.6, 7.0), "center", "bottom"),
        ("Inh-$\\it{GBX1}$/\n$\\it{SHH/GPC3}$", med_st("Inh-GBX1/SHH/GPC3"), (9.7, 3.6), "right", "center"),
        ("Inh-$\\it{GBX1}$/\n$\\it{SHH/SOX6}$", med_st("Inh-GBX1/SHH/SOX6"), (10.0, 1.3), "right", "top"),
        ("Inh-$\\it{NPY}$/\n$\\it{PLEKHH2}$", med_ct("Inh-NPY/PLEKHH2"), (20.1, 0.3), "center", "top"),
        (r"Inh-$\it{CYP26B1}$", med_ct("Inh-CYP26B1"), (16.1, -1.5), "right", "center"),
        ("TAC3 Int", (2.6, -2.8), (-1.2, -3.5), "right", "center"),
        ("CHAT Int", (10.8, -5.0), (13.8, -4.6), "left", "center"),
    ]
    for txt, xy, xytext, ha, va in annotations:
        ax.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=10.0,
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#111111", lw=1.05, shrinkA=2, shrinkB=0),
            zorder=8,
        )

    # Inh-CCK label placed directly inside the dashed ring
    cck_x, cck_y = med_ct("Inh-CCK")
    ax.text(cck_x, cck_y, r"Inh-$\it{CCK}$", ha="center", va="center", fontsize=10.2, color="#111111", zorder=9)

    _draw_umap_arrows(ax)
    fig.text(0.018, 0.952, "C", fontsize=19.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(
        0.062,
        0.950,
        "UMAP of other neuronal subtypes (~23,500 nuclei)",
        fontsize=13.8,
        fontweight="normal",
        ha="left",
        va="center",
        color="#111111",
    )

    _draw_unified_legend(ax_leg)

    fig.savefig(out_dir / "fig1c.png", dpi=300)
    fig.savefig(out_dir / "fig1c.pdf")
    plt.close(fig)

    metrics = {
        "n_otherneurons_nuclei": int(n_cells),
        "n_striatal_interneurons": int(cls_counts["Neuron (Striatal interneuron)"]),
        "n_striatal_associated_neurons": int(cls_counts["Neuron (Striatal-Associated)"]),
        "n_celltypes": int(meta["Celltype"].nunique()),
        "n_subtypes": int(meta["Subtype"].nunique()),
        "n_legend_subclusters": 31,
        "n_donors": int(meta["donor_id"].nunique()),
        "n_libraries": int(meta["Sample"].nunique()),
        "n_tac3_int": int(ct_counts["TAC3 interneuron"]),
        "n_pthlh_int": int(ct_counts["PTHLH interneuron"]),
        "n_d13_granular_int": int(ct_counts["D1/3 granular interneuron"]),
        "n_sst_npy_int": int(ct_counts["SST/NPY interneuron"]),
        "n_chat_int": int(ct_counts["CHAT interneuron"]),
        "n_inh_cck": int(ct_counts["Inh-CCK"]),
        "n_inh_gbx1_shh": int(ct_counts["Inh-GBX1/SHH"]),
        "n_inh_gbx1_shh_sox6": int(st_counts["Inh-GBX1/SHH/SOX6"]),
        "n_inh_gbx1_shh_gpc3": int(st_counts["Inh-GBX1/SHH/GPC3"]),
        "n_inh_trdn": int(ct_counts["Inh-TRDN"]),
        "n_inh_npy_plekhh2": int(ct_counts["Inh-NPY/PLEKHH2"]),
        "n_inh_cyp26b1": int(ct_counts["Inh-CYP26B1"]),
        "n_chat_ngfr": int(ct_counts["CHAT-NGFR"]),
        "n_exc_slc17a7_fat2": int(ct_counts["Exc-SLC17A7/FAT2"]),
        "n_exc_slc17a6_tcf7l2": int(ct_counts["Exc-SLC17A6/TCF7L2"]),
        "n_chat_drd2": int(st_counts["CHAT-DRD2"]),
        "n_chat_pth2r": int(st_counts["CHAT-PTH2R"]),
        "n_d13_granular_vip": int(st_counts["D1/3 granular-VIP"]),
        "n_d13_granular_hgf": int(st_counts["D1/3 granular-HGF"]),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"fig1c done in {metrics['runtime_seconds']}s | n={n_cells:,}")


if __name__ == "__main__":
    main()
