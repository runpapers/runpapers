# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "rdata>=0.11",
#   "scipy>=1.12",
#   "statsmodels>=0.14",
#   "zstandard>=0.22",
#   "lz4>=4.3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Figure 5M-N: SPN-Astrocyte signaling pathway families and Ephrin/Semaphorin deltas."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _human_utils import get_data_dir, get_out_dir, save_metrics, setup_pub_style
from _lr_core import run_spatial_lr_pipeline

Z1_COLOR = "#e9776d"
Z4_COLOR = "#2bb3c4"

# Exact pathway-family regex table from MacoskoLab/striatalzones Fig_MN_families_ephsema_851x559.R
FAMILY_RULES: list[tuple[str, str]] = [
    (r"WNT", "Wnt"),
    (r"NOTCH|JAG|DLL", "Notch"),
    (r"HH|SHH|IHH|DHH", "Hedgehog"),
    (r"FGF", "FGF"),
    (r"EGF|TGFA|AREG|HBEGF|ERBB", "EGF"),
    (r"PDGF", "PDGF"),
    (r"IGF|INS", "IGF/Insulin"),
    (r"VEGF|PGF", "VEGF"),
    (r"BMP|GDF", "BMP"),
    (r"TGF", "TGF-beta"),
    (r"NRG", "Neuregulins"),
    (r"HGF|MET", "HGF"),
    (r"PTN|MDK", "PTN"),
    (r"SEMA", "Semaphorins"),
    (r"EPH|EFN", "Ephrins"),
    (r"SLIT|ROBO|SLITRK", "Slit/Robo"),
    (r"CNTN", "Contactins"),
    (r"NTN|Netrin|UNC5|DCC|FLRT", "Netrin/UNC5"),
    (r"ADGR|C1QL|LPHN", "aGPCRs"),
    (r"PTPR|LAR", "PTP Phosphatases"),
    (r"NECTIN|PVR|NECL", "Nectins"),
    (r"CADM", "SynCAM"),
    (r"JAM|F11R", "JAM"),
    (r"NCAM|L1CAM|NFASC", "CAMs (NCAM/L1)"),
    (r"CDH|PCDH", "Cadherins"),
    (r"LAM|COL|FN1|THBS|TNC|SPP1|ITG", "ECM & Integrins"),
    (r"MIF|ACKR", "MIF"),
    (r"APP|CD47|SIRP", "APP/CD47"),
    (r"GAS|PROS", "GAS6/PROS1"),
    (r"MHC|HLA", "MHC"),
]


def assign_family(pathway: str) -> str:
    if not isinstance(pathway, str) or not pathway:
        return "Unknown"
    for pat, fam in FAMILY_RULES:
        if re.search(pat, pathway):
            return fam
    return f"Other:{pathway}"


def plot_family_panel(
    ax: plt.Axes,
    vf: pd.DataFrame,
    snd: str,
    rcv: str,
    title: str,
    drop_z4: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    d = vf[(vf["Sender"] == snd) & (vf["Receiver"] == rcv)].copy()
    d["Family"] = d["Pathway"].map(assign_family)
    d = d[~d["Family"].str.startswith(("Other:", "Unknown"))]
    d["Bias"] = np.where(d["Mean_Delta"] > 0.0, "Zone 1", "Zone 4")

    cnt = (
        d.groupby("Family")["Bias"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["Zone 1", "Zone 4"], fill_value=0)
        .reset_index()
    )
    z1_fams = (
        cnt[cnt["Zone 1"] > cnt["Zone 4"]]
        .sort_values(["Zone 1", "Family"], ascending=[False, True])["Family"]
        .head(4)
        .tolist()
    )
    drop_set = drop_z4 or set()
    z4_fams = (
        cnt[(cnt["Zone 4"] > cnt["Zone 1"]) & (~cnt["Family"].isin(drop_set))]
        .sort_values(["Zone 4", "Family"], ascending=[False, True])["Family"]
        .head(4)
        .tolist()
    )
    sel = cnt[cnt["Family"].isin(set(z1_fams) | set(z4_fams))].copy()
    sel["SM"] = np.where(sel["Zone 1"] >= sel["Zone 4"], sel["Zone 1"], -sel["Zone 4"])
    # Ascending SM and ascending alphabetical tie-break places Semaphorins above BMP and JAM above Ephrins
    sel = sel.sort_values(["SM", "Family"], ascending=[True, True]).reset_index(drop=True)

    y = np.arange(len(sel))
    ax.barh(y, sel["Zone 1"], height=0.66, color=Z1_COLOR, edgecolor="white", linewidth=0.3)
    ax.barh(y, -sel["Zone 4"], height=0.66, color=Z4_COLOR, edgecolor="white", linewidth=0.3)
    ax.axvline(0.0, color="#222222", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(sel["Family"].tolist(), fontsize=9.5)
    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xlabel("Interaction Count", fontsize=9.5)
    lo_x = -max(5, int(np.ceil(sel["Zone 4"].max() / 5.0) * 5))
    hi_x = max(5, int(np.ceil(sel["Zone 1"].max() / 5.0) * 5))
    ticks = np.arange(lo_x, hi_x + 1, 5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(abs(int(t))) for t in ticks], fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return {
        row["Family"]: {"Z1": int(row["Zone 1"]), "Z4": int(row["Zone 4"])}
        for _, row in sel.iterrows()
    }


def plot_ephsema_panel(
    ax: plt.Axes,
    vf: pd.DataFrame,
    raw_df: pd.DataFrame,
    snd: str,
    rcv: str,
    title: str,
    seed: int = 42,
) -> list[dict]:
    ve = vf[
        (vf["Sender"] == snd)
        & (vf["Receiver"] == rcv)
        & (vf["Pathway"].str.contains("EPH|SEMA", na=False))
    ]
    rob_set = set(ve["Interaction"].tolist())
    d = raw_df[
        (raw_df["Sender"] == snd)
        & (raw_df["Receiver"] == rcv)
        & (raw_df["Interaction"].isin(rob_set))
    ].dropna(subset=["Delta_ZA_ZB"]).copy()

    bars = d.groupby("Interaction", as_index=False)["Delta_ZA_ZB"].mean().rename(columns={"Delta_ZA_ZB": "mean"})
    bars["fm"] = np.where(bars["Interaction"].str.startswith("SEMA"), "sema", "ephrin")
    bars["abs_mean"] = bars["mean"].abs()
    bars = bars.sort_values("abs_mean", ascending=False)
    keep_rows = pd.concat(
        [
            bars[bars["fm"] == "ephrin"].head(3),
            bars[bars["fm"] == "sema"].head(3),
        ],
        ignore_index=True,
    )
    keep_rows = keep_rows.sort_values("mean", ascending=True).reset_index(drop=True)
    order = keep_rows["Interaction"].tolist()

    y = np.arange(len(order))
    colors = [Z1_COLOR if v > 0 else Z4_COLOR for v in keep_rows["mean"]]
    ax.barh(y, keep_rows["mean"], height=0.66, color=colors, alpha=0.92, edgecolor="none")

    rng = np.random.default_rng(seed)
    for yi, inter_name in enumerate(order):
        pts = d.loc[d["Interaction"] == inter_name, "Delta_ZA_ZB"].to_numpy(dtype=np.float64)
        jitter = rng.uniform(-0.18, 0.18, size=len(pts))
        ax.scatter(pts, yi + jitter, s=11, color="#111111", alpha=0.72, edgecolors="none", zorder=4)

    ax.axvline(0.0, color="#222222", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=8.8)
    ax.set_title(title, fontsize=10.5, pad=6)
    ax.set_xlabel("Enrichment (Delta Z1–Z4)", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return [
        {"interaction": row["Interaction"], "mean_delta": round(float(row["mean"]), 4)}
        for _, row in keep_rows.iterrows()
    ]


def main() -> None:
    setup_pub_style()
    data_dir = get_data_dir()
    out_dir = get_out_dir("fig5mn")

    validated, _, raw_df = run_spatial_lr_pipeline(
        data_dir, radius_um=200.0, trim=0.10, n_shuffles=200, shuffle_seed=42, include_wm=True
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.11, wspace=0.52, hspace=0.40)

    fam_ma = plot_family_panel(
        axes[0, 0], validated, "MSN", "Astrocyte",
        "SPN to Astrocyte Interaction Pathways", drop_z4={"Netrin/UNC5"},
    )
    fam_am = plot_family_panel(
        axes[1, 0], validated, "Astrocyte", "MSN",
        "Astrocyte to SPN Interaction Pathways",
    )
    eph_ma = plot_ephsema_panel(
        axes[0, 1], validated, raw_df, "MSN", "Astrocyte",
        "SPN to Astrocyte Ephrin/Semaphorin Signaling", seed=42,
    )
    eph_am = plot_ephsema_panel(
        axes[1, 1], validated, raw_df, "Astrocyte", "MSN",
        "Astrocyte to SPN Ephrin/Semaphorin Signaling", seed=43,
    )

    fig.text(0.03, 0.965, "M", fontsize=16, fontweight="bold", va="top")
    fig.text(0.50, 0.965, "N", fontsize=16, fontweight="bold", va="top")

    leg_handles = [
        mpatches.Patch(color=Z1_COLOR, label="Zone 1"),
        mpatches.Patch(color=Z4_COLOR, label="Zone 4"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncol=2,
        frameon=False,
        fontsize=10,
        handlelength=1.1,
    )

    fig.savefig(out_dir / "fig5mn.png", dpi=220, facecolor="white")
    plt.close(fig)

    ma_names = [x["interaction"] for x in eph_ma]
    am_names = [x["interaction"] for x in eph_am]
    ma_map = {x["interaction"]: x["mean_delta"] for x in eph_ma}
    am_map = {x["interaction"]: x["mean_delta"] for x in eph_am}

    metrics = {
        "n_msn_to_astro_robust": int(((validated["Sender"] == "MSN") & (validated["Receiver"] == "Astrocyte")).sum()),
        "n_astro_to_msn_robust": int(((validated["Sender"] == "Astrocyte") & (validated["Receiver"] == "MSN")).sum()),
        "msn_to_astro_families": fam_ma,
        "astro_to_msn_families": fam_am,
        "msn_to_astro_top_ephsema": eph_ma,
        "astro_to_msn_top_ephsema": eph_am,
        "msn_to_astro_wnt_z1_gt_z4": bool("Wnt" in fam_ma and fam_ma["Wnt"]["Z1"] > fam_ma["Wnt"]["Z4"]),
        "astro_to_msn_sema_z4_dominant": bool("Semaphorins" in fam_am and fam_am["Semaphorins"]["Z4"] >= 15 and fam_am["Semaphorins"]["Z1"] == 0),
        "efna5_epha4_msn_astro_z1_delta": ma_map.get("EFNA5_EPHA4", 0.0),
        "efna5_epha5_astro_msn_z1_delta": am_map.get("EFNA5_EPHA5", 0.0),
        "efna5_epha7_astro_msn_z4_delta": am_map.get("EFNA5_EPHA7", 0.0),
        "top6_msn_astro_match": bool(set(["EFNA5_EPHA4", "EFNB2_EPHB1", "EFNB2_EPHA4", "SEMA6A_PLXNA2"]).issubset(set(ma_names))),
        "top6_astro_msn_match": bool(set(["EFNA5_EPHA5", "EFNA5_EPHA3", "EFNA5_EPHA7", "SEMA3A_NRP1_PLXNA4", "SEMA3A_NRP1_PLXNA2", "SEMA6A_PLXNA2"]).issubset(set(am_names))),
    }
    save_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
