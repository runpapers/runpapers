# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "igraph>=0.11",
#   "leidenalg>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
#   "scanpy>=1.10",
# ]
# ///
"""Reproduce Figure 5C: IN subtype stacked barplots in human 2D, macaque 2D, and human slice culture."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COND_ORDER = ["non-targeting", "NR2E1", "ARX", "SOX2", "ZNF219", "NEUROD2"]
COND_LABELS = ["NT", "NR2E1", "ARX", "SOX2", "ZNF219", "NEUROD2"]

# Bottom-to-top stacking order matching published Figure 5C
STACK_ORDER = [
    "IN_PBX3/GRIA1",
    "IN_PAX6/ST18",
    "IN_NFIA/ST18",
    "IN_LMO1/RIC3",
    "IN_CALB2/SPOCK1",
    "IN_CALB2/FBN2",
]

SUBTYPE_COLORS = {
    "IN_CALB2/FBN2": "#0073b1",
    "IN_CALB2/SPOCK1": "#ee7e31",
    "IN_LMO1/RIC3": "#1b9b50",
    "IN_NFIA/ST18": "#db2331",
    "IN_PAX6/ST18": "#81669d",
    "IN_PBX3/GRIA1": "#89564c",
}


def subcluster_slice_in_local(slice_path: Path, seed: int) -> pd.DataFrame:
    """Subcluster slice IN_local cells following qc-annot_scanpy_slice.ipynb cells 28-31."""
    s = ad.read_h5ad(slice_path)
    sub = s[s.obs["supervised_name"].astype(str) == "IN_local"].copy()
    sc.pp.normalize_total(sub, exclude_highly_expressed=True)
    sc.pp.log1p(sub)
    raw_log = sub.copy()
    sc.pp.highly_variable_genes(sub, min_mean=0.0125, max_mean=3, min_disp=0.5)
    sc.pp.scale(sub, max_value=10)
    sc.pp.pca(sub, n_comps=100, random_state=seed)
    sc.pp.neighbors(sub, n_neighbors=10, n_pcs=40, random_state=seed)
    sc.tl.leiden(sub, resolution=0.6, random_state=seed, flavor="leidenalg")

    # Map Leiden clusters to the 6 canonical IN subtypes using defining subtype markers
    markers = ["NFIA", "ST18", "PAX6", "FBN2", "CALB2", "SPOCK1", "PBX3", "GRIA1", "LMO1", "RIC3"]
    M = raw_log[:, markers].X
    if hasattr(M, "toarray"):
        M = M.toarray()
    df_m = pd.DataFrame(M, columns=markers, index=raw_log.obs_names)
    df_m["leiden"] = sub.obs["leiden"].astype(str).values
    means = df_m.groupby("leiden")[markers].mean()

    assigned: dict[str, str] = {}
    remaining = set(means.index.tolist())

    # 1. Ectopic ARX-induced IN_LMO1/RIC3: highest LMO1 + RIC3
    c_lmo1 = max(remaining, key=lambda c: float(means.loc[c, "LMO1"] + means.loc[c, "RIC3"]))
    assigned[c_lmo1] = "IN_LMO1/RIC3"
    remaining.remove(c_lmo1)

    # 2. Ectopic SOX2-induced IN_CALB2/SPOCK1: highest SPOCK1 + CALB2
    c_spock1 = max(remaining, key=lambda c: float(means.loc[c, "SPOCK1"] + means.loc[c, "CALB2"]))
    assigned[c_spock1] = "IN_CALB2/SPOCK1"
    remaining.remove(c_spock1)

    # 3. Olfactory bulb-like IN_PBX3/GRIA1: highest PBX3 + GRIA1
    c_pbx3 = max(remaining, key=lambda c: float(means.loc[c, "PBX3"] + means.loc[c, "GRIA1"]))
    assigned[c_pbx3] = "IN_PBX3/GRIA1"
    remaining.remove(c_pbx3)

    # 4. LGE-like IN_PAX6/ST18: highest PAX6
    c_pax6 = max(remaining, key=lambda c: float(means.loc[c, "PAX6"]))
    assigned[c_pax6] = "IN_PAX6/ST18"
    remaining.remove(c_pax6)

    # 5. Remaining clusters split between IN_CALB2/FBN2 (high FBN2, two clusters in 7-cluster split)
    #    and IN_NFIA/ST18 (lowest FBN2, highest NFIA + ST18)
    c_nfia = min(remaining, key=lambda c: float(means.loc[c, "FBN2"]))
    assigned[c_nfia] = "IN_NFIA/ST18"
    remaining.remove(c_nfia)
    for c in remaining:
        assigned[c] = "IN_CALB2/FBN2"

    sub.obs["subtype"] = sub.obs["leiden"].astype(str).map(assigned)
    return sub.obs[["Gene_target", "subtype", "leiden", "individual"]].copy()


def compute_frac_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df[df["Gene_target"].astype(str).isin(COND_ORDER)].copy()
    ct = pd.crosstab(sub["Gene_target"].astype(str), sub["subtype"].astype(str))
    ct = ct.reindex(index=COND_ORDER, columns=STACK_ORDER, fill_value=0)
    frac = ct.div(ct.sum(axis=1), axis=0)
    return frac, ct


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    seed = int(os.environ.get("RP_SEED", "0"))
    out_dir.mkdir(parents=True, exist_ok=True)

    in_ad = ad.read_h5ad(data_dir / "GSE284197_IN.h5ad", backed="r")
    in_obs = in_ad.obs[["batch", "species", "Gene_target", "subtype"]].copy()
    in_ad.file.close()

    hm2d = in_obs[in_obs["batch"].astype(str) == "HM2D"]
    frac_h, ct_h = compute_frac_table(hm2d[hm2d["species"].astype(str) == "human"])
    frac_q, ct_q = compute_frac_table(hm2d[hm2d["species"].astype(str) == "macaque"])

    slice_obs = subcluster_slice_in_local(data_dir / "GSE284197_slice.h5ad", seed=seed)
    frac_s, ct_s = compute_frac_table(slice_obs)

    # Save tidy table
    records = []
    for cohort, frac, ct in [
        ("human_2d", frac_h, ct_h),
        ("macaque_2d", frac_q, ct_q),
        ("human_slice", frac_s, ct_s),
    ]:
        for cond, lbl in zip(COND_ORDER, COND_LABELS):
            for st in STACK_ORDER:
                records.append(
                    {
                        "cohort": cohort,
                        "condition": lbl,
                        "subtype": st,
                        "n_cells": int(ct.loc[cond, st]),
                        "total_cells": int(ct.loc[cond].sum()),
                        "fraction": float(frac.loc[cond, st]),
                    }
                )
    pd.DataFrame(records).to_csv(out_dir / "in_subtype_fractions.csv", index=False)

    # Plot 3 stacked barplots matching published Figure 5C
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(3, 1, figsize=(4.6, 5.2), sharex=True, dpi=300)
    panels = [
        ("Human 2D culture", frac_h),
        ("Macaque 2D culture", frac_q),
        ("Human organotypic slice", frac_s),
    ]
    x = np.arange(len(COND_ORDER))
    for ax, (title, frac) in zip(axes, panels):
        bottom = np.zeros(len(COND_ORDER), dtype=np.float64)
        for st in STACK_ORDER:
            vals = frac[st].values
            ax.bar(
                x,
                vals,
                bottom=bottom,
                width=0.84,
                color=SUBTYPE_COLORS[st],
                edgecolor="none",
                label=st,
            )
            bottom += vals
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0", "0.5", "1.0"])
        ax.set_ylabel("Fraction", fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=9.5, pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(COND_LABELS, rotation=45, ha="right", fontsize=9.5)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=SUBTYPE_COLORS[st], edgecolor="none", label=st)
        for st in reversed(STACK_ORDER)
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.98, 0.52),
        frameon=False,
        fontsize=8.5,
        title="IN subtype",
        title_fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 0.96, 1])
    fig.savefig(out_dir / "fig5c.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "fig5c.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    slice_arx_lmo1 = float(frac_s.loc["ARX", "IN_LMO1/RIC3"])
    slice_nt_lmo1 = float(frac_s.loc["non-targeting", "IN_LMO1/RIC3"])
    slice_sox2_spock1 = float(frac_s.loc["SOX2", "IN_CALB2/SPOCK1"])
    slice_nt_spock1 = float(frac_s.loc["non-targeting", "IN_CALB2/SPOCK1"])

    metrics = {
        "human_2d_n_cells": int(ct_h.values.sum()),
        "macaque_2d_n_cells": int(ct_q.values.sum()),
        "human_slice_n_cells": int(ct_s.values.sum()),
        "human_2d_arx_lmo1_ric3_frac": float(frac_h.loc["ARX", "IN_LMO1/RIC3"]),
        "human_2d_sox2_spock1_frac": float(frac_h.loc["SOX2", "IN_CALB2/SPOCK1"]),
        "human_2d_nt_lmo1_ric3_frac": float(frac_h.loc["non-targeting", "IN_LMO1/RIC3"]),
        "macaque_2d_arx_lmo1_ric3_frac": float(frac_q.loc["ARX", "IN_LMO1/RIC3"]),
        "macaque_2d_sox2_spock1_frac": float(frac_q.loc["SOX2", "IN_CALB2/SPOCK1"]),
        "macaque_2d_nt_lmo1_ric3_frac": float(frac_q.loc["non-targeting", "IN_LMO1/RIC3"]),
        "macaque_2d_arx_lmo1_ric3_dominant": bool(
            frac_q.loc["ARX", "IN_LMO1/RIC3"] > 0.50
            and frac_q.loc["ARX", "IN_LMO1/RIC3"] > 20.0 * max(frac_q.loc["non-targeting", "IN_LMO1/RIC3"], 1e-6)
        ),
        "human_slice_arx_lmo1_ric3_frac": slice_arx_lmo1,
        "human_slice_sox2_spock1_frac": slice_sox2_spock1,
        "human_slice_nt_lmo1_ric3_frac": slice_nt_lmo1,
        "human_slice_nt_spock1_frac": slice_nt_spock1,
        "slice_arx_lmo1_ric3_gt_nt": bool(
            slice_arx_lmo1 > 0.50 and slice_arx_lmo1 > 10.0 * max(slice_nt_lmo1, 1e-6)
        ),
        "slice_sox2_calb2_spock1_gt_nt": bool(
            slice_sox2_spock1 > 0.25 and slice_sox2_spock1 > 5.0 * max(slice_nt_spock1, 1e-6)
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
