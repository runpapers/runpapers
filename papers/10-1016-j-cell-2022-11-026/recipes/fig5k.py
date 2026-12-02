# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Figure 5K: Cell-type proportion stacked bars at 4 and 8 weeks of RFX4-DS-iNP differentiation."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_ORDER = [
    ("0", "4 week S1"),
    ("1", "4 week S2"),
    ("2", "8 week S1"),
    ("3", "8 week S2"),
]

RG_CLUSTERS = {"13", "2", "7", "12", "8", "16"}
MNG_CLUSTERS = {"9"}


def main() -> None:
    gz_path = DATA_DIR / "GSE216457_191108_TFv2d56.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d56.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        batch = adata.obs["batch"].astype(str).to_numpy()
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        adata.file.close()

    broad = np.where(
        np.isin(louvain, list(MNG_CLUSTERS)),
        "MNG",
        np.where(np.isin(louvain, list(RG_CLUSTERS)), "RG", "CN"),
    )

    rows = []
    for bid, label in BATCH_ORDER:
        mask = batch == bid
        n = int(mask.sum())
        mng_pct = float((broad[mask] == "MNG").mean() * 100.0)
        cn_pct = float((broad[mask] == "CN").mean() * 100.0)
        rg_pct = float((broad[mask] == "RG").mean() * 100.0)
        rows.append(
            {
                "batch": bid,
                "replicate": label,
                "n_cells": n,
                "MNG_pct": round(mng_pct, 2),
                "CN_pct": round(cn_pct, 2),
                "RG_pct": round(rg_pct, 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "fig5k_celltype_proportions.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.2, 4.6), dpi=200)
    x = np.array([0.0, 0.9, 2.05, 2.95])
    width = 0.72

    mng = df["MNG_pct"].to_numpy()
    cn = df["CN_pct"].to_numpy()
    rg = df["RG_pct"].to_numpy()

    ax.bar(x, mng, width=width, color="#efc081", label="MNG")
    ax.bar(x, cn, width=width, bottom=mng, color="#2ca047", label="CN")
    ax.bar(x, rg, width=width, bottom=mng + cn, color="#6cc2eb", label="RG")

    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("distribution (percent)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["replicate"], rotation=45, ha="right", fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Direct labels on right side matching published layout
    x_txt = x[-1] + 0.50
    ax.text(x_txt, mng[-1] / 2.0, "MNG", va="center", ha="left", fontsize=11)
    ax.text(x_txt, mng[-1] + cn[-1] / 2.0, "CN", va="center", ha="left", fontsize=11)
    ax.text(x_txt, mng[-1] + cn[-1] + rg[-1] / 2.0, "RG", va="center", ha="left", fontsize=11)
    ax.set_xlim(-0.6, x[-1] + 1.15)

    fig.savefig(OUT_DIR / "fig5k.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_replicates": 4,
        "w4_s1_mng_pct": float(df.loc[0, "MNG_pct"]),
        "w4_s2_mng_pct": float(df.loc[1, "MNG_pct"]),
        "w8_s1_mng_pct": float(df.loc[2, "MNG_pct"]),
        "w8_s2_mng_pct": float(df.loc[3, "MNG_pct"]),
        "w4_s1_cn_pct": float(df.loc[0, "CN_pct"]),
        "w4_s2_cn_pct": float(df.loc[1, "CN_pct"]),
        "w8_s1_cn_pct": float(df.loc[2, "CN_pct"]),
        "w8_s2_cn_pct": float(df.loc[3, "CN_pct"]),
        "mng_pct_min": float(df["MNG_pct"].min()),
        "mng_pct_max": float(df["MNG_pct"].max()),
        "rg_plus_cn_min_pct": round(float((df["RG_pct"] + df["CN_pct"]).min()), 2),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
