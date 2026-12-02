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
"""Figure 5F: Percentage of cells from each iNP protocol replicate across Louvain clusters."""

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

ROW_ORDER = [
    ("0", "RFX4-DS S1"),
    ("3", "RFX4-DS S2"),
    ("1", "EB S1"),
    ("4", "EB S2"),
    ("2", "DS S1"),
    ("5", "DS S2"),
]

COL_ORDER = [
    ("1", "NP 1"),
    ("2", "NP 2"),
    ("6", "NP 3"),
    ("8", "NP 4"),
    ("7", "NP 5"),
    ("5", "NP 6"),
    ("4", "NP 7"),
    ("3", "NP 8"),
    ("0", "NP 9"),
    ("9", "NP 10"),
    ("12", "NP 11"),
    ("11", "CN"),
    ("10", "CNC"),
]


def main() -> None:
    gz_path = DATA_DIR / "GSE216463_200209_TFv2d6.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d6.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        batch = adata.obs["batch"].astype(str).to_numpy()
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        adata.file.close()

    ct = pd.crosstab(pd.Series(batch, name="batch"), pd.Series(louvain, name="louvain"))
    pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    mat = np.array([[float(pct.loc[rb, cl]) for cl, _ in COL_ORDER] for rb, _ in ROW_ORDER])

    df_out = pd.DataFrame(
        mat,
        index=[rn for _, rn in ROW_ORDER],
        columns=[cn for _, cn in COL_ORDER],
    )
    df_out.to_csv(OUT_DIR / "fig5f_cluster_percentages.csv")

    fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    im = ax.imshow(mat, cmap="Reds", vmin=0.0, vmax=63.5, aspect="auto", interpolation="none")

    # White horizontal separators between the 3 protocols
    for y_sep in (1.5, 3.5):
        ax.axhline(y_sep, color="white", linewidth=2.5)

    ax.set_yticks(np.arange(len(ROW_ORDER)))
    ax.set_yticklabels([rn for _, rn in ROW_ORDER], fontsize=10)
    ax.set_xticks(np.arange(len(COL_ORDER)))
    ax.set_xticklabels([cn for _, cn in COL_ORDER], rotation=90, fontsize=9.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03, ticks=[0, 20, 40, 60])
    cbar.set_label("percent cells", fontsize=9.5)
    cbar.outline.set_visible(False)

    fig.savefig(OUT_DIR / "fig5f.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    rfx4_s1_np1_4 = float(df_out.loc["RFX4-DS S1", ["NP 1", "NP 2", "NP 3", "NP 4"]].sum())
    rfx4_s2_np1_4 = float(df_out.loc["RFX4-DS S2", ["NP 1", "NP 2", "NP 3", "NP 4"]].sum())
    metrics = {
        "n_replicates": len(ROW_ORDER),
        "n_clusters": len(COL_ORDER),
        "rfx4_ds_s1_np1_pct": round(float(df_out.loc["RFX4-DS S1", "NP 1"]), 2),
        "rfx4_ds_s2_np2_pct": round(float(df_out.loc["RFX4-DS S2", "NP 2"]), 2),
        "rfx4_ds_s1_np1_to_np4_pct": round(rfx4_s1_np1_4, 2),
        "rfx4_ds_s2_np1_to_np4_pct": round(rfx4_s2_np1_4, 2),
        "eb_s2_np10_pct": round(float(df_out.loc["EB S2", "NP 10"]), 2),
        "ds_s1_np8_pct": round(float(df_out.loc["DS S1", "NP 8"]), 2),
        "ds_s2_np9_pct": round(float(df_out.loc["DS S2", "NP 9"]), 2),
        "rfx4_ds_replicates_confined_to_np1_np4": bool(min(rfx4_s1_np1_4, rfx4_s2_np1_4) > 95.0),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
