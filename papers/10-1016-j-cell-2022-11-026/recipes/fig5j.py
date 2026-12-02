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
"""Figure 5J: Marker gene dotplot across spontaneously differentiated RFX4-DS-iNP clusters."""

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
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore")

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROW_ORDER = [
    ("13", "RG P"),
    ("2", "RG 1"),
    ("7", "RG 2"),
    ("12", "RG 3"),
    ("8", "RG 4"),
    ("16", "RG 5"),
    ("0", "CN 1"),
    ("1", "CN 2"),
    ("3", "CN 3"),
    ("4", "CN 4"),
    ("5", "CN 5"),
    ("6", "CN 6"),
    ("10", "CN 7"),
    ("11", "CN 8"),
    ("14", "CN 9"),
    ("15", "CN 10"),
    ("9", "MNG"),
]

MARKERS = [
    "UBE2C",
    "BIRC5",
    "TOP2A",
    "NUSAP1",
    "FEZ1",
    "TTYH1",
    "ID4",
    "VIM",
    "HES1",
    "STMN2",
    "DCX",
    "RAB3A",
    "NSG1",
    "COL1A1",
    "FN1",
    "FOXC1",
    "CXCL12",
]


def main() -> None:
    gz_path = DATA_DIR / "GSE216457_191108_TFv2d56.h5ad.gz"
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        h5_path = Path(tmp) / "TFv2d56.h5ad"
        with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        adata = ad.read_h5ad(h5_path, backed="r")
        louvain = adata.obs["louvain"].astype(str).to_numpy()
        gidx = adata.raw.var_names.get_indexer(MARKERS)
        if np.any(gidx < 0):
            missing = [m for m, i in zip(MARKERS, gidx) if i < 0]
            raise ValueError(f"Missing markers in raw.var_names: {missing}")
        X_sub = adata.raw.X[:, gidx].toarray().astype(np.float32)
        adata.file.close()

    n_rows = len(ROW_ORDER)
    n_cols = len(MARKERS)
    mean_expr = np.zeros((n_rows, n_cols), dtype=np.float32)
    pct_expr = np.zeros((n_rows, n_cols), dtype=np.float32)

    for ri, (cid, _) in enumerate(ROW_ORDER):
        mask = louvain == cid
        sub = X_sub[mask]
        mean_expr[ri] = sub.mean(axis=0)
        pct_expr[ri] = (sub > 0).mean(axis=0) * 100.0

    row_labels = [lbl for _, lbl in ROW_ORDER]
    pd.DataFrame(mean_expr, index=row_labels, columns=MARKERS).to_csv(OUT_DIR / "fig5j_mean_expression.csv")
    pd.DataFrame(pct_expr, index=row_labels, columns=MARKERS).to_csv(OUT_DIR / "fig5j_pct_expressing.csv")

    fig, ax = plt.subplots(figsize=(5.5, 5.2), dpi=200)
    cmap = plt.get_cmap("Reds")
    norm = Normalize(vmin=0.0, vmax=4.0, clip=True)

    xs, ys, sizes, cols = [], [], [], []
    for ri in range(n_rows):
        for ci in range(n_cols):
            xs.append(ci)
            ys.append(ri)
            frac = pct_expr[ri, ci] / 100.0
            sizes.append(max(0.0, frac) * 135.0)
            cols.append(cmap(norm(mean_expr[ri, ci])))

    ax.scatter(xs, ys, s=sizes, c=cols, edgecolors="none")
    ax.set_xlim(-0.7, n_cols - 0.3)
    ax.set_ylim(n_rows - 0.3, -0.7)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(MARKERS, rotation=90, fontstyle="italic", fontsize=9.5)
    ax.tick_params(length=0)

    # Size legend (top-right)
    for idx, pct_val in enumerate([100, 80, 60, 40, 20]):
        ax.scatter([], [], s=(pct_val / 100.0) * 135.0, color="#c92a2a", label=f"{pct_val}%")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.02),
        frameon=False,
        labelspacing=0.5,
        handletextpad=0.3,
        fontsize=9,
    )

    # Colorbar (lower-right)
    cax = fig.add_axes([0.93, 0.16, 0.025, 0.34])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, ticks=[0, 1, 2, 3, 4])
    cbar.set_label("log expression", fontsize=9.5)
    cbar.outline.set_visible(False)

    fig.savefig(OUT_DIR / "fig5j.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    df_m = pd.DataFrame(mean_expr, index=row_labels, columns=MARKERS)
    df_p = pd.DataFrame(pct_expr, index=row_labels, columns=MARKERS)

    prolif = ["UBE2C", "BIRC5", "TOP2A", "NUSAP1"]
    cn_rows = [f"CN {i}" for i in range(1, 11)]
    rg_rows = ["RG P", "RG 1", "RG 2", "RG 3", "RG 4", "RG 5"]

    metrics = {
        "n_clusters": n_rows,
        "n_markers": n_cols,
        "rg_p_top_prolif_cluster": bool(
            all(df_m[g].idxmax() == "RG P" for g in prolif)
        ),
        "mng_top_meningeal_markers": bool(
            all(df_m[g].idxmax() == "MNG" for g in ["COL1A1", "FN1", "FOXC1", "CXCL12"])
        ),
        "cn_stmn2_min_mean": round(float(df_m.loc[cn_rows, "STMN2"].min()), 3),
        "rg_stmn2_max_mean": round(float(df_m.loc[rg_rows, "STMN2"].max()), 3),
        "all_cn_higher_stmn2_than_rg_and_mng": bool(
            df_m.loc[cn_rows, "STMN2"].min() > df_m.loc[rg_rows + ["MNG"], "STMN2"].max()
        ),
        "rg3_vim_mean": round(float(df_m.loc["RG 3", "VIM"]), 3),
        "mng_col1a1_pct": round(float(df_p.loc["MNG", "COL1A1"]), 2),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
