# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "anndata>=0.10",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Reproduce Figure 3E: CoSpar lineage coupling score matrix across 8 main human cell types."""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact row/column order in published Figure 3E
FATE_ORDER = [
    "EN",
    "EN_ImN",
    "IPC_EN",
    "OPC-Oligo",
    "RG-Astro",
    "RG_DIV",
    "IPC_IN",
    "IN",
]


def cospar_color_map_reds() -> LinearSegmentedColormap:
    """Match CoSpar's default color_map_reds palette (light warm grey -> red -> deep maroon)."""
    return LinearSegmentedColormap.from_list(
        "cospar_reds",
        ["#e6dfdc", "#e8b9a9", "#e06d53", "#b31914", "#590007"],
    )


def compute_cospar_coupling(count_matrix: np.ndarray) -> np.ndarray:
    """Exact CoSpar cs.tl.fate_coupling(source='X_clone', method='SW', normalize=True) formula.

    Parameters
    ----------
    count_matrix:
        Array of shape (n_fates, n_clones) with cell counts per fate and clone.
    """
    eps = 1e-10
    # 1. Cluster-wise normalization (fate_normalize_source='X_clone')
    norm_cluster = count_matrix / (count_matrix.sum(axis=1, keepdims=True) + eps)
    # 2. Clone-wise normalization (single time point)
    norm_clone = norm_cluster / (norm_cluster.sum(axis=0, keepdims=True) + eps)
    # 3. SW normalized covariance (cosine similarity across clones)
    x = norm_clone @ norm_clone.T
    diag = np.sqrt(np.diag(x))
    return x / np.outer(diag, diag)


def main() -> None:
    clones = ad.read_h5ad(DATA_DIR / "GSE284197_clones.h5ad")
    hc = clones[clones.obs["species"].astype(str) == "human"].copy()
    var_names = [str(v) for v in hc.var_names]
    col_idx = [var_names.index(f) for f in FATE_ORDER]
    counts = np.asarray(hc.layers["counts"][:, col_idx], dtype=np.float64).T

    coupling = compute_cospar_coupling(counts)
    coupling_df = pd.DataFrame(coupling, index=FATE_ORDER, columns=FATE_ORDER)
    coupling_df.to_csv(OUT_DIR / "lineage_coupling_matrix.csv")

    off_diag_max = float(np.max(coupling - np.diag(np.diag(coupling))))
    vmax = max(off_diag_max, 0.32)

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=300)
    im = ax.imshow(
        coupling,
        cmap=cospar_color_map_reds(),
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xticks(np.arange(len(FATE_ORDER)))
    ax.set_yticks(np.arange(len(FATE_ORDER)))
    ax.set_xticklabels(FATE_ORDER, rotation=90, fontsize=9)
    ax.set_yticklabels(FATE_ORDER, fontsize=9)
    ax.tick_params(length=3, width=0.8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Clonal coupling score", rotation=270, labelpad=14, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3e.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3e.pdf")
    plt.close(fig)

    metrics = {
        "n_cell_types": len(FATE_ORDER),
        "rg_div_ipc_en_coupling": round(float(coupling_df.loc["RG_DIV", "IPC_EN"]), 4),
        "rg_div_ipc_in_coupling": round(float(coupling_df.loc["RG_DIV", "IPC_IN"]), 4),
        "en_en_imn_coupling": round(float(coupling_df.loc["EN", "EN_ImN"]), 4),
        "ipc_in_in_coupling": round(float(coupling_df.loc["IPC_IN", "IN"]), 4),
        "off_diagonal_max_coupling": round(off_diag_max, 4),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
