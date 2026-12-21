# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.12",
#   "matplotlib>=3.8",
#   "h5py>=3.10",
# ]
# ///
"""Reproduce Figure 1B (regional donor and singlet nuclei counts bar chart)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_k] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from _ctp_common import (
    REGION_COLORS_SOLID,
    REGION_ORDER,
    configure_matplotlib,
    get_dirs,
    load_h5ad_obs,
    save_outputs,
)

DISPLAY_LABELS = {
    "CaH": "Caudate",
    "Pu": "Putamen",
    "NAC": "Nucleus accumbens",
    "ic": "Internal capsule",
    "DFC": "Dorsolateral\nprefrontal cortex",
}


def _fmt_millions(n_nuclei: int) -> str:
    val = round(n_nuclei / 1e6, 2)
    text = f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{text} M"


def main() -> None:
    data_dir, out_dir, _seed = get_dirs()
    configure_matplotlib()

    df = load_h5ad_obs(
        data_dir,
        columns=["donor_internal_id", "brain_region_abbreviation"],
    )

    total_donors = int(df["donor_internal_id"].nunique())
    total_nuclei = int(len(df))

    donors_by_reg: dict[str, int] = {}
    nuclei_by_reg: dict[str, int] = {}
    for reg in REGION_ORDER:
        sub = df.loc[df["region"] == reg]
        donors_by_reg[reg] = int(sub["donor_internal_id"].nunique())
        nuclei_by_reg[reg] = int(len(sub))

    # Render Figure 1B horizontal bar chart matching the published layout and palette.
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y_pos = np.arange(len(REGION_ORDER))[::-1]
    bar_height = 0.78

    for idx, reg in enumerate(REGION_ORDER):
        y = y_pos[idx]
        n_don = donors_by_reg[reg]
        n_nuc = nuclei_by_reg[reg]
        ax.barh(
            y,
            n_don,
            height=bar_height,
            color=REGION_COLORS_SOLID[reg],
            edgecolor="none",
        )
        ax.text(
            4.5,
            y,
            f"{n_don} donors ({_fmt_millions(n_nuc)} nuclei)",
            va="center",
            ha="left",
            fontsize=10.5,
            color="#000000",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DISPLAY_LABELS[r] for r in REGION_ORDER], fontsize=11.0, color="#000000")
    ax.tick_params(axis="y", length=0, pad=8)

    ax.set_xlim(0, 185)
    ax.set_xticks([0, 50, 100, 150])
    ax.tick_params(axis="x", labelsize=10.5, length=4.5, width=0.9, colors="#000000")
    ax.set_xlabel("Number of donors", fontsize=11.5, labelpad=8, color="#000000")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 150)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.spines["bottom"].set_color("#000000")

    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    fig.text(0.015, 0.98, "B", fontsize=16, fontweight="bold", ha="left", va="top")

    metrics = {
        "total_donors": total_donors,
        "total_nuclei": total_nuclei,
        "total_nuclei_millions": round(total_nuclei / 1e6, 4),
        "cah_donors": donors_by_reg["CaH"],
        "pu_donors": donors_by_reg["Pu"],
        "nac_donors": donors_by_reg["NAC"],
        "ic_donors": donors_by_reg["ic"],
        "dfc_donors": donors_by_reg["DFC"],
        "cah_nuclei_millions": round(nuclei_by_reg["CaH"] / 1e6, 4),
        "pu_nuclei_millions": round(nuclei_by_reg["Pu"] / 1e6, 4),
        "nac_nuclei_millions": round(nuclei_by_reg["NAC"] / 1e6, 4),
        "ic_nuclei_millions": round(nuclei_by_reg["ic"] / 1e6, 4),
        "dfc_nuclei_millions": round(nuclei_by_reg["DFC"] / 1e6, 4),
    }

    save_outputs(fig, out_dir, "fig1b", metrics)


if __name__ == "__main__":
    main()
