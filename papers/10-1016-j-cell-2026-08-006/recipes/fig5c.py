#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.8",
#   "python-calamine>=0.2",
# ]
# ///
"""Reproduce Figure 5C: Dorsal vs ventral striatal DEG counts after chronic clozapine in mouse (Linville et al., Cell 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atlas_helpers as ah


CELL_TYPES_5C = [
    ("D2 MSN", "DS pan-D2 MSN DEGs", "VS pan-D2 MSN DEGs"),
    ("D1 MSN", "DS pan-D1 MSN DEGs", "VS pan-D1 MSN DEGs"),
    ("OPC", "DS OPC DEGs", "VS OPC DEGs"),
    ("Astrocyte", "DS Astrocyte DEGs", "VS Astrocyte DEGs"),
    ("Microglia", "DS Microglia DEGs", "VS Microglia DEGs"),
    ("Chat Int", "DS Chat interneuron DEGs", "VS Chat interneuron DEGs"),
    ("Pthlh Int", "DS Pthlh interneuron DEGs", "VS Pthlh interneuron DEGs"),
    ("Oligo", "DS Oligodendrocyte DEGs", "VS Oligodendrocyte DEGs"),
    ("D1/3 gran Int", "DS D1.3 granular int DEGs", "VS D1.3 granular int DEGs"),
    ("Sst/Npy Int", "DS Sst.Npy int DEGs", "VS Sst.Npy int DEGs"),
    ("Th Int", None, None),  # Omitted from Data S12 (0 DEGs in both DS and VS)
]


def main() -> None:
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap

    plt = ah.setup_matplotlib()
    data_dir, out_dir = ah.get_dirs()

    tabs = [t for _, d, v in CELL_TYPES_5C for t in (d, v) if t is not None]
    sheets = ah.read_xlsx_sheets(ah.data_path(data_dir, "data_s12"), tabs)

    rows = []
    mat = np.zeros((len(CELL_TYPES_5C), 2), dtype=int)
    for i, (lbl, ds_tab, vs_tab) in enumerate(CELL_TYPES_5C):
        for j, tab in enumerate((ds_tab, vs_tab)):
            if tab is None:
                cnt = 0
            else:
                df = sheets[tab]
                fdr = pd.to_numeric(df["DESeq2_FDR"], errors="coerce")
                lfc = pd.to_numeric(df["DESeq2_log2FC"], errors="coerce")
                cnt = int(((fdr < 0.05) & (lfc.abs() > 1.0)).sum())
            mat[i, j] = cnt
        rows.append({"cell_type": lbl, "DS_degs_lfc1": int(mat[i, 0]), "VS_degs_lfc1": int(mat[i, 1])})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "fig5c_clozapine_ds_vs_degs.csv", index=False)

    cmap_wr = LinearSegmentedColormap.from_list("white_red", ["#FFFFFF", "#FADBD8", "#F1948A", "#E74C3C", "#C00000"])
    fig, ax = plt.subplots(figsize=(3.0, 5.2), facecolor="white")
    im = ax.imshow(mat, aspect="auto", cmap=cmap_wr, vmin=0, vmax=40, interpolation="nearest")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["DS", "VS"], fontsize=9.0, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(CELL_TYPES_5C)))
    ax.set_yticklabels([lbl for lbl, _, _ in CELL_TYPES_5C], fontsize=8.6)
    ax.tick_params(length=0, pad=5)

    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CELL_TYPES_5C), 1), minor=True)
    ax.grid(which="minor", color="#444444", linewidth=0.7)
    ax.tick_params(which="minor", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_linewidth(0.9)

    ax.set_title("Ventral MSNs are preferential\nsite of chronic antipsychotic\ntranscriptional effects",
                 fontsize=9.4, fontweight="bold", pad=22)

    cax = fig.add_axes([0.48, 0.08, 0.36, 0.032])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 10, 20, 30, 40])
    cb.ax.tick_params(labelsize=7.2, rotation=90, pad=2)
    cax.set_title("DEG (#)", fontsize=8.0, fontweight="bold", pad=3)

    plt.subplots_adjust(left=0.45, right=0.88, top=0.78, bottom=0.18)
    ah.save_figure(fig, out_dir, "fig5c")
    plt.close(fig)

    metrics = {
        "n_cell_types_displayed": len(CELL_TYPES_5C),
        "ds_d2_msn_degs": int(mat[0, 0]),
        "vs_d2_msn_degs": int(mat[0, 1]),
        "ds_d1_msn_degs": int(mat[1, 0]),
        "vs_d1_msn_degs": int(mat[1, 1]),
        "vs_opc_degs": int(mat[2, 1]),
        "vs_d1_d2_msn_degs_gt_35_and_ds_lt_5": bool(
            mat[0, 1] > 35 and mat[1, 1] > 35 and mat[0, 0] < 5 and mat[1, 0] < 5
        ),
    }
    ah.write_metrics(out_dir, metrics)


if __name__ == "__main__":
    main()
