#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
#   "scikit-learn>=1.4",
#   "umap-learn>=0.5.5",
#   "pynndescent>=0.5.11",
# ]
# ///
"""Reproduce Figure 2E(i): Two molecular subtypes of human striatal CHAT interneurons (CHAT-DRD2 vs CHAT-PTH2R) — 6-gene subcluster UMAPs and deposited Data S5 tab P33 9-pathway enrichment from Atlas_otherneurons.rds and Data S5 (Linville et al., Cell 2026)."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from _chat_subcluster import compute_chat_subcluster_umap


UMAP_GENES_2EI = [
    "DRD2", "BTNL9", "COL24A1",
    "PTH2R", "KCNQ5", "DRD3",
]

PATHWAYS_2EI = [
    ("GO:0030594", "neurotransmitter receptor activity (GO:0030594)", "PTH2R"),
    ("GO:0048846", "axon extension involved in axon guidance (GO:0048846)", "PTH2R"),
    ("WP4540", "Hippo signaling regulation (WP4540)", "PTH2R"),
    ("GO:0051952", "regulation of amine transport (GO:0051952)", "PTH2R"),
    ("GO:0044331", "cell-cell adhesion mediated by cadherin (GO:0044331)", "PTH2R"),
    ("GO:0050433", "regulation of catecholamine secretion (GO:0050433)", "PTH2R"),
    ("GO:0098982", "GABA-ergic synapse (GO:0098982)", "PTH2R"),
    ("R-HSA-375280", "Amine ligand-binding receptors (R-HSA-375280)", "DRD2"),
    ("GO:0001653", "peptide receptor activity (GO:0001653)", "DRD2"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _read_data_s5_p33(xlsx_path: Path) -> dict[str, dict]:
    """Read Data S5 tab P33 (CHAT-DRD2 vs PTH2R, log2FC == 1); Down = enriched in CHAT-PTH2R (+), Up = CHAT-DRD2 (-)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["P33"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    hdr = [str(c).strip() if c is not None else "" for c in rows[0]]
    idx = {k: i for i, k in enumerate(hdr)}
    best: dict[str, dict] = {}
    for r in rows[1:]:
        if not r or r[idx["ID"]] is None:
            continue
        pid = str(r[idx["ID"]]).strip()
        direction = str(r[idx["direction"]]).strip()
        try:
            padj = float(r[idx["p.adjust"]])
            mlog10 = float(r[idx["mlog10p.adjust"]])
            lfc_cut = float(r[idx["log2FC"]]) if r[idx["log2FC"]] is not None else 1.0
        except Exception:
            continue
        if abs(lfc_cut - 1.0) > 0.01:
            continue
        signed = mlog10 if direction == "Down" else -mlog10
        if pid not in best or mlog10 > best[pid]["mlog10"]:
            best[pid] = {
                "direction_s5": direction,
                "padj_s5": padj,
                "mlog10": mlog10,
                "signed_pth2r_pos": signed,
            }
    return best


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("RP_OUT_DIR", ".")).resolve()
    seed = int(os.environ.get("RP_SEED", "42"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic 1,080-cell CHAT subcluster UMAP (shared with fig2eii.py)
    chat = compute_chat_subcluster_umap(
        data_dir / "Atlas_otherneurons.rds",
        genes=UMAP_GENES_2EI,
        seed=seed,
    )
    xy = chat["xy"]
    subtypes = chat["subtypes"]
    stats_sn = chat["stats"]

    # 2. Load deposited Data S5 tab P33 (matching fig2c.py sibling convention)
    s5_p33 = _read_data_s5_p33(data_dir / "1-s2.0-S0092867426009335-mmc6.xlsx")

    pw_rows = []
    for pid, label, exp_dir in PATHWAYS_2EI:
        s5_entry = s5_p33.get(pid)
        pw_rows.append({
            "id": pid,
            "label": label,
            "printed_direction": exp_dir,
            "data_s5_p33_present": s5_entry is not None,
            "data_s5_p33_direction": s5_entry["direction_s5"] if s5_entry else None,
            "data_s5_p33_padj": s5_entry["padj_s5"] if s5_entry else None,
            "data_s5_p33_mlog10padj": round(s5_entry["mlog10"], 4) if s5_entry else None,
            "data_s5_p33_signed_mlog10q": round(s5_entry["signed_pth2r_pos"], 4) if s5_entry else 0.0,
        })
    pd.DataFrame(pw_rows).to_csv(out_dir / "fig2ei_pathways.csv", index=False)

    # 3. Render Figure 2E(i) matching fig2ei-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.6})
    fig = plt.figure(figsize=(5.35, 8.35), dpi=300, facecolor="white")
    fig.patches.append(
        patches.FancyBboxPatch(
            (0.02, 0.015), 0.96, 0.970,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            transform=fig.transFigure, facecolor="none", edgecolor="#222222",
            linewidth=1.15, linestyle=(0, (4, 3)),
        )
    )
    fig.text(0.50, 0.964, "(i) Two molecular subtypes:", ha="center", va="top", fontsize=12.2, color="#111111")

    umap_cmap = LinearSegmentedColormap.from_list("chat_red", ["#dadada", "#fcbba1", "#ef3b2c", "#a50f15"])
    xlo, xhi = float(xy[:, 0].min()), float(xy[:, 0].max())
    ylo, yhi = float(xy[:, 1].min()), float(xy[:, 1].max())
    xpad = 0.07 * (xhi - xlo)
    ypad = 0.07 * (yhi - ylo)

    for idx_g, g in enumerate(UMAP_GENES_2EI):
        row = idx_g // 3
        col = idx_g % 3
        ax = fig.add_axes([0.075 + col * 0.270, 0.715 - row * 0.218, 0.245, 0.184])
        v = chat["gene_data"][g]
        ord_i = np.argsort(v)
        vmax = float(np.percentile(v[v > 0], 96)) if (v > 0).any() else 1.0
        ax.scatter(
            xy[ord_i, 0], xy[ord_i, 1],
            c=np.clip(v[ord_i], 0.0, vmax), cmap=umap_cmap, vmin=0.0, vmax=max(vmax, 0.5),
            s=4.0, alpha=0.92, edgecolors="none", rasterized=True,
        )
        ax.set_xlim(xlo - xpad, xhi + xpad)
        ax.set_ylim(ylo - ypad, yhi + ypad)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title(f"${g}$", fontsize=10.5, pad=3, color="#111111")
        if row == 1 and col == 0:
            ax.annotate("", xy=(0.30, -0.04), xytext=(-0.02, -0.04), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.95, color="#111111"), annotation_clip=False)
            ax.annotate("", xy=(-0.02, 0.28), xytext=(-0.02, -0.04), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.95, color="#111111"), annotation_clip=False)
            ax.text(0.14, -0.10, "UMAP1", transform=ax.transAxes, ha="center", va="top", fontsize=7.8)
            ax.text(-0.08, 0.12, "UMAP2", transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=7.8)

    # Right vertical low-high colorbar beside bottom-right UMAP
    ax_lh = fig.add_axes([0.892, 0.525, 0.036, 0.102])
    sm_lh = ScalarMappable(norm=Normalize(0, 1), cmap=umap_cmap)
    sm_lh.set_array([])
    cb_lh = fig.colorbar(sm_lh, cax=ax_lh, orientation="vertical")
    cb_lh.set_ticks([])
    cb_lh.outline.set_linewidth(0.75)
    fig.text(0.910, 0.635, "high", ha="center", va="bottom", fontsize=8.4, color="#111111")
    fig.text(0.910, 0.515, "low", ha="center", va="top", fontsize=8.4, color="#111111")

    # Bottom 9-pathway diverging heatmap strip (direct from deposited Data S5 tab P33)
    pw_cmap = LinearSegmentedColormap.from_list("mag_grn", ["#b8338a", "#e69ac9", "#f7f7f7", "#a6d96a", "#52a329"])
    ax_pw = fig.add_axes([0.825, 0.180, 0.068, 0.262])
    vals_9 = np.array([[r["data_s5_p33_signed_mlog10q"]] for r in pw_rows], dtype=float)
    ax_pw.imshow(vals_9, cmap=pw_cmap, vmin=-4.0, vmax=4.0, aspect="auto")
    ax_pw.set_xticks([])
    ax_pw.set_yticks(np.arange(len(pw_rows)))
    ax_pw.set_yticklabels([r["label"] for r in pw_rows], fontsize=8.2, color="#111111")
    ax_pw.tick_params(axis="y", length=0, pad=5)
    for row_i, r in enumerate(pw_rows):
        if not r["data_s5_p33_present"]:
            ax_pw.add_patch(
                patches.Rectangle((-0.5, row_i - 0.5), 1.0, 1.0, facecolor="#f4f4f6", edgecolor="none", zorder=2)
            )
            ax_pw.text(0.0, float(row_i), "NA", ha="center", va="center", fontsize=6.8, color="#666666", fontweight="bold", zorder=3)
    for y_sep in np.arange(0.5, len(pw_rows) - 0.5, 1.0):
        ax_pw.axhline(y_sep, color="#222222", lw=0.65, zorder=4)
    for sp in ax_pw.spines.values():
        sp.set_edgecolor("#111111"); sp.set_linewidth(0.95)

    # Bottom legend: CHAT-PTH2R (green) & CHAT-DRD2 (magenta) + colorbar (-4, 0, 4)
    fig.text(0.365, 0.130, "CHAT-$PTH2R$", ha="center", va="center", fontsize=10.0, color="#52a329", fontweight="bold")
    fig.text(0.615, 0.130, "CHAT-$DRD2$", ha="center", va="center", fontsize=10.0, color="#b8338a", fontweight="bold")
    ax_cb = fig.add_axes([0.805, 0.115, 0.108, 0.030])
    sm_pw = ScalarMappable(norm=Normalize(-4, 4), cmap=pw_cmap)
    sm_pw.set_array([])
    cb_pw = fig.colorbar(sm_pw, cax=ax_cb, orientation="horizontal")
    cb_pw.set_ticks([-4, 0, 4])
    cb_pw.ax.tick_params(labelsize=8.0, length=2.8, pad=2)
    cb_pw.outline.set_linewidth(0.8)
    fig.text(0.859, 0.072, "$-\\log_{10}$(adj. p)", ha="center", va="top", fontsize=8.5, color="#111111")

    # Plain-language footnote neatly clear below colorbar inside dashed frame
    fig.text(
        0.50,
        0.028,
        "Pathways from deposited Data S5 tab P33; rows marked NA are absent from\ntab P33, and GO:0001653 enriches in CHAT-PTH2R (cause not identified).",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#444444",
        style="italic",
        linespacing=1.2,
    )

    fig.savefig(out_dir / "fig2ei.png", dpi=300)
    fig.savefig(out_dir / "fig2ei.pdf", dpi=300)
    plt.close(fig)

    by_id = {r["id"]: r for r in pw_rows}
    is_drd_cell = subtypes == "CHAT-DRD2"
    is_pth_cell = subtypes == "CHAT-PTH2R"
    metrics = {
        "n_chat_total_nuclei": stats_sn["n_chat_total"],
        "n_chat_drd2_nuclei": stats_sn["n_chat_drd2"],
        "n_chat_pth2r_nuclei": stats_sn["n_chat_pth2r"],
        "drd2_markers_enriched_in_chat_drd2": bool(
            all(float(chat["gene_data"][g][is_drd_cell].mean()) > float(chat["gene_data"][g][is_pth_cell].mean()) for g in ["DRD2", "BTNL9", "COL24A1"])
        ),
        "pth2r_markers_enriched_in_chat_pth2r": bool(
            all(float(chat["gene_data"][g][is_pth_cell].mean()) > float(chat["gene_data"][g][is_drd_cell].mean()) for g in ["PTH2R", "KCNQ5", "DRD3"])
        ),
        "n_printed_pathways_present_in_data_s5_p33": int(sum(1 for r in pw_rows if r["data_s5_p33_present"])),
        "p33_go0030594_mlog10padj": by_id["GO:0030594"]["data_s5_p33_mlog10padj"],
        "p33_go0050433_mlog10padj": by_id["GO:0050433"]["data_s5_p33_mlog10padj"],
        "p33_go0051952_mlog10padj": by_id["GO:0051952"]["data_s5_p33_mlog10padj"],
        "p33_rhsa375280_signed_mlog10q": by_id["R-HSA-375280"]["data_s5_p33_signed_mlog10q"],
        "data_s5_p33_go0001653_signed_mlog10q": by_id["GO:0001653"]["data_s5_p33_signed_mlog10q"],
        "data_s5_p33_wp4540_signed_mlog10q": by_id["WP4540"]["data_s5_p33_signed_mlog10q"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    script_path = Path(__file__).resolve()
    script_sha = _sha256(script_path)
    code_hashes = {
        f"recipes/{script_path.name}": script_sha,
        "recipes/_rds_reader.py": _sha256(THIS_DIR / "_rds_reader.py"),
        "recipes/_chat_subcluster.py": _sha256(THIS_DIR / "_chat_subcluster.py"),
    }
    res = {
        "recipe": "fig2ei",
        "panel": "Figure 2E(i)",
        "script_sha256": script_sha,
        "code_hashes": code_hashes,
        "status": "ok",
        "returncode": 0,
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "ci": False,
        "where": "hpc",
        "figures": ["fig2ei.png", "fig2ei.pdf"],
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
