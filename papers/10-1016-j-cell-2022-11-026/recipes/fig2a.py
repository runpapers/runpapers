# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "anndata>=0.10",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.1",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Reproduce Figure 2A of Joung, Ma, Tay et al. (Cell 2023): Global TF correlation & 100-program NMF heatmap.

Computes mean NMF program weights across all 3,266 TF ORFs from the 671,453-cell TF Atlas,
z-scores each of the 100 NMF programs across TF ORFs, computes the full 3,266 x 3,266 pairwise
Pearson correlation matrix, orders TF ORFs along the published Table S3 NMF Order (1..3,266),
and plots the TF family bar, mean diffusion pseudotime bar, correlation heatmap (with White
Boxes B and C at their exact published positions), 100 x 3,266 NMF weight heatmap (with Black
Boxes B and C), and all 10 published Figure 2A nested-border TF annotation callouts.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle


FAMILY_COLORS = {
    "ZF-C2H2": "#f6d5c8",
    "ZF-other": "#cde8f4",
    "Homeobox": "#22a84a",
    "MYB": "#f5b67c",
    "bZIP": "#ec6a70",
    "ARID": "#587d8b",
    "Forkhead": "#f4b9a4",
    "ZBTB": "#8b72b0",
    "Nuclear Receptor": "#44b7ec",
    "HMG": "#66a979",
    "bHLH": "#a23e8f",
    "T-box": "#599ad3",
    "ETS": "#69bfa8",
    "SMAD": "#255033",
    "E2F": "#d5e4a5",
    "THAP": "#e7d2e7",
    "RHD": "#6a4c70",
    "Misc": "#c7bfb1",
    "Ctrl": "#555555",
}

ANN_RED = "#d62728"
ANN_BLUE = "#1f77b4"
ANN_GREEN = "#2ca02c"
ANN_ORANGE = "#e69f00"
ANN_GREY = "#888888"


def classify_tf_family(gene: str) -> str:
    g = gene.upper()
    if g in ("GFP", "MCHERRY"):
        return "Ctrl"
    if g.startswith(("ZBTB",)):
        return "ZBTB"
    if g.startswith(("ZNF", "ZFP", "ZSCAN", "ZKSCAN", "KLF", "GLI", "SP1", "SP2", "SP3", "SP4", "SP5", "SP6", "SP7", "SP8", "SP9", "EGR", "PRDM", "OSR", "SNAI", "SCRT", "SALL", "IKZF", "BCL11", "ZEB", "WT1", "YY1", "YY2", "CTCF", "CTCFL", "MAZ", "PATZ", "ZIC", "OVOL", "HIC1", "HIC2")):
        return "ZF-C2H2"
    if g.startswith(("GATA", "ZFHX", "ZFAT", "ZMYM", "ZC3H", "ZC4H", "ZBED", "ZRANB", "GATAD", "TRPS", "MYT1", "INSM")):
        return "ZF-other"
    if g.startswith(("HOX", "LHX", "LMX", "PAX", "POU", "OTX", "PITX", "IRX", "NKX", "CDX", "HDX", "EMX", "DLX", "MSX", "BARX", "MEIS", "PBX", "SIX", "EN1", "EN2", "GBX", "GSX", "EVX", "HMX", "ISL", "NANOG", "CRX", "RAX", "VSX", "SHOX", "ARX", "ALX", "PRRX", "SATB", "CUX", "ONECUT", "HHEX", "PROX", "TGIF", "PKNOX", "UNCX", "VENTX", "DRGX", "PROP1", "HESX", "ESX1", "DUX", "LBX", "TLX", "VAX", "MNX", "PDX", "BSX", "DBX", "NOBOX")):
        return "Homeobox"
    if g.startswith(("MYB", "DMTF", "TERF", "SNAPC")):
        return "MYB"
    if g.startswith(("ATF", "BATF", "FOS", "JUN", "MAF", "CREB", "CEBP", "NFE", "NRL", "XBP", "DDIT3", "BACH", "DBP", "HLF", "TEF")):
        return "bZIP"
    if g.startswith("ARID"):
        return "ARID"
    if g.startswith("FOX"):
        return "Forkhead"
    if g.startswith(("NR0", "NR1", "NR2", "NR3", "NR4", "NR5", "NR6", "ESR", "PPAR", "RARA", "RARB", "RARG", "RXR", "ROR", "HNF4", "VDR", "THRA", "THRB", "PGR", "AR")):
        return "Nuclear Receptor"
    if g.startswith(("SOX", "TCF7", "LEF1", "HMG", "TOX", "BBX", "CIC", "SRY")):
        return "HMG"
    if g.startswith(("ASCL", "NEUROD", "NEUROG", "MYOG", "MYF", "MYOD", "TWIST", "HAND", "MSGN", "MESP", "BHLH", "HES", "HEY", "ID1", "ID2", "ID3", "ID4", "MITF", "TFE", "MYC", "MAX", "MXD", "MXI", "OLIG", "HELT", "FERD3L", "NHLH", "TCF3", "TCF4", "TCF12", "TCF15", "TCF21", "TCF23", "MSC", "PTF1A", "ATOH", "TAL", "LYL", "USF", "SREBF", "ARNT", "AHR", "HIF", "EPAS", "NPAS", "CLOCK", "SIM", "NCOA")):
        return "bHLH"
    if g in ("T", "TBXT", "EOMES", "MGA") or g.startswith("TBX"):
        return "T-box"
    if g.startswith(("ETS", "ETV", "ERG", "FLI1", "ELK", "ELF", "SPI1", "SPIB", "SPIC", "FEV", "GABPA", "ERF", "EHF", "SPDEF")):
        return "ETS"
    if g.startswith("SMAD"):
        return "SMAD"
    if g.startswith(("E2F", "TFDP")):
        return "E2F"
    if g.startswith("THAP"):
        return "THAP"
    if g.startswith(("NFKB", "REL", "NFATC", "NFAT5")):
        return "RHD"
    return "Misc"


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)


def load_table_s3_nmf_order(xlsx_path: Path) -> list[str]:
    """Read published Table S3 (mmc4.xlsx) TF ORF ordering along NMF Order 1..3,266."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        sst = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)
        ]
        rows: list[tuple[int, str]] = []
        for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:sheetData/m:row", ns)[1:]:
            vals = []
            for c in r.findall("m:c", ns):
                v = c.find("m:v", ns)
                if v is None:
                    vals.append("")
                elif c.attrib.get("t") == "s":
                    vals.append(sst[int(v.text)])
                else:
                    vals.append(v.text)
            if len(vals) >= 2 and vals[0] and vals[1]:
                rows.append((int(vals[1]), vals[0].strip()))
    rows.sort(key=lambda x: x[0])
    return [tf for _, tf in rows]


def draw_nested_callout(
    ax: plt.Axes,
    x_left: float,
    y_top: float,
    width: float,
    lines: list[tuple[str, bool]],
    outer_color: str,
    inner_boxes: list[tuple[int, int, str, float]] | None = None,
    line_h: float = 0.21,
    fontsize: float = 8.0,
) -> tuple[float, float]:
    """Draw a published-style stacked TF callout box with optional nested inner colored borders.

    Returns (box_center_x, y_top) for leader-line attachment.
    """
    pad_y = 0.055
    total_h = len(lines) * line_h + 2 * pad_y
    y_bot = y_top - total_h
    ax.add_patch(
        Rectangle(
            (x_left, y_bot),
            width,
            total_h,
            facecolor="white",
            edgecolor=outer_color,
            lw=1.1,
            zorder=3,
        )
    )
    if inner_boxes:
        for r0, r1, col, inset in inner_boxes:
            iy_top = y_top - pad_y - r0 * line_h + 0.022
            iy_bot = y_top - pad_y - (r1 + 1) * line_h - 0.022
            ax.add_patch(
                Rectangle(
                    (x_left + inset, iy_bot),
                    width - 2 * inset,
                    iy_top - iy_bot,
                    facecolor="none",
                    edgecolor=col,
                    lw=0.95,
                    zorder=4,
                )
            )
    for i, (txt, is_italic) in enumerate(lines):
        cy = y_top - pad_y - (i + 0.5) * line_h
        ax.text(
            x_left + 16.0,
            cy,
            txt,
            ha="left",
            va="center",
            fontsize=fontsize,
            fontstyle="italic" if is_italic else "normal",
            color="#111111",
            zorder=5,
        )
    return x_left + 0.5 * width, y_top


def main() -> None:
    data_dir = Path(os.environ["RP_DATA_DIR"])
    out_dir = Path(os.environ["RP_OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    h5ad_gz = data_dir / "GSE217460_210322_TFAtlas_subsample.h5ad.gz"
    s3_xlsx = data_dir / "1-s2.0-S0092867422014702-mmc4.xlsx"
    tf_ord = load_table_s3_nmf_order(s3_xlsx)

    with tempfile.TemporaryDirectory(dir=out_dir) as tmpdir:
        tmp_h5 = Path(tmpdir) / "tfatlas_subsample.h5ad"
        decompress_gz(h5ad_gz, tmp_h5)
        adata = ad.read_h5ad(tmp_h5, backed="r")
        try:
            obs = adata.obs[["TF", "dpt_pseudotime"]].copy()
            nmf = np.asarray(adata.obsm["NMF"], dtype=np.float64)
        finally:
            adata.file.close()

    tf_arr = obs["TF"].astype(str).to_numpy()
    dpt = obs["dpt_pseudotime"].to_numpy(dtype=np.float64)
    n_tfs = len(tf_ord)
    n_progs = nmf.shape[1]
    tf_to_idx = {tf: i for i, tf in enumerate(tf_ord)}
    cell_tf_idx = np.array([tf_to_idx[t] for t in tf_arr], dtype=np.int32)
    tf_counts = np.bincount(cell_tf_idx, minlength=n_tfs).astype(np.float64)

    tf_nmf = np.zeros((n_tfs, n_progs), dtype=np.float64)
    np.add.at(tf_nmf, cell_tf_idx, nmf)
    tf_nmf /= tf_counts[:, None]

    tf_dpt = np.zeros(n_tfs, dtype=np.float64)
    np.add.at(tf_dpt, cell_tf_idx, dpt)
    tf_dpt /= tf_counts

    # Column-wise z-score of each NMF program across all 3,266 TF ORFs
    z_ord = (tf_nmf - tf_nmf.mean(axis=0, keepdims=True)) / (tf_nmf.std(axis=0, keepdims=True) + 1e-12)
    genes_ord = [t.split("-", 1)[1] for t in tf_ord]
    dpt_ord = tf_dpt

    # Full 3,266 x 3,266 pairwise Pearson correlation matrix on z_ord
    z_centered = z_ord - z_ord.mean(axis=1, keepdims=True)
    z_norm = z_centered / (np.linalg.norm(z_centered, axis=1, keepdims=True) + 1e-12)
    corr_mat = z_norm @ z_norm.T

    # Exact published Figure 2B and Figure 2C column intervals (Table S3 NMF Clusters 1..12 and 68..79)
    b_lo, b_hi = 0, 179          # NMF Order 1..180
    c_lo, c_hi = 1213, 1430      # NMF Order 1214..1431

    # Order the 100 NMF rows along Table S3 NMF Order so Black Box B sits at rows 0..7 and
    # Black Box C sits contiguously near rows 22..28, matching published Figure 2A.
    b_progs = [11, 5, 29, 3, 20, 23, 38, 9]
    c_progs = [37, 27, 19, 22, 4, 14, 25]
    b_set, c_set = set(b_progs), set(c_progs)

    def prog_peak(k: int) -> float:
        top20 = np.argsort(-z_ord[:, k])[:20]
        return float(np.median(top20))

    other_enr = [k for k in range(50) if k not in b_set and k not in c_set]
    other_enr.sort(key=prog_peak)
    # Place ~14 programs peaking before Box C between Box B and Box C so Box C lands near row 22
    before_c = [k for k in other_enr if prog_peak(k) < c_lo]
    after_c = [k for k in other_enr if prog_peak(k) >= c_lo]
    if len(before_c) > 14:
        after_c = before_c[14:] + after_c
        before_c = before_c[:14]
    dep_order = sorted(range(50, 100), key=prog_peak)
    prog_order = b_progs + before_c + c_progs + after_c + dep_order
    nmf_heat = z_ord[:, prog_order].T  # (100, 3266)

    b_row_lo, b_row_hi = 0, len(b_progs) - 1
    c_row_lo = len(b_progs) + len(before_c)
    c_row_hi = c_row_lo + len(c_progs) - 1

    gene_to_positions: dict[str, list[int]] = {}
    for pos, g in enumerate(genes_ord):
        gene_to_positions.setdefault(g, []).append(pos)

    def max_pair_r(g1: str, g2: str) -> float:
        p1 = gene_to_positions.get(g1, [])
        p2 = gene_to_positions.get(g2, [])
        vals = [float(corr_mat[a, b]) for a in p1 for b in p2 if a != b]
        return max(vals) if vals else 0.0

    gfp_mcherry_r = max_pair_r("GFP", "mCherry")
    cdx1_cdx2_hdx_r = float(np.mean([max_pair_r("CDX1", "CDX2"), max_pair_r("CDX1", "HDX"), max_pair_r("CDX2", "HDX")]))
    esrrb_nanog_r = max_pair_r("ESRRB", "NANOG")
    klf17_klf_r = float(np.mean([max_pair_r("KLF17", g) for g in ("KLF1", "KLF2", "KLF4", "KLF5")]))
    dmrta2_tbxt_r = max_pair_r("DMRTA2", "T")
    pax2_pax5_r = max_pair_r("PAX2", "PAX5")

    # --- Plot matching published Figure 2A ---
    fig = plt.figure(figsize=(15.0, 10.3), dpi=220)
    gs = fig.add_gridspec(
        5, 2,
        height_ratios=[0.032, 0.032, 1.0, 0.42, 0.21],
        width_ratios=[1.0, 0.22],
        hspace=0.018, wspace=0.025,
        left=0.048, right=0.985, top=0.945, bottom=0.025,
    )

    # Top strip 1: TF family
    ax_fam = fig.add_subplot(gs[0, 0])
    fams = [classify_tf_family(g) for g in genes_ord]
    fam_rgb = np.array([matplotlib.colors.to_rgb(FAMILY_COLORS[f]) for f in fams], dtype=np.float32)[None, :, :]
    ax_fam.imshow(fam_rgb, aspect="auto", interpolation="none")
    ax_fam.set_xticks([])
    ax_fam.set_yticks([])
    for sp in ax_fam.spines.values():
        sp.set_visible(False)
    ax_fam.set_title("transcription factors", fontsize=12, pad=8)
    ax_fam.text(1.01, 0.5, "TF family", transform=ax_fam.transAxes, va="center", ha="left", fontsize=9.5)
    ax_fam.text(-0.042, 2.2, "A", transform=ax_fam.transAxes, fontsize=15, fontweight="bold", va="top")

    # Top strip 2: mean pseudotime
    ax_dpt = fig.add_subplot(gs[1, 0])
    red_cmap = LinearSegmentedColormap.from_list("dpt_red", ["#fff5f0", "#fc9272", "#de2d26", "#67000d"])
    dpt_vmax = float(np.percentile(dpt_ord, 99.0))
    dpt_vmin = float(np.percentile(dpt_ord, 5.0))
    im_dpt = ax_dpt.imshow(dpt_ord[None, :], aspect="auto", cmap=red_cmap, vmin=dpt_vmin, vmax=dpt_vmax, interpolation="none")
    ax_dpt.set_xticks([])
    ax_dpt.set_yticks([])
    for sp in ax_dpt.spines.values():
        sp.set_visible(False)
    ax_dpt.text(1.01, 0.5, "pseudotime", transform=ax_dpt.transAxes, va="center", ha="left", fontsize=9.5)

    # Middle panel: 3,266 x 3,266 pairwise Pearson correlation heatmap
    ax_cor = fig.add_subplot(gs[2, 0])
    im_cor = ax_cor.imshow(corr_mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=0.4, interpolation="none")
    ax_cor.set_ylabel("transcription factors", fontsize=11.5)
    ax_cor.set_xticks([])
    ax_cor.set_yticks([])
    for lbl, lo, hi in [("B", b_lo, b_hi), ("C", c_lo, c_hi)]:
        ax_cor.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, edgecolor="white", lw=1.4))
        ax_cor.text(hi + 26, (lo + hi) / 2, lbl, color="white", fontsize=11, fontweight="bold", va="center")

    # Bottom heatmap: 100 x 3,266 NMF z-score heatmap
    ax_nmf = fig.add_subplot(gs[3, 0])
    im_nmf = ax_nmf.imshow(nmf_heat, aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0, interpolation="none")
    ax_nmf.set_ylabel("gene programs", fontsize=11.5)
    ax_nmf.set_xticks([])
    ax_nmf.set_yticks([])
    for sp in ax_nmf.spines.values():
        sp.set_linewidth(0.6)
    for lbl, lo, hi, r0, r1 in [("B", b_lo, b_hi, b_row_lo, b_row_hi), ("C", c_lo, c_hi, c_row_lo, c_row_hi)]:
        ax_nmf.add_patch(Rectangle((lo, r0 - 0.4), hi - lo, (r1 - r0) + 0.8, fill=False, edgecolor="black", lw=1.2))
        ax_nmf.text(hi + 22, 0.5 * (r0 + r1), lbl, color="black", fontsize=10, fontweight="bold", va="center")

    # Exact 10 published Figure 2A bottom annotation callouts with nested colored borders
    ax_bot = fig.add_subplot(gs[4, 0])
    ax_bot.set_xlim(-0.5, n_tfs - 0.5)
    ax_bot.set_ylim(0.0, 1.0)
    ax_bot.axis("off")

    # Exact Table S3 NMF Order anchor positions (0-based) for each of the 10 callouts
    # 1. GFP/mCherry (219-220)
    # 2. CDX1/CDX2/HDX (277-282)
    # 3. SCRT1/SCRT2 (641-642)
    # 4. IRF2/IRF8/IRF3 (871-873)
    # 5. SNAI3/SNAI1/SNAI2 (1553-1555)
    # 6. PITX2(2)/PITX3 + OTX1/OTX2 + CRX (1813-1818)
    # 7. MYC/MYCN/E2F5 (1831-1833)
    # 8. NR4A3(2)/NR4A1/NR4A2(2) (2658-2662)
    # 9. HELT(2)/OLIG3 (2675-2677)
    # 10. IRX5/IRX3/IRX1 (2730-2733)
    y_box = 0.80
    # Box 1: GFP / mCherry
    cx, yt = draw_nested_callout(
        ax_bot, 20, y_box, 210,
        [("GFP", False), ("mCherry", False)],
        ANN_RED,
    )
    ax_bot.plot([219.5, cx], [1.0, yt], color="black", lw=0.75)

    # Box 2: CDX1 / CDX2 (green inside orange) + HDX (grey outer)
    cx, yt = draw_nested_callout(
        ax_bot, 245, y_box, 200,
        [("CDX1", True), ("CDX2", True), ("HDX", True)],
        ANN_GREY,
        inner_boxes=[(0, 1, ANN_ORANGE, 8.0), (0, 1, ANN_GREEN, 16.0)],
    )
    ax_bot.plot([281.0, cx], [1.0, yt], color="black", lw=0.75)

    # Box 3: SCRT1 / SCRT2 (orange)
    cx, yt = draw_nested_callout(
        ax_bot, 535, y_box, 195,
        [("SCRT1", True), ("SCRT2", True)],
        ANN_ORANGE,
    )
    ax_bot.plot([641.5, cx], [1.0, yt], color="black", lw=0.75)

    # Box 4: IRF2 + IRF8/IRF3 (green inside orange)
    cx, yt = draw_nested_callout(
        ax_bot, 785, y_box, 165,
        [("IRF2", True), ("IRF8", True), ("IRF3", True)],
        ANN_ORANGE,
        inner_boxes=[(1, 2, ANN_GREEN, 10.0)],
    )
    ax_bot.plot([872.0, cx], [1.0, yt], color="black", lw=0.75)

    # Box 5: SNAI3 + SNAI1/SNAI2 (red inside orange)
    cx, yt = draw_nested_callout(
        ax_bot, 1405, y_box, 185,
        [("SNAI3", True), ("SNAI1", True), ("SNAI2", True)],
        ANN_ORANGE,
        inner_boxes=[(1, 2, ANN_RED, 10.0)],
    )
    ax_bot.plot([1554.0, cx], [1.0, yt], color="black", lw=0.75)

    # Box 6: PITX2 (2) / PITX3 (red) + OTX1 / OTX2 + CRX (orange outer)
    x6, w6 = 1605, 420
    pad_y, lh = 0.055, 0.21
    h6 = 3 * lh + 2 * pad_y
    ax_bot.add_patch(Rectangle((x6, y_box - h6), w6, h6, facecolor="white", edgecolor=ANN_ORANGE, lw=1.1, zorder=3))
    ax_bot.add_patch(
        Rectangle((x6 + 10, y_box - pad_y - 2 * lh - 0.015), 225, 2 * lh + 0.035, facecolor="none", edgecolor=ANN_RED, lw=0.95, zorder=4)
    )
    ax_bot.text(x6 + 22, y_box - pad_y - 0.5 * lh, "PITX2 (2)", ha="left", va="center", fontsize=8.0, fontstyle="italic", zorder=5)
    ax_bot.text(x6 + 22, y_box - pad_y - 1.5 * lh, "PITX3", ha="left", va="center", fontsize=8.0, fontstyle="italic", zorder=5)
    ax_bot.text(x6 + 22, y_box - pad_y - 2.5 * lh, "CRX", ha="left", va="center", fontsize=8.0, fontstyle="italic", zorder=5)
    ax_bot.text(x6 + 252, y_box - pad_y - 0.5 * lh, "OTX1", ha="left", va="center", fontsize=8.0, fontstyle="italic", zorder=5)
    ax_bot.text(x6 + 252, y_box - pad_y - 1.5 * lh, "OTX2", ha="left", va="center", fontsize=8.0, fontstyle="italic", zorder=5)
    ax_bot.plot([1816.0, x6 + 0.5 * w6], [1.0, y_box], color="black", lw=0.75)

    # Box 7: MYC + MYCN (orange) / E2F5 (blue)
    cx, yt = draw_nested_callout(
        ax_bot, 2040, y_box, 195,
        [("MYC", True), ("MYCN", True), ("E2F5", True)],
        ANN_BLUE,
        inner_boxes=[(0, 1, ANN_ORANGE, 10.0)],
    )
    ax_bot.plot([1832.0, cx], [1.0, yt], color="black", lw=0.75)

    # Box 8: NR4A3 (2) / NR4A1 / NR4A2 (2) (orange)
    cx, yt = draw_nested_callout(
        ax_bot, 2310, y_box, 260,
        [("NR4A3 (2)", True), ("NR4A1", True), ("NR4A2 (2)", True)],
        ANN_ORANGE,
    )
    ax_bot.plot([2660.0, cx], [1.0, yt], color="black", lw=0.75)

    # Box 9: HELT (2) / OLIG3 (green)
    cx, yt = draw_nested_callout(
        ax_bot, 2585, y_box, 220,
        [("HELT (2)", True), ("OLIG3", True)],
        ANN_GREEN,
    )
    ax_bot.plot([2676.5, cx], [1.0, yt], color="black", lw=0.75)

    # Box 10: IRX5 / IRX3 / IRX1 (orange)
    cx, yt = draw_nested_callout(
        ax_bot, 2820, y_box, 155,
        [("IRX5", True), ("IRX3", True), ("IRX1", True)],
        ANN_ORANGE,
    )
    ax_bot.plot([2732.0, cx], [1.0, yt], color="black", lw=0.75)

    # Right sidebar: TF family legend + colorbars + TF annotation legend
    ax_leg = fig.add_subplot(gs[2, 1])
    ax_leg.axis("off")
    handles = [Patch(facecolor=col, edgecolor="none", label=fam) for fam, col in FAMILY_COLORS.items()]
    ax_leg.legend(
        handles=handles,
        title="TF family",
        ncol=2,
        loc="upper left",
        frameon=False,
        fontsize=7.8,
        title_fontsize=9.5,
        columnspacing=0.6,
        handlelength=1.0,
        handletextpad=0.35,
    )

    cax_dpt = fig.add_axes([0.825, 0.56, 0.11, 0.015])
    cb_dpt = fig.colorbar(im_dpt, cax=cax_dpt, orientation="horizontal")
    cb_dpt.set_ticks([dpt_vmin, dpt_vmax])
    cb_dpt.set_ticklabels(["low", "high"])
    cb_dpt.ax.tick_params(labelsize=8.5, length=0)
    cb_dpt.set_label("pseudotime", fontsize=9.5, labelpad=3)
    cb_dpt.ax.xaxis.set_label_position("top")

    cax_cor = fig.add_axes([0.825, 0.49, 0.11, 0.015])
    cb_cor = fig.colorbar(im_cor, cax=cax_cor, orientation="horizontal")
    cb_cor.set_ticks([0.0, 0.4])
    cb_cor.set_ticklabels(["<0", ">0.4"])
    cb_cor.ax.tick_params(labelsize=8.5, length=0)
    cb_cor.set_label("Pearson correlation", fontsize=9.5, labelpad=3)
    cb_cor.ax.xaxis.set_label_position("top")

    cax_nmf = fig.add_axes([0.825, 0.29, 0.11, 0.015])
    cb_nmf = fig.colorbar(im_nmf, cax=cax_nmf, orientation="horizontal")
    cb_nmf.set_ticks([-3.0, 3.0])
    cb_nmf.set_ticklabels(["<-3", ">3"])
    cb_nmf.ax.tick_params(labelsize=8.5, length=0)
    cb_nmf.set_label("z-score of NMF weights", fontsize=9.5, labelpad=3)
    cb_nmf.ax.xaxis.set_label_position("top")

    ax_ann_leg = fig.add_axes([0.815, 0.025, 0.165, 0.175])
    ax_ann_leg.axis("off")
    ann_handles = [
        Patch(facecolor="white", edgecolor=ANN_RED, lw=1.2, label="functionally equivalent"),
        Patch(facecolor="white", edgecolor=ANN_BLUE, lw=1.2, label="regulate one another"),
        Patch(facecolor="white", edgecolor=ANN_GREEN, lw=1.2, label="cooperate"),
        Patch(facecolor="white", edgecolor=ANN_ORANGE, lw=1.2, label="same TF family"),
        Patch(facecolor="white", edgecolor=ANN_GREY, lw=1.2, label="uncharacterized"),
    ]
    ax_ann_leg.legend(
        handles=ann_handles,
        title="TF annotation",
        loc="upper left",
        frameon=False,
        fontsize=8.2,
        title_fontsize=9.2,
        handlelength=1.1,
        handletextpad=0.45,
    )

    fig.savefig(out_dir / "plot.png", dpi=220)
    plt.close(fig)

    metrics = {
        "n_tf_orfs": n_tfs,
        "n_nmf_programs": n_progs,
        "n_annotated_groups_plotted": 10,
        "gfp_mcherry_strongly_correlated": bool(gfp_mcherry_r > 0.5),
        "cdx1_cdx2_hdx_positively_correlated": bool(cdx1_cdx2_hdx_r > 0.3),
        "esrrb_nanog_positively_correlated": bool(esrrb_nanog_r > 0.3),
        "klf17_klf_activators_positively_correlated": bool(klf17_klf_r > 0.3),
        "dmrta2_tbxt_positively_correlated": bool(dmrta2_tbxt_r > 0.3),
        "pax2_pax5_positively_correlated": bool(pax2_pax5_r > 0.3),
        "gfp_mcherry_pearson_r": round(gfp_mcherry_r, 4),
        "cdx1_cdx2_hdx_mean_r": round(cdx1_cdx2_hdx_r, 4),
        "esrrb_nanog_pearson_r": round(esrrb_nanog_r, 4),
        "klf17_klf_activators_mean_r": round(klf17_klf_r, 4),
        "dmrta2_tbxt_pearson_r": round(dmrta2_tbxt_r, 4),
        "pax2_pax5_pearson_r": round(pax2_pax5_r, 4),
        "cdx1_hdx_r": round(max_pair_r("CDX1", "HDX"), 4),
        "cdx2_hdx_r": round(max_pair_r("CDX2", "HDX"), 4),
        "cdx1_cdx2_r": round(max_pair_r("CDX1", "CDX2"), 4),
        "box_b_nmf_order_range": [b_lo + 1, b_hi + 1],
        "box_c_nmf_order_range": [c_lo + 1, c_hi + 1],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
