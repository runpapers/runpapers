# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26", "pyBigWig>=0.3.22", "h5py>=3.10", "matplotlib>=3.8"]
# ///
"""Figure 6B (7-modality epigenomic browser): SMYD2 locus (chr1:214,150,000-214,400,000, hg38)
across four human striatal SPN subtypes (STR D2 SMYD2, STRd D2 Striosome, STRd D2 Matrix,
STR D1D2 eSPN).

Integrates all seven published modalities from open public sources:
  1. GENCODE v46 gene models (LINC02775, SMYD2, PTPN14)
  2. Human snATAC-seq chromatin accessibility (Allen Institute HMBA BG)
  3. Human snm3C-seq CG DNA methylation (mCG, Ecker Lab / Ding et al. 2026)
  4. Human snm3C-seq non-CG DNA methylation (mCH, Ecker Lab / Ding et al. 2026)
  5. Human Paired-Tag H3K27ac active histone modification (Ren Lab)
  6. Human Paired-Tag H3K27me3 repressive histone modification (Ren Lab)
  7. Enhancer-Promoter ABC links + enhancer calls and 10-kb imputed Hi-C contact maps (.Q.cool)
     with chromatin loop calls (Ecker Lab / Ding et al. 2026)."""
import gzip
import re

import h5py
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig

from bg_epig import data_dir, out_dir, write_metrics

d = data_dir()
out = out_dir()

CHROM = "chr1"
START, END = 214_150_000, 214_400_000
START_KB, END_KB = START / 1e3, END / 1e3
SMYD2_S, SMYD2_E = 214_281_102, 214_337_131
SMYD2_S_KB, SMYD2_E_KB = SMYD2_S / 1e3, SMYD2_E / 1e3
NBINS_ATAC = 600
NBINS_MCG = 280
NBINS_MCH = 500
NBINS_HIST = 500
HIC_YMAX_KB = 97.5

# (short display label, canonical Group name, file slug, ATAC filename, hex color)
GROUPS = [
    ("STR D2 SMYD2", "STR D2 SMYD2-HTR7 SPN", "str_d2_smyd2", "STR_D2_SMYD2-HTR7_SPN.bw", "#54278f"),
    ("STRd D2 Striosome", "STRd D2 Striosome SPN", "strd_d2_striosome", "STRd_D2_Striosome_SPN.bw", "#f28e85"),
    ("STRd D2 Matrix", "STRd D2 Matrix SPN", "strd_d2_matrix", "STRd_D2_Matrix_SPN.bw", "#aec7e8"),
    ("STR D1D2 eSPN", "STR D1D2 eSPN", "str_d1d2_espn", "STR_D1D2_eSPN.bw", "#985ea8"),
]


def load_gencode_genes(gtf_path, chrom, start, end, keep_names=("LINC02775", "SMYD2", "PTPN14")):
    """Parse canonical/longest transcript exons for requested genes from GENCODE v46 GTF."""
    keep_set = set(keep_names)
    tx_meta = {}
    tx_exons = {}
    with gzip.open(gtf_path, "rt") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if parts[0] != chrom:
                continue
            feat = parts[2]
            if feat not in ("transcript", "exon"):
                continue
            s, e = int(parts[3]), int(parts[4])
            if e < start - 500_000 or s > end + 500_000:
                continue
            attr_str = parts[8]
            mg = re.search(r'gene_name "([^"]+)"', attr_str)
            if not mg or mg.group(1) not in keep_set:
                continue
            gname = mg.group(1)
            mt = re.search(r'transcript_id "([^"]+)"', attr_str)
            if not mt:
                continue
            tid = mt.group(1)
            if feat == "transcript":
                is_canonical = "Ensembl_canonical" in attr_str or "MANE_Select" in attr_str
                tx_meta[tid] = {
                    "gene": gname,
                    "strand": parts[6],
                    "start": s,
                    "end": e,
                    "span": e - s,
                    "canonical": is_canonical,
                }
            else:
                tx_exons.setdefault(tid, []).append((s, e))

    chosen = {}
    for tid, meta in tx_meta.items():
        g = meta["gene"]
        if meta["end"] < start or meta["start"] > end:
            continue
        prev = chosen.get(g)
        score = (1 if meta["canonical"] else 0, meta["span"])
        if prev is None or score > prev[0]:
            chosen[g] = (score, tid, meta, sorted(tx_exons.get(tid, [])))
    return {g: (v[2], v[3]) for g, v in chosen.items()}


def read_bw_bins(path, chrom, start, end, nbins, stat_type="mean", fill_nan=True):
    bw = pyBigWig.open(str(path))
    vals = np.array(bw.stats(chrom, start, end, nBins=nbins, type=stat_type), dtype=np.float64)
    bw.close()
    if fill_nan:
        vals = np.nan_to_num(vals, nan=0.0)
    return vals


def parse_lrtk(path, chrom):
    """Parse WashU longrange .lrtk.gz -> deduplicated list of (s1, e1, s2, e2, score)."""
    seen = set()
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith(chrom + "\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            s1, e1 = int(parts[1]), int(parts[2])
            m = re.match(r"^([^:]+):(\d+)-(\d+),([0-9eE.+-]+)$", parts[3])
            if not m or m.group(1) != chrom:
                continue
            s2, e2, score = int(m.group(2)), int(m.group(3)), float(m.group(4))
            a1, a2 = (s1, e1), (s2, e2)
            if a1 > a2:
                a1, a2 = a2, a1
            key = (a1[0], a1[1], a2[0], a2[1])
            if key in seen:
                continue
            seen.add(key)
            rows.append((a1[0], a1[1], a2[0], a2[1], score))
    return rows


def parse_enhancers(path, chrom, start, end):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith(chrom + "\t"):
                continue
            p = line.rstrip("\n").split("\t")
            s, e = int(p[1]), int(p[2])
            if e >= start and s <= end:
                rows.append((s, e, p[3] if len(p) > 3 else "intergenic"))
    return rows


def load_qcool_matrix(path, chrom, start, end, pad_bp=120_000):
    """Read 10-kb imputed Hi-C contact matrix from Salk .Q.cool HDF5 using pure h5py CSR."""
    with h5py.File(path, "r") as h5:
        chroms = [c.decode() if isinstance(c, bytes) else str(c) for c in h5["chroms/name"][:]]
        c_idx = chroms.index(chrom)
        offsets = h5["indexes/chrom_offset"][:]
        b0, b1 = int(offsets[c_idx]), int(offsets[c_idx + 1])
        bin_starts = h5["bins/start"][b0:b1]
        bin_ends = h5["bins/end"][b0:b1]
        res = int(bin_ends[0] - bin_starts[0])
        p0 = max(0, int(np.searchsorted(bin_starts, start - pad_bp, side="left")))
        p1 = min(len(bin_starts), int(np.searchsorted(bin_ends, end + pad_bp, side="right")))
        n = p1 - p0
        mat = np.zeros((n, n), dtype=np.float64)
        bin1_off = h5["indexes/bin1_offset"][:]
        for r in range(p0, p1):
            g_r = b0 + r
            ps, pe = int(bin1_off[g_r]), int(bin1_off[g_r + 1])
            if pe <= ps:
                continue
            b2 = h5["pixels/bin2_id"][ps:pe] - b0
            cnt = h5["pixels/count"][ps:pe]
            mask = (b2 >= p0) & (b2 < p1)
            cols = b2[mask] - p0
            vals = cnt[mask]
            mat[r - p0, cols] = vals
            mat[cols, r - p0] = vals
        bs = int(bin_starts[p0])
    return mat, bs, res


# 1. Load consensus cCREs (keeps backward-compatible metric)
bed = pd.read_csv(
    d / "atac_human_consensus_peaks.bed", sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"]
)
loc_peaks = bed[(bed["chr"] == CHROM) & (bed["end"] >= START) & (bed["start"] <= END)]

# 2. Load GENCODE v46 gene models
genes = load_gencode_genes(d / "gencode.v46.annotation.gtf.gz", CHROM, START, END)

# 3. Load all 7 modalities per Group
atac_sig, mcg_sig, mch_sig, ac_sig, me3_sig = {}, {}, {}, {}, {}
abc_links, enhancers, hic_mats, hic_loops = {}, {}, {}, {}
summary_rows = []

for short_lbl, canon_lbl, slug, atac_fn, _ in GROUPS:
    v_atac = read_bw_bins(d / atac_fn, CHROM, START, END, NBINS_ATAC, "max", fill_nan=True)
    v_atac_body = read_bw_bins(d / atac_fn, CHROM, SMYD2_S, SMYD2_E, 200, "mean", fill_nan=True)
    v_mcg = read_bw_bins(d / f"mcg_human_{slug}.bw", CHROM, START, END, NBINS_MCG, "mean", fill_nan=False)
    v_mcg_body = read_bw_bins(d / f"mcg_human_{slug}.bw", CHROM, SMYD2_S, SMYD2_E, 200, "mean", fill_nan=False)
    v_mch = read_bw_bins(d / f"mch_human_{slug}.bw", CHROM, START, END, NBINS_MCH, "mean", fill_nan=True)
    v_mch_body = read_bw_bins(d / f"mch_human_{slug}.bw", CHROM, SMYD2_S, SMYD2_E, 200, "mean", fill_nan=True)
    v_ac = read_bw_bins(d / f"h3k27ac_human_{slug}.bw", CHROM, START, END, NBINS_HIST, "mean", fill_nan=True)
    v_ac_body = read_bw_bins(d / f"h3k27ac_human_{slug}.bw", CHROM, SMYD2_S, SMYD2_E, 200, "mean", fill_nan=True)
    v_me3 = read_bw_bins(d / f"h3k27me3_human_{slug}.bw", CHROM, START, END, NBINS_HIST, "mean", fill_nan=True)
    v_me3_body = read_bw_bins(d / f"h3k27me3_human_{slug}.bw", CHROM, SMYD2_S, SMYD2_E, 200, "mean", fill_nan=True)

    atac_sig[slug] = v_atac
    mcg_sig[slug] = v_mcg
    mch_sig[slug] = v_mch
    ac_sig[slug] = v_ac
    me3_sig[slug] = v_me3

    # ABC links touching window
    all_abc = parse_lrtk(d / f"abc_human_{slug}.bedpe.lrtk.gz", CHROM)
    touch_abc = [r for r in all_abc if (r[1] >= START and r[0] <= END) or (r[3] >= START and r[2] <= END)]
    both_in_abc = [r for r in touch_abc if r[0] >= START and r[3] <= END]
    abc_links[slug] = touch_abc
    enh = parse_enhancers(d / f"enhancers_human_{slug}.bedcat.gz", CHROM, START, END)
    enhancers[slug] = enh

    # Hi-C contact map + visible loops
    mat, bs, res = load_qcool_matrix(d / f"hic_qcool_human_{slug}.Q.cool", CHROM, START, END)
    hic_mats[slug] = (mat, bs, res)
    all_loops = parse_lrtk(d / f"loops_human_{slug}.loop.bedpe.lrtk.gz", CHROM)
    vis_loops = []
    for s1, e1, s2, e2, sc in all_loops:
        xc = 0.25 * (s1 + e1 + s2 + e2) / 1e3
        yc = 0.25 * (s2 + e2 - s1 - e1) / 1e3
        if START_KB - 15 <= xc <= END_KB + 15 and yc <= HIC_YMAX_KB + 10:
            vis_loops.append((s1, e1, s2, e2, sc, xc, yc))
    hic_loops[slug] = vis_loops

    # Quantitative Hi-C contact inside SMYD2 domain (off-diagonal k>=1 within SMYD2 gene body bins)
    s0 = max(0, (SMYD2_S - bs) // res)
    s1 = min(mat.shape[0], (SMYD2_E - bs) // res + 1)
    sm_sub = mat[s0:s1, s0:s1]
    sm_tri = sm_sub[np.triu_indices_from(sm_sub, k=1)]
    # Longer-range SMYD2-centered pyramid (bins covering 214.20-214.35 Mb, distance 30-70 kb)
    p_lo = max(0, (214_200_000 - bs) // res)
    p_hi = min(mat.shape[0], (214_350_000 - bs) // res)
    pyr_vals = []
    for ii in range(p_lo, p_hi):
        for jj in range(ii + 3, min(p_hi, ii + 8)):
            pyr_vals.append(mat[ii, jj])

    summary_rows.append({
        "group": canon_lbl,
        "short_label": short_lbl,
        "max_atac": float(v_atac.max()),
        "mean_atac": float(v_atac.mean()),
        "body_mean_atac": float(v_atac_body.mean()),
        "body_mean_mcg": float(np.nanmean(v_mcg_body)),
        "body_mean_mch": float(v_mch_body.mean()),
        "body_mean_h3k27ac": float(v_ac_body.mean()),
        "body_mean_h3k27me3": float(v_me3_body.mean()),
        "n_abc_links_touching": int(len(touch_abc)),
        "n_abc_links_in_locus": int(len(both_in_abc)),
        "n_enhancers_in_locus": int(len(enh)),
        "hic_smyd2_body_offdiag_mean": float(sm_tri.mean()) if len(sm_tri) else 0.0,
        "hic_smyd2_pyramid_mean": float(np.mean(pyr_vals)) if pyr_vals else 0.0,
        "n_hic_loops_visible": int(len(vis_loops)),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(out / "fig6b_smyd2_epigenome_summary.csv", index=False)
# Keep legacy CSV filename too for backward compatibility
summary_df[["group", "max_atac", "mean_atac"]].to_csv(out / "fig6b_smyd2_atac_summary.csv", index=False)

# ---- Plot full 7-modality Figure 6B matching published layout ----
fig = plt.figure(figsize=(6.8, 12.2), dpi=220, facecolor="white")

# Vertical layout coordinates (figure fraction, bottom to top)
LEFT, RIGHT = 0.055, 0.905
WIDTH = RIGHT - LEFT
SWATCH_W = 0.014

# Panel vertical bands: (y_bottom, height) from top to bottom
bands = {
    "ruler": (0.952, 0.032),
    "genes": (0.900, 0.052),
    "atac": (0.822, 0.072),
    "mcg": (0.744, 0.072),
    "mch": (0.666, 0.072),
    "h3k27ac": (0.588, 0.072),
    "h3k27me3": (0.510, 0.072),
    "ep": (0.394, 0.110),
    "hic0": (0.296, 0.092),
    "hic1": (0.204, 0.092),
    "hic2": (0.112, 0.092),
    "hic3": (0.020, 0.092),
}

# Continuous soft yellow highlight over SMYD2 gene body BEHIND track axes (zorder=0.5 < ax zorder=3)
sm_x0 = LEFT + WIDTH * ((SMYD2_S_KB - START_KB) / (END_KB - START_KB))
sm_x1 = LEFT + WIDTH * ((SMYD2_E_KB - START_KB) / (END_KB - START_KB))
hl_y0 = bands["ep"][0]
hl_y1 = bands["genes"][0] + bands["genes"][1]
fig.patches.append(
    Rectangle(
        (sm_x0, hl_y0), sm_x1 - sm_x0, hl_y1 - hl_y0,
        transform=fig.transFigure, facecolor="#faf0b4", edgecolor="#c8bc76",
        linewidth=0.45, alpha=0.68, zorder=0.5,
    )
)

# 1. Genomic ruler at top
ax_r = fig.add_axes([LEFT, bands["ruler"][0], WIDTH, bands["ruler"][1]], frameon=False)
ax_r.set_zorder(3)
ax_r.set_xlim(START_KB, END_KB)
ax_r.set_ylim(0, 1)
ax_r.plot([START_KB, END_KB], [0.08, 0.08], color="#111111", lw=0.9)
ax_r.text(0.5 * (START_KB + END_KB), 0.72, "chr1", ha="center", va="center", fontsize=11.0, color="#111111")
ax_r.text(START_KB + 12, 0.42, "214,150", ha="left", va="center", fontsize=10.5, color="#111111")
ax_r.text(END_KB, 0.42, "214,400 Kb", ha="right", va="center", fontsize=10.5, color="#111111")
ax_r.set_xticks([])
ax_r.set_yticks([])

# 2. Gene models (LINC02775, SMYD2, PTPN14)
ax_g = fig.add_axes([LEFT, bands["genes"][0], WIDTH, bands["genes"][1]], frameon=False)
ax_g.set_zorder(3)
ax_g.patch.set_alpha(0.0)
ax_g.set_xlim(START_KB, END_KB)
ax_g.set_ylim(0, 1)
gene_layout = [
    ("LINC02775", 0.78, "right"),
    ("SMYD2", 0.78, "right"),
    ("PTPN14", 0.25, "above"),
]
for gname, y_row, lbl_mode in gene_layout:
    if gname not in genes:
        continue
    meta, exons = genes[gname]
    gs_kb = max(meta["start"], START) / 1e3
    ge_kb = min(meta["end"], END) / 1e3
    ax_g.plot([gs_kb, ge_kb], [y_row, y_row], color="#2c4478", lw=1.1, zorder=3)
    # Strand chevrons
    step_kb = 2.6
    arr_ch = ">" if meta["strand"] == "+" else "<"
    pos = gs_kb + 1.5
    while pos < ge_kb - 1.0:
        ax_g.text(pos, y_row, arr_ch, ha="center", va="center", fontsize=5.2, color="#2c4478", zorder=4)
        pos += step_kb
    for es, ee in exons:
        if ee < START or es > END:
            continue
        es_kb = max(es, START) / 1e3
        ee_kb = min(ee, END) / 1e3
        # Render long 3' UTR exons slim (half height) as in genome browsers
        ex_h = 0.08 if (ee - es) > 3000 else 0.17
        ax_g.add_patch(
            Rectangle(
                (es_kb, y_row - 0.5 * ex_h), max(ee_kb - es_kb, 0.6), ex_h,
                facecolor="#2c4478", edgecolor="none", zorder=5,
            )
        )
    if lbl_mode == "right":
        style = "italic" if gname == "SMYD2" else "normal"
        ax_g.text(ge_kb + 2.2, y_row, gname, ha="left", va="center", fontsize=9.8, style=style, color="#111111", zorder=6)
    else:
        ax_g.text(0.5 * (gs_kb + ge_kb) + 12, y_row + 0.22, gname, ha="center", va="bottom", fontsize=9.8, style="italic", color="#111111", zorder=6)
ax_g.set_xticks([])
ax_g.set_yticks([])


def draw_1d_block(band_key, sig_dict, nbins, ymax, right_label, is_meth_cg=False):
    yb, h = bands[band_key]
    sub_h = h / 4.0
    xs_kb = np.linspace(START_KB, END_KB, nbins)
    for idx, (_, _, slug, _, col) in enumerate(GROUPS):
        y0 = yb + (3 - idx) * sub_h
        ax = fig.add_axes([LEFT, y0, WIDTH, sub_h], frameon=False)
        ax.set_zorder(3)
        ax.patch.set_alpha(0.0)
        vals = sig_dict[slug]
        if is_meth_cg:
            v_plot = np.where(np.isnan(vals), 0.0, np.clip(vals, 0.0, ymax))
            ax.fill_between(xs_kb, 0.0, v_plot, color=col, lw=0.0, zorder=3)
        else:
            v_plot = np.clip(vals, 0.0, ymax)
            ax.fill_between(xs_kb, 0.0, v_plot, color=col, lw=0.0, alpha=0.98, zorder=3)
        ax.axhline(0.0, color="#aaaaaa", lw=0.35, zorder=2)
        ax.set_xlim(START_KB, END_KB)
        ax.set_ylim(0.0, ymax)
        ax.set_xticks([])
        ax.set_yticks([])
        # Small Group color swatch on left margin
        fig.patches.append(
            Rectangle(
                (LEFT - SWATCH_W - 0.004, y0 + sub_h * 0.14), SWATCH_W, sub_h * 0.72,
                transform=fig.transFigure, facecolor=col, edgecolor="#333333", linewidth=0.35, zorder=6,
            )
        )
    # Crisp enclosing frame around all 4 subtype tracks
    fig.patches.append(
        Rectangle(
            (LEFT, yb), WIDTH, h,
            transform=fig.transFigure, facecolor="none", edgecolor="#222222", linewidth=0.75, zorder=8,
        )
    )
    if right_label:
        fig.text(
            RIGHT + 0.022, yb + 0.5 * h, right_label,
            ha="center", va="center", rotation=-90, fontsize=10.5, color="#111111",
        )


# 3-7. Five 1D epigenomic track blocks
atac_ymax = 4.6
draw_1d_block("atac", atac_sig, NBINS_ATAC, ymax=atac_ymax, right_label="ATAC")
draw_1d_block("mcg", mcg_sig, NBINS_MCG, ymax=1.02, right_label="mCG", is_meth_cg=True)
draw_1d_block("mch", mch_sig, NBINS_MCH, ymax=0.185, right_label="mCH")
ac_ymax = max(float(ac_sig["str_d2_smyd2"].max()) * 1.04, 3.4)
me3_ymax = max(float(me3_sig["strd_d2_striosome"].max()) * 1.06, 2.1)
draw_1d_block("h3k27ac", ac_sig, NBINS_HIST, ymax=ac_ymax, right_label="ac")
draw_1d_block("h3k27me3", me3_sig, NBINS_HIST, ymax=me3_ymax, right_label="me3")

# Outer H3K27 label spanning ac + me3
h3k27_y0 = bands["h3k27me3"][0]
h3k27_y1 = bands["h3k27ac"][0] + bands["h3k27ac"][1]
fig.text(
    RIGHT + 0.056, 0.5 * (h3k27_y0 + h3k27_y1), "H3K27",
    ha="center", va="center", rotation=-90, fontsize=10.8, color="#111111",
)

# 8. Enhancer-Promoter ABC arcs + enhancer ticks (4 sub-rows inside 1 framed box)
ep_yb, ep_h = bands["ep"]
ep_sub_h = ep_h / 4.0
ENH_COLORS = {"promoter": "#a50f15", "genic": "#386cb0", "intergenic": "#2b5c8f"}
for idx, (_, _, slug, _, col) in enumerate(GROUPS):
    y0 = ep_yb + (3 - idx) * ep_sub_h
    ax = fig.add_axes([LEFT, y0, WIDTH, ep_sub_h], frameon=False)
    ax.set_zorder(3)
    ax.patch.set_alpha(0.0)
    ax.set_xlim(START_KB, END_KB)
    ax.set_ylim(-1.05, 0.22)
    # Thin horizontal baseline & enhancer tick bar
    ax.axhline(0.0, color="#666666", lw=0.45, zorder=2)
    for es, ee, cat in enhancers[slug]:
        ec = ENH_COLORS.get(cat, "#386cb0")
        es_kb, ee_kb = max(es, START) / 1e3, min(ee, END) / 1e3
        ax.add_patch(
            Rectangle(
                (es_kb, 0.02), max(ee_kb - es_kb, 0.7), 0.14,
                facecolor=ec, edgecolor="none", zorder=4,
            )
        )
    # Draw ABC arcs hanging downward (concave up, matching WashU Epigenome Browser)
    t = np.linspace(0.0, np.pi, 100)
    # Sort lower scores first so strong red arcs render on top
    for s1, e1, s2, e2, sc in sorted(abc_links[slug], key=lambda r: r[4]):
        x1 = 0.5 * (s1 + e1) / 1e3
        x2 = 0.5 * (s2 + e2) / 1e3
        mid = 0.5 * (x1 + x2)
        half = 0.5 * abs(x2 - x1)
        if half < 0.1:
            continue
        # Smooth depth scaling: short arcs shallow, long arcs fill sub-row depth
        depth = min(0.95, 0.22 + 0.73 * (half / 120.0) ** 0.45)
        ax_x = mid - half * np.cos(t)
        ax_y = -depth * np.sin(t)
        arc_col = "#9e0b0f" if sc >= 0.048 else "#1b7837"
        lw = 0.95 if sc >= 0.048 else 0.78
        ax.plot(ax_x, ax_y, color=arc_col, lw=lw, alpha=0.92, zorder=5 if sc >= 0.048 else 3, clip_on=True)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.patches.append(
        Rectangle(
            (LEFT - SWATCH_W - 0.004, y0 + ep_sub_h * 0.14), SWATCH_W, ep_sub_h * 0.72,
            transform=fig.transFigure, facecolor=col, edgecolor="#333333", linewidth=0.35, zorder=6,
        )
    )

fig.patches.append(
    Rectangle(
        (LEFT, ep_yb), WIDTH, ep_h,
        transform=fig.transFigure, facecolor="none", edgecolor="#222222", linewidth=0.75, zorder=8,
    )
)
fig.text(
    RIGHT + 0.032, ep_yb + 0.5 * ep_h, "Enhancer-\nPromoter",
    ha="center", va="center", rotation=-90, fontsize=10.2, color="#111111", linespacing=1.05,
)

# 9. Hi-C 10-kb contact maps (.Q.cool) + chromatin loops (loop.bedpe)
base_cmap = plt.get_cmap("RdYlBu_r")
hic_cmap = LinearSegmentedColormap.from_list("hic_rdylbu", base_cmap(np.linspace(0.20, 1.0, 256)))

for idx, (short_lbl, _, slug, _, col) in enumerate(GROUPS):
    yb, h = bands[f"hic{idx}"]
    ax = fig.add_axes([LEFT, yb, WIDTH, h], frameon=False)
    mat, bs, res = hic_mats[slug]
    n = mat.shape[0]
    edges = (np.arange(n + 1) * res + bs) / 1e3
    J, I = np.meshgrid(edges, edges)
    Xrot = 0.5 * (I + J)
    Yrot = 0.5 * (J - I)
    Z_ma = np.ma.masked_where(np.tril(np.ones_like(mat, dtype=bool), k=-1), mat)
    ax.pcolormesh(Xrot, Yrot, Z_ma, cmap=hic_cmap, vmin=0.0032, vmax=0.0155, shading="flat", zorder=2)

    # Overlay green open diamond boxes for chromatin loops
    for s1, e1, s2, e2, sc, xc, yc in hic_loops[slug]:
        pts = np.array([
            [0.5 * (s1 + s2), 0.5 * (s2 - s1)],
            [0.5 * (s1 + e2), 0.5 * (e2 - s1)],
            [0.5 * (e1 + e2), 0.5 * (e2 - e1)],
            [0.5 * (e1 + s2), 0.5 * (s2 - e1)],
        ]) / 1e3
        ax.add_patch(Polygon(pts, closed=True, facecolor="none", edgecolor="#147a14", linewidth=0.95, zorder=5))

    ax.set_xlim(START_KB, END_KB)
    ax.set_ylim(0.0, HIC_YMAX_KB)
    ax.set_xticks([])
    ax.set_yticks([])

    # Top-left Group legend badge with colored swatch matching published Figure 6B
    badge_w = 0.28 if idx == 0 else (0.37 if idx == 1 else (0.30 if idx == 2 else 0.34))
    ax.add_patch(
        Rectangle(
            (0.008, 0.74), badge_w, 0.21,
            transform=ax.transAxes, facecolor="#e8eef3", edgecolor="#778899",
            linewidth=0.6, alpha=0.82, zorder=7,
        )
    )
    ax.add_patch(
        Rectangle(
            (0.016, 0.775), 0.062, 0.14,
            transform=ax.transAxes, facecolor=col, edgecolor="#222222",
            linewidth=0.65, zorder=8,
        )
    )
    ax.text(
        0.092, 0.845, short_lbl,
        transform=ax.transAxes, ha="left", va="center", fontsize=9.8, color="#111111", zorder=8,
    )
    # Crisp separator/border
    for sp_y in (yb, yb + h):
        fig.lines.append(
            plt.Line2D([LEFT, RIGHT], [sp_y, sp_y], transform=fig.transFigure, color="#222222", lw=0.7, zorder=9)
        )

hic_y0 = bands["hic3"][0]
hic_y1 = bands["hic0"][0] + bands["hic0"][1]
fig.patches.append(
    Rectangle(
        (LEFT, hic_y0), WIDTH, hic_y1 - hic_y0,
        transform=fig.transFigure, facecolor="none", edgecolor="#222222", linewidth=0.8, zorder=10,
    )
)
fig.text(
    RIGHT + 0.025, 0.5 * (hic_y0 + hic_y1), "HiC contact maps",
    ha="center", va="center", rotation=-90, fontsize=10.8, color="#111111",
)

fig.savefig(out / "fig6b.png", dpi=220)
plt.close(fig)

# ---- Write comprehensive metrics (preserving all existing fig6b keys + new 7-modality keys) ----
s_map = summary_df.set_index("group")
sm_g = "STR D2 SMYD2-HTR7 SPN"
st_g = "STRd D2 Striosome SPN"
ma_g = "STRd D2 Matrix SPN"
es_g = "STR D1D2 eSPN"

sm_max = float(s_map.loc[sm_g, "max_atac"])
sm_mean = float(s_map.loc[sm_g, "mean_atac"])
strio_max = float(s_map.loc[st_g, "max_atac"])
mat_max = float(s_map.loc[ma_g, "max_atac"])
espn_max = float(s_map.loc[es_g, "max_atac"])
strio_mean = float(s_map.loc[st_g, "mean_atac"])
mat_mean = float(s_map.loc[ma_g, "mean_atac"])
espn_mean = float(s_map.loc[es_g, "mean_atac"])

sm_mcg = float(s_map.loc[sm_g, "body_mean_mcg"])
st_mcg = float(s_map.loc[st_g, "body_mean_mcg"])
ma_mcg = float(s_map.loc[ma_g, "body_mean_mcg"])
es_mcg = float(s_map.loc[es_g, "body_mean_mcg"])

sm_mch = float(s_map.loc[sm_g, "body_mean_mch"])
st_mch = float(s_map.loc[st_g, "body_mean_mch"])
ma_mch = float(s_map.loc[ma_g, "body_mean_mch"])
es_mch = float(s_map.loc[es_g, "body_mean_mch"])

sm_ac = float(s_map.loc[sm_g, "body_mean_h3k27ac"])
st_ac = float(s_map.loc[st_g, "body_mean_h3k27ac"])
ma_ac = float(s_map.loc[ma_g, "body_mean_h3k27ac"])
es_ac = float(s_map.loc[es_g, "body_mean_h3k27ac"])

sm_me3 = float(s_map.loc[sm_g, "body_mean_h3k27me3"])
st_me3 = float(s_map.loc[st_g, "body_mean_h3k27me3"])
ma_me3 = float(s_map.loc[ma_g, "body_mean_h3k27me3"])
es_me3 = float(s_map.loc[es_g, "body_mean_h3k27me3"])

sm_abc = int(s_map.loc[sm_g, "n_abc_links_touching"])
st_abc = int(s_map.loc[st_g, "n_abc_links_touching"])
ma_abc = int(s_map.loc[ma_g, "n_abc_links_touching"])
es_abc = int(s_map.loc[es_g, "n_abc_links_touching"])

sm_hic = float(s_map.loc[sm_g, "hic_smyd2_body_offdiag_mean"])
st_hic = float(s_map.loc[st_g, "hic_smyd2_body_offdiag_mean"])
ma_hic = float(s_map.loc[ma_g, "hic_smyd2_body_offdiag_mean"])
es_hic = float(s_map.loc[es_g, "hic_smyd2_body_offdiag_mean"])

sm_lp = int(s_map.loc[sm_g, "n_hic_loops_visible"])
st_lp = int(s_map.loc[st_g, "n_hic_loops_visible"])
ma_lp = int(s_map.loc[ma_g, "n_hic_loops_visible"])
es_lp = int(s_map.loc[es_g, "n_hic_loops_visible"])

metrics = {
    "n_modalities_plotted": 7,
    "n_spn_groups_plotted": 4,
    "n_genes_rendered": int(len(genes)),
    "n_consensus_ccres_in_locus": int(len(loc_peaks)),
    "smyd2_max_atac": round(sm_max, 4),
    "smyd2_mean_atac": round(sm_mean, 4),
    "d2_striosome_max_atac": round(strio_max, 4),
    "d2_matrix_max_atac": round(mat_max, 4),
    "espn_max_atac": round(espn_max, 4),
    "smyd2_peak_fold_vs_d2_striosome": round(sm_max / max(strio_max, 1e-6), 4),
    "smyd2_peak_fold_vs_d2_matrix": round(sm_max / max(mat_max, 1e-6), 4),
    "smyd2_peak_fold_vs_espn": round(sm_max / max(espn_max, 1e-6), 4),
    "smyd2_mean_fold_vs_d2_striosome": round(sm_mean / max(strio_mean, 1e-6), 4),
    "smyd2_mean_fold_vs_d2_matrix": round(sm_mean / max(mat_mean, 1e-6), 4),
    "smyd2_mean_fold_vs_espn": round(sm_mean / max(espn_mean, 1e-6), 4),
    "smyd2_highest_max_and_mean_atac": bool(
        sm_max > max(strio_max, mat_max, espn_max) and sm_mean > max(strio_mean, mat_mean, espn_mean)
    ),
    "smyd2_peak_gt_2x_classical_d2": bool(
        (sm_max / max(strio_max, 1e-6) > 2.0) and (sm_max / max(mat_max, 1e-6) > 2.0)
    ),
    "smyd2_body_mcg": round(sm_mcg, 4),
    "d2_striosome_body_mcg": round(st_mcg, 4),
    "d2_matrix_body_mcg": round(ma_mcg, 4),
    "espn_body_mcg": round(es_mcg, 4),
    "smyd2_lowest_mcg_in_gene_body": bool(sm_mcg < min(st_mcg, ma_mcg, es_mcg)),
    "smyd2_mcg_hypomethylated_gt_10pct_vs_classical_d2": bool(
        (min(st_mcg, ma_mcg) - sm_mcg) > 0.10
    ),
    "smyd2_body_mch": round(sm_mch, 4),
    "d2_striosome_body_mch": round(st_mch, 4),
    "d2_matrix_body_mch": round(ma_mch, 4),
    "espn_body_mch": round(es_mch, 4),
    "smyd2_lowest_mch_in_gene_body": bool(sm_mch < min(st_mch, ma_mch, es_mch)),
    "smyd2_body_h3k27ac": round(sm_ac, 4),
    "d2_striosome_body_h3k27ac": round(st_ac, 4),
    "d2_matrix_body_h3k27ac": round(ma_ac, 4),
    "espn_body_h3k27ac": round(es_ac, 4),
    "smyd2_h3k27ac_fold_vs_classical_d2_mean": round(sm_ac / max(0.5 * (st_ac + ma_ac), 1e-6), 4),
    "smyd2_highest_h3k27ac_in_gene_body": bool(sm_ac > max(st_ac, ma_ac, es_ac)),
    "smyd2_h3k27ac_gt_5x_classical_d2": bool(
        (sm_ac / max(st_ac, 1e-6) > 5.0) and (sm_ac / max(ma_ac, 1e-6) > 5.0)
    ),
    "smyd2_body_h3k27me3": round(sm_me3, 4),
    "d2_striosome_body_h3k27me3": round(st_me3, 4),
    "d2_matrix_body_h3k27me3": round(ma_me3, 4),
    "espn_body_h3k27me3": round(es_me3, 4),
    "smyd2_lowest_h3k27me3_in_gene_body": bool(sm_me3 < min(st_me3, ma_me3, es_me3)),
    "smyd2_h3k27me3_lt_half_classical_d2": bool(
        (sm_me3 < 0.5 * st_me3) and (sm_me3 < 0.5 * ma_me3)
    ),
    "smyd2_n_abc_links": sm_abc,
    "d2_striosome_n_abc_links": st_abc,
    "d2_matrix_n_abc_links": ma_abc,
    "espn_n_abc_links": es_abc,
    "smyd2_most_abc_links": bool(sm_abc > max(st_abc, ma_abc, es_abc)),
    "smyd2_hic_domain_mean": round(sm_hic, 5),
    "d2_striosome_hic_domain_mean": round(st_hic, 5),
    "d2_matrix_hic_domain_mean": round(ma_hic, 5),
    "espn_hic_domain_mean": round(es_hic, 5),
    "smyd2_highest_hic_domain_contact": bool(sm_hic > max(st_hic, ma_hic, es_hic)),
    "smyd2_n_hic_loops": sm_lp,
    "d2_striosome_n_hic_loops": st_lp,
    "d2_matrix_n_hic_loops": ma_lp,
    "espn_n_hic_loops": es_lp,
    "smyd2_most_hic_loops": bool(sm_lp > max(st_lp, ma_lp, es_lp)),
}
write_metrics(metrics)
print(metrics)
