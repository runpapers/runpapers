# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "scipy>=1.11,<2",
#   "pandas>=2.2,<3",
#   "matplotlib>=3.8,<4",
# ]
# ///
"""Reproduce Figure 2B: Cell type-specific cell-cell communication in human striatum.

Panels (matching published Figure 2B, Linville et al., Cell 2026):
  - Left: 19-row x 2-column (in / out) normalized signaling strength strip computed
    via a clean-room MIT ligand-receptor approximation using the OmniPath CellChatDB
    protein-interaction subset (1,906 human pairs from the immutable CC-BY-4.0
    OmniPath archive) on CellBender counts from Atlas_allcells.rds (per-gene [0,1]
    scaling, balanced 1-vs-rest specificity across all 23 neuronal subtypes before
    averaging the 5 striatal-associated Inh-* subtypes into Inh GABAergic, Tukey's
    trimean, and Hill probability K_h=0.5).
  - Middle: 19 neuronal cell types x 21 ligand-receptor genes dot plot in three
    functional brackets (positive controls, outlier-enriched, striatal-associated
    signaling), showing pooled log10(CPM + 1) (color, 0-4) and single-nucleus
    Percent Expressing (dot size, 0-30%).
  - Right: Atlas_MSN.rds UMAP (218,761 nuclei) highlighting CRH+/CRHR2+ double-
    positive nuclei in deep purple (#440154), connected to the D1 outlier MSN row
    by a tapered callout wedge.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import gc
import hashlib
import json
import lzma
import resource
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _rds_reader as rds_reader  # noqa: E402

DATA_DIR = Path(os.environ.get("RP_DATA_DIR", ".")).resolve()
OUT_DIR = Path(os.environ.get("RP_OUT_DIR", "./out/fig2b")).resolve()
SEED = int(os.environ.get("RP_SEED", "42"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

NEUR_23 = [
    "D1 matrix MSN",
    "D2 matrix MSN",
    "D1 striosome MSN",
    "D2 striosome MSN",
    "D1-TAFA1 MSN",
    "D2-TAFA1 MSN",
    "D1 outlier MSN",
    "D2 outlier MSN",
    "D1 interface MSN",
    "D1/3 granular interneuron",
    "SST/NPY interneuron",
    "TAC3 interneuron",
    "PTHLH interneuron",
    "CHAT interneuron",
    "Exc-SLC17A6/TCF7L2",
    "Inh-CYP26B1",
    "Inh-GBX1/SHH",
    "Inh-NPY/PLEKHH2",
    "Inh-CCK",
    "Inh-TRDN",
    "CHAT-NGFR",
    "CTX Exc",
    "CTX Inh",
]

# (display_label_plain, display_label_mpl, member_celltypes)
ROWS_19 = [
    ("D1 matrix MSN", "D1 matrix MSN", ["D1 matrix MSN"]),
    ("D2 matrix MSN", "D2 matrix MSN", ["D2 matrix MSN"]),
    ("D1 striosome MSN", "D1 striosome MSN", ["D1 striosome MSN"]),
    ("D2 striosome MSN", "D2 striosome MSN", ["D2 striosome MSN"]),
    ("D1-TAFA1 MSN", "D1-$\\mathit{TAFA1}$ MSN", ["D1-TAFA1 MSN"]),
    ("D2-TAFA1 MSN", "D2-$\\mathit{TAFA1}$ MSN", ["D2-TAFA1 MSN"]),
    ("D1 outlier MSN", "D1 outlier MSN", ["D1 outlier MSN"]),
    ("D2 outlier MSN", "D2 outlier MSN", ["D2 outlier MSN"]),
    ("D1 interface MSN", "D1 interface MSN", ["D1 interface MSN"]),
    ("D1/3 granular int.", "D1/3 granular int.", ["D1/3 granular interneuron"]),
    ("SST/NPY interneuron", "SST/NPY interneuron", ["SST/NPY interneuron"]),
    ("TAC3 interneuron", "TAC3 interneuron", ["TAC3 interneuron"]),
    ("PTHLH interneuron", "PTHLH interneuron", ["PTHLH interneuron"]),
    ("ChAT interneuron", "ChAT interneuron", ["CHAT interneuron"]),
    ("Exc-SLC17A6/TCF7L2", "Exc-$\\mathit{SLC17A6/TCF7L2}$", ["Exc-SLC17A6/TCF7L2"]),
    (
        "Inh GABAergic",
        "Inh GABAergic",
        ["Inh-CYP26B1", "Inh-GBX1/SHH", "Inh-NPY/PLEKHH2", "Inh-CCK", "Inh-TRDN"],
    ),
    ("CHAT-NGFR", "CHAT-$\\mathit{NGFR}$", ["CHAT-NGFR"]),
    ("CTX Excitatory", "CTX Excitatory", ["CTX Exc"]),
    ("CTX Inhibitory", "CTX Inhibitory", ["CTX Inh"]),
]

DOT_GENES = [
    # positive controls (5)
    "BDNF", "NTRK2", "NPY", "NPY1R", "NPY2R",
    # outlier-enriched (6)
    "CRHR2", "CRH", "FGF2", "FGFR1", "KIT", "KITLG",
    # striatal-associated signaling (10)
    "NGF", "NGFR", "HGF", "MET", "ADCYAP1", "ADCYAP1R1", "PTGS1", "PTGER3", "EGF", "EGFR",
]

BRACKETS = [
    (0, 4, "positive\ncontrols", True),
    (5, 10, "outlier-\nenriched", True),
    (11, 20, "striatal-associated signaling", False),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_file(candidates: list[str]) -> Path:
    for rel in candidates:
        p = DATA_DIR / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found under {DATA_DIR}")


def load_omnipath_cellchatdb(xz_path: Path) -> tuple[list[dict], dict[str, int]]:
    """Parse all curated human CellChatDB ligand-receptor pairs from the immutable OmniPath xz archive."""
    all_pairs: list[dict] = []
    cat_counts: dict[str, int] = {}
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    with lzma.open(xz_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if "CellChatDB" not in (row.get("sources") or "").split(";"):
                continue
            if row.get("ncbi_tax_id_source") != "9606" or row.get("ncbi_tax_id_target") != "9606":
                continue
            s_raw = (row.get("source_genesymbol") or "").strip()
            t_raw = (row.get("target_genesymbol") or "").strip()
            s_genes = [g.strip() for g in s_raw.split("_") if g.strip()]
            t_genes = [g.strip() for g in t_raw.split("_") if g.strip()]
            if not s_genes or not t_genes:
                continue
            key = (tuple(s_genes), tuple(t_genes))
            if key in seen:
                continue
            seen.add(key)

            cat = "Unknown"
            ex_raw = row.get("extra_attrs") or ""
            if ex_raw:
                try:
                    ex = json.loads(ex_raw)
                    c_val = ex.get("CellChatDB_category")
                    if isinstance(c_val, list) and c_val:
                        cat = str(c_val[0])
                    elif c_val:
                        cat = str(c_val)
                except Exception:
                    pass
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            all_pairs.append({"s": s_genes, "t": t_genes, "cat": cat})

    return all_pairs, cat_counts


def draw_curly_brace(ax, x0: float, x1: float, y: float, height: float = 0.045, lw: float = 1.6) -> None:
    """Draw a smooth upward-pointing curly brace from x0 to x1 at baseline y (axis coords)."""
    xm = 0.5 * (x0 + x1)
    t = np.linspace(0.0, 1.0, 60)
    # Left half: x0 -> xm
    xl = x0 + (xm - x0) * t
    yl = y + height * (0.5 - 0.5 * np.cos(np.pi * t))
    # Add subtle pinched center peak
    yl = y + height * (0.45 * np.sin(0.5 * np.pi * t) + 0.55 * (t ** 3))
    xr = xm + (x1 - xm) * t
    yr = yl[::-1]
    ax.plot(np.concatenate([xl, xr]), np.concatenate([yl, yr]), color="#111111", lw=lw, clip_on=False)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    allcells_path = _find_file(["Atlas_allcells.rds", "human_atlas/Atlas_allcells.rds"])
    msn_path = _find_file(["Atlas_MSN.rds", "human_atlas/Atlas_MSN.rds"])
    omnipath_path = _find_file([
        "omnipath_webservice_interactions__20230728-20250813.tsv.xz",
        "omnipath_cellchatdb_interactions.tsv.xz",
    ])

    # 1. Load immutable CellChatDB human ligand-receptor interactions (default full CellChatDB.human)
    cc_pairs, cat_counts = load_omnipath_cellchatdb(omnipath_path)
    lr_genes = sorted(set(g for p in cc_pairs for g in p["s"] + p["t"]))
    needed_genes = sorted(set(lr_genes) | set(DOT_GENES))

    # 2. Load Atlas_allcells.rds counts + metadata for the 23 neuronal populations
    all_rds = rds_reader.read_seurat_v5_rds(allcells_path, layers=("counts",), reductions=(), load_meta=True)
    md_a = all_rds["meta"]
    feats_a = all_rds["features"]
    fmap_a = {g: i for i, g in enumerate(feats_a)}
    cnt_a = all_rds["layers"]["counts"]
    ct_a = md_a["Celltype"].astype(str).to_numpy()

    ct_to_i = {c: i for i, c in enumerate(NEUR_23)}
    cell_ct_i = np.array([ct_to_i.get(c, -1) for c in ct_a], dtype=np.int32)
    keep_c = np.where(cell_ct_i >= 0)[0]
    cell_ct_kept = cell_ct_i[keep_c]
    n_neur_cells = int(len(keep_c))

    sub_csc = cnt_a[:, keep_c]
    lib_kept = np.asarray(sub_csc.sum(axis=0)).ravel().astype(np.float64)

    found_genes = [g for g in needed_genes if g in fmap_a]
    g_idx = np.array([fmap_a[g] for g in found_genes], dtype=np.int32)
    g_pos = {g: i for i, g in enumerate(found_genes)}

    # Extract raw counts for all needed genes across the 23 neuronal populations
    X_raw = sub_csc.tocsr()[g_idx, :].toarray().T.astype(np.float32)  # (n_neur, n_found_genes)
    del all_rds, cnt_a, sub_csc
    gc.collect()

    # 2a. Middle panel: 19 x 21 dot plot (pooled log10(CPM + 1) on 0-4 scale, matching published LogCPM colorbar, plus log2(CPM+1))
    dot_pos = np.array([g_pos[g] for g in DOT_GENES], dtype=np.int32)
    n19 = len(ROWS_19)
    n_dot = len(DOT_GENES)
    log10cpm_mat = np.zeros((n19, n_dot), dtype=np.float64)
    log2cpm_mat = np.zeros((n19, n_dot), dtype=np.float64)
    pct_mat = np.zeros((n19, n_dot), dtype=np.float64)
    row_n_cells = np.zeros(n19, dtype=np.int64)
    idx_19 = [[ct_to_i[m] for m in members] for _, _, members in ROWS_19]

    for r_i, mem_idx in enumerate(idx_19):
        mask = np.isin(cell_ct_kept, mem_idx)
        row_n_cells[r_i] = int(mask.sum())
        tot_umi = float(lib_kept[mask].sum())
        sub_dot = X_raw[mask][:, dot_pos]
        g_sums = sub_dot.sum(axis=0, dtype=np.float64)
        cpm = g_sums / max(tot_umi, 1.0) * 1e6
        log10cpm_mat[r_i] = np.log10(cpm + 1.0)
        log2cpm_mat[r_i] = np.log2(cpm + 1.0)
        pct_mat[r_i] = (sub_dot > 0).mean(axis=0) * 100.0

    # 2b. Left panel: Clean-room ligand-receptor approximation using the OmniPath CellChatDB protein-interaction subset
    # log1p(CP10K) normalized per cell, then per-gene max-scaled to [0, 1]
    X_log = np.log1p(X_raw / np.maximum(lib_kept[:, None], 1.0) * 1e4).astype(np.float32)
    del X_raw
    gc.collect()
    g_max = np.maximum(X_log.max(axis=0), 1e-8)
    X_sc = X_log / g_max[None, :]

    n23 = len(NEUR_23)
    n_fg = len(found_genes)
    E_mean = np.zeros((n23, n_fg), dtype=np.float64)
    E_trimean = np.zeros((n23, n_fg), dtype=np.float64)
    for i in range(n23):
        m = cell_ct_kept == i
        E_mean[i] = X_log[m].mean(axis=0)
        q25, q50, q75 = np.percentile(X_sc[m], [25, 50, 75], axis=0)
        E_trimean[i] = 0.25 * q25 + 0.50 * q50 + 0.25 * q75
    del X_log, X_sc
    gc.collect()

    # Balanced 1-vs-rest specificity (identifyOverExpressedGenes equivalent): log2FC > 1.0
    other_bal = (E_mean.sum(axis=0, keepdims=True) - E_mean) / (n23 - 1)
    lfc_bal = np.log2((E_mean + 0.01) / (other_bal + 0.01))
    oe_mask = lfc_bal > 1.0

    W23 = np.zeros((n23, n23), dtype=np.float64)
    n_active_pairs = 0
    for p in cc_pairs:
        if not (all(g in g_pos for g in p["s"]) and all(g in g_pos for g in p["t"])):
            continue
        L = np.ones(n23, dtype=np.float64)
        mL = np.ones(n23, dtype=bool)
        for g in p["s"]:
            L *= E_trimean[:, g_pos[g]]
            mL &= oe_mask[:, g_pos[g]]
        L = np.where(mL, L ** (1.0 / len(p["s"])), 0.0)

        R = np.ones(n23, dtype=np.float64)
        mR = np.ones(n23, dtype=bool)
        for g in p["t"]:
            R *= E_trimean[:, g_pos[g]]
            mR &= oe_mask[:, g_pos[g]]
        R = np.where(mR, R ** (1.0 / len(p["t"])), 0.0)

        prod = np.outer(L, R)
        if prod.max() > 0.0:
            n_active_pairs += 1
            W23 += prod / (0.5 + prod)

    w_out23 = W23.sum(axis=1)
    w_in23 = W23.sum(axis=0)
    # Collapse 5 striatal-associated Inh-* subtypes into Inh GABAergic by mean so each displayed row has comparable per-subtype scale
    w_out19 = np.array([w_out23[ix].mean() for ix in idx_19], dtype=np.float64)
    w_in19 = np.array([w_in23[ix].mean() for ix in idx_19], dtype=np.float64)
    w_out19 /= max(w_out19.sum(), 1e-12)
    w_in19 /= max(w_in19.sum(), 1e-12)

    # Also record sum-collapsed variant for transparency in CSV
    w_out19_sum = np.array([w_out23[ix].sum() for ix in idx_19], dtype=np.float64)
    w_in19_sum = np.array([w_in23[ix].sum() for ix in idx_19], dtype=np.float64)
    w_out19_sum /= max(w_out19_sum.sum(), 1e-12)
    w_in19_sum /= max(w_in19_sum.sum(), 1e-12)

    # 3. Right inset: CRH & CRHR2 co-expression on Atlas_MSN.rds UMAP
    msn_rds = rds_reader.read_seurat_v5_rds(msn_path, layers=("counts",), reductions=("umap",), load_meta=True)
    msn_meta = msn_rds["meta"]
    umap_obj = msn_rds["reductions"]["umap"]
    msn_umap = np.asarray(umap_obj["embeddings"] if isinstance(umap_obj, dict) else umap_obj, dtype=np.float32)
    msn_feats = msn_rds["features"]
    msn_fmap = {g: i for i, g in enumerate(msn_feats)}
    msn_cnt = msn_rds["layers"]["counts"].tocsr()

    crh_expr = np.asarray(msn_cnt[msn_fmap["CRH"], :].toarray()).ravel()
    crhr2_expr = np.asarray(msn_cnt[msn_fmap["CRHR2"], :].toarray()).ravel()
    coexp_mask = (crh_expr > 0) & (crhr2_expr > 0)
    msn_ct = msn_meta["Celltype"].astype(str).to_numpy()
    n_msn_total = int(len(msn_ct))
    n_coexp_total = int(coexp_mask.sum())

    coexp_rows = []
    for ct_name in sorted(np.unique(msn_ct)):
        m_ct = msn_ct == ct_name
        n_ct = int(m_ct.sum())
        n_co = int((m_ct & coexp_mask).sum())
        coexp_rows.append({
            "celltype": ct_name,
            "n_nuclei": n_ct,
            "n_crh_pos": int((m_ct & (crh_expr > 0)).sum()),
            "n_crhr2_pos": int((m_ct & (crhr2_expr > 0)).sum()),
            "n_crh_crhr2_double_pos": n_co,
            "pct_crh_crhr2_double_pos": round(100.0 * n_co / max(n_ct, 1), 4),
        })
    coexp_df = pd.DataFrame(coexp_rows).sort_values("n_crh_crhr2_double_pos", ascending=False)
    del msn_rds, msn_cnt
    gc.collect()

    # 4. Save CSV tables
    cc_df = pd.DataFrame({
        "celltype": [r[0] for r in ROWS_19],
        "n_nuclei": row_n_cells,
        "in_strength_norm": np.round(w_in19, 6),
        "out_strength_norm": np.round(w_out19, 6),
        "in_strength_norm_sum_collapse": np.round(w_in19_sum, 6),
        "out_strength_norm_sum_collapse": np.round(w_out19_sum, 6),
    })
    cc_df.to_csv(OUT_DIR / "fig2b_cellchat_strength.csv", index=False)

    dot_rows = []
    for r_i, (lbl_plain, _, _) in enumerate(ROWS_19):
        for c_i, g in enumerate(DOT_GENES):
            dot_rows.append({
                "celltype": lbl_plain,
                "gene": g,
                "log10_cpm_plus1": round(float(log10cpm_mat[r_i, c_i]), 4),
                "log2_cpm_plus1": round(float(log2cpm_mat[r_i, c_i]), 4),
                "pct_expressing": round(float(pct_mat[r_i, c_i]), 4),
            })
    pd.DataFrame(dot_rows).to_csv(OUT_DIR / "fig2b_lr_dotplot.csv", index=False)
    coexp_df.to_csv(OUT_DIR / "fig2b_crh_crhr2_summary.csv", index=False)

    # 5. Render publication-grade Figure 2B
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(11.6, 8.2), dpi=300, facecolor="white")

    # Panel geometry (figure coordinates; bottom margin leaves room for 1-line method footnote)
    y_bot, y_h = 0.062, 0.658
    x_cc, w_cc = 0.195, 0.048
    x_dot, w_dot = 0.253, 0.515
    x_right = 0.790

    # Panel letter + Title
    fig.text(0.015, 0.965, "B", fontsize=16.0, fontweight="bold", va="top", ha="left", color="#111111")
    fig.text(0.095, 0.960, "Cell type-specific cell-cell communication", fontsize=15.0, fontweight="normal", va="top", ha="left", color="#111111")

    # 5a. CellChat in/out colorbar above strip
    cc_cmap = mcolors.LinearSegmentedColormap.from_list(
        "cellchat_indigo", ["#ffffff", "#e5e5f7", "#a5a7dd", "#6569bd", "#34399b", "#1e227a"]
    )
    ax_cc_cb = fig.add_axes([0.072, 0.785, 0.076, 0.028])
    sm_cc = plt.cm.ScalarMappable(cmap=cc_cmap, norm=mcolors.Normalize(vmin=0.0, vmax=0.20))
    cb_cc = fig.colorbar(sm_cc, cax=ax_cc_cb, orientation="horizontal")
    cb_cc.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20])
    cb_cc.set_ticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
    ax_cc_cb.tick_params(axis="x", labelsize=7.5, length=2.5, pad=2, rotation=90)
    ax_cc_cb.set_title("interaction\nstrength (norm.)", fontsize=9.2, pad=5, color="#111111")
    for sp in ax_cc_cb.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.1)

    # 5b. Left CellChat in/out strip
    ax_cc = fig.add_axes([x_cc, y_bot, w_cc, y_h])
    mat_cc = np.column_stack([w_in19, w_out19])
    ax_cc.imshow(mat_cc, aspect="auto", cmap=cc_cmap, vmin=0.0, vmax=0.20, interpolation="nearest")
    ax_cc.set_xticks([0, 1])
    ax_cc.set_xticklabels(["in", "out"], fontsize=10.5, rotation=45, ha="left")
    ax_cc.xaxis.tick_top()
    ax_cc.tick_params(axis="x", length=0, pad=2)
    ax_cc.set_yticks(np.arange(n19))
    ax_cc.set_yticklabels([r[1] for r in ROWS_19], fontsize=9.8)
    ax_cc.tick_params(axis="y", length=0, pad=4)
    # Subtle cell gridlines inside strip
    ax_cc.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax_cc.set_yticks(np.arange(-0.5, n19, 1), minor=True)
    ax_cc.grid(which="minor", color="#8c8c9e", linewidth=0.5)
    ax_cc.tick_params(which="minor", length=0)
    for sp in ax_cc.spines.values():
        sp.set_edgecolor("#111111")
        sp.set_linewidth(1.5)

    # 5c. Middle 19 x 21 L-R dot plot
    ax_dot = fig.add_axes([x_dot, y_bot, w_dot, y_h])
    reds_cmap = mcolors.LinearSegmentedColormap.from_list(
        "fig2b_reds", ["#f7f7f7", "#fee0d2", "#fc9272", "#ef3b2c", "#cb181d", "#99000d"]
    )
    norm_lc = mcolors.Normalize(vmin=0.0, vmax=4.0)

    xs, ys, cs, ss = [], [], [], []
    for r_i in range(n19):
        for c_i in range(n_dot):
            xs.append(c_i)
            ys.append(r_i)
            cs.append(float(np.clip(log10cpm_mat[r_i, c_i], 0.0, 4.0)))
            pct_clip = float(np.clip(pct_mat[r_i, c_i], 0.0, 30.0))
            ss.append(12.0 + (pct_clip / 30.0) * 205.0)

    ax_dot.scatter(xs, ys, c=cs, s=ss, cmap=reds_cmap, norm=norm_lc, edgecolors="none", zorder=3)
    ax_dot.set_xlim(-0.7, n_dot - 0.3)
    ax_dot.set_ylim(n19 - 0.5, -0.5)
    ax_dot.set_xticks(np.arange(n_dot))
    ax_dot.set_xticklabels([f"$\\mathit{{{g}}}$" for g in DOT_GENES], fontsize=9.6, rotation=90, ha="center")
    ax_dot.xaxis.tick_top()
    ax_dot.tick_params(axis="x", length=3.0, width=0.8, pad=3)
    ax_dot.set_yticks(np.arange(n19))
    ax_dot.set_yticklabels([])
    ax_dot.tick_params(axis="y", length=3.0, width=0.8)
    for sp in ax_dot.spines.values():
        sp.set_edgecolor("#333333")
        sp.set_linewidth(0.85)

    # Top functional brackets above gene names
    ax_brk = fig.add_axes([x_dot, y_bot + y_h + 0.105, w_dot, 0.085])
    ax_brk.set_xlim(-0.7, n_dot - 0.3)
    ax_brk.set_ylim(0.0, 1.0)
    ax_brk.axis("off")
    for x0, x1, title, use_brace in BRACKETS:
        if use_brace:
            draw_curly_brace(ax_brk, x0 - 0.25, x1 + 0.25, y=0.05, height=0.14, lw=1.7)
        else:
            ax_brk.plot([x0 - 0.2, x1 + 0.2], [0.18, 0.18], color="#111111", lw=1.5, clip_on=False)
        ax_brk.text(
            0.5 * (x0 + x1),
            0.30,
            title,
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#111111",
            linespacing=1.1,
        )

    # 5d. Right top legends: LogCPM colorbar + Percent Expressing dot sizes
    ax_lc_cb = fig.add_axes([x_right + 0.015, 0.615, 0.024, 0.180])
    sm_lc = plt.cm.ScalarMappable(cmap=reds_cmap, norm=norm_lc)
    cb_lc = fig.colorbar(sm_lc, cax=ax_lc_cb, orientation="vertical")
    cb_lc.set_ticks([0, 1, 2, 3, 4])
    ax_lc_cb.tick_params(labelsize=9.0, length=0, pad=5)
    ax_lc_cb.set_title("LogCPM", fontsize=10.0, pad=8, loc="left")
    for sp in ax_lc_cb.spines.values():
        sp.set_visible(False)

    ax_sz = fig.add_axes([x_right + 0.075, 0.595, 0.125, 0.215])
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)
    ax_sz.axis("off")
    ax_sz.text(0.05, 0.96, "Percent\nExpressing", fontsize=10.0, va="top", ha="left", linespacing=1.1)
    for idx_s, pct_val in enumerate([0, 10, 20, 30]):
        yy = 0.64 - idx_s * 0.19
        sz = 12.0 + (pct_val / 30.0) * 205.0
        ax_sz.scatter([0.26], [yy], s=[sz], color="#111111", edgecolors="none")
        ax_sz.text(0.46, yy, f"{pct_val}", fontsize=9.0, va="center", ha="left", color="#111111")

    # 5e. Right bottom CRH/CRHR2 MSN UMAP inset
    ax_umap = fig.add_axes([x_right - 0.005, 0.285, 0.195, 0.265])
    bg_idx = np.where(~coexp_mask)[0]
    fg_idx = np.where(coexp_mask)[0]
    # Subsample background deterministically only if desired? No — plot all 218k rasterized for exact density!
    perm_bg = rng.permutation(bg_idx)
    ax_umap.scatter(
        msn_umap[perm_bg, 0],
        msn_umap[perm_bg, 1],
        s=0.45,
        c="#d6d6d8",
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )
    ax_umap.scatter(
        msn_umap[fg_idx, 0],
        msn_umap[fg_idx, 1],
        s=5.5,
        c="#440154",
        edgecolors="none",
        alpha=0.92,
        rasterized=True,
        zorder=3,
    )
    x_min, x_max = float(msn_umap[:, 0].min()), float(msn_umap[:, 0].max())
    y_min, y_max = float(msn_umap[:, 1].min()), float(msn_umap[:, 1].max())
    xr, yr = x_max - x_min, y_max - y_min
    ax_umap.set_xlim(x_min - 0.06 * xr, x_max + 0.06 * xr)
    ax_umap.set_ylim(y_min - 0.08 * yr, y_max + 0.06 * yr)
    ax_umap.set_aspect("equal", adjustable="box")
    ax_umap.axis("off")

    # Compact UMAP1/UMAP2 arrow glyph in lower-right corner of UMAP inset
    ax0, ay0 = x_min + 0.62 * xr, y_min + 0.08 * yr
    alen_x, alen_y = 0.25 * xr, 0.22 * yr
    ax_umap.annotate(
        "", xy=(ax0 + alen_x, ay0), xytext=(ax0, ay0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color="#222222", lw=0.9),
    )
    ax_umap.annotate(
        "", xy=(ax0, ay0 + alen_y), xytext=(ax0, ay0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color="#222222", lw=0.9),
    )
    ax_umap.text(ax0 + 0.5 * alen_x, ay0 - 0.03 * yr, "UMAP1", ha="center", va="top", fontsize=7.5, color="#222222")
    ax_umap.text(ax0 - 0.03 * xr, ay0 + 0.5 * alen_y, "UMAP2", ha="right", va="center", rotation=90, fontsize=7.5, color="#222222")

    # CRH/CRHR2 legend below UMAP
    fig.text(x_right + 0.056, 0.258, "\u25cf", color="#440154", fontsize=12.5, va="center", ha="center")
    fig.text(x_right + 0.070, 0.258, "$\\mathit{CRH}$/$\\mathit{CRHR2}$", color="#111111", fontsize=10.5, va="center", ha="left")

    # Tapered gray callout wedge from D1 outlier MSN row (row 6 of 19) to UMAP inset
    # Row 6 center in figure y-coordinates (row 0 at top, row 18 at bottom)
    y_row6 = y_bot + y_h * (1.0 - (6.5 / n19))
    wedge_verts = [
        (x_dot + w_dot + 0.002, y_row6),
        (x_right - 0.003, 0.535),
        (x_right - 0.003, 0.295),
    ]
    wedge = mpatches.Polygon(
        wedge_verts,
        closed=True,
        facecolor="#dcdce0",
        edgecolor="none",
        alpha=0.55,
        transform=fig.transFigure,
        zorder=0,
    )
    fig.patches.append(wedge)
    # Crisp boundary lines on wedge top and bottom
    fig.lines.append(
        plt.Line2D(
            [wedge_verts[0][0], wedge_verts[1][0]],
            [wedge_verts[0][1], wedge_verts[1][1]],
            color="#333333", lw=0.85, transform=fig.transFigure,
        )
    )
    fig.lines.append(
        plt.Line2D(
            [wedge_verts[0][0], wedge_verts[2][0]],
            [wedge_verts[0][1], wedge_verts[2][1]],
            color="#333333", lw=0.85, transform=fig.transFigure,
        )
    )

    fig.text(
        0.025,
        0.015,
        "Left in/out strip: clean-room ligand-receptor approximation using the OmniPath CellChatDB protein-interaction subset (not R CellChat v2.1.0).",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="#444444",
        style="italic",
    )

    fig.savefig(OUT_DIR / "fig2b.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "fig2b.pdf", facecolor="white")
    plt.close(fig)

    # 6. Build structured metrics.json & result.json
    d1_out_row = coexp_df[coexp_df["celltype"] == "D1 outlier MSN"].iloc[0]
    other_max_pct = float(coexp_df[coexp_df["celltype"] != "D1 outlier MSN"]["pct_crh_crhr2_double_pos"].max())

    in_rank_idx = np.argsort(-w_in19)
    out_rank_idx = np.argsort(-w_out19)

    def _dot_val(row_name: str, gene_name: str) -> tuple[float, float, float]:
        r_i = [r[0] for r in ROWS_19].index(row_name)
        c_i = DOT_GENES.index(gene_name)
        return round(float(log10cpm_mat[r_i, c_i]), 4), round(float(log2cpm_mat[r_i, c_i]), 4), round(float(pct_mat[r_i, c_i]), 4)

    crhr2_d1out_l10, crhr2_d1out_lc, crhr2_d1out_pct = _dot_val("D1 outlier MSN", "CRHR2")
    kit_d1out_l10, kit_d1out_lc, kit_d1out_pct = _dot_val("D1 outlier MSN", "KIT")
    npy_sst_l10, npy_sst_lc, npy_sst_pct = _dot_val("SST/NPY interneuron", "NPY")
    ngfr_chatngfr_l10, ngfr_chatngfr_lc, ngfr_chatngfr_pct = _dot_val("CHAT-NGFR", "NGFR")
    ptger3_gran_l10, ptger3_gran_lc, ptger3_gran_pct = _dot_val("D1/3 granular int.", "PTGER3")
    adcyap1_exc_l10, adcyap1_exc_lc, adcyap1_exc_pct = _dot_val("Exc-SLC17A6/TCF7L2", "ADCYAP1")

    # Tick-calibrated 300-DPI Figure 2B colorbar readings (ticks 0..0.20 at 15.5 px/0.05; bar runs to 0.226)
    pub_in_ref = np.array([
        0.035, 0.026, 0.039, 0.026, 0.023, 0.019, 0.087, 0.097, 0.052,
        0.035, 0.110, 0.052, 0.048, 0.184, 0.094, 0.090, 0.219, 0.048, 0.026,
    ])
    pub_out_ref = np.array([
        0.061, 0.045, 0.065, 0.039, 0.042, 0.039, 0.068, 0.084, 0.055,
        0.039, 0.048, 0.052, 0.094, 0.187, 0.113, 0.094, 0.119, 0.045, 0.032,
    ])
    r_in_vs_pub = float(np.corrcoef(pub_in_ref, w_in19)[0, 1])
    r_out_vs_pub = float(np.corrcoef(pub_out_ref, w_out19)[0, 1])
    rho_in_vs_pub = float(stats.spearmanr(pub_in_ref, w_in19).statistic)
    rho_out_vs_pub = float(stats.spearmanr(pub_out_ref, w_out19).statistic)

    row_slugs_19 = [
        "d1_matrix",
        "d2_matrix",
        "d1_striosome",
        "d2_striosome",
        "d1_tafa1",
        "d2_tafa1",
        "d1_outlier",
        "d2_outlier",
        "d1_interface",
        "d13_granular",
        "sst_npy_interneuron",
        "tac3_interneuron",
        "pthlh_interneuron",
        "chat_interneuron",
        "exc_slc17a6",
        "inh_gabaergic",
        "chat_ngfr",
        "ctx_excitatory",
        "ctx_inhibitory",
    ]
    all_38_strengths = {}
    for i_r, slug in enumerate(row_slugs_19):
        all_38_strengths[f"{slug}_in_strength"] = round(float(w_in19[i_r]), 4)
        all_38_strengths[f"{slug}_out_strength"] = round(float(w_out19[i_r]), 4)

    metrics = {
        "n_neuronal_nuclei": n_neur_cells,
        "n_display_celltypes": n19,
        "n_dotplot_genes": n_dot,
        "n_omnipath_cellchatdb_total": int(len(cc_pairs)),
        "n_active_cellchatdb_pairs": int(n_active_pairs),
        "omnipath_category_counts": cat_counts,
        "cellchat_in_top1": ROWS_19[int(in_rank_idx[0])][0],
        "cellchat_out_top1": ROWS_19[int(out_rank_idx[0])][0],
        "cellchat_in_top3": [ROWS_19[int(i)][0] for i in in_rank_idx[:3]],
        "cellchat_out_top3": [ROWS_19[int(i)][0] for i in out_rank_idx[:3]],
        "chat_interneuron_is_top1_in_and_out": bool(in_rank_idx[0] == 13 and out_rank_idx[0] == 13),
        **all_38_strengths,
        "canonical_msn_mean_in_strength": round(float(w_in19[:6].mean()), 4),
        "canonical_msn_mean_out_strength": round(float(w_out19[:6].mean()), 4),
        "cellchat_in_pearson_vs_published": round(r_in_vs_pub, 4),
        "cellchat_out_pearson_vs_published": round(r_out_vs_pub, 4),
        "cellchat_in_spearman_vs_published": round(rho_in_vs_pub, 4),
        "cellchat_out_spearman_vs_published": round(rho_out_vs_pub, 4),
        "d1_outlier_crhr2_log10cpm": crhr2_d1out_l10,
        "d1_outlier_crhr2_log2cpm": crhr2_d1out_lc,
        "d1_outlier_crhr2_pct": crhr2_d1out_pct,
        "d1_outlier_kit_log10cpm": kit_d1out_l10,
        "d1_outlier_kit_log2cpm": kit_d1out_lc,
        "d1_outlier_kit_pct": kit_d1out_pct,
        "sst_npy_npy_log10cpm": npy_sst_l10,
        "sst_npy_npy_log2cpm": npy_sst_lc,
        "sst_npy_npy_pct": npy_sst_pct,
        "chat_ngfr_ngfr_log10cpm": ngfr_chatngfr_l10,
        "chat_ngfr_ngfr_log2cpm": ngfr_chatngfr_lc,
        "chat_ngfr_ngfr_pct": ngfr_chatngfr_pct,
        "d13_granular_ptger3_log10cpm": ptger3_gran_l10,
        "d13_granular_ptger3_log2cpm": ptger3_gran_lc,
        "d13_granular_ptger3_pct": ptger3_gran_pct,
        "exc_slc17a6_adcyap1_log10cpm": adcyap1_exc_l10,
        "exc_slc17a6_adcyap1_log2cpm": adcyap1_exc_lc,
        "exc_slc17a6_adcyap1_pct": adcyap1_exc_pct,
        "msn_total_nuclei": n_msn_total,
        "crh_crhr2_double_pos_total": n_coexp_total,
        "d1_outlier_n_nuclei": int(d1_out_row["n_nuclei"]),
        "d1_outlier_crh_crhr2_double_pos_n": int(d1_out_row["n_crh_crhr2_double_pos"]),
        "d1_outlier_crh_crhr2_double_pos_pct": round(float(d1_out_row["pct_crh_crhr2_double_pos"]), 4),
        "non_d1_outlier_max_crh_crhr2_pct": round(other_max_pct, 4),
        "notes": (
            "Left in/out strip uses a clean-room MIT ligand-receptor approximation on the "
            "OmniPath CellChatDB protein-interaction subset (1,906 curated human pairs from the "
            "20230728-20250813 OmniPath archive, Tukey's trimean, 23-subtype 1-vs-rest specificity "
            "log2FC > 1 before averaging the 5 Inh-* subtypes into Inh GABAergic, Hill K_h = 0.5) "
            "rather than GPL-3.0 R CellChat v2.1.0; cause of per-row differences not identified."
        ),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    script_path = Path(__file__).resolve()
    script_sha = _sha256_file(script_path)
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(rss_kb / 1024.0, 1)
    result = {
        "recipe": "fig2b",
        "panel": "Figure 2B",
        "script_sha256": script_sha,
        "code_hashes": {
            "recipes/fig2b.py": script_sha,
            "recipes/_rds_reader.py": _sha256_file(SCRIPT_DIR / "_rds_reader.py"),
        },
        "status": "ok",
        "returncode": 0,
        "seconds": round(time.time() - t0, 2),
        "peak_rss_mb": peak_rss_mb,
        "ci": False,
        "where": "hpc",
        "figures": ["fig2b.png", "fig2b.pdf"],
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"[fig2b] done in {result['seconds']}s (peak RSS {peak_rss_mb} MB) | active_pairs={n_active_pairs} | "
        f"r_in={r_in_vs_pub:+.4f}, r_out={r_out_vs_pub:+.4f} | "
        f"CRH+/CRHR2+ D1_outlier={metrics['d1_outlier_crh_crhr2_double_pos_n']}/"
        f"{metrics['d1_outlier_n_nuclei']} ({metrics['d1_outlier_crh_crhr2_double_pos_pct']}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
