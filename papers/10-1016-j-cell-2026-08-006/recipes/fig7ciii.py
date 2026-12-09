#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.11",
#   "h5py>=3.10",
#   "matplotlib>=3.8",
#   "openpyxl>=3.1",
# ]
# ///
"""Reproduce Figure 7C(iii) (Protein toxicity modifier Venns + HSPA8/HSPH1 Visium HD ROI2)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import openpyxl
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _track3a_utils import (
    compute_spatial_score,
    detect_roi2_msn_circles,
    get_env_paths,
    get_spatial_gene_log1p,
    load_score_gene_sets,
    load_visium_hd_h5ad,
    render_roi2_panel,
    write_outputs,
)


def _load_wertz_suppressors(xlsx_path: Path) -> set[str]:
    """Load exact 41 shared zQ175 & R6/2 depleted mHTT toxicity suppressors (normZ < 0)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sets = []
    for sname in ("Screen_DrugZ_zQ175_7mos", "Screen_DrugZ_R62_4wks"):
        ws = wb[sname]
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(c).strip() if c is not None else "" for c in rows[1][:10]]
        g_i = hdr.index("Gene")
        z_i = hdr.index("normZ")
        p_i = 4  # pval_depletion / pval_synth in col E
        genes = set()
        for r in rows[2:]:
            if r is None or len(r) <= p_i or r[g_i] is None:
                continue
            try:
                zv = float(r[z_i])
                pv = float(r[p_i])
            except (TypeError, ValueError):
                continue
            if zv < 0.0 and pv <= 0.05:
                genes.add(str(r[g_i]).strip().upper())
        sets.append(genes)
    wb.close()
    return sets[0] & sets[1]


def _load_go_protein_folding(gmt_path: Path) -> set[str]:
    """Load exact 233 GOBP_PROTEIN_FOLDING (GO:0006457) genes from MSigDB v2025.1.Hs."""
    with gmt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("GOBP_PROTEIN_FOLDING\t"):
                parts = line.rstrip("\n").split("\t")
                return {g.strip().upper() for g in parts[2:] if g.strip()}
    raise KeyError("GOBP_PROTEIN_FOLDING not found in GMT")


def _load_justice_hips(xlsx_path: Path) -> set[str]:
    """Load exact 165 striatal-enriched polyQ-dependent HIPs from Justice et al. 2025 Dataset EV4."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["STR HIPs-HD GeM Status"]
    genes = set()
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0 or not r or not r[0]:
            continue
        g = str(r[0]).strip().upper()
        if g and g != "NAN":
            genes.add(g)
    wb.close()
    return genes


def _load_s15_tab3_spatial_derep(xlsx_path: Path) -> tuple[set[str], set[str]]:
    """Load published Data S15 Tab 3 spatial de-repressed MSN genes (561 at padj<0.001; 628 at padj<0.00207)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["3"]
    it = ws.iter_rows(values_only=True)
    hdr = [str(c).strip() if c is not None else "" for c in next(it)]
    g_i = hdr.index("gene")
    lfc_i = hdr.index("avg_logFC")
    p_i = hdr.index("padj")
    s561, s628 = set(), set()
    for r in it:
        if not r or r[g_i] is None:
            continue
        try:
            lfc = float(r[lfc_i])
            pv = float(r[p_i])
        except (TypeError, ValueError):
            continue
        if lfc > 0.05:
            g = str(r[g_i]).strip().upper()
            if pv < 0.001:
                s561.add(g)
            if pv < 0.00207:
                s628.add(g)
    wb.close()
    return s561, s628


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, _seed = get_env_paths()

    wertz = _load_wertz_suppressors(data_dir / "1-s2.0-S0896627320300040-mmc4.xlsx")
    go_pf = _load_go_protein_folding(data_dir / "c5.go.bp.v2025.1.Hs.symbols.gmt")
    justice = _load_justice_hips(data_dir / "44320_2025_96_MOESM6_ESM.xlsx")
    sp_561, sp_628 = _load_s15_tab3_spatial_derep(data_dir / "1-s2.0-S0092867426009335-mmc16.xlsx")

    ov_w = wertz & sp_561
    ov_g = go_pf & sp_561
    ov_j = justice & sp_561

    # Verify all 22 unique printed example genes across the 3 rows
    named_w = {"HSPA8", "SOD2", "CMIP", "COPG1", "UBE2B", "TCEA2", "PBX1", "TPD52L2"}
    named_g = {"HSPA8", "HSP90AA1", "HSP90AB1", "AHSA1", "HSPH1", "DNAJC5", "DNAJA1", "DNAJA2", "DNAJA4"}
    named_j = {"TUBB2A", "PRKAR1B", "PEG3", "NDUFV1", "PRDX5", "USP11"}
    all_22_ok = named_w.issubset(ov_w) and named_g.issubset(ov_g) and named_j.issubset(ov_j)

    venn_df = pd.DataFrame([
        {"row": "mHTT toxicity suppressor (Wertz et al.)", "ref_total": len(wertz), "ref_only": len(wertz - sp_561),
         "overlap_561": len(ov_w), "spatial_only_561": len(sp_561 - wertz), "overlap_628_boundary": len(wertz & sp_628),
         "overlap_genes": ";".join(sorted(ov_w))},
        {"row": "protein folding (GO:0006457)", "ref_total": len(go_pf), "ref_only": len(go_pf - sp_561),
         "overlap_561": len(ov_g), "spatial_only_561": len(sp_561 - go_pf), "overlap_628_boundary": len(go_pf & sp_628),
         "overlap_genes": ";".join(sorted(ov_g))},
        {"row": "HIPs (Justice et al.)", "ref_total": len(justice), "ref_only": len(justice - sp_561),
         "overlap_561": len(ov_j), "spatial_only_561": len(sp_561 - justice), "overlap_628_boundary": len(justice & sp_628),
         "overlap_genes": ";".join(sorted(ov_j))},
    ])
    venn_df.to_csv(out_dir / "fig7ciii_venns.csv", index=False)

    # Load HD Visium HD spatial data for ROI2 HSPA8 & HSPH1 maps
    gene_sets = load_score_gene_sets(data_dir / "score_gene_sets.xlsx")
    X_hd, obs_hd, var_hd = load_visium_hd_h5ad(data_dir / "GSM9848654_BG_13_008um.h5ad")
    obs_hd["MSN_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["MSN_gene_score"])
    obs_hd["HOX_gene_score"] = compute_spatial_score(X_hd, var_hd, gene_sets["HOX_gene_score"])
    derep_circles, reg_circles = detect_roi2_msn_circles(obs_hd)

    hspa8 = get_spatial_gene_log1p(X_hd, var_hd, "HSPA8")
    hsph1 = get_spatial_gene_log1p(X_hd, var_hd, "HSPH1")

    # Render figure matching fig7ciii-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(5.4, 9.6), dpi=300, facecolor="white")

    ax_v = fig.add_axes([0.02, 0.30, 0.96, 0.67])
    ax_s1 = fig.add_axes([0.05, 0.04, 0.43, 0.23])
    ax_s2 = fig.add_axes([0.53, 0.04, 0.43, 0.23])

    ax_v.set_xlim(0, 10)
    ax_v.set_ylim(0, 13.0)
    ax_v.axis("off")

    ax_v.text(5.0, 12.85, "(iii) Enrichment of protein\ntoxicity modifiers", ha="center", va="top",
              fontsize=11.0, fontweight="bold")
    ax_v.add_patch(Circle((1.15, 11.40), 0.28, facecolor="#3FA36C", edgecolor="#222222", lw=0.8))
    ax_v.text(1.58, 11.40, "de-repressed MSN enriched by spatial\nData S15 padj<0.001: n=561 (printed n=628 at padj<0.00207)",
              ha="left", va="center", fontsize=7.6)

    row_specs = [
        (9.05, "mHTT toxicity\nsuppressor\n(Wertz et al.)", len(wertz - sp_561), len(ov_w), len(sp_561 - wertz),
         "HSPA8\nSOD2\nCMIP\nCOPG1\nUBE2B\nTCEA2\nPBX1\nTPD52L2"),
        (5.45, "protein folding\n(GO:0006457)", len(go_pf - sp_561), len(ov_g), len(sp_561 - go_pf),
         "HSPA8\nHSP90AA1/B1\nAHSA1\nHSPH1\nDNAJC5\nDNAJA1/2/4"),
        (1.95, "HIPs\n(Justice et al.)", len(justice - sp_561), len(ov_j), len(sp_561 - justice),
         "TUBB2A\nPRKAR1B\nPEG3\nNDUFV1\nPRDX5\nUSP11"),
    ]
    for cy, lbl, n_top, n_ov, n_bot, ex_txt in row_specs:
        cx, rad = 4.95, 0.92
        ax_v.add_patch(Circle((cx, cy + 0.56), rad, facecolor="#BDBDBD", edgecolor="#222222", lw=0.8, alpha=0.90))
        ax_v.add_patch(Circle((cx, cy - 0.56), rad, facecolor="#3FA36C", edgecolor="#222222", lw=0.8, alpha=0.86))
        ax_v.text(cx, cy + 0.78, str(n_top), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
        ax_v.text(cx, cy, str(n_ov), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
        ax_v.text(cx, cy - 0.78, str(n_bot), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
        ax_v.text(cx - 1.15, cy + 0.25, lbl, ha="right", va="center", fontsize=9.2, color="#333333", fontweight="bold")
        ax_v.plot([cx + 0.22, cx + 1.25], [cy, cy + 0.08], color="#222222", lw=0.8)
        ax_v.text(cx + 1.40, cy, ex_txt, ha="left", va="center", fontsize=8.4, style="italic", linespacing=1.18)

    render_roi2_panel(ax_s1, obs_hd, hspa8, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                      title="HSPA8", title_italic=True, show_scale_label=False)
    render_roi2_panel(ax_s2, obs_hd, hsph1, derep_circles, reg_circles, vmin=0.0, vmax=3.0,
                      title="HSPH1", title_italic=True, show_scale_label=True)

    fig.savefig(out_dir / "fig7ciii.png", dpi=300)
    fig.savefig(out_dir / "fig7ciii.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "n_wertz_suppressors": int(len(wertz)),
        "n_go_protein_folding": int(len(go_pf)),
        "n_justice_hips": int(len(justice)),
        "n_spatial_derep_s15_tab3": int(len(sp_561)),
        "n_spatial_derep_padj00207_boundary": int(len(sp_628)),
        "wertz_overlap_count": int(len(ov_w)),
        "go_protein_folding_overlap": int(len(ov_g)),
        "justice_hips_overlap": int(len(ov_j)),
        "all_22_named_genes_present": bool(all_22_ok),
        "n_roi2_derep_clusters": int(len(derep_circles)),
        "n_roi2_reg_msn_clusters": int(len(reg_circles)),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig7ciii",
        panel="Figure 7C(iii)",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_track3a_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig7ciii.png", "fig7ciii.pdf"],
    )


if __name__ == "__main__":
    main()
