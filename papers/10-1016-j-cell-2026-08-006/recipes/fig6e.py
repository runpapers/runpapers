#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26,<3",
#   "pandas>=2.2,<3",
#   "scipy>=1.13,<2",
#   "matplotlib>=3.9,<4",
#   "openpyxl>=3.1,<4",
#   "pydeseq2>=0.4,<0.6",
# ]
# ///
"""Reproduce Figure 6E (propeller cell loss, Data S14 + PyDESeq2 DEGs, HTT CAG distributions, and EI)."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import openpyxl
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy import special, stats

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from _rds_reader import load_seurat_v5
from _track2_utils import bh_fdr, get_env_paths, load_repeat_sizing, write_outputs


def _trigamma_inv(x: float) -> float:
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = float(special.polygamma(1, y))
        diff = tri * (1.0 - tri / x) / float(special.polygamma(2, y))
        y += diff
        if abs(-diff / y) < 1e-8:
            break
    return float(y)


def _fit_f_dist(x: np.ndarray, df1: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & (x > 0) & np.isfinite(df1) & (df1 > 0)
    x = np.asarray(x[ok], dtype=np.float64)
    df1 = np.asarray(df1[ok], dtype=np.float64)
    if len(x) < 2:
        return float(np.nanmean(x)) if len(x) else 1.0, float("inf")
    z = np.log(x)
    e = z - special.digamma(df1 / 2.0) + np.log(df1 / 2.0)
    emean = float(np.mean(e))
    evar = float(np.sum((e - emean) ** 2) / (len(x) - 1) - np.mean(special.polygamma(1, df1 / 2.0)))
    if evar > 0:
        df2 = 2.0 * _trigamma_inv(evar)
        s20 = float(np.exp(emean + special.digamma(df2 / 2.0) - np.log(df2 / 2.0)))
    else:
        df2 = float("inf")
        s20 = float(np.exp(emean))
    return s20, df2


def _run_propeller_logit(counts_df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    totals = counts_df.sum(axis=0).to_numpy(dtype=np.float64)
    props = counts_df.div(totals, axis=1)
    p_adj = (counts_df.to_numpy(dtype=np.float64) + 0.5) / (totals[None, :] + 1.0)
    y = np.log(p_adj / (1.0 - p_adj))

    g_vals = groups.loc[counts_df.columns].to_numpy()
    m_hd = g_vals == "HD"
    m_pn = g_vals == "PN"
    n_hd, n_pn = int(m_hd.sum()), int(m_pn.sum())
    df_res = n_hd + n_pn - 2

    mean_hd = y[:, m_hd].mean(axis=1)
    mean_pn = y[:, m_pn].mean(axis=1)
    diff = mean_hd - mean_pn
    sse = np.sum((y[:, m_hd] - mean_hd[:, None]) ** 2, axis=1) + np.sum((y[:, m_pn] - mean_pn[:, None]) ** 2, axis=1)
    s2 = sse / df_res

    s20, d0 = _fit_f_dist(s2, np.full(len(s2), df_res, dtype=np.float64))
    if np.isinf(d0):
        s2_post = np.full_like(s2, s20)
        df_total = np.full(len(s2), 1e9)
    else:
        s2_post = (d0 * s20 + df_res * s2) / (d0 + df_res)
        df_total = np.full(len(s2), d0 + df_res)

    se = np.sqrt(s2_post * (1.0 / n_hd + 1.0 / n_pn))
    t_mod = diff / se
    p_val = 2.0 * stats.t.sf(np.abs(t_mod), df=df_total)
    fdr = bh_fdr(p_val)
    raw_hd = props.iloc[:, m_hd].mean(axis=1).to_numpy()
    raw_pn = props.iloc[:, m_pn].mean(axis=1).to_numpy()
    log2fc = np.log2(np.where(raw_pn > 0, raw_hd / raw_pn, np.nan))
    return pd.DataFrame({
        "celltype": counts_df.index,
        "prop_PN": raw_pn,
        "prop_HD": raw_hd,
        "log2FC": log2fc,
        "p_val": p_val,
        "FDR": fdr,
    }).set_index("celltype")


def _star(fdr: float) -> str:
    if not np.isfinite(fdr):
        return ""
    if fdr < 0.001:
        return "***"
    if fdr < 0.01:
        return "**"
    if fdr < 0.05:
        return "*"
    return ""


def _read_s14_deg_counts(xlsx_path: Path) -> dict[tuple[str, str], int]:
    """Read exact FDR < 0.05 DEG counts from Data S14 (mmc15.xlsx) Tabs 1-14, 24-26, 36-38."""
    tab_map = {
        "1": ("D1 matrix", "Cd"), "2": ("D2 matrix", "Cd"), "3": ("D1 striosome", "Cd"),
        "4": ("D2 striosome", "Cd"), "5": ("D1 outlier", "Cd"), "6": ("D2 outlier", "Cd"),
        "7": ("D1 interface", "Cd"),
        "8": ("D1 matrix", "NAc"), "9": ("D2 matrix", "NAc"), "10": ("D1 striosome", "NAc"),
        "11": ("D2 striosome", "NAc"), "12": ("D1 outlier", "NAc"), "13": ("D2 outlier", "NAc"),
        "14": ("D1 interface", "NAc"),
        "24": ("pan-glia", "Cd"), "25": ("pan-interneuron", "Cd"), "26": ("pan-MSN", "Cd"),
        "36": ("pan-glia", "NAc"), "37": ("pan-interneuron", "NAc"), "38": ("pan-MSN", "NAc"),
    }
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    out: dict[tuple[str, str], int] = {}
    for sname, key in tab_map.items():
        ws = wb[sname]
        it = ws.iter_rows(values_only=True)
        hdr = [str(c) if c is not None else "" for c in next(it)]
        fdr_i = hdr.index("DESeq2_FDR")
        cnt = 0
        for row in it:
            if row is None or row[0] is None:
                continue
            try:
                if row[fdr_i] is not None and float(row[fdr_i]) < 0.05:
                    cnt += 1
            except (TypeError, ValueError):
                pass
        out[key] = cnt
    wb.close()
    return out


def _pydeseq2_hd_vs_pn(counts_csc, features, meta_df, mask: np.ndarray, reg: str) -> dict[str, int]:
    """Clean-room PyDESeq2 (~ log_tot_z + condition) HD vs PN pseudobulk on raw UMI counts."""
    cg = meta_df["Comparison_group"].astype(str)
    rm = mask & cg.isin([f"PN_{reg}", f"HD_{reg}"]).to_numpy()
    idx = np.flatnonzero(rm)
    sub = meta_df.iloc[idx]
    pb_cols = []
    pb_meta = []
    for cond_lbl, cg_val in [("PN", f"PN_{reg}"), ("HD", f"HD_{reg}")]:
        c_sub = sub[sub["Comparison_group"].astype(str) == cg_val]
        for dnr in sorted(c_sub["donor"].astype(str).unique().tolist()):
            dm = (sub["Comparison_group"].astype(str) == cg_val).to_numpy() & (sub["donor"].astype(str) == dnr).to_numpy()
            cidx = idx[dm]
            vec = np.asarray(counts_csc[:, cidx].sum(axis=1)).ravel().astype(np.int64)
            pb_cols.append(vec)
            pb_meta.append({"sample": f"{dnr}_{cond_lbl}", "condition": cond_lbl, "tot_umi": int(vec.sum())})
    pb_mat = np.vstack(pb_cols)
    keep = (pb_mat >= 10).sum(axis=0) >= 2
    counts_df = pd.DataFrame(pb_mat[:, keep], index=[r["sample"] for r in pb_meta], columns=features[keep])
    md = pd.DataFrame(pb_meta).set_index("sample")
    lt = np.log1p(md["tot_umi"].to_numpy(dtype=np.float64))
    md["log_tot_z"] = (lt - lt.mean()) / (lt.std() + 1e-12)
    dds = DeseqDataSet(counts=counts_df, metadata=md, design="~log_tot_z + condition", n_cpus=4, quiet=True)
    dds.deseq2()
    stat = DeseqStats(dds, contrast=["condition", "HD", "PN"], n_cpus=4, quiet=True)
    stat.summary()
    res = stat.results_df
    return {"n_tested": int(len(res)), "n_fdr05": int((res["padj"] < 0.05).sum())}


def _cag_to_x6e(vals: np.ndarray) -> np.ndarray:
    """Piecewise-log axis matching Fig 6E(iii) ticks at 40, 140, 400, 800, 1200."""
    v = np.clip(np.asarray(vals, dtype=np.float64), 25.0, 1250.0)
    # Anchor points matching visual spacing of Fig 6E(iii): 40->0.10, 140->0.44, 400->0.74, 800->0.92, 1200->1.00
    xp = np.array([25.0, 40.0, 140.0, 400.0, 800.0, 1200.0])
    fp = np.array([0.00, 0.11, 0.44, 0.74, 0.91, 1.00])
    return np.interp(np.log10(v), np.log10(xp), fp)


def main() -> None:
    t0 = time.perf_counter()
    data_dir, out_dir, seed = get_env_paths()
    rng = np.random.default_rng(seed)

    rs = load_repeat_sizing(data_dir / "GSE327439_percell_repeat_sizing.csv.gz")
    s14_degs = _read_s14_deg_counts(data_dir / "1-s2.0-S0092867426009335-mmc15.xlsx")

    # Step 1: Load MSN.rds (counts) -> run MSN PyDESeq2 & extract metadata/repeat sizing, then free counts
    msn_obj = load_seurat_v5(data_dir / "GSE327450_MSN.rds", layers=("counts",), load_umap=False)
    msn_meta = msn_obj["meta"].copy().join(rs[["cag_repeats_mean_exp", "expansion_index"]], how="left")
    msn_counts = msn_obj["layers"]["counts"]
    msn_feats = np.asarray(msn_obj["features"])

    pydeseq_rows = []
    msn_subtype_map = [
        ("pan-MSN", None),
        ("D2 striosome", "D2 striosome MSN"),
        ("D2 matrix", "D2 matrix MSN"),
        ("D2 outlier", "D2 outlier MSN"),
        ("D1 striosome", "D1 striosome MSN"),
        ("D1 matrix", "D1 matrix MSN"),
        ("D1 outlier", "D1 outlier MSN"),
        ("D1 interface", "D1 interface MSN"),
    ]
    for lbl, ct_val in msn_subtype_map:
        m_ct = np.ones(len(msn_meta), dtype=bool) if ct_val is None else (msn_meta["Celltype"].astype(str) == ct_val).to_numpy()
        for reg in ("Cd", "NAc"):
            r = _pydeseq2_hd_vs_pn(msn_counts, msn_feats, msn_meta, m_ct, reg)
            pydeseq_rows.append({"row": lbl, "region": reg, "s14_fdr05": s14_degs[(lbl, reg)],
                                 "pydeseq2_fdr05": r["n_fdr05"], "pydeseq2_tested": r["n_tested"]})
    del msn_counts, msn_obj
    gc.collect()

    # Step 2: Load Allcells.rds (counts) -> run pan-interneuron/pan-glia PyDESeq2 + propeller + repeat sizing
    all_obj = load_seurat_v5(data_dir / "GSE327450_Allcells.rds", layers=("counts",), load_umap=False)
    all_meta = all_obj["meta"].copy().join(rs[["cag_repeats_mean_exp", "expansion_index"]], how="left")
    all_counts = all_obj["layers"]["counts"]
    all_feats = np.asarray(all_obj["features"])

    for lbl in ("pan-interneuron", "pan-glia"):
        m_cl = (all_meta["Class"].astype(str) == lbl).to_numpy()
        for reg in ("Cd", "NAc"):
            r = _pydeseq2_hd_vs_pn(all_counts, all_feats, all_meta, m_cl, reg)
            pydeseq_rows.append({"row": lbl, "region": reg, "s14_fdr05": s14_degs[(lbl, reg)],
                                 "pydeseq2_fdr05": r["n_fdr05"], "pydeseq2_tested": r["n_tested"]})
    del all_counts, all_obj
    gc.collect()

    pydeseq_df = pd.DataFrame(pydeseq_rows)
    pydeseq_df.to_csv(out_dir / "fig6e_pydeseq2_vs_s14.csv", index=False)
    py_lookup = {(r["row"], r["region"]): int(r["pydeseq2_fdr05"]) for _, r in pydeseq_df.iterrows()}

    # Step 3: Pure-Python Propeller (logit) for Class block (dropping Class == NA) and MSN subtype block (Allcells denom)
    # Build combined fine Celltype on Allcells (replacing MSN with MSN.rds fine subtype where present)
    fine_ct = all_meta["Celltype"].astype(str).copy()
    msn_ct_map = msn_meta["Celltype"].astype(str)
    in_msn = fine_ct.index.isin(msn_ct_map.index)
    fine_ct.loc[in_msn] = msn_ct_map.reindex(fine_ct.index[in_msn]).values
    all_meta["fine_ct"] = fine_ct

    prop_res: dict[tuple[str, str], dict[str, float | str]] = {}
    for reg in ("Cd", "NAc"):
        sub_r = all_meta[all_meta["Comparison_group"].astype(str).isin([f"PN_{reg}", f"HD_{reg}"])].copy()
        grp_s = sub_r.groupby("donor", observed=True)["Comparison_group"].first().astype(str).str.split("_").str[0]

        # Class block: drop Class == 'nan' (matches R speckle::propeller table() NA drop)
        sub_cls = sub_r[sub_r["Class"].astype(str) != "nan"]
        cnt_cls = pd.crosstab(sub_cls["Class"].astype(str), sub_cls["donor"].astype(str))
        p_cls = _run_propeller_logit(cnt_cls, grp_s)
        for cname in ("pan-MSN", "pan-interneuron", "pan-glia"):
            r = p_cls.loc[cname]
            prop_res[(cname, reg)] = {"log2FC": float(r["log2FC"]), "FDR": float(r["FDR"]), "star": _star(float(r["FDR"]))}

        # MSN subtype block: denominator = all Allcells nuclei per donor
        cnt_sub = pd.crosstab(sub_r["fine_ct"].astype(str), sub_r["donor"].astype(str))
        p_sub = _run_propeller_logit(cnt_sub, grp_s)
        for lbl, ct_val in [
            ("De-repressed", "De-repressed MSN"), ("D2 striosome", "D2 striosome MSN"),
            ("D2 matrix", "D2 matrix MSN"), ("D2 outlier", "D2 outlier MSN"),
            ("D1 striosome", "D1 striosome MSN"), ("D1 matrix", "D1 matrix MSN"),
            ("D1 outlier", "D1 outlier MSN"), ("D1 interface", "D1 interface MSN"),
        ]:
            r = p_sub.loc[ct_val]
            prop_res[(lbl, reg)] = {"log2FC": float(r["log2FC"]), "FDR": float(r["FDR"]), "star": _star(float(r["FDR"]))}

    # Verify exact 6-star parity across all 20 cells (excl De-repressed which has no stars)
    expected_stars = {
        ("pan-MSN", "Cd"): "*", ("pan-interneuron", "Cd"): "*",
        ("D2 striosome", "Cd"): "**", ("D2 matrix", "Cd"): "**",
        ("D2 outlier", "Cd"): "**", ("D1 striosome", "Cd"): "*",
    }
    all_rows_order = [
        "pan-MSN", "pan-interneuron", "pan-glia",
        "De-repressed", "D2 striosome", "D2 matrix", "D2 outlier",
        "D1 striosome", "D1 matrix", "D1 outlier", "D1 interface",
    ]
    stars_ok = True
    for rname in all_rows_order:
        for reg in ("Cd", "NAc"):
            obs_s = prop_res[(rname, reg)]["star"]
            exp_s = expected_stars.get((rname, reg), "")
            if obs_s != exp_s:
                stars_ok = False

    # Step 4: Repeat sizing distributions & Expansion Index (HD_Cd & HD_NAc ONLY!)
    hd_msn_rs = msn_meta[msn_meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"]) & msn_meta["cag_repeats_mean_exp"].notna()].copy()
    hd_all_rs = all_meta[all_meta["Comparison_group"].astype(str).isin(["HD_Cd", "HD_NAc"]) & all_meta["cag_repeats_mean_exp"].notna()].copy()

    # Per-donor pan-MSN EI one-tailed paired t-test (Cd > NAc)
    donors_hd = ["BG4", "BG7", "BG13"]
    cd_dnr_ei = [float(hd_msn_rs[(hd_msn_rs["Comparison_group"] == "HD_Cd") & (hd_msn_rs["donor"] == d)]["expansion_index"].mean()) for d in donors_hd]
    nac_dnr_ei = [float(hd_msn_rs[(hd_msn_rs["Comparison_group"] == "HD_NAc") & (hd_msn_rs["donor"] == d)]["expansion_index"].mean()) for d in donors_hd]
    t_ei, p_ei_two = stats.ttest_rel(cd_dnr_ei, nac_dnr_ei)
    p_ei_one = float(p_ei_two / 2.0) if t_ei > 0 else float(1.0 - p_ei_two / 2.0)

    def _subset_rs(row_lbl: str) -> pd.DataFrame:
        if row_lbl == "pan-MSN":
            return hd_msn_rs
        if row_lbl in ("pan-interneuron", "pan-glia"):
            return hd_all_rs[hd_all_rs["Class"].astype(str) == row_lbl]
        ct_map = {
            "De-repressed": "De-repressed MSN", "D2 striosome": "D2 striosome MSN",
            "D2 matrix": "D2 matrix MSN", "D2 outlier": "D2 outlier MSN",
            "D1 striosome": "D1 striosome MSN", "D1 matrix": "D1 matrix MSN",
            "D1 outlier": "D1 outlier MSN", "D1 interface": "D1 interface MSN",
        }
        return hd_msn_rs[hd_msn_rs["Celltype"].astype(str) == ct_map[row_lbl]]

    row_summary = []
    rs_cache: dict[str, pd.DataFrame] = {}
    for rname in all_rows_order:
        sdf = _subset_rs(rname)
        rs_cache[rname] = sdf
        cd_s = sdf[sdf["Comparison_group"].astype(str) == "HD_Cd"]
        nac_s = sdf[sdf["Comparison_group"].astype(str) == "HD_NAc"]
        row_summary.append({
            "row": rname,
            "prop_log2fc_Cd": prop_res[(rname, "Cd")]["log2FC"],
            "prop_fdr_Cd": prop_res[(rname, "Cd")]["FDR"],
            "prop_star_Cd": prop_res[(rname, "Cd")]["star"],
            "prop_log2fc_NAc": prop_res[(rname, "NAc")]["log2FC"],
            "prop_fdr_NAc": prop_res[(rname, "NAc")]["FDR"],
            "prop_star_NAc": prop_res[(rname, "NAc")]["star"],
            "s14_deg_Cd": s14_degs.get((rname, "Cd"), np.nan),
            "s14_deg_NAc": s14_degs.get((rname, "NAc"), np.nan),
            "pydeseq2_deg_Cd": py_lookup.get((rname, "Cd"), np.nan),
            "pydeseq2_deg_NAc": py_lookup.get((rname, "NAc"), np.nan),
            "n_repeat_sized": int(len(sdf)),
            "cag_med_Cd": float(cd_s["cag_repeats_mean_exp"].median()) if len(cd_s) else np.nan,
            "cag_med_NAc": float(nac_s["cag_repeats_mean_exp"].median()) if len(nac_s) else np.nan,
            "ei_mean_Cd": float(cd_s["expansion_index"].mean()) if len(cd_s) else np.nan,
            "ei_mean_NAc": float(nac_s["expansion_index"].mean()) if len(nac_s) else np.nan,
        })
    sum_df = pd.DataFrame(row_summary)
    sum_df.to_csv(out_dir / "fig6e_summary.csv", index=False)

    # Render 4-column aligned figure matching fig6e-published.png
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(11.6, 8.2), dpi=300, facecolor="white")
    fig.suptitle("Subregion and cell type patterns of cell loss, dysregulation, and repeat instability",
                 fontsize=12.0, fontweight="bold", y=0.985)

    # Exact row y-centers (top=0..2 for class block, gap, 3.35..10.35 for MSN block)
    row_ys = [10.6, 9.6, 8.6, 7.1, 6.1, 5.1, 4.1, 3.1, 2.1, 1.1, 0.1]
    ylim_all = (-0.55, 11.25)

    ax_lbl = fig.add_axes([0.02, 0.08, 0.17, 0.69])
    ax_p1 = fig.add_axes([0.20, 0.08, 0.11, 0.69])
    ax_p2 = fig.add_axes([0.33, 0.08, 0.11, 0.69])
    ax_p3 = fig.add_axes([0.46, 0.08, 0.39, 0.69])
    ax_p4 = fig.add_axes([0.87, 0.08, 0.11, 0.69])

    # Left labels & grey block banners
    ax_lbl.set_xlim(0, 1); ax_lbl.set_ylim(*ylim_all); ax_lbl.axis("off")
    ax_lbl.add_patch(Rectangle((0.02, 8.08), 0.96, 3.04, facecolor="#CFCFCF", edgecolor="none"))
    ax_lbl.add_patch(Rectangle((0.02, -0.42), 0.96, 8.04, facecolor="#E8E8E8", edgecolor="none"))
    ax_lbl.text(0.11, 9.6, "class", rotation=90, ha="center", va="center", fontsize=9.2, fontweight="bold")
    ax_lbl.text(0.11, 3.6, "MSN subtypes", rotation=90, ha="center", va="center", fontsize=9.2, fontweight="bold")
    for rname, ry in zip(all_rows_order, row_ys):
        ax_lbl.text(0.95, ry, rname, ha="right", va="center", fontsize=8.8)

    # Top Cd/NAc color bars above columns (i), (ii), (iv)
    cd_col, nac_col = "#1B6B6A", "#964B1B"
    for ax_c in (ax_p1, ax_p2, ax_p4):
        ax_c.set_xlim(0, 2); ax_c.set_ylim(*ylim_all); ax_c.axis("off")
        ax_c.add_patch(Rectangle((0.02, 11.30), 0.94, 0.28, facecolor=cd_col, edgecolor="black", lw=0.6, clip_on=False))
        ax_c.add_patch(Rectangle((1.04, 11.30), 0.94, 0.28, facecolor=nac_col, edgecolor="black", lw=0.6, clip_on=False))

    # (i) Propeller heatmap
    prop_cmap = LinearSegmentedColormap.from_list("prop", ["#2C4096", "#8B95D6", "#FFFFFF", "#F48A8A", "#D91E18"])
    for rname, ry in zip(all_rows_order, row_ys):
        for ci, reg in enumerate(("Cd", "NAc")):
            v = np.clip(prop_res[(rname, reg)]["log2FC"], -3.0, 3.0)
            rgba = prop_cmap((v + 3.0) / 6.0)
            ax_p1.add_patch(Rectangle((ci, ry - 0.48), 1.0, 0.96, facecolor=rgba, edgecolor="#333333", lw=0.55))
            st = prop_res[(rname, reg)]["star"]
            if st:
                ax_p1.text(ci + 0.5, ry - 0.04, st, ha="center", va="center", fontsize=11, fontweight="bold", color="black")
    fig.text(0.255, 0.915, "(i) Cell proportion\nchanges", ha="center", va="top", fontsize=9.2, fontweight="bold")
    cax1 = fig.add_axes([0.225, 0.815, 0.06, 0.018])
    sm1 = plt.cm.ScalarMappable(cmap=prop_cmap, norm=plt.Normalize(-3, 3))
    cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal")
    cb1.set_ticks([-3, 0, 3]); cb1.ax.tick_params(labelsize=7.0, pad=1)
    fig.text(0.255, 0.842, r"$\log_2$proportion (HD/PN)", ha="center", va="bottom", fontsize=7.6)

    # (ii) Data S14 DEG heatmap (corrected D1 matrix 429/84 vs D1 striosome 362/28)
    deg_cmap = LinearSegmentedColormap.from_list("deg", ["#FFFFFF", "#F8C8C8", "#F06060", "#DC1414"])
    for rname, ry in zip(all_rows_order, row_ys):
        for ci, reg in enumerate(("Cd", "NAc")):
            if rname == "De-repressed":
                ax_p2.add_patch(Rectangle((ci, ry - 0.48), 1.0, 0.96, facecolor="#7A7A7A", edgecolor="#333333", lw=0.55))
            else:
                val = int(s14_degs[(rname, reg)])
                rgba = deg_cmap(min(val, 500) / 500.0)
                ax_p2.add_patch(Rectangle((ci, ry - 0.48), 1.0, 0.96, facecolor=rgba, edgecolor="#333333", lw=0.55))
                ax_p2.text(ci + 0.5, ry, str(val), ha="center", va="center", fontsize=8.0, color="black")
    fig.text(0.385, 0.915, "(ii) Transcriptional\ndysregulation\n(Data S14)", ha="center", va="top", fontsize=8.8, fontweight="bold")
    cax2 = fig.add_axes([0.355, 0.815, 0.06, 0.018])
    sm2 = plt.cm.ScalarMappable(cmap=deg_cmap, norm=plt.Normalize(0, 500))
    cb2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal")
    cb2.set_ticks([0, 200, 400]); cb2.ax.tick_params(labelsize=7.0, pad=1)
    fig.text(0.385, 0.842, "DEG (#)", ha="center", va="bottom", fontsize=7.6)

    # (iii) HTT CAG repeat-length distributions
    ax_p3.set_xlim(-0.02, 1.03); ax_p3.set_ylim(*ylim_all)
    for sp in ("top", "right", "left"):
        ax_p3.spines[sp].set_visible(False)
    ax_p3.set_yticks([])
    ticks_cag = [40, 140, 400, 800, 1200]
    ticks_x = _cag_to_x6e(np.array(ticks_cag, dtype=np.float64))
    ax_p3.set_xticks(ticks_x)
    ax_p3.set_xticklabels([str(t) for t in ticks_cag], fontsize=8.0)
    ax_p3.set_xlabel("HTT CAG repeat length", fontsize=9.2)
    for tx in ticks_x:
        ax_p3.axvline(tx, color="#D8D8D8", ls="--", lw=0.7, zorder=0)

    x_main = float(_cag_to_x6e(np.array([41.0]))[0])
    for rname, ry in zip(all_rows_order, row_ys):
        ax_p3.axhline(ry - 0.48, color="#444444", lw=0.5, zorder=1)
        sdf = rs_cache[rname]
        cag_v = sdf["cag_repeats_mean_exp"].to_numpy(dtype=np.float64)
        xv = _cag_to_x6e(cag_v)
        # Density-scaled vertical jitter so dense regions form a sleek horizontal violin
        if len(xv) > 10:
            kde_x = stats.gaussian_kde(xv, bw_method=0.22)
            dens = kde_x(xv)
            dens = dens / max(dens.max(), 1e-9)
        else:
            dens = np.full(len(xv), 0.35)
        jy = rng.uniform(-1.0, 1.0, size=len(xv)) * (0.07 + 0.27 * dens)
        is_cd = (sdf["Comparison_group"].astype(str) == "HD_Cd").to_numpy()
        cols = np.where(is_cd, cd_col, nac_col)
        ord_j = rng.permutation(len(xv))
        ax_p3.scatter(xv[ord_j], ry + jy[ord_j], c=cols[ord_j], s=11, alpha=0.82,
                      edgecolors="#222222", linewidths=0.25, zorder=3, rasterized=True)
        # Vertical median markers (main 41, NAc median, Cd median)
        ax_p3.plot([x_main, x_main], [ry - 0.38, ry + 0.38], color="black", lw=1.2, zorder=4)
        cd_med = float(sdf.loc[is_cd, "cag_repeats_mean_exp"].median())
        nac_med = float(sdf.loc[~is_cd, "cag_repeats_mean_exp"].median())
        ax_p3.plot([_cag_to_x6e([nac_med])[0]] * 2, [ry - 0.38, ry + 0.38], color=nac_col, lw=2.2, zorder=5)
        ax_p3.plot([_cag_to_x6e([cd_med])[0]] * 2, [ry - 0.38, ry + 0.38], color=cd_col, lw=2.2, zorder=5)
        ax_p3.text(1.02, ry + 0.22, f"n={len(sdf)}", ha="right", va="bottom", fontsize=7.6, color="#222222")

    fig.text(0.655, 0.915, "(iii) Distribution of HTT CAG repeat\nlengths of the expanded allele",
             ha="center", va="top", fontsize=9.2, fontweight="bold")
    # Legend markers above (iii)
    fig.text(0.54, 0.840, "— main expanded allele (41)", color="black", fontsize=7.8, va="center")
    fig.text(0.54, 0.818, "— NAc median", color=nac_col, fontsize=7.8, fontweight="bold", va="center")
    fig.text(0.54, 0.796, "— Cd median", color=cd_col, fontsize=7.8, fontweight="bold", va="center")
    h_reg = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=cd_col,
                   markeredgecolor="black", markeredgewidth=0.6, label="Cd"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=nac_col,
                   markeredgecolor="black", markeredgewidth=0.6, label="NAc"),
    ]
    fig.legend(handles=h_reg, loc="upper left", bbox_to_anchor=(0.73, 0.835), ncol=2, frameon=False, fontsize=8.5)

    # (iv) Expansion index heatmap (magma, 0..140 cap)
    ei_cmap = plt.get_cmap("magma")
    for idx_r, rname in enumerate(all_rows_order):
        ry = row_ys[idx_r]
        srow = sum_df.iloc[idx_r]
        for ci, col_k in enumerate(("ei_mean_Cd", "ei_mean_NAc")):
            val = np.clip(float(srow[col_k]), 0.0, 140.0)
            rgba = ei_cmap(val / 140.0)
            ax_p4.add_patch(Rectangle((ci, ry - 0.48), 1.0, 0.96, facecolor=rgba, edgecolor="#222222", lw=0.55))
            if rname == "pan-MSN" and ci == 0 and p_ei_one < 0.05:
                ax_p4.text(ci + 0.5, ry - 0.04, "*", ha="center", va="center", fontsize=12, fontweight="bold", color="white")
    fig.text(0.925, 0.915, "(iv) Expansion index", ha="center", va="top", fontsize=9.2, fontweight="bold")
    cax4 = fig.add_axes([0.895, 0.815, 0.06, 0.018])
    sm4 = plt.cm.ScalarMappable(cmap=ei_cmap, norm=plt.Normalize(0, 140))
    cb4 = fig.colorbar(sm4, cax=cax4, orientation="horizontal")
    cb4.set_ticks([0, 50, 100]); cb4.ax.tick_params(labelsize=7.0, pad=1)
    fig.text(0.925, 0.842, "Avg. CAG repeats\nabove main allele (#)", ha="center", va="bottom", fontsize=7.2)

    # Note at bottom documenting corrected Data S14 row order
    fig.text(0.02, 0.015,
             "Note: Panel (ii) displays verified Data S14 counts (D1 striosome = 362/28, D1 matrix = 429/84), correcting a row swap in printed Figure 6E(ii).",
             fontsize=7.3, color="#444444", style="italic")

    fig.savefig(out_dir / "fig6e.png", dpi=300)
    fig.savefig(out_dir / "fig6e.pdf", dpi=300)
    plt.close(fig)

    metrics = {
        "propeller_all_6_stars_exact": bool(stars_ok),
        "deg_pan_msn_cd": int(s14_degs[("pan-MSN", "Cd")]),
        "deg_pan_msn_nac": int(s14_degs[("pan-MSN", "NAc")]),
        "deg_d1_matrix_cd_s14": int(s14_degs[("D1 matrix", "Cd")]),
        "deg_d1_matrix_nac_s14": int(s14_degs[("D1 matrix", "NAc")]),
        "deg_d1_striosome_cd_s14": int(s14_degs[("D1 striosome", "Cd")]),
        "deg_d1_striosome_nac_s14": int(s14_degs[("D1 striosome", "NAc")]),
        "deg_d1_striosome_cd_printed_swap": int(s14_degs[("D1 striosome", "Cd")]),
        "deg_d1_matrix_cd_pydeseq2": int(py_lookup[("D1 matrix", "Cd")]),
        "deg_d1_striosome_cd_pydeseq2": int(py_lookup[("D1 striosome", "Cd")]),
        "n_repeat_sized_pan_msn": int(len(rs_cache["pan-MSN"])),
        "n_repeat_sized_interneurons": int(len(rs_cache["pan-interneuron"])),
        "n_repeat_sized_pan_glia": int(len(rs_cache["pan-glia"])),
        "n_repeat_sized_derepressed": int(len(rs_cache["De-repressed"])),
        "n_repeat_sized_d2_striosome": int(len(rs_cache["D2 striosome"])),
        "n_repeat_sized_d2_matrix": int(len(rs_cache["D2 matrix"])),
        "n_repeat_sized_d2_outlier": int(len(rs_cache["D2 outlier"])),
        "n_repeat_sized_d1_striosome": int(len(rs_cache["D1 striosome"])),
        "n_repeat_sized_d1_matrix": int(len(rs_cache["D1 matrix"])),
        "n_repeat_sized_d1_outlier": int(len(rs_cache["D1 outlier"])),
        "n_repeat_sized_d1_interface": int(len(rs_cache["D1 interface"])),
        "pan_msn_ei_paired_t": round(float(t_ei), 4),
        "pan_msn_ei_paired_t_p_one_tailed": round(p_ei_one, 5),
        "pan_msn_ei_paired_t_p_lt_005": bool(p_ei_one < 0.05),
    }
    write_outputs(
        out_dir=out_dir,
        recipe_id="fig6e",
        panel="Figure 6E",
        script_path=Path(__file__).resolve(),
        helper_paths=[THIS_DIR / "_rds_reader.py", THIS_DIR / "_track2_utils.py"],
        metrics=metrics,
        elapsed_s=time.perf_counter() - t0,
        figures=["fig6e.png", "fig6e.pdf"],
    )


if __name__ == "__main__":
    main()
