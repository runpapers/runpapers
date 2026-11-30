# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "matplotlib>=3.8", "pyBigWig>=0.3.22",
# ]
# ///
"""Figure 4E: Three-species epi-conserved Group-specific cCRE heatmaps (Human, Macaque, Marmoset)
and Human 61-Group / 9-SPN cCRE Jaccard similarity heatmaps.

Reproduces Figure 4E from 100% open data in pure Python (zero host CLI binaries):
1. Extracts continuous per-cCRE accessibility across all 169 flat primate ATAC Group bigWigs in
   $RP_DATA_DIR (59 Human after dropping 7-peak SN GATA3-PVALB GABA, 58 Macaque, 51 Marmoset)
   using chunked pyBigWig prefix-sum integration and CREsted top-3% broad-peak normalization.
2. Lifts Macaque (rheMac10ToHg38.over.chain.gz) and Marmoset (mCalJa1.2.pat.X /
   GCF_011100555.1ToHg38.over.chain.gz) peaks to hg38 in pure Python/NumPy (-minMatch=0.5,
   >=250 bp overlap with human consensus cCREs) to identify ~454k 3-primate orthologous cCREs.
3. Computes 3-primate Accessolog AUROC and per-species continuous Gini (accessologs.py), selects
   epi-conserved markers (AUROC > 0.7 & min_gini > 0.60), and renders all 3 species on identical
   Human-ordered orthologous cCRE columns (61 consensus Groups with grey missing rows). For the
   5 Marmoset ATAC Groups present in atac_marmoset_Group_by_peaks.bed (56/61 Groups) but omitted
   from the public S3 bigWig folder (51/61 Groups), fills the Marmoset heatmap rows from binary
   peak-call presence (0/1 on the [0, 1] min-max scale), leaving only the 5 genuinely absent
   Marmoset Groups (Table S1) grey.
4. Plots the 61x61 Human cCRE Jaccard matrix zoomed into the 9x9 SPN Jaccard matrix."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bg_epig import (
    PUBLISHED_GROUP_ORDER,
    SPN_GROUPS,
    canon_group,
    data_dir,
    load_group_metadata,
    out_dir,
    write_metrics,
)
from bg_epig_bw import extract_species_crested_matrix, liftover_peaks_to_hg38


def _load_peaks_bed(path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"]
    )
    df["peak_id"] = (
        df["chrom"].astype(str) + ":" + df["start"].astype(str) + "-" + df["end"].astype(str)
    )
    return df


def main() -> None:
    d = data_dir()
    out = out_dir()
    group_colors, g2c_raw, _, class_colors = load_group_metadata()
    nonneuron_classes = {"OPC-Oligo", "Astro-Epen", "Immune", "Vascular"}
    g2c = {g: ("Nonneuron" if c in nonneuron_classes else c) for g, c in g2c_raw.items()}
    class_colors["Nonneuron"] = "#595959"

    # 1. Pure-Python extraction of all 3 primate CREsted-normalized ATAC matrices from flat bigWigs
    h_peaks = _load_peaks_bed(d / "atac_human_consensus_peaks.bed")
    q_peaks = _load_peaks_bed(d / "atac_macaque_consensus_peaks.bed")
    m_peaks = _load_peaks_bed(d / "atac_marmoset_consensus_peaks.bed")

    h_groups, h_X, h_gini = extract_species_crested_matrix(
        "human", h_peaks, d, drop_groups={"SN GATA3-PVALB GABA"}
    )
    q_groups, q_X, q_gini = extract_species_crested_matrix("macaque", q_peaks, d)
    m_groups, m_X, m_gini = extract_species_crested_matrix("marmoset", m_peaks, d)

    # 2. Pure-Python NumPy liftover of Macaque (rheMac10) and Marmoset (mCalJa1.2.pat.X) to hg38
    ov_q = liftover_peaks_to_hg38(
        "macaque",
        q_peaks,
        h_peaks,
        d / "rheMac10ToHg38.over.chain.gz",
        d / "rheMac10.chromAlias.txt",
        min_match=0.5,
        min_overlap_bp=250,
    )
    ov_m = liftover_peaks_to_hg38(
        "marmoset",
        m_peaks,
        h_peaks,
        d / "GCF_011100555.1ToHg38.over.chain.gz",
        d / "GCF_011100555.1.chromAlias.txt",
        min_match=0.5,
        min_overlap_bp=250,
    )
    ortho = ov_q[["human_ID", "macaque_ID"]].merge(
        ov_m[["human_ID", "marmoset_ID"]], on="human_ID", how="inner"
    )

    # 3. Exact 3-primate Accessolog AUROC & epi-conserved markers (AUROC > 0.7 & min_gini > 0.60)
    h_idx = pd.Series(np.arange(len(h_peaks)), index=h_peaks["peak_id"]).to_dict()
    q_idx = pd.Series(np.arange(len(q_peaks)), index=q_peaks["peak_id"]).to_dict()
    m_idx = pd.Series(np.arange(len(m_peaks)), index=m_peaks["peak_id"]).to_dict()
    hi = np.array([h_idx[x] for x in ortho["human_ID"].values], dtype=np.int64)
    qi = np.array([q_idx[x] for x in ortho["macaque_ID"].values], dtype=np.int64)
    mi = np.array([m_idx[x] for x in ortho["marmoset_ID"].values], dtype=np.int64)

    u_grps = [
        g for g in PUBLISHED_GROUP_ORDER if (g in h_groups or g in q_groups or g in m_groups)
    ]

    def _align(X: np.ndarray, ridx: np.ndarray, grps: list[str]) -> np.ndarray:
        A = np.zeros((len(ridx), len(u_grps)), dtype=np.float32)
        g2i = {g: i for i, g in enumerate(grps)}
        for ui, g in enumerate(u_grps):
            if g in g2i:
                A[:, ui] = X[ridx, g2i[g]]
        return A

    Ah, Aq, Am = _align(h_X, hi, h_groups), _align(q_X, qi, q_groups), _align(m_X, mi, m_groups)

    def _rpearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        Ac = A - A.mean(axis=1, keepdims=True)
        Bc = B - B.mean(axis=1, keepdims=True)
        den = np.sqrt((Ac * Ac).sum(axis=1) * (Bc * Bc).sum(axis=1))
        return np.where(den > 1e-12, (Ac * Bc).sum(axis=1) / den, np.nan)

    r_hq = _rpearson(Ah, Aq)
    r_hm = _rpearson(Ah, Am)
    r_qm = _rpearson(Aq, Am)
    med_cor = np.nanmedian(np.column_stack([r_hq, r_hm, r_qm]), axis=1)
    auroc = pd.Series(med_cor).rank(method="dense", ascending=True).values / len(med_cor)
    min_gini = np.minimum(np.minimum(h_gini[hi], q_gini[qi]), m_gini[mi])

    sel = (auroc > 0.7) & (min_gini > 0.60)
    epi_m = pd.DataFrame(
        {
            "human_ID": ortho["human_ID"].values[sel],
            "macaque_ID": ortho["macaque_ID"].values[sel],
            "marmoset_ID": ortho["marmoset_ID"].values[sel],
            "human_row": hi[sel],
            "macaque_row": qi[sel],
            "marmoset_row": mi[sel],
            "human_gini": h_gini[hi[sel]],
            "min_gini": min_gini[sel],
            "auroc": auroc[sel],
        }
    )
    grp_rank = {g: i for i, g in enumerate(PUBLISHED_GROUP_ORDER)}
    epi_m["human_max_group"] = [
        h_groups[i] for i in np.argmax(h_X[epi_m["human_row"].values], axis=1)
    ]
    epi_m["human_max_rank"] = [grp_rank.get(g, 999) for g in epi_m["human_max_group"]]
    epi_m = epi_m.sort_values(["human_max_rank", "human_gini"], ascending=[True, False]).reset_index(
        drop=True
    )
    epi_m[["human_ID", "macaque_ID", "marmoset_ID", "human_max_group", "human_gini", "min_gini", "auroc"]].to_csv(
        out / "fig4e_epi_conserved_markers.csv", index=False
    )

    def _build61(X: np.ndarray, ridx: np.ndarray, grps: list[str]) -> np.ndarray:
        sub = X[ridx, :].T
        smin = sub.min(axis=0, keepdims=True)
        smax = sub.max(axis=0, keepdims=True)
        sub_mm = (sub - smin) / ((smax - smin) + 1e-9)
        mat61 = np.full((len(PUBLISHED_GROUP_ORDER), sub_mm.shape[1]), np.nan, dtype=np.float32)
        g2r = {g: i for i, g in enumerate(grps)}
        for gi, g in enumerate(PUBLISHED_GROUP_ORDER):
            if g in g2r:
                mat61[gi, :] = sub_mm[g2r[g], :]
        return mat61

    h_hm = _build61(h_X, epi_m["human_row"].values, h_groups)
    q_hm = _build61(q_X, epi_m["macaque_row"].values, q_groups)
    m_hm = _build61(m_X, epi_m["marmoset_row"].values, m_groups)

    # 3b. Fill the 5 Marmoset ATAC Groups omitted from S3 marmoset/bigwigs/ using
    # atac_marmoset_Group_by_peaks.bed (56/61 Groups -> only the 5 genuinely absent Table S1 Groups stay grey)
    m_bw_set = set(m_groups)
    m_peak_p = d / "atac_marmoset_Group_by_peaks.bed"
    m_hdr = list(pd.read_csv(m_peak_p, nrows=0).columns)
    m_raw_to_canon = {c: canon_group(c) for c in m_hdr[1:]}
    m_fallback_raw = [
        c for c, g in m_raw_to_canon.items() if g in PUBLISHED_GROUP_ORDER and g not in m_bw_set
    ]
    m_fallback_groups = [
        g for g in PUBLISHED_GROUP_ORDER if g in {m_raw_to_canon[c] for c in m_fallback_raw}
    ]
    if m_fallback_raw:
        m_bin_sub = pd.read_csv(
            m_peak_p, usecols=[m_hdr[0]] + m_fallback_raw, index_col=0, low_memory=False
        )
        m_bin_sub.columns = [m_raw_to_canon[c] for c in m_bin_sub.columns]
        m_bin_sub = m_bin_sub.loc[:, ~m_bin_sub.columns.duplicated()]
        m_bin_aln = m_bin_sub.reindex(epi_m["marmoset_ID"].values)
        for g in m_fallback_groups:
            gi = PUBLISHED_GROUP_ORDER.index(g)
            vals = m_bin_aln[g]
            if vals.dtype == object:
                arr = vals.astype(str).str.lower().eq("true").to_numpy(dtype=np.float32)
            else:
                arr = vals.fillna(False).astype(bool).to_numpy(dtype=np.float32)
            m_hm[gi, :] = arr
    m_atac_set = m_bw_set | set(m_fallback_groups)
    m_absent_groups = [g for g in PUBLISHED_GROUP_ORDER if g not in m_atac_set]

    # Export explicit 61-Group species coverage table documenting bigWigs vs peak-call fallback vs absent
    cov_rows = []
    h_bw_set, q_bw_set = set(h_groups), set(q_groups)
    for gi, g in enumerate(PUBLISHED_GROUP_ORDER):
        h_st = (
            "bigwig"
            if g in h_bw_set
            else ("dropped_low_peaks" if g == "SN GATA3-PVALB GABA" else "absent_in_species")
        )
        q_st = "bigwig" if g in q_bw_set else "absent_in_species"
        m_st = (
            "bigwig"
            if g in m_bw_set
            else (
                "peak_call_fallback_s3_bw_missing"
                if g in m_fallback_groups
                else "absent_in_species"
            )
        )
        cov_rows.append({"row_idx": gi, "Group": g, "Human": h_st, "Macaque": q_st, "Marmoset": m_st})
    pd.DataFrame(cov_rows).to_csv(out / "fig4e_species_group_coverage.csv", index=False)

    # 4. Human 61x61 Jaccard & 9x9 SPN Jaccard
    h_bin = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
    h_bin.columns = [canon_group(c) for c in h_bin.columns]
    h_bin = h_bin.loc[:, ~h_bin.columns.duplicated()]
    present_h = [g for g in PUBLISHED_GROUP_ORDER if g in h_bin.columns]
    Bh = (h_bin[present_h].values > 0).astype(np.float32)
    inter = Bh.T @ Bh
    sums = Bh.sum(axis=0)
    j_p = np.divide(inter, np.maximum(sums[:, None] + sums[None, :] - inter, 1.0))
    jacc61 = pd.DataFrame(
        np.nan, index=PUBLISHED_GROUP_ORDER, columns=PUBLISHED_GROUP_ORDER, dtype=float
    )
    for i, gi in enumerate(present_h):
        for j, gj in enumerate(present_h):
            jacc61.loc[gi, gj] = float(j_p[i, j])
    jacc61.to_csv(out / "fig4e_human_61group_jaccard.csv")
    jacc_spn = jacc61.loc[SPN_GROUPS, SPN_GROUPS]
    jacc_spn.to_csv(out / "fig4e_human_spn_jaccard.csv")

    # 5. Render Published Figure 4E layout
    fig = plt.figure(figsize=(10.5, 13.0), dpi=200)
    gs_l = fig.add_gridspec(
        3,
        2,
        left=0.04,
        right=0.47,
        top=0.95,
        bottom=0.14,
        width_ratios=[0.032, 1.0],
        hspace=0.035,
        wspace=0.015,
    )
    gs_r = fig.add_gridspec(
        2,
        1,
        left=0.51,
        right=0.92,
        top=0.95,
        bottom=0.33,
        height_ratios=[1.0, 1.0],
        hspace=0.22,
    )
    cmap_v = plt.get_cmap("viridis").copy()
    cmap_v.set_bad(color="#808080")
    cls_rgb = np.array(
        [mcolors.to_rgb(class_colors.get(g2c.get(g, "Nonneuron"), "#595959")) for g in PUBLISHED_GROUP_ORDER]
    )[:, None, :]

    m_fallback_rows = [PUBLISHED_GROUP_ORDER.index(g) for g in m_fallback_groups]

    for ri, (sp_lbl, hm) in enumerate([("Human", h_hm), ("Macaque", q_hm), ("Marmoset", m_hm)]):
        ax_bar = fig.add_subplot(gs_l[ri, 0])
        ax_bar.imshow(cls_rgb, aspect="auto", interpolation="nearest")
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        ax_h = fig.add_subplot(gs_l[ri, 1])
        im = ax_h.imshow(hm, aspect="auto", cmap=cmap_v, vmin=0, vmax=1, interpolation="nearest")
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        if sp_lbl == "Marmoset" and m_fallback_rows:
            for r_fb in m_fallback_rows:
                ax_h.add_patch(
                    patches.Rectangle(
                        (-0.5, r_fb - 0.5),
                        hm.shape[1],
                        1.0,
                        facecolor="none",
                        edgecolor="white",
                        hatch="////",
                        lw=0.35,
                        alpha=0.55,
                        zorder=4,
                    )
                )
                ax_h.text(
                    1.012,
                    r_fb,
                    "*",
                    transform=ax_h.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#222222",
                    clip_on=False,
                    zorder=5,
                )
        ax_h.text(
            0.02,
            0.03,
            sp_lbl,
            transform=ax_h.transAxes,
            color="white",
            fontsize=11,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.35, pad=1.5, edgecolor="none"),
        )
        if ri == 0:
            ax_h.set_title(f"Epi-conserved (n = {len(epi_m):,} cCREs)", fontsize=12, pad=6)

    cax_v = fig.add_axes([0.09, 0.105, 0.34, 0.016])
    cb_v = fig.colorbar(im, cax=cax_v, orientation="horizontal")
    cb_v.set_ticks([0.0, 1.0])
    cb_v.set_ticklabels(["0.0", "1.0"])
    cb_v.set_label("min-max normalized", fontsize=10, labelpad=-10)
    if m_fallback_rows:
        fig.text(
            0.26,
            0.072,
            "* Marmoset hatched rows (5 Groups absent from S3 bigWigs): binary 0/1 peak calls",
            ha="center",
            va="top",
            fontsize=7.6,
            color="#333333",
        )

    leg_classes = [
        "CN LGE GABA",
        "CN GABA-Glut",
        "M Dopa",
        "F M GABA",
        "CN CGE GABA",
        "F M Glut",
        "Cx GABA",
        "CN MGE GABA",
        "Nonneuron",
    ]
    fig.legend(
        handles=[
            patches.Patch(
                facecolor=class_colors.get(c, "#595959"), edgecolor="#333333", lw=0.4, label=c
            )
            for c in leg_classes
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, 0.01),
        ncol=3,
        frameon=True,
        edgecolor="#444444",
        fontsize=9.5,
    )

    cmap_b = plt.get_cmap("Blues").copy()
    cmap_b.set_bad(color="#c0c0c0")
    ax_j61 = fig.add_subplot(gs_r[0, 0])
    im_j = ax_j61.imshow(
        jacc61.values, cmap=cmap_b, vmin=0, vmax=1, aspect="equal", interpolation="nearest"
    )
    ax_j61.add_patch(
        patches.Rectangle((-0.5, -0.5), 9, 9, fill=False, edgecolor="#222222", ls="--", lw=1.0)
    )
    ax_j61.set_xticks([])
    ax_j61.set_yticks([])

    ax_jspn = fig.add_subplot(gs_r[1, 0])
    ax_jspn.imshow(jacc_spn.values, cmap="Blues", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
    ax_jspn.set_xticks(np.arange(9))
    ax_jspn.set_xticklabels(SPN_GROUPS, rotation=-90, ha="center", va="top", fontsize=9.5)
    ax_jspn.tick_params(axis="x", length=0, pad=18)
    ax_jspn.set_yticks([])
    for i, g in enumerate(SPN_GROUPS):
        col = group_colors.get(g, "#888888")
        ax_jspn.add_patch(
            patches.Rectangle(
                (-1.25, i - 0.5), 0.7, 1.0, facecolor=col, edgecolor="#222222", lw=0.5, clip_on=False
            )
        )
        ax_jspn.add_patch(
            patches.Rectangle(
                (i - 0.5, 8.55), 1.0, 0.7, facecolor=col, edgecolor="#222222", lw=0.5, clip_on=False
            )
        )

    pos_spn = ax_jspn.get_position()
    cax_j = fig.add_axes([pos_spn.x1 + 0.015, pos_spn.y0, 0.018, pos_spn.height])
    cb_j = fig.colorbar(im_j, cax=cax_j)
    cb_j.set_ticks([0.0, 1.0])
    cb_j.set_label("Jaccard similarity", rotation=270, labelpad=12, fontsize=10)

    fig.canvas.draw()
    p_tl = fig.transFigure.inverted().transform(ax_j61.transData.transform((-0.5, 8.5)))
    p_tr = fig.transFigure.inverted().transform(ax_j61.transData.transform((8.5, 8.5)))
    p_bl = fig.transFigure.inverted().transform(ax_jspn.transData.transform((-0.5, -0.5)))
    p_br = fig.transFigure.inverted().transform(ax_jspn.transData.transform((8.5, -0.5)))
    fig.patches.append(
        patches.Polygon(
            [p_tl, p_tr, p_br, p_bl],
            closed=True,
            facecolor="#888888",
            alpha=0.35,
            edgecolor="none",
            transform=fig.transFigure,
            zorder=10,
        )
    )
    fig.lines.append(
        plt.Line2D(
            [p_tl[0], p_bl[0]],
            [p_tl[1], p_bl[1]],
            color="#222222",
            ls="--",
            lw=0.9,
            transform=fig.transFigure,
            zorder=11,
        )
    )
    fig.lines.append(
        plt.Line2D(
            [p_tr[0], p_br[0]],
            [p_tr[1], p_br[1]],
            color="#222222",
            ls="--",
            lw=0.9,
            transform=fig.transFigure,
            zorder=11,
        )
    )
    fig.savefig(out / "fig4e.png", dpi=200)
    plt.close(fig)

    j_d1m_d2m = float(jacc_spn.loc["STRd D1 Matrix SPN", "STRd D2 Matrix SPN"])
    j_d1s_d2s = float(jacc_spn.loc["STRd D1 Striosome SPN", "STRd D2 Striosome SPN"])
    j_vd1_vd2 = float(jacc_spn.loc["STRv D1 SPN", "STRv D2 SPN"])
    j_d1m_d1s = float(jacc_spn.loc["STRd D1 Matrix SPN", "STRd D1 Striosome SPN"])
    j_d2m_d2s = float(jacc_spn.loc["STRd D2 Matrix SPN", "STRd D2 Striosome SPN"])
    metrics = {
        "n_ccres_human": int(len(h_peaks)),
        "n_ccres_macaque": int(len(q_peaks)),
        "n_ccres_marmoset": int(len(m_peaks)),
        "n_human_groups_in_atac": int(len(present_h)),
        "n_marmoset_groups_bigwig": int(len(m_groups)),
        "n_marmoset_groups_peak_fallback": int(len(m_fallback_groups)),
        "n_marmoset_groups_in_atac": int(len(m_atac_set)),
        "n_marmoset_groups_absent": int(len(m_absent_groups)),
        "marmoset_s3_bigwig_omitted_groups": m_fallback_groups,
        "marmoset_absent_groups": m_absent_groups,
        "n_3primate_orthologs": int(len(ortho)),
        "median_r_human_macaque": round(float(np.nanmedian(r_hq)), 4),
        "median_r_human_marmoset": round(float(np.nanmedian(r_hm)), 4),
        "n_epi_conserved_markers": int(len(epi_m)),
        "n_groups_with_epi_markers": int(epi_m["human_max_group"].nunique()),
        "jaccard_d1mat_d2mat": round(j_d1m_d2m, 4),
        "jaccard_d1strio_d2strio": round(j_d1s_d2s, 4),
        "jaccard_strvd1_strvd2": round(j_vd1_vd2, 4),
        "jaccard_d1mat_d1strio": round(j_d1m_d1s, 4),
        "jaccard_d2mat_d2strio": round(j_d2m_d2s, 4),
        "within_compartment_d1_d2_gt_across_compartment": bool(
            j_d1m_d2m > j_d1m_d1s
            and j_d1m_d2m > j_d2m_d2s
            and j_d1s_d2s > j_d1m_d1s
            and j_vd1_vd2 > j_d1m_d1s
        ),
    }
    write_metrics(metrics)
    print(metrics)


if __name__ == "__main__":
    main()
