# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "pyfaidx>=0.8", "pyBigWig>=0.3.22",
# ]
# ///
"""Figure 4D: TF-motif evolutionary conservation versus cell-type specificity across human basal ganglia cCREs.

Reproduces Figure 4D from 100% open data in pure Python (zero host CLI binaries):
1. Extracts continuous per-cCRE accessibility across 59 human consensus Groups from all 60 flat
   human ATAC bigWigs in $RP_DATA_DIR (dropping SN GATA3-PVALB GABA with 7 peaks, matching
   human_preprocess_analysis.py), applies CREsted top-3% broad-peak normalization
   (gini_std_threshold=1.0), and computes continuous Gini specificity.
2. Scores 447-mammal branch-length-weighted phylogenetic evolutionary distance across leaf and
   ancestral internal branches of hg38.447way.nh.txt from UCSC's open cactus447waySummary.bb
   (unweighted >=90% syntenic span excluding unsequenced gap entries, matching
   phylo_tree_full_traversal.py).
3. Scans JASPAR2024 CORE vertebrate non-redundant motifs across 120,000 uniformly sampled human
   cCREs with exact MEME/FIMO p < 1e-4 dynamic-programming score thresholds, annotates GENCODE
   v46 protein-coding promoters (-1 kb/+500 bp), and colors TF DNA-binding domain classes from
   Lambert et al. (DatabaseExtract_v_1.01.csv)."""
from __future__ import annotations

import gzip
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyfaidx import Fasta

from bg_epig import data_dir, out_dir, rp_seed, write_metrics
from bg_epig_bw import extract_species_crested_matrix, score_cactus447_evodist

_ONEHOT_LUT = np.zeros((256, 4), dtype=np.float32)
_ONEHOT_LUT[ord("A")] = _ONEHOT_LUT[ord("a")] = [1, 0, 0, 0]
_ONEHOT_LUT[ord("C")] = _ONEHOT_LUT[ord("c")] = [0, 1, 0, 0]
_ONEHOT_LUT[ord("G")] = _ONEHOT_LUT[ord("g")] = [0, 0, 1, 0]
_ONEHOT_LUT[ord("T")] = _ONEHOT_LUT[ord("t")] = [0, 0, 0, 1]


def parse_jaspar_meme_exact(meme_path: Path) -> list[tuple[str, str, np.ndarray]]:
    """Parse JASPAR2024 MEME preserving exact motif_TF names and MEME pseudocount log2 PWMs."""
    motifs = []
    lines = meme_path.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("MOTIF "):
            parts = line.split()
            motif_id = parts[1]
            motif_tf = parts[2] if len(parts) >= 3 else parts[1]
            i += 1
            while i < len(lines) and not lines[i].startswith("letter-probability matrix:"):
                i += 1
            if i >= len(lines):
                break
            m_w = re.search(r"w=\s*(\d+)", lines[i])
            m_n = re.search(r"nsites=\s*(\d+)", lines[i])
            w = int(m_w.group(1)) if m_w else 0
            nsites = int(m_n.group(1)) if m_n else 20
            i += 1
            rows = []
            while i < len(lines) and len(rows) < w:
                vals = lines[i].strip().split()
                if len(vals) == 4:
                    rows.append([float(v) for v in vals])
                i += 1
            if len(rows) == w and w > 0:
                pfm = np.array(rows, dtype=np.float64).T
                pseudo = 0.1 / max(nsites, 20)
                probs = (pfm + pseudo * 0.25) / (pfm.sum(axis=0, keepdims=True) + pseudo)
                pwm = np.log2(probs / 0.25).astype(np.float64)
                motifs.append((motif_id, motif_tf, pwm))
        else:
            i += 1
    return motifs


def fimo_pvalue_threshold(pwm: np.ndarray, p_thresh: float = 1e-4, n_bins: int = 1000) -> float:
    """Exact MEME/FIMO 1D score-distribution DP for log2-odds score threshold at p <= p_thresh."""
    pmin = pwm.min(axis=0)
    pmax = pwm.max(axis=0)
    lo, hi = float(pmin.sum()), float(pmax.sum())
    if hi <= lo:
        return hi + 1.0
    scale = n_bins / (hi - lo)
    int_pwm = np.rint((pwm - pmin[None, :]) * scale).astype(np.int32)
    dist = np.zeros(int(int_pwm.max(axis=0).sum()) + 1, dtype=np.float64)
    dist[0] = 1.0
    cur_max = 0
    for col in range(pwm.shape[1]):
        vals = int_pwm[:, col]
        cmax = int(vals.max())
        new_dist = np.zeros(cur_max + cmax + 1, dtype=np.float64)
        for v in vals:
            new_dist[v : v + cur_max + 1] += 0.25 * dist[: cur_max + 1]
        dist = new_dist
        cur_max += cmax
    cdf_hi = np.cumsum(dist[::-1])[::-1]
    idx = np.where(cdf_hi <= p_thresh)[0]
    return lo + int(idx[0]) / scale if len(idx) else hi + 1.0


def annotate_promoters_gencode(peaks_df: pd.DataFrame, gtf_gz: Path) -> np.ndarray:
    """Flag human cCREs overlapping GENCODE v46 protein-coding promoters (-1 kb/+500 bp strand-aware)."""
    tss_by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(gtf_gz, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 9 and p[2] == "gene" and 'gene_type "protein_coding"' in p[8]:
                s, e, st = int(p[3]), int(p[4]), p[6]
                tss = s if st == "+" else e
                lo = max(tss - 1000, 0) if st == "+" else max(tss - 500, 0)
                hi = tss + 500 if st == "+" else tss + 1000
                tss_by_chr[p[0]].append((lo, hi))

    is_prom = np.zeros(len(peaks_df), dtype=np.float64)
    p_chr = peaks_df["chrom"].values
    p_s = peaks_df["start"].values
    p_e = peaks_df["end"].values
    for ch, ivs in tss_by_chr.items():
        m = p_chr == ch
        if not m.any():
            continue
        ri = np.where(m)[0]
        ps = np.array([a for a, _ in ivs], dtype=np.int64)
        pe = np.array([b for _, b in ivs], dtype=np.int64)
        ord_p = np.argsort(ps)
        ps, pe = ps[ord_p], pe[ord_p]
        max_w = int((pe - ps).max()) + 1
        for r_i in ri:
            s0, e0 = int(p_s[r_i]), int(p_e[r_i])
            hi = np.searchsorted(ps, e0, side="left")
            lo = max(0, np.searchsorted(ps, s0 - max_w, side="left"))
            if hi > lo and ((ps[lo:hi] < e0) & (pe[lo:hi] > s0)).any():
                is_prom[r_i] = 1.0
    return is_prom


def main() -> None:
    d = data_dir()
    out = out_dir()
    rng = np.random.default_rng(rp_seed())

    peaks_df = pd.read_csv(
        d / "atac_human_consensus_peaks.bed",
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
    )

    # 1. Pure-Python extraction of 59-Group human CREsted Gini from flat bigWigs in $RP_DATA_DIR
    h_groups, _, gini_all = extract_species_crested_matrix(
        "human",
        peaks_df,
        d,
        drop_groups={"SN GATA3-PVALB GABA"},
    )
    gini_all = gini_all.astype(np.float64)

    # 2. Annotate GENCODE v46 protein-coding promoters
    is_prom = annotate_promoters_gencode(peaks_df, d / "gencode.v46.annotation.gtf.gz")

    # 3. Open hg38 FASTA (decompressing hg38.fa.gz into a TemporaryDirectory so out_dir stays clean)
    tmp_ctx = tempfile.TemporaryDirectory()
    try:
        fa_p = d / "hg38.fa"
        if not fa_p.exists():
            gz_p = d / "hg38.fa.gz"
            if not gz_p.exists():
                raise FileNotFoundError(f"Expected hg38.fa.gz (or hg38.fa) in {d}")
            fa_p = Path(tmp_ctx.name) / "hg38.fa"
            with gzip.open(gz_p, "rb") as src, open(fa_p, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        fasta = Fasta(str(fa_p), as_raw=True)
        valid_chrs = set(fasta.keys())
        ok_idx = np.where(peaks_df["chrom"].isin(valid_chrs).values)[0]
        n_scan = min(120_000, len(ok_idx))
        samp_idx = rng.choice(ok_idx, size=n_scan, replace=False)

        p_chr = peaks_df["chrom"].values
        p_s = peaks_df["start"].values
        p_e = peaks_df["end"].values
        coords = list(zip(p_chr[samp_idx], p_s[samp_idx].astype(int), p_e[samp_idx].astype(int)))

        # 4. Score 447-mammal phylogenetic evo_distance from UCSC cactus447waySummary.bb + hg38.447way.nh.txt
        cons_vec = score_cactus447_evodist(
            d / "cactus447waySummary.bb",
            d / "hg38.447way.nh.txt",
            coords,
        )
        v_gini = gini_all[samp_idx]
        v_prom = is_prom[samp_idx]

        # 5. Exact FIMO (p < 1e-4) width-batched motif scan across JASPAR2024 CORE vertebrates
        motifs = parse_jaspar_meme_exact(d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")
        by_w: dict[int, list] = defaultdict(list)
        for mi, (mid, mtf, pwm) in enumerate(motifs):
            by_w[pwm.shape[1]].append((mi, mtf, pwm.astype(np.float32), fimo_pvalue_threshold(pwm, 1e-4)))
        w_mats = {}
        for w, items in sorted(by_w.items()):
            m_w = len(items)
            W = np.empty((w * 4, 2 * m_w), dtype=np.float32)
            idx_arr = np.array([it[0] for it in items], dtype=np.int64)
            thr_arr = np.array([it[3] for it in items], dtype=np.float32)
            for j, (_, _, pwm, _) in enumerate(items):
                W[:, j] = pwm.T.reshape(-1)
                W[:, m_w + j] = pwm[::-1, ::-1].T.reshape(-1)
            w_mats[w] = (W, idx_arr, thr_arr, m_w)

        M = len(motifs)
        cnt = np.zeros(M, dtype=np.int64)
        sum_g = np.zeros(M, dtype=np.float64)
        sum_p = np.zeros(M, dtype=np.float64)
        sum_c = np.zeros(M, dtype=np.float64)
        chr_lens = {ch: len(fasta[ch]) for ch in valid_chrs}

        CHUNK = 4000
        for b0 in range(0, n_scan, CHUNK):
            b1 = min(b0 + CHUNK, n_scan)
            bs = b1 - b0
            oh = np.zeros((bs, 500, 4), dtype=np.float32)
            for li in range(bs):
                ch, s, e = coords[b0 + li]
                sq = str(fasta[ch][max(0, int(s)) : min(chr_lens[ch], int(e))]).upper()[:500]
                raw = np.frombuffer(sq.encode("ascii", errors="replace"), dtype=np.uint8)
                oh[li, : len(raw)] = _ONEHOT_LUT[raw]
            st0, st1, st2 = oh.strides
            gb = v_gini[b0:b1]
            pb = v_prom[b0:b1]
            cb = cons_vec[b0:b1]
            for w, (W, idx_arr, thr_arr, m_w) in w_mats.items():
                n_pos = 500 - w + 1
                win_v = np.lib.stride_tricks.as_strided(
                    oh, shape=(bs, n_pos, w, 4), strides=(st0, st1, st1, st2)
                ).reshape(bs * n_pos, w * 4)
                sc = (win_v @ W).reshape(bs, n_pos, 2 * m_w)
                mx = np.maximum(sc[:, :, :m_w].max(axis=1), sc[:, :, m_w:].max(axis=1))
                hf = (mx >= thr_arr[None, :]).astype(np.float64)
                cnt[idx_arr] += hf.sum(axis=0).astype(np.int64)
                sum_g[idx_arr] += hf.T @ gb
                sum_p[idx_arr] += hf.T @ pb
                sum_c[idx_arr] += hf.T @ cb
        fasta.close()
    finally:
        tmp_ctx.cleanup()

    lambert = pd.read_csv(d / "DatabaseExtract_v_1.01.csv")
    sym_to_dbd = dict(zip(lambert["HGNC symbol"].astype(str).str.upper(), lambert["DBD"].astype(str)))
    rows = []
    for mi, (_, mtf, _) in enumerate(motifs):
        c = int(cnt[mi])
        if c < 20:
            continue
        rows.append(
            {
                "motif_TF": mtf,
                "n_hit_peaks_sampled": c,
                "frac_peaks": c / n_scan,
                "mean_evo_distance": sum_c[mi] / c,
                "mean_gini_score": sum_g[mi] / c,
                "mean_promoter_count": sum_p[mi] / c,
                "anno": sym_to_dbd.get(mtf.upper(), "Unknown"),
            }
        )
    res_df = pd.DataFrame(rows).drop_duplicates("motif_TF", keep="first").reset_index(drop=True)
    res_df.to_csv(out / "fig4d_tf_motifs_conservation_specificity.csv", index=False)

    # 6. Plot Conservation vs Cell-type specificity matching Published Figure 4D with zero label collisions
    fig, ax = plt.subplots(figsize=(5.8, 5.3), dpi=200)
    uniq_a = sorted(res_df["anno"].unique())
    tab20 = plt.get_cmap("tab20")
    cmap_d = {
        a: ("#808080" if a == "Unknown" else mcolors.to_hex(tab20(i % 20)))
        for i, a in enumerate(uniq_a)
    }
    for a in res_df.groupby("anno").size().sort_values(ascending=False).index:
        sub = res_df[res_df["anno"] == a]
        ax.scatter(
            sub["mean_evo_distance"],
            sub["mean_gini_score"],
            s=np.clip(sub["frac_peaks"].values * 220, 8, 90),
            alpha=0.88 if a != "Unknown" else 0.30,
            color=cmap_d[a],
            edgecolors="none",
        )

    rm = res_df.set_index("motif_TF")
    label_specs = [
        ("POU3F1", "POU/HOX", (-72, 10)),
        ("OTX2", "OTX2", (-24, 34)),
        ("ZNF135", "ZNF135", (-36, -34)),
        ("CTCF", "CTCF", (24, -18)),
        ("TCFL5", "TCFL5", (22, 16)),
        ("HINFP", "HINFP", (-66, -4)),
    ]
    for tf, lbl, (dx, dy) in label_specs:
        if tf in rm.index:
            ax.annotate(
                lbl,
                (float(rm.loc[tf, "mean_evo_distance"]), float(rm.loc[tf, "mean_gini_score"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=11,
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
            )

    x_lo, x_hi = float(res_df["mean_evo_distance"].min()), float(res_df["mean_evo_distance"].max())
    x_pad = 0.10 * (x_hi - x_lo)
    ax.set_xlim(x_lo - x_pad, x_hi + 1.6 * x_pad)
    y_lo, y_hi = float(res_df["mean_gini_score"].min()), float(res_df["mean_gini_score"].max())
    y_pad = 0.08 * (y_hi - y_lo)
    ax.set_ylim(y_lo - y_pad, y_hi + 1.3 * y_pad)
    ax.set_xlabel("Conservation proxy (447-way Cactus branch coverage)", fontsize=10.5)
    ax.set_ylabel("Cell type specificity (mean Gini score)", fontsize=10.5)
    ax.set_title("Figure 4D: TF-motif conservation vs cell-type specificity", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig4d.png", dpi=200)
    plt.close(fig)

    pou_g = float(rm.loc["POU3F1", "mean_gini_score"])
    otx_g = float(rm.loc["OTX2", "mean_gini_score"])
    znf_g = float(rm.loc["ZNF135", "mean_gini_score"])
    ctcf_g = float(rm.loc["CTCF", "mean_gini_score"])
    tcfl5_g = float(rm.loc["TCFL5", "mean_gini_score"])
    hinfp_g = float(rm.loc["HINFP", "mean_gini_score"])
    pou_e = float(rm.loc["POU3F1", "mean_evo_distance"])
    otx_e = float(rm.loc["OTX2", "mean_evo_distance"])
    znf_e = float(rm.loc["ZNF135", "mean_evo_distance"])
    ctcf_e = float(rm.loc["CTCF", "mean_evo_distance"])
    tcfl5_e = float(rm.loc["TCFL5", "mean_evo_distance"])
    hinfp_e = float(rm.loc["HINFP", "mean_evo_distance"])
    pou_p = float(rm.loc["POU3F1", "mean_promoter_count"])
    hinfp_p = float(rm.loc["HINFP", "mean_promoter_count"])
    tcfl5_p = float(rm.loc["TCFL5", "mean_promoter_count"])

    metrics = {
        "n_human_groups": len(h_groups),
        "n_motifs_scored": int(len(res_df)),
        "n_ccres_sampled": int(n_scan),
        "pou3f1_mean_gini_score": round(pou_g, 4),
        "otx2_mean_gini_score": round(otx_g, 4),
        "znf135_mean_gini_score": round(znf_g, 4),
        "ctcf_mean_gini_score": round(ctcf_g, 4),
        "tcfl5_mean_gini_score": round(tcfl5_g, 4),
        "hinfp_mean_gini_score": round(hinfp_g, 4),
        "pou3f1_mean_evo_distance": round(pou_e, 4),
        "otx2_mean_evo_distance": round(otx_e, 4),
        "znf135_mean_evo_distance": round(znf_e, 4),
        "ctcf_mean_evo_distance": round(ctcf_e, 4),
        "tcfl5_mean_evo_distance": round(tcfl5_e, 4),
        "hinfp_mean_evo_distance": round(hinfp_e, 4),
        "pou3f1_mean_promoter_count": round(pou_p, 4),
        "hinfp_mean_promoter_count": round(hinfp_p, 4),
        "tcfl5_mean_promoter_count": round(tcfl5_p, 4),
        "promoter_motifs_lower_gini_than_pou_hox": bool((hinfp_g < pou_g) and (tcfl5_g < pou_g)),
        "hinfp_higher_promoter_count_than_pou3f1": bool(hinfp_p > pou_p),
        "otx2_less_conserved_than_pou3f1": bool(otx_e < pou_e),
        "hinfp_more_conserved_than_otx2": bool(hinfp_e > otx_e),
        "ctcf_more_conserved_than_otx2": bool(ctcf_e > otx_e),
    }
    write_metrics(metrics)
    print(metrics)


if __name__ == "__main__":
    main()
