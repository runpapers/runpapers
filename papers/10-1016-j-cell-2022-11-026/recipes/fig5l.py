# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mappy>=2.24",
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pandas>=2.2,<3",
# ]
# ///
"""Figure 5L: RFX4 ChIP-seq promoter coverage tracks at NR2F1 and NR2F2 (pure-Python mappy)."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

import mappy as mp
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DATA_DIR = Path(os.environ["RP_DATA_DIR"])
OUT_DIR = Path(os.environ["RP_OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)

# GRCh38/hg38 canonical RefSeq promoter windows (+ strand) matching Figure 5L
LOCI = {
    "NR2F1": {
        "chrom": "chr5",
        "win_start": 93_582_000,
        "win_end": 93_585_850,
        "tss": 93_583_222,
        "cds_start": 93_585_024,
        "exon1_end": 93_585_486,
        "ext_start": 93_570_000,
        "ext_end": 93_590_000,
        "scale_bar": 50,
    },
    "NR2F2": {
        "chrom": "chr15",
        "win_start": 96_329_500,
        "win_end": 96_333_350,
        "tss": 96_330_700,
        "cds_start": 96_332_106,
        "exon1_end": 96_332_547,
        "ext_start": 96_325_000,
        "ext_end": 96_336_000,
        "scale_bar": 300,
    },
}

FRAG_EXT_BP = 150
KMER_LEN = 13


def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def build_ref_and_kmer_filter(data_dir: Path, tmp_dir: Path) -> tuple[Path, set[str]]:
    """Decompress chr5+chr15 FASTA for full-chromosome mappy index and build exact 13-mer target filter."""
    ref_fa = tmp_dir / "hg38_chr5_chr15.fa"
    target_kmers: set[str] = set()
    chrom_loci = {info["chrom"]: info for info in LOCI.values()}

    with open(ref_fa, "wb") as f_out:
        for name in ("chr5.fa.gz", "chr15.fa.gz"):
            with gzip.open(data_dir / name, "rb") as f_in:
                shutil.copyfileobj(f_in, f_out)

    # Extract target extended locus sequences and index all forward + revcomp 13-mers
    for cname, seq, _ in mp.fastx_read(str(ref_fa)):
        if cname in chrom_loci:
            info = chrom_loci[cname]
            sub = seq[info["ext_start"] : info["ext_end"]].upper()
            rc = revcomp(sub)
            for s in (sub, rc):
                for i in range(0, len(s) - KMER_LEN + 1):
                    km = s[i : i + KMER_LEN]
                    if "N" not in km:
                        target_kmers.add(km)
    return ref_fa, target_kmers


def align_fastq_to_loci(
    aligner: mp.Aligner,
    r1_path: Path,
    target_kmers: set[str],
    dedup_max: int = 1,
) -> tuple[dict[str, np.ndarray], int, int, int]:
    """Screen all R1 reads with exact 13-mer filter, verify uniquely on full chr5+chr15 with mappy."""
    cov = {
        gene: np.zeros(info["ext_end"] - info["ext_start"], dtype=np.int32)
        for gene, info in LOCI.items()
    }
    chrom_to_gene = {info["chrom"]: gene for gene, info in LOCI.items()}
    seen_5p: dict[tuple[str, int, int], int] = {}

    total_reads = 0
    candidate_reads = 0
    aligned_in_loci = 0
    buf = mp.ThreadBuffer()

    for _, seq, _ in mp.fastx_read(str(r1_path)):
        total_reads += 1
        # Two disjoint 13-mers in bases 7..33 (handles 35-bp NextSeq reads with cycle-6 N and <=1 mismatch)
        if len(seq) >= 33:
            if seq[7:20] not in target_kmers and seq[20:33] not in target_kmers:
                continue
        elif len(seq) >= 26:
            if seq[0:13] not in target_kmers and seq[13:26] not in target_kmers:
                continue
        else:
            continue
        candidate_reads += 1

        # Verify against FULL chr5+chr15 index to eliminate repeats / multi-mappers
        hits = [h for h in aligner.map(seq, buf=buf) if h.is_primary]
        if not hits:
            continue
        h = hits[0]
        if h.mapq < 10 or h.mlen < 24:
            continue
        gene = chrom_to_gene.get(h.ctg)
        if gene is None:
            continue
        info = LOCI[gene]
        es, ee = info["ext_start"], info["ext_end"]
        if h.r_en <= es or h.r_st >= ee:
            continue

        # MACS2-style PCR duplicate cap at 5' end
        pos5 = h.r_st if h.strand == 1 else h.r_en
        key = (gene, h.strand, pos5)
        cnt = seen_5p.get(key, 0)
        if cnt >= dedup_max:
            continue
        seen_5p[key] = cnt + 1
        aligned_in_loci += 1

        # 3' fragment extension (150 bp) matching MACS2 fragment pileup
        if h.strand == 1:
            f_st, f_en = h.r_st, h.r_st + FRAG_EXT_BP
        else:
            f_st, f_en = h.r_en - FRAG_EXT_BP, h.r_en
        a = max(0, f_st - es)
        b = min(ee - es, f_en - es)
        if b > a:
            cov[gene][a:b] += 1

    return cov, total_reads, candidate_reads, aligned_in_loci


def draw_gene_track(ax: plt.Axes, info: dict, y_mid: float) -> None:
    we = info["win_end"]
    tss = info["tss"]
    cds_st = info["cds_start"]
    ex1_en = info["exon1_end"]
    ax.add_patch(Rectangle((tss, y_mid - 0.14), cds_st - tss, 0.28, facecolor="black", edgecolor="none"))
    ax.add_patch(Rectangle((cds_st, y_mid - 0.34), ex1_en - cds_st, 0.68, facecolor="black", edgecolor="none"))
    ax.plot([ex1_en, we], [y_mid, y_mid], color="black", lw=1.2)
    step = (we - ex1_en) / 3.0
    for k in (1, 2):
        xp = ex1_en + k * step
        ax.annotate(
            "",
            xy=(xp + 40, y_mid),
            xytext=(xp - 40, y_mid),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.1, mutation_scale=9),
        )


def main() -> None:
    n_threads = max(1, min(8, os.cpu_count() or 1))
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmp:
        tmp_p = Path(tmp)
        ref_fa, target_kmers = build_ref_and_kmer_filter(DATA_DIR, tmp_p)
        # Short-read sensitive index (k=13, w=5) for 35-bp ChIP-seq reads
        aligner = mp.Aligner(
            str(ref_fa),
            k=13,
            w=5,
            min_cnt=1,
            min_chain_score=15,
            min_dp_score=20,
            best_n=2,
            n_threads=n_threads,
        )
        if not aligner:
            raise RuntimeError("Failed to build mappy short-read index for chr5+chr15")

        chip_cov, chip_reads, chip_cand, chip_in_loci = align_fastq_to_loci(
            aligner,
            DATA_DIR / "SRR22028062_1.fastq.gz",
            target_kmers=target_kmers,
            dedup_max=1,
        )
        inp_cov, inp_reads, inp_cand, inp_in_loci = align_fastq_to_loci(
            aligner,
            DATA_DIR / "SRR22028061_1.fastq.gz",
            target_kmers=target_kmers,
            dedup_max=1,
        )

    bed = pd.read_csv(
        DATA_DIR / "GSE216477_ChIP_RFX4_peaks.bed.gz",
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "name", "score"],
    )

    bin_rows = []
    stats = {}
    for gene, info in LOCI.items():
        es, ws, we = info["ext_start"], info["win_start"], info["win_end"]
        c_win = chip_cov[gene][ws - es : we - es]
        i_win = inp_cov[gene][ws - es : we - es]
        tss = info["tss"]
        # 20 kb region centered around the TSS (TSS - 10 kb to TSS + 10 kb, STAR Methods p. e10)
        peaks_20k = bed[
            (bed["chrom"] == info["chrom"])
            & (bed["end"] >= tss - 10_000)
            & (bed["start"] <= tss + 10_000)
        ]
        # Sequencing-depth-normalized enrichment of ChIP summit over Input mean in extended window
        chip_peak_cpm = float(c_win.max()) / max(1.0, chip_reads / 1e6)
        inp_bg_cpm = max(0.2, float(inp_cov[gene].mean())) / max(1.0, inp_reads / 1e6)
        enr = float(chip_peak_cpm / max(1e-6, inp_bg_cpm))

        summit_pos = int(ws + np.argmax(c_win))
        ext_max = int(chip_cov[gene].max())
        ext_summit = int(es + np.argmax(chip_cov[gene]))
        stats[gene] = {
            "window_max_chip_depth": int(c_win.max()),
            "window_mean_chip_depth": round(float(c_win.mean()), 2),
            "ext_max_chip_depth": ext_max,
            "ext_summit_pos_hg38": ext_summit,
            "window_max_input_depth": int(i_win.max()),
            "ext_mean_input_depth": round(float(inp_cov[gene].mean()), 2),
            "chip_vs_input_enrichment": round(enr, 2),
            "summit_pos_hg38": summit_pos,
            "summit_dist_to_tss_bp": int(summit_pos - tss),
            "n_macs2_peaks_within_20kb_tss_window": int(len(peaks_20k)),
            "max_macs2_peak_score_within_20kb_tss_window": round(float(peaks_20k["score"].max()), 2)
            if len(peaks_20k)
            else 0.0,
        }

        for pos in range(ws, we, 20):
            sl = slice(pos - es, min(we, pos + 20) - es)
            bin_rows.append(
                {
                    "gene": gene,
                    "chrom": info["chrom"],
                    "start": pos,
                    "end": min(we, pos + 20),
                    "rfx4_chip_depth": round(float(chip_cov[gene][sl].mean()), 2),
                    "input_depth": round(float(inp_cov[gene][sl].mean()), 2),
                }
            )

    pd.DataFrame(bin_rows).to_csv(OUT_DIR / "fig5l_promoter_tracks_20bp.csv", index=False)

    # Plot dual-track genome browser figure matching Figure 5L with clear scale bar placement
    fig = plt.figure(figsize=(3.8, 3.25), dpi=200)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.15, 0.36, 1.15, 0.62], hspace=0.08)

    for idx, gene in enumerate(("NR2F1", "NR2F2")):
        info = LOCI[gene]
        es, ws, we = info["ext_start"], info["win_start"], info["win_end"]
        c_win = chip_cov[gene][ws - es : we - es]
        xs = np.arange(ws, we)

        ax_cov = fig.add_subplot(gs[idx * 2, 0])
        ax_cov.fill_between(xs, 0, c_win, color="#4497d2", linewidth=0)
        ax_cov.plot(xs, c_win, color="#4497d2", linewidth=0.5)
        sb = info["scale_bar"]
        ymax = max(sb * 1.12, float(c_win.max()) * 1.12)
        ax_cov.set_xlim(ws, we)
        ax_cov.set_ylim(0, ymax)
        ax_cov.axis("off")
        if idx == 0:
            ax_cov.set_title("RFX4 ChIP-seq", fontsize=11, pad=4)

        x_sb = ws + 40
        ax_cov.plot([x_sb, x_sb], [0, sb], color="black", lw=1.6, clip_on=False)
        ax_cov.text(x_sb + 70, sb * 0.52, str(sb), va="center", ha="left", fontsize=9.5)

        ax_g = fig.add_subplot(gs[idx * 2 + 1, 0])
        ax_g.set_xlim(ws, we)
        ax_g.set_ylim(-1.18 if idx == 1 else -0.55, 0.55)
        ax_g.axis("off")
        ax_g.text(ws + 40, 0.0, gene, va="center", ha="left", fontstyle="italic", fontsize=10.5)
        draw_gene_track(ax_g, info, 0.0)

        if idx == 1:
            ax_g.plot([we - 1000, we], [-0.62, -0.62], color="black", lw=1.3, clip_on=False)
            ax_g.text(we - 500, -0.74, "1 kb", ha="center", va="top", fontsize=9.5)

    fig.savefig(OUT_DIR / "fig5l.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_chip_reads": int(chip_reads),
        "n_chip_loci_unique_aligned": int(chip_in_loci),
        "n_input_reads": int(inp_reads),
        "n_input_loci_unique_aligned": int(inp_in_loci),
        "nr2f1_max_chip_depth": stats["NR2F1"]["window_max_chip_depth"],
        "nr2f1_summit_dist_to_tss_bp": stats["NR2F1"]["summit_dist_to_tss_bp"],
        "nr2f1_chip_vs_input_enrichment": stats["NR2F1"]["chip_vs_input_enrichment"],
        "nr2f1_macs2_peaks_within_20kb_tss_window": stats["NR2F1"]["n_macs2_peaks_within_20kb_tss_window"],
        "nr2f2_max_chip_depth": stats["NR2F2"]["window_max_chip_depth"],
        "nr2f2_summit_dist_to_tss_bp": stats["NR2F2"]["summit_dist_to_tss_bp"],
        "nr2f2_chip_vs_input_enrichment": stats["NR2F2"]["chip_vs_input_enrichment"],
        "nr2f2_macs2_peaks_within_20kb_tss_window": stats["NR2F2"]["n_macs2_peaks_within_20kb_tss_window"],
        "nr2f2_peak_higher_than_nr2f1": bool(
            stats["NR2F2"]["window_max_chip_depth"] > stats["NR2F1"]["window_max_chip_depth"]
        ),
        "both_promoters_enriched_over_input": bool(
            stats["NR2F1"]["chip_vs_input_enrichment"] > 3.0
            and stats["NR2F2"]["chip_vs_input_enrichment"] > 5.0
        ),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
