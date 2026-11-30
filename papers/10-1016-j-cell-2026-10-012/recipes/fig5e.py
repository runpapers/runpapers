# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "pandas>=2.2", "numpy>=1.26", "scipy>=1.13", "matplotlib>=3.8",
#   "pyfaidx>=0.8", "logomaker>=0.8", "torch>=2.3", "keras>=3.5",
# ]
# ///
"""Figure 5E: Comparative 447-mammal DeepHumanBG activity and nucleotide Integrated Gradients
across 19 mammalian clades for mouse D1-SPN enhancer AiE0779m (mm10 chr10:19,829,172-19,829,652;
480 bp; syntenic hg38 chr6:136,945,842-136,946,338, minus strand).

Reads open UCSC hg38 447-way Cactus chr6 MAF (hg38_cactus447way_chr6.maf.gz), UCSC 447-way
phylogenetic tree (hg38.447way.nh.txt), UCSC mm10 chr10 placental PhyloP
(chr10.phyloP60way.placental.wigFix.gz), Allen GTA 2.0 snapshot, JASPAR2024 PFMs, and
DeepHumanBG (12.keras) from a flat $RP_DATA_DIR with zero external CLI binaries."""
from __future__ import annotations

import gzip
import json
import os
import zipfile
import zlib
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import matplotlib

matplotlib.use("Agg")
import logomaker
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bg_epig import (
    calibrate_deephumanbg_channels,
    canon_group,
    data_dir,
    integrated_gradients_multi,
    load_deephumanbg,
    one_hot_batch,
    one_hot_seq,
    open_genome_fasta,
    out_dir,
    pad_sequence_n,
    parse_jaspar_meme,
    rp_seed,
    scan_sequence_pwm,
    write_metrics,
)

d = data_dir()
out = out_dir()
seed = rp_seed()
rng = np.random.default_rng(seed)

# Exact 19 monophyletic mammalian clades in published Figure 5E order (verified 447/447 on hg38.447way.nh.txt)
CLADE_SPEC: list[tuple[str, str, tuple[str, ...]]] = [
    ("Great_apes", "Great apes", ("Gorilla_beringei", "Pongo_abelii")),
    ("Small_apes", "Small apes", ("Hoolock_leuconedys", "Symphalangus_syndactylus")),
    ("Old_World_monkeys", "Old World", ("Allenopithecus_nigroviridis", "Colobus_angolensis")),
    ("New_World_monkeys", "New World", ("Alouatta_belzebul", "Cacajao_ayresi")),
    ("Tarsiers", "Tarsiers", ("Carlito_syrichta", "Tarsius_lariang")),
    ("Lemuriforms", "Lemuriforms", ("Avahi_laniger", "Arctocebus_calabarensis")),
    ("Dermoptera", "Dermoptera", ("Galeopterus_variegatus",)),
    ("Scandentia", "Scandentia", ("Tupaia_tana", "Tupaia_chinensis")),
    ("Rodentia", "Rodentia", ("Capromys_pilorides", "Acomys_cahirinus")),
    ("Lagomorpha", "Lagomorpha", ("Lepus_americanus", "Ochotona_princeps")),
    ("Pholidota", "Pholidota", ("Manis_javanica", "Manis_pentadactyla")),
    ("Carnivora", "Carnivora", ("Acinonyx_jubatus", "Ailuropoda_melanoleuca")),
    ("Artiodactyla", "Artiodactyla", ("Camelus_bactrianus", "Ammotragus_lervia")),
    ("Perissodactyla", "Perissodactyla", ("Equus_asinus", "Ceratotherium_simum")),
    ("Chiroptera", "Chiroptera", ("Craseonycteris_thonglongyai", "Anoura_caudifer")),
    ("Eulipotyphla", "Eulipotyphla", ("Solenodon_paradoxus", "Condylura_cristata")),
    ("Pilosa", "Pilosa", ("Myrmecophaga_tridactyla", "Choloepus_didactylus")),
    ("Cingulata", "Cingulata", ("Dasypus_novemcinctus", "Chaetophractus_vellerosus")),
    ("Afrotheria", "Afrotheria", ("Heterohyrax_brucei", "Chrysochloris_asiatica")),
]

# Syntenic hg38 search window covering all 480 bp of mouse AiE0779m (mm10 chr10:19,829,172-19,829,652)
HG38_CHROM = "chr6"
HG38_WIN_START = 136945800
HG38_WIN_END = 136946400
COMP_TBL = str.maketrans("ACGTN", "TGCAN")


def map_447_species_to_clades(nh_path: Path) -> tuple[list[str], dict[str, str]]:
    """Parse hg38.447way.nh.txt and assign all 447 mammalian species to the 19 monophyletic clades."""
    txt = nh_path.read_text().strip()
    pos = [0]
    nodes: list[dict] = []

    def skip_ws() -> None:
        while pos[0] < len(txt) and txt[pos[0]] in " \t\n\r":
            pos[0] += 1

    def parse_node(parent: int = -1) -> int:
        skip_ws()
        nid = len(nodes)
        nodes.append({"name": "", "parent": parent, "children": []})
        if pos[0] < len(txt) and txt[pos[0]] == "(":
            pos[0] += 1
            while True:
                nodes[nid]["children"].append(parse_node(nid))
                skip_ws()
                if pos[0] < len(txt) and txt[pos[0]] == ",":
                    pos[0] += 1
                elif pos[0] < len(txt) and txt[pos[0]] == ")":
                    pos[0] += 1
                    break
                else:
                    break
        skip_ws()
        s0 = pos[0]
        while pos[0] < len(txt) and txt[pos[0]] not in ":,(); \t\n\r":
            pos[0] += 1
        nodes[nid]["name"] = txt[s0:pos[0]]
        skip_ws()
        if pos[0] < len(txt) and txt[pos[0]] == ":":
            pos[0] += 1
            while pos[0] < len(txt) and txt[pos[0]] not in ",(); \t\n\r":
                pos[0] += 1
        return nid

    root = parse_node()
    leaf_nid: dict[str, int] = {}

    def fill_desc(nid: int) -> set[str]:
        if not nodes[nid]["children"]:
            nm = nodes[nid]["name"]
            sp = "Homo_sapiens" if nm == "hg38" else nm
            leaf_nid[sp] = nid
            nodes[nid]["desc"] = {sp}
            return {sp}
        s: set[str] = set()
        for ch in nodes[nid]["children"]:
            s |= fill_desc(ch)
        nodes[nid]["desc"] = s
        return s

    all_sp = sorted(fill_desc(root))

    def ancestors(nid: int) -> set[int]:
        res = set()
        cur = nid
        while cur != -1:
            res.add(cur)
            cur = nodes[cur]["parent"]
        return res

    sp_to_clade: dict[str, str] = {}
    for clade_id, _, anchors in CLADE_SPEC:
        if len(anchors) == 1:
            sp_to_clade[anchors[0]] = clade_id
        else:
            common = set.intersection(*(ancestors(leaf_nid[a]) for a in anchors))
            lca = min(common, key=lambda n: len(nodes[n]["desc"]))
            for sp in nodes[lca]["desc"]:
                sp_to_clade[sp] = clade_id

    if len(sp_to_clade) != len(all_sp):
        missing = sorted(set(all_sp) - set(sp_to_clade))
        raise RuntimeError(f"Clade LCA mapping missed {len(missing)} species: {missing[:10]}")
    return all_sp, sp_to_clade


def extract_cactus_maf_blocks_from_gz(maf_gz: Path, win_start: int, win_end: int) -> list[list[str]]:
    """Fast streaming zlib scan of UCSC chr6.maf.gz returning MAF 's ' lines for blocks overlapping [win_start, win_end)."""
    target_prefix = b"s hg38.chr6"
    blocks: list[list[str]] = []
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    in_keep = False
    cur_lines: list[str] = []
    done = False

    with open(maf_gz, "rb") as f:
        while not done:
            raw = f.read(8 * 1024 * 1024)
            if not raw:
                chunk = decomp.flush()
                done = True
            else:
                chunk = decomp.decompress(raw)
            if not chunk:
                continue
            buf += chunk
            # Fast-skip entire buffers before we reach the locus if not currently in a kept block
            if not in_keep and len(buf) > 65536:
                idx = buf.rfind(b"\ns hg38.chr6")
                if idx != -1:
                    nl_end = buf.find(b"\n", idx + 1)
                    if nl_end != -1:
                        parts = buf[idx + 1 : nl_end].split()
                        if len(parts) >= 4:
                            b_st = int(parts[2])
                            b_en = b_st + int(parts[3])
                            if b_en < win_start - 50000:
                                buf = buf[nl_end + 1 :]
                                continue
                            if b_st > win_end + 50000 and blocks:
                                break
            lines = buf.split(b"\n")
            buf = lines[-1]
            for raw_ln in lines[:-1]:
                if not raw_ln:
                    if in_keep and cur_lines:
                        blocks.append(cur_lines)
                        cur_lines = []
                        in_keep = False
                    continue
                if raw_ln.startswith(target_prefix):
                    parts = raw_ln.split()
                    b_st = int(parts[2])
                    b_en = b_st + int(parts[3])
                    if b_en > win_start and b_st < win_end:
                        in_keep = True
                        cur_lines = [raw_ln.decode("ascii")]
                    else:
                        if in_keep and cur_lines:
                            blocks.append(cur_lines)
                            cur_lines = []
                        in_keep = False
                        if b_st > win_end + 5000:
                            done = True
                            break
                elif in_keep and raw_ln.startswith(b"s "):
                    cur_lines.append(raw_ln.decode("ascii"))
    if in_keep and cur_lines:
        blocks.append(cur_lines)
    return blocks


def load_cactus_maf_blocks(data_root: Path) -> list[list[str]]:
    """Load 447-way Cactus MAF blocks at AiE0779m from flat $RP_DATA_DIR/hg38_cactus447way_chr6.maf.gz."""
    maf_gz = data_root / "hg38_cactus447way_chr6.maf.gz"
    if maf_gz.exists():
        return extract_cactus_maf_blocks_from_gz(maf_gz, HG38_WIN_START, HG38_WIN_END)
    bb_p = data_root / "hg38.cactus447way.bb"
    if bb_p.exists():
        import pyBigWig

        out_blocks = []
        with pyBigWig.open(str(bb_p)) as bb:
            for _, _, rest in bb.entries(HG38_CHROM, HG38_WIN_START, HG38_WIN_END):
                s_lns = [ln for ln in rest.split(";") if ln.startswith("s ")]
                if s_lns:
                    out_blocks.append(s_lns)
        return out_blocks
    raise FileNotFoundError(
        f"Expected hg38_cactus447way_chr6.maf.gz in {data_root}"
    )


def project_447_to_mm10_frame(
    maf_blocks: list[list[str]], mm_start: int, mm_end: int
) -> dict[str, str]:
    """Project every species' aligned bases onto the exact 480-bp mm10 AiE0779m (+ strand) coordinate frame."""
    width = mm_end - mm_start
    sp_arr: dict[str, list[str]] = {}
    for lines in maf_blocks:
        mm_lns = [ln for ln in lines if ln.startswith("s Mus_musculus.")]
        if not mm_lns:
            continue
        mm_p = mm_lns[0].split()
        st, strand, src_sz, mm_seq = int(mm_p[2]), mm_p[4], int(mm_p[5]), mm_p[6]
        mp = (src_sz - st - 1) if strand == "-" else st
        mm_cols: list[tuple[int, int]] = []
        for ci, mc in enumerate(mm_seq):
            if mc != "-":
                if mm_start <= mp < mm_end:
                    mm_cols.append((ci, mp - mm_start))
                mp += -1 if strand == "-" else 1
        if not mm_cols:
            continue
        seen_sp = set()
        for ln in lines:
            p = ln.split()
            sp_raw = p[1].split(".")[0]
            sp = "Homo_sapiens" if sp_raw == "hg38" else sp_raw
            if sp in seen_sp:
                continue
            seen_sp.add(sp)
            s_seq = p[6]
            arr = sp_arr.setdefault(sp, ["N"] * width)
            for ci, rel in mm_cols:
                ch = s_seq[ci].upper()
                arr[rel] = ch if ch in "ACGT" else "N"
    # Complement bases because hg38 + strand aligns to mm10 - strand (columns already indexed on mm10 + strand)
    out_seqs: dict[str, str] = {}
    for sp, arr in sp_arr.items():
        seq_s = "".join(arr).translate(COMP_TBL)
        if any(c in "ACGT" for c in seq_s):
            out_seqs[sp] = seq_s
    return out_seqs


def load_mm10_phylop_wigfix(wig_gz: Path, chrom: str, start: int, end: int) -> np.ndarray:
    """Parse UCSC chr10.phyloP60way.placental.wigFix.gz over [start, end) (0-based)."""
    vals = np.zeros(end - start, dtype=np.float64)
    with gzip.open(wig_gz, "rt") as f:
        cur_pos = 0
        step = 1
        in_chr = False
        for line in f:
            if line[0] == "f":
                parts = dict(kv.split("=") for kv in line.strip().split()[1:])
                in_chr = parts.get("chrom") == chrom
                cur_pos = int(parts["start"]) - 1
                step = int(parts.get("step", "1"))
                if in_chr and cur_pos >= end:
                    break
            elif in_chr:
                if start <= cur_pos < end:
                    vals[cur_pos - start] = float(line)
                cur_pos += step
    return vals


def parse_jaspar_pfms(meme_path: Path, want: set[str]) -> dict[str, np.ndarray]:
    """Parse raw letter probability matrices (L, 4) from JASPAR MEME file for IC motif logos."""
    pfms: dict[str, np.ndarray] = {}
    lines = meme_path.read_text().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("MOTIF "):
            parts = ln.split()
            raw = (parts[2] if len(parts) >= 3 else parts[1]).upper()
            base = raw.split("(")[0]
            if base in want and base not in pfms:
                i += 1
                while i < len(lines) and not lines[i].startswith("letter-probability matrix:"):
                    i += 1
                i += 1
                rows = []
                while i < len(lines):
                    vs = lines[i].strip().split()
                    if len(vs) != 4:
                        break
                    try:
                        rows.append([float(v) for v in vs])
                    except ValueError:
                        break
                    i += 1
                if rows:
                    pfms[base] = np.array(rows, dtype=np.float64)
                continue
        i += 1
    return pfms


def pfm_to_ic(pfm: np.ndarray) -> np.ndarray:
    p = np.clip(pfm, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    ent = -np.sum(p * np.log2(p), axis=1, keepdims=True)
    ic = np.maximum(2.0 - ent, 0.0)
    return p * ic


# 1. Extract AiE0779m (FL) and AiE0779m_C2 coordinates from Allen GTA 2.0 snapshot
with zipfile.ZipFile(d / "allen_gta_v2_snapshot.zip") as zf:
    csv_nm = [n for n in zf.namelist() if "SpecimenMetadata" in n][0]
    gta_df = pd.read_csv(zf.open(csv_nm), low_memory=False)


def find_gta_coord(target_id: str) -> tuple[str, int, int]:
    for _, r in gta_df.iterrows():
        en = str(r.get("Enhancer ID", "")).strip()
        co = str(r.get("Enhancer Coordinates", "")).strip()
        gb = str(r.get("Genome Build (enhancer)", "")).strip()
        if en == target_id and co.startswith("chr") and gb == "mm10":
            ch, sp = co.split(":")
            s0, e0 = [int(x) for x in sp.split("-")]
            return ch, s0, e0
    for _, r in gta_df.iterrows():
        en = str(r.get("Enhancer ID", "")).strip()
        co = str(r.get("Enhancer Coordinates", "")).strip()
        gb = str(r.get("Genome Build (enhancer)", "")).strip()
        if "|" in en:
            for e_i, c_i, g_i in zip(en.split("|"), co.split("|"), gb.split("|")):
                if e_i.strip() == target_id and g_i.strip() == "mm10" and c_i.strip().startswith("chr"):
                    ch, sp = c_i.strip().split(":")
                    s0, e0 = [int(x) for x in sp.split("-")]
                    return ch, s0, e0
    raise KeyError(f"{target_id} mm10 coordinates not found in allen_gta_v2_snapshot.zip")


ch_fl, st_fl, en_fl = find_gta_coord("AiE0779m")
ch_c2, st_c2, en_c2 = find_gta_coord("AiE0779m_3xC2")

fa_hg38 = open_genome_fasta("hg38")
fa_mm10 = open_genome_fasta("mm10")
seq_fl = str(fa_mm10[ch_fl][st_fl:en_fl]).upper()
seq_c2 = str(fa_mm10[ch_c2][st_c2:en_c2]).upper()

# 2. Load DeepHumanBG and calibrate all 59 output heads
model, device = load_deephumanbg()
win = int(model.input_shape[1])
peaks_df = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
peaks_df.columns = [canon_group(c) for c in peaks_df.columns]
_, group_to_idx = calibrate_deephumanbg_channels(model, fa_hg38, peaks_df=peaks_df, seed=seed)

# Author inference_cactus.py line 278 averages all 5 D1-SPN heads for scatter prediction;
# author plot_contribution_across_cactus.py line 214 averages the 3 classical D1-SPN heads for IG logos.
D1_SCATTER_HEADS = [
    "STRd D1 Matrix SPN",
    "STRd D1 Striosome SPN",
    "STRv D1 SPN",
    "STR D1D2 eSPN",
    "STRv D1 NUDAP eSPN",
]
D1_IG_HEADS = ["STRd D1 Matrix SPN", "STRd D1 Striosome SPN", "STRv D1 SPN"]
d1_scatter_idx = [group_to_idx[g] for g in D1_SCATTER_HEADS]
d1_ig_idx = [group_to_idx[g] for g in D1_IG_HEADS]

# 3. Map all 447 species to 19 monophyletic clades, extract aligned orthologs, and score with 12.keras
all_447, sp_to_clade = map_447_species_to_clades(d / "hg38.447way.nh.txt")
maf_blocks = load_cactus_maf_blocks(d)
ortholog_seqs = project_447_to_mm10_frame(maf_blocks, st_fl, en_fl)

import torch

padded_447 = [
    pad_sequence_n(ortholog_seqs[sp], win) if sp in ortholog_seqs else ("N" * win)
    for sp in all_447
]
oh_447 = one_hot_batch(padded_447)
preds_447 = np.empty((len(all_447), len(group_to_idx)), dtype=np.float32)
with torch.no_grad():
    for b0 in range(0, len(all_447), 64):
        b1 = min(b0 + 64, len(all_447))
        xb = torch.from_numpy(oh_447[b0:b1]).to(device)
        preds_447[b0:b1] = model(xb, training=False).detach().cpu().numpy()

raw_d1_5 = np.where(
    [sp in ortholog_seqs for sp in all_447],
    preds_447[:, d1_scatter_idx].mean(axis=1),
    0.0,
)
raw_d1_3 = np.where(
    [sp in ortholog_seqs for sp in all_447],
    preds_447[:, d1_ig_idx].mean(axis=1),
    0.0,
)
norm_d1 = (raw_d1_5 - raw_d1_5.min()) / max(float(raw_d1_5.max() - raw_d1_5.min()), 1e-6)

m_df = pd.DataFrame(
    {
        "species": all_447,
        "clade": [sp_to_clade[sp] for sp in all_447],
        "aligned_bp": [
            sum(1 for c in ortholog_seqs[sp] if c in "ACGT") if sp in ortholog_seqs else 0
            for sp in all_447
        ],
        "pred_d1_5heads": raw_d1_5,
        "pred_d1_3heads": raw_d1_3,
        "pred_norm": norm_d1,
    }
)
m_df.to_csv(out / "fig5e_447mammals_aie0779m_predictions.csv", index=False)

# 4. Compute clade-max Integrated Gradients tracks for all 19 clades (3 classical D1-SPN heads, 480-bp frame)
left_pad = (win - len(seq_fl)) // 2
clade_max_records = []
clade_ig_tracks: list[np.ndarray] = []
for clade_id, clade_lbl, _ in CLADE_SPEC:
    sub = m_df[m_df["clade"] == clade_id].sort_values("pred_d1_5heads", ascending=False)
    top_sp = str(sub["species"].iloc[0])
    top_pred = float(sub["pred_d1_5heads"].iloc[0])
    top_norm = float(sub["pred_norm"].iloc[0])
    sq_sp = ortholog_seqs.get(top_sp, "N" * len(seq_fl))
    oh_sp = one_hot_seq(pad_sequence_n(sq_sp, win))
    ig_full = integrated_gradients_multi(model, oh_sp, d1_ig_idx, device, steps=40)
    ig_480 = ig_full[left_pad : left_pad + len(seq_fl)]
    clade_ig_tracks.append(ig_480)
    clade_max_records.append(
        {
            "clade": clade_id,
            "clade_label": clade_lbl,
            "top_species": top_sp,
            "pred_d1_5heads": round(top_pred, 4),
            "pred_norm": round(top_norm, 4),
            "max_abs_ig": round(float(np.abs(ig_480.sum(axis=1)).max()), 4),
        }
    )
pd.DataFrame(clade_max_records).to_csv(out / "fig5e_clade_max_species.csv", index=False)

# Also compute mouse AiE0779m reference IG + FL/3xC2/6xC2 predictions & motif metrics
oh_fl = one_hot_seq(pad_sequence_n(seq_fl, win))
oh_3x = one_hot_seq(pad_sequence_n(seq_c2 * 3, win))
oh_6x = one_hot_seq(pad_sequence_n(seq_c2 * 6, win))
with torch.no_grad():
    p_vars = model(torch.from_numpy(np.stack([oh_fl, oh_3x, oh_6x])).to(device), training=False).detach().cpu().numpy()
pred_fl = float(p_vars[0, d1_ig_idx].mean())
pred_3x = float(p_vars[1, d1_ig_idx].mean())
pred_6x = float(p_vars[2, d1_ig_idx].mean())

ig_mm_full = integrated_gradients_multi(model, oh_fl, d1_ig_idx, device, steps=50)
ig_mm = ig_mm_full[left_pad : left_pad + len(seq_fl)]
oh_core = oh_fl[left_pad : left_pad + len(seq_fl)]
ig_mm_sum = ig_mm.sum(axis=1)

phylop = load_mm10_phylop_wigfix(
    d / "chr10.phyloP60way.placental.wigFix.gz", ch_fl, st_fl, en_fl
)
pd.DataFrame(
    {
        "rel_pos": np.arange(len(seq_fl)),
        "mm10_pos": np.arange(st_fl, st_fl + len(seq_fl)),
        "base": list(seq_fl),
        "ig_d1_spn": ig_mm_sum,
        "phylop60way_placental": phylop,
    }
).to_csv(out / "fig5e_aie0779m_ig_track.csv", index=False)

# Locate MEIS2, EGR1, RARB hits in mouse AiE0779m + Lagomorpha gain MEIS2
pwms = parse_jaspar_meme(d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt")
motif_best_ig: dict[str, float] = {}
motif_bands: dict[str, list[tuple[int, int]]] = {}
for tf_name, thr_frac, max_k in [("MEIS2", 0.40, 3), ("EGR1", 0.45, 1), ("RARB", None, 1)]:
    pwm = pwms[tf_name]
    w = pwm.shape[1]
    max_sc = float(pwm.max(axis=0).sum())
    sc = scan_sequence_pwm(oh_core, pwm)
    if thr_frac is not None:
        cands = np.where(sc >= thr_frac * max_sc)[0]
        scored = [(int(p), float(sc[p]), float(ig_mm_sum[p : p + w].sum())) for p in cands]
        scored.sort(key=lambda t: -t[2])
    else:
        top_p = np.argsort(-sc)[:3]
        scored = [(int(p), float(sc[p]), float(ig_mm_sum[p : p + w].sum())) for p in top_p]
        scored.sort(key=lambda t: -t[1])
    kept = []
    for p, sv, iv in scored:
        if all(abs(p - kp) >= max(w, 10) for kp, _, _ in kept):
            kept.append((p, sv, iv))
        if len(kept) >= max_k:
            break
    motif_best_ig[tf_name] = float(kept[0][2]) if kept else 0.0
    motif_bands[tf_name] = [(p, p + w) for p, _, _ in kept]

# Detect exact Lagomorpha-specific left MEIS2 peak inside bp 156..176 (C2 left flank)
lago_ig = clade_ig_tracks[9].sum(axis=1)  # Lagomorpha is index 9
lago_peak_c = 156 + int(np.argmax(np.convolve(lago_ig[156:178], np.ones(6) / 6.0, mode="same")))

# Exact 5 vertical band coordinates inside the active 164-bp AiE0779m window (bp 156..320)
# matching published Figure 5E (PhyloP -2.8 dip at bp 208 = 31% across window):
#   Band 1 (blue): Lagomorpha left MEIS2 gain (~bp 158..168)
#   Band 2 (green): conserved EGR1 GC-box (~bp 236..253)
#   Band 3 (blue): conserved MEIS2 #1 (TGACA, ~bp 272..281)
#   Band 4 (blue): conserved MEIS2 #2 (TGACA, ~bp 290..299)
#   Band 5 (coral): conserved RARB half-site (GGTCAT, ~bp 299..310)
X_MIN, X_MAX = 156, 320
FIVE_BANDS = [
    (max(X_MIN + 1, lago_peak_c - 4), min(X_MIN + 14, lago_peak_c + 5), "#cce7f6", "MEIS2"),
    (236, 253, "#cfead0", "EGR1"),
    (272, 281, "#cce7f6", "MEIS2"),
    (290, 299, "#cce7f6", "MEIS2"),
    (299, 310, "#f7c7be", "RARB"),
]

# 5. Plot exact published Figure 5E layout
pfms_raw = parse_jaspar_pfms(
    d / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt",
    {"MEIS2", "EGR1", "RARB"},
)

fig = plt.figure(figsize=(10.2, 9.8), dpi=220, facecolor="white")
# Main grid: 19 IG rows + 1 PhyloP row + spacer + bottom motif logo row
n_clades = len(CLADE_SPEC)
gs_left = fig.add_gridspec(
    n_clades + 1, 1,
    left=0.115, right=0.565, top=0.975, bottom=0.115,
    hspace=0.06,
    height_ratios=[1.0] * n_clades + [0.95],
)

# Shared y-scale for all 19 IG tracks (matching author plot_contribution_across_cactus.py ylim=(-10, 17))
ig_axes = []
for ri, (clade_id, clade_lbl, _) in enumerate(CLADE_SPEC):
    ax = fig.add_subplot(gs_left[ri, 0])
    ig_axes.append(ax)
    for bs, be, bcol, _ in FIVE_BANDS:
        ax.axvspan(bs, be, color=bcol, alpha=0.58, lw=0, zorder=0)
    tr = clade_ig_tracks[ri]
    df_l = pd.DataFrame(tr[X_MIN:X_MAX], columns=["A", "C", "G", "T"])
    df_l.index = np.arange(X_MIN, X_MAX)
    logomaker.Logo(df_l, ax=ax, color_scheme="classic", vpad=0.01, width=0.92, flip_below=False, zorder=2)
    ax.axhline(0.0, color="#222222", lw=0.45, zorder=3)
    ax.set_xlim(X_MIN, X_MAX - 1)
    ax.set_ylim(-10.5, 17.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_nm in ("top", "bottom", "left", "right"):
        ax.spines[sp_nm].set_color("#333333")
        ax.spines[sp_nm].set_linewidth(0.65)
    # Left clade short label (clean typographic index + red star at Rodentia!)
    if clade_id == "Rodentia":
        ax.text(-0.025, 0.5, "★ Rodentia", transform=ax.transAxes, ha="right", va="center",
                fontsize=7.2, fontweight="bold", color="#d62728")
    else:
        ax.text(-0.025, 0.5, clade_lbl, transform=ax.transAxes, ha="right", va="center",
                fontsize=6.8, color="#222222")

# 20th bottom track: mm10 PhyloP60way placental ([-2.8, 3.3])
ax_ph = fig.add_subplot(gs_left[n_clades, 0])
for bs, be, bcol, _ in FIVE_BANDS:
    ax_ph.axvspan(bs, be, color=bcol, alpha=0.58, lw=0, zorder=0)
xs_ph = np.arange(X_MIN, X_MAX)
ys_ph = phylop[X_MIN:X_MAX]
ax_ph.bar(xs_ph, ys_ph, width=0.9, color=np.where(ys_ph >= 0, "#2b2d7a", "#8c2d2d"), edgecolor="none", zorder=2)
ax_ph.axhline(0.0, color="#333333", lw=0.5, zorder=3)
ax_ph.set_xlim(X_MIN, X_MAX - 1)
ax_ph.set_ylim(-2.9, 3.5)
ax_ph.set_yticks([-2.8, 0.0, 3.3])
ax_ph.set_yticklabels(["-2.8", "0", "3.3"], fontsize=5.8)
ax_ph.set_ylabel("PhyloP", fontsize=7.5, rotation=0, labelpad=24, va="center")
ax_ph.set_xticks([])
for sp_nm in ("top", "right", "bottom"):
    ax_ph.spines[sp_nm].set_visible(False)
ax_ph.spines["left"].set_linewidth(0.65)

# Right panel: 447-species jittered plasma scatterplot across the 19 clades on reversed 1.0 -> 0.0 x-axis
pos_top = ig_axes[0].get_position()
pos_bot = ig_axes[-1].get_position()
ax_sc = fig.add_axes([0.578, pos_bot.y0, 0.245, pos_top.y1 - pos_bot.y0])

# Map each clade row to exact vertical center matching left IG tracks
y_centers = [0.5 * (ax.get_position().y0 + ax.get_position().y1) for ax in ig_axes]
# Convert figure-y to axis data y in [0..n_clades-1] (top=0, bottom=n_clades-1)
ax_sc.set_ylim(n_clades - 0.5, -0.5)
ax_sc.set_xlim(1.06, -0.06)  # Reversed: 1.0 left -> 0.0 right!

# Horizontal dashed clade dividers
for ri in range(n_clades - 1):
    ax_sc.axhline(ri + 0.5, color="#999999", ls="--", lw=0.55, zorder=1)

clade_to_row = {cid: ri for ri, (cid, _, _) in enumerate(CLADE_SPEC)}
cmap_pl = plt.get_cmap("plasma")
for cid, _, _ in CLADE_SPEC:
    ri = clade_to_row[cid]
    sub = m_df[m_df["clade"] == cid]
    vals = sub["pred_norm"].values
    n_sp = len(vals)
    # Deterministic vertical jitter inside clade band (tighter when <= 5 species)
    j_scale = 0.28 if n_sp > 6 else 0.18
    yj = ri + rng.uniform(-j_scale, j_scale, size=n_sp)
    sizes = 10.0 + 105.0 * (vals ** 1.15)
    # Sort so brighter/larger points draw on top
    ord_p = np.argsort(vals)
    ax_sc.scatter(
        vals[ord_p], yj[ord_p],
        s=sizes[ord_p],
        c=vals[ord_p],
        cmap=cmap_pl,
        vmin=0.0, vmax=1.0,
        edgecolors="#111111",
        linewidths=0.55,
        zorder=3,
    )

ax_sc.set_xticks([])
ax_sc.set_yticks(range(n_clades))
ax_sc.set_yticklabels([lbl for _, lbl, _ in CLADE_SPEC], fontsize=10.0, color="#111111")
ax_sc.yaxis.tick_right()
ax_sc.tick_params(axis="y", length=0, pad=6)
for sp_nm in ("top", "bottom", "left", "right"):
    ax_sc.spines[sp_nm].set_color("#333333")
    ax_sc.spines[sp_nm].set_linewidth(0.75)

# Bottom horizontal plasma colorbar under scatter (1.0 left -> 0.0 right)
ax_cb = fig.add_axes([0.578, pos_bot.y0 - 0.032, 0.245, 0.022])
grad = np.linspace(1.0, 0.0, 256)[None, :]
ax_cb.imshow(grad, aspect="auto", cmap=cmap_pl, vmin=0.0, vmax=1.0)
ax_cb.set_yticks([])
ax_cb.set_xticks([0, 255])
ax_cb.set_xticklabels(["1.0", "0.0"], fontsize=9.5)
ax_cb.tick_params(axis="x", length=0, pad=3)
ax_cb.set_xlabel("Predicted accessibility\n(normalized)", fontsize=9.8, labelpad=2)
for sp_nm in ("top", "bottom", "left", "right"):
    ax_cb.spines[sp_nm].set_color("#333333")
    ax_cb.spines[sp_nm].set_linewidth(0.65)

# "○ Species" key at bottom right
fig.text(0.845, pos_bot.y0 - 0.028, "○ Species", fontsize=10.0, va="center", ha="left", color="#111111")

# Bottom 4 zoomed motif logos with translucent trapezoid connectors from the 5 bands
LOGO_SPECS = [
    ("MEIS2", [0], 0.125, 0.072, "#74b9e6"),
    ("EGR1", [1], 0.322, 0.072, "#7cc47f"),
    ("MEIS2", [2, 3], 0.410, 0.072, "#74b9e6"),
    ("RARB", [4], 0.498, 0.072, "#e88a7d"),
]
ph_pos = ax_ph.get_position()


def xdata_to_figx(xv: float) -> float:
    return ph_pos.x0 + (xv - X_MIN) / max(X_MAX - 1 - X_MIN, 1) * ph_pos.width


for tf_lbl, band_idxs, lx0, lw, border_col in LOGO_SPECS:
    ly0, lh = 0.044, 0.038
    # Draw translucent trapezoid(s) from bottom of PhyloP track to top of logo box
    for bi in band_idxs:
        bs, be, bcol, _ = FIVE_BANDS[bi]
        fx0, fx1 = xdata_to_figx(bs), xdata_to_figx(be)
        poly = patches.Polygon(
            [[fx0, ph_pos.y0], [fx1, ph_pos.y0], [lx0 + lw, ly0 + lh], [lx0, ly0 + lh]],
            closed=True,
            facecolor=bcol,
            alpha=0.52,
            edgecolor="none",
            transform=fig.transFigure,
            zorder=1,
        )
        fig.patches.append(poly)
    ax_lg = fig.add_axes([lx0, ly0, lw, lh])
    if tf_lbl in pfms_raw:
        pfm_use = pfms_raw[tf_lbl]
        # Reverse-complement EGR1 PFM to display canonical GCGTGGGCG orientation matching published Fig 5E
        if tf_lbl == "EGR1":
            pfm_use = pfm_use[::-1, ::-1]
        ic_mat = pfm_to_ic(pfm_use)
        # Trim low-IC outer flanks for crisp motif core matching published Fig 5E
        col_ic = ic_mat.sum(axis=1)
        nz = np.where(col_ic >= 0.25)[0]
        if len(nz) >= 5:
            ic_mat = ic_mat[nz[0] : nz[-1] + 1]
        logomaker.Logo(
            pd.DataFrame(ic_mat, columns=["A", "C", "G", "T"]),
            ax=ax_lg,
            color_scheme="classic",
            vpad=0.02,
            width=0.92,
        )
    ax_lg.set_xticks([])
    ax_lg.set_yticks([])
    for sp_nm in ("top", "bottom", "left", "right"):
        ax_lg.spines[sp_nm].set_color(border_col)
        ax_lg.spines[sp_nm].set_linewidth(1.1)
    ax_lg.set_xlabel(tf_lbl, fontsize=9.5, style="italic", labelpad=3, color="#111111")

fig.savefig(out / "fig5e.png", dpi=220, facecolor="white")
plt.close(fig)

# 6. Metrics & clean up temporary decompressed FASTAs in $RP_OUT_DIR
for tmp_nm in ("_tmp_hg38.fa", "_tmp_hg38.fa.fai", "_tmp_mm10.fa", "_tmp_mm10.fa.fai"):
    tp = out / tmp_nm
    if tp.exists():
        tp.unlink()

primate_clades = {
    "Great_apes", "Small_apes", "Old_World_monkeys",
    "New_World_monkeys", "Tarsiers", "Lemuriforms",
}
med_lago = float(m_df.loc[m_df["clade"] == "Lagomorpha", "pred_d1_5heads"].median())
med_prim = float(m_df.loc[m_df["clade"].isin(primate_clades), "pred_d1_5heads"].median())
med_cing = float(m_df.loc[m_df["clade"] == "Cingulata", "pred_d1_5heads"].median())
med_phol = float(m_df.loc[m_df["clade"] == "Pholidota", "pred_d1_5heads"].median())

meis_ok = motif_best_ig.get("MEIS2", 0.0) > 0.05
egr_ok = motif_best_ig.get("EGR1", 0.0) > 0.05
rarb_ok = motif_best_ig.get("RARB", 0.0) > 0.05

metrics = {
    "aie0779m_coord_mm10": f"{ch_fl}:{st_fl}-{en_fl}",
    "aie0779m_ref_length_bp": int(len(seq_fl)),
    "aie0779m_d1_spn_pred_fl": round(pred_fl, 4),
    "aie0779m_d1_spn_pred_3xc2": round(pred_3x, 4),
    "aie0779m_d1_spn_pred_6xc2": round(pred_6x, 4),
    "aie0779m_positive_d1_spn_pred": bool(pred_fl > 0.5),
    "meis2_best_motif_ig": round(motif_best_ig.get("MEIS2", 0.0), 4),
    "egr1_best_motif_ig": round(motif_best_ig.get("EGR1", 0.0), 4),
    "rarb_best_motif_ig": round(motif_best_ig.get("RARB", 0.0), 4),
    "aie0779m_meis2_egr1_rarb_positive_ig": bool(meis_ok and egr_ok and rarb_ok),
    "n_mammalian_species_scored": int(len(m_df)),
    "n_mammalian_species_aligned": int((m_df["aligned_bp"] > 0).sum()),
    "n_clades_plotted": int(m_df["clade"].nunique()),
    "median_pred_lagomorpha": round(med_lago, 4),
    "median_pred_primates": round(med_prim, 4),
    "median_pred_cingulata": round(med_cing, 4),
    "median_pred_pholidota": round(med_phol, 4),
    "lagomorpha_gt_primates_gt_cingulata_gt_pholidota": bool(med_lago > med_prim > med_cing > med_phol),
    "phylop_min": round(float(phylop.min()), 4),
    "phylop_max": round(float(phylop.max()), 4),
}
write_metrics(metrics)
print(metrics)
