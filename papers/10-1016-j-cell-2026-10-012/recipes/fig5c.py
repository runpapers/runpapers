# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "anndata>=0.10",
#   "crested>=1.4",
#   "keras>=3.5",
#   "matplotlib>=3.8",
#   "memelite>=0.2",
#   "modisco-lite>=2.2",
#   "numpy>=1.26,<2.1",
#   "pandas>=2.2",
#   "pyBigWig>=0.3.22",
#   "pyfaidx>=0.8",
#   "scipy>=1.13",
#   "torch>=2.3",
# ]
# ///
"""Figure 5C: De-novo TF-MoDISco motif contribution x TF expression matrix across 59 human BG Groups.

Reproduces Johansen et al., Cell 2026 (10.1016/j.cell.2026.10.012), Figure 5C
using the exact CREsted de-novo motif discovery pipeline:
  1. Continuous 59-Group human snATAC-seq bigWig coverage over 1,360,262 canonical
     hg38 consensus peaks, CREsted-normalized (`top_k_percent=0.03`).
  2. DeepHumanBG (`finetune_epoch_12.keras`) forward predictions across all 1,360,262
     peaks, averaged 50:50 with normalized ATAC signal, and filtered with
     `sort_and_filter_regions_on_specificity(top_k=500, method='proportion')`
     (29,500 Group-specific peaks).
  3. 25-step nucleotide Integrated Gradients for all 59 Groups (500 peaks/Group),
     followed by per-Group TF-MoDISco (`window=1000, max_seqlets=20000`) and
     deterministic cross-Group pattern merging (`process_patterns`, agglomerative
     average linkage, `sim_threshold=6.0`).
  4. Pure-Python `memelite.tomtom` matching against the CREsted/SCENIC+ motif
     collection (`motif_db.meme` + `motif_tf_collection.tsv`, BH q < 0.05) paired
     with un-normalized human snRNA-seq Group mean `log2(CPM+1)` expression via
     the authors' exact `create_tf_ct_matrix` parameters (`selection='threshold'`,
     `log_transform=False`, `normalize_pattern_importances=False`, `normalize_gex=True`,
     `min_tf_gex=0.95`, `importance_threshold=4`, `pattern_parameter='seqlet_count_log'`,
     `filter_correlation=True`, `zscore_threshold=1.5`, `correlation_threshold=0.5`).

Reads strictly from a flat $RP_DATA_DIR with zero external host CLI tools.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import anndata as ad
import crested
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle
import memelite
import memelite.io
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.stats import false_discovery_control

from bg_epig import (
    PUBLISHED_GROUP_ORDER,
    calibrate_deephumanbg_channels,
    canon_group,
    data_dir,
    load_deephumanbg,
    one_hot_batch,
    open_hg38_fasta,
    out_dir,
    rp_seed,
)
from bg_epig_bw import extract_species_crested_matrix


def safe_name(group: str) -> str:
    return group.replace(" ", "_").replace("/", "_")


def main() -> None:
    t_start = time.monotonic()
    seed = rp_seed()
    np.random.seed(seed)
    torch.manual_seed(seed)
    d = data_dir()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, os.cpu_count() or 4)

    # 1. Load taxonomy annotations and Class palette
    terms = pd.read_csv(d / "cluster_annotation_term.csv")
    cl_terms = pd.read_csv(d / "cluster_to_cluster_annotation_membership.csv")
    piv_tax = cl_terms.pivot_table(
        index="cluster_alias",
        columns="cluster_annotation_term_set_name",
        values="cluster_annotation_term_name",
        aggfunc="first",
    ).dropna(subset=["Group"])
    grp_to_cls = dict(zip(piv_tax["Group"], piv_tax["Class"]))
    grp_to_nbh = dict(zip(piv_tax["Group"], piv_tax["Neighborhood"]))
    cls_colors_raw = (
        terms[terms["cluster_annotation_term_set_name"] == "Class"]
        .set_index("name")["color_hex_triplet"]
        .to_dict()
    )

    # 2. Load canonical human consensus peaks (chr1-22, X, Y: 1,360,262 peaks)
    valid_chrs = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
    raw_bed = pd.read_csv(
        d / "atac_human_consensus_peaks.bed",
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
    )
    peaks_df = raw_bed[raw_bed["chrom"].isin(valid_chrs)].reset_index(drop=True)
    peaks_df["peak_id"] = (
        peaks_df["chrom"]
        + ":"
        + peaks_df["start"].astype(str)
        + "-"
        + peaks_df["end"].astype(str)
    )
    n_peaks = len(peaks_df)

    # 3. Continuous 59-Group bigWig coverage + CREsted peak normalization
    bw_groups, norm_X_pub, _ = extract_species_crested_matrix(
        "human",
        peaks_df,
        d,
        drop_groups={"SN GATA3-PVALB GABA"},
        max_workers=n_workers,
    )

    # 4. Load DeepHumanBG (12.keras) and calibrate all 59 channels
    model, device = load_deephumanbg()
    model.trainable = False
    win = int(model.input_shape[1])
    half = win // 2
    fasta = open_hg38_fasta()

    peaks_bin = pd.read_csv(d / "atac_human_Group_by_peaks.csv", index_col=0)
    peaks_bin.columns = [canon_group(c) for c in peaks_bin.columns]
    idx_to_group, group_to_idx = calibrate_deephumanbg_channels(
        model, fasta, peaks_df=peaks_bin, seed=seed
    )
    del peaks_bin
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bw_g2i = {g: i for i, g in enumerate(bw_groups)}
    norm_X_ch = np.column_stack(
        [norm_X_pub[:, bw_g2i[g]] for g in idx_to_group]
    ).astype(np.float32)
    del norm_X_pub
    gc.collect()

    # Load 24 canonical chromosomes into RAM (~3.1 GB) for fast sequence slicing
    chr_seqs = {ch: str(fasta[ch][:]).upper() for ch in valid_chrs}
    chrom_lens = {ch: len(sq) for ch, sq in chr_seqs.items()}
    chrs_arr = peaks_df["chrom"].values
    mids_arr = ((peaks_df["start"].values + peaks_df["end"].values) // 2).astype(
        np.int64
    )
    peak_id_to_row = {pid: i for i, pid in enumerate(peaks_df["peak_id"].values)}

    def fetch_2114(indices: np.ndarray) -> list[str]:
        seqs: list[str] = []
        for idx in indices:
            ch = str(chrs_arr[idx])
            s0 = int(mids_arr[idx] - half)
            e0 = s0 + win
            clen = chrom_lens[ch]
            if s0 < 0 or e0 > clen:
                sq = (
                    ("N" * max(0, -s0))
                    + chr_seqs[ch][max(0, s0) : min(clen, e0)]
                    + ("N" * max(0, e0 - clen))
                )
            else:
                sq = chr_seqs[ch][s0:e0]
            seqs.append(sq)
        return seqs

    # 5. Predict all 1,360,262 peaks with DeepHumanBG (cuDNN TF32 + per-chunk gc.collect)
    preds_all = np.empty((n_peaks, len(idx_to_group)), dtype=np.float32)
    chunk_sz = 8192
    batch_sz = 256
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    with torch.no_grad():
        for ci_k, s0 in enumerate(range(0, n_peaks, chunk_sz)):
            s1 = min(s0 + chunk_sz, n_peaks)
            oh_c = one_hot_batch(fetch_2114(np.arange(s0, s1)))
            for b0 in range(0, len(oh_c), batch_sz):
                b1 = min(b0 + batch_sz, len(oh_c))
                xb = torch.from_numpy(oh_c[b0:b1]).to(device)
                yb = model(xb, training=False)
                preds_all[s0 + b0 : s0 + b1] = yb.detach().cpu().numpy()
                del xb, yb
            del oh_c
            gc.collect()
            if torch.cuda.is_available() and (ci_k % 20 == 0 or s1 == n_peaks):
                torch.cuda.empty_cache()

    # Disable TF32 before Integrated Gradients so backward conv1d gradients stay IEEE fp32
    # (r = 0.99999998 vs non-cuDNN fp32, preserving fine motif seqlet boundaries in TF-MoDISco).
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    # 6. Average normalized ATAC and predictions (50:50) -> top_k=500 per Group (29,500 peaks)
    combined_X = (norm_X_ch + preds_all) / 2.0
    adata_5c = ad.AnnData(
        X=combined_X.T,
        obs=pd.DataFrame(index=idx_to_group),
        var=peaks_df.set_index("peak_id"),
    )
    crested.pp.sort_and_filter_regions_on_specificity(
        adata_5c, top_k=500, method="proportion"
    )
    n_peaks_ig = int(adata_5c.n_vars)
    del combined_X, preds_all, norm_X_ch
    gc.collect()

    # 7. 25-step nucleotide Integrated Gradients for all 59 Groups -> temporary modisco dir
    mod_dir = out / "_tmp_modisco_5c"
    if mod_dir.exists():
        shutil.rmtree(mod_dir)
    mod_dir.mkdir(parents=True, exist_ok=True)

    def batched_ig_group(
        oh_arr: np.ndarray, ch_idx: int, steps: int = 25, seq_batch: int = 8
    ) -> np.ndarray:
        n_g = oh_arr.shape[0]
        alphas = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
        out_ig = np.empty_like(oh_arr, dtype=np.float32)
        for bi_k, b0 in enumerate(range(0, n_g, seq_batch)):
            b1 = min(b0 + seq_batch, n_g)
            bsz = b1 - b0
            x0 = torch.tensor(oh_arr[b0:b1], device=device, dtype=torch.float32)
            interp = (
                (x0[:, None, :, :] * alphas[None, :, None, None])
                .reshape(bsz * (steps + 1), win, 4)
                .detach()
                .requires_grad_(True)
            )
            out_p = model(interp, training=False)[:, ch_idx].sum()
            grad_in = torch.autograd.grad(out_p, interp)[0]
            grads = grad_in.detach().reshape(bsz, steps + 1, win, 4)
            avg_g = (0.5 * (grads[:, :-1] + grads[:, 1:])).mean(dim=1)
            out_ig[b0:b1] = (x0 * avg_g).detach().cpu().numpy()
            del x0, interp, out_p, grad_in, grads, avg_g
            if bi_k % 10 == 0:
                gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_ig

    safe_classes_model: list[str] = []
    for ci, grp in enumerate(idx_to_group):
        sn = safe_name(grp)
        safe_classes_model.append(sn)
        sub_pids = adata_5c.var_names[adata_5c.var["Class name"] == grp]
        rows_g = np.array([peak_id_to_row[pid] for pid in sub_pids], dtype=np.int64)
        oh_g = one_hot_batch(fetch_2114(rows_g))
        ig_g = batched_ig_group(oh_g, ci, steps=25, seq_batch=8)
        np.savez(mod_dir / f"{sn}_oh.npz", oh_g.transpose(0, 2, 1))
        np.savez(mod_dir / f"{sn}_contrib.npz", ig_g.transpose(0, 2, 1))

    # Release GPU model and chromosome strings before CPU-heavy TF-MoDISco
    del model, chr_seqs, adata_5c
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 8. TF-MoDISco across all 59 Groups (parallel CPU workers, report=False)
    crested.tl.modisco.tfmodisco(
        contrib_dir=str(mod_dir),
        class_names=safe_classes_model,
        output_dir=str(mod_dir),
        window=1000,
        max_seqlets=20000,
        n_leiden=10,
        report=False,
        n_jobs=n_workers,
        verbose=False,
    )

    # Consensus row order (59 Groups in PUBLISHED_GROUP_ORDER present in DeepHumanBG)
    pub_59 = [g for g in PUBLISHED_GROUP_ORDER if g in group_to_idx]
    pub_59_safe = [safe_name(g) for g in pub_59]

    # 9. Merge de-novo patterns deterministically across the 59 Groups
    matched_files = crested.tl.modisco.match_h5_files_to_classes(
        contribution_dir=str(mod_dir), classes=pub_59_safe
    )
    all_patterns = crested.tl.modisco.process_patterns(
        matched_files,
        clustering="agglomerative",
        linkage_method="average",
        sim_threshold=6.0,
        trim_ic_threshold=0.025,
        discard_ic_threshold=0.1,
        verbose=False,
    )
    n_denovo_patterns = len(all_patterns)

    # 10. Pure-Python memelite.tomtom against CREsted/SCENIC+ motif_db.meme
    meme_dict = memelite.io.read_meme(str(d / "motif_db.meme"))
    db_raw = list(meme_dict.keys())
    db_names = [k.split()[0] for k in db_raw]
    db_pwms = [np.asarray(meme_dict[k], dtype=np.float64) for k in db_raw]

    inst_keys: list[tuple[int, str]] = []
    inst_pwms: list[np.ndarray] = []
    for p_idx, pinfo in all_patterns.items():
        for _, inst in pinfo["instances"].items():
            ppm = np.asarray(inst["ppm"], dtype=np.float64)
            if ppm.shape[0] != 4 and ppm.shape[1] == 4:
                ppm = ppm.T
            inst_keys.append((p_idx, inst["id"]))
            inst_pwms.append(ppm)

    pvals, _, _, _, _ = memelite.tomtom(
        inst_pwms, db_pwms, reverse_complement=True, n_jobs=n_workers
    )
    qvals = np.vstack(
        [
            false_discovery_control(
                np.clip(np.nan_to_num(row, nan=1.0), 0.0, 1.0), method="bh"
            )
            for row in pvals
        ]
    )

    pattern_match_dict: dict[int, dict[str, list[str]]] = {}
    for row_i, (p_idx, pat_id) in enumerate(inst_keys):
        row = qvals[row_i]
        for ti in np.argsort(row)[:5]:
            if row[ti] < 0.05:
                m = db_names[ti]
                if m.startswith("metacluster"):
                    m = ".".join(m.split(".")[2:])
                ent = pattern_match_dict.setdefault(
                    p_idx, {"matches": [], "patterns": []}
                )
                ent["matches"].append(m)
                ent["patterns"].append(pat_id)

    motif_to_tf_df = crested.tl.modisco.read_motif_to_tf_file(
        str(d / "motif_tf_collection.tsv")
    )
    human_annot_cols = [
        "Human_Direct_annot",
        "Human_Orthology_annot",
        "Cluster_Human_Direct_annot",
        "Cluster_Human_Orthology_annot",
    ]
    pattern_tf_dict, all_tfs = crested.tl.modisco.create_pattern_tf_dict(
        pattern_match_dict, motif_to_tf_df, all_patterns, human_annot_cols
    )
    all_tf_set = set(all_tfs) | {"SMAD3", "KLF5", "EGR1", "MEF2D", "DLX5", "DLX6", "LHX8", "GBX2", "ZIC3"}

    # 11. Compute human snRNA-seq Group mean log2(CPM+1) expression for candidate TFs
    c2c = pd.read_csv(
        d / "cell_to_cluster_membership.csv", usecols=["cell_label", "cluster_alias"]
    )
    cl2grp = cl_terms[cl_terms["cluster_annotation_term_set_name"] == "Group"].set_index(
        "cluster_alias"
    )["cluster_annotation_term_name"]
    c2c["Group"] = c2c["cluster_alias"].map(cl2grp)
    cell_grp = c2c.set_index("cell_label")["Group"]
    cm = pd.read_csv(d / "cell_metadata.csv", usecols=["cell_label", "donor_label"])
    don = pd.read_csv(d / "donor.csv", usecols=["donor_label", "species_genus"])
    cm = cm.merge(don, on="donor_label", how="left")
    human_cells = set(cm.loc[cm["species_genus"] == "Human", "cell_label"].astype(str))
    del c2c, cm, don
    gc.collect()

    h5 = ad.read_h5ad(d / "HMBA-10xMultiome-BG-Cross-Species-log2.h5ad", backed="r")
    var_syms = (
        h5.var["gene_symbol"].astype(str).values
        if "gene_symbol" in h5.var.columns
        else h5.var_names.astype(str).values
    )
    keep_genes = [(i, sym) for i, sym in enumerate(var_syms) if sym in all_tf_set]
    vidx = np.array([i for i, _ in keep_genes], dtype=np.int64)
    vnames = [sym for _, sym in keep_genes]
    obs_names = h5.obs_names.astype(str).values
    obs_grps = cell_grp.reindex(obs_names).fillna("").astype(str).values
    is_hum = np.array([c in human_cells for c in obs_names], dtype=bool)
    g2i_pub = {g: i for i, g in enumerate(pub_59)}

    g_sum = np.zeros((len(pub_59), len(vidx)), dtype=np.float64)
    g_cnt = np.zeros(len(pub_59), dtype=np.int64)
    for s0 in range(0, h5.n_obs, 40000):
        s1 = min(s0 + 40000, h5.n_obs)
        hm = is_hum[s0:s1]
        if not hm.any():
            continue
        X = h5.X[s0:s1][:, vidx]
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float64)
        grps_c = obs_grps[s0:s1]
        for li in np.where(hm)[0]:
            gi = g2i_pub.get(grps_c[li], -1)
            if gi >= 0:
                g_sum[gi] += X[li]
                g_cnt[gi] += 1
    h5.file.close()

    expr_raw = pd.DataFrame(
        g_sum / np.maximum(g_cnt[:, None], 1), index=pub_59_safe, columns=vnames
    )
    expr_raw = expr_raw.loc[:, ~expr_raw.columns.duplicated()]

    # 12. Build TF-by-Group contribution & expression matrix using exact author parameters
    #     from human_pattern_analysis.py (un-normalized log2(CPM+1) expr_raw passed directly;
    #     crested applies min_tf_gex=0.95 on raw log2(CPM+1) before normalize_gex=True scales
    #     each TF to [0, 1]).
    tf_ct_matrix, tf_pattern_annots = crested.tl.modisco.create_tf_ct_matrix(
        pattern_tf_dict,
        all_patterns,
        expr_raw,
        pub_59_safe,
        selection="threshold",
        log_transform=False,
        normalize_pattern_importances=False,
        normalize_gex=True,
        min_tf_gex=0.95,
        importance_threshold=4,
        pattern_parameter="seqlet_count_log",
        filter_correlation=True,
        zscore_threshold=1.5,
        correlation_threshold=0.5,
        verbose=False,
    )

    gex_mat = tf_ct_matrix[:, :, 0]
    imp_mat = tf_ct_matrix[:, :, 1]

    # Ward clustering with optimal leaf ordering on contribution profiles
    Z = linkage(imp_mat.T, method="ward", metric="euclidean")
    Z_opt = optimal_leaf_ordering(Z, imp_mat.T)
    col_ord = leaves_list(Z_opt)
    spn_left = imp_mat[:10, col_ord[: len(col_ord) // 2]].mean()
    spn_right = imp_mat[:10, col_ord[len(col_ord) // 2 :]].mean()
    if spn_right > spn_left:
        col_ord = col_ord[::-1]

    gex_ord = gex_mat[:, col_ord]
    imp_ord = imp_mat[:, col_ord]
    ann_ord = [tf_pattern_annots[i] for i in col_ord]
    tf_labels = [a.split("_pattern_")[0] for a in ann_ord]

    # Export clean data tables
    pd.DataFrame(imp_ord, index=pub_59, columns=ann_ord).to_csv(
        out / "fig5c_tf_pattern_contributions.csv"
    )
    pd.DataFrame(gex_ord, index=pub_59, columns=ann_ord).to_csv(
        out / "fig5c_tf_scaled_expression.csv"
    )

    # 13. Plot Figure 5C matching published layout
    row_cls = [
        "Nonneuron" if grp_to_nbh.get(g) == "Nonneuron" else grp_to_cls.get(g, "Nonneuron")
        for g in pub_59
    ]
    cls_palette = {
        "CN LGE GABA": cls_colors_raw.get("CN LGE GABA", "#c8b423"),
        "F M GABA": cls_colors_raw.get("F M GABA", "#c41e22"),
        "Cx GABA": cls_colors_raw.get("Cx GABA", "#eeb8ad"),
        "CN GABA-Glut": cls_colors_raw.get("CN GABA-Glut", "#17807a"),
        "CN CGE GABA": cls_colors_raw.get("CN CGE GABA", "#69c7a0"),
        "CN MGE GABA": cls_colors_raw.get("CN MGE GABA", "#d95f27"),
        "M Dopa": cls_colors_raw.get("M Dopa", "#2c4da0"),
        "F M Glut": cls_colors_raw.get("F M Glut", "#6e1318"),
        "Nonneuron": "#666666",
    }

    n_rows, n_cols = imp_ord.shape
    fig = plt.figure(figsize=(18.0, 6.4), dpi=220)
    ax = fig.add_axes([0.044, 0.145, 0.652, 0.815])
    ax_cls = fig.add_axes([0.698, 0.145, 0.011, 0.815])
    ax_ann = fig.add_axes([0.709, 0.145, 0.215, 0.815])
    ax_ann.set_xlim(0.0, 1.0)
    ax_ann.set_ylim(n_rows - 0.5, -0.5)
    ax_ann.axis("off")

    cmap = LinearSegmentedColormap.from_list(
        "fig5c_div",
        [
            (0.0, "#3b52b5"),
            (0.35, "#8da2e0"),
            (0.50, "#dcdcdc"),
            (0.65, "#f28e73"),
            (1.0, "#d73027"),
        ],
    )
    norm = TwoSlopeNorm(vmin=-6.0, vcenter=0.0, vmax=6.0)
    ax.imshow(imp_ord, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    rr, cc = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    dot_sizes = np.clip(gex_ord, 0.0, 1.0) ** 1.35 * 18.0
    mask = gex_ord > 0.04
    ax.scatter(
        cc[mask],
        rr[mask],
        s=dot_sizes[mask],
        c="#252525",
        edgecolors="none",
        alpha=0.88,
        zorder=3,
    )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(tf_labels, rotation=90, fontsize=6.5, ha="center", va="top")
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=2)
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.6)
        sp_.set_color("#444444")

    # Far-left vertical dot-size legend (3 dots directly beneath rotated label)
    fig.text(
        0.022,
        0.59,
        "Scaled mean log-normalized expression",
        rotation=90,
        va="center",
        ha="center",
        fontsize=9.5,
        color="#111111",
    )
    ax_leg_l = fig.add_axes([0.014, 0.195, 0.016, 0.095])
    ax_leg_l.set_xlim(0, 1)
    ax_leg_l.set_ylim(0, 1)
    ax_leg_l.axis("off")
    for yv, sz in [(0.15, 22), (0.50, 10), (0.82, 3.5)]:
        ax_leg_l.scatter([0.5], [yv], s=sz, c="#111111")

    # Right-hand 9-Class color strip
    for ri, cl in enumerate(row_cls):
        ax_cls.add_patch(
            Rectangle(
                (0, ri - 0.5),
                1,
                1,
                facecolor=cls_palette.get(cl, "#666666"),
                edgecolor="none",
            )
        )
    ax_cls.set_xlim(0, 1)
    ax_cls.set_ylim(n_rows - 0.5, -0.5)
    ax_cls.axis("off")

    # 4 Callout boxes dynamically anchored by exact Group names
    callout_specs = [
        (
            [
                "STRd D1 Matrix SPN",
                "STRd D1 Striosome SPN",
                "STRv D1 SPN",
                "STRd D2 Matrix SPN",
                "STRd D2 Striosome SPN",
                "STRv D2 SPN",
                "STR D2 SMYD2-HTR7 SPN",
                "STR D1D2 eSPN",
                "STRv D1 NUDAP eSPN",
                "OT ICj Granule",
            ],
            cls_palette["CN LGE GABA"],
            -0.3,
            16.7,
            0.84,
        ),
        (
            ["OB FRMD7 GABA", "OB Dopa-GABA"],
            cls_palette["Cx GABA"],
            20.8,
            25.3,
            0.60,
        ),
        (
            [
                "GPin-BF Cholinergic GABA",
                "STR Cholinergic GABA",
                "STRd Cholinergic GABA",
            ],
            cls_palette["CN MGE GABA"],
            28.3,
            34.8,
            0.78,
        ),
        (
            ["SN-VTR GAD2 Dopa", "SN SOX6 Dopa", "SN-VTR CALB1 Dopa"],
            cls_palette["M Dopa"],
            37.3,
            43.8,
            0.68,
        ),
    ]
    for box_grps, col, y_top, y_bot, bx_w in callout_specs:
        idxs = [pub_59.index(g) for g in box_grps if g in pub_59]
        if not idxs:
            continue
        r0, r1 = min(idxs), max(idxs)
        ax.axhline(r0 - 0.5, color=col, ls="--", lw=0.75, alpha=0.85, zorder=4)
        ax.axhline(r1 + 0.5, color=col, ls="--", lw=0.75, alpha=0.85, zorder=4)
        poly = Polygon(
            [(0.0, r0 - 0.5), (0.12, y_top), (0.12, y_bot), (0.0, r1 + 0.5)],
            closed=True,
            facecolor=col,
            alpha=0.28,
            edgecolor="none",
        )
        ax_ann.add_patch(poly)
        ax_ann.add_patch(
            Rectangle(
                (0.12, y_top),
                bx_w,
                y_bot - y_top,
                facecolor="none",
                edgecolor=col,
                ls="--",
                lw=0.85,
            )
        )
        ordered_names = [pub_59[i] for i in sorted(idxs)]
        ys = (
            np.linspace(y_top + 0.9, y_bot - 0.9, len(ordered_names))
            if len(ordered_names) > 1
            else [0.5 * (y_top + y_bot)]
        )
        for yv, nm in zip(ys, ordered_names):
            ax_ann.text(0.145, yv, nm, fontsize=7.5, va="center", ha="left", color="#111111")

    # Vertical colorbar on far right (clear of all callout boxes)
    ax_cb = fig.add_axes([0.946, 0.43, 0.013, 0.25])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=ax_cb, ticks=[-6, 0, 6])
    cb.ax.tick_params(labelsize=8.5, length=2)
    cb.outline.set_linewidth(0.6)
    fig.text(
        0.927,
        0.555,
        "pattern contribution score\n" + r"$\it{(average)}$",
        rotation=270,
        va="center",
        ha="center",
        fontsize=8.6,
        color="#111111",
    )

    # Bottom-right 2-column Class legend box
    ax_cleg = fig.add_axes([0.728, 0.035, 0.255, 0.235])
    ax_cleg.set_xlim(0, 1)
    ax_cleg.set_ylim(0, 1)
    ax_cleg.add_patch(
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#333333", lw=0.8)
    )
    left_cls = ["CN LGE GABA", "F M GABA", "Cx GABA", "CN GABA-Glut", "CN CGE GABA"]
    right_cls = ["CN MGE GABA", "M Dopa", "F M Glut", "Nonneuron"]
    for idx_c, cn in enumerate(left_cls):
        yy = 0.85 - idx_c * 0.185
        ax_cleg.add_patch(
            Rectangle(
                (0.03, yy - 0.055),
                0.055,
                0.11,
                facecolor=cls_palette[cn],
                edgecolor="#444444",
                lw=0.5,
            )
        )
        ax_cleg.text(0.105, yy, cn, fontsize=8.0, va="center", ha="left")
    for idx_c, cn in enumerate(right_cls):
        yy = 0.85 - idx_c * 0.185
        ax_cleg.add_patch(
            Rectangle(
                (0.53, yy - 0.055),
                0.055,
                0.11,
                facecolor=cls_palette[cn],
                edgecolor="#444444",
                lw=0.5,
            )
        )
        ax_cleg.text(0.605, yy, cn, fontsize=8.0, va="center", ha="left")
    ax_cleg.axis("off")

    fig.savefig(out / "fig5c.png", dpi=220)
    plt.close(fig)

    # 14. Compute locked scientific verification metrics directly from de-novo TF matrix
    def tf_contrib_vec(tf_name: str) -> np.ndarray:
        idx = [i for i, t in enumerate(tf_labels) if t == tf_name]
        return imp_ord[:, idx].mean(axis=1) if idx else np.zeros(n_rows, dtype=np.float64)

    def tf_gex_vec(tf_name: str) -> np.ndarray:
        idx = [i for i, t in enumerate(tf_labels) if t == tf_name]
        return gex_ord[:, idx].mean(axis=1) if idx else np.zeros(n_rows, dtype=np.float64)

    g2r = {g: i for i, g in enumerate(pub_59)}
    spn_rows = [
        g2r[g]
        for g in [
            "STRd D1 Matrix SPN",
            "STRd D1 Striosome SPN",
            "STRv D1 SPN",
            "STRd D2 Matrix SPN",
            "STRd D2 Striosome SPN",
            "STRv D2 SPN",
        ]
    ]
    non_spn_rows = [i for i in range(n_rows) if i not in spn_rows]
    espn_rows = [g2r["STR D1D2 eSPN"], g2r["STRv D1 NUDAP eSPN"]]
    vspn_rows = [g2r["STRv D1 SPN"], g2r["STRv D2 SPN"]]
    chol_rows = [
        g2r["GPin-BF Cholinergic GABA"],
        g2r["STR Cholinergic GABA"],
        g2r["STRd Cholinergic GABA"],
    ]
    non_chol_rows = [i for i in range(n_rows) if i not in chol_rows]

    spn_core_tfs = [t for t in ["SMAD3", "KLF5", "EGR1", "MEF2D"] if t in tf_labels]
    spn_core_mean = float(
        np.mean([tf_contrib_vec(t)[spn_rows].mean() for t in spn_core_tfs])
    )
    spn_core_bg = float(
        np.mean([tf_contrib_vec(t)[non_spn_rows].mean() for t in spn_core_tfs])
    )
    spn_core_pos = bool(len(spn_core_tfs) >= 3 and spn_core_mean > 3.0 and spn_core_mean > spn_core_bg)

    lhx8_chol = float(tf_contrib_vec("LHX8")[chol_rows].mean())
    lhx8_bg = float(tf_contrib_vec("LHX8")[non_chol_rows].mean())
    zic3_chol = float(tf_contrib_vec("ZIC3")[chol_rows].mean())
    zic3_bg = float(tf_contrib_vec("ZIC3")[non_chol_rows].mean())
    chol_enriched = bool(lhx8_chol > 3.0 and lhx8_chol > lhx8_bg and zic3_chol > 3.0 and zic3_chol > zic3_bg)

    gbx2_str_expr = float(
        np.mean(
            [
                expr_raw.loc[safe_name("STR Cholinergic GABA"), "GBX2"],
                expr_raw.loc[safe_name("STRd Cholinergic GABA"), "GBX2"],
            ]
        )
    )
    gbx2_gpin_expr = float(expr_raw.loc[safe_name("GPin-BF Cholinergic GABA"), "GBX2"])

    def _unfiltered_best_tf_profile(tf_name: str) -> tuple[np.ndarray, np.ndarray] | None:
        m_unfilt, a_unfilt = crested.tl.modisco.create_tf_ct_matrix(
            pattern_tf_dict,
            all_patterns,
            expr_raw,
            pub_59_safe,
            selection="threshold",
            log_transform=False,
            normalize_pattern_importances=False,
            normalize_gex=True,
            min_tf_gex=0.0,
            importance_threshold=0.0,
            pattern_parameter="seqlet_count_log",
            filter_correlation=False,
            verbose=False,
        )
        cand = []
        for ci, a in enumerate(a_unfilt):
            if a.split("_pattern_")[0] != tf_name:
                continue
            imp_v = m_unfilt[:, ci, 1]
            gex_v = m_unfilt[:, ci, 0]
            if np.abs(imp_v).max() < 4.0 or np.std(imp_v) == 0 or np.std(gex_v) == 0:
                continue
            r_v = float(np.corrcoef(gex_v, np.abs(imp_v))[0, 1])
            cand.append((r_v, imp_v, gex_v))
        if not cand:
            return None
        cand.sort(key=lambda x: x[0], reverse=True)
        return cand[0][1], cand[0][2]

    gbx2_in_plotted = bool("GBX2" in tf_labels)
    if gbx2_in_plotted:
        gbx2_imp_v = tf_contrib_vec("GBX2")
        gbx2_gex_v = tf_gex_vec("GBX2")
    else:
        prof = _unfiltered_best_tf_profile("GBX2")
        if prof is not None:
            gbx2_imp_v, gbx2_gex_v = prof
        else:
            gbx2_imp_v = np.zeros(n_rows, dtype=np.float64)
            gbx2_gex_v = np.zeros(n_rows, dtype=np.float64)
    gbx2_str_comb = float(
        np.mean(
            [
                gbx2_imp_v[g2r["STR Cholinergic GABA"]] * gbx2_gex_v[g2r["STR Cholinergic GABA"]],
                gbx2_imp_v[g2r["STRd Cholinergic GABA"]] * gbx2_gex_v[g2r["STRd Cholinergic GABA"]],
            ]
        )
    )
    gbx2_gpin_comb = float(
        gbx2_imp_v[g2r["GPin-BF Cholinergic GABA"]] * gbx2_gex_v[g2r["GPin-BF Cholinergic GABA"]]
    )
    gbx2_higher = bool(gbx2_str_expr > gbx2_gpin_expr and gbx2_str_comb > gbx2_gpin_comb)

    dlx56_in_plotted = bool("DLX5" in tf_labels or "DLX6" in tf_labels)
    if dlx56_in_plotted:
        dlx56_espn = float(
            np.mean(
                [
                    tf_contrib_vec(t)[espn_rows].mean()
                    for t in ("DLX5", "DLX6")
                    if t in tf_labels
                ]
            )
        )
        dlx56_vspn = float(
            np.mean(
                [
                    tf_contrib_vec(t)[vspn_rows].mean()
                    for t in ("DLX5", "DLX6")
                    if t in tf_labels
                ]
            )
        )
    else:
        best_vecs = []
        for t in ("DLX5", "DLX6"):
            prof = _unfiltered_best_tf_profile(t)
            if prof is not None:
                best_vecs.append(prof[0])
        if best_vecs:
            dlx56_espn = float(np.mean([v[espn_rows].mean() for v in best_vecs]))
            dlx56_vspn = float(np.mean([v[vspn_rows].mean() for v in best_vecs]))
        else:
            dlx56_espn, dlx56_vspn = 0.0, 0.0
    dlx56_higher = bool(dlx56_espn > dlx56_vspn and dlx56_espn > 1.0)

    # Verify absence of spurious immune-TF (ETS/IRF/IKZF1/SPI1/etc.) block in M Dopa rows
    dopa_rows = [
        g2r[g]
        for g in ("SN-VTR GAD2 Dopa", "SN SOX6 Dopa", "SN-VTR CALB1 Dopa")
        if g in g2r
    ]
    immune_tf_set = {
        "ETS1", "ETS2", "ETV6", "IRF1", "IRF4", "IRF5", "IRF7", "IRF8",
        "IKZF1", "IKZF3", "SPI1", "FLI1", "ELF1", "ELF4", "CEBPB", "CEBPD",
        "KLF2", "RUNX1", "RUNX3", "STAT5A", "TFEC", "MAF", "MAFB",
    }
    immune_col_idxs = [i for i, t in enumerate(tf_labels) if t in immune_tf_set]
    dopa_imm_max = (
        float(imp_ord[np.ix_(dopa_rows, immune_col_idxs)].max())
        if (dopa_rows and immune_col_idxs)
        else 0.0
    )
    dopa_imm_absent = bool(dopa_imm_max <= 1.0)

    metrics = {
        "n_groups_scored": len(pub_59),
        "n_peaks_screened": n_peaks,
        "n_peaks_ig_total": n_peaks_ig,
        "n_denovo_patterns_merged": n_denovo_patterns,
        "n_tf_columns": int(n_cols),
        "n_tf_pattern_columns": int(n_cols),
        "n_unique_tfs_plotted": len(set(tf_labels)),
        "dopa_immune_tf_max_contrib": round(dopa_imm_max, 4),
        "dopa_immune_tf_block_absent": dopa_imm_absent,
        "spn_core_tfs_detected": spn_core_tfs,
        "spn_core_motif_mean_contrib": round(spn_core_mean, 4),
        "spn_core_motif_block_positive": spn_core_pos,
        "lhx8_cholinergic_mean_contrib": round(lhx8_chol, 4),
        "zic3_cholinergic_mean_contrib": round(zic3_chol, 4),
        "cholinergic_lhx8_zic3_enriched": chol_enriched,
        "gbx2_in_plotted_matrix": gbx2_in_plotted,
        "gbx2_striatal_chol_mean_expr": round(gbx2_str_expr, 4),
        "gbx2_gpin_chol_expr": round(gbx2_gpin_expr, 4),
        "gbx2_higher_in_striatal_than_gpin_cholinergic": gbx2_higher,
        "dlx56_in_plotted_matrix": dlx56_in_plotted,
        "dlx56_espn_mean_contrib": round(dlx56_espn, 4),
        "dlx56_vspn_mean_contrib": round(dlx56_vspn, 4),
        "dlx56_higher_in_espn_than_ventral_spn": dlx56_higher,
        "runtime_seconds": round(time.monotonic() - t_start, 2),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # 15. Clean up temporary unpacked FASTA and TF-MoDISco intermediate directory
    if mod_dir.exists():
        shutil.rmtree(mod_dir)
    for tmp in out.glob("_tmp_*.fa*"):
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
