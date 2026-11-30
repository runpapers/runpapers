# Data, Modalities, Join Keys, and Discrepancies Reference

This reference supplements `SKILL.md` for **Johansen et al., *Cell* 2026** (`10.1016/j.cell.2026.10.012`). All 280 data files in `pack.toml` (~294.8 GB unique total) are open-access and downloaded on demand into `$RP_DATA_DIR` with unique collision-free flat filenames.

---

## 1. Data Modalities & Join Keys

### 1.1 Primate 10x Multiome Core Metadata (9 CSVs, 560.2 MB)
- **Source:** Allen Brain Cell (ABC) Atlas public S3 (`release 20261130`, dataset `20261031`, taxonomy `HMBA-BG-taxonomy-CCN20250428`).
- **Helper:** `recipes/bg_atlas.py` (`load_cells()`, `group_order()`, `group_id_to_name()`, `load_pseudobulk_log2()`, `load_pseudobulk_ln_cp10k()`).
- **Files & joins:**
  - `cell_metadata.csv` (1,896,133 rows): `cell_label`, `donor_label`, `library_label`, `doublet_score`, `umi_count` (`doublet_score` and `umi_count` are `NaN` for all 313,033 marmoset nuclei).
  - `cell_to_cluster_membership.csv`: `cell_label` → `cluster_alias` (1,435 species-specific clusters: 453 human, 388 macaque, 594 marmoset).
  - `cluster_to_cluster_annotation_membership.csv`: `cluster_alias` → `cluster_annotation_term_name` across `Neighborhood` (4), `Class` (12), `Subclass` (36), and `Group` (61).
  - `cluster_annotation_term.csv`: term labels (`CS20250428_GROUP_xxxx`), `color_hex_triplet`, and ABC internal `term_order` (note: published Figure 1B / Table S2 order is supplied by `bg_atlas.group_order()`).
  - `donor.csv` (22 donors: 10 Human, 8 Macaque = 6 *M. mulatta* + 2 *M. nemestrina*, 4 Marmoset `CJ23.56.002`–`CJ24.56.004`).
  - `library.csv`: `library_label` → `region_of_interest_label`, `specimen_dissected_roi_label`, `region_of_interest_name`, `enrichment_population`. In the 20261031 release, `GPeR` and `GPeC` are pooled into `GPe` in `region_of_interest_label` (recoverable separately via `specimen_dissected_roi_label`), `SN-VTA` is labeled `VTA`, and all marmoset slabs are `Br`.
  - `cluster.csv`, `cluster_annotation_term_set.csv`, `value_sets.csv` (release color palette; note `VTA` is `#00bfa0` teal vs brown in published Figures 1A–B).

### 1.2 Primate snRNA-seq Expression Matrices & Human TF Catalogs (5 files, 47.20 GB)
- `HMBA-10xMultiome-BG-Cross-Species-log2.h5ad` (15.83 GB): `1,896,133 × 16,630` 1:1 orthologs (`log2(CPM+1)`). Does **not** contain precomputed scVI `X_umap` embeddings (`fig1cd` computes cross-species Harmony integration; `fig2de` trains count-based cross-species `scVI` on raw UMIs).
- `HMBA-10xMultiome-BG-Cross-Species-raw.h5ad` (15.39 GB): raw UMI counts (`1,896,133 × 16,630`), required for count-based `scVI` (`fig2de`), `PyDESeq2` pseudobulk and `memento`-style shot-noise-adjusted `CNR1` correlation (`fig2g`), and per-Group `PyDESeq2` human-specific DEGs (`fig4g`).
- `HMBA-10xMultiome-BG-Human-raw.h5ad` (15.97 GB, release `20250630`): complete human gene space (`1,683,105` nuclei × `36,601` genes, raw UMI counts) used by `fig7bc` with `log1p(raw UMI)` cluster means and `org.Hs.eg.db` v3.12.0 to build 453-cluster expression specificity matrices for MAGMA v1.10 and TDEP-LDSC.
- `lambert_TF_names_v_1.01.txt` (11.8 KB) & `DatabaseExtract_v_1.01.csv` (2.11 MB): Lambert et al. (*Cell* 2018) HumanTFs v1.01 (1,639 HGNC symbols and DNA-binding domain families).
- **Memory pattern:** Open `.h5ad` files with `anndata.read_h5ad(path, backed="r")` and stream contiguous blocks of 40,000–120,000 rows (`bg_atlas.load_pseudobulk_log2()`) to avoid random HDF5 row seeks.

### 1.3 Macaque Patch-seq Electrophysiology (5 CSVs, 0.52 MB)
- **Source:** ABC Atlas `HMBA-Macaque-PatchSeq/20260228/` (717 mapped neurons across 70 macaque donors).
- **Prefixed filenames:** `macaque_patchseq_cell_metadata.csv`, `macaque_patchseq_donor.csv`, `macaque_patchseq_mmc_results.csv`, `macaque_patchseq_cross_sweep_long_square_features.csv` (`rheobase_i`, `input_resistance`, `input_resistance_ss`), `macaque_patchseq_chrip_features.csv` (`3db_freq_chirp`; upstream spelling is `chrip`).
- **Join & nomenclature:** Join all tables on `cell_label`. Never match on `Group_name` in `macaque_patchseq_mmc_results.csv` (it still uses preprint labels such as `STRd D2 StrioMat Hybrid MSN` and `STR D1D2 Hybrid MSN`); instead join `Group_label` (`CS20250428_GROUP_xxxx`) to `cluster_annotation_term.csv` via `bg_atlas.group_id_to_name()`.
- **QC & mouse note:** 20 neurons map to `STR D2 SMYD2-HTR7 SPN` (17 donors; 17 with `rheobase_i`, 6 with `3db_freq_chirp`). Check `input_resistance` for rare negative IPFX artifacts and cross-check `input_resistance_ss`. Companion mouse BG Patch-seq (`Budzillo et al. 2026`, `DANDI:001971`) has `0` uploaded files so mouse columns are omitted.

### 1.4 Spatial Transcriptomics (14 CSVs, 7.10 GB) & Mouse WMB Reference (6 files, 33.83 GB)
- **Helper:** `recipes/bg_spatial.py`.
- **Primate spatial (`HMBA-BG-*-20261101`, joined by `cell_label`):**
  - Human MERSCOPE (4 CSVs, 3.19 GB, 5.43M cells): `human_merscope_{cell_metadata,mmc_results,cell_anatomical_annotations,slab_plane_coordinates}.csv`.
  - Macaque MERSCOPE (4 CSVs, 1.95 GB, 3.26M cells): `macaque_merscope_{cell_metadata,mmc_results,cell_anatomical_annotations,slab_plane_coordinates}.csv`. Striatal mask: `STR == True` in `cell_anatomical_annotations.csv` (for `fig6d`, restrict the kNN permutation null strictly to striatal SPNs rather than all `STR == True` cells, which contain ~40% white-matter oligodendrocytes).
  - Marmoset Xenium (5 CSVs, 0.94 GB, 1.36M cells): `marmoset_xenium_{cell_metadata,mmc_results,cell_anatomical_annotations,slab_plane_coordinates,rotated_coordinates}.csv`.
  - **Coordinate & orientation notes:** `slab_plane_coordinates.csv` provides `x`, `y`, `slab`, `plane`, and `brain_section_label`. For anterior macaque coronal views (`fig1e`), orient dorsal-up (`y` increasing upward). In `fig3e`, matched coronal planes (`H22.30.001.CX.16.Plane.05`, `QM23.50.001.CX.43.Plane.05`, midline-aligned rotated Marmoset `CJ23.56.004.CX.42.Plane.03`) are filtered by `abc_atlas_visualization == True`, `Group_entropy <= 0.7`, and `hierarchy_consistent == True` (public ABC Atlas `20261101` primate spatial tables pre-crop non-BG outer cortical tissue), paired with a true coronal mouse olfactory bulb (`OB`) inset from `MERFISH-C57BL6J-638850`.
- **Mouse MERFISH (1 CSV, 1.02 GB):** `mouse_merfish_cell_metadata.csv` (`MERFISH-C57BL6J-638850/20241115/views/cell_metadata_with_cluster_annotation.csv`). Includes `x`, `y` (CCF dorsal-ventral, where larger `y` = more ventral), `z`, `brain_section_label`, `subclass`, `supertype`.
- **Mouse WMB-10Xv3 RNA (6 files, 33.83 GB):** `mouse_wmb_cell_metadata.csv`, `mouse_wmb_cluster_to_cluster_annotation_membership.csv`, `mouse_wmb_cluster_annotation_term.csv`, and regional `log2` matrices `mouse_wmb_{str,pal,mb,olf}.h5ad` (`STR`, `PAL`, `MB`, `OLF`). Primate-mouse ortholog alignment joins uppercase symbols across ~15,063 shared 1:1 orthologs (56/57 Figure 3A markers match; `TAC3` is macaque-only as in published Figure 3A).

### 1.5 Primate snATAC-seq, 7-Modality Epigenome, 447-Mammal Conservation, `DeepHumanBG`, Genomes & GWAS/LDSC (241 files, 206.14 GB)
- **Helpers:** `recipes/bg_epig.py` (`canon_group()`, `calibrate_deephumanbg_channels()`, `draw_refseq_genes()`, `calc_gini_2d()`) and `recipes/bg_epig_bw.py` (pure-Python chunked `pyBigWig` integration, 447-way Cactus Steiner-tree `evo_distance`, and pure-Python NumPy UCSC `.over.chain.gz` liftover — zero external CLI binaries).
- **snATAC-seq peaks & UMAP (1.60 GB):**
  - Human: `atac_human_Group_by_peaks.csv` (1,360,548 cCREs × 60 Groups), `atac_human_consensus_peaks.bed` (hg38), `atac_human_concatenated_peakmat_UMAP_harmony.csv` (863,439 nuclei).
  - Macaque: `atac_macaque_Group_by_peaks.bed` (1,377,753 cCREs × 58 Groups), `atac_macaque_consensus_peaks.bed` (rheMac10).
  - Marmoset: `atac_marmoset_Group_by_peaks.bed` (1,226,781 cCREs × 56 Groups), `atac_marmoset_consensus_peaks.bed` (`mCalJa1.2.pat.X` / `GCF_011100555.1`, not `calJac4`).
  - Group-name normalization: ATAC column headers replace spaces/slashes with underscores and retain preprint names (`Hybrid`, `MSN`); always pass through `bg_epig.canon_group()`.
- **All 169 primate snATAC-seq Group bigWigs (95.4 GB, flat `$RP_DATA_DIR`, requires `pyBigWig`):**
  - 60 Human bigWigs (37.8 GB): 5 unprefixed tracks (`STR_D2_SMYD2-HTR7_SPN.bw`, `STRd_D2_Striosome_SPN.bw`, `STRd_D2_Matrix_SPN.bw`, `STR_D1D2_eSPN.bw`, `GPe_MEIS2-SOX6_GABA.bw`) plus 55 `atac_human_<Stem>.bw` tracks (`SN GATA3-PVALB GABA` has 7 peaks and is dropped in 59-Group CREsted normalization used by `fig4d`, `fig5b`, and `fig5c`).
  - 58 Macaque bigWigs (35.5 GB): `atac_macaque_<Stem>.bw`.
  - 51 Marmoset bigWigs (22.1 GB): `atac_marmoset_<Stem>.bw` (Allen S3 omits 5 present marmoset ATAC Groups — `STRd D1 Matrix SPN`, `STRd D2 Striosome SPN`, `STR FS PTHLH-PVALB GABA`, `ImOligo`, and `Oligo OPALIN`; `fig4e` fills those 5 rows via binary peak calls from `atac_marmoset_Group_by_peaks.bed` so all 56/61 Table S1 marmoset Groups are shown and only the 5 genuinely absent Groups `AMY-SLEA-BNST D1 GABA`, `ImAstro`, `Monocyte`, `B cell`, and `T cell` remain grey).
- **7-modality human `SMYD2` epigenome tracks for 4 SPN subtypes (32 files, 12.06 GB, `fig6b`):**
  - WashU Basal Ganglia Epigenome Gateway (28 files, 10.26 GB; Ding et al. & Zhang et al., *Cell* 2026): `mcg_human_<slug>.bw` (snm3C-seq mCG), `mch_human_<slug>.bw` (snm3C-seq mCH), `h3k27ac_human_<slug>.bw` and `h3k27me3_human_<slug>.bw` (Paired-Tag 500-bp), `abc_human_<slug>.bedpe.lrtk.gz`, `enhancers_human_<slug>.bedcat.gz`, and `loops_human_<slug>.loop.bedpe.lrtk.gz` (10-kb chromatin loops).
  - Salk Human Brain snm3C-seq AWS S3 (4 files, 1.80 GB): `hic_qcool_human_<slug>.Q.cool` (10-kb imputed Hi-C contact matrices read directly via pure-Python `h5py`).
- **Cross-species chains, 447-mammal conservation & gene annotations (90.18 GB):**
  - `cactus447waySummary.bb` (1.03 GB) and `hg38.447way.nh.txt` (22.7 KB, 447 leaves + 445 internal branches): UCSC hg38 Zoonomia 447-mammal alignment summary and tree (`fig4d`, `fig4g`, `fig5e`).
  - `hg38_cactus447way_chr6.maf.gz` (88.83 GB) and `chr10.phyloP60way.placental.wigFix.gz` (168.4 MB): UCSC static chr6 447-mammal MAF (streamed in pure-Python `zlib` for `AiE0779m` syntenic locus `chr6:136,945,842-136,946,338`) and mm10 60-way placental PhyloP (`fig5e`).
  - `rheMac10ToHg38.over.chain.gz`, `rheMac10.chromAlias.txt`, `GCF_011100555.1ToHg38.over.chain.gz`, and `GCF_011100555.1.chromAlias.txt`: UCSC liftover chains and chromosome alias tables (`fig4e`).
  - `gencode.v46.annotation.gtf.gz` (51.0 MB): GENCODE v46 gene/TSS annotations (`fig4d`, `fig4g`, `fig6b`).
- **DeepHumanBG, motif databases & genomic references (3.06 GB):**
  - `human_BG_20260204_finetune_epoch_12.keras` (76.3 MB, Keras 3 / PyTorch backend): 2,114 bp input window → 59-head accessibility predictions (`SN GATA3-PVALB GABA` omitted due to only 7 peaks). Always calibrate head indices empirically via `bg_epig.calibrate_deephumanbg_channels()` (e.g., `GPe MEIS2-SOX6 GABA` maps to channel `10`).
  - `hg38.fa.gz` (984 MB), `mm10.fa.gz` (870 MB), `rheMac10.fa.gz` (941 MB, for `AiE3022q` in `fig6c`), `haqer.hg38.bed` (1,581 HAQERs), `JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt`, CREsted/SCENIC+ `motif_db.meme` (7,446 PWMs, 6.29 MB) + `motif_tf_collection.tsv` (17,995 rows, 5.11 MB), `ncbiRefSeqCurated.txt.gz`, and `allen_gta_v2_snapshot.zip` (`SpecimenMetadata.csv` with hg38/mm10 coordinates for all 48 Hunker et al. 2025 striatal AAV enhancers and core concatemers).
- **MAGMA v1.10, Bioconductor `org.Hs.eg.db`, open GWAS & 1000G EUR TDEP-LDSC (4.04 GB, 14 files):**
  - `org.Hs.eg.db_3.12.0.tar.gz` (83.2 MB, pure-Python `tarfile` + `sqlite3` extracting `33,320` strict 1-to-1 Ensembl-to-Entrez pairs), `magma_v1.10_static.zip` (official open-access static Linux x86_64 MAGMA v1.10 binary executed in-process by `fig7bc` with zero host `gzip` or external CLI tools — therefore `fig7bc` requires Linux x86_64 alongside a CUDA GPU), `g1000_eur.zip`, `NCBI38.3.gene.loc.extendedMHCexcluded`, `NCBI37.3.gene.loc.extendedMHCexcluded`.
  - 6 open summary-statistic archives: `GCST90027158_buildGRCh38.tsv.gz` (Bellenguez 2022 AD), `PGC3_SCZ_wave3.european.autosome.public.v3.vcf.tsv.gz` (Trubetskoy 2022 SCZ EUR), `pgc-mdd2025_no23andMe_eur_v3-49-24-11.tsv.gz` (Adams 2025 MDD EUR no23andMe), `bip2024_eur_no23andMe.gz` (O'Connell 2025 BD EUR no23andMe), `eur_ptsd_pcs_v4_aug3_2021.vcf.gz` (Nievergelt 2024 PTSD EUR), and `Selection_Summary_Statistics_01OCT2025.tsv.gz` (Akbari 2026 Ancient DNA).
  - 3 Price Lab Zenodo `7768714` LDSC archives: `1000G_Phase3_baseline_v1.2_ldscores.tgz`, `1000G_Phase3_weights_hm3_no_MHC.tgz`, and `1000G_Phase3_plinkfiles.tgz`.

---

## 2. Per-Recipe Resource Summary

| Recipe | Panel | Data Size | RAM | GPU | Est. Time | Notes |
|---|---|---:|---:|:---:|---:|---|
| `fig1a` | Figure 1A | 0.56 GB | 4 GB | No | 2 min | 21 anterior-to-posterior ROIs (`GPeR`/`GPeC` split); top artwork omitted |
| `fig1b` | Figure 1B | 0.56 GB | 4 GB | No | 2 min | Dendrogram omitted; writes `composition.csv` |
| `fig1cd` | Figure 1C–D | 16.4 GB | 64 GB | Yes | 15 min | From-scratch Harmony + UMAP; published NT palette |
| `fig1e` | Figure 1E (top) | 2.0 GB | 12 GB | No | 2 min | Macaque MERSCOPE; wet-lab traces excluded |
| `fig2a` | Figure 2A | 16.4 GB | 24 GB | No | 5 min | 4 Expressolog example profiles |
| `fig2b` | Figure 2B | 16.4 GB | 24 GB | No | 5 min | Expressolog AUROC vs Tau (`ln(CPM+1) > 1.0`, `xspecies_min > 0`) |
| `fig2c` | Figure 2C | 16.4 GB | 24 GB | No | 10 min | SPN dendrogram tanglegram (all orthologs → all TFs; exact `SMYD2` placement) |
| `fig2de` | Figure 2D–E | 31.8 GB | 32 GB | Yes | 25 min | Count-based SPN `scVI` 2D projection + 30-gene violin |
| `fig2f` | Figure 2F | 0.56 GB | 4 GB | No | 2 min | Per-donor classical D2 SPN proportions |
| `fig2g` | Figure 2G | 31.8 GB | 64 GB | No | 15 min | `PyDESeq2` + pooled 5k HVG + shot-noise-corrected `CNR1` |
| `fig3a` | Figure 3A | 50.2 GB | 32 GB | No | 15 min | 44-Group homology + 57-gene dot-pie (library ratios stand in for Milo) |
| `fig3b` | Figure 3B | 50.2 GB | 32 GB | No | 15 min | 7 SPN × 14 mouse supertype heatmap |
| `fig3c` | Figure 3C | 1.0 GB | 8 GB | No | 2 min | Mouse MERFISH coronal comparison |
| `fig3d` | Figure 3D | 16.4 GB | 24 GB | No | 5 min | 13-gene OB marker 3-species pie-dot |
| `fig3e` | Figure 3E | 7.1 GB | 16 GB | No | 5 min | 4-species matched coronal OB spatial (rotated Marmoset `Plane.03`, pre-cropped outer cortex) + mouse OB inset |
| `fig4d` | Figure 4D | 39.9 GB | 16 GB | No | 18 min | 59-Group human bigWig CREsted Gini + FIMO `p<1e-4` + UCSC 447-way Cactus branch-coverage conservation proxy |
| `fig4e` | Figure 4E | 96.1 GB | 34 GB | No | 23 min | All 169 primate bigWigs + 5 marmoset peak-call fallback Groups (56/61) + pure-Python chain liftover + 61×61/9×9 Jaccard |
| `fig4f` | Figure 4F | 0.56 GB | 4 GB | No | 1 min | Shuffled/oriented Human ATAC SPN Harmony UMAP + published-order Jaccard tree |
| `fig4g` | Figure 4G | 55.4 GB | 30 GB | No | 29 min | HAQER × 60-Group cCREs + continuous Gini + 447-way Alignment + `calc_abc` + `PyDESeq2` Near hDEG |
| `fig5b` | Figure 5B | 39.4 GB | 28 GB | Yes | 8 min | Continuous 59-Group bigWig top-100 cCREs → `DeepHumanBG` 512-d latent UMAP + 5 IG tracks |
| `fig5c` | Figure 5C | 55.8 GB | 32 GB | Yes | 85 min | De-novo CREsted TF-MoDISco (29,500 peaks, 59 Groups) + `memelite.tomtom` × scaled human TF expression |
| `fig5d` | Figure 5D | 2.4 GB | 16 GB | Yes | 5 min | 48 Hunker AAV enhancer predictions |
| `fig5e` | Figure 5E | 91.4 GB | 8 GB | Yes | 25 min | 447-mammal Cactus `chr6.maf.gz` + `mm10 phyloP60wayPlacental` + 19-clade `AiE0779m` IG tracks |
| `fig6a` | Figure 6A | 16.4 GB | 24 GB | No | 5 min | 28-gene `STR D2 SMYD2-HTR7 SPN` dot plot |
| `fig6b` | Figure 6B | 17.4 GB | 16 GB | No | 5 min | Complete 7-modality `SMYD2` human epigenome browser (ATAC, mCG, mCH, H3K27ac, H3K27me3, ABC, `.Q.cool` Hi-C/loops) |
| `fig6c` | Figure 6C | 2.5 GB | 8 GB | Yes | 3 min | Macaque `AiE3022q` (`rheMac10`) `DeepHumanBG` 25-step IG tracks across 4 SPN Groups |
| `fig6d` | Figure 6D (right) | 2.0 GB | 12 GB | No | 3 min | Macaque striosome enrichment z-scores |
| `fig6f` | Figure 6F (Mac.) | 0.72 MB | 2 GB | No | 1 min | Macaque Patch-seq rheobase & 3 dB cutoff (mouse `DANDI:001971` has 0 uploaded files) |
| `fig7bc` | Figure 7B–C | 21.7 GB | 48 GB | Yes (Linux x86_64) | 45 min | Stacked 6-trait MAGMA v1.10 (static Linux x86_64 binary, `org.Hs.eg.db` v3.12) + 453-cluster TDEP-LDSC + 8-SNP `DeepHumanBG` |
| `fig7d` | Figure 7D | 0.85 GB | 4 GB | No | 3 min | `CACNA1I` ATAC track (`pyBigWig`) |
| `fig7e` | Figure 7E | 1.6 GB | 16 GB | Yes | 5 min | `rs1883123` `ATGCTAAT` motif IG disruption |

---

## 3. Documented Discrepancies (`required = false` Targets & Release Notes)

1. **Atlas & SPN rounding (`fig1b`, `fig2f`):** Total released nuclei = 1,896,133 (~1.9M vs "1.8 million" in text). `STR D2 SMYD2-HTR7 SPN` is 3.49% of classical D2 SPNs (truncated to "3.4%") and 1.59%–1.60% of all SPNs pooled (vs "1%" in text, which the marmoset donor mean of 1.03% possibly explains).
2. **Figure 2B exact filter & quadrant counts (`fig2b`):** Table S8 has 16,620 orthologs (`Cross-Species-log2.h5ad` has 16,630), while the published plot shows 11,432 genes (`941 / 2,719 / 834 / 6,938`) due to an unstated `xspecies_min > 0` filter and `mean > 1.0` applied on natural-log `ln(CPM+1) = log2(CPM+1) * ln(2)`. Applying that exact unit conversion recovers `941/941` conserved markers, `114/114` conserved TFs, and all four quadrants within `0.0%–3.1%`.
3. **Figure 2D–E embedding method (`fig2de`):** The Figure 2D caption says UMAP while main text p.7 and Fig S10D describe a Cytosplore refined HSNE projection; `fig2de` trains count-based cross-species `scVI` directly on raw UMIs (`841,005` SPN nuclei) and cleanly separates all three SPN subclasses (`99.4%` 2D kNN purity) plus the 1.6% `STR D2 SMYD2-HTR7 SPN` island.
4. **Figure 2G DEG thresholds, HVG pooling & `memento` (`fig2g`):** Text/Figure 2G report 656 D1–D2 and 459 Striosome–Matrix DEGs (legend cites `LFC > 1.5`), STAR Methods specifies `|log2FC| > 1`, and Table S10 lists 495 D1–D2 and 738 Striosome–Matrix genes. The Dorsal–Ventral sign requires the Methods pooled-across-species 5,000-HVG baseline (STAR Methods p.29) and flips under per-species HVG rankings; computing per-dorsal-Group `memento`-style shot-noise-corrected `CNR1` correlation on raw UMIs reproduces Dorsal–Ventral significantly below HVG (`-0.092` vs `+0.052`, Bonferroni Dunn `p = 1.0e-19`) and Striosome–Matrix (`+0.360`) / D1–D2 (`+0.225`) significantly above HVG, whereas naive single-cell Pearson correlation reverses Dorsal–Ventral above HVG (`+0.246`).
5. **Figure 3A sampling stand-in & Figure 3B secondary homolog rank (`fig3a`, `fig3b`):** In `fig3a`, library-level sampling ratios are a stand-in for Milo and inflate magnitudes for regionally restricted or split-match Groups. In the paper's scVI cross-species latent space (`fig3b`), `STR D2 SMYD2-HTR7 SPN` pairs with two mouse D2 supertypes (primary broad + secondary ventral); in z-scored ortholog correlation without scVI, the primary homolog remains #1 while canonical D2 supertypes can score slightly ahead of the secondary ventral supertype.
6. **Figure 4D/4E/4G/5E open 447-way conservation & marmoset coverage (`fig4d`, `fig4e`, `fig4g`, `fig5e`):** In `fig4d`, 59-Group human bigWig CREsted Gini with exact FIMO `p < 1e-4` reproduces Table S15 motif specificity at Pearson `r = 0.992` (`POU3F1 = 0.4656`, `OTX2 = 0.4205`, `CTCF = 0.4008`, `ZNF135 = 0.4136`, `TCFL5 = 0.3564`, `HINFP = 0.3448`), while the x-axis plots UCSC `cactus447waySummary.bb` + `hg38.447way.nh.txt` extant-genome syntenic branch coverage (`0.647–0.717`, labeled `"Conservation proxy (447-way Cactus branch coverage)"`, correlating at `r = 0.91` with Table S15's unbundled 1.1 TB HAL ancestral HALPER `evo_distance` `0.217–0.417`). In `fig4e`, Allen S3 `marmoset/bigwigs/` covers 51 of the 56 marmoset ATAC Groups (omitting `STRd D1 Matrix SPN`, `STRd D2 Striosome SPN`, `STR FS PTHLH-PVALB GABA`, `ImOligo`, and `Oligo OPALIN`), so those 5 rows are filled via binary peak calls from `atac_marmoset_Group_by_peaks.bed` (56/61 Table S1 marmoset Groups), leaving only the 5 genuinely absent Groups (`AMY-SLEA-BNST D1 GABA`, `ImAstro`, `Monocyte`, `B cell`, `T cell`) grey. In `fig4g`, open-data `calc_abc.py` exports `n_conserved_haqers_table_s16 = 111` (111/113 Table S16 HAQERs) and donor-pseudobulk `PyDESeq2` recovers 47/49 Table S16 hDEG HAQERs at 100% precision including `CHL1` and `DPP10`. In `fig5e`, streaming UCSC's static `chr6.maf.gz` (88.8 GB vs 1.48 TB whole-genome `.bb`) across all 447 mammals and 19 strictly monophyletic clades reproduces Table S17 predictions at `r = 0.880` (`rho = 0.818`) alongside exact `mm10 phyloP60wayPlacental` (`[-2.775, +3.296]`).
7. **Figure 5C CREsted 1.11 compatibility (`fig5c`):** End-to-end de-novo TF-MoDISco (`n_leiden = 10`, agglomerative `process_patterns` at `sim_threshold = 6.0`, `memelite.tomtom` top-5 hits at BH `q < 0.05`) recovers 226 merged patterns and 145 TF-pattern columns across all 59 human Groups. Because CREsted 1.11 evaluates `min_tf_gex` prior to `normalize_gex`, expression is peak-normalized to `[0, 1]` before passing `min_tf_gex = 0.95` so lowly expressed specific TFs (e.g., `NKX2-8`) pass the paper's peak-firing gate cleanly.
8. **Figure 7B–C MAGMA, 453-cluster TDEP-LDSC, and 8-SNP checkpoint differences (`fig7bc`):**
   - *MAGMA + `org.Hs.eg.db` v3.12.0:* Extracting `33,320` strict 1-to-1 Ensembl-to-Entrez pairs from Bioconductor `org.Hs.eg.db_3.12.0.tar.gz` paired with `log1p(raw UMI)` from `HMBA-10xMultiome-BG-Human-raw.h5ad` matches Table S19 across all 6 traits (`r = 0.962–0.991` on $-\log_{10} P$), recovering AD (`14` Microglia vs `13` published, `5/5` BAM, `2/2` ImAstro, `1/1` ImOligo, `1/1` T cell, `0` neuronal FPs) and Ancient DNA (`16` Microglia vs `15` published, `5/5` BAM, `2/2` ImOligo, `1/1` Endo, `0` neuronal FPs).
   - *453-cluster TDEP-LDSC (`baseline_v1.2`) & open GWAS cohorts:* Public PGC 2025 `no23andMe` MDD (`N = 2.00M`) and BD (`N = 0.84M`) cohorts recover `7/7` (100%) published MDD Groups and `8/8` (100%) published BD Groups at MAGMA $P < 10^{-4} \cap$ LDSC BH FDR $< 0.05$. SCZ recovers `11/15` published neuronal Groups (`0` false positives; 4 small 1–3 cluster Groups sit marginally above threshold). PTSD recovers `GPe MEIS2-SOX6 GABA` plus 6 extra neuronal Groups under `baseline_v1.2` (likely reflecting differences from the unpublished author PTSD LDSC conditioning model; no dots are hand-filtered).
   - *Figure 7C sign inversion & checkpoint:* Author code computes `original_pred - mutated_pred` (`Ref - Alt`) while labeling `Alt - Ref`, and Table S20 used unbundled pretrain checkpoint `99.keras` (`+45.31` for `rs1883123` in `GPe MEIS2-SOX6 GABA`) rather than public `finetune_epoch_12.keras` (`+29.54` `Ref - Alt`, `-29.54` `Alt - Ref`; borderline `rs700670` also flips sign between checkpoints). Both sign conventions are exported in `fig7bc` CSVs.

---

## 4. Excluded Panels & Remaining Omissions

- **Pure conceptual schematics:** Figure 1A top artwork (3D brain/FACS), Figure 4A (Cactus workflow), Figure 5A (CREsted CNN architecture), Figure 7A (GWAS workflow).
- **Unbundled 1.1 TB whole-genome Zoonomia Cactus HAL:** Figures 4B and 4C.
- **Companion wet-lab microscopy, morphologies, traces & unreleased mouse Patch-seq:** Figure 1E bottom, Figure 6D left (DAPI microscopy), Figure 6E (morphologies and voltage traces), and mouse columns of Figure 6F (`Budzillo et al. 2026` / `DANDI:001971` has `0` uploaded files).
- **Restricted 23andMe GWAS meta-analyses:** `fig7bc` uses open PGC 2025 `no23andMe` summary statistics for MDD and BD (preserving `7/7` MDD and `8/8` BD published Figure 7B Groups).
