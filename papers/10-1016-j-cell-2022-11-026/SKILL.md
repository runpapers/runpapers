---
name: runpapers-10-1016-j-cell-2022-11-026
description: Reproduce Figures 1 to 3 and 5 to 7 and answer new biological questions using the human stem-cell transcription factor (TF) differentiation atlas of Joung, Ma, Tay et al. (Cell 2023, DOI 10.1016/j.cell.2022.11.026, PMID 36608654). Use when the user asks about human embryonic stem cell (hESC) directed differentiation across 3,548 TF splice isoforms (MORF library), 100-program NMF functional TF clustering, Cao et al. fetal cell-type reference mapping, targeted 90-TF induced neural progenitor (iNP) screens, RFX4 ChIP-seq promoter regulation of NR2F1/NR2F2, joint SHARE-seq ATAC+RNA gene regulatory networks, or combinatorial double and triple TF prediction.
---

# A transcription factor atlas of directed differentiation

## What this paper did and found
Joung, Ma, Tay et al. (*Cell* **186**(1), 209–229.e26, 2023; DOI `10.1016/j.cell.2022.11.026`, PMID `36608654`, PMCID `PMC10344468`; 2024 erratum DOI `10.1016/j.cell.2024.04.038` corrected only PCR primer sequences in Table S7) built an open reading frame library of **3,548 human transcription factor (TF) splice isoforms** (the MORF library) and overexpressed it in H1 human embryonic stem cells (hESCs) for 7 days, profiling **1,145,823 cells** by SHARE-seq single-cell RNA-seq (subsampled to **671,453 cells** across **3,266 TF isoforms**). Diffusion pseudotime analysis identified **28,825 differentiated cells** (Louvain clusters 6–8) expressing differentiation markers (`FBN2`, `TTN`) with depleted pluripotency markers (`LIN28A`, `POU5F1`) and **694 TF isoforms** (across **496 TF genes**, including **320 multi-isoform genes**) that significantly altered differentiation status relative to GFP and mCherry controls, often with discordant effects across splice isoforms of the same TF such as `EOMES` (Figure 1). Decomposing single-cell expression into **100 NMF gene programs** (50 enriched, 50 depleted) clustered the 3,266 TF isoforms into co-functional modules spanning functionally equivalent regulators (`ESRRB`/`NANOG`, `PAX2`/`PAX5`), cross-family pairs (`DMRTA2`/`TBXT`), paralog families (LIM homeodomains, posterior HOX factors, nuclear receptors), and uncharacterized factors (`HDX` with `CDX1`/`CDX2`, `KLF17` with `KLF1/2/4/5`; Figure 2).

Subclustering the 28,825 differentiated cells into **25 Louvain clusters** and mapping them onto the Cao et al. 2020 human fetal cell atlas (`GSE156793`) nominated candidate TF drivers across all three germ layers plus extraembryonic trophoblast (`FLI1` for vascular endothelial, `HNF4A` for intestinal epithelial, `GLIS1`/`EOMES` for stromal, `TBXT`/`MSGN1`/`BHLHA9` for smooth muscle; Figure 3; wet-lab qPCR and immunostaining validations in Figure 4 are non-reproducible due to un-deposited raw assays). Focusing on neural induction, five orthogonal targeted 90-TF screens (2-gene and 10-gene Flow-FISH, `SLC1A3`/`VIM` knock-in reporters, scRNA-seq, and arrayed qPCR) converged on nine top induced neural progenitor (iNP) regulators (`RFX4`, `NFIB`, `NFIC`, `OTX1`, `EOMES`, `LHX2`, `PAX6`, `FOS`, `ASCL1`); combining `RFX4` with dual SMAD inhibition (`RFX4-DS`) generated more uniform iNPs than dual SMAD (`DS`) or embryoid body (`EB`) protocols (`42,780` cells), spontaneously differentiated into cortical neurons (`CN 1–10`), radial glia (`RG P`, `RG 1–5`), and `2%–6%` meningeal cells (`26,111` cells at 4 and 8 weeks), and directly bound and induced `NR2F1` and `NR2F2` promoters by ChIP-seq and bulk RNA-seq (Figure 5). Joint SHARE-seq chromatin accessibility and RNA profiling of **69,085 cells** across **198 TF ORFs** (days 4 and 7) resolved **27 SLM subclusters** and directed gene regulatory networks (`GRN 1–9`) showing asymmetric downstream-in-upstream DEG overlap and positive feedback loops (`KLF5`, `FIGLA`, `MSGN1`, `ATOH7`; Figure 6). Finally, combinatorial overexpression of 10 TFs (`167,947` cells across 57 single, double, and triple conditions) showed that averaging single-TF profiles accurately predicts double (`81.8%` top-1) and triple (`66.7%` top-1, `100%` top-2%) transcriptional states, enabling genome-wide prediction of combinatorial TF cocktails against single-cell fetal reference signatures (`CelliD` MCA + HGT; Figure 7).

This pack reproduces all **41 computationally reproducible main-figure panels** across **Figures 1, 2, 3, 5, 6, and 7** in **28 pure-Python PEP 723 recipes** (`9` desktop-eligible recipes + `19` cluster-scale recipes); all **21 schematic and wet-lab panels** (including wholly wet-lab Figure 4A–K) are cataloged in `figures.toml`.

## Data
All 24 open data files live flat inside `$RP_DATA_DIR` (`~44.9 GB` combined across desktop and cluster files; each recipe fetches only the files it declares).

### Subsampled & differentiated TF Atlas AnnData (NCBI GEO `GSE217460`)
- **`GSE217460_210322_TFAtlas_subsample.h5ad.gz`** (`tfatlas-subsample-h5ad`, `12.33 GB` compressed -> `111.52 GB` uncompressed): `671,453` cells × `3,517` scaled HVGs in `X` and `37,528` log1p-normalized genes in `raw/X` (both dense `float32`). Precomputed slots: `obsm['X_umap']`, `obsm['NMF']` (`671,453 × 100`: columns `0..49` enriched, `50..99` depleted; published program IDs are direct 0-based column indices), `obsm['X_diffmap']`, `obsm['X_pca_harmony']`, `obs['TF']` (`3,266` ORFs formatted `TFORFxxxx-GENE`), `obs['louvain']` (`'0'..'8'`; `uns['louvain_colors']` stores the exact Figure 1B hex palette), `obs['dpt_pseudotime']`, `obs['v_pseudotime']`.
- **`GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz`** (`tfatlas-subsample-raw-h5ad`, `2.81 GB` compressed -> `100.87 GB` uncompressed): Same `671,453` cells × `37,528` genes as dense `float32` raw integer UMI counts, plus `obs['batch']`, `obs['louvain']`, `obs['dpt_pseudotime']`, `obs['m3_pseudotime']`, and `obs['temp']` (`'ctrl'` pools `TFORF3549-GFP` + `TFORF3550-mCherry`, `2,000` cells).
- **`GSE217460_210322_TFAtlas_differentiated.h5ad.gz`** (`tfatlas-diff-h5ad`, `665 MB` compressed -> `4.94 GB` uncompressed): `28,825` differentiated cells (clusters 6–8) × `4,806` scaled HVGs in `X` and `37,528` genes in `raw/X`, across `25` Louvain subclusters (`'0'..'17'`, hyphenated subclusters `'7-0'..'12-1'`, exact Figure 3A palette in `uns['louvain_colors']`) and `2,535` TF ORFs. No precomputed Cao et al. cell-type column is stored in `.obs`.

### Targeted iNP screens, neural differentiation, bulk RNA-seq & RFX4 ChIP-seq (GEO `GSE216481` / ENA `PRJNA893678`)
- **`GSE218506_180509_FlowFISH_counts.csv.gz`** (`gse218506-flowfish-counts-csv`, `4.8 KB`), **`GSE218562_171022_reporter_SLC1A3_counts.csv.gz`** (`gse218562-reporter-slc1a3-csv`, `2.4 KB`), and **`GSE218562_171022_reporter_VIM_counts.csv.gz`** (`gse218562-reporter-vim-csv`, `2.7 KB`): 90-barcode High/Low sorted replicate counts (`S1..S3`). Note `VIM` labels the 24-nt barcode column `'Gene ID'`.
- **`GSE216595_180124_perturb.h5ad.gz`** (`perturb-90tf-h5ad`, `1.54 GB`): `60,997` cells × `5,047` HVGs across `87` detected TF isoforms (`FANCD2`, `NOTCH1`, `NOTCH2` absent as in Table S1B); `means` in `[0.0125, 3.0]` and `dispersions_norm >= 0.5` yield the exact `1,121` HVGs.
- **`GSE216463_200209_TFv2d6.h5ad.gz`** (`tfv2d6-h5ad`, `586 MB`): Legacy AnnData v0.6 (`42,780` cells × `2,305` scaled HVGs; sparse `raw/X` `24,041` genes). Batches: `RFX4-DS` = `'0'` (`7,556`, S1) + `'3'` (`7,655`, S2); `EB` = `'1'` (`8,044`, S1) + `'4'` (`3,104`, S2); `DS` = `'2'` (`8,790`, S1) + `'5'` (`7,631`, S2). Clusters: `'1','2','6','8','7','5','4','3','0','9','12'` = `NP 1..11`, `'11'` = `CN` (`1,303` cells, excluded in `fig5gh`), `'10'` = `CNC` (`2,341`).
- **`GSE216457_191108_TFv2d56.h5ad.gz`** (`tfv2d56-h5ad`, `231 MB`): Legacy AnnData v0.6 (`26,111` cells, `17` clusters, `raw/X` `21,978` log1p genes). Batches `'0','1'` = 4-week S1/S2 (`9,910`/`9,750`); `'2','3'` = 8-week S1/S2 (`3,531`/`2,920`). Clusters: `RG P` = `'13'`, `RG 1..5` = `'2','7','12','8','16'`, `CN 1..10` = `'0','1','3','4','5','6','10','11','14','15'`, `MNG` = `'9'`.
- **`GSE216479_TF_RSEM_TPM.csv.gz`** (`gse216479-tf-rsem-tpm-csv`, `2.21 MB`): Bulk RNA-seq TPM across `38,476` genes × `44` samples (Days 7 and 12; `GFP_mTeSR_D7_S1/S2` is the `0.00`-TPM baseline in Figure 5M).
- **`SRR22028062_1.fastq.gz`** (`ena-srr22028062-rfx4-chip-r1`, `2.94 GB`, `111.3M` 35-bp reads), **`SRR22028061_1.fastq.gz`** (`ena-srr22028061-rfx4-input-r1`, `387 MB`, `14.2M` reads), **`chr5.fa.gz`** (`ucsc-hg38-chr5-fa`, `58.8 MB`), **`chr15.fa.gz`** (`ucsc-hg38-chr15-fa`, `27.2 MB`), and **`GSE216477_ChIP_RFX4_peaks.bed.gz`** (`gse216477-chip-rfx4-peaks-bed`, `319 KB`, `21,157` hg38 MACS2 peaks): RFX4 ChIP-seq reads carry an `'N'` at cycle 6 (`29 bp` clean suffix), requiring shorter seeds (`13-mer` prefilter + `mappy k=13, w=5`).

### Joint SHARE-seq GRNs, Combinatorial Screen, Fetal Reference & Annotations
- **`GSE217215_201218_ATAC_subsample.rds.gz`** (`shareseq-atac-subsample-rds`, `4.15 GB` double-gzipped -> `11.93 GB` uncompressed XDR `.rds`): Seurat/Signac v4 object with `69,085` cells (`41,040` Day 4, `28,045` Day 7; `198` TF ORFs; `27` SLM subclusters `'0'`, `'1_0'..'12'`), `RNA` (`36,844 × 69,085`), `ATAC` (`865,996 × 69,085` counts and Signac TF-IDF `data`), `chromvar` (`633 × 69,085` JASPAR motif z-scores), and column-major (`order="F"`) `wnn.umap`. Parse in pure Python via nested `gzip.GzipFile` + `rdata.parser.parse_file(..., expand_altrep=True)` (`_shareseq_rds.py`; `rds2py` fails on R `wrap_real` ALTREP vectors).
- **`GSE217066_210715_combinatorial.h5ad.gz`** (`combinatorial-h5ad`, `5.83 GB` compressed -> `30.95 GB` uncompressed): `167,947` cells × `8,506` HVGs across `57` conditions (`10` single-TF controls paired with `TFORF3549-GFP`, `44` doubles, `3` triples; `9` batches) with `obsm['X_pca_harmony']` (50 PCs).
- **Cao et al. 2020 Human Fetal Cell Atlas (NCBI GEO `GSE156793`):** `GSE156793_S2_Metadata_genes.txt.gz` (`cao2020-s2-metadata-genes`, `578 KB`), `GSE156793_S6_gene_expression_celltype.txt.gz` (`cao2020-s6-expr-celltype`, `34.7 MB`; both comma-separated despite `.txt.gz`), `GSE156793_S8_DE_gene_cells.csv.gz` (`cao2020-s8-de-genes`, `13.9 MB`; strip UTF-8 BOM and single-quoted symbols), and single-cell `GSE156793_S3_gene_count.loom.gz` (`cao2020-s3-gene-count-loom`, `13.01 GB` compressed -> `21.39 GB`, `63,561` genes × `4,062,980` cells across `77` `Main_cluster_name` cell types, HDF5 chunks `64 × 64`).
- **Supplemental Table S1 & Offline GO Databases:** `1-s2.0-S0092867422014702-mmc2.xlsx` (`mmc2-table-s1-xlsx`, `3.12 MB`; strip trailing spaces in `Name`/`TFORF ID`; used only for `Table S1A` isoform name mapping in `fig3cd` and `Table S1B` barcode lookup plus un-deposited `Arrayed Rank` in `fig5b`), plus Bioconductor 3.20 `GO.db_3.20.0.tar.gz` (`bioc-go-db`, `26.3 MB`) and `org.Hs.eg.db_3.20.0.tar.gz` (`bioc-org-hs-eg-db`, `98.2 MB`) queried offline via stdlib `sqlite3`.

## Recipes
Run any recipe with `rp run 10.1016/j.cell.2022.11.026 <recipe_id>`. All 28 recipes are MIT-licensed pure-Python PEP 723 scripts requiring zero GPUs and zero external R/CLI binaries. Nine recipes (`fig3ab`, `fig5b`, `fig5de`, `fig5f`, `fig5gh`, `fig5i`, `fig5j`, `fig5k`, `fig5m`) run locally in `<= 4 GB` RAM (`<= 1 min` each); nineteen cluster recipes (`memory_gb >= 16`) decompress `12–112 GB` archives or process `111M` ChIP-seq reads on a compute node.

| Recipe | Panel | Where | Needs (RAM / min) | Summary |
|---|---|---|---|---|
| `fig1bcd` | Figure 1B-D | HPC | 16 GB / 5 min | 671,453-cell TF Atlas UMAPs: 9 Louvain clusters, `FBN2`/`TTN`/`LIN28A`/`POU5F1` expression, diffusion pseudotime. |
| `fig1e` | Figure 1E | HPC | 16 GB / 5 min | Chunked OLS regression vs `dpt_pseudotime`; smoothened heatmap of top 1,000 up/down genes. |
| `fig1fg` | Figure 1F-G | HPC | 16 GB / 5 min | Offline SQLite Bioconductor 3.20 GO:BP enrichment of top 100 up/down pseudotime genes (broken x-axis in 1G). |
| `fig1h` | Figure 1H | HPC | 16 GB / 4 min | Legacy one-sided Wilcoxon pseudotime heatmap across 320 multi-isoform TF genes (`694` sig isoforms, `496` genes). |
| `fig2a` | Figure 2A | HPC | 16 GB / 4 min | Ward `1 - r` clustering on z-scored 100-program NMF means across 3,266 TF ORFs with B/C boxes and annotation legend. |
| `fig2bc` | Figure 2B-C | HPC | 16 GB / 4 min | Zoomed developmental (8 programs) and nuclear-receptor/PAX/KLF/FOXP (7 programs) modules with offline GO:BP enrichment. |
| `fig2d` | Figure 2D | HPC | 16 GB / 4 min | 671,453-cell UMAP strip for NMF programs `5, 29, 23, 9, 27, 4` (`3.3x–10.8x` enrichment in clusters 6–8). |
| `fig3ab` | Figure 3A-B | Desktop | 4 GB / 1 min | 28,825 differentiated cells: 25 Louvain clusters and kNN-smoothed Cao et al. fetal specificity mapping (`score > 0.3`). |
| `fig3cd` | Figure 3C-D | HPC | 32 GB / 5 min | Normalized TF ORF enrichment across differentiated clusters (`AMI = 0.4364`) and nominated fetal cell types. |
| `fig5b` | Figure 5B | Desktop | 2 GB / 1 min | 90-TF iNP 5-screen rank comparison (4 pooled screens computed from GEO + `Arrayed Rank` from Table S1B; `9/9` top average). |
| `fig5de` | Figure 5D-E | Desktop | 2 GB / 1 min | 42,780-cell iNP protocol comparison UMAPs by Louvain cluster (`NP 1–11`, `CN`, `CNC`) and replicate (`RFX4-DS`, `EB`, `DS`). |
| `fig5f` | Figure 5F | Desktop | 2 GB / 1 min | Discrete cluster composition heatmap across the six iNP protocol replicates. |
| `fig5gh` | Figure 5G-H | Desktop | 4 GB / 1 min | Intra-batch and inter-batch Euclidean distance boxplots across 2,305 HVGs (`41,477` non-CN cells). |
| `fig5i` | Figure 5I | Desktop | 2 GB / 1 min | 26,111-cell Louvain cluster UMAP of spontaneously differentiated RFX4-DS-iNPs (`RG P`, `RG 1–5`, `CN 1–10`, `MNG`). |
| `fig5j` | Figure 5J | Desktop | 2 GB / 1 min | 17×17 marker gene dotplot across spontaneously differentiated RFX4-DS-iNP clusters. |
| `fig5k` | Figure 5K | Desktop | 2 GB / 1 min | 4-week and 8-week cell-type proportion stacked bars (`2.0%–6.3%` meningeal cells). |
| `fig5l` | Figure 5L | HPC | 16 GB / 5 min | Pure-Python `13-mer` prefilter + `mappy` (`k=13, w=5`) ChIP-seq tracks at `NR2F1` and `NR2F2` promoters (`111.3M` reads). |
| `fig5m` | Figure 5M | Desktop | 1 GB / 1 min | Bulk RNA-seq `NR2F1` and `NR2F2` expression at Day 7 (`RFX4` vs `GFP_mTeSR_D7`, exact `NR2F2` FC `30.215`). |
| `fig6a` | Figure 6A | HPC | 48 GB / 2 min | Pure-Python `rdata` WNN UMAP of 69,085 joint SHARE-seq ATAC+RNA cells across 27 SLM clusters. |
| `fig6b` | Figure 6B | HPC | 48 GB / 2 min | 27×45 joint SHARE-seq marker dotplot (RNA CP10K expression + Signac TF-IDF `ATAC@data` fold changes). |
| `fig6c` | Figure 6C | HPC | 48 GB / 2 min | Joint SHARE-seq GRN heatmaps pairing upstream TF ORFs (`n >= 20`) and downstream RNA+chromVAR AUC TFs (`9` GRN blocks). |
| `fig6d` | Figure 6D | HPC | 48 GB / 2 min | Directed GRN subgraphs (`GRN 8`, `GRN 3`, `GRN 6`) colored by Signac TF-IDF promoter chromatin fold change vs cluster 0. |
| `fig6f` | Figure 6F | HPC | 16 GB / 4 min | Asymmetric upstream-vs-downstream TF DEG overlap heatmaps using batch-matched cluster-0 baselines. |
| `fig7a` | Figure 7A | HPC | 16 GB / 2 min | Harmony-PCA UMAP pie plot of 57 single, double, and triple TF combinations (`167,947` cells). |
| `fig7bc` | Figure 7B-C | HPC | 16 GB / 6 min | Double and triple TF prediction accuracy curves (average, nonnegative linear, kernel ridge, random forest, baseline). |
| `fig7d` | Figure 7D | HPC | 32 GB / 6 min | Known double TF combination percentile rank ranges from `CelliD::RunMCA` + `RunCellHGT` on Cao S3 Loom (`365` clusters). |
| `fig7efghi` | Figure 7E-I | HPC | 32 GB / 6 min | Top predicted double TF combinations for hepatoblasts, bronchiolar, vascular endothelial, metanephric, and trophoblast giant. |
| `fig7j` | Figure 7J | HPC | 32 GB / 6 min | Known triple TF combination percentile rank ranges from `CelliD::RunMCA` + `RunCellHGT` on Cao S3 Loom (`151` clusters). |

## Guardrails
- **Never decompress large dense HDF5/RDS/Loom files into RAM-backed `/tmp`:** The authors stored scRNA-seq matrices as dense `float32`, so gzipped files expand 10–45× (`TFAtlas_subsample`: `111.5 GB`; `TFAtlas_subsample_raw`: `100.9 GB`; `combinatorial`: `31.0 GB`; `Cao S3 Loom`: `21.4 GB`; `ATAC_subsample.rds`: `11.9 GB`; `TFAtlas_differentiated`: `4.9 GB`). Always decompress into a disk-backed temporary directory inside `$RP_OUT_DIR` (or scratch), read only needed columns/slices via `h5py` or `anndata.read_h5ad(..., backed="r")`, and unlink before exit.
- **Watch batch confounding, symbol aliases, and plotting order:**
  - In `GSE217460_210322_TFAtlas_subsample_raw.h5ad.gz`, `obs['batch']` places 100% of `GFP`/`mCherry` controls in batch `'1'` whereas most downstream TFs in Figure 6F sit in batch `'0'`. Always compare against a batch-matched cluster-0 undifferentiated baseline when computing TF DEGs across batches.
  - Brachyury (`TBXT`) is encoded under its older HGNC symbol `T` (`TFORF2743-T`, `TFORF2744-T` in `obs['TF']`, and `T` in `GSE217215` `RNA`). `NKX2.5`/`NKX3.1` are hyphenated (`NKX2-5`/`NKX3-1`). `Table S1A/C/D` contain trailing whitespace in `Name`/`TFORF ID`.
  - On `671,453`-cell UMAP overlays (`fig1bcd`, `fig2d`), plot points in random shuffled order (Scanpy `sort_order=False`) rather than ascending `argsort`.
  - In `GSE217215`, use Signac's precomputed TF-IDF `ATAC@data` (not raw peak counts divided by `nCount_ATAC`, which damps fold changes because differentiated clusters carry ~2.4× higher `nCount_ATAC`).
  - In `GSE156793_S3_gene_count.loom.gz`, retain `CelliD::RunMCA`'s default `features = NULL` (`nnz >= 3`); filtering to `protein_coding` removes non-coding genes from the 200-gene MCA signature and inflates HVG signature sizes 2–3× above Table S6B.
  - Note the published Figure 7 caption swap (p. 223): rendered panel **7G** displays vascular endothelial cells and rendered panel **7H** displays metanephric cells.
- **Known discrepancies transparently documented in `targets.toml` (`required = false`):**
  - *Figure 1F–G GO enrichment (`fig1fg`):* Offline Bioconductor 3.20 `GO.db` + `org.Hs.eg.db` yields `-log10 P = 8.10` (`axonogenesis`, published `~7.2`) and `79.29` (`cytoplasmic translation`, published `~98.0`) due to GO annotation release drift since 2022 g:Profiler while preserving every pathway ranking.
  - *Figure 3B clusters 0–6 squamous relabeling (`fig3ab`):* Published Figure 3B relabeled early-differentiating clusters `0–6` as `KLF/GRHL squamous epithelial` post hoc (labels absent from Cao `Main_cluster_name`). Benchmarking nine single-cell Cao Loom pipelines including native R Seurat `FindTransferAnchors` (`pcaproject` and `CCA`) mapped only `3–188` of `28,825` cells to Cao `Squamous epithelial cells` (`0.055%` of the atlas; terminal `KRT13/SPRR3` markers sit below Day-7 SHARE-seq detection per Figure S3M) and never recovered clusters `0–6`, whereas `fig3ab` cleanly recovers all 7 cross-method consensus lineages plus stromal cells.
  - *Figure 5G–H Euclidean medians (`fig5gh`):* Exact `pdist`/`cdist` on all `2,305` HVGs in `GSE216463` matches published `p95` whiskers within `0.2–0.7` units and exact ordering (`RFX4-DS < DS < EB`, `EB inter > intra`), with medians uniformly ~3% (`1.8–2.3` units) above the published plot lines.
  - *Figure 5M bar heights (`fig5m`):* Deposited `GSE216479_TF_RSEM_TPM` gives mean `log2(TPM+1)` of `2.533` (`NR2F1`) and `4.914` (`NR2F2`) — `0.17` units below Figure 5M bars while matching Table S5A's `NR2F2` fold change (`30.215`) identically.
  - *Figure 6A subsampled ATAC UMI (`fig6a`) & Figure 6C feedback count (`fig6c`):* Subsampled `69,085`-cell RDS averages `3,568.4` ATAC UMIs/cell (vs `3,317` across all `156,450` cells) and yields `25` global positive-feedback TFs (`23` displayed across GRN 1–9 vs `18` reported, recovering all four named examples `KLF5`, `FIGLA`, `MSGN1`, `ATOH7`).
  - *Figure 7D/E–I/J stratified single-cell MCA boundaries (`fig7d`, `fig7efghi`, `fig7j`):* Stratified Cao S3 Loom `CelliD::RunMCA` (`<= 400` cells/cell type) passes `SOX9-NFIB/NFIA` (`93.5%`), `ASCL1-NR4A2-LMX1A` (`95.6%`), `ESRRG-MESP1-GATA4` (`88.6%`), `Trophoblast giant` (`4.80`), and all five lineage TF sets; few-cell TF clusters (`4`-cell `DLX2` in `ASCL1-DLX2`, `6`-cell `HNF1A` in `HNF1A-FOXA2` and `HNF4A-HNF1A-FOXA1`) and two panel max-score heights (`Hepatoblasts`, `Metanephric`) sit on 1–2 gene hypergeometric boundaries.

## Answering new questions
### Well-supported analyses
- Isoform-resolved differentiation phenotypes, NMF gene-program loadings, and pairwise co-functional TF similarity across all `3,266` MORF isoforms (`GSE217460`).
- Differentiated cell-type enrichment and lineage marker expression across `28,825` differentiated cells and `25` clusters (`GSE217460_210322_TFAtlas_differentiated.h5ad.gz`).
- Protocol consistency, spontaneous cortical neuron / radial glia / meningeal maturation, bulk RNA-seq DEGs, and RFX4 ChIP-seq promoter binding (`GSE216463`, `GSE216457`, `GSE216479`, `GSE216477`, ENA `SRR22028061/62`).
- Joint ATAC+RNA TF-to-motif gene regulatory networks (`GSE217215`) and double/triple combinatorial TF transcriptomic additivity (`GSE217066`).

### Analyses these data cannot support
- Raw wet-lab qPCR replicate curves, microscopy immunostaining intensity distributions, or EdU flow cytometry counts (Figures 4A–K, 5C, 5N–Q, 7K–L; raw measurements not deposited).
- Multi-donor human genetic variation or inter-individual biological variance (the primary TF Atlas screen was conducted in the H1 hESC line; H9 and 11a validations were wet-lab qPCR/IF).
- Direct single-cell maturation beyond Day 7 in the pooled TF Atlas (only RFX4-DS-iNPs were profiled at 4 and 8 weeks in `GSE216457`).

### Worked example (runs directly on `$RP_DATA_DIR`)
Compute per-replicate cortical neuron (`CN 1–10`) and meningeal (`MNG`) cell percentages at 4 weeks and 8 weeks of spontaneous differentiation from `RFX4-DS-iNPs` (`GSE216457_191108_TFv2d56.h5ad.gz`):

```python
import gzip, os, shutil, tempfile
from pathlib import Path
import anndata as ad

data_dir = Path(os.environ["RP_DATA_DIR"])
cn_clusters = {"0", "1", "3", "4", "5", "6", "10", "11", "14", "15"}
batch_labels = {"0": "4w_S1", "1": "4w_S2", "2": "8w_S1", "3": "8w_S2"}

with tempfile.TemporaryDirectory() as tmp:
    h5_path = Path(tmp) / "tfv2d56.h5ad"
    with gzip.open(data_dir / "GSE216457_191108_TFv2d56.h5ad.gz", "rb") as fin, open(h5_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    adata = ad.read_h5ad(h5_path, backed="r")
    obs = adata.obs[["batch", "louvain"]].astype(str).copy()
    adata.file.close()

for b, label in batch_labels.items():
    sub = obs[obs["batch"] == b]
    cn_pct = 100.0 * sub["louvain"].isin(cn_clusters).mean()
    mng_pct = 100.0 * (sub["louvain"] == "9").mean()
    print(f"{label}: n={len(sub)}, CN={cn_pct:.2f}%, MNG={mng_pct:.2f}%")
```
