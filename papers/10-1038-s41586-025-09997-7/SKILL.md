---
name: runpapers-10-1038-s41586-025-09997-7
description: Reproduce Figures 1 to 5 and answer new biological questions using the cortical Perturb-seq and clonal lineage-tracing datasets of Ding, Kim, Ostrowski et al. (Nature 2026, DOI 10.1038/s41586-025-09997-7, PMID 41565813). Use when the user asks about primary human or rhesus macaque cortical radial glia neurogenesis, CRISPRi knockdown of 44 cortical transcription factors (NR2E1, ARX, SOX2, ZNF219, NEUROD2, PHF21A, SOX9, CTCF), convergent neuropsychiatric effector genes, STICR clonal fate bias, heterochronic clonal progression, or ARX/LMO1 regulation of inhibitory neuron subtypes.
---

# Dissecting gene regulatory networks governing human cortical cell fate

## What this paper did and found
Ding, Kim, Ostrowski et al. (*Nature* **651**, 732–742, 2026; DOI `10.1038/s41586-025-09997-7`, PMID `41565813`, PMCID `PMC12999477`, preprint `10.1101/2025.09.23.678137`) built a primary human prenatal cortical radial glia (RG) differentiation system and performed single-cell CRISPR interference (CRISPRi, dCas9-KRAB) Perturb-seq across 44 transcription factors (TFs) selected from developing human cortex multiome gene regulatory networks. In the initial 44-TF screen (`4` human donors, `GW16`–`GW18`; `21,151` Day 0 cells and `116,166` Day 7 cells), integrating cluster-aware compositional analysis (`DCATS`), pseudobulk differential expression (`DESeq2`), and cluster-free neighbourhood testing (`Milo`) prioritized eight TFs with the strongest cellular and transcriptional phenotypes: `NR2E1`, `ARX`, `SOX2`, `ZNF219`, `NEUROD2`, `PHF21A`, `SOX9`, and `CTCF` (Figures 1–3A). Roughly a quarter of differentially expressed genes (`219 / 913`) responded to multiple TF perturbations; these convergent effector genes were enriched for cell-junction and synaptic assembly terms as well as schizophrenia (`SCZ`) and major depressive disorder (`MDD`) risk genes, highlighting hub genes such as `PTPRD` and `IL1RAPL1` (Figure 2C–G).

To distinguish progenitor fate plasticity from selective survival, the authors coupled CRISPRi of five key TFs (`NR2E1`, `ARX`, `SOX2`, `ZNF219`, `NEUROD2`) with barcoded STICR clonal lineage tracing across nine human donors (`GW16`–`GW22`, `129,003` cells, `8,937` multicellular clones) and four rhesus macaque donors (`PCD60`–`PCD80`, `24,381` cells, `1,391` clones), plus human cortical organotypic slice cultures (`18,082` cells, `4` donors). Individual RG produced excitatory-biased, inhibitory-biased, dual `EN/IN`-biased, `RG`-biased, and oligodendrocyte-biased clones whose proportions shifted across gestational weeks. `NR2E1` knockdown accelerated clonal progression toward inhibitory and later oligodendrocyte fates, whereas `ARX` knockdown delayed progression and expanded excitatory-biased clones at the expense of `EN/IN` dual-fate clones (Figures 3C–G and 4A–H). Finally, subclustering `31,031` integrated human and macaque inhibitory neurons revealed four physiological subtypes alongside two conserved ectopic states induced by `ARX` knockdown (`IN_LMO1/RIC3`) and `SOX2` knockdown (`IN_CALB2/SPOCK1`). Dual knockdown of `ARX` and its derepressed cofactor `LMO1` (`553` human inhibitory neurons) partially rescued the `IN_LMO1/RIC3` transcriptional program and neighbourhood distribution (Figure 5).

This pack reproduces all **36 computational main-figure panels** across Figures 1–5 in **32 pure-Python recipes** (`5` whole BioRender schematics, microscopy panels, and illustrations are documented in `figures.toml`).

## Data
All open data files live flat inside `$RP_DATA_DIR` (`~9.25 GB` total across 12 open files; recipes fetch only the files they read).

### Processed single-cell AnnData files (NCBI GEO `GSE284197`)
- **`GSE284197_screen.h5ad`** (`screen-h5ad`, `4.45 GB`): `137,317` cells × `38,593` genes from the initial 44-TF human screen (`21,151` Day 0 cells across `2` donors; `116,166` Day 7 cells across `4` donors: `GW16#130-F`, `GW16#172-F`, `GW18#140-M`, `GW18#151-F`). Raw UMI counts are CSR `float32` in `X`; `obsm` holds 10-D `X_scANVI` and 2-D `X_umap`; `layers` and `uns` are empty.
  - Key `.obs` columns: `timepoint` (`'D0'`, `'D7'`), `individual`, `sex`, `batch_name` (`2D_L2/L3/L4` on D7; `HM2D_L1/L3` on D0), `class` (7 classes), `supervised_name` (11 cell types: `RG_DIV`, `RG-Astro`, `IPC_EN`, `EN_ImN`, `EN`, `IPC_IN`, `IN`, `OPC-Oligo`, `Vasc`, `MG`, `Technical`), `perturbation` (`'Perturbed'`, `'NT'`, `'WT'`), `Gene_target_single` (44 TFs, `'non-targeting'`, or `'NA'`), `sgRNA_effective`.
  - **Quirks:** (1) All **18 inactive sgRNAs** (`log2FC > -0.4` in `TableS4`) are still present in `sgRNA_effective` and must be excluded for Day 7 TF effect analyses. (2) `obs['n_genes']` is stored as categorical strings; cast via `.astype(float)` if needed. (3) Neither `scFates` pseudotime nor Milo objects are stored in `uns`.
- **`GSE284197_merged.h5ad`** (`merged-h5ad`, `3.46 GB`): `153,384` Day 7 cells × `38,593` genes from the 5-TF lineage-resolved screen (`129,003` human cells across `9` donors `GW16`–`GW22`; `24,381` rhesus macaque cells across `4` donors `PCD60`–`PCD80`). Raw UMI counts in CSR `X`; `obsm` holds `X_scANVI` and `X_umap`. Key `.obs` columns: `species`, `individual`, `stage` (gestational week `GW16`–`GW22` or `PCD60/75/80`), `sex`, `supervised_name`, `class`, `Gene_target`, `sgRNA_effective`, `unique_clone`. Open with `anndata.read_h5ad(..., backed="r")` or `h5py` to avoid loading unused genes into RAM.
- **`GSE284197_clones.h5ad`** (`clones-h5ad`, `8.0 MB`): `10,328` multicellular clones (`>= 3` single-target cells with consistent sgRNA assignment: `8,937` human, `1,391` macaque) × `11` cell types (`var_names`: `EN`, `EN_ImN`, `IN`, `IPC_EN`, `IPC_IN`, `MG`, `OPC-Oligo`, `RG-Astro`, `RG_DIV`, `Technical`, `Vasc`). `obsm` stores 2-D `X_umap` and 10-D `word2vec`.
  - **Quirks:** (1) `clones.X` is a **binary `0/1` indicator**, NOT cell counts — always use `clones.layers["counts"]` for clone cell counts (sums to `obs["n_cells"]`) and `clones.layers["frequencies"]` for proportions. (2) The five `scLiTr` fate clusters (`RG-biased`, `EN-biased`, `EN/IN-biased`, `IN-biased`, `Oligo-biased`) are in `obs["Clonal cluster"]` (with a **space**). (3) Neither CoSpar coupling nor `monocle3` pseudotime is stored in `uns`.
  - **Joining `merged.h5ad` to `clones.h5ad`:** Human `merged.obs["unique_clone"]` joins 1:1 to `clones.obs_names` (`8,937 / 8,937` exact). Macaque `merged.obs["unique_clone"]` uses `PCD60/75/80` prefixes while `clones.obs_names` uses `E60/75/80` prefixes — replace `"PCD"` with `"E"` on macaque `unique_clone` to recover all `1,391 / 1,391` matches.
- **`GSE284197_IN.h5ad`** (`in-h5ad`, `716 MB`): `31,584` integrated inhibitory neurons × `40,654` genes (`25,362` human `HM2D`, `5,669` macaque `HM2D`, and `553` human `LMO1` double-knockdown batch: `468` `ARX,LMO1` + `85` `ARX`). Raw UMI counts in CSR `X`; `obsm` holds `X_scANVI`, `X_scVI`, `X_umap`; `obs["subtype"]` holds all six IN subtypes (`IN_CALB2/FBN2`, `IN_PAX6/ST18`, `IN_LMO1/RIC3`, `IN_NFIA/ST18`, `IN_PBX3/GRIA1`, `IN_CALB2/SPOCK1`).
- **`GSE284197_slice.h5ad`** (`slice-h5ad`, `476 MB`): `18,082` cells × `38,593` genes from human cortical organotypic slice culture (`4` donors: `GW19#199-M`, `GW19#240719-F`, `GW20#200-F`, `GW22#201-F`; `12`–`14` days post-transduction). Contains `obs["supervised_name"]` (`IN_local = 981`, `IN_CGE = 1,184`, `IN_MGE = 223`, `IN_OB = 72`) and **no `obs["subtype"]` column**; `fig5c` subclusters all `981` `IN_local` cells via Scanpy Leiden (`resolution = 0.6`).
- **`GSE284197_feature_ref.csv.gz`** (`feature-ref-10x`, `4.2 KB`) and **`GSE284197_feature_ref-illumina.csv.gz`** (`feature-ref-illumina`, `0.4 KB`): guide-capture reference tables (`164` 10x guides = `144` targeting + `20` NT; `11` Illumina direct-capture guides for `LMO1` dKD).

### Supplementary tables and reference annotation files
- **`41586_2025_9997_MOESM1_ESM.xlsx`** (`supp-tables-xlsx`, `0.95 MB`): Springer Nature Supplementary Tables 1–8 (drop trailing blank Excel rows when parsing):
  - `TableS1. GRN metrics` (header row 2, `960` rows): SCENIC+ eGRN selection metrics.
  - `TableS2.sgRNA` (header row 1, `174` rows): sgRNA protospacer sequences and target metadata.
  - `TableS3. Sequencing runs` (header row 1, `13` rows): batch capture platform, timepoint, donor pools.
  - `TableS4. KD efficiency` (header row 1, `473` rows): per-sgRNA, per-cell-class DESeq2 knockdown `log2FC`, `pvalue`, and `FC` across `144` targeting sgRNAs. Minimum `log2FC` per guide defines the `18` inactive sgRNAs (`log2FC > -0.4`: `ASCL1_g2`, `EMX1_g1`, `EMX1_g2`, `KLF10_g1`, `MEIS2_g3`, `NFIB_g1`, `NFIB_g2`, `NR4A2_g5`, `NR4A2_g6`, `POU2F1_g2`, `SATB2_g1`, `SATB2_g3`, `SOX5_g1`, `SOX5_g2`, `SOX5_g3`, `SOX6_g2`, `SOX6_g3`, `SOX9_g1`).
  - `TableS5. DEG-human` (header row 1, `1,237` rows): DESeq2 significant DEGs (`padj < 0.05`) across `40` TFs and `913` unique gene symbols (`219` convergent in `>= 2` TFs, `694` non-convergent in `1` TF), deduplicated to one row per `(genes, Target.Gene)`.
  - `TableS6. Flow` (header row 2, `86` rows): arrayed flow cytometry validation for `ARX`, `NR2E1`, and `ZNF219` on Days 4 and 7.
  - `TableS7. DEG-macaque` (header row 1, `232` rows): lineage-resolved macaque DESeq2 DEGs across `4` TFs and `5` cell types.
  - `TableS8. DEG-IN_LMO1RIC3` (header row 1, `821` rows): human `IN_LMO1/RIC3` vs physiological IN DEGs (`padj < 0.05`) from the 9-donor `HM2D` dataset.
- **`disease.csv`** (`disease-gene-sets-csv`, `7.0 KB`): six disorder gene lists from the authors' repository (`MDD_Howard2019`, `SCZ_Trubetskoy2022`, `AD_Bellenguez2022`, `ASD_SFARI_score1`, `BP_Mullins2021`, `ADHD_Demontis2023`). **Quirks:** has a leading UTF-8 BOM (open with `encoding="utf-8-sig"`), contains Excel-mangled `'10-Mar'` (`MARCH10`) in `MDD_Howard2019`, and omits the 7th disorder list (`NDD`).
- **`41588_2022_1104_MOESM3_ESM.xlsx`** (`fu2022-ndd-tables-xlsx`, `16.8 MB`): Fu et al., *Nature Genetics* 2022 (`10.1038/s41588-022-01104-0`), sheet `Supplementary Table 11`, column `NDD373 == 1` (`373` genes) restores the 7th disorder set (`NDD`) used in Figures 2C, 2E, 2F, and 2G.
- **`org.Hs.eg.db_3.20.0.tar.gz`** (`org-hs-eg-db-3-20-0`, `98.2 MB`) and **`GO.db_3.20.0.tar.gz`** (`go-db-3-20-0`, `26.3 MB`): Bioconductor 3.20 SQLite annotation packages enabling exact pure-Python `clusterProfiler::enrichGO` GO Biological Process enrichment (`go_bp_all`, `10 <= bg_count <= 500`, BH FDR) in Figure 2D.
- **`dbgap-raw-human-reads`** (`access = "controlled"`): raw human FASTQ reads under NIH dbGaP `phs002624.v5.p1`. Not fetched by RunPapers and not needed for any main-figure recipe.

## Recipes
Run any recipe with `rp run 10.1038/s41586-025-09997-7 <recipe_id>` (or `rp run --all`). Every recipe is pure Python (PEP 723), runs on CPU without a GPU, and fits within `<= 6 GB` RAM on a laptop or desktop:

| Recipe | Panel | Data IDs | Summary |
|---|---|---|---|
| `fig1bc` | Figure 1B-C | `screen-h5ad` | Day 0 (`21,151`) and Day 7 (`116,166`) UMAPs by class, individual, sex, and timepoint. |
| `fig1d` | Figure 1D | `screen-h5ad` | 11-cluster supervised UMAP plus Day 0 and Day 7 per-donor stacked barplots. |
| `fig1e` | Figure 1E | `screen-h5ad` | Log-normalized expression UMAPs for `HOPX`, `MKI67`, `NEUROD2`, `DLX2`, and `BCAS1`. |
| `fig1f` | Figure 1F | `screen-h5ad` | 12-marker dotplot (`standard_scale='var'`, `dot_max=0.6`) and 11-cluster cell-count bars. |
| `fig1g` | Figure 1G | `screen-h5ad` | Pure-Python Palantir multiscale + SimplePPT on `3,206` Day 7 NT cells rooted at `RG/Astro` (`RG/Astro -> RG-DIV -> IN/EN`); 3×5-bin 44-TF heatmap and Y-dendrogram. |
| `fig1h` | Figure 1H | `screen-h5ad` | Day 7 single-effective-sgRNA distribution stacked barplot across 44 TFs. |
| `fig1i` | Figure 1I | `supp-tables-xlsx` | Per-sgRNA knockdown efficiency dotplot from `TableS4` (`18` inactive `<25%` KD; `126` active median `72%` KD). |
| `fig2b` | Figure 2B | `screen-h5ad`, `supp-tables-xlsx` | Pure-Python `DCATS` (kNN `simMat` + EM deconvolution + beta-binomial GLM) vs `TableS5` 7-cell-type DEG pie-scatter. |
| `fig2c` | Figure 2C | `supp-tables-xlsx`, `disease-gene-sets-csv`, `fu2022-ndd-tables-xlsx` | Convergent DEG volcano (`\|log2FC\| > 0.2`) with 7-disorder overlap and 6 SCZ labels. |
| `fig2d` | Figure 2D | `supp-tables-xlsx`, `org-hs-eg-db-3-20-0`, `go-db-3-20-0` | Pure-Python `sqlite3` hypergeometric GO BP enrichment hitting exact 4/4 published terms (`padj < 0.05`). |
| `fig2e` | Figure 2E | `supp-tables-xlsx`, `disease-gene-sets-csv`, `fu2022-ndd-tables-xlsx` | One-sided Fisher enrichment dotplot across all 7 disorder sets (`SCZ`, `MDD`, `NDD`, `ASD`, `BP`, `ADHD`, `AD`). |
| `fig2f` | Figure 2F | `supp-tables-xlsx`, `disease-gene-sets-csv`, `fu2022-ndd-tables-xlsx` | Conditional MLE odds-ratio trajectories across minimum shared TF thresholds `2..5`. |
| `fig2g` | Figure 2G | `supp-tables-xlsx`, `disease-gene-sets-csv`, `fu2022-ndd-tables-xlsx` | Convergent regulatory network of 8 prioritized TFs and 21 labeled disease hub genes. |
| `fig3a` | Figure 3A | `screen-h5ad`, `supp-tables-xlsx` | Pure-Python Milo (`k=30, d=10, prop=0.1` on `X_scANVI`, TMM + QL NB GLM + Smyth EB + `k`-distance SpatialFDR `0.1`) across 8 TFs. |
| `fig3c` | Figure 3C | `merged-h5ad` | Human lineage-resolved Day 7 cell-type UMAP (`129,003` cells, `9` donors). |
| `fig3d` | Figure 3D | `clones-h5ad` | Multi-class human clone UpSet plot (`8,937` clones, inclusive `mode='intersect'`). |
| `fig3e` | Figure 3E | `clones-h5ad` | CoSpar normalized barcode covariance (`method='SW'`) heatmap across 8 main human cell types. |
| `fig3f` | Figure 3F | `merged-h5ad`, `clones-h5ad` | Human Day 7 UMAPs highlighting each of the 5 `scLiTr` clonal fate-bias clusters. |
| `fig3g` | Figure 3G | `clones-h5ad` | Donor-paired clonal cluster fraction boxplots and exact paired Wilcoxon tests (`n = 8` donors). |
| `fig4a` | Figure 4A | `clones-h5ad` | Alluvial stacked barplots of clonal cluster fractions from `GW16` to `GW22` across 6 conditions. |
| `fig4bcd` | Figure 4B-D | `clones-h5ad` | Pure-Python Monocle 3 clonal pseudotime (`8,935` clones, `n = 8` donors) on clone `X_umap` colored by pseudotime, fate bias, and donor. |
| `fig4e` | Figure 4E | `clones-h5ad` | Gestational-week ridge density plots of non-targeting clonal pseudotime (`GW16`–`GW22`). |
| `fig4f` | Figure 4F | `clones-h5ad` | Donor-median clonal pseudotime boxplots and exact paired Wilcoxon tests across perturbations. |
| `fig4g` | Figure 4G | `merged-h5ad`, `clones-h5ad` | Penalized cubic spline z-score heatmap of 29 radial glia genes along clonal pseudotime (`15,120` clonal RG cells). |
| `fig4h` | Figure 4H | `merged-h5ad`, `clones-h5ad` | `RG-Astro` violin plots of 6 lineage-dependent genes (`SYNE2`, `SGK3`, `MOXD1`, `TENM1`, `NTRK2`, `NHS`) under `NT`, `NR2E1`, and `ARX` KD. |
| `fig5a` | Figure 5A | `in-h5ad` | Integrated human and rhesus macaque `HM2D` inhibitory neuron subtype UMAP (`31,031` cells). |
| `fig5b` | Figure 5B | `in-h5ad` | 16-marker IN subtype dotplot (`standard_scale='var'`, `dot_max=0.6`) and cell-count barplot. |
| `fig5c` | Figure 5C | `in-h5ad`, `slice-h5ad` | IN subtype stacked proportions in human 2D, macaque 2D, and Leiden-subclustered human slice `IN_local` cells. |
| `fig5d` | Figure 5D | `in-h5ad` | Human and macaque `ARX` knockdown IN UMAPs and pure-Python Milo DA graphs (`SpatialFDR < 0.05`). |
| `fig5e` | Figure 5E | `screen-h5ad`, `in-h5ad`, `supp-tables-xlsx` | Human (4-donor screen `PyDESeq2` + `TableS8` audit) and macaque (4-donor `HM2D` `PyDESeq2`) `IN_LMO1/RIC3` DEG heatmaps. |
| `fig5gh` | Figure 5G-H | `in-h5ad` | Three-contrast Milo DA graphs (`ARX vs NT`, `dKD vs ARX`, `dKD vs NT`, `SpatialFDR < 0.05`) and subtype beeswarm plots for `ARX, LMO1` dKD. |
| `fig5i` | Figure 5I | `in-h5ad` | 13-marker `IN_LMO1/RIC3` dotplot across human `ARX` KD, `ARX, LMO1` dKD, and `NT` controls. |

## Guardrails
- **Biological replicates are donors, never single cells or clones:** The initial screen has `n = 4` human donors on Day 7 (`n = 2` on Day 0), the lineage-resolved screen has `n = 9` human donors (`n = 8` for donor-paired clonal analyses after dropping low-coverage `GW17#187-M` with `402` cells and `2` clones) and `n = 4` macaque donors, the slice dataset has `n = 4` human donors, and the `LMO1` dKD batch has `n = 4` human donors. Never compute cell-level p-values as if cells were independent replicates.
- **Always apply cohort-specific filters:**
  - In `GSE284197_screen.h5ad`, filter out the **18 inactive sgRNAs** (`log2FC > -0.4` in `TableS4`) before Day 7 perturbation analyses.
  - In `GSE284197_clones.h5ad`, exclude `GW17#187-M` for donor-paired comparisons (`n = 8`), read counts from `layers["counts"]` (not binary `X`), and remember `obs["Clonal cluster"]` has a space.
  - In `GSE284197_IN.h5ad`, filter `batch == "HM2D"` for Figures 5A–E (`31,031` cells) so the `553` Illumina PIPseq `LMO1` dKD cells do not contaminate 2D counts; note platform confounding in `LMO1` (`RIC3-DT` has 0 UMIs in Illumina PIPseq, reflected in Fig. 5I).
- **Known discrepancies transparently documented in `targets.toml` (`required = false`):**
  - *Fig. 1D Day 0 cycling RG:* `Radial Glia` class (`RG_DIV + RG-Astro`) is `95.30%` (matches main text "95% cycling RG"), while `RG_DIV` alone is `92.88%`.
  - *Fig. 1E `MKI67`:* Dividing `IPC_IN` has higher mean `MKI67` (`1.495`) than `RG_DIV` (`1.098`, matching both bright lobes in Fig. 1E); `HOPX * MKI67` co-expression peaks uniquely in `RG_DIV`.
  - *Fig. 2B `DCATS` and `TableS5`:* Deposited `TableS5` is deduplicated per `(genes, Target.Gene)` (`ARX = 205`, `CTCF = 147`, `NR2E1 = 91.7%` up) vs the unreleased pre-deduplicated per-cell-type `logFC-DEG.csv` (`ARX ~235`, `CTCF ~200`, `NR2E1 88%` up); pure-Python `DCATS` on deposited `screen.h5ad` matches `ARX` (`2.88`), `SOX2` (`2.03`), `ZNF219` (`2.15`), `SOX9` (`2.27`), and `TBR1` (`1.21`), with a modest offset for `NR2E1` (`3.48` vs `~4.3`) reflecting unreleased CellBouncer likelihood filtering.
  - *Fig. 2D GO BP:* Although Methods mentions `richR`, the published dotplot comes from `clusterProfiler::enrichGO` (`org.Hs.eg.db`), reproduced 4/4 in pure Python.
  - *Fig. 3A Milo:* Pure-Python Milo reproduces all 7/7 biological lineage targets and strong DA clusters for `NR2E1`, `ARX`, `ZNF219`, `NEUROD2`, `SOX2`, and `PHF21A`; on the two weakest perturbations (`SOX9`, `CTCF`), directional logFC matches while `min(SpatialFDR)` lands just above `0.10` (`0.14`, `0.12`).
  - *Fig. 3G `ZNF219`:* `ZNF219` knockdown increases `EN/IN-biased` clones (`+8.7` pp, `P = 0.0234`, matching the Fig. 3G boxplot; main text p. 736 misstated decrease), and `ZNF219` `EN-biased` exact paired Wilcoxon is `P = 0.3125` (`W = 10`) vs printed `0.38` (`W = 11`) due to a `0.0013` (<1 clone) boundary difference.
  - *Fig. 4F clonal pseudotime:* Pure-Python Monocle 3 reproduces exact `P` for `NR2E1` (`0.0078`) and `ARX` (`0.0156`) and all 5 significance calls (`ZNF219` `P = 0.0391`; note the Fig. 4F caption typo `0.0016`, impossible for exact `n = 8` paired Wilcoxon where `min P = 0.0078`, conflicting with its own `*` bracket).
  - *Fig. 4G `PDGFA` vs `PDGFRA`:* Fig. 4G's bottom row plots `PDGFA` (whereas main text p. 738 highlights `PDGFRA`, shown in Extended Data Fig. 7f).
  - *Fig. 5A/C/E post-dKD integration:* Deposited `GSE284197_IN.h5ad` is the post-dKD integrated object (`HM2D + LMO1`), shifting `X_umap` orientation relative to pre-dKD Fig. 5A and shifting macaque `ARX` `IN_LMO1/RIC3` fraction from `~0.58` to `0.671`. Fig. 5E left matches 4-donor initial screen `PyDESeq2` (`screen-h5ad`), while `TableS8` tabulates the 9-donor `HM2D` human `PyDESeq2` results.

## Answering new questions
### Well-supported analyses
- Donor-level compositional or differential expression comparisons for any of the 44 TFs (initial screen) or 5 lineage-traced TFs (`NR2E1`, `ARX`, `SOX2`, `ZNF219`, `NEUROD2`) across cell types, gestational weeks (`GW16`–`GW22`), or primate species (`human` vs `macaque`).
- Clonal fate-bias shifts, clone size distributions, and cross-species clonal coupling joining `GSE284197_merged.h5ad` and `GSE284197_clones.h5ad` (remembering `PCD` → `E` for macaque).
- Gene-set overlaps and TF network queries against `TableS5` (human), `TableS7` (macaque), `TableS8` (`IN_LMO1/RIC3`), and the 7 disorder gene sets.
- Expression and subtype rescue queries in human `IN` subtypes and `ARX, LMO1` double knockdown (`GSE284197_IN.h5ad`) or human cortical organotypic slice culture (`GSE284197_slice.h5ad`).

### Analyses these data cannot support
- Allele-specific expression, isoform/splicing quantification, or SNP-level genotyping (raw human FASTQs are controlled under `dbGaP phs002624`).
- Post-Day-7 long-term neuronal maturation, electrophysiological function, or in vivo circuit integration (2D cultures end at Day 7; slices end at Days 12–14).
- Batch-adjusted single-cell differential abundance within the `LMO1` dKD batch alone for `NT` vs `dKD` (all `dKD` cells were captured in the Illumina `LMO1` batch alongside only `85` internal `ARX` cells and `0` `NT` cells).

### Worked example (runs directly on `$RP_DATA_DIR`)
Compare donor-paired `Oligo-biased` clonal fractions between `NR2E1` knockdown and `non-targeting` controls across the eight paired human individuals (excluding low-coverage `GW17#187-M`):

```python
import os
from pathlib import Path
import anndata as ad
import numpy as np
from scipy.stats import wilcoxon

data_dir = Path(os.environ["RP_DATA_DIR"])
clones = ad.read_h5ad(data_dir / "GSE284197_clones.h5ad")
donors = [
    "GW16#161-F", "GW17#136-F", "GW18#183-M", "GW19#139-M",
    "GW19#153-F", "GW21#143-F", "GW21#154-F", "GW22#147-M",
]
obs = clones.obs[
    (clones.obs["species"].astype(str) == "human")
    & (clones.obs["batch"].astype(str).isin(donors))
]
counts = obs.groupby(["batch", "Gene_target", "Clonal cluster"], observed=False).size().unstack(fill_value=0)
fracs = counts.div(counts.sum(axis=1), axis=0)
nt = np.array([fracs.loc[(d, "non-targeting"), "Oligo-biased"] for d in donors])
nr = np.array([fracs.loc[(d, "NR2E1"), "Oligo-biased"] for d in donors])
print(f"Oligo-biased mean delta (NR2E1 - NT, pp): {np.mean(nr - nt) * 100:.2f}, paired Wilcoxon P = {wilcoxon(nt, nr, method='exact').pvalue:.4f}")
```
