---
name: runpapers-10-1016-j-cell-2026-08-006
description: Cross-species human and mouse striatal snRNA-seq, single-cell PacBio HTT CAG repeat sizing (scMOSAIC), and Visium HD 8-um spatial transcriptomics atlas covering MSN aging, dorsoventral specialization, GWAS risk, clozapine pharmacology, and early-grade Huntington's disease de-repression (Linville, James et al., Cell 2026, DOI 10.1016/j.cell.2026.08.006, PMID 42679819).
---

# Cross-Species Striatal Single-Cell, Repeat-Sizing, and Spatial Atlas (Linville, James et al., Cell 2026)

## What this paper did and found

Linville, James, Galani, et al. (*Cell* 189(20), 6490-6521.e1-e19, 2026; DOI `10.1016/j.cell.2026.08.006`, PMID `42679819`, PMCID `PMC13653636`) built a cross-species striatal single-cell atlas combining 69 adult human donors (109 postmortem preparations across putamen, nucleus accumbens, and caudate nucleus; controlled-access raw snRNA-seq in `nemo:col-aa012a9`, open pseudobulk/summary tables in `Data S2`-`Data S13`), 22 mouse striatum samples (`GSE294239` and `GSE152058`), early-grade Huntington's disease (HD, Vonsattel grade 0/1, `n = 3`) versus pathologically normal (`PN`, `n = 3`) caudate and nucleus accumbens snRNA-seq (`GSE327450`, `~305k` printed / `304,740` deposited nuclei) paired with single-nucleus PacBio long-read *HTT* CAG repeat sizing (`scMOSAIC`, `GSE327439`), and 8-um Visium HD spatial transcriptomics of `PN` (`GSM9848653`) and early-grade `HD` (`GSM9848654`) human caudate (`GSE337131`). Where open-data recomputation departs from a printed value, both values are reported below and tracked in `targets.toml` under `kind = "discrepancy"`.

- **Adult human neuronal markers, MSN aging, and rare subtypes (Figures 1-2):** Open `Data S3` plots `Figure 1D(v-vi)` across 21 of 22 subtypes using `logCPM_Yes - logCPM_No > 4` (`FDR < 0.05`, recovering printed row orderings—`0` in canonical MSNs, `CHAT-NGFR 74 > SST/NPY 72`, `Inh-TRDN 48 > Inh-CYP26B1 38`—while `CHAT-NGFR` `74` vs. `~87`, `D2-TAFA1` `0` vs. `~9`, and `TAC3` `131` vs. `~112` differ from print and `Exc-SLC17A7/FAT2` is omitted) and verifies all `16` pathways (`fig1d`). Across 6 conserved MSN subtypes (`Data S4`), `1,406` genes vary with age (`FDR < 1e-5`, `logCPM > 1`), with `JPH1`/`ANKRD33B` trajectories (`Data S2`) and OxPhos Complex I-V downregulation (`fig1f`). Visium HD `PN` caudate validates rare D1 (`~5.0%` printed / `7.91%` open) and D2 (`~0.8%` / `2.79%`) outlier MSNs (`fig2aii`) and `ADCYAP1+` (`12.2%` / `10.48%`), `GNRH1+` (`22.2%` / `17.96%`), and dual+ (`6.7%` / `5.43%`) `CHAT+` interneurons (`fig2eii`).
- **DL-VM zonation and dorsoventral specialization (Figure 3):** `CNR1`-`CRYM` gradients enrich for morphine addiction (`hsa05032`, `padj < 1e-9` in D1 matrix) and synaptic pathways (`fig3c`). Paired putamen-vs.-NAc `Data S7` reproduces `|log2FC| > 1` DEG counts across 12 of 21 neuronal subtypes (`D2 matrix 297/437`, `D1 matrix 285/410`, `D2 outlier 207/160`, `fig3d`), 10-neuron DEG intersections peaking in D1 outlier MSNs (`fig3e`), and opposing ventral `OPRM1` vs. dorsal `OPRD1`/`MME`/`PTN` (`fig3f`: `34` `--ruv 3` dots inside `46` `--ruv 0` dots). For the eight feeding/reward receptors (`fig3g`), paired `DESeq2_log2FC` reproduces all matrix ventral stars (`7/8` D1, `8/8` D2, including `CALCR` `***` from paired `DESeq2` despite higher raw dorsal `logCPM`) and `Data S6` reproduces all `6/6` ventromedial rings, while `Data S7` pseudobulk colors sit `~0.9` log-units lower than print (cause not identified) and drop 40 non-matrix `< CPM 1` dots.
- **Human-versus-mouse striatal divergence (Figure 4):** Integrating 8 whole-striatum mice (`GSE152058`) with 7 dorsal (`DS`) and 7 ventral (`VS`) vehicle mice (`GSE294239`) resolves 12 homologous neuron subtypes (`fig4a`: 50-PC zero-centered PCA on `27,805` common genes + 20-block asynchronous Harmony on `Sample` + Scanpy UMAP; `91.22%` purity, `0.824` bits DS/VS mixing) with dorsal-biased striosomes and ventral-biased outlier/interface MSNs (`fig4b`). `Data S9`/`S10` show receptor divergence (`CHRM5` human-enriched in 11/12 subtypes, `fig4c`, `fig4f`), modest zonation conservation (`D1 R^2 = 0.081`, `D2 R^2 = 0.068`, `fig4g`), human `GHSR` vs. mouse `TRHR` (`fig4h`), `RXFP1` vs. conserved `OTOF` in D1 outliers (`fig4di`), and human `TH` vs. mouse `OPRM1` in D1 striosomes (`17` shared genes, `fig4i`).
- **GWAS risk, opioid receptors, and chronic clozapine (Figure 5):** MAGMA (`Data S11`, `30` of `124` traits) links psychiatric and addiction risk to striatal MSNs (`fig5a`). `OPRM1` shifts from mouse interneurons to human D1 outlier MSNs (`fig5bi`, `34` significant cells, max `-log10(FDR) = 58.66`). Chronic clozapine (`Data S12`) acts predominantly ventrally (`39` D1 / `38` D2 DEGs at `|log2FC| > 1` vs. `2`/`1` dorsally, `fig5c`; subtype-specific modules at `FDR < 0.05`, `fig5d`).
- **Early-grade HD vulnerability, CAG expansion, and MSN de-repression (Figures 6-7):** HD modifiers (`MSH2`, `MSH3`) enrich in MSNs, dorsal striatum, and humans (`Data S13`, `fig6a`). In early-grade HD (`GSE327450` + `GSE327439`, `fig6d`), caudate shows selective D2/D1-striosome loss (`propeller` 6/6 star cells), higher DEGs (`591` Cd vs. `245` NAc), and higher MSN somatic CAG expansion (`one-tailed paired t p = 0.0425`, `fig6e`), tracking the DL-VM axis in D1 matrix MSNs (`rho = 0.94`, `fig6g`). Surviving MSNs enter a PRC2-compromised (`SUZ12`/`PRC2` `BH ~ 10^-45` to `10^-24`), `HOX`-expressing de-repressed state (`168` conserved markers; pooled Cd `36.2/3.2/60.6%` and NAc `78.0/3.8/18.2%`, per-donor `36.0/3.3/60.7%` and `74.8/3.4/21.9%`, `fig6f`), enriched above `140` CAG repeats (`~18%`, `fig7b`). In Visium HD caudate (`fig7a`), 6-donor 19-class uncollapsed `GSE327450` RCTD (`pn_rctd_sigma = 0.21`, `hd_rctd_sigma = 0.25`) reproduces MSN collapse (`79.0% -> 12.5%` printed vs. `68.9% -> 13.4%` open; HD `Oligo 40.0%`, `Astro 36.0%`, `Int 6.2%`), area-domain `divisor='a'` Jones-Foster PCF on `win_all` confirms `HOX`-high clustering (`g(16 um) = 36.38` vs. `33.8` printed, `1.59` at `300 um`; `other MSNs = 6.31` vs. `2.9`), and de-repressed MSNs stay D1-biased (`~67%` NAc / `~75%` Cd). De-repressed MSNs co-express protective chaperones/modifiers (`HSPA8`, `HSPH1`, `fig7ciii`), `HOXA-D` clusters (`fig7d`), cross-technology `HOX`-correlated hits (`SREBF2`, `TNRC6A`, `FAIM2`, `MOAP1`, `fig7e`), and neurodegeneration markers (`NEFL`, `UCHL1`, `PRNP`, `fig7fi`).

## Data

All recipes read flat files directly from `$RP_DATA_DIR`. Nineteen desktop recipes use only small open supplemental tables and metadata (`~450 MB` total); thirteen cluster recipes additionally read large open GEO `.rds`, `.h5ad`, `.mtx.gz`, and `.tar` files (`~14.3 GB` total). Controlled-access human 69-donor cell-level matrices (`nemo:col-aa012a9` / dbGaP `phs004675.v1.p1`) are never downloaded by RunPapers.

| Data ID | Filename in `$RP_DATA_DIR` | Format / Size | Contents & Schema Notes |
|---|---|---|---|
| `data_s2` | `1-s2.0-S0092867426009335-mmc3.zip` | ZIP (`.xlsb`, 90.7 MB) | `cell_14648_mmc3.xlsb`: `Donor metadata` (`n = 69`), `Sample metadata` (`n = 109`), and per-subtype pseudobulk `logCPM` sheets (rows 0-8 metadata, row 1 `Age`, genes from row 9). Read via `python-calamine`, not `openpyxl`. |
| `data_s3` | `1-s2.0-S0092867426009335-mmc4.xlsx` | Excel (18.5 MB) | Human striatal marker genes and pathways across 21 deposited subtypes (row 22 `Exc-SLC17A7/FAT2` omitted) plus `pan-MSN DEGs` (`gene`, `DESeq2_log2FC`, `DESeq2_FDR`). `log2FC > 2` yields `130` D1o, `113` D2o, `431` CHAT markers. |
| `data_s4` | `1-s2.0-S0092867426009335-mmc5.xlsx` | Excel (28.1 MB) | Human aging associations across 6 conserved MSN subtypes (`gene`, `log2FoldChange`, `padj`, `logCPM`). |
| `data_s6` | `1-s2.0-S0092867426009335-mmc7.xlsx` | Excel (0.3 MB) | Matrix MSN `CNR1`-`CRYM` gradient regressions (Tabs `4`/`5`, `Estimate < -0.2 & Bonf < 0.05` for ventromedial rings in `fig3g`) and pathways (Tab `8`; `Figure 3C` uses `Up` for `WP4540`). |
| `data_s7` | `1-s2.0-S0092867426009335-mmc8.xlsx` | Excel (17.3 MB) | Paired putamen vs. NAc DEGs across 12 neuronal subtypes (`--ruv 0`, `DESeq2_log2FC > 0` = dorsal; negate for ventral-positive `fig3f`/`fig4h`) + `CPM0.1` matrix sheets (Tabs `15`-`16`, `--ruv 3`). |
| `data_s8` | `1-s2.0-S0092867426009335-mmc9.xlsx` | Excel (8.6 MB) | Mouse striatal neuron marker genes across 12 subtypes (same schema as `Data S3`). |
| `data_s9` | `1-s2.0-S0092867426009335-mmc10.xlsx` | Excel (30.5 MB) | Human vs. mouse DEGs across 12 homologous neuron types. **`gene` stores `"HUMAN Mouse"` pairs**—always split on whitespace. |
| `data_s10` | `1-s2.0-S0092867426009335-mmc11.xlsx` | Excel (16.5 MB) | Cross-species orthologs (`1`), `CNR1`-`CRYM` zonation (`2`, `3`), matrix DV (`4`), D1 striosome (`6`), and D1 outlier (`8`, negate `log2FC` for outlier/matrix; impute missing species `NA -> 0`). |
| `data_s11` | `1-s2.0-S0092867426009335-mmc12.xlsx` | Excel (0.1 MB) | MAGMA GWAS enrichment (`124` traits × `24` columns; `GWAS metadata` flags `30` main-figure traits). **Row-sort defect in `P`/`BH_FDR`—see Guardrails.** |
| `data_s12` | `1-s2.0-S0092867426009335-mmc13.xlsx` | Excel (18.4 MB) | Mouse chronic clozapine DEGs (`DS`/`VS` tabs across 10 types; `Th int.` has 0 DEGs) and ventral MSN pathway tabs (`Figure 5C` uses `|log2FC| > 1`, `Figure 5D` uses `FDR < 0.05` only). |
| `data_s13` | `1-s2.0-S0092867426009335-mmc14.xlsx` | Excel (0.03 MB) | 17 HD genetic modifiers × 28 comparison columns (`Log2FC` and `adj-p` sheets; 2-row header). |
| `data_s14` | `1-s2.0-S0092867426009335-mmc15.xlsx` | Excel (41.8 MB) | Early-grade HD pseudobulk DESeq2 DEGs (Tabs 1-14, 24-26, 36-38) and D1 matrix CAG correlations (Tab 39). |
| `data_s15` | `1-s2.0-S0092867426009335-mmc16.xlsx` | Excel (2.4 MB) | De-repressed MSN markers (`1` Cd, `2` NAc, `3` Visium HD spatial) and `HOX`-score Spearman correlations (`4` snRNA, `5` spatial). |
| `gse294239_annotation` | `GSE294239_annotation.h5ad` | `.h5ad` (119.8 MB) | Metadata-only (`689,862` mouse nuclei, no `X` or `obsm`; open `backed="r"`). Filter `Dx in {'Control','vehicle'}` and `region in {'striatum','DS','VS'}` across 12 neuron `CellType`s. |
| `gse327439_repeat_sizing` | `GSE327439_percell_repeat_sizing.csv.gz` | CSV.gz (1.7 MB) | `26,468` single-nucleus PacBio *HTT* CAG sizing calls. **When querying the CSV alone** (columns include `donor`, `tissue`, `disease_state`, `Celltype`), filter `disease_state == 'HD_Grade0/1'`; **after joining to Seurat metadata** via `f"{snRNA_library}#{rna_barcode}-1"`, filter `Comparison_group in {'HD_Cd','HD_NAc'}` (PN nuclei also carry non-null `cag_repeats_mean_exp` ~18-20). |
| `score_gene_sets` | `score_gene_sets.xlsx` | Excel (0.1 MB) | Author gene sets (`MSN`, `D1`, `D2`, `HOX`, `DL`, `VM`, etc.). **Open with `openpyxl.load_workbook(..., read_only=True, data_only=True)` + `ws.reset_dimensions()`** (broken `openxlsx` dimension/drawing XML). |
| `wertz2020_mhtt_modifiers`, `justice2025_striatal_hips`, `msigdb_gobp_2025_1_hs` | `1-s2.0-S0896627320300040-mmc4.xlsx`, `44320_2025_96_MOESM6_ESM.xlsx`, `c5.go.bp.v2025.1.Hs.symbols.gmt` | Excel / GMT (5.1 MB) | External `Figure 7C(iii)` gene sets: Wertz 2020 (`41` shared `normZ < 0` suppressors), Justice 2025 (`165` striatal HIPs), MSigDB v2025.1.Hs (`233` `GOBP_PROTEIN_FOLDING` genes). |
| `enrichr_hdsigdb_human_2021`, `enrichr_encode_chea_tfs`, `enrichr_go_mf_2023` | `HDSigDB_Human_2021.gmt`, `ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X.gmt`, `GO_Molecular_Function_2023.gmt` | GMT (14.4 MB) | Static offline Enrichr libraries for deterministic Fisher + BH enrichment (`N = 20,000`) in `fig6f` and `fig7e`. |
| `gse294239_raw_tar`, `gse152058_r62_{counts,coldata,rowdata}` | `GSE294239_RAW.tar`, `GSE152058_R62_snRNA_processed_{counts.mtx,coldata.tsv,rowdata.tsv}.gz` | TAR / MTX.gz (3.13 GB) | Mouse raw counts for `fig4a` (`26` DS/VS `.h5` + `8` Lee et al. WS controls; `Sample -> Batch`: `G2..G5->1..4, G10..G12->8..10, G9->11`). |
| `gse327450_allcells_rds`, `gse327450_msn_rds` | `GSE327450_Allcells.rds`, `GSE327450_MSN.rds` | Seurat v5 `.rds` (5.71 GB) | Early-grade HD + PN snRNA-seq (`304,740` all cells; `60,434` MSNs; read in Python via `recipes/_rds_reader.py`). GEO uses `donor` (not `Mayo_ID`), `Class` (not `HD_class`), `D1/D2 shell MSN`, and `18,613` `NA` cells. |
| `gse337131_pn_008um_h5ad`, `gse337131_hd_008um_h5ad` | `GSM9848653_BG_14_008um.h5ad`, `GSM9848654_BG_13_008um.h5ad` | `.h5ad` (4.98 GB) | Visium HD 8-um human caudate (`678,741` PN and `684,830` HD bins, `in_tissue == 1 & nCount > 25`; `x = array_row`, `y = array_col`, `8 um/bin`). Score markers with found-only `colMeans(log1p(counts[found]))` on complete spatial counts (`create.RCTD` drops `ADCYAP1`, `GNRH1`, and `HOX`). |

## Recipes

All 32 recipes are standalone MIT-licensed PEP 723 Python scripts (`uv run --script`, zero R runtime). Nineteen desktop recipes run in 2-12 s under 2 GB RAM; thirteen cluster recipes run on 16-48 GB RAM (no GPU). Excluded wet-lab microscopy, schematics, and controlled-access sub-panels are inventoried in `figures.toml`.

| Recipe | Panel | Summary & Key Outputs | Environment |
|---|---|---|---|
| `fig1d` | Figure 1D | Open `1D(v-vi)` marker counts (`Data S3` `ΔlogCPM > 4`, 21/22 subtypes) & 16 verified pathways | Desktop (2 GB) |
| `fig1f` | Figure 1F | 1,406 age genes, 69-donor `JPH1`/`ANKRD33B` trajectories, OxPhos Complex I-V heatmap | Desktop (2 GB) |
| `fig2aii` | Figure 2A(ii) | PN caudate Visium HD D1/D2 outlier MSN pie (`7.91%`/`2.79%` found-only vs. `~5.0%`/`0.8%` printed) & ROI somata | Cluster (16 GB) |
| `fig2eii` | Figure 2E(ii) | PN caudate Visium HD `CHAT` interneuron `ADCYAP1`/`GNRH1` pie (`10.5/18.0/5.4/66.1%` found-only) & ROI1/ROI2 maps | Cluster (16 GB) |
| `fig3c` | Figure 3C | 11 `CNR1`-`CRYM` DL-VM gradient pathways in D1 and D2 matrix MSNs | Desktop (1 GB) |
| `fig3d` | Figure 3D | Paired Pt vs. NAc DEG counts (`|log2FC| > 1`) across 12/21 neuronal subtypes (`Data S7`) | Desktop (2 GB) |
| `fig3e` | Figure 3E | 10-neuron putamen vs. NAc DEG UpSet (top 19 intersections, 24 callout genes) | Desktop (1 GB) |
| `fig3f` | Figure 3F | 16 opioid genes across 10 neuron types (log10 dot area; `Data S7` `--ruv 0` 46 dots vs. 34 printed `--ruv 3`) | Desktop (1 GB) |
| `fig3g` | Figure 3G | 8 feeding/reward receptors: `15` matrix stars, `6` VM rings, `Data S7` pseudobulk `logCPM` (6/8 MSNs) | Desktop (2 GB) |
| `fig4a` | Figure 4A | 50-PC zero-centered PCA on all 27,805 common genes + 20-block asynchronous Harmony across `Sample` alone (no `region` covariate) + Scanpy-default UMAP (`91.2%` purity, `0.82` bits DS/VS mixing) | Cluster (32 GB) |
| `fig4b` | Figure 4B | Mouse nuclei counts, paired `n = 7` DS/VS bias, human-vs.-mouse DEGs, and markers | Desktop (2 GB) |
| `fig4c` | Figure 4C | 22-bar cross-species DEG UpSet (`|log2FC| > 4`) across 12 homologous neuron types | Desktop (1 GB) |
| `fig4di` | Figure 4D(i) | Cross-species D1 outlier vs. matrix enrichment scatterplot (19 callouts) | Desktop (1 GB) |
| `fig4f` | Figure 4F | Species-divergent expression of 10 neurotransmitter receptors across 12 subtypes | Desktop (1 GB) |
| `fig4g` | Figure 4G | Cross-species `CNR1`-`CRYM` zonation slopes (`D1 R^2 = 0.081`, `D2 R^2 = 0.068`, corrected colors) | Desktop (1 GB) |
| `fig4h` | Figure 4H | Cross-species ventral enrichment of 12 neuropeptide receptors (`GHSR`, `TRHR`) | Desktop (1 GB) |
| `fig4i` | Figure 4I | Cross-species D1 striosome vs. matrix identity (`17` shared genes, `TH`, `OPRM1`) | Desktop (1 GB) |
| `fig5a` | Figure 5A | MAGMA GWAS risk across 30 traits × 24 signatures (with Hungarian `P`/`BH_FDR` fix) | Desktop (1 GB) |
| `fig5bi` | Figure 5B(i) | Cross-species `OPRM1`, `OPRD1`, `OPRK1`, `OPRL1` dot plot (autoscaled to panel max `58.66`) | Desktop (1 GB) |
| `fig5c` | Figure 5C | Chronic clozapine DS vs. VS DEG heatmap across 11 mouse cell types (`|log2FC| > 1`) | Desktop (1 GB) |
| `fig5d` | Figure 5D | Ventral MSN chronic clozapine UpSet (`FDR < 0.05`, no LFC cutoff) & 7 pathways | Desktop (1 GB) |
| `fig6a` | Figure 6A | 17 HD genetic modifiers × 28 striatal cell-type, compartment, species, age columns | Desktop (1 GB) |
| `fig6d` | Figure 6D | Early-grade HD `Allcells` and `MSN` UMAPs with subregion, disease, and *HTT* alleles | Cluster (16 GB) |
| `fig6e` | Figure 6E | Pure-Python `propeller` cell loss, corrected `Data S14` + `PyDESeq2` DEGs, CAG & EI | Cluster (32 GB) |
| `fig6f` | Figure 6F | De-repressed MSN UMAPs, pooled (`36.2/3.2/60.6%` Cd, `78.0/3.8/18.2%` NAc) & donor-mean bars, Cd/NAc Venn, Enrichr | Cluster (16 GB) |
| `fig6g` | Figure 6G | D1 matrix `<140` CAG correlations, DL-VM scatter (`rho = 0.94`), and binomial spline GAM | Cluster (16 GB) |
| `fig7a` | Figure 7A(i-iv) | 6-donor 19-class uncollapsed `GSE327450` RCTD, MSN/HOX ROIs, `win_all` area-domain PCF `g(r)`, D1-D2 bias | Cluster (48 GB) |
| `fig7b` | Figure 7B | Single-cell CAG vs. `counts`-layer HOX score (`18.03%` at `>=140`), 4-group heatmap | Cluster (16 GB) |
| `fig7ciii` | Figure 7C(iii) | Wertz/GO:0006457/Justice protein toxicity modifier Venns & `HSPA8`/`HSPH1` ROI2 maps | Cluster (16 GB) |
| `fig7d` | Figure 7D(i-ii) | 38-gene chromosomal `HOXA-D` expression grids in snRNA-seq (`n = 3`) & Visium HD | Cluster (16 GB) |
| `fig7e` | Figure 7E | Joint snRNA & spatial `HOX`-correlation volcanoes, 4-set UpSet, `SREBF2`/`TNRC6A`/`FAIM2`/`MOAP1` | Cluster (16 GB) |
| `fig7fi` | Figure 7F(i) | Visium HD HD-caudate ROI2 spatial maps of `HOX`, `NEFL`, `UCHL1`, and `PRNP` | Cluster (16 GB) |

## Guardrails

- **Replicate unit is always donors or mice, never nuclei.** Use donor/mouse pseudobulk (`n = 69` human atlas, `n = 3` HD vs. `n = 3` PN, `n = 7` paired DS/VS vehicle mice) for differential abundance, differential expression, and paired regional tests.
- **Dissection and label traps.** Human atlas donors do not all contribute every region (`39` NAc, `45` putamen, `8` caudate). Mouse `Control` samples are whole striatum while `vehicle`/`clozapine` are microdissected `DS`/`VS`—never pool whole-striatum controls into `DS` vs. `VS`. Human `TAC3` interneuron maps to mouse `Th` interneuron. In `GSE327450_Allcells.rds`, drop the `18,613` `NA` vascular/unclassified nuclei and re-attach the fine-grained MSN subtype labels from `GSE327450_MSN.rds` across all 6 donors to form the **6-donor 19-class uncollapsed `GSE327450` reference** (including HD nuclei, `De-repressed MSN`, and `D1/3 granular Int`, summing pan-MSN and pan-interneuron weights post-solve) required by STAR Methods and `run_spatialsetup_HDproject.R:125-152`.
- **Data S7 sign-disagreement guardrail (`CALCR` trap).** In `Data S7`, plain group-average `logCPM_Dorsal` and `logCPM_Ventral` columns can disagree in sign with the paired covariate-adjusted `DESeq2_log2FC` (donor, age, sex, PMI): for `CALCR` in D1/D2 matrix (`Tabs 15-16`), raw dorsal `logCPM` (`1.93`/`2.12`) exceeds ventral (`1.39`/`1.99`), yet paired `DESeq2_log2FC` is strongly ventral (`-2.12`/`-2.27`, `FDR < 3e-4`, `***`). Always determine regional direction from `DESeq2_log2FC`, never raw `logCPM` differences.
- **Gene-score and spatial-estimator conventions.** `Figure 6G(ii)` and `Figure 7B` use `counts`-layer `colMeans(log1p(counts[genes]))`, whereas `Figure 7E(i, iii)` uses `data`-layer `colMeans(data[HOX_39])` and plots `layer="data"` directly (avoiding an archived double-`log1p` bug). `Figure 2A(ii)`, `2E(ii)`, and `7A(iii)` use `run_spatialgenescore.R`'s found-only rule `colMeans(log1p(counts[intersect(genes, rownames(counts)), ]))` on complete spatial counts (`create.RCTD` drops `ADCYAP1`, `GNRH1`, and all `39` `HOX` genes). The `Figure 2A(ii)` legend specifies `log2FC > 2` (`Data S3`) whereas `score_gene_sets.xlsx` stores `log2FC > 1`; this pack follows the legend and logs `score_gene_sets.xlsx` as a discrepancy. For `Figure 7A(iii)`, **both** curves (`112` HOX-high, `4,739` non-HOX tiles on `win_all`) and the 499-perm null use one setting—Baddeley et al. 2022 `divisor="a"` (`R_MAX = 500 um`, `stoyan = 0.15`, Jones-Foster)—giving `g_hox(16 um) = 36.38` (kink near `215 um` also in R `spatstat.explore 3.7.0`) and `g_other(16 um) = 6.31`; `spatstat.explore` `3.2-7`/`3.7-0`/`3.8-3` confirmed no single setting reproduces both `33.8` and `2.9`.

### Known Discrepancies (Synced 1:1 with `targets.toml` `kind = "discrepancy"`)

All 45 documented discrepancies between printed figures/tables and deposited open files are tracked as `kind = "discrepancy"` (`required = false`) in `targets.toml`:

| Recipe | Metric(s) | Printed / Published | Open-Data Value & Root Cause |
|---|---|---|---|
| `fig1d` | `n_open_subtypes_in_data_s3`, `chat_ngfr_dlogcpm_gt4`, `d2_tafa1_dlogcpm_gt4`, `tac3_int_dlogcpm_gt4` | `22` subtypes; `CHAT-NGFR ~87`, `D2-TAFA1 ~9`, `TAC3 ~112` | `Data S3` deposits `21` subtype tabs (omits `Exc-SLC17A7/FAT2`, `1D(i-iv)` controlled). `logCPM_Yes - logCPM_No > 4` (`FDR < 0.05`) fixes both reversals (`CHAT-NGFR 74 > SST/NPY 72`, `Inh-TRDN 48 > Inh-CYP26B1 38`; `DESeq2` gives `59`, `28`), while `CHAT-NGFR` (`74`), `D2-TAFA1` (`0`; `1` DESeq2), and `TAC3` (`131`; `121` DESeq2) differ from print. |
| `fig2aii` | `pie_d1o_pct`, `pie_d2o_pct`, `pie_d1o_pct_score_xlsx_lfc1_cutoff002` | `5.0%` D1o, `0.8%` D2o | Found-only average on `Data S3` `log2FC > 2` (`109/130` D1o, `94/113` D2o) at `> 0.02` gives `7.91%` / `2.79%` (`3.88%` / `0.57%` at `> 0.03`); `score_gene_sets.xlsx` `log2FC > 1` inflates D1o to `32.16%`. Exact printed list/cutoff pair is not deposited. |
| `fig2eii` | `n_chat_markers_vs_printed_479`, `pie_adcyap1_only_pct`, `pie_gnrh1_only_pct`, `pie_both_pct`, `pie_neither_pct` | `479` CHAT genes; `12.2 / 22.2 / 6.7 / 58.9%` | All 4 coupled slices share one denominator (`Data S3` `log2FC > 2`, `351/431` in `GRCh38-2024-A`, `n = 1,069` bins): `10.48 / 17.96 / 5.43 / 66.14%`. Printed `479` reflects an un-deposited pre-revision `Data S3` build (`score_gene_sets.xlsx` has `955`, `361` in `gene_list_bulk`). |
| `fig3d` | `n_open_neuronal_subtypes_in_data_s7` | `21` subtypes, harmonic-mean `p`, caption `log2FC > 0.5` | `Data S7` deposits `12` neuronal subtypes (omits 9 rare subtypes) and BH FDR without nominal `p`; printed colorbar/shading follow `|log2FC| > 1`, not caption `0.5`. |
| `fig3f` | `n_visible_dots_data_s7` | `34` colored dots (`--ruv 3`) | `Data S7` Tabs 1-10 were revised to `--ruv 0` (`46` `FDR < 0.05` dots = all `34` printed + `12` marginal); Tabs 15-16 `CPM0.1` retain `--ruv 3` (`MME -log10 FDR = 22.90`, `OPRK1` n.s.). |
| `fig3g` | `n_open_ventral_msn_subtypes_in_data_s7`, `d1_matrix_gipr_dorsal_logcpm`, `d1_matrix_glp2r_dorsal_logcpm`, `n_present_6msn_dots` | `8` ventral rows; `96` 6-MSN dots; dorsal D1 `GIPR ~2.6`, `GLP2R ~2.5` | `Data S7` covers `6` MSNs (`D1/D2-TAFA1`, `% Exp.`, `40` `<CPM 1` dots controlled; `56/96` present). `Data S7` pseudobulk `logCPM` sits `~0.9` log-units below print (`r=0.79`, 49 dots; `D1 GIPR=0.114`, `GLP2R=0.613`); printed `LogCPM` quantity is unspecified in legend/Methods, cause not identified. |
| `fig4a`, `fig4b` | `n_nuclei_annotated`, `total_mouse_neuron_nuclei` | `167,273` mouse neurons | `GSE294239_annotation.h5ad` holds `180,526` pre-pruning control/vehicle neurons (`+7.9%`; `Sst.Npy` exact `1,976`; all 12 per-subtype counts listed in `targets.toml`). |
| `fig4b` | `wilcoxon_n7_reaches_three_stars` | `**`/`***` Wilcoxon (`n=7`) | Exact two-sided Wilcoxon on `n = 7` pairs has floor `p = 2/2^7 = 0.015625` (`*` max); paired *t*-test reproduces `**`/`***`. |
| `fig4g` | `printed_d1_r2_is_0068` | Green `R^2=0.068`, purple `0.081` | **Proven color swap:** `Data S10` proves `D1 matrix R^2 = 0.081` (`slope 0.299`) and `D2 matrix R^2 = 0.068` (`slope 0.219`). Recipe displays self-consistent green `D1 = 0.081` / purple `D2 = 0.068`. |
| `fig5a` | `raw_data_s11_p_sheet_aligned_as_published`, `printed_colorbar_matches_raw_beta_std_scale` | Unaligned `P`/`BH_FDR`; colorbar `±0.5`/`±0.2` | `Data S11` `P`/`BH_FDR` were sorted by `Marker_D1_outlier_MSN` without moving `trait` (`raw r = 0.192`); Hungarian `|BETA_STD|` vs. `Z` restores 124/124 traits (`r >= 0.9976`, 720/720 stars). Actual 30 main-figure traits span `-0.055` to `+0.047` (`max |BETA_STD| = 0.068` incl. DV; all 124 traits span `-0.081` to `+0.117`), 10x smaller than printed ticks. |
| `fig5bi` | `max_neg_log10_fdr` | Legend max `150` | Panel max `-log10(FDR)` in `Data S9` is `58.66` (`OPRM1` in `CHAT Int`); `ggplot2` autoscaled dot area to `[1.3, 58.66]` while reusing `Figure 4F`'s `1.3/14/150` legend icon. |
| `fig6d` | `allcells_total_nuclei`, `msn_rds_total_nuclei` | `305,179` / `60,438` | GEO `Allcells.rds` has `304,740` (`-439`; `MSN` exact `60,438`, `18,613` `NA` vascular/unclassified); `MSN.rds` has `60,434` (`-4` HD NAc). |
| `fig6e` | `deg_d1_striosome_cd_printed_swap`, `deg_d1_matrix_cd_pydeseq2`, `n_repeat_sized_pan_msn`, `n_repeat_sized_pan_glia` | D1 striosome `429/84`, D1 matrix `362/28`; `1,763` MSNs, `3,343` glia | **Proven printed row swap:** `Data S14` Tabs 1/3/8/10, canonical markers (`STXBP6`/`CALB1` vs. `KCNIP1`/`SEMA5B`), and raw-count `PyDESeq2` (`437` vs. `338`) prove `D1 matrix = 429/84` and `D1 striosome = 362/28` (displayed corrected). GEO repeat-sized counts are `1,756` MSNs (`-7`) and `3,340` glia (`-3`). |
| `fig6g` | `n_d1_matrix_lt140`, `per_nucleus_dlvm_cag_rho` | `n = 751`; `rho = 0.38` | GEO yields `748` (`-3`). `counts`-layer `DL_minus_VM` matches y-axis `[-0.5, 1.0]` & GAM (`rho = 0.343`); `data`-layer gives `0.373` (`~0.38`) but halves y-axis. |
| `fig7a` | `hd_rctd_astro_pct`, `pn_rctd_msn_pct`, `pn_rctd_oligo_pct`, `pcf_hox_g_at_16um`, `pcf_hox_g_at_50um`, `pcf_other_g_at_16um` | HD `40.0%` Astro; PN `79.0%` MSN / `11.5%` Oligo; `g_hox(16)=33.8`, `g_hox(50)=28.7`, `g_other(16)=2.9` | 6-donor 19-class `GSE327450` reference (`pn_rctd_sigma=0.21`, `hd_rctd_sigma=0.25`; `95.8%` PN / `97.4%` HD pixel agreement within `<=0.5` pp vs. whole-slice R `spacexr`) yields HD `13.42%` MSN, `39.96%` Oligo, `35.99%` Astro (R `36.58%`), `6.19%` Int and PN `68.93%` MSN (R `68.49%`), `17.74%` Oligo, `4.45%` Astro, `7.35%` Int; Figure S19E offset cause not identified. Single-estimator `divisor='a'` Jones-Foster PCF on `win_all` matches R `spatstat.explore 3.7.0` (`g_hox(16)=36.38`, `g_hox(50)=30.72`, `215 um` kink, `g_other(16)=6.31`; `3.2-7`/`3.7-0`/`3.8-3` confirmed no single setting hits both `33.8` and `2.9`); cause not identified. |
| `fig7b` | `n_hd_repeat_sized_msns`, `bin_sum_40_1000` | `1,763` / `1,648` | Upstream GEO deposit delta: `1,756` HD MSNs (`-7`) and `1,642` across the 11 CAG bins `[40, 1000)` (`-6`). |
| `fig7ciii` | `n_spatial_derep_s15_tab3`, `go_protein_folding_overlap`, `justice_hips_overlap` | `628` spatial; `27` GO; `18` HIPs | `Data S15` Tab 3 at stated cutoff (`avg_logFC > 0.05, padj < 0.001`) has `561` genes (`26` GO, `16` HIPs, 22/22 named genes intact); `628` corresponds to `padj < 0.00207` (adding `HSPA4L`, `OPA1`, `LRPPRC`). |
| `fig7e` | `upset_sp_derep_only_nonhox` | `528` non-HOX | `Data S15` Tab 3 spatial-only `528`-gene set includes `HOXA11`, so exact non-HOX count is `527`. |

## Answering new questions

### Well-supported analyses
- Query any human or mouse gene across MSN aging (`Data S4`, donor `logCPM` in `Data S2`), human putamen-vs.-NAc bias (`Data S7`), human-vs.-mouse divergence (`Data S9`), cross-species subcompartments (`Data S10`), chronic clozapine (`Data S12`), and HD modifiers (`Data S13`).
- Rank all 124 GWAS traits in `Data S11` across any of the 24 striatal signatures **after Hungarian `|BETA_STD|`-to-`Z` alignment of `P` and `BH_FDR`**.
- Reanalyze early-grade HD single-nucleus counts (`GSE327450_{Allcells,MSN}.rds` via `recipes/_rds_reader.py`), single-nucleus *HTT* CAG repeat lengths (`GSE327439_percell_repeat_sizing.csv.gz`), or 8-um Visium HD spatial transcriptomics (`GSM9848653`/`GSM9848654`) for new gene sets, spatial neighborhoods, or repeat-length strata.

### Unsupported analyses
- Re-clustering or computing single-cell co-expression in the 69-donor adult human atlas (requires controlled-access `nemo:col-aa012a9` / `phs004675.v1.p1`), running MAGMA on new GWAS summary statistics, or re-quantifying wet-lab mFISH/EM48/histology images and un-deposited bulk GeneMapper tissue punches (`Figure 6B`).

### Worked example

Query any human gene (here `OPRM1`, the mu-opioid receptor) across putamen-versus-NAc regional bias (`Data S7`), human-versus-mouse species divergence (`Data S9`), and MSN aging (`Data S4`) directly from `$RP_DATA_DIR`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2,<3", "python-calamine>=0.2"]
# ///
import os
from pathlib import Path
import pandas as pd
from python_calamine import CalamineWorkbook

data_dir = Path(os.environ["RP_DATA_DIR"])
gene = "OPRM1"

def load_sheet(fname: str, sheet: str) -> pd.DataFrame:
    wb = CalamineWorkbook.from_path(data_dir / fname)
    rows = wb.get_sheet_by_name(sheet).to_python()
    return pd.DataFrame(rows[1:], columns=rows[0])

s7 = load_sheet("1-s2.0-S0092867426009335-mmc8.xlsx", "D1 matrix MSN")
r7 = s7[s7["gene"] == gene].iloc[0]
print(f"Human DV (D1 matrix): log2FC={float(r7['DESeq2_log2FC']):.2f}, FDR={float(r7['DESeq2_FDR']):.2e}")

for tab in ("D1 outlier MSN (D)", "CHAT int. (D)"):
    s9 = load_sheet("1-s2.0-S0092867426009335-mmc10.xlsx", tab)
    s9["hs"] = s9["gene"].astype(str).str.split().str[0]
    r9 = s9[s9["hs"] == gene].iloc[0]
    print(f"Species ({tab}): log2FC={float(r9['DESeq2_log2FC']):.2f}, FDR={float(r9['DESeq2_FDR']):.2e}")

s4 = load_sheet("1-s2.0-S0092867426009335-mmc5.xlsx", "D1.striosome.MSN")
r4 = s4[s4["gene"] == gene].iloc[0]
print(f"Aging (D1 striosome): log2FC={float(r4['log2FoldChange']):.3f}, padj={float(r4['padj']):.2e}")
```
