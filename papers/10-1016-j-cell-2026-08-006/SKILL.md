---
name: runpapers-10-1016-j-cell-2026-08-006
description: Cross-species human and mouse striatal snRNA-seq, single-cell PacBio HTT CAG repeat sizing (scMOSAIC), and Visium HD 8-um spatial transcriptomics atlas covering MSN aging, dorsoventral specialization, GWAS risk, clozapine pharmacology, and early-grade Huntington's disease de-repression (Linville, James et al., Cell 2026, DOI 10.1016/j.cell.2026.08.006, PMID 42679819).
---

# Cross-Species Striatal Single-Cell, Repeat-Sizing, and Spatial Atlas (Linville, James et al., Cell 2026)

## What this paper did and found

Linville, James, Galani, et al. (*Cell* 189(20), 6490-6521.e1-e19, 2026; DOI `10.1016/j.cell.2026.08.006`, PMID `42679819`, PMCID `PMC13653636`) built a cross-species striatal atlas combining 69 adult human donors (`109` postmortem preparations across putamen, nucleus accumbens, and caudate; `671,495` QC-passed nuclei across `Atlas_allcells.rds`, `Atlas_MSN.rds`, `Atlas_otherneurons.rds` under controlled-access SCORCH NeMO `nemo:col-aa012a9` (`https://assets.nemoarchive.org/col-aa012a9`), plus open `Data S2`-`Data S13`; raw reads in dbGaP `phs004675.v1.p1`), 22 mouse samples (`GSE294239`, `GSE152058`), early-grade Huntington's disease (HD, Vonsattel 0/1, `n = 3`) vs. pathologically normal (`PN`, `n = 3`) snRNA-seq (`GSE327450`, `304,740` nuclei) paired with single-nucleus PacBio *HTT* CAG sizing (`scMOSAIC`, `GSE327439`), and 8-um Visium HD spatial transcriptomics of `PN` (`GSM9848653`) and `HD` (`GSM9848654`) caudate (`GSE337131`). All 65 open-data departures from printed values are tracked in `targets.toml` (`kind = "discrepancy"`).

- **Human striatal neuronal diversity, metadata stability, and aging (Figure 1):** `Atlas_MSN.rds` (`218,761` MSNs, `9` types, `10` subtypes, `fig1b`) and `Atlas_otherneurons.rds` (`23,509` non-MSNs, `13` types, `21` subtypes, `fig1c`) resolve all `22` neuronal populations (`242,270` nuclei, `22/22` exact integer parity with `Figure 1D(iii)`). `fig1d` reproduces `1D(i-vi)` (`38`-gene marker dot plot with `ggplot2` area-with-floor sizing, donor-level DV bias `21/22` star matches, `Data S3` `ΔlogCPM > 4` plus row 22 `Exc-SLC17A7/FAT2` `141` vs. `~45` print, `16` pathways). `fig1e` profiles the top-50 markers across `7` rare subtypes (`28/28` printed genes, `Age` `r = 0.959`/`0.996` vs. `Data S4`, `3/3` zero-nuclei `NA` bank rows; `PMI` is weaker than print). Across 6 conserved MSNs (`Data S4`), `1,406` age genes (`FDR < 1e-5`, `logCPM > 1`), `JPH1`/`ANKRD33B` (`Data S2`), and OxPhos Complex I-V decline (`fig1f`).
- **Non-canonical neurons, cell-cell signaling, and spatial islands (Figure 2):** Visium HD `PN` caudate validates rare D1 (`7.91%` vs. `~5.0%`) and D2 (`2.79%` vs. `~0.8%`) outlier MSNs (`fig2aii`). A clean-room OmniPath `CellChatDB` protein-interaction approximation (`fig2b`) ranks `ChAT` interneurons `#1` combined in+out while differing from tick-calibrated published R `CellChat v2.1.0` on 16/38 cells, plots `19x21` L-R expression (`log10(CPM+1)`), and finds `7.33%` (`835/11,386`; `7.37%` raw `.h5ad` vs. `~10%` text) `CRH+CRHR2+` D1 outlier MSNs. `fig2c` separates striatal-island `D1 interface` (`HTR4` vs. `CHST9`) and `D1/3 granular` (`VIP` vs. `HGF`) subtypes (`Data S5` `P31`/`P32`; `GO:0098982` absent from `P32`, cause not identified). `fig2ei` and `fig2eii` share deterministic `CHAT` subcluster UMAPs (`860` `CHAT-DRD2`, `220` `CHAT-PTH2R`), pairing `Data S5` `P33` pathways with `GNRH1`/`ADCYAP1` snRNA insets and Visium HD caudate maps (`10.5/18.0/5.4/66.1%`). `fig2f` contrasts `CHAT-NGFR` (`165`) vs. `CHAT Int` (`1,080`) across 10 markers.
- **DL-VM zonation and dorsoventral specialization (Figure 3):** `CNR1 - CRYM` (`log1p(CP10K)`) defines the continuous dorsolateral-ventromedial MSN axis (`fig3ai`) across `1,250` smoothed genes (`455` DL + `795` VM across `156,892` matrix MSNs, rescuing `MARCH2`/`MARCH10` in `Data S6`, `fig3b`), enriching morphine addiction (`hsa05032`, `fig3c`). `fig3d` reproduces all `21` neuronal rows and Landau-calibrated harmonic-mean *p* across `18` paired putamen-NAc donors (`D2 matrix 297/437`, `HMP = 31.89`; `CHAT-NGFR = 0.0` vs. `~9.3`). `fig3e` maps 10-neuron DEG intersections and `fig3f` maps 16 opioid genes (`46` `--ruv 0` vs. `34` `--ruv 3`). `fig3g` plots all `112` dots (`6` dorsal + `8` ventral MSNs incl. `D1/D2-TAFA1`) via pooled 69-donor `log2(CPM+1)` (`r = 0.961`), single-nucleus `% Exp.`, `15` matrix stars, and `6` VM rings (`D2-TAFA1 NPFFR1` `1.86%` vs. `~12%` print).
- **Human-versus-mouse divergence (Figure 4):** Integrating 8 WS (`GSE152058`) and 14 DS/VS (`GSE294239`) mice resolves 12 neuron subtypes (`fig4a`, 50-PC PCA + 20-block Harmony + UMAP, `91.2%` purity) with dorsal striosomes and ventral outlier/interface MSNs (`fig4b`). `Data S9`/`S10` show receptor divergence (`CHRM5`, `fig4c`, `fig4f`), modest zonation conservation (`D1 R^2 = 0.081`, `D2 R^2 = 0.068`, `fig4g`), human `GHSR` vs. mouse `TRHR` (`fig4h`), `RXFP1`/`OTOF` (`fig4di`), and human `TH` vs. mouse `OPRM1` (`17` shared striosome genes, `fig4i`).
- **GWAS risk, opioids, and chronic clozapine (Figure 5):** MAGMA (`Data S11`, `30/124` traits) links psychiatric/addiction risk to MSNs (`fig5a`). `OPRM1` shifts to human D1 outliers (`fig5bi`, max `-log10(FDR) = 58.66`). Chronic clozapine (`Data S12`) acts predominantly ventrally (`39` D1 / `38` D2 DEGs vs. `2`/`1` dorsally, `fig5c`; `FDR < 0.05` UpSet, `fig5d`).
- **Early-grade HD vulnerability, CAG expansion, and MSN de-repression (Figures 6-7):** HD modifiers (`MSH2`, `MSH3`) enrich in human dorsal MSNs (`fig6a`). In early-grade HD (`GSE327450` + `GSE327439`, `fig6d`), caudate shows D2/D1-striosome loss (`propeller` `6/6` stars), higher DEGs (`591` Cd vs. `245` NAc), and higher CAG expansion (`p = 0.0425`, `fig6e`) tracking DL-VM in D1 matrix (`rho = 0.94`, `fig6g`). Surviving MSNs enter a PRC2-compromised, `HOX`-high de-repressed state (`168` conserved markers; pooled Cd `36.2/3.2/60.6%`, NAc `78.0/3.8/18.2%`, `fig6f`), enriched above `140` CAG repeats (`~18%`, `fig7b`). Visium HD 19-class RCTD (`sigma = 0.21` PN / `0.25` HD, `fig7a`) reproduces MSN collapse (`68.9% -> 13.4%`; HD `Oligo 40.0%`, `Astro 36.0%`), `divisor='a'` Jones-Foster PCF confirms `HOX`-high clustering (`g(16 um) = 36.38`, `other = 6.31`), and de-repressed MSNs co-express `HSPA8`/`HSPH1` (`fig7ciii`), `HOXA-D` (`fig7d`), `SREBF2`/`TNRC6A`/`FAIM2`/`MOAP1` (`fig7e`), and `NEFL`/`UCHL1`/`PRNP` (`fig7fi`).

## Data

All recipes read flat files from `$RP_DATA_DIR`. `rp fetch` downloads all open files (`~14.3 GB`) for 28 open-data recipes (16 desktop on `~450 MB` tables + 12 cluster). The 13 human-atlas cluster recipes also read three controlled-access `.rds` objects (`10.97 GB`, `access = "controlled"` under SCORCH NeMO `nemo:col-aa012a9`, `https://assets.nemoarchive.org/col-aa012a9`; as of `2026-12-11`, restricted, license TBD / dbGaP `phs004675`, no download URLs—obtain via NeMO/dbGaP and place in `$RP_DATA_DIR`). Raw reads (`phs004675.v1.p1`) are never downloaded.

| Data ID | Filename in `$RP_DATA_DIR` | Format / Size | Contents & Schema Notes |
|---|---|---|---|
| `human_atlas_{allcells,msn,otherneurons}_rds` | `Atlas_allcells.rds`, `Atlas_MSN.rds`, `Atlas_otherneurons.rds` | Controlled `.rds` (10.97 GB) | Controlled-access NeMO `nemo:col-aa012a9` (restricted / license TBD / no URLs as of `2026-12-11`; place in `$RP_DATA_DIR`): 69-donor snRNA-seq (`671,495` all cells, `218,761` MSNs, `23,509` non-MSNs; `36,601` genes). Read via `_rds_reader.py`. |
| `data_s2` | `1-s2.0-S0092867426009335-mmc3.zip` | ZIP (`.xlsb`, 90.7 MB) | `cell_14648_mmc3.xlsb`: `Donor` (`n = 69`), `Sample` (`n = 109`), and subtype pseudobulk `logCPM` (row 1 `Age`, genes from row 9). Read via `python-calamine`. |
| `data_s3` | `1-s2.0-S0092867426009335-mmc4.xlsx` | Excel (18.5 MB) | Human marker genes/pathways across 21 subtypes (row 22 `Exc-SLC17A7/FAT2` omitted) + `pan-MSN DEGs`. `log2FC > 2` gives `130` D1o, `113` D2o, `431` CHAT markers. |
| `data_s4` | `1-s2.0-S0092867426009335-mmc5.xlsx` | Excel (28.1 MB) | Human aging (`coef == "age"`, no `pmi` rows) across 6 conserved MSN + 4 glial subtypes (`gene`, `log2FoldChange`, `padj`, `logCPM`). |
| `data_s5` | `1-s2.0-S0092867426009335-mmc6.xlsx` | Excel (27.3 MB) | Subcluster DEGs and pathways (`P31` D1 interface, `P32` D1/3 granular, `P33` CHAT interneurons). |
| `data_s6` | `1-s2.0-S0092867426009335-mmc7.xlsx` | Excel (0.3 MB) | Matrix `CNR1`-`CRYM` regressions (Tabs `4`/`5`: `1,250` genes after rescuing Excel dates `45718->MARCH2`, `45726->MARCH10`) and pathways (Tab `8`). |
| `data_s7` | `1-s2.0-S0092867426009335-mmc8.xlsx` | Excel (17.3 MB) | Paired Pt vs. NAc DEGs across 12 neuron subtypes (`--ruv 0`, `DESeq2_log2FC > 0` = dorsal) + `CPM0.1` matrix sheets (Tabs `15`-`16`, `--ruv 3`). |
| `data_s8`, `data_s9` | `...mmc9.xlsx`, `...mmc10.xlsx` | Excel (39.1 MB) | Mouse markers (`Data S8`, 12 types) and human-vs.-mouse DEGs (`Data S9`; **`gene` stores `"HUMAN Mouse"` pairs**—split on whitespace). |
| `data_s10` | `1-s2.0-S0092867426009335-mmc11.xlsx` | Excel (16.5 MB) | Cross-species orthologs (`1`), `CNR1`-`CRYM` (`2`,`3`), matrix DV (`4`), D1 striosome (`6`), D1 outlier (`8`, negate `log2FC`, impute `NA -> 0`). |
| `data_s11` | `1-s2.0-S0092867426009335-mmc12.xlsx` | Excel (0.1 MB) | MAGMA GWAS (`124` traits x `24` cols; `30` main-figure traits). **Row-sort defect in `P`/`BH_FDR`—see Guardrails.** |
| `data_s12`, `data_s13` | `...mmc13.xlsx`, `...mmc14.xlsx` | Excel (18.4 MB) | Mouse clozapine DEGs/pathways (`Data S12`; `5C` `|log2FC|>1`, `5D` `FDR<0.05`) and 17 HD modifiers x 28 cols (`Data S13`, 2-row header). |
| `data_s14`, `data_s15` | `...mmc15.xlsx`, `...mmc16.xlsx` | Excel (44.2 MB) | Early-grade HD pseudobulk DEGs/CAG correlations (`Data S14`) and de-repressed MSN markers/HOX correlations (`Data S15`). |
| `omnipath_cellchatdb_interactions_20250813` | `omnipath_webservice_interactions__20230728-20250813.tsv.xz` | TSV.XZ (25.4 MB) | Immutable CC-BY-4.0 OmniPath archive (`1,906` curated human CellChatDB protein-signaling pairs) for clean-room `fig2b` approximation. |
| `gse294239_annotation`, `gse294239_raw_tar`, `gse152058_r62_*` | `GSE294239_annotation.h5ad`, `GSE294239_RAW.tar`, `GSE152058_R62_snRNA_processed_*` | `.h5ad`/TAR/MTX (3.25 GB) | Mouse annotation (`689,862` nuclei, `backed="r"`) + `26` DS/VS `.h5` & `8` Lee et al. WS controls for `fig4a`/`fig4b`. |
| `gse327439_repeat_sizing`, `score_gene_sets` | `GSE327439_percell_repeat_sizing.csv.gz`, `score_gene_sets.xlsx` | CSV.gz/Excel (1.8 MB) | `26,468` PacBio *HTT* CAG calls (filter `disease_state=='HD_Grade0/1'` alone or `Comparison_group in {'HD_Cd','HD_NAc'}` after join) + author gene sets (open with `openpyxl read_only=True` + `ws.reset_dimensions()`). |
| External GMTs & Tables | `wertz2020`, `justice2025`, `msigdb_gobp`, 3 offline Enrichr GMTs | Excel/GMT (19.5 MB) | Static `fig7ciii`, `fig6f`, and `fig7e` modifier/pathway libraries (`N = 20,000` Fisher + BH). |
| `gse327450_{allcells,msn}_rds` | `GSE327450_Allcells.rds`, `GSE327450_MSN.rds` | Seurat v5 `.rds` (5.71 GB) | Early-grade HD + PN snRNA-seq (`304,740` all cells, `18,613` `NA`; `60,434` MSNs; GEO uses `donor`, `Class`, `D1/D2 shell MSN`). |
| `gse337131_{pn,hd}_008um_h5ad` | `GSM9848653_BG_14_008um.h5ad`, `GSM9848654_BG_13_008um.h5ad` | `.h5ad` (4.98 GB) | Visium HD 8-um caudate (`678,741` PN, `684,830` HD bins, `in_tissue==1 & nCount>25`; `8 um/bin`). Score found-only `colMeans(log1p(counts[found]))`. |

## Recipes

All 41 recipes are standalone MIT PEP 723 Python scripts (`uv run --script`, zero R): 28 open-data recipes (16 desktop in 2-12 s under 2 GB RAM; 12 cluster on 16-48 GB RAM) plus 13 cluster recipes (16-64 GB RAM) requiring controlled-access NeMO `.rds` objects in `$RP_DATA_DIR`. Non-computational panels and un-deposited `6B` are inventoried in `figures.toml`.

| Recipe | Panel | Summary & Key Outputs | Environment |
|---|---|---|---|
| `fig1b` | Figure 1B | Human MSN UMAP (`218,761` nuclei, `9` types / `10` subtypes) | Cluster (16 GB) |
| `fig1c` | Figure 1C | Human non-MSN UMAP (`23,509` nuclei, `21` subtypes, 31-subcluster legend) | Cluster (16 GB) |
| `fig1d` | Figure 1D | Complete `1D(i-vi)`: `22` subtypes (`242,270` nuclei), `38`-gene dot plot, DV bias, markers, `16` pathways | Cluster (32 GB) |
| `fig1e` | Figure 1E | `7` rare subtypes x `50` markers across Age/PMI (`pydeseq2`) and Sex/Source (`log2(CPM+1)`) | Cluster (32 GB) |
| `fig1f` | Figure 1F | `1,406` age genes, 69-donor `JPH1`/`ANKRD33B` trajectories, OxPhos Complex I-V heatmap | Desktop (2 GB) |
| `fig2aii` | Figure 2A(ii) | PN caudate Visium HD D1/D2 outlier MSN pie & ROI somata | Cluster (16 GB) |
| `fig2b` | Figure 2B | Clean-room OmniPath L-R approximation (`ChAT` `#1` combined), `19x21` dot plot, `CRH+CRHR2+` UMAP | Cluster (64 GB) |
| `fig2c` | Figure 2C | Striatal islands: `D1 interface` (`HTR4`/`CHST9`) & `D1/3 granular` (`VIP`/`HGF`) UMAPs, `P31`/`P32`, dots | Cluster (32 GB) |
| `fig2ei` | Figure 2E(i) | `CHAT` subcluster UMAPs (`860` `DRD2`, `220` `PTH2R`) & `Data S5` `P33` 9-pathway strip | Cluster (16 GB) |
| `fig2eii` | Figure 2E(ii) | `CHAT` `GNRH1`/`ADCYAP1` snRNA UMAPs + Visium HD caudate maps, ROIs & pie | Cluster (16 GB) |
| `fig2f` | Figure 2F(ii) | 10-gene dot plot (`log2(CPM+1)`, `% Exp.`) comparing `CHAT-NGFR` (`165`) vs. `CHAT Int` (`1,080`) | Cluster (16 GB) |
| `fig3ai` | Figure 3A(i) | Human MSN `CNR1 - CRYM` UMAP (15-NN display, raw metrics) with dorsal/ventral inset | Cluster (32 GB) |
| `fig3b` | Figure 3B | Smoothed (`15,000/4,000`, 600-bin) 1,250-gene heatmap (`455` DL + `795` VM) across `156,892` matrix MSNs | Cluster (32 GB) |
| `fig3c` | Figure 3C | 11 `CNR1`-`CRYM` DL-VM gradient pathways in D1 and D2 matrix MSNs | Desktop (1 GB) |
| `fig3d` | Figure 3D | Paired Pt vs. NAc DEGs (`|log2FC| > 1`) + Landau harmonic-mean *p* across `21` subtypes | Cluster (32 GB) |
| `fig3e` | Figure 3E | 10-neuron putamen vs. NAc DEG UpSet (top 19 intersections, 24 callout genes) | Desktop (1 GB) |
| `fig3f` | Figure 3F | 16 opioid genes across 10 neuron types (`Data S7` `--ruv 0` vs. printed `--ruv 3`) | Desktop (1 GB) |
| `fig3g` | Figure 3G | 8 feeding/reward receptors across `6` dorsal + `8` ventral MSNs (`112` dots, `15` stars, `6` rings) | Cluster (24 GB) |
| `fig4a` | Figure 4A | Mouse 50-PC PCA (`27,805` genes) + 20-block `Sample` Harmony + Scanpy UMAP (`91.2%` purity) | Cluster (32 GB) |
| `fig4b` | Figure 4B | Mouse nuclei counts, paired `n = 7` DS/VS bias, human-vs.-mouse DEGs, markers | Desktop (2 GB) |
| `fig4c` | Figure 4C | 22-bar cross-species DEG UpSet (`|log2FC| > 4`) across 12 homologous neuron types | Desktop (1 GB) |
| `fig4di` | Figure 4D(i) | Cross-species D1 outlier vs. matrix enrichment scatterplot (19 callouts) | Desktop (1 GB) |
| `fig4f` | Figure 4F | Species-divergent expression of 10 neurotransmitter receptors across 12 subtypes | Desktop (1 GB) |
| `fig4g` | Figure 4G | Cross-species `CNR1`-`CRYM` zonation slopes (`D1 R^2 = 0.081`, `D2 R^2 = 0.068`) | Desktop (1 GB) |
| `fig4h` | Figure 4H | Cross-species ventral enrichment of 12 neuropeptide receptors (`GHSR`, `TRHR`) | Desktop (1 GB) |
| `fig4i` | Figure 4I | Cross-species D1 striosome vs. matrix identity (`17` shared genes, `TH`, `OPRM1`) | Desktop (1 GB) |
| `fig5a` | Figure 5A | MAGMA GWAS risk across 30 traits x 24 signatures (Hungarian `P`/`BH_FDR` alignment) | Desktop (1 GB) |
| `fig5bi` | Figure 5B(i) | Cross-species `OPRM1`, `OPRD1`, `OPRK1`, `OPRL1` dot plot (max `58.66`) | Desktop (1 GB) |
| `fig5c` | Figure 5C | Chronic clozapine DS vs. VS DEG heatmap across 11 mouse cell types (`|log2FC| > 1`) | Desktop (1 GB) |
| `fig5d` | Figure 5D | Ventral MSN chronic clozapine UpSet (`FDR < 0.05`) & 7 pathways | Desktop (1 GB) |
| `fig6a` | Figure 6A | 17 HD genetic modifiers x 28 striatal cell-type, compartment, species, age columns | Desktop (1 GB) |
| `fig6d` | Figure 6D | Early-grade HD `Allcells` and `MSN` UMAPs with subregion, disease, and *HTT* alleles | Cluster (16 GB) |
| `fig6e` | Figure 6E | Pure-Python `propeller` loss, corrected `Data S14` + `PyDESeq2` DEGs, CAG & EI | Cluster (32 GB) |
| `fig6f` | Figure 6F | De-repressed MSN UMAPs, pooled/donor-mean bars, Cd/NAc Venn, offline Enrichr | Cluster (16 GB) |
| `fig6g` | Figure 6G | D1 matrix `<140` CAG correlations, DL-VM scatter (`rho = 0.94`), binomial spline GAM | Cluster (16 GB) |
| `fig7a` | Figure 7A(i-iv) | 6-donor 19-class `GSE327450` RCTD, MSN/HOX ROIs, `divisor='a'` PCF `g(r)`, D1-D2 bias | Cluster (48 GB) |
| `fig7b` | Figure 7B | Single-cell CAG vs. `counts`-layer HOX score (`18.03%` at `>=140`), 4-group heatmap | Cluster (16 GB) |
| `fig7ciii` | Figure 7C(iii) | Wertz/GO:0006457/Justice modifier Venns & `HSPA8`/`HSPH1` ROI2 maps | Cluster (16 GB) |
| `fig7d` | Figure 7D(i-ii) | 38-gene chromosomal `HOXA-D` grids in snRNA-seq (`n = 3`) & Visium HD | Cluster (16 GB) |
| `fig7e` | Figure 7E | Joint snRNA & spatial `HOX`-correlation volcanoes, 4-set UpSet, `FAIM2`/`MOAP1` | Cluster (16 GB) |
| `fig7fi` | Figure 7F(i) | Visium HD HD-caudate ROI2 spatial maps of `HOX`, `NEFL`, `UCHL1`, and `PRNP` | Cluster (16 GB) |

## Guardrails

- **Replicate unit is always donors or mice, never nuclei.** Use donor/mouse pseudobulk (`n = 69` human atlas, `n = 18` paired Pt-NAc, `n = 3` HD vs. `n = 3` PN, `n = 7` paired DS/VS mice). On `Atlas_allcells.rds` CSC matrices, slice columns before rows and release the `.rds` object (`del obj; gc.collect()`) before multi-CPU `pydeseq2` to stay under 24 GiB RAM.
- **Human atlas metadata & visual display notes.** Library `240229Kel_30` is `NNTC712` in `.rds` vs. `MHBB712` in `Data S2`, and optional `.h5ad` retains `D1/D2 shell/OT MSN` names. In `Data S6` Tab 5, rescue Excel dates `45718->MARCH2` and `45726->MARCH10`. Because the Figure 3A(i) plotting script is unreleased, `fig3ai` displays 15-NN locally smoothed `CNR1 - CRYM` scores (`[-2, 2]`) and unshuffled Seurat cell order on the dorsal/ventral inset (chosen by visual match to print; all metrics report raw single-nucleus scores). `fig3b` breaks `CNR1 - CRYM == 0` ties (`21,710` cells) randomly and uses `window = 15,000, sd = 4,000` with 600-bin block averaging across all `156,892` combined matrix MSNs (vs. `trajectory.R`'s single-subtype `5,000 / 1,000` example).
- **Dissection, sign, and spatial-estimator guardrails.** Human donors do not all contribute every region (`39` NAc, `45` Pt, `8` Cd); never pool whole-striatum mouse controls into `DS` vs. `VS`; human `TAC3` maps to mouse `Th`. In `Data S7`, raw dorsal vs. ventral `logCPM` can disagree in sign with paired `DESeq2_log2FC` (`CALCR` in D1/D2 matrix is ventral `-2.12`/`-2.27`, `***`, despite higher raw dorsal `logCPM`). In `GSE327450_Allcells.rds`, drop `18,613` `NA` nuclei and re-attach `GSE327450_MSN.rds` labels across all 6 donors for 19-class RCTD. Use `counts`-layer `colMeans(log1p(counts[found]))` on `fig2aii`/`fig2eii`/`fig6g`/`fig7a`/`fig7b` (`data`-layer on `fig7e`; `Figure 2A(ii)` legend uses `Data S3` `log2FC > 2` vs. `score_gene_sets.xlsx` `> 1`). In `fig7a`, use single-estimator `divisor="a"` Jones-Foster PCF on `win_all` (`spatstat.explore` `3.2-7`/`3.7-0`/`3.8-3` confirmed no single setting hits both `33.8` and `2.9`).

### Known Discrepancies (Synced 1:1 with `targets.toml` `kind = "discrepancy"`)

All 65 documented discrepancies between printed figures/tables and deposited open files are tracked as `kind = "discrepancy"` (`required = false`) in `targets.toml`:

| Recipe | Metric(s) | Printed / Published | Open-Data Value & Root Cause |
|---|---|---|---|
| `fig1d` | `chat_ngfr_dlogcpm_gt4`, `d2_tafa1_dlogcpm_gt4`, `tac3_int_dlogcpm_gt4`, `dv_bias_exact_star_matches_of_22`, `exc_slc17a7_fat2_markers_cpm10_dlogcpm4` | `CHAT-NGFR ~87`, `D2-TAFA1 ~9`, `TAC3 ~112`, row 22 `~45`; `22/22` stars; colorbar `0,3,9,6` | `Data S3` `ΔlogCPM > 4` (`FDR < 0.05`) gives `74`, `0`, `131`; row 22 (`Exc-SLC17A7/FAT2`, omitted from `Data S3`) gives `141` (`139` paired `pydeseq2` `ΔlogCPM > 4`, `78` `log2FC > 4 & CPM >= 10`) vs. `~45` print (cause not identified). Donor-level Mann-Whitney (`48` D vs. `39` V) matches `21/22` stars (`Exc-SLC17A6/TCF7L2 p = 0.0321` vs. `n.s.`). Colorbar rendered monotonic `0,3,6,9`. |
| `fig1e` | `PMI` heatmap row (visual) | Strong `-5..+5` `PMI` stripes & `D1/3`/`CHAT` gray `NA` | Across 5 `pydeseq2` variants on deposited counts, `PMI` gives `0/50` top markers `> 3` (`max 1.46-1.84`; `Age` matches `Data S4` at `r=0.959`/`0.996`); `Data S4` omits `PMI`, cause not identified. |
| `fig2aii` | `pie_d1o_pct`, `pie_d2o_pct`, `pie_d1o_pct_score_xlsx_lfc1_cutoff002` | `5.0%` D1o, `0.8%` D2o | Found-only average on `Data S3` `log2FC > 2` at `> 0.02` gives `7.91%` / `2.79%` (`3.88%`/`0.57%` at `> 0.03`); `score_gene_sets.xlsx` `log2FC > 1` gives `32.16%`. Exact printed list/cutoff not deposited. |
| `fig2b` | `chat_ngfr_in_strength`, `exc_slc17a6_out_strength`, `exc_slc17a6_in_strength`, `d2_outlier_in_strength`, `inh_gabaergic_in_strength`, `tac3_interneuron_in_strength`, `inh_gabaergic_out_strength`, `tac3_interneuron_out_strength`, `d2_striosome_in_strength`, `d1_striosome_out_strength`, `d1_interface_out_strength`, `sst_npy_interneuron_in_strength`, `d1_striosome_in_strength`, `d2_matrix_in_strength`, `chat_interneuron_out_strength`, `ctx_excitatory_out_strength`, `d1_outlier_crh_crhr2_double_pos_pct` | Tick-calibrated bar (`0..0.226`): `CHAT-NGFR` in `0.219`, `ChAT` out `0.187`, `Exc` out `0.113`/in `0.094`, `D2o` in `0.097`, `Inh` in `0.090`/out `0.094`, `TAC3` in/out `0.052`, `SST` in `0.110`, etc.; `~10%` `CRH+CRHR2+` | Clean-room OmniPath protein-interaction approximation differs `> 0.025` on 16/38 cells vs. R `CellChat v2.1.0` (`CHAT-NGFR` in `0.0805`, `ChAT` out `0.1604`, `Exc` out `0.0212`/in `0.0169`, `D2o` in `0.0266`, `Inh` in `0.0224`/out `0.0358`, `TAC3` in `0.1123`/out `0.0087`, `D2s` in `0.0647`, `D1s` out `0.1026`/in `0.0083`, `D1i` out `0.0232`, `SST` in `0.0788`, `D2m` in `0.0543`, `CTX` out `0.0189`; cause not identified). Binary `CRH+CRHR2+` is `7.33%` (`835/11,386`, `7.37%` raw `.h5ad`) vs. `~10%` text (cause not identified). |
| `fig2c` | `n_bot_pathways_verified_s5_p32` | `5` D1/3 granular pathways | Deposited `Data S5` `P32` contains `4/5` pathways and omits `GO:0098982` (cause not identified from deposited tables and Methods). |
| `fig2ei` | `n_printed_pathways_present_in_data_s5_p33`, `data_s5_p33_go0001653_signed_mlog10q`, `data_s5_p33_wp4540_signed_mlog10q` | `9` pathways; `GO:0001653` magenta (`-2.4`); `WP4540` green (`+2.0`) | Deposited `Data S5` `P33` has `6/9` pathways (omits `GO:0048846`/`0044331`/`0098982`), enriches `GO:0001653` in `CHAT-PTH2R` (`+2.43`), and gives `WP4540 = -0.525` (`n.s.`); cause not identified from deposited tables and Methods. |
| `fig2eii` | `n_chat_markers_vs_printed_479`, `pie_adcyap1_only_pct`, `pie_gnrh1_only_pct`, `pie_both_pct`, `pie_neither_pct` | `479` CHAT genes; `12.2 / 22.2 / 6.7 / 58.9%` | Coupled slices from `Data S3` `log2FC > 2` (`351/431` in `GRCh38-2024-A`, `n=1,069` bins): `10.48 / 17.96 / 5.43 / 66.14%`; `479` reflects pre-revision `Data S3`. |
| `fig3ai` | `d1_tafa1_all_mean` | `D1-TAFA1` blue left / pink right (`~+0.20`, `44%` blue) | Deposited `Atlas_MSN.rds` scores `D1-TAFA1` uniformly blue (`-0.3912` across `6,395` nuclei); cause not identified. |
| `fig3d` | `chat_ngfr_paired_neglog10_hmp` | `CHAT-NGFR HMP ~9.3`; caption `log2FC > 0.5` | Both paired (`n=3`) and unpaired `pydeseq2` (and R `DESeq2`) yield `0.0` (`0` DEGs; cause not identified). Colorbar/shading follow `|log2FC| > 1`, not caption `0.5`. |
| `fig3f` | `n_visible_dots_data_s7` | `34` dots (`--ruv 3`) | `Data S7` Tabs 1-10 were revised to `--ruv 0` (`46` dots = all `34` printed + `12` marginal); Tabs 15-16 retain `--ruv 3`. |
| `fig3g` | `d2_tafa1_npffr1_ventral_pct_expr` | Ventral `D2-TAFA1 NPFFR1 ~12%` (`~3.2`) | Deposited `Atlas_MSN.rds` (`593` ventral `D2-TAFA1` nuclei) gives `1.855%` (`1.478` LogCPM; `110/112` other dots match 1:1, `r=0.961`); cause not identified. |
| `fig4a`, `fig4b` | `n_nuclei_annotated`, `total_mouse_neuron_nuclei` | `167,273` mouse neurons | `GSE294239_annotation.h5ad` holds `180,526` pre-pruning control/vehicle neurons (`+7.9%`; `Sst.Npy` exact `1,976`). |
| `fig4b` | `wilcoxon_n7_reaches_three_stars` | `**`/`***` Wilcoxon (`n=7`) | Exact two-sided Wilcoxon on `n = 7` pairs has floor `p = 0.015625` (`*` max); paired *t*-test reproduces `**`/`***`. |
| `fig4g` | `printed_d1_r2_is_0068` | Green `R^2=0.068`, purple `0.081` | **Proven color swap:** `Data S10` shows `D1 R^2 = 0.081` (`0.299`) and `D2 R^2 = 0.068` (`0.219`); recipe displays corrected colors. |
| `fig5a` | `raw_data_s11_p_sheet_aligned_as_published`, `printed_colorbar_matches_raw_beta_std_scale` | Unaligned `P`/`BH_FDR`; colorbar `±0.5`/`±0.2` | `Data S11` `P`/`BH_FDR` sorted without moving `trait` (`raw r=0.192`); Hungarian `|BETA_STD|`-`Z` alignment restores 124/124 traits (`r>=0.9976`). Actual `BETA_STD` spans `-0.081..+0.117` (10x smaller than ticks). |
| `fig5bi` | `max_neg_log10_fdr` | Legend max `150` | Panel max in `Data S9` is `58.66` (`OPRM1` in `CHAT Int`); `ggplot2` autoscaled dot area while reusing `Figure 4F`'s legend icon. |
| `fig6d` | `allcells_total_nuclei`, `msn_rds_total_nuclei` | `305,179` / `60,438` | GEO `Allcells.rds` has `304,740` (`-439`, `18,613` `NA`); `MSN.rds` has `60,434` (`-4` HD NAc). |
| `fig6e` | `deg_d1_striosome_cd_printed_swap`, `deg_d1_matrix_cd_pydeseq2`, `n_repeat_sized_pan_msn`, `n_repeat_sized_pan_glia` | D1 strio `429/84`, D1 mat `362/28`; `1,763` MSN, `3,343` glia | **Proven printed row swap:** `Data S14`, markers, and `PyDESeq2` (`437` vs. `338`) show `D1 matrix = 429/84` and `D1 striosome = 362/28` (displayed corrected). GEO repeat counts: `1,756` MSN (`-7`), `3,340` glia (`-3`). |
| `fig6g` | `n_d1_matrix_lt140`, `per_nucleus_dlvm_cag_rho` | `n = 751`; `rho = 0.38` | GEO yields `748` (`-3`). `counts`-layer `DL-VM` matches y-axis `[-0.5,1.0]` (`rho=0.343`); `data`-layer gives `0.373` but halves y-axis. |
| `fig7a` | `hd_rctd_astro_pct`, `pn_rctd_msn_pct`, `pn_rctd_oligo_pct`, `pcf_hox_g_at_16um`, `pcf_hox_g_at_50um`, `pcf_other_g_at_16um` | HD `40.0%` Astro; PN `79.0%` MSN/`11.5%` Oligo; `g_hox=33.8/28.7`, `g_other=2.9` | 19-class RCTD (`sigma=0.21/0.25`, `95.8%`/`97.4%` agreement vs. R `spacexr`) gives HD `35.99%` Astro (R `36.58%`) and PN `68.93%` MSN (R `68.49%`), `17.74%` Oligo. `divisor='a'` PCF gives `g_hox=36.38/30.72` (`215 um` kink), `g_other=6.31`; cause not identified. |
| `fig7b` | `n_hd_repeat_sized_msns`, `bin_sum_40_1000` | `1,763` / `1,648` | Upstream GEO deposit delta: `1,756` HD MSNs (`-7`) and `1,642` in `[40, 1000)` (`-6`). |
| `fig7ciii` | `n_spatial_derep_s15_tab3`, `go_protein_folding_overlap`, `justice_hips_overlap` | `628` spatial; `27` GO; `18` HIPs | `Data S15` Tab 3 at `avg_logFC>0.05, padj<0.001` has `561` genes (`26` GO, `16` HIPs); `628` matches `padj<0.00207`. |
| `fig7e` | `upset_sp_derep_only_nonhox` | `528` non-HOX | `Data S15` Tab 3 spatial-only `528`-gene set includes `HOXA11`, so exact non-HOX count is `527`. |

## Answering new questions

### Well-supported analyses
- Reanalyze the 69-donor human striatal atlas (`Atlas_{allcells,MSN,otherneurons}.rds` via `_rds_reader.py` once placed in `$RP_DATA_DIR` from controlled NeMO `nemo:col-aa012a9` / dbGaP `phs004675`) for co-expression, subclustering, pseudobulk regressions, or `CNR1 - CRYM` queries.
- Query any human or mouse gene across open tables: aging (`Data S4`/`S2`), Pt-vs.-NAc bias (`Data S7`), species divergence (`Data S9`/`S10`), clozapine (`Data S12`), HD modifiers (`Data S13`), and Hungarian-aligned MAGMA GWAS (`Data S11`).
- Reanalyze open early-grade HD snRNA-seq (`GSE327450`), PacBio *HTT* CAG sizing (`GSE327439`), or 8-um Visium HD caudate (`GSM9848653`/`GSM9848654`).

### Unsupported analyses
- Automatic download of controlled-access NeMO/dbGaP human `.rds` objects or raw reads (`nemo:col-aa012a9` / `phs004675.v1.p1`), running MAGMA on new GWAS summary statistics, or re-quantifying microscopy and un-deposited bulk PCR (`Figure 6B`).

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
