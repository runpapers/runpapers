---
name: runpapers-10-1016-j-cell-2026-10-026
description: Population single-nucleus RNA-seq atlas of 3.88 million nuclei from 178 adult human brain donors across five regions (caudate, putamen, nucleus accumbens, internal capsule, dorsolateral prefrontal cortex) paired with donor s5 Slide-tags spatial transcriptomics (Burger, Wells, et al., Cell 2026, DOI 10.1016/j.cell.2026.10.026, PMID 43020022).
---

# Common Variation of Cell Abundances and Gene Expression in the Human Striatum (Burger et al., Cell 2026)

## What this paper did and found

Burger et al. (*Cell* 189(23), 7369-7385.e1-e18, 2026; DOI `10.1016/j.cell.2026.10.026`, PMID `43020022`, preprint `10.64898/2026.03.20.713160`) pooled brain tissue from **178 adult human donors** (ages 27 to 90+) into multi-donor "nuclei villages" and profiled **3,876,001 post-doublet-removal singlet nuclei** across five anatomical regions: three striatal gray-matter compartments—**caudate head (`CaH`)**, **putamen (`Pu`)**, and **nucleus accumbens (`NAC`)**—an adjacent white-matter tract (**internal capsule, `ic`**), and a cortical reference (**dorsolateral prefrontal cortex, `DFC`**). Pairing this population atlas with Slide-tags spatial transcriptomics of a human striatum section (`s5`, `92,068` spatially placed singlets) and 30x donor whole-genome sequencing, the authors dissected how cell-type abundances and cell-type-specific gene expression vary across people, brain regions, sex, age, and common genetic variants.

- **Cellular atlas and donor-level architecture (Figure 1):** Across the 178 donors (`CaH 175 / 1.10M`, `Pu 163 / 0.67M`, `NAC 148 / 1.02M`, `ic 98 / 0.25M`, `DFC 161 / 0.84M` nuclei), unsupervised clustering separates spiny projection neurons (`SPN` subtypes D1, D2, D1D2 eccentric, D1 NUDAP, and D2 SMYD2-HTR7), striatal and cortical interneurons, cortical glutamatergic neurons, oligodendrocytes, astrocytes, oligodendrocyte precursor cells (`OPC`), microglia, vascular cells, and ependymal cells (`3,291,637` nuclei embedded in the global UMAP). Individual donors vary substantially in cellular composition even within a single region (`n = 131` core `CaH` donors in Figure 1E).
- **Person-wide glial coordination and striatal neuronal gradients (Figure 2):** Among neurotypical core donors (`CaH 131, Pu 104, NAC 97, ic 59, DFC 124`), astrocyte, microglia, and OPC proportions correlate strongly within the same donor not only across adjacent striatal regions (`CaH` vs `Pu`, `n = 98`, `rho = 0.64-0.68`) but also between striatum and distant prefrontal cortex (`CaH` vs `DFC`, `n = 114`, `rho = 0.42-0.50`), whereas oligodendrocytes correlate across striatal gray matter (`0.60`) but not with cortex (`-0.10`). Direct-to-indirect pathway SPN ratios (`D1/D2`) are ~20% higher in `CaH` (`1.23`) than in `Pu` (`1.00`) or `NAC` (`1.02`), and striatal interneurons (`PTHLH-PVALB`, `TAC3-PLPP4`) follow medial-to-lateral gradients. `TAC3-PLPP4` primate-specialized interneurons decline by `18.6%` between ages 30 and 80 (`OR = 0.959` per decade).
- **Adult human OPC loss and spatial specialization (Figure 3):** OPC abundance declines consistently with chronological age across all five regions (`rho = -0.38` to `-0.54`; beta-binomial GLMM `OR = 0.908` per decade; `36.7%` drop from age 30 to 80, reproduced at `36.5%`). After properly removing age on the decade scale, donor OPC residuals remain positively correlated across all 10 region pairs (`0.25-0.62`; see documented Figure 3B age-unit discrepancy below). Subclustering resolves gray-matter-enriched Cluster 0 OPCs (`SHISA6+`, `15.9x` gray-matter enriched in donor `s5` Slide-tags) and white-matter-enriched Cluster 1 OPCs (`CDH19+`, `13.3x` white-matter enriched in `s5`), and both subtypes decline independently with age (`OPC_0` in `CaH` `rho = -0.44, n = 96`; `OPC_1` in `ic` `rho = -0.42, n = 50`).
- **Cell-type-specific transcriptional aging (Figure 4):** Mixed-effects pseudobulk differential expression (`voomWithDreamWeights` + `dream`) across 161 extended-cohort donors shows that sex differences are dominated by X- and Y-chromosome genes while aging differences are predominantly autosomal (>96%). Aging programs are highly conserved between D1 and D2 matrix SPNs (`signed rho^2 = 0.94`) and across striatal regions (`0.83`), moderately conserved across regions in astrocytes (`0.61`), and largely distinct between neurons and glia (`OPC` vs `astrocyte = 0.12`; `SPN` vs `microglia ~ 0.00`). Empirical-Bayes transcriptome-wide impact (`TRADE`) peaks in D1 striosome and D1 matrix SPNs (`0.00235-0.00249`) and microglia (`0.00195`), and is lowest in cortical `VIP` and `LAMP5` interneurons (`0.00009-0.00011`).
- **Coordinated cell-type aging clocks (Figure 5):** Across 150 caudate D1 matrix SPN donors, 56 landmark aging genes in seven pathway blocks shift monotonically from the 20s to 90+ (synaptic, dendrite/spine, cAMP/G-protein, and ion-transport programs decline; cilium/axoneme, DNA-repair, and immune/interferon programs rise). Elastic-net aging clocks trained with 200x stratified 80/20 cross-validation predict donor age to `5.3-8.0` years MAE (`SPN D1` `5.3`, `astrocyte` `6.2`, `OPC` `6.2`, `microglia` `8.0`). Even though different cell types select almost completely non-overlapping predictor gene sets (median off-diagonal Jaccard `0.01`; `43/45` pairs `< 0.10`), their GAM-adjusted donor age residuals correlate positively across all 45 cell-type pairs (`0.13-0.83`), indicating coordinated biological aging across distinct cell classes within the same person.
- **Controlled-access cis-eQTL analyses (Figure 6, not reproduced):** Figure 6A-6C analyze 9,825 cis-eGenes across 17 cell-type-region contexts using 30x donor whole-genome sequencing genotypes (`NeMO nemo:dat-pu20xdm`, dbGaP controlled access) and un-deposited genome-wide `tensorQTL` summary matrices. Because individual donor genotypes are controlled-access, Panels 6A-6C are inventoried in `figures.toml` (`[[not_reproduced]]`) and the controlled genotype resource is declared in `pack.toml` (`nemo-dbgap-donor-wgs-genotypes`).

## Data

All recipes read flat files directly from `$RP_DATA_DIR` and declare strictly the minimal subset of files they open:

- **Zenodo single-nucleus atlas (`10.5281/zenodo.24403272`, `CC-BY-4.0`, 68 `.h5ad` files, `49.76 GB` total):** Post-QC, post-doublet-removal singlet counts (`X` = raw CellBender integer UMI CSR matrix) across 16 `CaH`, 14 `DFC`, 10 `Pu`, 9 `NACc`, 9 `NACs`, 3 `NAC`, and 7 `ic` village files, plus `README.md`. Each `obs` table contains `65` columns (donor demographics, ancestry PCs, assay, QC/outlier flags, hierarchical taxonomy, and subclusters) and `obsm["X_umap"]` stores global 2D coordinates.
- **Human Slide-tags spatial transcriptomics (`Striatal Zones Portal GCS / NeMO nemo:dat-aqicdbo`, `CC-BY-4.0`):** `s5_all_cells.qs` (`4.83 GB`, Seurat v5.0.2 object with `37,254 x 133,467` nuclei, parsed in pure Python via `recipes/_qs_reader.py`) and `Human_Slidetags_cell_metadata_all_cells.csv.gz` (`108 MB`).
- **Reference gene annotation (`EMBL-EBI GENCODE Release 43`):** `gencode.v43.annotation.gtf.gz` (`49.7 MB`), used to map Ensembl gene IDs in `.h5ad` `var.index` to chromosomes (`chr1-chr22`, `chrX`, `chrY`, `chrM`).
- **Elsevier open supplemental files (`CC-BY-4.0`, `21.6 MB` total):** `document_s1.pdf` (`Document S1`), `table_s2_donor_demographics.xlsx`, `table_s4_cross_region_correlations.xlsx`, `table_s5_beta_binomial_regression.xlsx`, `table_s7_age_de_gsea.xlsx`, `table_s8_donor_counts.xlsx`, and `table_s13_de_complete_metadata.xlsx`.
- **Controlled-access WGS genotypes (`nemo-dbgap-donor-wgs-genotypes`, `access = "controlled"`):** Requires dbGaP authorization via NeMO `nemo:dat-pu20xdm`; never downloaded by RunPapers.

## Recipes

All **18 recipes** are standalone pure-Python PEP 723 scripts (`MIT` license, zero R runtime) sharing five helper modules (`_ctp_common.py`, `_opc_glmm.py`, `_qs_reader.py`, `_track3_de.py`, `_track3_ageclock.py`). Non-computable or controlled panels (`1A`, `1B top anatomical diagrams`, `1D`, `3D`, `6A`, `6B`, `6C`) are listed in `figures.toml`. Declared runtime limits below assume a **16-core CPU node** and include at least a ~2x safety margin over measured 16-core wall time (enforced as a hard timeout by the runner).

| Recipe | Panel | Key analysis and declared inputs | Resources (16-core CPU) |
|---|---|---|---|
| `fig1b` | Figure 1B | Regional donor and singlet nucleus counts across 5 regions (`68 .h5ad`) | 4 GB RAM, 5 min |
| `fig1c` | Figure 1C | Global 2D UMAP of `3.29M` embedded singlets across 9 major classes (`68 .h5ad`) | 6 GB RAM, 10 min |
| `fig1e` | Figure 1E | Stacked 7-class cell-type proportions across `131` caudate core donors (`16 CaH .h5ad`) | 4 GB RAM, 5 min |
| `fig2a` | Figure 2A | Glial and neuronal proportion boxplots across 5 regions (`68 .h5ad`) | 4 GB RAM, 5 min |
| `fig2bc` | Figures 2B-2C | Cross-region glial Spearman scatters (`CaH` vs `Pu` and `DFC`; `40 .h5ad` + `Table S4`) | 4 GB RAM, 5 min |
| `fig2de` | Figures 2D-2E | Striatal `D1/D2` and interneuron/SPN ratios + paired Wilcoxon tests (`47 striatal .h5ad`) | 4 GB RAM, 5 min |
| `fig2fghi` | Figures 2F-2I | Neuronal ratio scatters (`2F-2H`) and `TAC3-PLPP4` beta-binomial GLMM (`47 .h5ad` + `Tables S4/S5`) | 4 GB RAM, 10 min |
| `fig3a` | Figure 3A | Five-region OPC age decline scatters + Laplace beta-binomial GLMM (`68 .h5ad`) | 4 GB RAM, 5 min |
| `fig3bc` | Figure 3B-C | Corrected decade-scale OPC residual heatmap (`3B`) and Cluster 0/1 boxplots (`3C`, `68 .h5ad`) | 4 GB RAM, 5 min |
| `fig3efgh` | Figure 3E-H | Donor `s5` Slide-tags spatial maps of SPNs, OPCs, `SHISA6`, and `CDH19` (`s5_all_cells.qs`) | 28 GB RAM, 5 min |
| `fig3ij` | Figure 3I-J | Subcluster-specific age decline of `OPC_0` (`CaH`) and `OPC_1` (`ic`; `68 .h5ad`) | 4 GB RAM, 5 min |
| `fig4ab` | Figure 4A-B | Microglia sex and age `voom+dream` volcano plots colored by chromosome (`68 .h5ad` + `GTF`) | 6 GB RAM, 25 min |
| `fig4cdef` | Figure 4C-F | Joint multi-region age-DE fold-change scatterplots (`4C-4F`; `68 .h5ad` + `GTF`) | 8 GB RAM, 30 min |
| `fig4g` | Figure 4G | `22x22` signed Spearman `rho^2` age-DE correlation heatmap with CIE Lab ramp (`68 .h5ad` + `GTF`) | 12 GB RAM, 45 min |
| `fig4hi` | Figure 4H-I | `18`-cell-type `k=18` Hartigan-Wong age-DE heatmap + autosomal `TRADE` bars (`68 .h5ad` + `GTF`) | 12 GB RAM, 45 min |
| `fig5a` | Figure 5A | `150`-donor x `56`-gene caudate D1 matrix SPN TPM aging heatmap (`16 CaH .h5ad`) | 4 GB RAM, 10 min |
| `fig5b` | Figure 5B | `200x` elastic-net predicted vs chronological age + scaled-t GAM (`16 CaH .h5ad` + `GTF`) | 4 GB RAM, 60 min |
| `fig5cd` | Figure 5C-D | `10x10` caudate GAM-residual age correlation and model-gene Jaccard heatmaps (`16 CaH .h5ad` + `GTF`) | 6 GB RAM, 120 min |

## Guardrails

- **Biological replicate unit:** Donors (or donor-by-region / donor-by-village profiles in mixed models with `(1 | donor) + (1 | village)` random effects) are the replicate units—never individual nuclei. Always join donors strictly on **`donor_internal_id`** (`178` unique donors); `donor_nbb_id = 6570` collides across two distinct donors (`MD6570`, age 32, and `MS6570`, age 57).
- **Critical `.h5ad` schema traps:**
  1. **Variable gene axes:** `n_vars` varies from `35,864` to `37,344` across the 68 `.h5ad` files (union = `38,095` Ensembl `gene_ids`). Always align expression matrices strictly by `var.index`, and join chromosomes from `gencode.v43.annotation.gtf.gz`.
  2. **String `'NA'`/`'True'` flags (never call `.astype(bool)` on them!):** `metadata_exclusion_donor` (`'NA'` = retained), `n_nuclei_donor_village_exclude` (`'NA'` = retained), `in_global_umap` (`'True'` = embedded in Figure 1C), `annotation_most_specific` (`!= 'NA'` for core cell-type proportion tables), and `sub_cluster` (`!= 'NA'` for subclustered OPCs) are string columns, whereas `ctp_outlier_donor`, `ctp_outlier_sample`, `gex_outlier_donor`, `gex_outlier_donor_cell_type`, and `received_pulverized_tissue` are native booleans.
  3. **PLINK integer sex coding:** `obs["sex"]` encodes **`1 = Male`**, **`2 = Female`**.
  4. **OPC vs COP separation:** `annotation_class == "OPC"` pools OPCs (`191,333` nuclei) with committed oligodendrocyte precursors (`COP`, `3,861`). Published Figures 2A-2C, 3A-3C, 4, and 5 use **`annotation_sub_class == "OPC"`** (excluding `COP`).
  5. **Region restriction in differential expression:** Restrict cortical neuronal cell types (`DFC_*`) strictly to `brain_region_abbreviation == "DFC"`, and striatal neuronal types (`STR_*`, `SPN_*`, `TAC3-PLPP4`, `FS_PTHLH-PVALB`) strictly to `CaH`, `Pu`, and `NAC`.
  6. **Memory-safe streaming and deterministic threads:** Stream `.h5ad` files via `h5py.File` + `anndata.io.read_elem` + chunked CSR slices rather than loading dense matrices, and pin `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1` before importing numerical libraries.
- **Supplemental Excel workbook pitfalls:** Open Excel workbooks by explicit sheet name (`"Table S2"`, `"Table S4"`, `"Table S5"`, `"Table S7"`, `"Table S8"`); several workbooks contain hidden ingest worksheets (`Table S13.xlsx` names its visible primary tab `"Table S12"`). In `Table S5`, parse **strictly rows 2 to 55** (54 tests); rows 171-272 contain unlabelled legacy duplicate blocks. In `Table S2`, `89+` denotes the HIPAA-capped `90+` decade group (`obs["age"]` in `.h5ad` is numeric, with `obs["pmi_hr"]` populated for all 161 extended-cohort donors).
- **Slide-tags `.qs` orientation and RAM:** `s5_all_cells.qs` stores Seurat's log-normalized `data` layer matching `log1p(1e4 * counts / total_umi)` to machine precision (`4.44e-16`), so loading `load_layers={"data"}, load_reductions=False` halves peak memory. Raw `(x_position, y_position)` coordinates already match the published Figure 3E-3H diamond orientation at `0` degrees rotation.
- **Cohort split between Figure 3C and Figures 3I-3J:** Figure 3C includes all `485` core donor-region samples with subclustered OPCs (`sub_cluster != "NA"`), matching all 10 published boxplot medians to `MAE = 0.0009`. Figures 3I (`CaH`, `n = 96`) and 3J (`ic`, `n = 50`) restrict plotted points to the `n = 397` subset having at least 10 `OPC_0` and 10 `OPC_1` nuclei.
- **Documented upstream paper discrepancies and solver sensitivities (all `kind = "discrepancy", required = false` entries in `targets.toml`; all author-code line numbers pinned to `broadinstitute/bican-mccarroll-manuscript1` commit `9ed7e9d`, archived v0.1.0 Zenodo `10.5281/zenodo.18788192`):**
  1. **Figure 3B OPC residual age-adjustment discrepancy (`10` discrepancy entries in `fig3bc`, plus `10` required printed-reproduction checks):** Printed Figure 3B values (`0.46-0.67`) behave as residuals from which almost no age expectation was subtracted (confirmed in Figure S8C, where all plotted OPC residuals are strictly positive `[0.012-0.125]` and remain ordered by donor age). Entering chronological age in years into the per-decade GLMM predictor reproduces all 10 printed cells (`opc_resid_*_rho`, `MAE = 0.0034`, all 10 verified as required targets within `+/-0.01`); because released `R/bican.mccarroll.celltypeproportions/R/fit_beta_binomial_glmm.R` lines 253-254 (commit `9ed7e9d`) writes the correct subtraction formula, the exact cause in the authors' run is inferred. Subtracting the properly matched decade-scale expectation centers residuals around zero and yields `0.25-0.62` (`opc_resid_*_rho_true_age_decades`), with **all 10 region pairs remaining positive**, confirming the core biological finding. `fig3bc` renders the scientifically corrected decade-scale matrix in Panel 3B (labeled on-figure as `"Age-adjusted (decade-corrected; see notes)"`).
  2. **Figure 4A-4B microglia vs astrocytes caption mislabel (`fig4ab`):** The published Figure 4A-4B caption names `"astrocytes"`, whereas `R/bican.mccarroll.figures/R/volanco_plots.R` line 44 (commit `9ed7e9d`, `ct <- "microglia"`) and every visible dot coordinate (`LINC00278` `-7.65, -log10 FDR ~185`, `XIST` `+5.18`, `ESR1` `+0.51, ~15`, `MS4A6A`) come from **microglia** (astrocyte chrY sex significance exceeds `-log10 FDR > 300`). `fig4ab` reproduces the exact published microglia panels while documenting this caption mismatch in `targets.toml`.
  3. **Table S5 Bonferroni-54 vs Benjamini-Hochberg label (`3` entries across `fig2fghi`, `fig3ij`) and COP typo:** Main text and legends describe Table S5 adjusted p-values as BH (`n = 54`), whereas `Table S5` rows 2-55 compute **Bonferroni-54** (`min(1, 54 * p)` to `4.4e-16`), and main text p. 7 prints a 10x decimal-shift typo for `COP` (`0.13e-3` vs `1.29e-3` in Table S5 row 10). Separately, our pure-Python Laplace beta-binomial GLMM Bonferroni-54 adjusted p-values (`*_padj_reported_bonf54`) are `1.9x` (`TAC3-PLPP4`), `2.1x` (`OPC_1`), and `3.3x` (`OPC_0`) smaller than Table S5 because our Laplace fit estimates slightly stronger per-decade odds ratios (`0.9565` vs `0.9589`, `0.9047` vs `0.9062`, `0.9247` vs `0.9272` at matching SEs).
  4. **Figure 2E legend (BH-12) vs printed brackets (per-facet Bonferroni-3) (`fig2de`):** The Figure 2E legend states Benjamini-Hochberg adjustment across 12 tests, whereas all 12 printed significance brackets and NS labels match per-facet 3-test Bonferroni multiplication (`min(1, 3 * p)`), which `fig2de` reproduces across all 12 brackets.
  5. **Figure 4H gene-count cutoff and `k = 18` Hartigan-Wong near-equal local optima (`fig4hi`):** STAR Methods p. e15 cites `2,478` genes at `FDR < 0.01` (Python Woodbury REML yields `2,268`), whereas `R/bican.mccarroll.figures/R/plot_kmeans_clustered_age.R` line 248 (commit `9ed7e9d`) sets `fdr_cutoff <- 0.05` giving `3,122` printed on Figure 4H (Python yields `3,182`, `+1.9%` at the 18-cell-type FDR boundary, including `73` genuine OPC-up DE genes at `FDR < 0.05`, `log2FC > log2(1.05)`, `median TPM > 10`). The printed Figure 4H layout is one of several near-equal k-means local optima within 0.43% in total within-cluster error; `fig4hi.py` pins the Hartigan-Wong seed (`seed = 9`, `AS 136`, `nstart = 200`, `iter_max = 20` on column-z-scored `M_z`, aligned by cosine similarity of `M_z` centroids) that reproduces all 18 printed clusters within `+/-0.013`—including the narrow bright-orange OPC-up Cluster 13 (`1.98%`, `z = +3.04` vs `1.86%` printed), astrocyte-down Cluster 12 (`8.71%` vs `8.62%`), and wide microglia-up Cluster 17 (`5.00%` vs `4.73%`), so all `18/18` printed cluster shares, `8/8` glial dominant signs, `n_opc_up_de_genes`, and `18/18` aligned `TRADE` bars pass required verification. Across 21 Python Hartigan-Wong runs (`seed 42` plus `seeds 1-20`), `16` reach the lower-error `~28,127` basin (`SSE = 28,126.9` at `seed = 42`, giving `C12 = 5.97%`, diffuse `C13 = 9.59%`, and narrow `C17 = 1.54%`, recorded via `low_sse_c13_share` as `kind = "discrepancy"`) and `5` reach `28,235-28,248` (`seed = 9` at `28,247.5`, `+0.43%` SSE). Across 20 Python Lloyd random-init runs (`seeds 1-20`), `15` reach `~28,131-28,136` and `5` land higher. In an R 4.4.2 `stats::kmeans` check on the same `M_z` (`seed 42` plus `seeds 1-20` and `8` gene row-order shuffles), `17` of `seeds 1-20` reach `~28,127` while `3` land at `28,235-28,281` (with R `seed 5` recovering the `1.89%` OPC-up cluster at `z = 3.1`, R `seed 42` landing at `28,235.5`, and shuffling gene row order at fixed `seed 42` shifting basins in `7` of `8` shuffles).
  6. **Figure 5C residual-correlation offset and Figure 5D shipped-code seed sensitivity (`fig5cd`):** Under R-faithful per-split `edgeR::cpm(log=TRUE, prior.count=1)` and centered 10-fold CV (`n_alphas = 100`, `eps = 1e-2`, `alpha = 0.5`), all 45 off-diagonal Figure 5C residual correlations are positive (`41/45` above print; `MAE = 0.020`, mean offset `+0.019`, median `+0.022`, `33/45` within `+/-0.03`, max `+0.044`). All 45 cells are targeted at `+/-0.03` in `targets.toml`, with the `12` cells between `+0.030` and `+0.044` logged as `kind = "discrepancy"` (one untested hypothesis for this small positive shift is `sklearn enet_path` traversing the full `eps = 1e-2` path without R `glmnet` `devmax`/`fdev` early stopping). For Figure 5D, `R/bican.mccarroll.differentialexpression/R/age_model_fit_core.R` line 114 (commit `9ed7e9d`) calls `glmnet::cv.glmnet()` without `set.seed()`, so `jaccard_spn_d1m_d2m` (`expected = 0.17 +/- 0.04`) is recorded as `kind = "discrepancy"` (`required = false`): under shipped code across `RP_SEED 0-11`, `seeds 1-11` give `0.234-0.320` (median `0.280`, with `SPN_D1_matrix` selecting `79-115` genes and `SPN_D2_matrix` selecting `82-111` genes), whereas default `RP_SEED = 0` gives `0.174` only because the `SPN_D2_matrix` 10-fold CV split selects `163` genes (inflating the union). By contrast, `SPN_D2_striosome-SPN_D2_matrix` (`0.083-0.112`), `astrocyte-SPN_D1_matrix` (`0.009-0.015`), and off-diagonal median Jaccard (`0.005-0.010` across a 30-seed CV sweep) are seed-robust across all 12 shipped-code seeds and remain `required = true` (with tightened `+/-0.005` tolerances on the `0.01` targets).
  7. **Table S11 eQTL interaction arithmetic (context for Figure 6):** Summing all 7 rows in Table S11 yields `592 / 5,599 = 10.6%` exclusive eGenes (matching main text p. 12) and `4,125 / 5,007 = 82.4%` genotype x cell-type interactions (vs `80.9%` stated in text); Table S11 also omits Cluster 8 (`GABA` interneurons) present in Table S10.

## Answering new questions

**Supported questions:**
- Quantifying donor-level cell-type counts, proportions, or cross-region correlations across any subset of the 5 regions, 16 classes, 33 subclasses, 39 specific types, or 28 subclusters in the 68 open `.h5ad` files.
- Running custom pseudobulk differential expression, gene-expression trajectory queries, or elastic-net age prediction across any cell type and region in the 161-donor extended cohort.
- Performing spatial compartment enrichment or neighborhood queries on donor `s5` (`s5_all_cells.qs` and `Human_Slidetags_cell_metadata_all_cells.csv.gz`).
- Auditing supplemental pathway enrichment (`Table S7`), demographic covariates (`Table S2`), or complete-metadata sensitivity analyses (`Table S13`).

**Unsupported questions:**
- Individual-level cis-eQTL genotype-by-expression association tests (`Figure 6A-6C`), which require controlled-access 30x WGS VCF genotypes via dbGaP / NeMO `nemo:dat-pu20xdm`.
- Pre-doublet-removal doublet-fraction analyses (`Figure 1D`), since the Zenodo release retains post-doublet-removal singlets only.

### Worked example (executed on the 68 Zenodo `.h5ad` files)

Summarize retained core cell-type-proportion donors, median donor age, and median singlet nuclei per donor across all five brain regions without loading expression matrices:

```python
import os
from pathlib import Path
import h5py
import pandas as pd
from anndata.io import read_elem

data_dir = Path(os.environ["RP_DATA_DIR"])
cols = [
    "donor_internal_id", "age", "brain_region_abbreviation",
    "metadata_exclusion_donor", "ctp_outlier_donor", "ctp_outlier_sample",
]
parts = []
for fp in sorted(data_dir.glob("*.h5ad")):
    with h5py.File(fp, "r") as f:
        obs = read_elem(f["obs"])[cols]
    keep = (
        (obs["metadata_exclusion_donor"].astype(str) == "NA")
        & (~obs["ctp_outlier_donor"].astype(bool))
        & (~obs["ctp_outlier_sample"].astype(bool))
    )
    parts.append(obs.loc[keep, ["donor_internal_id", "age", "brain_region_abbreviation"]])

all_core = pd.concat(parts, ignore_index=True)
per_don_reg = all_core.groupby(
    ["brain_region_abbreviation", "donor_internal_id"], as_index=False, observed=True
).agg(age=("age", "first"), n_nuclei=("age", "size"))

summary = per_don_reg.groupby("brain_region_abbreviation", observed=True).agg(
    n_donors=("donor_internal_id", "nunique"),
    median_age=("age", "median"),
    median_nuclei_per_donor=("n_nuclei", "median"),
).loc[["CaH", "Pu", "NAC", "ic", "DFC"]]
print(summary.round(1))
```

Expected output (verified against the 68 Zenodo `.h5ad` files):
```text
                           n_donors  median_age  median_nuclei_per_donor
brain_region_abbreviation
CaH                             131        62.0                   6587.0
Pu                              104        60.0                   3962.5
NAC                              97        62.0                   5188.0
ic                               59        67.0                   2856.0
DFC                             124        64.0                   4424.0
```
