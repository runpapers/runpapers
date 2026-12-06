---
name: runpapers-10-1016-j-cell-2026-10-029
description: Reproducible spatial transcriptomics and population snRNA-seq analysis of human and mouse striatal molecular zones across spiny projection neurons, interneurons, glia, brain-wide afferent connectivity, and adult aging (Kraft, Lee, Gao et al., Cell 2026, DOI 10.1016/j.cell.2026.10.029, PMID 43020021).
---

# Striatal Mesoscale Molecular Architecture and Aging Atlas (Kraft et al., Cell 2026)

## What this paper did and found

Kraft, Lee, Gao, et al. (*Cell* 189(23), 7350-7368.e1-e13, 2026; DOI `10.1016/j.cell.2026.10.029`, PMID `43020021`) used Slide-tags spatial single-nucleus RNA-seq to map the mesoscale organization of the human striatum across 19 healthy donors (`1,878,643` total nuclei; `1,102,999` spatially placed nuclei), complemented by a mouse Slide-tags spatial atlas (`7` mice, `71` hemispheric sections, `669,918` total nuclei, `593,473` spatially placed nuclei), `2,041` Allen Mouse Brain Connectivity Atlas viral tracer experiments, and a `131`-donor human population snRNA-seq aging cohort. Where this pack's de novo Python recomputation departs from a printed number, both the published value and the reproduced value are stated below and recorded in `targets.toml` under `kind = "discrepancy"`.

- **Microscale compartments (Figure 1):** Eight spiny projection neuron (SPN) subtypes (`D1 Matrix`, `D2 Matrix`, `D1 Striosome`, `D2 Striosome`, `D2 SMYD2-HTR7`, `D1D2 eSPN`, `D1 NUDAP`, `D1 KCNJ6`) show distinct spatial organization (`fig1cd` reproduces cosine-UMAP attachment of `D2 SMYD2-HTR7` and stalk sprouting of `D1 KCNJ6`, while D1/D2 Striosome sit on inward-facing flanks; see discrepancy 1). Inhomogeneous pair correlation (`g_inhom(r)`) identifies four compartmentalized SPN subtypes with published cluster radii `117 um` (`D1 NUDAP`), `204 um` (`D1 KCNJ6`), `317 um` (`D1 Striosome`), and `451 um` (`D2 Striosome`); `fig1h` reproduces the ordering and three larger radii within `4-7 um` (`200.2`, `310.2`, `446.1 um`) while `D1 NUDAP` reads `104.2 um` across `236,982` hull-eroded SPNs vs `237,717` printed (discrepancies 2-3). `TAC3/PLPP4` interneurons are strongly depleted from striosomes (`log2FC = -4.08`).
- **Mesoscale D1 matrix zones (Figure 2):** Unsupervised clustering of `58,693` human D1 matrix SPNs resolves six reproducible anatomical zones (`Zones 1-6`, from dorsal/lateral `Z1` through caudate `Z2-Z3` to ventral nucleus accumbens `Z4` and posterior/medial `Z5-Z6`) governed by `199` published zonal DEGs (`78` single-zone, `87` gradient, `34` discrete), with expression variance aligned primarily along the dorsal-ventral (`D-V`) axis over the caudate-putamen (`C-P`) axis. De novo `PyDESeq2` (`fig2h`) recovers `187/199` Table S2 genes at `100.0%` precision (`Jaccard = 0.940`) with exact `34` discrete, `83` single-zone, and `70` gradient DEGs (discrepancies 4-6).
- **Conservation across SPN subtypes and glia (Figures 3-4):** Six zones in D2 matrix SPNs spatially overlap D1 matrix zones (`~80%` median `50%`-HDR overlap; pack `82.7%`). Two-step non-circular Harmony re-clustering of D1/D2 striosome SPNs and D1D2 eSPNs (`fig3defgh`, `fig3ij`) and Seurat SNN-Louvain clustering of gray-matter astrocytes (`fig3klm`) resolve four homologous intrinsic zones (`D`, `C`, `V`, `P`), matching all eight published peak zones in 3F (`D:1, C:2, V:4, P:5`) and 3H (`D:1, C:3, V:4, P:5`) and aligning 19-donor centroids in the `L = ||c4 - c1||` frame. Cell-type proportions shift across zones (Zone 4 shows highest SPN and lowest oligodendrocyte proportions; `fig4bc` matches `95/100` significance stars under subplot-panel Holm), and transcriptome-wide impact (`TWI`) peaks in matrix SPNs and astrocytes (`D1 Matrix Z4 = 0.240`). Under the uniform unshrunken `PyDESeq2 -> TRADE` pipeline (`fig4d`), 13 of 16 cell types match to `0.0001-0.001`, whereas `Oligo Z4`, `Microglia Z2`, and rare interneurons (`TAC3/PVALB/SST`) differ as documented in discrepancies 7-11.
- **Zonal pathway specialization and spatial signaling (Figure 5):** Zone 1 vs Zone 4 GSEA highlights synaptic plasticity enrichment in dorsal D1 matrix SPNs (`fig5abcd`: matching Z1-to-Z4 drop and all five `***` stars, with a `+0.04-0.05` baseline UCell offset that persists on Table S3's exact leading-edge genes; discrepancies 12-13) and chaperone-mediated protein folding in ventral SPNs (reproducing `Z1/Z4` levels `0.014 -> 0.027` and donor `s26 = 0.0000`, with borderline `*` at Z3 and Z6; discrepancy 14). Dorsal vs ventral gray-matter astrocytes (`fig5efgh`) show strong oxidative phosphorylation / ATP synthesis (`NES = +2.97`, adaptive multilevel `padj = 1.93e-24`, status `kept`), TGF-beta signaling (`NES = +1.84`, UCell `0.117 -> 0.093`), and opposing ventral Smoothened/Hedgehog signaling (`NES = -1.76`, UCell `0.119 -> 0.141` vs published `~0.107 -> ~0.129`; discrepancies 15-16) linked to neighboring SPN `SHH` within `200 um` (`fig5ij`). Spatially constrained CellChat v2 ligand-receptor scoring (`r = 200 um`, `18` donors; `fig5kl`, `fig5mn`) recovers `1,491` robust zone-biased interactions (published `1,496`: `639` vs `641` Zone 1, `852` vs `855` Zone 4), with SPN as top sender in both zones and opposing Wnt (Zone 1) vs Semaphorin/Ephrin (Zone 4) polarity.
- **Cross-species homology and afferent connectome (Figure 6):** Four mouse D1 matrix SPN zones (`mA`, `mB`, `mC`, `mD` across `18,322` nuclei) map onto human `h1-h6` (`fig6cde`: all `48/48` significance boxes and `16/16` conserved orthologs using `16,762` pinned 1:1 orthologs vs `17,065` rolling NCBI pairs, with Figure 6E's swapped titles corrected to `Rxrg/RXRG` left and `Prkg1/PRKG1` right; discrepancies 17-18). Integrating `2,041` Allen Connectivity Atlas injections (`57` brain-wide source nodes) onto `5,607` right-hemisphere `150-um` striatal bins reproduces the four molecular zones (`ARI = 0.395` vs `0.40`, `70.5%` vs `70%` volume agreement), outperforming `10,000`-draw Rotation, Gradient, and Compact spatial nulls, while subcortical models fail all spatial nulls (`Ctx` 24-node Compact null reads borderline `p = 0.044` vs published `p > 0.05`; discrepancy 19).
- **Aging erosion of striatal zonal identity (Figure 7):** Hierarchical `MapMyCells` imputation transfers Slide-tags zones to `131` adult human snRNA-seq donors (`fig7b`: joint 12-column row z-scoring reproduces published colorbar range and modality contrasts). Dorsal aging `TWI` exceeds ventral `TWI` in `D1 Matrix`, `D2 Matrix`, and `Astrocyte`, and `D1 Matrix` aging DEGs match to `0.7%` (`1,253` vs `1,244`), whereas `Astrocyte` aging DEGs (`529` total, `62.2%` up vs published `661`, `69.6%` up) and `D2 Striosome` (`merge_step_4` proxy due to omitted `zone` column) differ (discrepancies 20-22). Consensus `fastICA` (`k = 3`, `IC1 = 76.7%` variance; `fig7efg`) with Signed Proportion GSEA ranks `Oxidative phosphorylation` `#1` ahead of `Synaptic signaling` `#2` among the 10 published pathways (explicitly titled as published pathways; de novo pruned top-10 also includes translation/ribosome terms; discrepancy 23). On the unified `n = 111` (`>= 500k` UMI per zone, `df = 109`) `edgeR` cohort (`fig7hi`), `9,275` genes (`logCPM > 3`, published `9,242`) show `88.8%` variance loss (`88.2%` published), rising `Z1-Zk` correlations (strongest `Z1-Z5`), and variance compression `Spearman rho = -0.559` (published `-0.59`), with empirical lower-tail `p = 0.0138` vs published `0.0041` (discrepancy 24).

## Data

All recipes read flat files from `$RP_DATA_DIR`. Core open datasets come from the Striatal Zones Portal GCS (`https://storage.googleapis.com/striatalzones/`, `CC-BY-4.0`), Broad GSEA-MSigDB (`CC-BY-4.0`), `jinworks/CellChat` (`GPL-3.0`), `AllenInstitute/GeneOrthology` (`BSD-2-Clause`), Elsevier open supplements, and the Allen Institute Informatics Archive / API.

- **Human Slide-tags metadata and D1 reference (desktop, ~1.4 GB total):**
  - `Human_Slidetags_cell_metadata_all_cells.csv.gz` (`1,878,643` rows, `108 MB`): per-nucleus metadata (`cell_id`, `donor`, `Passed_Doublet_Removal`, `High_Quality`, `celltype`, `Class_name`, `Subclass_name`, `Group_name`, `D1_Matrix_Zone`, `D2_Matrix_Zone`, `Spatial_NN_Zone`, `GM_WM_Molecular`, `Spatially_Placed`, `x_position`, `y_position`, `nCount_RNA`, `nFeature_RNA`, `pct_mt`, `frac_contamination`).
  - `Human_Slidetags_cell_metadata_high_quality.csv.gz` (`52 MB`): high-quality subset with identical schema.
  - `Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad` (`58,693 x 37,905`, raw integer UMI CSR, `1.26 GB` compressed / `~4.26 GB` uncompressed): includes `obs['donor', 'D1_Matrix_Zone', 'Spatially_Placed', 'x_position', 'y_position']` and `obsm['X_umap', 'spatial']`. **Memory guardrail:** always open with `anndata.read_h5ad(..., backed="r")` and stream row chunks on <= 8 GB RAM machines.
  - `table_s2_d1_matrix_zonal_de_genes.xlsx` (`14 KB`, `199` rows): Supplemental Table S2 (`gene`, `block`, `log2FC`, `padj`, `n_zones`, `classification`, `hi_zones`, `low_zones`).
- **Human Slide-tags per-cell-type Seurat v5 `.qs` objects (HPC, 17 files, ~19 GB total):**
  - `STR_D1_Matrix_SPN.qs`, `STR_D2_Matrix_SPN.qs`, `STRd_D1_Striosome_SPN.qs`, `STRd_D2_Striosome_SPN.qs`, `STR_D2_SMYD2-HTR7_SPN.qs`, `STR_D1D2_eSPN.qs`, `STRv_D1_NUDAP_eSPN.qs`, `D1_KCNJ6.qs`, `Astrocyte_GM.qs`, `Oligo_GM.qs`, `OPC_GM.qs`, `Vascular_Endo_GM.qs`, `Vascular_Mural_GM.qs`, `Microglia_GM.qs`, `TAC3.qs`, `PVALB.qs`, `SST.qs`.
  - Parsed without an R runtime via `recipes/_qs_reader.py` (zstd/lz4 binary `qs` reader extracting raw `counts`, log-normalized `data`, `@meta.data`, and stored `harmony`/`umap`/`spatial` reductions). All white-matter `*_WM.qs` files contain `0` `Spatial_NN_Zone` 1-6 nuclei and are not required.
- **External gene-set, signaling, and orthology references:**
  - `c5.go.bp.v2025.1.Hs.symbols.gmt` (`4.85 MB`): MSigDB `v2025.1.Hs` GO Biological Process gene sets (`CC-BY-4.0`). Auditing Supplemental Tables S3 (`1,401` terms) and S4 (`1,301` terms) confirms exact term-universe match to `MSigDB v2025.1.Hs` (STAR Methods cites `v2024.1`).
  - `CellChatDB.human.rda` (`1.52 MB`, `jinworks/CellChat` commit `75253cd`, `GPL-3.0`): bzip2-compressed CellChat `v2.2.0` human ligand-receptor database (`Secreted Signaling` and `Cell-Cell Contact`).
  - `mouse_human_marmoset_macaque_orthologs_20231113.csv` (`3.34 MB`, `16,762` strict 1:1 mouse-human pairs via `human_Symbol` and `mouse_Symbol`).
- **Mouse Slide-tags atlas and Allen Connectivity Atlas (desktop, ~1.1 GB total):**
  - `mouse_striatum_atlas_cell_metadata_ALL_2026-08-22.csv.gz` (`669,918` rows, `28` columns: `mouse`, `plane`, `section`, `hemisphere`, `class`, `subclass`, `supertype`, `high_quality`, `has_spatial`, native `(x_um, y_um)`, CCFv3 `(ccf_ap_um, ccf_dv_um, ccf_ml_um)`, `zone`).
  - `mouse_striatum_atlas_zonal_D1_2026-08-22.h5ad` (`18,322 x 32,202`, raw integer UMI CSR, `obsm = []`).
  - `annotation_25.nrrd` (`528 x 320 x 456`, `25 um` isotropic CCFv3 volume; `CP = 672`, `ACB = 56`, midline `ML = 228`).
  - `table_s6_mouse_connectivity_experiments.xlsx` (`158 KB`, `2,041` injections mapping `injection_id` to `compartment`, `domain_roi_full57`, and `hemisphere`).
  - `allen_proj_<injection_id>_100um.nrrd` (`2,041` volumes, `0.89 GB` total, `132 x 80 x 114` `projection_density` at `100 um`; stream one file at a time).
- **Human population snRNA-seq aging cohort (HPC, 5 files, ~112 GB total):**
  - `STR_D1_Matrix_SPN_filtered.h5ad` (`45.95 GB`, `131` donors), `STR_D2_Matrix_SPN_filtered.h5ad` (`32.54 GB`, `122` donors), `STR_D1_Striosome_SPN_filtered.h5ad` (`4.56 GB`, `133` donors), `STR_D2_Striosome_SPN_filtered.h5ad` (`9.02 GB`, `131` donors), `Astrocyte_filtered.h5ad` (`19.73 GB`, `144` donors).
  - **Memory guardrail:** never call `anndata.read_h5ad(..., backed="r")` directly on 30-46 GB files if only `.obs`/`.var` or chunked layers are needed; read `/obs` and `/var` via `h5py` + `anndata.io.read_elem` and stream `layers/counts` in chunks (`recipes/_fig7_utils.py`, keeping peak RAM under `8 GB`).

## Recipes

Fourteen recipes fit standard desktop or CI environments (`<= 6 GB` RAM); fifteen recipes require HPC storage/RAM (`16-32 GB` RAM) for `.qs` or population `.h5ad` inputs. Pure schematics (`1A`, `4A`, `7A`, the top line-art diagram in `6A`, and the stylized coronal outlines in `2E`, `3I`, and `3L`) are inventoried in `figures.toml`.

| Recipe | Panel | Key analysis and outputs | Environment |
|---|---|---|---|
| `fig1b` | Figure 1B | Total (`1,878,643`) and spatial (`1,102,999`) human nuclei across 7 major classes | Desktop (4 GB) |
| `fig1cd` | Figure 1C-D | All-SPN (`177,669` nuclei) Harmony cosine UMAP and 8x16 canonical marker heatmap | HPC (32 GB) |
| `fig1efg` | Figure 1E-G | Donor `s5` diffuse vs compartmentalized SPN spatial maps and zoom inset | Desktop (4 GB) |
| `fig1h` | Figure 1H | Inhomogeneous `g_inhom(r)` curves and cluster radii across 18 non-`s20` donors | Desktop (4 GB) |
| `fig1ijk` | Figure 1I-K | SPN compartment composition, interneuron enrichment (`TAC3/PLPP4`), and `High_Quality` 1K hulls | Desktop (4 GB) |
| `fig2abcd` | Figure 2A-D | D1 matrix 6-zone UMAP, donor `s5`, and all 19 donor spatial maps | Desktop (4 GB) |
| `fig2efg` | Figure 2E-G | `L`-normalized `59.95`-deg aligned 19-donor centroids, 17-gene discrete heatmap, and spatial maps | Desktop (4 GB) |
| `fig2h` | Figure 2H | De novo pooled-detection `PyDESeq2` zonal DEG UpSet plot (`187/199` Table S2 at `100%` precision) | Desktop (6 GB) |
| `fig2ij` | Figure 2I-J | D-V vs C-P standardized expression slopes across 199 zonal DEGs | Desktop (4 GB) |
| `fig2kl` | Figure 2K-L | 45-bin spatial spline heatmap and 9 multi-zone marker maps on `s5` | Desktop (4 GB) |
| `fig3abc` | Figure 3A-C | D2 matrix 6-zone UMAP, `s5` maps, and 50%-HDR D1-overlap-of-D2 (`82.7%`) | HPC (16 GB) |
| `fig3defgh` | Figure 3D-H | Non-circular two-step 4-zone D1 striosome & D1D2 eSPN cosine UMAPs, 3-donor maps, and exact 4x6 peaks | HPC (16 GB) |
| `fig3ij` | Figure 3I-J | `L`-normalized 19-donor aligned centroids and 4x20 marker heatmaps for striosome/eSPN subtypes | HPC (16 GB) |
| `fig3klm` | Figure 3K-M | GM astrocyte 4-zone UMAP, `L`-normalized 19-donor centroids, and 4x16 marker heatmap | HPC (16 GB) |
| `fig4bc` | Figure 4B-C | Zonal cell-class proportions, neuronal composition, and D1/D2 ratios (`19` donors, subplot Holm) | Desktop (4 GB) |
| `fig4d` | Figure 4D | 16-cell-type uniform binary `~ donor + is_zone` PyDESeq2 + jackknife `TRADE` TWI | HPC (32 GB) |
| `fig4ef` | Figure 4E-F | 6 cell-type zone marker heatmaps (107 genes) and 35-gene core SPN signature | HPC (24 GB) |
| `fig5abcd` | Figure 5A-D | De novo D1 matrix Z1 vs Z4 GSEA (`1,401` terms), exact UCell v2.6.2, and 6 markers | Desktop (6 GB) |
| `fig5efgh` | Figure 5E-H | Seurat SNN-Louvain 4-cluster astrocyte D vs V GSEA (`1,301` terms, multilevel tail), UCell, 4 markers | HPC (20 GB) |
| `fig5ij` | Figure 5I-J | 10 visible intrinsic astrocyte genes (`TGFB1..GPC6`), 200-um SPN `SHH` delta, and 14 effectors | HPC (24 GB) |
| `fig5kl` | Figure 5K-L | Spatially constrained (`r = 200 um`) CellChat v2 Zone 1 and Zone 4 LR networks | HPC (32 GB) |
| `fig5mn` | Figure 5M-N | SPN-Astrocyte pathway family asymmetry and 12 Ephrin/Semaphorin deltas | HPC (32 GB) |
| `fig6ab` | Figure 6A-B | Mouse Slide-tags sample totals, 8-class barplot, Harmony UMAP, and CCFv3 slabs | Desktop (4 GB) |
| `fig6cde` | Figure 6C-E | Cross-species centroid & UCell homology (`48/48` boxes), 16 orthologs, `C4_03`/`s31` | Desktop (4 GB) |
| `fig6fghi` | Figure 6F-I | 2,041-injection Allen 57-node connectome parcellation (`ARI ~ 0.40`) and 3 nulls | Desktop (4 GB) |
| `fig7b` | Figure 7B | 17-gene zonal marker concordance (joint 12-column row z-scoring across snRNA-seq & Slide-tags) | HPC (16 GB) |
| `fig7cd` | Figure 7C-D | Dorsal vs ventral aging TWI (`1,000` swap perms) and `voomWithDreamWeights` aging DEG trajectories | HPC (16 GB) |
| `fig7efg` | Figure 7E-G | Consensus `fastICA` (`k = 3`) Signed Proportion GO:BP enrichment, 4 lifespan genes, 6x6 marker erosion | HPC (16 GB) |
| `fig7hi` | Figure 7H-I | Unified `n = 111` (`>= 500k` UMI/zone) `edgeR` cross-zonal correlation (`Z1-Zk`) and variance compression | HPC (16 GB) |

## Guardrails

- **Biological replicate unit:** Human spatial inference uses `19` donors (`s5-s38`; `18` donors excluding `s20` for fixed-micron spatial analyses), mouse uses `7` mice (`C1-C5, S1-S2`), and aging uses `122-144` donors (`131` for D1 matrix; `111` with `>= 500k` UMI per zone in `fig7hi`). Never treat individual nuclei as independent replicates for cross-donor differential expression, UCell paired tests, or aging models.
- **Donor `s20` coordinate scale quirk:** In the human Slide-tags release, donor `s20` spatial coordinates span `~70` units (`1/420x` scale vs `18,000-30,400 um` in other donors) and `s20` has `< 10` astrocytes in Zone 4. Exclude `s20` from fixed-radius analyses (`fig1h`, `fig1ijk`, `fig5ij`, `fig5kl`, `fig5mn`, and `fig5efgh` Z4 UCell), and normalize centroids by `L = ||c4 - c1||` (both in `_human_utils.align_donor_d1_axes` and `_track2_utils.get_d1_ref_axes_by_donor`) when aligning all 19 donors.
- **Non-circular two-step 4-zone clustering (`Figure 3D-J`):** For striosome SPNs and D1D2 eSPNs, drop low-segregation / uniformly distributed Step-1 clusters first, repeat unsupervised `k = 4` Harmony/SNN Louvain clustering on the retained subset (zero cluster merging), and apply a strictly 1-to-1 Hungarian `{0..3} -> {D, C, V, P}` bijection only after clustering.
- **Zonal metadata transfer and Holm family (`Figure 4B-C`):** In `Human_Slidetags_cell_metadata_all_cells.csv.gz`, `Spatial_NN_Zone` is populated on `High_Quality` nuclei (`562,735`) and missing on additional `Passed_Doublet_Removal` spatial nuclei; propagate zone labels via `k = 5` nearest high-quality spatial neighbors within `750 um` (scaled for `s20`), and apply Holm correction per subplot panel (`35`, `20`, `10`, and `35` tests).
- **UCell v2.6.2 leading-edge convention:** Figures 5B-C and 5F-G score the GSEA leading-edge gene set (`LE_genes`), not all genes in the GO term, using exact `UCell v2.6.2` `u_stat` (`ranks > 1500` capped to `1501`, all-uncapped cells set to `0.0`, denominator `n_genes * 1500`) summarized by per-donor **median** (`>= 10` cells per donor x zone).
- **Astrocyte 4-cluster contrast and multilevel GSEA tail (`Figure 5E-J`):** Public `Astrocyte_GM.qs` stores `Spatial_NN_Zone` (`1-6`) rather than intrinsic 4-cluster labels (`D/C/V/P`). Reconstructing the four subtypes via exact Seurat SNN (`k = 20`, Jaccard `>= 1/15` on `harmony[:, :30]`) + Louvain (`resolution = 0.25`, merging `< 50`-cell singletons to nearest centroid) recovers all `16/16` Figure 3M markers and aligns Figure 5E GSEA with `Table S4` (`1,301/1,301` pathways, `ATP Synthesis NES = +2.97`, adaptive multilevel splitting `padj = 1.93e-24`, status `kept`). Both `fig5efgh` and `fig5ij` use this same `D vs V` leading-edge signature.
- **CellChat `TGFB2_TGFBR3` cell-pair sign split:** In `Table S5` and `fig5kl`, `Astrocyte -> Astrocyte TGFB2_TGFBR3` is Zone 1-enriched (`+0.172`), whereas `Astrocyte -> MSN TGFB2_TGFBR3` is Zone 4-enriched (`-0.015`); always specify sender and receiver types.
- **Population aging `.h5ad` portal quirks (`Figure 7`):**
  1. `STR_D2_Matrix_SPN_filtered.h5ad` and `STR_D2_Striosome_SPN_filtered.h5ad` store scaled floats in `.X` and transformed log matrices in `layers['counts']` (double `normalize_total + log1p` in D2 Matrix; single `log1p` in D2 Striosome). `recipes/_fig7_utils.py` applies lossless 6-step Newton inversion (`max|raw - int| < 3e-4`) to recover integer UMI counts before pseudobulking.
  2. `STR_D1_Matrix_SPN_filtered.h5ad` and `STR_D2_Striosome_SPN_filtered.h5ad` omit the `zone` column; imputed zones reside in `obs['merge_step_6']` (`1-6`) and `obs['merge_step_4']` (`1-4`), respectively.
  3. Printed `"beta"` statistics in Figure 7H (`0.093..0.371`) are Pearson correlation coefficients `r` (`df = 109` on the `n = 111` donors with `>= 500k` UMIs in every zone), matching STAR Methods p.e12 rather than unstandardized per-year OLS slopes.
- **CCFv3 coordinates and Allen Connectivity mirroring (`Figure 6`):** Mouse coronal slice labels (`+4.3` to `+7.0 mm`) are CCFv3 AP millimeters from the anterior edge (`ccf_ap_um / 1000`), not Bregma. Each `100-um` Allen NRRD stores density in native injection hemisphere (`ML 57:114` right, `0:57` left); mirror left injections (`[:, :, ::-1]`) and average strictly across `25-um` `CP|ACB` voxels inside each `150-um` bin. In `Table S6`, `8/24` injections assigned to `domain_roi_full57 = VTA` have non-midbrain Allen source labels and `SNc` is absent (`7` `SNr` injections are plotted in `6G`).
- **Excel XML format:** Supplemental Tables S2 and S6 store strings as `inlineStr` XML nodes; parse via stdlib `zipfile` + `xml.etree.ElementTree`.
- **Documented discrepancies (`targets.toml`, all `24` `required = false, kind = "discrepancy"` records in exact 1-to-1 lockstep):**
  1. **Figure 1C Striosome UMAP flank orientation (`fig1cd.umap_striosome_on_outer_flanks`):** Seurat-style `vst` HVGs + 50-PC Harmony + cosine UMAP (`n_neighbors = 50, min_dist = 0.30`) attaches `D2 SMYD2-HTR7` to the D2 lobe and sprouts `D1 KCNJ6` on a stalk off D1 Matrix, while D1/D2 Striosome sit on inward-facing flanks across tested cosine/Euclidean seeds due to their shared striosome gene program.
  2. **Figure 1H SPN count (`fig1h.n_spn_cells_analyzed`):** Eroding each donor convex hull by `50 um` yields `236,982` cells (`-0.31%` vs printed `237,717`; `238,421` raw doublet-removed spatial SPNs across 18 donors).
  3. **Figure 1H `D1 NUDAP` cluster radius (`fig1h.radius_d1_nudap_um`):** Python inhomogeneous PCF yields `104.2 um` vs printed `117 um` (`-12.8 um`; residual kernel/intensity difference vs R `spatstat::pcfinhom`), while `D1 KCNJ6` (`200.2`), `D1 Striosome` (`310.2`), and `D2 Striosome` (`446.1 um`) all fall within `8 um` of published values (`204`, `317`, `451 um`).
  4. **Figure 2H total zonal DEGs (`fig2h.n_zonal_degs_total`):** De novo pooled-detection `PyDESeq2` with the STAR Methods `20%` constituent-zone floor recovers `187/199` Table S2 genes at `100.0%` precision (`Jaccard = 0.940`); the 12 missing 5-zone (`5-6-1-2-3`) Table S2 genes sit at `0.118-0.196` minimum constituent-zone detection on the released `h5ad`.
  5. **Figure 2H single-zone DEGs (`fig2h.n_single_zone_degs`):** Yields `83` vs `78` because 5 Table S2 multi-zone genes fall below the `20%` interior floor on the released `h5ad` and reassign to single-zone blocks.
  6. **Figure 2H gradient multi-zone DEGs (`fig2h.n_multizone_gradient`):** Yields `70` vs `87` from the same 12 missing 5-zone genes and 5 single-zone reassignments; discrete multi-zone DEGs match exactly (`34` vs `34`).
  7. **Figure 4D `Oligo Z4` TWI (`fig4d.oligo_z4_twi`):** Uniform unshrunken `PyDESeq2 -> TRADE` matches `Oligo Z1` (`0.0136` vs `0.0135`) and all 5 other glial/vascular types (`OPC`, `Vasc Endo`, `Vasc Mural`, `Microglia Z1/Z4`) to `0.0001-0.001`, while `Oligo Z4` reads `0.0133` vs published `0.0171`.
  8. **Figure 4D `Microglia Z2` TWI (`fig4d.microglia_z2_twi`):** On released `Microglia_GM.qs` (`19,595` HQ cells), Zone 2 has zero FDR-significant DEGs (`min padj = 0.080`), giving `TWI = 0.00016` vs published `0.0047` across all tested filters and solvers.
  9. **Figure 4D `TAC3 Z4` TWI (`fig4d.tac3_z4_twi`):** Uniform unshrunken `PyDESeq2 -> TRADE` reads `0.0413` vs published `0.0119` due to strong zonal DEGs in `TAC3.qs` (`GBX2-AS1 q = 1.7e-17`); applying `ashr` pre-shrinkage before `TRADE` matches `TAC3 Z1/Z4` (`0.0051/0.0119`), `PVALB Z1/Z4`, and `SST Z1/Z4` to `0.0001` but over-shrinks non-interneuron types, so one uniform pipeline is retained.
  10. **Figure 4D `PVALB Z4` TWI (`fig4d.pvalb_z4_twi`):** Uniform pipeline reads `0.0356` vs published `0.0106` (`GULP1 q = 3.4e-28` in `PVALB.qs`; `ashr -> TRADE` gives `0.0105`).
  11. **Figure 4D `SST Z4` TWI (`fig4d.sst_z4_twi`):** Uniform pipeline reads `0.0405` vs published `0.0037` (`DLGAP2 q = 3.0e-17` in `SST.qs`; `ashr -> TRADE` gives `0.0036`).
  12. **Figure 5B Synaptic Plasticity Z1 UCell median (`fig5abcd.ucell_syn_z1_median`):** Exact `UCell v2.6.2 (maxRank = 1500)` gives `0.332` on de novo LE (`0.319` even on Table S3's exact 69-gene LE) vs published `~0.278`, while matching the Z1-to-Z4 drop (`-0.066` vs `-0.054`) and all five `***` stars.
  13. **Figure 5B Synaptic Plasticity Z4 UCell median (`fig5abcd.ucell_syn_z4_median`):** Same uniform baseline offset (`0.266` de novo / `0.257` Table S3 LE vs published `~0.224`).
  14. **Figure 5C Chaperone Folding Z3/Z6 stars (`fig5abcd.stars_chp_exact_z4_z5_only`):** Exact 15-pair Holm tests recover `Z4 ***` and `Z5 ***` plus borderline `*` at `Z3 (q = 0.049)` and `Z6 (q = 0.040)` (identical on Table S3's exact 37-gene LE).
  15. **Figure 5G Astrocyte `SMO` Z1 UCell median (`fig5efgh.ucell_smo_z1_median`):** Exact `UCell v2.6.2 (maxRank = 1500)` on `Astrocyte_GM.qs` gives `0.1188` de novo (and `0.1185` even on Table S4's exact 44-gene `SMO` LE) vs published `~0.107`, while preserving the exact Z1-to-Z4 rise (`+0.022`) and `***` Holm pattern.
  16. **Figure 5G Astrocyte `SMO` Z4 UCell median (`fig5efgh.ucell_smo_z4_median`):** Same `~+0.011` level offset (`0.1412` de novo / `0.1393` Table S4 LE vs published `~0.129`).
  17. **Figure 6C-E immutable 1:1 ortholog count (`fig6cde.ortholog_table_1to1_pairs`):** Pinned `AllenInstitute/GeneOrthology` (`2023-11-13`) contains `16,762` 1:1 pairs vs `17,065` from rolling NCBI `gene_orthologs.gz`, reproducing all `48/48` significance boxes and `16/16` conserved orthologs.
  18. **Figure 6E swapped gene titles (`fig6cde.fig6e_printed_left_label_matches_prkg1`):** Mouse `C4_03` (`+5.1 mm`) and human `s31` show that `Rxrg/RXRG` is dorsolateral (`mA = 0.764` vs `mC = 0.133`) and `Prkg1/PRKG1` is ventromedial (`mC = 2.521` vs `mA = 0.075`), matching Figure 6D directly above; published Figure 6E swaps the two headers. Recipe `fig6cde` preserves left-to-right spatial maps and prints the true headers (`Rxrg/RXRG` left, `Prkg1/PRKG1` right).
  19. **Figure 6H 24-node `Ctx` borderline Compact null (`fig6fghi.ctx_compact_p_gt_0p05`):** Reconstructed `5,607`-voxel grid gives `Ctx ARI = 0.3202` with borderline `Compact p = 0.0443` (plotted as `*`) vs published `ARI ~ 0.312` (`p > 0.05`, unstarred).
  20. **Figure 7D Astrocyte total aging DEGs (`fig7cd.astrocyte_deg_total`):** Pure-Python `dream` REML with mixed-residual `voomWithDreamWeights` matches D1 Matrix total DEGs (`1,253` vs `1,244`) and Astrocyte down DEGs (`200` vs `201`), while Astrocyte total DEGs read `529` vs published `661` due to Satterthwaite df differences vs R `variancePartition::dream`.
  21. **Figure 7D Astrocyte upregulated DEG share (`fig7cd.astrocyte_pct_up`):** Reads `62.2%` (`329/529`) vs published `69.6%` (`460/661`).
  22. **Figure 7C `D2 Striosome` missing `zone` column (`fig7cd.d2_striosome_swap_p`):** Public `STR_D2_Striosome_SPN_filtered.h5ad` omits the `C/D/P/V` `zone` column; using `merge_step_4` (`1` vs `4`) yields stronger ventral TWI attenuation (`0.00056` vs `~0.0009`, `swap p = 0.001` vs published non-significant).
  23. **Figure 7E published 10 pathways vs de novo top-10 (`fig7efg.pub10_matches_denovo_top10`):** Under Signed Proportion `IC1` GSEA (`max_size = 1000`), `Ox. Phos.` ranks `#1` (`-6.19`) ahead of `Synaptic signaling` `#2` (`-5.94`) among the 10 published pathways; because the de novo `Jaccard <= 0.7`-pruned top-10 also includes cytoplasmic translation and ribosome biogenesis terms, Panel 7E is explicitly titled `"Published pathways (recomputed SP-ranked NES)"` and the complete de novo top-10 is saved in `metrics.json`.
  24. **Figure 7I empirical permutation p-value (`fig7hi.panel_7i_emp_p`):** `10,000` lower-tail permutations on the unified `n = 111` (`>= 500k` UMI/zone) `edgeR` cohort yield `p = 0.0138` (`< 0.02`, `Spearman rho = -0.559`) vs published `p = 0.0041` (`rho = -0.59`).
- **What these data cannot answer:** Cross-sectional healthy adult cohorts cannot measure within-individual longitudinal trajectories or neurodegenerative pathology directly.

## Answering new questions

**Supported questions:**
- Quantifying human or mouse cell-type counts, proportions, and zone distributions per donor, mouse, cutting plane, or CCFv3 bin.
- Testing custom gene sets across human D1 matrix or astrocyte zones via `PyDESeq2`, preranked GSEA, or `UCell v2.6.2`.
- Querying custom ligand-receptor pairs across spatially neighboring cell types (`r = 200 um`) or custom aging trajectories across the `131`-donor population cohort.

**Unsupported questions:**
- Inferring non-D1 cell-type expression solely from `Human_Slidetags_D1_Matrix_SPN_zone_reference.h5ad` (use the per-cell-type `.qs` objects instead).
- Running fixed-micron spatial neighborhood queries on donor `s20`.

### Worked example (runs on cached desktop human metadata in < 3 s)

Summarize median UMI counts and detected genes per major striatal cell class across high-quality human Slide-tags nuclei:

```python
import os
from pathlib import Path
import pandas as pd

data_dir = Path(os.environ["RP_DATA_DIR"])
df = pd.read_csv(
    data_dir / "Human_Slidetags_cell_metadata_high_quality.csv.gz",
    usecols=["Class_name", "nCount_RNA", "nFeature_RNA"],
)
summary = df.groupby("Class_name")[["nCount_RNA", "nFeature_RNA"]].median().round(0)
print(summary.sort_values("nCount_RNA", ascending=False))
```
