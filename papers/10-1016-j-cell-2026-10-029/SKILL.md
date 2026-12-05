---
name: runpapers-10-1016-j-cell-2026-10-029
description: Reproducible spatial transcriptomics and population snRNA-seq analysis of human and mouse striatal molecular zones across spiny projection neurons, interneurons, glia, brain-wide afferent connectivity, and adult aging (Kraft, Lee, Gao et al., Cell 2026, DOI 10.1016/j.cell.2026.10.029, PMID 43020021).
---

# Striatal Mesoscale Molecular Architecture and Aging Atlas (Kraft et al., Cell 2026)

## What this paper did and found

Kraft, Lee, Gao, et al. (*Cell* 189(23), 7350-7368.e1-e13, 2026; DOI `10.1016/j.cell.2026.10.029`, PMID `43020021`) used Slide-tags spatial single-nucleus RNA-seq to map the mesoscale organization of the human striatum across 19 healthy donors (`1,878,643` total nuclei; `1,102,999` spatially placed nuclei), complemented by a mouse Slide-tags spatial atlas (`7` mice, `71` hemispheric sections, `669,918` total nuclei, `593,473` spatially placed nuclei), `2,041` Allen Mouse Brain Connectivity Atlas viral tracer experiments, and a `131`-donor human population snRNA-seq aging cohort.

- **Microscale compartments (Figure 1):** Eight spiny projection neuron (SPN) subtypes (`D1 Matrix`, `D2 Matrix`, `D1 Striosome`, `D2 Striosome`, `D2 SMYD2-HTR7`, `D1D2 eSPN`, `D1 NUDAP`, `D1 KCNJ6`) show distinct spatial organization. Inhomogeneous pair correlation (`g_inhom(r)`) identifies four compartmentalized SPN subtypes with characteristic cluster radii (`D1 NUDAP` `117 um`, `D1 KCNJ6` `204 um`, `D1 Striosome` `317 um`, `D2 Striosome` `451 um`), while `TAC3/PLPP4` interneurons are strongly depleted from striosomes (`log2FC = -4.08`).
- **Mesoscale D1 matrix zones (Figure 2):** Unsupervised clustering of `58,693` human D1 matrix SPNs resolves six reproducible anatomical zones (`Zones 1-6`, from dorsal/lateral `Z1` through caudate `Z2-Z3` to ventral nucleus accumbens `Z4` and posterior/medial `Z5-Z6`) governed by `199` zonal differentially expressed genes (`78` single-zone, `87` multi-zone gradient, `34` multi-zone discrete), with expression variance aligned primarily along the dorsal-ventral (`D-V`) axis over the caudate-putamen (`C-P`) axis.
- **Conservation across SPN subtypes and glia (Figures 3-4):** Six zones in D2 matrix SPNs spatially overlap D1 matrix zones (`~80%` median `50%`-HDR overlap). D1/D2 striosome SPNs, D1D2 eSPNs, and gray-matter astrocytes organize into four homologous intrinsic zones (`D`, `C`, `V`, `P`). Cell-type proportions shift across zones (Zone 4 shows highest SPN and lowest oligodendrocyte proportions), and transcriptome-wide impact (`TWI`) peaks in matrix SPNs and astrocytes (`D1 Matrix Z4 ~ 0.24`), alongside `35` core zonal genes shared across SPN subtypes.
- **Zonal pathway specialization and spatial signaling (Figure 5):** Zone 1 vs Zone 4 GSEA highlights synaptic plasticity enrichment in dorsal D1 matrix SPNs and chaperone-mediated protein folding in ventral SPNs, while dorsal vs ventral gray-matter astrocytes show strong oxidative phosphorylation / ATP synthesis (`NES = +2.97`), TGF-beta signaling (`NES = +1.82`), and opposing ventral Smoothened/Hedgehog signaling (`NES = -1.74`) linked to neighboring SPN `SHH` within `200 um`. Spatially constrained CellChat v2 ligand-receptor scoring (`r = 200 um`, `18` donors) identifies `1,496` robust zone-biased interactions (`641` Zone 1, `855` Zone 4), with SPN as the top sender in both zones and opposing Wnt (Zone 1) vs Semaphorin/Ephrin (Zone 4) polarity.
- **Cross-species homology and afferent connectome (Figure 6):** Four mouse D1 matrix SPN zones (`mA`, `mB`, `mC`, `mD` across `18,322` nuclei) map onto human `h1-h6` via pseudobulk centroid correlation, UCell scoring, and `16` conserved marker orthologs. Integrating `2,041` Allen Connectivity Atlas injections (`57` brain-wide source nodes) onto `5,607` right-hemisphere `150-um` striatal bins reproduces the four molecular zones (`ARI = 0.40`, `70%` volume agreement), outperforming `10,000`-draw Rotation, Gradient, and Compact spatial nulls, whereas subcortical inputs alone fail all spatial nulls.
- **Aging erosion of striatal zonal identity (Figure 7):** Hierarchical `MapMyCells` imputation transfers Slide-tags zones to `131` adult human snRNA-seq donors. Dorsal aging `TWI` exceeds ventral `TWI` in `D1 Matrix`, `D2 Matrix`, and `Astrocyte`. Consensus `fastICA` (`k = 3`, `IC1 = 76.7%` variance) captures shared mitochondrial and synaptic decline, driving cross-zonal transcriptomic convergence (increasing `Z1-Zk` correlations with age, strongest in `Z1-Z5`) and between-zone variance compression (`Spearman rho = -0.59`, `p = 0.0041`).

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
  - `c5.go.bp.v2025.1.Hs.symbols.gmt` (`4.85 MB`): MSigDB `v2025.1.Hs` GO Biological Process gene sets (`CC-BY-4.0`).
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

Fourteen recipes fit standard desktop or CI environments (`<= 6 GB` RAM); fifteen recipes require HPC storage/RAM (`16-32 GB` RAM) for `.qs` or population `.h5ad` inputs. Pure schematics (`1A`, `4A`, `7A`, and the top line-art diagram in `6A`) are inventoried in `figures.toml`.

| Recipe | Panel | Key analysis and outputs | Environment |
|---|---|---|---|
| `fig1b` | Figure 1B | Total (`1,878,643`) and spatial (`1,102,999`) human nuclei across 7 major classes | Desktop (4 GB) |
| `fig1cd` | Figure 1C-D | All-SPN (`177,669` nuclei) Harmony UMAP and 8x16 canonical marker heatmap | HPC (32 GB) |
| `fig1efg` | Figure 1E-G | Donor `s5` diffuse vs compartmentalized SPN spatial maps and zoom inset | Desktop (4 GB) |
| `fig1h` | Figure 1H | Inhomogeneous `g_inhom(r)` curves and cluster radii across 18 non-`s20` donors | Desktop (4 GB) |
| `fig1ijk` | Figure 1I-K | SPN compartment composition, interneuron enrichment (`TAC3/PLPP4`), and hulls | Desktop (4 GB) |
| `fig2abcd` | Figure 2A-D | D1 matrix 6-zone UMAP, donor `s5`, and all 19 donor spatial maps | Desktop (4 GB) |
| `fig2efg` | Figure 2E-G | `59.95`-deg aligned 19-donor centroids, 17-gene discrete heatmap, and spatial maps | Desktop (4 GB) |
| `fig2h` | Figure 2H | De novo PyDESeq2 zonal DEG UpSet plot and gradient vs discrete split | Desktop (6 GB) |
| `fig2ij` | Figure 2I-J | D-V vs C-P standardized expression slopes across 199 zonal DEGs | Desktop (4 GB) |
| `fig2kl` | Figure 2K-L | 45-bin spatial spline heatmap and 9 multi-zone marker maps on `s5` | Desktop (4 GB) |
| `fig3abc` | Figure 3A-C | D2 matrix 6-zone UMAP, `s5` maps, and 50%-HDR D1-overlap-of-D2 (`~83%`) | HPC (16 GB) |
| `fig3defgh` | Figure 3D-H | D1 striosome and D1D2 eSPN 4-zone UMAPs, 3-donor maps, and 4x6 overlaps | HPC (16 GB) |
| `fig3ij` | Figure 3I-J | 19-donor aligned centroids and 4x20 marker heatmaps for striosome/eSPN subtypes | HPC (16 GB) |
| `fig3klm` | Figure 3K-M | GM astrocyte 4-zone UMAP, 19-donor centroids, and 4x16 marker heatmap | HPC (16 GB) |
| `fig4bc` | Figure 4B-C | Zonal cell-class proportions, neuronal composition, and D1/D2 ratios (`19` donors) | Desktop (4 GB) |
| `fig4d` | Figure 4D | 16-cell-type binary `~ donor + is_zone` PyDESeq2 + jackknife `TRADE` TWI | HPC (32 GB) |
| `fig4ef` | Figure 4E-F | 6 cell-type zone marker heatmaps (107 genes) and 35-gene core SPN signature | HPC (24 GB) |
| `fig5abcd` | Figure 5A-D | De novo D1 matrix Z1 vs Z4 GSEA (`1,401` terms), exact UCell v2.6.2, and 6 markers | Desktop (6 GB) |
| `fig5efgh` | Figure 5E-H | Seurat SNN-Louvain 4-cluster astrocyte D vs V GSEA (`1,301` terms), UCell, 4 markers | HPC (20 GB) |
| `fig5ij` | Figure 5I-J | Intrinsic astrocyte TGFB/SMO antagonism, 200-um SPN `SHH` delta, and 14 effectors | HPC (24 GB) |
| `fig5kl` | Figure 5K-L | Spatially constrained (`r = 200 um`) CellChat v2 Zone 1 and Zone 4 LR networks | HPC (32 GB) |
| `fig5mn` | Figure 5M-N | SPN-Astrocyte pathway family asymmetry and 12 Ephrin/Semaphorin deltas | HPC (32 GB) |
| `fig6ab` | Figure 6A-B | Mouse Slide-tags sample totals, 8-class barplot, Harmony UMAP, and CCFv3 slabs | Desktop (4 GB) |
| `fig6cde` | Figure 6C-E | Cross-species centroid & UCell homology (`48/48` boxes), 16 orthologs, `C4_03`/`s31` | Desktop (4 GB) |
| `fig6fghi` | Figure 6F-I | 2,041-injection Allen 57-node connectome parcellation (`ARI ~ 0.40`) and 3 nulls | Desktop (4 GB) |
| `fig7b` | Figure 7B | 17-gene zonal marker concordance between imputed snRNA-seq and Slide-tags | HPC (16 GB) |
| `fig7cd` | Figure 7C-D | Dorsal vs ventral aging TWI (`1,000` swap perms) and aging DEG trajectories | HPC (16 GB) |
| `fig7efg` | Figure 7E-G | Consensus `fastICA` (`k = 3`) GO:BP enrichment, 4 lifespan genes, 6x6 marker erosion | HPC (16 GB) |
| `fig7hi` | Figure 7H-I | Age-dependent cross-zonal correlation (`Z1-Zk`) and variance compression (`10k` perms) | HPC (16 GB) |

## Guardrails

- **Biological replicate unit:** Human spatial inference uses `19` donors (`s5-s38`; `18` donors excluding `s20` for fixed-micron spatial analyses), mouse uses `7` mice (`C1-C5, S1-S2`), and aging uses `122-144` donors (`131` for D1 matrix). Never treat individual nuclei as independent replicates for cross-donor differential expression, UCell paired tests, or aging models.
- **Donor `s20` coordinate scale quirk:** In the human Slide-tags release, donor `s20` spatial coordinates span `~70` units (`1/420x` scale vs `18,000-30,400 um` in other donors) and `s20` has `< 10` astrocytes in Zone 4. Exclude `s20` from fixed-radius analyses (`fig1h`, `fig1ijk`, `fig5ij`, `fig5kl`, `fig5mn`, and `fig5efgh` Z4 UCell), and normalize centroids by `||c4 - c1||` when aligning all 19 donors.
- **Zonal metadata transfer for Figure 4B-C:** In `Human_Slidetags_cell_metadata_all_cells.csv.gz`, `Spatial_NN_Zone` is populated on `High_Quality` nuclei (`562,735`) and missing on additional `Passed_Doublet_Removal` spatial nuclei; propagate zone labels via `k = 5` nearest high-quality spatial neighbors within `750 um` (scaled for `s20`).
- **UCell v2.6.2 leading-edge convention:** Figures 5B-C and 5F-G score the GSEA leading-edge gene set (`LE_genes`), not all genes in the GO term, using exact `UCell v2.6.2` `u_stat` (`ranks > 1500` capped to `1501`, all-uncapped cells set to `0.0`, denominator `n_genes * 1500`) summarized by per-donor **median** (`>= 10` cells per donor x zone).
- **Astrocyte 4-cluster contrast for Figure 5E:** Public `Astrocyte_GM.qs` stores `Spatial_NN_Zone` (`1-6`) rather than intrinsic 4-cluster labels (`D/C/V/P`). Reconstructing the four subtypes via exact Seurat SNN (`k = 20`, Jaccard `>= 1/15` on `harmony[:, :30]`) + Louvain (`resolution = 0.25`, merging `< 50`-cell singletons to nearest centroid) recovers all `16/16` Figure 3M markers and aligns Figure 5E GSEA with `Table S4` (`r = 0.998` across significant terms, `1,301/1,301` pathways, `ATP Synthesis NES = +2.97`).
- **CellChat `TGFB2_TGFBR3` cell-pair sign split:** In `Table S5` and `fig5kl`, `Astrocyte -> Astrocyte TGFB2_TGFBR3` is Zone 1-enriched (`+0.172`), whereas `Astrocyte -> MSN TGFB2_TGFBR3` is Zone 4-enriched (`-0.015`); always specify sender and receiver types.
- **Population aging `.h5ad` portal quirks (`Figure 7`):**
  1. `STR_D2_Matrix_SPN_filtered.h5ad` and `STR_D2_Striosome_SPN_filtered.h5ad` store scaled floats in `.X` and transformed log matrices in `layers['counts']` (double `normalize_total + log1p` in D2 Matrix; single `log1p` in D2 Striosome). `recipes/_fig7_utils.py` applies lossless 6-step Newton inversion (`max|raw - int| < 3e-4`) to recover integer UMI counts before pseudobulking.
  2. `STR_D1_Matrix_SPN_filtered.h5ad` and `STR_D2_Striosome_SPN_filtered.h5ad` omit the `zone` column; imputed zones reside in `obs['merge_step_6']` (`1-6`) and `obs['merge_step_4']` (`1-4`), respectively.
  3. Printed `"beta"` statistics in Figure 7H (`0.093..0.371`) are Pearson correlation coefficients `r` (`df = 109`), matching STAR Methods p.e12 rather than unstandardized per-year OLS slopes.
- **CCFv3 coordinates and Allen Connectivity mirroring (`Figure 6`):** Mouse coronal slice labels (`+4.3` to `+7.0 mm`) are CCFv3 AP millimeters from the anterior edge (`ccf_ap_um / 1000`), not Bregma. Each `100-um` Allen NRRD stores density in native injection hemisphere (`ML 57:114` right, `0:57` left); mirror left injections (`[:, :, ::-1]`) and average strictly across `25-um` `CP|ACB` voxels inside each `150-um` bin. In `Table S6`, `8/24` injections assigned to `domain_roi_full57 = VTA` have non-midbrain Allen source labels and `SNc` is absent (`7` `SNr` injections are plotted in `6G`).
- **Excel XML format:** Supplemental Tables S2 and S6 store strings as `inlineStr` XML nodes; parse via stdlib `zipfile` + `xml.etree.ElementTree`.
- **Documented discrepancies (`targets.toml`, `required = false, kind = "discrepancy"`):**
  1. **Figure 6E swapped gene titles (`fig6cde`):** Mouse `C4_03` (`+5.1 mm`) and human `s31` show that `Rxrg/RXRG` is dorsolateral (`mA = 0.764` vs `mC = 0.133`) and `Prkg1/PRKG1` is ventromedial (`mC = 2.521` vs `mA = 0.075`), matching Figure 6D directly above. Published Figure 6E swaps the two header labels (`Prkg1/PRKG1` over the left `Rxrg/RXRG` maps and vice versa). Recipe `fig6cde` keeps the left-to-right spatial maps and prints the scientifically true headers (`Rxrg/RXRG` left, `Prkg1/PRKG1` right).
  2. **Immutable 1:1 ortholog count (`fig6cde`):** Pinned `AllenInstitute/GeneOrthology` (`2023-11-13`) yields `16,762` 1:1 pairs vs `17,065` from rolling NCBI `gene_orthologs.gz`, reproducing all `48/48` correspondence boxes and all `16` conserved markers.
  3. **Figure 6H 24-node `Ctx` borderline Compact null (`fig6fghi`):** Reconstructing the unreleased `5,607`-voxel grid directly from `annotation_25.nrrd` and mouse SPNs yields `Ctx ARI = 0.3202` with borderline `Compact p = 0.0443` (plotted honestly as `*`) vs published `ARI ~ 0.312` (`p > 0.05`, unstarred); all 57-node and subcortical conclusions match (`ARI = 0.3951`, `70.45%` agreement, `10/10` subcortical models failing).
  4. **Figure 7C `D2 Striosome` missing `zone` column (`fig7cd`):** Public `STR_D2_Striosome_SPN_filtered.h5ad` lacks the `C/D/P/V` `zone` column; substituting `merge_step_4` (`1` vs `4`) yields stronger ventral TWI attenuation (`swap p = 0.001` vs published non-significant).
  5. **STAR Methods `MSigDB v2024.1` vs `v2025.1.Hs`:** Auditing `Table S3` (`1,401` terms) and `Table S4` (`1,301` terms) shows exact term-universe match to `MSigDB v2025.1.Hs` (`c5.go.bp.v2025.1.Hs.symbols.gmt`), which `fig5abcd`, `fig5efgh`, `fig5ij`, and `fig7efg` use.
  6. **Figure 4D rare interneurons (`TAC3/PVALB/SST`):** Exact STAR Methods binary `~ donor + is_zone` `TRADE` matches `13/16` cell types to `0.000-0.002`; the three public interneuron `.qs` objects contain genuine Z4 DE (`PVALB`: `2,855` DEGs), giving `TWI = 0.022-0.041` plotted unclipped on `0.00-0.05`.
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
