---
name: runpapers-10-1016-j-cell-2026-09-027
description: Reproduce figures and run new analyses on the Berackey et al. (Cell 2026) multiscale spatial transcriptomics atlas of the human basal ganglia (MERFISH+ and Stereo-seq integrated with primate and mouse spatial and single-nucleus references).
---

# Multiscale Spatial Atlas of Human Basal Ganglia Cell Types and Communities

**Paper:** Berackey BT, Tan Z, Wu G, Das SC, Li R, Esser B, Ye Q, Nafisi M, Park SS, Mendieta PAS, Berry J, Mamdani F, Zhu Q, Holmes TC, Li D, Wang T, Behrens MM, Ren B, Ecker JR, Bintu B, and Xu X. *Cell* 189(23), 7428-7446.e1-e11 (November 12, 2026).
**DOI:** `10.1016/j.cell.2026.09.027` | **PMID:** `43020025` | **Preprint:** `10.64898/2025.12.02.691876`

---

## What this paper did and found

The basal ganglia are deep subcortical brain nuclei beneath the cerebral cortex that coordinate voluntary movement, habit learning, and reward-guided behavior. Input structures—the dorsal striatum (**caudate nucleus** and **putamen**) and ventral striatum (**nucleus accumbens**, split into core and shell)—project through two major output nuclei, the **external globus pallidus (GPe)** and **internal globus pallidus (GPi)**, separated by white-matter axon bundles of the **internal capsule** and bordered medially by the **bed nucleus of the stria terminalis (BNST)** and the fluid-filled cerebral ventricle lined by **ependymal cells**.

Berackey et al. profiled postmortem human basal ganglia coronal tissue slabs from **four neurotypical adult male donors** (Table S1: Donor #1 Case `1311`, Donor #2 Case `5129`, Donor #3 Case `3924`, Donor #4 Case `2724`) using two complementary spatial transcriptomics technologies on adjacent tissue sections:

1. **MERFISH+ (673-gene targeted single-molecule imaging across 6 coronal sections, `4,691,940` cells after quality filtering):** High-sensitivity single-cell expression across anterior (`#3 AP18`, `#1 AP18`, `#4 AP19`) and posterior (`#4 AP26`, `#3 AP34`, `#1 AP34`) levels, mapped to the 60-group Human/Primate Mammalian Brain Atlas (HMBA) basal ganglia consensus taxonomy.
2. **Stereo-seq (whole-transcriptome capture across 3 coronal sections, `3,281,615` cells × `72,143` features):** Unbiased transcriptome-wide spatial profiling across anterior levels (`#1 AP18` chips 3+4, `#2 AP21` chip 11, `#4 AP19` chip 5) enabling discovery of regional transcriptional gradients beyond the 673-gene panel.

Key biological findings reproduced across Main Figures 1–7 and Supplemental Figures S1–S19:

- **Consensus cell-type spatial architecture (Figures 1–2, S1–S7):** MERFISH+ and Stereo-seq recover all 12 broad basal ganglia cell classes and 60 consensus groups, mapping dorsal direct-pathway (`STRd D1 Matrix/Striosome`) and indirect-pathway (`STRd D2 Matrix/Striosome`) spiny projection neurons (SPNs), ventral SPNs, eccentric SPNs (`STR D1D2 eSPN`), and pallidal core/shell projection neurons.
- **Regional specialization of oligodendrocytes, astrocytes, and immune-glial cells (Figures 3, S8–S10):** *Oligo OPALIN* dominates neuron-rich gray matter (`43.5%` of oligodendrocyte-lineage cells) while *Oligo PLEKHG1* enriches over fivefold in white matter (`17.5%` vs `3.2%` in putamen). Astrocytes split into six territory-locked molecular states (`WM_Astro`, `STR_Astro-1`, `STR_Astro-2`, `GP-TH_Astro`, `Ventricle_Astro`, and `ImAstro`), and immune-associated glia (`ImAstro`, `ImOligo`) concord strongly with human single-nucleus RNA-seq (`r = 0.694`).
- **Pathway marker and axon-guidance polarization (Figures 4, S11):** Direct- vs indirect-pathway SPNs separate sharply by *DRD1*/*RELN*/*TAC1* versus *DRD2*/*PENK*/*CHRM3*, while human snRNA-seq reveals opposing pallidal axon-guidance expression (*SEMA3E* 8.4-fold higher in GPe; *SEMA5A* 2.8-fold higher in GPi).
- **Unsupervised cellular communities and striosome borders across four species (Figures 5–6, S14–S18):** Local 150-µm neighborhood clustering recovers 14 anatomical spatial modules without manual drawing. Across human, rhesus macaque, common marmoset, and mouse, *Oligo OPALIN* and astrocytes form a conserved glial collar around the striosome-matrix boundary, while 74 astrocytic genes vary smoothly across that boundary in humans.
- **Dorsolateral-to-ventromedial transcriptional gradients (Figures 7, S12–S13, S19):** Whole-transcriptome Stereo-seq reveals a continuous dorsolateral (DL, e.g., *CNR1*, *STRIT1*, *NRGN*) to ventromedial (VM, e.g., *SYNPR*, *PDYN*, *NNAT*) axis conserved across human, macaque, marmoset, and mouse striatum, with human DL-enriched genes strongly driven by oligodendrocytes (`58.70%` in published Figure S19F) compared with mouse (`23.87%` in published Figure S19G; see Guardrails below for open-data recomputations).

---

## Data

All recipes read flat files directly from `$RP_DATA_DIR` (no subdirectories). The pack references **40 data files** across five public archives:

1. **Dryad Digital Repository (`10.5061/dryad.gxd25483c`, `CC0-1.0` Public Domain, 10 files, `9.35 GB`):** Primary human MERFISH+ (`6` `.h5ad`) and Stereo-seq (`3` `.h5ad`) matrices plus `README.md`. Marked `access = "controlled"` in `pack.toml` because Dryad API v2 requires a **free ORCID-linked OAuth Bearer token** (see free download guide below).
2. **Author Zenodo Archive (`10.5281/zenodo.23326670`, `MIT License`, `5.82 GB`):** Unauthenticated open ZIP (`BICAN_human_basal_ganglia_spatial_transcriptomics_manuscript_2025.zip`) holding analysis notebooks, 123-gene astrocyte subclustering `.h5ad` files (`astrocyte_subclustering.h5ad`, `final_filtered_adata_customCluster.h5ad`), four spatial-module CSVs (`3,250,780` cells), anatomical contour `.npy` polygons, and `cluster_cmap_final_updated_9172025.npy`. Recipes stream members directly from the ZIP using Python `zipfile` into `$TMPDIR` and clean up automatically.
3. **Elsevier Open CDN (`Data S1`, `CC-BY-NC-ND-4.0`, `19.1 MB`):** `1-s2.0-S0092867426011293-mmc2.xls` (BIFF8 Excel workbook with sheets `Encoding_probe`, `Adaptor_probe`, `Readout_probe`, and `Codebook`).
4. **MGI Ortholog Table (`15.1 MB`, open):** `HOM_MouseHumanSequence.rpt` for 1:1 mouse-human gene mapping.
5. **Allen Brain Cell (ABC) Atlas (`Allen Institute Terms of Use`, open S3):** HMBA Primate Basal Ganglia snRNA-seq (`20261031`), HMBA Macaque MERSCOPE and Marmoset Xenium spatial CSVs and batch-normalized expression `.h5ad` matrices (`20261101`), Whole Mouse Brain MERFISH + imputed + 10Xv3 (`20250531`), and Allen Mouse CCFv3 (`annotation_25.nrrd` + parcellation table).

### Free Step-by-Step Dryad Download Guide (`10.5061/dryad.gxd25483c`)

ORCID registration, Dryad login, Dryad API account creation, and downloading this `CC0-1.0` dataset are **100% free**. Complete copy-paste scripts with automatic `HTTP 429` backoff and all ten SHA-256 checksums are in [references/dryad-download-guide.md](references/dryad-download-guide.md). Summary of the four steps:

1. **Free ORCID login:** Register or sign in at `https://orcid.org/register`, then open `https://datadryad.org` -> **Login** -> **Sign in with ORCID**.
2. **Free Dryad API account:** Go to **My account** -> **API accounts** -> **Create a Dryad API account** to obtain your **Application ID** (`DRYAD_CLIENT_ID`) and **Secret** (`DRYAD_CLIENT_SECRET`).
3. **Mint a 10-hour OAuth Bearer token:**
   ```bash
   TOKEN=$(curl -fsS -X POST "https://datadryad.org/oauth/token" \
     -H "Content-Type: application/x-www-form-urlencoded;charset=UTF-8" \
     -d "client_id=${DRYAD_CLIENT_ID}&client_secret=${DRYAD_CLIENT_SECRET}&grant_type=client_credentials" \
     | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
   ```
4. **Download all 10 files flat into `$RP_DATA_DIR` (or download via browser while logged in at `https://datadryad.org/dataset/doi:10.5061/dryad.gxd25483c`):** Request `https://datadryad.org/api/v2/files/<FILE_ID>/download` with `-H "Authorization: Bearer ${TOKEN}"` (`curl -sS -L`), pausing ~25 seconds between files (and backing off on `HTTP 429`, since Dryad limits to ~3 downloads per short window). Preserve Dryad's exact flat filenames (`MERFSIH` spelling and `Donor3_AP19_Stereoseq_adata.h5ad`) and verify every SHA-256 digest using [references/dryad-download-guide.md](references/dryad-download-guide.md).

### Table S1 Donor Registry & Core HDF5 Schemas

| Donor (Table S1) | Case ID | Dryad MERFISH+ File(s) | Dryad Stereo-seq File | Critical Metadata Guard |
|---|---|---|---|---|
| **Donor #1** | `1311` | `Donor1_AP18_MERFSIH_adata.h5ad` (`845,287`), `Donor1_AP34_MERFSIH_adata.h5ad` (`1,124,161`) | `Donor1_AP18_Stereoseq_adata.h5ad` (`1,457,666`, `chip3+chip4`) | `#1 AP34` Zenodo CSV has negated `y`; Dryad `X_spatial` matches contours 1:1. |
| **Donor #2** | `5129` | None | `Donor2_AP21_Stereoseq_adata.h5ad` (`910,350`, `chip11`) | Printed Figure S2D mislabels `#2, AP21` as `#3, AP18`. |
| **Donor #3** | `3924` | `Donor3_AP18_MERFSIH_adata.h5ad` (`507,450`), `Donor3_AP34_MERFSIH_adata.h5ad` (`595,873`) | None | **Swapped internal `obs['AP_level']`**: `Donor3_AP18` stores `'34a'` and `Donor3_AP34` stores `'18a'`. |
| **Donor #4** | `2724` | `Donor4_AP19_MERFSIH_adata.h5ad` (`641,405`), `Donor4_AP26_MERFSIH_adata.h5ad` (`977,764`) | `Donor3_AP19_Stereoseq_adata.h5ad` (`913,599`, `chip5`) | Stereo-seq filename says `Donor3` by mistake (`obs['Donor_local_ID'] = 'Donor_2724_anterior'`); `Donor4_AP19` MERFISH+ `X` is `float32`; `#4 AP19` contours align to Zenodo CSV `(x, y)`. |

- **MERFISH+ `.h5ad` schema:** `X` is dense volume-normalized `log1p` expression (`float64`, except `Donor4_AP19` `float32`); `obsm['X_raw']` holds exact integer raw counts (`int64`, `0` blanks); `obsm['X_spatial']` (`float64`); `var_names` are 673 HGNC symbols (`var['Ensemble_ID']` holds Ensembl IDs); `obs` uses short taxonomy names (`Neighborhood`, `Class`, `Subclass`, `Group`, `Cluster`) retaining 2025 `MSN` labels (rename `MSN` -> `SPN` for 2026 display) plus `GlobalSpatialModule_annotation` and `MatrixStriosome_annotation`.
- **Stereo-seq `.h5ad` schema:** `X` (CSR `float64`) equals `layers['log1p_count']`; `layers['raw_count']` holds CSR `uint32` UMI counts; `obsm['spatial']` (`float64`); **`var_names` are Ensembl IDs (`ENSG...`)**, while HGNC gene symbols sit in `var['Gene']` (join across modalities on `var['Gene']` <-> MERFISH+ `var_names`).
- **HMBA snRNA-seq & cross-species spatial joins:** Join `HMBA-10xMultiome-BG-Human-log2.h5ad` `obs` index (`cell_label`) -> `hmba_cell_to_cluster_membership.csv` (`cluster_alias`) -> `hmba_cluster_to_cluster_annotation_membership.csv` -> `hmba_cluster_annotation_term.csv` (filtered via `hmba_cluster_annotation_term_set.csv` `name == 'Group'`). Convert ABC Atlas `log2(CPM+1)` to Scanpy `ln(1 + CP10K)` via `log1p(expm1(x * ln(2)) / 100)`. On Allen CCFv3 `annotation_25.nrrd`, voxel integers match the numeric suffix of `parcellation_label` (`CP = 672`, `ACB = 56`), not `parcellation_index`.

---

## Recipes

This pack includes **68 deterministic pure-Python PEP 723 recipes** covering **172 reproducible panels** across Main Figures 1–7 and Supplemental Figures S1–S19 (`902` locked targets in `targets.toml`: `771` required figure/text checks and `131` documented upstream discrepancies).

- **Quick laptop start (pure open S3 CSVs, `< 1.6 GB`, `<= 4 GB` RAM, `~2 min`):** `fig6hij` (Macaque striosome border, Figure 6H–J), `fig6klm` (Marmoset striosome border, Figure 6K–M), and `fig6nop` (Mouse striosome border, Figure 6N–P).
- **Cluster recommended (`>= 16 GB` RAM or multi-GB Dryad/Zenodo/HMBA/WMB archives):** All other 65 recipes (all CPU-only, zero GPU required; peak measured memory `<= 32 GB`).

| Figures | Recipe IDs | Summary |
|---|---|---|
| **Figure 1** | `fig1b`, `fig1g` | Stereo-seq (`#4 AP19`) and MERFISH+ (`#4 AP19`) spatial class maps and UMAPs |
| **Figure 2** | `fig2a`, `fig2b`, `fig2c`, `fig2de`, `fig2fg`, `fig2ijk` | 36×36 subclass concordance, cross-donor spatial maps, 60-group taxonomy, striosome/matrix & GP distributions |
| **Figure 3** | `fig3abc`, `fig3def`, `fig3ghij` | Non-neuronal/oligodendrocyte proportions & 20-gene DE, 6 astrocyte subtypes (UMAP, 46-gene heatmap, spatial markers) |
| **Figure 4** | `fig4e`, `fig4jkm` | D1 vs D2 Matrix SPN DE curve (`#1 AP34`) and human snRNA-seq *SEMA3E*, *SEMA5A*, *PENK*, *TAC1* |
| **Figure 5** | `fig5ab`, `fig5c`, `fig5de`, `fig5fgh` | 14 spatial modules, 57×13 cell-type enrichment heatmap, *PTHLH*/*STRd Chol* Ca vs Pu ratios, NAc SPN composition & *KIRREL3*/*TH* proxy |
| **Figure 6** | `fig6a`, `fig6bcd`, `fig6efg`, `fig6hij`, `fig6klm`, `fig6nop` | 4-species neuronal/interneuron conservation and striosome-matrix border collars (Human, Macaque, Marmoset, Mouse) |
| **Figure 7** | `fig7ab`, `fig7c`, `fig7def`, `fig7ghi` | Whole-transcriptome Stereo-seq regional DE heatmap, spatial markers, and 4-species DL–VM axis gradients |
| **Figures S1–S7** | `figs1ab`, `figs1efg`, `figs2a`, `figs2bcd`, `figs3ab`, `figs3cde`, `figs4ab`, `figs4c`, `figs5ab`, `figs5cd`, `figs6abd`, `figs6c`, `figs7bcde`, `figs7fgh` | QC distributions, replicate/cross-modality correlations, Harmony integration, 60-group UMAP & 153-gene dot plot, SPN/GP validation |
| **Figures S8–S11** | `figs8abc`, `figs8def`, `figs9a`, `figs9bcd`, `figs9efg`, `figs10a`, `figs10defg`, `figs10hij`, `figs11cd`, `figs11ef` | 6-section non-neuronal, oligodendrocyte, astrocyte, and immune spatial maps; *CALB1* & *PVALB* validation |
| **Figures S12–S13** | `figs12ab`, `figs12cdef`, `figs12gh`, `figs13d` | Mouse–human SPN homolog mapping (`CCFv3` + `WMB-10Xv3`) and `#3 AP34` D1 vs D2 DE replication |
| **Figures S14–S19** | `figs14abc`, `figs14defg`, `figs15ab`, `figs15fgh`, `figs16abcd`, `figs16efg`, `figs16hijkl`, `figs17abcdef`, `figs17ghi`, `figs18a`, `figs18bcdefg`, `figs19abc`, `figs19defg` | Cross-species striosome composition, *SST*/*CALB1* & *KIRREL3*/*TH* validation, human–mouse interneuron mapping, 74-gene astrocytic border gradient, and 4-species DL–VM Stereo-seq gradients |

**Panels not reproduced (`figures.toml`, 38 entries):** Study schematic (`1A`); raw spot/CID zooms requiring unreleased NeMO `dat-4wbh9vd` (`1C–F`) or unreleased Brain Image Library `10.35077/g.1187` raw spot/3D Cellpose soma-mask arrays (`1H–K`, `2H`, `4A–B`, `4D`, `4F–I`, `S1C–D`, `S7A`, `S7D` somatic row, `5H`/`S15H` raw spots, `S13E`); non-computational confocal IF / smFISH micrographs and un-deposited image quantifications (`4C`, `4L`, `5B` AHBA plates, `S11A–B`, `S13L–O`, `S15C–E`, `S15I–J`); un-deposited nuclear-only re-segmentation counts (`S10B–C`); un-deposited custom mouse MERFISH+ panels (`S13A–C`, `S13F–K`); and login-gated CAS BSDC Han et al. 2025 mouse whole-brain Stereo-seq (`S19H–M`).

---

## Guardrails

1. **Biological replicates are donors (`n = 4` humans), not single cells:** Millions of imaged cells within a tissue section are spatially autocorrelated pseudoreplicates. Never treat cell-level *p*-values as donor-level statistical evidence.
2. **Never trust `obs['AP_level']` in Donor #3 MERFISH+ or the filename of `Donor3_AP19_Stereoseq_adata.h5ad`:** Always map sections via `Donor_local_ID` and the Table S1 registry above.
3. **Never read `layers['log_count']` from Zenodo `final_filtered_adata_customCluster.h5ad` as log counts:** It was overwritten in place with z-scores (`min = -4.15`). Read true non-negative `log1p` counts from `astrocyte_subclustering.h5ad` (or Dryad `X` / `obsm['X_raw']`). Note also `obs['Astro_subtype']` stores `'Vascular_Astro'` for `Ventricle_Astro`.
4. **Key scientific caveats to communicate when interpreting results (full table in [references/discrepancy-catalog.md](references/discrepancy-catalog.md)):**
   - **Figure 5E cholinergic asymmetry does not generalize to all sections:** Published Figure 5D–E plots 4-section dorsal-striatum observed/expected (O/E) ratios rather than 2×2 odds ratios (`p = 0.021`). Adding the 5th section with both caudate and putamen (`#1, AP18`) strengthens *STR PTHLH-PVALB* caudate enrichment (`p = 0.009`) but **reverses *STRd Chol* (`Ca 1.256 > Pu 0.602`)**, making 5-section *STRd Chol* non-significant (`p = 0.117`).
   - **Figure S6D legend permutation:** Published Figure S6D cyclically permutes four SPN legend labels (`STRv D2`, `STR D2 SMYD2-HTR7`, `STR D1D2`, `STRv D1 NUDAP`) relative to Figures 2F, S6C, S7B, and the author color palette.
   - **Figure 7B DEG percentage denominator & typos:** The reported `4.51%` divided `27,069` DEGs by `600,000` (cells) instead of `72,143` Stereo-seq features (`37.52%`); printed `ERG1`/`ERG4` correspond to `EGR1`/`EGR4`.
   - **Figures 6F, 6I, 6L, 6O, S17 heatmaps:** Colorbars labeled `"Z-scored cell type fraction"` actually render row-wise min-max `[0, 1]` scaling (true Z-scores span `-2.48` to `+2.45`).
   - **Figure 2A legend swatch quirk:** Three printed legend dots in Figure 2A (`OPC`, `GPe MEIS2-SOX6 GABA`, `GPe SOX6-CTXND1 GABA`) differ slightly from the archived Zenodo `cluster_cmap_final_updated_9172025.npy` palette used on the spatial maps; `fig2a.py` preserves the archived map colors while matching the printed legend swatches.
   - **Figure S19F–G human vs. mouse DL oligodendrocyte shares:** Published Figure S19F–G reports `58.70%` oligodendrocyte-dominant DL genes in human versus `23.87%` in mouse; open-data recomputation yields `53.06%` in human (using HMBA human snRNA-seq `nz_share` at `r > 0.3`) and `6.86%` in mouse (using `WMB-10Xv3` `STRd+STRv` class-mean shares at `r > 0.4`, because `WMB-10Xv3` dissociates far fewer oligodendrocytes than spatial imaging). The human-over-mouse direction (`53.1% >> 6.9%`) holds across all open estimators.
   - **Mouse imputed `.h5ad` non-zero trap:** Do not compute mouse cell-class shares from non-zero indicators in `C57BL6J-638850-imputed-log2.h5ad` (imputation makes nearly every cell non-zero); use `WMB-10Xv3-STR-log2.h5ad` and `WMB-10Xv3-PAL-log2.h5ad`.
5. **Memory safety on large `.h5ad` matrices:** Stream large HDF5 matrices (`HMBA-10xMultiome-BG-Human-log2.h5ad` `15.6 GB`, `C57BL6J-638850-imputed-log2.h5ad` `50.2 GB`) in contiguous CSR row blocks via `h5py` rather than loading into RAM or using `anndata.read_h5ad(..., backed="r")` fancy indexing.

---

## Answering new questions

**Well-supported new questions:**
- Quantifying cell-type proportions, spatial co-localization, or striosome-vs-matrix enrichment across all 60 human basal ganglia cell types and 14 anatomical modules (at donor/section replicate level).
- Cross-species comparison of striatal projection neuron, interneuron, and glial regional composition across human, macaque, marmoset, and mouse using aligned HMBA/WMB taxonomies and MGI 1:1 orthologs.
- Whole-transcriptome spatial gene-expression queries across anterior human basal ganglia subregions in the three Stereo-seq sections (`72,143` features).
- Auditing MERFISH+ probe coverage and barcode design from `Data S1` (`1-s2.0-S0092867426011293-mmc2.xls`).

**Not supported by these datasets:**
- Subcellular RNA localization (nuclear vs somatic vs neuritic/axonal spot coordinates), 3D neuronal soma volume reconstruction, or confocal immunofluorescence/smFISH quantification (raw Brain Image Library `10.35077/g.1187` stacks and spots are not yet released).
- Sex-difference, disease, or aging inference (`n = 4` healthy adult male human donors only).
- Mouse whole-brain Stereo-seq replication (`Figure S19H–M`, login-gated on CAS BSDC).

### Worked Example (Lightweight Open Data)

Compute the QC-passing striatal cell counts by broad HMBA `Class` in the open common marmoset Xenium spatial atlas (`marmoset_xenium_cell_metadata.csv`, `marmoset_xenium_mmc_results.csv`, `marmoset_xenium_cell_anatomical_annotations.csv`):

```python
import os
from pathlib import Path
import pandas as pd

data_dir = Path(os.environ["RP_DATA_DIR"])
md = pd.read_csv(
    data_dir / "marmoset_xenium_cell_metadata.csv",
    usecols=["cell_label", "abc_atlas_visualization"],
)
qc = set(md.loc[md["abc_atlas_visualization"].astype(str) == "True", "cell_label"])

aa = pd.read_csv(
    data_dir / "marmoset_xenium_cell_anatomical_annotations.csv",
    usecols=["cell_label", "STR"],
)
in_str = set(aa.loc[aa["STR"].astype(str) == "True", "cell_label"])

mm = pd.read_csv(
    data_dir / "marmoset_xenium_mmc_results.csv",
    usecols=["cell_label", "Class"],
)
sub = mm[mm["cell_label"].isin(qc & in_str)]
print(sub["Class"].value_counts().head(5))
```

Expected output:

```text
Class
CN LGE GABA    471288
Astro-Epen     136870
OPC-Oligo      128802
Vascular       109141
CN MGE GABA     31610
Name: count, dtype: int64
```
