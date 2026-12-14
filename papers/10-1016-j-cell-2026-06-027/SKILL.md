---
name: runpapers-10-1016-j-cell-2026-06-027
description: Whole-transcriptome (~23,000 genes) and isoform-resolved (~10,000 isoforms + ~23,000 genes) RT&T-AMP-MERFISH spatial transcriptomics atlas of the adult mouse brain covering all 65 reproducible main and supplemental panels (Figures 2-7, S2B-S9D): de novo Hotspot modules, Allen CCFv3/ISH/scRNA-seq validation, context-dependent DE, Notch1/vascular/opioid signaling, cortical IT laminar pseudotime, and cell-type/regional alternative splicing (Cohen, Halpern et al., Cell 2026, DOI 10.1016/j.cell.2026.06.027, PMID 42462710).
---

# Whole-Transcriptome and Isoform-Resolved RT&T-AMP-MERFISH Mouse Brain Atlas (Cohen, Halpern et al., Cell 2026)

## What this paper did and found

Cohen, Halpern, Blosser, Che, Pan, and Zhuang (*Cell* 189(19), 6189-6207.e1-e10, 2026; DOI `10.1016/j.cell.2026.06.027`, PMID `42462710`, `CC-BY-4.0`) developed **RT&T-AMP-MERFISH**, an in situ reverse-transcription and T7 RNA amplification chemistry enabling sensitive MERFISH imaging with 4-6 encoding probes per transcript. They imaged two adult male C57BL/6J mouse brain coronal atlases—a whole-transcriptome (`WT`) panel targeting `22,930` genes across 4 sections (`146,863` cells; `473.2M` barcodes) and an isoform-resolved (`ISO`) panel targeting `22,930` genes plus `9,754` non-blank isoforms (`4,302` genes) across 3 posterior sections (`129,563` cells; `312.5M` barcodes)—benchmarked against bulk RNA-seq (`GSE305735`), Allen Mouse Brain Atlas (CCFv3 Nissl, ISH histology, 200-um Grid Energy), and Yao et al. (2023) WMB-10Xv3 scRNA-seq.

- **RT&T-AMP validation & transcriptome-scale imaging (Figures 1-2, S1-S2):** In situ T7 amplification detects transcripts with 1-5 probes (wet-lab micrographs and un-deposited pilot runs in `1A-1D`, `S1`, `S2A` are inventoried in `figures.toml`). Across ~23,000 genes, 90-bit MERFISH shows `r = 0.97` replicate reproducibility (`fig2b`), correlates with bulk FPKM (`r = 0.83`, `fig2c`) across 15 length (`figs2b`) and 6 GC (`figs2c`) bins, and recovers 14 canonical spatial markers (`fig2d`).
- **CCFv3 overlays, Allen ISH validation, & anterior Hotspot modules (Figures 3, S3-S4):** Deterministic unsupervised Leiden landmarks (`7` clusters at resolution `0.25` vs. `~10` in STAR Methods) are displayed on deposited CCFv3-registered coordinates with warped Allen Nissl overlays (`figs3a`-`figs3d`; SimpleElastix registration is not re-executed). Anterior 200-um maps compare against Allen ISH Grid Energy (`figs3e`-`figs3g`) and histology (`figs3h`). De novo Bernoulli Hotspot (`25 x 25 um` raw counts, `k = 36`, `FDR < 0.01`, `fig3a`, `figs4a`) finds `9,974` spatially variable genes (exact `7/7` coarse and `56` vs. `51` fine modules vs. `Table S3`), while spatial maps (`3B`-`3F`, `S4B`-`S4C`) score raw counts on `Table S3` gene sets for 7 coarse territories, 51 fine modules, cortical lamina, small structures (`SSp-m4`, `CLA/EP`, `PIR`, `OT`, `VL`), `IG`, and `LSr`.
- **Cell-type taxonomy, scRNA-seq validation, context DE, & signaling (Figures 4, S5-S6):** De novo clustering and 100-D Seurat CCA + MNN transfer from Yao et al. (2023) scRNA-seq (`figs5d`) resolve 13 major classes (`fig4a`) and 41 fine types (`figs5a`-`figs5c`, `fig4b`). Isocortex-vs.-non-cortical DE highlights regional specialization in `Inhibitory_Pvalb` (`183` DEGs, `fig4c`) and `Inhibitory_Vip` (`63` DEGs, `fig4d`); `100 um` density (`> q80` vs. `< q20`) separates contractile dense from angiogenic sparse SMCs (`fig4e`). Proximity mapping (`1,454` CellTalkDB pairs) resolves 20 `Notch1` ligands (`fig4f`, `figs6c`), cortical `Ccn3-Notch1` (`fig4g`), ventral `Dlk1-Notch1` (`fig4h`), vascular `Pdgfb-Pdgfrb` (`figs6a`), and striatal `Pdyn-Oprk1` (`figs6b`).
- **Isoform-resolved atlas, cortical gradients, & regional splicing (Figures 5-7, S7-S9):** Simultaneous imaging of `9,754` isoforms (`8,512` 6-probe, `531` 5-probe, `711` 4-probe; `fig5a`, `fig5d`) retains gene bulk correlation (`r = 0.82`, `fig5b`), achieves `r = 0.96` isoform reproducibility and `r = 0.69` vs. Salmon TPM (`0.49` at 4 probes to `0.71` at 6 probes, `fig5c`). Entropy (`fig5e`) and 3-replicate posterior Hotspot (`figs7a` de novo matrices; `figs7b`-`figs7c` and `fig5f` using `Table S3` gene sets scored from raw counts) reveal single-isoform dominance and spatial switching validated against Allen ISH (`fig5g`-`fig5h`). Cell-type enrichment (`fig6a`-`fig6d`) resolves neuronal/glial splicing switches. Cortical IT depth and Haghverdi DPT (`figs8a`-`figs8d`) map 500 gradient genes and laminar switching (`Cacna1e`, `Lamp5`). Area-density enrichment resolves choroid plexus (`fig7a`-`fig7b`, `figs9a`-`figs9b`) and hippocampal `CA1`/`CA2-3`/`DG` (`fig7c`-`fig7d`, `figs9c`-`figs9d`) isoform specialization.

## Data

All open data inputs download into `$RP_DATA_DIR` via `rp run` with verified byte size, MD5, and SHA-256 (zero controlled-access files or runtime API calls). Exon/CDS coordinates and sequences come from Ensembl 102 (`GRCm38.102`); static `Slc31a1-201/202` protein domains in `recipes/_slc31a1_domains.py` were retrieved from Ensembl REST 116 (matching the identical 196-aa and 130-aa translations).

| Data Group / ID | Filenames in `$RP_DATA_DIR` | Format / Size | Grain, Key Columns, Units, & Joins |
|---|---|---|---|
| `cellxgene_wt_labels` | `cellxgene_WT_labels.h5ad` | `.h5ad` (1.52 GB) | `146,863` cells x `22,930` genes (`X` raw, `layers/logNormCounts = log1p(1e4*X/sum)`, `raw/X` has `22,933`). `obs`: `sample` (`1-2` ant., `3-4` post.), `cell_label` (`41`), `annot` (1-based CCFv3 rank), `ccf_z`/`ccf_y` & `global_x`/`global_y` (`um`). `obsm` empty. |
| `cellxgene_iso_labels` | `cellxgene_ISO_labels.h5ad` | `.h5ad` (392 MB) | `129,563` cells x `32,684` features (`X` raw; `layers`/`raw`/`obsm` empty). `obs`: `sample` (`5-6` M1, `7` M2, post.), `cell_label` (`36`), `annot`, coords (`um`). `var/codebook`: `ISO_Codebook_1` (`19,697`), `_2` (`3,233`), `_3` (`9,754` `ENSMUST`). |
| `binned_wt_ccf`, `binned_iso_ccf` | `binned_WT_ccf.h5ad`, `binned_ISO_ccf.h5ad` | `.h5ad` (1.15, 1.88 GB) | `25 x 25 um` CSR bin counts: WT **ant. `S1-S2` only** (`70,722` x `22,930`, `AP = 166`) and ISO post. `S5-S7` (`161,751` x `32,684`, `AP = 307`). `obsm/spatial` = `(ccf_z, ccf_y)` (`um`). |
| `raw_barcodes_wt`, `raw_barcodes_iso` | `raw_barcodes_ccf_{WT,isoform}_samples.parquet` | Parquet (2.48, 1.88 GB) | `473.2M` WT & `312.5M` ISO barcodes (`global_x/y/z`, `codebook`, `gene`, `ccf_z/y`, `sample`). **No `fov`/`ccf_x`; `float16` coords.** Contiguous row groups per `(sample, codebook)`. |
| `cell_boundaries` | `cell_boundaries.parquet` | Parquet (4.37 GB) | `1,735,785` 3D Cellpose z-polygons (`S1-S7`, 2 row groups; WKB `geometry` = `99.58%` of bytes). Join via `(sample, cell_id == obs_names)`. |
| `geo_gene_fpkm`, `geo_transcript_fpkm` | `GSM9183702_gene_fpkm.xlsx`, `GSM9797113_transcript_fpkm.csv.gz` | Excel / CSV.gz (10.1 MB) | Unamplified 14-wk male C57BL/6J bulk RNA-seq (`GSE305735`): `54,427` gene FPKMs (`Sample_1`) & `140,992` Salmon TPMs (split `Name` on `\|`, strip `.version`). |
| `table_s1`..`table_s5` | `1-s2.0-S0092867426007476-mmc{2..5}.xlsx`, `mmc6.csv` | Excel / CSV (39.3 MB) | `mmc2`: 90-bit codebooks (`978` `Blank-*` in `ISO_Codebook_3`). `mmc3`: 4/5/6 probe counts. `mmc4`: Hotspot modules (`min = 30` ant., `100` post.). `mmc5`: 13-sheet DE (`22,933` rows). `mmc6`: `1,454` LR scores. |
| `ensembl_grcm38_102_{gtf,cdna,ncrna}` | `Mus_musculus.GRCm38.102.{gtf,cdna.all.fa,ncrna.fa}.gz` | GTF/FASTA.gz (116.5 MB) | Release 102 exon/CDS coords (`9,754/9,754` isoforms) plus cDNA/ncRNA FASTAs for length/GC binning (`figs2b`-`figs2c`). |
| `allen_ccf_{annotation,structure_graph,nissl}` | `annotation_25.nrrd`, `structure_graph_1.json`, `ara_nissl_25.nrrd` | NRRD / JSON (30.2 MB) | 25-um CCFv3 annotations (`AP = 166`, `307`), 1,327-node ontology (`obs["annot"]` decoding), and 25-um Nissl (`figs3b`-`figs3c`). |
| `go_mgi_gaf`, `go_basic_obo` | `mgi_2026-03-25.gaf.gz`, `go-basic_2026-03-25.obo` | GAF/OBO (45.8 MB) | Immutable `2026-03-25` MGI/GO snapshots for offline `fig4c`-`fig4e` `g:SCS` enrichment. |
| `allen_ish_*` (22 JPEGs) | `allen_ish_<Gene>_<ImageID>_ds4.jpg` | JPEG (~2.3 MB) | Coronal RH Allen ISH micrographs: 9 posterior (`5G`/`5H`), 1 anterior `Mef2c` (`S3E`), 12 anterior validation genes (`S3H`). |
| `allen_grid_*` (Grid Energy ZIPs) | `<Gene>_ds<DatasetID>_energy.zip` | ZIP (~0.1-0.3 MB ea.) | Coronal 200-um 3D Allen ISH energy volumes (`67 x 41 x 58` float32 `energy.raw`, `AP = 21` RH) for `figs3e`-`figs3g` (intact `Thbs4` `77874596`). |
| `abc_wmb_10xv3_*`, `abc_atlas_*` (12 files) | `gene.csv`, `cell_metadata_with_cluster_annotation.csv`, `WMB-10Xv3-{Isocortex-1,Isocortex-2,OLF,HPF,CTXsp,STR,PAL,TH,HY,MB}-raw.h5ad` | CSV / `.h5ad` (~78.1 GB) | Yao et al. (2023) ABC Atlas 10Xv3 scRNA-seq reference across 9 coronal-matched brain regions for de novo 100-D CCA + MNN transfer (`figs5d`). |

## Recipes

All **65** reproducible panels (`34/38` Main Figures 2-7 + `31/33` Supplemental Figures S2B-S9D; `65/71` total) are standalone MIT PEP 723 Python scripts (`uv run --script`, `$RP_SEED = 0`, offline). Non-reproduced wet-lab fluorescence/pilot panels (`1A-1D`, `S1`, `S2A`) and raw fluorescence sub-views inside `2A`, `5A`, `S3B`, `S3C` are inventoried in `figures.toml`.

### Main Figures (34 recipes)

| Recipe | Panel | Summary | RAM |
|---|---|---|---|
| `fig2a` | 2A | Decoded ~23k-gene FOV (`S2, FOV 316`, soma-constrained `float16`) & 90-bit check | 6 GB |
| `fig2b` | 2B | Anterior WT replicate log-log scatter (`S1` vs. `S2`, `r = 0.97`, `22,930` genes) | 4 GB |
| `fig2c` | 2C | WT MERFISH counts vs. `GSM9183702` bulk FPKM (`r = 0.83`) | 4 GB |
| `fig2d` | 2D | 2x7 anterior `S1` raw-molecule maps of 14 class markers (`AP = 166`) | 6 GB |
| `fig3a` | 3A | De novo anterior Hotspot matrix + `Table S3` coarse (`7`) & fine (`51`) bars | 14 GB |
| `fig3b` | 3B | Four coarse `Table S3` modules (`Striatum`, `Cortex`, `Fiber tract`, `Ventricles`) on `S1` | 8 GB |
| `fig3c` | 3C | Five cortical-layer fine modules (`A-III-6`, `A-IV-13`, `A-II-3`, `A-IV-15`, `A-IV-1`) | 6 GB |
| `fig3d` | 3D | Five small-structure fine modules (`SSp-m4`, `CLA/EP`, `PIR`, `OT`, `VL`) | 6 GB |
| `fig3e` | 3E | Indusium griseum (`IG`, `34` genes) map on `S1` + zoom (`Scgn`, `Cabp7`) | 6 GB |
| `fig3f` | 3F | Rostral lateral septum (`LSr`) module on `S1` + `Glp1r`, `Rasd1`, `Trpc4`, `Zic1-5` | 6 GB |
| `fig4a` | 4A | All-cell de novo UMAP (`146,863` cells, 13 classes) + posterior `S4` map | 8 GB |
| `fig4b` | 4B | Neuronal-subtype de novo UMAP (`31` legend groups) + posterior `S4` map | 6 GB |
| `fig4c` | 4C | `Inhibitory_Pvalb` cortex-vs.-non-cortical volcano (`183` DEGs) + 12 `g:SCS` GO bars | 4 GB |
| `fig4d` | 4D | `Inhibitory_Vip` volcano (`63` DEGs, `Vip` clamped at `y = 10`) + 10 GO bars | 4 GB |
| `fig4e` | 4E | Dense vs. sparse SMC (`100 um`, `> q80` vs. `< q20`) zooms, volcano, & GO bars | 8 GB |
| `fig4f` | 4F | 2x10 anterior `Notch1` colocalization maps (`S2`, de novo from WT `.h5ad`) | 4 GB |
| `fig4g` | 4G | `Ccn3-Notch1` ant./post. maps + 22x22 interaction dot plot (`>=5` ligand+ nb) | 4 GB |
| `fig4h` | 4H | `Dlk1-Notch1` ant./post. maps + 22x22 interaction dot plot | 4 GB |
| `fig5a` | 5A | Single-FOV ~10k-isoform map (`S5, FOV 684`, soma-constrained `float16`) + `Abl1` inset | 4 GB |
| `fig5b` | 5B | ISO gene-level MERFISH counts (`22,930` genes) vs. `GSM9183702` bulk FPKM (`r = 0.82`) | 6 GB |
| `fig5c` | 5C | Isoform replicate scatter (`r = 0.96`), vs. Salmon TPM (`r = 0.69`), & 6/5/4-probe bars | 6 GB |
| `fig5d` | 5D | Targeted isoforms per gene histogram across `4,301` named `ISO_Codebook_3` genes | 2 GB |
| `fig5e` | 5E | Normalized Shannon entropy `H / log2(N)` histogram (6-probe multi-isoform genes) | 6 GB |
| `fig5f` | 5F | Distinct `Table S3` posterior modules per gene (`911` genes) + exact `hotspotsc` check | 18 GB |
| `fig5g` | 5G | Six-gene (`Crym`..`Tmem108`) `S5` single-cell scatter (`AP = 307`) + ISH + schematics | 4 GB |
| `fig5h` | 5H | Three-gene (`Rapgef5`, `Hs6st2`, `Cdk14`) `S5` 4-vs.-6-probe scatter + ISH + schematics | 4 GB |
| `fig6a` | 6A | `S5` `25-um` pixel enrichment (`99.2`th pct, `AP = 307`) & schematics (`Mef2c`..`Tcf4`) | 6 GB |
| `fig6b` | 6B | 26-cell-type x 11-isoform pooled `log2` enrichment heatmap (`[-5, +5]`) for 6A | 4 GB |
| `fig6c` | 6C | 26-cell-type x 10-isoform pooled `log2` enrichment heatmap (`Gphn`..`5031439G07Rik`) | 4 GB |
| `fig6d` | 6D | `S5` `25-um` pixel enrichment (`99.2`th pct, `AP = 307`) & schematics for 6C | 6 GB |
| `fig7a` | 7A | CCFv3 CP diagram, `S5` pixel maps, & `Slc31a1` protein domains (`Lepr`..`Atp2b2`) | 6 GB |
| `fig7b` | 7B | Choroid plexus area-density enrichment bars across `S5-S7` (`y = 1.0`, SEM) | 4 GB |
| `fig7c` | 7C | CCFv3 `CA1`/`CA2-3`/`DG` diagram, `S5` pixel maps, & schematics (`Tafa1`..`Ifitm10`) | 6 GB |
| `fig7d` | 7D | Hippocampal `CA1`/`CA2-3`/`DG` area-density enrichment bars across `S5-S7` (SEM) | 4 GB |

### Supplemental Figures (31 recipes)

| Recipe | Panel | Summary | RAM |
|---|---|---|---|
| `figs2b` | S2B | MERFISH vs. bulk correlation, slope, & intercept across 15 length bins | 4 GB |
| `figs2c` | S2C | MERFISH vs. bulk correlation, slope, & intercept across 6 GC bins | 4 GB |
| `figs3a` | S3A | Leiden landmarks on deposited CCFv3 coords vs. Allen mask (`AP = 166`) | 4 GB |
| `figs3b` | S3B | Four-channel inputs (RNA proxy & Leiden landmarks vs. `ara_nissl_25.nrrd` & masks) | 4 GB |
| `figs3c` | S3C | Two-color overlay of RNA density proxy on deposited CCFv3 coords & Allen Nissl | 4 GB |
| `figs3d` | S3D | Anterior `S2` Leiden clusters on deposited CCFv3 coords + leaf borders | 4 GB |
| `figs3e` | S3E | `Mef2c` high-res & 200-um MERFISH vs. Allen ISH histology & Grid Energy | 6 GB |
| `figs3f` | S3F | Cumulative spatial correlation CDF: MERFISH vs. Allen ISH Grid Energy | 6 GB |
| `figs3g` | S3G | Side-by-side 200-um MERFISH & Allen ISH across 72 tiles (`68` unique genes) | 6 GB |
| `figs3h` | S3H | High-res MERFISH single-molecule maps paired with Allen ISH (12 markers) | 4 GB |
| `figs4a` | S4A | De novo anterior Hotspot matrices: Replicate 1, Replicate 2, and `R1 - R2` | 14 GB |
| `figs4b` | S4B | All 51 fine `Table S3` anterior modules scored from raw counts (`S1` & `S2`) | 8 GB |
| `figs4c` | S4C | Hierarchical `Table S3` anterior maps across 7 coarse & 51 fine modules (`S1`) | 6 GB |
| `figs5a` | S5A | Ant. (`S1`) & post. (`S4`) spatial maps of 11 non-neuronal cell classes | 4 GB |
| `figs5b` | S5B | Ant. (`S1`) & post. (`S4`) spatial maps of 14 cortical neuronal subtypes | 4 GB |
| `figs5c` | S5C | Ant. (`S1`) & post. (`S4`) spatial maps of 15 non-cortical neuronal subtypes | 4 GB |
| `figs5d` | S5D | Confusion matrix: MERFISH clusters vs. 100-D CCA + MNN Yao transfer | 32 GB |
| `figs6a` | S6A | Vascular (`Pdgfb-Pdgfrb`) `100 um` map (`S1`/`S4`) & 22x22 dot plot | 4 GB |
| `figs6b` | S6B | Striatal opioid (`Pdyn-Oprk1`) `100 um` map (`S1`/`S4`) & 24x24 dot plot | 4 GB |
| `figs6c` | S6C | Posterior (`S4`) `Notch1` maps for 20 ligands (CCF-space `100 um` ceilings) | 4 GB |
| `figs7a` | S7A | De novo 3-rep (`S5`, `S6`, `S7`) exact `hotspotsc` posterior correlation matrices | 20 GB |
| `figs7b` | S7B | Low-res (`Table S3`, `P-I`..`P-X` + `P-U`) posterior maps scored from raw counts | 16 GB |
| `figs7c` | S7C | Medium-res (`Table S3`, `P-I-1`..`P-U-2`) posterior maps scored from raw counts | 16 GB |
| `figs8a` | S8A | Cortical IT Haghverdi DPT vs. pial-to-white-matter depth across 7 slices | 6 GB |
| `figs8b` | S8B | 500 depth-binned IT genes (25/bin quota; broader background gradient than print) | 6 GB |
| `figs8c` | S8C | Cortical-depth laminar switching of `Cacna1e-203/204/205` (`S5-S7`) | 4 GB |
| `figs8d` | S8D | Cortical-depth laminar switching of `Lamp5-201` & `Lamp5-203` (`S5-S7`) | 4 GB |
| `figs9a` | S9A | `S5` `25-um` maps & schematics for 26 isoforms across 10 CP genes | 4 GB |
| `figs9b` | S9B | Choroid plexus enrichment bars across `S5-S7` (10 genes, 26 isoforms, SEM) | 4 GB |
| `figs9c` | S9C | `S5` `25-um` maps & schematics for 24 isoforms across 10 hippocampal genes | 4 GB |
| `figs9d` | S9D | Hippocampal `CA1`/`CA2-3`/`DG` bars across `S5-S7` (10 genes, 24 isoforms) | 4 GB |

## Guardrails

- **Biological replicate unit (`2` MERFISH mice / `7` sections vs. `3` bulk mice):** MERFISH data derive from 2 adult male C57BL/6J mice across 7 coronal sections (`WT` ant. `S1-S2`, post. `S3-S4`; `ISO` post. `S5-S6` M1, `S7` M2); bulk RNA-seq (`GSE305735`) uses 3 mice. Never treat single cells as independent biological replicates; verify consistency across `S1-S4` or `S5-S7`.
- **CRITICAL `obs["annot"]` Allen CCFv3 encoding trap:** In both `cellxgene_*_labels.h5ad` files, `obs["annot"]` (`0..1314`) is **NOT** a raw Allen `structure_id`; it is the **1-based index into all `1,327` structures in `structure_graph_1.json` sorted ascending by `structure_id`** (`0` = unannotated). Always decode via:
  ```python
  nodes = []
  def walk(n, in_iso=False):
      iso = in_iso or (n["id"] == 315)  # 315 = Isocortex
      nodes.append((n["id"], iso))
      for ch in n.get("children", []):
          walk(ch, iso)
  for root in structure_graph["msg"]:
      walk(root)
  nodes.sort(key=lambda x: x[0])
  isocortex_annot_ranks = {i + 1 for i, (_, iso) in enumerate(nodes) if iso}
  ```
- **Codebook blanks, unnamed isoforms, and gene-count offsets:** `ISO_Codebook_3` has `10,732` rows = `9,754` isoforms (`8,512` 6-probe, `531` 5-probe, `711` 4-probe) + **`978` `Blank-*` rows** (strip before `5C-5F`). Two 6-probe IDs (`ENSMUST00000179505`, `ENSMUST00000178343`) lack names and are absent from `GSM9797113_transcript_fpkm.csv.gz` (`9,752/9,754`). `WT_Codebook_1` (`19,717`) and `_2` (`3,233`) share `20` genes (`22,930` unique in `X`; `raw/X` & `Table S4` have `22,933` with `Fbn2`, `Gm35188`, `H2-Eb1`).
- **Coordinate units, `float16` quantization, & Parquet projection:** `(ccf_z, ccf_y)` and `(global_x, global_y)` are in **`um`**. Plot hemispheres as `x = ccf_z` vs. `y = ccf_y` (`ax.invert_yaxis()`); `Table S5` global colocalization scores (`4F-4H`, `S6A-S6C`) and `4E` use unaligned `(global_x, global_y)` `100 um` `cKDTree` queries, whereas `figs6c` spatial maps count Sample-4 `100 um` neighbors in plotted `(ccf_z, ccf_y)` (matching all 20 printed colorbars). Both barcode Parquets store coords in IEEE-754 **`float16`** (`1.0 um` in `2A`, `2.0 um` `global_y` in `5A`) and omit `fov`/`ccf_x`; cast to `float32`, get FOV bounds from `cell_boundaries.parquet`, and note `fig2a`/`fig5a` use deterministic soma-constrained sub-ULP unpacking solely for visual rendering without altering metrics. In `cell_boundaries.parquet`, WKB `geometry` is `99.58%` of bytes; always project metadata first.
- **De novo raw-count pipelines, module-list scope, & storage quirks:**
  - *De novo Hotspot (`_wt_hotspot_denovo.py`, `_trackb_supp_denovo.py`):* Anterior (`3A`, `S4A`) and posterior (`5F`, `S7A-S7C`) run exact `hotspotsc` (unweighted symmetric `k = 36`, 30-bin linear-logit Bernoulli, conditional pairwise Z, `FDR = 0.05`) on raw `25 x 25 um` counts. Anterior recovers `9,974` `FDR < 0.01` genes (`99.84%` autocorrelation overlap with `Table S3`'s `8,794` assigned genes—not partition agreement; `8.0%` pairs `< -4`), exact **`7/7` coarse** (`ARI = 0.442`, `NMI = 0.562`, `0.69-0.79` Jaccard on `A-I`/`A-V`/`A-VI`/`A-VII`, `0.691` on `IG`), and **`56` fine** (vs. `51`; `ARI = 0.274`, `NMI = 0.553`). Posterior recovers `12,724` `FDR < 0.01` transcripts (vs. `12,676`; `89.9%` overlap with `11,723` assigned; `9.1%` pairs `< -4`), exact **`10/10` coarse** (`ARI = 0.44`, `NMI = 0.53`), and **`28` fine** (vs. `24`; `ARI = 0.33`, `NMI = 0.52`). In `S7A`, regressing per-bin `log10(total counts)` across the deposited non-empty `25 um` bins leaves the lower-right `P-VIII/P-VII/P-IX` gray-matter block lighter pink (`10.2%` [`0.1017`] vs. `~35%` saturated dark red in print) with more dark-blue negative pairs (`2.8%` [`0.0284`] vs. `~0.6%` in print). All module maps and bars (`3A-3F`, `5F`, `S4B`, `S4C`, `S7B`, `S7C`) use `Table S3` gene lists scored from raw counts.
  - *CCFv3 display, 100-D CCA/MNN, & Cortical DPT:* `S3A-S3D` display deposited CCFv3-registered coords alongside deterministic thread-invariant Leiden clusters (`7` clusters at resolution `0.25` vs. `~10` in STAR Methods) and warped Allen Nissl overlays without re-running SimpleElastix. `S5D` runs de novo 100-D CCA + MNN transfer from 9-region Yao et al. `.h5ad` files (`32 GB` RAM), yielding **`37`** subclasses `> 200` cells vs. **`46`** printed columns (`Cortex L2/3 RSP` -> `L2/3 IT`, `Cortex 6b` -> `L6 CT`; `Striatum_LSr` and `Hypothalamus` spread across columns). `S8A-S8D` compute cortical depth and 3-component Haghverdi DPT across 7 slices: `S8A` matches printed depth correlation (`r = 0.854` vs. `0.835`), though our pseudotime spans `0..1` evenly whereas print concentrates cells at `0..0.3` (darker purple maps). In `S8B`, selecting the top 25 peaking genes in each of 20 equal-cell depth bins across 191 sliding 600-cell windows is our construction of STAR Methods' balanced 500-gene selection (the paper ranks genes by reproducibility, depth correlation, and dynamic range while balancing superficial against deep without per-bin quotas; the per-bin quota is what forces a straight diagonal). Our 500 selected genes have broader depth profiles than the paper's sharply peaked genes, so our heatmap background is a broad red-to-blue gradient (`67.3%` with `|z| < 1` and `~15%` below `-1` blue, vs. `~95%` `|z| < 1` and `~0.1%` below `-1` pale background in print; recorded as `figs8b:frac_abs_z_lt_1`). Dropping the second per-gene z-score across windows does not reproduce print either, leaving `99.9%` of cells near zero (maximum `1.4`) and losing the dark-red ridge.
  - *Storage & formula details:* `binned_*_ccf.h5ad` store `layers/csc_counts` as `csr_matrix`; `binned_WT_ccf.h5ad` covers **anterior `S1-S2` only**; `obsm` is empty in both `cellxgene_*.h5ad`. In `4E`, dense/sparse SMCs use strict `> q80` (`>= 9`) vs. `< q20` (`0`) tails + Scanpy Wilcoxon log2FC (`r = 0.9998`). In `4F-4H` & `S6A-S6C`, exclude self-pairs (`cell_l != cell_r`), keep receptor+ cells with `>= 5` ligand+ neighbors, and drop `Other`. `5G`/`5H` plot single-cell scatter (`S5`); `6A`/`6D`/`7A`/`7C`/`S9A`/`S9C` plot `25-um` `S5` pixel enrichment (`sigma = 1.05`, `99.2`th-pct scaling); `6B`/`6C` use `clip(log2((ct_mean + 1e-6)/(global_mean + 1e-6)), -5, 5)` on pooled raw `.X`; `7B`/`7D`/`S9B`/`S9D` anchor at `1.0` using DBSCAN + alpha-shape area-density ratios.
  - *Allen ISH Grid Energy outer-ZIP timestamp caveat (`S3E-S3G`):* Allen's live `grid_data/download/<id>?include=energy` embeds request time into the outer `.zip` header (inner `energy.raw` is bit-identical). `figs3e`/`figs3f`/`figs3g` read `$RP_DATA_DIR/<Gene>_ds<id>_energy.zip` directly.
- **Known upstream discrepancies (published text/figures vs. open deposits):**
  - *Table S4 `Inhibitory_Lamp5` & Table S3 `LSr`:* `Inhibitory_Lamp5` has `87` DEGs (`52` up / `35` down) vs. `78` printed (digit transposition; `Pvalb = 183`, `Vip = 63` match). `LSr` (`A-U-2`) has `181` genes in `Table S3` vs. `207` printed in `3F` (`IG` `A-U-3` = exact `34`).
  - *Print label typos & `4D` clamping:* `2A(vi)` prints `Igf11` for `Igsf11`; `S3G` prints `72` tiles for `68` unique genes (`Cd24a`, `Stard8`, `Sv2c`, `Elfn1` duplicated once; `Ankrd6` before `Cpne8`); `S4B` misprints `A-II-13` (for `A-II-3`) and `S4C` misprints `A-VI-II` (for `A-VI-2`). In `4D`, `Vip` (`+2.25`, `-log10 padj = 27.15`) is clamped at `y = 10.0` without a `>=` tick prefix.
  - *`7B`/`7D`/`S9B`/`S9D` error bars:* Legends state `mean +/- SD`, but printed bars match **`SEM` (`ddof=1 SD / sqrt(3)`)**; recipes plot `SEM` and record both `SEM` and `SD`.
  - *Hippocampal & choroid plexus bars (`7D`, `S9B`, `S9D`):* Uniform DBSCAN + `250 um` alpha-shape hulls (chosen by 420-setting grid search on `7D`, `MAE = 0.135`, `r = 0.9961`) place two near-baseline `7D` DG bars slightly across `1.0` (`Cadm3-204`: `0.970` vs. `~1.17`; `Ifitm10-202`: `1.000` vs. `~0.81`) and `7/26` near-baseline `S9B` bars outside `3%` (`19/26` pass, including all 10 dominant isoforms). In `S9D`, **roughly half of the 72 hippocampal bars differ substantially from print (`40/72` beyond `8%`, `23/72` beyond `15%`; `63/72` outside `3%` reading precision)**, with DG running systematically lower and CA1 higher—including **two peak-region reversals: `Dab1-205` (CA1 `5.64` vs. DG `4.42`; print DG `5.75` > CA1 `4.83`) and `Zeb2-204` (CA1 `7.09` vs. DG `6.06`; print DG `7.61` > CA1 `6.42`) shift from DG in print to CA1 in our run**. Bridging across the concave C-shaped DG hilus under automated `250 um` alpha-shape hulls (without the authors' un-deposited manual polygons) is the **leading hypothesis** for this DG/CA1 shift rather than an established per-bar cause.
  - *Allen ISH manual visual-QC filtering (`S3F`, `S3G`):* Automated QC retains `1,745` genes vs. `~1,500` after the authors' un-deposited manual exclusion of ~245 damaged/misregistered slices (STAR Methods p. e7), shifting `S3F` median `r` (`0.622` vs. `0.666`) and `r > 0.5` (`66.4%` vs. `~80%`). Across all `68` unique printed genes in `S3G`, `32/68` fall within `±0.02` reading precision and **`36/68` are logged as discrepancies** (`23` beyond `±0.04`, `8` beyond `±0.10`; largest shifts `Chrm2` `0.70` vs. `0.53`, `Elfn1` `0.59` vs. `0.43`, `Adamts4` `0.88` vs. `0.74`, `Sun2` `0.36` vs. `0.46`).
  - *Cortical-depth curves (`S8C`, `S8D`) & sequence bins (`S2B`, `S2C`):* In `S8C` (`13/24` pass within `±0.06`, `11/24` discrepancies), `Cacna1e-204` sits lower in mid-deep bins (`0.92` vs. `~1.30` at depth `0.56`; `1.35` vs. `~1.66` at `0.69`), shifting the `203/204` crossover deeper. In `S8D` (`9/16` pass, `7/16` discrepancies), `Lamp5-201` stays low in the deepest bin (`0.26` vs. `~0.80` printed rebound toward `Lamp5-203`). In `S2B`, selecting the longest Ensembl 102 transcript per gene creates a `< 1,500 nt` histogram deficit (`< 700 nt` `r = 0.62` vs. `~0.72`) and a `+15-25%` shift across `> 3,000 nt` tail bins (logged per bin at `rel = 0.05` in `targets.toml`).
  - *Offline GO drift (`4C-4E`), `5E` bins, & `5F` module counts:* Under immutable `2026-03-25` MGI/GO snapshots (`g:SCS`), 5 terms exceeded `2,000` genes (recipes log `< 2,000` and `< 3,500`), shifting `4D` synaptic BP bars ~one-third lower and `4E` sparse-SMC bars `1.2-3.7` units below the 2025 web run. `5E` (`3,175` genes vs. `~3,094` digitized) and `5F` (`214` / `627` / `60` at 1/2/3 modules vs. `~200` / `~649` / `~55`) log every off-tolerance bar/bin as a discrepancy in `targets.toml`.

## Answering new questions

### Well-supported analyses
- Region-dependent DE (`Table S4` or custom anatomical contrasts in `cellxgene_WT_labels.h5ad` via decoded `obs["annot"]`).
- Spatial LR proximity (`1,454` `Table S5` pairs or any pair in `cellxgene_WT_labels.h5ad`, per-sample `100 um` `cKDTree` in `global_x/y`, no self-pairs).
- Isoform dominance, entropy, cell-type enrichment (`cellxgene_ISO_labels.h5ad`), and regional enrichment (`binned_ISO_ccf.h5ad`) across `4,302` genes (`9,754` isoforms).

### Custom analyses beyond the paper
- **Anatomical isoform switching:** Decode `obs["annot"]` in `cellxgene_ISO_labels.h5ad` via `structure_graph_1.json` for any posterior structure and compute fractional usage or area-density enrichment across `S5-S7` (checking M1 `S5-S6` vs. M2 `S7`).
- **Cortical-depth isoform switching:** Reuse `recipes/figs8a.py` and `recipes/figs8c.py` to test any of the `4,302` multi-isoform genes for L2/3 -> L6 IT switching.
- **Density-dependent niche DE:** Generalize `recipes/fig4e.py` (`100 um` neighbor counts, `> q80` vs. `< q20`, Scanpy Wilcoxon) to glia or vascular niches.
- **Cross-atlas validation:** Benchmark markers/modules against staged Allen 200-um ISH volumes (`recipes/figs3f.py`) and 9-region Yao scRNA-seq (`recipes/figs5d.py`).

### Unsupported analyses
- Raw smFISH, polyT, or MERFISH fluorescence images (`1A-1D`, `2A(i-ii, v-right, vi-bits)`, `5A(i-ii)`, `S1`, `S2A`, `S3B` Ch. 1, `S3C` top), or sub-`float16` puncta precision.
- Anterior isoform analysis (`ISO` `S5-S7` are posterior only; `binned_WT_ccf.h5ad` is anterior `S1-S2` only).

### Worked example

Compare cell-type-specific alternative isoform usage for `Ncam1` (`Ncam1-203` vs. `Ncam1-207`) across cortical L2/3 IT neurons, astrocytes, and oligodendrocytes using `cellxgene_ISO_labels.h5ad` and `ISO_Codebook_3`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["anndata>=0.10", "numpy>=1.26", "openpyxl>=3.1", "pandas>=2.2"]
# ///
import os
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd

data_dir = Path(os.environ["RP_DATA_DIR"])
cb3 = pd.read_excel(
    data_dir / "1-s2.0-S0092867426007476-mmc2.xlsx",
    sheet_name="ISO_Codebook_3",
    usecols=["name", "transcript_name", "gene_short_name"],
)
ncam = cb3[cb3["gene_short_name"] == "Ncam1"][["name", "transcript_name"]]
adata = ad.read_h5ad(data_dir / "cellxgene_ISO_labels.h5ad")
labels = adata.obs["cell_label"].astype(str).to_numpy()
eps = 1e-6

for _, row in ncam.iterrows():
    eid, tname = str(row["name"]), str(row["transcript_name"])
    counts = np.asarray(adata[:, eid].X.toarray()).ravel().astype(np.float64)
    g_mean = counts.mean()
    print(f"{tname} ({eid}): total={int(counts.sum())}, global_mean={g_mean:.5f}")
    for ct in ("Cortex L2/3 IT", "Astrocytes", "Oligodendrocytes"):
        ct_mean = counts[labels == ct].mean()
        enr = np.log2((ct_mean + eps) / (g_mean + eps))
        print(f"  {ct:18s}: log2_enrichment = {enr:+.3f}")
```
