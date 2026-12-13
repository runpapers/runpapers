---
name: runpapers-10-1016-j-cell-2026-06-027
description: Whole-transcriptome (~23,000 genes) and isoform-resolved (~10,000 isoforms plus ~23,000 genes) RT&T-AMP-MERFISH spatial transcriptomics atlas of the adult mouse brain covering Hotspot anatomical gene modules, region- and density-dependent differential expression, Notch1 ligand-receptor interactions, and cell-type- and region-specific alternative splicing across cortex, choroid plexus, and hippocampus (Cohen, Halpern et al., Cell 2026, DOI 10.1016/j.cell.2026.06.027, PMID 42462710).
---

# Whole-Transcriptome and Isoform-Resolved RT&T-AMP-MERFISH Mouse Brain Atlas (Cohen, Halpern et al., Cell 2026)

## What this paper did and found

Cohen, Halpern, Blosser, Che, Pan, and Zhuang (*Cell* 189(19), 6189-6207.e1-e10, 2026; DOI `10.1016/j.cell.2026.06.027`, PMID `42462710`, `CC-BY-4.0`) developed **RT&T-AMP-MERFISH**, an in situ reverse-transcription and T7 RNA amplification method that lifts MERFISH sensitivity to short target regions probed by only 4 to 6 encoding oligonucleotides per transcript. Using this chemistry, the authors imaged two adult mouse brain coronal atlases—a whole-transcriptome (`WT`) panel targeting `22,930` unique mouse genes across 4 coronal sections (`146,863` segmented cells; `473,232,595` decoded barcodes) and an isoform-resolved (`ISO`) panel simultaneously targeting `22,930` genes plus `9,754` non-blank alternative splice isoforms (`4,302` genes) across 3 posterior coronal sections (`129,563` segmented cells; `312,459,571` decoded barcodes)—benchmarked against unamplified bulk RNA-seq (`GSE305735`).

- **RT&T-AMP validation and ~23,000-gene imaging (Figures 1-2):** In situ T7 amplification enables sensitive single-molecule detection with as few as 1 to 5 probes (Figure 1, wet-lab smFISH micrographs and un-deposited Big-FISH counts inventoried in `figures.toml`). At transcriptome scale, 90-bit combinatorial MERFISH achieves strong replicate reproducibility across anterior sections (`r = 0.97`, `fig2b`), correlates tightly with unamplified mouse brain bulk RNA-seq FPKM (`r = 0.83`, `fig2c`), and recovers canonical marker spatial patterns across cortical layers, striatum, white matter, glia, and vasculature (`fig2d`).
- **Unsupervised anatomical gene modules (Figure 3):** Hotspot spatial autocorrelation (`25 x 25 um` bins, Bernoulli model, `k = 36`, `FDR < 0.01`) partitions ~10,000 spatially variable anterior genes into coarse anatomical territories (striatum, cortex, fiber tracts, ventricles; `fig3a`, `fig3b`), cortical lamina modules (`fig3c`), fine sub-structures (`SSp-m4`, `CLA/EP`, `PIR`, `OT`, `VL`; `fig3d`), and distinct molecular signatures of the indusium griseum (`IG`, `Scgn`/`Cabp7`; `fig3e`) and rostral lateral septum (`LSr`, `Glp1r`/`Rasd1`/`Trpc4`/`Zic1-5`; `fig3f`).
- **Cell-type taxonomy, context-dependent expression, and Notch1 signaling (Figure 4):** De novo clustering and Allen scRNA-seq integration resolve 13 major classes (`fig4a`) and 41 fine cell labels across 30 neuronal/other and 11 non-neuronal groups (`fig4b`). Comparing isocortex against non-cortical regions highlights regional specialization in `Inhibitory_Pvalb` (`183` DEGs, `fig4c`) and `Inhibitory_Vip` (`63` DEGs, `fig4d`) interneurons. Spatial neighborhood density (`100 um` same-type `cKDTree`, top vs. bottom 20%) separates contractile (`Acta2`/`Tagln`/`Myh11`) dense arterial smooth muscle cells (SMCs) from angiogenic (`Rgs5`/`Flt1`/`Cxcl12`) sparse SMCs (`fig4e`). Proximity analysis across `1,454` imaged CellTalkDB ligand-receptor pairs maps 20 `Notch1` ligands (`fig4f`) and contrasts cortical `Ccn3-Notch1` (`fig4g`) against ventral hypothalamic/striatal `Dlk1-Notch1` (`fig4h`) neuron-to-astrocyte/vascular signaling.
- **Isoform-resolved spatial transcriptomics (Figures 5-7):** Simultaneous imaging of `9,754` isoforms (`8,512` 6-probe, `531` 5-probe, `711` 4-probe; `fig5a`, `fig5d`) maintains gene-level bulk correlation (`r = 0.82`, `fig5b`), achieves high isoform replicate reproducibility (`r = 0.96`, `fig5c`), and tracks Salmon bulk TPM (`r = 0.69`, scaling from `0.49` at 4 probes to `0.71` at 6 probes). Normalized Shannon entropy (`fig5e`) and Hotspot spatial modules (`fig5f`) reveal widespread single-isoform dominance and differential spatial deployment validated against Allen coronal ISH (`fig5g`, `fig5h`). Pooled cell-type enrichment (`fig6a`-`fig6d`) uncovers neuronal-versus-glial and subclass-specific splicing switches (`Mef2c`, `Tcf7l2`, `Lmo7`, `Grb10`, `Tcf4`, `Gphn`, `Ntrk2`, `Abl1`, `Pcyt1b`, `5031439G07Rik`), while regional area-density enrichment pinpoints strong isoform specialization in the choroid plexus (`Lepr`, `Flrt2`, `Slc31a1`, `Atp2b2`; `fig7a`, `fig7b`) and hippocampal subfields `CA1`, `CA2/3`, and `DG` (`Tafa1`, `Cd34`, `Cadm3`, `Ifitm10`; `fig7c`, `fig7d`).

## Data

All 28 open files (`~13.8 GB` total) are downloaded into `$RP_DATA_DIR` on demand by `rp run` and verified by byte size, MD5, and SHA-256. No controlled-access files, live API calls, or raw microscopy images are required (exon/CDS coordinates come from Ensembl release 102 `Mus_musculus.GRCm38.102.gtf.gz`, while the static `Slc31a1-201/202` protein-feature intervals bundled in `recipes/_slc31a1_domains.py` were retrieved from Ensembl REST release 116 and match the identical 196-aa and 130-aa translations).

| Data ID | Filename in `$RP_DATA_DIR` | Format / Size | Row Grain, Key Columns, Units, & Joins |
|---|---|---|---|
| `cellxgene_wt_labels` | `cellxgene_WT_labels.h5ad` | HDF5 `.h5ad` (1.52 GB) | `146,863` cells x `22,930` genes (`X` raw `float64`, `layers/logNormCounts = log1p(1e4 * X / row_sum)`, `raw/X` has `22,933` genes matching Table S4). `obs`: `sample` (`1-2` anterior, `3-4` posterior), `cell_label` (`41` types), `annot` (1-based sorted CCFv3 rank, see Guardrails), `ccf_z`/`ccf_y` & `global_x`/`global_y` (all in `um`), `volume`, `num_z`. `obsm` is empty. |
| `cellxgene_iso_labels` | `cellxgene_ISO_labels.h5ad` | HDF5 `.h5ad` (391.9 MB) | `129,563` cells x `32,684` features (`X` raw `float64`; `layers`, `raw`, `obsm` empty). `obs`: `sample` (`5-6` mouse 1, `7` mouse 2, all posterior), `cell_label` (`36` types; `Striatum_other` replaces anterior striatal types), `annot`, `ccf_z`/`ccf_y`, `global_x`/`global_y` (`um`). `var/codebook`: `ISO_Codebook_1` (`19,697`), `ISO_Codebook_2` (`3,233`), `ISO_Codebook_3` (`9,754` `ENSMUST...` IDs). |
| `binned_wt_ccf` | `binned_WT_ccf.h5ad` | HDF5 `.h5ad` (1.15 GB) | `70,722` `25 x 25 um` bins x `22,930` genes (`int64` CSR) for **anterior Samples `1-2` only** (`S1: 35,996`, `S2: 34,726`). `obsm/spatial` gives `(ccf_z, ccf_y)` in `um` (divide by `25` for CCFv3 voxel grid `AP = 166`). |
| `binned_iso_ccf` | `binned_ISO_ccf.h5ad` | HDF5 `.h5ad` (1.88 GB) | `161,751` `25 x 25 um` bins x `32,684` features (`int64` CSR) for posterior Samples `5-7` (`53,819 / 53,201 / 54,731`). `obsm/spatial` gives `(ccf_z, ccf_y)` in `um` (`AP = 307`). |
| `raw_barcodes_wt`, `raw_barcodes_iso` | `raw_barcodes_ccf_WT_samples.parquet`, `raw_barcodes_ccf_isoform_samples.parquet` | Parquet (2.48 GB, 1.88 GB) | `473.2M` WT & `312.5M` ISO decoded barcodes. Columns: `global_x`, `global_y`, `global_z`, `codebook`, `gene` (`ENSMUST` for `ISO_Codebook_3`), `ccf_z`, `ccf_y`, `sample`. **No `fov` or `ccf_x`; coordinates are `float16`.** Contiguous row groups per `(sample, codebook)`. |
| `cell_boundaries` | `cell_boundaries.parquet` | Parquet (4.37 GB) | `1,735,785` 3D Cellpose z-plane polygons across Samples `1-7` (`2` row groups). Columns: `geometry` (WKB, `99.58%` of bytes), `cell_id`, `volume`, `fov`, `global_z`, `sample`. Join to `cellxgene_*.h5ad` via `(sample, cell_id == obs_names)`. |
| `geo_gene_fpkm`, `geo_transcript_fpkm` | `GSM9183702_gene_fpkm.xlsx`, `GSM9797113_transcript_fpkm.csv.gz` | Excel / CSV.gz (5.3 MB, 4.8 MB) | Unamplified 14-week male C57BL/6J mouse brain bulk RNA-seq (`GSE305735`): `54,427` gene FPKMs (`Sample_1`, join on `gene_name`) and `140,992` Salmon transcripts (`TPM`, `NumReads`; split `Name` on `\|` then strip `.version` to join `ENSMUST` IDs). |
| `table_s1_codebooks`, `table_s2_probes` | `...mmc2.xlsx`, `...mmc3.xlsx` | Excel (17.7 MB, 10.9 MB) | `mmc2.xlsx`: 90-bit binary codebooks (`WT_Codebook_1-2`, `ISO_Codebook_1-3`; sheet 6 maps `ENSMUST` `name` to `transcript_name` and `gene_short_name` and includes `978` `Blank-*` rows). `mmc3.xlsx`: encoding probe sequences (`Codebook_3 encoding ISO` gives exact 4/5/6 probe counts per `ENSMUST`). |
| `table_s3_modules`, `table_s4_de`, `table_s5_lr` | `...mmc4.xlsx`, `...mmc5.xlsx`, `...mmc6.csv` | Excel / CSV (0.3, 10.3, 0.1 MB) | `mmc4.xlsx`: Hotspot module assignments (anterior `min = 30`, posterior `min = 100` using `ENSMUST` IDs + `-1.0` unassigned). `mmc5.xlsx`: isocortex-vs.-non-cortical Wilcoxon DE (`names`, `logfoldchanges`, `pvals`, `pvals_adj`) across 13 cell-type sheets (`22,933` rows each). `mmc6.csv`: `1,454` CellTalkDB LR colocalization scores. |
| `ensembl_grcm38_102_gtf` | `Mus_musculus.GRCm38.102.gtf.gz` | GTF.gz (33.4 MB) | Exact Ensembl release 102 mouse exon/CDS coordinates covering `9,754 / 9,754` isoforms for `2,000 bp` compressed-intron schematics (`5G-7C`); static `Slc31a1-201/202` protein-feature intervals (`fig7a`) were retrieved from Ensembl REST release 116 (matching the identical 196-aa and 130-aa translations) and bundled in `recipes/_slc31a1_domains.py`. |
| `allen_ccf_annotation_25`, `allen_ccf_structure_graph` | `annotation_25.nrrd`, `structure_graph_1.json` | NRRD / JSON (4.0 MB, 0.6 MB) | Allen Mouse Brain CCFv3 25-um volume (`AP = 166` anterior, `AP = 307` posterior coronal outlines) and 1,327-node ontology graph required to decode `obs["annot"]`. |
| `go_mgi_gaf`, `go_basic_obo` | `mgi_2026-03-25.gaf.gz`, `go-basic_2026-03-25.obo` | GAF.gz / OBO (13.7 MB, 32.1 MB) | Immutable `2026-03-25` CC-BY-4.0 Gene Ontology mouse annotations and DAG for offline `fig4c`, `fig4d`, and `fig4e` enrichment (`is_a + part_of + regulates` propagation). |
| `allen_ish_{crym,...,cdk14}` (9 files) | `allen_ish_<Gene>_<ImageID>_ds4.jpg` | JPEG (720 KB total) | Locked 1:1 coronal right-hemisphere Allen Mouse Brain Atlas ISH reference images for `Crym`, `Gfap`, `Spon1`, `Gda`, `Gabrq`, `Tmem108` (`fig5g`) and `Rapgef5`, `Hs6st2`, `Cdk14` (`fig5h`). |

## Recipes

All 34 reproducible main-figure panels (`fig2a` through `fig7d`) are standalone MIT PEP 723 Python scripts (`uv run --script`, deterministic `$RP_SEED = 0`, zero network calls). The 4 non-reproduced Figure 1 panels and the un-deposited raw fluorescence micrographs inside `2A` and `5A` are inventoried in `figures.toml`.

| Recipe | Panel | Summary & Key Outputs | Environment |
|---|---|---|---|
| `fig2a` | Figure 2A | Decoded ~23,000-gene FOV (`S2, FOV 316`) & single-cell maps (`Igsf11`/`Ewsr1`/`Kcnab2` 90-bit check) | Desktop (4 GB) |
| `fig2b` | Figure 2B | Anterior WT replicate log-log scatter (`S1` vs. `S2`, `r = 0.97`) across `22,930` genes | Desktop (4 GB) |
| `fig2c` | Figure 2C | WT RT&T-AMP-MERFISH counts vs. `GSM9183702` bulk FPKM (`r = 0.83`) | Desktop (4 GB) |
| `fig2d` | Figure 2D | 2x7 anterior `S1` raw-molecule maps of 14 cell-class markers (`raw_barcodes_ccf_WT_samples.parquet`, `AP = 166` contours) | Desktop (6 GB) |
| `fig3a` | Figure 3A | Anterior Hotspot pairwise spatial correlation matrix + coarse (`>=300`) & fine (`>=30`) module bars | Desktop (12 GB) |
| `fig3b` | Figure 3B | Four coarse Hotspot modules (`Striatum`, `Cortex`, `Fiber tract`, `Ventricles`) on anterior `S1` (`binned_WT_ccf.h5ad`) | Desktop (4 GB) |
| `fig3c` | Figure 3C | Five cortical-layer fine modules (`A-III-6`, `A-IV-13`, `A-II-3`, `A-IV-15`, `A-IV-1`) on anterior `S1` (`AP = 166`) | Desktop (4 GB) |
| `fig3d` | Figure 3D | Five small-structure fine modules (`SSp-m4`, `CLA/EP`, `PIR`, `OT`, `VL`) on anterior `S1` (`binned_WT_ccf.h5ad`) | Desktop (4 GB) |
| `fig3e` | Figure 3E | Indusium griseum (`IG`, `34` genes) map on anterior `S1` + magenta zoom box (`Scgn`, `Cabp7`) | Desktop (4 GB) |
| `fig3f` | Figure 3F | Rostral lateral septum (`LSr`) module on anterior `S1` + `Glp1r`, `Rasd1`, `Trpc4`, `Zic1-5` maps | Desktop (4 GB) |
| `fig4a` | Figure 4A | All-cell UMAP (`146,863` cells, 13 classes) + posterior `S4` spatial map | Desktop (8 GB) |
| `fig4b` | Figure 4B | Neuronal-subtype UMAP (`31` legend groups, non-neuronal gray) + posterior `S4` spatial map | Desktop (6 GB) |
| `fig4c` | Figure 4C | `Inhibitory_Pvalb` isocortex-vs.-non-cortical volcano (`183` DEGs) + 12 offline GO bars | Desktop (6 GB) |
| `fig4d` | Figure 4D | `Inhibitory_Vip` isocortex-vs.-non-cortical volcano (`63` DEGs, `Vip` clamped at `y = 10`) + 10 offline GO bars | Desktop (6 GB) |
| `fig4e` | Figure 4E | Dense vs. sparse SMC (`100 um` `cKDTree`, `> q80` [`>= 9`] vs. `< q20` [`0`]) zooms, Scanpy volcano (`r = 0.9998`), & `g:SCS` GO bars | Desktop (8 GB) |
| `fig4f` | Figure 4F | 2x10 grid of 20 `Notch1` colocalization maps (`S2`, 100% de novo from `cellxgene_WT_labels.h5ad` alone) | Desktop (4 GB) |
| `fig4g` | Figure 4G | `Ccn3-Notch1` anterior/posterior maps + 22x22 cell-type interaction dot plot (`>=5` ligand+ neighbors) | Desktop (4 GB) |
| `fig4h` | Figure 4H | `Dlk1-Notch1` anterior/posterior maps + 22x22 cell-type interaction dot plot | Desktop (4 GB) |
| `fig5a` | Figure 5A | Single-FOV ~10,000-isoform map (`S5, FOV 684`) + `Abl1-207/209/210` inset | Desktop (4 GB) |
| `fig5b` | Figure 5B | ISO-run gene-level MERFISH counts (`22,930` genes) vs. `GSM9183702` bulk FPKM (`r = 0.82`) | Desktop (4 GB) |
| `fig5c` | Figure 5C | Isoform replicate scatter (`r = 0.96`), vs. Salmon TPM (`r = 0.69`), and 6/5/4-probe Pearson bars | Desktop (4 GB) |
| `fig5d` | Figure 5D | Histogram of targeted isoforms per gene across `4,301` named `ISO_Codebook_3` genes | Desktop (2 GB) |
| `fig5e` | Figure 5E | Normalized Shannon entropy `H / log2(N)` histogram across 6-probe multi-isoform genes | Desktop (4 GB) |
| `fig5f` | Figure 5F | Histogram of distinct Hotspot spatial modules per multi-isoform gene (`911` eligible genes, Ensembl 102 GTF) | Desktop (4 GB) |
| `fig5g` | Figure 5G | Six-gene (`Crym`..`Tmem108`) `S5` single-cell scatter (`AP = 307` 4-layer contours) + Allen ISH + schematics | Desktop (4 GB) |
| `fig5h` | Figure 5H | Three-gene (`Rapgef5`, `Hs6st2`, `Cdk14`) `S5` 4-vs.-6-probe single-cell scatter + Allen ISH + schematics | Desktop (4 GB) |
| `fig6a` | Figure 6A | `S5` `25-um` pixel enrichment (`binned_ISO_ccf.h5ad`, `99.2`th-pct scaling, `AP = 307` contours) & schematics (`Mef2c`..`Tcf4`) | Desktop (6 GB) |
| `fig6b` | Figure 6B | 26-cell-type x 11-isoform pooled `log2` enrichment heatmap (`[-5, +5]`) for Figure 6A isoforms | Desktop (4 GB) |
| `fig6c` | Figure 6C | 26-cell-type x 10-isoform pooled `log2` enrichment heatmap for `Gphn`, `Ntrk2`, `Abl1`, `Pcyt1b`, `5031439G07Rik` | Desktop (4 GB) |
| `fig6d` | Figure 6D | `S5` `25-um` pixel enrichment (`binned_ISO_ccf.h5ad`, `99.2`th-pct scaling, `AP = 307` contours) & schematics for Figure 6C isoforms | Desktop (6 GB) |
| `fig7a` | Figure 7A | CCFv3 choroid plexus diagram, `S5` `25-um` pixel maps, & static `Slc31a1` protein-domain tracks (`Lepr`..`Atp2b2`) | Desktop (6 GB) |
| `fig7b` | Figure 7B | Choroid plexus area-density enrichment bars across `S5-S7` (baseline `y = 1.0`, SEM error bars) | Desktop (4 GB) |
| `fig7c` | Figure 7C | CCFv3 hippocampal `CA1`/`CA2-3`/`DG` diagram, `S5` `25-um` pixel maps, & schematics (`Tafa1`..`Ifitm10`) | Desktop (6 GB) |
| `fig7d` | Figure 7D | Hippocampal `CA1`/`CA2-3`/`DG` area-density enrichment bars across `S5-S7` (baseline `y = 1.0`, SEM error bars) | Desktop (4 GB) |

## Guardrails

- **Biological replicate unit (`2` MERFISH mice / `7` sections vs. `3` bulk RNA-seq mice):** The MERFISH data come from 2 adult male C57BL/6J mice across 7 coronal sections (`WT` anterior `S1-S2` and posterior `S3-S4`; `ISO` posterior `S5-S6` from mouse 1 and `S7` from mouse 2), while `GSE305735` bulk RNA-seq comes from 3 age-matched mice. Never treat hundreds of thousands of single cells as independent biological replicates when making population-level claims; always check consistency across sections `S1-S4` or `S5-S7`.
- **CRITICAL `obs["annot"]` Allen CCFv3 encoding trap:** In both `cellxgene_WT_labels.h5ad` and `cellxgene_ISO_labels.h5ad`, `obs["annot"]` (`0..1314`) is **NOT** a raw Allen CCFv3 `structure_id`. It is the **1-based index into all `1,327` structures in `structure_graph_1.json` sorted ascending by official Allen `structure_id`** (`0` = unannotated). Treating `obs["annot"]` as raw Allen IDs mislabels striatum and dentate gyrus as isocortex. Always decode via:
  ```python
  # Build 1-based rank -> Allen ID lookup from structure_graph_1.json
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
- **Codebook blanks, unnamed isoforms, and gene-count offsets:** `mmc2.xlsx` `ISO_Codebook_3` has `10,732` rows = `9,754` targeted isoforms (`8,512` 6-probe, `531` 5-probe, `711` 4-probe) + **`978` `Blank-*` rows**; always strip `Blank-*` before `5C-5F`. Two 6-probe entries (`ENSMUST00000179505`, `ENSMUST00000178343`) lack gene/transcript names and are absent from `GSM9797113_transcript_fpkm.csv.gz` (`9,752/9,754`, explaining Methods `"8,510"`). `WT_Codebook_1` (`19,717`) and `WT_Codebook_2` (`3,233`) share `20` overlap genes (`22,930` unique in `X`), whereas `raw/X` and `Table S4` contain `22,933` genes (`+ Fbn2, Gm35188, H2-Eb1`).
- **Coordinate units, orientation, `float16` quantization, and Parquet projection:** Both `(ccf_z, ccf_y)` and `(global_x, global_y)` are in **micrometers (`um`)**. Plot coronal hemispheres as `x = ccf_z` (medial left to lateral right) vs. `y = ccf_y` with `ax.invert_yaxis()` (dorsal top); use unaligned `(global_x, global_y)` for physical `100 um` `cKDTree` queries (`4E`, `4F-4H`). Both raw barcode Parquets store `global_x/y` and `ccf_y/z` in IEEE-754 **`float16` (`halffloat`)**, quantizing `2A` to a `1.0 um` grid and `5A` `global_y` to `2.0 um` rows, and omit `fov` and `ccf_x`—cast to `float32`, never add synthetic jitter, use local density rendering in `fig2a(iii)` and `fig5a(iii-iv)` so cell-body silhouettes emerge naturally across the quantized grid without distorting foreground spots, and obtain FOV bounds from `cell_boundaries.parquet`. In `cell_boundaries.parquet`, WKB `geometry` occupies **`99.58%`** of uncompressed bytes (`13.2 GB` across just 2 row groups); always project metadata columns (`cell_id, volume, fov, global_z, sample`) before filtering polygons.
- **Spatial statistics, `h5ad` storage quirks, and enrichment formulas:**
  - In `2D`, anterior `Sample 1` raw molecules are streamed directly from `raw_barcodes_ccf_WT_samples.parquet` and plotted on `AP = 166` CCFv3 contours. In `3B-3F`, spatial module maps score anterior `Sample 1` `25 x 25 um` bins in `binned_WT_ccf.h5ad` using the post-manual-filtering module gene lists from `Table S3` (`fig3c` modules: `A-III-6`, `A-IV-13`, `A-II-3`, `A-IV-15`, `A-IV-1`).
  - In `4E`, dense vs. sparse vascular SMCs use strict quantile tails (`> q80` [`>= 9` neighbors] vs. `< q20` [`0` neighbors] within `100 um`) and Scanpy `rank_genes_groups` Wilcoxon log2FC on `layers["logNormCounts"]` (`r = 0.9998` vs. 20 digitized printed callouts). In `4C-4E`, offline GO enrichment runs a 400-simulation vectorized `g:SCS` null per GO aspect (`is_a + part_of + regulates`, `5 <= T < 2,000` null) against immutable `2026-03-25` MGI/GO snapshots.
  - In `4F-4H`, run `cKDTree(100 um)` per sample on `(global_x, global_y)` with `layers["logNormCounts"] > 0` and **strictly exclude self-pairs (`cell_l != cell_r`)** (`fig4f` computes all 20 `Notch1` maps 100% de novo from `cellxgene_WT_labels.h5ad` alone, matching `Table S5` with zero error); retain receptor+ cells with `>= 5` ligand+ neighbors and exclude `Other` for 22x22 dot plots.
  - Both `binned_*_ccf.h5ad` files store `layers/csc_counts` as `csr_matrix` (not CSC); `binned_WT_ccf.h5ad` holds **anterior Samples 1-2 only**; `obsm` is empty in both `cellxgene_*.h5ad` files (UMAPs in `4A/4B` must be computed from `layers/logNormCounts`).
  - Figures `5G` and `5H` render discrete single-cell scatter maps from posterior `Sample 5` (`cellxgene_ISO_labels.h5ad`), whereas Figures `6A`, `6D`, `7A`, and `7C` render `25-um` `Sample 5` pixel enrichment (`binned_ISO_ccf.h5ad`, Gaussian `sigma = 1.05` pixels, per-isoform `99.2`th-percentile scaling) overlaid with coarse 4-layer Allen CCFv3 `AP = 307` outlines. Figures `6B` and `6C` compute `clip(log2((ct_mean + 1e-6) / (global_mean + 1e-6)), -5, 5)` on **pooled raw `.X` counts** across `S5-S7` (not mean-of-log2). Figures `7B` and `7D` anchor bars at **`Enrichment = 1.0`** (values `< 1` extend downward) using DBSCAN + alpha-shape regional area-density ratios rather than cell-mean ratios.
- **Known upstream discrepancies between published text/figures and open deposits:**
  - **`Table S4` (`mmc5.xlsx`) `Inhibitory_Lamp5` count:** At `pvals_adj < 0.05 & |logfoldchanges| > 0.25`, `Table S4` yields **`87`** DEGs (`52` up / `35` down) versus `78` printed in the main text (digit transposition; `Pvalb = 183`, `Vip = 63` match).
  - **`Table S3` (`mmc4.xlsx`) `LSr` module size:** `A-U-2` (`LSr`) contains **`181`** genes in `Table S3` versus `207` printed in Figure 3F (`A-U-3` `IG` = exact `34`).
  - **Figure `2A(vi)` gene-label typo:** Printed `Igf11` (bits `[13, 21, 78, 84]`) is a typo for **`Igsf11`** (`WT_Codebook_2`).
  - **Figure `4D` axis clamping:** In `Inhibitory_Vip`, `Vip` (`log2FC = +2.25`, `-log10(padj) = 27.15`) is clamped onto `y = 10.0` at `(+2.25, 10.0)` as an unlabeled red dot without a `>=` prefix on the `10` tick (just as Figures `4C` and `4E` clamp extreme genes at `>= 30`).
  - **Figures `7B` and `7D` error bars (`mean +/- SD` caption vs. `mean +/- SEM` plotted):** Although the Figure 7 legend states `mean +/- SD` across the 3 posterior replicates, across all 11 Figure `7B` bars (`Lepr-203` `SEM = 6.25` vs. `6.82` digitized; `SD = 10.82`) and all 27 Figure `7D` bars (`Tafa1-202` `CA2/3` `SEM = 1.59` vs. `1.38` digitized; `SD = 2.75`), printed error-bar half-heights match **`SEM` (`ddof=1 SD / sqrt(3)`)** rather than `SD`; recipes plot `SEM` to match print while writing both `SEM` and `SD` to CSV and `metrics.json`.
  - **Figure `7D` Dentate Gyrus boundary sensitivity:** Across all 27 Figure `7D` bars, our uniform DBSCAN + alpha-shape settings (`eps = 150 um`, `min_samples = 20`, `alpha = 250 um`) rank #1 in a 420-combination grid audit (`MAE = 0.135`, `r = 0.9961`), whereas two near-baseline DG bars sit slightly across `1.0` (`Cadm3-204 DG`: `0.970 +/- 0.076` vs. `~1.17` printed; `Ifitm10-202 DG`: `1.000 +/- 0.018` vs. `~0.81` printed); every tested setting placing both bars on the printed side worsens 27-bar `MAE` fivefold (`>= 0.650`).
  - **Offline GO term-size and annotation drift (`4C-4E`) and Figure `5E` bin offsets:** Under immutable `2026-03-25` MGI/GO annotations (`is_a + part_of + regulates`, 400-simulation vectorized `g:SCS` per aspect), 5 printed GO terms (including `cell junction`) grew past `2,000` genes; recipes raise the reporting ceiling to `< 3,500` while logging both `< 2,000` and `< 3,500`. Relative to the authors' 2025 g:Profiler run, `Figure 4C` matches closely (`MAE = 0.48`), whereas in `Figure 4D` nine of ten bars shift by `0.78–0.92` `-log10 p` units (and the tenth by `+0.37`), dropping the four synaptic Biological Process terms roughly one-third lower (`1.12–1.29` vs. `1.90–2.07` in print), and in `Figure 4E` nine of ten sparse-SMC bars run `1.2–3.7` units below print (`1.2–2.4` except `cell periphery` at `-3.74`). Every one of the 42 printed GO bars across `4C-4E` and all 20 entropy histogram bins in `5E` (`3,175` pooled `S5-S7` genes vs. `~3,094` digitized bar sum) is emitted and checked in `targets.toml` under uniform reading-precision tolerances, with every bar or bin exceeding tolerance recorded explicitly as a discrepancy.

## Answering new questions

### Well-supported analyses
- Query region-dependent gene expression (isocortex vs. non-cortical across 13 cell types in `Table S4` or custom anatomical contrasts in `cellxgene_WT_labels.h5ad` after decoding `obs["annot"]`).
- Run custom ligand-receptor spatial proximity and cell-type pair analyses for any of the `1,454` imaged pairs in `Table S5` or any gene pair in `cellxgene_WT_labels.h5ad` (`layers/logNormCounts`, per-sample `100 um` `cKDTree` in `global_x/y`, excluding self-pairs).
- Quantify isoform dominance, Shannon entropy, cell-type-specific splicing enrichment (`cellxgene_ISO_labels.h5ad`), or regional spatial enrichment (`binned_ISO_ccf.h5ad`) for any of the `4,302` probed genes (`9,754` isoforms) in `ISO_Codebook_3`.

### Unsupported analyses
- Re-quantifying raw smFISH or MERFISH fluorescence microscopy images (`Figures 1B-1D`, `2A(i-ii, v-right, vi-bits)`, `5A(i-ii)`), or calling sub-micrometer intracellular puncta coordinates beyond the deposited `float16` barcode precision.
- Anterior-cortex isoform analysis (`ISO` Samples `5-7` are all posterior coronal sections; `binned_WT_ccf.h5ad` covers anterior Samples `1-2` only).

### Worked example

Compare cell-type-specific alternative isoform usage for the neural cell adhesion gene `Ncam1` (`Ncam1-203` vs. `Ncam1-207`) across cortical L2/3 IT neurons, astrocytes, and oligodendrocytes using `cellxgene_ISO_labels.h5ad` and `ISO_Codebook_3` in `$RP_DATA_DIR`:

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
