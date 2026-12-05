---
name: runpapers-10-1016-j-cell-2026-10-023
description: Reproduce Figures 1-7 and answer new spatial-transcriptomics and snRNA-seq questions for Hewitt, Turner et al. (Cell 2026, DOI 10.1016/j.cell.2026.10.023, PMID 43020020).
---

# Primate Basal Ganglia Spatial Transcriptomics Atlas

## What this paper

Hewitt, Turner, Johansen, McMillen, Dan, ..., Close, Long, & Seeman (*Cell* 189(23), 7330-7349.e1-e9, 2026; DOI `10.1016/j.cell.2026.10.023`, PMID `43020020`) present a cellular-resolution spatial transcriptomics atlas of the primate basal ganglia across three species: one adult common marmoset (*Callithrix jacchus*, 10x Xenium, 300-gene panel, 1,299,927 QC cells across 46 coronal sections), one adult rhesus macaque (*Macaca mulatta*, Vizgen MERSCOPE, 300-gene panel, 3,117,043 QC cells across 28 QC coronal planes), and one adult human (*Homo sapiens*, Vizgen MERSCOPE, 299-gene panel after excluding `DRD2`, 4,023,337 QC cells across 19 coronal sections). All spatial cells are mapped with MapMyCells to the five-level HMBA Basal Ganglia Cross-Species Consensus Taxonomy (4 Neighborhoods, 12 Classes, 36 Subclasses, 61 species-conserved Groups, and 1,435 species-specific Clusters).

Across Figures 1-7, the atlas establishes five conserved principles of primate basal ganglia molecular architecture:
- **Cross-primate atlas and consensus validation (Figure 1):** Spatial neuronal Group proportions correlate tightly across primate species (`r = 0.94-0.98`) and with cross-species snRNA-seq (`r = 0.91-0.98`), while `STR D2 SMYD2-HTR7 SPN` expands roughly threefold in macaque and human (~1.5% of neurons) compared with marmoset (~0.5%).
- **Interneuron and glial specialization (Figure 2):** Striatal cholinergic interneurons segregate dorsally (`STRd Cholinergic GABA`) versus ventrally (`STR Cholinergic GABA`) across all three primates, `GPin-BF Cholinergic GABA` forms a discrete lamina between `GPe` and `GPi` in marmoset, mature oligodendrocytes separate into gray-matter-enriched `Oligo OPALIN` versus white-matter-enriched `Oligo PLEKHG1`, and three macaque `Astrocyte` clusters (91.7% of all 457,166 QC macaque astrocytes) partition striatal gray matter (`Macaque-257`), extrastriatal gray matter (`Macaque-231`), and white matter (`Macaque-232`).
- **Discrete striatal compartments and exo-patch SPNs (Figure 3):** Density-based contour masks delineate striosomes, Islands of Calleja (`OT ICj Granule`, with highest scattered exo-compartment share in human), and NUDAP domains; `STR TAC3-PLPP4 GABA` is depleted inside striosomes across all three species; 5-fold section-grouped L2 logistic regression identifies sparse striosome-like SPNs residing inside the matrix; and human striosomes exhibit radial core-to-annulus cluster architecture (`Human-86/87/88` and `Human-220/471/189/541`, with core `GPC4`, `CNTN5`, and `COL5A3`).
- **Continuous SPN gene expression gradients and ventral anchors (Figures 4 and 5):** Non-spatial PCA of canonical SPN Groups recovers a conserved ventromedial-to-dorsolateral and rostral-to-caudal gradient (`PCg`) aligned across all four dorsal SPN Groups, anchored at its ventral pole by specialized `STRv D1 SPN` clusters in the mediodorsal nucleus accumbens shell (`NACsmd`) and specialized `STRv D2 SPN` clusters in the caudal amygdalostriatal transition area (`AStr`).
- **Subthalamic nucleus and globus pallidus architecture (Figures 6 and 7):** `STH PVALB-PITX2 Glut` neurons organize along a ventromedial-to-dorsolateral major axis (`ADCYAP1` VM-enriched) plus a transverse axis; `GPi` displays a concentric `GPi Core GABA` (`TAFA4+`, `FOXP2+`) versus `GPi Shell GABA-Glut` (`SLC17A6+`, `MEIS1+`) architecture; and `GPe` shifts from prototypic-majority (`GPe SOX6-CTXND1 GABA`) in marmoset (76.6%) and macaque (70.1%) to 42.1% in human.

## Data

All 130 open-access files declared in `pack.toml` are fetched flat into `$RP_DATA_DIR` from the Allen Brain Cell (ABC) Atlas S3 (`20261101` spatial release and `20261031` consensus multiome/taxonomy release) and Allen HMBA Releases S3 (`Hewitt_Turner_Cell2026`), under the Allen Institute Terms of Use (noncommercial research use, citation required).

- **Per-species spatial CSV tables (`marmoset_xenium_*`, `macaque_merscope_*`, `human_merscope_*`):**
  - `*_cell_metadata.csv`: `cell_label` (primary join key, carries `-20250227` release suffix), `brain_section_barcode`, `abc_atlas_visualization` (boolean release QC flag).
  - `*_mmc_results.csv`: MapMyCells consensus labels (`Neighborhood`, `Class`, `Subclass`, `Group`, `Cluster`, `Group_entropy`), joined 1:1 on `cell_label`.
  - `*_cell_anatomical_annotations.csv`: per-cell boolean structure flags (`STR`, `GP`, `GPe`, `GPi`, `VeP`, `SN`, `STH`, `Basal ganglia and adjacent`). Border polygons can overlap, so a cell may be `True` in more than one region.
  - `*_specimen_metadata.csv`: joined on `brain_section_barcode` (cast to string on both sides); provides `slab_z_order`, `slab_plane_order`, and `brain_slab_label`.
  - Coordinates: `marmoset_xenium_rotated_coordinates.csv` (`x_rotated_mm`, `y_rotated_mm`; `* 1000` for um; dorsal is `+y`), `<species>_merscope_slab_plane_coordinates.csv` (`x_slab_mm`, `y_slab_mm` in mm and `x_slab_pixel`, `y_slab_pixel` at `20 um/px`; dorsal is `-y`, so invert y-axis when plotting), and `*_cirro_spatial_grid.csv`.
- **Compact spatial expression matrices (CSR `float32` `.h5ad`):** `Xenium-CJ23.56.004-BG-batch-normalized-{raw,ln}.h5ad`, `MERSCOPE-QM23.50.001-BG-batch-normalized-{raw,ln}.h5ad`, and `MERSCOPE-H22.30.001-BG-batch-normalized-{raw,ln}.h5ad`. **Critical join rules:** always align cells explicitly by matching `cell_label` against `.obs_names` (never positional row order), index genes through `.var["gene_symbol"]` (since `.var_names` store `NCBIGene:*`/`ENSMMUG*`/`ENSG*`), and drop blank/control probes (`NegControl*`, `UnassignedCodeword*`, `Blank-*`, `nan`) unless reproducing the exact Figure 4/5 macaque SPN PCA feature set (`256` features with `mean > 0.25`).
- **Consensus taxonomy and snRNA-seq reference (`20261031`):** `cell_2d_embedding_coordinates.csv`, `cell_to_cluster_membership.csv`, `cluster_to_cluster_annotation_membership.csv`, `cluster_annotation_term.csv`, `annotation_lookup_table_final.csv` (starts with UTF-8 BOM; open with `encoding="utf-8-sig"`), `group_counts_per_species.csv`, and `HMBA-10xMultiome-BG-Cross-Species-log2.h5ad` (`1,896,133 x 16,630`, values in `log2(CPM + 1)`; multiply by `ln(2)` to convert to `ln(CPM + 1)` as plotted in Figures 6C and 7C).
- **Anatomical outlines and `DRD1` archives:** 47 marmoset rotated hemisphere outline GeoJSONs (`GeometryCollection`, already in rotated um), section-level manual anatomical annotation GeoJSONs (`FeatureCollection` with `properties.layer_name` in napari `(y, x)` coordinates), macaque/human slab hemisphere polygons (`QM23.50.001_slab_polygons.json`, `H22.30.001_slab_polygons.json` in `20 um/px` slab pixels), and 15 species-specific `DRD1` `.npz` spot archives.

All cell counts, regional proportions, compartment masks, classifiers, and PCA embeddings are computed de novo from these cell tables and expression matrices without reading published summary supplementary tables.

## Recipes

The pack provides **26 MIT-licensed pure-Python PEP 723 recipes** covering **46 of 47 main-figure panels** across Figures 1-7 (excluding only Figure 3G DAPI microscopy, whose raw images at Brain Image Library `10.35077/g.1211` are currently unavailable, plus three static schematic/photograph overlays inventoried in `figures.toml`). Three recipes run cleanly on a standard desktop (`fig1d` lead recipe at 6 GB / 5 min, `fig2b` at 4 GB / 5 min, `fig2d` at 6 GB / 8 min); the remaining 23 recipes require `16-32 GB` RAM on a workstation or cluster node.

- **Figure 1 (`fig1d`, `fig1abc`, `fig1e`, `fig1f`):** Consensus 1,435-cluster UMAP + marmoset striatal section `z=13`; 15 `DRD1` transcript showcases + 93 coronal sections; 40-Group neuronal radar + 6x6 correlation matrix; 4-level taxonomy dendrogram with curved parent-to-child connectors + per-species counts and 6-region proportions.
- **Figure 2 (`fig2a`, `fig2b`, `fig2c`, `fig2d`):** Striatal dorsal vs ventral cholinergic Groups; marmoset `GPin-BF Cholinergic GABA` GP lamina; `Oligo OPALIN` vs `Oligo PLEKHG1` enrichment; macaque `Astrocyte` cluster segregation.
- **Figure 3 (`fig3ab`, `fig3cd`, `fig3e`, `fig3f`, `fig3hij`):** Ten striatal Groups and de novo per-coverslip `cv2.findContours + approxPolyDP` compartment masks; 10,000-permutation neuronal-`STR` striosome z-scores and `STR TAC3-PLPP4 GABA` depletion; exo-compartment `OT ICj Granule` cells; 5-fold section-grouped `saga` L2 exo-patch classifier; human radial core-annulus striosome clusters and `GPC4` expression.
- **Figure 4 (`fig4a`, `fig4bc`, `fig4de`):** De novo SPN `PCg` 14-section marmoset contour montage; 3-species dorsal SPN `PCg` maps and R-C/angle correlations; spatial gradient genes and 16-bin projected depth heatmaps.
- **Figure 5 (`fig5abcdef`, `fig5ghi`, `fig5jkl`):** Rostral (`z=11/7/7`) and caudal (`posterior_alt` `z=23/15/16`) SPN `PCg` contours; `NACsmd` `STRv D1 SPN` clusters; caudal `AStr` `STRv D2 SPN` clusters and 2D proportion histograms (`z=23/15/16`) paired with `posterior` (`z=24/16/16`) contour-bin curves and Subclass stacked bars.
- **Figure 6 (`fig6ab`, `fig6c`, `fig6def`):** Atlas-wide `outline.mean` coronal STH montages (`3/10/20 mm` framing) and 80% KDE (`n >= 3`) dominant cluster contours; 15-gene snRNA-seq `ln(CPM + 1)` dot plot; `StandardScaler`-scaled STH PCA (`PC_2/3, PC_2/4, PC_3/2`), longitudinal LOWESS gene gradients, and spatial `ADCYAP1`.
- **Figure 7 (`fig7a`, `fig7b`, `fig7c`, `fig7d`):** Rostral-to-caudal GP montages; GPi Core/Shell coronal maps and radial contrast profiles; `TAFA4`/`SLC17A6` maps + snRNA-seq expressolog profiles; GPe prototypic vs arkypallidal stacked bars, 2D histograms, and marker dot plot.

See `references/recipes-and-discrepancies.md` for the detailed per-recipe resource table and quantitative discrepancy breakdown.

## Guardrails

1. **Mandatory `Human-23` reassignment:** In the released ABC Atlas `20261101` human `mmc_results.csv`, `Cluster == "Human-23"` (`55,606` cells with `abc_atlas_visualization == True`) is still labeled `STRd D1 Striosome SPN`. Every human spatial analysis MUST reassign `Cluster == "Human-23"` to `Group = "STRd D1 Matrix SPN"` (STAR Methods, p. e6) immediately upon loading.
2. **Two-regime QC and `Group_entropy` filtering:** Always filter spatial tables to `abc_atlas_visualization == True`, and state your exact `Group_entropy` rule explicitly:
   - **Standard atlas QC regime (Figures 1-3, 6-7, and Tables S4-S6):** Apply `Group_entropy <= 0.7` in macaque (`3,117,043` cells, exact Table S5) and human (both public releases, ABC Atlas `20261101` and Cirro `20260811`, give `4,023,337` cells, within `0.045%` of Table S6's `4,025,134`). In marmoset, omit the `Group_entropy` filter in Figures 1, 2, 6, and 7 (`1,299,927` cells, exact Table S4, matching the published atlas pipeline where marmoset Cirro metadata lacked `Group_entropy`), while applying `Group_entropy <= 0.7` in Figure 3 striosome analyses (`Table S10` exact `82,368` marmoset Striosome SPNs).
   - **SPN `PCg` PCA regime (Figures 4 and 5):** Use `abc_atlas_visualization == True` **without** `Group_entropy <= 0.7` (`425,728` marmoset, `557,412` macaque, `623,407` human SPNs; `ddof=1` z-scoring; retaining all `256` macaque panel features with `mean > 0.25`), matching the published `SPNs_with_PCA_batch_log.h5ad` embedding to `<= 0.0003`.
3. **Single-donor biological replication (`n = 1` per species in spatial data):** Each primate spatial atlas comes from one healthy adult donor (`CJ23.56.004`, `QM23.50.001`, `H22.30.001`). Coronal sections and cells are technical/anatomical samples, not independent donor replicates; do not test cross-species hypotheses treating cells as biological replicates.
4. **Coordinate, GeoJSON, and palette rules:**
   - Marmoset manual annotation GeoJSONs (`FeatureCollection`) store napari `(y, x)` vertices (which may be unclosed rings; append the first vertex to close contours before plotting) requiring axis swap and midline rotation (`atan2(dy, dx) + pi/2`, right-multiplied, flipped 180 degrees if tissue lies left of midline, shifted so midline is at `x = 0`), whereas marmoset hemisphere outlines (`GeometryCollection`) are already in rotated micrometers. Macaque/human manual annotations require axis swap and `* 20.0` (pixel-to-um) with inverted y-axis plots.
   - `cluster_annotation_term.csv` `color_hex_triplet` differs from the published figure palette on 28 of 61 Groups; use `GROUP_COLORS` in `recipes/_bg_spatial_t1.py` for published figure color fidelity.
   - `DRD2` is absent from the human spatial panel (`299` genes); `FOXP2` and `MEIS2` are absent from the marmoset spatial panel (`300` genes).
5. **Documented upstream discrepancies in published figures (all recorded with `kind = "discrepancy", required = false` in `targets.toml`):**
   - **Figure 1B macaque section count:** Results text mentions 32 collected sections, whereas published Figure 1B (`4 x 7` grid) and the ABC Atlas contain 28 QC coronal planes.
   - **Figure 2C `set_under('lightgrey')` white-matter underflow:** Upstream `plot_spatial_histograms.py` paired `set_under("lightgrey")` (commented for `-inf` zero-OPALIN bins) with `Normalize(vmin=vlims[0], vmax=vlims[1], clip=False)` and `int((x_max - x_min)/binsize)` binning, routing `134` marmoset (`z=22`), `327` macaque (`z=15`), and `568` human (`z=12`) finite `Oligo PLEKHG1`-enriched white-matter bins (`log2 < vmin`) to lightgrey alongside `29 / 4 / 23` true zero-OPALIN occupied bins. Recipe `fig2c` reproduces the exact published 1:1 visual while recording all three species' underflow and zero-OPALIN counts in `metrics.json` and `targets.toml`.
   - **Figure 2D colorbar ticks:** Published Figure 2D prints `-0.3..0.3` ticks copied from Figure 2C macaque while `92.05%` of finite bins exceed `|0.3|` and data render at `vlims = (-3, 3)` with `clip=False` + `set_under("lightgrey")`. Recipe `fig2d` reproduces the exact published 1:1 visual (including printed `-0.3..0.3` tick labels at `[-3..3]`) while emitting the true `colorbar_abs_limit = 3.0` and `pct_finite_bins_exceeding_0p3 = 92.05` in `metrics.json` and `targets.toml`.
   - **Figure 3C neuronal-`STR` permutation pool:** STAR Methods p. 7349.e7 literally states labels for `"all cells inside the striatum manual annotation polygons"` were shuffled, whereas recipe `fig3cd` restricts the shuffle pool to striatal neurons (`Neighborhood != "Nonneuron"` inside `STR`), reproducing the `0..99` human `STRd D2 Striosome` span. Shuffling all `STR` cells (including non-neuronal glia and vascular cells) inflates striosome z-scores to `~45-58` (marmoset), `~68-73` (macaque), and `~59-67` (human) while compressing human Matrix depletion (`-12.7 / -13.4` vs `-16.5 / -19.8`).
   - **Figure 3E-F compartment masks, showcase counts, and classifier:** Precomputed mask polygons and exact feature weights were not released. Per-coverslip `cv2.findContours + approxPolyDP(0.50)` masks (`build_section_compartment_polygons`) with contour smoothing match 4/6 published outside/near striosome diagnostics within `1%`, 2/3 exo-ICj percentages within `0.4%`, and macaque `z=8` showcase exo-patch count (`120` vs `119`). On human `z=8` (`~84` vs `130`) and marmoset `z=12` (`58` vs `85`), forensic inspection of the top-left human caudate block (`brain_section_barcode = 1326510969`) shows `561` striosome neurons at `113.9 um` median 5-NN (much denser than the `225.9 um` and `180.7 um` masked clusters in the same block), so no uniform geometric or entropy rule on the released taxonomy leaves that cluster unmasked without breaking global `near_of_outside_pct` (`26-31%` vs `50.6%`) and inflating total human candidates to `2,683-4,643`. These showcase counts and `saga` L2 classification sensitivity (`top-40 + curated` vs all panel genes) are documented in `targets.toml`.
   - **Figure 4C human mean `PCg` correlation:** Published caption reports `r = 0.86`, while both de novo ABC Atlas `20261101` PCA and the released `Human_SPNs_with_PCA_batch_log.h5ad` yield `r = 0.877` (gradient angle matches at `r = 0.960`).
   - **Figure 5D-E and 5J-L caudal section pairing:** Published Marmoset (`5D`, `5J`) and Macaque (`5E`, `5K`) spatial maps and 2D histograms (`figure_5.ipynb` Cells 21-22) use `posterior_alt` (`z=23` marmoset, `z=15` macaque; human `z=16`), whereas the `5J-L` bottom contour-bin curves and stacked bars (Cell 24) use `posterior` (`z=24/16/16`). `fig5abcdef` and `fig5jkl` reproduce this exact pairing.
   - **Figure 6D-E inferred settings, human axis orientation, and remaining NHP curve differences:** No `figure_6` notebook was released. Both the Figure 6D PC-to-panel assignments (`PC2/3`, `PC2/4`, `PC3/2`; with `StandardScaler` scaling and 0-based naming following `gradient_utils.py` defaults) and the Figure 6E LOWESS settings (`batch-normalized-raw`, `frac = 0.25`, `it = 3`, `y / ymax`, per-panel autoscaling across all STH planes) were selected by visual comparison across 16 tested variants. For Figure 6E right, `fig6def` renders human in the published left-to-right orientation for visual parity while keeping quantitative metrics anchored to the anatomical VM-to-DL axis: both spatial MERSCOPE (`z=14, 15`) and independent `HMBA-10xMultiome` snRNA-seq (`Human-395` VM `DCC = 8.10, SORCS3 = 6.55` vs `Human-549` DL `7.80, 6.16`) place `DCC` and `SORCS3` higher ventromedially, indicating the published human axis is most likely reversed. Across the 16 variants tested, five NHP curve differences remain (`marmoset_scn4b_right_endpoint`, `required = false`): marmoset `DRD2` lacks the published secondary peak near `0.35` and `-0.25` tail, marmoset `SCN4B` runs from `~0.05` to `~0.76` (published `~0.33` to `1.0`), macaque `DRD2` rises above `HTR2C`/`TACR1` near the end, macaque `GPC5` keeps rising past `~0.7`, and macaque `TACR1` starts at its maximum rather than peaking near `0.1`.
   - **Figure 7B and 7D human bin-size caption typos:** Published captions state `600 um` (7B) and `800 um` (7D), whereas author notebooks and pixel-grid counts confirm `350 um` (7B) and `900 um` (7D, exact `12 x 16` grid). Recipes `fig7b` and `fig7d` use the verified `350 um` and `900 um` widths.
   - **Figure 7C left `TAFA4` spatial color scaling:** In `figure_7.ipynb` cell 21 + `figure_utils.py`, `sns.scatterplot(hue=..., vmin=0, vmax=5.7)` passes `vmin`/`vmax` directly instead of `hue_norm=(0, 5.7)`, so Seaborn ignores `vmin`/`vmax` and auto-scales each subpanel independently to `[0, local_max]` alongside the shared `0..5.7` colorbar. Because released `batch_normalized_log1p` `TAFA4` caps at `2.45` (marmoset `z=22`) and `2.55` (human `z=12`), `fig7c` reproduces the published per-subpanel `[0, local_max]` scaling visually for 1:1 parity while documenting the true `max_lncpm` ceilings (`2.45` and `2.55`) as discrepancies in `targets.toml`.
   - **Figure 7C right conservation AUROCs:** The printed 4-decimal expressolog AUROC formula (`0.8501 / 0.9978 / 0.9792 / 0.8054`) is not specified in STAR Methods (which defines only modality-to-modality MetaNeighbor). On the open 3-primate multiome matrix (`53` shared Groups), `ln(CPM + 1)` curves match while 3-primate Spearman rank AUROCs are `MEIS1 1.0000`, `SLC17A6 0.9847`, `FOXP2 1.0000`, `TAFA4 0.7983`.

## Answering new questions

**Supported questions:** Quantifying cell-type abundances, ratios, regional proportions, compartment enrichments, and expression profiles across the 61 consensus Groups or 1,435 Clusters within each species' 299-300 gene spatial panel or the 16,630-gene cross-species snRNA-seq multiome matrix.

**Unsupported questions:** Inter-individual variance or disease comparisons in spatial data (single healthy donor per species), spatial expression of genes absent from a species' targeted panel (`DRD2` in human; `FOXP2`/`MEIS2` in marmoset), or continuous 3D trajectories across inter-slab gaps.

### Worked example (live-tested on cached marmoset CSVs in < 3 s)

Identify the top five coronal sections by abundance of `STR FS PTHLH-PVALB GABA` interneurons inside the manually annotated striatum (`STR == True`) of the common marmoset (`abc_atlas_visualization == True`, without `Group_entropy` filtering):

```python
import os
from pathlib import Path
import pandas as pd

data_dir = Path(os.environ["RP_DATA_DIR"])
cm = pd.read_csv(
    data_dir / "marmoset_xenium_cell_metadata.csv",
    usecols=["cell_label", "brain_section_barcode", "abc_atlas_visualization"],
)
cm = cm[cm["abc_atlas_visualization"].astype(bool)]
mmc = pd.read_csv(
    data_dir / "marmoset_xenium_mmc_results.csv",
    usecols=["cell_label", "Group"],
)
ann = pd.read_csv(
    data_dir / "marmoset_xenium_cell_anatomical_annotations.csv",
    usecols=["cell_label", "STR"],
)
spec = pd.read_csv(
    data_dir / "marmoset_xenium_specimen_metadata.csv",
    usecols=["brain_section_barcode", "slab_z_order"],
)
cm["brain_section_barcode"] = cm["brain_section_barcode"].astype(str)
spec["brain_section_barcode"] = spec["brain_section_barcode"].astype(str)

df = (
    cm.merge(mmc, on="cell_label")
    .merge(ann, on="cell_label")
    .merge(spec, on="brain_section_barcode")
)
pv = df[df["STR"].astype(bool) & (df["Group"] == "STR FS PTHLH-PVALB GABA")]
print(pv.groupby("slab_z_order").size().sort_values(ascending=False).head(5))
print("Total STR FS PTHLH-PVALB GABA in marmoset STR:", len(pv))
```

Expected output: top sections `slab_z_order` `14` (`683`), `11` (`672`), `13` (`650`), `16` (`625`), `12` (`612`); total `12,100` cells.
