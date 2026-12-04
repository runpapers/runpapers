# Recipe Inventory and Upstream Discrepancy Notes (`10.1016/j.cell.2026.10.023`)

## All 26 Pure-Python PEP 723 Recipes (46 of 47 Main Panels)

| Recipe | Panel | Host Class | Needs | Summary |
|---|---|---|---|---|
| `fig1d` | Figure 1D | Desktop CI (lead) | 6 GB, 5 min | 1,435-cluster consensus UMAP and marmoset striatal section `z=13` (`53,229` QC cells) |
| `fig1abc` | Figure 1A-C | Workstation / HPC | 32 GB, 25 min | 15 `DRD1` density showcases and 93 coronal spatial montages across 3 primates |
| `fig1e` | Figure 1E | Workstation / HPC | 16 GB, 10 min | 40-Group spatial neuronal radar and 6x6 cross-species/cross-modality correlation matrix |
| `fig1f` | Figure 1F | Workstation / HPC | 16 GB, 10 min | 4-level consensus taxonomy dendrogram with per-species counts and 6-region proportions |
| `fig2a` | Figure 2A | Workstation / HPC | 16 GB, 8 min | Dorsal (`STRd Cholinergic GABA`) vs ventral (`STR Cholinergic GABA`) bias in 3 primates |
| `fig2b` | Figure 2B | Desktop CI | 4 GB, 5 min | Marmoset `GPin-BF Cholinergic GABA` GP lamina across `z=21, 22, 23, 25` |
| `fig2c` | Figure 2C | Workstation / HPC | 16 GB, 8 min | `Oligo OPALIN` vs `Oligo PLEKHG1` spatial `log2(enrichment)` across 3 primates |
| `fig2d` | Figure 2D | Desktop CI | 6 GB, 8 min | Macaque `Astrocyte` cluster proportions and 3x5 spatial enrichment maps (`vlims = (-3, 3)`) |
| `fig3ab` | Figure 3A-B | Workstation / HPC | 16 GB, 5 min | 10 striatal neuronal Groups and de novo DBSCAN/closing compartment polygon masks |
| `fig3cd` | Figure 3C-D | Workstation / HPC | 16 GB, 8 min | 10,000-permutation striosome enrichment z-scores and `STR TAC3-PLPP4 GABA` depletion |
| `fig3e` | Figure 3E | Workstation / HPC | 16 GB, 5 min | `OT ICj Granule` inside ICj/ICjM masks vs scattered exo-compartment cells |
| `fig3f` | Figure 3F | Workstation / HPC | 24 GB, 15 min | 5-fold section-grouped L2 logistic regression exo-patch Striosome SPN classifier |
| `fig3hij` | Figure 3H-J | Workstation / HPC | 16 GB, 5 min | Human radial core-annulus striosome clusters, spatial `GPC4`, and 4-gene dot plot |
| `fig4a` | Figure 4A | Workstation / HPC | 20 GB, 6 min | De novo marmoset SPN `PCg` 12-level contour montage (`z=7..33` step 2) |
| `fig4bc` | Figure 4B-C | Workstation / HPC | 24 GB, 12 min | 3-species dorsal SPN `PCg` maps and R-C mean + 2D angle correlations |
| `fig4de` | Figure 4D-E | Workstation / HPC | 24 GB, 12 min | Spatial `CNR1/GDA/TESPA1/PROX1` maps and 16-bin projected depth heatmaps |
| `fig5abcdef` | Figure 5A-F | Workstation / HPC | 24 GB, 6 min | Rostral and caudal SPN `PCg` contours with cell-type insets across 3 primates |
| `fig5ghi` | Figure 5G-I | Workstation / HPC | 24 GB, 6 min | Rostral `NACsmd` `STRv D1 SPN` clusters on `PCg` contours and fraction curves |
| `fig5jkl` | Figure 5J-L | Workstation / HPC | 24 GB, 6 min | Caudal `AStr` `STRv D2 SPN` clusters, D1/D2 histograms, and Subclass stacked bars |
| `fig6ab` | Figure 6A-B | Workstation / HPC | 16 GB, 4 min | STH coronal montages and zoomed dominant clusters with 80% 2D KDE contours |
| `fig6c` | Figure 6C | Workstation / HPC | 32 GB, 5 min | 15-gene snRNA-seq DEG dot plot in `ln(CPM + 1)` across 7 dominant STH clusters |
| `fig6def` | Figure 6D-F | Workstation / HPC | 16 GB, 4 min | Unscaled STH PCA, longitudinal LOWESS gene gradients, and spatial `ADCYAP1` |
| `fig7a` | Figure 7A | Workstation / HPC | 16 GB, 4 min | Rostral-to-caudal GP coronal montages with GPe/GPi outlines and slab breaks |
| `fig7b` | Figure 7B | Workstation / HPC | 16 GB, 3 min | GPi Core/Shell coronal maps and radial `Shell - Core` contrast profiles (`100/200/350 um`) |
| `fig7c` | Figure 7C | Workstation / HPC | 32 GB, 15 min | `TAFA4`/`SLC17A6` GP maps, spatial dot plot, and snRNA-seq expressolog profiles |
| `fig7d` | Figure 7D | Workstation / HPC | 16 GB, 4 min | GPe prototypic vs arkypallidal bars, 2D histograms (`200/350/900 um`), and marker dot plot |

## Upstream Published Discrepancy Log

| Figure | Published Artifact / Caption | Root Cause & Scientific Resolution |
|---|---|---|
| Figure 1B | Results text reports 32 collected macaque sections | Published Figure 1B (`4 x 7` grid) and ABC Atlas `20261101` contain **28** QC-passing coronal planes (`slab_z_order` `0..2, 4..28`). |
| Figure 2C | Human `z=12` internal capsule and cerebral peduncle show large `lightgrey` patches | Upstream `set_under("lightgrey")` paired with `Normalize(vmin=-0.5, vmax=0.5, clip=False)` painted **570** finite `Oligo PLEKHG1`-enriched white-matter bins (`log2 < -0.5`) lightgrey (vs only **25** true zero-OPALIN bins). `fig2c` clips symmetrically to `vlims` and reserves lightgrey strictly for true zero-OPALIN bins. |
| Figure 2D | Colorbar ticks print `-0.3` to `0.3` | Copy-paste typo from Figure 2C macaque; `87-96%` of finite bins exceed `|0.3|` and underlying 100 um rasters are rendered at `vlims = (-3, 3)`. `fig2d` renders honest `[-3, 3]` ticks. |
| Figure 3E-F | Published exo-ICj percentages and L2 classifier cutoffs | Precomputed mask polygons and exact feature weights were not released; de novo STAR Methods masks and unweighted 5-fold top-40 L2 classifier reproduce exact Table S10 Striosome SPN totals (`82,368 / 125,045 / 104,327`) and exact species ordering (`human > marmoset > macaque`). |
| Figure 4C | Caption reports human mean `PCg` `r = 0.86` | De novo PCA on final ABC `20261101` with `Human-23` reassigned yields `r = 0.877` (gradient angle matches at `r = 0.960`). |
| Figure 6E | Human `DCC` and `SORCS3` curves rise left-to-right | Unflipped DL-to-VM eigenvector sign in human; along the true anatomical VM-to-DL STH axis, both `DCC` and `SORCS3` are VM-enriched in both human spatial MERSCOPE (`z=14, 15`) and independent `HMBA-10xMultiome` snRNA-seq (`Human-395` VM > `Human-549` DL). `fig6def` plots the consistent VM-to-DL orientation across all three species. |
| Figure 7B, 7D | Captions state `600 um` (7B) and `800 um` (7D) for human | Author code and pixel-grid measurements prove **`350 um`** (7B, 27 rings) and **`900 um`** (7D, exact `12 x 16` grid). |
| Figure 7C | Printed 4-decimal AUROCs (`0.8501 / 0.9978 / 0.9792 / 0.8054`) | Computed on the companion 4-species (primate + mouse) multiome taxonomy; on the open 3-primate multiome matrix (`53` shared Groups), `ln(CPM + 1)` curves match identically while 3-primate Spearman expressolog AUROCs are `1.0000 / 0.9847 / 1.0000 / 0.7983`. |
