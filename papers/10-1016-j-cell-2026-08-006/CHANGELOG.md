# Changelog

## 0.2.0 (2026-12-10)

Expanded the pack from 32 to 41 pure-Python recipes (28 open-data recipes plus 13 recipes using the controlled-access SCORCH NeMO `nemo:col-aa012a9` processed human striatal single-nucleus Seurat objects `Atlas_allcells.rds`, `Atlas_MSN.rds`, and `Atlas_otherneurons.rds`, which users place in `$RP_DATA_DIR`; checked 2026-12-11), achieving complete computational coverage of every reproducible main-figure panel across Figures 1 through 7 alongside supplemental spreadsheet Data S5 and an immutable dated OmniPath `CellChatDB` interaction archive.

### Added
- **Figure 1B (`fig1b`):** Human striatal medium spiny neuron UMAP across all 218,761 nuclei and 10 subtypes.
- **Figure 1C (`fig1c`):** Human non-MSN striatal interneuron and striatal-associated neuron UMAP across 23,509 nuclei with the unified 31-subcluster legend.
- **Figure 1E (`fig1e`):** Top-50 marker gene expression across human donor metadata (Age, PMI, Sex, and brain bank Source) in seven rare striatal neuron subtypes.
- **Figure 2B (`fig2b`):** Clean-room OmniPath CellChatDB protein-interaction approximation of incoming and outgoing communication hubs, 19-by-21 ligand-receptor dot plot, and `CRH`/`CRHR2` co-expression MSN UMAP.
- **Figure 2C (`fig2c`):** Computational panels for human striatal islands (`D1 interface` `HTR4` vs `CHST9` and `D1/3 granular` `VIP` vs `HGF` UMAPs, Data S5 pathway strips, and marker dot plots).
- **Figure 2E(i) (`fig2ei`):** Deterministic `CHAT` interneuron subcluster UMAPs (`CHAT-DRD2` vs `CHAT-PTH2R`) and Data S5 tab `P33` pathway comparison.
- **Figure 2F(ii) (`fig2f`):** Ten-gene marker dot plot comparing `CHAT-NGFR` neurons to striatal `CHAT` interneurons.
- **Figure 3A(i) (`fig3ai`):** Human MSN `CNR1 - CRYM` dorsolateral-ventromedial expression continuum UMAP with dorsal-versus-ventral region inset.
- **Figure 3B (`fig3b`):** Gaussian-smoothed 1,250-gene zonation heatmap across all 156,892 human matrix MSNs (rescuing Excel date conversions `MARCH2` and `MARCH10` in Data S6).

### Upgraded
- **Figure 1D (`fig1d`):** Upgraded from partial `1D(v-vi)` to all six sub-panels `1D(i-vi)` across all 22 neuronal subtypes (`242,270` nuclei, 38-gene marker dot plot, donor-level dorsoventral abundance bias, `Exc-SLC17A7/FAT2` marker count, and 16 pathways).
- **Figure 2E(ii) (`fig2eii`):** Added the top-left `GNRH1` and `ADCYAP1` snRNA-seq `CHAT` interneuron UMAP insets on shared subcluster coordinates alongside the Visium HD spatial maps, ROIs, and neuropeptide pie chart.
- **Figure 3D (`fig3d`):** Upgraded from 12 to all 21 printed neuronal rows and added the Landau-calibrated harmonic-mean *p*-value column across all 18 paired putamen-NAc donors.
- **Figure 3G (`fig3g`):** Upgraded to all 112 dots across 6 dorsal and 8 ventral MSN rows (adding `D1-TAFA1` and `D2-TAFA1`) with pooled 69-donor `log2(CPM + 1)` expression colors and true single-nucleus percent-expressing dot sizes.

## 0.1.0 (2026-12-09)

Initial verified release containing 32 open-data pure-Python recipes covering Figures 1D (partial), 1F, 2A(ii), 2E(ii) (spatial panels), 3C, 3D (partial), 3E, 3F, 3G (partial), 4A-4I, 5A-5D, 6A, 6D-6G, and 7A-7F(i), plus six blind-tested evaluation questions.
