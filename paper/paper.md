---
title: 'AIML CropMapper Cloud: A Pan-European Open-Source Pipeline for Multimodal Sentinel-1, Sentinel-2, and NISAR OBIA Crop Type Mapping'
tags:
  - Python
  - remote sensing
  - crop type mapping
  - Sentinel-1
  - Sentinel-2
  - NISAR
  - SAR
  - Presto
  - official statistics
  - object-based image analysis
authors:
  - name: Przemyslaw Slesinski
    # orcid: 0000-0000-0000-0000
    corresponding: true
    affiliation: 1
affiliations:
  - name: Statistics Poland (GUS), Warsaw, Poland
    index: 1
date: 02 January 2027
bibliography: paper.bib
---

# Summary

**AIML CropMapper Cloud** is an open-source, cloud-optimized Python pipeline for national-scale, 10 m object-based image analysis (OBIA) crop type mapping across Europe. Developed within the European Statistical System (ESS) **AIML4OS** initiative (Work Package 7, funded by Eurostat), it integrates end-to-end preprocessing of **Sentinel-1 C-band SAR**, **Sentinel-2 multispectral optical time series**, and optional **NISAR L-band SAR (`L2 GCOV`)** imagery with **NASA Harvest Presto** foundation embeddings [@Tseng2023Presto], a temperature-calibrated **PyTorch Deep MLP + XGBoost** ensemble [@Paszke2019PyTorch; @Chen2016XGBoost], dynamic Bayesian prior calibration, and multi-orbit national mosaicking. The pipeline has been operationally validated across four contrasting European agricultural regimes—Ireland, the Netherlands, France, and Portugal—processing up to 16.2 billion pixels per country (163 651 × 157 543 px in France) on standard institutional workstations and cloud virtual machines.

# Statement of need

National Statistical Institutes (NSIs) and agricultural paying agencies require timely, reproducible, and spatially consistent crop area statistics covering entire countries. While Earth observation archives from Copernicus and NASA-ISRO provide free, dense multi-sensor coverage, operational production pipelines face four persistent bottlenecks:

1. **Heavy external SAR dependencies**: Legacy Sentinel-1 preprocessing relies on ESA SNAP/GPT Java pipelines that complicate automation, cloud deployment, and memory tuning across multi-terabyte orbits.
2. **Optical baseline drift and irregular cloud gaps**: Sentinel-2 Processing Baseline `04.00+` introduced a `-1000` reflectance offset that degrades cross-season models unless systematically harmonized, and fixed continental calendar grids misalign with Mediterranean and boreal phenologies.
3. **Seam artifacts and validation leakage at national scale**: Tiled inference splits agricultural parcels along block borders, pixel-wise orbit blending fractures cadastral polygons, and naive pooled validation reports inflate national accuracy when overlapping orbits share training parcels.
4. **Readiness for dual-frequency C/L-band monitoring**: With the launch of the NASA-ISRO Synthetic Aperture Radar (`NISAR`) mission [@Rosen2017NISAR], open-source operational software capable of fusing L-band canopy-penetration metrics with Sentinel-1 and Sentinel-2—while falling back seamlessly to `S1 + S2` where L-band data are absent—remains scarce.

AIML CropMapper Cloud addresses all four bottlenecks inside a unified, modular toolbox requiring zero proprietary software.

# State of the field

Harmonized European reference datasets such as EuroCrops [@Schneider2023EuroCrops] and foundation models such as Presto [@Tseng2023Presto] and Segment Anything [@Kirillov2023SAM] have substantially lowered modeling barriers for agricultural remote sensing. However, existing public codebases typically provide standalone modeling notebooks or small-area benchmark scripts rather than complete, fault-tolerant country-scale production systems spanning raw satellite archive ingestion, radiometric terrain correction, OBIA segmentation, seam-free multi-orbit inference, and leak-free official statistical reporting. AIML CropMapper Cloud bridges this gap by combining modern foundation representations with cloud-native geospatial engineering (`GDAL` BigTIFF [@GDAL], `NumPy` [@Harris2020NumPy], `SciPy` [@Virtanen2020SciPy], `scikit-learn` [@Pedregosa2011Sklearn], `scikit-image` [@vanDerWalt2014Skimage]) tailored to European NSI workflows.

# Software architecture

The repository is organized into four modular toolboxes sharing a canonical European configuration registry (`common/europe_config.py`):

- **Sentinel-1 C-band SAR preprocessor (`1_Sentinel-1_preprocessor/`)**: Implements a standalone Pure Python engine (`s1_python_processor.py`) featuring 2D thermal and border noise removal, Range-Doppler terrain correction over the Copernicus 30 m DEM with an embedded `EGM2008` geoid undulation lookup table (`geoid_egm2008.py`), incidence-angle normalization ($\theta_{\text{ref}} = 37.5^\circ$), and halo-buffered multi-temporal Quegan speckle filtering [@Quegan2001Speckle]. Data access supports CDSE OData downloads and CreoDIAS `/eodata` direct reads with automatic `s3fs` `Errno 5` retries and sibling `IW_GRDH_1S` ↔ `IW_GRDH_1S-COG` fallback.
- **Sentinel-2 optical preprocessor (`1a_Sentinel-2_preprocessor/`)**: Extracts native 10 m (`B02–B04`) and 20 m (`B05–B12`, `SCL`) bands into a shared country tile pool, harmonizes `PB 04.00+` offsets (`BOA_OFFSET_CORRECTED=1`), interpolates onto region-specific bioclimatic profiles (14 DOYs for Mediterranean, Continental, and Northern Europe; 16 DOYs for transitional France), and applies $\Delta\text{DOY}$-weighted Whittaker smoothing [@Eilers2003Whittaker] before writing `UInt16` ZSTD-compressed BigTIFF stacks aligned pixel-for-pixel with Sentinel-1.
- **Optional NISAR L-band SAR preprocessor (`1b_NISAR_preprocessor/`)**: Ingests `L2 GCOV` HDF5 granules via hybrid `--source auto` mode (date-scoped CreoDIAS `/eodata/NISAR` reads using `*_LATLON.kml` footprints with per-granule NASA ASF DAAC fallback), applies `±(cycle_days - 1)` cycle-boundary padding, enforces a `98.5%` minimum AOI coverage gate, extracts `HHHH_gamma0`, `HVHV_gamma0`, `RVI_L`, and linear power ratio `ratio_HH_HV`, performs Euclidean Distance Transform pinhole fill and C1-feathered 12-day cycle mosaicking, and supports GDAL-verified `--cleanup`.
- **Multimodal OBIA classifier and national merger (`2_classifier/`)**: Supports cadastral LPIS polygons, halo-buffered SLIC superpixels [@Achanta2012SLIC] with Union-Find seam stitching, and SAM [@Kirillov2023SAM]. Tier 1 physical radar/optical/dual-frequency L/C-band statistics and intra-parcel texture metrics are fused with 384D (or 512D with NISAR) Presto embeddings using chronological monthly aggregation (`_aggregate_monthly_for_presto`) and heterogeneous-mask batch grouping (`_encode_safe`). Training applies per-class 5-MAD outlier pruning (capped at 5% per class), `SimpleImputer`, `RobustScaler`, and auto-calibrated probability fusion (`--mlp_weight auto`) optimizing blend weight and branch temperatures `(w, T_MLP, T_XGB)` on an internal stratified split. Stage 6 performs **two-pass seam-free vectorized inference** (Pass 1 full-parcel accumulation across tile edges; Pass 2 batched GPU inference and `O(1)` lookup-table reconstruction) with dynamic Bayesian prior calibration. Finally, `run_merge.py` enforces **parcel-level LPIS consensus**, drops cross-orbit training-overlapping validation points (`≤15 m` or shared parcel ID), and computes exact **WGS84 ellipsoidal pixel areas**.

An automated test suite (`41` unit and regression tests) covers `EGM2008` geoid interpolation, border noise preservation, Whittaker smoothing, `BOA` offset harmonization, NISAR hybrid fallback and cleanup, Presto heterogeneous-mask batching, two-pass seam invariance, and leak-free cross-orbit merging. A self-contained synthetic quickstart demo (`examples/run_quickstart_demo.py`) allows users to reproduce the full pipeline on CPU in under one minute without external credentials.

# Pan-European operational validation

The pipeline has been deployed nationwide on four European countries representing diverse parcel geometries, cloud regimes, and crop taxonomies (17–27 classes per country), producing seamless 10 m `EPSG:3857` crop maps and uncertainty layers:

| Country | Season | Segmentation | Orbits | Classes | Validation points | Overall accuracy | Cohen's Kappa | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ireland (`IE`) | 2025 | LPIS | 2 | 18 | 8 311 | **94.7%** | 0.9255 | 80.6% | 94.0% |
| Netherlands (`NL`) | 2026 | LPIS | 2 | 18 | 6 214 (leak-free) | **83.3%** | 0.8224 | **83.8%** | 83.5% |
| France (`FR`) | 2025 | LPIS | 6 | 27 | 16 250 (leak-free) | **81.7%** | 0.7704 | 71.8% | 80.2% |
| Portugal (`PT`) | 2025 | LPIS | 2 | 17 | 15 176 | **81.4%** | 0.8020 | 81.5% | 81.4% |
| Portugal (`PT`) | 2025 | SLIC | 2 | 17 | 15 086 | **77.1%** | 0.7563 | 77.2% | 77.1% |

![Pan-European 10 m crop type maps generated by AIML CropMapper Cloud across Ireland, the Netherlands, France, and Portugal.](../assets/europe_crop_maps_hero.png)

Standout per-class F1 scores include Rice (`99.1%`) and Tomato (`96.3%`) in Portugal; Grassland (`98.0%`), Winter Barley (`97.6%`), Maize (`97.5%`), and Winter Wheat (`96.2%`) in Ireland; Asparagus (`93.0%`) and Maize (`91.0%`) in the Netherlands; and Maize (`90.6%`) and Vineyards (`87.1%`) in France. A fifth nationwide deployment covering **Poland (2026, 37 classes, tri-sensor `S1 + S2 + NISAR L-band`)** is currently running in production for operational benchmarking against SATMIROL.

# Acknowledgements

This software was developed under the European Statistical System **AIML4OS** project (*One Stop Shop for Artificial Intelligence in Official Statistics*, Work Package 7), funded by Eurostat, European Commission. The author thanks Natalia Kotulak (Statistics Poland) and Marko Roos (Statistics Netherlands) for operational support and testing; Cristina Gabriel and Isabel Gonçalves (Statistics Portugal), Nina Hofer and Mathias Kästenbauer (Statistics Austria), Sam Belton and Mohana Logakrishnan (Central Statistics Office, Ireland), and Ivana I. L. M. Pallister (Statistics Netherlands) for downstream validation and statistical analysis; Carla Martins (Eurostat) for project oversight; and Marek Mróz and Magdalena Mleczko (University of Warmia and Mazury in Olsztyn) for the conceptual inspiration regarding multi-temporal SAR summation composites used in OBIA/SLIC segmentation.

# References
