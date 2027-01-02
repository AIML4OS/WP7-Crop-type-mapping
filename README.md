# AIML CropMapper Cloud: Sentinel-1, Sentinel-2 & NISAR OBIA crop type mapping pipeline (v3.0)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v3.0.0-0F766E.svg)](https://github.com/AIML4OS/WP7-Crop-type-mapping/releases)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](environment.yml)
[![Sensors](https://img.shields.io/badge/Sensors-Sentinel--1%20%7C%20Sentinel--2%20%7C%20NISAR-1D4ED8.svg)](#scientific-methodology--foundation-model-architecture)
[![Unit Tests](https://img.shields.io/badge/Tests-41%20passing-16A34A.svg)](tests/)
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

An automated, cloud-optimized object-based image analysis (OBIA) pipeline designed to process **Sentinel-1 C-band SAR**, **Sentinel-2 multispectral optical**, and optional **NISAR L-band SAR (`L2 GCOV`)** time series (with **automatic seamless fallback to `Sentinel-1 + Sentinel-2`** whenever NISAR data is absent) for large-scale, national and regional crop type classification. Developed under the European Statistical System (ESS) **AIML4OS (One Stop Shop for Artificial Intelligence in Official Statistics - Work Package 7)** project funded by Eurostat and the European Commission, this toolbox enables National Statistical Institutes (NSIs), agricultural paying agencies, and IT practitioners to generate standardized, high-accuracy crop type statistics across Europe.

---

## Pan-European operational validation & visual showcase

![Pan-European 10 m crop type maps](assets/europe_crop_maps_hero.png)

| Country | Season | Segmentation | Orbits | Classes | Validation points | Overall accuracy | Cohen's Kappa | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ireland (`IE`)** | 2025 | LPIS | 2 | 18 | 8 311 | **94.7%** | 0.9255 | 80.6% | 94.0% |
| **Netherlands (`NL`)** | 2026 | LPIS | 2 | 18 | 6 214 *(leak-free)* | **83.3%** | 0.8224 | **83.8%** | 83.5% |
| **France (`FR`)** | 2025 | LPIS | 6 | 27 | 16 250 *(leak-free)* | **81.7%** | 0.7704 | 71.8% | 80.2% |
| **Portugal (`PT`)** | 2025 | LPIS | 2 | 17 | 15 176 | **81.4%** | 0.8020 | 81.5% | 81.4% |
| **Portugal (`PT`)** | 2025 | SLIC | 2 | 17 | 15 086 | **77.1%** | 0.7563 | 77.2% | 77.1% |

> **Per-crop highlights (F1-score):** Rice `99.1%` and Tomato `96.3%` (`PT`); Grassland `98.0%`, Winter Barley `97.6%`, Maize `97.5%`, and Winter Wheat `96.2%` (`IE`); Asparagus `93.0%` and Maize `91.0%` (`NL`); Maize `90.6%` and Vineyards `87.1%` (`FR`). **Poland (`PL`, 2026, 37 classes, tri-sensor `S1 + S2 + NISAR L-band`)** is currently in production with operational benchmarking against SATMIROL.

![LPIS vs SLIC 10 m parcel zoom in Portugal](assets/parcel_zoom_lpis_vs_slic.png)

### Try it in 60 seconds (offline synthetic demo)

Test the complete multimodal feature extraction, PyTorch MLP + XGBoost training, and two-pass seam-free inference pipeline on CPU with zero credentials or satellite downloads:

```bash
python examples/run_quickstart_demo.py --offline-presto --with-nisar
```

---

## Table of contents
1. [Pan-European operational validation & visual showcase](#pan-european-operational-validation--visual-showcase)
2. [Quick start guide for IT administrators](#quick-start-guide-for-it-administrators)
3. [Data inputs: what you provide vs what is automated](#data-inputs-what-you-provide-vs-what-is-automated)
4. [Plain-language glossary of terms](#plain-language-glossary-of-terms)
5. [Hardware, storage, and system sizing](#hardware-storage-and-system-sizing)
6. [Scientific methodology & foundation model architecture](#scientific-methodology--foundation-model-architecture)
   - [Sentinel-1 SAR radar remote sensing physics & polarimetry](#sentinel-1-sar-radar-remote-sensing-physics--polarimetry)
   - [Sentinel-2 multispectral optical remote sensing & vegetation indices](#sentinel-2-multispectral-optical-remote-sensing--vegetation-indices)
   - [NISAR L-band SAR polarimetry & dual-frequency canopy penetration (optional)](#nisar-l-band-sar-polarimetry--dual-frequency-canopy-penetration-optional)
   - [NASA Harvest Presto geospatial foundation model](#nasa-harvest-presto-geospatial-foundation-model)
   - [Object-based image analysis (OBIA) & segmentation deep dive](#object-based-image-analysis-obia--segmentation-deep-dive)
   - [Multimodal feature fusion architecture](#multimodal-feature-fusion-architecture)
   - [Hybrid multi-paradigm machine learning ensemble](#hybrid-multi-paradigm-machine-learning-ensemble)
7. [Complete toolbox guides and architecture](#complete-toolbox-guides-and-architecture)
   - [Toolbox 1: Sentinel-1 SAR preprocessor](#toolbox-1-sentinel-1-sar-preprocessor)
   - [Toolbox 2: Sentinel-2 optical preprocessor](#toolbox-2-sentinel-2-optical-preprocessor)
   - [Toolbox 2b: NISAR L-band SAR preprocessor (optional)](#toolbox-2b-nisar-l-band-sar-preprocessor-optional)
   - [Toolbox 3: Multimodal machine learning classifier](#toolbox-3-multimodal-machine-learning-classifier)
   - [Toolbox 4: Nationwide multi-orbit merger](#toolbox-4-nationwide-multi-orbit-merger)
   - [Toolbox 5: Data preparation utilities](#toolbox-5-data-preparation-utilities)
8. [Prerequisites and environment setup](#prerequisites-and-environment-setup)
   - [Windows installation](#windows-installation)
   - [Linux installation](#linux-installation)
9. [Modular JSON configuration system](#modular-json-configuration-system)
10. [Ground truth sample specifications (samples.shp)](#ground-truth-sample-specifications-samplesshp)
11. [Detailed step-by-step execution guide](#detailed-step-by-step-execution-guide-a-to-z-manual)
    - [Phase 1: Sentinel-1 SAR preprocessing](#phase-1-sentinel-1-sar-preprocessing-run_s1_preprocessorpy)
    - [Phase 2: Sentinel-2 optical preprocessing](#phase-2-sentinel-2-optical-preprocessing-run_s2_preprocessorpy)
    - [Phase 2b: NISAR L-band SAR preprocessing (optional)](#phase-2b-nisar-l-band-sar-preprocessing-run_nisar_preprocessorpy-optional)
    - [Phase 3: Multimodal crop classification (stages 1 to 8)](#phase-3-multimodal-machine-learning-classifier-run_classifierpy)
    - [Phase 4: Multi-orbit nationwide merge](#phase-4-nationwide-multi-orbit-merge-run_mergepy)
    - [Phase 5: How to visualize and validate maps in QGIS & ArcGIS Pro](#phase-5-how-to-visualize-and-validate-maps-in-qgis--arcgis-pro)
12. [Cloud-native geospatial engineering & memory architecture](#cloud-native-geospatial-engineering--memory-architecture)
13. [High-performance vectorized inference architecture](#high-performance-vectorized-inference-architecture)
14. [Directory and file lineage structure](#directory-and-file-lineage-structure)
15. [Troubleshooting and FAQ](#troubleshooting-and-faq)
16. [Third-party software, foundation models, and data licenses](#third-party-software-foundation-models-and-data-licenses)
17. [Authors, contributor roles, and citation](#authors-contributor-roles-and-citation)
18. [License](#license)

---

## Quick start guide for IT administrators

If you are an IT administrator or data engineer running this pipeline for the first time, follow this 5-step checklist to produce a complete crop map:

```
[Step 1: Free CDSE account] ---> [Step 2: JSON configs] ---> [Step 3: Ground truth samples]
                                                                        |
                                                                        v
[Step 5: Run classifier] <--- [Step 4: Run S1 & S2 preprocessors] <-----+
```

1. **Create a free account on the Copernicus Data Space Ecosystem (CDSE)**:
   - Register at [dataspace.copernicus.eu](https://dataspace.copernicus.eu).
2. **Set up local configuration files**:
   - Copy `1_Sentinel-1_preprocessor/config_s1.example.json` to `config_s1.json`.
   - Copy `1a_Sentinel-2_preprocessor/config_s2.example.json` to `config_s2.json`.
   - Enter your CDSE username (email) and password into both files.
3. **Place your ground truth samples**:
   - Put your training points in `auxiliary_files/shapefiles_samples/{COUNTRY}/samples.shp` (with attribute `crop_id`).
4. **Run the preprocessors** (from each respective toolbox directory):
   - From `1_Sentinel-1_preprocessor/`: `python run_s1_preprocessor.py --track NL/orbit_110 --source cdse -s 2024-10-15 -e 2025-09-15 --stage A`
   - From `1a_Sentinel-2_preprocessor/`: `python run_s2_preprocessor.py --track NL/orbit_110 --source cdse -s 2024-10-15 -e 2025-09-15 --stage A`
   - *(Optional)* From `1b_NISAR_preprocessor/`: `python run_nisar_preprocessor.py --track NL/orbit_110 --source auto -s 2024-10-15 -e 2025-09-15 --stage A`
5. **Run the multimodal classifier** (from `2_classifier/`):
   - `python run_classifier.py --track NL/orbit_110 --classifier mlpxgb_presto --seg_mode slic --stage A`
   *(Tip: Running `python run_classifier.py`, `python run_s1_preprocessor.py`, `python run_s2_preprocessor.py`, or `python run_nisar_preprocessor.py` without arguments launches the interactive setup wizard!)*

---

## Data inputs: what you provide vs what is automated

| Data type | Source / responsibility | Description |
| :--- | :--- | :--- |
| **Sentinel-1 SAR imagery** | **Automated** (CDSE API / CreoDIAS) | Calibrated Sigma0 radar backscatter full time series (VH, VV). |
| **Sentinel-2 optical imagery** | **Automated** (CDSE API / CreoDIAS) | Multispectral surface reflectances (`B02`–`B12`) and NDVI across 14 regional DOYs (16 DOYs for transitional France). |
| **NISAR L-band SAR imagery** *(optional)* | **Automated** (CreoDIAS `/eodata/NISAR` + NASA ASF DAAC fallback / local HDF5) | L-band (`24 cm`) `L2 GCOV` polarimetric backscatter (`HHHH`, `HVHV`, `RVI_L`, linear `ratio_HH_HV`). Automatic fallback to `S1 + S2` when absent. |
| **Digital Elevation Model (DEM)** | **Automated** (Copernicus 30 m GLO-30 + embedded `EGM2008` geoid LUT) | Automatically fetched from AWS Open Data by the Pure Python SAR engine with embedded `EGM2008` geoid undulation lookup (or by ESA SNAP when `--engine snap` is used). |
| **NUTS administrative boundaries**| **Automated** (`tools/1_download_nuts_boundaries.py`) | Downloaded directly from Eurostat GISCO web service (with automatic on-the-fly fallback for any EU-27 country). |
| **Presto foundation model weights**| **Automated** (GitHub / Hugging Face) | Downloaded automatically during first execution. |
| **CDSE credentials** | **User-provided** (Required for CDSE) | Free email and password entered in `config_s1.json` / `config_s2.json`. |
| **NASA Earthdata credentials** | **User-provided** (Optional for NISAR) | Free NASA Earthdata Login token/credentials in `config_nisar.json` when downloading NISAR from ASF DAAC. |
| **Training point samples** | **User-provided** (Required) | Vector shapefile (`samples.shp`) with field crop labels. |
| **LPIS cadastral parcel vector** | **User-provided** (Optional) | National agricultural parcel database (`.gpkg` / `.shp`). |
| **Dynamic Bayesian acreage calibration** | **Automated** (Intelligent dynamic Bayesian) | 100% automated calibration combining physical field area multi-lingual taxonomy and training loss bias inversion (no external JSON required). |

---

## Plain-language glossary of terms

* **SAR (Synthetic Aperture Radar - Sentinel-1 & NISAR)**: Active radar satellite sensors that penetrate clouds, rain, and darkness, measuring surface roughness, structure, and moisture (`Sentinel-1` operates at 5.55 cm C-band; `NISAR` operates at 24 cm L-band).
* **Optical multispectral (Sentinel-2)**: Passive satellite sensor that captures solar reflectance across visible, near-infrared, and shortwave infrared wavelengths. Sensitive to crop greenness, chlorophyll content, and canopy water.
* **L2 GCOV (NISAR Level-2 Geocoded Polarimetric Covariance)**: Radiometrically terrain-corrected (`Gamma0`) L-band radar product delivered in HDF5 format by the NASA-ISRO SAR mission.
* **DOY (Day of Year)**: Number representing a specific calendar day (e.g., DOY 80 = March 21, DOY 203 = July 22). Used to align satellite observations across different years and orbits into standardized 10-day time steps.
* **SCL (Scene Classification Layer)**: Quality band produced by ESA Sentinel-2 processing that identifies clouds, cloud shadows, snow, and clear land.
* **OBIA (Object-Based Image Analysis)**: Methodology that classifies groups of homogeneous pixels (agricultural fields or superpixels) rather than individual isolated pixels, eliminating "salt-and-pepper" visual noise.
* **LPIS (Land Parcel Identification System)**: Official cadastral geographic database of agricultural parcels maintained by EU Member States for Common Agricultural Policy (CAP) subsidies (e.g., BRP in the Netherlands, ARiMR in Poland, ISIP in Portugal).
* **NUTS (Nomenclature of Territorial Units for Statistics)**: Standard administrative division system of the European Union (e.g., NUTS0 = country, NUTS2 = province/region).
* **BigTIFF & pyramid overviews**: GeoTIFF format extension allowing file sizes greater than 4 GB. Overviews are pre-calculated reduced-resolution preview layers that allow instant zooming and panning in GIS software without loading the entire 100+ GB file into RAM.

---

## Hardware, storage, and system sizing

| Component | Minimum requirement | Recommended production setup |
| :--- | :--- | :--- |
| **Processor (CPU)** | 8 physical cores (e.g. Intel i7 / AMD Ryzen 7) | 16 to 32 cores (e.g. AMD Ryzen 9 / Threadripper / EPYC, Intel Xeon) |
| **System memory (RAM)** | 32 GB RAM | 64 GB to 128 GB RAM (especially for multi-orbit national merges) |
| **Graphics card (GPU)** | Not strictly required (runs on CPU) | NVIDIA GPU with 8 GB+ VRAM (accelerates PyTorch MLP, Presto, and SAM) |
| **Disk storage** | 500 GB free space | 1–2 TB NVMe SSD (single orbit / small countries); 6–10 TB NVMe/SSD for large multi-orbit countries (e.g., `PL`, `FR`, `DE`) running `S1 + S2 + NISAR` (use `--cleanup` to reclaim temporary mosaics) |
| **Operating System** | Windows 10/11 (64-bit) or Linux (Ubuntu 22.04+) | Windows 11 Pro 64-bit or Ubuntu Linux 22.04 / 24.04 LTS |

---

## Scientific methodology & foundation model architecture

### Sentinel-1 SAR radar remote sensing physics & polarimetry

Sentinel-1 operates at C-band Synthetic Aperture Radar frequency (5.405 GHz, wavelength ~5.55 cm). Microwaves penetrate cloud cover, precipitation, and solar illumination variations, directly measuring canopy volumetric structure, dielectric constant, and soil moisture.

```
+----------------------------------------------------------------------------------------------------+
|                             SENTINEL-1 SAR POLARIMETRIC SCATTERING REGIMES                         |
+----------------------------------------------------------------------------------------------------+
|  [VV Polarization]  --> Co-polarized wave interacting with vertical cereal stems & soil roughness  |
|                         (Direct surface backscatter & dielectric soil moisture sensitivity)        |
|  [VH Polarization]  --> Cross-polarized wave generated by multiple volume scattering in canopy     |
|                         (Direct proxy for green biomass accumulation, Leaf Area Index & closure)   |
|  [VH/VV Ratio]      --> Normalized polarimetric ratio canceling soil roughness & moisture effects  |
|                         (Tracks crop phenological transitions, stem elongation, heading & ripening)|
+----------------------------------------------------------------------------------------------------+
```

#### 1. Radar backscatter calibration
Raw Sentinel-1 images contain digital number (DN) values. The pipeline calibrates them to normalized radar cross section (Sigma0) using look-up tables (LUT), removing antenna gain and range spreading loss.

#### 2. Radiometric terrain correction (RTC), incidence angle normalization & decibel transformation
To eliminate topographic illumination distortions on sloped terrain and cross-swath viewing geometry variations, backscatter is orthorectified using the Copernicus 30 m Global DEM, normalized to a reference incidence angle of $\theta_{\text{ref}} = 37.5^\circ$ ($\gamma^0 = \sigma^0 \cdot \cos(37.5^\circ) / \cos(\theta_{\text{inc}})$), and converted to decibels:
`dB = 10 * log10(Sigma0)`
This standardizes the radar signal dynamic range between -28 dB and 0 dB while eliminating near-to-far range brightness drop-off across wide swaths.

#### 3. Agricultural polarimetric indices
* **Radar Vegetation Index (RVI)**: Measures canopy volume scattering relative to total backscatter:
  `RVI = 4 * VH / (VV + VH)`
* **Polarimetric cross-ratio (CR)**:
  `CR [dB] = VH [dB] - VV [dB]`

---

### Sentinel-2 multispectral optical remote sensing & vegetation indices

Captures Bottom-Of-Atmosphere (BOA) surface reflectances across 9 spectral bands at 10 m and 20 m spatial resolutions (resampled to 10.0 m in `EPSG:3857`). Atmospheric correction removes Rayleigh scattering, aerosol optical depth, and ozone/water absorption.

#### 1. Spectral band sensitivities
* **Visible bands (`B02` Blue 490 nm, `B03` Green 560 nm, `B04` Red 665 nm)**: Sensitive to photosynthetic chlorophyll absorption.
* **RedEdge bands (`B05` 705 nm, `B06` 740 nm, `B07` 783 nm)**: Capture the steep reflectance transition edge; highly sensitive to canopy nitrogen, leaf chlorophyll concentration, and early senescence.
* **Narrow NIR (`B8A` 865 nm)**: Measures internal leaf mesophyll cellular scattering, avoiding atmospheric water vapor absorption in broad `B08`.
* **Shortwave Infrared (`B11` 1610 nm, `B12` 2190 nm)**: Sensitive to foliar water content and dry cellulose matter.

#### 2. Narrow-band agricultural indices
* **Normalized Difference Vegetation Index (NDVI)**:
  `NDVI = (B8A - B04) / (B8A + B04)`
* **Red-Edge Chlorophyll Index (NDRE1 & NDRE2)**:
  `NDRE1 = (B06 - B05) / (B06 + B05)`
  `NDRE2 = (B07 - B05) / (B07 + B05)`
* **Normalized Difference Water Index (NDWI / NDII)**:
  `NDWI = (B8A - B11) / (B8A + B11)`

#### 3. Standardized regional DOY agricultural nodes & phenological profiles
Temporal observations are interpolated into standardized agricultural reference dates (Day of Year) tailored to specific European bioclimatic zones (14 DOYs for Mediterranean, Continental, and Northern Europe; 16 DOYs for transitional France):
* **Mediterranean profile (`PT`, `ES`, `IT`, `EL`, `GR`, `CY`, `MT`, `HR`, `ME`, `MK`, `AL`, `TR`)**:
  DOYs: `[45, 65, 85, 105, 120, 135, 150, 165, 180, 200, 220, 240, 260, 280]`
  Captures early February green-up (DOY 45 ~ Feb 14), early cereal heading, summer drought senescence, and autumn emergence.
* **Transitional France profile (`FR`, 16 DOYs)**:
  DOYs: `[55, 70, 85, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287]`
  Bridges early Mediterranean/Atlantic green-up in southern France with continental harvest windows in northern France.
* **Continental & Central European profile (`PL`, `NL`, `DE`, `BE`, `LU`, `AT`, `CZ`, `SK`, `HU`, `RO`, `BG`, `SI`, `IE`, `DK`, `CH`, `UK`)**:
  DOYs: `[80, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287]`
  Optimized for spring green-up (DOY 80 ~ March 21), peak summer vegetative growth, and autumn harvest.
* **Northern European profile (`SE`, `FI`, `EE`, `LT`, `LV`, `NO`, `IS`)**:
  DOYs: `[105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300]`
  Calibrated for delayed boreal snowmelt and late autumn harvest windows.
* **Continuous cross-year chronological axis**: For winter-sown crop seasons spanning two calendar years (e.g., October $Y-1$ to September $Y$), observations are mapped onto a continuous chronological axis (`rel_doy` relative to the harvest year) so autumn emergence dates interpolate seamlessly into spring green-up without calendar wrap-around artifacts.

#### 4. Interval-weighted Whittaker penalized least-squares smoother (`--enable_whittaker`)
To suppress residual cloud artifacts, shadow dips, and atmospheric fluctuations across the reconstructed sequence, the pipeline incorporates a vectorized Whittaker smoother (`lambda = 15.0`) using **$\Delta\text{DOY}$-weighted 2nd-order divided differences**. Accounting for exact time intervals (`13` to `25` days) between regional DOY nodes balances observation fidelity with true second-derivative curvature smoothness, yielding physically realistic phenological trajectories.

#### 5. High-throughput ZSTD compression, baseline harmonization & temporal stack naming
* **Zstandard (`UInt16`, ZSTD level 3, predictor 2)**: Optical BigTIFF cubes store harmonized reflectance values as `UInt16` with high-speed ZSTD compression, yielding 35% to 45% reduction in storage footprint with significantly faster multi-threaded decompression rates than legacy DEFLATE.
* **Processing baseline harmonization (`BOA_OFFSET_CORRECTED=1`)**: Automatically harmonizes Sentinel-2 Processing Baseline `04.00+` (`-1000` DN BOA offset) to pre-`04.00` reflectance scaling and records `BOA_OFFSET_CORRECTED=1` in the stack GeoTIFF metadata.
* **Per-orbit temporal acquisition signature**: Mosaicked BigTIFF stacks are written directly to each orbit's shared input folder with explicit temporal range indicators matching the Sentinel-1 SAR convention:
  `workingDirs/{COUNTRY}/orbit_{ORBIT}/1_input_stacks/{COUNTRY}_orbit_{ORBIT}_{END_DATE}_{START_DATE}_S2_timeseries.tif` (with an instant alias to `{COUNTRY}_orbit_{ORBIT}_S2_timeseries.tif`).

---

### NISAR L-band SAR polarimetry & dual-frequency canopy penetration (optional)

While Sentinel-1 operates at C-band (wavelength ~5.55 cm, interacting primarily with upper leaf layers and small cereal stems), the **NASA-ISRO Synthetic Aperture Radar (NISAR)** operates at **L-band (1.257 GHz, wavelength ~24 cm)**:
* **Deep canopy & woody structure penetration**: Long 24 cm L-band microwaves penetrate deep through dense agricultural canopies (maize, rapeseed, potatoes, sugar beet) and woody perennial crops (vineyards, olive groves, fruit/nut orchards) where C-band backscatter saturates early in the season.
* **Level-2 GCOV polarimetric channels**: Extracts radiometrically terrain-corrected (`Gamma0`) co-polarized (`HHHH_gamma0`) and cross-polarized (`HVHV_gamma0`) power terms in decibels, along with the L-band Radar Vegetation Index (`RVI_L = 4 * HV / (HH + HV)`) and linear power ratio (`ratio_HH_HV = HH / HV`, clipped to `[0.0, 50.0]`).
* **Hybrid `/eodata/NISAR` + NASA ASF DAAC ingestion (`--source auto`)**: Performs date-scoped direct reads from CreoDIAS `/eodata/NISAR` using `*_LATLON.kml` footprints (`locking=False`) with automatic per-granule fallback to NASA ASF DAAC on missing dates or transient `s3fs` `Errno 5` I/O errors. Supports `--exclude_winter` (Dec 1 – Feb 14) and GDAL-verified `--cleanup` / `--no_cleanup` removal of temporary cycle mosaics.
* **Swath artifact suppression & gap-free 12-day cycle mosaicking**: Applies `±(cycle_days - 1)` cycle-boundary search padding (preventing partial-swath wedges), enforces a `98.5%` minimum AOI coverage gate per cycle, and runs cross-track invalid margin erosion, Euclidean Distance Transform (EDT) internal pinhole imputation, 2D adaptive monotonic range-edge de-tapering, and C1-continuous distance-squared feathering onto the exact `EPSG:3857` (`10.0 m`) reference grid of Sentinel-1 and Sentinel-2.
* **Automatic fallback**: When a `*_NISAR_GCOV_L_timeseries.tif` stack is present in `1_input_stacks/` (or `workingDirs/{COUNTRY}/NISAR/`), the classifier automatically activates **tri-sensor `Sentinel-1 + Sentinel-2 + NISAR` fusion** (`2 * T_nisar` per-cycle `RVI_L`/`CR_L` features + `19` L-band temporal, polarimetric & dual-frequency L-vs-C-band penetration metrics + `128d` L-band Presto token embedding). When NISAR data is absent, the classifier **transparently falls back to `Sentinel-1 + Sentinel-2`** with zero configuration changes.

---

### NASA Harvest Presto geospatial foundation model

**Presto** is a global geospatial transformer foundation model pre-trained on multi-sensor Earth observation time series:
* **Multi-sensor joint tokenization preserving full S1 radar time series**: Simultaneously projects the **full native ~6-day Sentinel-1 SAR time series (`VV`, `VH`)** and Sentinel-2 optical reflectances (`B02`–`B12`) + dynamic `NDVI` into a unified high-dimensional latent space. Sentinel-1 keeps 100% of its native acquisition dates (`T_s1`), while the 14 cloud-free Sentinel-2 DOY composites are chronologically aligned (`parse_chronological_doys`) and linearly interpolated along the exact acquisition DOY axis onto the full S1 timeline so radar and optical tokens are temporally synchronized without losing any radar acquisitions.
* **Chronological monthly aggregation (`_aggregate_monthly_for_presto`)**: For dense time series exceeding 14 steps (such as 46+ 6-day Sentinel-1 acquisitions), observations are aggregated chronologically into monthly bins prior to transformer encoding. This prevents self-attention dilution in Presto while preserving 100% of native acquisition dates inside the Tier 1 statistical features.
* **Heterogeneous-mask batch grouping (`_encode_safe`)**: Automatically groups parcels with differing valid/masked token counts (common along slanted orbit swath edges) into homogeneous sub-batches before calling Presto `mask_tokens`, with a zero-overhead fast path for homogeneous batches.
* **Sinusoidal spatio-temporal embeddings & dynamic sequence length**: Encodes continuous geographic coordinates (latitude, longitude) and seasonal acquisition months, conditioning model attention on geographic and bioclimatic context, while dynamically expanding sinusoidal positional tables (`_ensure_sequence_length`) for dense radar stacks exceeding $T > 72$ steps.
* **384-dimensional (or 512-dimensional with NISAR) latent representation extraction**: Outputs three **128-dimensional multi-temporal token embeddings** (**384 dimensions total** in `S1 + S2` mode: `E_Presto_Joint`, `E_Presto_S1`, `E_Presto_S2`; **512 dimensions total** in `S1 + S2 + NISAR` mode by appending `E_Presto_NISAR`).

---

### Object-based image analysis (OBIA) & segmentation deep dive

#### 1. Multimodal data footprint generation (`*_data_footprint.tif`)
Satellite tracks are captured along inclined orbits (descending ~ -12 deg, ascending ~ +12 deg), creating slanted swath edges and variable spatial bounds between radar (S1) and optical (S2) sensors.

In Stage 1, the pipeline computes a **binary multimodal data footprint raster**:
* **Physical sensor intersection**: Calculates the exact pixel-wise binary intersection of valid Sentinel-1 radar data, valid Sentinel-2 optical data, and regional NUTS boundaries (1 = valid data, 0 = NoData/outside swath).
* **Eliminates edge distortion**: Strictly bounds downstream sample generation, feature extraction, and tile inference to pixels where all radar and optical bands contain valid physical measurements.
* **Prevents no-data classification**: Ensures that partial-coverage edges outside the satellite swath are masked out, preventing false classifications along boundary margins.

#### 2. High-SNR SAR composite generation for OBIA segmentation
Single-date Synthetic Aperture Radar (SAR) imagery inherently suffers from multiplicative speckle noise caused by random interference of coherent waves. 

Before performing segmentation, Stage 2 generates a dedicated 1-channel high-SNR SAR raster to establish clean, stationary parcel boundaries:
* **Primary engine: Seasonal SAR composite (`_create_seasonal_sar_composite`)**:
  - Output: `{COUNTRY}_{ORBIT}_sar_seasonal_composite.tif`
  - Specifically isolates Sentinel-1 acquisitions during peak vegetative growth months (**April to August**: `apr`, `may`, `jun`, `jul`, `aug`).
  - During April–August, agricultural crop canopies reach maximum biomass and structural differentiation against bare soil, drainage ditches, and farm tracks. Field margins are geometrically sharpest during this period.
  - Multi-temporal averaging across these seasonal dates reduces radar speckle variance by `1/N`, providing an optimal input raster for edge-sensitive clustering.
* **Fallback / alternative engine: High-SNR summed composite (`_create_summed_composite`)**:
  - Output: `{COUNTRY}_{ORBIT}_summed_composite.tif`
  - Computes a multi-temporal summation across all valid radar bands (both VV and VH polarizations) spanning the full multi-month agricultural timeline.
  - Summing backscatter values in linear/log domain accumulates coherent surface backscatter while averaging out zero-mean incoherent phase noise, dramatically raising the Signal-to-Noise Ratio (SNR).
  - Automatically deployed whenever fewer than 4 valid acquisitions are available in the seasonal window, or in SAR-only baseline architectures (`1_classify_ann.py`, `1_classify_presto_sar.py`, `1_classify_ann_presto_hybrid.py`).
* **Optical fallback**: If no SAR raster is present, the pipeline falls back directly to multi-spectral optical composites.

#### 3. Segmentation modes in detail

```
+----------------------------------------------------------------------------------------------------+
|                                    OBIA SEGMENTATION METHODOLOGIES                                 |
+----------------------------------------------------------------------------------------------------+
|  [Mode 1: SLIC Superpixels]  --> Simple Linear Iterative Clustering on buffered 2048x2048 tiles     |
|                                  (64px halo + Union-Find tile seam stitching; UInt32 segment raster)|
|  [Mode 2: Meta AI SAM]       --> Vision Transformer (ViT) foundation model parcel delineation      |
|                                  (Bilateral edge preservation & distance transform hole-filling)    |
|  [Mode 3: LPIS Cadastre]     --> Ingestion of official European farmer declaration vectors (GPKG)  |
|                                  (High-speed R-Tree spatial indexing & 10m rasterization)          |
+----------------------------------------------------------------------------------------------------+
```

* **Mode 1: SLIC (Simple Linear Iterative Clustering - Recommended for general operational use)**:
  - Adapts k-means clustering in a 5-dimensional feature-spatial space combining the high-SNR radiometric composite (seasonal or summed composite) and spatial coordinates.
  - **Adaptive target parcel size**: Dynamically sets target parcel size based on country agronomic profile via `--slic_segment_ha` (default: 1.8 ha for Southern/Eastern Europe `PT`/`ES`/`IT`/`GR`/`PL`; 3.0 ha for Western Europe `NL`/`FR`/`DE`).
  - **High-elasticity boundary tracking**: Compactness parameter (`m = 0.05`) balances boundary adherence with regular parcel shape.
  - **Seamless buffered tiling**: Processes rasters in 2048 x 2048 pixel tiles with a **64-pixel overlapping halo buffer**.
  - **Disjoint Set Union (Union-Find) tile seam stitching (`_stitch_tile_seams`)**: Directly solves rectilinear grid edge artifacts by running an automated Union-Find boundary stitching pass across horizontal and vertical block seams (`x = 2048, 4096...` and `y = 2048, 4096...`). Adjacent segment labels on tile boundaries are seamlessly merged if they belong to the same continuous field parcel with consistent spectral properties.
  - **Region Adjacency Graph (RAG) spectral fusion (`--enable_slic_rag`)**: Optional experimental post-segmentation fusion pass merging adjacent superpixels whose spectral distance falls below `--slic_rag_thresh` (default: 0.02).
* **Mode 2: Meta AI SAM (Segment Anything Model - Deep foundation segmentation)**:
  - Utilizes Meta AI Vision Transformer backbones (`vit_h`, `vit_l`, `vit_b`) pre-trained on over 1 billion masks.
  - Automatically distributes a regular prompt grid across composite rasters.
  - Applies bilateral edge filtering and morphological distance transform hole-filling to close gaps along field boundaries.
* **Mode 3: LPIS (Land Parcel Identification System - Official cadastral parcels)**:
  - Ingests official national cadastral parcel boundary datasets (`.gpkg` or `.shp`) provided by Member State paying agencies (e.g. BRP in the Netherlands, ISIP in Portugal, ARiMR in Poland).
  - Employs **R-Tree spatial indexing** to assign every registered agricultural polygon a unique 32-bit `segment_id` rasterized at 10.0 m in `EPSG:3857` and strictly masks with the multimodal data footprint.

---


### Multimodal feature fusion architecture

```
+----------------------------------------------------------------------------------------------------+
|                             MULTIMODAL DUAL-TIER FEATURE FUSION PIPELINE                           |
+----------------------------------------------------------------------------------------------------+
|  [Tier 1: Physical Handcrafted Remote Sensing Features]                                             |
|  - S1 Temporal Statistics (VH, VV, VH/VV): Linear-power Mean (dB), CV Texture, RVI, CR, Delta_VH   |
|  - S2 Multi-Spectral Reflectances: 14 DOYs * 9 Bands (B02-B12) = 126 spectral temporal features     |
|  - S2 Biophysical Indices: Multi-temporal NDVI, NDRE1 (B06/B05), NDRE2 (B07/B05), NDWI & texture    |
|  - Optional NISAR L-Band SAR (L2 GCOV): HHHH/HVHV dB stats, RVI_L, HH/HV ratio, Delta_HV (19 feats)|
|                                                  |                                                 |
|  [Tier 2: NASA Harvest Presto Geospatial Foundation Model Latent Embeddings (384D / 512D)]         |
|  - Joint S1+S2 Cross-Attention Representation: 128d embedding (temporally aligned S2->S1 timeline) |
|  - S1 SAR Transformer Latent Representation:   128d full-series C-band token embedding             |
|  - S2 Optical Transformer Latent Representation: 128d multi-temporal token embedding                |
|  - Optional NISAR L-Band Presto Representation: 128d L-band SAR token embedding (when NISAR active)|
|                                                  |                                                 |
|  [Concatenated High-Dimensional Feature Vector X (~560+ features S1+S2 / ~707+ with NISAR)]        |
|  X = [ F_S1_stats || F_S2_spectral || F_phys_indices (|| F_NISAR) || E_Joint || E_S1 || E_S2 ... ] |
+--------------------------------------------------+-------------------------------------------------+
                                                   |
                                                   v
+----------------------------------------------------------------------------------------------------+
|                      HYBRID MULTI-PARADIGM ENSEMBLE CLASSIFICATION SUITE                           |
+----------------------------------------------------------------------------------------------------+
|  [Branch A: PyTorch Deep MLP]                 |  [Branch B: XGBoost GBDT Engine]                   |
|  - 3 Dense Layers (512 -> 256 -> 128)         |  - 350 Gradient Boosted Decision Trees             |
|  - BatchNorm1d & Dropout (p=0.3)              |  - Histogram-based splitting (tree_method='hist')  |
|  - Class-Weighted Cross-Entropy Loss          |  - Subsample=0.85, Colsample_bytree=0.85           |
|  - Cosine Annealing Learning Rate Schedule    |  - Max depth = 7, learning rate = 0.08             |
|  -> Probability Vector P_MLP                  |  -> Probability Vector P_XGB                       |
+-----------------------------------------------+----------------------------------------------------+
                                                   |
                                                   v
+----------------------------------------------------------------------------------------------------+
|  [Auto-Calibrated Fusion (--mlp_weight auto)]: P_final = w * P_MLP(T_MLP) + (1-w) * P_XGB(T_XGB)  |
|  [Bayesian Prior Calibration]: P_calibrated adjusted by physical field size and training bias     |
+----------------------------------------------------------------------------------------------------+
```

#### 1. Tier 1: Handcrafted temporal, spectral & object texture features
* **Sentinel-1 SAR temporal moments**: For each polarization (VV, VH) and cross-ratio (VH/VV), the pipeline extracts unbiased statistical moments in the physical linear power domain before converting back to dB, alongside scale-invariant Coefficient of Variation (`CV = Std / Mean`) texture.
* **Specialized SAR phenological indices (RVI & Dual-Pol vegetation metrics)**:
  `RVI = 4 * VH / (VV + VH)` and `CR = VH_dB - VV_dB`
  Tracks canopy volume fraction and vegetative biomass accumulation independent of soil surface dielectric variations.
* **Seasonal SAR backscatter dynamics (Delta_VH & Delta_VV)**:
  `Delta_VH = VH_summer - VH_spring`
  Provides discriminative power to differentiate winter cereals (established autumn canopy) from spring-sown crops (bare soil in early spring transitioning to lush vegetation by mid-summer).
* **Intra-object texture variance & dispersion (field-level CV & Std)**:
  Captures internal parcel spatial heterogeneity: scale-invariant SAR Coefficient of Variation (`CV`) and optical intra-parcel standard deviation (`s2_intra_std`, `ndvi_intra_std`). Distinguishes dense uniform field canopies (wheat, barley) from wide-row crops (maize, sugar beets) and structured woody vegetation (vineyards, orchards, olive groves).
* **Sentinel-2 multi-spectral trajectories & Red-Edge indices**: Standardized 14-DOY reflectances across 9 spectral bands (14 x 9 = 126 features) plus biophysical time-series vegetation indices (`NDVI = (B8A - B04)/(B8A + B04)`, `NDRE1 = (B06 - B05)/(B06 + B05)`, `NDRE2 = (B07 - B05)/(B07 + B05)`, `NDWI = (B8A - B11)/(B8A + B11)`) tracking chlorophyll absorption, red-edge shift across `B05`/`B06`/`B07`, and canopy moisture.
* **Optional NISAR L-band SAR polarimetric, temporal & dual-frequency L/C-band features (when NISAR is available)**: While the GeoTIFF stack stores `ratio_HH_HV` as the linear power ratio `HH / HV` (`[0.0, 50.0]`), the classifier computes per-cycle `RVI_L` and decibel cross-ratio `CR_L` (`HV - HH` in dB; `2 * T_nisar` features) plus `19` summary and dual-frequency metrics: temporal max, min, amplitude, and mean for `RVI_L` (`4 * HV / (HH + HV)`) and `CR_L` (`HV - HH` in dB), seasonal spring-to-summer L-band dynamics (`nisar_delta_hv_spring_summer`, `nisar_delta_hh_spring_summer`, `nisar_hv_temporal_amp`), intra-parcel texture dispersion (`nisar_hh_intra_std_mean`, `nisar_hv_intra_std_mean`), and **7 dual-frequency L-vs-C-band canopy penetration metrics** (`dual_freq_hv_vh_diff_mean`, `dual_freq_hh_vv_diff_mean`, `dual_freq_rvi_l_minus_c`, `dual_freq_hv_vh_diff_p90`, `dual_freq_hh_vv_diff_p90`, `dual_freq_rvi_l_minus_c_p90`, `dual_freq_hv_vh_dyn_diff`). Automatically skipped when NISAR is absent.

#### 2. Tier 2: NASA Harvest Presto foundation embeddings (384D for S1+S2 / 512D with NISAR)
NASA Harvest Presto encodes multi-temporal sequences using self-attention transformer blocks, mapping seasonal dynamics into 128-dimensional latent vectors:
* `E_Joint` (128 dimensions): Joint multimodal cross-attention across temporally aligned S1 (full native dates) + S2 (interpolated onto S1 dates) + NDVI sequences.
* `E_S1` (128 dimensions): Full-series Sentinel-1 C-band SAR temporal dynamics.
* `E_S2` (128 dimensions): Sentinel-2 optical multispectral phenology.
* `E_NISAR` (128 dimensions, optional): NISAR L-band SAR (`HHHH`, `HVHV`, `HH/HV`) transformer representation when NISAR data is available.

#### 3. Unified concatenated feature vector
The complete feature vector combines domain-specific physical interpretability with deep self-supervised representation learning:
`X_fused = [ F_S1_stats_texture || F_S2_spectral_texture || F_phys_indices (|| F_NISAR_L) || E_Presto_Joint || E_Presto_S1 || E_Presto_S2 (|| E_Presto_NISAR) ]`

---

### Hybrid multi-paradigm machine learning ensemble

Combining Deep Neural Networks (PyTorch MLP) with Gradient Boosted Decision Trees (XGBoost) provides complementary strengths:
* **Deep Neural Networks (MLP)** excel at modeling smooth, continuous high-dimensional manifolds and projecting dense transformer embeddings.
* **Gradient Boosted Decision Trees (XGBoost)** excel at modeling discrete tabular decision thresholds, sharp spectral cutoffs, and step-function phenological transitions.
* Combining both architectures yields significantly lower generalization error and lower prediction variance than either model operating alone.

#### 1. PyTorch deep MLP architecture & regularization
* **Network topology**: Input Layer (D dims) -> `Dense(512)` -> `BatchNorm1d` -> `ReLU` -> `Dropout(p=0.3)` -> `Dense(256)` -> `BatchNorm1d` -> `ReLU` -> `Dropout(p=0.3)` -> `Dense(128)` -> Output (K classes).
* **Square-root balanced class loss weights**: Corrects for class imbalance between dominant broadacre crops and minor specialty crops without gradient explosion:
  `w_c = sqrt(N / (K * N_c))`
  Smooths extreme sample disparities, ensuring rare specialty crops (tomatoes, orchards, pulses) generate sufficient gradient updates without destabilizing backpropagation on dominant classes.
* **Cosine Annealing learning rate schedule**: Smoothly decays learning rate across training epochs to avoid local minima.

#### 2. XGBoost GBDT engine
* Trained on 350 trees (`n_estimators=350`) with histogram-based split binning (`tree_method='hist'`), maximum depth `max_depth=7`, learning rate `0.08`, sample subsampling `subsample=0.85`, column feature subsampling `colsample_bytree=0.85`, and **class-balanced sample weights (`sample_weight=w_c[y]`)** matching the PyTorch Deep MLP so that dynamic Bayesian prior calibration is mathematically consistent across both ensemble branches.

#### 3. Auto-calibrated probability fusion (`--mlp_weight auto`)
Before ensemble training, the pipeline performs per-class **5-MAD multivariate outlier pruning** (capped at 5% removed samples per class) and applies `SimpleImputer` prior to `RobustScaler`. Posterior probability distributions from both branches are then combined via **auto-calibrated temperature-scaled probability fusion** (default `--mlp_weight auto`):
`P_final = w * P_MLP(T_MLP) + (1 - w) * P_XGB(T_XGB)`
The blend weight `w` and branch calibration temperatures `(T_MLP, T_XGB)` are automatically optimized on an internal stratified validation split (or can be overridden with a fixed float `--mlp_weight`).

#### 4. Dynamic geographic Bayesian prior calibration
Supervised models trained with weighted loss functions can introduce bias toward rare classes during spatial inference, while models trained on raw unweighted samples can overpredict dominant classes. The classifier implements a fully automated, dynamic two-stage Bayesian calibration:
1. **Physical geographic parcel area distribution**:
   Assigns expected physical crop parcel sizes from an agronomic multi-lingual taxonomy (supporting Polish, English, Portuguese, Dutch, French, German, Spanish, and Italian) across 5 agronomic scale tiers:
   * **Tier 1 (70 000 m² / 7.0 ha)**: Broadacre cereals & grasslands (maize, wheat, rapeseed, permanent pastures, meadows, fallow).
   * **Tier 2 (30 000 - 40 000 m² / 3-4 ha)**: Standard field & industrial crops (barley, rye, oats, triticale, sorghum, sugar beets, peas, lupins, olive groves, cotton).
   * **Tier 3 (20 000 - 25 000 m² / 2-2.5 ha)**: Orchards, vineyards & tubers (vineyards, fruit/nut orchards, citrus, potatoes).
   * **Tier 4 (10 000 - 15 000 m² / 1-1.5 ha)**: Medium & niche field crops (soybeans, buckwheat, field beans, vegetables & legumes, nurseries, flax, hemp).
   * **Tier 5 (2 000 - 5 000 m² / 0.2-0.5 ha)**: Intensive horticulture & specialty vegetables (tomatoes, onions, carrots, cucumbers, cabbage, strawberries, tobacco, asparagus, flower bulbs).
2. **Inversion of training loss bias**: Counteracts the artificial loss weighting applied during neural network training.
3. **Power-law exponential damping & clipping**: Damps adjustments by exponent gamma = 0.7 and bounds weights within `[0.01, 10.0]`.
4. **Strict zeroing of non-existent classes**: If a crop class has 0 samples in the orbit footprint, its weight is strictly set to 0.0, preventing ghost predictions for crops absent at that latitude.

---

## Complete toolbox guides and architecture

### Toolbox 1: Sentinel-1 SAR preprocessor

Located in `1_Sentinel-1_preprocessor/`, this toolbox transforms raw Copernicus Sentinel-1 Level-1 GRD products into multi-temporal, orthorectified, calibrated backscatter stacks. It supports **two data ingestion pathways** (`--source cdse` for Copernicus Data Space API downloads and `--source creodias` / `cog` for local `/eodata` archives) and **two SAR processing engines** (`--engine python` for 100% Pure Python processing without ESA SNAP, and `--engine snap` for legacy ESA SNAP GPT execution).

```
[Copernicus CDSE API (--source cdse) / CreoDIAS Local Archive (--source creodias | cog)]
                                          |
                                          v
    +--------------------------------------------------------------------------+
    |  Stage 1: Radiometric calibration, orthorectification & slice assembly   |
    |  - Pure Python (--engine python): 2D TNR, BNR, Sigma0 LUT spline,        |
    |    Range-Doppler Terrain Correction (Copernicus 30 m DEM) & stitching    |
    |  - ESA SNAP (--engine snap): POEORB, TNR, BNR, Sigma0 & SliceAssembly    |
    +-------------------------------------+------------------------------------+
                                          |
                                          v
    +--------------------------------------------------------------------------+
    |  Stage 2: Multi-temporal coregistration                                  |
    |  - Pure Python: Master 10.0m EPSG:3857 grid alignment manifest           |
    |  - ESA SNAP: CreateStack cross-correlation & Copernicus 30 m DEM TC      |
    +-------------------------------------+------------------------------------+
                                          |
                                          v
    +--------------------------------------------------------------------------+
    |  Stage 3: Multi-temporal despeckling, NUTS2 clipping & BigTIFF stacking  |
    |  - Vectorized Multi-Temporal Quegan Speckle Filter in linear power domain|
    |  - Preserves full native Sentinel-1 radar time series (all dates)        |
    |  - Linear-to-dB, NUTS2 clipping (10.0m EPSG:3857) & DEFLATE BigTIFF      |
    +--------------------------------------------------------------------------+
```

* **Master runner script**: `run_s1_preprocessor.py`
* **Internal modules (`modules/`)**:
  * `s1_python_processor.py`: Standalone Pure Python Sentinel-1 SAR calibration, 2D thermal & border noise removal, Range-Doppler terrain correction (Copernicus 30 m Global DEM + EGM2008 geoid undulation), multi-temporal Quegan speckle filter, and BigTIFF stacker.
  * `geoid_egm2008.py`: Embedded `EGM2008` geoid undulation lookup table (LUT) for accurate ellipsoidal-to-orthometric height conversion in the Pure Python SAR engine.
  * `s1_calibration_cog.py`: High-speed ingestion and calibration from local CreoDIAS Cloud-Optimized GeoTIFF (`.SAFE-COG`) repository with `s3fs` `Errno 5` retries and sibling `IW_GRDH_1S` ↔ `IW_GRDH_1S-COG` fallback.
  * `s1_calibration_creodias.py`: Fast ingestion and calibration from local CreoDIAS `.SAFE` archives (`/eodata/Sentinel-1/SAR/IW_GRDH_1S`) with incomplete-date assembly guards and retry fallback.
  * `s1_calibration_cdse.py`: Automated scene discovery, download, and calibration from the Copernicus CDSE OData API.
  * `s1_coregistration.py`: Multi-temporal coregistration (Pure Python grid alignment & ESA SNAP `CreateStack`).
  * `s1_stack_clip.py`: Multi-temporal Quegan despeckling, Range-Doppler terrain correction using Copernicus 30 m DEM, GDAL BigTIFF stacking, optional `--cleanup`, and GISCO NUTS2 regional boundary clipping in `EPSG:3857`.

---

### Toolbox 2: Sentinel-2 optical preprocessor

Located in `1a_Sentinel-2_preprocessor/`, this toolbox creates cloud-free, regular 10-day synthetic optical time-series composites matching 1:1 with the Sentinel-1 SAR pixel grid using an optimized **country-level shared repository architecture** (`workingDirs/{COUNTRY}/S2/`).

```
[Copernicus CDSE API / CreoDIAS L2A Archive]
                     |
                     v
    +----------------------------------+
    |  Stage 1: Retrieval & masking    |  --> S2 L2A tile download/extraction to shared country pool
    |  (Native 10m B02-B04 + 20m B05+) |      (native R10m for B02-B04, R20m for B05-B12 & SCL masking)
    +----------------+-----------------+
                     |
                     v
    +----------------------------------+
    |  Stage 2: Synthetic DOY          |  --> Multi-temporal linear interpolation + Whittaker smoothing
    |  time-series & Whittaker smooth  |      across 14-16 regional DOYs (16 for FR; 10m/20m SCL)
    +----------------+-----------------+
                     |
                     v
    +----------------------------------+
    |  Stage 3: Per-orbit stacking     |  --> Sub-pixel warping to Sentinel-1 raster bounding box,
    |  & ZSTD UInt16 BigTIFF creation  |      BOA_OFFSET_CORRECTED=1, 126/144-band ZSTD BigTIFF + .ovr
    +----------------------------------+
```

* **Master runner script**: `run_s2_preprocessor.py`
* **Internal modules (`modules/`)**:
  * `s2_download_cdse.py`: Automated search, download, native 10 m (`R10m` for `B02–B04`) & 20 m (`R20m` for `B05–B12`) band extraction, and SCL cloud masking from CDSE API directly to `workingDirs/{COUNTRY}/S2/`.
  * `s2_extract_creodias.py`: Direct multi-resolution (10 m + 20 m) extraction from local CreoDIAS archives (`/eodata/Sentinel-2/MSI/L2A`).
  * `s2_time_series.py`: Pure Python multi-temporal interpolation and vectorized Whittaker smoothing (`--enable_whittaker`) across 14–16 standardized agricultural DOYs (16 for transitional France) per country tile, with dynamic per-band resolution matching and bounded LRU caching for `SCL` masks.
  * `s2_mosaic_stack.py`: Dynamic discovery of shared country tiles, sub-pixel grid alignment to Sentinel-1 SAR raster, automatic `PB 04.00+` BOA offset harmonization (`BOA_OFFSET_CORRECTED=1`), `UInt16` ZSTD BigTIFF creation, and pyramid overview generation.
  * `s2_pipeline.py`: Object-oriented pipeline orchestrator.

---

### Toolbox 2b: NISAR L-band SAR preprocessor (optional)

Located in `1b_NISAR_preprocessor/`, this optional toolbox processes **NASA-ISRO Synthetic Aperture Radar (NISAR) Level-2 Geocoded Polarimetric Covariance (`L2 GCOV`, 24 cm L-band)** HDF5 granules into multi-temporal, radiometrically harmonized BigTIFF cubes (`EPSG:3857`, `10.0 m`) co-registered pixel-for-pixel with `Sentinel-1` and `Sentinel-2`. When `*_NISAR_GCOV_L_timeseries.tif` is present in `1_input_stacks/`, the classifier automatically activates **tri-sensor `S1 + S2 + NISAR` fusion**; when absent, the classifier **automatically falls back to `Sentinel-1 + Sentinel-2`**.

```
[CreoDIAS /eodata/NISAR + ASF fallback (--source auto) | ASF (--source asf) | Local (--source local)]
                                           |
                                           v
     +--------------------------------------------------------------------------+
     |  Stage 1: Granule discovery, HDF5 extraction & radiometric calibration   |
     |  - Date-scoped /eodata/NISAR + *_LATLON.kml + per-granule ASF fallback   |
     |  - Extracts HHHH_gamma0, HVHV_gamma0, RVI_L, ratio_HH_HV (linear HH/HV)  |
     |  - ±(cycle_days-1) padding, --exclude_winter, EDT fill & range de-taper  |
     +-------------------------------------+------------------------------------+
                                           |
                                           v
     +--------------------------------------------------------------------------+
     |  Stage 2: 12-day cycle mosaicking & EPSG:3857 (10.0 m) alignment         |
     |  - 98.5% min AOI coverage gate, slit healing & C1 feathering             |
     |  - Exact sub-pixel alignment to the Sentinel-1 / Sentinel-2 master grid  |
     +-------------------------------------+------------------------------------+
                                           |
                                           v
     +--------------------------------------------------------------------------+
     |  Stage 3: Multi-temporal L-band BigTIFF stacking & verified cleanup      |
     |  - Outputs {COUNTRY}_orbit_{ORBIT}_{DATES}_NISAR_GCOV_L_timeseries.tif   |
     |  - GDAL-verified --cleanup / --no_cleanup of temporary cycle mosaics     |
     +--------------------------------------------------------------------------+
```

* **Master runner script**: `run_nisar_preprocessor.py`
* **Internal modules (`modules/`)**:
  * `nisar_asf_search.py`: S1/S2 reference grid resolution, Eurostat NUTS country geometry loading, date-scoped local `/eodata/NISAR` scanner (`*_LATLON.kml` footprints, `locking=False`), `±(cycle_days - 1)` cycle-boundary padding, `--exclude_winter` filtering, and NASA ASF DAAC search (`asf_search` or built-in REST GeoJSON fallback).
  * `nisar_extract_gcov.py`: HDF5 `L2 GCOV` extraction (`h5py` or native GDAL HDF5 driver fallback), cross-track border erosion, internal pinhole EDT imputation, and 2D adaptive monotonic range-edge de-tapering.
  * `nisar_mosaic_stack.py`: Along-track slit healing, cross-seam radiometric harmonization, C1 distance-squared feathering, `98.5%` minimum AOI coverage gate, `EPSG:3857` (`10.0 m`) warping, multi-temporal BigTIFF stacking (`stack_nisar_timeseries`), and GDAL-verified stack integrity checking for `--cleanup`.
  * `nisar_pipeline.py`: 3-stage pipeline coordinator (`CalculateTrackNISAR`) with 12-day orbital cycle grouping, per-granule ASF fallback on `s3fs` `Errno 5` errors, and `--cleanup` / `--no_cleanup` support.

---

### Toolbox 3: Multimodal machine learning classifier

Located in `2_classifier/`, this toolbox implements object-based image analysis (OBIA) classification using multimodal fusion, deep learning foundation models, and Bayesian statistical calibration.

```
+----------------------------------------------------------------------------------------------------+
|                                      MULTIMODAL CLASSIFICATION SUITE                               |
+----------------------------------------------------------------------------------------------------+
|  [1] Footprint Gen.     --> Intersection of valid S1 SAR and S2 Optical coverage                   |
|  [2] Segmentation       --> Object delineation: SLIC superpixels / Meta AI SAM / LPIS parcels      |
|  [3] Sample Partition   --> Parcel-grouped stratified split: 70% Learn / 30% Control (no leakage)  |
|  [4] Feature Extraction --> S1 Linear-Power Stats + S2 + Red-Edge + Presto 384d (Joint + S1 + S2)  |
|  [5] Model Training     --> 5-MAD Outlier Cleaning + Auto-Calibrated PyTorch MLP + XGBoost        |
|  [6] Vectorized Infer.  --> Two-Pass Seam-Free Tile Inference + Dynamic Bayesian Calibration       |
|  [7] Cropland Masking   --> Agricultural mask application, footprint clipping & pyramid overviews  |
|  [8] Accuracy Reporting --> Memory-safe point validation metrics, F1-scores & styled Excel report  |
+----------------------------------------------------------------------------------------------------+
```

* **Master runner script**: `run_classifier.py`
* **Internal engines (`modules/`)**:
  * `classifier_mlpxgb_presto.py`: Enhanced multimodal fusion ensemble combining NASA Harvest Presto 384d/512d transformer embeddings (with chronological monthly aggregation `_aggregate_monthly_for_presto` and heterogeneous-mask batch grouping `_encode_safe`), biophysical Red-Edge (`NDRE1`, `NDRE2`) and SAR (`RVI`, `CR`, `Delta_VH`) indices, optional NISAR L-band tri-sensor fusion, parcel-grouped (`seg_id`) train/validation splitting, per-class 5-MAD outlier pruning (<=5%/class) with `SimpleImputer` before `RobustScaler`, auto-calibrated PyTorch Deep MLP + XGBoost GBDT fusion (`--mlp_weight auto`), Two-Pass Seam-Free Stage 6 inference, and spatial uncertainty estimation (`[S1 + S2 (+ NISAR)] [SOTA]`). Aliases: `mlpxgb_presto_s1s2`, `s1s2`.
  * `multi_orbit_merger.py`: Nationwide multi-orbit mosaic blender supporting `--method confidence`, `priority`, and `majority`.
  * `presto_model.py`: Embedded NASA Harvest Presto transformer foundation architecture.
  *(Note: Legacy engines `classifier_otb.py` and `classifier_presto_s1.py` have been archived to `Archive_scripts/`)*

---

### Toolbox 4: Nationwide multi-orbit merger

Located in `2_classifier/`, this tool combines multiple single-orbit classification maps into a single, seamless nationwide raster.

```
+----------------------------------------------------------------------------------------------------+
|                         PHASE 4: NATIONWIDE MERGE PIPELINE FLOWCHART                               |
+----------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
                     +----------------------------------------------------------+
                     | [Orbit 1 Track Map]           [Orbit 2 Track Map]        |
                     | - Classified GeoTIFF          - Classified GeoTIFF       |
                     | - Confidence GeoTIFF          - Confidence GeoTIFF       |
                     +---------------------+--------------------+---------------+
                                           |                    |
                                           +---------+----------+
                                                     |
                                                     v
                     +----------------------------------------------------------+
                     | [Multi-Orbit Swath Overlap Blending (--method)]          |
                     | - Swath-edge cosine feathering (~2.5 km taper)           |
                     | - confidence: Select pixel with max weighted confidence  |
                     | - majority:   Majority vote across orbits + conf tiebreak|
                     | - priority:   First valid non-zero orbit in track order  |
                     +----------------------------+-----------------------------+
                                                  |
                                                  v
                     +----------------------------------------------------------+
                     | [Post-Processing, Pyramids & National Validation]        |
                     | 1. Parcel-level LPIS consensus (skips sieve in LPIS)   |
                     | 2. Cropland-masked seam sieve (SLIC/SAM slivers <4 px) |
                     | 3. Multi-scale pyramid overviews [2, 4, 8, 16, 32, 64] |
                     | 4. Leak-free cross-orbit report & WGS84 area stats     |
                     +----------------------------+-----------------------------+
                                                  |
                                                  v
                     +----------------------------------------------------------+
                     | [National Products: national_products/]                  |
                     | 1. {COUNTRY}_national_crop_map{suffix}.tif               |
                     | 2. {COUNTRY}_national_confidence{suffix}.tif             |
                     | 3. {COUNTRY}_final_metrics{suffix}.xlsx                  |
                     +----------------------------+-----------------------------+
```

* **Master runner script**: `run_merge.py`
* **Internal engine (`modules/`)**:
  * `multi_orbit_merger.py`: Multi-strategy mosaic blending (`confidence`, `priority`, `majority`) with cross-track swath-edge cosine feathering, parcel-level LPIS consensus (preventing split parcels along orbit seams and bypassing pixel-wise sieve in LPIS mode), cropland-masked morphological seam sieve for SLIC/SAM modes, leak-free cross-orbit validation filtering (`15 m` / shared parcel ID overlap exclusion), exact WGS84 ellipsoidal pixel area computation, national confidence map export, pyramid overview generation, and national statistical aggregation.

---

### Toolbox 5: Data preparation utilities

Located in `tools/`, these standalone command-line scripts assist in preparing auxiliary datasets:

* `1_download_nuts_boundaries.py`: Downloads GISCO NUTS administrative boundaries from Eurostat in GeoJSON and Shapefile formats into `auxiliary_files/shapefiles_nuts/`.
* `2_prepare_classification_samples.py`: High-performance streaming SQL extractor generating interior point training samples (`samples.shp`) and class priors from national parcel databases (e.g. Dutch BRP 2026, Polish ARiMR, Portuguese ISIP) with adaptive negative buffering.
* `3_build_raster_overviews.py`: Universal multi-scale pyramid overviews builder (`[2, 4, 8, 16, 32, 64]`) with LZW/DEFLATE compression for instant QGIS/ArcGIS rendering.

> [!NOTE]
> Standalone agricultural raster masking and static crop prior generators have been superseded by native classifier capabilities: Stage 2 `--seg_mode lpis` automatically rasterizes and masks parcel geometries per orbit on-the-fly, while `classifier_mlpxgb_presto.py` dynamically computes per-orbit Bayesian class priors from local training distributions.

---

## Prerequisites and environment setup

### Windows installation

1. **Install Python via Miniforge**:
   - Download and install [Miniforge3](https://github.com/conda-forge/miniforge) for Windows (64-bit).
   - Open **Miniforge Prompt** and run:
     ```bash
     mamba env create -f environment.yml
     mamba activate aiml_env
     conda install -y -c conda-forge libgdal-jp2openjpeg
     ```
2. **Install ESA SNAP (Optional — only required if running `--engine snap`; not needed for the default `--engine python` Pure Python SAR engine)**:
   - Download and install SNAP from [ESA SNAP Download](https://step.esa.int/main/download/snap-download/).
   - Default recommended path: `D:\Program Files\esa-snap`.

---

### Linux installation

```bash
# System packages (Ubuntu / Debian)
sudo apt-get update && sudo apt-get install -y gdal-bin libgdal-dev build-essential unzip

# Conda environment (includes all dependencies for Pure Python S1, S2, and Classifier)
mamba env create -f environment.yml
mamba activate aiml_env

# Optional: ESA SNAP for Linux (only required if using --engine snap)
chmod +x esa-snap_sentinel_unix_*.sh
./esa-snap_sentinel_unix_*.sh -q
```

---

## Modular JSON configuration system

Configuration is stored in **modular JSON files** located directly in their respective component directories:

| Config file | Purpose | Location |
| :--- | :--- | :--- |
| **`config_s1.json`** | Sentinel-1 pipeline parameters, SNAP paths, and CDSE credentials | `1_Sentinel-1_preprocessor/config_s1.json` |
| **`config_s2.json`** | Sentinel-2 pipeline parameters, spectral bands, DOYs, and CDSE credentials | `1a_Sentinel-2_preprocessor/config_s2.json` |
| **`config_nisar.json`** | Optional NISAR L-band (`L2 GCOV`) parameters and NASA Earthdata credentials | `1b_NISAR_preprocessor/config_nisar.json` |

### Initializing configuration from templates

```powershell
# Sentinel-1 configuration setup
cp 1_Sentinel-1_preprocessor/config_s1.example.json 1_Sentinel-1_preprocessor/config_s1.json

# Sentinel-2 configuration setup
cp 1a_Sentinel-2_preprocessor/config_s2.example.json 1a_Sentinel-2_preprocessor/config_s2.json
```

Edit `config_s1.json` and `config_s2.json` with your Copernicus CDSE credentials:
```json
{
  "cdse": {
    "username": "your_email@domain.com",
    "password": "your_cdse_password"
  },
  "paths": {
    "working_dir": "D:/AIML_CropMapper_Cloud/workingDirs",
    "aux_dir": "D:/AIML_CropMapper_Cloud/auxiliary_files"
  }
}
```

---

## Ground truth sample specifications (`samples.shp`)

Place your point ground truth dataset at:
`auxiliary_files/shapefiles_samples/{COUNTRY}/samples.shp` (e.g. `NL/samples.shp`, `PL/samples.shp`, `PT/samples.shp`).

* **Geometry type**: Point (`OGRPoint`). Points should be located inside agricultural fields.
* **Required attribute**: **`crop_id`** (Integer): Numerical crop class identifier (e.g., `11` = Winter Wheat, `12` = Maize, `1430` = Rapeseed).
* **Sample partitioning**: The pipeline automatically partitions points into **70% training (`learn.shp`)** and **30% validation (`control.shp`)**.

---

## Detailed step-by-step execution guide (A-to-Z manual)

This section provides an exhaustive, beginner-friendly, end-to-end operational guide for running each phase of the pipeline.

```
========================================================================================================
                                      END-TO-END PIPELINE ARCHITECTURE
========================================================================================================
 [PHASE 1: Sentinel-1 SAR]       [PHASE 2: Sentinel-2 Optical]       [PHASE 2b: NISAR L-band (opt.)]
           |                                  |                                       |
           v                                  v                                       v
  S1 Dual-Pol Stack (VH/VV)        S2 126-Band Timeseries            NISAR GCOV Stack (4*T bands)
  (Float32, 10m, EPSG:3857)        (UInt16, 14-16 DOYs, 9 bands)     (Float32, 10m, EPSG:3857)
           \                                  /                                       /
            \                                /                                       /
             +------------------------------+---------------------------------------+
                                            |  (+ samples.shp, NUTS2, optional LPIS)
                                            v
                      [PHASE 3: Multimodal Machine Learning Classifier]
                      - Stage 1: Multimodal Data Footprint Generation
                      - Stage 2: High-SNR SAR Composites (Seasonal & Summed) & OBIA Segmentation
                      - Stage 3: Parcel-Grouped Stratified Split (70% Train / 30% Test)
                      - Stage 4: Feature Extraction (S1 + S2 [+ NISAR] + Presto 384d/512d)
                      - Stage 5: Model Training (5-MAD + Auto-Calibrated MLP + XGBoost Ensemble)
                      - Stage 6: Two-Pass Seam-Free Vectorized Tile Inference (Bayesian Priors)
                      - Stage 7: Cropland & Data Footprint Masking
                      - Stage 8: Validation Accuracy Assessment & Excel Report (.xlsx)
                                            |
                                            v
                         [PHASE 4: Nationwide Multi-Orbit Merger]
                         - Parcel-level LPIS consensus / confidence-weighted blending
                         - Cropland-masked seam sieve (SLIC/SAM) & leak-free validation
                         - Seamless national crop map & WGS84 ellipsoidal area stats
========================================================================================================
```

---

### Phase 1: Sentinel-1 SAR preprocessing (`run_s1_preprocessor.py`)

#### What happens behind the scenes:
1. **Stage 1 (Radiometric Calibration, Orthorectification & Slice Assembly)**:
   - Supports **two data ingestion pathways**: direct reading from local CreoDIAS storage (`--source creodias` / `--source cog`, with `s3fs` `Errno 5` retries, sibling `IW_GRDH_1S` ↔ `IW_GRDH_1S-COG` fallback, and incomplete-date slice-assembly guards) or automated downloading from the Copernicus Data Space Ecosystem OData API (`--source cdse`).
   - Performs 2D thermal noise removal (TNR), GRD border noise removal (BNR), and radiometric calibration from raw digital numbers (`DN`) to physical linear radar cross-section (`Sigma0`).
   - In **Pure Python mode (`--engine python`, default)**, orthorectifies each slice using exact Range-Doppler foreshortening equations with the **Copernicus 30 m Global DEM**, **embedded `EGM2008` geoid LUT**, and **incidence angle radiometric normalization** ($\theta_{\text{ref}} = 37.5^\circ$) directly onto a locked 10.0 m `EPSG:3857` grid and stitches daily slices into `slice_assembly/{YYYYMMDD}.tif` without requiring ESA SNAP.
2. **Stage 2 (Multi-Temporal Coregistration)**:
   - In **Pure Python mode (`--engine python`)**, aligns all daily orthorectified slices onto the master 10.0 m `EPSG:3857` grid, verifies sub-pixel registration via 2D FFT phase cross-correlation, and writes `wrapped/python_stack_manifest.json`.
   - In **ESA SNAP mode (`--engine snap`)**, runs SNAP `CreateStack` sub-pixel cross-correlation and Range-Doppler terrain correction with the Copernicus 30 m Global DEM (`BILINEAR_INTERPOLATION`).
3. **Stage 3 (Multi-Temporal Despeckling, Stacking & NUTS2 Clipping)**:
   - Applies the vectorized **Multi-Temporal Quegan Speckle Filter** in linear power domain (`--filter_window 7`) with a halo overlap buffer across `2048 x 2048` blocks, suppressing granular radar speckle while eliminating block boundaries and preserving 10 m field edges.
   - Preserves the **full native ~6-day Sentinel-1 radar time series** across all acquired passes (`VV` and `VH` polarizations).
   - Converts backscatter to decibels (`dB = 10 * log10(Sigma0)`), clips to the country NUTS2 administrative boundary in `EPSG:3857` at 10.0 m resolution, and writes the final multi-temporal dual-polarization BigTIFF (`1_input_stacks/`, `COMPRESS=DEFLATE`, `PREDICTOR=3`, `NUM_THREADS=ALL_CPUS`) with 6 pyramid overview layers (`.ovr`). Passing `--cleanup` reclaims intermediate calibrated/slice rasters once the final stack is verified.

#### How to execute (run from `1_Sentinel-1_preprocessor/`):
```bash
# 1. Pure Python full automated run from local CreoDIAS archive (no ESA SNAP required):
python run_s1_preprocessor.py --country PT --source creodias --engine python -s 2024-10-15 -e 2025-09-15 --exclude_winter --stage A --threads 4 --cleanup

# 2. Pure Python full automated run downloading from Copernicus CDSE API:
python run_s1_preprocessor.py --country PT --source cdse --engine python -s 2024-10-15 -e 2025-09-15 --exclude_winter --stage A --threads 4 --cleanup

# 3. Process a single orbit track in Pure Python (e.g. Portugal orbit 52):
python run_s1_preprocessor.py --track PT/orbit_52 --source auto --engine python -s 2024-10-15 -e 2025-09-15 --exclude_winter --stage A --cleanup

# 4. Exclude winter freeze period (December 1 to February 14) for Poland:
python run_s1_preprocessor.py --country PL --source auto --engine python -s 2025-10-15 -e 2026-09-30 --exclude_winter --stage A --cleanup

# 5. Legacy ESA SNAP GPT engine execution:
python run_s1_preprocessor.py --track PT/orbit_52 --source cog --engine snap -s 2024-10-15 -e 2025-09-15 --exclude_winter --stage A

# 6. Interactive wizard mode (guides you step-by-step):
python run_s1_preprocessor.py
```

#### Expected output artifact:
* `workingDirs/{COUNTRY}/orbit_{ORBIT}/1_input_stacks/{COUNTRY}_orbit_{ORBIT}_{DATE_RANGE}_VH_VV.tif`  
  *(Multi-temporal dual-pol Float32 BigTIFF, 10 m, EPSG:3857, with embedded `.ovr` pyramids).*

---

### Phase 2: Sentinel-2 optical preprocessing (`run_s2_preprocessor.py`)

#### What happens behind the scenes:
1. **Stage 1 (Multi-Resolution Granule Retrieval & SCL Cloud Masking)**:
   - Queries Copernicus CDSE API (`--source cdse`) or local CreoDIAS `/eodata` archive (`--source creodias`) for Sentinel-2 L2A BOA surface reflectance tiles intersecting the country territory.
   - Extracts visible bands (`B02`, `B03`, `B04`) from `R10m` at their full **native 10 m spatial resolution** (`10980 x 10980` px) when available, and Red-Edge/NIR/SWIR bands (`B05`, `B06`, `B07`, `B8A`, `B11`, `B12`) + `SCL` from `R20m` (`5490 x 5490` px).
   - Strictly masks out clouds, thin cirrus, cloud shadows, snow, and defective pixels, saving clean GeoTIFFs to `workingDirs/{COUNTRY}/S2/{TILE}_tif/`.
2. **Stage 2 (14–16 DOY Synthetic Time-Series Interpolation & Whittaker Smoothing)**:
   - Evaluates the temporal distribution of cloud-free observations across standardized agricultural reference dates tailored to regional European profiles (Mediterranean DOY 45–280, Transitional France 16 DOYs 55–287, Continental DOY 80–287, Northern DOY 105–300).
   - Computes multi-core linear interpolation between nearest forward and backward clear observations for all 9 bands at their native resolution (`10 m` or `20 m`), dynamically resampling the `SCL` mask with a bounded LRU cache (`<= 24` entries).
   - Applies a vectorized **Whittaker penalized least-squares smoother** (`--enable_whittaker`, `lambda = 15.0`) across the temporal DOY profile, suppressing cloud spikes and shadow artifacts to ensure continuous phenological trajectories.
   - Saves synthetic composite tiles to `workingDirs/{COUNTRY}/S2/{TILE}/_synthetic_s2/day{DOY}_{YEAR}/`.
3. **Stage 3 (SAR Grid Matching, Baseline Harmonization, ZSTD Stacking & Timestamped Naming)**:
   - Reads the Sentinel-1 SAR stack bounding box and spatial resolution as the master geometric reference.
   - Performs sub-pixel resampling (`dX = 0.000 m, dY = 0.000 m`) ensuring 100% pixel-for-pixel alignment between optical reflectances and radar backscatter.
   - Harmonizes Sentinel-2 Processing Baseline `04.00+` (`-1000` BOA offset) and writes metadata tag `BOA_OFFSET_CORRECTED=1`.
   - Compiles all regional DOYs x 9 spectral bands into a unified `UInt16` BigTIFF (126 bands; 144 bands for `FR`) using **high-speed ZSTD level 3 compression (`PREDICTOR=2`)** with 6 pyramid overview layers.
   - Generates standardized per-orbit temporal filenames matching the SAR standard: `{COUNTRY}_orbit_{ORBIT}_{END_DATE}_{START_DATE}_S2_timeseries.tif` (with instant backward-compatible alias `{COUNTRY}_orbit_{ORBIT}_S2_timeseries.tif`).

#### How to execute (run from `1a_Sentinel-2_preprocessor/`):
```bash
# Recommended: Full automated run for Portugal from local CreoDIAS archive with Whittaker smoother:
python run_s2_preprocessor.py --country PT --source creodias -s 2024-10-15 -e 2025-09-15 --enable_whittaker --whittaker_lambda 15.0 --stage A --threads 8

# Full automated run downloading from Copernicus CDSE API:
python run_s2_preprocessor.py --country PT --source cdse -s 2024-10-15 -e 2025-09-15 --enable_whittaker --whittaker_lambda 15.0 --stage A --threads 8

# Process a single orbit track (hybrid auto source):
python run_s2_preprocessor.py --track PT/orbit_52 --source auto -s 2024-10-15 -e 2025-09-15 --enable_whittaker --whittaker_lambda 15.0 --stage A --threads 8

# Interactive wizard mode (guides you step-by-step):
python run_s2_preprocessor.py
```

#### Expected output artifact:
* `workingDirs/{COUNTRY}/orbit_{ORBIT}/1_input_stacks/{COUNTRY}_orbit_{ORBIT}_{END_DATE}_{START_DATE}_S2_timeseries.tif`  
  *(`UInt16` 126-band [144-band for `FR`] ZSTD-compressed optical BigTIFF with `BOA_OFFSET_CORRECTED=1`, 10 m, `EPSG:3857`, matched 1:1 with SAR grid; alias `{COUNTRY}_orbit_{ORBIT}_S2_timeseries.tif`).*

---

### Phase 2b: NISAR L-band SAR preprocessing (`run_nisar_preprocessor.py`, optional)

#### What happens behind the scenes:
1. **Stage 1 (Hybrid Granule Discovery, HDF5 Extraction & Radiometric Calibration)**:
   - Discovers NISAR `L2 GCOV` (`.h5`) granules via **hybrid `--source auto`** (date-scoped direct read from CreoDIAS `/eodata/NISAR` using `*_LATLON.kml` footprints with `locking=False`, plus automatic per-granule NASA ASF DAAC fallback on missing dates or `s3fs` `Errno 5` errors), or exclusively from `--source asf` / `--source local`.
   - Applies **`±(cycle_days - 1)` cycle-boundary search padding** so adjacent passes at repeat-cycle boundaries do not create missing diagonal wedges, and supports **`--exclude_winter`** (Dec 1 – Feb 14).
   - Extracts `HHHH_gamma0`, `HVHV_gamma0` (in dB), L-band Radar Vegetation Index (`RVI_L = 4 * HV / (HH + HV)`), and **linear power ratio `ratio_HH_HV = HH / HV`** (clipped to `[0.0, 50.0]`).
   - Suppresses swath-edge roll-off and internal NoData pinholes using cross-track border erosion, Euclidean Distance Transform (EDT) imputation, and 2D adaptive monotonic range-edge de-tapering.
2. **Stage 2 (12-Day Cycle Mosaicking & `EPSG:3857` 10.0 m Grid Alignment)**:
   - Enforces a **`98.5%` minimum AOI coverage gate** per cycle, along-track slit healing, cross-seam radiometric harmonization, and C1-continuous distance-squared feathering across adjacent frames.
   - Warps and clips each 12-day cycle mosaic to match the exact `EPSG:3857` (`10.0 m`) bounding box and pixel dimensions of the `Sentinel-1` / `Sentinel-2` reference stack.
3. **Stage 3 (Multi-Temporal L-Band BigTIFF Stacking, Pyramids & Verified Cleanup)**:
   - Compiles all 12-day cycle mosaics into a single multi-temporal `DEFLATE`-compressed BigTIFF (`4 * T` bands) with `[2, 4, 8, 16, 32, 64]` external pyramid overviews.
   - Performs GDAL-verified stack integrity checks before deleting temporary `nisar_cycle_mosaics/` and `temp_nisar_extracted/` directories when `--cleanup` is enabled (disable with `--no_cleanup`).

#### How to execute (run from `1b_NISAR_preprocessor/`):
```bash
# 1. Full automated hybrid run for a single orbit track (aligned 1:1 with S1/S2 stack, winter exclusion & cleanup):
python run_nisar_preprocessor.py --track PT/orbit_52 --source auto -s 2025-10-01 -e 2026-09-30 --exclude_winter --cleanup --stage A --threads 4

# 2. Full automated run across all orbits for a country from NASA ASF DAAC:
python run_nisar_preprocessor.py --country PT --source asf -s 2025-10-01 -e 2026-09-30 --exclude_winter --stage A --threads 4

# 3. Interactive wizard mode (guides you step-by-step):
python run_nisar_preprocessor.py
```

#### Expected output artifact:
* `workingDirs/{COUNTRY}/orbit_{ORBIT}/1_input_stacks/{COUNTRY}_orbit_{ORBIT}_{END_DATE}_{START_DATE}_NISAR_GCOV_L_timeseries.tif`  
  *(Multi-temporal 4-channel-per-cycle L-band Float32 BigTIFF, 10.0 m, EPSG:3857, with `.ovr` pyramids and aliases `*_NISAR_GCOV.tif` and `*_NISAR_timeseries.tif`).*

---

### Phase 3: Multimodal machine learning classifier (`run_classifier.py`)

#### What happens in each classification stage (stages 1 to 8):

| Stage | Name | Action & scientific description | Generated output file |
| :--- | :--- | :--- | :--- |
| **1** | **Multimodal Data Footprint** | Computes binary spatial intersection of valid S1, S2, and NUTS2 regional boundaries (1 = valid, 0 = NoData). | `0_segmentation/*_data_footprint.tif` |
| **2** | **High-SNR SAR Composites & OBIA** | Generates high-SNR SAR composite (**seasonal April–August composite** `*_sar_seasonal_composite.tif` or **full-season summed composite** `*_summed_composite.tif`) to suppress speckle. Delineates agricultural parcels using SLIC superpixels (with 64px halo buffer & Union-Find seam stitching), Meta AI SAM, or official LPIS cadastre. | `0_segmentation/*_sar_seasonal_composite.tif`<br>`0_segmentation/*_summed_composite.tif`<br>`0_segmentation/*_segmentation_{MODE}.tif` |
| **3** | **Parcel-Grouped Stratified Sample Split** | Spatially intersects `samples.shp` with segment parcels (`seg_id`). Partitions points grouped by parcel into **70% training (`*_learn_{MODE}.shp`)** and **30% independent validation (`*_control_{MODE}.shp`)** so points inside the same field never split across train/validation. | `1_samples_and_features/*_learn_{MODE}.shp`<br>`1_samples_and_features/*_control_{MODE}.shp` |
| **4** | **Multimodal Feature Extraction** | Extracts linear-power S1 SAR temporal backscatter statistics, regional S2 optical reflectances (`B02`–`B12`), physical Red-Edge and SAR indices (**RVI, CR, Delta_VH, NDVI, NDRE1 [B06/B05], NDRE2 [B07/B05], NDWI, CV/Std texture**), optional **NISAR L-band features (`HHHH`, `HVHV`, `RVI_L`, `CR_L`, `Delta_HV_L`)**, and **384d (or 512d with NISAR) Joint, S1, S2, and NISAR Presto token embeddings** using chronological monthly aggregation (`_aggregate_monthly_for_presto`) and heterogeneous-mask batch grouping (`_encode_safe`), with automatic `S1 + S2` fallback when NISAR is absent. | `1_samples_and_features/*_mlpxgb_presto_learn_features_{MODE}.csv` |
| **5** | **Model Training & Outlier Filtering** | Applies per-class **5-MAD multivariate outlier pruning** (capped at 5% per class), runs `SimpleImputer` prior to `RobustScaler`, and fits class-weighted PyTorch Deep MLP (`BatchNorm1d`, `Dropout`, Cosine Annealing) and XGBoost GBDT (350 trees, histogram split) combined via **auto-calibrated probability fusion (`--mlp_weight auto`)** optimizing blend weight and branch temperatures `(w, T_MLP, T_XGB)` on an internal validation split. | `2_models/*_mlpxgb_presto_model_{MODE}.pkl` |
| **6** | **Two-Pass Seam-Free Vectorized Tile Inference** | **Pass 1** streams `2048 x 2048` blocks to accumulate complete pixel statistics for every parcel (including parcels straddling tile boundaries). **Pass 2** runs batched GPU Presto (`_encode_safe`) and PyTorch MLP / XGBoost inference, applies dynamic Bayesian prior calibration, and writes classification, confidence, Shannon entropy uncertainty, and prediction margin maps via O(1) LUT reconstruction. | `3_maps/*_classified_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_confidence_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_entropy_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_margin_mlpxgb_presto_{MODE}.tif` |
| **7** | **Cropland Masking & Pyramid Overviews** | Applies high-resolution agricultural mask (`AgriMasks/{COUNTRY}/`), clips to the multimodal footprint, and builds multi-scale pyramid overviews (`[2, 4, 8, 16, 32, 64]`). | `3_maps/*_classified_masked_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_confidence_masked_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_entropy_masked_mlpxgb_presto_{MODE}.tif`<br>`3_maps/*_margin_masked_mlpxgb_presto_{MODE}.tif` |
| **8** | **Memory-Safe Accuracy Assessment** | Evaluates predictions against the independent 30% control dataset using O(1) point reads (`ReadAsArray(px, py, 1, 1)`). Computes full confusion matrix, Overall Accuracy (OA), Cohen's Kappa, User's Accuracy (Precision), Producer's Accuracy (Recall), F1-scores, and exact WGS84 ellipsoidal crop areas. | `4_reports/report_*_mlpxgb_presto_{MODE}.xlsx` |

#### How to execute (run from `2_classifier/`):
```bash
# Recommended SOTA: Multimodal Deep MLP + XGBoost + Presto with SLIC superpixels (auto-calibrated fusion):
python run_classifier.py --country PT --classifier mlpxgb_presto --seg_mode slic --overwrite --stage A

# Run single orbit track:
python run_classifier.py --track PT/orbit_52 --classifier mlpxgb_presto --seg_mode slic --overwrite --stage A

# Run specific single stages (e.g. Stage 4 feature extraction or Stage 6 inference):
python run_classifier.py --track PT/orbit_52 --stage 4
python run_classifier.py --track PT/orbit_52 --stage 6

# Run with official cadastral LPIS parcel vectors:
python run_classifier.py --track PT/orbit_52 --classifier mlpxgb_presto --seg_mode lpis --lpis_vector ../auxiliary_files/raster_files/AgriMasks/PT/parcels.gpkg --stage A

# Run with Meta AI SAM vision foundation model segmentation:
python run_classifier.py --track PT/orbit_52 --classifier mlpxgb_presto --seg_mode sam --stage A

# Interactive setup wizard (guides you step-by-step):
python run_classifier.py
```

---

### Phase 4: Nationwide multi-orbit merge (`run_merge.py`)

#### What happens behind the scenes:
1. Discovers all processed single-orbit classification maps and confidence rasters for the target country.
2. Identifies overlapping swath zones between adjacent satellite orbits and computes a **cross-track swath-edge cosine feathering mask (~2.5 km taper)** to smoothly down-weight outer orbit margins.
3. In overlapping zones:
   - In **`--seg_mode lpis`**, applies **parcel-level LPIS consensus** so every cadastral parcel receives a single consistent crop class across orbit overlap seams (pixel-wise sieve filtering is skipped in LPIS mode).
   - In **`slic`/`sam` modes**, applies **confidence-weighted blending**: the classification from the orbit with higher feathered prediction confidence is selected, while saving the nationwide blended confidence raster (`{COUNTRY}_national_confidence{suffix}.tif`).
4. For non-LPIS modes, applies a **cropland-mask-protected morphological seam sieve filter** (removing 1–3 pixel `< 0.04 ha` seam slivers strictly inside valid agricultural parcels while preserving small `< 0.5 ha` fields and never altering the `0` non-agricultural background).
5. Runs a **strict leak-free cross-orbit validation filter** (dropping validation points overlapping any orbit's training set within `15 m` or sharing a parcel ID) and aggregates confusion matrices and **exact WGS84 ellipsoidal pixel area** crop hectarage from all orbits into a consolidated national statistical performance report.

#### How to execute (run from `2_classifier/`):
```bash
# Merge SLIC superpixel classification maps across all orbits for Portugal (with SOTA ensemble):
python run_merge.py --country PT --classifier mlpxgb_presto --seg_mode slic

# Merge LPIS cadastral classification maps across all orbits for the Netherlands:
python run_merge.py --country NL --classifier mlpxgb_presto --seg_mode lpis

# Merge Meta AI SAM classifications using confidence blending:
python run_merge.py --country PT --classifier mlpxgb_presto --seg_mode sam --method confidence
```

#### Expected output artifacts:
* `workingDirs/{COUNTRY}/national_products/{COUNTRY}_national_crop_map{suffix}.tif`
* `workingDirs/{COUNTRY}/national_products/{COUNTRY}_national_confidence{suffix}.tif`
* `workingDirs/{COUNTRY}/national_products/{COUNTRY}_final_metrics{suffix}.xlsx`

---

### Phase 5: How to visualize and validate maps in QGIS & ArcGIS Pro

#### 1. Loading and styling the crop map in QGIS:
1. Open **QGIS** and click **Layer -> Add Layer -> Add Raster Layer...**
2. Select `workingDirs/{COUNTRY}/national_products/{COUNTRY}_national_crop_map_mlpxgb_presto_slic.tif` (or per-orbit `*_classified_masked_slic.tif`).
3. Right-click the loaded layer in the Layers panel -> **Properties** -> select **Symbology** tab.
4. Set **Render type** to **Paletted / Unique values**.
5. Click **Classify** at the bottom:
   - Each numerical `crop_id` (e.g. `11` = Winter Wheat, `12` = Maize, `1430` = Rapeseed) will receive a unique color.
6. Click **OK** to render the interactive crop classification map.

#### 2. Inspecting classification confidence:
1. Add `*_confidence_masked_slic.tif` (or `{COUNTRY}_national_confidence_mlpxgb_presto_slic.tif`) as a raster layer in QGIS.
2. In **Properties -> Symbology**, set **Render type** to **Singleband pseudocolor**.
3. Choose a color ramp (e.g. `Viridis` or `RdYlGn`), with minimum value `0.0` (red / low confidence) to maximum value `1.0` (green / high confidence).
4. Overlay with transparency over the classified map to inspect model certainty across field interiors and boundaries.

#### 3. Analyzing the Excel accuracy report:
1. Open `report_{COUNTRY}_{ORBIT}_metrics_slic.xlsx` or national `*_final_metrics_*.xlsx` in Microsoft Excel or LibreOffice Calc.
2. Inspect the **Summary Sheet**:
   - **Overall Accuracy (OA)**: Percentage of correct crop identifications (target > 85% to 90%).
   - **Cohen's Kappa**: Chance-corrected statistical agreement metric.
3. Inspect the **Confusion Matrix Sheet**:
   - Rows represent ground truth; columns represent model predictions.
   - Off-diagonal values reveal specific confusion pairs (e.g., Winter Wheat vs Winter Barley).
4. Inspect **Per-Class Metrics**:
   - **User's Accuracy (Precision)**: Reliability of predicted crop pixels.
   - **Producer's Accuracy (Recall)**: Completeness of ground truth detection.
   - **F1-Score**: Harmonic mean of Precision and Recall.

---

## Cloud-native geospatial engineering & memory architecture

To process nationwide multi-temporal satellite rasters exceeding 100 GB per orbit on standard institutional workstations and cloud nodes, the pipeline incorporates advanced high-performance computing (HPC) patterns:

```
+----------------------------------------------------------------------------------------------------+
|                               CLOUD-NATIVE HIGH-PERFORMANCE COMPUTING STACK                        |
+----------------------------------------------------------------------------------------------------+
|  [Layer 1: Block-Level I/O]    --> 2048x2048 contiguous C-order block reading (99.83% syscall cut)|
|  [Layer 2: Fast Reduction]     --> Vectorized np.bincount zonal aggregation in compiled C/NumPy    |
|  [Layer 3: Batched Inference]  --> Presto Transformer + PyTorch MLP GPU/CPU vector evaluation      |
|  [Layer 4: O(1) LUT Indexing]  --> Direct array index raster reconstruction (2 ms per tile)        |
|  [Layer 5: Thread Isolation]   --> OMP/MKL thread pinning preventing kernel context thrashing      |
+----------------------------------------------------------------------------------------------------+
```

### 1. Vectorized block I/O vs random access
* **Legacy GIS approaches**: Iterate through polygon geometries or sample points one-by-one, issuing millions of micro-seek system calls (`read()` / `fseek()`) to the filesystem, causing severe disk thrashing on network/HDD storage.
* **v3.0 Architecture**: Divides the raster into regular 2048 x 2048 processing blocks. All 170+ radar and optical bands are read sequentially in a single contiguous memory operation, eliminating 99.83% of filesystem I/O system calls.

### 2. O(1) array indexing lookup table (LUT) reconstruction
* Rather than performing spatial raster masking for every individual polygon, predictions and confidence values for all segment objects in a tile are stored in a 1D lookup array:
  `Raster_classified = LUT_pred[Segment_tile]`
* **Performance**: Reconstructs a 2048 x 2048 classified tile in **~2 ms**, compared to 2.5 to 4 minutes in legacy dictionary iteration.

### 3. OpenMP & BLAS multi-threading isolation
When running Python `multiprocessing` or `concurrent.futures.ProcessPoolExecutor`, internal scientific libraries (OpenMP, Intel MKL, OpenBLAS) default to spawning multiple threads per process. On a 16-core CPU running 8 worker processes, this spawns 8 x 16 = 128 threads, causing severe CPU cache thrashing and kernel lock contention.

The pipeline strictly isolates worker environments:
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
```
Ensuring 100% linear multi-core scaling without thread over-subscription.

---

## High-performance vectorized inference architecture

In version 3.0, Stage 6 (`stage_6_classify_vector`) has been re-architected with **vectorized block-level I/O and O(1) lookup table (LUT) raster reconstruction**:

| Metric / feature | Legacy approach | Vectorized v3.0 architecture | Improvement |
| :--- | :---: | :---: | :---: |
| **Disk I/O requests per orbit** | > 50 000 000 random reads | **~85 000 sequential block reads** | 🟢 **99.83% I/O reduction** |
| **Zonal statistics aggregation** | Python per-object looping | Vectorized `np.bincount` in NumPy/C | 🟢 **> 1000x faster** |
| **Tile raster reconstruction** | Iterative dictionary mask assignment | Direct array indexing `lut_pred[sub_seg]` | 🟢 **2 ms per tile** |
| **Average time per tile (2048 x 2048 px)** | 2.5 to 4.0 minutes | **4 to 7 seconds** | 🚀 **~35x speedup** |
| **Total Stage 6 runtime (full country orbit)** | **24 to 48 hours** | **30 to 50 minutes** | ⚡ **~40x to 60x faster** |

### Two-pass seam-free tile inference
To eliminate tile-boundary splits and safely handle variable swath-edge masks across massive multimodal satellite BigTIFFs, Stage 6 runs in two structured passes:
1. **Pass 1 (full-parcel accumulation)**: Streams contiguous `2048 x 2048` blocks sequentially from disk, accumulating complete vectorized `np.bincount` pixel statistics for every parcel—including parcels that straddle tile boundaries—before inference begins.
2. **Pass 2 (batched GPU inference & O(1) LUT reconstruction)**: Executes batched GPU Presto embedding extraction (with `_encode_safe` grouping heterogeneous masked-token counts along swath edges) and PyTorch Deep MLP / XGBoost inference, applies dynamic Bayesian prior calibration, and writes tile predictions back via direct array indexing (`lut_pred[sub_seg]`).

---

## Directory and file lineage structure

```text
AIML_CropMapper_Cloud/
├── common/                              # Shared cross-toolbox helpers
│   └── europe_config.py                 # Canonical orbits, regional DOYs & WGS84 ellipsoidal area
├── 1_Sentinel-1_preprocessor/           # Sentinel-1 SAR pipeline
│   ├── run_s1_preprocessor.py           # Unified S1 CLI & interactive wizard
│   ├── config_s1.json                   # Active S1 config (CDSE credentials, SNAP paths)
│   ├── config_s1.example.json           # Template S1 config
│   ├── modules/                         # Core S1 processing modules
│   │   ├── s1_python_processor.py       # Pure Python SAR engine (no ESA SNAP required)
│   │   ├── geoid_egm2008.py             # Embedded EGM2008 geoid undulation LUT
│   │   ├── s1_calibration_cog.py        # CreoDIAS local COG calibration & fallback
│   │   ├── s1_calibration_creodias.py   # CreoDIAS local SAFE calibration & fallback
│   │   ├── s1_calibration_cdse.py       # CDSE API GRDH calibration
│   │   ├── s1_coregistration.py         # Multi-temporal coregistration (Python & SNAP)
│   │   └── s1_stack_clip.py             # Quegan despeckling, stacking & NUTS2 clipping
│   └── Archive_scripts/                 # Frozen historical archive (read-only)
├── 1a_Sentinel-2_preprocessor/          # Sentinel-2 optical pipeline
│   ├── run_s2_preprocessor.py           # Unified S2 CLI & interactive wizard
│   ├── config_s2.json                   # Active S2 config (CDSE credentials, DOYs, bands)
│   ├── config_s2.example.json           # Template S2 config
│   ├── modules/                         # Core S2 processing modules
│   │   ├── s2_extract_creodias.py       # CreoDIAS local tile extraction & SCL masking
│   │   ├── s2_download_cdse.py          # CDSE API granule download & SCL masking
│   │   ├── s2_time_series.py            # 14-DOY synthetic time-series interpolation
│   │   ├── s2_mosaic_stack.py           # S1 grid matching & 126-band BigTIFF stacking
│   │   └── s2_pipeline.py               # Pipeline orchestrator
│   └── Archive_scripts/                 # Frozen historical archive (read-only)
├── 1b_NISAR_preprocessor/               # Optional NISAR L-band SAR (L2 GCOV) pipeline
│   ├── run_nisar_preprocessor.py        # Unified NISAR CLI & interactive wizard
│   ├── config_nisar.json                # Active NISAR config (ASF DAAC credentials, paths)
│   ├── config_nisar.example.json        # Template NISAR config
│   └── modules/                         # Core NISAR L-band processing modules
│       ├── nisar_asf_search.py          # ASF DAAC / local HDF5 discovery & S1 grid lock
│       ├── nisar_extract_gcov.py        # HDF5 L2 GCOV extraction, EDT fill & de-tapering
│       ├── nisar_mosaic_stack.py        # C1 feathering, EPSG:3857 warp & BigTIFF stacker
│       └── nisar_pipeline.py            # 3-stage NISAR pipeline coordinator
├── 2_classifier/                        # Multimodal machine learning suite
│   ├── run_classifier.py                # Unified classifier CLI & interactive wizard
│   ├── run_merge.py                     # Multi-orbit national mosaic & merger
│   ├── modules/                         # Core classification engines
│   │   ├── classifier_mlpxgb_presto.py  # S1+S2(+NISAR) Presto + PyTorch MLP + XGBoost SOTA
│   │   ├── multi_orbit_merger.py        # Nationwide multi-orbit confidence merger
│   │   └── presto_model.py              # NASA Harvest Presto foundation architecture
│   └── Archive_scripts/                 # Frozen historical archive (read-only)
├── tools/                               # Standalone preparation utilities
│   ├── 1_download_nuts_boundaries.py    # GISCO NUTS boundaries downloader
│   ├── 2_prepare_classification_samples.py # Ground truth sample & priors generator
│   └── 3_build_raster_overviews.py      # Universal GDAL pyramid overviews generator
├── auxiliary_files/                     # Auxiliary data
│   ├── raster_files/AgriMasks/{COUNTRY}/# High-resolution agricultural masks & LPIS
│   ├── shapefiles_nuts/                 # Downloaded GISCO NUTS boundaries
│   ├── shapefiles_samples/{COUNTRY}/    # Ground truth samples (samples.shp) & priors.json
│   ├── Presto_models/                   # Pre-trained Presto foundation model weights
│   └── SAM_models/                      # Meta AI Segment Anything Model weights
├── workingDirs/                         # Unified sequential output working directory
│   └── {COUNTRY}/
│       ├── national_products/           # [Phase 4] Seamless national crop map & metrics (.xlsx)
│       └── orbit_{ORBIT}/
│           ├── 1_input_stacks/          # Multimodal S1, S2 & optional NISAR BigTIFF stacks
│           ├── 2_classification/        # Full lineage classification products
│           │   ├── 0_segmentation/      # Data footprint & OBIA segments (SLIC, SAM, LPIS)
│           │   ├── 1_samples_and_features/ # Train/test shapefiles & extracted feature vectors (CSV)
│           │   ├── 2_models/            # Serialized trained model weights (.pkl)
│           │   ├── 3_maps/              # Classified GeoTIFFs & confidence maps
│           │   └── 4_reports/           # Validation accuracy reports & confusion matrices (.xlsx)
│           └── _temp_processing/        # Isolated transient buffer (slices, tiles, DOY mosaics)
├── assets/                              # Showcase figures (hero maps & parcel zoom)
│   ├── europe_crop_maps_hero.png        # 4-country 10 m crop type map mosaic
│   └── parcel_zoom_lpis_vs_slic.png     # Native 10 m LPIS vs SLIC parcel comparison
├── examples/                            # Self-contained quickstart demos
│   └── run_quickstart_demo.py           # Offline 60 s synthetic S1+S2(+NISAR) demo
├── paper/                               # JOSS software paper manuscript
│   ├── paper.md                         # Submission-ready manuscript
│   └── paper.bib                        # Verified BibTeX references
├── tests/                               # Automated unit & regression test suite
├── environment.yml                      # Conda / Mamba environment definition
└── README.md                            # Complete technical documentation
```

### Complete artifacts & output file lineage catalog

The table below catalogs every intermediate and final output artifact generated across all pipeline stages:

| Stage / phase | Directory path | File name pattern | Data type / bands | Purpose & scientific description |
| :--- | :--- | :--- | :---: | :--- |
| **S1 Stage 1** | `_temp_processing/1_calibrated/` | `S1*_Sigma0_{POL}.tif` | `Float32`, 1 band | Single-slice radiometric Sigma0 radar backscatter. |
| **S1 Stage 2** | `_temp_processing/2_wrapped_stack/`| `wrapped_stack.dim / .data` | ENVI/BEAM, 2N b. | Multi-temporal coregistered SAR stack across all dates. |
| **S1 Stage 3** | `1_input_stacks/` | `{COUNTRY}_orbit_{ORBIT}_*_VH_VV.tif` | `Float32`, 2N b. | **Final C-Band SAR BigTIFF**: Full native S1 time series, 10m, EPSG:3857 with `.ovr`. |
| **S2 Stage 1** | `_temp_processing/{TILE}_tif/` | `*_{BAND}.tif` | `UInt16`, 1 band | Masked surface reflectance (`R10m` for `B02–B04`, `R20m` for `B05–B12` & `SCL`). |
| **S2 Stage 2** | `_temp_processing/{TILE}/_synthetic_s2/` | `day{DOY}_{YEAR}/{BAND}.tif` | `UInt16`, 1 band | 14-DOY synthetic cloud-free interpolated & Whittaker-smoothed spectral bands. |
| **S2 Stage 3** | `1_input_stacks/` | `{COUNTRY}_orbit_{ORBIT}_{END_DATE}_{START_DATE}_S2_timeseries.tif` | `UInt16`, 126 b. (144 for `FR`) | **Final optical BigTIFF**: 14–16 DOYs x 9 bands, `BOA_OFFSET_CORRECTED=1`, 10 m grid matched 1:1 to S1 (alias `{COUNTRY}_orbit_{ORBIT}_S2_timeseries.tif`). |
| **NISAR 1–3** *(opt.)* | `1_input_stacks/` | `{COUNTRY}_orbit_{ORBIT}_*_NISAR_GCOV_L_timeseries.tif` | `Float32`, 4K b. | **Optional L-band SAR BigTIFF**: `HHHH`, `HVHV`, `RVI_L`, linear `ratio_HH_HV` (`[0, 50]`), matched 1:1 to S1/S2. |
| **Classif. 1** | `2_classification/0_segmentation/`| `{COUNTRY}_{ORBIT}_data_footprint.tif` | `Byte`, 1 band | **Binary Valid Footprint**: Spatial intersection of valid S1, S2, and NUTS2. |
| **Classif. 2** | `2_classification/0_segmentation/`| `{COUNTRY}_{ORBIT}_sar_seasonal_composite.tif` | `Float32`, 1 band | **Primary Seasonal SAR Composite**: April–August multi-temporal speckle-reduced backscatter. |
| **Classif. 2** | `2_classification/0_segmentation/`| `{COUNTRY}_{ORBIT}_summed_composite.tif` | `Float32`, 1 band | **Summed Composite**: Multi-temporal sum across all SAR bands (high-SNR fallback). |
| **Classif. 2** | `2_classification/0_segmentation/`| `{COUNTRY}_{ORBIT}_segmentation_{MODE}.tif` | `UInt32`, 1 band | **OBIA Segment Objects**: Integer raster with unique parcel identifiers. |
| **Classif. 3** | `2_classification/1_samples_and_features/` | `{COUNTRY}_{ORBIT}_learn_{MODE}.shp` | Vector Points | Parcel-grouped stratified 70% training points with spatial attributes. |
| **Classif. 3** | `2_classification/1_samples_and_features/` | `{COUNTRY}_{ORBIT}_control_{MODE}.shp` | Vector Points | Parcel-grouped stratified 30% independent validation points. |
| **Classif. 4** | `2_classification/1_samples_and_features/` | `{COUNTRY}_{ORBIT}_mlpxgb_presto_learn_features_{MODE}.csv` | Tabular CSV | Extracted S1 statistics, S2 reflectances, physical indices, optional NISAR L-band stats, and Presto tokens with monthly aggregation (~560+ / ~707+ feats). |
| **Classif. 5** | `2_classification/2_models/` | `{COUNTRY}_{ORBIT}_mlpxgb_presto_model_{MODE}.pkl` | Pickle checkpoint | 5-MAD-cleaned, imputed, scaled PyTorch Deep MLP + XGBoost GBDT ensemble with auto-calibrated `(w, T_MLP, T_XGB)` weights. |
| **Classif. 6** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_classified_mlpxgb_presto_{MODE}.tif` | `UInt16`, 1 band | Raw pixel crop classification raster (pixel value = numeric `crop_id`). |
| **Classif. 6** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_confidence_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | Softmax ensemble probability confidence map (`0.0` to `1.0`). |
| **Classif. 6** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_entropy_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | Normalized Shannon entropy spatial uncertainty map (`0.0` = certain, `1.0` = high confusion). |
| **Classif. 6** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_margin_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | Prediction margin map (`P_first - P_second`, margin between top-2 crop candidates). |
| **Classif. 7** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_classified_masked_mlpxgb_presto_{MODE}.tif` | `UInt16`, 1 band | **Final Track Crop Map**: Cropland-masked & footprint-clipped GeoTIFF with sieve filter. |
| **Classif. 7** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_confidence_masked_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | **Final Track Confidence Map**: Cropland-masked confidence GeoTIFF. |
| **Classif. 7** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_entropy_masked_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | **Final Track Entropy Map**: Cropland-masked spatial entropy uncertainty GeoTIFF. |
| **Classif. 7** | `2_classification/3_maps/` | `{COUNTRY}_{ORBIT}_margin_masked_mlpxgb_presto_{MODE}.tif` | `Float32`, 1 band | **Final Track Margin Map**: Cropland-masked prediction margin GeoTIFF. |
| **Classif. 8** | `2_classification/4_reports/` | `report_{COUNTRY}_{ORBIT}_mlpxgb_presto_{MODE}.xlsx` | Styled Excel | Detailed validation report: overall accuracy, Cohen's Kappa, confusion matrix, F1-scores, and exact WGS84 ellipsoidal area statistics. |
| **Merge 4** | `national_products/` | `{COUNTRY}_national_crop_map{suffix}.tif` | `Int32`, 1 band | **Seamless national crop map**: parcel-level LPIS consensus or swath-feathered confidence-blended multi-orbit BigTIFF. |
| **Merge 4** | `national_products/` | `{COUNTRY}_national_confidence{suffix}.tif` | `Float32`, 1 band | **National confidence map**: nationwide posterior probability confidence GeoTIFF (`0.0` to `1.0`). |
| **Merge 4** | `national_products/` | `{COUNTRY}_final_metrics{suffix}.xlsx` | Styled Excel | Leak-free cross-orbit national validation report with exact WGS84 ellipsoidal area statistics. |

---

## Troubleshooting and FAQ

### 1. OpenMP / MKL concurrency conflict
If you encounter `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized`, set:
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
$env:OMP_NUM_THREADS="4"
```

### 2. GDAL OpenJPEG plugin missing
If GDAL fails to open Sentinel-2 `.jp2` files with `ERROR 4: plugin gdal_JP2OpenJPEG.dll is not available`:
```powershell
conda install -y -c conda-forge libgdal-jp2openjpeg=3.10.3
```

### 3. SNAP out of memory (OOM)
Edit `gpt.vmoptions` in your SNAP installation `bin/` directory:
```text
-Xmx16G
```

### 4. High disk I/O latency when opening large BigTIFF rasters
Run the pyramid overviews utility on your output rasters to enable smooth zooming:
```powershell
python tools/3_build_raster_overviews.py -i workingDirs/NL/orbit_37/1_input_stacks/NL_orbit_37_S2_timeseries.tif
```

---

## Third-party software, foundation models, and data licenses

This project builds upon, integrates, and acknowledges key open-source libraries, pretrained foundation models, scientific processing engines, and public Earth observation datasets. All components are used in full compliance with their respective open licenses:

### AI foundation models and deep learning
* **NASA Harvest Presto Geospatial Foundation Model** ([MIT License](https://github.com/nasaharvest/presto/blob/main/LICENSE)): Multi-temporal transformer embeddings across Sentinel-1 SAR and Sentinel-2 optical time series ([Tseng et al., 2023](https://doi.org/10.48550/arXiv.2304.14065)).
* **Meta AI Segment Anything Model (SAM) & GeoSAM** ([Apache 2.0 License](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE)): Zero-shot deep vision segmentation foundation model for agricultural field and parcel boundary delineation ([Kirillov et al., 2023](https://doi.org/10.48550/arXiv.2304.02643)).
* **PyTorch & Torchvision** ([BSD 3-Clause License](https://github.com/pytorch/pytorch/blob/main/LICENSE)): Deep learning tensor computation framework powering the Deep MLP classifier and transformer model inference ([Paszke et al., 2019](https://pytorch.org)).
* **XGBoost (Extreme Gradient Boosting)** ([Apache 2.0 License](https://github.com/dmlc/xgboost/blob/master/LICENSE)): High-performance gradient boosted decision trees for tabular multimodal feature classification ([Chen & Guestrin, 2016](https://doi.org/10.1145/2939672.2939785)).

### Geospatial, scientific, and image processing libraries
* **GDAL / OGR / OSR** ([MIT / X11-style License](https://gdal.org/license.html)): High-throughput geospatial raster/vector I/O, BigTIFF handling, warping, and pyramid overviews.
* **scikit-learn** ([BSD 3-Clause License](https://scikit-learn.org/stable/about.html#citing-scikit-learn)): Robust feature scaling, stratified sampling, and classification evaluation metrics ([Pedregosa et al., 2011](https://scikit-learn.org)).
* **scikit-image** ([BSD 3-Clause License](https://scikit-image.org/docs/stable/license.html)): SLIC edge-constrained superpixel segmentation and image morphology ([van der Walt et al., 2014](https://doi.org/10.7717/peerj.453)).
* **SciPy** ([BSD 3-Clause License](https://scipy.org/license/)): Distance transforms, morphological filters, and spatial connected component analysis ([Virtanen et al., 2020](https://doi.org/10.1038/s41592-019-0686-2)).
* **NumPy** ([BSD 3-Clause License](https://numpy.org/license/)): Vectorized multi-dimensional array operations and time-series reductions ([Harris et al., 2020](https://doi.org/10.1038/s41586-020-2649-2)).
* **pandas** ([BSD 3-Clause License](https://pandas.pydata.org/pandas-docs/stable/getting_started/overview.html#license)): Tabular data structures and sample attribute manipulation.
* **GeoPandas & Shapely** ([BSD 3-Clause License](https://geopandas.org/en/stable/about.html)): Spatial vector analysis, NUTS administrative subsetting, and polygon geometry operations.
* **Rasterio & RioXarray** ([BSD 3-Clause / Apache 2.0](https://rasterio.readthedocs.io)): Windowed raster streaming and coordinate reference system transformations.
* **openpyxl** ([MIT License](https://openpyxl.readthedocs.io)): Generation of multi-tab Microsoft Excel (`.xlsx`) validation reports.
* **joblib** ([BSD 3-Clause License](https://joblib.readthedocs.io)): High-efficiency machine learning model serialization.

### External software and processing engines
* **ESA SNAP (Sentinel Application Platform) & Graph Processing Tool (GPT)** ([GPLv3 / ESA SNAP License](https://step.esa.int/main/toolboxes/snap/)): Sentinel-1 SAR radiometric calibration, orbit application, thermal noise removal, and Range-Doppler terrain correction. *(Invoked as an external command-line tool; not bundled with this repository)*.

### Satellite data, boundaries, and cadastral reference layers
* **Copernicus Sentinel-1 SAR & Sentinel-2 Optical Data** ([Copernicus Open Access Data Policy](https://dataspace.copernicus.eu/terms-and-conditions)): Free, full, and open Earth observation imagery provided by the European Union and the European Space Agency (ESA).
* **NASA-ISRO Synthetic Aperture Radar (NISAR) Level-2 GCOV Data** ([NASA Earthdata Open Data Policy](https://search.asf.alaska.edu)): Free and open L-band SAR Earth observation data provided by NASA and ISRO via the Alaska Satellite Facility Distributed Active Archive Center (ASF DAAC).
* **Eurostat GISCO Administrative Boundaries (NUTS 2024)** ([Eurostat Copyright Notice](https://ec.europa.eu/eurostat/web/gisco/geodata/reference-data/administrative-units-statistical-units)): European administrative boundary shapefiles provided under open data terms with attribution.
* **Copernicus Land Monitoring Service (CLMS)** ([Copernicus Land Monitoring Policy](https://land.copernicus.eu)): High Resolution Layer crop type and agricultural mask datasets provided by the European Environment Agency (EEA) and the European Union.
* **Land Parcel Identification System (LPIS) / GSAA Cadastral Data**: National agricultural parcel datasets provided by EU Member State Paying Agencies and Ministries of Agriculture under open government data licenses compliant with the EU Open Data Directive (Directive (EU) 2019/1024) and INSPIRE Directive (2007/2/EC).

---

## Authors, contributor roles, and citation

Authorship and credit attribution follow the **FORCE11 Software Citation Principles** and the **CRediT taxonomy**: [CITATION.cff](CITATION.cff) lists the software author responsible for designing and implementing the codebase, while the tables and acknowledgments below transparently recognize development support, conceptual inspiration, validation, and consortium partners. Analytical publications based on national outputs co-author the respective domain analysts.

### Software citation

**APA format:**
> Slesinski, P. (2027). *AIML CropMapper Cloud: Sentinel-1, Sentinel-2 & NISAR OBIA crop type mapping pipeline (v3.0.0)*. [AIML4OS – One Stop Shop for Artificial Intelligence in Official Statistics](https://cros.ec.europa.eu/dashboard/aiml4os), Work Package 7, European Commission / Eurostat. Available at: https://github.com/AIML4OS/WP7-Crop-type-mapping

**BibTeX:**
```bibtex
@software{slesinski2027cropmapper,
  author       = {Slesinski, Przemyslaw},
  title        = {AIML CropMapper Cloud: Sentinel-1, Sentinel-2 & NISAR OBIA crop type mapping pipeline},
  version      = {3.0.0},
  year         = {2027},
  url          = {https://github.com/AIML4OS/WP7-Crop-type-mapping},
  organization = {AIML4OS – One Stop Shop for Artificial Intelligence in Official Statistics, Eurostat, European Commission}
}
```

### Contributor roles (CRediT taxonomy)

| Contributor | Affiliation | Role & contribution |
| :--- | :--- | :--- |
| **Przemysław Slesiński** | Statistics Poland (GUS) | **Lead author & software architect** — conceptualization, methodology, system architecture, full codebase implementation, pan-European verification, and technical documentation. |
| **Natalia Kotulak** | Statistics Poland (GUS) | **Operational support & testing** — operational testing, pipeline feedback, and country-scale processing support. |
| **Marko Roos** | Statistics Netherlands (CBS) | **Operational support & testing** — operational testing, LPIS/BRP integration feedback, and Netherlands processing support. |
| **Cristina Gabriel**, **Isabel Gonçalves** | Statistics Portugal (INE) | **Validation & statistical analysis** — downstream evaluation and national statistical analysis of crop mapping outputs. |
| **Nina Hofer**, **Mathias Kästenbauer** | Statistics Austria | **Validation & statistical analysis** — downstream evaluation and national statistical analysis of crop mapping outputs. |
| **Sam Belton**, **Mohana Logakrishnan** | Central Statistics Office, Ireland | **Validation & statistical analysis** — downstream evaluation and national statistical analysis of crop mapping outputs. |
| **Ivana I. L. M. Pallister** | Statistics Netherlands (CBS) | **Validation & statistical analysis** — downstream evaluation and national statistical analysis of crop mapping outputs. |
| **Carla Martins** | Eurostat, European Commission | **Project oversight** — European consortium coordination and governance within AIML4OS Work Package 7. |

### Methodological acknowledgments

We acknowledge **Marek Mróz** and **Magdalena Mleczko** (University of Warmia and Mazury in Olsztyn) for the conceptual inspiration regarding multi-temporal SAR summation composites used in OBIA/SLIC segmentation.

---

## License

This project is licensed under the Apache License 2.0. Developed under the European Statistical System (ESS) AIML4OS initiative funded by Eurostat and the European Commission.
