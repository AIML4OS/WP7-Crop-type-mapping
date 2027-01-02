#!/usr/bin/env python
"""
classifier_mlpxgb_presto.py - Multimodal Sentinel-1 (Sigma0) + Sentinel-2 Enhanced Crop Classification
using NASA Harvest Presto Joint Foundation Embeddings, Red-Edge & SAR Physical Features,
High-Throughput Vectorized Chunk I/O, Outlier Noise Filtering, and Spatial Uncertainty Estimation (Entropy & Margin).

Pipeline Overview:
  Stage 1: Generate Multimodal Data Footprint (S1 + S2 valid data intersection)
  Stage 2: Multimodal Image Segmentation (SLIC / SAM / LPIS)
  Stage 3: Sample Point Split (70% learn / 30% control)
  Stage 4: Enhanced Feature Extraction (Vectorized Chunk I/O + Joint Presto + Red-Edge/SAR Physical Features)
  Stage 5: Train Unified MLP + XGBoost Fusion Ensemble (with Outlier Label Cleaning)
  Stage 6: Object-Based Tile Inference with Bayesian Priors & Spatial Uncertainty (Shannon Entropy & Margin)
  Stage 7: Apply Agricultural & Footprint Masks (4 rasters: class, conf, entropy, margin + Overviews)
  Stage 8: Calculate Out-of-Bag Validation Metrics & Generate Styled Excel Report (.xlsx)

Execution examples:
  # Mode 1: SLIC Superpixel Segmentation (Fast, no external vector required):
  python run_classifier.py --track NL/orbit_88 --classifier mlpxgb_presto --seg_mode slic --stage A

  # Mode 2: Official Cadastral LPIS Parcel Segmentation:
  python run_classifier.py --track PT/orbit_147 --classifier mlpxgb_presto --seg_mode lpis --stage A
  python run_classifier.py --track PL/orbit_12 --classifier mlpxgb_presto --seg_mode lpis --stage A
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import copy
import datetime
from pathlib import Path
import subprocess
import sys
import shutil
import shlex
import json
import math
import re
import threading
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict, Tuple, Union

# Add classifier directory, toolbox root, and repository root to sys.path
classifier_dir = str(Path(__file__).resolve().parent)
toolbox_root = str(Path(__file__).resolve().parent.parent)
repo_root = str(Path(__file__).resolve().parent.parent.parent)
for p in [classifier_dir, toolbox_root, repo_root]:
    if p not in sys.path:
        sys.path.insert(0, p)

from common.europe_config import compute_pixel_area_ha_per_row

import numpy as np
import pandas as pd
import geopandas as gpd
from osgeo import gdal, ogr, osr, gdalconst
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, log_loss, accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.utils import resample
from sklearn.impute import SimpleImputer
import joblib
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

try:
    from scipy.optimize import minimize
    HAS_SCIPY_OPTIMIZE = True
except ImportError:
    minimize = None
    HAS_SCIPY_OPTIMIZE = False

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not found. Install torch for Presto embeddings and MLP.")

# XGBoost / GBDT
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import HistGradientBoostingClassifier

# Scikit-image for SLIC
try:
    from skimage.segmentation import felzenszwalb, slic
    from skimage.util import img_as_float
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# Global project directories
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
base_dir = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))
aux_dir = Path(os.environ.get("AIML_AUX_DIR", str(_PROJECT_ROOT / "auxiliary_files")))
presto_dir = aux_dir / "Presto_models"

TOTAL_STAGES = 8


def get_gdal_creation_options(predictor: int = 2, zstd_level: int = 3) -> list:
    """Returns high-performance BigTIFF creation options with ZSTD compression (falling back to DEFLATE if needed)."""
    return ['COMPRESS=ZSTD', f'PREDICTOR={predictor}', f'ZSTD_LEVEL={zstd_level}', 'TILED=YES', 'BIGTIFF=YES', 'NUM_THREADS=ALL_CPUS']


def safe_read_tile(ds, x: int, y: int, xsize: int, ysize: int, band_idx: int = None, dtype=np.float32) -> np.ndarray:
    """
    Safely reads a tile from a GDAL Dataset or Band with boundary clamping and zero-padding.
    Prevents GDAL RasterIO out-of-range errors when S1, S2, or mask raster dimensions differ slightly.

    If band_idx is provided (1-based), reads only that band and returns 2D array of shape (ysize, xsize).
    If band_idx is None:
        - If ds is a Band, returns 2D array of shape (ysize, xsize).
        - If ds is a Dataset with RasterCount == 1, returns 2D array of shape (ysize, xsize).
        - If ds is a Dataset with RasterCount > 1, returns 3D array of shape (num_bands, ysize, xsize).
    """
    if ds is None:
        return None

    is_dataset = hasattr(ds, 'RasterCount')
    if is_dataset:
        ds_xsize = ds.RasterXSize
        ds_ysize = ds.RasterYSize
        num_bands = ds.RasterCount
        if band_idx is not None:
            target = ds.GetRasterBand(band_idx)
            is_single_band = True
        else:
            target = ds
            is_single_band = (num_bands == 1)
    else:
        # ds is a Band
        ds_xsize = ds.XSize
        ds_ysize = ds.YSize
        num_bands = 1
        target = ds
        is_single_band = True

    # Check for complete out-of-bounds
    if x >= ds_xsize or y >= ds_ysize or (x + xsize) <= 0 or (y + ysize) <= 0:
        if is_single_band:
            return np.zeros((ysize, xsize), dtype=dtype)
        else:
            return np.zeros((num_bands, ysize, xsize), dtype=dtype)

    src_x = max(0, x)
    src_y = max(0, y)
    dst_x = max(0, -x)
    dst_y = max(0, -y)

    rx = min(xsize - dst_x, ds_xsize - src_x)
    ry = min(ysize - dst_y, ds_ysize - src_y)

    if rx <= 0 or ry <= 0:
        if is_single_band:
            return np.zeros((ysize, xsize), dtype=dtype)
        else:
            return np.zeros((num_bands, ysize, xsize), dtype=dtype)

    tile_data = target.ReadAsArray(src_x, src_y, rx, ry)
    if tile_data is None:
        if is_single_band:
            return np.zeros((ysize, xsize), dtype=dtype)
        else:
            return np.zeros((num_bands, ysize, xsize), dtype=dtype)

    tile_data = np.nan_to_num(tile_data.astype(dtype))

    # Fast path: exactly fits requested window
    if rx == xsize and ry == ysize and dst_x == 0 and dst_y == 0:
        return tile_data

    # Pad into destination array
    if is_single_band or tile_data.ndim == 2:
        out = np.zeros((ysize, xsize), dtype=dtype)
        out[dst_y:dst_y + ry, dst_x:dst_x + rx] = tile_data
        return out
    else:
        out = np.zeros((num_bands, ysize, xsize), dtype=dtype)
        out[:, dst_y:dst_y + ry, dst_x:dst_x + rx] = tile_data
        return out



# =====================================================================
# 1. HELPERS: DATE PARSING & PRIORS
# =====================================================================

def parse_month_from_description(desc: str) -> int:
    """
    Parses 0-indexed month (0-11) from raster band descriptions across all S1/S2 formats:
      - DDMonYYYY: e.g. 'S2_B02_14Feb2025_doy45', 'Sigma0_VH_16Oct2024_db', 'Sigma0_VH_db_12Mar2025'
      - YYYYMMDD / YYYY-MM-DD: e.g. 'VH_20250312', '2025-03-12'
      - DOY: e.g. 'doy062', 'day62'
    """
    s = str(desc)
    months_map = {
        'jan': 0, 'feb': 1, 'mar': 2, 'apr': 3, 'may': 4, 'jun': 5,
        'jul': 6, 'aug': 7, 'sep': 8, 'oct': 9, 'nov': 10, 'dec': 11
    }
    match = re.search(r'(?:_|\b)(?:\d{1,2})?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\d{4}(?:_|\b)', s, re.IGNORECASE)
    if match:
        return months_map.get(match.group(1).lower(), 0)
    match_ymd = re.search(r'(20\d{2})[-_]?(\d{2})[-_]?(\d{2})', s)
    if match_ymd:
        m = int(match_ymd.group(2))
        if 1 <= m <= 12:
            return m - 1
    match_doy = re.search(r'(?:doy|day)(\d{1,3})', s, re.IGNORECASE)
    if match_doy:
        doy = max(1, min(365, int(match_doy.group(1))))
        dt = datetime.date(2025, 1, 1) + datetime.timedelta(days=doy - 1)
        return dt.month - 1
    return 0


def parse_chronological_doys(ds_s1, num_dates_s1: int, ds_s2, num_dates_s2: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extracts continuous chronological Day-Of-Year (DOY) coordinates relative to the main harvest year
    for both Sentinel-1 (dense ~6-day radar acquisitions) and Sentinel-2 (14 regional optical DOYs).
    Ensures autumn (year - 1) radar acquisitions have negative relative DOYs so S1 and S2 align on
    the exact same calendar timeline without stretching array indices.
    """
    months_map = {
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
    }

    def _parse_band_desc(desc: str) -> Tuple[Optional[datetime.date], Optional[int]]:
        s = str(desc or "")
        m_dmy = re.search(r'(\d{1,2})(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(20\d{2})', s, re.IGNORECASE)
        if m_dmy:
            day = int(m_dmy.group(1))
            mon = months_map[m_dmy.group(2).lower()]
            yr = int(m_dmy.group(3))
            try:
                dt = datetime.date(yr, mon, day)
                return dt, dt.timetuple().tm_yday
            except ValueError:
                pass
        m_ymd = re.search(r'(20\d{2})[-_]?(\d{2})[-_]?(\d{2})', s)
        if m_ymd:
            yr, mon, day = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
            try:
                dt = datetime.date(yr, mon, day)
                return dt, dt.timetuple().tm_yday
            except ValueError:
                pass
        m_doy = re.search(r'(?:doy|day)(\d{1,3})', s, re.IGNORECASE)
        if m_doy:
            return None, max(1, min(366, int(m_doy.group(1))))
        return None, None

    s1_parsed = []
    if ds_s1 is not None and num_dates_s1 > 0:
        for b in range(1, num_dates_s1 + 1):
            s1_parsed.append(_parse_band_desc(ds_s1.GetRasterBand(b).GetDescription()))

    s2_parsed = []
    if ds_s2 is not None and num_dates_s2 > 0:
        for d in range(num_dates_s2):
            b = d * 9 + 1
            s2_parsed.append(_parse_band_desc(ds_s2.GetRasterBand(b).GetDescription()))

    s2_years = [dt.year for dt, _ in s2_parsed if dt is not None]
    s1_summer_years = [dt.year for dt, _ in s1_parsed if dt is not None and 4 <= dt.month <= 9]
    all_years = [dt.year for dt, _ in (s1_parsed + s2_parsed) if dt is not None]
    if s2_years:
        harvest_year = max(set(s2_years), key=s2_years.count)
    elif s1_summer_years:
        harvest_year = max(set(s1_summer_years), key=s1_summer_years.count)
    elif all_years:
        harvest_year = max(set(all_years), key=all_years.count)
    else:
        harvest_year = 2025
    ref_jan1 = datetime.date(harvest_year, 1, 1)

    def _to_continuous_doys(parsed_list: list, default_start: float, default_step: float) -> Optional[np.ndarray]:
        if not parsed_list:
            return None
        out = np.zeros(len(parsed_list), dtype=np.float32)
        has_any = False
        for i, (dt, doy) in enumerate(parsed_list):
            if dt is not None:
                out[i] = float((dt - ref_jan1).days + 1)
                has_any = True
            elif doy is not None:
                out[i] = float(doy)
                has_any = True
            else:
                out[i] = default_start + i * default_step
        if not has_any:
            return None
        # Ensure monotonic progression if yearless DOYs wrapped across Dec -> Jan
        for i in range(len(out) - 2, -1, -1):
            if out[i] > out[i + 1] + 180.0:
                out[:i + 1] -= 365.0
        return out

    s1_doys = _to_continuous_doys(s1_parsed, default_start=1.0, default_step=6.0)
    s2_doys = _to_continuous_doys(s2_parsed, default_start=80.0, default_step=15.0)
    return s1_doys, s2_doys


def _check_s2_needs_boa_offset_correction(ds_s2) -> bool:
    """
    Detects whether a Sentinel-2 L2A multi-temporal raster stack was generated from
    ESA Processing Baseline 04.00+ / 05.xx (2022+) without subtracting BOA_ADD_OFFSET (-1000 DN).
    """
    if ds_s2 is None or ds_s2.RasterCount == 0:
        return False
    if ds_s2.GetMetadataItem("BOA_OFFSET_CORRECTED") == "1":
        return False
    desc1 = str(ds_s2.GetRasterBand(1).GetDescription() or "")
    m_yr = re.search(r'(202[2-9]|203\d)', desc1)
    if not m_yr:
        return False
    try:
        # Sample central window of Band 1 (B02 Blue); true B02 1st percentile is < 500 DN,
        # whereas uncorrected N0400+/N05xx scenes have a +1000 DN baseline floor.
        w, h = ds_s2.RasterXSize, ds_s2.RasterYSize
        sw, sh = min(512, w), min(512, h)
        x0, y0 = max(0, (w - sw) // 2), max(0, (h - sh) // 2)
        arr = ds_s2.GetRasterBand(1).ReadAsArray(x0, y0, sw, sh)
        v = arr[arr > 0] if arr is not None else np.array([])
        if len(v) <= 50:
            # Fallback for orbit-clipped S2 stacks where the bounding-box center may be NoData (0)
            arr_ov = ds_s2.GetRasterBand(1).ReadAsArray(0, 0, w, h, sw, sh)
            if arr_ov is not None:
                v = arr_ov[arr_ov > 0]
        if len(v) > 50 and float(np.percentile(v, 1)) >= 650.0:
            return True
    except Exception:
        pass
    return False


def get_crop_aggregation(country: str, learn_shp_path: Optional[Path]) -> dict:
    return {}


def _match_crop_keyword(keywords: list, text: str) -> bool:
    """Case-insensitive token/keyword matcher with word-boundary protection for short tokens."""
    import re
    text_lower = text.lower()
    for kw in keywords:
        kw_lower = kw.lower()
        if len(kw_lower) <= 4:
            # Word boundary with optional plural 's'
            pat = r'\b' + re.escape(kw_lower) + r's?\b'
            if re.search(pat, text_lower):
                return True
        else:
            if kw_lower in text_lower:
                return True
    return False


def get_crop_area_multiplier(cid: int, crop_name: str = "", expected_classes: int = 16, country: str = "") -> float:
    """
    Returns the typical physical parcel size in square meters (m^2) for a given crop.
    Supports multi-lingual EU-27 keywords, EuroCrops HCAT2 nomenclature, broad aggregated classes,
    and adaptive default fallbacks based on classification taxonomy depth.
    """
    name = (crop_name or "").lower().replace('_', ' ').strip()

    # 1. Broad aggregated classes (from FullImageClassification.py MR / WOSU configs & EuroCrops)
    if _match_crop_keyword(['zboza ozime', 'uprawy ozime', 'oleiste', 'gorczycowate', 'winter cereal', 'oilseed'], name):
        return 70000.0
    if _match_crop_keyword(['zboza jare', 'uprawy jare', 'straczkowe', 'warzywa i okopowe', 'warzywa okopowe', 'spring cereal', 'pulses'], name):
        return 40000.0
    if _match_crop_keyword(['owoce i krzewy', 'owoce krzewy', 'permanent crop'], name):
        return 20000.0
    if _match_crop_keyword(['zboza', 'arable crops', 'cereals'], name):
        return 100000.0

    # 2. Multi-lingual Keyword Matching across EU-27 & EuroCrops HCAT2
    # Tier 1: Large broadacre & grasslands (50,000 - 70,000 m^2)
    if _match_crop_keyword([
        'grass', 'pasture', 'pastagem', 'prado', 'fallow', 'pousio', 'trawa', 'trawiast',
        'ugor', 'braak', 'blijvend', 'tijdelijk', 'prairie', 'weide', 'clover', 'trevo',
        'koniczyna', 'klaver', 'lucerne', 'luzerna', 'lucerna', 'luzerne', 'alfalfa', 'pastos',
        'barbecho', 'tiuz', 'meadow', 'louka', 'luka', 'pasune', 'pajiste', 'gyep', 'legelo',
        'nurmi', 'vall', 'betesmark', 'gras', 'gwr', 'grunland'
    ], name):
        return 70000.0
    if _match_crop_keyword(['maize', 'milho', 'kukurydza', 'corn', 'mais', 'maiz', 'kukurice', 'kukuruz', 'porumb', 'kukorica', ' царевица', 'αραβόσιτος'], name):
        return 70000.0
    if _match_crop_keyword(['wheat', 'trigo', 'pszenica', 'tarwe', 'ble', 'weizen', 'spelt', 'durum', 'psenice', 'psenica', 'grau', 'buza', 'vete', 'hvede', 'vehna', 'kvieciai', 'kviesi', 'nisu', 'пшеница', 'σιτάρι'], name):
        return 70000.0
    if _match_crop_keyword(['rapeseed', 'rape', 'canola', 'colza', 'rzepak', 'koolzaad', 'raps', 'repka', 'rapita', 'repce', 'rapsi', 'rypsi', 'рапица'], name):
        return 60000.0
    if _match_crop_keyword(['triticale', 'pszenzyto', 'koorn', 'tritikale', 'тритикале'], name):
        return 50000.0
    if _match_crop_keyword(['rice', 'arroz', 'ryz', 'riz', 'reis', 'riso', 'orez', 'rizs', 'ориз', 'ρύζι'], name):
        return 50000.0
    if _match_crop_keyword(['sunflower', 'girassol', 'slonecznik', 'tournesol', 'zonnebloem', 'sonnenblume', 'girasole', 'slunecnice', 'slnecnica', 'floarea soarelui', 'napraforgo', 'слънчоглед', 'ηλίανθος'], name):
        return 50000.0

    # Tier 2: Standard cereals & field crops (30,000 - 40,000 m^2)
    if _match_crop_keyword(['barley', 'cevada', 'jeczmien', 'gerst', 'orge', 'gerste', 'cebada', 'orzo', 'jecmen', 'jacmen', 'orz', 'arpa', 'korn', 'byg', 'ohra', 'miežiai', 'miezi', 'oder', 'ечемик', 'κριθάρι'], name):
        return 40000.0
    if _match_crop_keyword(['rye', 'centeio', 'zyto', 'rogge', 'seigle', 'roggen', 'centeno', 'segale', 'zito', 'secara', 'rozs', 'rag', 'ruis', 'rugiai', 'rudzi', 'rukis', 'ръж'], name):
        return 40000.0
    if _match_crop_keyword(['oats', 'aveia', 'owies', 'haver', 'avoine', 'hafer', 'avena', 'oves', 'ovaz', 'zab', 'havre', 'kaura', 'avizos', 'auzas', 'kaer', 'овес', 'βρώμη'], name):
        return 40000.0
    if _match_crop_keyword(['sorghum', 'sorgo', 'cirok', 'sorg'], name):
        return 40000.0
    if _match_crop_keyword(['sugar beet', 'beet', 'beterraba', 'burak', 'suikerbiet', 'betterave', 'zuckerruebe', 'remolacha', 'barbabietola', 'repa', 'sfecla', 'cukorrepa', 'sockerbeta', 'sukkerroe', 'sokerijuurikas'], name):
        return 40000.0
    if _match_crop_keyword(['mieszanki zbozowe', 'mixed cereal'], name):
        return 40000.0
    if _match_crop_keyword(['cotton', 'algodao', 'algodon', 'coton', 'βαμβάκι', 'памук'], name):
        return 40000.0
    if _match_crop_keyword(['olive', 'olival', 'oliva', 'oliven', 'olivier', 'olivo', 'ελιά'], name):
        return 30000.0
    if _match_crop_keyword(['lubin', 'lupin', 'tremo'], name):
        return 30000.0
    if _match_crop_keyword(['pea', 'ervilha', 'groch', 'erwt', 'pois', 'erbse', 'guisante', 'pisello', 'hrach', 'mazare', 'borso', 'arter', 'herne', 'zirniai', 'zirni'], name):
        return 30000.0

    # Tier 3: Orchards, vineyards & tubers (20,000 - 25,000 m^2)
    if _match_crop_keyword(['vineyard', 'vine', 'vinha', 'vinhedo', 'winnica', 'wijngaard', 'vigne', 'weinberg', 'vinedo', 'vigneto'], name):
        return 25000.0
    if _match_crop_keyword(['citrus', 'citrinos', 'orange', 'lemon', 'laranja', 'limao', 'citricos'], name):
        return 25000.0
    if _match_crop_keyword(['orchard', 'fruit', 'nut', 'pomar', 'fruto', 'sad', 'jablon', 'sliwa', 'wisnia', 'appel', 'peer', 'verger', 'obst', 'frutales', 'arvores'], name):
        return 25000.0
    if _match_crop_keyword(['potato', 'batata', 'ziemniak', 'aardappel', 'pomme de terre', 'kartoffel', 'patata'], name):
        return 20000.0

    # Tier 4: Medium & niche field crops (10,000 - 15,000 m^2)
    if _match_crop_keyword(['soybean', 'soja', 'soya'], name):
        return 15000.0
    if _match_crop_keyword(['gryka', 'buckwheat', 'sarrasin', 'buchweizen'], name):
        return 15000.0
    if _match_crop_keyword(['hemp', 'konopie', 'cannabis', 'chanvre', 'canamo'], name):
        return 15000.0
    if _match_crop_keyword(['flax', 'linseed', 'vlas', 'lin', 'len', 'lino'], name):
        return 10000.0
    if _match_crop_keyword(['bean', 'feijao', 'fasola', 'boon', 'haricot', 'bohne', 'alubia', 'fagiolo'], name):
        return 10000.0
    if _match_crop_keyword(['porzeczka', 'currant'], name):
        return 10000.0
    if _match_crop_keyword(['nursery', 'ornamental', 'viveiro', 'szkolka', 'sier', 'boomkwekerij', 'pepiniere', 'baumschule', 'vivero'], name):
        return 10000.0
    if _match_crop_keyword(['vegetable', 'hortalica', 'legume', 'leguminosa', 'warzyw', 'groente', 'maraichage', 'gemuese', 'hortalizas', 'verdura'], name):
        return 10000.0

    # Tier 5: Horticultural, vegetable & intensive crops (2,000 - 5,000 m^2)
    if _match_crop_keyword(['onion', 'cebola', 'cebula', 'ui', 'uien', 'oignon', 'zwiebel', 'cebolla', 'cipolla'], name):
        return 5000.0
    if _match_crop_keyword(['strawberry', 'morango', 'truskawka', 'aardbei', 'fraise', 'erdbeere', 'fresa', 'fragola'], name):
        return 5000.0
    if _match_crop_keyword(['cabbage', 'brassica', 'couve', 'kapusta', 'kool', 'chou', 'kohl', 'col', 'cavolo'], name):
        return 5000.0
    if _match_crop_keyword(['flower bulbs', 'bloembollen', 'tulpen', 'tulipan', 'bulb', 'bulbos'], name):
        return 5000.0
    if _match_crop_keyword(['chicory', 'witlof', 'cichorei', 'cykoria', 'endive'], name):
        return 5000.0
    if _match_crop_keyword(['gorczyca', 'mustard', 'moutarde', 'senf'], name):
        return 5000.0
    if _match_crop_keyword(['bob', 'bobik', 'faba'], name):
        return 5000.0
    if _match_crop_keyword(['melon', 'sandia', 'melancia', 'arbuz'], name):
        return 5000.0
    if _match_crop_keyword(['pumpkin', 'squash', 'dynia', 'abobora'], name):
        return 5000.0
    if _match_crop_keyword(['asparagus', 'asperge', 'szparagi', 'esparrago'], name):
        return 3000.0
    if _match_crop_keyword(['carrot', 'cenoura', 'marchew', 'peen', 'carotte', 'moehre', 'zanahoria', 'carota'], name):
        return 3000.0
    if _match_crop_keyword(['tobacco', 'tabaco', 'tyton', 'tabak', 'tabac'], name):
        return 3000.0
    if _match_crop_keyword(['garlic', 'czosnek', 'alho', 'ail', 'knoblauch', 'ajo'], name):
        return 3000.0
    if _match_crop_keyword(['berry', 'aronia', 'blueberry', 'raspberry', 'mirtilo', 'framboesa', 'amora', 'borowka', 'malina', 'beere', 'arandano'], name):
        return 3000.0
    if _match_crop_keyword(['tomato', 'tomate', 'pomidor', 'tomaat'], name):
        return 2000.0
    if _match_crop_keyword(['cucumber', 'pepino', 'ogorek', 'komkommer', 'concombre', 'gurke', 'cetriolo'], name):
        return 2000.0
    if _match_crop_keyword(['pepper', 'papryka', 'pimento', 'poivron', 'pimiento'], name):
        return 2000.0
    if _match_crop_keyword(['leszczyna', 'hazelnut'], name):
        return 2000.0

    # 3. Country-Specific Class ID Fallbacks (strictly for Poland 37-class taxonomy)
    if country.upper() == 'PL' or (not country and expected_classes == 37):
        area_thresholds_pl = {
            1: 3000, 2: 5000, 3: 5000, 4: 40000, 5: 5000, 6: 10000, 7: 5000, 8: 30000, 9: 15000,
            10: 20000, 11: 30000, 12: 40000, 13: 5000, 14: 70000, 15: 2000, 16: 30000, 17: 5000,
            18: 3000, 19: 40000, 20: 2000, 21: 40000, 22: 2000, 23: 10000, 24: 25000, 25: 70000,
            26: 10000, 27: 50000, 28: 2000, 29: 60000, 30: 3000, 31: 15000, 32: 70000, 33: 5000,
            34: 3000, 35: 5000, 36: 20000, 37: 40000
        }
        if cid in area_thresholds_pl:
            return float(area_thresholds_pl[cid])

    # 4. Adaptive default agricultural fallback based on taxonomy depth (from FullImageClassification.py line 120)
    return 50000.0 if expected_classes < 10 else 10000.0


def compute_dynamic_bayesian_priors(
    classes: np.ndarray,
    class_counts: dict,
    total_samples: int,
    id_to_name: Optional[dict] = None,
    country: str = "",
    external_priors: Optional[dict] = None,
) -> np.ndarray:
    """
    Computes dynamic Bayesian priors correcting for sqrt class loss weighting:
      1. Uses informative national acreage `external_priors` (e.g. FR/PT/IE priors.json)
         when >=50% of present classes match by crop name and priors are non-uniform
         (max/median >= 1.5), avoiding double-counting against uniform capped priors (e.g. NL).
      2. Otherwise auto-detects area-proportional sampling (max/median >= 5.0) vs balanced
         sampling multiplied by crop surface area multipliers.
      3. Models the true effective training prior P_eff_train(c) ∝ n_c * sqrt(N / (K * n_c)) ∝ sqrt(n_c).
      4. Applies median-centered power-0.5 smoothing with safe [0.15, 6.0] bounds and strict zeroing for absent classes.
    """
    if id_to_name is None:
        id_to_name = {}

    n_classes = len(classes)
    if n_classes == 0 or total_samples == 0:
        return np.ones(n_classes, dtype=np.float32) / max(n_classes, 1)

    counts_arr = np.array([float(class_counts.get(c, 0)) for c in classes], dtype=np.float64)
    pos_mask = counts_arr > 0
    if not np.any(pos_mask):
        return np.ones(n_classes, dtype=np.float32) / max(n_classes, 1)

    # 1. Estimate true landscape prior P_true
    p_true = None
    if external_priors and id_to_name:
        ext_norm = {str(k).strip().lower(): float(v) for k, v in external_priors.items() if v is not None}
        ext_vals = np.zeros(n_classes, dtype=np.float64)
        matched_cnt = 0
        present_cnt = int(np.sum(pos_mask))
        matched_raw = []
        for idx, cid in enumerate(classes):
            if not pos_mask[idx]:
                continue
            cname = str(id_to_name.get(int(cid), "")).strip().lower()
            if cname and cname in ext_norm and ext_norm[cname] > 0:
                ext_vals[idx] = ext_norm[cname]
                matched_cnt += 1
                matched_raw.append(ext_norm[cname])
        if present_cnt > 0 and matched_cnt >= max(1, math.ceil(0.5 * present_cnt)) and matched_raw:
            med_ext = float(np.median(matched_raw))
            max_ext = float(np.max(matched_raw))
            if med_ext > 0.0 and (max_ext / med_ext) >= 1.5:
                # Fill any unmatched present class with small epsilon proportional to counts
                if matched_cnt < present_cnt:
                    avg_matched = float(np.mean(matched_raw))
                    for idx in range(n_classes):
                        if pos_mask[idx] and ext_vals[idx] <= 0.0:
                            ext_vals[idx] = max(avg_matched * (counts_arr[idx] / max(float(np.mean(counts_arr[pos_mask])), 1.0)), 1e-6)
                ext_sum = float(np.sum(ext_vals))
                if ext_sum > 0.0:
                    p_true = ext_vals / ext_sum

    if p_true is None:
        pos_counts = counts_arr[pos_mask]
        is_proportional = (float(np.max(pos_counts)) / max(float(np.median(pos_counts)), 1.0)) >= 5.0
        if is_proportional:
            p_true = counts_arr / np.sum(counts_arr)
        else:
            area_multipliers = np.array([
                get_crop_area_multiplier(int(c), id_to_name.get(int(c), ""), expected_classes=n_classes, country=country)
                for c in classes
            ], dtype=np.float64)
            true_area = counts_arr * area_multipliers
            sum_true_area = float(np.sum(true_area))
            if sum_true_area > 0:
                p_true = true_area / sum_true_area
            else:
                p_true = pos_mask.astype(np.float64) / float(np.sum(pos_mask))

    # 2. Exact effective training prior injected by square-root class loss weights (n_c * w_c ∝ sqrt(n_c))
    n_present = int(np.sum(pos_mask))
    eff_train = np.zeros(n_classes, dtype=np.float64)
    for i in range(n_classes):
        if counts_arr[i] > 0:
            w_c = math.sqrt(total_samples / (n_present * counts_arr[i]))
            eff_train[i] = counts_arr[i] * w_c

    sum_eff_train = float(np.sum(eff_train))
    if sum_eff_train > 0:
        p_eff_train = eff_train / sum_eff_train
    else:
        p_eff_train = pos_mask.astype(np.float64) / float(np.sum(pos_mask))

    # 3. Median-centered Bayesian correction with mild 0.5 smoothing and [0.15, 6.0] clipping
    ratio = np.zeros(n_classes, dtype=np.float64)
    ratio[pos_mask] = p_true[pos_mask] / (p_eff_train[pos_mask] + 1e-12)
    med_ratio = float(np.median(ratio[pos_mask]))
    if med_ratio > 0.0:
        ratio[pos_mask] = ratio[pos_mask] / med_ratio

    w_bayes = np.zeros(n_classes, dtype=np.float64)
    w_bayes[pos_mask] = np.clip(np.power(ratio[pos_mask], 0.5), 0.15, 6.0)

    sum_w = float(np.sum(w_bayes))
    if sum_w > 0:
        priors_arr = (w_bayes / sum_w).astype(np.float32)
    else:
        priors_arr = (pos_mask.astype(np.float32) / float(np.sum(pos_mask)))

    return priors_arr


def _get_priors_for_country(country: str, learn_shp_path: Optional[Path], classes: np.ndarray, class_counts: dict, total_samples: int, priors_file_override: Optional[Path] = None) -> np.ndarray:
    """Backward compatibility wrapper redirecting to compute_dynamic_bayesian_priors."""
    id_to_name = {}
    if learn_shp_path and os.path.exists(learn_shp_path):
        try:
            gdf = gpd.read_file(str(learn_shp_path), engine="pyogrio")
            if 'crop_id' in gdf.columns and 'crop_name' in gdf.columns:
                id_to_name = dict(zip(gdf['crop_id'].astype(int), gdf['crop_name'].astype(str)))
        except Exception:
            pass
    return compute_dynamic_bayesian_priors(classes, class_counts, total_samples, id_to_name, country=country)


def _calculate_class_weights(y_data: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    classes_in_data = np.unique(y_data)
    total_samples = len(y_data)
    n_classes = len(classes_in_data)
    weight_vector = np.ones(len(all_classes), dtype=np.float32)
    
    for c in classes_in_data:
        count = np.sum(y_data == c)
        if count > 0:
            weight = total_samples / (n_classes * count)
            idx = np.where(all_classes == c)[0][0]
            weight_vector[idx] = math.sqrt(weight)
            
    return weight_vector


# =====================================================================


def _safe_nan_stat(arr: np.ndarray, fn, axis: int = 1, fill: float = np.nan) -> np.ndarray:
    """Computes a numpy NaN-reduction without emitting All-NaN RuntimeWarnings."""
    if arr.shape[axis] == 0:
        out_shape = tuple(d for i, d in enumerate(arr.shape) if i != axis)
        return np.full(out_shape, fill, dtype=np.float32)
    valid_any = np.any(np.isfinite(arr), axis=axis)
    out = np.full(valid_any.shape, fill, dtype=np.float32)
    if np.any(valid_any):
        sub = arr[valid_any] if axis == 1 else arr[:, valid_any]
        res = fn(sub, axis=axis)
        out[valid_any] = res.astype(np.float32)
    return out


def _safe_nanpercentile_axis1(arr: np.ndarray, q: float, fill: float = np.nan) -> np.ndarray:
    """Computes nanpercentile along axis=1 safely for rows that may be all-NaN."""
    valid_any = np.any(np.isfinite(arr), axis=1)
    out = np.full(arr.shape[0], fill, dtype=np.float32)
    if np.any(valid_any):
        out[valid_any] = np.nanpercentile(arr[valid_any], q, axis=1).astype(np.float32)
    return out


def compute_vegetation_and_sar_indices(
    s1_means: Optional[np.ndarray],
    s2_means: Optional[np.ndarray],
    num_dates_s1: int,
    num_dates_s2: int,
    s1_stds: Optional[np.ndarray] = None,
    s2_stds: Optional[np.ndarray] = None,
    nisar_means: Optional[np.ndarray] = None,
    num_dates_nisar: int = 0,
    nisar_stds: Optional[np.ndarray] = None,
    nisar_bands_per_date: int = 4,
    s1_band_descs: Optional[List[str]] = None,
    s1_doys: Optional[np.ndarray] = None,
    s2_doys: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Computes physiological red-edge (NDRE1, NDRE2), optical (NDVI, NDWI), polarimetric C-band SAR (RVI, CR),
    optional L-band NISAR polarimetric & dual-frequency L/C-band canopy penetration indices,
    temporal rate-of-change (Delta-VH / Delta-HV), and intra-object texture/variance across multi-temporal observations.
    Automatically falls back to S1 + S2 features when NISAR is not present.
    """
    N = (
        s1_means.shape[0] if s1_means is not None else
        (s2_means.shape[0] if s2_means is not None else
         (nisar_means.shape[0] if nisar_means is not None else 0))
    )
    if N == 0:
        return np.zeros((0, 0), dtype=np.float32), []

    feats = []
    feat_names = []

    if s2_means is not None and num_dates_s2 > 0:
        ndre1_list, ndre2_list, ndvi_list, ndwi_list = [], [], [], []
        for d in range(num_dates_s2):
            base_idx = d * 9
            b4 = s2_means[:, base_idx + 2] / 10000.0
            b5 = s2_means[:, base_idx + 3] / 10000.0
            b6 = s2_means[:, base_idx + 4] / 10000.0
            b7 = s2_means[:, base_idx + 5] / 10000.0
            b8a = s2_means[:, base_idx + 6] / 10000.0
            b11 = s2_means[:, base_idx + 7] / 10000.0

            ndre1 = np.where(np.isfinite(b5) & np.isfinite(b6) & ((np.abs(b6) + np.abs(b5)) > 1e-6), (b6 - b5) / (b6 + b5 + 1e-6), np.nan)
            ndre2 = np.where(np.isfinite(b5) & np.isfinite(b7) & ((np.abs(b7) + np.abs(b5)) > 1e-6), (b7 - b5) / (b7 + b5 + 1e-6), np.nan)
            ndvi = np.where(np.isfinite(b4) & np.isfinite(b8a) & ((np.abs(b8a) + np.abs(b4)) > 1e-6), (b8a - b4) / (b8a + b4 + 1e-6), np.nan)
            ndwi = np.where(np.isfinite(b11) & np.isfinite(b8a) & ((np.abs(b8a) + np.abs(b11)) > 1e-6), (b8a - b11) / (b8a + b11 + 1e-6), np.nan)

            ndre1_list.append(ndre1)
            ndre2_list.append(ndre2)
            ndvi_list.append(ndvi)
            ndwi_list.append(ndwi)

        feat_names.extend([f"ndre1_d{d}" for d in range(num_dates_s2)])
        feat_names.extend([f"ndre2_d{d}" for d in range(num_dates_s2)])
        feat_names.extend([f"ndvi_d{d}" for d in range(num_dates_s2)])
        feat_names.extend([f"ndwi_d{d}" for d in range(num_dates_s2)])

        ndre1_arr = np.column_stack(ndre1_list)
        ndre2_arr = np.column_stack(ndre2_list)
        ndvi_arr = np.column_stack(ndvi_list)
        ndwi_arr = np.column_stack(ndwi_list)

        ndre1_max = _safe_nan_stat(ndre1_arr, np.nanmax)
        ndre1_min = _safe_nan_stat(ndre1_arr, np.nanmin)
        ndvi_max = _safe_nan_stat(ndvi_arr, np.nanmax)
        ndvi_min = _safe_nan_stat(ndvi_arr, np.nanmin)

        s2_temporal_stats = np.column_stack([
            ndre1_max, ndre1_min, ndre1_max - ndre1_min, _safe_nan_stat(ndre1_arr, np.nanmean),
            _safe_nan_stat(ndre2_arr, np.nanmax), _safe_nan_stat(ndre2_arr, np.nanmean),
            ndvi_max, ndvi_min, ndvi_max - ndvi_min, _safe_nan_stat(ndvi_arr, np.nanmean),
            _safe_nan_stat(ndwi_arr, np.nanmax), _safe_nan_stat(ndwi_arr, np.nanmean)
        ])
        feat_names.extend([
            "ndre1_max", "ndre1_min", "ndre1_amp", "ndre1_mean",
            "ndre2_max", "ndre2_mean",
            "ndvi_max", "ndvi_min", "ndvi_amp", "ndvi_mean",
            "ndwi_max", "ndwi_mean"
        ])
        feats.append(np.hstack([ndre1_arr, ndre2_arr, ndvi_arr, ndwi_arr, s2_temporal_stats]))

        # Intra-object optical texture / variance if provided
        if s2_stds is not None and s2_stds.shape[1] >= num_dates_s2 * 9:
            s2_std_mean = _safe_nan_stat(s2_stds, np.nanmean).reshape(-1, 1)
            s2_std_max = _safe_nan_stat(s2_stds, np.nanmax).reshape(-1, 1)
            ndvi_intra_std = (_safe_nan_stat(s2_stds[:, 2::9] + s2_stds[:, 6::9], np.nanmean) / 10000.0).reshape(-1, 1)
            feats.append(np.hstack([s2_std_mean, s2_std_max, ndvi_intra_std]))
            feat_names.extend(["s2_intra_std_mean", "s2_intra_std_max", "ndvi_intra_std"])

    if s1_means is not None and num_dates_s1 > 0:
        vh_idx = list(range(num_dates_s1))
        vv_idx = list(range(num_dates_s1, 2 * num_dates_s1))
        if s1_band_descs is not None and len(s1_band_descs) >= 2 * num_dates_s1:
            desc_vh = [i for i, d in enumerate(s1_band_descs) if 'vh' in str(d).lower()]
            desc_vv = [i for i, d in enumerate(s1_band_descs) if 'vv' in str(d).lower()]
            if len(desc_vh) == num_dates_s1 and len(desc_vv) == num_dates_s1:
                vh_idx, vv_idx = desc_vh, desc_vv

        vh_mat = s1_means[:, vh_idx]
        vv_mat = s1_means[:, vv_idx]
        rvi_list, cr_list = [], []
        for d in range(num_dates_s1):
            vh_db = vh_mat[:, d]
            vv_db = vv_mat[:, d]
            valid_pair = np.isfinite(vh_db) & np.isfinite(vv_db)

            vh_lin = np.power(10.0, np.clip(np.where(valid_pair, vh_db, -20.0), -35.0, 10.0) / 10.0)
            vv_lin = np.power(10.0, np.clip(np.where(valid_pair, vv_db, -15.0), -35.0, 10.0) / 10.0)

            rvi = np.where(valid_pair, (4.0 * vh_lin) / (vv_lin + vh_lin + 1e-6), np.nan)
            cr = np.where(valid_pair, vh_db - vv_db, np.nan)

            rvi_list.append(rvi)
            cr_list.append(cr)

        feat_names.extend([f"rvi_d{d}" for d in range(num_dates_s1)])
        feat_names.extend([f"cr_d{d}" for d in range(num_dates_s1)])

        rvi_arr = np.column_stack(rvi_list)
        cr_arr = np.column_stack(cr_list)

        rvi_max = _safe_nan_stat(rvi_arr, np.nanmax)
        rvi_min = _safe_nan_stat(rvi_arr, np.nanmin)
        s1_temporal_stats = np.column_stack([
            rvi_max, rvi_min, rvi_max - rvi_min, _safe_nan_stat(rvi_arr, np.nanmean),
            _safe_nan_stat(cr_arr, np.nanmax), _safe_nan_stat(cr_arr, np.nanmin), _safe_nan_stat(cr_arr, np.nanmean)
        ])
        feat_names.extend([
            "rvi_max", "rvi_min", "rvi_amp", "rvi_mean",
            "cr_max", "cr_min", "cr_mean"
        ])
        feats.append(np.hstack([rvi_arr, cr_arr, s1_temporal_stats]))

        # Physical SAR phenological dynamics: calendar Spring (DOY 90-150) vs Summer (DOY 165-230) rate-of-change
        if num_dates_s1 >= 4:
            spring_d = max(0, min(int(num_dates_s1 * 0.25), num_dates_s1 - 1))
            summer_d = max(0, min(int(num_dates_s1 * 0.60), num_dates_s1 - 1))
            if s1_doys is not None and len(s1_doys) == num_dates_s1:
                s1_doys_mod = np.mod(np.asarray(s1_doys, dtype=np.float64), 366.0)
                spring_cand = np.where((s1_doys_mod >= 90.0) & (s1_doys_mod <= 150.0))[0]
                summer_cand = np.where((s1_doys_mod >= 165.0) & (s1_doys_mod <= 230.0))[0]
                if len(spring_cand) > 0 and len(summer_cand) > 0:
                    spring_d = int(spring_cand[np.argmin(np.abs(s1_doys_mod[spring_cand] - 120.0))])
                    summer_d = int(summer_cand[np.argmin(np.abs(s1_doys_mod[summer_cand] - 200.0))])
            delta_vh = (vh_mat[:, summer_d] - vh_mat[:, spring_d]).reshape(-1, 1)
            delta_vv = (vv_mat[:, summer_d] - vv_mat[:, spring_d]).reshape(-1, 1)
            vh_amp = (_safe_nan_stat(vh_mat, np.nanmax) - _safe_nan_stat(vh_mat, np.nanmin)).reshape(-1, 1)
            feats.append(np.hstack([delta_vh, delta_vv, vh_amp]))
            feat_names.extend(["s1_delta_vh_spring_summer", "s1_delta_vv_spring_summer", "s1_vh_temporal_amp"])

        # Intra-object SAR texture / relative standard deviation
        if s1_stds is not None and s1_stds.shape[1] >= num_dates_s1 * 2:
            vh_intra_std_mean = _safe_nan_stat(s1_stds[:, vh_idx], np.nanmean).reshape(-1, 1)
            vv_intra_std_mean = _safe_nan_stat(s1_stds[:, vv_idx], np.nanmean).reshape(-1, 1)
            vh_intra_std_max = _safe_nan_stat(s1_stds[:, vh_idx], np.nanmax).reshape(-1, 1)
            feats.append(np.hstack([vh_intra_std_mean, vv_intra_std_mean, vh_intra_std_max]))
            feat_names.extend(["s1_vh_intra_std_mean", "s1_vv_intra_std_mean", "s1_vh_intra_std_max"])

    if nisar_means is not None and num_dates_nisar > 0:
        bpd = max(2, int(nisar_bands_per_date))
        nisar_rvi_list, nisar_cr_list, hh_db_list, hv_db_list = [], [], [], []
        for d in range(num_dates_nisar):
            base_idx = d * bpd
            hh_db = nisar_means[:, base_idx]
            hv_db = nisar_means[:, base_idx + 1]
            hh_db_list.append(hh_db)
            hv_db_list.append(hv_db)
            valid_n = np.isfinite(hh_db) & np.isfinite(hv_db)

            if bpd >= 3:
                rvi_l = nisar_means[:, base_idx + 2]
            else:
                hh_lin = np.power(10.0, np.clip(np.where(valid_n, hh_db, -15.0), -35.0, 10.0) / 10.0)
                hv_lin = np.power(10.0, np.clip(np.where(valid_n, hv_db, -20.0), -35.0, 10.0) / 10.0)
                rvi_l = np.where(valid_n, (4.0 * hv_lin) / (hh_lin + hv_lin + 1e-6), np.nan)
            cr_l = np.where(valid_n, hv_db - hh_db, np.nan)
            nisar_rvi_list.append(rvi_l)
            nisar_cr_list.append(cr_l)

        feat_names.extend([f"nisar_rvi_d{d}" for d in range(num_dates_nisar)])
        feat_names.extend([f"nisar_cr_d{d}" for d in range(num_dates_nisar)])

        nisar_rvi_arr = np.column_stack(nisar_rvi_list)
        nisar_cr_arr = np.column_stack(nisar_cr_list)
        hh_db_arr = np.column_stack(hh_db_list)
        hv_db_arr = np.column_stack(hv_db_list)

        n_rvi_max = _safe_nan_stat(nisar_rvi_arr, np.nanmax)
        n_rvi_min = _safe_nan_stat(nisar_rvi_arr, np.nanmin)
        nisar_temporal_stats = np.column_stack([
            n_rvi_max, n_rvi_min, n_rvi_max - n_rvi_min, _safe_nan_stat(nisar_rvi_arr, np.nanmean),
            _safe_nan_stat(nisar_cr_arr, np.nanmax), _safe_nan_stat(nisar_cr_arr, np.nanmin), _safe_nan_stat(nisar_cr_arr, np.nanmean)
        ])
        feat_names.extend([
            "nisar_rvi_max", "nisar_rvi_min", "nisar_rvi_amp", "nisar_rvi_mean",
            "nisar_cr_max", "nisar_cr_min", "nisar_cr_mean"
        ])
        feats.append(np.hstack([nisar_rvi_arr, nisar_cr_arr, nisar_temporal_stats]))

        if num_dates_nisar >= 2:
            spring_d = max(0, min(int(num_dates_nisar * 0.25), num_dates_nisar - 1))
            summer_d = max(0, min(int(num_dates_nisar * 0.65), num_dates_nisar - 1))
            if summer_d == spring_d and num_dates_nisar > 1:
                summer_d = num_dates_nisar - 1
            delta_hv_l = (hv_db_arr[:, summer_d] - hv_db_arr[:, spring_d]).reshape(-1, 1)
            delta_hh_l = (hh_db_arr[:, summer_d] - hh_db_arr[:, spring_d]).reshape(-1, 1)
            hv_amp_l = (_safe_nan_stat(hv_db_arr, np.nanmax) - _safe_nan_stat(hv_db_arr, np.nanmin)).reshape(-1, 1)
            feats.append(np.hstack([delta_hv_l, delta_hh_l, hv_amp_l]))
            feat_names.extend(["nisar_delta_hv_spring_summer", "nisar_delta_hh_spring_summer", "nisar_hv_temporal_amp"])

        if nisar_stds is not None and nisar_stds.shape[1] >= num_dates_nisar * bpd:
            hh_std_mean = _safe_nan_stat(nisar_stds[:, 0::bpd], np.nanmean).reshape(-1, 1)
            hv_std_mean = _safe_nan_stat(nisar_stds[:, 1::bpd], np.nanmean).reshape(-1, 1)
            feats.append(np.hstack([hh_std_mean, hv_std_mean]))
            feat_names.extend(["nisar_hh_intra_std_mean", "nisar_hv_intra_std_mean"])

        # Dual-frequency L-band (24 cm, NISAR) vs C-band (5.6 cm, Sentinel-1) canopy penetration features
        if s1_means is not None and num_dates_s1 > 0:
            s1_vh_all = vh_mat
            s1_vv_all = vv_mat
            c_vh_mean = _safe_nan_stat(s1_vh_all, np.nanmean)
            c_vv_mean = _safe_nan_stat(s1_vv_all, np.nanmean)
            l_hv_mean = _safe_nan_stat(hv_db_arr, np.nanmean)
            l_hh_mean = _safe_nan_stat(hh_db_arr, np.nanmean)
            dual_hv_vh = (l_hv_mean - c_vh_mean).reshape(-1, 1)
            dual_hh_vv = (l_hh_mean - c_vv_mean).reshape(-1, 1)
            dual_rvi_diff = (_safe_nan_stat(nisar_rvi_arr, np.nanmean) - _safe_nan_stat(rvi_arr, np.nanmean)).reshape(-1, 1)

            c_vh_p90 = _safe_nanpercentile_axis1(s1_vh_all, 90)
            c_vv_p90 = _safe_nanpercentile_axis1(s1_vv_all, 90)
            l_hv_p90 = _safe_nanpercentile_axis1(hv_db_arr, 90)
            l_hh_p90 = _safe_nanpercentile_axis1(hh_db_arr, 90)
            dual_hv_vh_p90 = (l_hv_p90 - c_vh_p90).reshape(-1, 1)
            dual_hh_vv_p90 = (l_hh_p90 - c_vv_p90).reshape(-1, 1)
            dual_rvi_p90 = (_safe_nanpercentile_axis1(nisar_rvi_arr, 90) - _safe_nanpercentile_axis1(rvi_arr, 90)).reshape(-1, 1)

            c_vh_dyn = c_vh_p90 - _safe_nanpercentile_axis1(s1_vh_all, 10)
            l_hv_dyn = l_hv_p90 - _safe_nanpercentile_axis1(hv_db_arr, 10)
            dual_hv_vh_dyn = (l_hv_dyn - c_vh_dyn).reshape(-1, 1)

            feats.append(np.hstack([
                dual_hv_vh, dual_hh_vv, dual_rvi_diff,
                dual_hv_vh_p90, dual_hh_vv_p90, dual_rvi_p90, dual_hv_vh_dyn
            ]))
            feat_names.extend([
                "dual_freq_hv_vh_diff_mean", "dual_freq_hh_vv_diff_mean", "dual_freq_rvi_l_minus_c",
                "dual_freq_hv_vh_diff_p90", "dual_freq_hh_vv_diff_p90", "dual_freq_rvi_l_minus_c_p90",
                "dual_freq_hv_vh_dyn_diff"
            ])

    arr_res = np.hstack(feats).astype(np.float32) if feats else np.zeros((N, 0), dtype=np.float32)
    return arr_res, feat_names


def _clean_label_noise(X: np.ndarray, y: np.ndarray, classes: np.ndarray, prune_pct: float = 0.02) -> np.ndarray:
    """
    Conservative MAD-based outlier filter per crop class to remove extreme label errors.
    Skips classes with <50 samples and only prunes points exceeding 5.0 * MAD above
    the per-class median distance, capped at `prune_pct`.
    """
    keep_mask = np.ones(len(y), dtype=bool)
    pruned_count = 0
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    med_global = np.median(X_clean, axis=0)
    q75, q25 = np.percentile(X_clean, [75, 25], axis=0)
    scale_global = np.maximum(q75 - q25, 1e-5)
    X_norm = (X_clean - med_global) / scale_global

    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) < 50:
            continue
        X_c = X_norm[idx]
        centroid = np.median(X_c, axis=0)
        dist = np.linalg.norm(X_c - centroid, axis=1)
        med_d = float(np.median(dist))
        mad_d = float(np.median(np.abs(dist - med_d)))
        sigma_rob = max(1.4826 * mad_d, 1e-6)
        cutoff = med_d + 5.0 * sigma_rob
        exceed_rel = np.where(dist > cutoff)[0]
        if len(exceed_rel) > 0:
            max_prune = max(1, int(len(idx) * prune_pct))
            if len(exceed_rel) > max_prune:
                order = np.argsort(-dist[exceed_rel])
                exceed_rel = exceed_rel[order[:max_prune]]
            outliers = idx[exceed_rel]
            keep_mask[outliers] = False
            pruned_count += len(outliers)
    if pruned_count > 0:
        print(f"    [LABEL FILTER] Pruned {pruned_count} extreme >5-MAD outlier samples (cap {prune_pct*100:.1f}% per class).")
    return keep_mask
# 2. UNIFIED MLP + XGBOOST FUSION ENSEMBLE CLASSIFIER
# =====================================================================

def _parse_mlp_weight(value) -> Union[str, float]:
    """Parse --mlp_weight argument ('auto' or a float in [0.0, 1.0])."""
    if isinstance(value, str) and value.strip().lower() == 'auto':
        return 'auto'
    try:
        w = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"Invalid --mlp_weight '{value}': expected 'auto' or a float in [0.0, 1.0]."
        )
    if not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise argparse.ArgumentTypeError(
            f"Invalid --mlp_weight '{value}': must be 'auto' or between 0.0 and 1.0."
        )
    return w


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax returning float32 probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    z = np.nan_to_num(z, nan=0.0, posinf=50.0, neginf=-50.0)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(z, -50.0, 50.0))
    denom = np.sum(exp_z, axis=1, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    return (exp_z / denom).astype(np.float32)


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE) as a fraction in [0, 1]."""
    n = len(y_true)
    if n == 0:
        return 0.0
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (confs >= bins[i]) & (confs <= bins[i + 1])
        else:
            mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def _xgb_raw_logits(xgb_model, X_imputed: np.ndarray, expected_n_classes: int) -> np.ndarray:
    """Extract raw uncalibrated margins/logits from XGBoost or fallback GBDT models."""
    if hasattr(xgb_model, 'get_booster'):
        try:
            margins = xgb_model.predict(X_imputed, output_margin=True)
            if isinstance(margins, np.ndarray) and margins.ndim == 2 and margins.shape[1] == expected_n_classes:
                return margins.astype(np.float64)
        except Exception:
            pass
    probs = np.clip(xgb_model.predict_proba(X_imputed), 1e-12, 1.0)
    return np.log(probs).astype(np.float64)


def _xgb_predict_proba_calibrated(
    xgb_model,
    X_imputed: np.ndarray,
    temperature: float,
    expected_n_classes: int
) -> np.ndarray:
    """Compute temperature-scaled probabilities for XGBoost or fallback GBDT models."""
    temp = max(float(temperature), 0.1)
    if abs(temp - 1.0) < 1e-6:
        return xgb_model.predict_proba(X_imputed)
    margins = _xgb_raw_logits(xgb_model, X_imputed, expected_n_classes)
    return _stable_softmax(margins / temp)


class TorchMLPClassifier:
    """PyTorch Deep Neural Network Classifier for Multimodal Crop Classification."""
    def __init__(
        self,
        hidden_layer_sizes=(512, 256, 128),
        max_iter=200,
        batch_size=256,
        lr=0.001,
        class_weights=None,
        all_classes=None,
        temperature: float = 1.2,
        random_state: int = 42,
        early_stopping_patience: int = 20,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.lr = lr
        self.class_weights = class_weights
        self.all_classes = all_classes
        self.temperature = max(float(temperature), 0.1)
        self.random_state = int(random_state)
        self.early_stopping_patience = int(early_stopping_patience)
        self.device = torch.device('cuda' if (HAS_TORCH and torch.cuda.is_available()) else 'cpu')
        self.model = None
        self.le = None
        self.classes_ = None

    def fit(self, X, y):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        seed = int(getattr(self, 'random_state', 42))
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.le = LabelEncoder()
        if self.all_classes is not None:
            self.le.fit(self.all_classes)
        else:
            self.le.fit(y)

        y_enc = self.le.transform(y)
        self.classes_ = self.le.classes_

        input_dim = X.shape[1]
        output_dim = len(self.classes_)

        layers = []
        in_dim = input_dim
        for h_dim in self.hidden_layer_sizes:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))

        self.model = nn.Sequential(*layers).to(self.device)

        if self.class_weights is not None and len(self.class_weights) == output_dim:
            weights_tensor = torch.tensor(self.class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights_tensor)
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.max_iter))

        # Internal 10% stratified validation split for early stopping when data allows
        patience = int(getattr(self, 'early_stopping_patience', 20))
        use_es = False
        X_tr, y_tr, X_val, y_val = X, y_enc, None, None
        _, cls_counts = np.unique(y_enc, return_counts=True)
        if patience > 0 and len(X) >= 100 and len(cls_counts) >= 2 and int(cls_counts.min()) >= 2:
            try:
                test_sz = max(int(round(0.10 * len(X))), len(cls_counts))
                if test_sz < int(0.45 * len(X)):
                    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_sz, random_state=seed)
                    tr_i, val_i = next(sss.split(X, y_enc))
                    X_tr, y_tr = X[tr_i], y_enc[tr_i]
                    X_val, y_val = X[val_i], y_enc[val_i]
                    use_es = True
            except Exception:
                use_es = False

        X_tensor = torch.tensor(X_tr, dtype=torch.float32)
        y_tensor = torch.tensor(y_tr, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        best_val_loss = float('inf')
        best_state = None
        no_improve = 0
        if use_es:
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
            y_val_t = torch.tensor(y_val, dtype=torch.long, device=self.device)

        self.model.train()
        for epoch in range(self.max_iter):
            for batch_x, batch_y in dataloader:
                if len(batch_x) < 2:
                    continue
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            scheduler.step()

            if use_es:
                self.model.eval()
                with torch.no_grad():
                    val_out = self.model(X_val_t)
                    val_loss = float(criterion(val_out, y_val_t).item())
                self.model.train()
                if np.isfinite(val_loss) and val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if use_es and best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self.model.eval()
        return self

    def predict_logits(self, X) -> np.ndarray:
        """Run batched inference and return raw unscaled logits of shape (N, C)."""
        self.model.eval()
        if len(X) == 0:
            n_out = len(self.classes_) if self.classes_ is not None else 0
            return np.zeros((0, n_out), dtype=np.float32)

        X_tensor = torch.tensor(X, dtype=torch.float32)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=min(max(len(X), 1), 4096), shuffle=False)

        logits_list = []
        with torch.no_grad():
            for (batch_x,) in dataloader:
                batch_x = batch_x.to(self.device)
                logits = self.model(batch_x).cpu().numpy()
                logits_list.append(logits)

        return np.vstack(logits_list).astype(np.float32)

    def predict_proba(self, X):
        if len(X) == 0:
            n_out = len(self.classes_) if self.classes_ is not None else 0
            return np.zeros((0, n_out), dtype=np.float32)
        logits = self.predict_logits(X)
        temp = max(float(getattr(self, 'temperature', 1.2)), 0.1)
        return _stable_softmax(logits.astype(np.float64) / temp)

    def predict(self, X):
        probs = self.predict_proba(X)
        preds_enc = np.argmax(probs, axis=1)
        return self.le.inverse_transform(preds_enc)


class EnsembleClassifier:
    """
    Unified Fusion Ensemble combining Deep PyTorch MLP and XGBoost GBDT via Soft Voting.
    Also supports single-branch pure MLP (`xgb_model=None`) or pure XGBoost (`mlp_model=None`).
    """
    def __init__(self, mlp_model, xgb_model, weight_mlp=0.65, temperature_mlp=None, temperature_xgb=1.0, all_classes=None):
        self.mlp_model = mlp_model
        self.xgb_model = xgb_model
        self.weight_mlp = float(weight_mlp)
        self.temperature_mlp = (
            max(float(temperature_mlp), 0.1)
            if temperature_mlp is not None
            else max(float(getattr(mlp_model, 'temperature', 1.2)), 0.1)
        )
        self.temperature_xgb = max(float(temperature_xgb), 0.1)
        self.auto_calibrated = False
        self.calibration_metrics = {}
        self.classes_ = np.asarray(all_classes) if all_classes is not None else None
        self.xgb_classes_ = None
        self.le = None
        self.imputer = SimpleImputer(strategy='mean')

    def fit(self, X, y, sample_weight_classes=None):
        X_sanitized = np.where(np.isfinite(X), X, np.nan)
        X_imputed = self.imputer.fit_transform(X_sanitized)
        X_imputed = np.nan_to_num(X_imputed, nan=0.0, posinf=0.0, neginf=0.0)

        le = getattr(self.mlp_model, 'le', None) if self.mlp_model is not None else None
        if self.mlp_model is not None:
            if hasattr(self.mlp_model, 'temperature'):
                self.mlp_model.temperature = self.temperature_mlp
            print("  [Fusion 1/2] Training PyTorch Deep MLP Model...")
            self.mlp_model.fit(X_imputed, y)
            self.classes_ = self.mlp_model.classes_
            le = self.mlp_model.le
        else:
            le = LabelEncoder()
            if self.classes_ is not None and len(self.classes_) > 0:
                le.fit(self.classes_)
            else:
                le.fit(y)
            self.classes_ = le.classes_
        self.le = le
        y_enc = le.transform(y)

        if self.xgb_model is not None:
            print("  [Fusion 2/2] Training XGBoost Gradient Boosted Trees Model...")
            self.xgb_classes_ = np.unique(y_enc)
            xgb_le = LabelEncoder()
            xgb_le.fit(self.xgb_classes_)
            y_xgb = xgb_le.transform(y_enc)

            # Align XGBoost sample weights with MLP square-root class weights so both models share
            # the exact same training class prior assumed by compute_dynamic_bayesian_priors
            sample_weight_xgb = None
            cw = getattr(self.mlp_model, 'class_weights', None) if self.mlp_model is not None else sample_weight_classes
            if cw is not None and len(cw) == len(self.classes_):
                cw_arr = np.asarray(cw, dtype=np.float32)
                sample_weight_xgb = cw_arr[y_enc]

            try:
                if sample_weight_xgb is not None:
                    self.xgb_model.fit(X_imputed, y_xgb, sample_weight=sample_weight_xgb)
                else:
                    self.xgb_model.fit(X_imputed, y_xgb)
            except Exception as e:
                print(f"  [WARNING] XGBoost fitting encountered an error: {e}. Falling back to HistGradientBoostingClassifier...")
                from sklearn.ensemble import HistGradientBoostingClassifier
                self.xgb_model = HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.08,
                    max_depth=7,
                    random_state=42
                )
                if sample_weight_xgb is not None:
                    self.xgb_model.fit(X_imputed, y_xgb, sample_weight=sample_weight_xgb)
                else:
                    self.xgb_model.fit(X_imputed, y_xgb)
        print("  [Fusion Complete] Ensemble successfully fitted.")
        return self

    def predict_proba(self, X):
        X_sanitized = np.where(np.isfinite(X), X, np.nan)
        X_imputed = self.imputer.transform(X_sanitized)
        X_imputed = np.nan_to_num(X_imputed, nan=0.0, posinf=0.0, neginf=0.0)

        has_mlp = self.mlp_model is not None
        has_xgb = self.xgb_model is not None
        n_classes = len(self.classes_)

        p_mlp = self.mlp_model.predict_proba(X_imputed) if has_mlp else None
        p_xgb = None
        if has_xgb:
            t_xgb = getattr(self, 'temperature_xgb', 1.0)
            p_xgb_raw = _xgb_predict_proba_calibrated(
                self.xgb_model, X_imputed, t_xgb, len(self.xgb_classes_)
            )
            p_xgb = np.zeros((X.shape[0], n_classes), dtype=np.float32)
            p_xgb[:, self.xgb_classes_] = p_xgb_raw

        if has_mlp and has_xgb:
            return self.weight_mlp * p_mlp + (1.0 - self.weight_mlp) * p_xgb
        elif has_mlp:
            return p_mlp
        elif has_xgb:
            return p_xgb
        raise RuntimeError("EnsembleClassifier has neither mlp_model nor xgb_model.")

    def predict(self, X):
        p = self.predict_proba(X)
        preds_enc = np.argmax(p, axis=1)
        le = getattr(self, 'le', None) or (getattr(self.mlp_model, 'le', None) if self.mlp_model is not None else None)
        if le is not None:
            return le.inverse_transform(preds_enc)
        return self.classes_[preds_enc]


def _calibrate_fusion_ensemble(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    seg_ids: np.ndarray,
    all_classes: np.ndarray,
    n_jobs: int = 4,
    val_fraction: float = 0.15,
    mlp_max_iter: int = 200,
    xgb_n_estimators: int = 350,
    random_state: int = 42,
) -> Tuple[float, float, float, Dict]:
    """
    Jointly optimize scalar MLP fusion weight `w` and model temperatures `(T_mlp, T_xgb)`
    by minimizing log-loss on an internal parcel-grouped validation split carved strictly
    from `learn` samples (leaving `control` completely untouched).
    """
    fallback = (0.65, 1.2, 1.0, {'calibrated': False, 'mode': 'fallback', 'weight_mlp': 0.65, 'temperature_mlp': 1.2, 'temperature_xgb': 1.0})

    if not HAS_SCIPY_OPTIMIZE or minimize is None:
        print("    [WARNING] scipy.optimize.minimize unavailable; falling back to fixed fusion (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'scipy_unavailable'}

    n_total = len(y_raw)
    if n_total < 200 or len(all_classes) < 2:
        print(f"    [WARNING] Insufficient samples ({n_total}) or classes ({len(all_classes)}) for auto-calibration; using fixed fallback.")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'insufficient_total_samples'}

    print("  [Auto-Calibration] Optimizing fusion (w, T_mlp, T_xgb) on internal validation split within learn...")

    seg_arr = np.asarray(seg_ids) if seg_ids is not None else np.arange(n_total)
    has_duplicate_groups = len(np.unique(seg_arr)) < n_total

    # Protect rare classes (<2 samples, or <2 distinct segments when grouped) by pinning them strictly to cal_train
    forced_train_mask = np.zeros(n_total, dtype=bool)
    for c in all_classes:
        c_mask = (y_raw == c)
        if has_duplicate_groups:
            c_groups = np.unique(seg_arr[c_mask])
            if len(c_groups) < 2:
                forced_train_mask |= np.isin(seg_arr, c_groups)
        else:
            if int(np.sum(c_mask)) < 2:
                forced_train_mask |= c_mask

    splittable_idx = np.where(~forced_train_mask)[0]
    forced_idx = np.where(forced_train_mask)[0]

    if len(splittable_idx) < 120 or len(np.unique(y_raw[splittable_idx])) < 2:
        print("    [WARNING] Too few splittable samples after rare-class protection; using fixed fallback (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'insufficient_splittable_samples'}

    split_mode = "stratified_group" if has_duplicate_groups else "stratified"
    tr_rel, val_rel = None, None
    try:
        if has_duplicate_groups:
            n_splits = max(2, min(10, int(round(1.0 / val_fraction))))
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            best_diff = float('inf')
            for cand_tr, cand_val in sgkf.split(X_raw[splittable_idx], y_raw[splittable_idx], groups=seg_arr[splittable_idx]):
                if len(cand_val) == 0 or len(cand_tr) == 0:
                    continue
                frac = len(cand_val) / len(splittable_idx)
                diff = abs(frac - val_fraction)
                if diff < best_diff:
                    best_diff = diff
                    tr_rel, val_rel = cand_tr, cand_val
        else:
            n_splittable_classes = len(np.unique(y_raw[splittable_idx]))
            min_test_cnt = max(int(round(val_fraction * len(splittable_idx))), n_splittable_classes)
            if min_test_cnt >= int(0.45 * len(splittable_idx)):
                raise ValueError("splittable pool too small for stratified class coverage")
            test_arg = min_test_cnt if min_test_cnt > int(round(val_fraction * len(splittable_idx))) else val_fraction
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_arg, random_state=random_state)
            tr_rel, val_rel = next(sss.split(X_raw[splittable_idx], y_raw[splittable_idx]))
    except Exception as e:
        print(f"    [WARNING] Auto-calibration split failed ({e}); using fixed fallback (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': f'split_failed: {e}'}

    if tr_rel is None or val_rel is None:
        print("    [WARNING] Empty auto-calibration fold; using fixed fallback (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'empty_fold'}

    cal_tr_idx = np.concatenate([forced_idx, splittable_idx[tr_rel]])
    cal_val_idx = splittable_idx[val_rel]

    # Ensure every class present in splittable pool keeps at least 1 sample in cal_tr_idx
    missing_in_tr = set(np.unique(y_raw)) - set(np.unique(y_raw[cal_tr_idx]))
    if missing_in_tr:
        move_mask = np.isin(y_raw[cal_val_idx], list(missing_in_tr))
        cal_tr_idx = np.concatenate([cal_tr_idx, cal_val_idx[move_mask]])
        cal_val_idx = cal_val_idx[~move_mask]

    if len(cal_val_idx) < 100 or len(np.unique(y_raw[cal_val_idx])) < 2:
        print(f"    [WARNING] Validation fold too small ({len(cal_val_idx)} samples); using fixed fallback (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'val_fold_too_small', 'n_val': int(len(cal_val_idx))}

    X_cal_tr, y_cal_tr = X_raw[cal_tr_idx], y_raw[cal_tr_idx]
    X_cal_val, y_cal_val = X_raw[cal_val_idx], y_raw[cal_val_idx]

    # Strict leak-free preprocessing fitted ONLY on cal_train
    cal_keep = _clean_label_noise(X_cal_tr, y_cal_tr, all_classes, prune_pct=0.02)
    X_cal_tr, y_cal_tr = X_cal_tr[cal_keep], y_cal_tr[cal_keep]

    # Sanitize non-finite values and impute BEFORE StandardScaler so Inf/NaN never corrupt scaler stats
    cal_imp = SimpleImputer(strategy='mean')
    X_cal_tr_imp = cal_imp.fit_transform(np.where(np.isfinite(X_cal_tr), X_cal_tr, np.nan))
    X_cal_val_imp = cal_imp.transform(np.where(np.isfinite(X_cal_val), X_cal_val, np.nan))

    cal_scaler = StandardScaler()
    X_cal_tr_s = np.nan_to_num(cal_scaler.fit_transform(X_cal_tr_imp), nan=0.0, posinf=0.0, neginf=0.0)
    X_cal_val_s = np.nan_to_num(cal_scaler.transform(X_cal_val_imp), nan=0.0, posinf=0.0, neginf=0.0)

    print(f"    Split ({split_mode}): cal_train={len(y_cal_tr)} | cal_val={len(y_cal_val)} samples")

    cal_class_weights = _calculate_class_weights(y_cal_tr, all_classes)
    cal_mlp = TorchMLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        max_iter=mlp_max_iter,
        batch_size=256,
        lr=0.001,
        class_weights=cal_class_weights,
        all_classes=all_classes,
        temperature=1.2
    )
    cal_mlp.fit(X_cal_tr_s, y_cal_tr)

    y_cal_tr_enc = cal_mlp.le.transform(y_cal_tr)
    y_cal_val_enc = cal_mlp.le.transform(y_cal_val)
    n_total_classes = len(cal_mlp.classes_)
    class_labels_idx = list(range(n_total_classes))

    cal_xgb_classes = np.unique(y_cal_tr_enc)
    cal_xgb_le = LabelEncoder()
    cal_xgb_le.fit(cal_xgb_classes)
    y_cal_tr_xgb = cal_xgb_le.transform(y_cal_tr_enc)
    cal_sample_weight_xgb = cal_class_weights[y_cal_tr_enc]

    if HAS_XGBOOST:
        cal_xgb = xgb.XGBClassifier(
            n_estimators=xgb_n_estimators,
            max_depth=7,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method='hist',
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric='mlogloss'
        )
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        cal_xgb = HistGradientBoostingClassifier(
            max_iter=min(xgb_n_estimators, 300),
            learning_rate=0.08,
            max_depth=7,
            random_state=random_state
        )

    try:
        cal_xgb.fit(X_cal_tr_s, y_cal_tr_xgb, sample_weight=cal_sample_weight_xgb)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        cal_xgb = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_depth=7,
            random_state=random_state
        )
        cal_xgb.fit(X_cal_tr_s, y_cal_tr_xgb, sample_weight=cal_sample_weight_xgb)

    z_mlp_val = cal_mlp.predict_logits(X_cal_val_s).astype(np.float64)
    m_xgb_val = _xgb_raw_logits(cal_xgb, X_cal_val_s, len(cal_xgb_classes))

    def _blend_probs(w_val: float, t_mlp: float, t_xgb: float) -> np.ndarray:
        pm = _stable_softmax(z_mlp_val / max(float(t_mlp), 0.1)).astype(np.float64)
        px_sub = _stable_softmax(m_xgb_val / max(float(t_xgb), 0.1)).astype(np.float64)
        px = np.zeros_like(pm)
        px[:, cal_xgb_classes] = px_sub
        p = np.clip(float(w_val) * pm + (1.0 - float(w_val)) * px, 1e-12, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)
        return p

    # Individual model accuracy diagnostics
    p_mlp_base = _stable_softmax(z_mlp_val / 1.2)
    p_xgb_sub_base = _stable_softmax(m_xgb_val / 1.0)
    p_xgb_base = np.zeros_like(p_mlp_base)
    p_xgb_base[:, cal_xgb_classes] = p_xgb_sub_base
    mlp_oa = float(accuracy_score(y_cal_val_enc, np.argmax(p_mlp_base, axis=1)) * 100.0)
    xgb_oa = float(accuracy_score(y_cal_val_enc, np.argmax(p_xgb_base, axis=1)) * 100.0)

    val_sample_weights = cal_class_weights[y_cal_val_enc]

    # Baseline fixed (0.65, 1.2, 1.0) metrics on cal_val
    p_base = _blend_probs(0.65, 1.2, 1.0)
    base_ll = float(log_loss(y_cal_val_enc, p_base, labels=class_labels_idx, sample_weight=val_sample_weights))
    base_preds = np.argmax(p_base, axis=1)
    base_oa = float(accuracy_score(y_cal_val_enc, base_preds) * 100.0)
    base_mf1 = float(f1_score(y_cal_val_enc, base_preds, average='macro', zero_division=0) * 100.0)
    base_ece = float(_compute_ece(p_base, y_cal_val_enc) * 100.0)

    # Optimize (w, T_mlp, T_xgb) via L-BFGS-B across two starting points
    bounds = [(0.15, 0.85), (0.6, 1.8), (0.6, 1.8)]

    def _objective(params):
        p = _blend_probs(params[0], params[1], params[2])
        return float(log_loss(y_cal_val_enc, p, labels=class_labels_idx, sample_weight=val_sample_weights))

    best_params = None
    best_loss = float('inf')
    for x0 in ([0.65, 1.2, 1.1], [0.50, 1.4, 1.2]):
        try:
            res = minimize(_objective, x0=x0, bounds=bounds, method='L-BFGS-B')
            cand_loss = float(res.fun)
            if np.isfinite(cand_loss) and cand_loss < best_loss:
                best_loss = cand_loss
                best_params = [float(v) for v in res.x]
        except Exception:
            continue

    del cal_mlp, cal_xgb
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if best_params is None:
        print("    [WARNING] L-BFGS-B optimization failed; reverting to fixed fallback (0.65 / T=1.2, 1.0).")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'optimizer_failed'}

    w_opt, tm_opt, tx_opt = best_params
    p_cal = _blend_probs(w_opt, tm_opt, tx_opt)
    cal_ll = float(log_loss(y_cal_val_enc, p_cal, labels=class_labels_idx, sample_weight=val_sample_weights))
    cal_preds = np.argmax(p_cal, axis=1)
    cal_oa = float(accuracy_score(y_cal_val_enc, cal_preds) * 100.0)
    cal_mf1 = float(f1_score(y_cal_val_enc, cal_preds, average='macro', zero_division=0) * 100.0)
    cal_ece = float(_compute_ece(p_cal, y_cal_val_enc) * 100.0)

    if not np.isfinite(cal_ll) or cal_ll > base_ll + 1e-6:
        print(f"    [WARNING] Calibrated LogLoss ({cal_ll:.4f}) did not improve baseline ({base_ll:.4f}); reverting to fixed fallback.")
        return fallback[0], fallback[1], fallback[2], {**fallback[3], 'reason': 'no_logloss_improvement'}

    print(f"    Individual cal_val OA  : MLP={mlp_oa:.2f}% | XGB={xgb_oa:.2f}%")
    print(f"    Baseline (0.65/1.2/1.0): OA={base_oa:.2f}% | Macro-F1={base_mf1:.2f}% | LogLoss={base_ll:.4f} | ECE={base_ece:.2f}%")
    print(f"    Calibrated ({w_opt:.2f}/{tm_opt:.2f}/{tx_opt:.2f}): OA={cal_oa:.2f}% | Macro-F1={cal_mf1:.2f}% | LogLoss={cal_ll:.4f} | ECE={cal_ece:.2f}%")
    print(f"    [OK] Learned fusion params -> weight_mlp={w_opt:.3f}, weight_xgb={1.0 - w_opt:.3f}, T_mlp={tm_opt:.2f}, T_xgb={tx_opt:.2f}")

    cal_summary = {
        'calibrated': True,
        'mode': 'auto',
        'split_mode': split_mode,
        'n_train': int(len(y_cal_tr)),
        'n_val': int(len(y_cal_val)),
        'weight_mlp': float(w_opt),
        'temperature_mlp': float(tm_opt),
        'temperature_xgb': float(tx_opt),
        'mlp_val_oa': mlp_oa,
        'xgb_val_oa': xgb_oa,
        'baseline': {'oa': base_oa, 'macro_f1': base_mf1, 'logloss': base_ll, 'ece': base_ece},
        'calibrated_metrics': {'oa': cal_oa, 'macro_f1': cal_mf1, 'logloss': cal_ll, 'ece': cal_ece},
    }
    return float(w_opt), float(tm_opt), float(tx_opt), cal_summary

# =====================================================================
# Register model classes in __main__ and legacy namespaces for unpickling
# =====================================================================
import sys
current_mod = sys.modules.get(__name__)
if current_mod:
    sys.modules['1_classify_MLPXGB_presto_hybrid_S1S2'] = current_mod
    sys.modules['classifier_mlpxgb_presto'] = current_mod
    sys.modules['classifier_mlpxgb_presto_S1S2'] = current_mod

main_mod = sys.modules.get('__main__')
if main_mod:
    setattr(main_mod, 'EnsembleClassifier', EnsembleClassifier)
    setattr(main_mod, 'TorchMLPClassifier', TorchMLPClassifier)


# =====================================================================
# 3. MULTIMODAL PRESTO EMBEDDINGS (S1 + S2)
# =====================================================================


def _aggregate_monthly_for_presto(
    series_tensor: torch.Tensor,
    months_tensor: torch.Tensor,
    doys: Optional[np.ndarray] = None,
    min_len: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[np.ndarray]]:
    """
    Compresses dense multi-date satellite series (B, T, C) into sequential monthly
    composites (B, M, C) while preserving chronological year progression (e.g. Oct..Dec -> Jan..Sep).
    Returns inputs unchanged if T <= min_len or if months are already unique per timestep.
    """
    B, T, C = series_tensor.shape
    if months_tensor is None or months_tensor.ndim != 1 or len(months_tensor) != T or T <= min_len:
        return series_tensor, months_tensor, doys

    m_list = [int(m) % 12 for m in months_tensor.detach().cpu().tolist()]
    groups: List[Tuple[int, List[int]]] = []
    for t_idx, m_val in enumerate(m_list):
        if groups and groups[-1][0] == m_val:
            groups[-1][1].append(t_idx)
        else:
            groups.append((m_val, [t_idx]))

    if len(groups) >= T:
        return series_tensor, months_tensor, doys

    out_chunks = []
    out_months = []
    out_doys = []
    for m_val, idxs in groups:
        sub = series_tensor[:, idxs, :]  # (B, k, C)
        valid = torch.isfinite(sub) & (torch.abs(sub) > 1e-8)
        cnt = valid.sum(dim=1)  # (B, C)
        summed = torch.where(valid, sub, torch.zeros_like(sub)).sum(dim=1)
        mean_m = torch.where(cnt > 0, summed / torch.clamp(cnt.to(sub.dtype), min=1.0), torch.zeros_like(summed))
        out_chunks.append(mean_m.unsqueeze(1))
        out_months.append(m_val)
        if doys is not None and len(doys) == T:
            d_sub = np.asarray(doys[idxs], dtype=np.float64)
            out_doys.append(float(np.nanmean(d_sub)) if np.any(np.isfinite(d_sub)) else float('nan'))

    series_out = torch.cat(out_chunks, dim=1)
    months_out = torch.tensor(out_months, dtype=torch.long, device=months_tensor.device)
    doys_out = np.asarray(out_doys, dtype=np.float32) if out_doys else doys
    return series_out, months_out, doys_out


def _fit_months_length(months_tensor: torch.Tensor, T: int, device) -> torch.Tensor:
    """Truncates or pads a 1D month tensor to exact length T on the target device."""
    if months_tensor.ndim == 1:
        mt = months_tensor.to(device=device, dtype=torch.long)
        if len(mt) > T:
            return mt[:T]
        if len(mt) < T:
            pad_val = int(mt[-1].item()) if len(mt) > 0 else 0
            pad = torch.full((T - len(mt),), pad_val, dtype=torch.long, device=device)
            return torch.cat([mt, pad])
        return mt
    return months_tensor.to(device=device, dtype=torch.long)


class PrestoMultimodalExtractor:
    """Computes 128-dimensional Presto foundation embeddings for multi-temporal S1 and S2 series, including true joint multimodal fusion."""
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.weights_path = presto_dir / "default_model.pt"
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Presto model weights not found at {self.weights_path}")
        
        try:
            import presto_model as single_file_presto
        except ImportError:
            import single_file_presto
        self._presto_mod = single_file_presto
        self.model = single_file_presto.Presto.construct(max_sequence_length=120)
        state_dict = torch.load(self.weights_path, map_location=self.device)
        state_dict.pop('encoder.pos_embed', None)
        state_dict.pop('decoder.pos_embed', None)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def _ensure_sequence_length(self, seq_len: int):
        """Dynamically expands sinusoidal positional embeddings if a dense 6-day S1 stack exceeds current max_sequence_length."""
        cur_max = self.model.encoder.pos_embed.shape[1]
        if seq_len > cur_max:
            pos_dim = self.model.encoder.pos_embed.shape[-1]
            new_pos = self._presto_mod.get_sinusoid_encoding_table(seq_len + 16, pos_dim).unsqueeze(0).to(self.device)
            self.model.encoder.pos_embed = nn.Parameter(new_pos, requires_grad=False)
            self.model.encoder.max_sequence_length = seq_len + 16

    def _encode_safe(
        self,
        x: torch.Tensor,
        dw: torch.Tensor,
        latlons: torch.Tensor,
        mask: torch.Tensor,
        month: torch.Tensor,
    ) -> torch.Tensor:
        """
        Runs Presto encoder safely when samples within a batch have different numbers of
        masked (missing/NaN) timesteps. Avoids `mask_tokens` assertion errors
        (`summed.max() == summed.min()`) by grouping identical mask counts into sub-batches.
        Fast-paths homogeneous batches with a single encoder forward pass.
        """
        B = x.shape[0]
        if B == 0:
            return torch.empty((0, self.model.encoder.embedding_size), dtype=torch.float32, device=self.device)

        counts = torch.zeros(B, dtype=torch.long, device=self.device)
        for channel_group, channel_idxs in self.model.encoder.band_groups.items():
            idx_slice = slice(0, 1) if channel_group == "SRTM" else slice(None)
            grp_m = torch.max(mask[:, idx_slice, channel_idxs], dim=-1)[0]
            counts += (grp_m > 0.5).sum(dim=1).long()
        counts += (dw == 9).sum(dim=1).long()

        if counts.min() == counts.max():
            return self.model.encoder(
                x=x,
                dynamic_world=dw,
                latlons=latlons,
                mask=mask,
                month=month,
                eval_task=True,
            )

        out = None
        for c_val in torch.unique(counts):
            sub_idx = torch.nonzero(counts == c_val, as_tuple=False).reshape(-1)
            sub_feat = self.model.encoder(
                x=x[sub_idx],
                dynamic_world=dw[sub_idx],
                latlons=latlons[sub_idx],
                mask=mask[sub_idx],
                month=month[sub_idx],
                eval_task=True,
            )
            if out is None:
                out = torch.empty((B, sub_feat.shape[-1]), dtype=sub_feat.dtype, device=sub_feat.device)
            out[sub_idx] = sub_feat
        return out

    def get_joint_embeddings(
        self,
        batch_s1_vv_vh: Optional[torch.Tensor],
        batch_s2_9bands: Optional[torch.Tensor],
        batch_latlons: torch.Tensor,
        months_tensor: torch.Tensor,
        chunk_size: int = 4096,
        s1_doys: Optional[np.ndarray] = None,
        s2_doys: Optional[np.ndarray] = None,
        s1_months: Optional[torch.Tensor] = None,
        s2_months: Optional[torch.Tensor] = None,
        aggregate_monthly: bool = True,
    ) -> np.ndarray:
        """
        Computes true multimodal joint cross-attention embeddings across S1 + S2 simultaneously.
        Aggregates dense (>14 step) 6-day stacks into chronological monthly composites when enabled,
        then interpolates optical observations onto the primary temporal backbone.
        """
        if batch_s1_vv_vh is None and batch_s2_9bands is None:
            raise ValueError("At least one modality (S1 or S2) must be present.")

        if aggregate_monthly:
            if batch_s1_vv_vh is not None and batch_s1_vv_vh.shape[1] > 14:
                t1_orig = batch_s1_vv_vh.shape[1]
                m_s1 = s1_months if (s1_months is not None and len(s1_months) == t1_orig) else (months_tensor if len(months_tensor) == t1_orig else None)
                if m_s1 is not None:
                    batch_s1_vv_vh, m_s1_agg, s1_doys_agg = _aggregate_monthly_for_presto(batch_s1_vv_vh, m_s1, doys=s1_doys, min_len=14)
                    if s1_doys_agg is not None:
                        s1_doys = s1_doys_agg
                    s1_months = m_s1_agg
                    if len(months_tensor) == t1_orig:
                        months_tensor = m_s1_agg
            if batch_s2_9bands is not None and batch_s2_9bands.shape[1] > 14:
                t2_orig = batch_s2_9bands.shape[1]
                m_s2 = s2_months if (s2_months is not None and len(s2_months) == t2_orig) else (months_tensor if len(months_tensor) == t2_orig else None)
                if m_s2 is not None:
                    batch_s2_9bands, m_s2_agg, s2_doys_agg = _aggregate_monthly_for_presto(batch_s2_9bands, m_s2, doys=s2_doys, min_len=14)
                    if s2_doys_agg is not None:
                        s2_doys = s2_doys_agg
                    s2_months = m_s2_agg
                    if batch_s1_vv_vh is None or batch_s2_9bands.shape[1] > batch_s1_vv_vh.shape[1]:
                        months_tensor = m_s2_agg

        if batch_s1_vv_vh is not None and batch_s2_9bands is not None:
            B = batch_s1_vv_vh.shape[0]
            T = max(batch_s1_vv_vh.shape[1], batch_s2_9bands.shape[1])
        elif batch_s1_vv_vh is not None:
            B, T, _ = batch_s1_vv_vh.shape
        else:
            B, T, _ = batch_s2_9bands.shape

        if B > chunk_size:
            out_list = []
            for i in range(0, B, chunk_size):
                end_i = min(i + chunk_size, B)
                s1_sub = batch_s1_vv_vh[i:end_i] if batch_s1_vv_vh is not None else None
                s2_sub = batch_s2_9bands[i:end_i] if batch_s2_9bands is not None else None
                ll_sub = batch_latlons[i:end_i]
                out_chunk = self.get_joint_embeddings(
                    s1_sub, s2_sub, ll_sub, months_tensor,
                    chunk_size=chunk_size, s1_doys=s1_doys, s2_doys=s2_doys,
                    s1_months=s1_months, s2_months=s2_months, aggregate_monthly=False
                )
                out_list.append(out_chunk)
            return np.concatenate(out_list, axis=0)

        self._ensure_sequence_length(T)
        x = torch.zeros(B, T, 17, dtype=torch.float32, device=self.device)
        mask = torch.ones(B, T, 17, dtype=torch.float32, device=self.device)

        if batch_s1_vv_vh is not None:
            s1_dev = batch_s1_vv_vh.to(self.device)
            s1_fin = torch.isfinite(s1_dev)
            s1_dev_clean = torch.nan_to_num(s1_dev, nan=0.0, posinf=0.0, neginf=0.0)
            s1_t = s1_dev_clean.shape[1]
            if s1_t == T:
                s1_aligned = s1_dev_clean
                s1_obs_t = torch.all(s1_fin, dim=2)
            elif s1_t > 1 and T > 1:
                s1_aligned = torch.nn.functional.interpolate(
                    s1_dev_clean.permute(0, 2, 1), size=T, mode='linear', align_corners=True
                ).permute(0, 2, 1)
                s1_obs_t = torch.nn.functional.interpolate(
                    torch.all(s1_fin, dim=2).unsqueeze(1).float(), size=T, mode='nearest'
                ).squeeze(1) > 0.5
            else:
                s1_aligned = s1_dev_clean[:, :min(T, s1_t), :]
                s1_obs_t = torch.all(s1_fin[:, :min(T, s1_t), :], dim=2)
            t_s1 = s1_aligned.shape[1]
            x[:, :t_s1, 0] = s1_aligned[:, :t_s1, 0]
            x[:, :t_s1, 1] = s1_aligned[:, :t_s1, 1]
            obs_s1_mask = torch.where(s1_obs_t[:, :t_s1], 0.0, 1.0)
            mask[:, :t_s1, 0] = obs_s1_mask
            mask[:, :t_s1, 1] = obs_s1_mask

        if batch_s2_9bands is not None:
            s2_dev = batch_s2_9bands.to(self.device)
            s2_fin = torch.all(torch.isfinite(s2_dev), dim=2) & torch.any(torch.abs(torch.nan_to_num(s2_dev, nan=0.0)) > 1e-8, dim=2)
            s2_dev_clean = torch.nan_to_num(s2_dev, nan=0.0, posinf=0.0, neginf=0.0)
            s2_t = s2_dev_clean.shape[1]
            s2_valid_time_mask = None
            if (
                s1_doys is not None
                and s2_doys is not None
                and len(s1_doys) == T
                and len(s2_doys) == s2_t
                and s2_t >= 2
            ):
                s1_d_arr = np.asarray(s1_doys, dtype=np.float32)
                s2_d_arr = np.asarray(s2_doys, dtype=np.float32)
                if np.all(np.diff(s2_d_arr) > 0):
                    idx_right = np.clip(np.searchsorted(s2_d_arr, s1_d_arr, side='right'), 1, s2_t - 1)
                    idx_left = idx_right - 1
                    d_left = s2_d_arr[idx_left]
                    d_right = s2_d_arr[idx_right]
                    alpha = np.clip((s1_d_arr - d_left) / np.maximum(d_right - d_left, 1.0), 0.0, 1.0)

                    idx_l_t = torch.as_tensor(idx_left, dtype=torch.long, device=self.device)
                    idx_r_t = torch.as_tensor(idx_right, dtype=torch.long, device=self.device)
                    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=self.device).view(1, T, 1)

                    s2_aligned = (1.0 - alpha_t) * s2_dev_clean[:, idx_l_t, :] + alpha_t * s2_dev_clean[:, idx_r_t, :]
                    s2_obs_pix = s2_fin[:, idx_l_t] & s2_fin[:, idx_r_t]
                    in_opt_window = (s1_d_arr >= (s2_d_arr[0] - 25.0)) & (s1_d_arr <= (s2_d_arr[-1] + 25.0))
                    if np.any(in_opt_window):
                        s2_valid_time_mask = torch.as_tensor(in_opt_window, dtype=torch.bool, device=self.device)
                else:
                    s2_aligned = torch.nn.functional.interpolate(
                        s2_dev_clean.permute(0, 2, 1), size=T, mode='linear', align_corners=True
                    ).permute(0, 2, 1)
                    s2_obs_pix = torch.nn.functional.interpolate(
                        s2_fin.unsqueeze(1).float(), size=T, mode='nearest'
                    ).squeeze(1) > 0.5
            elif s2_t == T:
                s2_aligned = s2_dev_clean
                s2_obs_pix = s2_fin
            elif s2_t > 1 and T > 1:
                s2_aligned = torch.nn.functional.interpolate(
                    s2_dev_clean.permute(0, 2, 1), size=T, mode='linear', align_corners=True
                ).permute(0, 2, 1)
                s2_obs_pix = torch.nn.functional.interpolate(
                    s2_fin.unsqueeze(1).float(), size=T, mode='nearest'
                ).squeeze(1) > 0.5
            else:
                s2_aligned = s2_dev_clean[:, :min(T, s2_t), :]
                s2_obs_pix = s2_fin[:, :min(T, s2_t)]

            t_s2 = s2_aligned.shape[1]
            b2 = s2_aligned[:, :t_s2, 0]
            b3 = s2_aligned[:, :t_s2, 1]
            b4 = s2_aligned[:, :t_s2, 2]
            b5 = s2_aligned[:, :t_s2, 3]
            b6 = s2_aligned[:, :t_s2, 4]
            b7 = s2_aligned[:, :t_s2, 5]
            b8a = s2_aligned[:, :t_s2, 6]
            b11 = s2_aligned[:, :t_s2, 7]
            b12 = s2_aligned[:, :t_s2, 8]
            ndvi = (b8a - b4) / (b8a + b4 + 1e-6)

            x[:, :t_s2, 2] = b2
            x[:, :t_s2, 3] = b3
            x[:, :t_s2, 4] = b4
            x[:, :t_s2, 5] = b5
            x[:, :t_s2, 6] = b6
            x[:, :t_s2, 7] = b7
            x[:, :t_s2, 9] = b8a
            x[:, :t_s2, 10] = b11
            x[:, :t_s2, 11] = b12
            x[:, :t_s2, 16] = ndvi

            opt_channels = [2, 3, 4, 5, 6, 7, 9, 10, 11, 16]
            eff_obs = s2_obs_pix[:, :t_s2]
            if s2_valid_time_mask is not None:
                eff_obs = eff_obs & s2_valid_time_mask[:t_s2].unsqueeze(0)
            opt_mask_val = torch.where(eff_obs, 0.0, 1.0)
            for c_idx in opt_channels:
                mask[:, :t_s2, c_idx] = opt_mask_val

        dw = torch.ones(B, T, dtype=torch.long, device=self.device) * 9
        if months_tensor.ndim == 1:
            m_slice = _fit_months_length(months_tensor, T, self.device)
            month = m_slice.unsqueeze(0).expand(B, -1)
        else:
            month = months_tensor.to(self.device)

        with torch.no_grad():
            features = self._encode_safe(
                x,
                dw,
                batch_latlons.to(self.device),
                mask,
                month,
            )
        return features.cpu().numpy()

    def get_s1_embeddings(self, batch_s1_vv_vh: torch.Tensor, batch_latlons: torch.Tensor, months_tensor: torch.Tensor, chunk_size: int = 4096, aggregate_monthly: bool = True) -> np.ndarray:
        if aggregate_monthly and batch_s1_vv_vh.shape[1] > 14 and len(months_tensor) == batch_s1_vv_vh.shape[1]:
            batch_s1_vv_vh, months_tensor, _ = _aggregate_monthly_for_presto(batch_s1_vv_vh, months_tensor, min_len=14)
        B, T, _ = batch_s1_vv_vh.shape
        if B > chunk_size:
            out_list = []
            for i in range(0, B, chunk_size):
                end_i = min(i + chunk_size, B)
                out_chunk = self.get_s1_embeddings(batch_s1_vv_vh[i:end_i], batch_latlons[i:end_i], months_tensor, chunk_size=chunk_size, aggregate_monthly=False)
                out_list.append(out_chunk)
            return np.concatenate(out_list, axis=0)

        self._ensure_sequence_length(T)
        s1_dev = batch_s1_vv_vh.to(self.device)
        s1_fin = torch.all(torch.isfinite(s1_dev), dim=2)
        s1_clean = torch.nan_to_num(s1_dev, nan=0.0, posinf=0.0, neginf=0.0)

        x = torch.zeros(B, T, 17, dtype=torch.float32, device=self.device)
        x[:, :, 0] = s1_clean[:, :, 0] # VV
        x[:, :, 1] = s1_clean[:, :, 1] # VH

        mask = torch.ones(B, T, 17, dtype=torch.float32, device=self.device)
        obs_mask = torch.where(s1_fin, 0.0, 1.0)
        mask[:, :, 0] = obs_mask
        mask[:, :, 1] = obs_mask

        dw = torch.ones(B, T, dtype=torch.long, device=self.device) * 9
        m_fit = _fit_months_length(months_tensor, T, self.device)
        month = m_fit.unsqueeze(0).expand(B, -1)

        with torch.no_grad():
            features = self._encode_safe(
                x,
                dw,
                batch_latlons.to(self.device),
                mask,
                month,
            )
        return features.cpu().numpy()

    def get_s2_embeddings(self, batch_s2_9bands: torch.Tensor, batch_latlons: torch.Tensor, months_tensor: torch.Tensor, chunk_size: int = 4096, aggregate_monthly: bool = True) -> np.ndarray:
        if aggregate_monthly and batch_s2_9bands.shape[1] > 14 and len(months_tensor) == batch_s2_9bands.shape[1]:
            batch_s2_9bands, months_tensor, _ = _aggregate_monthly_for_presto(batch_s2_9bands, months_tensor, min_len=14)
        B, T, _ = batch_s2_9bands.shape
        if B > chunk_size:
            out_list = []
            for i in range(0, B, chunk_size):
                end_i = min(i + chunk_size, B)
                out_chunk = self.get_s2_embeddings(batch_s2_9bands[i:end_i], batch_latlons[i:end_i], months_tensor, chunk_size=chunk_size, aggregate_monthly=False)
                out_list.append(out_chunk)
            return np.concatenate(out_list, axis=0)

        self._ensure_sequence_length(T)
        s2_dev = batch_s2_9bands.to(self.device)
        s2_fin = torch.all(torch.isfinite(s2_dev), dim=2) & torch.any(torch.abs(torch.nan_to_num(s2_dev, nan=0.0)) > 1e-8, dim=2)
        s2_clean = torch.nan_to_num(s2_dev, nan=0.0, posinf=0.0, neginf=0.0)

        x = torch.zeros(B, T, 17, dtype=torch.float32, device=self.device)

        b2 = s2_clean[:, :, 0]
        b3 = s2_clean[:, :, 1]
        b4 = s2_clean[:, :, 2]
        b5 = s2_clean[:, :, 3]
        b6 = s2_clean[:, :, 4]
        b7 = s2_clean[:, :, 5]
        b8a = s2_clean[:, :, 6]
        b11 = s2_clean[:, :, 7]
        b12 = s2_clean[:, :, 8]

        ndvi = (b8a - b4) / (b8a + b4 + 1e-6)

        x[:, :, 2] = b2
        x[:, :, 3] = b3
        x[:, :, 4] = b4
        x[:, :, 5] = b5
        x[:, :, 6] = b6
        x[:, :, 7] = b7
        x[:, :, 9] = b8a
        x[:, :, 10] = b11
        x[:, :, 11] = b12
        x[:, :, 16] = ndvi

        mask = torch.ones(B, T, 17, dtype=torch.float32, device=self.device)
        opt_mask = torch.where(s2_fin, 0.0, 1.0)
        for c_idx in [2, 3, 4, 5, 6, 7, 9, 10, 11, 16]:
            mask[:, :, c_idx] = opt_mask

        dw = torch.ones(B, T, dtype=torch.long, device=self.device) * 9
        m_fit = _fit_months_length(months_tensor, T, self.device)
        month = m_fit.unsqueeze(0).expand(B, -1)

        with torch.no_grad():
            features = self._encode_safe(
                x,
                dw,
                batch_latlons.to(self.device),
                mask,
                month,
            )
        return features.cpu().numpy()

# =====================================================================
# SAM WORKER (MULTIPROCESSING)
# =====================================================================

_SAM_MODEL_CACHE = {}


def sam_worker(tile_info, ras_path, footprint_path, params):
    try:
        import os
        import sys
        import time
        from osgeo import gdal
        import numpy as np
        import torch
        torch.set_num_threads(1)  # Force single thread in worker
        try:
            import cv2
            cv2.setNumThreads(0)
            HAS_CV2 = True
        except ImportError:
            cv2 = None
            HAS_CV2 = False

        from samgeo import SamGeo
        from skimage.util import img_as_float
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        import scipy.ndimage as ndimage
        
        x, y, xsize_valid, ysize_valid, x_start_buf, y_start_buf, xsize_buf, ysize_buf, buffer = tile_info
        print(f"    [Worker x={x}, y={y}] Started reading tile data...", flush=True)
        
        ds = gdal.Open(ras_path, gdal.GA_ReadOnly)
        nbands = ds.RasterCount
        
        img_list = []
        for b in range(1, nbands + 1):
            band = ds.GetRasterBand(b)
            arr = band.ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf)
            if arr is None:
                print(f"    [Worker x={x}, y={y}] Failed to read band {b}!", flush=True)
                ds = None
                return x, y, None, None
            arr = np.nan_to_num(arr)
            img_list.append(arr)
        ds = None
            
        img = np.dstack(img_list)
        
        if footprint_path and os.path.exists(footprint_path):
            ds_foot = gdal.Open(footprint_path, gdal.GA_ReadOnly)
            valid_mask_buf = ds_foot.GetRasterBand(1).ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf) > 0
            ds_foot = None
            valid_mask = valid_mask_buf
        else:
            valid_mask = np.sum(np.abs(img), axis=2) > 0
            
        if not np.any(valid_mask):
            print(f"    [Worker x={x}, y={y}] Tile contains no active pixels.", flush=True)
            return x, y, None, None
            
        m_type = params.get('sam_model_type', 'vit_h')
        m_ckpt = params.get('sam_checkpoint', None)
        m_dev = params.get('sam_device', 'cuda' if torch.cuda.is_available() else 'cpu')
        cache_key = (m_type, m_ckpt, m_dev)
        sam_geo = _SAM_MODEL_CACHE.get(cache_key)
        if sam_geo is None:
            print(f"    [Worker x={x}, y={y}] Loading SAM model...", flush=True)
            t_model_start = time.time()
            sam_geo = SamGeo(
                model_type=m_type,
                checkpoint=m_ckpt,
                device=m_dev,
                sam_kwargs={
                    "points_per_side": params.get('points_per_side', 16),
                    "pred_iou_thresh": params.get('pred_iou_thresh', 0.45),
                    "stability_score_thresh": params.get('stability_score_thresh', 0.50),
                    "crop_n_layers": params.get('crop_n_layers', 0),
                    "crop_n_points_downscale_factor": params.get('crop_n_points_downscale_factor', 1),
                    "min_mask_region_area": params.get('min_mask_region_area', 20),
                    "box_nms_thresh": params.get('box_nms_thresh', 0.6)
                }
            )
            _SAM_MODEL_CACHE[cache_key] = sam_geo
            print(f"    [Worker x={x}, y={y}] SAM model loaded in {time.time() - t_model_start:.2f}s.", flush=True)
        
        img_8bit = np.zeros(img.shape, dtype=np.uint8)
        valid_pixels = valid_mask[:, :, np.newaxis]
        
        if np.any(valid_pixels):
            p2, p98 = np.percentile(img[valid_pixels], (2, 98))
            img_clip = np.clip(img, p2, p98)
            if p98 > p2:
                img_8bit[valid_pixels] = ((img_clip[valid_pixels] - p2) / (p98 - p2) * 255).astype(np.uint8)
                
            img_chan = np.ascontiguousarray(img_8bit[:, :, 0])
            if HAS_CV2:
                img_smoothed = cv2.bilateralFilter(img_chan, d=9, sigmaColor=12, sigmaSpace=30)
                img_8bit[:, :, 0] = img_smoothed
                clahe_limit = params.get('clahe_limit', 0.0)
                if clahe_limit > 0.0:
                    clahe = cv2.createCLAHE(clipLimit=clahe_limit, tileGridSize=(8, 8))
                    img_8bit[:, :, 0] = clahe.apply(img_8bit[:, :, 0])
            else:
                img_8bit[:, :, 0] = np.clip(gaussian_filter(img_chan.astype(np.float32), sigma=1.2), 0, 255).astype(np.uint8)
                
        if img_8bit.shape[2] == 1:
            img_rgb = np.repeat(img_8bit, 3, axis=2)
        else:
            img_rgb = img_8bit[:, :, :3]
            if img_rgb.shape[2] < 3:
                img_rgb = np.pad(img_rgb, ((0,0),(0,0),(0, 3-img_rgb.shape[2])), mode='constant')
                
        print(f"    [Worker x={x}, y={y}] Running SAM generate (points_per_side={params.get('points_per_side', 16)})...", flush=True)
        t_gen_start = time.time()
        sam_geo.generate(
            source=img_rgb,
            output=None,
            foreground=False,
            unique=True,
            min_size=10,
            max_size=100000
        )
        print(f"    [Worker x={x}, y={y}] SAM generate finished in {time.time() - t_gen_start:.2f}s.", flush=True)
        segments_buf = sam_geo.objects.astype(np.int32)
        
        zero_mask_buf = (segments_buf == 0) & valid_mask
        if np.any(zero_mask_buf) and np.any(segments_buf > 0):
            _, indices = distance_transform_edt(segments_buf == 0, return_indices=True)
            segments_buf[zero_mask_buf] = segments_buf[tuple(indices)][zero_mask_buf]
            
        segments_buf[~valid_mask] = 0
        
        median_size = params.get('median_size', 3)
        if median_size > 0:
            segments_buf = ndimage.median_filter(segments_buf, size=median_size)
            segments_buf[~valid_mask] = 0
            
        y_offset = y - y_start_buf
        x_offset = x - x_start_buf
        segments_buf[~valid_mask] = 0
        
        valid_mask_crop = valid_mask[y_offset : y_offset + ysize_valid, x_offset : x_offset + xsize_valid]
        segments = segments_buf[y_offset : y_offset + ysize_valid, x_offset : x_offset + xsize_valid]
        segments[~valid_mask_crop] = 0
        
        print(f"    [Worker x={x}, y={y}] Tile completed successfully.", flush=True)
        return x, y, segments, valid_mask_crop
    except Exception as e:
        print(f"Error in worker process for tile (x={tile_info[0]}, y={tile_info[1]}): {e}", flush=True)
        return tile_info[0], tile_info[1], None, None


def slic_worker(tile_info, ras_path, footprint_path, params):
    """
    Independent multi-core worker process for tiled SLIC superpixel segmentation.
    Executes in parallel across available CPU cores.
    """
    try:
        import os
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        from osgeo import gdal
        import numpy as np
        from skimage.segmentation import slic
        from skimage.util import img_as_float

        x, y, xsize_valid, ysize_valid, x_start_buf, y_start_buf, xsize_buf, ysize_buf, buffer = tile_info

        ds = gdal.Open(str(ras_path), gdal.GA_ReadOnly)
        if not ds:
            return x, y, None, None
        nbands = ds.RasterCount
        img_list = []
        for b in range(1, nbands + 1):
            band = ds.GetRasterBand(b)
            arr = band.ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf)
            if arr is None:
                return x, y, None, None
            arr = np.nan_to_num(arr)
            img_list.append(arr)
        ds = None
        img = np.dstack(img_list)

        if footprint_path and os.path.exists(footprint_path):
            ds_foot = gdal.Open(str(footprint_path), gdal.GA_ReadOnly)
            arr_foot = ds_foot.GetRasterBand(1).ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf)
            ds_foot = None
            valid_mask = arr_foot > 0 if arr_foot is not None else (np.sum(np.abs(img), axis=2) > 0)
        else:
            valid_mask = np.sum(np.abs(img), axis=2) > 0

        if not np.any(valid_mask):
            return x, y, None, None

        # Multi-band robust 2-98% percentile min-max scaling per channel
        norm_bands = []
        for b_arr in img_list:
            v_pix = b_arr[valid_mask]
            if len(v_pix) > 0:
                p2 = float(np.percentile(v_pix, 2.0))
                p98 = float(np.percentile(v_pix, 98.0))
                if (p98 - p2) > 1e-6:
                    scaled = np.clip((b_arr - p2) / (p98 - p2), 0.0, 1.0)
                else:
                    scaled = np.zeros_like(b_arr, dtype=np.float64)
            else:
                scaled = np.zeros_like(b_arr, dtype=np.float64)
            scaled[~valid_mask] = 0.0
            norm_bands.append(scaled.astype(np.float64))

        img_norm = np.dstack(norm_bands)
        active_pixels = int(np.sum(valid_mask))
        if active_pixels < 20:
            return x, y, None, None
        pixels_per_segment = params.get('pixels_per_segment', 250.0)
        total_tile_pixels = int(img_norm.shape[0] * img_norm.shape[1])
        n_segments_tile = max(5, int(total_tile_pixels / max(10.0, pixels_per_segment)))
        n_segments_tile = min(n_segments_tile, 40000)

        # Pass mask=None to avoid scikit-image allocating an (N, N) distance matrix in _get_mask_centroids,
        # which causes 136 GiB RAM allocations when N > 50,000. Grid centroids use O(1) RAM.
        segments_buf = slic(
            img_norm,
            n_segments=n_segments_tile,
            compactness=params.get('compactness', 0.05),
            sigma=params.get('slic_sigma', 1.5),
            start_label=1,
            mask=None,
            enforce_connectivity=True,
            min_size_factor=params.get('min_size_factor', 0.2)
        )
        segments_buf[~valid_mask] = 0

        # Vectorized Region Adjacency Graph (RAG) spectral fusion (disabled by default):
        # When enabled, merges adjacent sub-parcel slivers with identical signatures without exceeding max parcel area.
        enable_rag = params.get('enable_rag', False)
        rag_thresh = float(params.get('rag_thresh', 0.02))
        lat_scale = float(params.get('lat_scale', 1.0))
        max_rag_px = int(params.get('max_rag_parcel_ha', 15.0) * 100.0 * lat_scale)
        if enable_rag and rag_thresh > 0:
            u_labels, inv = np.unique(segments_buf, return_inverse=True)
            if len(u_labels) > 1:
                flat_inv = inv.ravel()
                n_lbl = len(u_labels)
                counts = np.bincount(flat_inv)
                means = np.zeros((n_lbl, img_norm.shape[2]), dtype=np.float32)
                for c in range(img_norm.shape[2]):
                    means[:, c] = np.bincount(flat_inv, weights=img_norm[:, :, c].ravel()) / np.maximum(1, counts)

                # Extract adjacency pairs across horizontal and vertical neighbor pixels
                h_left = segments_buf[:, :-1].reshape(-1)
                h_right = segments_buf[:, 1:].reshape(-1)
                v_top = segments_buf[:-1, :].reshape(-1)
                v_bottom = segments_buf[1:, :].reshape(-1)

                pairs_h = np.column_stack([h_left, h_right])
                pairs_v = np.column_stack([v_top, v_bottom])
                all_pairs = np.vstack([pairs_h, pairs_v])

                valid_pairs = (all_pairs[:, 0] > 0) & (all_pairs[:, 1] > 0) & (all_pairs[:, 0] != all_pairs[:, 1])
                if np.any(valid_pairs):
                    edges = np.unique(np.sort(all_pairs[valid_pairs], axis=1), axis=0)

                    lbl_map = np.zeros(segments_buf.max() + 1, dtype=np.int32)
                    lbl_map[u_labels] = np.arange(n_lbl, dtype=np.int32)
                    idx1 = lbl_map[edges[:, 0]]
                    idx2 = lbl_map[edges[:, 1]]

                    diff = means[idx1] - means[idx2]
                    dists = np.linalg.norm(diff, axis=1)

                    size1 = counts[idx1]
                    size2 = counts[idx2]
                    merge_mask = (dists < rag_thresh) & ((size1 + size2) <= max_rag_px)
                    merge_edges = edges[merge_mask]
                    if len(merge_edges) > 0:
                        parent = {}

                        def find(i):
                            path = []
                            while parent.get(i, i) != i:
                                path.append(i)
                                i = parent[i]
                            for node in path:
                                parent[node] = i
                            return i

                        def union(i, j):
                            ri = find(i)
                            rj = find(j)
                            if ri != rj:
                                parent[rj] = ri

                        for e in merge_edges:
                            union(int(e[0]), int(e[1]))

                        remap = np.arange(segments_buf.max() + 1, dtype=np.int32)
                        for k in parent.keys():
                            remap[k] = find(k)
                        segments_buf = remap[segments_buf]

        y_offset = y - y_start_buf
        x_offset = x - x_start_buf
        valid_mask_crop = valid_mask[y_offset : y_offset + ysize_valid, x_offset : x_offset + xsize_valid]
        segments = segments_buf[y_offset : y_offset + ysize_valid, x_offset : x_offset + xsize_valid]
        segments[~valid_mask_crop] = 0

        return x, y, segments, valid_mask_crop
    except Exception as e:
        print(f"    [SLIC Worker Error x={tile_info[0]}, y={tile_info[1]}]: {e}", flush=True)
        return tile_info[0], tile_info[1], None, None


# =====================================================================
# 4. MULTIMODAL PROCESSING PIPELINE (STAGES 0 - 7)
# =====================================================================

class ProcessingPipelineS1S2:
    def __init__(
        self,
        track: str,
        seg_mode: str = 'slic',
        classifier_model: str = 'mlpxgb_presto',
        mlp_weight: Union[str, float] = 'auto',
        s1_override: Optional[str] = None,
        s2_override: Optional[str] = None,
        nisar_override: Optional[str] = None,
        lpis_vector: Optional[str] = None,
        slic_segment_ha: Optional[float] = None,
        slic_compactness: float = 0.05,
        slic_rag_thresh: float = 0.02,
        enable_slic_rag: bool = False,
        spatial_block_km: float = 0.0,
        overwrite: bool = False
    ):
        self.track = track
        self.seg_mode = seg_mode.lower()
        cls_norm = str(classifier_model or 'mlpxgb_presto').strip().lower()
        if cls_norm in ('mlpxgb_presto_s1s2', 's1s2'):
            cls_norm = 'mlpxgb_presto'
        self.classifier_model = cls_norm
        self.spatial_block_km = float(spatial_block_km or 0.0)
        if self.classifier_model == 'mlp':
            self.mlp_weight = 1.0
        elif self.classifier_model == 'xgb':
            self.mlp_weight = 0.0
        else:
            self.mlp_weight = _parse_mlp_weight(mlp_weight)
        self.lpis_vector_override = lpis_vector
        self.overwrite = bool(overwrite)
        
        norm_track = track.replace('\\', '/')
        self.country = norm_track.split('/')[0].upper() if '/' in norm_track else track.upper()
        self.total_stages = TOTAL_STAGES

        # Regional adaptive scale: default parcel scale matching cadastral dimensions
        if slic_segment_ha is not None:
            self.slic_segment_ha = float(slic_segment_ha)
        else:
            if self.country in ['PT', 'ES', 'IT', 'GR', 'PL']:
                self.slic_segment_ha = 1.8  # ~180 pixels at 10m (~134m x 134m parcel size)
            else:
                self.slic_segment_ha = 3.0  # ~300 pixels at 10m (~173m x 173m) for NL/FR/DE
        self.slic_compactness = float(slic_compactness)
        self.slic_rag_thresh = float(slic_rag_thresh)
        self.enable_slic_rag = bool(enable_slic_rag)

        self.sanitized_track = norm_track.replace('/', '_')
        if not self.sanitized_track.startswith(self.country + "_"):
            self.file_prefix = f"{self.country}_{self.sanitized_track}"
        else:
            self.file_prefix = self.sanitized_track

        # Define directories
        # Define directories (New sequential structure in workingDirs/)
        self.base_dir = base_dir
        self.aux_dir = aux_dir
        self.proc_dir = self.base_dir / self.track / '1_input_stacks'
        self.out_dir = self.base_dir / self.track / '2_classification'
        self.seg_dir = self.out_dir / '0_segmentation'
        self.samples_dir = self.out_dir / '1_samples_and_features'
        self.model_dir = self.out_dir / '2_models'
        self.class_dir = self.out_dir / '3_maps'
        self.reports_dir = self.out_dir / '4_reports'

        self._ensure_directories()

        # Resolve Sentinel-1, Sentinel-2, and optional NISAR L-band rasters
        self.s1_ras = Path(s1_override) if s1_override else self._resolve_s1_raster()
        self.s2_ras = Path(s2_override) if s2_override else self._resolve_s2_raster()
        self.nisar_ras = Path(nisar_override) if nisar_override else self._resolve_nisar_raster()

        print(f"============================================================")
        print(f" Multimodal S1 (Sigma0) + S2 + NISAR Crop Classifier (Unified MLP+XGB Fusion)")
        print(f" Track: {self.track} ({self.country})")
        print(f" S1 SAR Raster:    {self.s1_ras.name if self.s1_ras else 'None'}")
        print(f" S2 Optical Raster:{' ' + self.s2_ras.name if self.s2_ras else ' None'}")
        print(f" NISAR L-Band SAR: {self.nisar_ras.name if self.nisar_ras else 'None (Fallback -> S1 + S2)'}")
        fusion_label = (
            "AUTO (calibrated w, T_mlp, T_xgb on internal validation)"
            if self.mlp_weight == 'auto'
            else f"{self.mlp_weight:.2f} MLP + {1.0 - self.mlp_weight:.2f} XGB (fixed)"
        )
        print(f" Segmentation: {self.seg_mode.upper()} | Fusion weights: {fusion_label}")
        print(f"============================================================")

        # Resolve Samples & Output Paths
        self.sample_shp = self._resolve_samples_shp()
        
        self.suffix = f"_mlpxgb_presto_{self.seg_mode}"

        # Standard canonical targets in workingDirs/
        self.footprint_mask = self.seg_dir / f"{self.file_prefix}_data_footprint.tif"
        self.seg_tif = self.seg_dir / f"{self.file_prefix}_segmentation_{self.seg_mode}.tif"
        self.learn_shp = self.samples_dir / f"{self.file_prefix}_learn_{self.seg_mode}.shp"
        self.control_shp = self.samples_dir / f"{self.file_prefix}_control_{self.seg_mode}.shp"
        self.sel_csv = self.samples_dir / f"{self.file_prefix}_mlpxgb_presto_learn_features_{self.seg_mode}.csv"
        if not self.sel_csv.exists() and not self.overwrite:
            alt_csv = self.samples_dir / f"{self.file_prefix}_mlpxgb_presto_s1s2_learn_features_{self.seg_mode}.csv"
            if alt_csv.exists():
                self.sel_csv = alt_csv

        self.model_pkl = self.model_dir / f"{self.file_prefix}_mlpxgb_presto_model_{self.seg_mode}.pkl"
        if not self.model_pkl.exists() and not self.overwrite:
            alt_model = self.model_dir / f"{self.file_prefix}_mlpxgb_presto_s1s2_model_{self.seg_mode}.pkl"
            if alt_model.exists():
                self.model_pkl = alt_model

        self.class_tif = self.class_dir / f"{self.file_prefix}_classified{self.suffix}.tif"
        self.conf_tif = self.class_dir / f"{self.file_prefix}_confidence{self.suffix}.tif"
        self.entropy_tif = self.class_dir / f"{self.file_prefix}_entropy{self.suffix}.tif"
        self.margin_tif = self.class_dir / f"{self.file_prefix}_margin{self.suffix}.tif"
        self.masked_class = self.class_dir / f"{self.file_prefix}_classified_masked{self.suffix}.tif"
        self.masked_conf = self.class_dir / f"{self.file_prefix}_confidence_masked{self.suffix}.tif"
        self.masked_entropy = self.class_dir / f"{self.file_prefix}_entropy_masked{self.suffix}.tif"
        self.masked_margin = self.class_dir / f"{self.file_prefix}_margin_masked{self.suffix}.tif"
        self.metrics_fp = self.reports_dir / f"report_{self.file_prefix}{self.suffix}.xlsx"

        # Fallback to previously generated s1s2 rasters if running post-processing stages
        if not self.masked_class.exists():
            alt_masked = self.class_dir / f"{self.file_prefix}_classified_masked_mlpxgb_presto_s1s2_{self.seg_mode}.tif"
            if alt_masked.exists():
                self.masked_class = alt_masked
                self.masked_conf = self.class_dir / f"{self.file_prefix}_confidence_masked_mlpxgb_presto_s1s2_{self.seg_mode}.tif"
                self.masked_entropy = self.class_dir / f"{self.file_prefix}_entropy_masked_mlpxgb_presto_s1s2_{self.seg_mode}.tif"
                self.masked_margin = self.class_dir / f"{self.file_prefix}_margin_masked_mlpxgb_presto_s1s2_{self.seg_mode}.tif"
        # Fallback to legacy workingDir/ only if input stacks exist in legacy location and not in workingDirs
        if not self.proc_dir.exists():
            legacy_samples = [
                self.base_dir / self.track / 'classification_results' / 'samples' / f"{self.file_prefix}_learn_{self.seg_mode}.shp",
                self.base_dir / self.track / 'classification_results' / 'samples' / f"learn_{self.seg_mode}.shp",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'samples' / f"{self.file_prefix}_learn_{self.seg_mode}.shp",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'samples' / f"learn_{self.seg_mode}.shp",
            ]
            for c in legacy_samples:
                if c.exists():
                    self.learn_shp = c
                    break

            legacy_controls = [
                self.base_dir / self.track / 'classification_results' / 'samples' / f"{self.file_prefix}_control_{self.seg_mode}.shp",
                self.base_dir / self.track / 'classification_results' / 'samples' / f"control_{self.seg_mode}.shp",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'samples' / f"{self.file_prefix}_control_{self.seg_mode}.shp",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'samples' / f"control_{self.seg_mode}.shp",
            ]
            for c in legacy_controls:
                if c.exists():
                    self.control_shp = c
                    break

            legacy_footprints = [
                self.base_dir / self.track / 'classification_results' / 'segmentation' / f"{self.file_prefix}_data_footprint.tif",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'segmentation' / f"{self.file_prefix}_data_footprint.tif",
            ]
            for c in legacy_footprints:
                if c.exists():
                    self.footprint_mask = c
                    break

            legacy_segs = [
                self.base_dir / self.track / 'classification_results' / 'segmentation' / f"{self.file_prefix}_segmentation_{self.seg_mode}.tif",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'segmentation' / f"{self.file_prefix}_segmentation_{self.seg_mode}.tif",
            ]
            for c in legacy_segs:
                if c.exists():
                    self.seg_tif = c
                    break

            legacy_classes = [
                self.base_dir / self.track / 'classification_results' / 'classification' / f"{self.file_prefix}_classified{self.suffix}.tif",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'classification' / f"{self.file_prefix}_classified{self.suffix}.tif",
            ]
            for c in legacy_classes:
                if c.exists():
                    self.class_tif = c
                    self.masked_class = c.parent / f"{self.file_prefix}_classified_masked{self.suffix}.tif"
                    break

            legacy_confs = [
                self.base_dir / self.track / 'classification_results' / 'classification' / f"{self.file_prefix}_confidence{self.suffix}.tif",
                Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'classification_results' / 'classification' / f"{self.file_prefix}_confidence{self.suffix}.tif",
            ]
            for c in legacy_confs:
                if c.exists():
                    self.conf_tif = c
                    self.masked_conf = c.parent / f"{self.file_prefix}_confidence_masked{self.suffix}.tif"
                    break

            if self.class_tif.parent != self.class_dir:
                self.metrics_fp = self.class_tif.parent.parent / f"{self.file_prefix}_metrics{self.suffix}.xlsx"

        self.agri_mask = self._resolve_agri_mask()

        # Segmentation params
        self.stage1_params = {
            'sam_model_type': 'vit_h',
            'sam_checkpoint': self._resolve_sam_checkpoint(),
            'sam_device': 'cuda' if (HAS_TORCH and torch.cuda.is_available()) else 'cpu',
            'tile_size': 2048,
            'buffer': 128,
            'points_per_side': 16,
            'pred_iou_thresh': 0.45,
            'stability_score_thresh': 0.50,
            'min_mask_region_area': 20,
            'box_nms_thresh': 0.6,
            'clahe_limit': 0.0,
            'median_size': 3
        }

    def _ensure_directories(self):
        for d in [self.seg_dir, self.samples_dir, self.model_dir, self.class_dir, self.reports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def _resolve_sam_checkpoint(self) -> Optional[str]:
        sam_dir = self.aux_dir / "SAM_models"
        for name in ['sam_vit_h_4b8939.pth', 'sam_vit_l_0b3195.pth', 'sam_vit_b_01ec64.pth']:
            p = sam_dir / name
            if p.exists():
                return str(p)
        return None

    def _resolve_s1_raster(self) -> Optional[Path]:
        candidate_dirs = [
            self.base_dir / self.track / '1_input_stacks',
            self.base_dir / self.track / 'processed_raster',
            Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / '1_input_stacks',
            Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'processed_raster'
        ]
        patterns = [f"*{self.sanitized_track}*_VH_VV*.tif", f"*_VH_VV*.tif", f"*{self.country}*_VH_VV*.tif", f"*{self.sanitized_track}*Sigma0*.tif", f"*Sigma0*.tif"]
        for c_dir in candidate_dirs:
            if c_dir.exists():
                for pat in patterns:
                    matches = [
                        f for f in c_dir.glob(pat)
                        if f.is_file() and not f.name.endswith(".tmp.tif") and not f.name.endswith(".ovr")
                    ]
                    if matches:
                        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                        return matches[0]
        return None

    def _resolve_s2_raster(self) -> Optional[Path]:
        candidate_dirs = [
            self.base_dir / self.track / '1_input_stacks',
            self.base_dir / self.country / 'S2',
            self.base_dir / self.country / '1_input_stacks',
            self.base_dir / self.track / 'processed_raster',
            Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / '1_input_stacks',
            Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.country / 'S2',
            Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.track / 'processed_raster'
        ]
        patterns = [
            f"*{self.sanitized_track}*S2*.tif",
            f"{self.country}_S2_timeseries*.tif",
            f"*{self.country}*S2_timeseries*.tif",
            f"*S2_timeseries*.tif",
            f"*{self.country}*S2*.tif",
            f"*S2*.tif"
        ]
        for c_dir in candidate_dirs:
            if c_dir.exists():
                for pat in patterns:
                    matches = [
                        f for f in c_dir.glob(pat)
                        if f.is_file() and not f.name.endswith(".tmp.tif") and not f.name.endswith(".ovr")
                        and ("orbit_" not in f.name.lower() or self.sanitized_track.lower() in f.name.lower())
                    ]
                    if matches:
                        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                        return matches[0]

        # Cross-orbit discovery fallback: only accept country-wide unclipped S2 stacks (never another orbit's clipped S2 stack)
        country_dirs = [self.base_dir / self.country, Path(r"D:/AIML_CropMapper_Cloud/workingDir") / self.country]
        for c_root in country_dirs:
            if not c_root.exists():
                continue
            cross_candidates = sorted(
                c_root.glob("orbit_*/1_input_stacks/*S2*.tif"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True
            )
            for cand in cross_candidates:
                if cand.exists() and cand.stat().st_size > 100 * 1024 * 1024 and not cand.name.endswith(".tmp.tif") and not cand.name.endswith(".ovr"):
                    if "orbit_" in cand.name.lower() and self.sanitized_track.lower() not in cand.name.lower():
                        continue
                    try:
                        ds_c = gdal.Open(str(cand))
                        if ds_c and ds_c.RasterCount >= 126:
                            return cand
                    except Exception:
                        continue

        return None

    def _open_s2_aligned(self, ds_s1=None):
        """
        Opens the Sentinel-2 dataset and verifies pixel-grid alignment with Sentinel-1.
        If S2 comes from a country-wide stack or another orbit with different GeoTransform
        origin or dimensions, wraps S2 in a zero-copy in-memory/on-disk GDAL VRT aligned
        to the exact S1 grid while preserving all 126 band descriptions.
        """
        if not self.s2_ras or not self.s2_ras.exists():
            return None
        ds_s2_raw = gdal.Open(str(self.s2_ras), gdal.GA_ReadOnly)
        if not ds_s2_raw or ds_s1 is None:
            return ds_s2_raw

        s1_cols, s1_rows = ds_s1.RasterXSize, ds_s1.RasterYSize
        s2_cols, s2_rows = ds_s2_raw.RasterXSize, ds_s2_raw.RasterYSize
        gt1 = ds_s1.GetGeoTransform()
        gt2 = ds_s2_raw.GetGeoTransform()

        same_dims = (s1_cols == s2_cols and s1_rows == s2_rows)
        same_origin = (abs(gt1[0] - gt2[0]) <= 5.0 and abs(gt1[3] - gt2[3]) <= 5.0)
        if same_dims and same_origin:
            return ds_s2_raw

        vrt_path = self.seg_dir / f"{self.file_prefix}_s2_aligned_to_s1.vrt"
        minx = gt1[0]
        maxy = gt1[3]
        maxx = minx + s1_cols * gt1[1]
        miny = maxy + s1_rows * gt1[5]
        proj1 = ds_s1.GetProjection()

        warp_opts = gdal.WarpOptions(
            format='VRT',
            outputBounds=(minx, miny, maxx, maxy),
            width=s1_cols,
            height=s1_rows,
            dstSRS=proj1,
            resampleAlg=gdal.GRA_NearestNeighbour
        )
        band_descs = [ds_s2_raw.GetRasterBand(b).GetDescription() for b in range(1, ds_s2_raw.RasterCount + 1)]
        boa_flag = ds_s2_raw.GetMetadataItem("BOA_OFFSET_CORRECTED")
        ds_s2_raw = None
        ds_vrt = gdal.Warp(str(vrt_path), str(self.s2_ras), options=warp_opts)
        if ds_vrt:
            if boa_flag:
                ds_vrt.SetMetadataItem("BOA_OFFSET_CORRECTED", boa_flag)
            for b, desc in enumerate(band_descs, 1):
                if desc:
                    ds_vrt.GetRasterBand(b).SetDescription(desc)
            ds_vrt.FlushCache()
            return ds_vrt
        return gdal.Open(str(self.s2_ras), gdal.GA_ReadOnly)

    @property
    def has_nisar(self) -> bool:
        return self.nisar_ras is not None and self.nisar_ras.exists()

    def _resolve_nisar_raster(self) -> Optional[Path]:
        """
        Searches for an operational NISAR L2 GCOV multi-temporal GeoTIFF stack for the current
        orbit or country. If a folder of per-date cycle mosaics (`nisar_cycle_mosaics` or `mozaika`)
        is found without a stacked GeoTIFF, automatically stacks it into `1_input_stacks/`.
        Returns `None` if no NISAR data is available so the pipeline cleanly falls back to S1 + S2.
        """
        candidate_dirs = [
            self.base_dir / self.track / '1_input_stacks',
            self.base_dir / self.country / 'NISAR',
            self.base_dir / self.country / '1_input_stacks',
            self.base_dir / self.track / 'processed_raster'
        ]
        patterns = [
            f"*{self.sanitized_track}*NISAR*.tif",
            f"{self.country}_NISAR_timeseries*.tif",
            f"*{self.country}*NISAR*.tif",
            f"*NISAR*.tif"
        ]
        for c_dir in candidate_dirs:
            if c_dir.exists():
                for pat in patterns:
                    matches = [
                        f for f in c_dir.glob(pat)
                        if f.is_file() and not f.name.endswith(".tmp.tif") and not f.name.endswith(".ovr")
                    ]
                    if matches:
                        return matches[0]

        # Cross-orbit discovery fallback within the same country (only for country-wide NISAR stacks without another orbit_* tag)
        c_root = self.base_dir / self.country
        if c_root.exists():
            for cand in sorted(c_root.glob("orbit_*/1_input_stacks/*NISAR*.tif")):
                if cand.is_file() and not cand.name.endswith(".tmp.tif") and not cand.name.endswith(".ovr"):
                    if "orbit_" not in cand.name.lower() or self.sanitized_track.lower() in cand.name.lower():
                        return cand

        # Check if unstacked cycle mosaic folders exist (`nisar_cycle_mosaics` or `mozaika`)
        mosaic_dirs = [
            self.base_dir / self.track / "nisar_cycle_mosaics",
            self.base_dir / self.track / "mozaika",
            self.base_dir / self.country / "nisar_cycle_mosaics",
            self.base_dir / self.country / "NISAR" / "mozaika"
        ]
        for m_dir in mosaic_dirs:
            if m_dir.exists() and any(m_dir.glob("*/HHHH_gamma0.tif")):
                try:
                    nisar_mod_dir = _PROJECT_ROOT / "1b_NISAR_preprocessor" / "modules"
                    if str(nisar_mod_dir) not in sys.path:
                        sys.path.insert(0, str(nisar_mod_dir))
                    from nisar_asf_search import get_s1_reference_grid
                    from nisar_mosaic_stack import stack_nisar_timeseries
                    t_grid = get_s1_reference_grid(self.base_dir / self.track)
                    out_stack = self.proc_dir / f"{self.file_prefix}_NISAR_timeseries.tif"
                    stacked = stack_nisar_timeseries(
                        m_dir, out_stack, target_grid=t_grid, convert_gamma0_to_db=True, build_overviews=True
                    )
                    if stacked and stacked.exists():
                        return stacked
                except Exception as e:
                    print(f"    [WARNING] Could not auto-stack NISAR mosaic directory {m_dir}: {e}")
        return None

    def _open_nisar_aligned(self, ds_ref=None):
        """
        Opens the NISAR L-band stack and ensures exact pixel-for-pixel grid alignment
        with the Sentinel-1 (or Sentinel-2) reference raster via a zero-copy GDAL VRT.
        """
        if not self.nisar_ras:
            return None
        if self.nisar_ras.is_dir():
            try:
                nisar_mod_dir = _PROJECT_ROOT / "1b_NISAR_preprocessor" / "modules"
                if str(nisar_mod_dir) not in sys.path:
                    sys.path.insert(0, str(nisar_mod_dir))
                from nisar_asf_search import get_s1_reference_grid
                from nisar_mosaic_stack import stack_nisar_timeseries
                t_grid = get_s1_reference_grid(self.base_dir / self.track)
                out_stack = self.proc_dir / f"{self.file_prefix}_NISAR_timeseries.tif"
                stacked = stack_nisar_timeseries(
                    self.nisar_ras, out_stack, target_grid=t_grid, convert_gamma0_to_db=True, build_overviews=True
                )
                if stacked and stacked.exists():
                    self.nisar_ras = stacked
            except Exception as e:
                print(f"    [WARNING] Failed to stack NISAR directory {self.nisar_ras}: {e}")
                return None

        if not self.nisar_ras.exists():
            return None

        ds_nisar_raw = gdal.Open(str(self.nisar_ras), gdal.GA_ReadOnly)
        if not ds_nisar_raw or ds_ref is None:
            return ds_nisar_raw

        ref_cols, ref_rows = ds_ref.RasterXSize, ds_ref.RasterYSize
        n_cols, n_rows = ds_nisar_raw.RasterXSize, ds_nisar_raw.RasterYSize
        gt_ref = ds_ref.GetGeoTransform()
        gt_n = ds_nisar_raw.GetGeoTransform()
        proj_ref = ds_ref.GetProjection()
        proj_n = ds_nisar_raw.GetProjection()

        same_dims = (ref_cols == n_cols and ref_rows == n_rows)
        same_origin = (abs(gt_ref[0] - gt_n[0]) <= 5.0 and abs(gt_ref[3] - gt_n[3]) <= 5.0)
        if same_dims and same_origin and proj_ref == proj_n:
            return ds_nisar_raw

        vrt_path = self.seg_dir / f"{self.file_prefix}_nisar_aligned_to_s1.vrt"
        minx = gt_ref[0]
        maxy = gt_ref[3]
        maxx = minx + ref_cols * gt_ref[1]
        miny = maxy + ref_rows * gt_ref[5]

        warp_opts = gdal.WarpOptions(
            format='VRT',
            outputBounds=(minx, miny, maxx, maxy),
            width=ref_cols,
            height=ref_rows,
            dstSRS=proj_ref,
            resampleAlg=gdal.GRA_Bilinear
        )
        band_descs = [ds_nisar_raw.GetRasterBand(b).GetDescription() for b in range(1, ds_nisar_raw.RasterCount + 1)]
        ds_nisar_raw = None
        ds_vrt = gdal.Warp(str(vrt_path), str(self.nisar_ras), options=warp_opts)
        if ds_vrt:
            for b, desc in enumerate(band_descs, 1):
                if desc:
                    ds_vrt.GetRasterBand(b).SetDescription(desc)
            ds_vrt.FlushCache()
            return ds_vrt
        return gdal.Open(str(self.nisar_ras), gdal.GA_ReadOnly)

    def _resolve_samples_shp(self) -> Optional[Path]:
        samples_base = self.aux_dir / 'shapefiles_samples'
        candidates = [
            samples_base / self.file_prefix / "samples.shp",
            samples_base / self.country / "samples.shp",
            samples_base / f"{self.country}_{self.sanitized_track}" / "samples.shp"
        ]
        for c in candidates:
            if c.exists():
                return c
        shps = list(samples_base.glob(f"**/*{self.country}*/**/samples.shp"))
        return shps[0] if shps else None

    def _resolve_agri_mask(self) -> Optional[Path]:
        agrimasks_dir = self.aux_dir / "raster_files" / "AgriMasks" / self.country
        candidates = [
            agrimasks_dir / f"{self.country}_agri_mask_allcrops_epsg3857.tif",
            agrimasks_dir / f"{self.country}_agri_mask_3class_epsg3857.tif",
            self.aux_dir / "raster_files" / f"{self.country}_arable.tif",
            self.aux_dir / "raster_files" / f"{self.country}_agri_mask.tif",
            self.aux_dir / "raster_files" / "EU_arable_areas_mask_3857.tif",
            self.base_dir / self.track / "agri_mask.tif"
        ]
        for c in candidates:
            if c.exists():
                return c
        if agrimasks_dir.exists():
            tifs = list(agrimasks_dir.glob("*.tif"))
            if tifs: return tifs[0]
        return None

    def _resolve_lpis_vector(self) -> Optional[Path]:
        if hasattr(self, 'lpis_vector_override') and self.lpis_vector_override:
            p = Path(self.lpis_vector_override)
            if p.exists():
                return p

        agrimasks_dir = self.aux_dir / "raster_files" / "AgriMasks" / self.country
        samples_dir = self.aux_dir / "shapefiles_samples" / self.country
        candidates = [
            samples_dir / "gewaspercelen_concept_2026.gpkg",
            samples_dir / "brpgewaspercelen_definitief_2026.gpkg",
            samples_dir / "brpgewaspercelen_definitief_2025.gpkg",
            agrimasks_dir / "brpgewaspercelen_definitief_2025.gpkg",
            agrimasks_dir / "lpis.gpkg",
            agrimasks_dir / "lpis.shp",
            samples_dir / "lpis.gpkg",
            samples_dir / "lpis.shp",
            samples_dir / "parcels.gpkg",
            samples_dir / "parcels.shp",
            self.aux_dir / "shapefiles_samples" / f"{self.country}_{self.sanitized_track}" / "lpis.shp",
            self.base_dir / self.track / "lpis.shp",
            self.base_dir / self.track / "parcels.gpkg"
        ]
        for c in candidates:
            if c.exists():
                return c
        # Search for national parcel gpkgs/shps (prioritize newest year, excluding point sample files)
        for search_dir in (samples_dir, agrimasks_dir):
            if search_dir.exists():
                gpkgs = sorted(list(search_dir.glob("*.gpkg")), key=lambda f: f.name, reverse=True)
                if gpkgs:
                    return gpkgs[0]
                shps = [
                    s for s in search_dir.glob("*.shp")
                    if not s.stem.startswith("sample") and not s.stem.startswith("control") and not s.stem.startswith("learn") and not "2025_sample" in s.stem
                ]
                if shps:
                    return shps[0]
        return None

    def _is_artifact_stale(self, target_path: Path, dep_paths: list, expected_dims: Optional[Tuple[int, int]] = None) -> bool:
        """Checks whether a cached intermediate file is missing, older than its inputs, or has mismatched raster dimensions."""
        if not target_path or not target_path.exists():
            return True
        try:
            t_mtime = target_path.stat().st_mtime
            for dp in dep_paths:
                if dp and Path(dp).exists() and Path(dp).stat().st_mtime > t_mtime + 1.0:
                    return True
            if expected_dims is not None and target_path.suffix.lower() in ('.tif', '.tiff', '.vrt'):
                ds_t = gdal.Open(str(target_path), gdal.GA_ReadOnly)
                if not ds_t or (ds_t.RasterXSize, ds_t.RasterYSize) != expected_dims:
                    return True
        except Exception:
            return True
        return False

    def _create_seasonal_sar_composite(self) -> Path:
        """
        Creates a high-SNR segmentation composite for SLIC/SAM:
          - When both S2 optical and S1 SAR stacks are available: 3-band multimodal composite
            [S2_peak_NDVI, S2_summer_NIR_or_RedEdge, S1_VH_temporal_mean_dB] for sharp optical+radar field boundaries.
          - When only S1 (or S2) is available: 1-band April-August seasonal composite.
        """
        has_s1 = bool(self.s1_ras and self.s1_ras.exists())
        has_s2 = bool(self.s2_ras and self.s2_ras.exists())
        ref_ras = self.s1_ras if has_s1 else self.s2_ras
        if not ref_ras or not ref_ras.exists():
            raise FileNotFoundError("Neither Sentinel-1 nor Sentinel-2 raster is available for segmentation composite.")

        ds = gdal.Open(str(ref_ras), gdal.GA_ReadOnly)
        cols = ds.RasterXSize
        rows = ds.RasterYSize

        composite_tif = self.seg_dir / f"{self.file_prefix}_sar_seasonal_composite.tif"
        dep_list = [p for p in [self.s1_ras, self.s2_ras] if p and p.exists()]
        expected_bands = 3 if (has_s1 and has_s2) else 1
        if (
            not self.overwrite
            and composite_tif.exists()
            and composite_tif.stat().st_size > 1024
            and not self._is_artifact_stale(composite_tif, dep_list, (cols, rows))
        ):
            ds_chk = gdal.Open(str(composite_tif), gdal.GA_ReadOnly)
            if ds_chk is not None and ds_chk.RasterCount == expected_bands:
                ds_chk = None
                ds = None
                return composite_tif
            ds_chk = None

        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()
        target_months = ['apr', 'may', 'jun', 'jul', 'aug']

        ds_s2 = None
        if has_s1 and has_s2:
            ds_s2 = self._open_s2_aligned(ds)
        s2_nbands = ds_s2.RasterCount if ds_s2 else 0
        s2_ndates = s2_nbands // 9
        s2_summer_dates = [
            d for d in range(s2_ndates)
            if any(m in str(ds_s2.GetRasterBand(d * 9 + 1).GetDescription()).lower() for m in target_months)
        ] if ds_s2 else []
        if ds_s2 and not s2_summer_dates and s2_ndates > 0:
            s2_summer_dates = list(range(s2_ndates))
        s2_boa_offset = _check_s2_needs_boa_offset_correction(ds_s2) if ds_s2 else False

        nbands = ds.RasterCount
        matched_bands = []
        if has_s1 and ref_ras == self.s1_ras:
            for b in range(1, nbands + 1):
                desc = str(ds.GetRasterBand(b).GetDescription()).lower()
                if any(m in desc for m in target_months) and ('vh' in desc or nbands <= 4):
                    matched_bands.append(b)
            if len(matched_bands) < 4:
                for b in range(1, nbands + 1):
                    desc = str(ds.GetRasterBand(b).GetDescription()).lower()
                    if any(m in desc for m in target_months):
                        matched_bands.append(b)

        selected_bands = matched_bands if len(matched_bands) >= 4 else list(range(1, nbands + 1))

        out_ds = None
        try:
            driver = gdal.GetDriverByName('GTiff')
            out_ds = driver.Create(
                str(composite_tif), cols, rows, expected_bands, gdal.GDT_Float32,
                options=get_gdal_creation_options(predictor=3)
            )
            out_ds.SetGeoTransform(gt)
            out_ds.SetProjection(proj)
            for ob in range(1, expected_bands + 1):
                out_ds.GetRasterBand(ob).SetNoDataValue(0.0)

            tile_size = 2048
            if expected_bands == 3 and ds_s2 is not None:
                print(f"    [INFO] Generating 3-band multimodal composite [S2_peak_NDVI, S2_summer_NIR, S1_VH_mean]...")
                for y in range(0, rows, tile_size):
                    for x in range(0, cols, tile_size):
                        xsize = min(tile_size, cols - x)
                        ysize = min(tile_size, rows - y)

                        peak_ndvi = np.full((ysize, xsize), -1.0, dtype=np.float32)
                        has_ndvi = np.zeros((ysize, xsize), dtype=bool)
                        nir_sum = np.zeros((ysize, xsize), dtype=np.float32)
                        nir_cnt = np.zeros((ysize, xsize), dtype=np.int16)

                        for d in range(s2_ndates):
                            b4_arr = safe_read_tile(ds_s2, x, y, xsize, ysize, band_idx=d * 9 + 3, dtype=np.float32)
                            b8a_arr = safe_read_tile(ds_s2, x, y, xsize, ysize, band_idx=d * 9 + 7, dtype=np.float32)
                            v_opt = (b4_arr > 0) & (b8a_arr > 0)
                            if s2_boa_offset:
                                b4_arr = np.where(v_opt, np.maximum(1.0, b4_arr - 1000.0), 0.0)
                                b8a_arr = np.where(v_opt, np.maximum(1.0, b8a_arr - 1000.0), 0.0)
                            denom = b8a_arr + b4_arr
                            ok_ndvi = v_opt & (denom > 1e-3)
                            ndvi_d = np.where(ok_ndvi, (b8a_arr - b4_arr) / np.maximum(denom, 1e-3), -1.0)
                            upd = ok_ndvi & (ndvi_d > peak_ndvi)
                            peak_ndvi[upd] = ndvi_d[upd]
                            has_ndvi |= ok_ndvi
                            if d in s2_summer_dates:
                                nir_sum[v_opt] += (b8a_arr[v_opt] / 10000.0)
                                nir_cnt[v_opt] += 1

                        b1_out = np.where(has_ndvi, np.clip(peak_ndvi, 0.0, 1.0), 0.0).astype(np.float32)
                        b2_out = np.where(nir_cnt > 0, nir_sum / np.maximum(nir_cnt, 1), 0.0).astype(np.float32)

                        s1_sum = np.zeros((ysize, xsize), dtype=np.float32)
                        s1_cnt = np.zeros((ysize, xsize), dtype=np.int16)
                        for b in selected_bands:
                            s1_band = ds.GetRasterBand(b)
                            s1_scale = s1_band.GetScale() if s1_band.DataType == gdal.GDT_Int16 else None
                            if s1_band.DataType == gdal.GDT_Int16 and (not s1_scale or s1_scale == 0):
                                s1_scale = 0.01
                            arr = s1_band.ReadAsArray(x, y, xsize, ysize)
                            if arr is None:
                                continue
                            ndv = s1_band.GetNoDataValue()
                            if s1_band.DataType == gdal.GDT_Int16:
                                ndv_use = ndv if ndv is not None else -32768.0
                                v_s1 = np.isfinite(arr) & (arr != ndv_use)
                                arr_f = arr.astype(np.float32) * float(s1_scale)
                            else:
                                v_s1 = np.isfinite(arr) & (arr != 0.0)
                                if ndv is not None and np.isfinite(ndv):
                                    v_s1 &= (arr != ndv)
                                arr_f = arr.astype(np.float32)
                            s1_sum[v_s1] += arr_f[v_s1]
                            s1_cnt[v_s1] += 1
                        b3_out = np.where(s1_cnt > 0, s1_sum / np.maximum(s1_cnt, 1), 0.0).astype(np.float32)

                        out_ds.GetRasterBand(1).WriteArray(b1_out, x, y)
                        out_ds.GetRasterBand(2).WriteArray(b2_out, x, y)
                        out_ds.GetRasterBand(3).WriteArray(b3_out, x, y)
            else:
                print(f"    [INFO] Generating 1-band seasonal composite using {len(selected_bands)} bands...")
                out_band = out_ds.GetRasterBand(1)
                for y in range(0, rows, tile_size):
                    for x in range(0, cols, tile_size):
                        xsize = min(tile_size, cols - x)
                        ysize = min(tile_size, rows - y)

                        sum_arr = np.zeros((ysize, xsize), dtype=np.float32)
                        cnt_arr = np.zeros((ysize, xsize), dtype=np.int16)

                        for b in selected_bands:
                            band = ds.GetRasterBand(b)
                            b_scale = band.GetScale() if band.DataType == gdal.GDT_Int16 else None
                            if band.DataType == gdal.GDT_Int16 and (not b_scale or b_scale == 0):
                                b_scale = 0.01
                            arr = band.ReadAsArray(x, y, xsize, ysize)
                            if arr is None:
                                continue
                            nodata = band.GetNoDataValue()
                            if band.DataType == gdal.GDT_Int16:
                                ndv_use = nodata if nodata is not None else -32768.0
                                valid = np.isfinite(arr) & (arr != ndv_use)
                                arr_f = arr.astype(np.float32) * float(b_scale)
                            else:
                                valid = np.isfinite(arr) & (arr != 0)
                                if nodata is not None and np.isfinite(nodata):
                                    valid &= (arr != nodata)
                                arr_f = arr.astype(np.float32)
                            sum_arr[valid] += arr_f[valid]
                            cnt_arr[valid] += 1

                        mask = cnt_arr > 0
                        out_block = np.zeros((ysize, xsize), dtype=np.float32)
                        out_block[mask] = sum_arr[mask] / cnt_arr[mask]
                        out_band.WriteArray(out_block, x, y)

            out_ds.FlushCache()
        finally:
            out_ds = None
            ds_s2 = None
            ds = None
        print(f"    [OK] Segmentation composite created successfully: {composite_tif.name}")
        return composite_tif

    # Backward compatibility alias
    _create_multimodal_pheno_composite = _create_seasonal_sar_composite

    def _create_summed_composite(self, ref_ras: Path) -> Path:
        print("    [INFO] Creating high-SNR summed composite for segmentation...")
        ds = gdal.Open(str(ref_ras))
        cols = ds.RasterXSize
        rows = ds.RasterYSize
        composite_tif = self.seg_dir / f"{self.file_prefix}_summed_composite.tif"
        if composite_tif.exists() and not self._is_artifact_stale(composite_tif, [ref_ras], (cols, rows)):
            ds = None
            return composite_tif
        nbands = ds.RasterCount
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(str(composite_tif), cols, rows, 1, gdal.GDT_Float32,
                               options=get_gdal_creation_options(predictor=3))
        out_ds.SetGeoTransform(gt)
        out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(0)

        tile_size = 4096
        for y in range(0, rows, tile_size):
            for x in range(0, cols, tile_size):
                xsize = min(tile_size, cols - x)
                ysize = min(tile_size, rows - y)

                sum_arr = np.zeros((ysize, xsize), dtype=np.float32)
                valid_mask = np.zeros((ysize, xsize), dtype=bool)

                for b in range(1, nbands + 1):
                    band = ds.GetRasterBand(b)
                    arr = band.ReadAsArray(x, y, xsize, ysize)
                    nodata = band.GetNoDataValue()
                    if nodata is not None:
                        mask = (arr != nodata) & (~np.isnan(arr)) & (arr != 0)
                    else:
                        mask = (~np.isnan(arr)) & (arr != 0)
                    sum_arr[mask] += arr[mask]
                    valid_mask |= mask

                sum_arr[~valid_mask] = 0
                out_band.WriteArray(sum_arr, x, y)

        out_ds.FlushCache()
        out_ds = None
        ds = None
        return composite_tif

    def _stitch_tile_seams(self, seg_ds, tile_size: int, cols: int, rows: int, comp_path: Path):
        """
        Fast Disjoint Set Union (Union-Find) boundary stitching pass across tile borders.
        Merges adjacent segment labels on vertical (x=2048, 4096...) and horizontal (y=2048, 4096...)
        tile seams if they belong to the same continuous field with consistent spectral NDVI.
        """
        print("    [TILE STITCHING] Eliminating tile seam artifacts across block boundaries...")
        seg_band = seg_ds.GetRasterBand(1)
        ds_comp = gdal.Open(str(comp_path), gdal.GA_ReadOnly) if comp_path.exists() else None
        ndvi_band = ds_comp.GetRasterBand(1) if ds_comp else None

        parent = {}

        def find(i):
            path = []
            while parent.get(i, i) != i:
                path.append(i)
                i = parent[i]
            for node in path:
                parent[node] = i
            return i

        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_j] = root_i

        merges_count = 0

        # Dynamically determine seam difference threshold (0.8 dB for SAR dB composites, 0.05 for normalized [0, 1])
        seam_thresh = 0.05
        if ndvi_band:
            sample_data = ndvi_band.ReadAsArray(cols // 4, rows // 4, min(2048, cols // 2), min(2048, rows // 2))
            if sample_data is not None:
                v = sample_data[(sample_data != 0) & (~np.isnan(sample_data))]
                if len(v) > 0 and np.nanmean(v) < 0:
                    seam_thresh = 0.8

        # 1. Check vertical boundaries (along x = tile_size, 2*tile_size, ...)
        for x in range(tile_size, cols, tile_size):
            seg_col = seg_band.ReadAsArray(x - 1, 0, 2, rows)
            if seg_col is None:
                continue
            left_ids = seg_col[:, 0]
            right_ids = seg_col[:, 1]
            valid = (left_ids > 0) & (right_ids > 0) & (left_ids != right_ids)

            if np.any(valid):
                if ndvi_band:
                    comp_col = ndvi_band.ReadAsArray(x - 1, 0, 2, rows)
                    diff = np.abs(comp_col[:, 0] - comp_col[:, 1])
                    valid = valid & (diff < seam_thresh)

                cand_left = left_ids[valid]
                cand_right = right_ids[valid]
                pairs, counts = np.unique(np.column_stack([cand_left, cand_right]), axis=0, return_counts=True)
                for (lid, rid), cnt in zip(pairs, counts):
                    if cnt >= 8:
                        union(int(lid), int(rid))
                        merges_count += 1

        # 2. Check horizontal boundaries (along y = tile_size, 2*tile_size, ...)
        for y in range(tile_size, rows, tile_size):
            seg_row = seg_band.ReadAsArray(0, y - 1, cols, 2)
            if seg_row is None:
                continue
            top_ids = seg_row[0, :]
            bot_ids = seg_row[1, :]
            valid = (top_ids > 0) & (bot_ids > 0) & (top_ids != bot_ids)

            if np.any(valid):
                if ndvi_band:
                    comp_row = ndvi_band.ReadAsArray(0, y - 1, cols, 2)
                    diff = np.abs(comp_row[0, :] - comp_row[1, :])
                    valid = valid & (diff < seam_thresh)

                cand_top = top_ids[valid]
                cand_bot = bot_ids[valid]
                pairs, counts = np.unique(np.column_stack([cand_top, cand_bot]), axis=0, return_counts=True)
                for (tid, bid), cnt in zip(pairs, counts):
                    if cnt >= 8:
                        union(int(tid), int(bid))
                        merges_count += 1

        if ds_comp:
            ds_comp = None

        if merges_count == 0 or not parent:
            print("    [TILE STITCHING] No boundary seam merges required.")
            return

        # Flatten parent mappings
        remap = {}
        for k in parent.keys():
            root = find(k)
            if root != k:
                remap[int(k)] = int(root)

        print(f"    [TILE STITCHING] Merging {len(remap):,} boundary-fractured segment halves into unified parcels...")
        chunk_sz = 4096
        max_remap_key = max(remap.keys())
        use_dense_lut = max_remap_key <= 50_000_000
        if use_dense_lut:
            lut = np.arange(max_remap_key + 1, dtype=np.int32)
            for old_id, new_id in remap.items():
                lut[old_id] = new_id
        else:
            sorted_old = np.array(sorted(remap.keys()), dtype=np.int64)
            sorted_new = np.array([remap[int(k)] for k in sorted_old], dtype=np.int32)

        for y in range(0, rows, chunk_sz):
            for x in range(0, cols, chunk_sz):
                xs = min(chunk_sz, cols - x)
                ys = min(chunk_sz, rows - y)
                block = seg_band.ReadAsArray(x, y, xs, ys)
                if block is None or not np.any(block > 0):
                    continue
                if use_dense_lut:
                    cand = (block > 0) & (block <= max_remap_key)
                    if np.any(cand):
                        remapped = lut[block[cand]]
                        if np.any(remapped != block[cand]):
                            block[cand] = remapped
                            seg_band.WriteArray(block, x, y)
                else:
                    flat = block.ravel()
                    pos = np.searchsorted(sorted_old, flat)
                    matched = (pos < len(sorted_old)) & (sorted_old[np.minimum(pos, len(sorted_old) - 1)] == flat)
                    if np.any(matched):
                        block.ravel()[matched] = sorted_new[pos[matched]]
                        seg_band.WriteArray(block, x, y)

        seg_band.FlushCache()
        print(f"    [TILE STITCHING COMPLETE] Tile seams successfully stitched.")

    # --- Stage 1: Footprint ---
    def stage_1_generate_footprint(self, force_recompute=False):
        stage = 1
        ref_ras = self.s1_ras if self.s1_ras else self.s2_ras
        if not ref_ras or not ref_ras.exists():
            raise FileNotFoundError("Neither S1 nor S2 raster found.")

        ds_ref_chk = gdal.Open(str(ref_ras), gdal.GA_ReadOnly)
        ref_dims = (ds_ref_chk.RasterXSize, ds_ref_chk.RasterYSize) if ds_ref_chk else None
        ds_ref_chk = None

        if (
            self.footprint_mask.exists()
            and self.footprint_mask.stat().st_size > 1024
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.footprint_mask, [self.s1_ras, self.s2_ras], ref_dims)
        ):
            print(f"[Stage {stage}/{self.total_stages}] Footprint already exists ({self.footprint_mask.name}), skipping.")
            return

        print(f"[Stage {stage}/{self.total_stages}] Generating Multimodal Data Footprint (S1 SAR & S2 Optical Intersection)...")

        ds_s1 = gdal.Open(str(self.s1_ras)) if self.s1_ras else None
        ds_s2 = self._open_s2_aligned(ds_s1) if self.s2_ras else None
        ref_ds = ds_s1 if ds_s1 else ds_s2

        cols, rows = ref_ds.RasterXSize, ref_ds.RasterYSize
        gt, proj = ref_ds.GetGeoTransform(), ref_ds.GetProjection()

        s1_check_bands = []
        if ds_s1 and ds_s1.RasterCount > 0:
            nb1 = ds_s1.RasterCount
            s1_check_bands = sorted(list(set([1, max(1, nb1 // 4), max(1, nb1 // 2), max(1, (3 * nb1) // 4), nb1])))
        s2_check_bands = []
        if ds_s2 and ds_s2.RasterCount > 0:
            nb2 = ds_s2.RasterCount
            s2_check_bands = sorted(list(set([1, max(1, nb2 // 2), max(1, nb2 - 8)])))

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(
            str(self.footprint_mask), cols, rows, 1, gdal.GDT_Byte,
            options=get_gdal_creation_options(predictor=2)
        )
        out_ds.SetGeoTransform(gt)
        out_ds.SetProjection(proj)

        tile_size = 4096
        total_blocks = math.ceil(cols / tile_size) * math.ceil(rows / tile_size)
        done_blocks = 0

        for y in range(0, rows, tile_size):
            for x in range(0, cols, tile_size):
                xsize = min(tile_size, cols - x)
                ysize = min(tile_size, rows - y)

                mask = np.ones((ysize, xsize), dtype=bool)
                if ds_s1 and s1_check_bands:
                    s1_valid_cnt = np.zeros((ysize, xsize), dtype=np.int16)
                    for b_idx in s1_check_bands:
                        b_s1 = safe_read_tile(ds_s1, x, y, xsize, ysize, band_idx=b_idx)
                        s1_valid_cnt += ((b_s1 != 0) & (b_s1 != -9999) & (~np.isnan(b_s1))).astype(np.int16)
                    min_req_s1 = 2 if len(s1_check_bands) >= 3 else 1
                    mask = mask & (s1_valid_cnt >= min_req_s1)
                if ds_s2 and s2_check_bands:
                    s2_valid_cnt = np.zeros((ysize, xsize), dtype=np.int16)
                    for b_idx in s2_check_bands:
                        b_s2 = safe_read_tile(ds_s2, x, y, xsize, ysize, band_idx=b_idx)
                        s2_valid_cnt += ((b_s2 > 0) & (~np.isnan(b_s2))).astype(np.int16)
                    min_req_s2 = 2 if len(s2_check_bands) >= 3 else 1
                    mask = mask & (s2_valid_cnt >= min_req_s2)

                out_ds.GetRasterBand(1).WriteArray(mask.astype(np.uint8), x, y)
                done_blocks += 1
                if done_blocks % 10 == 0 or done_blocks == total_blocks:
                    pct = (done_blocks / total_blocks) * 100.0
                    print(f"    [FOOTPRINT PROGRESS] {done_blocks}/{total_blocks} blocks completed ({pct:.1f}%)", flush=True)

        out_ds.FlushCache()
        out_ds = None
        ds_s1 = None
        ds_s2 = None
        print(f"    Multimodal intersection footprint saved to {self.footprint_mask}")

    # --- Stage 2: Segmentation (LPIS / SAM / SLIC) ---
    def stage_2_segmentation(self, force_recompute=False):
        stage = 2
        ref_ras = self.s1_ras if self.s1_ras else self.s2_ras
        if not ref_ras or not ref_ras.exists():
            raise FileNotFoundError("Reference raster not found for segmentation.")

        ds = gdal.Open(str(ref_ras))
        cols, rows = ds.RasterXSize, ds.RasterYSize
        gt, proj = ds.GetGeoTransform(), ds.GetProjection()

        if (
            self.seg_tif.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.seg_tif, [self.footprint_mask, ref_ras], (cols, rows))
        ):
            ds = None
            print(f"[Stage {stage}/{self.total_stages}] Segmentation raster exists ({self.seg_tif.name}), skipping.")
            return

        print(f"[Stage {stage}/{self.total_stages}] Running Multimodal Image Segmentation ({self.seg_mode.upper()})...")

        if self.seg_mode == 'lpis':
            lpis_file = self._resolve_lpis_vector()
            if lpis_file and lpis_file.exists():
                print(f"    Loading official LPIS parcel vector from: {lpis_file}...")
                minx = gt[0]
                maxy = gt[3]
                maxx = minx + cols * gt[1]
                miny = maxy + rows * gt[5]

                try:
                    import pyogrio
                    info = pyogrio.read_info(str(lpis_file))
                    lpis_crs = info.get('crs')
                except Exception:
                    gdf_temp = gpd.read_file(str(lpis_file), rows=1)
                    lpis_crs = gdf_temp.crs.to_string() if gdf_temp.crs else None
                    info = {'fid_column': None}

                srs_target = osr.SpatialReference()
                srs_target.ImportFromWkt(proj)
                target_epsg = srs_target.GetAttrValue("AUTHORITY", 1) or "3857"

                from pyproj import Transformer
                transformer = Transformer.from_crs(f"EPSG:{target_epsg}", lpis_crs, always_xy=True)
                p1 = transformer.transform(minx, miny)
                p2 = transformer.transform(maxx, maxy)
                lpis_bbox = (min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1]))

                print(f"    Querying LPIS with spatial filter bbox: {lpis_bbox}")
                try:
                    import pyogrio
                    gdf = pyogrio.read_dataframe(str(lpis_file), bbox=lpis_bbox)
                except Exception:
                    gdf = gpd.read_file(str(lpis_file), bbox=lpis_bbox)

                print(f"    Loaded {len(gdf)} intersecting parcels. Reprojecting to EPSG:{target_epsg}...")
                gdf_target = gdf.to_crs(f"EPSG:{target_epsg}")

                # Always assign collision-free sequential 32-bit LPIS parcel IDs (avoids int32 truncation overflow on 64-bit cadastral IDs)
                if len(gdf_target) >= 2_147_483_647:
                    print("    [WARNING] LPIS parcel count exceeds int32 range (2.14B); ID wrap may occur.")
                gdf_target['lpis_id'] = np.arange(1, len(gdf_target) + 1, dtype=np.int32)
                id_col = 'lpis_id'

                temp_gpkg = self.seg_dir / f"temp_lpis_{self.sanitized_track}.gpkg"
                gdf_target.geometry = gdf_target.geometry.force_2d()
                gdf_target.to_file(str(temp_gpkg), driver="GPKG", engine="pyogrio")

                driver = gdal.GetDriverByName("GTiff")
                ds_out = driver.Create(str(self.seg_tif), cols, rows, 1, gdal.GDT_Int32,
                                       options=get_gdal_creation_options(predictor=2))
                ds_out.SetGeoTransform(gt)
                ds_out.SetProjection(proj)

                band = ds_out.GetRasterBand(1)
                band.SetNoDataValue(0)
                band.Fill(0)

                print(f"    Rasterizing parcels to {self.seg_tif.name} (burning column '{id_col}')...")
                gdal.Rasterize(ds_out, str(temp_gpkg), attribute=id_col, callback=gdal.TermProgress_nocb)

                # Strictly mask with multimodal footprint (S1 + S2 intersection)
                if self.footprint_mask.exists():
                    print(f"    Masking LPIS segmentation with multimodal footprint ({self.footprint_mask.name})...")
                    ds_foot = gdal.Open(str(self.footprint_mask))
                    tile_size = 4096
                    for y in range(0, rows, tile_size):
                        for x in range(0, cols, tile_size):
                            xsize = min(tile_size, cols - x)
                            ysize = min(tile_size, rows - y)
                            seg_block = band.ReadAsArray(x, y, xsize, ysize)
                            foot_block = ds_foot.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                            if np.any(foot_block == 0):
                                seg_block[foot_block == 0] = 0
                                band.WriteArray(seg_block, x, y)
                    ds_foot = None

                ds_out.FlushCache()
                ds_out = None
                if os.path.exists(temp_gpkg):
                    try: os.remove(temp_gpkg)
                    except: pass
                print(f"    [OK] LPIS segmentation raster created and masked with footprint: {self.seg_tif}")
                return
            else:
                print(f"    [WARNING] LPIS vector dataset not found. Falling back to SLIC.")

        # Create high-SNR seasonal SAR composite (April-August peak crop growth)
        try:
            comp_ras = self._create_seasonal_sar_composite()
        except Exception as e:
            print(f"    [WARNING] Seasonal SAR composite failed ({e}), falling back to summed composite.")
            try:
                comp_ras = self._create_summed_composite(ref_ras)
            except Exception:
                comp_ras = ref_ras

        if self.seg_mode == 'sam':
            self._run_python_segmentation_tiled(comp_ras, self.stage1_params, 'python_sam')
        else:
            # Physical ground area scale factor:
            # In Web Mercator (EPSG:3857), 1 pixel^2 shrinks by cos^2(phi), so 1 ha requires 100 / cos^2(phi) pixels.
            # In equal-area EPSG:3035, pixels are true 10m x 10m (lat_scale = 1.0).
            lat_scale = 1.0
            try:
                is_equal_area = ('3035' in str(proj)) or ('LAEA' in str(proj))
                is_mercator = ('3857' in str(proj)) or ('Pseudo-Mercator' in str(proj)) or ('Mercator' in str(proj))
                if is_mercator and not is_equal_area:
                    y_center = gt[3] + 0.5 * rows * gt[5]
                    if abs(y_center) > 10000.0:
                        cos2_phi = 1.0 / (math.cosh(y_center / 6378137.0) ** 2)
                        lat_scale = float(1.0 / max(cos2_phi, 0.05))
            except Exception:
                lat_scale = 1.0
            pixels_per_seg = max(10, int(round((self.slic_segment_ha * 100.0) * lat_scale)))
            tile_sz = 2048
            buf_sz = 64
            max_tile_pixels = (tile_sz + 2 * buf_sz) ** 2
            n_segments_tile = max(100, int(max_tile_pixels / pixels_per_seg))
            rag_info = f" | RAG Fusion: thresh={self.slic_rag_thresh}" if self.enable_slic_rag else " | RAG Fusion: Disabled"
            print(f"    [SLIC TUNING] Target parcel size: {self.slic_segment_ha:.2f} ha (~{pixels_per_seg} px, lat_scale={lat_scale:.2f}) | Compactness: {self.slic_compactness:.2f}{rag_info}")
            slic_params = {
                'tile_size': tile_sz,
                'buffer': buf_sz,
                'n_segments': n_segments_tile,
                'pixels_per_segment': pixels_per_seg,
                'lat_scale': lat_scale,
                'compactness': self.slic_compactness,
                'slic_sigma': 1.5,
                'min_size_factor': 0.2,
                'enable_rag': self.enable_slic_rag,
                'rag_thresh': self.slic_rag_thresh,
                'max_rag_parcel_ha': 15.0
            }
            self._run_python_segmentation_tiled(comp_ras, slic_params, 'python_slic')

    def _run_python_segmentation_tiled(self, ras_path: Path, params: dict, method: str):
        is_sam = (method == 'python_sam')
        method_label = "SAM" if is_sam else "SLIC"
        print(f"    Running Tiled Python Segmentation ({method_label})...")
        ds = gdal.Open(str(ras_path))
        ds_foot = gdal.Open(str(self.footprint_mask)) if self.footprint_mask.exists() else None

        cols = ds.RasterXSize
        rows = ds.RasterYSize
        gt = ds.GetGeoTransform()
        proj = ds.GetProjection()

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(str(self.seg_tif), cols, rows, 1, gdal.GDT_Int32,
                               options=get_gdal_creation_options(predictor=2))
        out_ds.SetGeoTransform(gt)
        out_ds.SetProjection(proj)
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(0)

        tile_size = params.get('tile_size', 2048)
        buffer = params.get('buffer', 64 if not is_sam else 128)
        global_seg_id = 1

        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        tile_tasks = []
        for y in range(0, rows, tile_size):
            for x in range(0, cols, tile_size):
                xsize_valid = min(tile_size, cols - x)
                ysize_valid = min(tile_size, rows - y)
                x_start_buf = max(0, x - buffer)
                y_start_buf = max(0, y - buffer)
                x_end_buf = min(cols, x + xsize_valid + buffer)
                y_end_buf = min(rows, y + ysize_valid + buffer)
                xsize_buf = x_end_buf - x_start_buf
                ysize_buf = y_end_buf - y_start_buf

                if ds_foot:
                    band_foot = ds_foot.GetRasterBand(1)
                    arr_foot = band_foot.ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf)
                    valid_mask = arr_foot > 0 if arr_foot is not None else None
                else:
                    band = ds.GetRasterBand(1)
                    arr = band.ReadAsArray(x_start_buf, y_start_buf, xsize_buf, ysize_buf)
                    valid_mask = np.nan_to_num(arr) > 0 if arr is not None else None

                if valid_mask is not None and np.any(valid_mask):
                    tile_tasks.append((x, y, xsize_valid, ysize_valid, x_start_buf, y_start_buf, xsize_buf, ysize_buf, buffer))

        total_tasks = len(tile_tasks)
        print(f"    Total active tiles to process with {method_label}: {total_tasks}")

        if is_sam:
            sam_dev = str(params.get('sam_device', 'cpu')).lower()
            max_workers = 1 if sam_dev.startswith('cuda') else min(8, os.cpu_count() or 4)
            worker_fn = sam_worker
        else:
            # Parallel multi-core SLIC: use available CPU cores (leaving 2 for system responsiveness)
            max_workers = max(1, min(14, (os.cpu_count() or 4) - 2))
            worker_fn = slic_worker
            print(f"    [MULTI-CORE SLIC] Parallelizing across {max_workers} CPU worker processes.")

        mp_ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as executor:
            futures = {
                executor.submit(worker_fn, task, str(ras_path), str(self.footprint_mask) if self.footprint_mask.exists() else None, params): task
                for task in tile_tasks
            }
            completed_count = 0
            for future in as_completed(futures):
                x, y, segments, valid_mask_crop = future.result()
                completed_count += 1
                pct = (completed_count / total_tasks) * 100.0
                print(f"    [{method_label} PROGRESS] Tile {completed_count}/{total_tasks} ({pct:.1f}%) finished (x={x}, y={y}) | Total segments: {global_seg_id-1:,}", flush=True)

                if segments is not None:
                    seg_valid_mask = segments > 0
                    unique_segs = np.unique(segments[seg_valid_mask])
                    if len(unique_segs) > 0:
                        max_seg = segments.max()
                        mapping = np.zeros(max_seg + 1, dtype=np.int32)
                        mapping[unique_segs] = np.arange(global_seg_id, global_seg_id + len(unique_segs))
                        segments = mapping[segments]
                        segments[~valid_mask_crop] = 0
                        global_seg_id += len(unique_segs)
                    else:
                        segments[~valid_mask_crop] = 0
                    out_band.WriteArray(segments.astype(np.int32), x, y)
                else:
                    for task in tile_tasks:
                        if task[0] == x and task[1] == y:
                            xsize_valid, ysize_valid = task[2], task[3]
                            out_band.WriteArray(np.zeros((ysize_valid, xsize_valid), dtype=np.int32), x, y)
                            break

        # Stitch tile seams to eliminate boundary-cut parcel fracturing
        if not is_sam:
            self._stitch_tile_seams(out_ds, tile_size, cols, rows, ras_path)
            print("    [SIEVE FILTER] Absorbing isolated micro-slivers (< 30 px) into adjacent parcels...")
            foot_mask_band = ds_foot.GetRasterBand(1) if ds_foot else None
            gdal.SieveFilter(out_band, foot_mask_band, out_band, 30, 8, callback=None)
            if ds_foot:
                for sy in range(0, rows, 4096):
                    for sx in range(0, cols, 4096):
                        sxs = min(4096, cols - sx)
                        sysz = min(4096, rows - sy)
                        f_blk = foot_mask_band.ReadAsArray(sx, sy, sxs, sysz)
                        if f_blk is not None and np.any(f_blk == 0):
                            s_blk = out_band.ReadAsArray(sx, sy, sxs, sysz)
                            s_blk[f_blk == 0] = 0
                            out_band.WriteArray(s_blk, sx, sy)

        out_band.FlushCache()
        out_ds = None
        ds = None
        ds_foot = None
        print(f"    Segmentation completed: {self.seg_tif}")

    # --- Stage 3: Sample Point Split (70/30) ---
    def stage_3_split_samples(self, force_recompute=False, learn_frac=0.7, random_state=42):
        stage = 3
        if (
            self.learn_shp.exists()
            and self.control_shp.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.learn_shp, [self.seg_tif, self.sample_shp])
        ):
            print(f"[Stage {stage}/{self.total_stages}] Train/Validation sample split exists, skipping.")
            return

        print(f"[Stage {stage}/{self.total_stages}] Performing Stratified Train/Control Split...")
        if not self.sample_shp or not self.sample_shp.exists():
            raise FileNotFoundError(f"Sample shapefile not found at {self.sample_shp}")

        gdf = gpd.read_file(str(self.sample_shp), engine="pyogrio")
        crop_col = 'crop_id' if 'crop_id' in gdf.columns else 'code'
        gdf['crop_id'] = gdf[crop_col].astype(int)

        seg_ids = np.zeros(len(gdf), dtype=np.int64)
        in_orbit_mask = np.zeros(len(gdf), dtype=bool)
        xs_proj = np.zeros(len(gdf), dtype=np.float64)
        ys_proj = np.zeros(len(gdf), dtype=np.float64)

        has_seg_ras = bool(self.seg_tif and self.seg_tif.exists())
        if has_seg_ras:
            seg_ds = None
            try:
                seg_ds = gdal.Open(str(self.seg_tif), gdal.GA_ReadOnly)
                if seg_ds is not None:
                    seg_band = seg_ds.GetRasterBand(1)
                    cols, rows = seg_ds.RasterXSize, seg_ds.RasterYSize
                    inv_gt = gdal.InvGeoTransform(seg_ds.GetGeoTransform())
                    proj = seg_ds.GetProjection()
                    if proj and gdf.crs:
                        from pyproj import CRS
                        target_crs = CRS.from_wkt(proj)
                        gdf_proj = gdf.to_crs(target_crs) if gdf.crs != target_crs else gdf
                    else:
                        gdf_proj = gdf
                    xs_proj = gdf_proj.geometry.x.values if hasattr(gdf_proj.geometry, 'x') else gdf_proj.geometry.centroid.x.values
                    ys_proj = gdf_proj.geometry.y.values if hasattr(gdf_proj.geometry, 'y') else gdf_proj.geometry.centroid.y.values
                    pxs = np.floor(inv_gt[0] + inv_gt[1] * xs_proj + inv_gt[2] * ys_proj).astype(int)
                    pys = np.floor(inv_gt[3] + inv_gt[4] * xs_proj + inv_gt[5] * ys_proj).astype(int)
                    for i, (px, py) in enumerate(zip(pxs, pys)):
                        if 0 <= px < cols and 0 <= py < rows:
                            arr = seg_band.ReadAsArray(int(px), int(py), 1, 1)
                            if arr is not None and int(arr[0, 0]) > 0:
                                seg_ids[i] = int(arr[0, 0])
                                in_orbit_mask[i] = True
            except Exception as e:
                print(f"    [WARNING] Could not group sample split by segment ID: {e}")
            finally:
                seg_ds = None

        if has_seg_ras and np.any(in_orbit_mask):
            excluded_outside = int(np.sum(~in_orbit_mask))
            gdf = gdf[in_orbit_mask].copy()
            seg_ids = seg_ids[in_orbit_mask]
            xs_proj = xs_proj[in_orbit_mask]
            ys_proj = ys_proj[in_orbit_mask]
            if excluded_outside > 0:
                print(f"    Filtered national samples to active orbit footprint: {len(gdf)} inside orbit ({excluded_outside} outside orbit excluded).")
        else:
            seg_ids = np.arange(1, len(gdf) + 1, dtype=np.int64)
            if gdf.crs is not None:
                gdf_m = gdf.to_crs("EPSG:3035") if str(gdf.crs) != "EPSG:3035" else gdf
                xs_proj = gdf_m.geometry.x.values if hasattr(gdf_m.geometry, 'x') else gdf_m.geometry.centroid.x.values
                ys_proj = gdf_m.geometry.y.values if hasattr(gdf_m.geometry, 'y') else gdf_m.geometry.centroid.y.values

        # Prevent same-segment cross-class leakage: assign each segment its canonical majority crop_id
        gdf['_seg_id_real'] = seg_ids
        if has_seg_ras and len(gdf) > 0:
            seg_majority = {}
            multi_cls_segs = 0
            for sid_val, grp in gdf.groupby('_seg_id_real'):
                vc = grp['crop_id'].value_counts()
                if len(vc) > 1:
                    multi_cls_segs += 1
                seg_majority[sid_val] = int(vc.index[0])
            if multi_cls_segs > 0:
                print(f"    [LEAKAGE GUARD] Canonicalized {multi_cls_segs} multi-point segments to majority crop_id to prevent same-segment ambiguity.")
                gdf['crop_id'] = gdf['_seg_id_real'].map(seg_majority).astype(int)

        # Optional spatial block grouping (--spatial_block_km)
        block_km = float(getattr(self, 'spatial_block_km', 0.0) or 0.0)
        if block_km > 0.0 and len(gdf) > 0:
            try:
                gdf_3035 = gdf.to_crs("EPSG:3035") if (gdf.crs is not None) else gdf
                bx = gdf_3035.geometry.x.values if hasattr(gdf_3035.geometry, 'x') else gdf_3035.geometry.centroid.x.values
                by = gdf_3035.geometry.y.values if hasattr(gdf_3035.geometry, 'y') else gdf_3035.geometry.centroid.y.values
            except Exception:
                bx, by = xs_proj, ys_proj
            block_m = block_km * 1000.0
            block_codes = (
                np.floor(bx / block_m).astype(np.int64) * 1000003
                + np.floor(by / block_m).astype(np.int64)
            )
            seg_to_block = {}
            for s_v, b_v in zip(gdf['_seg_id_real'].values, block_codes):
                if s_v not in seg_to_block:
                    seg_to_block[s_v] = int(b_v)
            gdf['_split_group'] = gdf['_seg_id_real'].map(seg_to_block).astype(np.int64)
            print(f"    [SPATIAL BLOCK SPLIT] Grouping by {block_km:.1f} km tiles ({gdf['_split_group'].nunique()} spatial blocks).")
        else:
            gdf['_split_group'] = gdf['_seg_id_real']

        rng = np.random.RandomState(random_state)
        use_sgkf = (block_km > 0.0)
        gdf_train = None
        gdf_val = None

        if use_sgkf and gdf['_split_group'].nunique() >= 4 and gdf['crop_id'].nunique() >= 2:
            try:
                target_val_frac = max(0.05, 1.0 - float(learn_frac))
                n_splits = max(2, min(10, int(round(1.0 / target_val_frac))))
                sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                best_diff = float('inf')
                best_tr, best_val = None, None
                for cand_tr, cand_val in sgkf.split(gdf, gdf['crop_id'].values, groups=gdf['_split_group'].values):
                    if len(cand_tr) == 0 or len(cand_val) == 0:
                        continue
                    diff = abs((len(cand_val) / len(gdf)) - target_val_frac)
                    if diff < best_diff:
                        best_diff = diff
                        best_tr, best_val = cand_tr, cand_val
                if best_tr is not None:
                    gdf_train = gdf.iloc[best_tr].copy()
                    gdf_val = gdf.iloc[best_val].copy()
            except Exception as e:
                print(f"    [WARNING] Spatial StratifiedGroupKFold failed ({e}), falling back to segment-grouped split.")

        if gdf_train is None:
            group_primary_crop = gdf.groupby('_split_group')['crop_id'].agg(lambda s: int(s.value_counts().index[0]))
            train_groups, val_groups = set(), set()
            for cid, g_series in group_primary_crop.groupby(group_primary_crop):
                u_grps = g_series.index.to_numpy()
                if len(u_grps) <= 1:
                    train_groups.update(u_grps.tolist())
                else:
                    perm = rng.permutation(u_grps)
                    n_tr = max(1, int(round(len(perm) * learn_frac)))
                    if n_tr >= len(perm):
                        n_tr = len(perm) - 1
                    train_groups.update(perm[:n_tr].tolist())
                    val_groups.update(perm[n_tr:].tolist())
            val_groups -= train_groups
            is_val = gdf['_split_group'].isin(val_groups)
            gdf_train = gdf[~is_val].copy()
            gdf_val = gdf[is_val].copy()

        # Hard invariant check: zero segment overlap between learn and control
        tr_segs = set(gdf_train['_seg_id_real'].tolist())
        val_overlap = gdf_val['_seg_id_real'].isin(tr_segs)
        if val_overlap.any():
            gdf_val = gdf_val[~val_overlap].copy()

        gdf_train['seg_id'] = gdf_train['_seg_id_real'].astype(np.int64)
        gdf_val['seg_id'] = gdf_val['_seg_id_real'].astype(np.int64)
        gdf_train = gdf_train.drop(columns=['_seg_id_real', '_split_group'])
        gdf_val = gdf_val.drop(columns=['_seg_id_real', '_split_group'])

        gdf_train.to_file(str(self.learn_shp), engine="pyogrio")
        gdf_val.to_file(str(self.control_shp), engine="pyogrio")
        print(f"    Split {len(gdf)} points (parcel-grouped, 0 segment overlap) -> {len(gdf_train)} train, {len(gdf_val)} validation.")

    # --- Shared Extraction Helpers (Stage 4 + Stage 6) ---
    @staticmethod
    def _read_raw_tile_band(band, x: int, y: int, xsize: int, ysize: int) -> Optional[np.ndarray]:
        """Reads a 2D window from a GDAL band with boundary clamping and zero/NaN preservation."""
        ds_xsize, ds_ysize = band.XSize, band.YSize
        if x >= ds_xsize or y >= ds_ysize or (x + xsize) <= 0 or (y + ysize) <= 0:
            return None
        src_x, src_y = max(0, x), max(0, y)
        dst_x, dst_y = max(0, -x), max(0, -y)
        rx = min(xsize - dst_x, ds_xsize - src_x)
        ry = min(ysize - dst_y, ds_ysize - src_y)
        if rx <= 0 or ry <= 0:
            return None
        arr = band.ReadAsArray(src_x, src_y, rx, ry)
        if arr is None:
            return None
        if rx == xsize and ry == ysize and dst_x == 0 and dst_y == 0:
            return arr
        out = np.full((ysize, xsize), np.nan, dtype=np.float32)
        out[dst_y:dst_y + ry, dst_x:dst_x + rx] = arr.astype(np.float32)
        return out

    def _collect_modality_meta(self, ds_s1, ds_s2, ds_nisar, device: str) -> dict:
        nbands_s1 = ds_s1.RasterCount if ds_s1 else 0
        nbands_s2 = ds_s2.RasterCount if ds_s2 else 0
        nbands_nisar = ds_nisar.RasterCount if ds_nisar else 0
        nisar_bpd = 4 if (nbands_nisar > 0 and nbands_nisar % 4 == 0) else (2 if nbands_nisar > 0 else 4)
        num_dates_s1 = nbands_s1 // 2
        num_dates_s2 = nbands_s2 // 9
        num_dates_nisar = nbands_nisar // nisar_bpd if nbands_nisar > 0 else 0

        s1_band_descs = [ds_s1.GetRasterBand(b).GetDescription() for b in range(1, nbands_s1 + 1)] if ds_s1 else []
        s1_dtypes = [ds_s1.GetRasterBand(b).DataType for b in range(1, nbands_s1 + 1)] if ds_s1 else []
        s1_scales = [ds_s1.GetRasterBand(b).GetScale() for b in range(1, nbands_s1 + 1)] if ds_s1 else []
        s1_nodatas = [ds_s1.GetRasterBand(b).GetNoDataValue() for b in range(1, nbands_s1 + 1)] if ds_s1 else []
        s2_nodatas = [ds_s2.GetRasterBand(b).GetNoDataValue() for b in range(1, nbands_s2 + 1)] if ds_s2 else []
        nisar_nodatas = [ds_nisar.GetRasterBand(b).GetNoDataValue() for b in range(1, nbands_nisar + 1)] if ds_nisar else []

        months_s1 = [parse_month_from_description(ds_s1.GetRasterBand(b).GetDescription()) for b in range(1, num_dates_s1 + 1)] if ds_s1 else [0]
        months_s2 = [parse_month_from_description(ds_s2.GetRasterBand(b).GetDescription()) for b in range(1, nbands_s2 + 1, 9)] if ds_s2 else [0]
        months_nisar = [parse_month_from_description(ds_nisar.GetRasterBand(b).GetDescription()) for b in range(1, nbands_nisar + 1, nisar_bpd)] if ds_nisar else [0]
        nisar_is_db = ("db" in str(ds_nisar.GetRasterBand(1).GetDescription()).lower()) if (ds_nisar and nbands_nisar > 0) else True
        needs_s2_boa_offset = _check_s2_needs_boa_offset_correction(ds_s2)

        month_tensor_s1 = torch.tensor(months_s1, dtype=torch.long, device=device)
        month_tensor_s2 = torch.tensor(months_s2, dtype=torch.long, device=device)
        month_tensor_nisar = torch.tensor(months_nisar, dtype=torch.long, device=device)
        month_tensor_joint = torch.tensor(months_s1 if num_dates_s1 >= num_dates_s2 else months_s2, dtype=torch.long, device=device)
        s1_doys, s2_doys = parse_chronological_doys(ds_s1, num_dates_s1, ds_s2, num_dates_s2)

        return {
            'nbands_s1': nbands_s1, 'nbands_s2': nbands_s2, 'nbands_nisar': nbands_nisar,
            'nisar_bpd': nisar_bpd, 'num_dates_s1': num_dates_s1, 'num_dates_s2': num_dates_s2,
            'num_dates_nisar': num_dates_nisar, 's1_band_descs': s1_band_descs,
            's1_dtypes': s1_dtypes, 's1_scales': s1_scales, 's1_nodatas': s1_nodatas,
            's2_nodatas': s2_nodatas, 'nisar_nodatas': nisar_nodatas,
            'months_s1': months_s1, 'months_s2': months_s2, 'months_nisar': months_nisar,
            'nisar_is_db': nisar_is_db, 'needs_s2_boa_offset': needs_s2_boa_offset,
            'month_tensor_s1': month_tensor_s1, 'month_tensor_s2': month_tensor_s2,
            'month_tensor_nisar': month_tensor_nisar, 'month_tensor_joint': month_tensor_joint,
            's1_doys': s1_doys, 's2_doys': s2_doys,
        }

    def _accumulate_tile_stats(
        self,
        flat_idx: np.ndarray,
        minlength: int,
        x: int,
        y: int,
        xsize: int,
        ysize: int,
        ds_s1,
        ds_s2,
        ds_nisar,
        meta: dict,
        s1_sums: Optional[np.ndarray],
        s1_sq: Optional[np.ndarray],
        s1_cnt: Optional[np.ndarray],
        s2_sums: Optional[np.ndarray],
        s2_sq: Optional[np.ndarray],
        s2_cnt: Optional[np.ndarray],
        nisar_sums: Optional[np.ndarray],
        nisar_sq: Optional[np.ndarray],
        nisar_cnt: Optional[np.ndarray],
        active_mask: Optional[np.ndarray] = None,
    ):
        """
        Accumulates exact per-band valid pixel sums, squared sums, and counts using flat object indices [0..minlength-2]
        (where minlength-1 is reserved as background/ignored). Excludes NoData per band (including Int16 S1 -32768
        while preserving valid Int16 0.00 dB) so missing dates never bias segment means toward 0.
        """
        valid_obj_flat = (flat_idx < (minlength - 1)) if active_mask is None else (active_mask.ravel() & (flat_idx < (minlength - 1)))
        if not np.any(valid_obj_flat):
            return
        n_objs = minlength - 1

        if ds_s1 is not None and s1_sums is not None:
            for b in range(meta['nbands_s1']):
                raw_b = self._read_raw_tile_band(ds_s1.GetRasterBand(b + 1), x, y, xsize, ysize)
                if raw_b is None:
                    continue
                ndv = meta['s1_nodatas'][b]
                if meta['s1_dtypes'][b] == gdal.GDT_Int16:
                    scale = meta['s1_scales'][b]
                    scale = float(scale) if (scale is not None and scale != 0) else 0.01
                    ndv_use = float(ndv) if (ndv is not None and np.isfinite(ndv)) else -32768.0
                    raw_f = raw_b.astype(np.float32)
                    v_pix = np.isfinite(raw_f) & (raw_f != ndv_use)
                    arr_db = raw_f * scale
                else:
                    arr_db = raw_b.astype(np.float32)
                    v_pix = np.isfinite(arr_db) & (arr_db != 0.0)
                    if ndv is not None and np.isfinite(ndv):
                        v_pix &= (arr_db != float(ndv))

                m_flat = valid_obj_flat & v_pix.ravel()
                if not np.any(m_flat):
                    continue
                idx_m = flat_idx[m_flat]
                lin_m = np.power(10.0, np.clip(arr_db.ravel()[m_flat].astype(np.float64), -45.0, 15.0) / 10.0)
                s1_sums[:, b] += np.bincount(idx_m, weights=lin_m, minlength=n_objs)
                s1_sq[:, b] += np.bincount(idx_m, weights=lin_m ** 2, minlength=n_objs)
                s1_cnt[:, b] += np.bincount(idx_m, minlength=n_objs)

        if ds_s2 is not None and s2_sums is not None:
            for b in range(meta['nbands_s2']):
                raw_b = self._read_raw_tile_band(ds_s2.GetRasterBand(b + 1), x, y, xsize, ysize)
                if raw_b is None:
                    continue
                arr = raw_b.astype(np.float32)
                ndv = meta['s2_nodatas'][b]
                v_pix = np.isfinite(arr) & (arr > 0.0)
                if ndv is not None and np.isfinite(ndv):
                    v_pix &= (arr != float(ndv))
                m_flat = valid_obj_flat & v_pix.ravel()
                if not np.any(m_flat):
                    continue
                idx_m = flat_idx[m_flat]
                vals_m = arr.ravel()[m_flat].astype(np.float64)
                if meta['needs_s2_boa_offset']:
                    vals_m = np.maximum(1.0, vals_m - 1000.0)
                s2_sums[:, b] += np.bincount(idx_m, weights=vals_m, minlength=n_objs)
                s2_sq[:, b] += np.bincount(idx_m, weights=vals_m ** 2, minlength=n_objs)
                s2_cnt[:, b] += np.bincount(idx_m, minlength=n_objs)

        if ds_nisar is not None and nisar_sums is not None:
            bpd = meta['nisar_bpd']
            for b in range(meta['nbands_nisar']):
                raw_b = self._read_raw_tile_band(ds_nisar.GetRasterBand(b + 1), x, y, xsize, ysize)
                if raw_b is None:
                    continue
                arr = raw_b.astype(np.float32)
                ndv = meta['nisar_nodatas'][b]
                v_pix = np.isfinite(arr) & (arr != 0.0)
                if ndv is not None and np.isfinite(ndv):
                    v_pix &= (arr != float(ndv))
                m_flat = valid_obj_flat & v_pix.ravel()
                if not np.any(m_flat):
                    continue
                idx_m = flat_idx[m_flat]
                vals_raw = arr.ravel()[m_flat].astype(np.float64)
                if (b % bpd) in (0, 1):
                    if meta['nisar_is_db'] or np.any(vals_raw < -0.5):
                        vals_m = np.power(10.0, np.clip(vals_raw, -45.0, 15.0) / 10.0)
                    else:
                        vals_m = np.clip(vals_raw, 1e-6, 10.0)
                else:
                    vals_m = vals_raw
                nisar_sums[:, b] += np.bincount(idx_m, weights=vals_m, minlength=n_objs)
                nisar_sq[:, b] += np.bincount(idx_m, weights=vals_m ** 2, minlength=n_objs)
                nisar_cnt[:, b] += np.bincount(idx_m, minlength=n_objs)

    def _compute_feature_matrix_from_accumulators(
        self,
        n_objs: int,
        latlons: np.ndarray,
        meta: dict,
        extractor,
        device: str,
        s1_sums: Optional[np.ndarray],
        s1_sq: Optional[np.ndarray],
        s1_cnt: Optional[np.ndarray],
        s2_sums: Optional[np.ndarray],
        s2_sq: Optional[np.ndarray],
        s2_cnt: Optional[np.ndarray],
        nisar_sums: Optional[np.ndarray],
        nisar_sq: Optional[np.ndarray],
        nisar_cnt: Optional[np.ndarray],
        include_presto_nisar: bool = False,
        aggregate_monthly: bool = True,
        batch_size: int = 256,
        progress_label: Optional[str] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Builds full multimodal feature matrix and matching ordered column names from segment accumulators."""
        feat_blocks = []
        feat_names = []

        s1_means, s1_stds, s1_profiles = None, None, None
        if s1_sums is not None and meta['nbands_s1'] > 0:
            c_safe = np.maximum(s1_cnt, 1).astype(np.float64)
            m_lin = s1_sums / c_safe
            v_lin = np.maximum(0.0, (s1_sq / c_safe) - (m_lin ** 2))
            sd_lin = np.sqrt(v_lin)
            has_obs = s1_cnt > 0
            s1_means = np.where(has_obs, 10.0 * np.log10(np.maximum(m_lin, 1e-4)), np.nan).astype(np.float32)
            s1_stds = np.where(has_obs, sd_lin / np.maximum(m_lin, 1e-6), np.nan).astype(np.float32)
            feat_blocks.append(s1_means)
            feat_names.extend([f's1_b{b_i}' for b_i in range(meta['nbands_s1'])])

            nd1 = meta['num_dates_s1']
            s1_profiles = np.full((n_objs, nd1, 2), np.nan, dtype=np.float32)
            s1_profiles[:, :, 0] = (s1_means[:, nd1:2 * nd1] + 25.0) / 25.0
            s1_profiles[:, :, 1] = (s1_means[:, :nd1] + 25.0) / 25.0

        s2_means, s2_stds, s2_profiles = None, None, None
        if s2_sums is not None and meta['nbands_s2'] > 0:
            c_safe = np.maximum(s2_cnt, 1).astype(np.float64)
            m_s2 = s2_sums / c_safe
            v_s2 = np.maximum(0.0, (s2_sq / c_safe) - (m_s2 ** 2))
            has_obs = s2_cnt > 0
            s2_means = np.where(has_obs, m_s2, np.nan).astype(np.float32)
            s2_stds = np.where(has_obs, np.sqrt(v_s2), np.nan).astype(np.float32)
            feat_blocks.append(s2_means)
            feat_names.extend([f's2_b{b_i}' for b_i in range(meta['nbands_s2'])])

            nd2 = meta['num_dates_s2']
            s2_profiles = (s2_means.reshape(n_objs, nd2, 9) / 10000.0).astype(np.float32)

        nisar_means, nisar_stds, nisar_profiles = None, None, None
        if nisar_sums is not None and meta['nbands_nisar'] > 0:
            bpd = meta['nisar_bpd']
            nbn = meta['nbands_nisar']
            ndn = meta['num_dates_nisar']
            c_safe = np.maximum(nisar_cnt, 1).astype(np.float64)
            m_n = nisar_sums / c_safe
            v_n = np.maximum(0.0, (nisar_sq / c_safe) - (m_n ** 2))
            sd_n = np.sqrt(v_n)
            has_obs = nisar_cnt > 0
            nisar_means = np.full((n_objs, nbn), np.nan, dtype=np.float32)
            nisar_stds = np.full((n_objs, nbn), np.nan, dtype=np.float32)
            for b_i in range(nbn):
                if (b_i % bpd) in (0, 1):
                    nisar_means[:, b_i] = np.where(has_obs[:, b_i], 10.0 * np.log10(np.maximum(m_n[:, b_i], 1e-4)), np.nan)
                    nisar_stds[:, b_i] = np.where(has_obs[:, b_i], sd_n[:, b_i] / np.maximum(m_n[:, b_i], 1e-6), np.nan)
                else:
                    nisar_means[:, b_i] = np.where(has_obs[:, b_i], m_n[:, b_i], np.nan)
                    nisar_stds[:, b_i] = np.where(has_obs[:, b_i], sd_n[:, b_i], np.nan)
            feat_blocks.append(nisar_means)
            feat_names.extend([f'nisar_b{b_i}' for b_i in range(nbn)])

            if include_presto_nisar and ndn > 0:
                nisar_profiles = np.full((n_objs, ndn, 2), np.nan, dtype=np.float32)
                for d in range(ndn):
                    nisar_profiles[:, d, 0] = (nisar_means[:, d * bpd] + 25.0) / 25.0
                    nisar_profiles[:, d, 1] = (nisar_means[:, d * bpd + 1] + 25.0) / 25.0

        phys_indices, phys_names = compute_vegetation_and_sar_indices(
            s1_means, s2_means, meta['num_dates_s1'], meta['num_dates_s2'],
            s1_stds=s1_stds, s2_stds=s2_stds,
            nisar_means=nisar_means, num_dates_nisar=meta['num_dates_nisar'],
            nisar_stds=nisar_stds, nisar_bands_per_date=meta['nisar_bpd'],
            s1_band_descs=meta['s1_band_descs'], s1_doys=meta['s1_doys'], s2_doys=meta['s2_doys']
        )
        if phys_indices.shape[1] > 0:
            feat_blocks.append(phys_indices)
            feat_names.extend(phys_names)

        n_batches = math.ceil(n_objs / batch_size) if n_objs > 0 else 0
        joint_chunks, s1_chunks, s2_chunks, nisar_chunks = [], [], [], []
        for b_idx in range(n_batches):
            s_i = b_idx * batch_size
            e_i = min(n_objs, (b_idx + 1) * batch_size)
            b_ll = torch.tensor(latlons[s_i:e_i], dtype=torch.float32, device=device)
            b_s1_t = torch.from_numpy(s1_profiles[s_i:e_i]).to(device) if s1_profiles is not None else None
            b_s2_t = torch.from_numpy(s2_profiles[s_i:e_i]).to(device) if s2_profiles is not None else None
            b_nisar_t = torch.from_numpy(nisar_profiles[s_i:e_i]).to(device) if nisar_profiles is not None else None

            joint_chunks.append(extractor.get_joint_embeddings(
                b_s1_t, b_s2_t, b_ll, meta['month_tensor_joint'],
                s1_doys=meta['s1_doys'], s2_doys=meta['s2_doys'],
                s1_months=meta['month_tensor_s1'], s2_months=meta['month_tensor_s2'],
                aggregate_monthly=aggregate_monthly
            ))
            if b_s1_t is not None:
                s1_chunks.append(extractor.get_s1_embeddings(b_s1_t, b_ll, meta['month_tensor_s1'], aggregate_monthly=aggregate_monthly))
            if b_s2_t is not None:
                s2_chunks.append(extractor.get_s2_embeddings(b_s2_t, b_ll, meta['month_tensor_s2'], aggregate_monthly=aggregate_monthly))
            if b_nisar_t is not None:
                nisar_chunks.append(extractor.get_s1_embeddings(b_nisar_t, b_ll, meta['month_tensor_nisar'], aggregate_monthly=aggregate_monthly))

            if progress_label and (n_batches > 1):
                sys.stdout.write(f"\r    {progress_label}: {e_i}/{n_objs} segments ({(e_i/n_objs*100):.1f}%)...  ")
                sys.stdout.flush()

        if joint_chunks:
            j_arr = np.vstack(joint_chunks).astype(np.float32)
            feat_blocks.append(j_arr)
            feat_names.extend([f'presto_joint_{f_i}' for f_i in range(j_arr.shape[1])])
        if s1_chunks:
            s1_e = np.vstack(s1_chunks).astype(np.float32)
            feat_blocks.append(s1_e)
            feat_names.extend([f'presto_s1_{f_i}' for f_i in range(s1_e.shape[1])])
        if s2_chunks:
            s2_e = np.vstack(s2_chunks).astype(np.float32)
            feat_blocks.append(s2_e)
            feat_names.extend([f'presto_s2_{f_i}' for f_i in range(s2_e.shape[1])])
        if nisar_chunks:
            n_e = np.vstack(nisar_chunks).astype(np.float32)
            feat_blocks.append(n_e)
            feat_names.extend([f'presto_nisar_{f_i}' for f_i in range(n_e.shape[1])])

        X_mat = np.hstack(feat_blocks).astype(np.float32) if feat_blocks else np.zeros((n_objs, 0), dtype=np.float32)
        return X_mat, feat_names

    # --- Stage 4: Multimodal Feature Extraction (Enhanced Vectorized Chunk I/O) ---
    def stage_4_selection(self, force_recompute=False):
        stage = 4
        if (
            self.sel_csv.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.sel_csv, [self.learn_shp, self.seg_tif, self.s1_ras, self.s2_ras, self.nisar_ras])
        ):
            try:
                df_test = pd.read_csv(self.sel_csv, nrows=5)
                n_feats = df_test.shape[1] - 2
                csv_has_nisar = any('nisar' in str(c).lower() for c in df_test.columns)
                if self.s1_ras and self.s2_ras and n_feats < 400:
                    print(f"[Stage {stage}/{self.total_stages}] Existing CSV has only {n_feats} features (expected ~450+ multimodal features). Re-extracting...")
                elif bool(self.nisar_ras) != csv_has_nisar:
                    print(f"[Stage {stage}/{self.total_stages}] NISAR modality state changed (NISAR present={bool(self.nisar_ras)}, CSV has NISAR={csv_has_nisar}). Re-extracting...")
                else:
                    print(f"[Stage {stage}/{self.total_stages}] Multimodal features already extracted ({n_feats} features in {self.sel_csv.name}), skipping.")
                    return
            except Exception:
                pass

        print(f"[Stage {stage}/{self.total_stages}] Extracting Multimodal Features (S1 Sigma0 + S2 Optical + Joint Presto + Physical Indices)...")
        device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        extractor = PrestoMultimodalExtractor(device=device)

        gdf = gpd.read_file(str(self.learn_shp), engine="pyogrio")
        seg_ds = ds_s1 = ds_s2 = ds_nisar = foot_ds = None
        try:
            seg_ds = gdal.Open(str(self.seg_tif))
            seg_band = seg_ds.GetRasterBand(1)
            cols, rows = seg_ds.RasterXSize, seg_ds.RasterYSize
            gt = seg_ds.GetGeoTransform()
            inv_gt = gdal.InvGeoTransform(gt)
            proj = seg_ds.GetProjection()

            gdf_wgs84 = gdf.to_crs("EPSG:4326")
            if proj and gdf.crs:
                from pyproj import CRS
                target_crs = CRS.from_wkt(proj)
                gdf_proj = gdf.to_crs(target_crs) if gdf.crs != target_crs else gdf
            else:
                gdf_proj = gdf

            if hasattr(gdf_proj.geometry, 'x'):
                xs, ys = gdf_proj.geometry.x.values, gdf_proj.geometry.y.values
            else:
                xs, ys = gdf_proj.geometry.centroid.x.values, gdf_proj.geometry.centroid.y.values

            pxs = np.floor(inv_gt[0] + inv_gt[1] * xs + inv_gt[2] * ys).astype(int)
            pys = np.floor(inv_gt[3] + inv_gt[4] * xs + inv_gt[5] * ys).astype(int)
            crop_ids = gdf['crop_id'].values

            target_segments = {}
            segment_coords = {}
            for idx, (px, py, cid) in enumerate(zip(pxs, pys, crop_ids)):
                if 0 <= px < cols and 0 <= py < rows:
                    sid_arr = seg_band.ReadAsArray(int(px), int(py), 1, 1)
                    sid = int(sid_arr[0, 0]) if sid_arr is not None else 0
                    if sid > 0:
                        target_segments[sid] = int(cid)
                        geom_wgs = gdf_wgs84.iloc[idx].geometry
                        centroid_wgs = geom_wgs.centroid if hasattr(geom_wgs, 'centroid') else geom_wgs
                        segment_coords[sid] = (centroid_wgs.y, centroid_wgs.x)

            print(f"    Found {len(target_segments)} unique training segments.")
            if not target_segments:
                raise RuntimeError("No valid training segments intersected the segmentation raster in Stage 4.")

            sorted_sids = np.array(sorted(target_segments.keys()), dtype=np.int64)
            n_target = len(sorted_sids)

            ds_s1 = gdal.Open(str(self.s1_ras)) if self.s1_ras else None
            ds_s2 = self._open_s2_aligned(ds_s1) if self.s2_ras else None
            ds_nisar = self._open_nisar_aligned(ds_s1 if ds_s1 else ds_s2) if self.nisar_ras else None
            foot_ds = gdal.Open(str(self.footprint_mask)) if self.footprint_mask.exists() else None

            meta = self._collect_modality_meta(ds_s1, ds_s2, ds_nisar, device)
            if meta['needs_s2_boa_offset']:
                print("    [BOA OFFSET HARMONIZATION] Detected legacy N0400+/N05xx S2 stack without BOA_ADD_OFFSET correction; subtracting 1000 DN offset on the fly.")

            print("    Accumulating per-band segment statistics using vectorized chunked I/O...")
            t_io_start = time.time()
            tile_size = 2048

            s1_sums = np.zeros((n_target, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
            s1_sq = np.zeros((n_target, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
            s1_cnt = np.zeros((n_target, meta['nbands_s1']), dtype=np.int64) if ds_s1 else None
            s2_sums = np.zeros((n_target, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
            s2_sq = np.zeros((n_target, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
            s2_cnt = np.zeros((n_target, meta['nbands_s2']), dtype=np.int64) if ds_s2 else None
            nisar_sums = np.zeros((n_target, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
            nisar_sq = np.zeros((n_target, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
            nisar_cnt = np.zeros((n_target, meta['nbands_nisar']), dtype=np.int64) if ds_nisar else None
            px_totals = np.zeros(n_target, dtype=np.int64)

            for y in range(0, rows, tile_size):
                for x in range(0, cols, tile_size):
                    xsize = min(tile_size, cols - x)
                    ysize = min(tile_size, rows - y)

                    sub_seg = seg_band.ReadAsArray(x, y, xsize, ysize)
                    if sub_seg is None:
                        continue
                    if foot_ds is not None:
                        foot_arr = safe_read_tile(foot_ds, x, y, xsize, ysize, band_idx=1, dtype=np.uint8)
                        sub_seg[foot_arr == 0] = 0

                    flat_seg = sub_seg.ravel().astype(np.int64)
                    in_targ = np.isin(flat_seg, sorted_sids)
                    if not np.any(in_targ):
                        continue

                    flat_idx = np.full(flat_seg.shape, n_target, dtype=np.int64)
                    flat_idx[in_targ] = np.searchsorted(sorted_sids, flat_seg[in_targ])
                    px_totals += np.bincount(flat_idx[in_targ], minlength=n_target)

                    self._accumulate_tile_stats(
                        flat_idx=flat_idx, minlength=n_target + 1,
                        x=x, y=y, xsize=xsize, ysize=ysize,
                        ds_s1=ds_s1, ds_s2=ds_s2, ds_nisar=ds_nisar, meta=meta,
                        s1_sums=s1_sums, s1_sq=s1_sq, s1_cnt=s1_cnt,
                        s2_sums=s2_sums, s2_sq=s2_sq, s2_cnt=s2_cnt,
                        nisar_sums=nisar_sums, nisar_sq=nisar_sq, nisar_cnt=nisar_cnt,
                    )

            print(f"    Vectorized chunk I/O completed in {time.time() - t_io_start:.1f}s.")

            keep_obj = px_totals > 0
            valid_sids = sorted_sids[keep_obj]
            s1_sums = s1_sums[keep_obj] if s1_sums is not None else None
            s1_sq = s1_sq[keep_obj] if s1_sq is not None else None
            s1_cnt = s1_cnt[keep_obj] if s1_cnt is not None else None
            s2_sums = s2_sums[keep_obj] if s2_sums is not None else None
            s2_sq = s2_sq[keep_obj] if s2_sq is not None else None
            s2_cnt = s2_cnt[keep_obj] if s2_cnt is not None else None
            nisar_sums = nisar_sums[keep_obj] if nisar_sums is not None else None
            nisar_sq = nisar_sq[keep_obj] if nisar_sq is not None else None
            nisar_cnt = nisar_cnt[keep_obj] if nisar_cnt is not None else None

            latlons = np.array([segment_coords.get(int(sid), (52.0, 5.0)) for sid in valid_sids], dtype=np.float32)

            print(f"    Computing features & Presto embeddings (total {len(valid_sids)} valid segments)...")
            X_mat, feat_names = self._compute_feature_matrix_from_accumulators(
                n_objs=len(valid_sids), latlons=latlons, meta=meta,
                extractor=extractor, device=device,
                s1_sums=s1_sums, s1_sq=s1_sq, s1_cnt=s1_cnt,
                s2_sums=s2_sums, s2_sq=s2_sq, s2_cnt=s2_cnt,
                nisar_sums=nisar_sums, nisar_sq=nisar_sq, nisar_cnt=nisar_cnt,
                include_presto_nisar=False,
                aggregate_monthly=True,
                batch_size=256,
                progress_label="Presto batch progress",
            )

            df = pd.DataFrame(X_mat, columns=feat_names)
            df.insert(0, 'seg_id', valid_sids.astype(np.int64))
            df.insert(0, 'crop_id', np.array([target_segments[int(sid)] for sid in valid_sids], dtype=np.int64))
            df.to_csv(self.sel_csv, index=False)

            meta_sidecar = self.sel_csv.with_suffix('.meta.json')
            try:
                with open(meta_sidecar, 'w', encoding='utf-8') as mf:
                    json.dump({'presto_monthly_agg': True, 'include_presto_nisar': False}, mf)
            except Exception:
                pass
            print(f"\n    Multimodal features saved to {self.sel_csv} ({len(feat_names)} features).\n")
        finally:
            foot_ds = None
            ds_nisar = None
            ds_s2 = None
            ds_s1 = None
            seg_ds = None
    # --- Stage 5: Train Unified MLP + XGBoost Fusion Ensemble (with Outlier Cleaning) ---
    def stage_5_train_classifier(self, force_recompute=False, **kwargs):
        stage = 5
        if (
            self.model_pkl.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.model_pkl, [self.sel_csv])
        ):
            try:
                df_hdr = pd.read_csv(self.sel_csv, nrows=2)
                csv_feat_cnt = df_hdr.shape[1] - 2
                saved_data = joblib.load(self.model_pkl)
                model_feat_cnt = len(saved_data.get('features', []))
                if model_feat_cnt > 0 and model_feat_cnt != csv_feat_cnt:
                    print(f"[Stage {stage}/{self.total_stages}] Feature count changed ({model_feat_cnt} -> {csv_feat_cnt}). Re-training Fusion Ensemble...")
                else:
                    print(f"[Stage {stage}/{self.total_stages}] Fusion Ensemble model exists ({self.model_pkl.name}), skipping.")
                    return
            except Exception:
                print(f"[Stage {stage}/{self.total_stages}] Fusion Ensemble model exists ({self.model_pkl.name}), skipping.")
                return

        cls_mode = getattr(self, 'classifier_model', 'mlpxgb_presto')
        print(f"[Stage {stage}/{self.total_stages}] Training Classifier [{cls_mode.upper()}] with Label Noise Filtering...")

        df = pd.read_csv(self.sel_csv)
        y_raw = df['crop_id'].values
        seg_ids_raw = df['seg_id'].values if 'seg_id' in df.columns else np.arange(len(df))
        feature_cols = [c for c in df.columns if c not in ('crop_id', 'seg_id')]
        X_raw = df[feature_cols].values

        all_classes = np.unique(y_raw)
        n_jobs = int(os.environ.get("OMP_NUM_THREADS", 4))

        if cls_mode == 'mlp':
            weight_mlp, temp_mlp, temp_xgb = 1.0, 1.2, 1.0
            cal_summary = {'calibrated': False, 'mode': 'pure_mlp', 'weight_mlp': 1.0, 'temperature_mlp': 1.2, 'temperature_xgb': 1.0}
        elif cls_mode == 'xgb':
            weight_mlp, temp_mlp, temp_xgb = 0.0, 1.2, 1.0
            cal_summary = {'calibrated': False, 'mode': 'pure_xgb', 'weight_mlp': 0.0, 'temperature_mlp': 1.2, 'temperature_xgb': 1.0}
        elif self.mlp_weight == 'auto':
            weight_mlp, temp_mlp, temp_xgb, cal_summary = _calibrate_fusion_ensemble(
                X_raw=X_raw,
                y_raw=y_raw,
                seg_ids=seg_ids_raw,
                all_classes=all_classes,
                n_jobs=n_jobs
            )
        else:
            weight_mlp = float(self.mlp_weight)
            temp_mlp = 1.2
            temp_xgb = 1.0
            cal_summary = {
                'calibrated': False,
                'mode': 'fixed',
                'weight_mlp': weight_mlp,
                'temperature_mlp': temp_mlp,
                'temperature_xgb': temp_xgb
            }

        clean_mask = _clean_label_noise(X_raw, y_raw, all_classes, prune_pct=0.02)
        X = X_raw[clean_mask]
        y = y_raw[clean_mask]

        class_weights = _calculate_class_weights(y, all_classes)

        scaler = make_pipeline(SimpleImputer(strategy='mean'), StandardScaler())
        X_sanitized = np.where(np.isfinite(X), X, np.nan)
        X_scaled = np.nan_to_num(scaler.fit_transform(X_sanitized), nan=0.0, posinf=0.0, neginf=0.0)

        mlp = None
        if cls_mode != 'xgb':
            mlp = TorchMLPClassifier(
                hidden_layer_sizes=(512, 256, 128),
                max_iter=200,
                batch_size=256,
                lr=0.001,
                class_weights=class_weights,
                all_classes=all_classes,
                temperature=temp_mlp
            )

        xgb_clf = None
        if cls_mode != 'mlp':
            if HAS_XGBOOST:
                xgb_clf = xgb.XGBClassifier(
                    n_estimators=350,
                    max_depth=7,
                    learning_rate=0.08,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    tree_method='hist',
                    random_state=42,
                    n_jobs=n_jobs,
                    eval_metric='mlogloss'
                )
            else:
                print("    [INFO] XGBoost not found in environment; using sklearn.ensemble.HistGradientBoostingClassifier.")
                xgb_clf = HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.08,
                    max_depth=7,
                    random_state=42
                )

        ensemble = EnsembleClassifier(
            mlp_model=mlp,
            xgb_model=xgb_clf,
            weight_mlp=weight_mlp,
            temperature_mlp=temp_mlp,
            temperature_xgb=temp_xgb,
            all_classes=all_classes,
        )
        ensemble.fit(X_scaled, y, sample_weight_classes=class_weights)
        ensemble.auto_calibrated = bool(cal_summary.get('calibrated', False))
        ensemble.calibration_metrics = cal_summary

        presto_monthly_agg = False
        meta_sidecar = self.sel_csv.with_suffix('.meta.json')
        if meta_sidecar.exists():
            try:
                with open(meta_sidecar, 'r', encoding='utf-8') as mf:
                    presto_monthly_agg = bool(json.load(mf).get('presto_monthly_agg', False))
            except Exception:
                presto_monthly_agg = False

        joblib.dump(
            {
                'model': ensemble,
                'scaler': scaler,
                'features': feature_cols,
                'calibration': cal_summary,
                'presto_monthly_agg': presto_monthly_agg,
                'classifier_model': cls_mode,
            },
            self.model_pkl
        )
        print(f"    [OK] Model successfully trained and serialized: {self.model_pkl}\n")
    # --- Stage 6: Tile-based Object Inference with Bayesian Priors & Spatial Uncertainty ---
    def stage_6_classify_vector(self, force_recompute=False):
        stage = 6
        if (
            self.class_tif.exists()
            and self.conf_tif.exists()
            and self.entropy_tif.exists()
            and self.margin_tif.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.class_tif, [self.model_pkl, self.seg_tif, self.footprint_mask, self.s1_ras, self.s2_ras, self.nisar_ras])
        ):
            print(f"[Stage {stage}/{self.total_stages}] Classification rasters exist, skipping.")
            return

        print(f"[Stage {stage}/{self.total_stages}] Running Two-Pass Seam-Free Inference with Bayesian Priors & Spatial Uncertainty...")
        main_mod = sys.modules.get('__main__')
        if main_mod:
            setattr(main_mod, 'EnsembleClassifier', EnsembleClassifier)
            setattr(main_mod, 'TorchMLPClassifier', TorchMLPClassifier)
        sys.modules['1_classify_MLPXGB_presto_hybrid_S1S2'] = sys.modules[__name__]
        sys.modules['classifier_mlpxgb_presto'] = sys.modules[__name__]
        sys.modules['classifier_mlpxgb_presto_S1S2'] = sys.modules[__name__]

        data = joblib.load(self.model_pkl)
        clf = data['model']
        scaler = data['scaler']
        use_monthly_agg = bool(data.get('presto_monthly_agg', False))
        saved_features = list(data.get('features', []))
        include_presto_nisar = any('presto_nisar_' in str(f).lower() for f in saved_features) if saved_features else False
        model_uses_nisar = any('nisar' in str(f).lower() for f in saved_features) if saved_features else (self.nisar_ras is not None)

        w_loaded = getattr(clf, 'weight_mlp', 0.65)
        tm_loaded = getattr(clf, 'temperature_mlp', getattr(getattr(clf, 'mlp_model', None), 'temperature', 1.2))
        tx_loaded = getattr(clf, 'temperature_xgb', 1.0)
        cal_tag = 'AUTO' if getattr(clf, 'auto_calibrated', False) else 'FIXED'
        print(f"    Loaded Ensemble [{cal_tag}]: weight_mlp={w_loaded:.3f}, weight_xgb={1.0 - w_loaded:.3f}, T_mlp={tm_loaded:.2f}, T_xgb={tx_loaded:.2f} | monthly_presto={use_monthly_agg}")

        ref_ras = self.s1_ras if self.s1_ras else self.s2_ras
        ds_info = gdal.Open(str(ref_ras))
        cols, rows = ds_info.RasterXSize, ds_info.RasterYSize
        gt, proj = ds_info.GetGeoTransform(), ds_info.GetProjection()
        ds_info = None

        df_learn = pd.read_csv(self.sel_csv)
        classes = clf.classes_
        class_counts = df_learn['crop_id'].value_counts().to_dict()

        id_to_name = {}
        shp_to_check = self.learn_shp if (hasattr(self, 'learn_shp') and self.learn_shp and self.learn_shp.exists()) else self.sample_shp
        if shp_to_check and shp_to_check.exists():
            try:
                gdf_n = gpd.read_file(str(shp_to_check), engine="pyogrio")
                col_map = {c.lower(): c for c in gdf_n.columns}
                id_col_key = next((k for k in ['crop_id', 'crop_ids', 'code', 'id', 'class_id', 'ec_hcat_c', 'hcat2_code'] if k in col_map), None)
                name_col_key = next((k for k in ['crop_name', 'crop_names', 'crop_type', 'label', 'name', 'class_name', 'crop', 'nom', 'ec_hcat_n', 'hcat2_name', 'crop_eng'] if k in col_map), None)
                if id_col_key and name_col_key:
                    id_to_name = dict(zip(gdf_n[col_map[id_col_key]].astype(int), gdf_n[col_map[name_col_key]].astype(str)))
            except Exception as e:
                print(f"    [WARNING] Could not read crop names from shapefile: {e}")

        external_priors = None
        country_priors_file = self.aux_dir / "shapefiles_samples" / self.country / "priors.json"
        if country_priors_file.exists():
            try:
                with open(country_priors_file, 'r', encoding='utf-8') as pf:
                    priors_data = json.load(pf)
                    external_priors = {str(k).strip().lower(): float(v) for k, v in priors_data.items() if v is not None}
                    if not id_to_name:
                        for p_idx, p_name in enumerate(priors_data.keys(), start=1):
                            id_to_name[p_idx] = p_name.title()
            except Exception:
                pass

        priors_arr = compute_dynamic_bayesian_priors(
            classes=classes,
            class_counts=class_counts,
            total_samples=len(df_learn),
            id_to_name=id_to_name,
            country=self.country,
            external_priors=external_priors,
        )
        pos_p = priors_arr[priors_arr > 0]
        spread = float(pos_p.max() / pos_p.min()) if len(pos_p) > 0 else 1.0
        pos_c = [float(class_counts.get(c, 0)) for c in classes if class_counts.get(c, 0) > 0]
        mode_tag = "area-proportional" if (pos_c and max(pos_c) / max(float(np.median(pos_c)), 1.0) >= 5.0) else "balanced+area-mult"
        print(f"    Dynamic Bayesian class priors calculated (mode={mode_tag}, max/min spread={spread:.1f}x):")
        for c_val, p_val in zip(classes, priors_arr):
            c_name = id_to_name.get(int(c_val), f"Class {c_val}")
            c_cnt = class_counts.get(c_val, 0)
            print(f"      - Class {int(c_val):>2} ({c_name:<26}): samples={c_cnt:>5} -> prior={p_val * 100:5.2f}%")

        ds_cls = ds_conf = ds_ent = ds_mar = seg_ds = foot_ds = ds_s1 = ds_s2 = ds_nisar = None
        try:
            driver = gdal.GetDriverByName('GTiff')
            ds_cls = driver.Create(str(self.class_tif), cols, rows, 1, gdal.GDT_Int32, options=get_gdal_creation_options(predictor=2))
            ds_cls.SetGeoTransform(gt)
            ds_cls.SetProjection(proj)
            ds_cls.GetRasterBand(1).SetNoDataValue(0)

            ds_conf = driver.Create(str(self.conf_tif), cols, rows, 1, gdal.GDT_Float32, options=get_gdal_creation_options(predictor=3))
            ds_conf.SetGeoTransform(gt)
            ds_conf.SetProjection(proj)
            ds_conf.GetRasterBand(1).SetNoDataValue(0.0)

            ds_ent = driver.Create(str(self.entropy_tif), cols, rows, 1, gdal.GDT_Float32, options=get_gdal_creation_options(predictor=3))
            ds_ent.SetGeoTransform(gt)
            ds_ent.SetProjection(proj)
            ds_ent.GetRasterBand(1).SetNoDataValue(-1.0)

            ds_mar = driver.Create(str(self.margin_tif), cols, rows, 1, gdal.GDT_Float32, options=get_gdal_creation_options(predictor=3))
            ds_mar.SetGeoTransform(gt)
            ds_mar.SetProjection(proj)
            ds_mar.GetRasterBand(1).SetNoDataValue(-1.0)

            seg_ds = gdal.Open(str(self.seg_tif))
            foot_ds = gdal.Open(str(self.footprint_mask)) if (self.footprint_mask and self.footprint_mask.exists()) else None

            device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
            extractor = PrestoMultimodalExtractor(device=device)

            ds_s1 = gdal.Open(str(self.s1_ras)) if self.s1_ras else None
            ds_s2 = self._open_s2_aligned(ds_s1) if self.s2_ras else None
            ds_nisar = self._open_nisar_aligned(ds_s1 if ds_s1 else ds_s2) if (self.nisar_ras and model_uses_nisar) else None

            meta = self._collect_modality_meta(ds_s1, ds_s2, ds_nisar, device)
            if meta['needs_s2_boa_offset']:
                print("    [BOA OFFSET HARMONIZATION] Detected legacy N0400+/N05xx S2 stack without BOA_ADD_OFFSET correction; subtracting 1000 DN offset on the fly.")

            srs_ras = osr.SpatialReference()
            srs_ras.ImportFromWkt(proj)
            ras_epsg = srs_ras.GetAttrValue("AUTHORITY", 1) or "3857"
            from pyproj import Transformer
            transformer_to_wgs84 = Transformer.from_crs(f"EPSG:{ras_epsg}", "EPSG:4326", always_xy=True)

            tile_size = 2048
            tile_coords = []
            for y in range(0, rows, tile_size):
                for x in range(0, cols, tile_size):
                    tile_coords.append((x, y, min(tile_size, cols - x), min(tile_size, rows - y)))
            total_tiles = len(tile_coords)

            def _align_and_predict(X_mat: np.ndarray, feat_names: List[str]):
                if saved_features:
                    if feat_names != saved_features:
                        if set(saved_features).issubset(set(feat_names)):
                            col_idx = [feat_names.index(f) for f in saved_features]
                            X_mat = X_mat[:, col_idx]
                        elif X_mat.shape[1] != len(saved_features):
                            raise ValueError(
                                f"Stage 6 feature count mismatch: extracted {X_mat.shape[1]} features "
                                f"({len(feat_names)} named) vs model expects {len(saved_features)} features."
                            )
                X_sanitized = np.where(np.isfinite(X_mat), X_mat, np.nan)
                X_scaled = scaler.transform(X_sanitized)
                raw_probs = clf.predict_proba(X_scaled)
                corr_probs = raw_probs * priors_arr
                row_sums = np.sum(corr_probs, axis=1, keepdims=True)
                corr_probs = np.where(row_sums > 1e-12, corr_probs / np.maximum(row_sums, 1e-12), raw_probs)
                preds = clf.classes_[np.argmax(corr_probs, axis=1)].astype(np.int32)
                confs = np.max(corr_probs, axis=1).astype(np.float32)
                n_cls = len(clf.classes_)
                log_k = np.log(max(n_cls, 2))
                ent = np.clip(-np.sum(corr_probs * np.log(corr_probs + 1e-12), axis=1) / log_k, 0.0, 1.0).astype(np.float32)
                if n_cls > 1:
                    part_p = np.partition(corr_probs, -2, axis=1)
                    mar = (part_p[:, -1] - part_p[:, -2]).astype(np.float32)
                else:
                    mar = np.ones_like(confs)
                return preds, confs, ent, mar

            # --- Pass 1: Identify seam-crossing segments & classify them globally ---
            boundary_sids_set = set()
            seg_band = seg_ds.GetRasterBand(1)
            foot_band = foot_ds.GetRasterBand(1) if foot_ds is not None else None
            for x_seam in range(tile_size, cols, tile_size):
                col_seg = seg_band.ReadAsArray(x_seam - 1, 0, 2, rows)
                if col_seg is not None:
                    if foot_band is not None:
                        col_foot = foot_band.ReadAsArray(x_seam - 1, 0, 2, rows)
                        if col_foot is not None:
                            col_seg = np.where(col_foot > 0, col_seg, 0)
                    u_c = np.unique(col_seg)
                    boundary_sids_set.update(int(s) for s in u_c if s > 0)
            for y_seam in range(tile_size, rows, tile_size):
                row_seg = seg_band.ReadAsArray(0, y_seam - 1, cols, 2)
                if row_seg is not None:
                    if foot_band is not None:
                        row_foot = foot_band.ReadAsArray(0, y_seam - 1, cols, 2)
                        if row_foot is not None:
                            row_seg = np.where(row_foot > 0, row_seg, 0)
                    u_r = np.unique(row_seg)
                    boundary_sids_set.update(int(s) for s in u_r if s > 0)

            boundary_sids_arr = np.array(sorted(boundary_sids_set), dtype=np.int64)
            n_bnd = len(boundary_sids_arr)
            bnd_cls = np.zeros(n_bnd, dtype=np.int32)
            bnd_conf = np.zeros(n_bnd, dtype=np.float32)
            bnd_ent = np.full(n_bnd, -1.0, dtype=np.float32)
            bnd_mar = np.full(n_bnd, -1.0, dtype=np.float32)

            if n_bnd > 0:
                print(f"    [Pass 1/2] Accumulating exact global statistics for {n_bnd:,} tile-seam boundary parcels...")
                b_s1_sums = np.zeros((n_bnd, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
                b_s1_sq = np.zeros((n_bnd, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
                b_s1_cnt = np.zeros((n_bnd, meta['nbands_s1']), dtype=np.int64) if ds_s1 else None
                b_s2_sums = np.zeros((n_bnd, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
                b_s2_sq = np.zeros((n_bnd, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
                b_s2_cnt = np.zeros((n_bnd, meta['nbands_s2']), dtype=np.int64) if ds_s2 else None
                b_n_sums = np.zeros((n_bnd, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
                b_n_sq = np.zeros((n_bnd, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
                b_n_cnt = np.zeros((n_bnd, meta['nbands_nisar']), dtype=np.int64) if ds_nisar else None
                b_cx_sum = np.zeros(n_bnd, dtype=np.float64)
                b_cy_sum = np.zeros(n_bnd, dtype=np.float64)
                b_px_cnt = np.zeros(n_bnd, dtype=np.int64)

                for (x, y, xsize, ysize) in tile_coords:
                    sub_seg = safe_read_tile(seg_ds, x, y, xsize, ysize, band_idx=1, dtype=np.int32)
                    if foot_ds is not None:
                        foot_arr = safe_read_tile(foot_ds, x, y, xsize, ysize, band_idx=1, dtype=np.uint8)
                        sub_seg[foot_arr == 0] = 0
                    flat_seg = sub_seg.ravel().astype(np.int64)
                    in_bnd = np.isin(flat_seg, boundary_sids_arr)
                    if not np.any(in_bnd):
                        continue
                    flat_idx = np.full(flat_seg.shape, n_bnd, dtype=np.int64)
                    bnd_pos = np.searchsorted(boundary_sids_arr, flat_seg[in_bnd])
                    flat_idx[in_bnd] = bnd_pos

                    yy, xx = np.indices((ysize, xsize), dtype=np.float64)
                    b_px_cnt += np.bincount(bnd_pos, minlength=n_bnd)
                    b_cx_sum += np.bincount(bnd_pos, weights=(xx.ravel()[in_bnd] + x), minlength=n_bnd)
                    b_cy_sum += np.bincount(bnd_pos, weights=(yy.ravel()[in_bnd] + y), minlength=n_bnd)

                    self._accumulate_tile_stats(
                        flat_idx=flat_idx, minlength=n_bnd + 1,
                        x=x, y=y, xsize=xsize, ysize=ysize,
                        ds_s1=ds_s1, ds_s2=ds_s2, ds_nisar=ds_nisar, meta=meta,
                        s1_sums=b_s1_sums, s1_sq=b_s1_sq, s1_cnt=b_s1_cnt,
                        s2_sums=b_s2_sums, s2_sq=b_s2_sq, s2_cnt=b_s2_cnt,
                        nisar_sums=b_n_sums, nisar_sq=b_n_sq, nisar_cnt=b_n_cnt,
                    )

                cx_bnd = b_cx_sum / np.maximum(b_px_cnt, 1)
                cy_bnd = b_cy_sum / np.maximum(b_px_cnt, 1)
                mx_bnd = gt[0] + cx_bnd * gt[1] + cy_bnd * gt[2]
                my_bnd = gt[3] + cx_bnd * gt[4] + cy_bnd * gt[5]
                lons_b, lats_b = transformer_to_wgs84.transform(mx_bnd, my_bnd)
                latlons_bnd = np.column_stack([lats_b, lons_b]).astype(np.float32)

                X_bnd, fnames_bnd = self._compute_feature_matrix_from_accumulators(
                    n_objs=n_bnd, latlons=latlons_bnd, meta=meta,
                    extractor=extractor, device=device,
                    s1_sums=b_s1_sums, s1_sq=b_s1_sq, s1_cnt=b_s1_cnt,
                    s2_sums=b_s2_sums, s2_sq=b_s2_sq, s2_cnt=b_s2_cnt,
                    nisar_sums=b_n_sums, nisar_sq=b_n_sq, nisar_cnt=b_n_cnt,
                    include_presto_nisar=include_presto_nisar,
                    aggregate_monthly=use_monthly_agg,
                    batch_size=256,
                )
                bnd_cls, bnd_conf, bnd_ent, bnd_mar = _align_and_predict(X_bnd, fnames_bnd)

            total_segments_classified = int(n_bnd)
            t_infer_start = time.time()
            print(f"    [Pass 2/2] Running asynchronous tile inference ({total_tiles} tiles of {tile_size}x{tile_size} px)...")

            batch_queue = queue.Queue(maxsize=2)
            producer_error = [None]

            def _tile_producer_worker():
                try:
                    for idx, (x, y, xsize, ysize) in enumerate(tile_coords):
                        if producer_error[0] is not None:
                            break
                        tile_cnt = idx + 1
                        sub_seg = safe_read_tile(seg_ds, x, y, xsize, ysize, band_idx=1, dtype=np.int32)
                        if foot_ds is not None:
                            foot_arr = safe_read_tile(foot_ds, x, y, xsize, ysize, band_idx=1, dtype=np.uint8)
                            sub_seg[foot_arr == 0] = 0
                        else:
                            foot_arr = (sub_seg > 0).astype(np.uint8)

                        u_all, inv_raw = np.unique(sub_seg, return_inverse=True)
                        inv_2d = np.asarray(inv_raw).reshape(ysize, xsize)
                        flat_inv = inv_2d.ravel()
                        is_bnd_u = np.isin(u_all, boundary_sids_arr) if n_bnd > 0 else np.zeros(len(u_all), dtype=bool)
                        is_int_u = (u_all > 0) & (~is_bnd_u)
                        int_u_indices = np.where(is_int_u)[0]
                        u_int_sids = u_all[int_u_indices]
                        has_any_valid = (len(u_int_sids) > 0) or bool(np.any(is_bnd_u))

                        if not has_any_valid:
                            batch_queue.put({
                                'empty': True,
                                'x': x, 'y': y, 'xsize': xsize, 'ysize': ysize,
                                'tile_cnt': tile_cnt, 'foot_arr': foot_arr
                            })
                            continue

                        n_int = len(u_int_sids)
                        latlons_int = None
                        t_s1_sums = t_s1_sq = t_s1_cnt = None
                        t_s2_sums = t_s2_sq = t_s2_cnt = None
                        t_n_sums = t_n_sq = t_n_cnt = None

                        if n_int > 0:
                            u_to_int = np.full(len(u_all), n_int, dtype=np.int64)
                            u_to_int[int_u_indices] = np.arange(n_int, dtype=np.int64)
                            flat_int_idx = u_to_int[flat_inv]
                            in_int_px = flat_int_idx < n_int

                            cnt_int = np.maximum(np.bincount(flat_int_idx[in_int_px], minlength=n_int), 1)
                            yy, xx = np.indices((ysize, xsize), dtype=np.float32)
                            sum_y = np.bincount(flat_int_idx[in_int_px], weights=yy.ravel()[in_int_px], minlength=n_int)
                            sum_x = np.bincount(flat_int_idx[in_int_px], weights=xx.ravel()[in_int_px], minlength=n_int)
                            cy_arr = (sum_y / cnt_int) + y
                            cx_arr = (sum_x / cnt_int) + x
                            mx_arr = gt[0] + cx_arr * gt[1] + cy_arr * gt[2]
                            my_arr = gt[3] + cx_arr * gt[4] + cy_arr * gt[5]
                            lons, lats = transformer_to_wgs84.transform(mx_arr, my_arr)
                            latlons_int = np.column_stack([lats, lons]).astype(np.float32)

                            t_s1_sums = np.zeros((n_int, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
                            t_s1_sq = np.zeros((n_int, meta['nbands_s1']), dtype=np.float64) if ds_s1 else None
                            t_s1_cnt = np.zeros((n_int, meta['nbands_s1']), dtype=np.int64) if ds_s1 else None
                            t_s2_sums = np.zeros((n_int, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
                            t_s2_sq = np.zeros((n_int, meta['nbands_s2']), dtype=np.float64) if ds_s2 else None
                            t_s2_cnt = np.zeros((n_int, meta['nbands_s2']), dtype=np.int64) if ds_s2 else None
                            t_n_sums = np.zeros((n_int, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
                            t_n_sq = np.zeros((n_int, meta['nbands_nisar']), dtype=np.float64) if ds_nisar else None
                            t_n_cnt = np.zeros((n_int, meta['nbands_nisar']), dtype=np.int64) if ds_nisar else None

                            self._accumulate_tile_stats(
                                flat_idx=flat_int_idx, minlength=n_int + 1,
                                x=x, y=y, xsize=xsize, ysize=ysize,
                                ds_s1=ds_s1, ds_s2=ds_s2, ds_nisar=ds_nisar, meta=meta,
                                s1_sums=t_s1_sums, s1_sq=t_s1_sq, s1_cnt=t_s1_cnt,
                                s2_sums=t_s2_sums, s2_sq=t_s2_sq, s2_cnt=t_s2_cnt,
                                nisar_sums=t_n_sums, nisar_sq=t_n_sq, nisar_cnt=t_n_cnt,
                            )

                        batch_queue.put({
                            'empty': False,
                            'x': x, 'y': y, 'xsize': xsize, 'ysize': ysize,
                            'tile_cnt': tile_cnt,
                            'u_all': u_all, 'inv_arr': inv_2d,
                            'is_bnd_u': is_bnd_u, 'int_u_indices': int_u_indices,
                            'n_int': n_int, 'foot_arr': foot_arr, 'latlons_int': latlons_int,
                            's1_sums': t_s1_sums, 's1_sq': t_s1_sq, 's1_cnt': t_s1_cnt,
                            's2_sums': t_s2_sums, 's2_sq': t_s2_sq, 's2_cnt': t_s2_cnt,
                            'n_sums': t_n_sums, 'n_sq': t_n_sq, 'n_cnt': t_n_cnt,
                        })
                    batch_queue.put(None)
                except Exception as e:
                    producer_error[0] = e
                    batch_queue.put(None)

            producer_thread = threading.Thread(target=_tile_producer_worker, daemon=True)
            producer_thread.start()

            while True:
                item = batch_queue.get()
                if item is None:
                    batch_queue.task_done()
                    break

                x, y, xsize, ysize = item['x'], item['y'], item['xsize'], item['ysize']
                tile_cnt = item['tile_cnt']

                if item['empty']:
                    ds_cls.GetRasterBand(1).WriteArray(np.zeros((ysize, xsize), dtype=np.int32), x, y)
                    ds_conf.GetRasterBand(1).WriteArray(np.zeros((ysize, xsize), dtype=np.float32), x, y)
                    ds_ent.GetRasterBand(1).WriteArray(np.full((ysize, xsize), -1.0, dtype=np.float32), x, y)
                    ds_mar.GetRasterBand(1).WriteArray(np.full((ysize, xsize), -1.0, dtype=np.float32), x, y)
                    if tile_cnt % 25 == 0 or tile_cnt == total_tiles:
                        elapsed = time.time() - t_infer_start
                        rate = tile_cnt / elapsed if elapsed > 0 else 0
                        eta_sec = (total_tiles - tile_cnt) / rate if rate > 0 else 0
                        eta_str = f"{int(eta_sec//60)}m {int(eta_sec%60):02d}s"
                        sys.stdout.write(
                            f"\r    [INFERENCE] Tile {tile_cnt}/{total_tiles} ({(tile_cnt/total_tiles*100):.1f}%) | "
                            f"Objects: {total_segments_classified:,} | Time: {int(elapsed//60)}m {int(elapsed%60):02d}s | ETA: {eta_str}  "
                        )
                        sys.stdout.flush()
                    batch_queue.task_done()
                    continue

                u_all = item['u_all']
                inv_arr = item['inv_arr']
                is_bnd_u = item['is_bnd_u']
                int_u_indices = item['int_u_indices']
                n_int = item['n_int']
                foot_arr = item['foot_arr']

                lut_pred = np.zeros(len(u_all), dtype=np.int32)
                lut_conf = np.zeros(len(u_all), dtype=np.float32)
                lut_ent = np.full(len(u_all), -1.0, dtype=np.float32)
                lut_mar = np.full(len(u_all), -1.0, dtype=np.float32)

                if np.any(is_bnd_u):
                    b_pos = np.searchsorted(boundary_sids_arr, u_all[is_bnd_u])
                    lut_pred[is_bnd_u] = bnd_cls[b_pos]
                    lut_conf[is_bnd_u] = bnd_conf[b_pos]
                    lut_ent[is_bnd_u] = bnd_ent[b_pos]
                    lut_mar[is_bnd_u] = bnd_mar[b_pos]

                if n_int > 0:
                    X_tile, fnames_tile = self._compute_feature_matrix_from_accumulators(
                        n_objs=n_int, latlons=item['latlons_int'], meta=meta,
                        extractor=extractor, device=device,
                        s1_sums=item['s1_sums'], s1_sq=item['s1_sq'], s1_cnt=item['s1_cnt'],
                        s2_sums=item['s2_sums'], s2_sq=item['s2_sq'], s2_cnt=item['s2_cnt'],
                        nisar_sums=item['n_sums'], nisar_sq=item['n_sq'], nisar_cnt=item['n_cnt'],
                        include_presto_nisar=include_presto_nisar,
                        aggregate_monthly=use_monthly_agg,
                        batch_size=4096,
                    )
                    preds, confs, entropies, margins = _align_and_predict(X_tile, fnames_tile)
                    lut_pred[int_u_indices] = preds
                    lut_conf[int_u_indices] = confs
                    lut_ent[int_u_indices] = entropies
                    lut_mar[int_u_indices] = margins
                    total_segments_classified += n_int

                pred_arr = lut_pred[inv_arr]
                prob_arr = lut_conf[inv_arr]
                ent_arr = lut_ent[inv_arr]
                mar_arr = lut_mar[inv_arr]

                pred_arr[foot_arr == 0] = 0
                prob_arr[foot_arr == 0] = 0.0
                ent_arr[foot_arr == 0] = -1.0
                mar_arr[foot_arr == 0] = -1.0

                ds_cls.GetRasterBand(1).WriteArray(pred_arr, x, y)
                ds_conf.GetRasterBand(1).WriteArray(prob_arr, x, y)
                ds_ent.GetRasterBand(1).WriteArray(ent_arr, x, y)
                ds_mar.GetRasterBand(1).WriteArray(mar_arr, x, y)

                elapsed = time.time() - t_infer_start
                rate = tile_cnt / elapsed if elapsed > 0 else 0
                eta_sec = (total_tiles - tile_cnt) / rate if rate > 0 else 0
                eta_str = f"{int(eta_sec//60)}m {int(eta_sec%60):02d}s"
                sys.stdout.write(
                    f"\r    [INFERENCE] Tile {tile_cnt}/{total_tiles} ({(tile_cnt/total_tiles*100):.1f}%) | "
                    f"Objects: {total_segments_classified:,} | Time: {int(elapsed//60)}m {int(elapsed%60):02d}s | ETA: {eta_str}  "
                )
                sys.stdout.flush()

                batch_queue.task_done()

            producer_thread.join()
            if HAS_TORCH and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if producer_error[0] is not None:
                raise producer_error[0]

            ds_cls.FlushCache()
            ds_conf.FlushCache()
            ds_ent.FlushCache()
            ds_mar.FlushCache()
        finally:
            ds_nisar = None
            ds_s2 = None
            ds_s1 = None
            foot_ds = None
            seg_ds = None
            ds_cls = None
            ds_conf = None
            ds_ent = None
            ds_mar = None

        total_time_min = (time.time() - t_infer_start) / 60.0
        print(f"\n    [INFERENCE COMPLETE] Successfully classified {total_segments_classified:,} objects across {total_tiles} tiles in {total_time_min:.1f} minutes.")
        print(f"    Raw classification saved: {self.class_tif}")
        print(f"    Raw entropy saved:        {self.entropy_tif}")
        print(f"    Raw margin saved:         {self.margin_tif}\n")
    # --- Stage 7: Apply Agricultural & Footprint Masks ---
    def stage_7_mask_classification(self, force_recompute=False):
        stage = 7
        if (
            self.masked_class.exists()
            and self.masked_conf.exists()
            and self.masked_entropy.exists()
            and self.masked_margin.exists()
            and not force_recompute
            and not self.overwrite
            and not self._is_artifact_stale(self.masked_class, [self.class_tif, self.footprint_mask, self.agri_mask])
        ):
            print(f"[Stage {stage}/{self.total_stages}] Masked outputs already exist, skipping.")
            return

        print(f"[Stage {stage}/{self.total_stages}] Applying Agricultural & Footprint Masks to Classification, Confidence, Entropy, Margin...")
        ref_ras = self.class_tif if self.class_tif.exists() else (self.s1_ras if self.s1_ras else self.s2_ras)
        if not ref_ras or not ref_ras.exists():
            print("ERROR: Reference raster or classification output not found.")
            return

        if not self.class_tif.exists() or not self.conf_tif.exists():
            print("ERROR: Classification outputs not found. Run Stage 6 first.")
            return

        ds_ref = gdal.Open(str(ref_ras))
        cols = ds_ref.RasterXSize
        rows = ds_ref.RasterYSize
        gt = ds_ref.GetGeoTransform()
        proj = ds_ref.GetProjection()
        ds_ref = None

        mask_tif = self.agri_mask
        ds_mask = None
        temp_mask_vrt = None
        ds_foot = ds_cls = ds_conf = ds_ent = ds_mar = None
        out_cls = out_conf = out_ent = out_mar = None
        try:
            if mask_tif and mask_tif.exists():
                print(f"    Warping country agricultural mask to match classification raster bounds...")
                minx = gt[0]
                maxy = gt[3]
                maxx = minx + gt[1] * cols
                miny = maxy + gt[5] * rows

                temp_mask_vrt = str(self.masked_class).replace('.tif', '_mask_temp.vrt')
                mask_opts = gdal.WarpOptions(
                    format='VRT',
                    outputBounds=(minx, miny, maxx, maxy),
                    width=cols,
                    height=rows,
                    dstSRS=proj,
                    resampleAlg=gdal.GRA_NearestNeighbour
                )
                ds_mask = gdal.Warp(temp_mask_vrt, str(mask_tif), options=mask_opts)
                if not ds_mask:
                    print(f"    [WARNING] Failed to warp agricultural mask ({mask_tif}). Continuing without it.")
                else:
                    print(f"    Applying country agricultural mask: {mask_tif.name}")
            else:
                print("    [INFO] Arable mask not found or not configured. Masking with data footprint only.")

            ds_foot = gdal.Open(str(self.footprint_mask)) if (self.footprint_mask and self.footprint_mask.exists()) else None
            ds_cls = gdal.Open(str(self.class_tif))
            ds_conf = gdal.Open(str(self.conf_tif))
            ds_ent = gdal.Open(str(self.entropy_tif)) if self.entropy_tif.exists() else None
            ds_mar = gdal.Open(str(self.margin_tif)) if self.margin_tif.exists() else None

            driver = gdal.GetDriverByName('GTiff')
            out_cls = driver.Create(str(self.masked_class), cols, rows, 1, gdal.GDT_Int32,
                                    options=get_gdal_creation_options(predictor=2))
            out_cls.SetGeoTransform(gt)
            out_cls.SetProjection(proj)
            out_cls.GetRasterBand(1).SetNoDataValue(0)

            out_conf = driver.Create(str(self.masked_conf), cols, rows, 1, gdal.GDT_Float32,
                                     options=get_gdal_creation_options(predictor=3))
            out_conf.SetGeoTransform(gt)
            out_conf.SetProjection(proj)
            out_conf.GetRasterBand(1).SetNoDataValue(0.0)

            out_ent = driver.Create(str(self.masked_entropy), cols, rows, 1, gdal.GDT_Float32,
                                    options=get_gdal_creation_options(predictor=3))
            out_ent.SetGeoTransform(gt)
            out_ent.SetProjection(proj)
            out_ent.GetRasterBand(1).SetNoDataValue(-1.0)

            out_mar = driver.Create(str(self.masked_margin), cols, rows, 1, gdal.GDT_Float32,
                                    options=get_gdal_creation_options(predictor=3))
            out_mar.SetGeoTransform(gt)
            out_mar.SetProjection(proj)
            out_mar.GetRasterBand(1).SetNoDataValue(-1.0)

            tile_size = 4096
            total_tiles = math.ceil(cols / tile_size) * math.ceil(rows / tile_size)
            tile_cnt = 0

            for y in range(0, rows, tile_size):
                for x in range(0, cols, tile_size):
                    xsize = min(tile_size, cols - x)
                    ysize = min(tile_size, rows - y)

                    cls_arr = ds_cls.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                    conf_arr = ds_conf.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                    ent_arr = ds_ent.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize) if ds_ent else np.full((ysize, xsize), -1.0, dtype=np.float32)
                    mar_arr = ds_mar.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize) if ds_mar else np.full((ysize, xsize), -1.0, dtype=np.float32)

                    combined_mask = (cls_arr > 0)
                    if ds_foot:
                        foot_arr = safe_read_tile(ds_foot, x, y, xsize, ysize, band_idx=1, dtype=np.uint8)
                        combined_mask = combined_mask & (foot_arr > 0)

                    if ds_mask:
                        mask_arr = safe_read_tile(ds_mask, x, y, xsize, ysize, band_idx=1, dtype=np.uint8)
                        combined_mask = combined_mask & (mask_arr > 0)

                    cls_arr[~combined_mask] = 0
                    conf_arr[~combined_mask] = 0.0
                    ent_arr[~combined_mask] = -1.0
                    mar_arr[~combined_mask] = -1.0

                    out_cls.GetRasterBand(1).WriteArray(cls_arr, x, y)
                    out_conf.GetRasterBand(1).WriteArray(conf_arr, x, y)
                    out_ent.GetRasterBand(1).WriteArray(ent_arr, x, y)
                    out_mar.GetRasterBand(1).WriteArray(mar_arr, x, y)

                    tile_cnt += 1
                    if tile_cnt % 20 == 0 or tile_cnt == total_tiles:
                        pct = (tile_cnt / total_tiles) * 100.0
                        print(f"    [MASKING PROGRESS] {tile_cnt}/{total_tiles} tiles ({pct:.1f}%)", flush=True)

            out_cls.GetRasterBand(1).FlushCache()
            out_conf.GetRasterBand(1).FlushCache()
            out_ent.GetRasterBand(1).FlushCache()
            out_mar.GetRasterBand(1).FlushCache()

            # Build multi-scale pyramids
            print("    Building multi-scale pyramid overviews [2, 4, 8, 16, 32, 64]...")
            try:
                out_cls.BuildOverviews('NEAREST', [2, 4, 8, 16, 32, 64])
                out_conf.BuildOverviews('AVERAGE', [2, 4, 8, 16, 32, 64])
                out_ent.BuildOverviews('AVERAGE', [2, 4, 8, 16, 32, 64])
                out_mar.BuildOverviews('AVERAGE', [2, 4, 8, 16, 32, 64])
            except Exception:
                pass
        finally:
            out_cls = None
            out_conf = None
            out_ent = None
            out_mar = None
            ds_cls = None
            ds_conf = None
            ds_ent = None
            ds_mar = None
            ds_foot = None
            ds_mask = None
            if temp_mask_vrt and os.path.exists(temp_mask_vrt):
                try:
                    os.remove(temp_mask_vrt)
                except Exception:
                    pass
        print(f"    [MASKING COMPLETE] Masked products created:")
        print(f"      - {self.masked_class}")
        print(f"      - {self.masked_conf}")
        print(f"      - {self.masked_entropy}")
        print(f"      - {self.masked_margin}\n")
    def stage_8_calculate_metrics(self):
        stage = 8
        print(f"[Stage {stage}/{self.total_stages}] Calculating Out-of-Bag Validation Metrics and Generating Excel Report...")
        eval_shp = self.control_shp if (self.control_shp and self.control_shp.exists()) else self.learn_shp
        if not eval_shp or not eval_shp.exists():
            print(f"    [WARNING] No validation shapefile found ({eval_shp}). Skipping point evaluation.")
            return

        target_tif = self.masked_class if self.masked_class.exists() else self.class_tif
        if not target_tif or not target_tif.exists():
            print(f"    [ERROR] No classified raster found ({target_tif}). Run Stage 5 & 6 first.")
            return

        gdf_val = gpd.read_file(str(eval_shp), engine="pyogrio")
        crop_col = 'crop_id' if 'crop_id' in gdf_val.columns else 'code'
        gdf_val['crop_id'] = gdf_val[crop_col].astype(int)

        ds = gdal.Open(str(target_tif))
        gt = ds.GetGeoTransform()
        inv_gt = gdal.InvGeoTransform(gt)
        cols, rows = ds.RasterXSize, ds.RasterYSize
        band_cls = ds.GetRasterBand(1)
        ras_proj = ds.GetProjection()

        if ras_proj and gdf_val.crs:
            from pyproj import CRS
            target_crs = CRS.from_wkt(ras_proj)
            if gdf_val.crs != target_crs:
                gdf_val_proj = gdf_val.to_crs(target_crs)
            else:
                gdf_val_proj = gdf_val
        else:
            gdf_val_proj = gdf_val

        if hasattr(gdf_val_proj.geometry, 'x'):
            xs = gdf_val_proj.geometry.x.values
            ys = gdf_val_proj.geometry.y.values
        else:
            xs = gdf_val_proj.geometry.centroid.x.values
            ys = gdf_val_proj.geometry.centroid.y.values

        pxs = np.floor(inv_gt[0] + inv_gt[1] * xs + inv_gt[2] * ys).astype(int)
        pys = np.floor(inv_gt[3] + inv_gt[4] * xs + inv_gt[5] * ys).astype(int)

        in_bounds_count = 0
        y_true = []
        y_pred = []
        try:
            for cid, px, py in zip(gdf_val['crop_id'].values, pxs, pys):
                if 0 <= px < cols and 0 <= py < rows and int(cid) > 0:
                    in_bounds_count += 1
                    val_arr = band_cls.ReadAsArray(int(px), int(py), 1, 1)
                    pred = int(val_arr[0, 0]) if val_arr is not None else 0
                    if pred > 0:
                        y_true.append(cid)
                        y_pred.append(pred)
        finally:
            ds = None

        coverage_pct = (100.0 * len(y_true) / in_bounds_count) if in_bounds_count > 0 else 0.0
        print(f"    Validation Coverage: {coverage_pct:.1f}% ({len(y_true):,}/{in_bounds_count:,} in-bounds control points classified)")
        if not y_true:
            print("    [WARNING] No validation points fell on valid classified pixels.")
            return

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        all_classes = np.unique(np.concatenate([y_true, y_pred]))
        cm = confusion_matrix(y_true, y_pred, labels=all_classes)
        cm_total = float(np.sum(cm))
        oa = float(np.trace(cm) / cm_total) if cm_total > 0 else 0.0

        # Cohen's Kappa
        p_o = oa
        p_e = float(np.sum(np.sum(cm, axis=0) * np.sum(cm, axis=1)) / (cm_total ** 2)) if cm_total > 0 else 0.0
        kappa = float((p_o - p_e) / (1.0 - p_e)) if abs(1.0 - p_e) > 1e-12 else np.nan

        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=all_classes, zero_division=0)

        # Resolve English crop names mapping
        crop_name_map = {}
        id_cols = [c for c in ['crop_id', 'crop_ids', 'code', 'id', 'class_id'] if c in gdf_val.columns]
        name_cols = [c for c in ['crop_name', 'crop_names', 'crop_type', 'label', 'name', 'class_name', 'crop', 'nom'] if c in gdf_val.columns]
        if id_cols and name_cols:
            for _, row in gdf_val[[id_cols[0], name_cols[0]]].drop_duplicates().iterrows():
                try:
                    cid = int(row[id_cols[0]])
                    cname = str(row[name_cols[0]]).strip()
                    if cname and cname.lower() not in ['none', 'nan', '']:
                        crop_name_map[cid] = cname
                except Exception:
                    pass

        # Fallback to master sample_shp if any crop name missing
        if self.sample_shp and self.sample_shp.exists():
            try:
                gdf_samp = gpd.read_file(str(self.sample_shp), engine="pyogrio")
                id_cols_s = [c for c in ['crop_id', 'crop_ids', 'code', 'id', 'class_id'] if c in gdf_samp.columns]
                name_cols_s = [c for c in ['crop_name', 'crop_names', 'crop_type', 'label', 'name', 'class_name', 'crop', 'nom'] if c in gdf_samp.columns]
                if id_cols_s and name_cols_s:
                    for _, row in gdf_samp[[id_cols_s[0], name_cols_s[0]]].drop_duplicates().iterrows():
                        try:
                            cid = int(row[id_cols_s[0]])
                            cname = str(row[name_cols_s[0]]).strip()
                            if cid not in crop_name_map and cname and cname.lower() not in ['none', 'nan', '']:
                                crop_name_map[cid] = cname
                        except Exception:
                            pass
            except Exception:
                pass

        # Fallback to country priors.json only if shapefile lookup yielded no crop names
        country_priors_file = self.aux_dir / "shapefiles_samples" / self.country / "priors.json"
        if not crop_name_map and country_priors_file.exists():
            try:
                with open(country_priors_file, 'r', encoding='utf-8') as pf:
                    priors_data = json.load(pf)
                    for p_idx, p_name in enumerate(priors_data.keys(), start=1):
                        if p_idx not in crop_name_map:
                            crop_name_map[p_idx] = p_name.title()
            except Exception:
                pass

        # Excel Export
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Validation Metrics"

        header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        sub_font = Font(name="Calibri", size=11, bold=True, color="1F497D")
        bold_font = Font(name="Calibri", size=11, bold=True)
        regular_font = Font(name="Calibri", size=11)
        align_left = Alignment(horizontal='left', vertical='center')
        align_center = Alignment(horizontal='center', vertical='center')
        thin_border = Border(
            left=Side(style='thin', color='D9D9D9'), right=Side(style='thin', color='D9D9D9'),
            top=Side(style='thin', color='D9D9D9'), bottom=Side(style='thin', color='D9D9D9')
        )

        ws.cell(row=1, column=1, value=f"Crop Classification Accuracy Report: {self.track}").font = Font(name="Calibri", size=14, bold=True, color="1F497D")
        ws.cell(row=2, column=1, value=f"Track: {self.track} ({self.country}) | Segmentation: {self.seg_mode.upper()} | Model: Unified PyTorch MLP + XGBoost Fusion Ensemble").font = bold_font
        ws.cell(row=3, column=1, value="Data: Multimodal Sentinel-1 SAR (Sigma0 VH/VV) + Sentinel-2 MSI (B02-B12) + NASA Harvest Presto Embeddings").font = Font(name="Calibri", size=10, italic=True, color="595959")

        # Summary table
        ws.cell(row=5, column=1, value="Metric").fill = header_fill
        ws.cell(row=5, column=1).font = header_font
        ws.cell(row=5, column=1).alignment = align_left
        ws.cell(row=5, column=2, value="Value").fill = header_fill
        ws.cell(row=5, column=2).font = header_font
        ws.cell(row=5, column=2).alignment = align_left

        ws.cell(row=6, column=1, value="Overall Accuracy (OA)").font = regular_font
        ws.cell(row=6, column=1).border = thin_border
        ws.cell(row=6, column=2, value=f"{oa * 100:.1f}%").font = bold_font
        ws.cell(row=6, column=2).alignment = align_left
        ws.cell(row=6, column=2).border = thin_border

        ws.cell(row=7, column=1, value="Cohen's Kappa").font = regular_font
        ws.cell(row=7, column=1).border = thin_border
        ws.cell(row=7, column=2, value=f"{kappa:.4f}").font = bold_font
        ws.cell(row=7, column=2).alignment = align_left
        ws.cell(row=7, column=2).border = thin_border

        ws.cell(row=8, column=1, value="Validation Samples Count").font = regular_font
        ws.cell(row=8, column=1).border = thin_border
        ws.cell(row=8, column=2, value=f"{len(y_true):,}".replace(',', ' ')).font = regular_font
        ws.cell(row=8, column=2).alignment = align_left
        ws.cell(row=8, column=2).border = thin_border

        ws.cell(row=9, column=1, value="Validation Coverage (%)").font = regular_font
        ws.cell(row=9, column=1).border = thin_border
        ws.cell(row=9, column=2, value=f"{coverage_pct:.1f}%").font = regular_font
        ws.cell(row=9, column=2).alignment = align_left
        ws.cell(row=9, column=2).border = thin_border

        # Per-class table
        r = 11
        ws.cell(row=r, column=1, value="Per-Class Classification Accuracy").font = sub_font
        r += 1
        headers_pc = ["Class ID", "Crop Name", "Precision (User Acc)", "Recall (Prod Acc)", "F1-Score", "Validation Samples"]
        for c_idx, h_text in enumerate(headers_pc, start=1):
            cell = ws.cell(row=r, column=c_idx, value=h_text)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = align_left

        for idx, cid in enumerate(all_classes):
            r += 1
            c_name = crop_name_map.get(int(cid), f"Class {cid}")
            sample_cnt = int(np.sum(y_true == cid))
            
            c1 = ws.cell(row=r, column=1, value=int(cid))
            c1.font = regular_font
            c1.alignment = align_left
            c1.border = thin_border
            
            c2 = ws.cell(row=r, column=2, value=c_name)
            c2.font = regular_font
            c2.alignment = align_left
            c2.border = thin_border
            
            c3 = ws.cell(row=r, column=3, value=f"{precision[idx] * 100:.1f}%")
            c3.font = regular_font
            c3.alignment = align_left
            c3.border = thin_border
            
            c4 = ws.cell(row=r, column=4, value=f"{recall[idx] * 100:.1f}%")
            c4.font = regular_font
            c4.alignment = align_left
            c4.border = thin_border
            
            c5 = ws.cell(row=r, column=5, value=f"{f1[idx] * 100:.1f}%")
            c5.font = regular_font
            c5.alignment = align_left
            c5.border = thin_border
            
            c6 = ws.cell(row=r, column=6, value=f"{sample_cnt:,}".replace(',', ' '))
            c6.font = regular_font
            c6.alignment = align_left
            c6.border = thin_border

        # Confusion Matrix table
        r += 3
        ws.cell(row=r, column=1, value="Confusion Matrix (Rows: Ground Truth, Cols: Prediction)").font = sub_font
        r += 1
        c_top = ws.cell(row=r, column=1, value="True \\ Pred")
        c_top.fill = header_fill
        c_top.font = header_font
        c_top.alignment = align_left
        for c_idx, cid in enumerate(all_classes):
            c_name = crop_name_map.get(int(cid), str(cid))
            cell = ws.cell(row=r, column=c_idx + 2, value=f"{int(cid)}: {c_name}")
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = align_center

        for row_idx, true_cid in enumerate(all_classes):
            r += 1
            t_name = crop_name_map.get(int(true_cid), str(true_cid))
            c_row_hdr = ws.cell(row=r, column=1, value=f"{int(true_cid)}: {t_name}")
            c_row_hdr.font = bold_font
            c_row_hdr.alignment = align_left
            c_row_hdr.border = thin_border
            for col_idx, pred_cid in enumerate(all_classes):
                val = int(cm[row_idx, col_idx])
                cell = ws.cell(row=r, column=col_idx + 2, value=val)
                cell.font = regular_font
                cell.border = thin_border
                cell.alignment = align_center

        # Area estimation table (computed via memory-safe chunked tile iteration with exact ellipsoidal row area)
        class_counts_map = {}
        class_areas_ha_map = {}
        row_px_ha = compute_pixel_area_ha_per_row(gt, rows, ras_proj)
        ds_area = gdal.Open(str(target_tif), gdal.GA_ReadOnly)
        if ds_area is not None:
            try:
                band_area = ds_area.GetRasterBand(1)
                area_tile_sz = 4096
                for ay in range(0, rows, area_tile_sz):
                    ays = min(area_tile_sz, rows - ay)
                    row_w = row_px_ha[ay:ay + ays]
                    for ax in range(0, cols, area_tile_sz):
                        axs = min(area_tile_sz, cols - ax)
                        blk = band_area.ReadAsArray(ax, ay, axs, ays)
                        if blk is None:
                            continue
                        v_blk = blk[blk > 0]
                        if v_blk.size > 0:
                            u_b, c_b = np.unique(v_blk, return_counts=True)
                            if len(u_b) <= 64:
                                for uid_val, ucnt_val in zip(u_b, c_b):
                                    cid_int = int(uid_val)
                                    row_cnts = np.count_nonzero(blk == uid_val, axis=1)
                                    ha_add = float(np.dot(row_cnts, row_w))
                                    class_counts_map[cid_int] = class_counts_map.get(cid_int, 0) + int(ucnt_val)
                                    class_areas_ha_map[cid_int] = class_areas_ha_map.get(cid_int, 0.0) + ha_add
                            else:
                                mean_w = float(np.mean(row_w))
                                for uid_val, ucnt_val in zip(u_b, c_b):
                                    cid_int = int(uid_val)
                                    cnt_int = int(ucnt_val)
                                    class_counts_map[cid_int] = class_counts_map.get(cid_int, 0) + cnt_int
                                    class_areas_ha_map[cid_int] = class_areas_ha_map.get(cid_int, 0.0) + float(cnt_int) * mean_w
            finally:
                ds_area = None

        if class_counts_map:
            unique_cls = np.array(sorted(class_counts_map.keys()), dtype=np.int32)
            counts = np.array([class_counts_map[int(k)] for k in unique_cls], dtype=np.int64)
            total_ha = float(sum(class_areas_ha_map.values()))

            r += 3
            ws.cell(row=r, column=1, value="Classified Agricultural Area Statistics").font = sub_font
            r += 1
            headers_area = ["Class ID", "Crop Name", "Area (ha)", "Area (%)"]
            for c_idx, h_text in enumerate(headers_area, start=1):
                cell = ws.cell(row=r, column=c_idx, value=h_text)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = align_left

            for u_id, u_count in zip(unique_cls, counts):
                r += 1
                c_name = crop_name_map.get(int(u_id), f"Class {u_id}")
                raw_ha = class_areas_ha_map.get(int(u_id), 0.0)
                c_ha = int(round(raw_ha))
                c_pct = (raw_ha / total_ha * 100.0) if total_ha > 0 else 0.0
                
                c1 = ws.cell(row=r, column=1, value=int(u_id))
                c1.font = regular_font
                c1.alignment = align_left
                c1.border = thin_border
                
                c2 = ws.cell(row=r, column=2, value=c_name)
                c2.font = regular_font
                c2.alignment = align_left
                c2.border = thin_border
                
                c3 = ws.cell(row=r, column=3, value=f"{c_ha:,}".replace(',', ' '))
                c3.font = regular_font
                c3.alignment = align_left
                c3.border = thin_border
                
                c4 = ws.cell(row=r, column=4, value=f"{c_pct:.1f}%")
                c4.font = regular_font
                c4.alignment = align_left
                c4.border = thin_border

            # Total row
            r += 1
            tot_ha_int = int(round(total_ha))
            c1 = ws.cell(row=r, column=1, value="Total")
            c1.font = bold_font
            c1.alignment = align_left
            c1.border = thin_border
            
            c2 = ws.cell(row=r, column=2, value="All Agricultural Crops")
            c2.font = bold_font
            c2.alignment = align_left
            c2.border = thin_border
            
            c3 = ws.cell(row=r, column=3, value=f"{tot_ha_int:,}".replace(',', ' '))
            c3.font = bold_font
            c3.alignment = align_left
            c3.border = thin_border
            
            c4 = ws.cell(row=r, column=4, value="100.0%")
            c4.font = bold_font
            c4.alignment = align_left
            c4.border = thin_border

        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            ws.column_dimensions[col_letter].width = max(max_len + 4, 16)

        wb.save(str(self.metrics_fp))
        print(f"    [OK] Metrics report saved to: {self.metrics_fp}")
        print(f"    Validation Overall Accuracy (OA): {oa * 100:.1f}% | Kappa: {kappa:.4f}\n")

    def run_all(self):
        """Executes all classification stages (1 through 8) sequentially."""
        force = getattr(self, 'overwrite', False)
        self.stage_1_generate_footprint(force)
        self.stage_2_segmentation(force)
        self.stage_3_split_samples(force)
        self.stage_4_selection(force)
        self.stage_5_train_classifier(force)
        self.stage_6_classify_vector(True)
        self.stage_7_mask_classification(True)
        self.stage_8_calculate_metrics()

    # Backward compatibility aliases for legacy stage indexing (0-7 vs 1-8)
    stage_0_generate_footprint = stage_1_generate_footprint
    stage_1_segmentation = stage_2_segmentation
    stage_2_split_samples = stage_3_split_samples
    stage_3_selection = stage_4_selection
    stage_4_train_classifier = stage_5_train_classifier
    stage_5_classify_vector = stage_6_classify_vector
    stage_6_mask_classification = stage_7_mask_classification
    stage_7_calculate_metrics = stage_8_calculate_metrics


# =====================================================================
# 5. CLI & INTERACTIVE MENU
# =====================================================================

def main_menu(pipeline):
    weight_disp = "AUTO" if pipeline.mlp_weight == 'auto' else f"{pipeline.mlp_weight:.2f}"
    while True:
        menu = f"""
    --- Multimodal Crop Classification Pipeline (Unified MLP + XGBoost Fusion) ---
    Track: {pipeline.track} ({pipeline.country})
    Model: Unified PyTorch MLP + XGBoost Fusion Ensemble (weight: {weight_disp})
    Segmentation: {pipeline.seg_mode.upper()}

    [1] Stage 1: Generate Data Footprint (S1 + S2)
    [2] Stage 2: Multimodal Segmentation ({pipeline.seg_mode.upper()})
    [3] Stage 3: Prepare Point Split (70/30)
    [4] Stage 4: Extract Multimodal Features (S1+S2+Presto)
    [5] Stage 5: Train Unified MLP + XGBoost Fusion Ensemble
    [6] Stage 6: Run Object-Based Inference with Bayesian Priors
    [7] Stage 7: Apply Agricultural & Footprint Mask
    [8] Stage 8: Calculate Validation Metrics (.xlsx)

    [A] Run All Stages (1 -> 8)
    [Q] Quit

    Enter choice: """
        try:
            choice = input(menu).strip().upper()
            if choice in ['1', '0']: pipeline.stage_1_generate_footprint(True)
            elif choice == '2': pipeline.stage_2_segmentation(True)
            elif choice == '3': pipeline.stage_3_split_samples(True)
            elif choice == '4': pipeline.stage_4_selection(True)
            elif choice == '5': pipeline.stage_5_train_classifier(True)
            elif choice == '6': pipeline.stage_6_classify_vector(True)
            elif choice == '7': pipeline.stage_7_mask_classification(True)
            elif choice == '8': pipeline.stage_8_calculate_metrics()
            elif choice == 'A':
                pipeline.run_all()
            elif choice == 'Q': break
        except (KeyboardInterrupt, EOFError):
            break


def main():
    parser = argparse.ArgumentParser(description="Multimodal S1 (Sigma0) + S2 Crop Classification with Unified MLP + XGBoost Fusion Ensemble.")
    parser.add_argument('-t', '--track', default=None, help="Track/orbit identifier, e.g. NL/orbit_88, PT/orbit_147, PL/orbit_12")
    parser.add_argument('-c', '--country', default=None, help="Country code, e.g. PT, NL, PL (processes all orbits sequentially)")
    parser.add_argument('--stage', default=None, help="Stage to run: 'A' (all 1-8), or single stage '1'..'8' (legacy '0'..'7' supported)")
    parser.add_argument('--classifier', default='mlpxgb_presto', choices=['mlpxgb_presto', 'mlpxgb_presto_s1s2', 's1s2', 'mlp', 'xgb'], help="Classifier architecture (default: mlpxgb_presto)")
    parser.add_argument('--seg_mode', default='slic', choices=['sam', 'slic', 'lpis'], help="Segmentation mode (default: slic)")
    parser.add_argument('--mlp_weight', type=_parse_mlp_weight, default='auto', help="Weight of MLP in fusion ensemble: 'auto' (default, calibrates w, T_mlp, T_xgb on internal validation) or fixed float 0.0 to 1.0")
    parser.add_argument('--s1_raster', default=None, help="Override path to Sentinel-1 Sigma0 VH/VV GeoTIFF raster")
    parser.add_argument('--s2_raster', default=None, help="Override path to Sentinel-2 Multi-temporal GeoTIFF raster")
    parser.add_argument('--nisar_raster', default=None, help="Optional override path to NISAR L2 GCOV GeoTIFF stack or folder")
    parser.add_argument('--lpis_vector', default=None, help="Path to official LPIS cadastral parcel vector file (.shp, .gpkg) for --seg_mode lpis")
    parser.add_argument('--slic_segment_ha', type=float, default=None, help="Target superpixel parcel area in hectares for SLIC (default: adaptive, 1.8 ha for PT/ES/PL, 3.0 ha for NL/FR/DE)")
    parser.add_argument('--slic_compactness', type=float, default=0.05, help="SLIC superpixel boundary compactness (default: 0.05)")
    parser.add_argument('--slic_rag_thresh', type=float, default=0.02, help="Region Adjacency Graph (RAG) spectral fusion distance threshold for SLIC (default: 0.02)")
    parser.add_argument('--enable_slic_rag', action='store_true', default=False, help="Enable experimental Region Adjacency Graph (RAG) spectral fusion pass for SLIC (default: False)")
    parser.add_argument('--no_slic_rag', action='store_true', help="Explicitly disable Region Adjacency Graph (RAG) spectral fusion pass for SLIC")
    parser.add_argument('--spatial_block_km', type=float, default=0.0, help="Optional spatial block size in km for leak-free train/val split (default: 0.0 = segment-grouped)")
    parser.add_argument('--overwrite', action='store_true', help="Force recomputation of cached outputs")

    args = parser.parse_args()
    slic_rag_enabled = args.enable_slic_rag and not args.no_slic_rag

    def _exec_pipeline(tr):
        pipeline = ProcessingPipelineS1S2(
            track=tr,
            seg_mode=args.seg_mode,
            classifier_model=args.classifier,
            mlp_weight=args.mlp_weight,
            s1_override=args.s1_raster,
            s2_override=args.s2_raster,
            nisar_override=args.nisar_raster,
            lpis_vector=args.lpis_vector,
            slic_segment_ha=args.slic_segment_ha,
            slic_compactness=args.slic_compactness,
            slic_rag_thresh=args.slic_rag_thresh,
            enable_slic_rag=slic_rag_enabled,
            spatial_block_km=args.spatial_block_km,
            overwrite=args.overwrite,
        )

        if args.stage is None:
            main_menu(pipeline)
        else:
            choice = args.stage.strip().upper()
            if choice == 'A':
                pipeline.run_all()
            elif choice in ['1', '0']: pipeline.stage_1_generate_footprint(True)
            elif choice == '2': pipeline.stage_2_segmentation(True)
            elif choice == '3': pipeline.stage_3_split_samples(True)
            elif choice == '4': pipeline.stage_4_selection(True)
            elif choice == '5': pipeline.stage_5_train_classifier(True)
            elif choice == '6': pipeline.stage_6_classify_vector(True)
            elif choice == '7': pipeline.stage_7_mask_classification(True)
            elif choice == '8': pipeline.stage_8_calculate_metrics()

    target_tracks = []
    country_candidate = args.country.upper() if args.country else None
    if not country_candidate and args.track:
        norm_t = args.track.replace('\\', '/')
        if '/' not in norm_t:
            country_candidate = norm_t.upper()

    if country_candidate:
        c_dir = base_dir / country_candidate
        if c_dir.exists():
            orbs = sorted([d.name for d in c_dir.glob("orbit_*") if d.is_dir()])
            if orbs:
                target_tracks = [f"{country_candidate}/{o}" for o in orbs]

    if not target_tracks:
        if args.track:
            target_tracks = [args.track.replace('\\', '/')]
        else:
            parser.error("Either --track (-t) or --country (-c) must be specified.")

    for tr in target_tracks:
        _exec_pipeline(tr)


if __name__ == '__main__':
    main()
