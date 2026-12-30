#!/usr/bin/env python
"""
2_time_series_s2.py - Pure Python Sentinel-2 Synthetic Time-Series Generation.

Supports running by Country Code (-c) across all greedy orbits or by track (-t).
Interpolates for 9 spectral bands: ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12'] across target DOYs.

Usage examples:
  python 2_time_series_s2.py -c PL
  python 2_time_series_s2.py -c NL -o 88
  python 2_time_series_s2.py -t NL/orbit_88
"""

import argparse
import datetime
import glob
import json
import logging
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import pathlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
from osgeo import gdal
from scipy.ndimage import binary_dilation

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from common.europe_config import (
    COUNTRY_ORBITS,
    DEFAULT_DOYS,
    REGIONAL_DOYS,
    get_regional_doys,
)

# ================= CONFIGURATION =================
BASE_DIR = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))
S2_SPECTRAL_BANDS = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12']

DEFAULT_ENABLE_WHITTAKER = True
DEFAULT_WHITTAKER_LAMBDA = 15.0
try:
    _root_dir = Path(__file__).resolve().parent.parent
    _cfg_paths = [
        _root_dir / "config_s2.json",
        Path(__file__).resolve().parent / "config_s2.json"
    ]
    for _cp in _cfg_paths:
        if _cp.exists():
            with open(_cp, 'r', encoding='utf-8') as _f:
                _cfg_data = json.load(_f)
                if "whittaker_smoothing" in _cfg_data and isinstance(_cfg_data["whittaker_smoothing"], dict):
                    DEFAULT_ENABLE_WHITTAKER = bool(_cfg_data["whittaker_smoothing"].get("enabled", True))
                    DEFAULT_WHITTAKER_LAMBDA = float(_cfg_data["whittaker_smoothing"].get("lambda", 15.0))
            break
except Exception:
    pass

# Regional DOYs and COUNTRY_ORBITS sourced from common/europe_config.py


def _solve_weighted_whittaker(
    Y_sub: np.ndarray,
    W_sub: np.ndarray,
    DTD: np.ndarray,
    lmbda: float,
) -> np.ndarray:
    """
    Solves (diag(w) + lambda * D^T D) z = w * y grouped by unique weight patterns
    so missing dates (weight=0) never pull smoothed curves toward zero reflectance.
    """
    T, N = Y_sub.shape
    Z = Y_sub.copy()
    # Group columns by exact weight vector rounded to 3 decimals
    W_key = np.round(W_sub, 3)
    # Use bytes view of transposed contiguous array for O(N) grouping
    W_t = np.ascontiguousarray(W_key.T)
    dtype_row = np.dtype((np.void, W_t.dtype.itemsize * T))
    keys = W_t.view(dtype_row).ravel()
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.argsort(inv)
    split_pts = np.cumsum(counts)[:-1]
    groups = np.split(order, split_pts)

    reg = float(lmbda) * DTD
    for col_idx in groups:
        if len(col_idx) == 0:
            continue
        w_vec = W_sub[:, col_idx[0]].astype(np.float64)
        if np.sum(w_vec > 0) < 2:
            continue
        A = np.diag(w_vec) + reg.astype(np.float64)
        try:
            inv_A = np.linalg.inv(A).astype(np.float32)
        except np.linalg.LinAlgError:
            inv_A = np.linalg.pinv(A).astype(np.float32)
        rhs = (w_vec.astype(np.float32)[:, None]) * Y_sub[:, col_idx]
        Z[:, col_idx] = inv_A @ rhs
    return Z


def whittaker_smooth_series(
    y_stack: np.ndarray,
    lmbda: float = DEFAULT_WHITTAKER_LAMBDA,
    d: int = 2,
    doys: Optional[List[int]] = None
) -> np.ndarray:
    """
    Vectorized weighted penalized least-squares Whittaker smoother for satellite reflectance stacks.
    Missing observations (0) receive weight 0.0 so gaps never pull curves toward zero.
    Pass 2 downweights only downward residual cloud-shadow dips without flattening real harvests.
    """
    T = y_stack.shape[0]
    if T < 4:
        return y_stack

    orig_shape = y_stack.shape
    Y = y_stack.reshape(T, -1).astype(np.float32)

    # Active mask: pixels with at least 2 valid observations across the series
    W_all = (Y > 0).astype(np.float32)
    valid_px = np.sum(W_all, axis=0) >= 2
    if not np.any(valid_px):
        return y_stack

    Y_valid = Y[:, valid_px]
    W1 = W_all[:, valid_px]

    # Second-order difference operator D of shape (T-d, T), weighted by actual DOY intervals if provided
    if doys is not None and len(doys) == T and d == 2:
        t_arr = np.asarray(doys, dtype=np.float64)
        h_steps = np.maximum(np.diff(t_arr), 1.0)
        h_mean = float(np.mean(h_steps))
        D = np.zeros((T - 2, T), dtype=np.float32)
        for i in range(T - 2):
            h1 = h_steps[i]
            h2 = h_steps[i + 1]
            scale = 2.0 * (h_mean ** 2)
            D[i, i] = float(scale / (h1 * (h1 + h2)))
            D[i, i + 1] = float(-scale / (h1 * h2))
            D[i, i + 2] = float(scale / (h2 * (h1 + h2)))
    else:
        E = np.eye(T, dtype=np.float32)
        D = np.diff(E, n=d, axis=0)
    DTD = (D.T @ D).astype(np.float32)

    # Pass 1: Weighted smooth curve (missing dates receive W=0)
    Z1 = _solve_weighted_whittaker(Y_valid, W1, DTD, lmbda)

    # Pass 2: Downweight only downward residual cloud-shadow dips (> 20% below baseline & > 300 DN)
    # Preserves abrupt upward/harvest transitions without flattening real phenological shifts.
    dip_thresh = np.maximum(0.20 * np.maximum(Z1, 1.0), 300.0)
    is_dip_outlier = (W1 > 0.0) & ((Z1 - Y_valid) > dip_thresh)

    if not np.any(is_dip_outlier):
        out = Y.copy()
        out[:, valid_px] = Z1
        return out.reshape(orig_shape)

    W2 = np.where(is_dip_outlier, 0.05, W1).astype(np.float32)
    Z_final = _solve_weighted_whittaker(Y_valid, W2, DTD, lmbda)

    out = Y.copy()
    out[:, valid_px] = Z_final
    return out.reshape(orig_shape)


def apply_whittaker_smoothing_to_tile(
    tile_synthetic_dir: Path,
    doys: List[int],
    bands: List[str] = S2_SPECTRAL_BANDS,
    lmbda: float = DEFAULT_WHITTAKER_LAMBDA,
    max_block_size: int = 2048,
    year: Optional[int] = None,
) -> bool:
    """
    Applies weighted Whittaker smoothing across all target DOY rasters for each spectral band.
    Writes atomically via temporary .tif.tmp files to prevent double-smoothing on crashes.
    """
    if len(doys) < 4:
        return False

    day_folders = []
    for doy in doys:
        pattern = f"day{doy}_{int(year)}" if year is not None else f"day{doy}_*"
        matching = sorted(tile_synthetic_dir.glob(pattern))
        if matching:
            day_folders.append(matching[0])

    if len(day_folders) != len(doys):
        return False

    T = len(day_folders)

    for b_idx, band in enumerate(bands, start=1):
        band_files = [df / f"{band}.tif" for df in day_folders]
        if not all(bf.exists() for bf in band_files):
            continue
        logging.info(f"    [WHITTAKER SMOOTHING] {tile_synthetic_dir.parent.name}: Band {band} ({b_idx}/{len(bands)})...")

        ds_list = [gdal.Open(str(bf), gdal.GA_ReadOnly) for bf in band_files]
        if any(ds is None for ds in ds_list):
            for i in range(len(ds_list)):
                ds_list[i] = None
            ds_list.clear()
            continue

        cols = ds_list[0].RasterXSize
        rows = ds_list[0].RasterYSize
        gt = ds_list[0].GetGeoTransform()
        proj = ds_list[0].GetProjection()
        boa_meta = ds_list[0].GetMetadataItem("BOA_OFFSET_CORRECTED")

        tmp_files = [bf.with_suffix(".tif.tmp") for bf in band_files]
        drv = gdal.GetDriverByName("GTiff")
        out_list = []
        for tf in tmp_files:
            ods = drv.Create(str(tf), cols, rows, 1, gdal.GDT_UInt16, options=["COMPRESS=LZW", "TILED=YES"])
            ods.SetGeoTransform(gt)
            ods.SetProjection(proj)
            if boa_meta:
                ods.SetMetadataItem("BOA_OFFSET_CORRECTED", boa_meta)
            ods.GetRasterBand(1).SetNoDataValue(0)
            out_list.append(ods)

        try:
            for y in range(0, rows, max_block_size):
                for x in range(0, cols, max_block_size):
                    xsize = min(max_block_size, cols - x)
                    ysize = min(max_block_size, rows - y)

                    block_stack = np.empty((T, ysize, xsize), dtype=np.float32)
                    for t_idx, ds in enumerate(ds_list):
                        block_stack[t_idx] = ds.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize).astype(np.float32)

                    if np.any(block_stack > 0):
                        smoothed_block = whittaker_smooth_series(block_stack, lmbda=lmbda, doys=doys)
                        smoothed_arr = np.clip(np.round(smoothed_block), 0, 65535).astype(np.uint16)
                    else:
                        smoothed_arr = np.zeros((T, ysize, xsize), dtype=np.uint16)

                    for t_idx, ods in enumerate(out_list):
                        ods.GetRasterBand(1).WriteArray(smoothed_arr[t_idx], x, y)
        finally:
            for i in range(len(ds_list)):
                ds_list[i] = None
            ds_list.clear()
            for i in range(len(out_list)):
                if out_list[i] is not None:
                    out_list[i].FlushCache()
                out_list[i] = None
            out_list.clear()

        for tf, bf in zip(tmp_files, band_files):
            tf.replace(bf)

    return True

# COUNTRY_ORBITS imported from common.europe_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


def extract_orbit_from_filepath(filepath: Path) -> str:
    """Extract relative orbit number (e.g. '022', '065', '122') from Sentinel-2 product filepath."""
    match = re.search(r'_R(\d{3})_', str(filepath))
    return match.group(1) if match else 'ALL'


def get_quick_cloud_pct(scl_path: Optional[Path]) -> float:
    """Quickly compute cloud percentage of an acquisition over this tile using a 50x50 low-res overview.
    Returns 100.0 if the SCL file is missing or unreadable so unmasked/corrupted scenes are never ranked clear."""
    if not scl_path or not scl_path.exists():
        return 100.0
    try:
        ds = gdal.Open(str(scl_path), gdal.GA_ReadOnly)
        if ds is None:
            return 100.0
        # Read low-resolution 50x50 overview for instant evaluation
        arr = ds.GetRasterBand(1).ReadAsArray(buf_xsize=50, buf_ysize=50)
        ds = None
        if arr is None:
            return 100.0
        val = arr[arr > 0]
        if len(val) == 0:
            return 100.0
        # SCL classes: 3 (cloud shadows), 8 (cloud med), 9 (cloud high), 10 (thin cirrus), 11 (snow)
        cloud_cnt = np.sum(np.isin(val, [3, 8, 9, 10, 11]))
        return float(100.0 * cloud_cnt / len(val))
    except Exception:
        return 100.0


def extract_date_and_doy_from_filepath(filepath: Path) -> Tuple[datetime.date, int]:
    fname = filepath.name
    match = re.search(r'20\d{6}', fname)
    if match:
        dt = datetime.datetime.strptime(match.group(0), "%Y%m%d").date()
        return dt, dt.timetuple().tm_yday

    parent_name = filepath.parent.name
    match = re.search(r'20\d{6}', parent_name)
    if match:
        dt = datetime.datetime.strptime(match.group(0), "%Y%m%d").date()
        return dt, dt.timetuple().tm_yday

    mtime = datetime.datetime.fromtimestamp(filepath.stat().st_mtime).date()
    return mtime, mtime.timetuple().tm_yday


def get_scl_path_for_acq(b02_path: Path) -> Optional[Path]:
    """Find corresponding Sen2Cor SCL (Scene Classification Layer) 20m raster without returning B02 itself."""
    s = str(b02_path)
    b02_resolved = b02_path.resolve() if b02_path.exists() else b02_path
    cands = [
        re.sub(r'_B02_(?:10|20)m\.tif$', '_SCL_20m.tif', s),
        re.sub(r'_B02(?:_(?:10|20)m)?', '_SCL_20m', s),
        re.sub(r'B02(?:_(?:10|20)m)?', 'SCL_20m', s),
        re.sub(r'B02', 'SCL', s),
    ]
    for cand in cands:
        if cand == s:
            continue
        p = Path(cand)
        if p.exists() and p.is_file() and p.resolve() != b02_resolved:
            return p
    parent = b02_path.parent
    scl_files = [sf for sf in sorted(parent.glob("*SCL*.tif")) if sf.resolve() != b02_resolved]
    if scl_files:
        return scl_files[0]
    return None


def get_band_path_for_acq(b02_path: Path, band: str) -> Path:
    """Resolve filepath for specific spectral band given B02 acquisition path.
    Never returns B02 for another band even when input is *_B02_10m.tif."""
    if band == 'B02':
        return b02_path
    s = str(b02_path)
    b02_resolved = b02_path.resolve() if b02_path.exists() else b02_path
    cands = [
        re.sub(r'_B02_(?:10|20)m(\.tif)$', f'_{band}_20m\\1', s),
        re.sub(r'_B02_(?:10|20)m(\.tif)$', f'_{band}_10m\\1', s),
        re.sub(r'_B02(?:_(?:10|20)m)?', f'_{band}_20m', s),
        re.sub(r'B02(?:_(?:10|20)m)?', f'{band}_20m', s),
        re.sub(r'B02', band, s),
    ]
    for cand in cands:
        if cand == s:
            continue
        p = Path(cand)
        if p.exists() and p.is_file() and p.resolve() != b02_resolved:
            return p
    parent = b02_path.parent
    matches = [mf for mf in sorted(parent.glob(f"*_{band}_*.tif")) if mf.resolve() != b02_resolved]
    if matches:
        return matches[0]
    return parent / f"__MISSING_{band}__.tif"


# Valid Sen2Cor Scene Classification Layer (SCL) land/water classes:
# 4 = Vegetation, 5 = Not-vegetated (soils), 6 = Water
# (Strict mode excludes 2=Dark shadows, 3=Cloud shadows, 7=Unclassified/haze edges, 8/9/10=Clouds, 11=Snow)
VALID_SCL_CLASSES = [4, 5, 6]
# Relaxed SCL classes for persistent cloud fallback (excludes opaque clouds 8, 9, cloud shadows 3, cirrus 10, snow 11, defective 1)
RELAXED_SCL_CLASSES = [2, 4, 5, 6, 7]


def _read_s2_band_harmonized(p: Path, target_w: int, target_h: int) -> Optional[np.ndarray]:
    """
    Reads a single-band S2 GeoTIFF at (target_w, target_h) resolution and harmonizes
    ESA Processing Baseline 04.00+ / 05.xx BOA_ADD_OFFSET (-1000 DN) if not yet corrected.
    """
    if not p.exists():
        return None
    ds = gdal.Open(str(p))
    if not ds:
        return None
    arr_i = ds.GetRasterBand(1).ReadAsArray(
        0, 0, ds.RasterXSize, ds.RasterYSize,
        buf_xsize=target_w, buf_ysize=target_h
    )
    if arr_i is None:
        ds = None
        return None
    arr_f = arr_i.astype(np.float32)
    already_corrected = (ds.GetMetadataItem("BOA_OFFSET_CORRECTED") == "1")
    ds = None
    if not already_corrected:
        m = re.search(r'_N(\d{4})_', str(p))
        if m and int(m.group(1)) >= 400:
            arr_f = np.where(arr_f > 0, np.maximum(1.0, arr_f - 1000.0), 0.0)
    return arr_f


def generate_s2_time_series_for_tile(
    tile_name: str,
    tile_tif_dir: Path,
    result_synthetic_dir: Path,
    doys: List[int],
    overwrite: bool = False,
    enable_whittaker: bool = DEFAULT_ENABLE_WHITTAKER,
    whittaker_lambda: float = DEFAULT_WHITTAKER_LAMBDA,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    target_year: Optional[int] = None,
) -> bool:
    clean_tile = tile_name.upper().lstrip('T')
    b02_paths = sorted(tile_tif_dir.glob("**/*_B02*.tif"))
    if not b02_paths:
        logging.warning(f"No B02 GeoTIFFs found in {tile_tif_dir} for tile {tile_name}. Skipping time-series generation.")
        return False
    result_synthetic_dir.mkdir(parents=True, exist_ok=True)

    if start_date is None and end_date is None and target_year is not None:
        start_date = datetime.date(int(target_year) - 1, 10, 1)
        end_date = datetime.date(int(target_year), 12, 31)

    acquisitions = []
    for b02_p in b02_paths:
        dt, doy = extract_date_and_doy_from_filepath(b02_p)
        if start_date is not None and dt < start_date:
            continue
        if end_date is not None and dt > end_date:
            continue
        orb = extract_orbit_from_filepath(b02_p)
        scl_p = get_scl_path_for_acq(b02_p)
        cloud_pct = get_quick_cloud_pct(scl_p)
        acquisitions.append({
            'date': dt,
            'doy': doy,
            'orb': orb,
            'b02_path': b02_p,
            'cloud_pct': cloud_pct
        })

    if not acquisitions:
        logging.warning(
            f"No B02 GeoTIFFs in {tile_tif_dir} matched requested date window "
            f"[{start_date}..{end_date}] for tile {tile_name}."
        )
        return False

    acquisitions.sort(key=lambda x: (x['date'].year, x['doy']))
    if target_year is not None:
        year = int(target_year)
    elif end_date is not None:
        summer_years = [a['date'].year for a in acquisitions if 4 <= a['date'].month <= 9]
        year = max(set(summer_years), key=summer_years.count) if summer_years else end_date.year
    else:
        summer_years = [a['date'].year for a in acquisitions if 4 <= a['date'].month <= 9]
        years = [a['date'].year for a in acquisitions]
        year = max(set(summer_years), key=summer_years.count) if summer_years else (max(years) if years else datetime.date.today().year)
    ref_jan1 = datetime.date(year, 1, 1)
    for acq in acquisitions:
        # Express DOY monotonically relative to the main harvest year so autumn (year - 1)
        # acquisitions have negative relative DOYs and never sort after late-summer (year) scenes
        acq['raw_doy'] = acq['doy']
        acq['doy'] = (acq['date'] - ref_jan1).days + 1

    # Open first band to retrieve raster dimensions and projection
    ds0 = gdal.Open(str(acquisitions[0]['b02_path']))
    if ds0 is None:
        return False
    raster_w = ds0.RasterXSize
    raster_h = ds0.RasterYSize
    geo_trans = ds0.GetGeoTransform()
    proj_wkt = ds0.GetProjection()
    ds0 = None

    # Group acquisitions by relative orbit for orbit-aware blending
    acquisitions_by_orbit: Dict[str, List[dict]] = {}
    for acq in acquisitions:
        acquisitions_by_orbit.setdefault(acq['orb'], []).append(acq)
    for orb in acquisitions_by_orbit:
        acquisitions_by_orbit[orb].sort(key=lambda x: x['doy'])

    max_temporal_gap_days = 45

    def _sort_candidates(cands: List[dict], target: int, is_before: bool) -> List[dict]:
        # Joint temporal-proximity and cloud-score ranking: avoids picking a 60-day-old
        # 10%-cloud scene ahead of a 1-day-old mostly-clear scene.
        clear_c = [a for a in cands if a.get('cloud_pct', 100.0) <= 75.0]
        cloudy_c = [a for a in cands if a.get('cloud_pct', 100.0) > 75.0]
        clear_c.sort(key=lambda a: abs(target - a['doy']) + 0.5 * a.get('cloud_pct', 100.0))
        cloudy_c.sort(key=lambda a: (abs(target - a['doy']) + a.get('cloud_pct', 100.0)))
        return clear_c + cloudy_c

    for target_doy in doys:
        day_folder = result_synthetic_dir / f"day{target_doy}_{year}"
        day_folder.mkdir(parents=True, exist_ok=True)

        # Check if all bands already exist when overwrite=False
        if not overwrite and all(
            (day_folder / f"{b}.tif").exists() and (day_folder / f"{b}.tif").stat().st_size > 1024
            for b in S2_SPECTRAL_BANDS
        ):
            continue

        # Prepare orbit configurations
        orbit_configs = []
        for orb, orb_acqs in acquisitions_by_orbit.items():
            cand_b = [a for a in orb_acqs if a['doy'] <= target_doy]
            cand_a = [a for a in orb_acqs if a['doy'] >= target_doy]

            if not cand_b: cand_b = list(cand_a)
            if not cand_a: cand_a = list(cand_b)
            if not cand_b and not cand_a:
                continue

            sorted_b = _sort_candidates(cand_b, target_doy, is_before=True)
            sorted_a = _sort_candidates(cand_a, target_doy, is_before=False)
            strict_b = [a for a in sorted_b if abs(target_doy - a['doy']) <= max_temporal_gap_days] or sorted_b[:1]
            strict_a = [a for a in sorted_a if abs(a['doy'] - target_doy) <= max_temporal_gap_days] or sorted_a[:1]

            orbit_configs.append({
                'orb': orb,
                'strict_before': strict_b,
                'strict_after': strict_a,
                'before_cands': sorted_b,
                'after_cands': sorted_a,
            })

        # Cache compact native 20m SCL boolean clear masks (up to 32 entries)
        scl_cache: Dict[Tuple[str, bool], Optional[np.ndarray]] = {}

        def _load_scl_mask(b02_p: Path, target_w: int, target_h: int, relaxed: bool = False) -> Optional[np.ndarray]:
            k = (str(b02_p), relaxed)
            if k in scl_cache:
                m_native = scl_cache[k]
            else:
                if len(scl_cache) >= 32:
                    scl_cache.pop(next(iter(scl_cache)))
                scl_p = get_scl_path_for_acq(b02_p)
                if not scl_p:
                    scl_cache[k] = None
                    return None
                ds_scl = gdal.Open(str(scl_p))
                if not ds_scl:
                    scl_cache[k] = None
                    return None
                scl_arr = ds_scl.GetRasterBand(1).ReadAsArray()
                ds_scl = None
                if scl_arr is None:
                    scl_cache[k] = None
                    return None
                allowed = RELAXED_SCL_CLASSES if relaxed else VALID_SCL_CLASSES
                m_native = np.isin(scl_arr, allowed)
                if not relaxed:
                    # 2-pixel (40m at 20m resolution) morphological dilation around cloud/shadow edges
                    bad_cs = np.isin(scl_arr, [3, 8, 9, 10])
                    if np.any(bad_cs):
                        m_native &= ~binary_dilation(bad_cs, iterations=2)
                scl_cache[k] = m_native

            if m_native is None:
                return None
            mh, mw = m_native.shape
            if (mw, mh) == (target_w, target_h):
                return m_native
            ry = np.minimum((np.arange(target_h) * mh) // target_h, mh - 1)
            rx = np.minimum((np.arange(target_w) * mw) // target_w, mw - 1)
            return m_native[ry[:, None], rx[None, :]]

        for band in S2_SPECTRAL_BANDS:
            out_band_file = day_folder / f"{band}.tif"
            if not overwrite and out_band_file.exists() and out_band_file.stat().st_size > 1024:
                continue

            # Resolve native dimensions and geotransform for this specific band (supports mixed 10m B02-B04 and 20m B05-B12)
            band_w, band_h, band_gt, band_proj = raster_w, raster_h, geo_trans, proj_wkt
            for acq_probe in acquisitions:
                p_probe = get_band_path_for_acq(acq_probe['b02_path'], band)
                if p_probe.exists():
                    ds_probe = gdal.Open(str(p_probe))
                    if ds_probe:
                        band_w = ds_probe.RasterXSize
                        band_h = ds_probe.RasterYSize
                        band_gt = ds_probe.GetGeoTransform()
                        band_proj = ds_probe.GetProjection()
                        ds_probe = None
                        break

            accum_clear_num = np.zeros((band_h, band_w), dtype=np.float32)
            accum_clear_den = np.zeros((band_h, band_w), dtype=np.float32)
            accum_fallback_num = np.zeros((band_h, band_w), dtype=np.float32)
            accum_fallback_den = np.zeros((band_h, band_w), dtype=np.float32)

            for cfg in orbit_configs:
                strict_b = cfg['strict_before']
                strict_a = cfg['strict_after']
                before_cands = cfg['before_cands']
                after_cands = cfg['after_cands']

                # 1. Build seamless composite before target_doy with strict SCL filtering + 45d gap guard
                arr_before = np.zeros((band_h, band_w), dtype=np.float32)
                doy_before = np.zeros((band_h, band_w), dtype=np.float32)
                for acq in strict_b:
                    p = get_band_path_for_acq(acq['b02_path'], band)
                    arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                    if arr_i is not None:
                        clear_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=False)
                        if clear_m is None:
                            continue
                        valid = (arr_i > 0) & clear_m
                        mask_fill = (arr_before == 0) & valid
                        arr_before[mask_fill] = arr_i[mask_fill]
                        doy_before[mask_fill] = acq['doy']
                        if np.all(arr_before > 0):
                            break

                # Fallback before target_doy if persistent clouds or gap > 45d
                arr_before_fb = arr_before.copy()
                doy_before_fb = doy_before.copy()
                if not np.all(arr_before > 0):
                    for acq in before_cands:
                        p = get_band_path_for_acq(acq['b02_path'], band)
                        arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                        if arr_i is not None:
                            rel_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=True)
                            valid = (arr_i > 0) & (rel_m if rel_m is not None else False)
                            mask_fill = (arr_before_fb == 0) & valid
                            arr_before_fb[mask_fill] = arr_i[mask_fill]
                            doy_before_fb[mask_fill] = acq['doy']
                            if np.all(arr_before_fb > 0):
                                break

                # 2. Build seamless composite after target_doy with strict SCL filtering + 45d gap guard
                arr_after = np.zeros((band_h, band_w), dtype=np.float32)
                doy_after = np.zeros((band_h, band_w), dtype=np.float32)
                for acq in strict_a:
                    p = get_band_path_for_acq(acq['b02_path'], band)
                    arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                    if arr_i is not None:
                        clear_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=False)
                        if clear_m is None:
                            continue
                        valid = (arr_i > 0) & clear_m
                        mask_fill = (arr_after == 0) & valid
                        arr_after[mask_fill] = arr_i[mask_fill]
                        doy_after[mask_fill] = acq['doy']
                        if np.all(arr_after > 0):
                            break

                # Fallback after target_doy if persistent clouds or gap > 45d
                arr_after_fb = arr_after.copy()
                doy_after_fb = doy_after.copy()
                if not np.all(arr_after > 0):
                    for acq in after_cands:
                        p = get_band_path_for_acq(acq['b02_path'], band)
                        arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                        if arr_i is not None:
                            rel_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=True)
                            valid = (arr_i > 0) & (rel_m if rel_m is not None else False)
                            mask_fill = (arr_after_fb == 0) & valid
                            arr_after_fb[mask_fill] = arr_i[mask_fill]
                            doy_after_fb[mask_fill] = acq['doy']
                            if np.all(arr_after_fb > 0):
                                break

                # Interpolate clear pixels with per-pixel temporal proximity orbit weighting
                interp_clear = np.zeros((band_h, band_w), dtype=np.float32)
                both_c = (arr_before > 0) & (arr_after > 0)
                only_bc = (arr_before > 0) & (arr_after == 0)
                only_ac = (arr_before == 0) & (arr_after > 0)
                denom_c = np.maximum(doy_after - doy_before, 1.0)
                w_c = np.clip((target_doy - doy_before) / denom_c, 0.0, 1.0)
                interp_clear[both_c] = (1.0 - w_c[both_c]) * arr_before[both_c] + w_c[both_c] * arr_after[both_c]
                interp_clear[only_bc] = arr_before[only_bc]
                interp_clear[only_ac] = arr_after[only_ac]

                valid_clear = (interp_clear > 0)
                dist_c = np.minimum(
                    np.where(arr_before > 0, np.abs(target_doy - doy_before), 9999.0),
                    np.where(arr_after > 0, np.abs(doy_after - target_doy), 9999.0),
                )
                pix_w_c = 1.0 / (dist_c + 1.0)
                accum_clear_num[valid_clear] += pix_w_c[valid_clear] * interp_clear[valid_clear]
                accum_clear_den[valid_clear] += pix_w_c[valid_clear]

                # Interpolate fallback pixels with per-pixel temporal proximity weighting
                interp_fb = np.zeros((band_h, band_w), dtype=np.float32)
                both_fb = (arr_before_fb > 0) & (arr_after_fb > 0)
                only_bfb = (arr_before_fb > 0) & (arr_after_fb == 0)
                only_afb = (arr_before_fb == 0) & (arr_after_fb > 0)
                denom_fb = np.maximum(doy_after_fb - doy_before_fb, 1.0)
                w_fb = np.clip((target_doy - doy_before_fb) / denom_fb, 0.0, 1.0)
                interp_fb[both_fb] = (1.0 - w_fb[both_fb]) * arr_before_fb[both_fb] + w_fb[both_fb] * arr_after_fb[both_fb]
                interp_fb[only_bfb] = arr_before_fb[only_bfb]
                interp_fb[only_afb] = arr_after_fb[only_afb]

                valid_fb = (interp_fb > 0)
                dist_fb = np.minimum(
                    np.where(arr_before_fb > 0, np.abs(target_doy - doy_before_fb), 9999.0),
                    np.where(arr_after_fb > 0, np.abs(doy_after_fb - target_doy), 9999.0),
                )
                pix_w_fb = 1.0 / (dist_fb + 1.0)
                accum_fallback_num[valid_fb] += pix_w_fb[valid_fb] * interp_fb[valid_fb]
                accum_fallback_den[valid_fb] += pix_w_fb[valid_fb]

            # Combine multi-orbit clear observations, or fallback if all clouded
            final_interp = np.zeros((band_h, band_w), dtype=np.float32)
            has_clear = (accum_clear_den > 0)
            has_fb = (accum_fallback_den > 0) & (~has_clear)

            final_interp[has_clear] = accum_clear_num[has_clear] / accum_clear_den[has_clear]
            final_interp[has_fb] = accum_fallback_num[has_fb] / accum_fallback_den[has_fb]

            # Global safety fallback sorted strictly by temporal proximity to target_doy
            zero_mask = (final_interp == 0)
            if np.any(zero_mask):
                nearest_acqs = sorted(acquisitions, key=lambda a: (abs(a['doy'] - target_doy), a.get('cloud_pct', 100.0)))
                for acq in nearest_acqs:
                    p = get_band_path_for_acq(acq['b02_path'], band)
                    arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                    if arr_i is not None:
                        clear_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=False)
                        if clear_m is None:
                            continue
                        valid = (arr_i > 0) & clear_m
                        fill_m = zero_mask & valid
                        final_interp[fill_m] = arr_i[fill_m]
                        zero_mask = (final_interp == 0)
                        if not np.any(zero_mask):
                            break
                if np.any(zero_mask):
                    for acq in nearest_acqs:
                        p = get_band_path_for_acq(acq['b02_path'], band)
                        arr_i = _read_s2_band_harmonized(p, band_w, band_h)
                        if arr_i is not None:
                            rel_m = _load_scl_mask(acq['b02_path'], band_w, band_h, relaxed=True)
                            valid = (arr_i > 0) & (rel_m if rel_m is not None else True)
                            fill_m = zero_mask & valid
                            final_interp[fill_m] = arr_i[fill_m]
                            zero_mask = (final_interp == 0)
                            if not np.any(zero_mask):
                                break

            final_arr = np.clip(final_interp, 0, 65535).astype(np.uint16)

            driver = gdal.GetDriverByName('GTiff')
            out_ds = driver.Create(
                str(out_band_file), band_w, band_h, 1, gdal.GDT_UInt16,
                options=['COMPRESS=LZW', 'TILED=YES']
            )
            out_ds.SetGeoTransform(band_gt)
            out_ds.SetProjection(band_proj)
            out_ds.SetMetadataItem("BOA_OFFSET_CORRECTED", "1")
            out_ds.GetRasterBand(1).WriteArray(final_arr)
            out_ds.GetRasterBand(1).SetNoDataValue(0)
            out_ds = None

            # Explicit memory release per band to prevent RAM accumulation across DOY loops
            final_arr = None
            final_interp = None
            accum_clear_num = None
            accum_clear_den = None
            accum_fallback_num = None
            accum_fallback_den = None
            arr_before = None
            arr_after = None
            arr_before_fb = None
            arr_after_fb = None
            interp_clear = None
            interp_fb = None

        scl_cache.clear()
        import gc
        gc.collect()

    # Whittaker multi-temporal smoothing across the DOY sequence
    whittaker_flag = result_synthetic_dir / f".whittaker_{year}.done"
    if enable_whittaker and len(doys) >= 4:
        if not overwrite and whittaker_flag.exists():
            logging.info(f"Whittaker smoothing already completed for {clean_tile} ({year}). Skipping.")
        else:
            try:
                apply_whittaker_smoothing_to_tile(
                    result_synthetic_dir, doys, bands=S2_SPECTRAL_BANDS, lmbda=whittaker_lambda, year=year
                )
                try:
                    whittaker_flag.touch(exist_ok=True)
                except Exception:
                    pass
            except Exception as e:
                logging.warning(f"Whittaker smoothing failed for {tile_name} ({e}), keeping raw synthetic DOY interpolation.")

    return True


def _tile_dir_intersects_geom(tile_tif_dir: Path, target_geom_4326) -> bool:
    """Checks whether the spatial footprint of a tile_tif_dir intersects target_geom_4326."""
    if target_geom_4326 is None or target_geom_4326.IsEmpty():
        return True
    try:
        from osgeo import ogr, osr
        sample_tifs = list(tile_tif_dir.glob("**/*_B02*.tif"))
        if not sample_tifs:
            return False
        ds = gdal.Open(str(sample_tifs[0]))
        if not ds:
            return True
        gt = ds.GetGeoTransform()
        w = ds.RasterXSize
        h = ds.RasterYSize
        proj_wkt = ds.GetProjection()
        ds = None

        min_x, max_x = gt[0], gt[0] + w * gt[1]
        max_y, min_y = gt[3], gt[3] + h * gt[5]
        ring = ogr.Geometry(ogr.wkbLinearRing)
        ring.AddPoint(min_x, min_y)
        ring.AddPoint(max_x, min_y)
        ring.AddPoint(max_x, max_y)
        ring.AddPoint(min_x, max_y)
        ring.AddPoint(min_x, min_y)
        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)

        src_srs = osr.SpatialReference()
        src_srs.ImportFromWkt(proj_wkt)
        src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        dst_srs = osr.SpatialReference()
        dst_srs.ImportFromEPSG(4326)
        dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        if not src_srs.IsSame(dst_srs):
            poly.Transform(osr.CoordinateTransformation(src_srs, dst_srs))
        return bool(poly.Intersects(target_geom_4326))
    except Exception:
        return True


def run_time_series_for_dir(
    s2_base: Path,
    doys: List[int],
    max_workers: int = 8,
    overwrite: bool = False,
    enable_whittaker: bool = DEFAULT_ENABLE_WHITTAKER,
    whittaker_lambda: float = DEFAULT_WHITTAKER_LAMBDA,
    target_geom_4326=None,
    allowed_tiles: Optional[set] = None,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    target_year: Optional[int] = None,
    processed_tiles_cache: Optional[set] = None,
):
    import threading
    if not s2_base.exists():
        return

    all_tile_dirs = sorted(d for d in s2_base.iterdir() if d.is_dir() and d.name.endswith("_tif"))
    if not all_tile_dirs:
        return

    tile_dirs = []
    for d in all_tile_dirs:
        clean_name = d.name.replace('_tif', '').upper().lstrip('T')
        if allowed_tiles is not None and clean_name not in allowed_tiles:
            continue
        if processed_tiles_cache is not None and d.resolve() in processed_tiles_cache:
            continue
        if target_geom_4326 is not None and not _tile_dir_intersects_geom(d, target_geom_4326):
            continue
        tile_dirs.append(d)

    if not tile_dirs and processed_tiles_cache is None:
        tile_dirs = all_tile_dirs

    if not tile_dirs:
        return

    total_tiles = len(tile_dirs)
    done_tiles = 0
    lock = threading.Lock()

    tile_names = [d.name.replace('_tif', '') for d in tile_dirs]
    # Cap worker threads to prevent RAM exhaustion (each 10m S2 tile requires ~5-7 GB RAM)
    # Maximum 3 workers guarantees peak memory remains under 25 GB on a 117 GB RAM system
    worker_count = max(1, min(max_workers, 3))
    logging.info(f"Generating seamless synthetic time-series for {s2_base} ({total_tiles} intersecting tiles: {tile_names}, Workers: {worker_count} [capped from {max_workers} for memory safety])...")

    def _worker_tile(t_dir):
        nonlocal done_tiles
        clean_tile_name = t_dir.name.replace('_tif', '')
        res = generate_s2_time_series_for_tile(
            clean_tile_name, t_dir, s2_base / clean_tile_name / "_synthetic_s2",
            doys, overwrite=overwrite, enable_whittaker=enable_whittaker, whittaker_lambda=whittaker_lambda,
            start_date=start_date, end_date=end_date, target_year=target_year,
        )
        if processed_tiles_cache is not None:
            with lock:
                processed_tiles_cache.add(t_dir.resolve())
        with lock:
            done_tiles += 1
            pct = (done_tiles / total_tiles) * 100.0
            logging.info(f"  [TIME-SERIES PROGRESS] {s2_base.name}: {done_tiles}/{total_tiles} tiles completed ({pct:.1f}%) - Last: {clean_tile_name}")
        return res

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        list(executor.map(_worker_tile, tile_dirs))


def run_time_series_for_track(
    track: str,
    doys: Optional[List[int]] = None,
    max_workers: int = 8,
    overwrite: bool = False,
    enable_whittaker: bool = DEFAULT_ENABLE_WHITTAKER,
    whittaker_lambda: float = DEFAULT_WHITTAKER_LAMBDA,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    target_year: Optional[int] = None,
    processed_tiles_cache: Optional[set] = None,
):
    norm_track = track.replace('\\', '/')
    country_part = norm_track.split('/')[0].upper()
    if doys is None or doys == DEFAULT_DOYS:
        doys = get_regional_doys(country_part)
        logging.info(f"Auto-selected regional DOY phenological profile for {country_part}: {doys}")

    orbit_match = re.search(r'orbit_(\d+)', norm_track)
    orbit_num = int(orbit_match.group(1)) if orbit_match else None

    target_geom = None
    allowed_tiles = None
    try:
        import s2_extract_creodias as _ext
        c_up = country_part.upper()
        if c_up in _ext.COUNTRY_MGRS_TILES:
            allowed_tiles = set(t.upper().lstrip('T') for t in _ext.COUNTRY_MGRS_TILES[c_up])
        if orbit_num is not None:
            target_geom = _ext.get_s1_orbit_extent_geometry(c_up, orbit_num, target_epsg=4326)
        else:
            target_geom = _ext.get_country_geometry(c_up, target_epsg=4326)
    except Exception:
        pass

    shared_s2 = BASE_DIR / country_part / "S2"
    track_s2 = BASE_DIR / norm_track / "S2"
    if shared_s2.exists() and any(d.name.endswith("_tif") for d in shared_s2.iterdir() if d.is_dir()):
        s2_base = shared_s2
    elif track_s2.exists():
        s2_base = track_s2
    else:
        s2_base = shared_s2

    run_time_series_for_dir(
        s2_base, doys, max_workers, overwrite, enable_whittaker, whittaker_lambda,
        target_geom_4326=target_geom, allowed_tiles=allowed_tiles,
        start_date=start_date, end_date=end_date, target_year=target_year,
        processed_tiles_cache=processed_tiles_cache,
    )


def run_time_series(
    country: Optional[str] = None,
    track: Optional[str] = None,
    orbit: Optional[int] = None,
    doys: Optional[List[int]] = None,
    max_workers: int = 4,
    overwrite: bool = False,
    enable_whittaker: bool = DEFAULT_ENABLE_WHITTAKER,
    whittaker_lambda: float = DEFAULT_WHITTAKER_LAMBDA,
    start_date: Optional[datetime.date] = None,
    end_date: Optional[datetime.date] = None,
    target_year: Optional[int] = None,
):
    if track:
        run_time_series_for_track(
            track, doys, max_workers, overwrite, enable_whittaker, whittaker_lambda,
            start_date=start_date, end_date=end_date, target_year=target_year
        )
    elif country:
        country_code = country.upper()
        if doys is None or doys == DEFAULT_DOYS:
            doys = get_regional_doys(country_code)
            logging.info(f"Auto-selected regional DOY phenological profile for {country_code}: {doys}")

        if orbit is not None:
            run_time_series_for_track(
                f"{country_code}/orbit_{orbit}", doys, max_workers, overwrite, enable_whittaker, whittaker_lambda,
                start_date=start_date, end_date=end_date, target_year=target_year
            )
            return

        country_dir = BASE_DIR / country_code
        if country_dir.exists():
            orbits = sorted(int(re.search(r'orbit_(\d+)', d.name).group(1)) for d in country_dir.glob("orbit_*") if re.search(r'orbit_(\d+)', d.name))
            if not orbits:
                orbits = COUNTRY_ORBITS.get(country_code, [])
        else:
            orbits = COUNTRY_ORBITS.get(country_code, [])

        if orbits:
            logging.info(f"Generating synthetic time-series for country {country_code} across orbits {orbits} (deduplicating shared tiles)...")
            processed_tiles_cache: set = set()
            for o in orbits:
                run_time_series_for_track(
                    f"{country_code}/orbit_{o}", doys, max_workers, overwrite, enable_whittaker, whittaker_lambda,
                    start_date=start_date, end_date=end_date, target_year=target_year,
                    processed_tiles_cache=processed_tiles_cache,
                )
        else:
            shared_s2 = BASE_DIR / country_code / "S2"
            run_time_series_for_dir(
                shared_s2, doys, max_workers, overwrite, enable_whittaker, whittaker_lambda,
                start_date=start_date, end_date=end_date, target_year=target_year
            )


def main():
    parser = argparse.ArgumentParser(description="Generate Sentinel-2 synthetic multi-temporal time series for country/track.")
    parser.add_argument('-c', '--country', default=None, help="Country code, e.g. PL, NL, FR, PT")
    parser.add_argument('-t', '--track', default=None, help="Track/Orbit relative path, e.g. NL/orbit_88")
    parser.add_argument('-o', '--orbit', type=int, default=None, help="Specify single orbit")
    parser.add_argument('--doys', nargs='+', type=int, default=None, help="DOY targets (default: auto-detected regional profile)")
    parser.add_argument('--threads', type=int, default=4, help="Worker threads (default: 4)")
    parser.add_argument('--overwrite', action='store_true', help="Force re-generation of existing synthetic series")
    parser.add_argument('-s', '--start_date', default=None, help="Optional filter start date (YYYY-MM-DD)")
    parser.add_argument('-e', '--end_date', default=None, help="Optional filter end date (YYYY-MM-DD)")
    parser.add_argument('--year', type=int, default=None, help="Target harvest year (e.g. 2026)")
    parser.add_argument('--enable_whittaker', dest='whittaker', action='store_true', help=f"Enable Whittaker smoothing (default: {DEFAULT_ENABLE_WHITTAKER})")
    parser.add_argument('--no_whittaker', dest='whittaker', action='store_false', help="Disable Whittaker smoothing")
    parser.set_defaults(whittaker=DEFAULT_ENABLE_WHITTAKER)
    parser.add_argument('--whittaker_lambda', type=float, default=DEFAULT_WHITTAKER_LAMBDA, help=f"Smoothing penalty lambda for Whittaker (default: {DEFAULT_WHITTAKER_LAMBDA})")

    args = parser.parse_args()
    s_dt = datetime.datetime.strptime(args.start_date, "%Y-%m-%d").date() if args.start_date else None
    e_dt = datetime.datetime.strptime(args.end_date, "%Y-%m-%d").date() if args.end_date else None

    run_time_series(
        country=args.country,
        track=args.track,
        orbit=args.orbit,
        doys=args.doys,
        max_workers=args.threads,
        overwrite=args.overwrite,
        enable_whittaker=args.whittaker,
        whittaker_lambda=args.whittaker_lambda,
        start_date=s_dt,
        end_date=e_dt,
        target_year=args.year,
    )


if __name__ == '__main__':
    main()
