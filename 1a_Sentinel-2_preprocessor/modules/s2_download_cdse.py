#!/usr/bin/env python
"""
1b_download_cdse_s2.py - Download and Convert Sentinel-2 L2A via CDSE OData API
with automatic detection of Sentinel-1 orbits for a given country.

Usage examples:
  # Automatically detect all S1 orbits in workingDir/<country> (or greedy orbits) and process sequentially:
  python 1b_download_cdse_s2.py -s 2024-10-15 -e 2025-09-15 -c NL
  python 1b_download_cdse_s2.py -s 2024-10-15 -e 2025-09-15 -c PL

  # Process single orbit override:
  python 1b_download_cdse_s2.py -s 2024-10-15 -e 2025-09-15 -c NL -o 88
"""

import argparse
import datetime
import glob
import json
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from zipfile import ZipFile, BadZipfile

import numpy as np
import requests
from osgeo import gdal, ogr, osr

# ================= CONFIGURATION =================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BASE_DIR = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))
AUX_DIR = Path(os.environ.get("AIML_AUX_DIR", str(_PROJECT_ROOT / "auxiliary_files")))
SHAPEFILES_DIR = AUX_DIR / "shapefiles_nuts"

CDSE_USERNAME = os.environ.get("CDSE_USERNAME", "")
CDSE_PASSWORD = os.environ.get("CDSE_PASSWORD", "")

# Auto-load from JSON configuration files
try:
    _root_dir = Path(__file__).resolve().parent.parent
    _cfg_paths = [
        _root_dir / "config_s2.json",
        _root_dir / "config_cdse.json",
        _root_dir / "config.json",
        Path(__file__).resolve().parent / "config_s2.json"
    ]
    for _cp in _cfg_paths:
        if _cp.exists():
            with open(_cp, 'r', encoding='utf-8') as _f:
                _data = json.load(_f)
                if not CDSE_USERNAME:
                    CDSE_USERNAME = _data.get("cdse", {}).get("username") or _data.get("username", "")
                if not CDSE_PASSWORD:
                    CDSE_PASSWORD = _data.get("cdse", {}).get("password") or _data.get("password", "")
                if "paths" in _data:
                    if "AIML_WORKING_DIR" not in os.environ and "working_dir" in _data["paths"]:
                        BASE_DIR = Path(_data["paths"]["working_dir"])
                    if "AIML_AUX_DIR" not in os.environ and "aux_dir" in _data["paths"]:
                        AUX_DIR = Path(_data["paths"]["aux_dir"])
                        SHAPEFILES_DIR = AUX_DIR / "shapefiles_nuts"
except Exception:
    pass

S2_BANDS_20M = ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12', 'SCL']
_RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}

COUNTRY_ORBITS = {
    'AL': [80, 153],  # DESCENDING (100.0%) - 2 orbits
    'AT': [22, 95, 124, 168],  # DESCENDING (100.0%) - 4 orbits
    'BE': [37, 110],  # DESCENDING (100.0%) - 2 orbits
    'BG': [7, 36, 80, 109],  # DESCENDING (100.0%) - 4 orbits
    'CH': [15, 88],  # ASCENDING (100.0%) - 2 orbits
    'CY': [94, 167],  # DESCENDING (100.0%) - 2 orbits
    'CZ': [22, 95, 124],  # DESCENDING (100.0%) - 3 orbits
    'DE': [66, 95, 139, 168],  # DESCENDING (100.0%) - 4 orbits
    'DK': [139, 168],  # DESCENDING (100.0%) - 2 orbits
    'EE': [51, 80],  # DESCENDING (100.0%) - 2 orbits
    'EL': [7, 36, 80, 109],  # DESCENDING (99.91%) - 4 orbits
    'ES': [1, 30, 59, 74, 103, 132, 147],  # ASCENDING (100.0%) - 7 orbits (Mainland + Balearics)
    'FI': [7, 95, 124, 153],  # DESCENDING (100.0%) - 4 orbits
    'FR': [30, 59, 88, 103, 132, 161],  # ASCENDING (100.0%) - 6 orbits
    'GR': [7, 36, 80, 109],  # DESCENDING (99.91%) - 4 orbits
    'HR': [22, 51, 124],  # DESCENDING (100.0%) - 3 orbits
    'HU': [51, 124, 153],  # DESCENDING (100.0%) - 3 orbits
    'IE': [1, 74],  # ASCENDING (100.0%) - 2 orbits
    'IS': [9, 16, 111, 118, 155],  # DESCENDING+ASCENDING (100.0%) - 5 orbits
    'IT': [15, 44, 88, 117, 146],  # ASCENDING (100.0%) - 5 orbits
    'LI': [66],  # DESCENDING (100.0%) - 1 orbits
    'LT': [58, 131],  # ASCENDING (99.95%) - 2 orbits
    'LU': [37],  # DESCENDING (100.0%) - 1 orbits
    'LV': [7, 51, 80],  # DESCENDING (100.0%) - 3 orbits
    'ME': [153],  # DESCENDING (100.0%) - 1 orbits
    'MK': [80],  # DESCENDING (100.0%) - 1 orbits
    'MT': [124],  # DESCENDING (100.0%) - 1 orbits
    'NL': [37, 110],  # DESCENDING (100.0%) - 2 orbits
    'NO': [8, 37, 66, 124, 153, 168],  # DESCENDING (100.0%) - 6 orbits (Mainland Norway)
    'PL': [29, 73, 102, 131, 175],  # ASCENDING (100.0%) - 5 orbits
    'PT': [52, 125],  # DESCENDING (100.0%) - 2 orbits
    'RO': [29, 58, 102, 131],  # ASCENDING (100.0%) - 4 orbits
    'RS': [102, 175],  # ASCENDING (100.0%) - 2 orbits
    'SE': [22, 66, 168],  # DESCENDING (100.0%) - 3 orbits
    'SI': [22, 124],  # DESCENDING (100.0%) - 2 orbits
    'SK': [51, 124, 153],  # DESCENDING (100.0%) - 3 orbits
    'TR': [21, 36, 50, 65, 94, 123, 138, 152, 167],  # DESCENDING (99.96%) - 9 orbits
    'UK': [23, 52, 81, 154],  # DESCENDING (100.0%) - 4 orbits
}

COUNTRY_MGRS_TILES = {
    'NL': [
        '31UES', '31UET', '31UEU',
        '31UFS', '31UFT', '31UFU', '31UFV',
        '31UGS', '31UGT', '31UGU', '31UGV'
    ],
    'PT': [
        '29SMA', '29SMB', '29SMC', '29SMD',
        '29SNA', '29SNB', '29SNC', '29SND',
        '29SPA', '29SPB', '29SPC', '29SPD',
        '29TME', '29TNE', '29TNF', '29TNG',
        '29TPE', '29TPF', '29TPG', '29TQF', '29TQG'
    ],
    'PL': [
        '33UVA', '33UVS', '33UVT', '33UVU', '33UVV',
        '33UWA', '33UWR', '33UWS', '33UWT', '33UWU', '33UWV',
        '33UXA', '33UXR', '33UXS', '33UXT', '33UXU', '33UXV',
        '33UYQ', '33UYR', '33UYS', '33UYT', '33UYU', '33UYV',
        '34UCA', '34UCB', '34UCC', '34UCD', '34UCE', '34UCF', '34UCV',
        '34UDA', '34UDB', '34UDC', '34UDD', '34UDE', '34UDF', '34UDV',
        '34UEA', '34UEB', '34UEC', '34UED', '34UEE', '34UEF', '34UEV',
        '34UFA', '34UFB', '34UFC', '34UFD', '34UFE', '34UFF', '34UFV',
        '34UGA', '34UGB'
    ],
    'IE': [
        '29ULT', '29UMA', '29UMS', '29UMT', '29UMU', '29UMV',
        '29UNA', '29UNB', '29UNT', '29UNU', '29UNV',
        '29UPA', '29UPB', '29UPT', '29UPU', '29UPV', '29UQU'
    ],
    'AT': [
        '32TNS', '32TNT', '32TPS', '32TPT', '32TQS', '32TQT', '32UQU',
        '33TUM', '33TUN', '33TVM', '33TVN', '33TWM', '33TWN', '33TXN',
        '33UUP', '33UVP', '33UVQ', '33UWP', '33UWQ', '33UXP', '33UXQ'
    ],
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

_cached_token = None
_token_fetch_time = 0
_token_lock = threading.Lock()


def _compute_retry_delay(resp, default_delay: float) -> float:
    """Returns Retry-After delay capped at 60s when numeric, otherwise default_delay."""
    retry_after = resp.headers.get("Retry-After") if resp is not None and hasattr(resp, "headers") else None
    if retry_after is not None:
        try:
            return max(0.0, min(60.0, float(str(retry_after).strip())))
        except (ValueError, TypeError):
            pass
    return float(default_delay)


class CDSETokenManager:
    @staticmethod
    def get_token(username: str, password: str) -> str:
        global _cached_token, _token_fetch_time
        with _token_lock:
            now = time.time()
            if _cached_token and (now - _token_fetch_time) < 480:
                return _cached_token

            token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
            data = {
                'client_id': 'cdse-public',
                'grant_type': 'password',
                'username': username,
                'password': password
            }
            headers = {'Content-Type': 'application/x-www-form-urlencoded'}
            max_attempts = 4
            retry_delays = (2, 5, 10)
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = requests.post(token_url, data=data, headers=headers, timeout=30)
                    status_code = getattr(resp, "status_code", None)
                    if isinstance(status_code, int) and status_code in _RETRYABLE_HTTP_STATUS:
                        raise requests.exceptions.HTTPError(
                            f"HTTP {status_code} from CDSE token endpoint", response=resp
                        )
                    resp.raise_for_status()
                    token = resp.json()['access_token']
                    _cached_token = token
                    _token_fetch_time = time.time()
                    return _cached_token
                except requests.exceptions.HTTPError as e:
                    err_status = getattr(e.response, "status_code", None)
                    if err_status not in _RETRYABLE_HTTP_STATUS or attempt == max_attempts:
                        raise
                    delay = _compute_retry_delay(e.response, retry_delays[attempt - 1])
                    logging.warning(
                        f"CDSE token request returned HTTP {err_status} (attempt {attempt}/{max_attempts}); retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, ValueError) as e:
                    if attempt == max_attempts:
                        raise
                    delay = retry_delays[attempt - 1]
                    logging.warning(
                        f"CDSE token request failed ({e}) (attempt {attempt}/{max_attempts}); retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)


def load_shapefile_geometry_ogr(shp_path: Path, target_epsg: int = 4326, country_code: Optional[str] = None) -> Optional[ogr.Geometry]:
    import s2_extract_creodias as _ext
    return _ext.load_shapefile_geometry_ogr(shp_path, target_epsg=target_epsg, country_code=country_code)


def get_country_geometry(country_code: str, target_epsg: int = 4326) -> Optional[ogr.Geometry]:
    import s2_extract_creodias as _ext
    return _ext.get_country_geometry(country_code, target_epsg=target_epsg)


def discover_s1_orbits(country_code: str) -> List[int]:
    country_code = country_code.upper()
    country_dir = BASE_DIR / country_code
    orbits = set()

    if country_dir.exists():
        for o_dir in country_dir.glob("orbit_*"):
            match = re.search(r'orbit_(\d+)', o_dir.name)
            if match:
                orbits.add(int(match.group(1)))

    if orbits:
        logging.info(f"Automatically detected {len(orbits)} Sentinel-1 orbit(s) in workingDir for {country_code}: {sorted(orbits)}")
        return sorted(orbits)

    cand = COUNTRY_ORBITS.get(country_code, [])
    logging.info(f"Using candidate greedy orbits for {country_code}: {cand}")
    return cand


def get_s1_orbit_extent_geometry(country_code: str, orbit_num: int, target_epsg: int = 4326) -> Optional[ogr.Geometry]:
    import s2_extract_creodias as _ext
    return _ext.get_s1_orbit_extent_geometry(country_code, orbit_num, target_epsg=target_epsg)


class Sentinel2FinderCDSE:
    def __init__(self, username: str, password: str):
        self.username = username
        self.password = password

    def search_by_geometry(
        self,
        geom: ogr.Geometry,
        start_date: datetime.date,
        end_date: datetime.date,
        cloud_cover: float = 80.0
    ) -> List[Dict]:
        start_str = start_date.strftime("%Y-%m-%dT00:00:00.000Z")
        end_str = end_date.strftime("%Y-%m-%dT23:59:59.999Z")
        env = geom.GetEnvelope()  # minX, maxX, minY, maxY
        wkt_poly = f"POLYGON(({env[0]} {env[2]}, {env[1]} {env[2]}, {env[1]} {env[3]}, {env[0]} {env[3]}, {env[0]} {env[2]}))"

        next_url = (
            f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?"
            f"$filter=Collection/Name eq 'SENTINEL-2' and "
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq 'S2MSI2A') and "
            f"ContentDate/Start ge {start_str} and ContentDate/Start le {end_str} and "
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' and att/OData.CSC.DoubleAttribute/Value le {cloud_cover}) and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt_poly}')&$top=1000&$orderby=ContentDate/Start asc"
        )

        products = []
        max_retries = 5
        page_num = 0
        while next_url:
            page_num += 1
            data = None
            last_err = None
            for attempt in range(1, max_retries + 1):
                try:
                    resp = requests.get(next_url, timeout=(20, 120))
                    status_code = getattr(resp, "status_code", None)
                    if isinstance(status_code, int) and status_code in _RETRYABLE_HTTP_STATUS:
                        last_err = requests.exceptions.HTTPError(
                            f"HTTP {status_code}", response=resp
                        )
                        if attempt < max_retries:
                            delay = _compute_retry_delay(resp, min(60, 5 * (2 ** (attempt - 1))))
                            logging.warning(
                                f"CDSE catalog page {page_num} returned HTTP {status_code} "
                                f"(attempt {attempt}/{max_retries}); retrying in {delay:.1f}s..."
                            )
                            time.sleep(delay)
                            continue
                        break

                    resp.raise_for_status()
                    data = resp.json()
                    last_err = None
                    break
                except requests.exceptions.HTTPError as e:
                    err_status = getattr(e.response, "status_code", None)
                    if err_status in _RETRYABLE_HTTP_STATUS:
                        last_err = e
                        if attempt < max_retries:
                            delay = _compute_retry_delay(e.response, min(60, 5 * (2 ** (attempt - 1))))
                            logging.warning(
                                f"CDSE catalog page {page_num} returned HTTP {err_status} "
                                f"(attempt {attempt}/{max_retries}); retrying in {delay:.1f}s..."
                            )
                            time.sleep(delay)
                            continue
                        break
                    logging.error(f"Non-retryable HTTP error querying CDSE catalog on page {page_num}: {e}")
                    raise RuntimeError(f"CDSE OData catalog query failed on page {page_num}: {e}") from e
                except (
                    requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    ValueError,
                ) as e:
                    last_err = e
                    if attempt < max_retries:
                        delay = min(60, 5 * (2 ** (attempt - 1)))
                        logging.warning(
                            f"CDSE catalog page {page_num} error ({e}) "
                            f"(attempt {attempt}/{max_retries}); retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)

            if data is None:
                msg = f"CDSE OData catalog query failed on page {page_num} after {max_retries} attempts: {last_err}"
                logging.error(msg)
                raise RuntimeError(msg)

            items = data.get('value', [])
            for item in items:
                name = item['Name']
                tile_match = re.search(r'_T([0-9]{2}[A-Z]{3})_', name)
                tile_name = tile_match.group(1) if tile_match else "UNKNOWN"

                if geom is not None and not geom.IsEmpty():
                    fp = item.get('GeoFootprint')
                    if fp:
                        try:
                            fp_dict = fp.get('geometry', fp) if isinstance(fp, dict) else fp
                            fp_geom = ogr.CreateGeometryFromJson(json.dumps(fp_dict) if isinstance(fp_dict, dict) else str(fp_dict))
                            if fp_geom is not None and not fp_geom.Intersects(geom):
                                continue
                        except Exception:
                            pass

                products.append({
                    'id': item['Id'],
                    'title': name,
                    'size': item.get('ContentLength', 0),
                    'tile': tile_name,
                    'start_date': item.get('ContentDate', {}).get('Start', ''),
                    'download_url': f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({item['Id']})/$value"
                })
            logging.info(
                f"  [CDSE CATALOG] Page {page_num}: +{len(items)} raw scenes ({len(products)} intersecting extent so far)"
            )
            next_url = data.get('@odata.nextLink')
        return products


def download_single_product(product: Dict, output_dir: Path, username: str, password: str) -> Optional[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{product['title']}.zip"

    if zip_path.exists() and zip_path.stat().st_size >= product['size'] * 0.95 and product['size'] > 0:
        return zip_path

    max_retries = 3
    retry_delays = (3, 8)

    for attempt in range(1, max_retries + 1):
        try:
            token = CDSETokenManager.get_token(username, password)
            headers = {'Authorization': f'Bearer {token}'}
            download_url = product['download_url']

            # Step 1: Request with allow_redirects=False to catch the redirect and preserve Authorization header
            resp = requests.get(download_url, headers=headers, allow_redirects=False, timeout=(20, 45))

            if resp.status_code == 401:
                with _token_lock:
                    global _cached_token, _token_fetch_time
                    _cached_token = None
                    _token_fetch_time = 0
                token = CDSETokenManager.get_token(username, password)
                headers = {'Authorization': f'Bearer {token}'}
                resp = requests.get(download_url, headers=headers, allow_redirects=False, timeout=(20, 45))

            if resp.status_code in [301, 302, 303, 307, 308]:
                redirect_url = resp.headers.get("Location")
                if redirect_url:
                    resp = requests.get(redirect_url, headers=headers, stream=True, timeout=(20, 120))

            status_code = getattr(resp, "status_code", None)
            if isinstance(status_code, int) and status_code in _RETRYABLE_HTTP_STATUS:
                raise requests.exceptions.HTTPError(
                    f"HTTP {status_code} downloading {product['title']}", response=resp
                )

            resp.raise_for_status()

            total_size = int(resp.headers.get('content-length', product.get('size', 0)))
            downloaded = 0
            chunk_size = 1024 * 1024  # 1MB chunk

            with open(str(zip_path), 'wb') as f:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            pct = (downloaded / total_size) * 100
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total_size / (1024 * 1024)
                            sys.stdout.write(f"\r    Downloading: {mb_done:.1f}/{mb_tot:.1f} MB ({pct:.1f}%)    ")
                            sys.stdout.flush()
            print("")
            return zip_path
        except requests.exceptions.HTTPError as e:
            print("")
            if zip_path.exists():
                try: zip_path.unlink()
                except: pass
            err_status = getattr(e.response, "status_code", None)
            if err_status in _RETRYABLE_HTTP_STATUS and attempt < max_retries:
                delay = _compute_retry_delay(e.response, retry_delays[attempt - 1])
                logging.warning(
                    f"Download HTTP {err_status} for {product['title']} (attempt {attempt}/{max_retries}); retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                continue
            logging.error(f"Download failed for {product['title']}: {e}")
            return None
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            print("")
            if zip_path.exists():
                try: zip_path.unlink()
                except: pass
            if attempt < max_retries:
                delay = retry_delays[attempt - 1]
                logging.warning(
                    f"Download error for {product['title']} ({e}) (attempt {attempt}/{max_retries}); retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                continue
            logging.error(f"Download failed for {product['title']} after {max_retries} attempts: {e}")
            return None
        except Exception as e:
            print("")
            logging.error(f"Download failed for {product['title']}: {e}")
            if zip_path.exists():
                try: zip_path.unlink()
                except: pass
            return None
    return None


def detect_boa_add_offset(safe_dir: Path) -> int:
    """
    Detects ESA Processing Baseline 04.00+ / 05.xx BOA_ADD_OFFSET (typically -1000 DN).
    Since Jan 25, 2022 (N0400+), ESA adds +1000 DN to all L2A spectral reflectance bands.
    """
    try:
        m = re.search(r'_N(\d{4})_', safe_dir.name)
        if m:
            baseline_num = int(m.group(1))
            return -1000 if baseline_num >= 400 else 0
    except Exception:
        pass
    return 0


def convert_safe_to_geotiff(safe_dir: Path, output_dest_dir: Path) -> bool:
    output_dest_dir.mkdir(parents=True, exist_ok=True)
    g_dir = safe_dir / 'GRANULE'
    if not g_dir.exists():
        return False

    b02_file = None
    for granule in g_dir.iterdir():
        if granule.is_dir():
            r20m_dir = granule / 'IMG_DATA' / 'R20m'
            if r20m_dir.exists():
                b02_candidates = list(r20m_dir.glob("*_B02_20m.jp2"))
                if not b02_candidates:
                    b02_candidates = list(r20m_dir.glob("*_B02*.jp2"))
                if b02_candidates:
                    b02_file = b02_candidates[0]
                    break

    if not b02_file or not b02_file.exists():
        return False

    boa_offset = detect_boa_add_offset(safe_dir)
    stem_name = safe_dir.stem
    b02_str = str(b02_file)
    img_data_dir = b02_file.parent.parent if b02_file.parent.name in ('R20m', 'R10m') else b02_file.parent
    r10m_dir = img_data_dir / 'R10m'
    r20m_dir = img_data_dir / 'R20m'
    success = True
    for band in S2_BANDS_20M:
        band_src = None
        # Prefer native 10m resolution from R10m for B02, B03, B04 when available
        if band in ('B02', 'B03', 'B04') and r10m_dir.exists():
            cands_10m = list(r10m_dir.glob(f"*_{band}_10m.jp2")) + list(r10m_dir.glob(f"*_{band}_10m.tif"))
            if cands_10m:
                band_src = cands_10m[0]

        if band_src is None or not band_src.exists():
            band_src = Path(b02_str.replace('_B02_20m', f'_{band}_20m').replace('_B02_10m', f'_{band}_20m'))
        if not band_src.exists():
            band_src = Path(b02_str.replace('B02', band))
        if not band_src.exists():
            search_dir = r20m_dir if r20m_dir.exists() else b02_file.parent
            candidates = list(search_dir.glob(f"*_{band}_20m.jp2"))
            if not candidates:
                candidates = list(search_dir.glob(f"*{band}*.jp2"))
            if candidates:
                band_src = candidates[0]
            else:
                continue

        band_dst_tif = output_dest_dir / f"{stem_name}_{band}_20m.tif"
        if band_dst_tif.exists() and band_dst_tif.stat().st_size > 1024:
            continue

        try:
            ds = gdal.Open(str(band_src))
            if ds is not None:
                if band != 'SCL' and boa_offset != 0:
                    arr = ds.GetRasterBand(1).ReadAsArray()
                    if arr is not None:
                        corr = np.where(arr > 0, np.clip(arr.astype(np.int32) + boa_offset, 1, 65535), 0).astype(np.uint16)
                        drv = gdal.GetDriverByName('GTiff')
                        out_ds = drv.Create(
                            str(band_dst_tif), ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_UInt16,
                            options=['COMPRESS=LZW', 'TILED=YES', 'BIGTIFF=IF_SAFER', 'NUM_THREADS=ALL_CPUS']
                        )
                        out_ds.SetGeoTransform(ds.GetGeoTransform())
                        out_ds.SetProjection(ds.GetProjection())
                        out_ds.SetMetadataItem("BOA_OFFSET_CORRECTED", "1")
                        out_b = out_ds.GetRasterBand(1)
                        out_b.SetNoDataValue(0)
                        out_b.WriteArray(corr)
                        out_ds = None
                    ds = None
                else:
                    options = gdal.TranslateOptions(creationOptions=['COMPRESS=LZW', 'TILED=YES', 'BIGTIFF=IF_SAFER', 'NUM_THREADS=ALL_CPUS'])
                    out_ds = gdal.Translate(str(band_dst_tif), ds, options=options)
                    if out_ds is not None and band != 'SCL':
                        out_ds.SetMetadataItem("BOA_OFFSET_CORRECTED", "1")
                    out_ds = None  # Explicitly close and flush to disk to avoid Windows handle locks
                    ds = None
                if not (band_dst_tif.exists() and band_dst_tif.stat().st_size > 1024):
                    success = False
            else:
                success = False
        except Exception as e:
            logging.error(f"Failed converting {band_src.name}: {e}")
            if band_dst_tif.exists():
                try: band_dst_tif.unlink()
                except: pass
            success = False
    return success


def _download_and_convert_products(
    prods_to_process: List[Dict],
    dest_s2_dir: Path,
    username: str,
    password: str,
    dl_workers: int,
    target_label: str,
) -> None:
    """Downloads and converts CDSE products in parallel, aborting Stage 1 if failures exceed safety thresholds."""
    total_prods = len(prods_to_process)
    proc_count = 0
    failed_count = 0
    prod_lock = threading.Lock()

    def _worker_process_product(prod: dict):
        nonlocal proc_count, failed_count
        tile_upper = prod['tile'].upper()
        stem_name = prod['title'][:-5] if prod['title'].endswith('.SAFE') else prod['title']
        safe_name = prod['title'] if prod['title'].endswith('.SAFE') else f"{prod['title']}.SAFE"

        dest_prod_tif_dir = dest_s2_dir / f"{tile_upper}_tif" / stem_name
        tile_raw_dir = dest_s2_dir / tile_upper
        tile_raw_dir.mkdir(parents=True, exist_ok=True)
        unzipped_safe = tile_raw_dir / safe_name

        if not unzipped_safe.exists():
            zip_file = download_single_product(prod, tile_raw_dir, username, password)
            if zip_file and zip_file.exists():
                try:
                    with ZipFile(str(zip_file), 'r') as z:
                        z.extractall(str(tile_raw_dir))
                    try: zip_file.unlink()
                    except: pass
                except BadZipfile:
                    try: zip_file.unlink()
                    except: pass

        if unzipped_safe.exists():
            ok = convert_safe_to_geotiff(unzipped_safe, dest_prod_tif_dir)
            if ok:
                try: shutil.rmtree(str(unzipped_safe))
                except: pass
            else:
                logging.error(f"Failed converting SAFE to GeoTIFF: {unzipped_safe.name}")

        check_b02 = dest_prod_tif_dir / f"{stem_name}_B02_20m.tif"
        product_ok = check_b02.exists() and check_b02.stat().st_size > 1024

        with prod_lock:
            proc_count += 1
            if not product_ok:
                failed_count += 1
            if proc_count % 5 == 0 or proc_count == total_prods:
                pct = (proc_count / total_prods) * 100.0
                logging.info(f"  [DOWNLOAD & CONVERSION] {proc_count}/{total_prods} products completed ({pct:.1f}%)")

    with ThreadPoolExecutor(max_workers=dl_workers) as executor:
        list(executor.map(_worker_process_product, prods_to_process))

    if failed_count > 0:
        logging.warning(
            f"CDSE download/conversion finished with {failed_count}/{total_prods} failed products for {target_label}."
        )
        if failed_count == total_prods or (total_prods >= 4 and (failed_count / total_prods) > 0.25):
            msg = (
                f"Too many Sentinel-2 CDSE products failed for {target_label} "
                f"({failed_count}/{total_prods} failed). Aborting Stage 1 to prevent incomplete Stage 2/3 processing."
            )
            logging.error(msg)
            raise RuntimeError(msg)


def process_orbit_cdse_s2(
    country_code: str,
    orbit_num: int,
    start_date: datetime.date,
    end_date: datetime.date,
    username: str = CDSE_USERNAME,
    password: str = CDSE_PASSWORD,
    cloud_cover: float = 80.0,
    max_workers: int = 8,
    target_s2_dir: Optional[Path] = None
):
    country_code = country_code.upper()
    track_name = f"{country_code}/orbit_{orbit_num}"
    logging.info(f"\n========================================================")
    logging.info(f" CDSE S2 DOWNLOAD & CONVERSION FOR TRACK: {track_name} (Workers: {max_workers})")
    logging.info(f"========================================================")

    # Use shared country-level S2 directory as primary target
    if target_s2_dir is not None:
        dest_track_s2 = target_s2_dir
    else:
        shared_s2 = BASE_DIR / country_code / "S2"
        orbit_s2 = BASE_DIR / track_name / "S2"
        dest_track_s2 = orbit_s2 if (orbit_s2.exists() and not shared_s2.exists()) else shared_s2
    dest_track_s2.mkdir(parents=True, exist_ok=True)

    # 1. Parallel conversion of any existing unzipped SAFE folders already on disk
    existing_safes = list(dest_track_s2.glob("*/*.SAFE"))
    if existing_safes:
        total_safes = len(existing_safes)
        logging.info(f"Found {total_safes} existing downloaded SAFE products in {dest_track_s2}. Starting parallel GeoTIFF conversion ({max_workers} threads)...")
        
        converted_count = 0
        lock = threading.Lock()

        def _worker_convert_existing(safe_path: Path):
            nonlocal converted_count
            tile_name = safe_path.parent.name.upper()
            stem_name = safe_path.stem
            dest_prod_tif_dir = dest_track_s2 / f"{tile_name}_tif" / stem_name
            
            all_ready = True
            for band in S2_BANDS_20M:
                check_band = dest_prod_tif_dir / f"{stem_name}_{band}_20m.tif"
                if not (check_band.exists() and check_band.stat().st_size > 1024):
                    all_ready = False
                    break
            
            if not all_ready:
                ok = convert_safe_to_geotiff(safe_path, dest_prod_tif_dir)
                if ok:
                    try: shutil.rmtree(str(safe_path))
                    except: pass
            else:
                try: shutil.rmtree(str(safe_path))
                except: pass

            with lock:
                converted_count += 1
                if converted_count % 10 == 0 or converted_count == total_safes:
                    pct = (converted_count / total_safes) * 100.0
                    logging.info(f"  [CONVERSION PROGRESS] {converted_count}/{total_safes} SAFE products converted ({pct:.1f}%)")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_worker_convert_existing, existing_safes))

        logging.info(f"Completed parallel conversion of existing SAFE folders for {track_name}!")

    # 2. Search CDSE API for any remaining products
    orbit_geom = get_s1_orbit_extent_geometry(country_code, orbit_num)
    if not orbit_geom:
        msg = f"Cannot resolve spatial extent for {track_name}"
        logging.error(msg)
        raise RuntimeError(msg)

    finder = Sentinel2FinderCDSE(username, password)
    products = finder.search_by_geometry(orbit_geom, start_date, end_date, cloud_cover)
    logging.info(f"Discovered {len(products)} Sentinel-2 products on CDSE intersecting {track_name}.")

    if not products:
        msg = (
            f"CDSE catalog returned 0 Sentinel-2 products for {track_name} "
            f"({start_date} to {end_date}, cloud_cover <= {cloud_cover}%). "
            f"Aborting Stage 1 to prevent incomplete Stage 2/3 processing."
        )
        logging.error(msg)
        raise RuntimeError(msg)

    # Filter out products already converted across shared S2 or orbit S2
    target_country_tiles = set(COUNTRY_MGRS_TILES.get(country_code.upper(), []))
    target_products = []
    for prod in products:
        tile_upper = prod['tile'].upper()
        if target_country_tiles and tile_upper not in target_country_tiles:
            continue
        target_products.append(prod)

    filtered_border_count = len(products) - len(target_products)
    if filtered_border_count > 0:
        logging.info(f"Target track MGRS scenes: {len(target_products)} (Filtered {filtered_border_count} scenes outside target country MGRS tiles).")

    prods_to_process = []
    already_converted_count = 0
    for prod in target_products:
        tile_upper = prod['tile'].upper()
        stem_name = prod['title'][:-5] if prod['title'].endswith('.SAFE') else prod['title']
        dest_prod_tif_dir = dest_track_s2 / f"{tile_upper}_tif" / stem_name
        check_b02 = dest_prod_tif_dir / f"{stem_name}_B02_20m.tif"
        if not (check_b02.exists() and check_b02.stat().st_size > 1024):
            # Also check fallback shared directory
            shared_check = BASE_DIR / country_code / "S2" / f"{tile_upper}_tif" / stem_name / f"{stem_name}_B02_20m.tif"
            if not (shared_check.exists() and shared_check.stat().st_size > 1024):
                prods_to_process.append(prod)
            else:
                already_converted_count += 1
        else:
            already_converted_count += 1

    total_prods = len(prods_to_process)
    logging.info(f"Remaining CDSE products to download & convert: {total_prods} (Already converted on disk: {already_converted_count})")

    if total_prods == 0:
        logging.info(f"All Sentinel-2 products for {track_name} are already converted to GeoTIFF!")
        return

    _download_and_convert_products(
        prods_to_process=prods_to_process,
        dest_s2_dir=dest_track_s2,
        username=username,
        password=password,
        dl_workers=min(max_workers, 6),
        target_label=track_name,
    )

    logging.info(f"SUCCESS: CDSE S2 download & conversion completed for track {track_name}!")


def get_country_extent_geometry(country_code: str) -> Optional[ogr.Geometry]:
    """Computes union bounding polygon across all S1 orbit rasters or country shapefile."""
    country_code = country_code.upper()
    country_dir = BASE_DIR / country_code
    polys = []

    if country_dir.exists():
        for orb_dir in country_dir.glob("orbit_*"):
            m = re.search(r'orbit_(\d+)', orb_dir.name)
            if m:
                g = get_s1_orbit_extent_geometry(country_code, int(m.group(1)))
                if g:
                    polys.append(g)

    if polys:
        union_geom = polys[0].Clone()
        for p in polys[1:]:
            union_geom = union_geom.Union(p)
        return union_geom

    return get_country_geometry(country_code)


def process_country_cdse_s2(
    country_code: str,
    start_date: datetime.date,
    end_date: datetime.date,
    username: str = CDSE_USERNAME,
    password: str = CDSE_PASSWORD,
    cloud_cover: float = 80.0,
    max_workers: int = 8
):
    country_code = country_code.upper()
    dest_country_s2 = BASE_DIR / country_code / "S2"
    dest_country_s2.mkdir(parents=True, exist_ok=True)

    logging.info(f"\n========================================================")
    logging.info(f" CDSE SENTINEL-2 DOWNLOAD FOR COUNTRY: {country_code} (Target: {dest_country_s2})")
    logging.info(f" Date range: {start_date} to {end_date} | Cloud cover <= {cloud_cover}% | Workers: {max_workers}")
    logging.info(f"========================================================")

    # 1. Parallel conversion of any existing unzipped SAFE folders already on disk
    existing_safes = list(dest_country_s2.glob("*/*.SAFE"))
    if existing_safes:
        total_safes = len(existing_safes)
        logging.info(f"Found {total_safes} existing downloaded SAFE products in {dest_country_s2}. Starting parallel GeoTIFF conversion ({max_workers} threads)...")

        converted_count = 0
        lock = threading.Lock()

        def _worker_convert_existing(safe_path: Path):
            nonlocal converted_count
            tile_name = safe_path.parent.name.upper()
            stem_name = safe_path.stem
            dest_prod_tif_dir = dest_country_s2 / f"{tile_name}_tif" / stem_name

            all_ready = True
            for band in S2_BANDS_20M:
                check_band = dest_prod_tif_dir / f"{stem_name}_{band}_20m.tif"
                if not (check_band.exists() and check_band.stat().st_size > 1024):
                    all_ready = False
                    break

            if not all_ready:
                ok = convert_safe_to_geotiff(safe_path, dest_prod_tif_dir)
                if ok:
                    try: shutil.rmtree(str(safe_path))
                    except: pass
            else:
                try: shutil.rmtree(str(safe_path))
                except: pass

            with lock:
                converted_count += 1
                if converted_count % 10 == 0 or converted_count == total_safes:
                    pct = (converted_count / total_safes) * 100.0
                    logging.info(f"  [CONVERSION PROGRESS] {converted_count}/{total_safes} SAFE products converted ({pct:.1f}%)")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_worker_convert_existing, existing_safes))

    # 2. Search CDSE API for country products
    country_geom = get_country_extent_geometry(country_code)
    if not country_geom:
        msg = f"Cannot get bounding geometry for country {country_code}"
        logging.error(msg)
        raise RuntimeError(msg)

    finder = Sentinel2FinderCDSE(username, password)
    logging.info(f"Searching Sentinel-2 products for {country_code} in CDSE catalog...")
    products = finder.search_by_geometry(country_geom, start_date, end_date, cloud_cover=cloud_cover)
    logging.info(f"Found {len(products)} Sentinel-2 scenes for country {country_code}.")

    if not products:
        msg = (
            f"CDSE catalog returned 0 Sentinel-2 products for {country_code} "
            f"({start_date} to {end_date}, cloud_cover <= {cloud_cover}%). "
            f"Aborting Stage 1 to prevent incomplete Stage 2/3 processing."
        )
        logging.error(msg)
        raise RuntimeError(msg)

    # Filter scenes to target country MGRS tiles if defined, and check existing converted GeoTIFFs
    target_tiles = set(COUNTRY_MGRS_TILES.get(country_code.upper(), []))
    target_products = []
    for prod in products:
        tile_upper = prod['tile'].upper()
        if target_tiles and tile_upper not in target_tiles:
            continue
        target_products.append(prod)

    filtered_border_count = len(products) - len(target_products)
    if filtered_border_count > 0:
        logging.info(f"Target country MGRS scenes: {len(target_products)} (Filtered {filtered_border_count} scenes outside target country MGRS tiles).")

    tasks = []
    already_converted_count = 0
    for prod in target_products:
        tile_upper = prod['tile'].upper()
        stem_name = prod['title'][:-5] if prod['title'].endswith('.SAFE') else prod['title']
        dest_prod_tif_dir = dest_country_s2 / f"{tile_upper}_tif" / stem_name
        check_b02 = dest_prod_tif_dir / f"{stem_name}_B02_20m.tif"
        if not (check_b02.exists() and check_b02.stat().st_size > 1024):
            tasks.append(prod)
        else:
            already_converted_count += 1

    total_prods = len(tasks)
    logging.info(f"Remaining scenes to download & convert for {country_code}: {total_prods} (Already converted on disk: {already_converted_count})")

    if total_prods == 0:
        logging.info(f"All Sentinel-2 products for country {country_code} are already converted!")
        return

    _download_and_convert_products(
        prods_to_process=tasks,
        dest_s2_dir=dest_country_s2,
        username=username,
        password=password,
        dl_workers=min(max_workers, 8),
        target_label=country_code,
    )

    logging.info(f"SUCCESS: CDSE S2 download & conversion completed for country {country_code}!\n")


def main():
    parser = argparse.ArgumentParser(description="Download and convert Sentinel-2 L2A from CDSE.")
    parser.add_argument('-s', '--start_date', required=True, help="Start date (YYYY-MM-DD), e.g. 2024-10-15")
    parser.add_argument('-e', '--end_date', required=True, help="End date (YYYY-MM-DD), e.g. 2025-09-15")
    parser.add_argument('-c', '--country', required=True, help="Country code, e.g. PL, NL, FR, PT, AT")
    parser.add_argument('-o', '--orbit', type=int, default=None, help="Optional single orbit override")
    parser.add_argument('--cloud_cover', type=float, default=80.0, help="Maximum cloud cover (default: 80)")
    parser.add_argument('--threads', type=int, default=8, help="Worker threads (default: 8)")
    parser.add_argument('--username', default=CDSE_USERNAME, help="CDSE Username")
    parser.add_argument('--password', default=CDSE_PASSWORD, help="CDSE Password")

    args = parser.parse_args()

    start_dt = datetime.datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_dt = datetime.datetime.strptime(args.end_date, "%Y-%m-%d").date()

    if args.orbit:
        process_orbit_cdse_s2(
            country_code=args.country,
            orbit_num=args.orbit,
            start_date=start_dt,
            end_date=end_dt,
            username=args.username,
            password=args.password,
            cloud_cover=args.cloud_cover,
            max_workers=args.threads
        )
    else:
        process_country_cdse_s2(
            country_code=args.country,
            start_date=start_dt,
            end_date=end_dt,
            username=args.username,
            password=args.password,
            cloud_cover=args.cloud_cover,
            max_workers=args.threads
        )


if __name__ == '__main__':
    main()
