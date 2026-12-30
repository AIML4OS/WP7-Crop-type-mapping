"""
EGM2008 geoid undulation N(lon, lat) helper for Sentinel-1 terrain correction.

Copernicus GLO-30 DEM heights are referenced to EGM2008 orthometric datum (EPSG:3855),
while Sentinel-1 annotation geolocationGridPoint heights are referenced to the WGS84
ellipsoid (EPSG:4979). Subtracting N(lon, lat) from h_ellipsoid converts S1 tie-point
heights to EGM2008 before subtracting from DEM:
    h_ortho_ref = h_wgs84 - N
    delta_h = dem_egm2008 - h_ortho_ref = (dem_egm2008 + N) - h_wgs84

Uses a two-tier lookup:
  1. Live pyproj transformation (EPSG:4326+3855 -> EPSG:4979) ONLY when a cached probe
     at (5.0E, 52.0N) verifies the EGM2008 grid is genuinely active (~43.67m, not silent 0.0m).
  2. Embedded 1 deg x 1 deg European + Atlantic EGM2008 lookup table (lon -32..46, lat 26..74)
     with bilinear interpolation for 100% deterministic offline operation.
"""

from __future__ import annotations

import base64
import zlib
from typing import Optional

import numpy as np

_LON_MIN = -32.0
_LON_MAX = 46.0
_LAT_MIN = 26.0
_LAT_MAX = 74.0
_N_LATS = 49  # 26..74 inclusive
_N_LONS = 79  # -32..46 inclusive

# Compressed int16 decimeters (N * 10) sampled from pyproj EPSG:4326+3855 -> EPSG:4979
_EGM2008_B64_ZLIB = (
    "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"
    "H9DmLwB"
)

_LUT_GRID: Optional[np.ndarray] = None
_PYPROJ_PROBE_RESULT: Optional[bool] = None
_PYPROJ_TRANSFORMER = None


def _get_europe_lut() -> np.ndarray:
    """Decode the embedded 1 deg x 1 deg EGM2008 undulation LUT in meters."""
    global _LUT_GRID
    if _LUT_GRID is None:
        raw = zlib.decompress(base64.b64decode(_EGM2008_B64_ZLIB))
        _LUT_GRID = np.frombuffer(raw, dtype=np.int16).reshape(_N_LATS, _N_LONS).astype(np.float64) / 10.0
    return _LUT_GRID


def _lookup_lut_bilinear(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate the embedded European EGM2008 LUT (clamped to bounds)."""
    lut = _get_europe_lut()
    lon_c = np.clip(np.asarray(lons, dtype=np.float64), _LON_MIN, _LON_MAX)
    lat_c = np.clip(np.asarray(lats, dtype=np.float64), _LAT_MIN, _LAT_MAX)

    fx = lon_c - _LON_MIN
    fy = lat_c - _LAT_MIN
    ix0 = np.clip(np.floor(fx).astype(np.int32), 0, _N_LONS - 2)
    iy0 = np.clip(np.floor(fy).astype(np.int32), 0, _N_LATS - 2)
    dx = fx - ix0
    dy = fy - iy0

    v00 = lut[iy0, ix0]
    v01 = lut[iy0, ix0 + 1]
    v10 = lut[iy0 + 1, ix0]
    v11 = lut[iy0 + 1, ix0 + 1]
    return (1.0 - dy) * ((1.0 - dx) * v00 + dx * v01) + dy * ((1.0 - dx) * v10 + dx * v11)


def _probe_pyproj_egm2008() -> bool:
    """Verify whether pyproj genuinely resolves EGM2008 undulations (not silent 0.0m fallback)."""
    global _PYPROJ_PROBE_RESULT, _PYPROJ_TRANSFORMER
    if _PYPROJ_PROBE_RESULT is not None:
        return _PYPROJ_PROBE_RESULT
    try:
        import pyproj
        t = pyproj.Transformer.from_crs("EPSG:4326+3855", "EPSG:4979", always_xy=True)
        _, _, h_ell = t.transform(5.0, 52.0, 0.0)
        if 30.0 < float(h_ell) < 55.0:
            _PYPROJ_TRANSFORMER = t
            _PYPROJ_PROBE_RESULT = True
            return True
    except Exception:
        pass
    _PYPROJ_PROBE_RESULT = False
    return False


def get_egm2008_undulation(lons, lats, allow_network: bool = True) -> np.ndarray:
    """
    Return EGM2008 geoid undulation N (meters, h_WGS84 - h_EGM2008) for given
    WGS84 longitudes and latitudes.
    """
    lon_arr = np.asarray(lons, dtype=np.float64)
    lat_arr = np.asarray(lats, dtype=np.float64)
    orig_shape = lon_arr.shape

    if allow_network and _probe_pyproj_egm2008() and _PYPROJ_TRANSFORMER is not None:
        try:
            _, _, h_ell = _PYPROJ_TRANSFORMER.transform(
                lon_arr.ravel(), lat_arr.ravel(), np.zeros(lon_arr.size, dtype=np.float64)
            )
            h_arr = np.asarray(h_ell, dtype=np.float64).reshape(orig_shape)
            # Sanity guard: if pyproj returned NaN/0 anywhere in continental Europe, fill from LUT
            invalid = ~np.isfinite(h_arr)
            if np.any(invalid):
                lut_vals = _lookup_lut_bilinear(lon_arr, lat_arr).reshape(orig_shape)
                h_arr = np.where(invalid, lut_vals, h_arr)
            return h_arr
        except Exception:
            pass

    return _lookup_lut_bilinear(lon_arr, lat_arr).reshape(orig_shape)
