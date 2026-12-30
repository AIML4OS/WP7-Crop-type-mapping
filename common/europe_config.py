"""
Canonical European configuration, orbit registry, regional phenology profiles,
overseas-territory filtering, and exact WGS84 ellipsoidal / equal-area pixel area helpers.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical fallback dictionary synchronized identically with
# auxiliary_files/country_optimal_greedy_orbits_clean.json.
_FALLBACK_COUNTRY_ORBITS: Dict[str, List[int]] = {
    "AL": [153],
    "AT": [22, 95, 124, 168],
    "BE": [37, 110],
    "BG": [7, 36, 80, 109],
    "CH": [15, 88],
    "CY": [94, 167],
    "CZ": [22, 95, 124],
    "DE": [66, 95, 139, 168],
    "DK": [139, 168],
    "EE": [51, 80],
    "EL": [7, 36, 80, 109],
    "ES": [1, 30, 74, 103, 132, 147],
    "FI": [7, 95, 124, 153],
    "FR": [30, 59, 88, 103, 132, 161],
    "GR": [7, 36, 80, 109],
    "HR": [22, 51, 124],
    "HU": [51, 124, 153],
    "IE": [1, 74],
    "IS": [53, 82, 111],
    "IT": [15, 44, 88, 117, 146],
    "LI": [66],
    "LT": [58, 131],
    "LU": [37],
    "LV": [7, 51, 80],
    "ME": [153],
    "MK": [80],
    "MT": [124],
    "NL": [37, 110],
    "NO": [8, 22, 37, 51, 66, 67, 124],
    "PL": [29, 73, 102, 175],
    "PT": [52, 125],
    "RO": [29, 58, 102, 131],
    "RS": [102, 175],
    "SE": [22, 66, 168],
    "SI": [22, 124],
    "SK": [51, 124, 153],
    "TR": [21, 36, 50, 65, 94, 123, 138, 152, 167],
    "UK": [23, 52, 81, 154],
}

DEFAULT_DOYS: List[int] = [80, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287]

REGIONAL_DOYS: Dict[str, List[int]] = {
    "CONTINENTAL_CENTRAL": [80, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287],
    "TRANSITIONAL_FR": [55, 70, 85, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287],
    "MEDITERRANEAN": [45, 65, 85, 105, 120, 135, 150, 165, 180, 200, 220, 240, 260, 280],
    "NORTHERN": [105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300],
}

_MEDITERRANEAN_COUNTRIES = {"PT", "ES", "IT", "EL", "GR", "CY", "MT", "HR", "AL", "TR", "ME", "MK"}
_NORTHERN_COUNTRIES = {"SE", "FI", "EE", "LT", "LV", "NO", "IS"}


def load_country_orbits(aux_dir: Optional[Path] = None) -> Dict[str, List[int]]:
    """
    Loads the single-source-of-truth European orbit registry from
    auxiliary_files/country_optimal_greedy_orbits_clean.json, falling back to the
    embedded synchronized table when the JSON file is absent.
    """
    orbits_map: Dict[str, List[int]] = {k: list(v) for k, v in _FALLBACK_COUNTRY_ORBITS.items()}
    resolved_aux = (
        Path(aux_dir)
        if aux_dir is not None
        else Path(os.environ.get("AIML_AUX_DIR", str(_REPO_ROOT / "auxiliary_files")))
    )
    json_path = resolved_aux / "country_optimal_greedy_orbits_clean.json"
    if not json_path.exists():
        json_path = _REPO_ROOT / "auxiliary_files" / "country_optimal_greedy_orbits_clean.json"

    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for code, entry in data.items():
                    if isinstance(entry, dict) and "orbits" in entry:
                        orbits_map[str(code).upper()] = [int(o) for o in entry["orbits"]]
                    elif isinstance(entry, list):
                        orbits_map[str(code).upper()] = [int(o) for o in entry]
        except Exception:
            pass
    return orbits_map


COUNTRY_ORBITS: Dict[str, List[int]] = load_country_orbits()


def get_country_orbits(country: str, aux_dir: Optional[Path] = None) -> List[int]:
    """Returns canonical greedy orbits for an uppercase/lowercase country code."""
    c_up = (country or "").strip().upper()
    if aux_dir is not None:
        return list(load_country_orbits(aux_dir).get(c_up, []))
    return list(COUNTRY_ORBITS.get(c_up, []))


def get_regional_doys(country: str) -> List[int]:
    """Returns the optimal agricultural phenological DOY profile for the given country."""
    c = (country or "").strip().upper()
    if c == "FR":
        return list(REGIONAL_DOYS["TRANSITIONAL_FR"])
    if c in _MEDITERRANEAN_COUNTRIES:
        return list(REGIONAL_DOYS["MEDITERRANEAN"])
    if c in _NORTHERN_COUNTRIES:
        return list(REGIONAL_DOYS["NORTHERN"])
    return list(REGIONAL_DOYS["CONTINENTAL_CENTRAL"])


def is_overseas_territory_4326(geom_4326, country_code: Optional[str]) -> bool:
    """
    Returns True when an EPSG:4326 polygon falls outside continental European territory
    (FR DOM-TOM, ES Canaries, PT Azores/Madeira, NO Svalbard/Jan Mayen).
    """
    c_up = (country_code or "").strip().upper()
    if not c_up or geom_4326 is None or geom_4326.IsEmpty():
        return False
    env = geom_4326.GetEnvelope()  # (minX, maxX, minY, maxY) in lon/lat order
    if c_up == "FR" and (env[0] < -10.0 or env[2] < 38.0):
        return True
    if c_up == "ES" and (env[0] < -11.0 or env[2] < 34.0):
        return True
    if c_up == "PT" and (env[0] < -11.0 or env[2] < 36.0):
        return True
    if c_up == "NO" and env[3] > 72.0:
        return True
    return False


def compute_pixel_area_ha_per_row(gt, rows: int, proj_wkt: str) -> np.ndarray:
    """
    Computes exact ground pixel area (in hectares) for each raster row.
      - Equal-area projections (e.g., EPSG:3035 ETRS89-LAEA): exact constant |dx * dy| / 10000.
      - Web Mercator (EPSG:3857): exact WGS84 ellipsoidal scale correction per row:
            dA_ground / (dx * dy) = (1 - e^2) * cos^2(phi) / (1 - e^2 * sin^2(phi))^2
      - Other projected CRS with linear units: falls back to ellipsoidal geodesic area
        via pyproj.Geod if geographic, or constant |dx * dy| / 10000 if projected metric.
    """
    if rows <= 0:
        return np.zeros((0,), dtype=np.float64)

    px_w = abs(float(gt[1]))
    px_h = abs(float(gt[5]))
    nominal_ha = (px_w * px_h) / 10000.0

    is_mercator = False
    is_geographic = False
    epsg_code = None

    if proj_wkt:
        try:
            from pyproj import CRS
            crs = CRS.from_wkt(proj_wkt)
            epsg_code = crs.to_epsg()
            is_geographic = bool(crs.is_geographic)
            proj_name = (crs.coordinate_operation.name if crs.coordinate_operation else "") or ""
            srs_name = crs.name or ""
            if (
                epsg_code in (3857, 900913, 3785)
                or "popular visualisation" in proj_name.lower()
                or "pseudo-mercator" in proj_name.lower()
                or "pseudo-mercator" in srs_name.lower()
                or "web mercator" in srs_name.lower()
            ):
                is_mercator = True
        except Exception:
            wkt_l = proj_wkt.lower()
            if "3857" in wkt_l or "pseudo-mercator" in wkt_l or "popular visualisation" in wkt_l:
                is_mercator = True

    if is_mercator:
        # EPSG:3857 uses spherical y = R_a * ln(tan(pi/4 + phi_lat_spherical/2))
        # with R_a = 6378137.0 m, mapped directly to WGS84 geodetic coordinates.
        # Compute exact WGS84 geodetic latitude phi via pyproj, falling back to spherical inverse.
        y_centers = float(gt[3]) + (np.arange(rows, dtype=np.float64) + 0.5) * float(gt[5])
        try:
            from pyproj import Transformer
            to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
            _, lats_deg = to_ll.transform(np.zeros(rows, dtype=np.float64), y_centers)
            phi = np.deg2rad(np.asarray(lats_deg, dtype=np.float64))
        except Exception:
            r_earth = 6378137.0
            phi = 2.0 * np.arctan(np.exp(y_centers / r_earth)) - (math.pi / 2.0)

        f = 1.0 / 298.257223563
        e2 = 2.0 * f - f * f
        sin_p = np.sin(phi)
        cos_p = np.cos(phi)
        ell_factor = ((1.0 - e2) * (cos_p ** 2)) / ((1.0 - e2 * (sin_p ** 2)) ** 2)
        return (nominal_ha * ell_factor).astype(np.float64)

    if is_geographic:
        # Geographic degrees: compute exact WGS84 ellipsoidal area per row
        try:
            from pyproj import Geod
            geod = Geod(ellps="WGS84")
            y_tops = float(gt[3]) + np.arange(rows, dtype=np.float64) * float(gt[5])
            y_bots = y_tops + float(gt[5])
            areas_ha = np.empty(rows, dtype=np.float64)
            x0 = float(gt[0])
            x1 = x0 + float(gt[1])
            for idx in range(rows):
                area_m2, _ = geod.polygon_area_perimeter(
                    [x0, x1, x1, x0, x0],
                    [y_bots[idx], y_bots[idx], y_tops[idx], y_tops[idx], y_bots[idx]],
                )
                areas_ha[idx] = abs(area_m2) / 10000.0
            return areas_ha
        except Exception:
            pass

    # Equal-area (e.g., EPSG:3035) or conformal projected CRS with metric units
    return np.full(rows, nominal_ha, dtype=np.float64)
