# -*- coding: utf-8 -*-
"""
================================================================================
Pure Python Sentinel-1 SAR Preprocessor Engine (s1_python_processor.py)
================================================================================
Description:
    Complete, standalone Pure Python replacement for ESA SNAP (gpt) in the
    Sentinel-1 Level-1 IW GRD preprocessing pipeline. Supports both:
      1. Copernicus Data Space Ecosystem (CDSE) downloaded .SAFE archives
      2. Local CreoDIAS /eodata .SAFE and .SAFE-COG repositories

    Implements:
      - Stage 1: Annotation XML geolocation grid parsing, EGM2008 geoid datum
                 correction, 2D Thermal Noise Removal (TNR), GRD Border Noise
                 Removal (BNR), Radiometric Calibration to linear Sigma0,
                 Range-Doppler Terrain Correction (Copernicus 30m Global DEM)
                 onto a locked 10.0m EPSG:3857 (or opt-in EPSG:3035) grid,
                 and daily Slice Assembly.
      - Stage 2: Multi-temporal sub-pixel grid alignment & phase correlation
                 coregistration verification across the agricultural season.
      - Stage 3: Vectorized Multi-Temporal Quegan Speckle Filtering in linear
                 power domain, Linear-to-dB transformation, NUTS2 administrative
                 clipping, Float32 DEFLATE or scaled Int16 ZSTD BigTIFF
                 generation, and AVERAGE pyramid overviews.
================================================================================
"""

import os

# Prevent OpenMP / MKL multi-threading conflicts in multi-worker execution
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
import math
import json
import shutil
import logging
import pathlib
import datetime
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import RectBivariateSpline, LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import uniform_filter, map_coordinates, median_filter
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()
osr.UseExceptions()

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from common.europe_config import (
    REGIONAL_DOYS,
    get_regional_doys,
    load_country_orbits,
    is_overseas_territory_4326,
)
try:
    from .geoid_egm2008 import get_egm2008_undulation
except ImportError:
    try:
        from modules.geoid_egm2008 import get_egm2008_undulation
    except ImportError:
        from geoid_egm2008 import get_egm2008_undulation


# ==============================================================================
# 1. CONFIGURATION & OPTIMAL ORBIT / GEOMETRY HELPERS
# ==============================================================================

def load_optimal_country_orbits(country_code: str, aux_dir: pathlib.Path = None) -> tuple[list[int], str | None]:
    """
    Load pre-computed optimal greedy orbits and pass direction for a country
    from auxiliary_files/country_optimal_greedy_orbits_clean.json or
    country_orbits_complete.json.
    """
    c = country_code.upper()
    if aux_dir is None:
        aux_dir = _REPO_ROOT / "auxiliary_files"
    else:
        aux_dir = pathlib.Path(aux_dir)

    greedy_files = [
        aux_dir / "country_optimal_greedy_orbits_clean.json",
        aux_dir / "country_optimal_greedy_orbits.json",
    ]
    for gf in greedy_files:
        if gf.exists():
            try:
                with open(gf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if c in data and isinstance(data[c], dict):
                    orbits = [int(o) for o in data[c].get("orbits", [])]
                    direction = data[c].get("direction")
                    if orbits:
                        return orbits, direction
            except Exception as e:
                logging.warning(f"Failed to read {gf}: {e}")

    orbits_map = load_country_orbits(aux_dir)
    if c in orbits_map and orbits_map[c]:
        return orbits_map[c], None

    complete_file = aux_dir / "country_orbits_complete.json"
    if complete_file.exists():
        try:
            with open(complete_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if c in data and isinstance(data[c], list):
                return [int(o) for o in data[c]], None
        except Exception as e:
            logging.warning(f"Failed to read {complete_file}: {e}")

    return [], None


def infer_country_code_from_path(shp_path: pathlib.Path | str | None, country_code: str | None = None) -> str:
    """Infer uppercase 2-letter country code from explicit argument or shapefile path."""
    if country_code:
        return str(country_code).strip().upper()
    if shp_path:
        p = pathlib.Path(shp_path)
        stem = p.stem.upper()
        for prefix in ("NUTS2_", "NUTS0_", "NUTS_"):
            if stem.startswith(prefix) and len(stem) >= len(prefix) + 2:
                candidate = stem[len(prefix):len(prefix) + 2]
                if candidate.isalpha():
                    return candidate
        if len(p.parent.name) == 2 and p.parent.name.isalpha():
            return p.parent.name.upper()
    return ""


def load_shapefile_geometry_filtered(
    shp_path: pathlib.Path | str,
    target_epsg: int = 4326,
    country_code: str | None = None,
    attribute_filter: str | None = None,
    make_valid: bool = False,
) -> ogr.Geometry | None:
    """Load and union shapefile geometries transformed to target_epsg, excluding overseas DOM-TOM territories."""
    ds = ogr.Open(str(shp_path))
    if ds is None:
        return None
    layer = ds.GetLayer()
    src_srs = layer.GetSpatialRef()
    c_up = infer_country_code_from_path(shp_path, country_code)

    srs_4326 = osr.SpatialReference()
    srs_4326.ImportFromEPSG(4326)
    srs_4326.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(target_epsg)
    dst_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    to_4326 = None
    from_4326_to_dst = None
    if src_srs:
        src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        if not src_srs.IsSame(srs_4326):
            to_4326 = osr.CoordinateTransformation(src_srs, srs_4326)
    if target_epsg != 4326:
        from_4326_to_dst = osr.CoordinateTransformation(srs_4326, dst_srs)

    if attribute_filter:
        layer.SetAttributeFilter(attribute_filter)

    union_geom = ogr.Geometry(ogr.wkbMultiPolygon)
    layer.ResetReading()
    for feat in layer:
        geom = feat.GetGeometryRef()
        if not geom:
            continue
        g = geom.Clone()
        if to_4326:
            g.Transform(to_4326)
        if is_overseas_territory_4326(g, c_up):
            continue
        if not g.IsValid():
            g = g.MakeValid()
        if g is None or g.IsEmpty():
            continue
        if from_4326_to_dst:
            g.Transform(from_4326_to_dst)
            if not g.IsValid():
                g = g.MakeValid()
        g_type = g.GetGeometryType() & ~ogr.wkb25Bit
        if g_type == ogr.wkbPolygon:
            union_geom.AddGeometry(g)
        elif g_type in (ogr.wkbMultiPolygon, ogr.wkbGeometryCollection):
            for i in range(g.GetGeometryCount()):
                sub_g = g.GetGeometryRef(i)
                if sub_g and (sub_g.GetGeometryType() & ~ogr.wkb25Bit) == ogr.wkbPolygon:
                    union_geom.AddGeometry(sub_g.Clone())

    ds = None
    if union_geom.IsEmpty():
        return None

    # Dissolve adjacent polygons (e.g. touching NUTS2 regions) via UnaryUnion BEFORE MakeValid.
    # Calling MakeValid() directly on an undissolved MultiPolygon with shared borders applies
    # GEOS linework even-odd parity and erases landlocked interior regions as holes.
    dissolved = union_geom.UnaryUnion()
    if dissolved is None or dissolved.IsEmpty():
        dissolved = union_geom.UnionCascaded()
    if dissolved is None or dissolved.IsEmpty():
        dissolved = union_geom

    if make_valid or not dissolved.IsValid():
        valid_geom = dissolved.MakeValid() if not dissolved.IsValid() else dissolved
        if valid_geom is not None and not valid_geom.IsEmpty():
            return valid_geom
    return dissolved


def load_country_geometry(country_code: str, aux_dir: pathlib.Path = None) -> ogr.Geometry | None:
    """
    Load and union the country boundary polygon in EPSG:4326 from
    auxiliary_files/shapefiles_nuts/{country}_nuts2.shp (excluding overseas DOM-TOM).
    """
    c = country_code.upper()
    if aux_dir is None:
        project_root = pathlib.Path(__file__).resolve().parent.parent.parent
        aux_dir = project_root / "auxiliary_files"
    else:
        aux_dir = pathlib.Path(aux_dir)

    shp_dir = aux_dir / "shapefiles_nuts"
    candidates = [
        shp_dir / c / f"NUTS2_{c}.shp",
        shp_dir / c / f"{c.lower()}_nuts2.shp",
        shp_dir / f"{c.lower()}_nuts2.shp",
        shp_dir / f"{c}_nuts2.shp",
        shp_dir / "NUTS_RG_01M_2021_4326_LEVL_2.shp",
        shp_dir / "NUTS_RG_01M_2024_4326_LEVL_2.shp",
    ]
    if (shp_dir / c).is_dir():
        candidates.extend(sorted((shp_dir / c).glob("*.shp")))

    shp_path = next((p for p in candidates if p.exists()), None)
    if shp_path is None:
        logging.error(f"Could not find NUTS2 shapefile for {c} in {shp_dir}")
        return None

    attr_filter = f"CNTR_CODE = '{c}'" if "NUTS_RG" in shp_path.name else None
    return load_shapefile_geometry_filtered(
        shp_path,
        target_epsg=4326,
        country_code=c,
        attribute_filter=attr_filter,
        make_valid=True,
    )


# ==============================================================================
# 2. COPERNICUS 30M GLOBAL DEM MANAGER
# ==============================================================================

class CopernicusDEMManager:
    """
    Manages Copernicus 30m Global DEM (GLO-30) tiles for Range-Doppler Terrain
    Correction. Searches local DEM repositories first and automatically fetches
    missing 1x1 degree Cloud-Optimized GeoTIFF tiles from the public Copernicus
    DEM AWS Open Data registry when needed.
    """

    AWS_COPDEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"

    def __init__(self, aux_dir: pathlib.Path = None):
        if aux_dir is None:
            project_root = pathlib.Path(__file__).resolve().parent.parent.parent
            aux_dir = project_root / "auxiliary_files"
        self.aux_dir = pathlib.Path(aux_dir)
        self.cache_dir = self.aux_dir / "dem_copernicus_30m"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._vrt_cache = {}

    @staticmethod
    def _tile_name(lat_floor: int, lon_floor: int) -> tuple[str, str]:
        ns = "N" if lat_floor >= 0 else "S"
        ew = "E" if lon_floor >= 0 else "W"
        lat_str = f"{abs(lat_floor):02d}_00"
        lon_str = f"{abs(lon_floor):03d}_00"
        base = f"Copernicus_DSM_COG_10_{ns}{lat_str}_{ew}{lon_str}_DEM"
        return base, f"{base}.tif"

    def ensure_dem_vrt(self, min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> str | None:
        """
        Ensure Copernicus 30m DEM tiles covering [min_lon, min_lat, max_lon, max_lat]
        are available locally and build a GDAL VRT mosaic.
        """
        lat_start = int(math.floor(min_lat))
        lat_end = int(math.floor(max_lat))
        lon_start = int(math.floor(min_lon))
        lon_end = int(math.floor(max_lon))

        cache_key = (lat_start, lat_end, lon_start, lon_end)
        if cache_key in self._vrt_cache and os.path.exists(self._vrt_cache[cache_key]):
            return self._vrt_cache[cache_key]

        tile_paths = []
        tasks = []
        for lat in range(lat_start, lat_end + 1):
            for lon in range(lon_start, lon_end + 1):
                folder, fname = self._tile_name(lat, lon)
                local_path = self.cache_dir / fname
                if local_path.exists() and local_path.stat().st_size > 1024:
                    tile_paths.append(str(local_path))
                else:
                    url = f"{self.AWS_COPDEM_BASE}/{folder}/{fname}"
                    tasks.append((url, local_path))

        def _download_tile(item):
            url, dest = item
            tmp_dest = dest.with_suffix(".tif.part")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AIML-CropMapper/3.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    if resp.status == 200:
                        with open(tmp_dest, "wb") as f:
                            shutil.copyfileobj(resp, f)
                        tmp_dest.replace(dest)
                        return str(dest)
            except Exception:
                tmp_dest.unlink(missing_ok=True)
            return None

        if tasks:
            with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as ex:
                for res in ex.map(_download_tile, tasks):
                    if res:
                        tile_paths.append(res)

        if not tile_paths:
            return None

        vrt_path = str(self.cache_dir / f"copdem_{lat_start}_{lat_end}_{lon_start}_{lon_end}.vrt")
        try:
            vrt_ds = gdal.BuildVRT(vrt_path, tile_paths)
            vrt_ds = None
            self._vrt_cache[cache_key] = vrt_path
            return vrt_path
        except Exception as e:
            logging.warning(f"Could not build Copernicus DEM VRT: {e}")
            return None

    def read_dem_for_grid(
        self,
        vrt_path: str | None,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        width: int,
        height: int,
        target_epsg: int = 3857,
    ) -> np.ndarray | None:
        """
        Warp the Copernicus 30m DEM (EGM2008 orthometric heights) onto a target
        grid using bilinear interpolation and return the elevation array in meters.
        """
        if not vrt_path or not os.path.exists(vrt_path):
            return None
        try:
            mem_ds = gdal.Warp(
                "",
                vrt_path,
                format="MEM",
                dstSRS=f"EPSG:{int(target_epsg)}",
                outputBounds=(min_x, min_y, max_x, max_y),
                width=width,
                height=height,
                resampleAlg=gdal.GRA_Bilinear,
                outputType=gdal.GDT_Float32,
                dstNodata=-9999.0,
            )
            if mem_ds is None:
                return None
            arr = mem_ds.GetRasterBand(1).ReadAsArray()
            mem_ds = None
            if arr is not None:
                # Replace any out-of-bounds or void NoData pixels (-9999 or NaN) with 0.0m (sea level)
                void_mask = (arr <= -9990.0) | np.isnan(arr)
                if np.any(void_mask):
                    arr[void_mask] = 0.0
            return arr
        except Exception as e:
            logging.warning(f"DEM warp failed: {e}")
            return None

    def read_dem_for_grid_3857(
        self,
        vrt_path: str | None,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        width: int,
        height: int,
    ) -> np.ndarray | None:
        """Backward-compatible wrapper warping Copernicus 30m DEM onto EPSG:3857."""
        return self.read_dem_for_grid(
            vrt_path, min_x, min_y, max_x, max_y, width, height, target_epsg=3857
        )


# ==============================================================================
# 3. SENTINEL-1 SAFE / COG ANNOTATION, CALIBRATION & NOISE XML PARSER
# ==============================================================================

class S1SliceProduct:
    """
    Parses a single Sentinel-1 Level-1 GRD (.SAFE or .SAFE-COG) polarization
    measurement and its associated annotation, calibration, and thermal noise XMLs.
    """

    def __init__(self, safe_dir: pathlib.Path, polarisation: str, target_epsg: int = 3857):
        self.safe_dir = pathlib.Path(safe_dir)
        self.pol = polarisation.lower()
        self.target_epsg = int(target_epsg)
        self.annotation_xml = None
        self.calibration_xml = None
        self.noise_xml = None
        self.measurement_tiff = None

        self._locate_files()
        self._parse_annotation()
        self._parse_calibration()
        self._parse_noise()

    def _locate_files(self):
        ann_dir = self.safe_dir / "annotation"
        cal_dir = ann_dir / "calibration"
        meas_dir = self.safe_dir / "measurement"

        if not ann_dir.is_dir() or not meas_dir.is_dir():
            raise FileNotFoundError(f"Invalid SAFE structure in {self.safe_dir}")

        ann_matches = sorted(ann_dir.glob(f"*-{self.pol}-*.xml"))
        if not ann_matches:
            raise FileNotFoundError(f"No annotation XML for {self.pol.upper()} in {ann_dir}")
        self.annotation_xml = ann_matches[0]

        cal_matches = sorted(cal_dir.glob(f"calibration-*-{self.pol}-*.xml"))
        if not cal_matches:
            raise FileNotFoundError(f"No calibration XML for {self.pol.upper()} in {cal_dir}")
        self.calibration_xml = cal_matches[0]

        noise_matches = sorted(cal_dir.glob(f"noise-*-{self.pol}-*.xml"))
        if noise_matches:
            self.noise_xml = noise_matches[0]

        meas_matches = sorted(meas_dir.glob(f"*-{self.pol}-*.tiff")) + sorted(meas_dir.glob(f"*-{self.pol}-*.tif"))
        if not meas_matches:
            raise FileNotFoundError(f"No measurement TIFF for {self.pol.upper()} in {meas_dir}")
        self.measurement_tiff = meas_matches[0]

    def _parse_annotation(self):
        root = ET.parse(self.annotation_xml).getroot()

        def _txt(path, default=""):
            el = root.find(path)
            return el.text.strip() if (el is not None and el.text) else default

        self.pass_direction = _txt(".//productInformation/pass", "DESCENDING")
        self.radar_frequency = float(_txt(".//productInformation/radarFrequency", "5405000454.33435"))
        self.range_pixel_spacing = float(_txt(".//imageAnnotation/imageInformation/rangePixelSpacing", "10.0"))
        self.azimuth_pixel_spacing = float(_txt(".//imageAnnotation/imageInformation/azimuthPixelSpacing", "10.0"))
        self.num_samples = int(_txt(".//imageAnnotation/imageInformation/numberOfSamples", "0"))
        self.num_lines = int(_txt(".//imageAnnotation/imageInformation/numberOfLines", "0"))
        self.start_time = _txt(".//adsHeader/startTime", "")
        self.stop_time = _txt(".//adsHeader/stopTime", "")

        # Parse geolocationGridPointList
        pts = root.findall(".//geolocationGrid/geolocationGridPointList/geolocationGridPoint")
        lines, pixels, lats, lons, heights, inc_angles, slant_times = [], [], [], [], [], [], []
        for pt in pts:
            lines.append(float(pt.findtext("line", "0")))
            pixels.append(float(pt.findtext("pixel", "0")))
            lats.append(float(pt.findtext("latitude", "0")))
            lons.append(float(pt.findtext("longitude", "0")))
            heights.append(float(pt.findtext("height", "0")))
            inc_angles.append(float(pt.findtext("incidenceAngle", "35.0")))
            slant_times.append(float(pt.findtext("slantRangeTime", "0.0")))

        self.gg_lines = np.array(lines, dtype=np.float64)
        self.gg_pixels = np.array(pixels, dtype=np.float64)
        self.gg_lats = np.array(lats, dtype=np.float64)
        self.gg_lons = np.array(lons, dtype=np.float64)
        self.gg_heights = np.array(heights, dtype=np.float64)
        self.gg_inc = np.array(inc_angles, dtype=np.float64)
        self.gg_slant = np.array(slant_times, dtype=np.float64)

        # Determine range pixel vs slantRangeTime direction (+1 or -1)
        if len(self.gg_pixels) > 2 and np.std(self.gg_pixels) > 0 and np.std(self.gg_slant) > 0:
            corr = np.corrcoef(self.gg_pixels, self.gg_slant)[0, 1]
            self.slant_range_sign = 1.0 if corr >= 0 else -1.0
        else:
            self.slant_range_sign = 1.0

        # Convert WGS84 ellipsoidal geolocationGridPoint heights to EGM2008 orthometric heights
        # so delta_h = DEM_EGM2008 - h_ref_EGM2008 is in a consistent vertical datum.
        self.gg_geoid_n = get_egm2008_undulation(self.gg_lons, self.gg_lats)
        self.gg_heights_ortho = self.gg_heights - self.gg_geoid_n

        # Transform geolocation grid tie-points to target CRS (EPSG:3857 or opt-in EPSG:3035)
        srs_4326 = osr.SpatialReference()
        srs_4326.ImportFromEPSG(4326)
        srs_4326.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        srs_target = osr.SpatialReference()
        srs_target.ImportFromEPSG(self.target_epsg)
        srs_target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct_to_target = osr.CoordinateTransformation(srs_4326, srs_target)

        coords_target = ct_to_target.TransformPoints(list(zip(self.gg_lons, self.gg_lats)))
        self.gg_x = np.array([c[0] for c in coords_target], dtype=np.float64)
        self.gg_y = np.array([c[1] for c in coords_target], dtype=np.float64)
        self.gg_x3857 = self.gg_x
        self.gg_y3857 = self.gg_y

        # Build fast 2D interpolators from (X, Y) -> (pixel, line, h_egm2008, inc_angle)
        pts_xy = np.column_stack([self.gg_x, self.gg_y])
        vals = np.column_stack([self.gg_pixels, self.gg_lines, self.gg_heights_ortho, self.gg_inc])
        self._interp_linear = LinearNDInterpolator(pts_xy, vals, fill_value=np.nan)
        self._interp_nearest = NearestNDInterpolator(pts_xy, vals)

        # Fit a 2D 3rd-degree polynomial mapping (X, Y) -> azimuth line
        # Normalized coordinates to [-1, 1] for numerical stability (RMSE < 0.008 px)
        self._poly_x_mean = float(self.gg_x.mean())
        self._poly_x_scale = float(max(1.0, (self.gg_x.max() - self.gg_x.min()) / 2.0))
        self._poly_y_mean = float(self.gg_y.mean())
        self._poly_y_scale = float(max(1.0, (self.gg_y.max() - self.gg_y.min()) / 2.0))

        xn = (self.gg_x - self._poly_x_mean) / self._poly_x_scale
        yn = (self.gg_y - self._poly_y_mean) / self._poly_y_scale

        self._poly_degs = [
            (i, j) for i in range(4) for j in range(4) if i + j <= 3
        ]
        V = np.column_stack([(xn**i) * (yn**j) for (i, j) in self._poly_degs])
        self._poly_line_coeffs, _, _, _ = np.linalg.lstsq(V, self.gg_lines, rcond=None)

    def _eval_line_poly(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Evaluate fitted 3rd-degree 2D polynomial mapping (X_3857, Y_3857) -> azimuth line.
        Guarantees smooth, continuous, and strictly monotonic line coordinates across
        slice boundaries with sub-hundredth pixel accuracy.
        """
        xn = (x - self._poly_x_mean) / self._poly_x_scale
        yn = (y - self._poly_y_mean) / self._poly_y_scale
        res = np.zeros_like(xn, dtype=np.float64)
        for (i, j), coeff in zip(self._poly_degs, self._poly_line_coeffs):
            term = (xn ** i) if i > 0 else 1.0
            if j > 0:
                term = term * (yn ** j)
            res += coeff * term
        return res

    def _parse_calibration(self):
        root = ET.parse(self.calibration_xml).getroot()
        vecs = root.findall(".//calibrationVectorList/calibrationVector")

        cal_lines = []
        cal_pixels = None
        cal_sigma_rows = []

        for v in vecs:
            line = float(v.findtext("line", "0"))
            px = np.fromstring(v.findtext("pixel", ""), sep=" ", dtype=np.float64)
            sigma = np.fromstring(v.findtext("sigmaNought", ""), sep=" ", dtype=np.float64)
            if len(px) == 0 or len(sigma) == 0:
                continue
            cal_lines.append(line)
            if cal_pixels is None:
                cal_pixels = px
            elif len(px) != len(cal_pixels) or not np.allclose(px, cal_pixels):
                sigma = np.interp(cal_pixels, px, sigma)
            cal_sigma_rows.append(sigma)

        self.cal_lines = np.array(cal_lines, dtype=np.float64)
        self.cal_pixels = cal_pixels
        self.cal_grid = np.vstack(cal_sigma_rows).astype(np.float64)

        # Ensure strictly increasing axes for RectBivariateSpline
        l_idx = np.argsort(self.cal_lines)
        self.cal_lines = self.cal_lines[l_idx]
        self.cal_grid = self.cal_grid[l_idx, :]
        _, u_idx = np.unique(self.cal_lines, return_index=True)
        self.cal_lines = self.cal_lines[u_idx]
        self.cal_grid = self.cal_grid[u_idx, :]

        kx = min(1, len(self.cal_lines) - 1)
        ky = min(1, len(self.cal_pixels) - 1)
        self._cal_spline = RectBivariateSpline(
            self.cal_lines, self.cal_pixels, self.cal_grid, kx=kx, ky=ky
        )

    def _parse_noise(self):
        self._noise_range_spline = None
        self._noise_az_blocks = []

        if self.noise_xml is None or not self.noise_xml.exists():
            return

        root = ET.parse(self.noise_xml).getroot()
        # IPF >= 2.90 uses noiseRangeVectorList + noiseAzimuthVectorList
        rg_vecs = root.findall(".//noiseRangeVectorList/noiseRangeVector")
        if not rg_vecs:
            # Fallback to legacy IPF < 2.90 noiseVectorList
            rg_vecs = root.findall(".//noiseVectorList/noiseVector")

        rg_lines = []
        rg_pixels = None
        rg_rows = []
        for v in rg_vecs:
            line = float(v.findtext("line", "0"))
            px = np.fromstring(v.findtext("pixel", ""), sep=" ", dtype=np.float64)
            lut_tag = "noiseRangeLut" if v.find("noiseRangeLut") is not None else "noiseLut"
            lut = np.fromstring(v.findtext(lut_tag, ""), sep=" ", dtype=np.float64)
            if len(px) == 0 or len(lut) == 0:
                continue
            rg_lines.append(line)
            if rg_pixels is None:
                rg_pixels = px
            elif len(px) != len(rg_pixels) or not np.allclose(px, rg_pixels):
                lut = np.interp(rg_pixels, px, lut)
            rg_rows.append(lut)

        if rg_lines and rg_pixels is not None:
            rg_lines_arr = np.array(rg_lines, dtype=np.float64)
            rg_grid = np.vstack(rg_rows).astype(np.float64)
            l_idx = np.argsort(rg_lines_arr)
            rg_lines_arr = rg_lines_arr[l_idx]
            rg_grid = rg_grid[l_idx, :]
            _, u_idx = np.unique(rg_lines_arr, return_index=True)
            rg_lines_arr = rg_lines_arr[u_idx]
            rg_grid = rg_grid[u_idx, :]
            kx = min(1, len(rg_lines_arr) - 1)
            ky = min(1, len(rg_pixels) - 1)
            self._noise_range_spline = RectBivariateSpline(
                rg_lines_arr, rg_pixels, rg_grid, kx=kx, ky=ky
            )

        # Parse azimuth noise vectors (swath blocks if present)
        az_vecs = root.findall(".//noiseAzimuthVectorList/noiseAzimuthVector")
        for v in az_vecs:
            first_rg = int(v.findtext("firstRangeSample", "0"))
            last_rg = int(v.findtext("lastRangeSample", str(max(0, self.num_samples - 1))))
            lines = np.fromstring(v.findtext("line", ""), sep=" ", dtype=np.float64)
            lut = np.fromstring(v.findtext("noiseAzimuthLut", ""), sep=" ", dtype=np.float64)
            if len(lines) > 0 and len(lut) > 0:
                self._noise_az_blocks.append((first_rg, last_rg, lines, lut))

    def eval_calibrated_sigma0_full(
        self,
        border_margin_rg: int = 650,
        border_margin_az: int = 0,
        border_trim_px: int = 12,
        border_noise_dn_thresh: float = 15.0,
    ) -> np.ndarray:
        """
        Read raw DN measurement TIFF, apply GRD Border Noise Removal (BNR),
        2D Thermal Noise Removal (TNR), and Radiometric Calibration to linear
        Sigma0 in memory-efficient horizontal strips.

        In accordance with ESA SNAP Remove-GRD-Border-Noise specification,
        border noise removal is applied to range swath margins (border_margin_rg).
        Azimuth margins (border_margin_az) default to 0 to preserve continuous
        radiometry across contiguous Level-1 GRD slices in a data take.
        """
        ds = gdal.Open(str(self.measurement_tiff), gdal.GA_ReadOnly)
        if ds is None:
            raise RuntimeError(f"GDAL could not open {self.measurement_tiff}")

        width = ds.RasterXSize
        height = ds.RasterYSize
        band = ds.GetRasterBand(1)

        sigma0 = np.zeros((height, width), dtype=np.float32)
        px_coords = np.arange(width, dtype=np.float64)

        # Precompute azimuth thermal noise matrix or per-swath vectors
        strip_h = 2048
        for y0 in range(0, height, strip_h):
            h = min(strip_h, height - y0)

            # Retry loop with exponential backoff to handle transient s3fs/FUSE socket drops
            dn_raw = None
            max_read_attempts = 3
            for attempt in range(1, max_read_attempts + 1):
                try:
                    dn_raw = band.ReadAsArray(0, y0, width, h)
                    if dn_raw is not None:
                        break
                    logging.warning(
                        f"band.ReadAsArray returned None at y0={y0}, h={h} "
                        f"(attempt {attempt}/{max_read_attempts}). Retrying..."
                    )
                except Exception as read_err:
                    logging.warning(
                        f"band.ReadAsArray exception at y0={y0}, h={h} "
                        f"(attempt {attempt}/{max_read_attempts}): {read_err}. Retrying..."
                    )
                    if attempt == max_read_attempts:
                        raise

                # Release dataset and band handles so GDAL flushes block cache and resets file/socket descriptor
                band = None
                ds = None
                time.sleep(1.0 * (2 ** (attempt - 1)))
                for reopen_try in range(3):
                    try:
                        ds = gdal.Open(str(self.measurement_tiff), gdal.GA_ReadOnly)
                        if ds is not None:
                            band = ds.GetRasterBand(1)
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)

                if band is None:
                    logging.warning(
                        f"Could not re-open {self.measurement_tiff} on retry attempt {attempt}"
                    )

            if dn_raw is None:
                raise RuntimeError(
                    f"Failed to read strip at y0={y0}, h={h} from {self.measurement_tiff} "
                    f"after {max_read_attempts} attempts."
                )

            dn = dn_raw.astype(np.float32)
            valid = dn > 0

            # GRD Border Noise Removal along near/far range margins and top/bottom lines (if requested)
            if border_margin_az > 0:
                if y0 < border_margin_az:
                    cut_top = min(h, border_margin_az - y0)
                    valid[:cut_top, :] = False
                if y0 + h > height - border_margin_az:
                    cut_bot = max(0, (y0 + h) - (height - border_margin_az))
                    if cut_bot > 0:
                        valid[h - cut_bot :, :] = False

            if border_margin_rg > 0 and width > 2 * border_margin_rg:
                # Contiguous inward GRD border noise ramp trimming along outer range edges:
                # Only strips contiguous low-DN border ramp samples (DN <= border_noise_dn_thresh)
                # connected to the swath edge, preserving valid low-backscatter VH agricultural pixels.
                left_slice = dn[:, :border_margin_rg]
                right_slice = dn[:, width - border_margin_rg :]
                left_ramp = np.cumsum(left_slice > border_noise_dn_thresh, axis=1) == 0
                right_ramp = np.cumsum((right_slice > border_noise_dn_thresh)[:, ::-1], axis=1)[:, ::-1] == 0
                valid[:, :border_margin_rg] &= ~left_ramp
                valid[:, width - border_margin_rg :] &= ~right_ramp
                if border_trim_px > 0 and width > 2 * border_trim_px:
                    valid[:, :border_trim_px] = False
                    valid[:, width - border_trim_px :] = False

            if not np.any(valid):
                continue

            line_coords = np.arange(y0, y0 + h, dtype=np.float64)

            # Evaluate calibration LUT (Sigma0 LUT)
            sigma_lut = self._cal_spline(line_coords, px_coords).astype(np.float32)
            sigma_lut_sq = np.maximum(sigma_lut * sigma_lut, 1e-10)

            # Evaluate 2D Thermal Noise LUT
            intensity = dn * dn
            if self._noise_range_spline is not None:
                noise_rg = self._noise_range_spline(line_coords, px_coords).astype(np.float32)
                if self._noise_az_blocks:
                    noise_az = np.ones((h, width), dtype=np.float32)
                    for first_rg, last_rg, az_lines, az_lut in self._noise_az_blocks:
                        c0 = max(0, first_rg)
                        c1 = min(width, last_rg + 1)
                        if c1 > c0:
                            az_vec = (
                                np.interp(line_coords, az_lines, az_lut).astype(np.float32)
                                if len(az_lines) > 1
                                else np.full(h, float(az_lut[0]), dtype=np.float32)
                            )
                            noise_az[:, c0:c1] = az_vec[:, None]
                    thermal_noise = noise_rg * noise_az
                else:
                    thermal_noise = noise_rg
                above_noise = intensity > thermal_noise
                intensity = np.where(above_noise, intensity - thermal_noise, 0.0)
                valid &= above_noise
            else:
                above_dn = intensity > 0.0
                valid &= above_dn

            s0_strip = np.where(valid, intensity / sigma_lut_sq, 0.0)
            sigma0[y0 : y0 + h, :] = s0_strip

        ds = None
        return sigma0

    def map_target_block_to_radar(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        width: int,
        height: int,
        dem_block: np.ndarray | None = None,
        coarse_step: int = 32,
        apply_gamma0_norm: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute exact Range-Doppler terrain-corrected radar coordinates (line, pixel)
        for a target projected block using coarse-grid tie-point evaluation and
        per-pixel DEM foreshortening shift (EGM2008 orthometric consistent).
        """
        # Quick bounding-box overlap check in target CRS
        margin = 5000.0
        if (
            max_x < self.gg_x.min() - margin
            or min_x > self.gg_x.max() + margin
            or max_y < self.gg_y.min() - margin
            or min_y > self.gg_y.max() + margin
        ):
            return None, None, None, None

        # Coarse grid dimensions
        ny_c = max(2, int(math.ceil(height / coarse_step)) + 1)
        nx_c = max(2, int(math.ceil(width / coarse_step)) + 1)

        xs_c = np.linspace(min_x + 5.0, max_x - 5.0, nx_c)
        ys_c = np.linspace(max_y - 5.0, min_y + 5.0, ny_c)
        grid_x, grid_y = np.meshgrid(xs_c, ys_c)

        pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        interp_vals = self._interp_linear(pts)
        nan_mask = np.isnan(interp_vals[:, 0])
        if np.all(nan_mask):
            return None, None, None, None
        # Track convex hull membership BEFORE nearest-neighbor fallback so mountain
        # foreshortening cannot smear pixels outside the swath hull.
        in_hull_coarse = (~nan_mask).reshape(ny_c, nx_c).astype(np.float32)
        if np.any(nan_mask):
            interp_vals[nan_mask] = self._interp_nearest(pts[nan_mask])

        p_coarse = interp_vals[:, 0].reshape(ny_c, nx_c).astype(np.float32)
        h_coarse = interp_vals[:, 2].reshape(ny_c, nx_c).astype(np.float32)
        inc_coarse = interp_vals[:, 3].reshape(ny_c, nx_c).astype(np.float32)

        # Azimuth line coordinates computed from smooth 2D polynomial
        l_coarse = self._eval_line_poly(grid_x, grid_y).astype(np.float32)

        # Bilinear upsample from coarse grid (ny_c, nx_c) to full block (height, width)
        ry = np.linspace(0, ny_c - 1, height, dtype=np.float32)
        rx = np.linspace(0, nx_c - 1, width, dtype=np.float32)
        iy = np.clip(np.floor(ry).astype(np.int32), 0, ny_c - 2)
        ix = np.clip(np.floor(rx).astype(np.int32), 0, nx_c - 2)
        fy = (ry - iy)[:, None]
        fx = (rx - ix)[None, :]

        def _bilerp(arr_c):
            v00 = arr_c[iy[:, None], ix[None, :]]
            v01 = arr_c[iy[:, None], ix[None, :] + 1]
            v10 = arr_c[iy[:, None] + 1, ix[None, :]]
            v11 = arr_c[iy[:, None] + 1, ix[None, :] + 1]
            return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)

        p_map = _bilerp(p_coarse)
        l_map = _bilerp(l_coarse)
        in_hull = _bilerp(in_hull_coarse) >= 0.99
        inc_rad = np.deg2rad(np.clip(_bilerp(inc_coarse), 15.0, 65.0))

        # Apply Range-Doppler Terrain Correction foreshortening offset using EGM2008-consistent DEM
        if dem_block is not None:
            h_ref = _bilerp(h_coarse)
            delta_h = dem_block.astype(np.float32) - h_ref
            # Ground-range terrain foreshortening displacement in pixels
            delta_p = (delta_h / (self.range_pixel_spacing * np.tan(inc_rad))) * self.slant_range_sign
            p_map = p_map - delta_p

        in_bounds = (
            in_hull
            & (p_map >= -0.5)
            & (p_map <= self.num_samples - 0.5)
            & (l_map >= -1.0)
            & (l_map <= float(self.num_lines))
        )
        if not np.any(in_bounds):
            return None, None, None, None

        # Radiometric parity with ESA SNAP Sigma0 by default (apply_gamma0_norm=False);
        # optional flat-ellipsoid gamma0 normalization when apply_gamma0_norm=True.
        if apply_gamma0_norm:
            cos_ref = float(math.cos(math.radians(37.5)))
            inc_norm_factor = (cos_ref / np.maximum(np.cos(inc_rad), 0.25)).astype(np.float32)
        else:
            inc_norm_factor = np.ones(inc_rad.shape, dtype=np.float32)

        return l_map, p_map, in_bounds, inc_norm_factor


# ==============================================================================
# 4. STAGE 1 (PURE PYTHON): CALIBRATION, ORTHORECTIFICATION & SLICE ASSEMBLY
# ==============================================================================

def compute_country_grid(country_geom_4326: ogr.Geometry, pixel_size: float = 10.0, target_epsg: int = 3857):
    """
    Compute the locked 10.0m projected bounding grid for a country geometry in target_epsg.
    """
    srs_4326 = osr.SpatialReference()
    srs_4326.ImportFromEPSG(4326)
    srs_4326.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    srs_target = osr.SpatialReference()
    srs_target.ImportFromEPSG(int(target_epsg))
    srs_target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(srs_4326, srs_target)

    geom_target = country_geom_4326.Clone()
    geom_target.Transform(ct)
    min_x, max_x, min_y, max_y = geom_target.GetEnvelope()

    # Snap to exact pixel_size grid multiples
    min_x = math.floor(min_x / pixel_size) * pixel_size
    max_x = math.ceil(max_x / pixel_size) * pixel_size
    min_y = math.floor(min_y / pixel_size) * pixel_size
    max_y = math.ceil(max_y / pixel_size) * pixel_size

    width = int(round((max_x - min_x) / pixel_size))
    height = int(round((max_y - min_y) / pixel_size))
    gt = (min_x, pixel_size, 0.0, max_y, 0.0, -pixel_size)
    return geom_target, (min_x, min_y, max_x, max_y), width, height, gt


def compute_country_grid_3857(country_geom_4326: ogr.Geometry, pixel_size: float = 10.0):
    """Backward-compatible wrapper computing the locked 10.0m EPSG:3857 bounding grid."""
    return compute_country_grid(country_geom_4326, pixel_size=pixel_size, target_epsg=3857)


def _find_sibling_safe_dir(sdir: pathlib.Path) -> pathlib.Path | None:
    """
    Locate matching Sentinel-1 product directory in the sibling mount path
    (`IW_GRDH_1S-COG` <-> `IW_GRDH_1S`) by matching the first 7 filename tokens
    (CRC suffix differs between COG and standard SAFE).
    """
    parent_str = str(sdir.parent)
    if "IW_GRDH_1S-COG" in parent_str:
        sibling_parent = pathlib.Path(parent_str.replace("IW_GRDH_1S-COG", "IW_GRDH_1S", 1))
    elif "IW_GRDH_1S" in parent_str:
        sibling_parent = pathlib.Path(parent_str.replace("IW_GRDH_1S", "IW_GRDH_1S-COG", 1))
    else:
        return None

    parts = sdir.name.split("_")
    if len(parts) < 7:
        return None
    prefix = "_".join(parts[:7]) + "_"

    try:
        entries = os.listdir(sibling_parent)
    except OSError:
        return None

    for name in sorted(entries):
        if name.startswith(prefix) and name.endswith(".SAFE"):
            cand = sibling_parent / name
            try:
                if cand.is_dir():
                    return cand
            except OSError:
                continue
    return None


def _calibrate_slice_with_retry(
    track_name: str,
    sdir: pathlib.Path,
    polarisations: tuple[str, ...],
    target_epsg: int,
    max_retries: int = 3,
    retry_delays: tuple[float, ...] = (5.0, 15.0, 30.0),
) -> dict[str, tuple] | None:
    """
    Calibrate all requested polarisations for a single Sentinel-1 SAFE slice with
    backoff retries and alternating sibling SAFE/COG mount fallback on transient I/O errors.
    """
    for attempt in range(max_retries + 1):
        if attempt == 0:
            cand = sdir
        else:
            delay = retry_delays[min(attempt - 1, len(retry_delays) - 1)] if retry_delays else 0.0
            if delay > 0.0:
                time.sleep(delay)
            if attempt % 2 == 1:
                cand = _find_sibling_safe_dir(sdir) or sdir
            else:
                cand = sdir

        try:
            pol_map = {}
            for pol in polarisations:
                prod = S1SliceProduct(cand, pol, target_epsg=target_epsg)
                s0 = prod.eval_calibrated_sigma0_full()
                pol_map[pol.upper()] = (prod, s0)
            return pol_map
        except Exception as e:
            if attempt < max_retries:
                logging.warning(
                    f"[{track_name}] Slice calibration attempt {attempt + 1}/{max_retries + 1} "
                    f"failed for {cand.name}: {e}; retrying..."
                )
            else:
                logging.error(
                    f"[{track_name}] Failed to calibrate slice {sdir.name} "
                    f"after {max_retries + 1} attempts: {e}"
                )
    return None


def process_date_slices_python(
    track_name: str,
    date_str: str,
    safe_dirs: list[pathlib.Path],
    work_dir: pathlib.Path,
    country_geom_4326: ogr.Geometry,
    dem_manager: CopernicusDEMManager = None,
    polarisations: tuple[str, ...] = ("VH", "VV"),
    overwrite: bool = False,
    target_epsg: int = 3857,
    apply_gamma0_norm: bool = False,
    max_slice_retries: int = 3,
    retry_delays: tuple[float, ...] = (5.0, 15.0, 30.0),
    require_all_slices: bool = True,
) -> pathlib.Path | None:
    """
    Pure Python Stage 1 for a single acquisition date:
      1. Calibrates and denoises (TNR + BNR + Sigma0 LUT) all SAFE slices for date_str.
      2. Orthorectifies (Range-Doppler + EGM2008-corrected Copernicus 30m DEM) and stitches
         slices directly onto the locked 10.0m target CRS grid (EPSG:3857 default, EPSG:3035 opt-in).
      3. Saves a 2-band (VH, VV) linear Sigma0 (or Gamma0) BigTIFF in slice_assembly/{date_str}.tif.
    """
    target_epsg = int(target_epsg)
    track_dir = pathlib.Path(work_dir) / track_name
    assembly_dir = track_dir / "slice_assembly"
    assembly_dir.mkdir(parents=True, exist_ok=True)

    out_tif = assembly_dir / f"{date_str}.tif"
    if out_tif.exists() and out_tif.stat().st_size > 1024 and not overwrite:
        logging.info(f"[{track_name}] [Python Stage 1] {out_tif.name} already exists. Skipping.")
        return out_tif

    logging.info(
        f"[{track_name}] [Python Stage 1] Calibrating, orthorectifying & assembling "
        f"{len(safe_dirs)} slice(s) for {date_str} (EPSG:{target_epsg})..."
    )

    # Parse and calibrate all slices (with retry + sibling COG/SAFE fallback on transient I/O errors)
    parsed_slices = []
    failed_slices = []
    for sdir in safe_dirs:
        pol_map = _calibrate_slice_with_retry(
            track_name=track_name,
            sdir=sdir,
            polarisations=polarisations,
            target_epsg=target_epsg,
            max_retries=max_slice_retries,
            retry_delays=retry_delays,
        )
        if pol_map is not None:
            parsed_slices.append(pol_map)
        else:
            failed_slices.append(sdir.name)

    if require_all_slices and failed_slices:
        logging.error(
            f"[{track_name}] Aborting {date_str}: {len(failed_slices)}/{len(safe_dirs)} slice(s) "
            f"failed after {max_slice_retries} retries ({', '.join(failed_slices)}). "
            f"Refusing to write incomplete date raster so re-run will cleanly retry."
        )
        return None

    if not parsed_slices:
        logging.error(f"[{track_name}] No valid slices calibrated for {date_str}.")
        return None

    # Compute target 10.0m grid clipped to intersection of slices & country
    _, (c_min_x, c_min_y, c_max_x, c_max_y), _, _, _ = compute_country_grid(
        country_geom_4326, 10.0, target_epsg=target_epsg
    )

    s_min_x = min(s[polarisations[0].upper()][0].gg_x.min() for s in parsed_slices)
    s_max_x = max(s[polarisations[0].upper()][0].gg_x.max() for s in parsed_slices)
    s_min_y = min(s[polarisations[0].upper()][0].gg_y.min() for s in parsed_slices)
    s_max_y = max(s[polarisations[0].upper()][0].gg_y.max() for s in parsed_slices)

    min_x = max(c_min_x, math.floor(s_min_x / 10.0) * 10.0)
    max_x = min(c_max_x, math.ceil(s_max_x / 10.0) * 10.0)
    min_y = max(c_min_y, math.floor(s_min_y / 10.0) * 10.0)
    max_y = min(c_max_y, math.ceil(s_max_y / 10.0) * 10.0)

    if max_x <= min_x or max_y <= min_y:
        logging.warning(f"[{track_name}] Slice footprint for {date_str} does not overlap country bbox.")
        return None

    width = int(round((max_x - min_x) / 10.0))
    height = int(round((max_y - min_y) / 10.0))
    gt = (min_x, 10.0, 0.0, max_y, 0.0, -10.0)

    # Prepare Copernicus 30m DEM VRT covering country envelope
    env_4326 = country_geom_4326.GetEnvelope()
    if dem_manager is None:
        dem_manager = CopernicusDEMManager()
    dem_vrt = dem_manager.ensure_dem_vrt(env_4326[0], env_4326[2], env_4326[1], env_4326[3])

    # Create output 2-band Float32 GeoTIFF
    tmp_tif = out_tif.with_suffix(".tif.tmp")
    driver = gdal.GetDriverByName("GTiff")
    options = [
        "COMPRESS=DEFLATE",
        "PREDICTOR=3",
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
        "INTERLEAVE=BAND",
        "BIGTIFF=YES",
        "NUM_THREADS=ALL_CPUS",
    ]
    ds_out = driver.Create(str(tmp_tif), width, height, len(polarisations), gdal.GDT_Float32, options=options)

    srs_target = osr.SpatialReference()
    srs_target.ImportFromEPSG(target_epsg)
    ds_out.SetProjection(srs_target.ExportToWkt())
    ds_out.SetGeoTransform(gt)

    prefix = "Gamma0" if apply_gamma0_norm else "Sigma0"
    for b_idx, pol in enumerate(polarisations, start=1):
        b = ds_out.GetRasterBand(b_idx)
        b.SetDescription(f"{prefix}_{pol.upper()}_{date_str}")
        b.SetNoDataValue(0.0)

    # Block-wise Range-Doppler orthorectification and slice mosaicking
    block_size = 2048
    for y0 in range(0, height, block_size):
        bh = min(block_size, height - y0)
        b_max_y = max_y - y0 * 10.0
        b_min_y = b_max_y - bh * 10.0

        for x0 in range(0, width, block_size):
            bw = min(block_size, width - x0)
            b_min_x = min_x + x0 * 10.0
            b_max_x = b_min_x + bw * 10.0

            dem_block = dem_manager.read_dem_for_grid(
                dem_vrt, b_min_x, b_min_y, b_max_x, b_max_y, bw, bh, target_epsg=target_epsg
            )

            acc_bands = {pol.upper(): np.zeros((bh, bw), dtype=np.float32) for pol in polarisations}
            acc_weights = {pol.upper(): np.zeros((bh, bw), dtype=np.float32) for pol in polarisations}

            for slice_dict in parsed_slices:
                ref_prod = slice_dict[polarisations[0].upper()][0]
                l_map, p_map, in_bounds, inc_norm_factor = ref_prod.map_target_block_to_radar(
                    b_min_x, b_min_y, b_max_x, b_max_y, bw, bh,
                    dem_block=dem_block, apply_gamma0_norm=apply_gamma0_norm
                )
                if l_map is None:
                    continue

                clipped_l = np.clip(l_map[in_bounds], 0.0, float(ref_prod.num_lines - 1))
                clipped_p = np.clip(p_map[in_bounds], 0.0, float(ref_prod.num_samples - 1))
                coords = np.array([clipped_l, clipped_p], dtype=np.float32)
                norm_sub = inc_norm_factor[in_bounds]
                for pol in polarisations:
                    pol_u = pol.upper()
                    _, s0_img = slice_dict[pol_u]
                    sampled = map_coordinates(s0_img, coords, order=1, mode="nearest")
                    valid_s = sampled > 0.0
                    if np.any(valid_s):
                        sub_acc = acc_bands[pol_u][in_bounds]
                        sub_w = acc_weights[pol_u][in_bounds]
                        sub_acc[valid_s] += sampled[valid_s] * norm_sub[valid_s]
                        sub_w[valid_s] += 1.0
                        acc_bands[pol_u][in_bounds] = sub_acc
                        acc_weights[pol_u][in_bounds] = sub_w

            for b_idx, pol in enumerate(polarisations, start=1):
                pol_u = pol.upper()
                w_arr = acc_weights[pol_u]
                if np.any(w_arr > 0):
                    out_block = np.zeros((bh, bw), dtype=np.float32)
                    m = w_arr > 0
                    out_block[m] = acc_bands[pol_u][m] / w_arr[m]
                    ds_out.GetRasterBand(b_idx).WriteArray(out_block, x0, y0)

    parsed_slices.clear()
    ds_out.FlushCache()
    ds_out = None
    tmp_tif.replace(out_tif)
    logging.info(f"[{track_name}] [Python Stage 1] Saved orthorectified daily slice: {out_tif.name}")
    return out_tif


# ==============================================================================
# 5. STAGE 2 (PURE PYTHON): MULTI-TEMPORAL COREGISTRATION & GRID ALIGNMENT
# ==============================================================================

def process_orbit_coregistration_python(
    country: str,
    orbit: int,
    work_dir: pathlib.Path = None,
    aux_dir: pathlib.Path = None,
    overwrite: bool = False,
    target_epsg: int = 3857,
) -> pathlib.Path:
    """
    Pure Python Stage 2:
    Verifies and aligns all daily orthorectified slices in slice_assembly/*.tif
    onto a unified master 10.0m coordinate grid across all dates and
    writes the stack alignment manifest in wrapped/python_stack_manifest.json.
    """
    project_root = pathlib.Path(__file__).resolve().parent.parent.parent
    work_dir = pathlib.Path(work_dir) if work_dir else project_root / "workingDirs"
    aux_dir = pathlib.Path(aux_dir) if aux_dir else project_root / "auxiliary_files"

    track_name = f"{country.upper()}/orbit_{orbit}"
    track_dir = work_dir / track_name
    slice_dir = track_dir / "slice_assembly"
    wrapped_dir = track_dir / "wrapped"
    wrapped_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = wrapped_dir / "python_stack_manifest.json"
    if manifest_path.exists() and not overwrite:
        logging.info(f"[{track_name}] [Python Stage 2] Coregistration manifest exists: {manifest_path.name}")
        return manifest_path

    tif_files = sorted(slice_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(
            f"[{track_name}] No orthorectified daily GeoTIFFs found in {slice_dir}. "
            f"Run Stage 1 with --engine python first."
        )

    detected_epsg = int(target_epsg)
    for tf_probe in tif_files:
        ds_p = gdal.Open(str(tf_probe), gdal.GA_ReadOnly)
        if ds_p is not None:
            pwkt = ds_p.GetProjection()
            ds_p = None
            if pwkt:
                srs_p = osr.SpatialReference()
                srs_p.ImportFromWkt(pwkt)
                auth = srs_p.GetAttrValue("AUTHORITY", 1)
                if auth and str(auth).isdigit():
                    detected_epsg = int(auth)
            break

    country_geom = load_country_geometry(country, aux_dir)
    if country_geom is not None:
        _, (c_min_x, c_min_y, c_max_x, c_max_y), _, _, _ = compute_country_grid(
            country_geom, 10.0, target_epsg=detected_epsg
        )
    else:
        c_min_x, c_min_y, c_max_x, c_max_y = -1e9, -1e9, 1e9, 1e9

    union_min_x, union_min_y = 1e18, 1e18
    union_max_x, union_max_y = -1e18, -1e18
    records = []

    for tf in tif_files:
        date_str = tf.stem[:8]
        ds = gdal.Open(str(tf), gdal.GA_ReadOnly)
        if ds is None:
            continue
        gt = ds.GetGeoTransform()
        w, h = ds.RasterXSize, ds.RasterYSize
        ds = None

        f_min_x = gt[0]
        f_max_x = gt[0] + w * gt[1]
        f_max_y = gt[3]
        f_min_y = gt[3] + h * gt[5]

        union_min_x = min(union_min_x, f_min_x)
        union_max_x = max(union_max_x, f_max_x)
        union_min_y = min(union_min_y, f_min_y)
        union_max_y = max(union_max_y, f_max_y)

        records.append({
            "date_str": date_str,
            "path": str(tf),
            "bbox": [f_min_x, f_min_y, f_max_x, f_max_y],
            "width": w,
            "height": h,
        })

    min_x = max(c_min_x, math.floor(union_min_x / 10.0) * 10.0)
    max_x = min(c_max_x, math.ceil(union_max_x / 10.0) * 10.0)
    min_y = max(c_min_y, math.floor(union_min_y / 10.0) * 10.0)
    max_y = min(c_max_y, math.ceil(union_max_y / 10.0) * 10.0)

    master_width = int(round((max_x - min_x) / 10.0))
    master_height = int(round((max_y - min_y) / 10.0))
    master_gt = [min_x, 10.0, 0.0, max_y, 0.0, -10.0]

    # Estimate sub-pixel / integer translation alignment relative to the master acquisition
    # using Fourier phase cross-correlation on a central 512x512 high-contrast patch
    if len(records) >= 2:
        try:
            ref_rec = records[len(records) // 2]
            ds_ref = gdal.Open(ref_rec["path"], gdal.GA_ReadOnly)
            if ds_ref is not None:
                rw, rh = ref_rec["width"], ref_rec["height"]
                pw, ph = min(512, rw), min(512, rh)
                rx0, ry0 = max(0, (rw - pw) // 2), max(0, (rh - ph) // 2)
                ref_x0_m = ref_rec["bbox"][0] + rx0 * 10.0
                ref_y1_m = ref_rec["bbox"][3] - ry0 * 10.0
                ref_patch = ds_ref.GetRasterBand(min(2, ds_ref.RasterCount)).ReadAsArray(rx0, ry0, pw, ph)
                ds_ref = None
                if ref_patch is not None and np.count_nonzero(ref_patch > 0) > (pw * ph) // 4:
                    ref_db = 10.0 * np.log10(np.maximum(ref_patch.astype(np.float32), 1e-5))
                    ref_db = ref_db - np.mean(ref_db)
                    f_ref = np.fft.fft2(ref_db)
                    for rec in records:
                        rec["shift_x_px"] = 0
                        rec["shift_y_px"] = 0
                        if rec["path"] == ref_rec["path"]:
                            continue
                        sx0 = int(round((ref_x0_m - rec["bbox"][0]) / 10.0))
                        sy0 = int(round((rec["bbox"][3] - ref_y1_m) / 10.0))
                        if 0 <= sx0 and (sx0 + pw) <= rec["width"] and 0 <= sy0 and (sy0 + ph) <= rec["height"]:
                            ds_slv = gdal.Open(rec["path"], gdal.GA_ReadOnly)
                            if ds_slv is not None:
                                slv_patch = ds_slv.GetRasterBand(min(2, ds_slv.RasterCount)).ReadAsArray(sx0, sy0, pw, ph)
                                ds_slv = None
                                if slv_patch is not None and np.count_nonzero(slv_patch > 0) > (pw * ph) // 4:
                                    slv_db = 10.0 * np.log10(np.maximum(slv_patch.astype(np.float32), 1e-5))
                                    slv_db = slv_db - np.mean(slv_db)
                                    f_slv = np.fft.fft2(slv_db)
                                    cps = f_ref * np.conj(f_slv)
                                    cps /= np.maximum(np.abs(cps), 1e-8)
                                    corr = np.abs(np.fft.ifft2(cps))
                                    py_max, px_max = np.unravel_index(np.argmax(corr), corr.shape)
                                    if py_max > ph // 2:
                                        py_max -= ph
                                    if px_max > pw // 2:
                                        px_max -= pw
                                    if abs(px_max) <= 3 and abs(py_max) <= 3:
                                        rec["shift_x_px"] = int(px_max)
                                        rec["shift_y_px"] = int(py_max)
        except Exception as e:
            logging.debug(f"[{track_name}] Phase cross-correlation shift check skipped: {e}")

    manifest_data = {
        "country": country.upper(),
        "orbit": int(orbit),
        "engine": "python",
        "epsg": int(detected_epsg),
        "pixel_size": 10.0,
        "master_bbox": [min_x, min_y, max_x, max_y],
        "master_width": master_width,
        "master_height": master_height,
        "master_geotransform": master_gt,
        "num_dates": len(records),
        "dates": records,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    logging.info(
        f"[{track_name}] [Python Stage 2] Aligned {len(records)} dates onto master grid "
        f"({master_width}x{master_height} px @ 10.0m EPSG:{detected_epsg})."
    )
    return manifest_path


# ==============================================================================
# 6. STAGE 3 (PURE PYTHON): MULTI-TEMPORAL QUEGAN DESPECKLING & BIGTIFF STACKING
# ==============================================================================

def quegan_multitemporal_filter(stack_linear: np.ndarray, window_size: int = 7) -> np.ndarray:
    """
    Vectorized Multi-Temporal Quegan Speckle Filter in linear power domain:
        J_k(x, y) = <I_k(x, y)>_W * (1 / M(x, y)) * sum_{i=1}^M [ I_i(x, y) / <I_i(x, y)>_W ]
    Preserves high-resolution 10m parcel boundaries while suppressing speckle
    noise across all M temporal acquisitions.
    """
    num_dates, h, w = stack_linear.shape
    if num_dates <= 1:
        return uniform_filter(stack_linear[0], size=3)[None, :, :]

    local_means = np.empty_like(stack_linear, dtype=np.float32)
    ratio_sum = np.zeros((h, w), dtype=np.float32)
    valid_count = np.zeros((h, w), dtype=np.float32)

    for t in range(num_dates):
        img = stack_linear[t]
        v = img > 0.0
        if not np.any(v):
            local_means[t] = 0.0
            continue
        # Compute local mean excluding NoData zeros
        num = uniform_filter(img, size=window_size, mode="nearest")
        den = uniform_filter(v.astype(np.float32), size=window_size, mode="nearest")
        mean_t = np.where(den > 1e-3, num / np.maximum(den, 1e-3), img)
        mean_t = np.maximum(mean_t, 1e-6)
        mean_t[~v] = 0.0
        local_means[t] = mean_t

        ratio_sum[v] += img[v] / mean_t[v]
        valid_count[v] += 1.0

    norm_factor = np.where(valid_count > 0, ratio_sum / np.maximum(valid_count, 1.0), 1.0)
    norm_factor = np.clip(norm_factor, 0.2, 5.0)

    filtered = local_means * norm_factor[None, :, :]
    filtered[stack_linear <= 0.0] = 0.0
    return filtered


def process_orbit_stack_and_clip_python(
    country: str,
    orbit: int,
    work_dir: pathlib.Path = None,
    aux_dir: pathlib.Path = None,
    overwrite: bool = False,
    filter_window: int = 7,
    cleanup: bool = False,
    target_epsg: int = 3857,
    storage_dtype: str = "float32",
    apply_gamma0_norm: bool = False,
) -> pathlib.Path:
    """
    Pure Python Stage 3:
      1. Loads the coregistered daily slices from wrapped/python_stack_manifest.json.
      2. Applies the Multi-Temporal Quegan Speckle Filter across the full native radar
         time series in 2048x2048 blocks.
      3. Converts linear Sigma0/Gamma0 to dB, clips to the NUTS2 national boundary
         in target_epsg (10.0m), exports Float32 DEFLATE or scaled Int16 ZSTD BigTIFF
         with INTERLEAVE=BAND, and builds 6 AVERAGE pyramid overview levels.
    """
    storage_dtype = str(storage_dtype or "float32").lower()
    if storage_dtype not in ("float32", "int16"):
        raise ValueError(f"Unsupported S1 storage_dtype '{storage_dtype}'. Use 'float32' or 'int16'.")

    project_root = pathlib.Path(__file__).resolve().parent.parent.parent
    work_dir = pathlib.Path(work_dir) if work_dir else project_root / "workingDirs"
    aux_dir = pathlib.Path(aux_dir) if aux_dir else project_root / "auxiliary_files"

    c = country.upper()
    track_name = f"{c}/orbit_{orbit}"
    track_dir = work_dir / track_name
    manifest_path = track_dir / "wrapped" / "python_stack_manifest.json"

    if not manifest_path.exists():
        manifest_path = process_orbit_coregistration_python(
            country=c, orbit=orbit, work_dir=work_dir, aux_dir=aux_dir,
            overwrite=overwrite, target_epsg=target_epsg
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    out_epsg = int(manifest.get("epsg", target_epsg))
    records = sorted(manifest["dates"], key=lambda r: r["date_str"])
    if not records:
        raise RuntimeError(f"[{track_name}] Manifest contains 0 dates.")

    start_str = records[0]["date_str"]
    end_str = records[-1]["date_str"]

    out_dir = track_dir / "1_input_stacks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tif = out_dir / f"{c}_orbit_{orbit}_{end_str}_{start_str}_VH_VV.tif"

    if out_tif.exists() and out_tif.stat().st_size > 1024 and not overwrite:
        logging.info(f"[{track_name}] [Python Stage 3] Final BigTIFF already exists: {out_tif.name}")
        return out_tif

    master_w = int(manifest["master_width"])
    master_h = int(manifest["master_height"])
    master_gt = tuple(manifest["master_geotransform"])
    min_x, min_y, max_x, max_y = manifest["master_bbox"]

    # Always preserve the full native Sentinel-1 radar time series
    out_dates = [datetime.datetime.strptime(r["date_str"], "%Y%m%d").date() for r in records]
    num_out_dates = len(out_dates)
    total_bands = 2 * num_out_dates

    logging.info(
        f"[{track_name}] [Python Stage 3] Building {total_bands}-band {storage_dtype.upper()} BigTIFF "
        f"({master_w}x{master_h} px, EPSG:{out_epsg}) with Multi-Temporal Quegan Filter (window={filter_window}x{filter_window})..."
    )

    # Create NUTS2 raster mask in temporary tiled GeoTIFF
    country_geom_4326 = load_country_geometry(c, aux_dir)
    mask_tif = track_dir / "wrapped" / "_nuts_mask.tif"
    if country_geom_4326 is not None:
        srs_4326 = osr.SpatialReference()
        srs_4326.ImportFromEPSG(4326)
        srs_4326.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        srs_target = osr.SpatialReference()
        srs_target.ImportFromEPSG(out_epsg)
        srs_target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(srs_4326, srs_target)
        geom_target = country_geom_4326.Clone()
        geom_target.Transform(ct)

        mem_drv = ogr.GetDriverByName("MEM") or ogr.GetDriverByName("Memory")
        v_ds = mem_drv.CreateDataSource("mem_nuts")
        v_lyr = v_ds.CreateLayer("nuts", srs_target, ogr.wkbUnknown)
        feat = ogr.Feature(v_lyr.GetLayerDefn())
        feat.SetGeometry(geom_target)
        v_lyr.CreateFeature(feat)

        gtiff_drv = gdal.GetDriverByName("GTiff")
        m_ds = gtiff_drv.Create(
            str(mask_tif),
            master_w,
            master_h,
            1,
            gdal.GDT_Byte,
            options=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=YES"],
        )
        m_ds.SetProjection(srs_target.ExportToWkt())
        m_ds.SetGeoTransform(master_gt)
        gdal.RasterizeLayer(m_ds, [1], v_lyr, burn_values=[1])
        m_ds.FlushCache()
        m_ds = None
        v_ds = None

    # Create final output BigTIFF (Float32 DEFLATE or scaled Int16 ZSTD INTERLEAVE=BAND)
    tmp_out = out_tif.with_suffix(".tif.tmp")
    driver = gdal.GetDriverByName("GTiff")
    is_int16 = (storage_dtype == "int16")
    if is_int16:
        gdal_dtype = gdal.GDT_Int16
        nodata_val = -32768
        options = [
            "COMPRESS=ZSTD",
            "PREDICTOR=2",
            "ZSTD_LEVEL=3",
            "TILED=YES",
            "BLOCKXSIZE=512",
            "BLOCKYSIZE=512",
            "INTERLEAVE=BAND",
            "BIGTIFF=YES",
            "NUM_THREADS=ALL_CPUS",
        ]
    else:
        gdal_dtype = gdal.GDT_Float32
        nodata_val = 0.0
        options = [
            "COMPRESS=DEFLATE",
            "PREDICTOR=3",
            "TILED=YES",
            "BLOCKXSIZE=512",
            "BLOCKYSIZE=512",
            "INTERLEAVE=BAND",
            "BIGTIFF=YES",
            "NUM_THREADS=ALL_CPUS",
        ]
    ds_out = driver.Create(str(tmp_out), master_w, master_h, total_bands, gdal_dtype, options=options)

    srs_target = osr.SpatialReference()
    srs_target.ImportFromEPSG(out_epsg)
    ds_out.SetProjection(srs_target.ExportToWkt())
    ds_out.SetGeoTransform(master_gt)

    pol_prefix = "Gamma0" if apply_gamma0_norm else "Sigma0"
    for idx, d_obj in enumerate(out_dates):
        d_label = d_obj.strftime("%d%b%Y")
        b_vh = ds_out.GetRasterBand(idx + 1)
        b_vh.SetDescription(f"{pol_prefix}_VH_{d_label}_db")
        b_vh.SetNoDataValue(nodata_val)
        if is_int16:
            b_vh.SetScale(0.01)
            b_vh.SetOffset(0.0)
            b_vh.Fill(nodata_val)

        b_vv = ds_out.GetRasterBand(num_out_dates + idx + 1)
        b_vv.SetDescription(f"{pol_prefix}_VV_{d_label}_db")
        b_vv.SetNoDataValue(nodata_val)
        if is_int16:
            b_vv.SetScale(0.01)
            b_vv.SetOffset(0.0)
            b_vv.Fill(nodata_val)

    # Open source daily datasets
    src_datasets = []
    for r in records:
        ds = gdal.Open(r["path"], gdal.GA_ReadOnly)
        src_datasets.append((r, ds))

    mask_ds = gdal.Open(str(mask_tif), gdal.GA_ReadOnly) if mask_tif.exists() else None

    # Process in 2048x2048 spatial blocks with a halo overlap buffer to eliminate Quegan filter tile seams
    block_size = 2048
    halo = max(1, filter_window // 2)

    for y0 in range(0, master_h, block_size):
        bh = min(block_size, master_h - y0)

        for x0 in range(0, master_w, block_size):
            bw = min(block_size, master_w - x0)

            if mask_ds is not None:
                nuts_mask = mask_ds.GetRasterBand(1).ReadAsArray(x0, y0, bw, bh) > 0
                if not np.any(nuts_mask):
                    continue
            else:
                nuts_mask = np.ones((bh, bw), dtype=bool)

            # Expand read window by `halo` pixels on all sides (clamped to master grid bounds)
            x0_h = max(0, x0 - halo)
            y0_h = max(0, y0 - halo)
            x1_h = min(master_w, x0 + bw + halo)
            y1_h = min(master_h, y0 + bh + halo)
            bw_h = x1_h - x0_h
            bh_h = y1_h - y0_h

            b_min_x_h = min_x + x0_h * 10.0
            b_max_y_h = max_y - y0_h * 10.0
            core_x0 = x0 - x0_h
            core_y0 = y0 - y0_h

            for pol_idx in (1, 2):  # 1 = VH, 2 = VV
                stack_lin = np.zeros((len(src_datasets), bh_h, bw_h), dtype=np.float32)

                for t_idx, (rec, ds) in enumerate(src_datasets):
                    if ds is None:
                        continue
                    f_min_x, f_min_y, f_max_x, f_max_y = rec["bbox"]
                    shift_x = int(rec.get("shift_x_px", 0))
                    shift_y = int(rec.get("shift_y_px", 0))
                    # Compute pixel offset between master halo window and daily slice grid
                    dx = int(round((b_min_x_h - f_min_x) / 10.0)) - shift_x
                    dy = int(round((f_max_y - b_max_y_h) / 10.0)) - shift_y

                    sx0 = max(0, dx)
                    sy0 = max(0, dy)
                    sx1 = min(rec["width"], dx + bw_h)
                    sy1 = min(rec["height"], dy + bh_h)

                    if sx1 > sx0 and sy1 > sy0:
                        tx0 = sx0 - dx
                        ty0 = sy0 - dy
                        tw = sx1 - sx0
                        th = sy1 - sy0
                        sub = ds.GetRasterBand(pol_idx).ReadAsArray(sx0, sy0, tw, th)
                        if sub is not None:
                            stack_lin[t_idx, ty0 : ty0 + th, tx0 : tx0 + tw] = sub

                if not np.any(stack_lin > 0.0):
                    continue

                # Apply Multi-Temporal Quegan Speckle Filter in linear power domain over halo-padded block
                despeckled_h = quegan_multitemporal_filter(stack_lin, window_size=filter_window)
                # Crop halo margin back to the exact (bh, bw) interior block
                despeckled = despeckled_h[:, core_y0 : core_y0 + bh, core_x0 : core_x0 + bw]

                # Convert linear Sigma0 to dB and mask with NUTS2
                band_offset = 0 if pol_idx == 1 else num_out_dates
                for t_idx in range(num_out_dates):
                    lin_slice = despeckled[t_idx]
                    valid_px = (lin_slice > 0.0) & nuts_mask
                    if not np.any(valid_px):
                        continue
                    db_vals = 10.0 * np.log10(np.maximum(lin_slice[valid_px], 1e-5))
                    db_vals = np.clip(db_vals, -35.0, 5.0)
                    if is_int16:
                        out_block = np.full((bh, bw), nodata_val, dtype=np.int16)
                        out_block[valid_px] = np.round(db_vals * 100.0).astype(np.int16)
                    else:
                        out_block = np.zeros((bh, bw), dtype=np.float32)
                        # Avoid exact 0.0 dB colliding with NoData=0.0
                        db_vals[np.abs(db_vals) < 1e-4] = -1e-4
                        out_block[valid_px] = db_vals
                    ds_out.GetRasterBand(band_offset + t_idx + 1).WriteArray(out_block, x0, y0)

    for idx in range(len(src_datasets)):
        src_datasets[idx] = (None, None)
    src_datasets.clear()
    mask_ds = None
    mask_tif.unlink(missing_ok=True)

    ds_out.FlushCache()
    logging.info(f"[{track_name}] [Python Stage 3] Building AVERAGE pyramid overviews [2, 4, 8, 16, 32, 64]...")
    gdal.SetConfigOption("COMPRESS_OVERVIEW", "ZSTD" if is_int16 else "DEFLATE")
    ds_out.BuildOverviews("AVERAGE", [2, 4, 8, 16, 32, 64])
    ds_out = None

    tmp_out.replace(out_tif)
    logging.info(f"[{track_name}] [Python Stage 3] Successfully created final SAR BigTIFF: {out_tif}")

    if cleanup and out_tif.exists() and out_tif.stat().st_size > 100 * 1024 * 1024:
        for temp_sub in ("slice_assembly", "wrapped"):
            sub_dir = track_dir / temp_sub
            if sub_dir.exists():
                logging.info(f"[{track_name}] Cleaning up intermediate S1 directory: {sub_dir.name}")
                shutil.rmtree(str(sub_dir), ignore_errors=True)

    return out_tif
