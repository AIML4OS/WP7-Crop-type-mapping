#!/usr/bin/env python
"""
3_build_raster_overviews.py - Universal High-Performance GDAL Pyramid/Overviews Generator.

Generates compressed (LZW) multiscale pyramid overviews for massive GeoTIFF stacks,
Sentinel-1/2 rasters, and classification maps so they render instantaneously in QGIS / ArcGIS.

Usage examples:
  python tools/3_build_raster_overviews.py -i workingDir/NL/orbit_88/processed_raster/NL_orbit_88_S2_timeseries.tif
  python tools/3_build_raster_overviews.py -d workingDir/NL/orbit_88/processed_raster/
  python tools/3_build_raster_overviews.py -c NL
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional
from osgeo import gdal

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


def resolve_resampling_for_tif(tif_path: Path, resampling: str = "auto") -> str:
    """Resolves resampling method; 'auto' picks NEAREST for categorical/integer maps and AVERAGE for continuous imagery."""
    mode = str(resampling or "auto").strip().upper()
    if mode != "AUTO":
        return mode

    name_l = tif_path.name.lower()
    categorical_tokens = (
        "classified", "crop_map", "segmentation", "_mask", "footprint",
        "_lpis", "_slic", "_sam"
    )
    if any(tok in name_l for tok in categorical_tokens) and not any(tok in name_l for tok in ("confidence", "entropy", "margin")):
        return "NEAREST"

    try:
        ds = gdal.Open(str(tif_path), gdal.GA_ReadOnly)
        if ds is not None:
            nb = ds.RasterCount
            dt = ds.GetRasterBand(1).DataType
            ds = None
            if nb == 1 and dt in (gdal.GDT_Byte, gdal.GDT_Int16, gdal.GDT_UInt16, gdal.GDT_Int32, gdal.GDT_UInt32):
                if not any(tok in name_l for tok in ("s1_", "s2_", "nisar_", "confidence", "entropy", "margin")):
                    return "NEAREST"
    except Exception:
        pass
    return "AVERAGE"


def build_overviews_for_file(
    tif_path: Path,
    levels: Optional[List[int]] = None,
    resampling: str = "auto",
    compress: str = "DEFLATE"
) -> bool:
    if not tif_path.exists():
        logging.error(f"File not found: {tif_path}")
        return False

    if levels is None:
        levels = [2, 4, 8, 16, 32, 64]

    eff_resampling = resolve_resampling_for_tif(tif_path, resampling)
    logging.info(f"Building overviews {levels} ({eff_resampling}, {compress}) for: {tif_path.name}...")
    gdal.SetConfigOption('COMPRESS_OVERVIEW', compress)
    gdal.SetConfigOption('GDAL_NUM_THREADS', 'ALL_CPUS')
    gdal.SetConfigOption('BIGTIFF_OVERVIEW', 'IF_NEEDED')

    try:
        ds = gdal.Open(str(tif_path), gdal.GA_Update)
        if ds is None:
            logging.error(f"Could not open file in update mode: {tif_path}")
            return False

        ds.BuildOverviews(eff_resampling, levels, callback=gdal.TermProgress_nocb)
        ds.FlushCache()
        ds = None
        logging.info(f"SUCCESS: Overviews built for {tif_path.name}!")
        return True
    except Exception as e:
        logging.error(f"Error building overviews for {tif_path.name}: {e}")
        return False


def build_overviews_for_directory(
    directory: Path,
    levels: Optional[List[int]] = None,
    resampling: str = "auto",
    compress: str = "DEFLATE"
):
    if not directory.exists():
        logging.error(f"Directory not found: {directory}")
        return

    tifs = list(directory.glob("*.tif"))
    if not tifs:
        logging.warning(f"No .tif files found in {directory}")
        return

    for tif in tifs:
        if not tif.name.endswith(".tmp.tif"):
            build_overviews_for_file(tif, levels, resampling, compress)


def resolve_raster_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    # Check relative to project root
    root = BASE_DIR.parent
    if (root / path_str).exists():
        return root / path_str
    if (BASE_DIR / path_str).exists():
        return BASE_DIR / path_str
    # Check relative to parent directory (if called from tools/)
    if (Path("..") / path_str).exists():
        return (Path("..") / path_str).resolve()
    return p


def main():
    parser = argparse.ArgumentParser(description="Universal GDAL Pyramid Overviews Generator.")
    parser.add_argument('-i', '--input', type=str, default=None, help="Path to single GeoTIFF file")
    parser.add_argument('-d', '--directory', type=str, default=None, help="Directory containing GeoTIFF files")
    parser.add_argument('-c', '--country', type=str, default=None, help="Country code in workingDirs (e.g. NL, PL)")
    parser.add_argument('--all', action='store_true', help="Build overviews across all discovered countries in workingDirs")
    parser.add_argument('--levels', nargs='+', type=int, default=[2, 4, 8, 16, 32, 64], help="Overview levels (default: 2 4 8 16 32 64)")
    parser.add_argument('--resampling', default="auto", choices=["auto", "AUTO", "NEAREST", "AVERAGE", "GAUSS", "CUBIC", "MODE"], help="Resampling method (default: auto -> NEAREST for discrete class maps, AVERAGE for continuous imagery)")
    parser.add_argument('--compress', default="DEFLATE", choices=["LZW", "DEFLATE", "JPEG", "NONE"], help="Compression for overviews (default: DEFLATE)")

    args = parser.parse_args()

    if args.input:
        target = resolve_raster_path(args.input)
        build_overviews_for_file(target, args.levels, args.resampling, args.compress)
    elif args.directory:
        target_dir = resolve_raster_path(args.directory)
        build_overviews_for_directory(target_dir, args.levels, args.resampling, args.compress)
    elif args.country or args.all:
        candidate_bases = [BASE_DIR, _PROJECT_ROOT / "workingDir"]
        if os.name == "nt":
            candidate_bases.append(Path(r"D:/AIML_CropMapper_Cloud/workingDir"))
        target_countries = []
        if args.country:
            target_countries = [args.country.upper()]
        else:
            for b in candidate_bases:
                if b.exists():
                    target_countries.extend([d.name for d in sorted(b.iterdir()) if d.is_dir() and len(d.name) in (2, 3)])
            target_countries = sorted(set(target_countries))
        for b in candidate_bases:
            for c_code in target_countries:
                country_dir = b / c_code
                if country_dir.exists():
                    for proc_dir in list(country_dir.glob("orbit_*/1_input_stacks")) + list(country_dir.glob("orbit_*/processed_raster")) + list(country_dir.glob("orbit_*/2_classification/3_maps")):
                        build_overviews_for_directory(proc_dir, args.levels, args.resampling, args.compress)
                    nat_dir = country_dir / "national_products"
                    if nat_dir.exists():
                        build_overviews_for_directory(nat_dir, args.levels, args.resampling, args.compress)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
