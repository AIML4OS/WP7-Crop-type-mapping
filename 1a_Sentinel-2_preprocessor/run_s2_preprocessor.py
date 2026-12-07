#!/usr/bin/env python
"""
================================================================================
AIML CropMapper Cloud - Sentinel-2 Optical Preprocessing Pipeline
================================================================================
Master orchestrator for multi-temporal Sentinel-2 L2A optical reflectance data.

Features:
  - Automated Ingestion & SCL Masking: Local CREODIAS (/eodata, Y:) or Copernicus CDSE API.
  - Multi-temporal Synthetic DOY Interpolation: Pure Python linear interpolation across 14 dates.
  - Sub-pixel S1 SAR Grid Matching & BigTIFF Stacking: 126-band mosaic aligned with SAR reference.
  - Country-wide Greedy Search: Automated discovery of all S1/S2 orbits for an entire country.

Execution Examples:
  # 1. Full automated pipeline for an entire country with explicit agricultural season dates:
  python run_s2_preprocessor.py --country PT -s 2024-10-15 -e 2025-09-15 --stage A

  # 2. Full automated pipeline for a single orbit with custom dates:
  python run_s2_preprocessor.py --track PT/orbit_81 -s 2024-10-15 -e 2025-09-15 --stage A

  # 3. Force downloading directly from Copernicus Data Space (CDSE API):
  python run_s2_preprocessor.py --country PT --source cdse -s 2024-10-15 -e 2025-09-15 --stage A

  # 4. Force local extraction on CREODIAS cloud (/eodata or Y: drive):
  python run_s2_preprocessor.py --country PT --source creodias -s 2024-10-15 -e 2025-09-15 --stage A

  # 5. Run only individual stages:
  python run_s2_preprocessor.py --track PT/orbit_81 -s 2024-10-15 -e 2025-09-15 --stage 1  # Ingestion & SCL Cloud Masking only
  python run_s2_preprocessor.py --track PT/orbit_81 -s 2024-10-15 -e 2025-09-15 --stage 2  # Synthetic DOY Interpolation only
  python run_s2_preprocessor.py --track PT/orbit_81 -s 2024-10-15 -e 2025-09-15 --stage 3  # Mosaicking & BigTIFF Stacking only

  # 6. Interactive English CLI setup wizard (prompts for dates and orbits):
  python run_s2_preprocessor.py
================================================================================
"""

import argparse
import datetime
import importlib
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
from pathlib import Path
from typing import Optional, List, Dict, Union

# Ensure local and modules imports work cleanly
script_dir = Path(__file__).resolve().parent
modules_dir = script_dir / "modules"
for p in [script_dir, modules_dir]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

_PROJECT_ROOT = script_dir.parent
BASE_DIR = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))
AUX_DIR = Path(os.environ.get("AIML_AUX_DIR", str(_PROJECT_ROOT / "auxiliary_files")))
DEFAULT_ENABLE_WHITTAKER = True
DEFAULT_WHITTAKER_LAMBDA = 15.0
try:
    _cfg_path = script_dir / "config_s2.json"
    if _cfg_path.exists():
        with open(_cfg_path, "r", encoding="utf-8") as _f:
            _cfg_data = json.load(_f)
            if "paths" in _cfg_data:
                if "AIML_WORKING_DIR" not in os.environ and "working_dir" in _cfg_data["paths"]:
                    BASE_DIR = Path(_cfg_data["paths"]["working_dir"])
                if "AIML_AUX_DIR" not in os.environ and "aux_dir" in _cfg_data["paths"]:
                    AUX_DIR = Path(_cfg_data["paths"]["aux_dir"])
            if "whittaker_smoothing" in _cfg_data and isinstance(_cfg_data["whittaker_smoothing"], dict):
                DEFAULT_ENABLE_WHITTAKER = bool(_cfg_data["whittaker_smoothing"].get("enabled", True))
                DEFAULT_WHITTAKER_LAMBDA = float(_cfg_data["whittaker_smoothing"].get("lambda", 15.0))
except Exception:
    pass
os.environ.setdefault("AIML_WORKING_DIR", str(BASE_DIR))
os.environ.setdefault("AIML_AUX_DIR", str(AUX_DIR))
DEFAULT_DOYS = [80, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287]

REGIONAL_DOYS = {
    'CONTINENTAL_CENTRAL': [80, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287],
    'TRANSITIONAL_FR': [55, 70, 85, 105, 119, 132, 146, 161, 175, 189, 203, 217, 231, 252, 273, 287],
    'MEDITERRANEAN': [45, 65, 85, 105, 120, 135, 150, 165, 180, 200, 220, 240, 260, 280],
    'NORTHERN': [105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300]
}


def get_regional_doys_for_country(country_code: str) -> List[int]:
    """Returns optimal phenological DOY sequence for specified country."""
    c = country_code.upper()
    if c == 'FR':
        return REGIONAL_DOYS['TRANSITIONAL_FR']
    elif c in {'PT', 'ES', 'IT', 'EL', 'GR', 'CY', 'MT', 'HR', 'AL', 'TR', 'ME', 'MK'}:
        return REGIONAL_DOYS['MEDITERRANEAN']
    elif c in {'SE', 'FI', 'EE', 'LT', 'LV', 'NO', 'IS'}:
        return REGIONAL_DOYS['NORTHERN']
    return REGIONAL_DOYS['CONTINENTAL_CENTRAL']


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


def safe_exists(p) -> bool:
    """Safely check if path exists, catching OSError (including Errno 5 / EIO on FUSE/s3fs mounts)."""
    if p is None:
        return False
    try:
        return Path(p).exists()
    except OSError:
        return False
    except Exception:
        return False


def safe_is_dir(p) -> bool:
    """Safely check if path is a directory, catching OSError."""
    if p is None:
        return False
    try:
        return Path(p).is_dir()
    except OSError:
        return False
    except Exception:
        return False


def detect_s2_source(
    start_date: Optional[Union[datetime.date, str]] = None,
    end_date: Optional[Union[datetime.date, str]] = None
) -> str:
    """
    Auto-detects whether CREODIAS local mount is available or CDSE API should be used.
    Checks if the requested year(s) exist and are accessible under /eodata/Sentinel-2/MSI/L2A/{year}
    (or under local S2_REPO_PATH). If any requested year is missing, unreadable, or contains
    broken mount points on /eodata, defaults to "cdse".
    """
    local_repo_str = os.environ.get(
        "S2_REPO_PATH",
        "/eodata/Sentinel-2/MSI/L2A" if (os.name != "nt" or safe_exists("/eodata")) else r"Y:\Sentinel-2\MSI\L2A"
    )
    local_repo = Path(local_repo_str)
    eodata_repo = Path("/eodata/Sentinel-2/MSI/L2A")

    # Determine years to check
    years_to_check = set()
    for d in (start_date, end_date):
        if d is not None:
            if isinstance(d, str):
                try:
                    d = datetime.datetime.strptime(d.strip(), "%Y-%m-%d").date()
                except Exception:
                    d = None
            if isinstance(d, (datetime.date, datetime.datetime)):
                years_to_check.add(d.year)

    if start_date and end_date:
        try:
            s_d = datetime.datetime.strptime(start_date.strip(), "%Y-%m-%d").date() if isinstance(start_date, str) else start_date
            e_d = datetime.datetime.strptime(end_date.strip(), "%Y-%m-%d").date() if isinstance(end_date, str) else end_date
            if isinstance(s_d, (datetime.date, datetime.datetime)) and isinstance(e_d, (datetime.date, datetime.datetime)):
                for y in range(min(s_d.year, e_d.year), max(s_d.year, e_d.year) + 1):
                    years_to_check.add(y)
        except Exception:
            pass

    if not years_to_check:
        curr_year = datetime.date.today().year
        years_to_check = {curr_year, curr_year - 1}

    def _year_accessible(base_dir: Path, year: int) -> bool:
        y_dir = base_dir / str(year)
        try:
            if not y_dir.is_dir():
                return False
            # On CREODIAS local storage (/eodata or Y: drive), Sentinel-2 L2A is not available on disk for year >= 2025
            base_str = str(base_dir).lower()
            if year >= 2025 and (base_str.startswith("/eodata") or base_str.startswith("y:") or "sentinel-2" in base_str):
                return False
            entries = os.listdir(str(y_dir))
            if not entries:
                return False
            # Probe a sample entry inside y_dir to ensure files are actually readable and not broken FUSE stubs
            for m in sorted(entries):
                m_dir = y_dir / m
                if m_dir.is_dir():
                    days = os.listdir(str(m_dir))
                    if days:
                        first_day = m_dir / sorted(days)[0]
                        if first_day.is_dir():
                            safes = os.listdir(str(first_day))
                            if safes:
                                (first_day / safes[0]).stat()
                                return True
            return False
        except (OSError, Exception):
            return False

    for base in [local_repo, eodata_repo]:
        try:
            if safe_is_dir(base):
                if all(_year_accessible(base, y) for y in sorted(years_to_check)):
                    return "creodias"
        except (OSError, Exception):
            continue

    return "cdse"


def discover_country_orbits(country_code: str) -> List[int]:
    """Finds existing orbit folders or falls back to optimal greedy orbit registry."""
    c_up = country_code.upper()
    found = set()
    cand_bases = [BASE_DIR]
    if os.name == "nt":
        cand_bases.append(Path(r"D:/AIML_CropMapper_Cloud/workingDir"))
    for b in cand_bases:
        c_dir = b / c_up
        if c_dir.exists():
            for d in c_dir.glob("orbit_*"):
                m = re.search(r'orbit_(\d+)', d.name)
                if m:
                    found.add(int(m.group(1)))
    if found:
        return sorted(list(found))
    if c_up in COUNTRY_ORBITS and COUNTRY_ORBITS[c_up]:
        return list(COUNTRY_ORBITS[c_up])
    greedy_json = Path(__file__).resolve().parent.parent / "auxiliary_files" / "country_optimal_greedy_orbits_clean.json"
    if greedy_json.exists():
        try:
            with open(greedy_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if c_up in data and data[c_up].get("orbits"):
                    return list(data[c_up]["orbits"])
        except Exception:
            pass
    return []


class Sentinel2Pipeline:
    def __init__(
        self,
        country: str,
        orbit: Optional[int] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: str = "auto",
        cloud_cover: float = 80.0,
        doys: Optional[List[int]] = None,
        threads: int = 8,
        overwrite: bool = False,
        enable_whittaker: Optional[bool] = None,
        whittaker_lambda: Optional[float] = None
    ):
        self.country = country.upper()
        self.orbit = orbit
        self.start_date_str = start_date
        self.end_date_str = end_date
        self.start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d").date() if start_date else None
        self.end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else None
        self.cloud_cover = cloud_cover
        if doys is None or doys == DEFAULT_DOYS:
            self.doys = get_regional_doys_for_country(self.country)
            logging.info(f"Auto-selected regional DOY phenological profile for {self.country}: {self.doys}")
        else:
            self.doys = doys
        self.threads = threads
        self.overwrite = overwrite
        if enable_whittaker is None:
            self.enable_whittaker = DEFAULT_ENABLE_WHITTAKER
        elif isinstance(enable_whittaker, str):
            self.enable_whittaker = enable_whittaker.strip().lower() in ("true", "1", "yes", "y", "t")
        else:
            self.enable_whittaker = bool(enable_whittaker)

        if whittaker_lambda is None:
            self.whittaker_lambda = DEFAULT_WHITTAKER_LAMBDA
        else:
            self.whittaker_lambda = float(whittaker_lambda)
        self.source_mode = source
        self.source = detect_s2_source(self.start_date, self.end_date) if source == "auto" else source.lower()
        if source == "auto" and self.start_date and self.end_date:
            logging.info(f"Auto-detected Sentinel-2 data source: {self.source.upper()} for requested dates {self.start_date_str} to {self.end_date_str}")

        if self.orbit:
            self.track = f"{self.country}/orbit_{self.orbit}"
        else:
            self.track = f"{self.country} (All greedy orbits)"

    def prompt_dates(self):
        """Forces the user to enter valid start and end dates."""
        print("\n--- Mandatory Acquisition Dates Configuration ---")
        while True:
            s_input = input(" Enter acquisition start date [YYYY-MM-DD] (e.g. 2024-10-15): ").strip()
            try:
                self.start_date = datetime.datetime.strptime(s_input, "%Y-%m-%d").date()
                self.start_date_str = s_input
                break
            except ValueError:
                print(" [ERROR] Invalid date format! Please enter date as YYYY-MM-DD.")

        while True:
            e_input = input(" Enter acquisition end date [YYYY-MM-DD] (e.g. 2025-09-15): ").strip()
            try:
                self.end_date = datetime.datetime.strptime(e_input, "%Y-%m-%d").date()
                self.end_date_str = e_input
                break
            except ValueError:
                print(" [ERROR] Invalid date format! Please enter date as YYYY-MM-DD.")

        if getattr(self, "source_mode", "auto") == "auto":
            self.source = detect_s2_source(self.start_date, self.end_date)
            logging.info(f"Auto-detected Sentinel-2 data source: {self.source.upper()} for requested dates {self.start_date_str} to {self.end_date_str}")

    def stage_1_download_extract(self):
        """Stage 1: Download or Extract L2A bands with SCL cloud masking into shared country S2 pool."""
        if not self.start_date or not self.end_date:
            self.prompt_dates()

        logging.info(f"\n============================================================")
        logging.info(f" [Stage 1/3] Sentinel-2 L2A Ingestion & SCL Masking ({self.source.upper()})")
        logging.info(f" Track: {self.track} | Date range: {self.start_date_str} to {self.end_date_str}")
        logging.info(f"============================================================")

        orbits_to_run = [self.orbit] if self.orbit else discover_country_orbits(self.country)
        if orbits_to_run:
            for orb in orbits_to_run:
                if self.source == "creodias":
                    extract_mod = importlib.import_module("s2_extract_creodias")
                    extract_mod.process_orbit_creodias_s2(
                        country_code=self.country,
                        orbit_num=orb,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        max_cloud_cover=self.cloud_cover,
                        max_workers=self.threads
                    )
                else:
                    download_mod = importlib.import_module("s2_download_cdse")
                    download_mod.process_orbit_cdse_s2(
                        country_code=self.country,
                        orbit_num=orb,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        cloud_cover=self.cloud_cover,
                        max_workers=self.threads
                    )
        else:
            if self.source == "creodias":
                extract_mod = importlib.import_module("s2_extract_creodias")
                extract_mod.process_country_creodias_s2(
                    country_code=self.country,
                    start_date=self.start_date,
                    end_date=self.end_date,
                    max_cloud_cover=self.cloud_cover,
                    max_workers=self.threads
                )
            else:
                download_mod = importlib.import_module("s2_download_cdse")
                download_mod.process_country_cdse_s2(
                    country_code=self.country,
                    start_date=self.start_date,
                    end_date=self.end_date,
                    cloud_cover=self.cloud_cover,
                    max_workers=self.threads
                )

    def stage_2_time_series(self):
        """Stage 2: Synthetic DOY time-series interpolation across shared country S2 pool."""
        logging.info(f"\n============================================================")
        logging.info(f" [Stage 2/3] Sentinel-2 Synthetic DOY Time-Series Interpolation")
        logging.info(f" Track: {self.track} | Target DOYs: {len(self.doys)} dates")
        logging.info(f"============================================================")

        ts_mod = importlib.import_module("s2_time_series")
        if self.orbit:
            ts_mod.run_time_series_for_track(
                track=f"{self.country}/orbit_{self.orbit}",
                doys=self.doys,
                max_workers=self.threads,
                overwrite=self.overwrite,
                enable_whittaker=self.enable_whittaker,
                whittaker_lambda=self.whittaker_lambda
            )
        else:
            ts_mod.run_time_series(
                country=self.country,
                doys=self.doys,
                max_workers=self.threads,
                overwrite=self.overwrite,
                enable_whittaker=self.enable_whittaker,
                whittaker_lambda=self.whittaker_lambda
            )

    def stage_3_mosaic_stack(self):
        """Stage 3: Mosaicking from shared country S2 pool, S1 SAR grid matching and BigTIFF stacking."""
        logging.info(f"\n============================================================")
        logging.info(f" [Stage 3/3] Sentinel-2 Mosaicking, S1 Grid Matching & BigTIFF Stacking")
        logging.info(f" Track: {self.track}")
        logging.info(f"============================================================")

        mosaic_mod = importlib.import_module("s2_mosaic_stack")
        if self.orbit:
            track_name = f"{self.country}/orbit_{self.orbit}"
            mosaic_mod.mosaic_stack_clip_single_track(
                track=track_name,
                country_code=self.country,
                target_epsg=3857,
                doys=self.doys,
                max_workers=self.threads,
                overwrite=self.overwrite,
                build_overviews=True
            )
        else:
            mosaic_mod.mosaic_stack_clip_s2(
                country=self.country,
                target_epsg=3857,
                doys=self.doys,
                max_workers=self.threads,
                overwrite=self.overwrite,
                build_overviews=True
            )

    def run_all(self):
        """Executes all 3 stages sequentially per orbit."""
        if not self.start_date or not self.end_date:
            self.prompt_dates()
        if self.orbit is None:
            orbits = discover_country_orbits(self.country)
            if orbits:
                logging.info(f"\n>>> Processing country {self.country} per-orbit across {len(orbits)} orbit(s): {orbits} <<<")
                for orb in orbits:
                    track_name = f"{self.country}/orbit_{orb}"
                    track_dir = BASE_DIR / track_name
                    if not self.overwrite:
                        s2_stacks = list((track_dir / "1_input_stacks").glob("*_S2_timeseries.tif"))
                        if s2_stacks and any(s.stat().st_size > 1024 * 1024 * 1024 for s in s2_stacks):
                            complete_stack = next(s for s in s2_stacks if s.stat().st_size > 1024 * 1024 * 1024)
                            logging.info(f"\n[SKIP] Sentinel-2 stack already exists for {track_name}: {complete_stack.name} ({complete_stack.stat().st_size / (1024**3):.1f} GB). Skipping orbit {orb}.")
                            continue

                    sub_pipe = Sentinel2Pipeline(
                        country=self.country,
                        orbit=orb,
                        start_date=self.start_date_str,
                        end_date=self.end_date_str,
                        source=self.source,
                        cloud_cover=self.cloud_cover,
                        doys=self.doys,
                        threads=self.threads,
                        overwrite=self.overwrite,
                        enable_whittaker=self.enable_whittaker,
                        whittaker_lambda=self.whittaker_lambda
                    )
                    sub_pipe.stage_1_download_extract()
                    sub_pipe.stage_2_time_series()
                    sub_pipe.stage_3_mosaic_stack()
                logging.info(f"\n[SUCCESS] Sentinel-2 per-orbit preprocessing pipeline completed successfully for {self.country} ({orbits})!")
                return
        self.stage_1_download_extract()
        self.stage_2_time_series()
        self.stage_3_mosaic_stack()
        logging.info(f"\n[SUCCESS] Sentinel-2 preprocessing pipeline completed successfully for {self.track}!")


def interactive_menu(pipeline: Sentinel2Pipeline):
    while True:
        range_str = f"{pipeline.start_date_str} to {pipeline.end_date_str}" if (pipeline.start_date and pipeline.end_date) else "[NOT SET - REQUIRED]"
        whitt_status = f"ENABLED (lambda={pipeline.whittaker_lambda})" if pipeline.enable_whittaker else "DISABLED"
        menu_text = f"""
============================================================
 Sentinel-2 Multi-Temporal Preprocessing Pipeline
 Track     : {pipeline.track}
 Source    : [{pipeline.source.upper()}] (CREODIAS local / CDSE API)
 Range     : {range_str}
 Whittaker : {whitt_status}
============================================================
 [1] Stage 1: Ingestion & SCL cloud masking ({pipeline.source.upper()})
 [2] Stage 2: Multi-temporal synthetic DOY interpolation ({len(pipeline.doys)} dates)
 [3] Stage 3: Mosaicking, S1 grid matching & 126-band BigTIFF stack
 -----------------------------------------------------------
 [D] Change / Enter Acquisition Dates
 [S] Switch data source (Toggle: CREODIAS <-> CDSE)
 [W] Toggle Whittaker temporal smoothing
 [A] Run all stages automatically (1 -> 2 -> 3)
 [Q] Quit
============================================================
 Enter choice: """
        try:
            choice = input(menu_text).strip().upper()
            if choice == '1': pipeline.stage_1_download_extract()
            elif choice == '2': pipeline.stage_2_time_series()
            elif choice == '3': pipeline.stage_3_mosaic_stack()
            elif choice == 'D': pipeline.prompt_dates()
            elif choice == 'S':
                pipeline.source = 'cdse' if pipeline.source == 'creodias' else 'creodias'
                print(f"\n    Data source switched to: {pipeline.source.upper()}")
            elif choice == 'W':
                pipeline.enable_whittaker = not pipeline.enable_whittaker
                print(f"\n    Whittaker smoothing is now: {'ENABLED' if pipeline.enable_whittaker else 'DISABLED'}")
            elif choice == 'A': pipeline.run_all()
            elif choice == 'Q': break
        except (KeyboardInterrupt, EOFError):
            print("\nExiting pipeline.")
            break


def interactive_setup_wizard():
    """Interactive CLI wizard shown when run_s2_preprocessor.py is called without arguments."""
    print("""
============================================================
 AIML CropMapper Cloud - Sentinel-2 Optical Preprocessor Wizard
============================================================""")

    # Step 1: Discover tracks
    tracks = []
    if BASE_DIR.exists():
        for c_dir in sorted(BASE_DIR.iterdir()):
            if c_dir.is_dir() and len(c_dir.name) in [2, 3]:
                for orb_dir in sorted(c_dir.glob("orbit_*")):
                    if orb_dir.is_dir():
                        tracks.append(f"{c_dir.name}/{orb_dir.name}")

    selected_track = None
    selected_country = None
    selected_orbit = None

    if tracks:
        print(" Discovered tracks in working directory:")
        for idx, t in enumerate(tracks, 1):
            print(f"  [{idx}] {t}")
        print("  [C] Enter custom track (e.g. PL/orbit_22)")
        print("  [N] Process entire country (e.g. NL, PL, FR)")
        print("  [Q] Quit")
        choice = input("\n Select track or option [1-%d/C/N/Q] (default: 1): " % len(tracks)).strip().upper()
        if choice == 'Q': return
        elif choice == 'C':
            selected_track = input(" Enter track identifier (e.g. NL/orbit_88): ").strip()
        elif choice == 'N':
            selected_country = input(" Enter country code (e.g. NL, PL, FR): ").strip().upper()
        elif choice.isdigit() and 1 <= int(choice) <= len(tracks):
            selected_track = tracks[int(choice) - 1]
        else:
            selected_track = tracks[0]
    else:
        val = input(" Enter track (e.g. NL/orbit_88) or country (e.g. NL): ").strip()
        if '/' in val:
            selected_track = val
        else:
            selected_country = val.upper()

    if selected_track:
        parts = selected_track.replace('\\', '/').split('/')
        selected_country = parts[0].upper()
        if len(parts) > 1:
            m = re.search(r'orbit_(\d+)', parts[1])
            if m:
                selected_orbit = int(m.group(1))

    # Step 2: Select Source
    detected = detect_s2_source()
    print(f"""
============================================================
 Select Data Ingestion Source:
  [1] Auto-detect (Current: {detected.upper()})
  [2] CREODIAS Local Storage (/eodata or Y: drive)
  [3] Copernicus Data Space Ecosystem API (CDSE download)
============================================================""")
    src_choice = input(" Enter choice [1-3] (default: 1): ").strip()
    sources = {'1': 'auto', '2': 'creodias', '3': 'cdse'}
    source = sources.get(src_choice, 'auto')

    # Step 3: Date Range (Forced input, no hidden defaults)
    print("\n--- Mandatory Acquisition Dates Configuration ---")
    while True:
        start_date = input(" Enter acquisition start date [YYYY-MM-DD] (e.g. 2024-10-15): ").strip()
        try:
            datetime.datetime.strptime(start_date, "%Y-%m-%d")
            break
        except ValueError:
            print(" [ERROR] Invalid date format! You must provide a valid date formatted as YYYY-MM-DD.")

    while True:
        end_date = input(" Enter acquisition end date [YYYY-MM-DD] (e.g. 2025-09-15): ").strip()
        try:
            datetime.datetime.strptime(end_date, "%Y-%m-%d")
            break
        except ValueError:
            print(" [ERROR] Invalid date format! You must provide a valid date formatted as YYYY-MM-DD.")

    pipeline = Sentinel2Pipeline(
        country=selected_country,
        orbit=selected_orbit,
        start_date=start_date,
        end_date=end_date,
        source=source,
        enable_whittaker=DEFAULT_ENABLE_WHITTAKER,
        whittaker_lambda=DEFAULT_WHITTAKER_LAMBDA
    )
    interactive_menu(pipeline)


def main():
    parser = argparse.ArgumentParser(
        description="Unified Sentinel-2 Multi-Temporal Preprocessing Pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch interactive wizard (zero arguments):
  python run_s2_preprocessor.py

  # Single orbit automated run:
  python run_s2_preprocessor.py --track NL/orbit_88 -s 2024-10-15 -e 2025-09-15 --stage A

  # Entire country automated run:
  python run_s2_preprocessor.py --country NL -s 2024-10-15 -e 2025-09-15 --stage A

  # Entire country automated run with Whittaker temporal smoothing:
  python run_s2_preprocessor.py --country IE --source cdse -s 2025-02-15 -e 2025-09-15 --enable_whittaker --whittaker_lambda 15.0 --stage A
"""
    )
    parser.add_argument('-t', '--track', default=None, help="Track identifier (e.g. NL/orbit_88, PL/orbit_22)")
    parser.add_argument('-c', '--country', default=None, help="Country code (e.g. NL, PL, FR, PT, ES, DE)")
    parser.add_argument('-o', '--orbit', type=int, default=None, help="Specific relative orbit number")
    parser.add_argument('--stage', default=None, choices=['A', '1', '2', '3'], help="Stage to execute: 'A' (all), '1' (ingest), '2' (time series), '3' (stack)")
    parser.add_argument('--source', default='auto', choices=['auto', 'creodias', 'cdse'], help="Data source: 'auto' (detect local), 'creodias', 'cdse' (default: auto)")
    parser.add_argument('-s', '--start_date', default=None, help="Acquisition start date (YYYY-MM-DD, required for Stage 1/A)")
    parser.add_argument('-e', '--end_date', default=None, help="Acquisition end date (YYYY-MM-DD, required for Stage 1/A)")
    parser.add_argument('--cloud_cover', type=float, default=80.0, help="Max scene cloud cover percentage (default: 80.0)")
    parser.add_argument('--doys', nargs='+', type=int, default=None, help="Target DOYs list (default: auto-detected regional profile)")
    parser.add_argument('--threads', type=int, default=8, help="Worker threads for parallel processing (default: 8)")
    parser.add_argument('--overwrite', action='store_true', help="Force re-generation of existing intermediate and final stacks")
    parser.add_argument('--enable_whittaker', dest='whittaker', action='store_true', help=f"Enable Whittaker smoothing across DOYs (default: {DEFAULT_ENABLE_WHITTAKER})")
    parser.add_argument('--no_whittaker', dest='whittaker', action='store_false', help="Disable Whittaker smoothing")
    parser.set_defaults(whittaker=DEFAULT_ENABLE_WHITTAKER)
    parser.add_argument('--whittaker_lambda', type=float, default=DEFAULT_WHITTAKER_LAMBDA, help=f"Smoothing penalty lambda for Whittaker (default: {DEFAULT_WHITTAKER_LAMBDA})")

    args = parser.parse_args()

    # Zero arguments: open interactive wizard!
    if not args.track and not args.country and not args.stage:
        interactive_setup_wizard()
        return

    country = args.country
    orbit = args.orbit
    if args.track:
        norm_track = args.track.replace('\\', '/')
        parts = norm_track.split('/')
        country = parts[0].upper()
        if len(parts) > 1:
            m = re.search(r'orbit_(\d+)', parts[1])
            if m:
                orbit = int(m.group(1))

    if not country:
        parser.error("Either --track (-t) or --country (-c) must be specified.")

    # Validate mandatory dates for Stage 1 and Stage A
    if args.stage in ['A', '1'] and (not args.start_date or not args.end_date):
        parser.error("Start date (-s/--start_date) and end date (-e/--end_date) in format YYYY-MM-DD are required when running Stage 1 or All stages.")

    pipeline = Sentinel2Pipeline(
        country=country,
        orbit=orbit,
        start_date=args.start_date,
        end_date=args.end_date,
        source=args.source,
        cloud_cover=args.cloud_cover,
        doys=args.doys,
        threads=args.threads,
        overwrite=args.overwrite,
        enable_whittaker=args.whittaker,
        whittaker_lambda=args.whittaker_lambda
    )

    if args.stage is None:
        interactive_menu(pipeline)
    else:
        stage_choice = args.stage.strip().upper()
        if stage_choice == 'A': pipeline.run_all()
        elif stage_choice == '1': pipeline.stage_1_download_extract()
        elif stage_choice == '2': pipeline.stage_2_time_series()
        elif stage_choice == '3': pipeline.stage_3_mosaic_stack()


if __name__ == '__main__':
    main()
