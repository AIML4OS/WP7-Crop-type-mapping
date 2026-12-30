#!/usr/bin/env python
import os
import re
import subprocess
import pathlib
import argparse
import logging
import shutil
import sys
from datetime import datetime

# How to run the script:
# python 2_coregistration.py -t PL/orbit_12
# python 2_coregistration.py -t FR/orbit_8 FR/orbit_81 FR/orbit_110


# ================= CONFIGURATION =================
# Using your CURRENT working paths
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
GPT_EXE = os.environ.get("SNAP_GPT_EXE", r"D:/Program Files/esa-snap/bin/gpt.exe")
BASE_DIR = os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs"))
WORKING_DIR = BASE_DIR
AUXDATA_PATH = os.environ.get("SNAP_AUXDATA_PATH", r"C:/Users/Administrator/.snap/auxdata")

# Correct EPSG:3857 WKT for SNAP (From your old script)
MAP_PROJECTION = '''PROJCS["WGS 84 / Pseudo-Mercator",
  GEOGCS["WGS 84",
    DATUM["World Geodetic System 1984",
      SPHEROID["WGS 84",6378137.0,298.257223563,AUTHORITY["EPSG","7030"]],
      AUTHORITY["EPSG","6326"]],
    PRIMEM["Greenwich",0.0,AUTHORITY["EPSG","8901"]],
    UNIT["degree",0.017453292519943295],
    AXIS["Geodetic longitude",EAST],
    AXIS["Geodetic latitude",NORTH],
    AUTHORITY["EPSG","4326"]],
  PROJECTION["Popular Visualisation Pseudo Mercator",AUTHORITY["EPSG","1024"]],
  PARAMETER["semi_minor",6378137.0],
  PARAMETER["latitude_of_origin",0.0],
  PARAMETER["central_meridian",0.0],
  PARAMETER["scale_factor",1.0],
  PARAMETER["false_easting",0.0],
  PARAMETER["false_northing",0.0],
  UNIT["m",1.0],
  AXIS["Easting",EAST],
  AXIS["Northing",NORTH],
  AUTHORITY["EPSG","3857"]]'''


# ================= HELPERS =================

def format_date(date_str):
    """Converts YYYYMMDD to DDMonYYYY (e.g., 20241022 -> 22Oct2024) for SNAP band naming."""
    try:
        dt = datetime.strptime(date_str, "%Y%m%d")
        return dt.strftime("%d%b%Y")
    except Exception:
        return date_str


def extract_date(filename):
    """Finds the first 8-digit number in the filename."""
    m = re.search(r'(\d{8})', os.path.basename(filename))
    return m.group(1) if m else "00000000"


def run_gpt(xml_path):
    """Executes SNAP GPT."""
    cmd = [GPT_EXE, f"-DAuxDataPath={AUXDATA_PATH}", '-q', '4', str(xml_path)]
    logging.info(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logging.error("GPT Processing Failed!")
        logging.error(e.stderr)
        return False


def get_bands_from_dim(dim_path, pol):
    """
    Parses the BEAM-DIMAP .dim XML file and extracts all band names
    corresponding to the specified polarization ('VH' or 'VV'),
    sorted chronologically.
    """
    import xml.etree.ElementTree as ET
    try:
        tree = ET.parse(str(dim_path))
        root = tree.getroot()
        all_bands = [b.find('BAND_NAME').text for b in root.findall('.//Spectral_Band_Info')]
        
        # Filter by polarization
        pol_pattern = f"_{pol}_"
        filtered_bands = [b for b in all_bands if pol_pattern in b]
        
        # Sort chronologically by parsing date from band name
        def parse_band_date(band_name):
            m = re.search(r"_(\d{2}[A-Za-z]{3}\d{4})(?:_|$)", band_name)
            if m:
                try:
                    return datetime.strptime(m.group(1), "%d%b%Y")
                except ValueError:
                    pass
            return datetime.min
            
        filtered_bands.sort(key=parse_band_date)
        return filtered_bands
    except Exception as e:
        logging.error(f"Error parsing .dim file {dim_path}: {e}")
        return []


# ================= XML TEMPLATES =================

# Stage 1: Coregistration (Wrap)
# Uses ProductSet-Reader -> CreateStack -> Cross-Correlation -> Warp
TEMPLATE_WRAP = r'''<graph id="Graph">
  <version>1.0</version>
  <node id="ProductSet-Reader">
    <operator>ProductSet-Reader</operator>
    <sources/>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <fileList>{file_list}</fileList>
    </parameters>
  </node>
  <node id="CreateStack">
    <operator>CreateStack</operator>
    <sources>
      <sourceProduct refid="ProductSet-Reader"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <masterBands/>
      <sourceBands/>
      <resamplingType>NONE</resamplingType>
      <extent>Master</extent>
      <initialOffsetMethod>Product Geolocation</initialOffsetMethod>
    </parameters>
  </node>
  <node id="Cross-Correlation">
    <operator>Cross-Correlation</operator>
    <sources>
      <sourceProduct refid="CreateStack"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <numGCPtoGenerate>2000</numGCPtoGenerate>
      <coarseRegistrationWindowWidth>128</coarseRegistrationWindowWidth>
      <coarseRegistrationWindowHeight>128</coarseRegistrationWindowHeight>
      <rowInterpFactor>2</rowInterpFactor>
      <columnInterpFactor>2</columnInterpFactor>
      <maxIteration>10</maxIteration>
      <gcpTolerance>0.5</gcpTolerance>
      <applyFineRegistration>true</applyFineRegistration>
      <inSAROptimized>true</inSAROptimized>
      <fineRegistrationWindowWidth>32</fineRegistrationWindowWidth>
      <fineRegistrationWindowHeight>32</fineRegistrationWindowHeight>
      <fineRegistrationWindowAccAzimuth>16</fineRegistrationWindowAccAzimuth>
      <fineRegistrationWindowAccRange>16</fineRegistrationWindowAccRange>
      <fineRegistrationOversampling>16</fineRegistrationOversampling>
      <coherenceWindowSize>3</coherenceWindowSize>
      <coherenceThreshold>0.6</coherenceThreshold>
      <useSlidingWindow>false</useSlidingWindow>
      <computeOffset>true</computeOffset>
      <onlyGCPsOnLand>false</onlyGCPsOnLand>
    </parameters>
  </node>
  <node id="Warp">
    <operator>Warp</operator>
    <sources>
      <sourceProduct refid="Cross-Correlation"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <rmsThreshold>0.05</rmsThreshold>
      <warpPolynomialOrder>1</warpPolynomialOrder>
      <interpolationMethod>Cubic convolution (6 points)</interpolationMethod>
      <demRefinement>false</demRefinement>
      <demName>SRTM 3Sec</demName>
      <excludeMaster>false</excludeMaster>
    </parameters>
  </node>
  <node id="WriteWrap">
    <operator>Write</operator>
    <sources>
      <sourceProduct refid="Warp"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <file>{wrapped_file}</file>
      <formatName>BEAM-DIMAP</formatName>
    </parameters>
  </node>
</graph>'''

# Stage 2 & 3: EXACT PIPELINE FROM OLD SCRIPT
# Read -> MTSF -> TC -> Lin2dB -> Speckle(Median) -> Write
TEMPLATE_FILTER_TC_FULL = r'''<graph id="Graph">
  <version>1.0</version>
  <node id="Read">
    <operator>Read</operator>
    <sources/>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <useAdvancedOptions>true</useAdvancedOptions>
      <file>{wrapped_file}</file>
      <copyMetadata>true</copyMetadata>
      <bandNames>{band_names}</bandNames>
      <maskNames/>
    </parameters>
  </node>
  <node id="Multi-Temporal-Speckle-Filter">
    <operator>Multi-Temporal-Speckle-Filter</operator>
    <sources>
      <sourceProduct refid="Read"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <sourceBands>{band_names}</sourceBands>
      <filter>Lee Sigma</filter>
    </parameters>
  </node>
  <node id="Terrain-Correction">
    <operator>Terrain-Correction</operator>
    <sources>
      <sourceProduct refid="Speckle-Filter"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <demName>Copernicus 30m Global DEM</demName>
      <externalDEMFile/>
      <externalDEMNoDataValue>0.0</externalDEMNoDataValue>
      <externalDEMApplyEGM>true</externalDEMApplyEGM>
      <demResamplingMethod>BILINEAR_INTERPOLATION</demResamplingMethod>
      <imgResamplingMethod>BILINEAR_INTERPOLATION</imgResamplingMethod>
      <pixelSpacingInMeter>10.0</pixelSpacingInMeter>
      <pixelSpacingInDegree>8.983152841195215E-5</pixelSpacingInDegree>
      <mapProjection>{map_projection}</mapProjection>
    </parameters>
  </node>
  <node id="LinearToFromdB">
    <operator>LinearToFromdB</operator>
    <sources>
        <sourceProduct refid="Terrain-Correction"/>
    </sources>
  </node>
  <node id="Speckle-Filter">
    <operator>Speckle-Filter</operator>
    <sources>
        <sourceProduct refid="Multi-Temporal-Speckle-Filter"/>
    </sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <filter>Median</filter>
    </parameters>
  </node>
  <node id="Write">
    <operator>Write</operator>
    <sources><sourceProduct refid="LinearToFromdB"/></sources>
    <parameters class="com.bc.ceres.binding.dom.XppDomElement">
      <file>{output_file}</file>
      <formatName>BEAM-DIMAP</formatName>
    </parameters>
  </node>
</graph>'''


# ================= LOGIC =================

def process_wrap(files_with_dates, wrapped_file, track_dir):
    logging.info(">>> PROGRESS: [33%] Starting Stage 1/3: Coregistration (Wrapping) <<<")
    xml_path = track_dir / 'wrap.xml'

    # Use ProductSet-Reader logic from old script
    file_list_str = ','.join(str(f[0]).replace('\\', '/') for f in files_with_dates)

    xml_content = TEMPLATE_WRAP.format(
        file_list=file_list_str,
        wrapped_file=str(wrapped_file).replace('\\', '/')
    )

    xml_path.write_text(xml_content, encoding='utf-8')
    success = run_gpt(xml_path)

    if success:
        xml_path.unlink(missing_ok=True)
    return success


def process_polarization(wrapped_file, output_file, track_dir, band_names, pol):
    if pol == 'VH':
        logging.info(">>> PROGRESS: [66%] Starting Stage 2/3: Processing VH Polarization <<<")
    else:
        logging.info(">>> PROGRESS: [100%] Starting Stage 3/3: Processing VV Polarization <<<")

    xml_path = track_dir / f'{pol.lower()}.xml'

    # Using the full old-script pipeline
    xml_content = TEMPLATE_FILTER_TC_FULL.format(
        wrapped_file=str(wrapped_file).replace('\\', '/'),
        band_names=band_names,
        map_projection=MAP_PROJECTION,
        output_file=str(output_file).replace('\\', '/')
    )

    xml_path.write_text(xml_content, encoding='utf-8')
    success = run_gpt(xml_path)

    if success:
        xml_path.unlink(missing_ok=True)
    return success


def run_full_processing(selected_tracks, overwrite=False):
    work_dir = pathlib.Path(BASE_DIR)

    for track in selected_tracks:
        logging.info(f"\n=== Processing Track: {track} ===")
        track_dir = work_dir / track
        slice_folder = track_dir / 'slice_assembly'
        wrapped_folder = track_dir / 'wrapped'
        existing_wrapped = list(wrapped_folder.glob('wrapped_*.dim')) if wrapped_folder.exists() else []
        valid_existing_wrapped = [w for w in existing_wrapped if w.with_suffix('.data').is_dir()]

        if valid_existing_wrapped and not overwrite:
            wrapped_file = valid_existing_wrapped[0]
            m = re.search(r'wrapped_(\d{8})_(\d{8})', wrapped_file.name)
            if m:
                first_date = m.group(1)
                last_date = m.group(2)
            else:
                first_date = "20241015"
                last_date = "20250915"
            run_wrap = False
            logging.info(f"Existing wrapped stack found: {wrapped_file.name}. Skipping Stage 1.")
        else:
            if not slice_folder.exists():
                logging.warning(f"No slice_assembly folder or valid wrapped file for {track}. Skipping.")
                continue

            input_files = sorted(slice_folder.glob('*.dim'))
            valid_files = []
            for f in input_files:
                data_d = f.with_suffix('.data')
                if f.exists() and data_d.is_dir():
                    imgs = list(data_d.glob('*.img'))
                    if imgs and all(im.stat().st_size > 1024 for im in imgs):
                        valid_files.append(f)
                    else:
                        logging.warning(f"Purging damaged/incomplete slice product: {f.name}")
                        f.unlink(missing_ok=True)
                        shutil.rmtree(data_d, ignore_errors=True)
                else:
                    logging.warning(f"Purging slice missing .data folder: {f.name}")
                    f.unlink(missing_ok=True)
                    shutil.rmtree(data_d, ignore_errors=True)

            if len(valid_files) < 2:
                logging.warning(f"Not enough valid slice files in {track}. Found {len(valid_files)}, needs at least 2.")
                continue

            files_with_dates = []
            for f in valid_files:
                d_str = extract_date(f.name)
                files_with_dates.append((f, d_str))

            files_with_dates.sort(key=lambda x: x[1])
            first_date = files_with_dates[0][1]
            last_date = files_with_dates[-1][1]

            wrapped_folder.mkdir(exist_ok=True)
            wrapped_file = wrapped_folder / f"wrapped_{first_date}_{last_date}.dim"
            run_wrap = True

        out_folder = track_dir / 'S1_final_preprocessing'
        out_folder.mkdir(exist_ok=True)
        output_vh = out_folder / f"{last_date}_{first_date}_VH.dim"
        output_vv = out_folder / f"{last_date}_{first_date}_VV.dim"

        # --- STAGE 1: WRAPPING ---
        if run_wrap:
            if wrapped_file.exists() and wrapped_file.with_suffix('.data').is_dir() and overwrite:
                logging.info("Overwrite active: Deleting old wrapped file.")
                try:
                    if wrapped_file.exists(): wrapped_file.unlink()
                    data_dir = wrapped_file.with_suffix(".data")
                    if data_dir.exists(): shutil.rmtree(data_dir)
                except Exception as e:
                    logging.error(f"Failed to delete old file: {e}")

        if run_wrap:
            if not process_wrap(files_with_dates, wrapped_file, track_dir):
                logging.error("Wrapping failed. Stopping.")
                continue

        # Auto-clean slice_assembly once wrapped_file is ready
        slice_dir = track_dir / 'slice_assembly'
        if wrapped_file.exists() and wrapped_file.with_suffix('.data').is_dir() and slice_dir.exists():
            logging.info(f"Auto-cleanup: removing slice_assembly for {track} to free disk space (~250 GB)...")
            shutil.rmtree(str(slice_dir), ignore_errors=True)

        # Dynamic Band Discovery from wrapped DIM file to prevent index mismatch/swapped polarizations
        vh_bands = get_bands_from_dim(wrapped_file, 'VH')
        vv_bands = get_bands_from_dim(wrapped_file, 'VV')

        if not vh_bands or not vv_bands:
            logging.error("Failed to parse band names from wrapped .dim file. Stopping.")
            continue

        vh_band_str = ','.join(vh_bands)
        vv_band_str = ','.join(vv_bands)

        # --- STAGE 2: VH ---
        vh_data_dir = output_vh.with_suffix('.data')
        vh_valid = (
            output_vh.exists() and vh_data_dir.is_dir() and
            len(list(vh_data_dir.glob('*.img'))) >= len(vh_bands) and
            all(im.stat().st_size > 1024 for im in vh_data_dir.glob('*.img'))
        )
        if vh_valid and not overwrite:
            logging.info(f"VH product already exists and is complete ({len(vh_bands)} bands). Skipping Stage 2 VH.")
        else:
            if not process_polarization(wrapped_file, output_vh, track_dir, vh_band_str, 'VH'):
                logging.error("VH Processing failed.")

        # --- STAGE 3: VV ---
        vv_data_dir = output_vv.with_suffix('.data')
        vv_valid = (
            output_vv.exists() and vv_data_dir.is_dir() and
            len(list(vv_data_dir.glob('*.img'))) >= len(vv_bands) and
            all(im.stat().st_size > 1024 for im in vv_data_dir.glob('*.img'))
        )
        if vv_valid and not overwrite:
            logging.info(f"VV product already exists and is complete ({len(vv_bands)} bands). Skipping Stage 3 VV.")
        else:
            if not process_polarization(wrapped_file, output_vv, track_dir, vv_band_str, 'VV'):
                logging.error("VV Processing failed.")

        # Auto-clean wrapped directory once BOTH VH and VV are complete and verified
        vh_done = output_vh.exists() and vh_data_dir.is_dir() and len(list(vh_data_dir.glob('*.img'))) >= len(vh_bands)
        vv_done = output_vv.exists() and vv_data_dir.is_dir() and len(list(vv_data_dir.glob('*.img'))) >= len(vv_bands)
        if vh_done and vv_done and wrapped_folder.exists():
            logging.info(f"Auto-cleanup: removing wrapped folder for {track} to free disk space (~150-250 GB)...")
            shutil.rmtree(str(wrapped_folder), ignore_errors=True)

        logging.info(f"Finished {track}")


def process_track(track: str, overwrite: bool = False, engine: str = "python", target_epsg: int = 3857):
    """Programmatic API for single track coregistration."""
    track_clean = track.replace("\\", "/")
    parts = [p for p in track_clean.split("/") if p]
    if len(parts) >= 2 and parts[-1].startswith("orbit_"):
        country = parts[-2].upper()
        orbit = int(parts[-1].replace("orbit_", ""))
        process_orbit_coregistration(country=country, orbit=orbit, overwrite=overwrite, engine=engine, target_epsg=target_epsg)
    else:
        run_full_processing([track], overwrite=overwrite)


def process_orbit_coregistration(
    country: str,
    orbit: int,
    overwrite: bool = False,
    engine: str = "python",
    target_epsg: int = 3857,
):
    """Programmatic API for orbit coregistration supporting both Pure Python and SNAP."""
    c = country.upper()
    track = f"{c}/orbit_{orbit}"
    track_dir = pathlib.Path(WORKING_DIR) / track
    slice_dir = track_dir / "slice_assembly"

    has_python_tifs = slice_dir.exists() and len(list(slice_dir.glob("*.tif"))) > 0
    has_snap_dims = slice_dir.exists() and len(list(slice_dir.glob("*.dim"))) > 0

    use_python = (
        str(engine).lower() == "python"
        or (str(engine).lower() == "auto" and (has_python_tifs or not pathlib.Path(GPT_EXE).exists()))
    )
    if use_python and not (has_snap_dims and not has_python_tifs):
        try:
            from modules.s1_python_processor import process_orbit_coregistration_python
        except ImportError:
            from s1_python_processor import process_orbit_coregistration_python
        return process_orbit_coregistration_python(
            country=c,
            orbit=orbit,
            work_dir=pathlib.Path(WORKING_DIR),
            overwrite=overwrite,
            target_epsg=target_epsg,
        )
    else:
        return run_full_processing([track], overwrite=overwrite)


def main():
    parser = argparse.ArgumentParser(description="Sentinel-1 Multi-Temporal Coregistration (Stage 2)")
    parser.add_argument('-t', '--track', nargs='+', required=True, help="Track path(s) to process, e.g. PL/orbit_29")
    parser.add_argument('--engine', choices=['python', 'snap', 'auto'], default='python', help="Processing engine: 'python' (pure Python, default) or 'snap' (ESA SNAP GPT).")
    parser.add_argument('--overwrite', action='store_true', help="Force recreation of the coregistered stack.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')

    for tr in args.track:
        process_track(tr, overwrite=args.overwrite, engine=args.engine)


if __name__ == '__main__':
    main()