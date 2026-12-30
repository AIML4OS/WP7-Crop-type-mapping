#!/usr/bin/env python
"""
2_prepare_classification_samples.py
===================================
Universal Agricultural Crop Sample Point Generator from LPIS/Cadastral Vector Databases.

Reads parcel polygons (Shapefile, GeoPackage, GeoJSON, SQLite), filters micro-parcels,
standardizes crop labels, generates interior sampling points (representative points / centroids),
balances class counts, and outputs ready-to-train samples.shp and priors.json for the classifier.

Features:
  - Fast-path SQL-based streaming extraction for massive national GeoPackages (e.g. Dutch BRP 2.3M parcels, French RPG 9.7M parcels).
  - Built-in 18-class agricultural mapping for the Netherlands and 27-class mapping for Metropolitan France.
  - Adaptive negative buffering (10m -> 5m -> interior point) to eliminate boundary mixed pixels.
  - Generates synchronized samples.shp, samples_summary.csv, and priors.json.

Usage examples:
  # France (FR RPG 2025 dataset - 27 spatially stratified classes):
  python tools/2_prepare_classification_samples.py -c FR --input auxiliary_files/shapefiles_samples/FR/lpis_2025_fr.gpkg --crop_col crop_code --min_area_ha 0.2 --negative_buffer_m 10.0

  # Netherlands (NL BRP 2026 dataset - 18 classes):
  python tools/2_prepare_classification_samples.py -c NL --input auxiliary_files/shapefiles_samples/NL/gewaspercelen_concept_2026.gpkg --crop_col gewas --max_samples_per_class 2000

  # Poland (PL ARiMR dataset):
  python tools/2_prepare_classification_samples.py -c PL --input path/to/arimr.shp --crop_col CROP_NAME --max_samples_per_class 3000

  # Portugal (PT LPIS dataset):
  python tools/2_prepare_classification_samples.py -c PT --input path/to/isip.shp --crop_col CATEGORIA --min_area_ha 0.3
"""

import argparse
import json
import logging
import os
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLES_BASE_DIR = PROJECT_ROOT / "auxiliary_files" / "shapefiles_samples"

# Standard 18-class taxonomy for the Netherlands (S1 + S2 + NISAR multi-modal optimized)
NL_BRP_MAPPING = {
    "Asparagus": "gewas LIKE '%Asperge%'",
    "Beans": "gewas LIKE '%Boon%' OR gewas LIKE '%bonen%' OR gewas LIKE '%Veldboon%' OR gewas LIKE '%Tuinboon%'",
    "Sugar Beets": "gewas LIKE '%Bieten, suiker%'",
    "Carrots": "(gewas LIKE '%peen%' OR gewas LIKE '%Wortel%') AND gewas NOT LIKE '%Witlof%'",
    "Chicory": "gewas LIKE '%Cichorei%' OR gewas LIKE '%Witlof%'",
    "Flower Bulbs": "gewas LIKE '%Tulp%' OR gewas LIKE '%Lelie%' OR gewas LIKE '%bloembol%' OR gewas LIKE '%Hyacint%' OR gewas LIKE '%Narcis%' OR gewas LIKE '%Krokus%' OR gewas LIKE '%Gladiool%'",
    "Grassland": "gewas LIKE '%Grasland, blijvend%' OR gewas LIKE '%Grasland, tijdelijk%'",
    "Maize": "gewas LIKE '%Mais, snij%' OR gewas LIKE '%Mais, korrel%' OR gewas LIKE '%Maiskolvensilage%' OR gewas LIKE '%Mais, corncob mix%'",
    "Oats": "gewas LIKE '%Haver%'",
    "Onions": "gewas LIKE '%Uien%'",
    "Orchards": "(gewas LIKE '%Peren%' OR (gewas LIKE '%Appel%' AND gewas NOT LIKE '%Aardappel%') OR gewas LIKE '%Kersen%' OR gewas LIKE '%Pruimen%' OR gewas LIKE '%boomgaard%')",
    "Peas": "gewas LIKE '%Erwt%'",
    "Potatoes": "gewas LIKE '%Aardappelen, consumptie%' OR gewas LIKE '%Aardappelen, poot%' OR gewas LIKE '%Aardappelen, zetmeel%'",
    "Rye": "gewas LIKE '%Rogge%'",
    "Spring Barley": "gewas LIKE '%Gerst, zomer%'",
    "Spring Wheat": "gewas LIKE '%Tarwe, zomer%'",
    "Winter Barley": "gewas LIKE '%Gerst, winter%'",
    "Winter Wheat": "gewas LIKE '%Tarwe, winter%'"
}

# Standard 27-class agricultural taxonomy for Metropolitan France (IGN/ASP RPG 2025, North + South coverage)
FR_RPG_MAPPING: Dict[str, List[str]] = {
    "Alfalfa and Clover": ["LUZ", "MLG", "TRE", "MLC", "MLF", "SAI", "VES", "LOT"],
    "Beans": ["FVL", "FVP", "FEV"],
    "Durum Wheat": ["BDH", "BDP"],
    "Fallow": ["JAC", "JNO"],
    "Flax": ["LIF", "LIP", "LIH"],
    "Grassland": ["PPH", "PTR", "SPH", "SPL"],
    "Hemp": ["CHV"],
    "Maize": ["MIS", "MID", "MIE"],
    "Oats": ["AVH", "AVP"],
    "Olives": ["OLI"],
    "Orchards": ["VRG", "NOX", "PRU", "NOS", "CTG", "PVT", "CBT", "PWT", "AGR"],
    "Peas": ["PPR", "PHI"],
    "Potatoes": ["PTC"],
    "Rapeseed": ["CZH", "CZP"],
    "Rice": ["RIZ"],
    "Rye": ["SGH", "SGP"],
    "Sorghum": ["SOG"],
    "Soybeans": ["SOJ"],
    "Spring Barley": ["ORP"],
    "Spring Wheat": ["BTP"],
    "Sugar Beets": ["BTN"],
    "Sunflower": ["TRN"],
    "Triticale": ["TTH", "TTP"],
    "Vegetables": [
        "OIG", "CHU", "LBF", "CAR", "MLO", "FLA", "POT", "FLP", "MDI",
        "AIL", "POR", "ART", "NVT", "TOM", "EPI", "CCN", "FRA", "CEL", "RDI", "PVP"
    ],
    "Vineyards": ["VRC"],
    "Winter Barley": ["ORH"],
    "Winter Wheat": ["BTH", "EPE"],
}


def load_mapping_json(mapping_path: Optional[str]) -> Dict[str, str]:
    if mapping_path and os.path.exists(mapping_path):
        try:
            with open(mapping_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"Could not load mapping JSON {mapping_path}: {e}")
    return {}


def _extract_nl_brp_fast_path(
    in_path: pathlib.Path,
    max_samples_per_class: int,
    min_area_ha: float
) -> Tuple[object, Dict[str, float]]:
    """
    High-performance SQL-based stratified parcel sampler for Dutch BRP GeoPackage.
    Avoids loading 2.3M full polygons into memory.
    """
    import pyogrio
    import pandas as pd
    import geopandas as gpd

    logging.info(f"Using high-performance SQL extraction on Dutch BRP GeoPackage: {in_path.name}")
    min_area_m2 = min_area_ha * 10000.0

    collected_gdfs = []
    crop_counts = {}

    for crop_name, sql_cond in NL_BRP_MAPPING.items():
        query = (
            f"SELECT id, gewas, geom FROM brp_gewas "
            f"WHERE ({sql_cond}) "
            f"ORDER BY RANDOM() LIMIT {max_samples_per_class * 2}"
        )
        try:
            gdf_crop = pyogrio.read_dataframe(str(in_path), sql=query)
            if gdf_crop is None or len(gdf_crop) == 0:
                logging.warning(f"  [{crop_name}]: 0 matching parcels found.")
                continue

            # Calculate true equal-area m^2 in EPSG:3035 and filter micro-parcels
            if gdf_crop.crs is not None and gdf_crop.crs.to_epsg() != 3035:
                areas_m2 = gdf_crop.to_crs(epsg=3035).geometry.area
            else:
                areas_m2 = gdf_crop.geometry.area

            gdf_crop = gdf_crop[areas_m2 >= min_area_m2].copy()

            if len(gdf_crop) > max_samples_per_class:
                gdf_crop = gdf_crop.sample(n=max_samples_per_class, random_state=42)

            gdf_crop['standard_crop'] = crop_name
            collected_gdfs.append(gdf_crop)
            crop_counts[crop_name] = len(gdf_crop)
            logging.info(f"  [{crop_name}]: Extracted {len(gdf_crop)} valid parcels.")
        except Exception as e:
            logging.error(f"Error querying {crop_name}: {e}")

    if not collected_gdfs:
        raise RuntimeError("No parcels were extracted from Dutch BRP!")

    combined_gdf = pd.concat(collected_gdfs, ignore_index=True)
    combined_gdf = gpd.GeoDataFrame(combined_gdf, geometry='geometry', crs=collected_gdfs[0].crs)

    # Approximate national crop acreage priors from 2026 total counts
    total_samples = sum(crop_counts.values())
    priors = {k.lower(): round(v / total_samples, 6) for k, v in crop_counts.items()}

    return combined_gdf, priors


def _allocate_spatial_grid_quota(cell_counts: "np.ndarray", target_n: int) -> "np.ndarray":
    """
    Allocates `target_n` samples across spatial grid cells proportionally using the
    largest-remainder method while guaranteeing >= 1 sample for every cell with >= 5
    parcels (when budget allows).
    """
    import numpy as np

    total = int(np.sum(cell_counts))
    k_cells = len(cell_counts)
    if k_cells == 0 or target_n <= 0:
        return np.zeros(k_cells, dtype=np.int64)
    if target_n >= total:
        return cell_counts.astype(np.int64)

    ge5_mask = cell_counts >= 5
    alloc = np.zeros(k_cells, dtype=np.int64)
    if int(np.sum(ge5_mask)) <= target_n:
        alloc[ge5_mask] = 1
    else:
        top_idx = np.argsort(-cell_counts)[:target_n]
        alloc[top_idx] = 1
        return alloc

    rem = target_n - int(np.sum(alloc))
    if rem <= 0:
        return alloc

    cap = cell_counts - alloc
    desired_extra = np.maximum(0.0, target_n * (cell_counts / float(total)) - alloc)
    desired_extra = np.where(cap > 0, desired_extra, 0.0)
    weight_sum = float(np.sum(desired_extra))
    weights = desired_extra / weight_sum if weight_sum > 0 else (cap / float(np.sum(cap)))

    # Iterative proportional fill with largest-remainder rounding under cell capacity limits
    while rem > 0:
        open_mask = alloc < cell_counts
        if not np.any(open_mask):
            break
        w_open = np.where(open_mask, weights, 0.0)
        w_sum = float(np.sum(w_open))
        if w_sum <= 0:
            cap_open = np.where(open_mask, cell_counts - alloc, 0.0)
            w_open = cap_open / float(np.sum(cap_open))
        else:
            w_open = w_open / w_sum

        exact = rem * w_open
        floored = np.minimum(cell_counts - alloc, np.floor(exact).astype(np.int64))
        alloc += floored
        rem = target_n - int(np.sum(alloc))
        if rem <= 0:
            break

        if int(np.sum(floored)) == 0:
            # Assign remaining units by descending fractional remainder (or remaining room)
            remainders = np.where(alloc < cell_counts, exact - floored, -1.0)
            order = np.argsort(-remainders)
            for idx in order:
                if rem <= 0:
                    break
                if alloc[idx] < cell_counts[idx]:
                    alloc[idx] += 1
                    rem -= 1
            break

    return alloc


def _extract_fr_rpg_fast_path(
    in_path: pathlib.Path,
    target_total_samples: int = 90000,
    min_samples_floor: int = 1200,
    max_samples_cap: int = 36000,
    min_area_ha: float = 0.2
) -> Tuple[object, Dict[str, float]]:
    """
    High-performance spatially stratified sampler for Metropolitan France RPG GeoPackage.
    Combines hybrid proportional-with-floor class quotas with 0.5° x 0.5° grid stratification
    and true national acreage priors across ~9.7M parcels.
    """
    import sqlite3
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import pyogrio

    logging.info(
        f"Using spatially stratified FR RPG SQL extractor on {in_path.name} "
        f"(target={target_total_samples}, floor={min_samples_floor}, cap={max_samples_cap}, min_area={min_area_ha} ha)"
    )

    con = sqlite3.connect(f"file:{in_path}?mode=ro", uri=True)
    # Detect layer name cleanly (expected 'rpg_2025_fr')
    layers = [r[0] for r in con.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchall()]
    layer_name = "rpg_2025_fr" if "rpg_2025_fr" in layers else layers[0]

    # Single indexed scan of all RPG code counts & physical areas
    rows = con.execute(
        f"SELECT crop_code, "
        f"SUM(CASE WHEN area_ha >= ? THEN 1 ELSE 0 END) AS valid_cnt, "
        f"SUM(area_ha) AS total_area_ha "
        f"FROM \"{layer_name}\" "
        f"GROUP BY crop_code",
        (float(min_area_ha),)
    ).fetchall()
    code_stats = {str(r[0]): (int(r[1] or 0), float(r[2] or 0.0)) for r in rows}

    class_stats: Dict[str, Tuple[int, float]] = {}
    for cname, codes in sorted(FR_RPG_MAPPING.items()):
        v_cnt = sum(code_stats.get(c, (0, 0.0))[0] for c in codes)
        a_ha = sum(code_stats.get(c, (0, 0.0))[1] for c in codes)
        if v_cnt > 0:
            class_stats[cname] = (v_cnt, a_ha)
        else:
            logging.warning(f"  [{cname}]: 0 valid parcels >= {min_area_ha} ha found.")

    if not class_stats:
        con.close()
        raise RuntimeError(f"No matching FR RPG parcels found in {in_path}!")

    total_valid_cnt = sum(v[0] for v in class_stats.values())
    total_mapped_area_ha = sum(v[1] for v in class_stats.values())
    all_uaa_ha = sum(v[1] for v in code_stats.values())
    coverage_pct = 100.0 * total_mapped_area_ha / max(all_uaa_ha, 1e-6)
    logging.info(
        f"  Mapped {len(class_stats)} FR classes covering {total_mapped_area_ha:,.1f} / "
        f"{all_uaa_ha:,.1f} ha ({coverage_pct:.2f}% of Metropolitan RPG area)."
    )

    rng = np.random.default_rng(42)
    collected_gdfs = []
    fid_chunk_size = 5000

    for cname in sorted(class_stats.keys()):
        v_cnt, a_ha = class_stats[cname]
        codes = FR_RPG_MAPPING[cname]
        placeholders = ",".join("?" for _ in codes)
        meta_rows = con.execute(
            f"SELECT fid, lon, lat FROM \"{layer_name}\" "
            f"WHERE crop_code IN ({placeholders}) AND area_ha >= ?",
            (*codes, float(min_area_ha))
        ).fetchall()

        fids_arr = np.fromiter((r[0] for r in meta_rows), dtype=np.int64, count=len(meta_rows))
        lons_arr = np.fromiter((r[1] for r in meta_rows), dtype=np.float32, count=len(meta_rows))
        lats_arr = np.fromiter((r[2] for r in meta_rows), dtype=np.float32, count=len(meta_rows))

        # Group into 0.5° x 0.5° lat/lon cells for balanced North-South & West-East sampling
        cell_keys = (
            np.floor(lats_arr.astype(np.float64) * 2.0).astype(np.int64) * 10000
            + np.floor(lons_arr.astype(np.float64) * 2.0).astype(np.int64)
        )
        order = np.argsort(cell_keys, kind="mergesort")
        sorted_cells = cell_keys[order]
        sorted_fids = fids_arr[order]
        unique_cells, start_idx, cell_counts = np.unique(
            sorted_cells, return_index=True, return_counts=True
        )

        # Scale class floor by spatial footprint so localized classes (e.g. Rice, Olives)
        # do not distort per-orbit Bayesian priors, while preserving >=220 training samples per class.
        raw_quota = int(round(target_total_samples * (v_cnt / float(total_valid_cnt))))
        eff_orbits = max(1.0, min(6.0, len(unique_cells) / 55.0))
        adaptive_floor = int(round(220.0 * eff_orbits))
        adaptive_floor = min(adaptive_floor, max(220, int(round(v_cnt * 0.12))))
        floor_c = min(v_cnt, min(min_samples_floor, adaptive_floor))
        target_n = max(floor_c, min(max_samples_cap, raw_quota))

        quotas = _allocate_spatial_grid_quota(cell_counts, target_n)
        chosen_parts = []
        for c_i, q in enumerate(quotas):
            if q <= 0:
                continue
            s = start_idx[c_i]
            e = s + cell_counts[c_i]
            pool = sorted_fids[s:e]
            if q >= len(pool):
                chosen_parts.append(pool)
            else:
                chosen_parts.append(rng.choice(pool, size=int(q), replace=False))

        selected_fids = np.sort(np.concatenate(chosen_parts)) if chosen_parts else np.empty(0, dtype=np.int64)

        # Fetch geometries ONLY for selected FIDs in safe chunks
        cls_gdfs = []
        for i in range(0, len(selected_fids), fid_chunk_size):
            fid_list = ",".join(str(int(x)) for x in selected_fids[i:i + fid_chunk_size])
            sql = f"SELECT crop_code, geom FROM \"{layer_name}\" WHERE fid IN ({fid_list})"
            sub_gdf = pyogrio.read_dataframe(str(in_path), sql=sql)
            if sub_gdf is not None and len(sub_gdf) > 0:
                cls_gdfs.append(sub_gdf)

        if cls_gdfs:
            gdf_crop = pd.concat(cls_gdfs, ignore_index=True)
            gdf_crop = gpd.GeoDataFrame(gdf_crop, geometry="geometry", crs=cls_gdfs[0].crs)
            gdf_crop["standard_crop"] = cname
            collected_gdfs.append(gdf_crop)
            logging.info(
                f"  [{cname:<20}]: valid={v_cnt:>9,} | cells={len(unique_cells):>3} | "
                f"sampled={len(gdf_crop):>5,} | UAA={a_ha:>10,.1f} ha ({100.0 * a_ha / total_mapped_area_ha:5.2f}%)"
            )

    con.close()

    if not collected_gdfs:
        raise RuntimeError("No parcels were extracted from FR RPG GeoPackage!")

    combined_gdf = pd.concat(collected_gdfs, ignore_index=True)
    combined_gdf = gpd.GeoDataFrame(combined_gdf, geometry="geometry", crs=collected_gdfs[0].crs)

    # True national physical acreage priors in alphabetical order matching crop_id 1..K
    priors = {
        cname.lower(): round(class_stats[cname][1] / total_mapped_area_ha, 6)
        for cname in sorted(class_stats.keys())
    }
    return combined_gdf, priors


def prepare_samples(
    country: str,
    input_vector_path: str,
    crop_col: str,
    output_dir: Optional[str] = None,
    min_area_ha: float = 0.1,
    max_samples_per_class: int = 2000,
    min_samples_per_class: int = 20,
    sampling_method: str = "representative",
    negative_buffer_m: float = 10.0,
    mapping_json_path: Optional[str] = None,
    target_crs: str = "EPSG:3857"
):
    try:
        import geopandas as gpd
        import pandas as pd
        import numpy as np
    except ImportError:
        logging.error("geopandas, pandas, and numpy are required. Please run inside aiml_env environment.")
        sys.exit(1)

    country = country.upper()
    in_path = pathlib.Path(input_vector_path)
    if not in_path.exists():
        logging.error(f"Input vector file not found: {in_path}")
        sys.exit(1)

    out_folder = pathlib.Path(output_dir) if output_dir else (SAMPLES_BASE_DIR / country)
    out_folder.mkdir(parents=True, exist_ok=True)
    out_shp_path = out_folder / "samples.shp"
    out_priors_path = out_folder / "priors.json"

    # Fast-path for Netherlands BRP GeoPackage or France RPG GeoPackage
    if country == "NL" and in_path.suffix.lower() == ".gpkg" and not mapping_json_path:
        balanced_gdf, auto_priors = _extract_nl_brp_fast_path(
            in_path=in_path,
            max_samples_per_class=max_samples_per_class,
            min_area_ha=min_area_ha
        )
    elif country == "FR" and in_path.suffix.lower() == ".gpkg" and not mapping_json_path:
        balanced_gdf, auto_priors = _extract_fr_rpg_fast_path(
            in_path=in_path,
            min_area_ha=min_area_ha
        )
    else:
        logging.info(f"Loading vector layer: {in_path} ...")
        gdf = gpd.read_file(str(in_path))
        logging.info(f"Loaded {len(gdf)} parcels. Original CRS: {gdf.crs}")

        if crop_col not in gdf.columns:
            logging.error(f"Crop column '{crop_col}' not found in attributes! Available columns: {list(gdf.columns)}")
            sys.exit(1)

        # 1. Clean invalid geometries and empty crop names
        gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].copy()
        gdf = gdf[gdf[crop_col].notna() & (gdf[crop_col].astype(str).str.strip() != "")].copy()

        # 2. Filter by minimum parcel area in equal-area EPSG:3035 (avoids Web Mercator latitude distortion)
        if min_area_ha > 0:
            if gdf.crs is not None and gdf.crs.to_epsg() != 3035:
                areas_m2 = gdf.to_crs(epsg=3035).geometry.area
            else:
                areas_m2 = gdf.geometry.area
            areas_ha = areas_m2 / 10000.0
            gdf['parcel_area_ha'] = areas_ha
            initial_count = len(gdf)
            gdf = gdf[gdf['parcel_area_ha'] >= min_area_ha].copy()
            logging.info(f"Filtered parcels >= {min_area_ha} ha: {initial_count} -> {len(gdf)} parcels.")

        # 3. Apply optional mapping dictionary
        mapping_dict = load_mapping_json(mapping_json_path)
        if mapping_dict:
            logging.info(f"Applying custom crop category mapping dictionary ({len(mapping_dict)} mappings)...")
            gdf['standard_crop'] = gdf[crop_col].astype(str).map(lambda x: mapping_dict.get(x, x))
        else:
            gdf['standard_crop'] = gdf[crop_col].astype(str).str.strip()

        # 4. Filter rare classes below threshold
        class_counts = gdf['standard_crop'].value_counts()
        valid_crops = class_counts[class_counts >= min_samples_per_class].index.tolist()
        gdf = gdf[gdf['standard_crop'].isin(valid_crops)].copy()

        logging.info(f"Identified {len(valid_crops)} valid crop classes with >= {min_samples_per_class} parcels.")

        # 5. Stratified sampling per class (balance dataset)
        sampled_dfs = []
        for c_name, group in gdf.groupby('standard_crop'):
            if len(group) > max_samples_per_class:
                sampled_group = group.sample(n=max_samples_per_class, random_state=42)
            else:
                sampled_group = group
            sampled_dfs.append(sampled_group)

        balanced_gdf = pd.concat(sampled_dfs, ignore_index=True)
        balanced_gdf = gpd.GeoDataFrame(balanced_gdf, geometry='geometry', crs=gdf.crs)
        auto_priors = None

    # 6. Generate interior point geometry with true-meter negative buffer in equal-area EPSG:3035
    logging.info(f"Generating interior sampling points ({sampling_method}, negative buffer = {negative_buffer_m}m in EPSG:3035)...")
    if balanced_gdf.crs and balanced_gdf.crs.to_epsg() == 3035:
        metric_gdf = balanced_gdf
    else:
        metric_gdf = balanced_gdf.to_crs(epsg=3035)
    if negative_buffer_m > 0:
        buffered_geoms = metric_gdf.geometry.buffer(-negative_buffer_m)
        collapsed = buffered_geoms.is_empty
        if collapsed.any():
            logging.info(f"  Adaptive buffer: {collapsed.sum()}/{len(metric_gdf)} parcels collapsed at -{negative_buffer_m}m, applying -5m / raw fallback.")
            half_buf = metric_gdf.loc[collapsed, 'geometry'].buffer(-negative_buffer_m * 0.5)
            buffered_geoms[collapsed] = half_buf
            still_collapsed = buffered_geoms.is_empty
            if still_collapsed.any():
                buffered_geoms[still_collapsed] = metric_gdf.loc[still_collapsed, 'geometry']
    else:
        buffered_geoms = metric_gdf.geometry

    if sampling_method == "centroid":
        point_geoms_metric = buffered_geoms.centroid
    else:
        point_geoms_metric = buffered_geoms.representative_point()

    out_crs = target_crs if target_crs else (balanced_gdf.crs if balanced_gdf.crs else "EPSG:3857")
    point_geoms = gpd.GeoSeries(point_geoms_metric, crs="EPSG:3035").to_crs(out_crs)

    # 7. Build integer crop_id mapping (ordered alphabetically)
    sorted_unique_crops = sorted(balanced_gdf['standard_crop'].unique().tolist())
    crop_to_id = {name: idx + 1 for idx, name in enumerate(sorted_unique_crops)}

    pts_gdf = gpd.GeoDataFrame({
        'crop_id': balanced_gdf['standard_crop'].map(crop_to_id).astype(int),
        'crop_name': balanced_gdf['standard_crop'].astype(str),
        'geometry': point_geoms
    }, crs=out_crs)

    # 9. Save shapefile, summary table, and priors.json
    pts_gdf.to_file(str(out_shp_path))
    csv_summary = out_folder / "samples_summary.csv"
    summary_df = pts_gdf['crop_name'].value_counts().reset_index()
    summary_df.columns = ['crop_name', 'sample_count']
    summary_df['crop_id'] = summary_df['crop_name'].map(crop_to_id)
    summary_df = summary_df[['crop_id', 'crop_name', 'sample_count']].sort_values('crop_id')
    summary_df.to_csv(str(csv_summary), index=False)

    # Export synchronized priors.json (preserve national acreage auto_priors when provided)
    priors_dict = {}
    total_pts = len(pts_gdf)
    use_auto_priors = bool(
        auto_priors and all(row['crop_name'].lower() in auto_priors for _, row in summary_df.iterrows())
    )
    for _, row in summary_df.iterrows():
        key = row['crop_name'].lower()
        if use_auto_priors:
            priors_dict[key] = round(float(auto_priors[key]), 6)
        else:
            priors_dict[key] = round(row['sample_count'] / total_pts, 4)

    with open(out_priors_path, 'w', encoding='utf-8') as pf:
        json.dump(priors_dict, pf, indent=2)

    logging.info(f"\n=======================================================")
    logging.info(f" SUCCESS: Generated {len(pts_gdf)} sample points across {len(sorted_unique_crops)} classes for {country}!")
    logging.info(f" Shapefile saved to: {out_shp_path}")
    logging.info(f" Summary saved to:   {csv_summary}")
    logging.info(f" Priors saved to:    {out_priors_path}")
    logging.info(f"=======================================================")
    logging.info(f"\nCrop Class Distribution ({country} - {len(sorted_unique_crops)} classes):")
    for _, row in summary_df.iterrows():
        logging.info(f"  [ID {int(row['crop_id']):02d}] {row['crop_name']}: {row['sample_count']} samples (prior={priors_dict[row['crop_name'].lower()]*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Universal Agricultural Crop Sample Point Generator from LPIS/Cadastral vectors.")
    parser.add_argument('-c', '--country', required=True, help="Country code, e.g. NL, PL, PT, FR, AT")
    parser.add_argument('-i', '--input', required=True, help="Path to raw LPIS or reference polygon vector layer (.shp, .gpkg, .geojson)")
    parser.add_argument('--crop_col', required=True, help="Column name containing crop name or crop code")
    parser.add_argument('-o', '--output_dir', default=None, help="Custom output directory (default: auxiliary_files/shapefiles_samples/<COUNTRY>)")
    parser.add_argument('--min_area_ha', type=float, default=0.1, help="Minimum parcel area in hectares (default: 0.1 ha)")
    parser.add_argument('--max_samples_per_class', type=int, default=2000, help="Maximum samples per crop class (default: 2000)")
    parser.add_argument('--min_samples_per_class', type=int, default=20, help="Minimum samples threshold per class (default: 20)")
    parser.add_argument('--sampling_method', choices=['representative', 'centroid'], default='representative', help="Point placement method")
    parser.add_argument('--negative_buffer_m', type=float, default=10.0, help="Negative buffer in meters to avoid boundary/mixed pixels (default: 10.0m)")
    parser.add_argument('--mapping_json', default=None, help="Optional JSON dictionary file for merging subcategories")
    parser.add_argument('--target_crs', default='EPSG:3857', help="Target CRS (default: EPSG:3857)")

    args = parser.parse_args()

    prepare_samples(
        country=args.country,
        input_vector_path=args.input,
        crop_col=args.crop_col,
        output_dir=args.output_dir,
        min_area_ha=args.min_area_ha,
        max_samples_per_class=args.max_samples_per_class,
        min_samples_per_class=args.min_samples_per_class,
        sampling_method=args.sampling_method,
        negative_buffer_m=args.negative_buffer_m,
        mapping_json_path=args.mapping_json,
        target_crs=args.target_crs
    )


if __name__ == '__main__':
    main()
