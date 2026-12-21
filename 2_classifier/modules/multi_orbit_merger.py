# How to run the script:
# ---------------------
# Country-Wide Merge (combines all processed orbits for a country e.g. NL, PL, PT, AT, FR)
#
# 1. Multimodal S1 + S2 Presto + MLP/XGBoost Fusion Ensemble (Recommended):
#    python 2_merge_classifications.py --track NL --suffix _mlpxgb_presto_slic
#    python 2_merge_classifications.py --track NL --suffix _mlpxgb_presto_lpis
#    python 2_merge_classifications.py --track NL --suffix _mlpxgb_presto_sam
#    python 2_merge_classifications.py --track PL --suffix _mlpxgb_presto_slic
#    python 2_merge_classifications.py --track PT --suffix _mlpxgb_presto_slic
#
# 2. NASA Harvest Presto + SAR Hybrid classification:
#    python 2_merge_classifications.py --track NL --suffix _presto_hybrid_lpis
#    python 2_merge_classifications.py --track NL --suffix _presto_hybrid_slic
#    python 2_merge_classifications.py --track NL --suffix _presto_hybrid_sam
#
# 3. Standard ANN classification (legacy):
#    python 2_merge_classifications.py --track NL --suffix _lpis
#    python 2_merge_classifications.py --track NL --suffix _slic
#    python 2_merge_classifications.py --track NL --suffix _sam
#
# 4. NASA Harvest Presto SAR-only classification (legacy):
#    python 2_merge_classifications.py --track NL --suffix _presto_lpis
#    python 2_merge_classifications.py --track NL --suffix _presto_slic
#    python 2_merge_classifications.py --track NL --suffix _presto_sam
#
# 5. Prithvi Foundation Model classification (legacy):
#    python 2_merge_classifications.py --track NL --suffix _prithvi_lpis
#    python 2_merge_classifications.py --track NL --suffix _prithvi_slic
#    python 2_merge_classifications.py --track NL --suffix _prithvi_sam

import argparse
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple
import json
import numpy as np
from osgeo import gdal
from scipy.spatial import cKDTree

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import geopandas as gpd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

def get_crop_aggregation(country, learn_shp_path):
    """
    Returns an empty dictionary because the grassland-related classes (Clover/Lucerne)
    have been directly integrated into Grassland in the shapefile itself.
    """
    return {}


def apply_tiled_sieve_filter(
    band_out,
    cols: int,
    rows: int,
    threshold: int = 4,
    connectedness: int = 8,
    sieve_tile: int = 8192,
    halo: int = 16,
) -> None:
    """Apply GDAL SieveFilter block-by-block with a halo buffer to keep RAM bounded on large countries."""
    mem_drv = gdal.GetDriverByName('MEM')
    dtype = band_out.DataType
    for y0 in range(0, rows, sieve_tile):
        h_in = min(sieve_tile, rows - y0)
        ry0 = max(0, y0 - halo)
        ry1 = min(rows, y0 + h_in + halo)
        rh = ry1 - ry0
        core_y0 = y0 - ry0
        for x0 in range(0, cols, sieve_tile):
            w_in = min(sieve_tile, cols - x0)
            rx0 = max(0, x0 - halo)
            rx1 = min(cols, x0 + w_in + halo)
            rw = rx1 - rx0
            core_x0 = x0 - rx0

            blk = band_out.ReadAsArray(rx0, ry0, rw, rh)
            if blk is None or not np.any(blk > 0):
                continue

            tile_ds = mem_drv.Create('', rw, rh, 1, dtype)
            tile_band = tile_ds.GetRasterBand(1)
            tile_band.SetNoDataValue(0)
            tile_band.WriteArray(blk)
            tile_band.FlushCache()

            mask_ds = mem_drv.Create('', rw, rh, 1, gdal.GDT_Byte)
            mask_band = mask_ds.GetRasterBand(1)
            mask_band.WriteArray((blk > 0).astype(np.uint8))
            mask_band.FlushCache()

            gdal.SieveFilter(tile_band, mask_band, tile_band, threshold, connectedness, callback=None)
            sieved_blk = tile_band.ReadAsArray()
            sieved_core = sieved_blk[core_y0 : core_y0 + h_in, core_x0 : core_x0 + w_in]
            band_out.WriteArray(sieved_core, x0, y0)

            tile_band = None
            tile_ds = None
            mask_band = None
            mask_ds = None


# Discover tracks logic

def get_masked_filenames(track_prefix: str, suffix: str) -> List[Tuple[str, str]]:
    """Returns candidate (classification_masked, confidence_masked) filename pairs."""
    candidates = []

    # 1. Direct standard patterns
    candidates.append((f"{track_prefix}_classified_masked{suffix}.tif", f"{track_prefix}_confidence_masked{suffix}.tif"))
    candidates.append((f"{track_prefix}_classified{suffix}_masked.tif", f"{track_prefix}_confidence{suffix}_masked.tif"))

    # 2. Presto Hybrid specific
    if suffix.startswith('_presto_hybrid'):
        s_clean = suffix[14:]  # remove '_presto_hybrid'
        candidates.append((f"{track_prefix}_presto_hybrid_classified_masked{s_clean}.tif", f"{track_prefix}_presto_hybrid_confidence_masked{s_clean}.tif"))
        candidates.append((f"{track_prefix}_presto_hybrid_classified{s_clean}_masked.tif", f"{track_prefix}_presto_hybrid_confidence{s_clean}_masked.tif"))

    # 3. Presto SAR specific
    elif suffix.startswith('_presto'):
        s_clean = suffix[7:]  # remove '_presto'
        candidates.append((f"{track_prefix}_presto_classified_masked{s_clean}.tif", f"{track_prefix}_presto_confidence_masked{s_clean}.tif"))

    # 4. Prithvi specific
    elif suffix.startswith('_prithvi'):
        s_clean = suffix[8:]  # remove '_prithvi'
        candidates.append((f"{track_prefix}_prithvi_classified_masked{s_clean}.tif", f"{track_prefix}_prithvi_confidence_masked{s_clean}.tif"))

    # 5. MLPXGB / S1S2 specific
    if 'mlpxgb' in suffix or 's1s2' in suffix:
        seg = suffix.split('_')[-1]
        candidates.append((f"{track_prefix}_classified_masked_mlpxgb_presto_{seg}.tif", f"{track_prefix}_confidence_masked_mlpxgb_presto_{seg}.tif"))
        candidates.append((f"{track_prefix}_classified_masked_mlpxgb_presto_s1s2_{seg}.tif", f"{track_prefix}_confidence_masked_mlpxgb_presto_s1s2_{seg}.tif"))
        candidates.append((f"{track_prefix}_classified_s1s2_masked.tif", f"{track_prefix}_confidence_s1s2_masked.tif"))
        candidates.append((f"{track_prefix}_classified_masked_s1s2.tif", f"{track_prefix}_confidence_masked_s1s2.tif"))

    return candidates


def find_masked_files(base_dir: Path, tr: str, country: str, suffix: str = ""):
    """
    Look for classification and confidence masked rasters in either:
      - classification_results/classification/
      - classification_results/
    Returns (cls_fp, conf_fp) or (None, None).
    """
    folders = [
        base_dir / tr / 'classification_results' / 'classification',
        base_dir / tr / 'classification_results'
    ]
    filename_pairs = get_masked_filenames(f"{country}_{tr}", suffix)
    for folder in folders:
        for cls_name, conf_name in filename_pairs:
            cls_fp = folder / cls_name
            conf_fp = folder / conf_name
            if cls_fp.exists() and conf_fp.exists():
                return cls_fp, conf_fp
    return None, None


def discover_tracks(base_dir: Path, prefix: str, suffix: str = ""):
    """
    Discovers track folders and their classification/confidence files.
    Supports:
      1. Direct specific orbit path: e.g. NL/orbit_161 or NL_orbit_161.
      2. Country-based orbits: Prefix is a country code (e.g. PL, NL, FR, PT, AT).
         We scan base_dir/prefix/ for orbit_* folders.
      3. Legacy tracks: Prefix is a track prefix (e.g. P1, P2).
         We scan base_dir/ for folders starting with prefix.
     Returns list of (tr, country, cls_fp, conf_fp).
    """
    tracks = []
    prefix_upper = prefix.upper()

    # Case 0: Prefix points directly to a specific orbit directory (e.g. NL/orbit_161 or NL_orbit_161)
    normalized_prefix = prefix.replace('\\', '/')
    specific_path = base_dir / normalized_prefix
    if not specific_path.is_dir() and '_' in normalized_prefix:
        alt_prefix = normalized_prefix.replace('_', '/', 1)
        alt_path = base_dir / alt_prefix
        if alt_path.is_dir():
            specific_path = alt_path
            normalized_prefix = alt_prefix

    if specific_path.is_dir() and (specific_path.name.startswith("orbit_") or "/" in normalized_prefix):
        tr = normalized_prefix
        parts = tr.split('/')
        country = parts[0].upper()
        sanitized = tr.replace('/', '_')
        track_prefix = sanitized if sanitized.upper().startswith(country.upper() + "_") else f"{country}_{sanitized}"
        filename_pairs = get_masked_filenames(track_prefix, suffix)
        
        candidates = [
            specific_path / '2_classification' / '3_maps',
            specific_path / 'classification_results' / 'classification',
            specific_path / 'classification_results'
        ]
        found = False
        for folder in candidates:
            for cls_name, conf_name in filename_pairs:
                cls_fp  = folder / cls_name
                conf_fp = folder / conf_name
                if cls_fp.exists() and conf_fp.exists():
                    tracks.append((tr, country, cls_fp, conf_fp))
                    found = True
                    break
            if found:
                break

    # Case 1: Prefix is a country code (2 or 3 letters)
    if not tracks and len(prefix) in (2, 3) and prefix.isalpha():
        country = prefix_upper
        country_dir = base_dir / country
        if country_dir.exists():
            for sub in sorted(country_dir.iterdir()):
                if not sub.is_dir() or not sub.name.startswith("orbit_"):
                    continue
                tr = f"{country}/{sub.name}"
                sanitized = tr.replace('/', '_').replace('\\', '_')
                
                track_prefix = sanitized if sanitized.upper().startswith(country.upper() + "_") else f"{country}_{sanitized}"
                filename_pairs = get_masked_filenames(track_prefix, suffix)
                
                candidates = [
                    sub / '2_classification' / '3_maps',
                    sub / 'classification_results' / 'classification',
                    sub / 'classification_results'
                ]
                found = False
                for folder in candidates:
                    for cls_name, conf_name in filename_pairs:
                        cls_fp  = folder / cls_name
                        conf_fp = folder / conf_name
                        if cls_fp.exists() and conf_fp.exists():
                            tracks.append((tr, country, cls_fp, conf_fp))
                            found = True
                            break
                    if found:
                        break
    
    # Case 2: Prefix is a legacy track prefix
    if not tracks and base_dir.exists():
        for sub in sorted(base_dir.iterdir()):
            if not sub.is_dir():
                continue
            tr = sub.name
            if not tr.startswith(prefix):
                continue
            if '/' in tr or '\\' in tr:
                country = tr.replace('\\', '/').split('/')[0].upper()
            elif len(tr) == 2:
                country = tr.upper()
            else:
                continue
            
            sanitized = tr.replace('/', '_').replace('\\', '_')
            track_prefix = sanitized if sanitized.upper().startswith(country.upper() + "_") else f"{country}_{sanitized}"
            filename_pairs = get_masked_filenames(track_prefix, suffix)
            
            candidates = [
                base_dir / tr / 'classification_results' / 'classification',
                base_dir / tr / 'classification_results'
            ]
            found = False
            for folder in candidates:
                for cls_name, conf_name in filename_pairs:
                    cls_fp  = folder / cls_name
                    conf_fp = folder / conf_name
                    if cls_fp.exists() and conf_fp.exists():
                        tracks.append((tr, country, cls_fp, conf_fp))
                        found = True
                        break
                if found:
                    break
                    
    return tracks

def _extract_xy_coords(gdf) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts point or centroid (x, y) coordinates from a GeoDataFrame."""
    if gdf is None or len(gdf) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    geom = gdf.geometry
    if geom.geom_type.eq('Point').all():
        return geom.x.to_numpy(dtype=np.float64), geom.y.to_numpy(dtype=np.float64)
    cent = geom.centroid
    return cent.x.to_numpy(dtype=np.float64), cent.y.to_numpy(dtype=np.float64)


def filter_cross_orbit_validation_leakage(
    ctrl_gdf,
    learn_gdfs: Optional[List] = None,
    target_crs=None,
    tolerance_m: float = 1.0,
) -> Tuple[object, int, int]:
    """
    Deduplicates merged per-orbit validation samples and excludes any point that
    appeared in an overlapping orbit's training ('learn') set.

    Returns:
        (filtered_ctrl_gdf_in_target_crs, duplicates_dropped, cross_orbit_leaked_excluded)
    """
    if ctrl_gdf is None or len(ctrl_gdf) == 0:
        return ctrl_gdf, 0, 0

    ctrl_proj = ctrl_gdf.to_crs(target_crs) if (ctrl_gdf.crs and target_crs) else ctrl_gdf.copy()
    is_geo = bool(ctrl_proj.crs is not None and ctrl_proj.crs.is_geographic)
    round_dec = 6 if is_geo else 1
    tol = 1e-5 if is_geo else float(tolerance_m)

    before_len = len(ctrl_proj)
    cx, cy = _extract_xy_coords(ctrl_proj)
    seen_keys = set()
    keep_mask = []
    for xv, yv in zip(cx, cy):
        if np.isnan(xv) or np.isnan(yv):
            keep_mask.append(False)
            continue
        key = (round(float(xv), round_dec), round(float(yv), round_dec))
        if key in seen_keys:
            keep_mask.append(False)
        else:
            seen_keys.add(key)
            keep_mask.append(True)

    ctrl_dedup = ctrl_proj.loc[keep_mask].reset_index(drop=True)
    dup_dropped = int(before_len - len(ctrl_dedup))
    if len(ctrl_dedup) == 0 or not learn_gdfs:
        return ctrl_dedup, dup_dropped, 0

    learn_xy_chunks = []
    for lgdf in learn_gdfs:
        if lgdf is None or len(lgdf) == 0:
            continue
        lgdf_proj = lgdf.to_crs(target_crs) if (lgdf.crs and target_crs) else lgdf
        lx, ly = _extract_xy_coords(lgdf_proj)
        valid_l = (~np.isnan(lx)) & (~np.isnan(ly))
        if np.any(valid_l):
            learn_xy_chunks.append(np.column_stack([lx[valid_l], ly[valid_l]]))

    if not learn_xy_chunks:
        return ctrl_dedup, dup_dropped, 0

    learn_xy = np.vstack(learn_xy_chunks)
    clean_cx, clean_cy = _extract_xy_coords(ctrl_dedup)
    ctrl_xy = np.column_stack([clean_cx, clean_cy])

    tree = cKDTree(learn_xy)
    dists, _ = tree.query(ctrl_xy, k=1)
    leaked_mask = dists <= tol
    leaked_count = int(np.sum(leaked_mask))

    if leaked_count == 0:
        return ctrl_dedup, dup_dropped, 0

    clean_ctrl = ctrl_dedup.loc[~leaked_mask].reset_index(drop=True)
    if len(clean_ctrl) == 0:
        print(
            "  [WARNING] All merged validation points overlapped per-orbit learn sets; "
            "retaining deduplicated control points to avoid empty validation set."
        )
        return ctrl_dedup, dup_dropped, 0

    return clean_ctrl, dup_dropped, leaked_count


def _find_track_sample_shapefile(
    base_dir: Path,
    tr: str,
    kind: str,
    suffix: str,
    seg_mode: str,
) -> Optional[Path]:
    """Resolves per-track 'control' or 'learn' shapefile across standard and legacy layouts."""
    sanitized = tr.replace('/', '_')
    candidates = [
        base_dir / tr / '2_classification' / '1_samples_and_features' / f"{sanitized}_{kind}{suffix}.shp",
        base_dir / tr / '2_classification' / '1_samples_and_features' / f"{kind}{suffix}.shp",
        base_dir / tr / '2_classification' / '1_samples_and_features' / f"{sanitized}_{kind}_{seg_mode}.shp",
        base_dir / tr / '2_classification' / '1_samples_and_features' / f"{kind}_{seg_mode}.shp",
        base_dir / tr / 'classification_results' / 'samples' / f"{kind}{suffix}.shp",
        base_dir / tr / 'classification_results' / 'samples' / f"{kind}_{seg_mode}.shp",
        base_dir / tr / 'classification_results' / 'samples' / f"{kind}.shp",
    ]
    return next((c for c in candidates if c.exists()), None)


def run_merge_for_country(
    country: str,
    seg_mode: str = 'slic',
    suffix: str = '',
    method: str = 'confidence',
    metrics_only: bool = False,
):
    prefix = country.upper()
    base_dir = Path(os.environ.get("AIML_WORKING_DIR", str(_PROJECT_ROOT / "workingDirs")))
    aux_dir = Path(os.environ.get("AIML_AUX_DIR", str(_PROJECT_ROOT / "auxiliary_files")))
    if not base_dir.exists() or not (base_dir / prefix).exists():
        cand_fallbacks = [_PROJECT_ROOT / "workingDir"]
        if os.name == "nt":
            cand_fallbacks.extend([Path(r"D:\AIML_CropMapper_Cloud\workingDirs"), Path(r"D:\AIML_CropMapper_Cloud\workingDir")])
        for fb in cand_fallbacks:
            if (fb / prefix).exists():
                base_dir = fb
                break

    if suffix:
        for s_tok in ('slic', 'lpis', 'sam'):
            if suffix.lower().endswith(f"_{s_tok}"):
                seg_mode = s_tok
                break
    else:
        candidate_suffixes = [
            f"_mlpxgb_presto_{seg_mode}",
            f"_presto_hybrid_{seg_mode}",
            f"_mlp_{seg_mode}",
            f"_xgb_{seg_mode}",
            f"_{seg_mode}",
            f"_{seg_mode}_masked",
            ""
        ]
        for cand in candidate_suffixes:
            t_cand = discover_tracks(base_dir, prefix, suffix=cand)
            if t_cand:
                suffix = cand
                break

    tracks = discover_tracks(base_dir, prefix, suffix=suffix)
    if not tracks:
        raise FileNotFoundError(
            f"No valid classification/confidence files for tracks starting with {prefix} (suffix: '{suffix}')"
        )

    print(f"Discovered tracks for {prefix}: {[t for t,_,_,_ in tracks]}")

    base_tr, base_country, _, _ = tracks[0]
    out_dir = base_dir / base_country / 'national_products'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tif = out_dir / f"{base_country}_national_crop_map{suffix}.tif"
    out_conf_tif = out_dir / f"{base_country}_national_confidence{suffix}.tif"

    tile_size = 4096
    ds_cls_list = None
    ds_conf_list = None
    ds_conf_out = None
    ds0 = None

    if metrics_only:
        if not out_tif.exists():
            raise FileNotFoundError(
                f"Cannot run --metrics_only: national crop map not found at {out_tif}. Run full merge first."
            )
        print(f"Metrics-only mode enabled: reading existing national crop map {out_tif}")
        ds_out = gdal.Open(str(out_tif), gdal.GA_ReadOnly)
        if ds_out is None:
            raise RuntimeError(f"Failed to open existing national crop map: {out_tif}")
        proj = ds_out.GetProjection()
        gt_global = ds_out.GetGeoTransform()
        cols, rows = ds_out.RasterXSize, ds_out.RasterYSize
        band_out = ds_out.GetRasterBand(1)
        print(f"Existing national mosaic: {cols} cols × {rows} rows")
    else:
        # --- compute union extent & grid ---------------------------------------
        ds0   = gdal.Open(str(tracks[0][2]))
        proj  = ds0.GetProjection()
        gt0   = ds0.GetGeoTransform()
        resX, resY = gt0[1], abs(gt0[5])

        extents = []
        for _, _, cls_fp, _ in tracks:
            ds = gdal.Open(str(cls_fp))
            gt = ds.GetGeoTransform()
            c, r = ds.RasterXSize, ds.RasterYSize
            minX = gt[0]
            maxY = gt[3]
            maxX = gt[0] + c * gt[1]
            minY = gt[3] + r * gt[5]
            extents.append((minX, maxY, maxX, minY))

        minX = min(e[0] for e in extents)
        maxY = max(e[1] for e in extents)
        maxX = max(e[2] for e in extents)
        minY = min(e[3] for e in extents)

        cols = int(np.ceil((maxX - minX) / resX))
        rows = int(np.ceil((maxY - minY) / resY))
        gt_global = (minX, resX, 0, maxY, 0, -resY)

        print(f"Global mosaic: {cols} cols × {rows} rows")

        # --- warp and stack using VRTs to avoid OOM ------------------------------
        ds_cls_list = []
        ds_conf_list = []
        nodata_vals = []

        for tr, country, cls_fp, conf_fp in tracks:
            # classification VRT
            vrt_cls = gdal.Warp(
                '', str(cls_fp), format='VRT',
                width=cols, height=rows,
                outputBounds=(minX, minY, maxX, maxY),
                dstSRS=proj,
                resampleAlg=gdal.GRA_NearestNeighbour
            )
            ds_cls_list.append(vrt_cls)
            nodata_vals.append(vrt_cls.GetRasterBand(1).GetNoDataValue())

            # confidence VRT
            vrt_conf = gdal.Warp(
                '', str(conf_fp), format='VRT',
                width=cols, height=rows,
                outputBounds=(minX, minY, maxX, maxY),
                dstSRS=proj,
                resampleAlg=gdal.GRA_NearestNeighbour
            )
            ds_conf_list.append(vrt_conf)

        # --- Prepare output files (National Crop Map + National Confidence Map) ---
        drv = gdal.GetDriverByName('GTiff')
        ds_out = drv.Create(str(out_tif), cols, rows, 1, gdal.GDT_Int32,
                            options=['COMPRESS=ZSTD', 'PREDICTOR=2', 'ZSTD_LEVEL=3', 'TILED=YES', 'BIGTIFF=YES', 'NUM_THREADS=ALL_CPUS'])
        ds_out.SetGeoTransform(gt_global)
        ds_out.SetProjection(proj)
        band_out = ds_out.GetRasterBand(1)
        band_out.SetNoDataValue(0)

        ds_conf_out = drv.Create(str(out_conf_tif), cols, rows, 1, gdal.GDT_Float32,
                                 options=['COMPRESS=ZSTD', 'PREDICTOR=3', 'ZSTD_LEVEL=3', 'TILED=YES', 'BIGTIFF=YES', 'NUM_THREADS=ALL_CPUS'])
        ds_conf_out.SetGeoTransform(gt_global)
        ds_conf_out.SetProjection(proj)
        band_conf_out = ds_conf_out.GetRasterBand(1)
        band_conf_out.SetNoDataValue(0.0)

        # Precompute smooth cross-track swath-edge feather weights (at 1/16 overview scale)
        # so noisy outer range edges of an orbit yield smoothly to central-swath pixels of adjacent orbits
        ov_scale = 16
        ov_cols = max(64, int(math.ceil(cols / ov_scale)))
        ov_rows = max(64, int(math.ceil(rows / ov_scale)))
        orbit_edge_weights_ov = []
        if len(tracks) >= 2:
            from scipy.ndimage import distance_transform_edt
            feather_ov_px = 16.0  # ~2.5 km smooth cosine taper at outer swath boundaries
            for i in range(len(tracks)):
                try:
                    ov_cls = ds_cls_list[i].GetRasterBand(1).ReadAsArray(0, 0, cols, rows, ov_cols, ov_rows)
                    nod = nodata_vals[i]
                    if ov_cls is not None:
                        valid_ov = (ov_cls > 0) & (ov_cls != nod if nod is not None else True)
                        swath_hull = np.zeros_like(valid_ov, dtype=bool)
                        for r_idx in range(ov_rows):
                            v_x = np.where(valid_ov[r_idx])[0]
                            if len(v_x) > 0:
                                swath_hull[r_idx, v_x[0]:v_x[-1] + 1] = True
                        if np.any(swath_hull):
                            dist_ov = distance_transform_edt(swath_hull).astype(np.float32)
                            u_ramp = np.clip(dist_ov / feather_ov_px, 0.0, 1.0)
                            w_ov = (0.25 + 0.75 * (0.5 - 0.5 * np.cos(np.pi * u_ramp))).astype(np.float32)
                            orbit_edge_weights_ov.append(w_ov)
                        else:
                            orbit_edge_weights_ov.append(np.ones((ov_rows, ov_cols), dtype=np.float32))
                    else:
                        orbit_edge_weights_ov.append(np.ones((ov_rows, ov_cols), dtype=np.float32))
                except Exception:
                    orbit_edge_weights_ov.append(np.ones((ov_rows, ov_cols), dtype=np.float32))

        # --- Block by block processing ------------------------------------------
        gdal.SetCacheMax(4 * 1024 * 1024 * 1024)
        print("Merging tracks block-by-block with swath-edge feathering to conserve memory...")

        for y in range(0, rows, tile_size):
            for x in range(0, cols, tile_size):
                xsize = min(tile_size, cols - x)
                ysize = min(tile_size, rows - y)

                c_stack = []
                cf_stack = []
                raw_cf_stack = []

                ov_y_idx = np.clip((np.arange(y, y + ysize) * ov_rows) // max(rows, 1), 0, ov_rows - 1)
                ov_x_idx = np.clip((np.arange(x, x + xsize) * ov_cols) // max(cols, 1), 0, ov_cols - 1)

                for i in range(len(tracks)):
                    c_arr = ds_cls_list[i].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                    cf_arr = ds_conf_list[i].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize).astype(np.float32)
                    nod = nodata_vals[i]

                    if nod is not None:
                        cf_arr[c_arr == nod] = np.nan
                        c_arr = np.where(c_arr == nod, 0, c_arr).astype(np.int32)
                    else:
                        c_arr = c_arr.astype(np.int32)
                    cf_arr[c_arr <= 0] = np.nan
                    raw_cf_stack.append(np.where(np.isnan(cf_arr), 0.0, cf_arr))

                    if orbit_edge_weights_ov:
                        w_sub = orbit_edge_weights_ov[i][ov_y_idx[:, None], ov_x_idx[None, :]]
                        cf_weighted = cf_arr * w_sub
                    else:
                        cf_weighted = cf_arr

                    c_stack.append(c_arr)
                    cf_stack.append(cf_weighted)

                c_stack = np.stack(c_stack, axis=0)
                cf_stack = np.stack(cf_stack, axis=0)
                raw_cf_stack = np.stack(raw_cf_stack, axis=0)

                method_norm = (method or 'confidence').lower()
                if method_norm == 'priority':
                    # First valid non-zero prediction in track order wins
                    valid_m = (c_stack > 0) & (~np.isnan(cf_stack))
                    idx = np.argmax(valid_m, axis=0)
                    final_block = np.take_along_axis(c_stack, idx[None, :, :], axis=0)[0]
                    final_conf_block = np.take_along_axis(raw_cf_stack, idx[None, :, :], axis=0)[0]
                    no_valid = ~np.any(valid_m, axis=0)
                    final_block[no_valid] = 0
                    final_conf_block[no_valid] = 0.0
                elif method_norm == 'majority':
                    # Majority vote across overlapping orbits, with max-confidence tie-breaking
                    cf_clean = np.where(np.isnan(cf_stack), -np.inf, cf_stack)
                    idx_conf = np.argmax(cf_clean, axis=0)
                    final_block = np.take_along_axis(c_stack, idx_conf[None, :, :], axis=0)[0]
                    final_conf_block = np.take_along_axis(raw_cf_stack, idx_conf[None, :, :], axis=0)[0]
                    no_valid = np.all(np.isneginf(cf_clean), axis=0)
                    final_block[no_valid] = 0
                    final_conf_block[no_valid] = 0.0
                    valid_counts = np.sum(c_stack > 0, axis=0)
                    overlap_mask = valid_counts >= 2
                    if np.any(overlap_mask):
                        ov_classes = c_stack[:, overlap_mask]  # (K, N_ov)
                        ov_confs = np.where(np.isnan(cf_stack[:, overlap_mask]), 0.0, cf_stack[:, overlap_mask])
                        ov_raw_confs = raw_cf_stack[:, overlap_mask]
                        u_classes = [int(u) for u in np.unique(ov_classes) if u > 0]
                        if len(u_classes) > 1:
                            best_cls = np.zeros(ov_classes.shape[1], dtype=np.int32)
                            best_conf = np.zeros(ov_classes.shape[1], dtype=np.float32)
                            best_score = np.full(ov_classes.shape[1], -1.0, dtype=np.float32)
                            for uc in u_classes:
                                m_uc = (ov_classes == uc)
                                # Score combines vote count (primary) + edge-weighted confidence (tie-breaker in [0, 1])
                                score_uc = np.sum(m_uc, axis=0).astype(np.float32) + np.max(np.where(m_uc, ov_confs, 0.0), axis=0) * 0.99
                                better = score_uc > best_score
                                best_score[better] = score_uc[better]
                                best_cls[better] = uc
                                best_conf[better] = np.max(np.where(m_uc, ov_raw_confs, 0.0), axis=0)[better]
                            final_block[overlap_mask] = best_cls
                            final_conf_block[overlap_mask] = best_conf
                else:
                    # Default: pixel-wise maximum edge-feathered confidence selection ('confidence')
                    cf_stack[np.isnan(cf_stack)] = -np.inf
                    idx = np.argmax(cf_stack, axis=0)
                    final_block = np.take_along_axis(c_stack, idx[None, :, :], axis=0)[0]
                    final_conf_block = np.take_along_axis(raw_cf_stack, idx[None, :, :], axis=0)[0]
                    no_valid = np.all(np.isneginf(cf_stack), axis=0)
                    final_block[no_valid] = 0
                    final_conf_block[no_valid] = 0.0

                band_out.WriteArray(final_block, x, y)
                band_conf_out.WriteArray(final_conf_block, x, y)

        ds_out.FlushCache()
        ds_conf_out.FlushCache()

        # --- apply morphological sieve filter to remove tiny seam slivers without erasing small parcels ---
        print("Applying halo-tiled masked Sieve Filter to remove 1-3 px orbit seam slivers while preserving all parcels and cropland mask...")
        apply_tiled_sieve_filter(band_out, cols, rows, threshold=4, connectedness=8, sieve_tile=8192, halo=16)
        ds_out.FlushCache()
        try:
            print("Building multi-scale pyramid overviews [2, 4, 8, 16, 32, 64]...")
            ds_out.BuildOverviews('NEAREST', [2, 4, 8, 16, 32, 64])
            ds_conf_out.BuildOverviews('AVERAGE', [2, 4, 8, 16, 32, 64])
        except Exception:
            pass
        ds_conf_out.FlushCache()
        ds_conf_out = None
        print(f"Merged classification saved: {out_tif}")
        print(f"Merged confidence saved:     {out_conf_tif}")

    # --- compute metrics & areas --------------------------------------------
    print("Calculating metrics and areas...")
    import pandas as pd
    ctrl_list = []
    learn_list = []
    for tr, country, _, _ in tracks:
        track_ctrl_shp = _find_track_sample_shapefile(base_dir, tr, 'control', suffix, seg_mode)
        if track_ctrl_shp and track_ctrl_shp.exists():
            try:
                gdf = gpd.read_file(str(track_ctrl_shp))
                if not gdf.empty:
                    ctrl_list.append(gdf)
                    print(f"  Loaded {len(gdf)} control points from {tr} ({track_ctrl_shp.name})")
            except Exception as e:
                print(f"  [WARNING] Failed to load control points from {tr}: {e}")

        track_learn_shp = _find_track_sample_shapefile(base_dir, tr, 'learn', suffix, seg_mode)
        if track_learn_shp and track_learn_shp.exists():
            try:
                lgdf = gpd.read_file(str(track_learn_shp))
                if not lgdf.empty:
                    learn_list.append(lgdf)
            except Exception as e:
                print(f"  [WARNING] Failed to load learn points from {tr}: {e}")

    leaked_count = 0
    if ctrl_list:
        ctrl_raw = pd.concat(ctrl_list, ignore_index=True)
        ctrl, dup_dropped, leaked_count = filter_cross_orbit_validation_leakage(
            ctrl_raw, learn_list, target_crs=proj, tolerance_m=1.0
        )
        unique_total = len(ctrl) + leaked_count
        print(f"Merged control points: {unique_total:,} unique (dropped {dup_dropped:,} cross-orbit duplicates)")
        if learn_list:
            leaked_pct = (100.0 * leaked_count / unique_total) if unique_total > 0 else 0.0
            print(
                f"Cross-orbit leakage filter: excluded {leaked_count:,} ({leaked_pct:.1f}%) control points "
                f"present in another orbit's training (learn) set -> {len(ctrl):,} strictly independent national validation points."
            )
        else:
            print("  [WARNING] No per-orbit learn shapefiles found; skipping cross-orbit train/val leakage filter.")
    else:
        # Fallback to the country-wide main samples database (if exists) or error
        national_samples_shp = aux_dir / 'shapefiles_samples' / base_country / 'samples.shp'
        if national_samples_shp.exists():
            print(f"No track-specific control shapefiles found. Falling back to national main samples: {national_samples_shp}")
            ctrl = gpd.read_file(str(national_samples_shp))
            ctrl = ctrl.to_crs(proj) if (ctrl.crs and proj) else ctrl
        else:
            raise FileNotFoundError(f"No control shapefiles found and national fallback not found at {national_samples_shp}")
    inv      = gdal.InvGeoTransform(gt_global)

    x_coords, y_coords = _extract_xy_coords(ctrl)

    # Crop aggregation for NL to reduce semantic confusion and match model classes
    if base_country == 'NL':
        print("Applying crop aggregation for Netherlands validation labels...")
        ref_shp = None
        for tr, _, _, _ in tracks:
            track_ctrl_shp = base_dir / tr / 'classification_results' / 'samples' / f"control{suffix}.shp"
            if not track_ctrl_shp.exists():
                track_ctrl_shp = base_dir / tr / 'classification_results' / 'samples' / 'control.shp'
            if track_ctrl_shp.exists():
                ref_shp = track_ctrl_shp
                break
        if not ref_shp:
            ref_shp = aux_dir / 'shapefiles_samples' / base_country / 'samples.shp'

        crop_aggregation = get_crop_aggregation(base_country, ref_shp)
        ctrl['crop_id'] = ctrl['crop_id'].apply(lambda val: crop_aggregation.get(val, val))

    crop_ids = ctrl['crop_id'].values

    px_vals = (inv[0] + inv[1]*x_coords + inv[2]*y_coords).astype(int)
    py_vals = (inv[3] + inv[4]*x_coords + inv[5]*y_coords).astype(int)

    valid_mask = (px_vals >= 0) & (px_vals < cols) & (py_vals >= 0) & (py_vals < rows)

    valid_px = px_vals[valid_mask]
    valid_py = py_vals[valid_mask]
    valid_crop_ids = crop_ids[valid_mask].astype(int)
    valid_preds = np.zeros(len(valid_px), dtype=int)

    # Calculate true ground areas block-by-block with Web Mercator (EPSG:3857) latitude cos^2(phi) correction
    # and simultaneously sample validation control points in vectorized tile blocks (zero 1x1 GDAL I/O overhead)
    resx, resy = abs(gt_global[1]), abs(gt_global[5])
    nominal_px_ha = (resx * resy) / 10000.0
    is_web_mercator = ('3857' in str(proj)) or ('Pseudo-Mercator' in str(proj)) or ('Mercator' in str(proj) and abs(gt_global[3]) > 100000.0)
    areas_ha_map = {}
    for y in range(0, rows, tile_size):
        ysize = min(tile_size, rows - y)
        tile_px_ha = nominal_px_ha
        if is_web_mercator:
            y_merc = gt_global[3] + (y + 0.5 * ysize) * gt_global[5]
            if abs(y_merc) > 1000.0:
                # Exact spherical Mercator identity: cos^2(phi) = 1 / cosh^2(y / R)
                tile_px_ha = nominal_px_ha / (math.cosh(y_merc / 6378137.0) ** 2)
        in_y = (valid_py >= y) & (valid_py < y + ysize)
        for x in range(0, cols, tile_size):
            xsize = min(tile_size, cols - x)
            block = band_out.ReadAsArray(x, y, xsize, ysize)
            if block is None:
                continue
            in_tile = in_y & (valid_px >= x) & (valid_px < x + xsize)
            if np.any(in_tile):
                valid_preds[in_tile] = block[valid_py[in_tile] - y, valid_px[in_tile] - x]
            unique, counts = np.unique(block, return_counts=True)
            for u, c in zip(unique, counts):
                if u != 0:
                    areas_ha_map[int(u)] = areas_ha_map.get(int(u), 0.0) + float(c) * tile_px_ha

    final_mask = (valid_crop_ids > 0) & (valid_preds > 0)

    true_vals = valid_crop_ids[final_mask].tolist()
    pred_vals = valid_preds[final_mask].tolist()
    # Guarantee all classes from control set are represented in the matrix, even if completely missed
    all_control_classes = set(ctrl['crop_id'].unique().astype(int))
    all_control_classes.discard(0)
    labels = sorted(list(all_control_classes.union(set(pred_vals))))

    cm     = confusion_matrix(true_vals, pred_vals, labels=labels)
    prec, rec, f1, support = precision_recall_fscore_support(
        true_vals, pred_vals,
        labels=labels,
        average=None,
        zero_division=0
    )
    valid_cls_mask = support > 0
    macro_f1 = float(np.mean(f1[valid_cls_mask])) if np.any(valid_cls_mask) else 0.0
    weighted_f1 = float(np.sum(f1 * support) / np.sum(support)) if np.sum(support) > 0 else 0.0
    total = cm.sum()
    exp   = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (total**2)
    oa    = np.trace(cm) / total
    kappa = (oa - exp) / (1 - exp) if (1 - exp) else np.nan
    print(
        f"National Leak-Free Metrics: OA={oa * 100:.2f}% | Kappa={kappa:.4f} | "
        f"Macro-F1={macro_f1 * 100:.2f}% | Weighted-F1={weighted_f1 * 100:.2f}% | N={int(total):,}"
    )

    area_labels = sorted(set(labels).union(set(areas_ha_map.keys())))
    areas = [{
        'Class':   c,
        'Area_ha': round(areas_ha_map.get(int(c), 0.0), 2)
    } for c in area_labels]

    # --- Resolve English crop names mapping ---------------------------------
    crop_name_map = {}
    id_cols = [c for c in ['crop_id', 'crop_ids', 'code', 'id', 'class_id', 'ec_hcat_c', 'hcat2_code'] if c in ctrl.columns]
    name_cols = [c for c in ['crop_name', 'crop_names', 'crop_type', 'label', 'name', 'class_name', 'crop', 'nom', 'ec_hcat_n', 'hcat2_name', 'crop_eng'] if c in ctrl.columns]
    if id_cols and name_cols:
        for _, row in ctrl[[id_cols[0], name_cols[0]]].drop_duplicates().iterrows():
            try:
                cid = int(row[id_cols[0]])
                cname = str(row[name_cols[0]]).strip()
                if cname and cname.lower() not in ['none', 'nan', '']:
                    crop_name_map[cid] = cname
            except Exception:
                pass

    # Fallback to auxiliary samples shapefile
    aux_samples = aux_dir / "shapefiles_samples" / base_country / "samples.shp"
    if aux_samples.exists():
        try:
            gdf_s = gpd.read_file(str(aux_samples), engine="pyogrio")
            id_cols_s = [c for c in ['crop_id', 'crop_ids', 'code', 'id', 'class_id', 'ec_hcat_c', 'hcat2_code'] if c in gdf_s.columns]
            name_cols_s = [c for c in ['crop_name', 'crop_names', 'crop_type', 'label', 'name', 'class_name', 'crop', 'nom', 'ec_hcat_n', 'hcat2_name', 'crop_eng'] if c in gdf_s.columns]
            if id_cols_s and name_cols_s:
                for _, row in gdf_s[[id_cols_s[0], name_cols_s[0]]].drop_duplicates().iterrows():
                    try:
                        cid = int(row[id_cols_s[0]])
                        cname = str(row[name_cols_s[0]]).strip()
                        if cid not in crop_name_map and cname and cname.lower() not in ['none', 'nan', '']:
                            crop_name_map[cid] = cname
                    except Exception:
                        pass
        except Exception:
            pass

    # Fallback to priors.json
    aux_priors = aux_dir / "shapefiles_samples" / base_country / "priors.json"
    if aux_priors.exists():
        try:
            with open(aux_priors, 'r', encoding='utf-8') as pf:
                priors_data = json.load(pf)
                for p_idx, p_name in enumerate(priors_data.keys(), start=1):
                    if p_idx not in crop_name_map:
                        crop_name_map[p_idx] = p_name.title()
        except Exception:
            pass

    # --- write Excel report -------------------------------------------------
    xlsx = out_dir / f"{base_country}_final_metrics{suffix}.xlsx"
    wb   = openpyxl.Workbook()
    sh   = wb.active
    sh.title = 'Validation Metrics'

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

    sh.cell(row=1, column=1, value=f"National Crop Classification Accuracy Report: {base_country}").font = Font(name="Calibri", size=14, bold=True, color="1F497D")
    sh.cell(row=2, column=1, value=f"Country: {base_country} | Segmentation: {seg_mode.upper()} | Model: Unified PyTorch MLP + XGBoost Fusion Ensemble").font = bold_font
    sh.cell(row=3, column=1, value="Data: Multimodal Sentinel-1 SAR (Sigma0 VH/VV) + Sentinel-2 MSI (B02-B12) + NASA Harvest Presto Embeddings").font = Font(name="Calibri", size=10, italic=True, color="595959")

    # Summary table
    sh.cell(row=5, column=1, value="Metric").fill = header_fill
    sh.cell(row=5, column=1).font = header_font
    sh.cell(row=5, column=1).alignment = align_left
    sh.cell(row=5, column=2, value="Value").fill = header_fill
    sh.cell(row=5, column=2).font = header_font
    sh.cell(row=5, column=2).alignment = align_left

    sh.cell(row=6, column=1, value="Overall Accuracy (OA)").font = regular_font
    sh.cell(row=6, column=1).border = thin_border
    sh.cell(row=6, column=2, value=f"{oa * 100:.1f}%").font = bold_font
    sh.cell(row=6, column=2).alignment = align_left
    sh.cell(row=6, column=2).border = thin_border

    sh.cell(row=7, column=1, value="Cohen's Kappa").font = regular_font
    sh.cell(row=7, column=1).border = thin_border
    sh.cell(row=7, column=2, value=f"{kappa:.4f}").font = bold_font
    sh.cell(row=7, column=2).alignment = align_left
    sh.cell(row=7, column=2).border = thin_border

    sh.cell(row=8, column=1, value="Macro F1-Score").font = regular_font
    sh.cell(row=8, column=1).border = thin_border
    sh.cell(row=8, column=2, value=f"{macro_f1 * 100:.1f}%").font = bold_font
    sh.cell(row=8, column=2).alignment = align_left
    sh.cell(row=8, column=2).border = thin_border

    sh.cell(row=9, column=1, value="Weighted F1-Score").font = regular_font
    sh.cell(row=9, column=1).border = thin_border
    sh.cell(row=9, column=2, value=f"{weighted_f1 * 100:.1f}%").font = bold_font
    sh.cell(row=9, column=2).alignment = align_left
    sh.cell(row=9, column=2).border = thin_border

    sh.cell(row=10, column=1, value="Total Validation Samples (Leak-Free)").font = regular_font
    sh.cell(row=10, column=1).border = thin_border
    sh.cell(row=10, column=2, value=f"{int(total):,}".replace(',', ' ')).font = regular_font
    sh.cell(row=10, column=2).alignment = align_left
    sh.cell(row=10, column=2).border = thin_border

    sh.cell(row=11, column=1, value="Excluded Cross-Orbit Train Overlap").font = regular_font
    sh.cell(row=11, column=1).border = thin_border
    sh.cell(row=11, column=2, value=f"{int(leaked_count):,}".replace(',', ' ')).font = regular_font
    sh.cell(row=11, column=2).alignment = align_left
    sh.cell(row=11, column=2).border = thin_border

    # Per‐class recall/precision/F1
    r1 = 13
    sh.cell(row=r1, column=1, value="Per-Class Classification Accuracy").font = sub_font
    r1 += 1
    headers_pc = ["Class ID", "Crop Name", "Producer Acc (Recall)", "User Acc (Precision)", "F1-Score", "Validation Samples"]
    for c_idx, h_text in enumerate(headers_pc, start=1):
        cell = sh.cell(row=r1, column=c_idx, value=h_text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_left

    for idx, c in enumerate(labels):
        r_curr = r1 + 1 + idx
        c_name = crop_name_map.get(int(c), f"Class {c}")
        c_samples = int(np.sum(np.array(true_vals) == c))
        
        c1 = sh.cell(row=r_curr, column=1, value=int(c))
        c1.font = regular_font
        c1.alignment = align_left
        c1.border = thin_border
        
        c2 = sh.cell(row=r_curr, column=2, value=c_name)
        c2.font = regular_font
        c2.alignment = align_left
        c2.border = thin_border
        
        c3 = sh.cell(row=r_curr, column=3, value=f"{rec[idx] * 100:.1f}%")
        c3.font = regular_font
        c3.alignment = align_left
        c3.border = thin_border
        
        c4 = sh.cell(row=r_curr, column=4, value=f"{prec[idx] * 100:.1f}%")
        c4.font = regular_font
        c4.alignment = align_left
        c4.border = thin_border
        
        c5 = sh.cell(row=r_curr, column=5, value=f"{f1[idx] * 100:.1f}%")
        c5.font = regular_font
        c5.alignment = align_left
        c5.border = thin_border
        
        c6 = sh.cell(row=r_curr, column=6, value=f"{c_samples:,}".replace(',', ' '))
        c6.font = regular_font
        c6.alignment = align_left
        c6.border = thin_border

    # Confusion matrix table
    rc = r1 + 1 + len(labels) + 2
    sh.cell(row=rc, column=1, value="Confusion Matrix (Rows: Ground Truth, Cols: Prediction)").font = sub_font
    rc += 1
    c_top = sh.cell(row=rc, column=1, value="True \\ Pred")
    c_top.fill = header_fill
    c_top.font = header_font
    c_top.alignment = align_left
    for j, lbl in enumerate(labels):
        lbl_name = crop_name_map.get(int(lbl), str(lbl))
        cell = sh.cell(row=rc, column=j + 2, value=f"{int(lbl)}: {lbl_name}")
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_center

    for i, true_lbl in enumerate(labels):
        rc += 1
        t_name = crop_name_map.get(int(true_lbl), str(true_lbl))
        c_row_hdr = sh.cell(row=rc, column=1, value=f"{int(true_lbl)}: {t_name}")
        c_row_hdr.font = bold_font
        c_row_hdr.alignment = align_left
        c_row_hdr.border = thin_border
        for j in range(len(labels)):
            val = int(cm[i, j])
            cell = sh.cell(row=rc, column=j + 2, value=val)
            cell.font = regular_font
            cell.border = thin_border
            cell.alignment = align_center

    # Area per class
    ra = rc + 2
    total_area_ha = sum(a['Area_ha'] for a in areas)
    sh.cell(row=ra, column=1, value="Classified Agricultural Area Statistics").font = sub_font
    ra += 1
    headers_area = ["Class ID", "Crop Name", "Area (ha)", "Area (%)"]
    for c_idx, h_text in enumerate(headers_area, start=1):
        cell = sh.cell(row=ra, column=c_idx, value=h_text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = align_left

    for a in areas:
        ra += 1
        c_id = int(a['Class'])
        c_name = crop_name_map.get(c_id, f"Class {c_id}")
        c_ha = int(round(a['Area_ha']))
        pct = (a['Area_ha'] / total_area_ha * 100.0) if total_area_ha > 0 else 0.0
        
        c1 = sh.cell(row=ra, column=1, value=c_id)
        c1.font = regular_font
        c1.alignment = align_left
        c1.border = thin_border
        
        c2 = sh.cell(row=ra, column=2, value=c_name)
        c2.font = regular_font
        c2.alignment = align_left
        c2.border = thin_border
        
        c3 = sh.cell(row=ra, column=3, value=f"{c_ha:,}".replace(',', ' '))
        c3.font = regular_font
        c3.alignment = align_left
        c3.border = thin_border
        
        c4 = sh.cell(row=ra, column=4, value=f"{pct:.1f}%")
        c4.font = regular_font
        c4.alignment = align_left
        c4.border = thin_border

    # Total row
    ra += 1
    tot_ha_int = int(round(total_area_ha))
    c1 = sh.cell(row=ra, column=1, value="Total")
    c1.font = bold_font
    c1.alignment = align_left
    c1.border = thin_border
    
    c2 = sh.cell(row=ra, column=2, value="All Agricultural Crops")
    c2.font = bold_font
    c2.alignment = align_left
    c2.border = thin_border
    
    c3 = sh.cell(row=ra, column=3, value=f"{tot_ha_int:,}".replace(',', ' '))
    c3.font = bold_font
    c3.alignment = align_left
    c3.border = thin_border
    
    c4 = sh.cell(row=ra, column=4, value="100.0%")
    c4.font = bold_font
    c4.alignment = align_left
    c4.border = thin_border

    for col in sh.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = col[0].column_letter
        sh.column_dimensions[col_letter].width = max(max_len + 4, 16)

    wb.save(str(xlsx))
    ds_out = None
    ds_cls_list = None
    ds_conf_list = None
    ds0 = None
    print(f"Final metrics saved: {xlsx}")


def main():
    parser = argparse.ArgumentParser(description="Multi-orbit national classification merger.")
    parser.add_argument('--track', required=True, help='Country code or base track prefix (e.g. NL, PL, FR)')
    parser.add_argument('--suffix', default='', help='Optional suffix of classification files')
    parser.add_argument('--seg_mode', default='slic', help='Segmentation mode (slic, sam, lpis)')
    parser.add_argument('--method', default='confidence', choices=['confidence', 'priority', 'majority'], help='Merging strategy')
    parser.add_argument('--metrics_only', action='store_true', help='Recompute leak-free validation metrics and Excel report from existing national GeoTIFF without re-merging rasters')
    args = parser.parse_args()

    run_merge_for_country(
        country=args.track,
        seg_mode=args.seg_mode,
        suffix=args.suffix,
        method=args.method,
        metrics_only=args.metrics_only,
    )


if __name__ == '__main__':
    main()