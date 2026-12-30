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
import sys
from pathlib import Path
from typing import List, Optional, Tuple
import json
import numpy as np
from osgeo import gdal
from scipy.spatial import cKDTree

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from common.europe_config import compute_pixel_area_ha_per_row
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
    band_conf_out=None,
) -> None:
    """
    Apply GDAL SieveFilter block-by-block with a halo buffer to keep RAM bounded on large countries.
    When `band_conf_out` is provided, synchronizes confidence values at pixels modified by sieving.
    """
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

            orig_core = blk[core_y0 : core_y0 + h_in, core_x0 : core_x0 + w_in].copy()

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
            changed = (sieved_core != orig_core)
            band_out.WriteArray(sieved_core, x0, y0)

            if band_conf_out is not None and np.any(changed):
                conf_blk = band_conf_out.ReadAsArray(x0, y0, w_in, h_in)
                if conf_blk is not None:
                    conf_f = conf_blk.astype(np.float32)
                    # Estimate neighbor confidence using local mean over unchanged matching-class 3x3 neighbors
                    from scipy.ndimage import uniform_filter
                    keep_px = (~changed) & (sieved_core > 0)
                    sum_nb = uniform_filter(np.where(keep_px, conf_f, 0.0), size=3, mode='nearest') * 9.0
                    cnt_nb = uniform_filter(keep_px.astype(np.float32), size=3, mode='nearest') * 9.0
                    local_fill = np.where(cnt_nb > 0.5, sum_nb / np.maximum(cnt_nb, 1.0), 0.0)
                    conf_f = np.where(
                        sieved_core <= 0,
                        0.0,
                        np.where(changed, local_fill, conf_f)
                    )
                    band_conf_out.WriteArray(conf_f.astype(np.float32), x0, y0)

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
    tolerance_m: float = 15.0,
) -> Tuple[object, int, int]:
    """
    Deduplicates merged per-orbit validation samples and excludes any point that
    appeared in a training ('learn') set either by spatial proximity (<= tolerance_m)
    OR by matching parcel/segment ID. Never falls back to leaked points if 100% overlap occurs.

    Returns:
        (filtered_ctrl_gdf_in_target_crs, duplicates_dropped, cross_orbit_leaked_excluded)
    """
    if ctrl_gdf is None or len(ctrl_gdf) == 0:
        return ctrl_gdf, 0, 0

    ctrl_proj = ctrl_gdf.to_crs(target_crs) if (ctrl_gdf.crs and target_crs) else ctrl_gdf.copy()
    is_geo = bool(ctrl_proj.crs is not None and ctrl_proj.crs.is_geographic)
    round_dec = 6 if is_geo else 1
    tol = (float(tolerance_m) / 111320.0) if is_geo else float(tolerance_m)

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

    # Collect spatial coords AND parcel/segment IDs from learn sets
    learn_xy_chunks = []
    global_id_cols = ['parcel_id', 'lpis_id', 'brp_id', 'rpg_id', 'fid']
    ctrl_cols_lower = {str(c).lower(): c for c in ctrl_dedup.columns}
    has_src_track = ('_source_track' in ctrl_dedup.columns) and any('_source_track' in getattr(lg, 'columns', []) for lg in learn_gdfs if lg is not None)

    learn_global_ids = {k: set() for k in global_id_cols}
    learn_track_seg_ids = set()  # (source_track, seg_id)
    learn_seg_ids_plain = set()

    for lgdf in learn_gdfs:
        if lgdf is None or len(lgdf) == 0:
            continue
        lgdf_proj = lgdf.to_crs(target_crs) if (lgdf.crs and target_crs) else lgdf
        lx, ly = _extract_xy_coords(lgdf_proj)
        valid_l = (~np.isnan(lx)) & (~np.isnan(ly))
        if np.any(valid_l):
            learn_xy_chunks.append(np.column_stack([lx[valid_l], ly[valid_l]]))

        l_cols_lower = {str(c).lower(): c for c in lgdf.columns}
        for gk in global_id_cols:
            if gk in l_cols_lower and gk in ctrl_cols_lower:
                vals = lgdf[l_cols_lower[gk]].dropna().tolist()
                learn_global_ids[gk].update(vals)
        if 'seg_id' in l_cols_lower and 'seg_id' in ctrl_cols_lower:
            s_vals = lgdf[l_cols_lower['seg_id']].dropna().astype(np.int64).tolist()
            if has_src_track and '_source_track' in lgdf.columns:
                t_vals = lgdf['_source_track'].astype(str).tolist()
                for tv, sv in zip(t_vals, s_vals):
                    if sv > 0:
                        learn_track_seg_ids.add((tv, int(sv)))
            else:
                learn_seg_ids_plain.update(int(sv) for sv in s_vals if sv > 0)

    leaked_mask = np.zeros(len(ctrl_dedup), dtype=bool)
    if learn_xy_chunks:
        learn_xy = np.vstack(learn_xy_chunks)
        clean_cx, clean_cy = _extract_xy_coords(ctrl_dedup)
        ctrl_xy = np.column_stack([clean_cx, clean_cy])
        tree = cKDTree(learn_xy)
        dists, _ = tree.query(ctrl_xy, k=1)
        leaked_mask |= (dists <= tol)

    for gk in global_id_cols:
        if learn_global_ids[gk] and gk in ctrl_cols_lower:
            leaked_mask |= ctrl_dedup[ctrl_cols_lower[gk]].isin(learn_global_ids[gk]).to_numpy()

    if 'seg_id' in ctrl_cols_lower:
        c_seg = ctrl_dedup[ctrl_cols_lower['seg_id']].fillna(0).astype(np.int64).to_numpy()
        if has_src_track and learn_track_seg_ids:
            c_trk = ctrl_dedup['_source_track'].astype(str).to_numpy()
            seg_leak = np.array([(t, int(s)) in learn_track_seg_ids for t, s in zip(c_trk, c_seg)], dtype=bool)
            leaked_mask |= seg_leak
        elif learn_seg_ids_plain:
            leaked_mask |= np.isin(c_seg, list(learn_seg_ids_plain))

    leaked_count = int(np.sum(leaked_mask))
    if leaked_count == 0:
        return ctrl_dedup, dup_dropped, 0

    clean_ctrl = ctrl_dedup.loc[~leaked_mask].reset_index(drop=True)
    if len(clean_ctrl) == 0:
        print(
            f"  [WARNING] All {len(ctrl_dedup):,} deduplicated validation points overlapped training sets "
            f"(spatial <= {tolerance_m}m or shared parcel ID); returning 0 validation points (never falling back to leaked samples)."
        )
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


def _resolve_national_agri_mask(aux_dir: Path, base_dir: Path, country: str) -> Optional[Path]:
    """Resolves optional country-level agricultural mask raster."""
    agrimasks_dir = aux_dir / "raster_files" / "AgriMasks" / country
    candidates = [
        agrimasks_dir / f"{country}_agri_mask_allcrops_epsg3857.tif",
        agrimasks_dir / f"{country}_agri_mask_3class_epsg3857.tif",
        aux_dir / "raster_files" / f"{country}_arable.tif",
        aux_dir / "raster_files" / f"{country}_agri_mask.tif",
    ]
    for c in candidates:
        if c.exists():
            return c
    if agrimasks_dir.exists():
        tifs = sorted(agrimasks_dir.glob("*.tif"))
        if tifs:
            return tifs[0]
    return None


def _find_track_lpis_seg(base_dir: Path, tr: str, country: str) -> Optional[Path]:
    """Resolves per-track LPIS segmentation raster if available."""
    norm_tr = tr.replace('\\', '/')
    sanitized = norm_tr.replace('/', '_')
    prefix = sanitized if sanitized.upper().startswith(country.upper() + "_") else f"{country}_{sanitized}"
    candidates = [
        base_dir / norm_tr / '2_classification' / '0_segmentation' / f"{prefix}_segmentation_lpis.tif",
        base_dir / norm_tr / '2_classification' / '0_segmentation' / f"{sanitized}_segmentation_lpis.tif",
        base_dir / norm_tr / 'classification_results' / 'segmentation' / f"{prefix}_segmentation_lpis.tif",
        base_dir / norm_tr / 'classification_results' / 'segmentation' / f"{sanitized}_segmentation_lpis.tif",
    ]
    return next((c for c in candidates if c.exists()), None)


def run_merge_for_country(
    country: str,
    seg_mode: str = 'slic',
    suffix: str = '',
    method: str = 'confidence',
    metrics_only: bool = False,
    lpis_vector: Optional[str] = None,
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
    ds_seg_vrts = None
    ds_agri_vrt = None
    ds_conf_out = None
    ds_out = None
    ds0 = None
    temp_lpis_tif = None

    try:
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
                ds_tmp = gdal.Open(str(cls_fp))
                gt = ds_tmp.GetGeoTransform()
                c, r = ds_tmp.RasterXSize, ds_tmp.RasterYSize
                minX = gt[0]
                maxY = gt[3]
                maxX = gt[0] + c * gt[1]
                minY = gt[3] + r * gt[5]
                extents.append((minX, maxY, maxX, minY))
                ds_tmp = None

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

            for tr, country_t, cls_fp, conf_fp in tracks:
                vrt_cls = gdal.Warp(
                    '', str(cls_fp), format='VRT',
                    width=cols, height=rows,
                    outputBounds=(minX, minY, maxX, maxY),
                    dstSRS=proj,
                    resampleAlg=gdal.GRA_NearestNeighbour
                )
                ds_cls_list.append(vrt_cls)
                nodata_vals.append(vrt_cls.GetRasterBand(1).GetNoDataValue())

                vrt_conf = gdal.Warp(
                    '', str(conf_fp), format='VRT',
                    width=cols, height=rows,
                    outputBounds=(minX, minY, maxX, maxY),
                    dstSRS=proj,
                    resampleAlg=gdal.GRA_NearestNeighbour
                )
                ds_conf_list.append(vrt_conf)

            # Optional national agricultural mask VRT
            agri_mask_fp = _resolve_national_agri_mask(aux_dir, base_dir, base_country)
            if agri_mask_fp and agri_mask_fp.exists():
                print(f"Applying national agricultural mask during merge: {agri_mask_fp.name}")
                ds_agri_vrt = gdal.Warp(
                    '', str(agri_mask_fp), format='VRT',
                    width=cols, height=rows,
                    outputBounds=(minX, minY, maxX, maxY),
                    dstSRS=proj,
                    resampleAlg=gdal.GRA_NearestNeighbour
                )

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
            # without bridging wide water bodies/gaps across separate fragments
            ov_scale = 16
            ov_cols = max(64, int(math.ceil(cols / ov_scale)))
            ov_rows = max(64, int(math.ceil(rows / ov_scale)))
            orbit_edge_weights_ov = []
            if len(tracks) >= 2:
                from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
                feather_ov_px = 16.0  # ~2.5 km smooth cosine taper at outer swath boundaries
                for i in range(len(tracks)):
                    try:
                        ov_cls = ds_cls_list[i].GetRasterBand(1).ReadAsArray(0, 0, cols, rows, ov_cols, ov_rows)
                        nod = nodata_vals[i]
                        if ov_cls is not None:
                            valid_ov = (ov_cls > 0) & (ov_cls != nod if nod is not None else True)
                            swath_hull = binary_fill_holes(
                                binary_closing(valid_ov, structure=np.ones((5, 5), dtype=bool))
                            )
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

            # Optional LPIS parcel-level consensus setup
            use_lpis_consensus = False
            lpis_uf_parent = {}

            def _lpis_find(node: int) -> int:
                path = []
                while lpis_uf_parent.get(node, node) != node:
                    path.append(node)
                    node = lpis_uf_parent[node]
                for p_n in path:
                    lpis_uf_parent[p_n] = node
                return node

            def _lpis_union(a: int, b: int):
                ra, rb = _lpis_find(a), _lpis_find(b)
                if ra != rb:
                    if ra < rb:
                        lpis_uf_parent[rb] = ra
                    else:
                        lpis_uf_parent[ra] = rb

            if (seg_mode or '').lower() == 'lpis':
                track_seg_fps = [_find_track_lpis_seg(base_dir, tr, country_t) for tr, country_t, _, _ in tracks]
                if all(fp is not None for fp in track_seg_fps):
                    ds_seg_vrts = [
                        gdal.Warp(
                            '', str(fp), format='VRT',
                            width=cols, height=rows,
                            outputBounds=(minX, minY, maxX, maxY),
                            dstSRS=proj,
                            resampleAlg=gdal.GRA_NearestNeighbour
                        )
                        for fp in track_seg_fps
                    ]
                    use_lpis_consensus = True
                    print(f"LPIS parcel consensus enabled across {len(ds_seg_vrts)} track LPIS segmentation rasters.")
                    if len(ds_seg_vrts) >= 2:
                        # Pass 0: Unify overlapping LPIS parcel IDs across tracks via dominant overlap matching
                        pair_counts = {}
                        gid_ov_counts = {}
                        for y in range(0, rows, tile_size):
                            ysize = min(tile_size, rows - y)
                            for x in range(0, cols, tile_size):
                                xsize = min(tile_size, cols - x)
                                s_blk = [dsv.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize) for dsv in ds_seg_vrts]
                                if any(b is None for b in s_blk):
                                    continue
                                for i in range(len(ds_seg_vrts)):
                                    si = s_blk[i]
                                    vi = si > 0
                                    if not np.any(vi):
                                        continue
                                    for j in range(i + 1, len(ds_seg_vrts)):
                                        sj = s_blk[j]
                                        both = vi & (sj > 0)
                                        if not np.any(both):
                                            continue
                                        gi = ((np.int64(i) << 32) | si[both].astype(np.int64))
                                        gj = ((np.int64(j) << 32) | sj[both].astype(np.int64))
                                        pairs, cnts = np.unique(np.column_stack([gi, gj]), axis=0, return_counts=True)
                                        for (pa, pb), c_val in zip(pairs, cnts):
                                            ia, ib, ic = int(pa), int(pb), int(c_val)
                                            k_ab = (ia, ib)
                                            pair_counts[k_ab] = pair_counts.get(k_ab, 0) + ic
                                            gid_ov_counts[ia] = gid_ov_counts.get(ia, 0) + ic
                                            gid_ov_counts[ib] = gid_ov_counts.get(ib, 0) + ic
                        for (ia, ib), ic in pair_counts.items():
                            min_ov = min(gid_ov_counts.get(ia, ic), gid_ov_counts.get(ib, ic))
                            if ic >= 0.5 * max(min_ov, 1):
                                _lpis_union(ia, ib)
                        if lpis_uf_parent:
                            # Path-compress all keys to root IDs once
                            for k_id in list(lpis_uf_parent.keys()):
                                lpis_uf_parent[k_id] = _lpis_find(k_id)
                elif lpis_vector and Path(lpis_vector).exists():
                    print(f"Rasterizing external LPIS vector for parcel consensus: {lpis_vector}")
                    temp_lpis_tif = out_dir / f"_temp_lpis_national_{base_country}.tif"
                    gdf_lpis = gpd.read_file(str(lpis_vector))
                    if gdf_lpis.crs and proj:
                        from pyproj import CRS
                        gdf_lpis = gdf_lpis.to_crs(CRS.from_wkt(proj))
                    gdf_lpis['_pid'] = np.arange(1, len(gdf_lpis) + 1, dtype=np.int32)
                    tmp_vec = out_dir / f"_temp_lpis_national_{base_country}.gpkg"
                    gdf_lpis[['_pid', 'geometry']].to_file(str(tmp_vec), driver="GPKG", engine="pyogrio")
                    ds_lp_out = drv.Create(str(temp_lpis_tif), cols, rows, 1, gdal.GDT_Int32, options=['COMPRESS=DEFLATE', 'TILED=YES'])
                    ds_lp_out.SetGeoTransform(gt_global)
                    ds_lp_out.SetProjection(proj)
                    ds_lp_out.GetRasterBand(1).SetNoDataValue(0)
                    ds_lp_out.GetRasterBand(1).Fill(0)
                    gdal.Rasterize(ds_lp_out, str(tmp_vec), attribute='_pid')
                    ds_lp_out.FlushCache()
                    ds_seg_vrts = [ds_lp_out]
                    use_lpis_consensus = True
                    try:
                        os.remove(tmp_vec)
                    except Exception:
                        pass
                else:
                    print("  [INFO] Per-track LPIS segmentation rasters unavailable; performing feathered merge without pixel SieveFilter.")

            parcel_cls_votes = {}   # (root_pid, cls_id) -> weighted_vote_sum
            parcel_conf_sums = {}   # (root_pid, cls_id) -> [raw_conf_sum, count]
            parcel_pids_seen = set()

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

                    agri_keep = None
                    if ds_agri_vrt is not None:
                        agri_blk = ds_agri_vrt.GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                        if agri_blk is not None:
                            agri_keep = (agri_blk > 0)

                    if use_lpis_consensus and ds_seg_vrts is not None:
                        # Compute canonical root LPIS parcel ID per pixel across track LPIS segmentation rasters
                        pid_blk = np.zeros((ysize, xsize), dtype=np.int64)
                        if len(ds_seg_vrts) == 1 and len(tracks) > 1:
                            s_global = ds_seg_vrts[0].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                            if s_global is not None:
                                pid_blk = np.where(s_global > 0, s_global.astype(np.int64), 0)
                        else:
                            for i in range(len(ds_seg_vrts)):
                                s_i = ds_seg_vrts[i].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                                if s_i is None:
                                    continue
                                take = (pid_blk == 0) & (s_i > 0)
                                if np.any(take):
                                    gids = (np.int64(i) << 32) | s_i[take].astype(np.int64)
                                    if lpis_uf_parent:
                                        u_g, inv_g = np.unique(gids, return_inverse=True)
                                        roots = np.array([lpis_uf_parent.get(int(g), int(g)) for g in u_g], dtype=np.int64)
                                        pid_blk[take] = roots[inv_g]
                                    else:
                                        pid_blk[take] = gids

                        if agri_keep is not None:
                            pid_blk[~agri_keep] = 0

                        # Accumulate feathered confidence votes per (root_pid, cls) across all tracks covering this tile
                        for i in range(len(tracks)):
                            ci = c_stack[i]
                            w_i = np.where(np.isfinite(cf_stack[i]), cf_stack[i], 0.0)
                            r_i = raw_cf_stack[i]
                            v_px = (pid_blk > 0) & (ci > 0) & (w_i > 0.0)
                            if not np.any(v_px):
                                continue
                            p_v = pid_blk[v_px]
                            c_v = ci[v_px].astype(np.int64)
                            w_v = w_i[v_px].astype(np.float64)
                            r_v = r_i[v_px].astype(np.float64)
                            # Encode (pid, cls) into unique pairs using structured array/unique
                            keys_2d = np.column_stack([p_v, c_v])
                            u_pairs, inv_p, cnts_p = np.unique(keys_2d, axis=0, return_inverse=True, return_counts=True)
                            sum_w = np.bincount(inv_p, weights=w_v)
                            sum_r = np.bincount(inv_p, weights=r_v)
                            for (pid_val, cls_val), sw, sr, sc in zip(u_pairs, sum_w, sum_r, cnts_p):
                                pv, cv = int(pid_val), int(cls_val)
                                parcel_pids_seen.add(pv)
                                pdict = parcel_cls_votes.get(pv)
                                if pdict is None:
                                    parcel_cls_votes[pv] = {cv: float(sw)}
                                    parcel_conf_sums[pv] = {cv: [float(sr), int(sc)]}
                                else:
                                    pdict[cv] = pdict.get(cv, 0.0) + float(sw)
                                    c_rec = parcel_conf_sums[pv].get(cv)
                                    if c_rec is None:
                                        parcel_conf_sums[pv][cv] = [float(sr), int(sc)]
                                    else:
                                        c_rec[0] += float(sr)
                                        c_rec[1] += int(sc)

                    method_norm = (method or 'confidence').lower()
                    if method_norm == 'priority':
                        valid_m = (c_stack > 0) & (~np.isnan(cf_stack))
                        idx = np.argmax(valid_m, axis=0)
                        final_block = np.take_along_axis(c_stack, idx[None, :, :], axis=0)[0]
                        final_conf_block = np.take_along_axis(raw_cf_stack, idx[None, :, :], axis=0)[0]
                        no_valid = ~np.any(valid_m, axis=0)
                        final_block[no_valid] = 0
                        final_conf_block[no_valid] = 0.0
                    elif method_norm == 'majority':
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
                            ov_classes = c_stack[:, overlap_mask]
                            ov_confs = np.where(np.isnan(cf_stack[:, overlap_mask]), 0.0, cf_stack[:, overlap_mask])
                            ov_raw_confs = raw_cf_stack[:, overlap_mask]
                            u_classes = [int(u) for u in np.unique(ov_classes) if u > 0]
                            if len(u_classes) > 1:
                                best_cls = np.zeros(ov_classes.shape[1], dtype=np.int32)
                                best_conf = np.zeros(ov_classes.shape[1], dtype=np.float32)
                                best_score = np.full(ov_classes.shape[1], -1.0, dtype=np.float32)
                                for uc in u_classes:
                                    m_uc = (ov_classes == uc)
                                    score_uc = np.sum(m_uc, axis=0).astype(np.float32) + np.max(np.where(m_uc, ov_confs, 0.0), axis=0) * 0.99
                                    better = score_uc > best_score
                                    best_score[better] = score_uc[better]
                                    best_cls[better] = uc
                                    best_conf[better] = np.max(np.where(m_uc, ov_raw_confs, 0.0), axis=0)[better]
                                final_block[overlap_mask] = best_cls
                                final_conf_block[overlap_mask] = best_conf
                    else:
                        cf_stack[np.isnan(cf_stack)] = -np.inf
                        idx = np.argmax(cf_stack, axis=0)
                        final_block = np.take_along_axis(c_stack, idx[None, :, :], axis=0)[0]
                        final_conf_block = np.take_along_axis(raw_cf_stack, idx[None, :, :], axis=0)[0]
                        no_valid = np.all(np.isneginf(cf_stack), axis=0)
                        final_block[no_valid] = 0
                        final_conf_block[no_valid] = 0.0

                    if agri_keep is not None:
                        final_block[~agri_keep] = 0
                        final_conf_block[~agri_keep] = 0.0

                    band_out.WriteArray(final_block, x, y)
                    band_conf_out.WriteArray(final_conf_block, x, y)

            # Pass 2 for LPIS mode: write single consensus class & mean confidence per parcel
            if use_lpis_consensus and parcel_pids_seen and ds_seg_vrts is not None:
                print(f"Applying parcel-level LPIS consensus across {len(parcel_pids_seen):,} parcels (zero fractured parcels)...")
                win_cls_map = {}
                win_conf_map = {}
                for pv, votes in parcel_cls_votes.items():
                    best_c = max(votes.items(), key=lambda kv: kv[1])[0]
                    sr, sc = parcel_conf_sums[pv][best_c]
                    win_cls_map[pv] = int(best_c)
                    win_conf_map[pv] = float(sr / max(sc, 1))
                parcel_cls_votes.clear()
                parcel_conf_sums.clear()

                for y in range(0, rows, tile_size):
                    ysize = min(tile_size, rows - y)
                    for x in range(0, cols, tile_size):
                        xsize = min(tile_size, cols - x)
                        cur_cls = band_out.ReadAsArray(x, y, xsize, ysize)
                        if cur_cls is None or not np.any(cur_cls > 0):
                            continue
                        cur_conf = band_conf_out.ReadAsArray(x, y, xsize, ysize)

                        pid_blk = np.zeros((ysize, xsize), dtype=np.int64)
                        if len(ds_seg_vrts) == 1 and len(tracks) > 1:
                            s_global = ds_seg_vrts[0].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                            if s_global is not None:
                                pid_blk = np.where(s_global > 0, s_global.astype(np.int64), 0)
                        else:
                            for i in range(len(ds_seg_vrts)):
                                s_i = ds_seg_vrts[i].GetRasterBand(1).ReadAsArray(x, y, xsize, ysize)
                                if s_i is None:
                                    continue
                                take = (pid_blk == 0) & (s_i > 0)
                                if np.any(take):
                                    gids = (np.int64(i) << 32) | s_i[take].astype(np.int64)
                                    if lpis_uf_parent:
                                        u_g, inv_g = np.unique(gids, return_inverse=True)
                                        roots = np.array([lpis_uf_parent.get(int(g), int(g)) for g in u_g], dtype=np.int64)
                                        pid_blk[take] = roots[inv_g]
                                    else:
                                        pid_blk[take] = gids

                        has_p = (pid_blk > 0) & (cur_cls > 0)
                        if not np.any(has_p):
                            continue
                        u_p, inv_p = np.unique(pid_blk[has_p], return_inverse=True)
                        map_cls = np.array([win_cls_map.get(int(p), 0) for p in u_p], dtype=np.int32)
                        map_cnf = np.array([win_conf_map.get(int(p), 0.0) for p in u_p], dtype=np.float32)
                        valid_u = map_cls > 0
                        if not np.any(valid_u):
                            continue
                        upd_cls = map_cls[inv_p]
                        upd_cnf = map_cnf[inv_p]
                        keep_upd = upd_cls > 0
                        out_c_sub = cur_cls[has_p]
                        out_f_sub = cur_conf[has_p]
                        out_c_sub[keep_upd] = upd_cls[keep_upd]
                        out_f_sub[keep_upd] = upd_cnf[keep_upd]
                        cur_cls[has_p] = out_c_sub
                        cur_conf[has_p] = out_f_sub
                        band_out.WriteArray(cur_cls, x, y)
                        band_conf_out.WriteArray(cur_conf, x, y)

            ds_out.FlushCache()
            ds_conf_out.FlushCache()

            # Skip pixel-wise SieveFilter in LPIS mode (preserves all cadastral boundaries intact)
            if (seg_mode or '').lower() == 'lpis':
                print("Skipping pixel-wise SieveFilter in LPIS cadastral mode to preserve all parcel geometries.")
            else:
                print("Applying halo-tiled SieveFilter (<4 px slivers) with synchronized confidence updates...")
                apply_tiled_sieve_filter(
                    band_out, cols, rows, threshold=4, connectedness=8, sieve_tile=8192, halo=16,
                    band_conf_out=band_conf_out,
                )
                ds_out.FlushCache()
                ds_conf_out.FlushCache()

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
        for tr, country_t, _, _ in tracks:
            track_ctrl_shp = _find_track_sample_shapefile(base_dir, tr, 'control', suffix, seg_mode)
            if track_ctrl_shp and track_ctrl_shp.exists():
                try:
                    gdf = gpd.read_file(str(track_ctrl_shp))
                    if not gdf.empty:
                        gdf['_source_track'] = tr
                        ctrl_list.append(gdf)
                        print(f"  Loaded {len(gdf)} control points from {tr} ({track_ctrl_shp.name})")
                except Exception as e:
                    print(f"  [WARNING] Failed to load control points from {tr}: {e}")

            track_learn_shp = _find_track_sample_shapefile(base_dir, tr, 'learn', suffix, seg_mode)
            if track_learn_shp and track_learn_shp.exists():
                try:
                    lgdf = gpd.read_file(str(track_learn_shp))
                    if not lgdf.empty:
                        lgdf['_source_track'] = tr
                        learn_list.append(lgdf)
                except Exception as e:
                    print(f"  [WARNING] Failed to load learn points from {tr}: {e}")

        leaked_count = 0
        if ctrl_list:
            ctrl_raw = pd.concat(ctrl_list, ignore_index=True)
            ctrl, dup_dropped, leaked_count = filter_cross_orbit_validation_leakage(
                ctrl_raw, learn_list, target_crs=proj, tolerance_m=15.0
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
            national_samples_shp = aux_dir / 'shapefiles_samples' / base_country / 'samples.shp'
            if national_samples_shp.exists():
                print(f"No track-specific control shapefiles found. Falling back to national main samples: {national_samples_shp}")
                ctrl = gpd.read_file(str(national_samples_shp))
                ctrl = ctrl.to_crs(proj) if (ctrl.crs and proj) else ctrl
            else:
                raise FileNotFoundError(f"No control shapefiles found and national fallback not found at {national_samples_shp}")

        inv = gdal.InvGeoTransform(gt_global)
        x_coords, y_coords = _extract_xy_coords(ctrl)

        # Crop aggregation for NL to reduce semantic confusion and match model classes
        if base_country == 'NL' and len(ctrl) > 0:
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

        crop_ids = ctrl['crop_id'].values if len(ctrl) > 0 else np.empty(0, dtype=int)

        px_vals = np.floor(inv[0] + inv[1] * x_coords + inv[2] * y_coords).astype(int) if len(x_coords) > 0 else np.empty(0, dtype=int)
        py_vals = np.floor(inv[3] + inv[4] * x_coords + inv[5] * y_coords).astype(int) if len(y_coords) > 0 else np.empty(0, dtype=int)

        valid_mask = (px_vals >= 0) & (px_vals < cols) & (py_vals >= 0) & (py_vals < rows)

        valid_px = px_vals[valid_mask]
        valid_py = py_vals[valid_mask]
        valid_crop_ids = crop_ids[valid_mask].astype(int) if len(crop_ids) > 0 else np.empty(0, dtype=int)
        valid_preds = np.zeros(len(valid_px), dtype=int)

        # Calculate exact ellipsoidal ground areas row-by-row (supports EPSG:3857 and EPSG:3035)
        row_px_ha = compute_pixel_area_ha_per_row(gt_global, rows, proj)
        areas_ha_map = {}
        for y in range(0, rows, tile_size):
            ysize = min(tile_size, rows - y)
            row_w = row_px_ha[y:y + ysize]
            in_y = (valid_py >= y) & (valid_py < y + ysize)
            for x in range(0, cols, tile_size):
                xsize = min(tile_size, cols - x)
                block = band_out.ReadAsArray(x, y, xsize, ysize)
                if block is None:
                    continue
                in_tile = in_y & (valid_px >= x) & (valid_px < x + xsize)
                if np.any(in_tile):
                    valid_preds[in_tile] = block[valid_py[in_tile] - y, valid_px[in_tile] - x]
                v_blk = block[block > 0]
                if v_blk.size > 0:
                    unique = np.unique(v_blk)
                    if len(unique) <= 64:
                        for u in unique:
                            row_cnts = np.count_nonzero(block == u, axis=1)
                            areas_ha_map[int(u)] = areas_ha_map.get(int(u), 0.0) + float(np.dot(row_cnts, row_w))
                    else:
                        mean_w = float(np.mean(row_w))
                        u_b, c_b = np.unique(v_blk, return_counts=True)
                        for u, c in zip(u_b, c_b):
                            areas_ha_map[int(u)] = areas_ha_map.get(int(u), 0.0) + float(c) * mean_w

        in_bounds_valid_mask = valid_crop_ids > 0
        final_mask = in_bounds_valid_mask & (valid_preds > 0)
        n_in_bounds = int(np.sum(in_bounds_valid_mask))
        n_evaluated = int(np.sum(final_mask))
        coverage_pct = (100.0 * n_evaluated / n_in_bounds) if n_in_bounds > 0 else 0.0

        true_vals = valid_crop_ids[final_mask].tolist()
        pred_vals = valid_preds[final_mask].tolist()
        all_control_classes = set(ctrl['crop_id'].unique().astype(int)) if len(ctrl) > 0 else set()
        all_control_classes.discard(0)
        labels = sorted(list(all_control_classes.union(set(pred_vals))))

        total = len(true_vals)
        if total > 0 and labels:
            cm = confusion_matrix(true_vals, pred_vals, labels=labels)
            prec, rec, f1, support = precision_recall_fscore_support(
                true_vals, pred_vals,
                labels=labels,
                average=None,
                zero_division=0
            )
            valid_cls_mask = support > 0
            macro_f1 = float(np.mean(f1[valid_cls_mask])) if np.any(valid_cls_mask) else 0.0
            weighted_f1 = float(np.sum(f1 * support) / np.sum(support)) if np.sum(support) > 0 else 0.0
            exp = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (float(total) ** 2)
            oa = float(np.trace(cm) / float(total))
            kappa = float((oa - exp) / (1.0 - exp)) if abs(1.0 - exp) > 1e-12 else np.nan
            print(
                f"National Leak-Free Metrics: OA={oa * 100:.2f}% | Kappa={kappa:.4f} | "
                f"Macro-F1={macro_f1 * 100:.2f}% | Weighted-F1={weighted_f1 * 100:.2f}% | "
                f"Coverage={coverage_pct:.1f}% ({n_evaluated:,}/{n_in_bounds:,}) | N={int(total):,}"
            )
        else:
            cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
            prec = np.zeros(len(labels), dtype=np.float64)
            rec = np.zeros(len(labels), dtype=np.float64)
            f1 = np.zeros(len(labels), dtype=np.float64)
            support = np.zeros(len(labels), dtype=np.int64)
            macro_f1 = np.nan
            weighted_f1 = np.nan
            oa = np.nan
            kappa = np.nan
            print(
                f"  [WARNING] 0 leak-free validation points fell on classified pixels "
                f"(Coverage={coverage_pct:.1f}%, excluded_overlap={leaked_count:,}). Skipping accuracy computation."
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
        if id_cols and name_cols and len(ctrl) > 0:
            for _, row in ctrl[[id_cols[0], name_cols[0]]].drop_duplicates().iterrows():
                try:
                    cid = int(row[id_cols[0]])
                    cname = str(row[name_cols[0]]).strip()
                    if cname and cname.lower() not in ['none', 'nan', '']:
                        crop_name_map[cid] = cname
                except Exception:
                    pass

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

        aux_priors = aux_dir / "shapefiles_samples" / base_country / "priors.json"
        if not crop_name_map and aux_priors.exists():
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

        sh.cell(row=5, column=1, value="Metric").fill = header_fill
        sh.cell(row=5, column=1).font = header_font
        sh.cell(row=5, column=1).alignment = align_left
        sh.cell(row=5, column=2, value="Value").fill = header_fill
        sh.cell(row=5, column=2).font = header_font
        sh.cell(row=5, column=2).alignment = align_left

        oa_disp = f"{oa * 100:.1f}%" if np.isfinite(oa) else "N/A (0 pts)"
        kap_disp = f"{kappa:.4f}" if np.isfinite(kappa) else "N/A"
        mf1_disp = f"{macro_f1 * 100:.1f}%" if np.isfinite(macro_f1) else "N/A"
        wf1_disp = f"{weighted_f1 * 100:.1f}%" if np.isfinite(weighted_f1) else "N/A"

        sh.cell(row=6, column=1, value="Overall Accuracy (OA)").font = regular_font
        sh.cell(row=6, column=1).border = thin_border
        sh.cell(row=6, column=2, value=oa_disp).font = bold_font
        sh.cell(row=6, column=2).alignment = align_left
        sh.cell(row=6, column=2).border = thin_border

        sh.cell(row=7, column=1, value="Cohen's Kappa").font = regular_font
        sh.cell(row=7, column=1).border = thin_border
        sh.cell(row=7, column=2, value=kap_disp).font = bold_font
        sh.cell(row=7, column=2).alignment = align_left
        sh.cell(row=7, column=2).border = thin_border

        sh.cell(row=8, column=1, value="Macro F1-Score").font = regular_font
        sh.cell(row=8, column=1).border = thin_border
        sh.cell(row=8, column=2, value=mf1_disp).font = bold_font
        sh.cell(row=8, column=2).alignment = align_left
        sh.cell(row=8, column=2).border = thin_border

        sh.cell(row=9, column=1, value="Weighted F1-Score").font = regular_font
        sh.cell(row=9, column=1).border = thin_border
        sh.cell(row=9, column=2, value=wf1_disp).font = bold_font
        sh.cell(row=9, column=2).alignment = align_left
        sh.cell(row=9, column=2).border = thin_border

        sh.cell(row=10, column=1, value="Total Validation Samples (Leak-Free)").font = regular_font
        sh.cell(row=10, column=1).border = thin_border
        sh.cell(row=10, column=2, value=f"{int(total):,}".replace(',', ' ')).font = regular_font
        sh.cell(row=10, column=2).alignment = align_left
        sh.cell(row=10, column=2).border = thin_border

        sh.cell(row=11, column=1, value="Validation Coverage (%)").font = regular_font
        sh.cell(row=11, column=1).border = thin_border
        sh.cell(row=11, column=2, value=f"{coverage_pct:.1f}%").font = regular_font
        sh.cell(row=11, column=2).alignment = align_left
        sh.cell(row=11, column=2).border = thin_border

        sh.cell(row=12, column=1, value="Excluded Cross-Orbit Train Overlap").font = regular_font
        sh.cell(row=12, column=1).border = thin_border
        sh.cell(row=12, column=2, value=f"{int(leaked_count):,}".replace(',', ' ')).font = regular_font
        sh.cell(row=12, column=2).alignment = align_left
        sh.cell(row=12, column=2).border = thin_border

        # Per-class precision/recall/F1 (matching Stage 8 column order)
        r1 = 14
        sh.cell(row=r1, column=1, value="Per-Class Classification Accuracy").font = sub_font
        r1 += 1
        headers_pc = ["Class ID", "Crop Name", "Precision (User Acc)", "Recall (Prod Acc)", "F1-Score", "Validation Samples"]
        for c_idx, h_text in enumerate(headers_pc, start=1):
            cell = sh.cell(row=r1, column=c_idx, value=h_text)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = align_left

        true_vals_arr = np.array(true_vals) if true_vals else np.empty(0, dtype=int)
        for idx, c in enumerate(labels):
            r_curr = r1 + 1 + idx
            c_name = crop_name_map.get(int(c), f"Class {c}")
            c_samples = int(np.sum(true_vals_arr == c))

            c1 = sh.cell(row=r_curr, column=1, value=int(c))
            c1.font = regular_font
            c1.alignment = align_left
            c1.border = thin_border

            c2 = sh.cell(row=r_curr, column=2, value=c_name)
            c2.font = regular_font
            c2.alignment = align_left
            c2.border = thin_border

            c3 = sh.cell(row=r_curr, column=3, value=f"{prec[idx] * 100:.1f}%")
            c3.font = regular_font
            c3.alignment = align_left
            c3.border = thin_border

            c4 = sh.cell(row=r_curr, column=4, value=f"{rec[idx] * 100:.1f}%")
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
        print(f"Final metrics saved: {xlsx}")
    finally:
        band_out = None
        ds_out = None
        ds_conf_out = None
        ds_seg_vrts = None
        ds_agri_vrt = None
        ds_cls_list = None
        ds_conf_list = None
        ds0 = None
        if temp_lpis_tif and Path(temp_lpis_tif).exists():
            try:
                os.remove(temp_lpis_tif)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Multi-orbit national classification merger.")
    parser.add_argument('--track', required=True, help='Country code or base track prefix (e.g. NL, PL, FR)')
    parser.add_argument('--suffix', default='', help='Optional suffix of classification files')
    parser.add_argument('--seg_mode', default='slic', help='Segmentation mode (slic, sam, lpis)')
    parser.add_argument('--method', default='confidence', choices=['confidence', 'priority', 'majority'], help='Merging strategy')
    parser.add_argument('--metrics_only', action='store_true', help='Recompute leak-free validation metrics and Excel report from existing national GeoTIFF without re-merging rasters')
    parser.add_argument('--lpis_vector', default=None, help='Optional LPIS parcel vector file (.shp/.gpkg) for parcel consensus if per-track segmentation rasters are absent')
    args = parser.parse_args()

    run_merge_for_country(
        country=args.track,
        seg_mode=args.seg_mode,
        suffix=args.suffix,
        method=args.method,
        metrics_only=args.metrics_only,
        lpis_vector=args.lpis_vector,
    )


if __name__ == '__main__':
    main()