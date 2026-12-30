#!/usr/bin/env python
"""
================================================================================
AIML CropMapper Cloud - Multimodal Crop Classifier & National Merger
================================================================================
Unified master orchestrator for object-based multimodal crop classification.

Features:
  - Multimodal Data Footprint: Computes exact spatial intersection of S1 SAR & S2 Optical stacks.
  - Segmentation Modes (--seg_mode):
      * 'slic': Fast buffered Simple Linear Iterative Clustering superpixels.
      * 'sam' : Meta AI Segment Anything vision foundation model with edge refinement.
      * 'lpis': Official cadastral agricultural parcel vectors (.shp, .gpkg).
  - Feature Extraction:
      * Multimodal SAR statistics + Optical multi-temporal reflectances.
      * NASA Harvest Presto 128-d multi-temporal geospatial foundation embeddings.
  - Classification Architectures (--classifier):
      * 'mlpxgb_presto' (Default): Enhanced SOTA Joint Presto (S1+S2) + Red-Edge/SAR Physical Indices + Tile I/O + Uncertainty.
      * 'mlp'                    : Pure Deep PyTorch MLP classifier [S1 + S2].
      * 'xgb'                    : Pure XGBoost GBDT classifier [S1 + S2].
      * 'presto_s1' (Archived)   : Single-radar S1-only Presto ANN model.
      * 'otb' (Archived)         : Orfeo ToolBox machine learning models.
  - Post-Processing & Assessment:
      * Bayesian prior calibration against official crop acreage statistics.
      * Morphological sieve noise removal and agricultural cropland masking.
      * Spatial uncertainty estimation: Shannon Entropy and Confidence Margin GeoTIFF rasters.
      * Automated validation metrics export to Excel (OA, Kappa, F1-scores, Confusion Matrix).
  - Multi-Orbit National Mosaic (Phase 4):
      * Confidence-weighted seamless blending across overlapping satellite tracks.

Execution Examples:
  # 1. Interactive setup wizard (simply run with zero arguments):
  python run_classifier.py

  # 2. SOTA multimodal pipeline (Joint Presto S1S2 + Red-Edge + Tile I/O + Auto-Calibrated Fusion):
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode slic --stage A
  python run_classifier.py --track PT/orbit_147 --classifier mlpxgb_presto --seg_mode lpis --stage A
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode lpis --mlp_weight 0.65 --stage A  # fixed manual weight override

  # 3. Full automated pipeline using Meta AI SAM deep vision segmentation:
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode sam --stage A

  # 4. Full automated pipeline using official LPIS cadastral parcel vectors:
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode lpis --lpis_vector path/to/parcels.gpkg --stage A

  # 5. Pure PyTorch Deep MLP classifier:
  python run_classifier.py --track NL/orbit_37 --classifier mlp --seg_mode slic --stage A

  # 6. Pure XGBoost GBDT classifier:
  python run_classifier.py --track NL/orbit_37 --classifier xgb --seg_mode slic --stage A

  # 7. Sequential automated classification for all orbits in a country:
  python run_classifier.py --country NL --classifier mlpxgb_presto --seg_mode slic --stage A

  # 8. Run only individual stages:
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 1  # Multimodal footprint only
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 2  # Segmentation only
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 3  # Stratified sample split only
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 4  # Feature extraction & Presto embeddings
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 5  # Model training (MLP + XGBoost)
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 6  # Tile-based object inference & Bayesian priors
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 7  # Agricultural cropland masking
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --stage 8  # Accuracy assessment & Excel report export

  # 9. Merge all classified orbits for a country into a seamless national map (Phase 4):
  python run_merge.py --country NL --seg_mode slic
================================================================================
"""

import argparse
import importlib
import logging
import math
import os
import pathlib
import re
import sys
from pathlib import Path
from typing import Optional, List, Dict, Union

# Ensure local, modules and Archive_scripts imports work cleanly
script_dir = Path(__file__).resolve().parent
modules_dir = script_dir / "modules"
archive_dir = script_dir / "Archive_scripts"
for p in [script_dir, modules_dir, archive_dir]:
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
os.environ.setdefault("AIML_WORKING_DIR", str(BASE_DIR))
os.environ.setdefault("AIML_AUX_DIR", str(AUX_DIR))

# Register unpickling compatibility in __main__
try:
    from modules.classifier_mlpxgb_presto import EnsembleClassifier, TorchMLPClassifier
    import modules.classifier_mlpxgb_presto as _cls_mod
    sys.modules['1_classify_MLPXGB_presto_hybrid_S1S2'] = _cls_mod
    sys.modules['classifier_mlpxgb_presto'] = _cls_mod
    sys.modules['classifier_mlpxgb_presto_S1S2'] = _cls_mod
except Exception:
    pass


def _parse_mlp_weight(value) -> Union[str, float]:
    """Parse --mlp_weight argument ('auto' or a float in [0.0, 1.0])."""
    if isinstance(value, str) and value.strip().lower() == 'auto':
        return 'auto'
    try:
        w = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"Invalid --mlp_weight '{value}': expected 'auto' or a float in [0.0, 1.0]."
        )
    if not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise argparse.ArgumentTypeError(
            f"Invalid --mlp_weight '{value}': must be 'auto' or between 0.0 and 1.0."
        )
    return w


def discover_available_tracks() -> List[str]:
    """Scans workingDirs and workingDir to find all available country/orbit directories."""
    tracks = set()
    candidate_bases = [BASE_DIR]
    if os.name == "nt":
        candidate_bases.append(Path(r"D:/AIML_CropMapper_Cloud/workingDir"))
    for b in candidate_bases:
        if b.exists():
            for country_dir in sorted(b.iterdir()):
                if country_dir.is_dir() and len(country_dir.name) in [2, 3]:
                    for orbit_dir in sorted(country_dir.glob("orbit_*")):
                        if orbit_dir.is_dir():
                            tracks.add(f"{country_dir.name}/{orbit_dir.name}")
    return sorted(list(tracks))


def run_pipeline(
    track: str,
    seg_mode: str = 'slic',
    classifier_model: str = 'mlpxgb_presto',
    stage: Optional[str] = None,
    mlp_weight: Union[str, float] = 'auto',
    s1_override: Optional[str] = None,
    s2_override: Optional[str] = None,
    nisar_override: Optional[str] = None,
    lpis_vector: Optional[str] = None,
    slic_segment_ha: Optional[float] = None,
    slic_compactness: float = 0.05,
    slic_rag_thresh: float = 0.02,
    enable_slic_rag: bool = False,
    spatial_block_km: float = 0.0,
    overwrite: bool = False
):
    norm_track = track.replace('\\', '/')
    country = norm_track.split('/')[0].upper() if '/' in norm_track else track.upper()

    logging.info(f"\n============================================================")
    logging.info(f" Multimodal Crop Classifier (AIML CropMapper Cloud)")
    logging.info(f" Track            : {norm_track}")
    logging.info(f" Segmentation     : [{seg_mode.upper()}]")
    logging.info(f" Classifier Model : [{classifier_model.upper()}]")
    logging.info(f"============================================================")

    # Route to specialized / archived engines if requested
    if classifier_model == 'otb':
        logging.warning("[DEPRECATED] 'otb' model has been archived to Archive_scripts/ and the standalone OTB binaries have been retired.")
        logging.warning("[RECOMMENDED] Use 'mlpxgb_presto' for state-of-the-art multimodal deep learning classification.")
        try:
            otb_mod = importlib.import_module("classifier_otb")
            pipeline = otb_mod.ProcessingPipeline(track=norm_track, seg_mode=seg_mode)
            if stage == 'A' or stage is None:
                pipeline.run_all()
        except Exception as e:
            logging.error(f"Failed to run archived OTB classifier: {e}")
        return

    if classifier_model == 'presto_s1':
        logging.warning("[DEPRECATED] 'presto_s1' SAR-only model has been archived to Archive_scripts/.")
        logging.warning("[RECOMMENDED] Use 'mlpxgb_presto' for multimodal SAR+Optical classification.")
        try:
            s1_ann_mod = importlib.import_module("classifier_presto_s1")
            pipeline = s1_ann_mod.ProcessingPipeline(track=norm_track, seg_mode=seg_mode)
            if stage == 'A' or stage is None:
                pipeline.run_all()
        except Exception as e:
            logging.error(f"Failed to run archived Presto-S1 classifier: {e}")
        return

    # Handle pure MLP, pure XGBoost, or adaptive/fixed weight adjustment
    if classifier_model == 'mlp':
        mlp_weight = 1.0
    elif classifier_model == 'xgb':
        mlp_weight = 0.0
    else:
        mlp_weight = _parse_mlp_weight(mlp_weight)

    # Primary multimodal SOTA engine (S1 + S2 + Presto + MLP + XGBoost)
    s1s2_mod = importlib.import_module("classifier_mlpxgb_presto")
    pipeline = s1s2_mod.ProcessingPipelineS1S2(
        track=norm_track,
        seg_mode=seg_mode,
        classifier_model=classifier_model,
        mlp_weight=mlp_weight,
        s1_override=s1_override,
        s2_override=s2_override,
        nisar_override=nisar_override,
        lpis_vector=lpis_vector,
        slic_segment_ha=slic_segment_ha,
        slic_compactness=slic_compactness,
        slic_rag_thresh=slic_rag_thresh,
        enable_slic_rag=enable_slic_rag,
        spatial_block_km=spatial_block_km,
        overwrite=overwrite
    )

    if stage is None:
        interactive_menu(pipeline, country, norm_track, classifier_model)
    else:
        choice = stage.strip().upper()
        if choice == 'A':
            if hasattr(pipeline, 'run_all'):
                pipeline.run_all()
            else:
                pipeline.stage_1_generate_footprint(False)
                pipeline.stage_2_segmentation(False)
                pipeline.stage_3_split_samples(False)
                pipeline.stage_4_selection(False)
                pipeline.stage_5_train_classifier(False)
                pipeline.stage_6_classify_vector(True)
                pipeline.stage_7_mask_classification(True)
                pipeline.stage_8_calculate_metrics()
        elif choice in ['1', '0']: pipeline.stage_1_generate_footprint(True)
        elif choice == '2': pipeline.stage_2_segmentation(True)
        elif choice == '3': pipeline.stage_3_split_samples(True)
        elif choice == '4': pipeline.stage_4_selection(True)
        elif choice == '5': pipeline.stage_5_train_classifier(True)
        elif choice == '6': pipeline.stage_6_classify_vector(True)
        elif choice == '7': pipeline.stage_7_mask_classification(True)
        elif choice == '8': pipeline.stage_8_calculate_metrics()
        else:
            logging.error(f"Unknown stage '{stage}'. Use 'A' (all) or '1'..'8'.")


def interactive_setup_wizard():
    print("""
================================================================================
       AIML CropMapper Cloud - Interactive Setup Wizard (Phase 3 & 4)
================================================================================
 Welcome! This wizard will guide you through setting up crop classification
 and national multi-orbit merging step-by-step.
================================================================================""")

    available_tracks = discover_available_tracks()
    countries = sorted(list(set(t.split('/')[0] for t in available_tracks)))

    # Step 1: Track / Country Discovery
    print("\n Available Countries & Tracks:")
    for c in countries:
        c_tracks = [t for t in available_tracks if t.startswith(f"{c}/")]
        print(f"   * {c}: {len(c_tracks)} orbit(s) ({', '.join(c_tracks)})")

    selected_track = None
    selected_country = None

    print("\n Selection options:")
    print("  [1] Select a specific satellite orbit track (e.g. PT/orbit_147, NL/orbit_37)")
    print("  [2] Select an entire country to process all its orbits sequentially")
    print("  [3] Merge classified tracks into national mosaic (Phase 4)")
    mode_choice = input(" Enter choice [1-3] (default: 1): ").strip()

    if mode_choice == '2':
        selected_country = input(f" Enter country code ({'/'.join(countries)}): ").strip().upper()
    elif mode_choice == '3':
        sel_c = input(f" Enter country code to merge ({'/'.join(countries)}): ").strip().upper()
        sel_s = input(" Enter segmentation mode used for classification (slic/sam/lpis) [slic]: ").strip().lower() or 'slic'
        merger_mod = importlib.import_module("multi_orbit_merger")
        merger_mod.run_merge_for_country(country=sel_c, seg_mode=sel_s)
        return
    else:
        print("\n Discovered Tracks:")
        for idx, tr in enumerate(available_tracks, start=1):
            print(f"   [{idx}] {tr}")
        tr_choice = input(f" Enter track number [1-{len(available_tracks)}] or custom track: ").strip()
        if tr_choice.isdigit() and 1 <= int(tr_choice) <= len(available_tracks):
            selected_track = available_tracks[int(tr_choice) - 1]
        elif tr_choice:
            selected_track = tr_choice
        else:
            selected_track = available_tracks[0] if available_tracks else "NL/orbit_37"

    # Step 2: Select Segmentation Mode
    print("""
============================================================
 Select Segmentation Architecture:
  [1] SLIC Superpixels (Fast, edge-constrained, default)
  [2] Meta AI SAM (Segment Anything foundation vision model)
  [3] LPIS Cadastral Parcels (Official agricultural vector data)
============================================================""")
    seg_choice = input(" Enter choice [1-3] (default: 1): ").strip()
    seg_modes = {'1': 'slic', '2': 'sam', '3': 'lpis'}
    seg_mode = seg_modes.get(seg_choice, 'slic')

    lpis_vector = None
    if seg_mode == 'lpis':
        lpis_vector = input(" Enter path to LPIS parcel vector file (.shp / .gpkg): ").strip()

    # Step 3: Select Classifier Architecture
    print("""
============================================================
 Select Classifier Architecture:
  [1] Multimodal Fusion Ensemble (Joint Presto S1+S2 + Red-Edge/SAR + Tile I/O + Uncertainty) [SOTA - Recommended]
  [2] Pure PyTorch Deep MLP [S1 + S2]
  [3] Pure XGBoost GBDT [S1 + S2]
============================================================""")
    cls_choice = input(" Enter choice [1-3] (default: 1): ").strip()
    cls_models = {'1': 'mlpxgb_presto', '2': 'mlp', '3': 'xgb'}
    classifier_model = cls_models.get(cls_choice, 'mlpxgb_presto')

    mlp_weight: Union[str, float] = 'auto'
    if classifier_model == 'mlpxgb_presto':
        w_raw = input(" Enter MLP fusion weight ('auto' for adaptive calibration, or 0.0-1.0) [auto]: ").strip()
        if w_raw:
            try:
                mlp_weight = _parse_mlp_weight(w_raw)
            except argparse.ArgumentTypeError as e:
                print(f"    [WARNING] {e} Using 'auto'.")
                mlp_weight = 'auto'

    # Step 4: Select Execution Mode
    print("""
============================================================
 Select Execution Mode:
  [A] Run all stages automatically (Stage 1 -> 8)
  [I] Enter interactive stage-by-stage menu

 Or select a specific stage directly:
  [1] Stage 1: Generate multimodal data footprint (S1 & S2)
  [2] Stage 2: Object-based segmentation (SLIC / SAM / LPIS)
  [3] Stage 3: Stratified train/validation sample split
  [4] Stage 4: Multimodal feature extraction (S1 + S2 + Presto)
  [5] Stage 5: Train unified fusion ensemble (Deep MLP + XGB)
  [6] Stage 6: Object-based inference with Bayesian priors
  [7] Stage 7: Apply agricultural area masks
  [8] Stage 8: Calculate accuracy metrics & export Excel report
============================================================""")
    stage_choice = input(" Enter choice [A/I/1-8] (default: A): ").strip().upper()
    if stage_choice == '':
        stage_choice = 'A'
    elif stage_choice == 'I':
        stage_choice = None

    if selected_country and not selected_track:
        country_dir = BASE_DIR / selected_country
        if country_dir.exists():
            orbits = sorted([d.name for d in country_dir.glob("orbit_*") if d.is_dir()])
            for orb_name in orbits:
                track_path = f"{selected_country}/{orb_name}"
                run_pipeline(
                    track=track_path,
                    seg_mode=seg_mode,
                    classifier_model=classifier_model,
                    stage=stage_choice,
                    mlp_weight=mlp_weight,
                    lpis_vector=lpis_vector
                )
    else:
        run_pipeline(
            track=selected_track,
            seg_mode=seg_mode,
            classifier_model=classifier_model,
            stage=stage_choice,
            mlp_weight=mlp_weight,
            lpis_vector=lpis_vector
        )


def _rebuild_pipeline(pipeline, seg_mode: str, classifier_model: str):
    """Re-instantiates ProcessingPipelineS1S2 so all derived output paths reflect updated seg_mode or classifier_model."""
    cls_type = type(pipeline)
    w_arg = 1.0 if classifier_model == 'mlp' else (0.0 if classifier_model == 'xgb' else getattr(pipeline, 'mlp_weight', 'auto'))
    return cls_type(
        track=pipeline.track,
        seg_mode=seg_mode,
        classifier_model=classifier_model,
        mlp_weight=w_arg,
        s1_override=str(pipeline.s1_ras) if getattr(pipeline, 's1_ras', None) else None,
        s2_override=str(pipeline.s2_ras) if getattr(pipeline, 's2_ras', None) else None,
        nisar_override=str(pipeline.nisar_ras) if getattr(pipeline, 'nisar_ras', None) else None,
        lpis_vector=getattr(pipeline, 'lpis_vector_override', None),
        slic_segment_ha=getattr(pipeline, 'slic_segment_ha', None),
        slic_compactness=getattr(pipeline, 'slic_compactness', 0.05),
        slic_rag_thresh=getattr(pipeline, 'slic_rag_thresh', 0.02),
        enable_slic_rag=getattr(pipeline, 'enable_slic_rag', False),
        spatial_block_km=getattr(pipeline, 'spatial_block_km', 0.0),
        overwrite=getattr(pipeline, 'overwrite', False),
    )


def interactive_menu(pipeline, country: str, track: str, classifier_model: str = 'mlpxgb_presto'):
    seg_modes = ['slic', 'sam', 'lpis']
    cls_models = ['mlpxgb_presto', 'mlp', 'xgb']

    cls_labels = {
        'mlpxgb_presto': 'MLPXGB_PRESTO [Multimodal S1+S2 SOTA]',
        'mlp': 'PYTORCH_MLP [S1 + S2]',
        'xgb': 'XGBOOST [S1 + S2]'
    }

    while True:
        cls_name = cls_labels.get(classifier_model, classifier_model.upper())
        menu_text = f"""
============================================================
 Multimodal Crop Classifier (AIML CropMapper Cloud)
 Track            : {track}
 Segmentation     : [{pipeline.seg_mode.upper()}]
 Classifier Model : [{cls_name}]
============================================================
 [1] Stage 1: Generate multimodal data footprint (S1 & S2)
 [2] Stage 2: Object-based segmentation ({pipeline.seg_mode.upper()})
 [3] Stage 3: Stratified train/validation sample split
 [4] Stage 4: Multimodal feature extraction (S1 + S2 + Presto)
 [5] Stage 5: Train unified fusion ensemble (Deep MLP + XGB)
 [6] Stage 6: Object-based inference with Bayesian priors
 [7] Stage 7: Apply agricultural area masks
 [8] Stage 8: Calculate accuracy metrics & export Excel report
 -----------------------------------------------------------
 [M] Change segmentation mode (Current: {pipeline.seg_mode.upper()})
 [C] Change classifier model (Current: {classifier_model.upper()})
 [A] Run all classification stages automatically (1 -> 8)
 [Q] Quit
============================================================
 Enter choice: """
        try:
            choice = input(menu_text).strip().upper()
            if choice in ['1', '0']: pipeline.stage_1_generate_footprint(True)
            elif choice == '2': pipeline.stage_2_segmentation(True)
            elif choice == '3': pipeline.stage_3_split_samples(True)
            elif choice == '4': pipeline.stage_4_selection(True)
            elif choice == '5': pipeline.stage_5_train_classifier(True)
            elif choice == '6': pipeline.stage_6_classify_vector(True)
            elif choice == '7': pipeline.stage_7_mask_classification(True)
            elif choice == '8': pipeline.stage_8_calculate_metrics()
            elif choice == 'M':
                idx = (seg_modes.index(pipeline.seg_mode) + 1) % len(seg_modes)
                new_seg = seg_modes[idx]
                pipeline = _rebuild_pipeline(pipeline, new_seg, classifier_model)
                print(f"\n    Segmentation mode switched to: {pipeline.seg_mode.upper()}")
            elif choice == 'C':
                idx = (cls_models.index(classifier_model) + 1) % len(cls_models) if classifier_model in cls_models else 0
                classifier_model = cls_models[idx]
                pipeline = _rebuild_pipeline(pipeline, pipeline.seg_mode, classifier_model)
                print(f"\n    Classifier model switched to: {classifier_model.upper()}")
            elif choice == 'A':
                if hasattr(pipeline, 'run_all'):
                    pipeline.run_all()
                else:
                    pipeline.stage_1_generate_footprint(False)
                    pipeline.stage_2_segmentation(False)
                    pipeline.stage_3_split_samples(False)
                    pipeline.stage_4_selection(False)
                    pipeline.stage_5_train_classifier(False)
                    pipeline.stage_6_classify_vector(True)
                    pipeline.stage_7_mask_classification(True)
                    pipeline.stage_8_calculate_metrics()
            elif choice == 'Q': break
        except (KeyboardInterrupt, EOFError):
            print("\nExiting classifier.")
            break


def main():
    parser = argparse.ArgumentParser(
        description="Unified Multimodal Crop Classifier & National Merger.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch interactive setup wizard (zero arguments):
  python run_classifier.py

  # Multimodal Deep MLP + XGBoost + Presto (Recommended SOTA, auto-calibrated fusion):
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode slic --stage A
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode lpis --mlp_weight 0.65 --stage A

  # Vision Foundation Model Segmentation (Meta AI SAM):
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode sam --stage A

  # Cadastral Parcels Segmentation (LPIS):
  python run_classifier.py --track NL/orbit_37 --classifier mlpxgb_presto --seg_mode lpis --lpis_vector path/to/parcels.gpkg --stage A

  # Pure PyTorch Deep MLP classifier:
  python run_classifier.py --track NL/orbit_37 --classifier mlp --seg_mode slic --stage A

  # Pure XGBoost GBDT classifier:
  python run_classifier.py --track NL/orbit_37 --classifier xgb --seg_mode slic --stage A

  # Multi-orbit National Merging (Phase 4):
  python run_merge.py --country NL --seg_mode slic
"""
    )
    parser.add_argument('-t', '--track', default=None, help="Track identifier (e.g. NL/orbit_37, PL/orbit_22)")
    parser.add_argument('-c', '--country', default=None, help="Country code (e.g. NL, PL, FR, PT, ES, DE)")
    parser.add_argument('--stage', default=None, help="Stage to execute: 'A' (all 1-8), or single stage '1'..'8' (legacy '0'..'7' supported)")
    parser.add_argument('--classifier', default='mlpxgb_presto',
                        choices=['mlpxgb_presto', 'mlpxgb_presto_s1s2', 's1s2', 'mlp', 'xgb', 'presto_s1', 'otb'],
                        help="Classifier model: 'mlpxgb_presto' [Multimodal S1+S2 SOTA] (default), 'mlp' [S1+S2], 'xgb' [S1+S2] (archived: 'presto_s1', 'otb')")
    parser.add_argument('--seg_mode', default='slic', choices=['slic', 'sam', 'lpis'], help="Segmentation mode: 'slic' (superpixels), 'sam' (Meta AI), 'lpis' (cadastre) (default: slic)")
    parser.add_argument('--mlp_weight', type=_parse_mlp_weight, default='auto', help="MLP weight in fusion ensemble: 'auto' (default, calibrates w, T_mlp, T_xgb on internal validation) or fixed float 0.0 to 1.0")
    parser.add_argument('--s1_raster', default=None, help="Override path to Sentinel-1 Sigma0 GeoTIFF raster")
    parser.add_argument('--s2_raster', default=None, help="Override path to Sentinel-2 Multi-temporal GeoTIFF raster")
    parser.add_argument('--nisar_raster', default=None, help="Optional override path to NISAR L2 GCOV GeoTIFF stack or mosaic folder (auto-fallback to S1+S2 if absent)")
    parser.add_argument('--lpis_vector', default=None, help="Path to official LPIS parcel vector file (.shp, .gpkg)")
    parser.add_argument('--slic_segment_ha', type=float, default=None, help="Target superpixel parcel area in hectares for SLIC (default: adaptive, 1.8 ha for PT/ES/PL, 3.0 ha for NL/FR/DE)")
    parser.add_argument('--slic_compactness', type=float, default=0.05, help="SLIC superpixel boundary compactness (default: 0.05, highly elastic to follow physical field boundaries)")
    parser.add_argument('--slic_rag_thresh', type=float, default=0.02, help="Region Adjacency Graph (RAG) spectral fusion distance threshold for SLIC (default: 0.02)")
    parser.add_argument('--enable_slic_rag', action='store_true', default=False, help="Enable experimental Region Adjacency Graph (RAG) spectral fusion pass for SLIC (default: False)")
    parser.add_argument('--no_slic_rag', action='store_true', help="Explicitly disable Region Adjacency Graph (RAG) spectral fusion pass for SLIC")
    parser.add_argument('--spatial_block_km', type=float, default=0.0, help="Optional spatial block size in km for leak-free train/val split (default: 0.0 = segment-grouped)")
    parser.add_argument('--overwrite', action='store_true', help="Force re-generation of feature vectors, model training, and classification maps")

    args = parser.parse_args()

    # If run with zero arguments, open the interactive setup wizard!
    if not args.track and not args.country and not args.stage:
        interactive_setup_wizard()
        return

    slic_rag_enabled = args.enable_slic_rag and not args.no_slic_rag

    target_tracks = []
    country_candidate = args.country.upper() if args.country else None
    if not country_candidate and args.track:
        norm_t = args.track.replace('\\', '/')
        if '/' not in norm_t:
            country_candidate = norm_t.upper()

    if country_candidate:
        country_dir = BASE_DIR / country_candidate
        if country_dir.exists():
            orbits = sorted([d.name for d in country_dir.glob("orbit_*") if d.is_dir()])
            if orbits:
                logging.info(f"Discovered {len(orbits)} orbit tracks for {country_candidate}: {orbits}")
                target_tracks = [f"{country_candidate}/{orb}" for orb in orbits]

    if not target_tracks:
        if args.track:
            target_tracks = [args.track.replace('\\', '/')]
        else:
            parser.error("Either --track (-t) or --country (-c) must be specified.")

    for tr in target_tracks:
        run_pipeline(
            track=tr,
            seg_mode=args.seg_mode,
            classifier_model=args.classifier,
            stage=args.stage,
            mlp_weight=args.mlp_weight,
            s1_override=args.s1_raster,
            s2_override=args.s2_raster,
            nisar_override=args.nisar_raster,
            lpis_vector=args.lpis_vector,
            slic_segment_ha=args.slic_segment_ha,
            slic_compactness=args.slic_compactness,
            slic_rag_thresh=args.slic_rag_thresh,
            enable_slic_rag=slic_rag_enabled,
            spatial_block_km=args.spatial_block_km,
            overwrite=args.overwrite
        )


if __name__ == '__main__':
    main()
