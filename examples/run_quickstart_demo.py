#!/usr/bin/env python3
"""
60-Second Self-Contained Quickstart Demo for AIML CropMapper Cloud (v3.0)
==========================================================================
Synthesizes a realistic 256 x 256 px (2.56 x 2.56 km, 10 m EPSG:3857)
agricultural landscape with 144 parcels across 4 crop classes and runs the
real multimodal classification pipeline end-to-end without requiring CDSE/ASF
credentials or multi-terabyte archives.

Examples:
    # Fast fully offline CPU demo (Sentinel-1 + Sentinel-2 + NISAR L-band):
    python examples/run_quickstart_demo.py --offline-presto --with-nisar

    # Sentinel-1 + Sentinel-2 only using local Presto weights if available:
    python examples/run_quickstart_demo.py

    # Custom output directory:
    python examples/run_quickstart_demo.py --output-dir examples/_demo_output --with-nisar --offline-presto
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP safety before importing NumPy/PyTorch
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from osgeo import gdal, osr
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

gdal.UseExceptions()

REPO_ROOT = Path(__file__).resolve().parent.parent
CLS_ROOT = REPO_ROOT / "2_classifier"
CLS_MOD_DIR = CLS_ROOT / "modules"
for _p in (str(REPO_ROOT), str(CLS_ROOT), str(CLS_MOD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import xgboost as xgb

import classifier_mlpxgb_presto as cls_mod
import presto_model

# Register serialized custom model classes in __main__ (AGENTS.md Rule 6)
_main_mod = sys.modules.get("__main__")
if _main_mod is not None:
    setattr(_main_mod, "EnsembleClassifier", cls_mod.EnsembleClassifier)
    setattr(_main_mod, "TorchMLPClassifier", cls_mod.TorchMLPClassifier)

CLASS_NAMES: Dict[int, str] = {
    1: "Winter Wheat",
    2: "Maize",
    3: "Rapeseed",
    4: "Grassland",
}
CLASS_COLORS: Dict[int, str] = {
    1: "#D97706",  # amber
    2: "#E6AB02",  # golden yellow
    3: "#16A34A",  # emerald
    4: "#0EA5E9",  # cyan-blue
}

S1_DATES = [
    "15Oct2025", "15Nov2025", "15Mar2026", "15Apr2026",
    "15May2026", "15Jun2026", "15Jul2026", "15Aug2026",
]
S2_DATES = [
    "21Mar2026", "15Apr2026", "29Apr2026", "12May2026",
    "26May2026", "10Jun2026", "24Jun2026", "08Jul2026",
    "22Jul2026", "05Aug2026", "19Aug2026", "09Sep2026",
    "30Sep2026", "14Oct2026",
]
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
NISAR_DATES = ["20260415", "20260515", "20260615", "20260715"]


def _crop_s1_curve(cid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return realistic seasonal (VH_dB, VV_dB) signatures across S1_DATES."""
    curves = {
        1: (  # Winter Wheat: autumn cover, spring elongation, July ripening drop
            np.array([-17.5, -15.8, -14.8, -12.5, -11.4, -13.0, -16.8, -19.2]),
            np.array([-10.8, -9.6, -8.9, -7.8, -7.2, -8.6, -11.5, -13.2]),
        ),
        2: (  # Maize: bare soil until May, strong summer canopy peak
            np.array([-20.5, -20.0, -19.5, -18.8, -15.0, -11.2, -9.8, -10.5]),
            np.array([-12.5, -12.2, -12.0, -11.5, -9.2, -6.8, -6.2, -6.8]),
        ),
        3: (  # Rapeseed: high autumn biomass, strong yellow-pod volume scattering May-Jun
            np.array([-14.2, -12.8, -12.0, -10.8, -9.2, -10.0, -14.5, -18.0]),
            np.array([-8.8, -8.0, -7.6, -6.8, -5.8, -6.4, -9.8, -12.0]),
        ),
        4: (  # Grassland: stable moderate-high backscatter with mild mowing dips
            np.array([-14.8, -14.5, -14.0, -13.6, -13.2, -13.8, -13.5, -13.9]),
            np.array([-9.5, -9.3, -9.0, -8.7, -8.4, -8.9, -8.7, -9.0]),
        ),
    }
    return curves[cid]


def _crop_s2_reflectance(cid: int) -> np.ndarray:
    """Return realistic (14, 9) BOA reflectance profiles scaled to [0, 10000]."""
    # Greenness trajectory per crop class across 14 DOYs
    ndvi_shape = {
        1: np.array([0.48, 0.72, 0.82, 0.86, 0.84, 0.70, 0.45, 0.28, 0.22, 0.20, 0.19, 0.22, 0.28, 0.34]),
        2: np.array([0.16, 0.18, 0.22, 0.32, 0.54, 0.76, 0.88, 0.90, 0.86, 0.78, 0.62, 0.42, 0.25, 0.19]),
        3: np.array([0.62, 0.78, 0.74, 0.68, 0.76, 0.62, 0.36, 0.22, 0.19, 0.20, 0.22, 0.26, 0.32, 0.40]),
        4: np.array([0.55, 0.64, 0.70, 0.72, 0.68, 0.66, 0.68, 0.65, 0.67, 0.66, 0.64, 0.63, 0.60, 0.56]),
    }[cid]

    prof = np.zeros((14, 9), dtype=np.float32)
    for t, g in enumerate(ndvi_shape):
        # B02, B03, B04, B05, B06, B07, B8A, B11, B12
        b04 = 1600.0 - 1250.0 * g
        b8a = 1800.0 + 3200.0 * g
        b02 = 950.0 - 600.0 * g
        b03 = 1150.0 - 520.0 * g + (450.0 if (cid == 3 and t in (2, 3)) else 0.0)  # rapeseed flowering boost
        b05 = 1350.0 - 650.0 * g
        b06 = 1600.0 + 1850.0 * g
        b07 = 1750.0 + 2500.0 * g
        b11 = 2800.0 - 1150.0 * g
        b12 = 2100.0 - 1100.0 * g
        prof[t] = [b02, b03, b04, b05, b06, b07, b8a, b11, b12]
    return np.clip(prof, 100.0, 9500.0)


def _crop_nisar_curve(cid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return realistic L-band (HHHH_dB, HVHV_dB) curves across 4 NISAR cycles."""
    curves = {
        1: (np.array([-9.5, -8.8, -9.8, -11.6]), np.array([-16.8, -15.8, -16.9, -19.0])),
        2: (np.array([-11.2, -9.0, -7.4, -6.6]), np.array([-19.2, -16.0, -13.2, -12.0])),
        3: (np.array([-8.2, -7.0, -7.8, -10.5]), np.array([-14.8, -13.0, -14.0, -17.5])),
        4: (np.array([-9.2, -8.9, -9.0, -9.1]), np.array([-16.2, -15.9, -16.0, -16.1])),
    }
    return curves[cid]


def synthesize_scene(
    out_dir: Path, with_nisar: bool = False, seed: int = 42
) -> Tuple[Path, Path, Path | None, Path, Path, np.ndarray, Dict[int, int]]:
    """Create synthetic EPSG:3857 10 m BigTIFF stacks matching toolbox schemas."""
    rng = np.random.default_rng(seed)
    size = 256
    n_grid = 12  # 144 parcels (36 per class)
    cell = size // n_grid

    seg_arr = np.zeros((size, size), dtype=np.uint32)
    gt_map = np.zeros((size, size), dtype=np.int32)
    parcel_truth: Dict[int, int] = {}

    class_pool = np.repeat([1, 2, 3, 4], (n_grid * n_grid) // 4)
    rng.shuffle(class_pool)

    pid = 1
    for gy in range(n_grid):
        for gx in range(n_grid):
            y0 = gy * cell + 2
            y1 = min(size - 2, (gy + 1) * cell - 1)
            x0 = gx * cell + 2
            x1 = min(size - 2, (gx + 1) * cell - 1)
            cid = int(class_pool[pid - 1])
            seg_arr[y0:y1, x0:x1] = pid
            gt_map[y0:y1, x0:x1] = cid
            parcel_truth[pid] = cid
            pid += 1

    # Add a small edge border excluded from footprint
    foot_arr = np.ones((size, size), dtype=np.uint8)
    foot_arr[:2, :] = 0
    foot_arr[-2:, :] = 0
    foot_arr[:, :2] = 0
    foot_arr[:, -2:] = 0

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    proj = srs.ExportToWkt()
    gt = (2330000.0, 10.0, 0.0, 6840000.0, 0.0, -10.0)  # Central Poland (~52.2N, 20.9E)
    drv = gdal.GetDriverByName("GTiff")

    s1_path = out_dir / "DEMO_S1_VH_VV.tif"
    s2_path = out_dir / "DEMO_S2_timeseries.tif"
    nisar_path = (out_dir / "DEMO_NISAR_GCOV_L_timeseries.tif") if with_nisar else None
    seg_path = out_dir / "DEMO_segmentation_lpis.tif"
    foot_path = out_dir / "DEMO_data_footprint.tif"

    # Sentinel-1: 8 dates x 2 pols (VH0..VH7, VV0..VV7), Float32 dB
    ds_s1 = drv.Create(str(s1_path), size, size, len(S1_DATES) * 2, gdal.GDT_Float32, ["COMPRESS=DEFLATE"])
    ds_s1.SetGeoTransform(gt)
    ds_s1.SetProjection(proj)
    s1_data = np.full((len(S1_DATES) * 2, size, size), np.nan, dtype=np.float32)
    for p, cid in parcel_truth.items():
        mask = seg_arr == p
        vh_c, vv_c = _crop_s1_curve(cid)
        p_jit_vh = rng.normal(0.0, 0.6, size=len(S1_DATES))
        p_jit_vv = rng.normal(0.0, 0.5, size=len(S1_DATES))
        n_px = int(mask.sum())
        for t in range(len(S1_DATES)):
            s1_data[t, mask] = vh_c[t] + p_jit_vh[t] + rng.normal(0.0, 0.7, size=n_px)
            s1_data[len(S1_DATES) + t, mask] = vv_c[t] + p_jit_vv[t] + rng.normal(0.0, 0.6, size=n_px)
    for t, dstr in enumerate(S1_DATES):
        b_vh = ds_s1.GetRasterBand(t + 1)
        b_vh.SetDescription(f"Sigma0_VH_{dstr}")
        b_vh.WriteArray(s1_data[t])
        b_vv = ds_s1.GetRasterBand(len(S1_DATES) + t + 1)
        b_vv.SetDescription(f"Sigma0_VV_{dstr}")
        b_vv.WriteArray(s1_data[len(S1_DATES) + t])
    ds_s1.FlushCache()
    ds_s1 = None

    # Sentinel-2: 14 DOYs x 9 bands = 126 bands, UInt16 with BOA_OFFSET_CORRECTED=1
    ds_s2 = drv.Create(str(s2_path), size, size, len(S2_DATES) * 9, gdal.GDT_UInt16, ["COMPRESS=DEFLATE"])
    ds_s2.SetGeoTransform(gt)
    ds_s2.SetProjection(proj)
    ds_s2.SetMetadataItem("BOA_OFFSET_CORRECTED", "1")
    s2_data = np.zeros((len(S2_DATES) * 9, size, size), dtype=np.uint16)
    for p, cid in parcel_truth.items():
        mask = seg_arr == p
        n_px = int(mask.sum())
        prof = _crop_s2_reflectance(cid)
        p_jit = rng.normal(0.0, 90.0, size=(len(S2_DATES), 9))
        for t in range(len(S2_DATES)):
            for bi in range(9):
                vals = prof[t, bi] + p_jit[t, bi] + rng.normal(0.0, 65.0, size=n_px)
                s2_data[t * 9 + bi, mask] = np.clip(vals, 50, 9999).astype(np.uint16)
    for t, dstr in enumerate(S2_DATES):
        for bi, bname in enumerate(S2_BANDS):
            bnd = ds_s2.GetRasterBand(t * 9 + bi + 1)
            bnd.SetDescription(f"S2_{bname}_{dstr}")
            bnd.SetNoDataValue(0)
            bnd.WriteArray(s2_data[t * 9 + bi])
    ds_s2.FlushCache()
    ds_s2 = None

    # Optional NISAR L-band: 4 cycles x 4 layers (HHHH_dB, HVHV_dB, RVI_L, linear ratio_HH_HV)
    if with_nisar and nisar_path is not None:
        ds_n = drv.Create(str(nisar_path), size, size, len(NISAR_DATES) * 4, gdal.GDT_Float32, ["COMPRESS=DEFLATE"])
        ds_n.SetGeoTransform(gt)
        ds_n.SetProjection(proj)
        n_data = np.full((len(NISAR_DATES) * 4, size, size), np.nan, dtype=np.float32)
        for p, cid in parcel_truth.items():
            mask = seg_arr == p
            n_px = int(mask.sum())
            hh_c, hv_c = _crop_nisar_curve(cid)
            jit_hh = rng.normal(0.0, 0.45, size=len(NISAR_DATES))
            jit_hv = rng.normal(0.0, 0.45, size=len(NISAR_DATES))
            for t in range(len(NISAR_DATES)):
                hh_db = hh_c[t] + jit_hh[t] + rng.normal(0.0, 0.5, size=n_px)
                hv_db = hv_c[t] + jit_hv[t] + rng.normal(0.0, 0.5, size=n_px)
                hh_lin = 10.0 ** (hh_db / 10.0)
                hv_lin = 10.0 ** (hv_db / 10.0)
                rvi_l = np.clip(4.0 * hv_lin / np.maximum(hh_lin + hv_lin, 1e-6), 0.0, 2.0)
                ratio_lin = np.clip(hh_lin / np.maximum(hv_lin, 1e-6), 0.0, 50.0)
                base = t * 4
                n_data[base + 0, mask] = hh_db
                n_data[base + 1, mask] = hv_db
                n_data[base + 2, mask] = rvi_l
                n_data[base + 3, mask] = ratio_lin
        for t, dstr in enumerate(NISAR_DATES):
            base = t * 4
            for off, lbl in enumerate(["HHHH_gamma0_dB", "HVHV_gamma0_dB", "RVI_L", "ratio_HH_HV"]):
                bnd = ds_n.GetRasterBand(base + off + 1)
                bnd.SetDescription(f"NISAR_{lbl}_{dstr}")
                bnd.WriteArray(n_data[base + off])
        ds_n.FlushCache()
        ds_n = None

    ds_seg = drv.Create(str(seg_path), size, size, 1, gdal.GDT_UInt32, ["COMPRESS=DEFLATE"])
    ds_seg.SetGeoTransform(gt)
    ds_seg.SetProjection(proj)
    ds_seg.GetRasterBand(1).WriteArray(seg_arr)
    ds_seg.FlushCache()
    ds_seg = None

    ds_ft = drv.Create(str(foot_path), size, size, 1, gdal.GDT_Byte, ["COMPRESS=DEFLATE"])
    ds_ft.SetGeoTransform(gt)
    ds_ft.SetProjection(proj)
    ds_ft.GetRasterBand(1).WriteArray(foot_arr)
    ds_ft.FlushCache()
    ds_ft = None

    return s1_path, s2_path, nisar_path, seg_path, foot_path, gt_map, parcel_truth


def build_presto_extractor(device: str, offline_presto: bool):
    weights_path = REPO_ROOT / "auxiliary_files" / "Presto_models" / "default_model.pt"
    if not offline_presto and weights_path.exists():
        print(f"[Demo] Loading pretrained Presto weights from {weights_path} ({device})")
        return cls_mod.PrestoMultimodalExtractor(device=device)

    print(f"[Demo] Using lightweight offline Presto encoder ({device}, zero downloads)")
    torch.manual_seed(42)
    ext = cls_mod.PrestoMultimodalExtractor.__new__(cls_mod.PrestoMultimodalExtractor)
    ext.device = device
    ext._presto_mod = presto_model
    ext.model = presto_model.Presto.construct(max_sequence_length=120).to(device)
    ext.model.eval()
    return ext


def _accumulate_all_parcels(ds_s1, ds_s2, ds_nisar, seg_arr: np.ndarray, meta: dict):
    """Aggregate exact linear-power S1, S2, and optional NISAR sums/sq/counts per parcel."""
    max_pid = int(seg_arr.max())
    n_objs = max_pid
    flat_idx = seg_arr.ravel()
    valid_px = flat_idx > 0
    idx_v = flat_idx[valid_px] - 1  # 0-based parcel index

    s1_sums = np.zeros((n_objs, meta["nbands_s1"]), dtype=np.float64)
    s1_sq = np.zeros_like(s1_sums)
    s1_cnt = np.zeros_like(s1_sums, dtype=np.int64)
    for b in range(meta["nbands_s1"]):
        vals = ds_s1.GetRasterBand(b + 1).ReadAsArray().ravel()[valid_px].astype(np.float64)
        ok = np.isfinite(vals)
        lin = np.where(ok, 10.0 ** (np.clip(vals, -40.0, 10.0) / 10.0), 0.0)
        s1_sums[:, b] = np.bincount(idx_v[ok], weights=lin[ok], minlength=n_objs)
        s1_sq[:, b] = np.bincount(idx_v[ok], weights=lin[ok] ** 2, minlength=n_objs)
        s1_cnt[:, b] = np.bincount(idx_v[ok], minlength=n_objs)

    s2_sums = np.zeros((n_objs, meta["nbands_s2"]), dtype=np.float64)
    s2_sq = np.zeros_like(s2_sums)
    s2_cnt = np.zeros_like(s2_sums, dtype=np.int64)
    for b in range(meta["nbands_s2"]):
        vals = ds_s2.GetRasterBand(b + 1).ReadAsArray().ravel()[valid_px].astype(np.float64)
        ok = np.isfinite(vals) & (vals > 0)
        s2_sums[:, b] = np.bincount(idx_v[ok], weights=vals[ok], minlength=n_objs)
        s2_sq[:, b] = np.bincount(idx_v[ok], weights=vals[ok] ** 2, minlength=n_objs)
        s2_cnt[:, b] = np.bincount(idx_v[ok], minlength=n_objs)

    n_sums = n_sq = n_cnt = None
    if ds_nisar is not None and meta["nbands_nisar"] > 0:
        n_sums = np.zeros((n_objs, meta["nbands_nisar"]), dtype=np.float64)
        n_sq = np.zeros_like(n_sums)
        n_cnt = np.zeros_like(n_sums, dtype=np.int64)
        for b in range(meta["nbands_nisar"]):
            vals = ds_nisar.GetRasterBand(b + 1).ReadAsArray().ravel()[valid_px].astype(np.float64)
            ok = np.isfinite(vals)
            is_pow = (b % meta["nisar_bpd"]) in (0, 1) and meta["nisar_is_db"]
            v = np.where(ok, 10.0 ** (np.clip(vals, -40.0, 10.0) / 10.0), 0.0) if is_pow else np.where(ok, vals, 0.0)
            n_sums[:, b] = np.bincount(idx_v[ok], weights=v[ok], minlength=n_objs)
            n_sq[:, b] = np.bincount(idx_v[ok], weights=v[ok] ** 2, minlength=n_objs)
            n_cnt[:, b] = np.bincount(idx_v[ok], minlength=n_objs)

    latlons = np.tile(np.array([[52.2, 20.9]], dtype=np.float32), (n_objs, 1))
    return s1_sums, s1_sq, s1_cnt, s2_sums, s2_sq, s2_cnt, n_sums, n_sq, n_cnt, latlons


def save_comparison_figure(gt_map: np.ndarray, pred_map: np.ndarray, out_png: Path, oa: float, kappa: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    def to_rgb(arr: np.ndarray) -> np.ndarray:
        rgb = np.full((*arr.shape, 3), [248, 250, 252], dtype=np.uint8)
        for cid, hx in CLASS_COLORS.items():
            hx = hx.lstrip("#")
            rgb[arr == cid] = [int(hx[i : i + 2], 16) for i in (0, 2, 4)]
        return rgb

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.8), dpi=160, facecolor="#FFFFFF")
    axes[0].imshow(to_rgb(gt_map), interpolation="nearest")
    axes[0].set_title("Synthetic ground truth (144 parcels)", fontsize=11, fontweight="bold", color="#0F172A")
    axes[1].imshow(to_rgb(pred_map), interpolation="nearest")
    axes[1].set_title(f"Two-pass prediction (OA {oa*100:.1f}%, κ = {kappa:.3f})", fontsize=11, fontweight="bold", color="#0F766E")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")

    handles = [
        mpatches.Patch(facecolor=CLASS_COLORS[c], edgecolor="#475569", linewidth=0.5, label=f"{c}: {CLASS_NAMES[c]}")
        for c in sorted(CLASS_NAMES)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(str(out_png), dpi=160, facecolor="#FFFFFF")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Offline 60-second quickstart demo for AIML CropMapper Cloud v3.0.")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "examples" / "_demo_output"), help="Output directory for synthetic rasters and results.")
    parser.add_argument("--with-nisar", action="store_true", help="Include synthetic NISAR L-band GCOV stack (tri-sensor mode).")
    parser.add_argument("--offline-presto", action="store_true", help="Use lightweight offline Presto encoder (zero downloads).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device for Presto/MLP execution.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_lbl = "S1 + S2 + NISAR (tri-sensor)" if args.with_nisar else "S1 + S2 (dual-sensor)"
    print(f"=== AIML CropMapper Cloud v3.0 Quickstart Demo [{mode_lbl}] ===")

    s1_p, s2_p, nisar_p, seg_p, foot_p, gt_map, parcel_truth = synthesize_scene(out_dir, with_nisar=args.with_nisar)
    print(f"[Demo] Synthesized 256x256 px (10 m EPSG:3857) scene with {len(parcel_truth)} parcels in {out_dir}")

    # Instantiate real ProcessingPipelineS1S2 without touching workingDirs
    pipe = cls_mod.ProcessingPipelineS1S2.__new__(cls_mod.ProcessingPipelineS1S2)
    pipe.track = "DEMO/orbit_01"
    pipe.country = "DEMO"
    pipe.seg_mode = "lpis"
    pipe.classifier_model = "mlpxgb_presto"
    pipe.mlp_weight = "auto"
    pipe.overwrite = True
    pipe.spatial_block_km = 0.0
    pipe.total_stages = 8
    pipe.base_dir = out_dir
    pipe.aux_dir = REPO_ROOT / "auxiliary_files"
    pipe.s1_ras = s1_p
    pipe.s2_ras = s2_p
    pipe.nisar_ras = nisar_p
    pipe.sample_shp = None
    pipe.learn_shp = None
    pipe.footprint_mask = foot_p
    pipe.seg_tif = seg_p
    pipe.sel_csv = out_dir / "DEMO_learn_features.csv"
    pipe.model_pkl = out_dir / "DEMO_model.pkl"
    pipe.class_tif = out_dir / "DEMO_classified.tif"
    pipe.conf_tif = out_dir / "DEMO_confidence.tif"
    pipe.entropy_tif = out_dir / "DEMO_entropy.tif"
    pipe.margin_tif = out_dir / "DEMO_margin.tif"
    pipe._open_s2_aligned = lambda ds1=None: gdal.Open(str(s2_p), gdal.GA_ReadOnly)

    ds_s1 = gdal.Open(str(s1_p), gdal.GA_ReadOnly)
    ds_s2 = gdal.Open(str(s2_p), gdal.GA_ReadOnly)
    ds_n = gdal.Open(str(nisar_p), gdal.GA_ReadOnly) if nisar_p else None
    ds_seg = gdal.Open(str(seg_p), gdal.GA_ReadOnly)
    seg_arr = ds_seg.GetRasterBand(1).ReadAsArray()
    ds_seg = None

    extractor = build_presto_extractor(args.device, args.offline_presto)
    meta = pipe._collect_modality_meta(ds_s1, ds_s2, ds_n, args.device)
    s1_s, s1_sq, s1_c, s2_s, s2_sq, s2_c, n_s, n_sq, n_c, latlons = _accumulate_all_parcels(ds_s1, ds_s2, ds_n, seg_arr, meta)
    ds_s1 = None
    ds_s2 = None
    ds_n = None

    print("[Demo] Extracting multimodal physical + Presto embeddings for 144 parcels...")
    X_all, fnames = pipe._compute_feature_matrix_from_accumulators(
        len(parcel_truth), latlons, meta, extractor, args.device,
        s1_s, s1_sq, s1_c, s2_s, s2_sq, s2_c, n_s, n_sq, n_c,
        include_presto_nisar=False,
        aggregate_monthly=True,
        batch_size=64,
    )
    print(f"[Demo] Feature matrix shape: {X_all.shape} ({len(fnames)} features)")

    pids = np.arange(1, len(parcel_truth) + 1, dtype=np.int32)
    y_all = np.array([parcel_truth[int(p)] for p in pids], dtype=np.int32)

    # Strict parcel-grouped 70/30 stratified split (zero pixel/parcel leakage)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, va_idx = next(sss.split(X_all, y_all))

    df_tr = pd.DataFrame(X_all[tr_idx], columns=fnames)
    df_tr.insert(0, "seg_id", pids[tr_idx])
    df_tr.insert(0, "crop_id", y_all[tr_idx])
    df_tr.to_csv(pipe.sel_csv, index=False)

    scaler = make_pipeline(SimpleImputer(strategy="mean"), RobustScaler())
    X_tr_s = np.clip(scaler.fit_transform(X_all[tr_idx]), -10.0, 10.0)
    classes = np.unique(y_all)
    counts = np.bincount(y_all[tr_idx] - 1, minlength=len(classes))
    class_weights = np.sqrt(len(tr_idx) / (len(classes) * np.maximum(counts, 1))).astype(np.float32)

    mlp = cls_mod.TorchMLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=60,
        batch_size=32,
        lr=0.003,
        class_weights=class_weights,
        all_classes=classes,
        random_state=42,
    )
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=2,
        random_state=42,
        eval_metric="mlogloss",
    )
    ens = cls_mod.EnsembleClassifier(mlp, xgb_clf, weight_mlp=0.65, all_classes=classes)
    print(f"[Demo] Fitting PyTorch MLP + XGBoost ensemble on {len(tr_idx)} train parcels...")
    ens.fit(X_tr_s, y_all[tr_idx])

    joblib.dump(
        {"model": ens, "scaler": scaler, "features": fnames, "presto_monthly_agg": True},
        pipe.model_pkl,
    )

    # Monkey-patch Presto constructor inside Stage 6 so it reuses the exact same extractor instance
    orig_ext_cls = cls_mod.PrestoMultimodalExtractor
    cls_mod.PrestoMultimodalExtractor = lambda device="cpu": extractor
    try:
        print("[Demo] Running real Two-Pass Seam-Free Stage 6 inference...")
        pipe.stage_6_classify_vector(force_recompute=True)
    finally:
        cls_mod.PrestoMultimodalExtractor = orig_ext_cls

    ds_pred = gdal.Open(str(pipe.class_tif), gdal.GA_ReadOnly)
    pred_map = ds_pred.GetRasterBand(1).ReadAsArray()
    ds_pred = None

    # Evaluate on held-out 30% validation parcels (1 majority prediction per parcel)
    y_true_val = []
    y_pred_val = []
    for idx in va_idx:
        p = int(pids[idx])
        vals = pred_map[seg_arr == p]
        vals = vals[vals > 0]
        y_true_val.append(int(y_all[idx]))
        y_pred_val.append(int(np.bincount(vals).argmax()) if len(vals) > 0 else 0)

    oa = accuracy_score(y_true_val, y_pred_val)
    kappa = cohen_kappa_score(y_true_val, y_pred_val)
    mf1 = f1_score(y_true_val, y_pred_val, average="macro", zero_division=0)

    print("\n--- Independent Validation Results (30% held-out parcels) ---")
    print(f"Overall Accuracy (OA): {oa * 100:.2f}%")
    print(f"Cohen's Kappa:         {kappa:.4f}")
    print(f"Macro F1-Score:        {mf1 * 100:.2f}%")
    print(classification_report(
        y_true_val, y_pred_val,
        labels=sorted(CLASS_NAMES),
        target_names=[CLASS_NAMES[c] for c in sorted(CLASS_NAMES)],
        zero_division=0,
    ))

    fig_path = out_dir / "ground_truth_vs_prediction.png"
    save_comparison_figure(gt_map, pred_map, fig_path, oa, kappa)
    elapsed = time.perf_counter() - t0
    print(f"[Demo] Saved comparison figure: {fig_path}")
    print(f"[Demo] Completed cleanly in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
