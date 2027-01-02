import builtins
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import geopandas as gpd
import joblib
import numpy as np
import torch
from osgeo import gdal, osr
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parent.parent
CLS_ROOT = REPO_ROOT / "2_classifier"
CLS_MOD_DIR = CLS_ROOT / "modules"
for p in (str(REPO_ROOT), str(CLS_ROOT), str(CLS_MOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import presto_model
import classifier_mlpxgb_presto as cls_mod
import multi_orbit_merger as merger_mod


class _DummyPresto:
    """Fast deterministic substitute for Presto foundation encoder in synthetic stage tests."""
    def __init__(self, device="cpu"):
        self.device = device

    def get_joint_embeddings(self, b_s1, b_s2, b_ll, m_j, **kwargs):
        n = b_ll.shape[0]
        base = torch.mean(b_s1, dim=(1, 2)).cpu().numpy() if b_s1 is not None else np.zeros(n, dtype=np.float32)
        out = np.zeros((n, 128), dtype=np.float32)
        out[:, 0] = base
        return out

    def get_s1_embeddings(self, b_s1, b_ll, m_s1, **kwargs):
        n = b_s1.shape[0]
        base = torch.mean(b_s1, dim=(1, 2)).cpu().numpy()
        out = np.zeros((n, 128), dtype=np.float32)
        out[:, 0] = base
        return out

    def get_s2_embeddings(self, b_s2, b_ll, m_s2, **kwargs):
        n = b_s2.shape[0]
        base = torch.mean(b_s2, dim=(1, 2)).cpu().numpy()
        out = np.zeros((n, 128), dtype=np.float32)
        out[:, 0] = base
        return out


class TestClassifierAndMerger(unittest.TestCase):
    def test_presto_tables_cpu_and_3d_pos_embed(self):
        sin_t = presto_model.get_sinusoid_encoding_table(16, 32)
        mon_t = presto_model.get_month_encoding_table(16)
        self.assertEqual(sin_t.device.type, "cpu")
        self.assertEqual(mon_t.device.type, "cpu")

        ext = cls_mod.PrestoMultimodalExtractor.__new__(cls_mod.PrestoMultimodalExtractor)
        ext.device = "cpu"
        ext._presto_mod = presto_model
        ext.model = presto_model.Presto.construct(max_sequence_length=24)
        ext._ensure_sequence_length(40)
        self.assertEqual(ext.model.encoder.pos_embed.ndim, 3)
        self.assertEqual(tuple(ext.model.encoder.pos_embed.shape), (1, 56, ext.model.encoder.pos_embed.shape[-1]))

    def test_presto_heterogeneous_missing_masks_in_single_batch(self):
        ext = cls_mod.PrestoMultimodalExtractor.__new__(cls_mod.PrestoMultimodalExtractor)
        ext.device = "cpu"
        ext._presto_mod = presto_model
        ext.model = presto_model.Presto.construct(max_sequence_length=24)
        ext.model.eval()

        torch.manual_seed(0)
        s1 = torch.rand(4, 12, 2, dtype=torch.float32) * 0.5 + 0.1
        s2 = torch.rand(4, 12, 9, dtype=torch.float32) * 0.4 + 0.05
        # Sample 1: 3 S1 timesteps missing (NaN)
        s1[1, [0, 3, 7], :] = float("nan")
        # Sample 2: 5 S2 timesteps missing (0.0 / NaN) -> reproduces 6144 vs 5504 (5-token delta)
        s2[2, [1, 2, 4, 6, 9], :] = 0.0
        s2[2, 1, 0] = float("nan")
        # Sample 3: ALL S1 & S2 timesteps missing (only latlon token survives)
        s1[3, :, :] = float("nan")
        s2[3, :, :] = float("nan")

        latlons = torch.tensor(
            [[52.0, 21.0], [52.1, 21.1], [52.2, 21.2], [52.3, 21.3]],
            dtype=torch.float32,
        )
        months = torch.arange(12, dtype=torch.long)

        # Joint, S1-only, and S2-only must match per-sample encoding (batch_size=1)
        emb_j = ext.get_joint_embeddings(s1, s2, latlons, months, aggregate_monthly=False)
        emb_s1 = ext.get_s1_embeddings(s1, latlons, months, aggregate_monthly=False)
        emb_s2 = ext.get_s2_embeddings(s2, latlons, months, aggregate_monthly=False)
        for name, emb in (("joint", emb_j), ("s1", emb_s1), ("s2", emb_s2)):
            self.assertEqual(emb.shape, (4, 128), msg=name)
            self.assertTrue(np.all(np.isfinite(emb)), msg=name)

        for i in range(4):
            ej_i = ext.get_joint_embeddings(s1[i:i+1], s2[i:i+1], latlons[i:i+1], months, aggregate_monthly=False)
            es1_i = ext.get_s1_embeddings(s1[i:i+1], latlons[i:i+1], months, aggregate_monthly=False)
            es2_i = ext.get_s2_embeddings(s2[i:i+1], latlons[i:i+1], months, aggregate_monthly=False)
            np.testing.assert_allclose(emb_j[i:i+1], ej_i, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(emb_s1[i:i+1], es1_i, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(emb_s2[i:i+1], es2_i, atol=1e-4, rtol=1e-4)

    def test_monthly_aggregation_for_presto(self):
        # 12 steps or unique months unchanged
        s_short = torch.ones(2, 12, 2)
        m_short = torch.arange(12)
        s_o, m_o, _ = cls_mod._aggregate_monthly_for_presto(s_short, m_short)
        self.assertEqual(tuple(s_o.shape), (2, 12, 2))

        # 24 steps spanning Oct..Dec -> Jan..Mar (year wrap: Oct/10, Nov/11, Dec/0.. wait months 9, 10, 11, 0, 1, 2)
        months_seq = torch.tensor([9]*4 + [10]*4 + [11]*4 + [0]*4 + [1]*4 + [2]*4, dtype=torch.long)
        s_dense = torch.ones(2, 24, 2, dtype=torch.float32) * 0.5
        s_dense[0, 1, :] = 0.0  # missing zero ignored in avg
        s_dense[0, 2, :] = float("nan")  # NaN ignored in avg
        doys = np.arange(24, dtype=np.float32) * 15.0
        comp, m_out, d_out = cls_mod._aggregate_monthly_for_presto(s_dense, months_seq, doys=doys)
        self.assertEqual(tuple(comp.shape), (2, 6, 2))
        self.assertEqual(m_out.tolist(), [9, 10, 11, 0, 1, 2])
        np.testing.assert_allclose(comp[0, 0].numpy(), [0.5, 0.5], atol=1e-5)
        self.assertEqual(len(d_out), 6)

    def test_indices_calendar_doy_and_mad_noise_filter(self):
        # 6 S1 dates (interleaved descs, calendar winter DOY 20..summer DOY 200)
        s1_means = np.zeros((3, 12), dtype=np.float32)
        # band descs alternate VV, VH; set spring (DOY 120, idx 2) VH=-15, summer (DOY 200, idx 4) VH=-10 -> delta=+5
        descs = []
        doys = np.array([20, 70, 120, 160, 200, 250], dtype=np.float32)
        for d in range(6):
            descs.append(f"Sigma0_VV_d{d}")
            descs.append(f"Sigma0_VH_d{d}")
            s1_means[:, 2 * d] = -10.0  # VV
            s1_means[:, 2 * d + 1] = -15.0 if d != 4 else -10.0  # VH
        s1_means[0, 2 * 5 + 1] = np.nan  # missing last date

        arr, names = cls_mod.compute_vegetation_and_sar_indices(
            s1_means, None, 6, 0, s1_band_descs=descs, s1_doys=doys
        )
        idx_dvh = names.index("s1_delta_vh_spring_summer")
        np.testing.assert_allclose(arr[:, idx_dvh], 5.0, atol=1e-4)
        self.assertTrue(np.isfinite(arr[0, names.index("rvi_mean")]))

        # Conservative MAD noise filter: skips classes < 50, leaves clean cluster untouched, trims 10-sigma outlier
        rng = np.random.RandomState(0)
        X_clean = rng.normal(size=(120, 8)).astype(np.float32)
        y_clean = np.concatenate([np.ones(80, dtype=int), np.full(40, 2, dtype=int)])
        X_clean[0] += 30.0  # gross outlier in class 1 (N=80)
        X_clean[80] += 30.0  # gross outlier in class 2 (N=40 < 50 -> skipped!)
        keep = cls_mod._clean_label_noise(X_clean, y_clean, np.array([1, 2]), prune_pct=0.05)
        self.assertFalse(bool(keep[0]))
        self.assertTrue(bool(keep[80]))
        self.assertGreater(int(np.sum(keep[:80])), 75)

    def test_ensemble_single_branch_inf_and_calibration(self):
        rng = np.random.RandomState(42)
        X = np.vstack([
            rng.normal(-2.0, 0.5, size=(130, 6)),
            rng.normal(+2.0, 0.5, size=(130, 6)),
        ]).astype(np.float32)
        X[0, 0] = np.inf
        X[1, 1] = -np.inf
        X[2, 2] = np.nan
        y = np.concatenate([np.ones(130, dtype=int), np.full(130, 2, dtype=int)])

        w, tm, tx, info = cls_mod._calibrate_fusion_ensemble(
            X_raw=X, y_raw=y, seg_ids=np.arange(len(y)), all_classes=np.array([1, 2]),
            n_jobs=1, mlp_max_iter=15, xgb_n_estimators=20, random_state=42
        )
        self.assertTrue(0.15 <= w <= 0.85)
        self.assertTrue(0.5 <= tm <= 2.0)

        # Single-branch pure MLP (xgb_model=None) & pure XGB (mlp_model=None)
        mlp = cls_mod.TorchMLPClassifier(hidden_layer_sizes=(16,), max_iter=10, all_classes=np.array([1, 2]), random_state=42)
        ens_mlp = cls_mod.EnsembleClassifier(mlp_model=mlp, xgb_model=None, weight_mlp=1.0, all_classes=np.array([1, 2]))
        ens_mlp.fit(X, y)
        p_m = ens_mlp.predict_proba(X[:5])
        np.testing.assert_allclose(p_m.sum(axis=1), 1.0, atol=1e-4)

        from sklearn.ensemble import HistGradientBoostingClassifier
        xgb_fallback = HistGradientBoostingClassifier(max_iter=10, random_state=42)
        ens_xgb = cls_mod.EnsembleClassifier(mlp_model=None, xgb_model=xgb_fallback, weight_mlp=0.0, all_classes=np.array([1, 2]))
        ens_xgb.fit(X, y)
        p_x = ens_xgb.predict_proba(X[:5])
        np.testing.assert_allclose(p_x.sum(axis=1), 1.0, atol=1e-4)

    def test_bayesian_priors_use_informative_external_and_skip_uniform(self):
        classes = np.array([1, 2, 3])
        counts = {1: 100, 2: 100, 3: 100}
        id_to_name = {1: "grassland", 2: "maize", 3: "rice"}

        # Informative priors (like FR/PT): grassland >> rice
        ext_inf = {"grassland": 0.60, "maize": 0.30, "rice": 0.01}
        p_inf = cls_mod.compute_dynamic_bayesian_priors(classes, counts, 300, id_to_name, "FR", external_priors=ext_inf)
        self.assertGreater(float(p_inf[0]), float(p_inf[2]) * 2.0)

        # Uniform capped priors (like NL): ignored so area multipliers apply normally
        ext_uni = {"grassland": 0.0603, "maize": 0.0603, "rice": 0.0603}
        p_uni = cls_mod.compute_dynamic_bayesian_priors(classes, counts, 300, id_to_name, "NL", external_priors=ext_uni)
        p_no_ext = cls_mod.compute_dynamic_bayesian_priors(classes, counts, 300, id_to_name, "NL", external_priors=None)
        np.testing.assert_allclose(p_uni, p_no_ext, atol=1e-6)

    def test_slic_worker_nodata_is_zero_and_sam_without_cv2(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            comp_p = tmp_dir / "comp.tif"
            foot_p = tmp_dir / "foot.tif"
            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            gt = (500000.0, 10.0, 0.0, 6800640.0, 0.0, -10.0)

            arr = np.full((64, 64), -15.0, dtype=np.float32)
            arr[10:50, 10:50] = -8.0
            arr[:5, :] = 0.0
            foot = np.ones((64, 64), dtype=np.uint8)
            foot[:5, :] = 0

            for p, dt, a in ((comp_p, gdal.GDT_Float32, arr), (foot_p, gdal.GDT_Byte, foot)):
                ds = drv.Create(str(p), 64, 64, 1, dt)
                ds.SetGeoTransform(gt)
                ds.SetProjection(srs.ExportToWkt())
                ds.GetRasterBand(1).WriteArray(a)
                ds.FlushCache()
                ds = None

            x, y, segs, vmask = cls_mod.slic_worker(
                (0, 0, 64, 64, 0, 0, 64, 64, 0),
                str(comp_p), str(foot_p),
                {"pixels_per_segment": 100.0, "compactness": 0.05, "enable_rag": False}
            )
            self.assertIsNotNone(segs)
            self.assertEqual(int(segs[:5, :].max()), 0)
            self.assertGreater(int(segs[20:40, 20:40].min()), 0)

            # Verify sam_worker gracefully falls back when cv2 is absent
            real_import = builtins.__import__
            def _no_cv2_import(name, *args, **kwargs):
                if name == "cv2":
                    raise ImportError("Mock missing cv2")
                return real_import(name, *args, **kwargs)
            # Only test import fallback check by mocking both cv2 ImportError and samgeo dummy
            class _FakeSamGeo:
                def __init__(self, **kw): self.objects = None
                def generate(self, source, **kw): self.objects = np.ones(source.shape[:2], dtype=np.int32)
            fake_sam_mod = type(sys)("samgeo")
            fake_sam_mod.SamGeo = _FakeSamGeo
            with mock.patch.dict(sys.modules, {"samgeo": fake_sam_mod}):
                with mock.patch("builtins.__import__", side_effect=_no_cv2_import):
                    cls_mod._SAM_MODEL_CACHE.clear()
                    _, _, sam_segs, _ = cls_mod.sam_worker(
                        (0, 0, 64, 64, 0, 0, 64, 64, 0),
                        str(comp_p), str(foot_p), {"sam_device": "cpu", "median_size": 0}
                    )
                    self.assertIsNotNone(sam_segs)
                    self.assertEqual(int(sam_segs[:5, :].max()), 0)

    def test_stage6_two_pass_seam_free_and_nodata_sentinel(self):
        # Raster width=2080 crosses vertical tile boundary at x=2048!
        cols, rows = 2080, 32
        drv = gdal.GetDriverByName("GTiff")
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        proj = srs.ExportToWkt()
        gt = (500000.0, 10.0, 0.0, 6800320.0, 0.0, -10.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1_p = tmp_dir / "s1.tif"
            s2_p = tmp_dir / "s2.tif"
            seg_p = tmp_dir / "seg.tif"
            foot_p = tmp_dir / "foot.tif"
            learn_shp = tmp_dir / "learn.shp"

            # Create 4-band S1 (2 dates: VH0, VH1, VV0, VV1) & 18-band S2 (2 dates x 9)
            ds_s1 = drv.Create(str(s1_p), cols, rows, 4, gdal.GDT_Int16)
            ds_s1.SetGeoTransform(gt)
            ds_s1.SetProjection(proj)
            for b, desc in enumerate(["Sigma0_VH_15Apr2025", "Sigma0_VH_15Jul2025", "Sigma0_VV_15Apr2025", "Sigma0_VV_15Jul2025"], 1):
                band = ds_s1.GetRasterBand(b)
                band.SetDescription(desc)
                band.SetNoDataValue(-32768.0)
                band.SetScale(0.01)
                arr = np.full((rows, cols), -1200, dtype=np.int16)
                # Seam-crossing parcel seg_id=7 at x=2036..2060: left side slightly bright, right side slightly darker
                arr[:, 2036:2048] = -800  # -8 dB
                arr[:, 2048:2060] = -1800  # -18 dB (if split per tile, left vs right would disagree!)
                arr[:, 100:200] = -1800   # pure interior class 2
                band.WriteArray(arr)
            ds_s1.FlushCache()
            ds_s1 = None

            ds_s2 = drv.Create(str(s2_p), cols, rows, 18, gdal.GDT_UInt16)
            ds_s2.SetGeoTransform(gt)
            ds_s2.SetProjection(proj)
            for d, mname in enumerate(["15Apr2025", "15Jul2025"]):
                for bi, bname in enumerate(["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"], 1):
                    bnd = ds_s2.GetRasterBand(d * 9 + bi)
                    bnd.SetDescription(f"S2_{bname}_{mname}")
                    bnd.WriteArray(np.full((rows, cols), 2000, dtype=np.uint16))
            ds_s2.FlushCache()
            ds_s2 = None

            seg_arr = np.zeros((rows, cols), dtype=np.int32)
            seg_arr[8:24, 100:200] = 2     # interior segment (left of seam)
            seg_arr[8:24, 2036:2060] = 7   # crosses x=2048!
            ds_seg = drv.Create(str(seg_p), cols, rows, 1, gdal.GDT_Int32)
            ds_seg.SetGeoTransform(gt)
            ds_seg.SetProjection(proj)
            ds_seg.GetRasterBand(1).WriteArray(seg_arr)
            ds_seg.FlushCache()
            ds_seg = None

            foot_arr = np.ones((rows, cols), dtype=np.uint8)
            foot_arr[:, :10] = 0
            ds_ft = drv.Create(str(foot_p), cols, rows, 1, gdal.GDT_Byte)
            ds_ft.SetGeoTransform(gt)
            ds_ft.SetProjection(proj)
            ds_ft.GetRasterBand(1).WriteArray(foot_arr)
            ds_ft.FlushCache()
            ds_ft = None

            # Minimal pipeline overriding base_dir/aux_dir in temp
            pipe = cls_mod.ProcessingPipelineS1S2.__new__(cls_mod.ProcessingPipelineS1S2)
            pipe.track = "NL/orbit_test"
            pipe.country = "NL"
            pipe.seg_mode = "lpis"
            pipe.classifier_model = "xgb"
            pipe.mlp_weight = 0.0
            pipe.overwrite = True
            pipe.spatial_block_km = 0.0
            pipe.total_stages = 8
            pipe.base_dir = tmp_dir
            pipe.aux_dir = tmp_dir / "aux"
            pipe.aux_dir.mkdir()
            pipe.s1_ras = s1_p
            pipe.s2_ras = s2_p
            pipe.nisar_ras = None
            pipe.sample_shp = None
            pipe.learn_shp = None
            pipe.footprint_mask = foot_p
            pipe.seg_tif = seg_p
            pipe.sel_csv = tmp_dir / "learn_features.csv"
            pipe.model_pkl = tmp_dir / "model.pkl"
            pipe.class_tif = tmp_dir / "cls.tif"
            pipe.conf_tif = tmp_dir / "conf.tif"
            pipe.entropy_tif = tmp_dir / "ent.tif"
            pipe.margin_tif = tmp_dir / "mar.tif"
            pipe._open_s2_aligned = lambda ds1=None: gdal.Open(str(s2_p), gdal.GA_ReadOnly)

            # Build matching feature vector via internal helper so model feature count aligns 100%
            ds1_o = gdal.Open(str(s1_p), gdal.GA_ReadOnly)
            ds2_o = gdal.Open(str(s2_p), gdal.GA_ReadOnly)
            meta = pipe._collect_modality_meta(ds1_o, ds2_o, None, "cpu")
            dummy_ext = _DummyPresto("cpu")
            s1_s = np.tile(np.array([[10 ** (-8.0 / 10)] * 4, [10 ** (-18.0 / 10)] * 4]) * 100.0, (1, 1))
            s1_sq = np.square(s1_s) / 100.0
            s1_c = np.full((2, 4), 100, dtype=np.int64)
            s2_s = np.full((2, 18), 2000.0 * 100.0)
            s2_sq = np.full((2, 18), (2000.0 ** 2) * 100.0)
            s2_c = np.full((2, 18), 100, dtype=np.int64)
            X_tr, fnames = pipe._compute_feature_matrix_from_accumulators(
                2, np.array([[52.0, 5.0], [52.0, 5.0]], dtype=np.float32), meta, dummy_ext, "cpu",
                s1_s, s1_sq, s1_c, s2_s, s2_sq, s2_c, None, None, None, aggregate_monthly=False
            )
            import pandas as pd
            X_rep = np.repeat(X_tr, 10, axis=0)
            y_rep = np.tile([1, 2], 10)
            df_tr = pd.DataFrame(X_rep, columns=fnames)
            df_tr.insert(0, "seg_id", np.arange(1, 21))
            df_tr.insert(0, "crop_id", y_rep)
            df_tr.to_csv(pipe.sel_csv, index=False)

            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.impute import SimpleImputer
            sc = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
            Xs = sc.fit_transform(X_rep)
            ens = cls_mod.EnsembleClassifier(None, HistGradientBoostingClassifier(max_iter=10, random_state=42), weight_mlp=0.0, all_classes=np.array([1, 2]))
            ens.fit(Xs, y_rep)
            joblib.dump({"model": ens, "scaler": sc, "features": fnames, "presto_monthly_agg": False}, pipe.model_pkl)
            ds1_o = None
            ds2_o = None

            with mock.patch.object(cls_mod, "PrestoMultimodalExtractor", _DummyPresto):
                pipe.stage_6_classify_vector(force_recompute=True)

            ds_out = gdal.Open(str(pipe.class_tif))
            cls_arr = ds_out.GetRasterBand(1).ReadAsArray()
            ds_out = None
            ds_ent = gdal.Open(str(pipe.entropy_tif))
            ent_ndv = ds_ent.GetRasterBand(1).GetNoDataValue()
            ent_arr = ds_ent.GetRasterBand(1).ReadAsArray()
            ds_ent = None

            # Verify zero seam fracturing on seg_id=7 across x=2048
            seam_parcel_vals = cls_arr[8:24, 2036:2060]
            self.assertEqual(len(np.unique(seam_parcel_vals)), 1, f"Parcel fractured across x=2048: {np.unique(seam_parcel_vals)}")
            self.assertGreater(int(seam_parcel_vals[0, 0]), 0)
            # Verify entropy NoData sentinel is -1.0 outside mask
            self.assertEqual(ent_ndv, -1.0)
            self.assertEqual(float(ent_arr[0, 0]), -1.0)

    def test_cross_orbit_leakage_filter_and_lpis_consensus_merge(self):
        # 1. Leakage filter: spatial <= 15m + shared seg_id + no fallback when 100% overlap
        ctrl = gpd.GeoDataFrame(
            {"crop_id": [1, 2, 3], "seg_id": [101, 102, 103]},
            geometry=[Point(1000.0, 1000.0), Point(2000.0, 2000.0), Point(5000.0, 5000.0)],
            crs="EPSG:3035",
        )
        learn = gpd.GeoDataFrame(
            {"crop_id": [1, 2], "seg_id": [999, 102]},
            geometry=[Point(1008.0, 1000.0), Point(9000.0, 9000.0)],  # pt0 within 8m, pt1 shares seg_id=102!
            crs="EPSG:3035",
        )
        clean, dup, leaked = merger_mod.filter_cross_orbit_validation_leakage(ctrl, [learn], target_crs="EPSG:3035", tolerance_m=15.0)
        self.assertEqual(leaked, 2)
        self.assertEqual(len(clean), 1)
        self.assertEqual(int(clean.iloc[0]["seg_id"]), 103)

        # 100% overlap must return 0 points (NEVER fall back to leaked set!)
        clean_all, _, leaked_all = merger_mod.filter_cross_orbit_validation_leakage(
            ctrl.iloc[:2].copy(), [learn], target_crs="EPSG:3035", tolerance_m=15.0
        )
        self.assertEqual(len(clean_all), 0)
        self.assertEqual(leaked_all, 2)

        # 2. Two-orbit LPIS consensus merge eliminates fractured LPIS parcels without SieveFilter
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            country = "NL"
            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            proj = srs.ExportToWkt()
            gt = (500000.0, 10.0, 0.0, 6800320.0, 0.0, -10.0)

            for idx, (orb, cid, cf) in enumerate([("orbit_37", 1, 0.90), ("orbit_110", 2, 0.55)]):
                seg_dir = tmp_dir / country / orb / "2_classification" / "0_segmentation"
                map_dir = tmp_dir / country / orb / "2_classification" / "3_maps"
                smp_dir = tmp_dir / country / orb / "2_classification" / "1_samples_and_features"
                seg_dir.mkdir(parents=True)
                map_dir.mkdir(parents=True)
                smp_dir.mkdir(parents=True)

                prefix = f"{country}_{orb}"
                # Single parcel covering rows 4..28, cols 4..28, plus isolated 2-px sliver (normally deleted by SieveFilter!)
                seg_a = np.zeros((32, 32), dtype=np.int32)
                seg_a[4:28, 4:28] = 100 + idx  # Different local LPIS IDs per orbit!
                seg_a[1:3, 1:2] = 200 + idx    # 2-px isolated LPIS sliver
                cls_a = np.zeros((32, 32), dtype=np.int32)
                conf_a = np.zeros((32, 32), dtype=np.float32)

                if idx == 0:
                    cls_a[4:28, 4:20] = 1
                    conf_a[4:28, 4:20] = cf
                    cls_a[1:3, 1:2] = 3
                    conf_a[1:3, 1:2] = 0.85
                else:
                    cls_a[4:28, 12:28] = 2
                    conf_a[4:28, 12:28] = cf

                for fp, dt, a in (
                    (seg_dir / f"{prefix}_segmentation_lpis.tif", gdal.GDT_Int32, seg_a),
                    (map_dir / f"{prefix}_classified_masked_mlpxgb_presto_lpis.tif", gdal.GDT_Int32, cls_a),
                    (map_dir / f"{prefix}_confidence_masked_mlpxgb_presto_lpis.tif", gdal.GDT_Float32, conf_a),
                ):
                    ds = drv.Create(str(fp), 32, 32, 1, dt)
                    ds.SetGeoTransform(gt)
                    ds.SetProjection(proj)
                    ds.GetRasterBand(1).SetNoDataValue(0)
                    ds.GetRasterBand(1).WriteArray(a)
                    ds.FlushCache()
                    ds = None

                # Create minimal learn/control shapefiles
                gpd.GeoDataFrame({"crop_id": [1]}, geometry=[Point(500060.0, 6800240.0)], crs="EPSG:3857").to_file(
                    str(smp_dir / f"{country}_{orb}_learn_lpis.shp"), engine="pyogrio"
                )
                gpd.GeoDataFrame({"crop_id": [1]}, geometry=[Point(500100.0, 6800200.0)], crs="EPSG:3857").to_file(
                    str(smp_dir / f"{country}_{orb}_control_lpis.shp"), engine="pyogrio"
                )

            with mock.patch.dict("os.environ", {"AIML_WORKING_DIR": str(tmp_dir), "AIML_AUX_DIR": str(tmp_dir)}):
                merger_mod.run_merge_for_country(country="NL", seg_mode="lpis", suffix="_mlpxgb_presto_lpis")

            out_map = tmp_dir / "NL" / "national_products" / "NL_national_crop_map_mlpxgb_presto_lpis.tif"
            ds_m = gdal.Open(str(out_map))
            m_arr = ds_m.GetRasterBand(1).ReadAsArray()
            ds_m = None

            # Whole LPIS parcel [4:28, 4:28] must have ONE unanimous consensus class (1 wins over 2)
            self.assertEqual(np.unique(m_arr[4:28, 4:28]).tolist(), [1])
            # 2-px LPIS sliver at [1:3, 1:2] must NOT be erased by SieveFilter
            self.assertEqual(int(m_arr[1, 1]), 3)


if __name__ == "__main__":
    unittest.main()
