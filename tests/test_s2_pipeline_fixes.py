import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from osgeo import gdal

REPO_ROOT = Path(__file__).resolve().parent.parent
S2_MOD_DIR = REPO_ROOT / "1a_Sentinel-2_preprocessor" / "modules"
S2_ROOT_DIR = REPO_ROOT / "1a_Sentinel-2_preprocessor"
for p in (str(REPO_ROOT), str(S2_MOD_DIR), str(S2_ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import s2_time_series
import s2_mosaic_stack
import run_s2_preprocessor


class TestS2PipelineFixes(unittest.TestCase):
    def test_missing_scl_returns_100_cloud_pct(self):
        self.assertEqual(s2_time_series.get_quick_cloud_pct(None), 100.0)
        self.assertEqual(s2_time_series.get_quick_cloud_pct(Path("/nonexistent/SCL_20m.tif")), 100.0)

    def test_band_and_scl_path_resolution_exact_regex(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            b02 = d / "S2A_MSIL2A_20250501T105021_B02_10m.tif"
            b02_20 = d / "S2A_MSIL2A_20250501T105021_B02_20m.tif"
            b08 = d / "S2A_MSIL2A_20250501T105021_B08_10m.tif"
            b8a = d / "S2A_MSIL2A_20250501T105021_B8A_20m.tif"
            scl = d / "S2A_MSIL2A_20250501T105021_SCL_20m.tif"
            for f in (b02, b02_20, b08, b8a, scl):
                f.write_bytes(b"")

            self.assertEqual(s2_time_series.get_scl_path_for_acq(b02), scl)
            self.assertEqual(s2_time_series.get_band_path_for_acq(b02, "B02"), b02)
            self.assertEqual(s2_time_series.get_band_path_for_acq(b02, "B08"), b08)
            self.assertEqual(s2_time_series.get_band_path_for_acq(b02, "B8A"), b8a)

    def test_whittaker_ignores_missing_dates_and_removes_downward_cloud_dips(self):
        T = 12
        doys = [40 + i * 20 for i in range(T)]
        true_curve = np.array([1000, 1400, 2000, 3000, 4200, 4800, 4500, 3600, 2400, 1800, 1400, 1100], dtype=np.float32)

        # Series A: missing date at index 5 (0 DN) -> W=0 must bridge ~4700 instead of pulling toward 0!
        y_miss = true_curve.copy()
        y_miss[5] = 0.0
        # Series B: downward cloud-shadow dip at index 5 (drops to 600 DN) -> Pass 2 downweights dip!
        y_dip = true_curve.copy()
        y_dip[5] = 600.0

        stack = np.stack([y_miss, y_dip], axis=1)[:, :, None]  # (T, 2, 1)
        smoothed = s2_time_series.whittaker_smooth_series(stack, lmbda=5.0, d=2, doys=doys)

        self.assertGreater(float(smoothed[5, 0, 0]), 3500.0)
        self.assertGreater(float(smoothed[5, 1, 0]), 3200.0)

    def test_valid_s2_stack_checks_band_count_not_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            drv = gdal.GetDriverByName("GTiff")
            good_p = Path(tmp) / "good.tif"
            bad_p = Path(tmp) / "bad.tif"
            ds_g = drv.Create(str(good_p), 8, 8, 18, gdal.GDT_UInt16)
            ds_g.FlushCache()
            ds_g = None
            ds_b = drv.Create(str(bad_p), 8, 8, 2, gdal.GDT_UInt16)
            ds_b.FlushCache()
            ds_b = None

            self.assertTrue(s2_mosaic_stack._is_valid_s2_stack(good_p, expected_bands=18))
            self.assertFalse(s2_mosaic_stack._is_valid_s2_stack(bad_p, expected_bands=18))

    def test_historical_year_not_blocked_in_s2_runner(self):
        src = inspect.getsource(run_s2_preprocessor)
        self.assertNotIn("2025", src.split("def parse_args")[0] if "def parse_args" in src else "")
        # Ensure year < 2025 validation error is gone from run_s2_preprocessor
        self.assertNotIn("Sentinel-2 preprocessor supports", src)


if __name__ == "__main__":
    unittest.main()
