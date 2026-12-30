import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyproj
from osgeo import gdal, ogr

REPO_ROOT = Path(__file__).resolve().parent.parent
S1_MOD_DIR = REPO_ROOT / "1_Sentinel-1_preprocessor" / "modules"
for p in (str(REPO_ROOT), str(S1_MOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import geoid_egm2008
import s1_calibration_cog
import s1_calibration_creodias
import s1_python_processor as s1p


class TestS1GeoidAndBNR(unittest.TestCase):
    def test_geoid_offline_fallback_returns_real_egm2008_heights(self):
        prev_probe = geoid_egm2008._PYPROJ_PROBE_RESULT
        prev_trans = geoid_egm2008._PYPROJ_TRANSFORMER
        prev_grid = geoid_egm2008._LUT_GRID
        try:
            geoid_egm2008._PYPROJ_PROBE_RESULT = None
            geoid_egm2008._PYPROJ_TRANSFORMER = None
            geoid_egm2008._LUT_GRID = None
            nl_n = geoid_egm2008.get_egm2008_undulation(5.0, 52.0, allow_network=False)
            fr_n = geoid_egm2008.get_egm2008_undulation(2.0, 46.5, allow_network=False)
            gr_n = geoid_egm2008.get_egm2008_undulation(23.0, 38.0, allow_network=False)

            self.assertGreater(float(nl_n), 40.0)
            self.assertLess(float(nl_n), 48.0)
            self.assertGreater(float(fr_n), 44.0)
            self.assertLess(float(fr_n), 54.0)
            self.assertGreater(float(gr_n), 25.0)
        finally:
            geoid_egm2008._PYPROJ_PROBE_RESULT = prev_probe
            geoid_egm2008._PYPROJ_TRANSFORMER = prev_trans
            geoid_egm2008._LUT_GRID = prev_grid

    def test_cog_and_creodias_expose_country_orbits(self):
        self.assertIn("NL", s1_calibration_cog.COUNTRY_ORBITS)
        self.assertIn("NL", s1_calibration_creodias.COUNTRY_ORBITS)
        self.assertEqual(s1_calibration_cog.COUNTRY_ORBITS["NL"], s1_calibration_creodias.COUNTRY_ORBITS["NL"])

    def test_bnr_contiguous_ramp_preserves_dark_vh_interior(self):
        # Construct synthetic 16x600 GRD swath:
        # Left edge cols 0..9 = low DN border noise (<=10), col 10..299 = valid dark VH agricultural pixels (DN=60..100),
        # col 300..594 = moderate DN=150, right edge cols 595..599 = low DN border noise (<=12).
        rows, cols = 16, 600
        dn_arr = np.full((rows, cols), 150.0, dtype=np.float32)
        dn_arr[:, :10] = 8.0
        dn_arr[:, 10:300] = 65.0
        dn_arr[:, 595:] = 10.0

        with tempfile.TemporaryDirectory() as tmp:
            tif_p = Path(tmp) / "meas.tif"
            drv = gdal.GetDriverByName("GTiff")
            ds = drv.Create(str(tif_p), cols, rows, 1, gdal.GDT_Float32)
            ds.GetRasterBand(1).WriteArray(dn_arr)
            ds.FlushCache()
            ds = None

            obj = s1p.S1SliceProduct.__new__(s1p.S1SliceProduct)
            obj.measurement_tiff = tif_p
            obj.rows = rows
            obj.cols = cols
            obj._cal_spline = lambda lines, px: np.full((len(lines), len(px)), 1.0, dtype=np.float32)
            obj._noise_range_spline = None
            obj._noise_az_blocks = None

            sigma0 = obj.eval_calibrated_sigma0_full(
                border_margin_rg=200,
                border_margin_az=0,
                border_trim_px=0,
                border_noise_dn_thresh=15.0,
            )

            # Left/right contiguous low-DN ramps must be zeroed (masked)
            self.assertEqual(float(sigma0[:, :10].max()), 0.0)
            self.assertEqual(float(sigma0[:, 595:].max()), 0.0)
            # Dark VH interior pixels (DN=65, well below old 120 threshold!) must be preserved!
            self.assertGreater(float(sigma0[:, 15:300].min()), 4000.0)

    def test_country_grid_and_sigma0_default(self):
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in [(4.8, 52.0), (5.2, 52.0), (5.2, 52.2), (4.8, 52.2), (4.8, 52.0)]:
            ring.AddPoint(lon, lat)
        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)

        _, ext_3857, c_3857, r_3857, gt_3857 = s1p.compute_country_grid(poly, pixel_size=10.0, target_epsg=3857)
        _, ext_3035, c_3035, r_3035, gt_3035 = s1p.compute_country_grid(poly, pixel_size=10.0, target_epsg=3035)
        self.assertGreater(c_3857, 100)
        self.assertGreater(r_3857, 100)
        self.assertGreater(c_3035, 100)
        self.assertGreater(r_3035, 100)
        self.assertEqual(gt_3857[1], 10.0)
        self.assertEqual(gt_3035[1], 10.0)
        self.assertLess(ext_3857[0], 1e6)
        self.assertGreater(ext_3035[0], 3e6)


if __name__ == "__main__":
    unittest.main()
