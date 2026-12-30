import errno
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_slice_calibration_retries_transient_eio_and_uses_sibling_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cog_dir = (
                tmp_dir
                / "IW_GRDH_1S-COG"
                / "2025"
                / "10"
                / "15"
                / "S1C_IW_GRDH_1SDV_20251015T161842_20251015T161907_004575_0090C9_0AC5_COG.SAFE"
            )
            sib_dir = (
                tmp_dir
                / "IW_GRDH_1S"
                / "2025"
                / "10"
                / "15"
                / "S1C_IW_GRDH_1SDV_20251015T161842_20251015T161907_004575_0090C9_A0EA.SAFE"
            )
            cog_dir.mkdir(parents=True)
            sib_dir.mkdir(parents=True)

            class _FakeProd:
                def __init__(self, sdir, pol, target_epsg=3857):
                    if Path(sdir) == cog_dir:
                        raise OSError(errno.EIO, "Input/output error")
                    self.sdir = Path(sdir)
                    self.pol = pol

                def eval_calibrated_sigma0_full(self):
                    return np.ones((4, 4), dtype=np.float32)

            with mock.patch.object(s1p, "S1SliceProduct", _FakeProd):
                res = s1p._calibrate_slice_with_retry(
                    track_name="PL/orbit_29",
                    sdir=cog_dir,
                    polarisations=("VH", "VV"),
                    target_epsg=3857,
                    max_retries=2,
                    retry_delays=(0.0, 0.0),
                )

            self.assertIsNotNone(res)
            self.assertIn("VH", res)
            self.assertIn("VV", res)
            self.assertEqual(res["VH"][0].sdir, sib_dir)

    def test_process_date_slices_refuses_incomplete_assembly_on_failed_slice(self):
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in [(20.0, 52.0), (21.0, 52.0), (21.0, 53.0), (20.0, 53.0), (20.0, 52.0)]:
            ring.AddPoint(lon, lat)
        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            slice1 = tmp_dir / "S1C_IW_GRDH_1SDV_20251015T161817_20251015T161842_004575_0090C9_1111_COG.SAFE"
            slice2 = tmp_dir / "S1C_IW_GRDH_1SDV_20251015T161842_20251015T161907_004575_0090C9_0AC5_COG.SAFE"
            slice1.mkdir(parents=True)
            slice2.mkdir(parents=True)

            class _FakeProdPartial:
                def __init__(self, sdir, pol, target_epsg=3857):
                    if Path(sdir) == slice2:
                        raise OSError(errno.EIO, "Input/output error")
                    self.sdir = Path(sdir)
                    self.gg_x = np.array([2200000.0, 2250000.0], dtype=np.float64)
                    self.gg_y = np.array([6800000.0, 6850000.0], dtype=np.float64)

                def eval_calibrated_sigma0_full(self):
                    return np.ones((4, 4), dtype=np.float32)

            with mock.patch.object(s1p, "S1SliceProduct", _FakeProdPartial):
                out = s1p.process_date_slices_python(
                    track_name="PL/orbit_29",
                    date_str="20251015",
                    safe_dirs=[slice1, slice2],
                    work_dir=tmp_dir,
                    country_geom_4326=poly,
                    max_slice_retries=1,
                    retry_delays=(0.0,),
                    require_all_slices=True,
                )

            self.assertIsNone(out)
            asm = tmp_dir / "PL" / "orbit_29" / "slice_assembly"
            self.assertFalse((asm / "20251015.tif").exists())
            self.assertFalse((asm / "20251015.tif.tmp").exists())


if __name__ == "__main__":
    unittest.main()
