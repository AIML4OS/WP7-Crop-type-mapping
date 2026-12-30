import datetime
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from osgeo import gdal, ogr, osr

REPO_ROOT = Path(__file__).resolve().parent.parent
NISAR_MOD_DIR = REPO_ROOT / "1b_NISAR_preprocessor" / "modules"
for p in (str(REPO_ROOT), str(NISAR_MOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nisar_extract_gcov
import nisar_mosaic_stack
import nisar_pipeline


class TestNisarFixes(unittest.TestCase):
    def test_gcov_reader_enforces_diagonal_real_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            h5_good = tmp_dir / "good_vv.h5"
            with h5py.File(h5_good, "w") as f:
                g = f.create_group("science/LSAR/GCOV/grids/frequencyA")
                g.attrs["epsg_code"] = 32631
                g.create_dataset("xCoordinates", data=np.linspace(500000.0, 500100.0, 10))
                g.create_dataset("yCoordinates", data=np.linspace(5800100.0, 5800000.0, 10))
                g.create_dataset("VVVV", data=np.full((10, 10), 0.2, dtype=np.float32))
                g.create_dataset("VHVH", data=np.full((10, 10), 0.05, dtype=np.float32))

            extractor = nisar_extract_gcov.DownloadAndExtractGCOV.__new__(nisar_extract_gcov.DownloadAndExtractGCOV)
            hh, hv, xs, ys, epsg = extractor._read_h5_grids(h5_good)
            self.assertEqual(epsg, 32631)
            self.assertEqual(extractor._last_pol_pair, "VVVV/VHVH")
            self.assertEqual(hh.shape, (10, 10))

            # Reject off-diagonal complex HHHV only
            h5_bad = tmp_dir / "bad_offdiag.h5"
            with h5py.File(h5_bad, "w") as f:
                g = f.create_group("science/LSAR/GCOV/grids/frequencyA")
                g.attrs["epsg_code"] = 32631
                g.create_dataset("xCoordinates", data=np.linspace(500000.0, 500100.0, 10))
                g.create_dataset("yCoordinates", data=np.linspace(5800100.0, 5800000.0, 10))
                g.create_dataset("HHHV", data=np.full((10, 10), 0.1 + 0.1j, dtype=np.complex64))
            with self.assertRaises(KeyError):
                extractor._read_h5_grids(h5_bad)

    def test_nisar_mosaic_computes_rvi_l_and_ratio_post_mosaic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_dir = tmp_dir / "extracted"
            out_dir = tmp_dir / "mosaics"
            s1_dir = in_dir / "S01"
            s2_dir = in_dir / "S02"
            s1_dir.mkdir(parents=True)
            s2_dir.mkdir(parents=True)

            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            proj = srs.ExportToWkt()
            gt = (500000.0, 10.0, 0.0, 6800640.0, 0.0, -10.0)

            for sd, hh_val, hv_val in ((s1_dir, 0.40, 0.10), (s2_dir, 0.40, 0.10)):
                for name, val in (("HHHH_gamma0.tif", hh_val), ("HVHV_gamma0.tif", hv_val)):
                    ds = drv.Create(str(sd / name), 64, 64, 1, gdal.GDT_Float32)
                    ds.SetGeoTransform(gt)
                    ds.SetProjection(proj)
                    ds.GetRasterBand(1).SetNoDataValue(0.0)
                    ds.GetRasterBand(1).WriteArray(np.full((64, 64), val, dtype=np.float32))
                    ds.FlushCache()
                    ds = None

            target_grid = {
                "extent": (500000.0, 6800000.0, 500640.0, 6800640.0),
                "size": (64, 64),
                "gt": gt,
                "proj": proj,
                "epsg": 3857,
                "x_res": 10.0,
            }
            m = nisar_mosaic_stack.MosaicNISAR(
                input_scene_dirs=[s1_dir, s2_dir],
                output_mosaic_dir=out_dir,
                target_grid=target_grid,
                target_epsg=3857,
                pixel_resolution=10.0,
            )
            created = m.run_mosaic()
            names = {p.name for p in created}
            self.assertIn("HHHH_gamma0.tif", names)
            self.assertIn("HVHV_gamma0.tif", names)
            self.assertIn("RVI_L.tif", names)
            self.assertIn("ratio_HH_HV.tif", names)

            ds_rvi = gdal.Open(str(out_dir / "RVI_L.tif"))
            rvi_arr = ds_rvi.GetRasterBand(1).ReadAsArray()
            ds_rvi = None
            ds_rat = gdal.Open(str(out_dir / "ratio_HH_HV.tif"))
            rat_arr = ds_rat.GetRasterBand(1).ReadAsArray()
            ds_rat = None

            # Expected RVI_L = 4*0.10 / (0.40 + 0.10) = 0.80, ratio = 0.40/0.10 = 4.0
            np.testing.assert_allclose(rvi_arr[20:40, 20:40], 0.80, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(rat_arr[20:40, 20:40], 4.0, rtol=1e-4, atol=1e-4)

    def test_nisar_pipeline_greedy_track_selection_18_tracks(self):
        import time
        pipe = nisar_pipeline.CalculateTrackNISAR.__new__(nisar_pipeline.CalculateTrackNISAR)
        pipe.track_dir = Path("PL/orbit_test")
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in [(18.0, 51.0), (20.0, 51.0), (20.0, 53.0), (18.0, 53.0), (18.0, 51.0)]:
            ring.AddPoint(lon, lat)
        aoi_poly = ogr.Geometry(ogr.wkbPolygon)
        aoi_poly.AddGeometry(ring)
        pipe._get_aoi_geom_4326 = lambda: aoi_poly

        # 18 synthetic overlapping strips spanning lon 17.5..20.5
        items = []
        d0 = datetime.date(2025, 6, 1)
        for i in range(18):
            x0 = 17.6 + i * 0.15
            x1 = x0 + 0.65
            item = {
                "path_number": i + 1,
                "title": f"NISAR_T{i+1:03d}",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x0, 50.8], [x1, 50.8], [x1, 53.2], [x0, 53.2], [x0, 50.8]]],
                },
            }
            items.append((d0 + datetime.timedelta(days=i % 4), item))

        t0 = time.time()
        selected = pipe._filter_cycle_tracks(items, min_aoi_cov=95.0)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 2.0)
        self.assertGreater(len(selected), 0)


if __name__ == "__main__":
    unittest.main()
