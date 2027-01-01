import datetime
import errno
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
from osgeo import gdal, ogr, osr

REPO_ROOT = Path(__file__).resolve().parent.parent
NISAR_MOD_DIR = REPO_ROOT / "1b_NISAR_preprocessor" / "modules"
for p in (str(REPO_ROOT), str(NISAR_MOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nisar_asf_search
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

    def test_nisar_pass_direction_handles_dhdh_a_descending(self):
        desc_name = (
            "NISAR_L2_PR_GCOV_034_080_D_062_2005_DHDH_A_"
            "20261029T180743_20261029T180817_P05036_N_F_J_001"
        )
        asc_name = (
            "NISAR_L2_PR_GCOV_034_070_A_032_2005_DHDH_A_"
            "20261029T011137_20261029T011213_P05036_N_F_J_001"
        )
        self.assertEqual(nisar_asf_search._parse_nisar_pass_direction(desc_name), "DESCENDING")
        self.assertEqual(nisar_asf_search._parse_nisar_pass_direction(asc_name), "ASCENDING")

    def test_nisar_date_scoped_local_search_uses_kml_and_excludes_qa_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "NISAR"
            poland_kml = (
                '<kml xmlns:ns0="http://www.google.com/kml/ext/2.2">'
                "<Document><GroundOverlay><ns0:LatLonQuad>"
                "<coordinates>15.4,50.5 21.0,50.5 21.0,53.9 15.4,53.9</coordinates>"
                "</ns0:LatLonQuad></GroundOverlay></Document></kml>"
            )
            spain_kml = (
                '<kml xmlns:ns0="http://www.google.com/kml/ext/2.2">'
                "<Document><GroundOverlay><ns0:LatLonQuad>"
                "<coordinates>-5.0,39.0 -1.0,39.0 -1.0,42.0 -5.0,42.0</coordinates>"
                "</ns0:LatLonQuad></GroundOverlay></Document></kml>"
            )

            # Operational V1 granule over Poland (dummy non-HDF5 bytes prove KML is used without opening .h5)
            v1_title = (
                "NISAR_L2_PR_GCOV_034_080_D_062_2005_DHDH_A_"
                "20261029T180743_20261029T180817_P05036_N_F_J_001"
            )
            v1_dir = repo / "L-SAR" / "NISAR_L2_GCOV_V1" / "2026" / "10" / "29" / v1_title
            v1_dir.mkdir(parents=True)
            (v1_dir / f"{v1_title}.h5").write_bytes(b"dummy")
            (v1_dir / f"{v1_title}_QA_STATS.h5").write_bytes(b"qa")
            (v1_dir / f"{v1_title}_LATLON.kml").write_text(poland_kml, encoding="utf-8")

            # Provisional lower-priority duplicate of same (cycle=034, track=080, frame=062)
            prov_title = (
                "NISAR_L2_PR_GCOV_034_080_D_062_2005_DHDH_A_"
                "20261029T180743_20261029T180817_P05023_N_F_J_001"
            )
            prov_dir = repo / "L-SAR" / "NISAR_L2_GCOV_PROVISIONAL_V1" / "2026" / "10" / "29" / prov_title
            prov_dir.mkdir(parents=True)
            (prov_dir / f"{prov_title}.h5").write_bytes(b"dummy_prov")
            (prov_dir / f"{prov_title}_LATLON.kml").write_text(poland_kml, encoding="utf-8")

            # Single-pol NASV granule (must be excluded)
            nasv_title = (
                "NISAR_L2_PR_GCOV_034_080_D_052_0005_NASV_A_"
                "20261029T180153_20261029T180229_P05023_N_F_J_001"
            )
            nasv_dir = repo / "L-SAR" / "NISAR_L2_GCOV_PROVISIONAL_V1" / "2026" / "10" / "29" / nasv_title
            nasv_dir.mkdir(parents=True)
            (nasv_dir / f"{nasv_title}.h5").write_bytes(b"nasv")
            (nasv_dir / f"{nasv_title}_LATLON.kml").write_text(poland_kml, encoding="utf-8")

            # Non-GCOV collection (must be ignored)
            rslc_title = (
                "NISAR_L1_PR_RSLC_034_080_D_062_2005_DHDH_A_"
                "20261029T180743_20261029T180817_P05036_N_F_J_001"
            )
            rslc_dir = repo / "L-SAR" / "NISAR_L1_RSLC_V1" / "2026" / "10" / "29" / rslc_title
            rslc_dir.mkdir(parents=True)
            (rslc_dir / f"{rslc_title}.h5").write_bytes(b"rslc")

            # Descending granule outside Poland AOI (Spain)
            es_title = (
                "NISAR_L2_PR_GCOV_034_099_D_050_2005_DHDH_A_"
                "20261029T181000_20261029T181030_P05036_N_F_J_001"
            )
            es_dir = repo / "L-SAR" / "NISAR_L2_GCOV_V1" / "2026" / "10" / "29" / es_title
            es_dir.mkdir(parents=True)
            (es_dir / f"{es_title}.h5").write_bytes(b"spain")
            (es_dir / f"{es_title}_LATLON.kml").write_text(spain_kml, encoding="utf-8")

            pl_wkt = "POLYGON((18.0 51.0, 20.5 51.0, 20.5 53.0, 18.0 53.0, 18.0 51.0))"
            with mock.patch.object(nisar_asf_search.h5py, "File", side_effect=AssertionError("h5py should not be opened")):
                hits = nisar_asf_search.FindNisarASF.search_local_h5(
                    repo,
                    datetime.date(2026, 10, 28),
                    datetime.date(2026, 10, 30),
                    product_type="GCOV",
                    aoi_wkt=pl_wkt,
                    flight_direction="DESCENDING",
                )

            self.assertEqual(len(hits), 1)
            hit = hits[0]
            self.assertEqual(hit["title"], v1_title)
            self.assertEqual(hit["local_h5"], v1_dir / f"{v1_title}.h5")
            self.assertEqual(hit["flight_direction"], "DESCENDING")
            self.assertEqual(hit["path_number"], 80)
            self.assertEqual(hit["geometry"]["type"], "Polygon")
            self.assertNotIn("_QA_STATS", hit["local_h5"].name)

    def test_nisar_hybrid_auto_enriches_asf_with_eodata_and_retains_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "NISAR"
            oct_title = (
                "NISAR_L2_PR_GCOV_034_080_D_062_2005_DHDH_A_"
                "20261029T180743_20261029T180817_P05036_N_F_J_001"
            )
            oct_dir = repo / "L-SAR" / "NISAR_L2_GCOV_V1" / "2026" / "10" / "29" / oct_title
            oct_dir.mkdir(parents=True)
            oct_h5 = oct_dir / f"{oct_title}.h5"
            oct_h5.write_bytes(b"oct_data")

            # Provisional granule P05023 for July 1 (must NOT be used to downgrade an operational P05036 ASF hit)
            jul_prov_title = (
                "NISAR_L2_PR_GCOV_024_080_D_062_2005_DHDH_A_"
                "20260701T180743_20260701T180817_P05023_N_F_J_001"
            )
            jul_oper_title = (
                "NISAR_L2_PR_GCOV_024_080_D_062_2005_DHDH_A_"
                "20260701T180743_20260701T180817_P05036_N_F_J_001"
            )
            jul_dir = repo / "L-SAR" / "NISAR_L2_GCOV_PROVISIONAL_V1" / "2026" / "07" / "01" / jul_prov_title
            jul_dir.mkdir(parents=True)
            jul_h5 = jul_dir / f"{jul_prov_title}.h5"
            jul_h5.write_bytes(b"jul_prov")

            aug_title = (
                "NISAR_L2_PR_GCOV_028_080_D_062_2005_DHDH_A_"
                "20260815T180743_20260815T180817_P05036_N_F_J_001"
            )

            class _FakeRes:
                def __init__(self, scene_name, start_time, url):
                    self.properties = {
                        "sceneName": scene_name,
                        "startTime": start_time,
                        "stopTime": start_time,
                        "url": url,
                        "bytes": 1024,
                        "flightDirection": "DESCENDING",
                        "pathNumber": 80,
                    }
                    self.geometry = {
                        "type": "Polygon",
                        "coordinates": [[[18.0, 51.0], [20.0, 51.0], [20.0, 53.0], [18.0, 53.0], [18.0, 51.0]]],
                    }

            fake_results = [
                _FakeRes(oct_title, "2026-10-29T18:07:43Z", f"https://datapool.asf.alaska.edu/{oct_title}.h5"),
                _FakeRes(aug_title, "2026-08-15T18:07:43Z", f"https://datapool.asf.alaska.edu/{aug_title}.h5"),
                _FakeRes(jul_oper_title, "2026-07-01T18:07:43Z", f"https://datapool.asf.alaska.edu/{jul_oper_title}.h5"),
                _FakeRes(jul_prov_title, "2026-07-01T18:07:43Z", f"https://datapool.asf.alaska.edu/{jul_prov_title}.h5"),
            ]

            finder = nisar_asf_search.FindNisarASF()
            with mock.patch.object(nisar_asf_search.asf, "geo_search", return_value=fake_results):
                products = finder.search_products(
                    geometry_wkt="POLYGON((18.0 51.0, 20.0 51.0, 20.0 53.0, 18.0 53.0, 18.0 51.0))",
                    start_date=datetime.date(2026, 7, 1),
                    end_date=datetime.date(2026, 10, 31),
                    product_type="GCOV",
                    flight_direction="DESCENDING",
                    local_dir=repo,
                    source="auto",
                )

            self.assertEqual(len(products), 4)
            by_title = {p["title"]: p for p in products}
            self.assertEqual(by_title[oct_title]["local_h5"], oct_h5)
            self.assertTrue(by_title[oct_title]["url"].startswith("https://"))
            self.assertIsNone(by_title[aug_title]["local_h5"])
            self.assertTrue(by_title[aug_title]["url"].startswith("https://"))
            # Must NOT downgrade P05036 to PROVISIONAL P05023
            self.assertIsNone(by_title[jul_oper_title]["local_h5"])
            # Exact PROVISIONAL P05023 match succeeds
            self.assertEqual(by_title[jul_prov_title]["local_h5"], jul_h5)

    def test_nisar_extractor_falls_back_to_asf_when_local_h5_raises_eio(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            local_dummy = tmp_dir / "local_corrupt.h5"
            local_dummy.write_bytes(b"unreadable_s3fs")

            remote_src = tmp_dir / "remote_valid.h5"
            with h5py.File(remote_src, "w") as f:
                g = f.create_group("science/LSAR/GCOV/grids/frequencyA")
                g.attrs["epsg_code"] = 32634
                g.create_dataset("xCoordinates", data=np.linspace(500000.0, 500200.0, 20))
                g.create_dataset("yCoordinates", data=np.linspace(5800200.0, 5800000.0, 20))
                g.create_dataset("HHHH", data=np.full((20, 20), 0.30, dtype=np.float32))
                g.create_dataset("HVHV", data=np.full((20, 20), 0.08, dtype=np.float32))

            work_temp = tmp_dir / "work"
            title = (
                "NISAR_L2_PR_GCOV_034_080_D_062_2005_DHDH_A_"
                "20261029T180743_20261029T180817_P05036_N_F_J_001"
            )
            extractor = nisar_extract_gcov.DownloadAndExtractGCOV(
                product={
                    "title": title,
                    "local_h5": local_dummy,
                    "url": f"https://datapool.asf.alaska.edu/{title}.h5",
                },
                temp_dir=work_temp,
                border_trim_pixels=0,
                local_read_retries=2,
                local_retry_delay=0.0,
            )

            real_read = extractor._read_h5_grids

            def _flaky_read(path):
                if Path(path) == local_dummy:
                    raise OSError(errno.EIO, "Input/output error")
                return real_read(path)

            def _fake_download(url, dest_path):
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(remote_src, dest_path)
                return dest_path

            with mock.patch.object(extractor, "_read_h5_grids", side_effect=_flaky_read), \
                 mock.patch.object(extractor, "_download_h5", side_effect=_fake_download) as mock_dl:
                out_tifs = extractor.process()

            self.assertEqual(mock_dl.call_count, 1)
            self.assertEqual(
                {p.name for p in out_tifs},
                {"HHHH_gamma0.tif", "HVHV_gamma0.tif", "RVI_L.tif", "ratio_HH_HV.tif"},
            )
            for p in out_tifs:
                self.assertTrue(p.exists())
                ds = gdal.Open(str(p))
                arr = ds.GetRasterBand(1).ReadAsArray()
                ds = None
                self.assertTrue(np.all(np.isfinite(arr)))
                self.assertGreater(float(np.mean(arr)), 0.0)
            # Local archive file must never be unlinked
            self.assertTrue(local_dummy.exists())

    def test_nisar_winter_dormancy_date_boundaries(self):
        self.assertFalse(nisar_asf_search.is_winter_dormancy_date(datetime.date(2025, 11, 30)))
        self.assertTrue(nisar_asf_search.is_winter_dormancy_date(datetime.date(2025, 12, 1)))
        self.assertTrue(nisar_asf_search.is_winter_dormancy_date(datetime.date(2025, 12, 31)))
        self.assertTrue(nisar_asf_search.is_winter_dormancy_date(datetime.date(2026, 1, 15)))
        self.assertTrue(nisar_asf_search.is_winter_dormancy_date(datetime.date(2026, 2, 14)))
        self.assertFalse(nisar_asf_search.is_winter_dormancy_date(datetime.date(2026, 2, 15)))

    def test_nisar_search_excludes_winter_in_local_and_auto_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "NISAR"
            poland_kml = (
                '<kml xmlns:ns0="http://www.google.com/kml/ext/2.2">'
                "<Document><GroundOverlay><ns0:LatLonQuad>"
                "<coordinates>15.4,50.5 21.0,50.5 21.0,53.9 15.4,53.9</coordinates>"
                "</ns0:LatLonQuad></GroundOverlay></Document></kml>"
            )
            dates = [
                (datetime.date(2025, 11, 30), "030"),
                (datetime.date(2025, 12, 5), "031"),
                (datetime.date(2026, 1, 15), "034"),
                (datetime.date(2026, 2, 14), "036"),
                (datetime.date(2026, 2, 15), "037"),
            ]
            titles = []
            fake_results = []

            class _FakeRes:
                def __init__(self, scene_name, start_time, url):
                    self.properties = {
                        "sceneName": scene_name,
                        "startTime": start_time,
                        "stopTime": start_time,
                        "url": url,
                        "bytes": 1024,
                        "flightDirection": "DESCENDING",
                        "pathNumber": 80,
                    }
                    self.geometry = {
                        "type": "Polygon",
                        "coordinates": [[[18.0, 51.0], [20.0, 51.0], [20.0, 53.0], [18.0, 53.0], [18.0, 51.0]]],
                    }

            for d_obj, cyc in dates:
                ds = d_obj.strftime("%Y%m%d")
                t_name = f"NISAR_L2_PR_GCOV_{cyc}_080_D_062_2005_DHDH_A_{ds}T180743_{ds}T180817_P05036_N_F_J_001"
                titles.append(t_name)
                g_dir = (
                    repo / "L-SAR" / "NISAR_L2_GCOV_V1"
                    / f"{d_obj.year:04d}" / f"{d_obj.month:02d}" / f"{d_obj.day:02d}" / t_name
                )
                g_dir.mkdir(parents=True)
                (g_dir / f"{t_name}.h5").write_bytes(b"dummy")
                (g_dir / f"{t_name}_LATLON.kml").write_text(poland_kml, encoding="utf-8")
                fake_results.append(
                    _FakeRes(t_name, f"{d_obj.isoformat()}T18:07:43Z", f"https://datapool.asf.alaska.edu/{t_name}.h5")
                )

            pl_wkt = "POLYGON((18.0 51.0, 20.5 51.0, 20.5 53.0, 18.0 53.0, 18.0 51.0))"
            expected_kept = {titles[0], titles[4]}

            hits_no_winter = nisar_asf_search.FindNisarASF.search_local_h5(
                repo, datetime.date(2025, 11, 1), datetime.date(2026, 3, 1),
                product_type="GCOV", aoi_wkt=pl_wkt, flight_direction="DESCENDING", exclude_winter=True,
            )
            self.assertEqual({h["title"] for h in hits_no_winter}, expected_kept)

            hits_all = nisar_asf_search.FindNisarASF.search_local_h5(
                repo, datetime.date(2025, 11, 1), datetime.date(2026, 3, 1),
                product_type="GCOV", aoi_wkt=pl_wkt, flight_direction="DESCENDING", exclude_winter=False,
            )
            self.assertEqual(len(hits_all), 5)

            finder = nisar_asf_search.FindNisarASF()
            with mock.patch.object(nisar_asf_search.asf, "geo_search", return_value=fake_results):
                auto_no_winter = finder.search_products(
                    geometry_wkt=pl_wkt,
                    start_date=datetime.date(2025, 11, 1),
                    end_date=datetime.date(2026, 3, 1),
                    product_type="GCOV",
                    flight_direction="DESCENDING",
                    local_dir=repo,
                    source="auto",
                    exclude_winter=True,
                )
            self.assertEqual({p["title"] for p in auto_no_winter}, expected_kept)
            self.assertTrue(all(p.get("local_h5") is not None for p in auto_no_winter))

    def test_nisar_stack_timeseries_excludes_winter_mosaics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mosaic_base = tmp_dir / "mosaics"
            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            proj = srs.ExportToWkt()
            gt = (500000.0, 10.0, 0.0, 6800080.0, 0.0, -10.0)

            for d_str in ("20251120", "20251205", "20260115", "20260214", "20260215"):
                d_dir = mosaic_base / d_str
                d_dir.mkdir(parents=True)
                for fname, val in (
                    ("HHHH_gamma0.tif", 0.25),
                    ("HVHV_gamma0.tif", 0.06),
                    ("RVI_L.tif", 0.77),
                    ("ratio_HH_HV.tif", 4.16),
                ):
                    ds = drv.Create(str(d_dir / fname), 8, 8, 1, gdal.GDT_Float32)
                    ds.SetGeoTransform(gt)
                    ds.SetProjection(proj)
                    ds.GetRasterBand(1).SetNoDataValue(0.0)
                    ds.GetRasterBand(1).WriteArray(np.full((8, 8), val, dtype=np.float32))
                    ds.FlushCache()
                    ds = None

            out_excl = tmp_dir / "stack_no_winter.tif"
            nisar_mosaic_stack.stack_nisar_timeseries(
                mosaic_base_dir=mosaic_base,
                output_stack_tif=out_excl,
                build_overviews=False,
                exclude_winter=True,
            )
            ds_excl = gdal.Open(str(out_excl))
            self.assertEqual(ds_excl.RasterCount, 8)
            descs = [ds_excl.GetRasterBand(i).GetDescription() for i in range(1, ds_excl.RasterCount + 1)]
            ds_excl = None
            self.assertTrue(any("20Nov2025" in d for d in descs))
            self.assertTrue(any("15Feb2026" in d for d in descs))
            for forbidden in ("Dec2025", "Jan2026", "14Feb2026"):
                self.assertFalse(any(forbidden in d for d in descs))

            out_all = tmp_dir / "stack_all.tif"
            nisar_mosaic_stack.stack_nisar_timeseries(
                mosaic_base_dir=mosaic_base,
                output_stack_tif=out_all,
                build_overviews=False,
                exclude_winter=False,
            )
            ds_all = gdal.Open(str(out_all))
            self.assertEqual(ds_all.RasterCount, 20)
            ds_all = None

    def test_nisar_cycle_threshold_rejects_partial_wedge_and_keeps_complete(self):
        pipe = nisar_pipeline.CalculateTrackNISAR.__new__(nisar_pipeline.CalculateTrackNISAR)
        pipe.track_dir = Path("PL/orbit_29")
        pipe.configuration = {"grouping_mode": "cycle", "cycle_days": 12}
        pipe.requested_start_date = None
        pipe.requested_end_date = None

        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in [(18.0, 51.0), (20.0, 51.0), (20.0, 53.0), (18.0, 53.0), (18.0, 51.0)]:
            ring.AddPoint(lon, lat)
        aoi_poly = ogr.Geometry(ogr.wkbPolygon)
        aoi_poly.AddGeometry(ring)
        pipe.target_grid = {"geom_4326": aoi_poly, "wkt_4326": aoi_poly.ExportToWkt()}

        def _make_granule(cyc, track, date_str, x0, x1):
            ds = date_str.replace("-", "")
            return {
                "title": f"NISAR_L2_PR_GCOV_{cyc:03d}_{track:03d}_D_062_2005_DHDH_A_{ds}T180000_{ds}T180030_P05036_N_F_J_001",
                "start_time": f"{date_str}T18:00:00Z",
                "path_number": track,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x0, 50.8], [x1, 50.8], [x1, 53.2], [x0, 53.2], [x0, 50.8]]],
                },
            }

        # 4 tracks cover 100.0% of [18.0, 20.0]; dropping narrow interior track 51 leaves ~95.5% (~4.5% wedge)
        t_left = _make_granule(24, 152, "2026-07-06", 17.90, 19.01)
        t_mid = _make_granule(24, 51, "2026-06-29", 18.90, 19.12)
        t_right = _make_granule(24, 123, "2026-07-04", 19.02, 20.10)
        t_extra = _make_granule(24, 80, "2026-07-01", 17.90, 18.50)

        grouped_partial = pipe._group_images([t_left, t_right, t_extra])
        self.assertEqual(grouped_partial, {})

        grouped_full = pipe._group_images([t_left, t_mid, t_right, t_extra])
        self.assertEqual(list(grouped_full.keys()), ["20260629"])
        self.assertGreaterEqual(grouped_full["20260629"]["coverage_pct"], 99.9)

    def test_nisar_cycle_boundary_padding_keeps_overlapping_and_drops_outside(self):
        pipe = nisar_pipeline.CalculateTrackNISAR.__new__(nisar_pipeline.CalculateTrackNISAR)
        pipe.track_dir = Path("PL/orbit_29")
        pipe.configuration = {"grouping_mode": "cycle", "cycle_days": 12, "min_aoi_coverage_pct": 98.5}
        pipe.requested_start_date = datetime.date(2026, 7, 1)
        pipe.requested_end_date = datetime.date(2026, 10, 31)

        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in [(18.0, 51.0), (20.0, 51.0), (20.0, 53.0), (18.0, 53.0), (18.0, 51.0)]:
            ring.AddPoint(lon, lat)
        aoi_poly = ogr.Geometry(ogr.wkbPolygon)
        aoi_poly.AddGeometry(ring)
        pipe.target_grid = {"geom_4326": aoi_poly, "wkt_4326": aoi_poly.ExportToWkt()}

        def _half_or_full(cyc, track, date_str, x0, x1):
            ds = date_str.replace("-", "")
            return {
                "title": f"NISAR_L2_PR_GCOV_{cyc:03d}_{track:03d}_D_062_2005_DHDH_A_{ds}T180000_{ds}T180030_P05036_N_F_J_001",
                "start_time": f"{date_str}T18:00:00Z",
                "path_number": track,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x0, 50.8], [x1, 50.8], [x1, 53.2], [x0, 53.2], [x0, 50.8]]],
                },
            }

        # Each cycle splits the AOI across 2 tracks so both dates are required for 100.0% coverage
        items = [
            _half_or_full(23, 51, "2026-06-22", 17.8, 19.1),
            _half_or_full(23, 123, "2026-06-24", 18.9, 20.2),
            _half_or_full(24, 51, "2026-06-29", 17.8, 19.1),
            _half_or_full(24, 152, "2026-07-06", 18.9, 20.2),
            _half_or_full(25, 51, "2026-07-11", 17.8, 19.1),
            _half_or_full(25, 152, "2026-07-18", 18.9, 20.2),
            _half_or_full(35, 51, "2026-11-08", 17.8, 19.1),
            _half_or_full(35, 152, "2026-11-14", 18.9, 20.2),
        ]
        grouped = pipe._group_images(items)
        self.assertEqual(set(grouped.keys()), {"20260629", "20260711"})

    def test_nisar_stage3_cleanup_removes_intermediates_after_verified_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            track_dir = Path(tmp) / "PL" / "orbit_29"
            mosaic_base = track_dir / "nisar_cycle_mosaics"
            temp_dir = track_dir / "temp_nisar_extracted"
            leftover = temp_dir / "leftover"
            leftover.mkdir(parents=True)
            (leftover / "tmp.txt").write_text("stale", encoding="utf-8")

            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            proj = srs.ExportToWkt()
            gt = (500000.0, 10.0, 0.0, 6800080.0, 0.0, -10.0)
            for d_str in ("20260629", "20260711"):
                d_dir = mosaic_base / d_str
                d_dir.mkdir(parents=True)
                for fname, val in (
                    ("HHHH_gamma0.tif", 0.25),
                    ("HVHV_gamma0.tif", 0.06),
                    ("RVI_L.tif", 0.77),
                    ("ratio_HH_HV.tif", 4.16),
                ):
                    ds = drv.Create(str(d_dir / fname), 8, 8, 1, gdal.GDT_Float32)
                    ds.SetGeoTransform(gt)
                    ds.SetProjection(proj)
                    ds.GetRasterBand(1).SetNoDataValue(0.0)
                    ds.GetRasterBand(1).WriteArray(np.full((8, 8), val, dtype=np.float32))
                    ds.FlushCache()
                    ds = None

            pipe = nisar_pipeline.CalculateTrackNISAR(
                list_to_download=[],
                target_grid={
                    "extent": (500000.0, 6800000.0, 500080.0, 6800080.0),
                    "size": (8, 8),
                    "gt": gt,
                    "proj": proj,
                    "epsg": 3857,
                },
                track_dir=track_dir,
                country_code="PL",
                configuration={"calibration": "gamma0", "convert_to_db": True},
            )
            stacked = pipe.stage_3_stack_timeseries(cleanup=True)
            self.assertIsNotNone(stacked)
            self.assertTrue(stacked.exists())
            ds = gdal.Open(str(stacked), gdal.GA_ReadOnly)
            self.assertEqual(ds.RasterCount, 8)
            self.assertEqual((ds.RasterXSize, ds.RasterYSize), (8, 8))
            ds = None
            canonical = track_dir / "1_input_stacks" / "PL_orbit_29_NISAR_timeseries.tif"
            self.assertTrue(canonical.is_symlink())
            self.assertFalse(mosaic_base.exists())
            self.assertFalse(temp_dir.exists())

    def test_nisar_stack_cleanup_preserves_mosaics_when_verification_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mosaic_base = tmp_dir / "mosaics"
            d_dir = mosaic_base / "20260629"
            d_dir.mkdir(parents=True)
            drv = gdal.GetDriverByName("GTiff")
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(3857)
            proj = srs.ExportToWkt()
            gt = (500000.0, 10.0, 0.0, 6800080.0, 0.0, -10.0)
            for fname, val in (
                ("HHHH_gamma0.tif", 0.25),
                ("HVHV_gamma0.tif", 0.06),
                ("RVI_L.tif", 0.77),
                ("ratio_HH_HV.tif", 4.16),
            ):
                ds = drv.Create(str(d_dir / fname), 8, 8, 1, gdal.GDT_Float32)
                ds.SetGeoTransform(gt)
                ds.SetProjection(proj)
                ds.GetRasterBand(1).SetNoDataValue(0.0)
                ds.GetRasterBand(1).WriteArray(np.full((8, 8), val, dtype=np.float32))
                ds.FlushCache()
                ds = None

            out_tif = tmp_dir / "stack.tif"
            with mock.patch.object(nisar_mosaic_stack, "_verify_nisar_stack_integrity", return_value=False):
                nisar_mosaic_stack.stack_nisar_timeseries(
                    mosaic_base_dir=mosaic_base,
                    output_stack_tif=out_tif,
                    build_overviews=False,
                    cleanup_mosaics=True,
                )
            self.assertTrue(mosaic_base.exists())


if __name__ == "__main__":
    unittest.main()
