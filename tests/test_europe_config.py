import json
import sys
import unittest
from pathlib import Path

import numpy as np
from osgeo import ogr, osr
from pyproj import Geod, Transformer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.europe_config import (
    COUNTRY_ORBITS,
    DEFAULT_DOYS,
    compute_pixel_area_ha_per_row,
    get_country_orbits,
    get_regional_doys,
    is_overseas_territory_4326,
)


class TestEuropeConfig(unittest.TestCase):
    def test_country_orbits_synced_with_json(self):
        json_path = REPO_ROOT / "auxiliary_files" / "country_optimal_greedy_orbits_clean.json"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        expected_countries = set(data.keys())
        self.assertTrue(expected_countries.issubset(set(COUNTRY_ORBITS.keys())))
        for country, entry in data.items():
            expected_orbits = [int(o) for o in entry.get("orbits", [])]
            self.assertEqual(
                COUNTRY_ORBITS[country],
                expected_orbits,
                f"Orbit mismatch for {country}",
            )
            self.assertEqual(get_country_orbits(country.lower()), expected_orbits)

    def test_regional_doys(self):
        pt_doys = get_regional_doys("PT")
        fi_doys = get_regional_doys("FI")
        unk_doys = get_regional_doys("XX")
        self.assertEqual(pt_doys[0], 45)
        self.assertEqual(fi_doys[0], 105)
        self.assertEqual(unk_doys, DEFAULT_DOYS)

    @staticmethod
    def _pt_geom(lon: float, lat: float) -> ogr.Geometry:
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint(lon, lat)
        return pt

    def test_overseas_filter_includes_pt_fr_es_no(self):
        # Azores & Madeira -> overseas True; mainland PT -> False
        self.assertTrue(is_overseas_territory_4326(self._pt_geom(-25.5, 37.8), "PT"))
        self.assertTrue(is_overseas_territory_4326(self._pt_geom(-17.0, 32.7), "PT"))
        self.assertFalse(is_overseas_territory_4326(self._pt_geom(-8.0, 39.5), "PT"))

        # French Guiana -> True; Metropolitan France -> False
        self.assertTrue(is_overseas_territory_4326(self._pt_geom(-53.0, 4.0), "FR"))
        self.assertFalse(is_overseas_territory_4326(self._pt_geom(2.0, 46.5), "FR"))

        # Canary Islands -> True; Mainland Spain -> False
        self.assertTrue(is_overseas_territory_4326(self._pt_geom(-15.5, 28.0), "ES"))
        self.assertFalse(is_overseas_territory_4326(self._pt_geom(-3.5, 40.4), "ES"))

        # Svalbard -> True; Mainland Norway -> False
        self.assertTrue(is_overseas_territory_4326(self._pt_geom(15.5, 78.2), "NO"))
        self.assertFalse(is_overseas_territory_4326(self._pt_geom(10.0, 62.0), "NO"))

    def test_pixel_area_ha_per_row_ellipsoidal_3857_and_3035(self):
        geod = Geod(ellps="WGS84")
        t_to_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
        t_from_4326 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

        srs_3857 = osr.SpatialReference()
        srs_3857.ImportFromEPSG(3857)
        wkt_3857 = srs_3857.ExportToWkt()

        for lat_deg in (35.0, 52.0, 65.0):
            x0, y0 = t_from_4326.transform(5.0, lat_deg)
            gt = (x0, 10.0, 0.0, y0 + 5.0, 0.0, -10.0)
            row_ha = compute_pixel_area_ha_per_row(gt, 1, wkt_3857)

            lon_ll, lat_ll = t_to_4326.transform(x0, y0 - 5.0)
            lon_lr, lat_lr = t_to_4326.transform(x0 + 10.0, y0 - 5.0)
            lon_ur, lat_ur = t_to_4326.transform(x0 + 10.0, y0 + 5.0)
            lon_ul, lat_ul = t_to_4326.transform(x0, y0 + 5.0)
            area_m2, _ = geod.polygon_area_perimeter(
                [lon_ll, lon_lr, lon_ur, lon_ul],
                [lat_ll, lat_lr, lat_ur, lat_ul],
            )
            exact_ha = abs(area_m2) / 10000.0
            rel_err = abs(float(row_ha[0]) - exact_ha) / exact_ha
            self.assertLess(rel_err, 1e-4, f"Ellipsoidal area mismatch at {lat_deg}N")

        srs_3035 = osr.SpatialReference()
        srs_3035.ImportFromEPSG(3035)
        row_ha_3035 = compute_pixel_area_ha_per_row((4000000.0, 10.0, 0.0, 3000000.0, 0.0, -10.0), 5, srs_3035.ExportToWkt())
        np.testing.assert_allclose(row_ha_3035, np.full(5, 0.01), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
