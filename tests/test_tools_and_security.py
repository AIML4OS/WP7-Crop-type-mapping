import importlib.util
import json
import re
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import geopandas as gpd
from osgeo import gdal, osr
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_tool(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(TOOLS_DIR / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestToolsAndSecurity(unittest.TestCase):
    def test_sample_prep_uses_equal_area_3035_at_52N(self):
        prep_mod = _load_tool("prep_samples", "2_prepare_classification_samples.py")

        # 100m x 100m = 1.00 ha square in EPSG:3035 at ~52N, reprojected to EPSG:3857 (where distorted area is ~2.64 ha!)
        sq_3035 = box(4000000.0, 3200000.0, 4000100.0, 3200100.0)
        gdf_3857 = gpd.GeoDataFrame(
            {"crop": ["wheat"] * 2},
            geometry=[sq_3035, box(4000200.0, 3200000.0, 4000400.0, 3200200.0)],  # 1.0 ha and 4.0 ha
            crs="EPSG:3035",
        ).to_crs(epsg=3857)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_gpkg = tmp_dir / "parcels_3857.gpkg"
            out_dir = tmp_dir / "out"
            gdf_3857.to_file(str(in_gpkg), driver="GPKG", engine="pyogrio")

            # Filter min_area_ha=1.5 -> must REJECT the 1.0 ha parcel (only keep the 4.0 ha parcel!)
            prep_mod.prepare_samples(
                country="XX",
                input_vector_path=str(in_gpkg),
                crop_col="crop",
                output_dir=str(out_dir),
                min_area_ha=1.5,
                min_samples_per_class=1,
                negative_buffer_m=10.0,
                target_crs="EPSG:3857",
            )
            pts = gpd.read_file(str(out_dir / "samples.shp"), engine="pyogrio")
            self.assertEqual(len(pts), 1, "1.0 ha parcel distorted in EPSG:3857 must be filtered out at min_area_ha=1.5!")

    def test_overview_tool_auto_resampling_selects_nearest_vs_average(self):
        ov_mod = _load_tool("build_ov", "3_build_raster_overviews.py")
        drv = gdal.GetDriverByName("GTiff")
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cls_p = tmp_dir / "NL_classified_masked_mlpxgb_presto_lpis.tif"
            s2_p = tmp_dir / "NL_orbit_37_S2_timeseries.tif"
            for fp, nb, dt in ((cls_p, 1, gdal.GDT_Int32), (s2_p, 18, gdal.GDT_UInt16)):
                ds = drv.Create(str(fp), 8, 8, nb, dt)
                ds.SetProjection(srs.ExportToWkt())
                ds.FlushCache()
                ds = None

            self.assertEqual(ov_mod.resolve_resampling_for_tif(cls_p, "auto"), "NEAREST")
            self.assertEqual(ov_mod.resolve_resampling_for_tif(s2_p, "auto"), "AVERAGE")

    def _assert_no_raw_credentials(self, text: str, source_label: str, is_json: bool = False):
        """Assert that config JSON and log excerpts contain only placeholders/redactions, not raw secrets."""
        if is_json:
            data = json.loads(text)

            def _walk_json(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        kl = str(k).lower()
                        if any(tok in kl for tok in ("password", "secret", "token", "username")):
                            if isinstance(v, str):
                                self.assertTrue(
                                    v == "" or v.startswith(("YOUR_", "<REDACTED>")),
                                    f"Raw credential value in JSON key {k!r} of {source_label}: {v!r}",
                                )
                        _walk_json(v)
                elif isinstance(obj, list):
                    for item in obj:
                        _walk_json(item)

            _walk_json(data)

        for match in re.finditer(r"Authenticating with NASA Earthdata as user:\s*(\S+)", text):
            self.assertIn(
                match.group(1),
                {"YOUR_EARTHDATA_USERNAME", "<REDACTED>"},
                f"Unredacted Earthdata username in {source_label}: {match.group(1)!r}",
            )

        self.assertIsNone(
            re.search(r"https?://[^:@/\s]+:[^@/\s]+@", text),
            f"Basic-auth URL credential found in {source_label}",
        )
        self.assertIsNone(
            re.search(
                r"(?i)(earthdata_password|client_secret|password)\s*[:=]\s*[\"']?(?!YOUR_|<REDACTED>|None|null|\*+)[^\s\"']{6,}",
                text,
            ),
            f"Raw password/secret assignment found in {source_label}",
        )

    def test_live_config_permissions_and_docs_credentials_scrubbed(self):
        cred_files = [
            REPO_ROOT / "1_Sentinel-1_preprocessor" / "config_s1.json",
            REPO_ROOT / "1a_Sentinel-2_preprocessor" / "config_s2.json",
            REPO_ROOT / "1b_NISAR_preprocessor" / "config_nisar.json",
            REPO_ROOT / "auxiliary_files" / "urs_cookies.txt",
        ]
        for cf in cred_files:
            if cf.exists():
                mode = stat.S_IMODE(cf.stat().st_mode)
                self.assertEqual(mode, 0o600, f"Insecure mode {oct(mode)} on {cf}")

        for p in (
            REPO_ROOT / "docs" / "1b_NISAR_toolbox" / "config.json",
            REPO_ROOT / "docs" / "1b_NISAR_toolbox" / "nisar_pipeline_execution.log",
        ):
            if p.exists():
                txt = p.read_text(errors="ignore")
                self._assert_no_raw_credentials(txt, str(p), is_json=(p.suffix == ".json"))

        zip_path = REPO_ROOT / "docs" / "1b_NISAR_toolbox-20261102T123430Z-1-001.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zf:
                for m in zf.namelist():
                    if m.endswith((".json", ".log", ".txt", ".md", ".bat")):
                        txt = zf.read(m).decode("utf-8", errors="ignore")
                        self._assert_no_raw_credentials(
                            txt,
                            f"{zip_path.name}:{m}",
                            is_json=m.endswith(".json"),
                        )


if __name__ == "__main__":
    unittest.main()
