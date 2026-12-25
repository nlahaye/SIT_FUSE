"""Inland-water masking of the OC readers (reader_kwargs water_polygons / water_buffer_m)."""
import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("regionmask")
pytest.importorskip("pyhdf")
from shapely.geometry import box  # noqa: E402

from sit_fuse import utils  # noqa: E402


@pytest.fixture
def lake(tmp_path):
    p = tmp_path / "lake.geojson"
    gpd.GeoDataFrame(geometry=[box(-122.9, 38.9, -122.6, 39.1)], crs="EPSG:4326").to_file(p, driver="GeoJSON")
    lon, lat = np.meshgrid(np.arange(-123.195, -122.3, 0.01), np.arange(39.295, 38.7, -0.01))
    return str(p), lat, lon


def test_water_polygons_keep_only_the_lake(lake):
    p, lat, lon = lake
    inside = (lon > -122.9) & (lon < -122.6) & (lat > 38.9) & (lat < 39.1)
    drop = np.asarray(utils._oc_ocean_mask(lat, lon, {"water_polygons": p}))
    assert (drop == ~inside).all()
    # takes precedence over the ocean mask, which would remove the lake
    assert (np.asarray(utils._oc_ocean_mask(lat, lon, {"water_polygons": [p], "mask_oceans": True})) == drop).all()
    shrunk = np.asarray(utils._oc_ocean_mask(lat, lon, {"water_polygons": p, "water_buffer_m": -2000}))
    assert 0 < (~shrunk).sum() < (~drop).sum() and not (~shrunk & drop).any()


def test_oc_readers_load_lat_lon_for_water_polygons(lake, monkeypatch):
    """Without mask_oceans or a box, the readers must still build lat / lon for the polygons."""
    class Stop(Exception):
        pass

    def window(filename, kwrg, kwargs, need_latlon):
        raise Stop(need_latlon)

    monkeypatch.setattr(utils, "_oc_window", window)
    for kwargs, want in (({"water_polygons": lake[0]}, True), ({}, False)):
        with pytest.raises(Stop) as e:
            utils._oc_read_bands("x.nc", ["v"], ["x.nc"], {}, kwargs)
        assert e.value.args[0] is want
