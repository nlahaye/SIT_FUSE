import numpy as np
import rasterio
from rasterio.transform import from_origin

from sit_fuse.fusion.product_expert import ProductCalibrator, write_expert_raster


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < x ** 2).astype(float)
    return x, y, rng.integers(0, 8, n)


def test_calibrator_monotone_bounds_roundtrip(tmp_path):
    x, y, g = _data()
    c = ProductCalibrator(n_boot=20).fit(x, y, groups=g)
    p, lo, hi = c.predict(np.linspace(0, 1, 50).reshape(5, 10))
    assert p.shape == (5, 10)
    assert np.all(np.diff(p.ravel()) >= -1e-6)
    assert np.all(lo <= p + 1e-6) and np.all(p <= hi + 1e-6)
    assert abs(float(c.predict(np.array([0.5]))[0][0]) - 0.25) < 0.08
    c.save(tmp_path / "c.pkl")
    p2 = ProductCalibrator.load(tmp_path / "c.pkl").predict(np.array([0.3, np.nan]))[0]
    assert np.isfinite(p2[0]) and np.isnan(p2[1])


def test_calibrator_rejects_degenerate():
    import pytest
    with pytest.raises(ValueError):
        ProductCalibrator().fit(np.arange(100.0), np.zeros(100))


def test_write_expert_raster(tmp_path):
    a = np.full((4, 5), 0.3, np.float32)
    f = str(tmp_path / "e.tif")
    write_expert_raster(f, a, a - 0.1, a + 0.1, from_origin(0, 1, 0.1, 0.1), "EPSG:4326", tags={"inst": "x"},
                        extra_bands={"gate_w": a})
    with rasterio.open(f) as d:
        assert d.descriptions == ("p_1", "ensemble_p1_q05", "ensemble_p1_q95", "gate_w")
        assert d.tags()["inst"] == "x"
