"""Point observations vs probability rasters: labels, sampling, monotonic skill."""
import numpy as np
import pandas as pd

from sit_fuse.evaluation.point_obs import label_points, monotonic_skill, point_skill_table, sample_rasters
from sit_fuse.matchups.footprint import NEG, POS, UNKNOWN

RULE = dict(pos=[[["aod_500", ">=", 0.4], ["ae_440_870", ">=", 1.4]], [["aod_500", ">=", 0.4], ["fmf_500", ">=", 0.7]]],
            neg=[["aod_500", "<", 0.15]])


def test_label_points_or_of_and():
    d = pd.DataFrame(dict(aod_500=[0.9, 0.9, 0.9, 0.05, 0.25, np.nan], ae_440_870=[1.6, 0.5, 0.5, 1.0, 1.6, 1.6],
                          fmf_500=[np.nan, 0.9, 0.3, 0.2, 0.9, 0.9]))
    assert label_points(d, RULE).tolist() == [POS, POS, UNKNOWN, NEG, UNKNOWN, UNKNOWN]


def _tif(path, a, t, west=-120.0, north=48.0, res=0.01):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(west, north, res, res), nodata=-1) as d:
        d.write(a.astype("float32"), 1)
    return dict(path=str(path), time=t)


def test_sample_rasters_nearest_time_radius(tmp_path):
    a = np.full((50, 50), 0.1)
    a[20, 20] = 0.9
    b = np.full((50, 50), 0.3)
    prods = pd.DataFrame([_tif(tmp_path / "a.tif", a, "2019-08-07T20:00Z"), _tif(tmp_path / "b.tif", b,
                                                                                "2019-08-07T20:40Z")])
    pts = pd.DataFrame(dict(time=["2019-08-07T20:10Z", "2019-08-07T20:35Z", "2019-08-07T23:00Z", "2019-08-07T20:05Z"],
                            lat=[47.7995, 47.7995, 47.7995, 47.0], lon=[-119.785, -119.785, -119.785, -119.0]))
    s = sample_rasters(prods, pts, max_dt_min=30, radius_m=3000, agg="max")
    assert np.isclose(s.p[0], 0.9) and s.n_px[0] > 1              # a.tif, max within 3 km includes the hot pixel
    assert np.isclose(s.p[1], 0.3) and np.isclose(s.dt_min[1], 5)  # b.tif is nearer in time
    assert np.isnan(s.p[2]) and np.isnan(s.p[3])                  # out of time / out of extent
    c = sample_rasters(prods, pts.iloc[:1], max_dt_min=30, agg="center")
    assert np.isclose(c.p[0], 0.1) or np.isclose(c.p[0], 0.9)


def test_monotonic_skill_and_table():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2, 400)
    p = np.clip(x / 2 + rng.normal(0, 0.05, 400), 0, 1)
    g = np.repeat(np.arange(20), 20)
    s, tb = monotonic_skill(p, x, g, n_boot=50)
    assert s["spearman"] > 0.9 and s["monotone"] and s["spearman_lo"] > 0.8 and tb.n.sum() == 400
    s2, _ = monotonic_skill(1 - p, x, g, n_boot=0)
    assert s2["spearman"] < -0.9 and not s2["monotone"] and s2["violations"] > 0
    d = pd.DataFrame(dict(p=p, aod_500=x, group=g, site=np.where(g < 10, "a", "b"),
                          label=np.where(x > 1, POS, np.where(x < 0.15, NEG, UNKNOWN))))
    t, bins = point_skill_table(d, by=["site"], n_boot=0)
    assert set(t.site) == {"a", "b"} and (t.spearman > 0.8).all() and "bin_brier" in t and len(bins) == 12
