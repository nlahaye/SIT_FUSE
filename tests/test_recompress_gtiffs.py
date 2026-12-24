import os

import numpy as np
import pytest

gdal = pytest.importorskip("osgeo.gdal")


def _write(path, arr, opts=()):
    ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32, options=list(opts))
    ds.SetGeoTransform((-120.0, 0.001, 0, 40.0, 0, -0.001))
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(-9999.0)
    b.WriteArray(arr)
    ds = None


def test_recompress_in_place_lossless_and_resumable(tmp_path):
    from sit_fuse.postprocessing import recompress_gtiffs as RG
    arr = np.repeat(np.arange(300, dtype=np.float32)[:, None] // 10, 400, axis=1)
    arr[5:9, 5:9] = np.nan
    p = str(tmp_path / "a.tif")
    _write(p, arr)
    before = os.path.getsize(p)
    assert RG.recompress(p, apply=False, min_age_min=0)["status"] == "would_recompress"
    r = RG.recompress(p, apply=True, min_age_min=0)
    assert r["status"] == "recompressed" and os.path.getsize(p) < before
    ds = gdal.Open(p)
    assert np.array_equal(ds.ReadAsArray(), arr, equal_nan=True)
    assert ds.GetGeoTransform() == (-120.0, 0.001, 0, 40.0, 0, -0.001)
    assert ds.GetRasterBand(1).GetNoDataValue() == -9999.0
    ds = None
    assert RG.recompress(p, apply=True, min_age_min=0)["status"].startswith("skip_compressed")
    assert not os.path.exists(p + ".recompress.tmp")


def test_recent_files_are_skipped_and_plan_written(tmp_path):
    import yaml
    from sit_fuse.postprocessing import recompress_gtiffs as RG
    p = str(tmp_path / "b.tif")
    _write(p, np.zeros((20, 20), np.float32))
    assert RG.recompress(p, apply=True, min_age_min=30)["status"] == "skip_recent"
    plan = tmp_path / "plan.yaml"
    RG.main([str(tmp_path), "--write-plan", str(plan), "--n-shards", "3", "--exclude", "*/keep/*"])
    y = yaml.safe_load(plan.read_text())
    assert y["jobs"][0]["grid"] == {"shard": "range(3)"} and "--exclude '*/keep/*'" in y["jobs"][0]["cmd"]


def test_gtiff_options_default_and_none():
    from sit_fuse.inference.gtiff_options import gtiff_options
    o = gtiff_options()
    assert "COMPRESS=DEFLATE" in o and "PREDICTOR=3" in o and "TILED=YES" in o
    assert gtiff_options("NONE") == ["BIGTIFF=IF_SAFER"] and "PREDICTOR=2" in gtiff_options("ZSTD", floating=False)


def test_emas_master_reader_destripe_matches_qc():
    pytest.importorskip("zarr")
    pytest.importorskip("pyhdf")
    from sit_fuse.qc import destripe_lines
    from sit_fuse.utils import _destripe_emas_master
    rng = np.random.default_rng(0)
    cube = rng.normal(300, 0.5, (30, 200, 120)).astype(np.float32) + rng.normal(0, 3, 200)[None, :, None]
    cube[27, :3] = -999999
    out = _destripe_emas_master(cube.copy(), [28])
    ok = cube[27] > -999999
    ref, _ = destripe_lines(cube[27], ok)
    assert np.allclose(out[27][ok], ref[ok], atol=1e-3) and (out[27][~ok] == -999999).all()
    assert np.array_equal(out[0], cube[0])
