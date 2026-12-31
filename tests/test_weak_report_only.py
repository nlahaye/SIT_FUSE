"""Fine-teacher cluster weight cap, and report-only variants / references kept out of the gated numbers."""
import json

import numpy as np
import pandas as pd

from sit_fuse.weak import run_weak_assign as R


def test_cluster_cap_keeps_ratio():
    k = np.repeat([0, 1], [1000, 10])
    lab = np.r_[np.ones(100), np.zeros(900), np.ones(5), np.zeros(5)].astype(np.uint8)
    M, y, w = R.collapse_pixels(k, lab, 2, cluster_cap=50)
    c = M.indices
    assert np.isclose(w[c == 0].sum(), 50) and np.isclose(w[(c == 0) & (y == 1)].sum() / 50, 0.1)
    assert w[c == 1].sum() == 10
    assert R.collapse_pixels(k, lab, 2)[2].sum() == 1010


def test_summary_report_only(tmp_path):
    out = tmp_path / "w"
    cfg = dict(out_dir=str(out), variants={"E0_majority": dict(kind="majority"), "E3": dict(kind="weak"),
                                          "E8": dict(kind="weak", report_only=True)},
               references={"planet": {}, "hand_check": dict(role="report_only")},
               evaluation=dict(independent=["planet"], report_only=["hand_check"]))
    rng = np.random.default_rng(0)
    n = 600
    lab = (np.arange(n) % 3 == 0).astype(np.uint8)
    for refs in (["hand_check"], ["planet", "hand_check"]):
        for v, s in (("E0_majority", .5), ("E3", .7), ("E8", .95)):
            p = out / v / "evaluation"
            p.mkdir(parents=True, exist_ok=True)
            pd.concat([pd.DataFrame(dict(key=[f"s{i % 5}|{r}" for i in range(n)], pix=np.arange(n), label=lab, ref=r,
                                         group="2019-08-08", p=np.clip(lab * s + rng.normal(0, .02, n), 0, 1)))
                       for r in refs], ignore_index=True).to_parquet(p / "pixels.parquet")
        s = R.stage_summary(cfg)
        assert {x["ref"] for x in s["report_only"]} == set(refs) and all(x["hi"] < 0 for x in s["report_only"])
        if len(refs) == 1:
            assert s["status"] == "no_evaluations"
        else:
            assert s["best_weak"] == "E3" and [c["ref"] for c in s["comparisons"]] == ["planet"]
    json.dumps(s, default=str)


def test_report_only_product(tmp_path):
    cfg = dict(out_dir=str(tmp_path), variants={"E0_previous": dict(kind="product"),
                                                "band_ratio": dict(kind="product", report_only=True)})
    assert R.stage_summary(cfg)["e0"] == ["E0_previous"]


def test_product_suffix_match(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from types import SimpleNamespace as NS
    tr = from_origin(500000, 4000000, 20, 20)
    a = np.zeros((20, 20), np.uint8)
    a[5:10, 5:10] = 1
    with rasterio.open(tmp_path / "L1_01_V01_georeferenced_mir_350.tif", "w", driver="GTiff", height=20, width=20,
                       count=1, dtype="uint8", crs="EPSG:26711", transform=tr) as d:
        d.write(a, 1)
    g = R.RGrid(rasterio.crs.CRS.from_epsg(26711), tr, a.shape)
    r = NS(scene="L1_01_V01.tif.clust.data_12clusters.zarr.full_geo")
    v = dict(glob=str(tmp_path / "*_mir_350.tif"), value_map={1: "POS", 0: "NEG"})
    assert R._product_mask(v, r, g) is None
    p = R._product_mask({**v, "strip": "_V[0-9]+_georeferenced.*$"}, r, g)
    assert np.array_equal(p == 1, a == 1)
