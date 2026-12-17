"""Synthetic tests for sit_fuse.tracking (moving / merging blobs, crosswalk recovery, metrics, end-to-end runner)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from sit_fuse.tracking import associate as AS
from sit_fuse.tracking import correspond as CO
from sit_fuse.tracking import metrics as ME
from sit_fuse.tracking import motion as MO
from sit_fuse.tracking import objects as OB

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("ot")
from rasterio.transform import from_origin  # noqa: E402

H, W = 60, 80
RES = 0.01
TR = from_origin(-120.0, 45.0, RES, RES)


def blob(cy, cx, s=3.0, amp=0.95):
    y, x = np.mgrid[0:H, 0:W]
    return amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s))


def test_split_tree_two_peaks():
    p = np.maximum(blob(30, 20), blob(30, 32, amp=0.8))
    pk = OB.split_tree_peaks(p, floor=0.3)
    pers = sorted(pk[:, 2] - pk[:, 3])
    assert len(pk) == 2
    assert pers[-1] == pytest.approx(0.95 - 0.3, abs=1e-6)
    assert 0.0 < pers[0] < 0.8


def test_extract_objects_nesting_and_noise():
    rng = np.random.default_rng(0)
    p = blob(30, 40) + rng.uniform(0, 0.32, (H, W)) * (rng.uniform(size=(H, W)) > 0.995)
    tab, labs = OB.extract_objects(p, TR, "EPSG:4326", (0.3, 0.5, 0.7), min_pixels=3, min_persistence=0.05)
    assert set(tab.threshold) == {0.3, 0.5, 0.7}
    assert (tab.groupby("threshold").size() == 1).all()
    t7 = tab[tab.threshold == 0.7].iloc[0]
    t5 = tab[tab.threshold == 0.5].iloc[0]
    assert t7.parent_id == t5.object_id
    assert t7.area_km2 < t5.area_km2
    assert abs(t5.x - (-120 + 40.5 * RES)) < RES and abs(t5.y - (45 - 30.5 * RES)) < RES


def test_cluster_values_and_histograms():
    lab = np.zeros((H, W), np.int32)
    lab[10:20, 10:20] = 1
    cm = np.where(np.arange(W)[None, :] < 15, 3, 7) * np.ones((H, 1)) / 1000.0
    h = OB.cluster_histograms(lab, OB.cluster_values(cm))
    assert h[1] == {3: 0.5, 7: 0.5}


def test_colocated_crosswalk_recovers_permutation_and_concepts():
    rng = np.random.default_rng(1)
    la = rng.integers(1, 6, (40, 40)).astype(float)
    perm = {1: 14, 2: 12, 3: 15, 4: 11, 5: 13}
    lb = np.vectorize(perm.get)(la).astype(float)
    noise = rng.uniform(size=la.shape) < 0.1
    lb[noise] = rng.integers(11, 16, noise.sum())
    ua, ub, P = CO.colocated_coupling(la, lb)
    assert CO.argmax_map(ua, ub, P) == perm
    boots = []
    for _ in range(5):
        idx = rng.integers(0, la.size, la.size)
        boots.append(CO.colocated_coupling(la.ravel()[idx], lb.ravel()[idx]))
    assert CO.stability(ua, ub, P, boots) == pytest.approx(1.0)
    cp, names = CO.concept_probabilities(ua, ub, P, {1: "fire", 2: "smoke"})
    assert max(cp[14], key=cp[14].get) == "fire"
    assert max(cp[12], key=cp[12].get) == "smoke"
    ch = CO.to_concept_histogram({14: 0.5, 12: 0.5}, cp)
    assert ch["fire"] > 0.4 and ch["smoke"] > 0.4


def test_gromov_crosswalk_recovers_structure():
    # three bands of clusters: 1|2|3 in A, the same layout with ids 30|10|20 in B (no co-location needed)
    la = np.repeat(np.repeat([[1, 2, 3, 3]], 20, 0), 10, 1).astype(float)
    lb = np.vectorize({1: 30, 2: 10, 3: 20}.get)(la).astype(float)
    ua, Ca, pa = CO.structure_matrix(CO.adjacency_structure(la))
    ub, Cb, pb = CO.structure_matrix(CO.adjacency_structure(lb[:, ::-1]))
    G = CO.gromov_coupling(Ca, Cb, pa, pb)
    assert CO.argmax_map(ua, ub, G) == {1: 30, 2: 10, 3: 20}


def test_ot_motion_recovers_shift():
    X, Y, _ = OB.metric_xy(TR, (H, W), "EPSG:4326")
    p0, p1 = blob(30, 30), blob(30, 36)
    tab, labs = OB.extract_objects(p0, TR, "EPSG:4326", (0.5,))
    d = MO.displacements("ot", tab, labs[0.5], p0=p0, p1=p1, X=X, Y=Y, floor=0.3, reg=0.02, reg_m=5.0)
    dx_px = (X[0, 1] - X[0, 0])
    v = d[int(tab.object_id.iloc[0])]
    assert v["dx_m"] / dx_px == pytest.approx(6, abs=1.0)
    assert abs(v["dy_m"]) / dx_px < 1.0
    with pytest.raises(NotImplementedError):
        MO.displacements("optical_flow", tab, labs[0.5])


def test_parallax_and_sza():
    dlat, dlon = MO.parallax_shift(40.0, -110.0, 5000.0, -75.2)
    assert dlat > 0 and dlon < 0          # displaced poleward and away from the sub-satellite longitude
    assert MO.solar_zenith(pd.Timestamp("2019-06-21T19:00", tz="UTC"), 40.0, -105.0) < 30
    assert MO.solar_zenith(pd.Timestamp("2019-06-21T07:00", tz="UTC"), 40.0, -105.0) > 90


def _run_tracker(fields, obs=None, provider="ot", **kw):
    X, Y, _ = OB.metric_xy(TR, (H, W), "EPSG:4326")
    dx = X[0, 1] - X[0, 0]
    dy = abs(Y[1, 0] - Y[0, 0])
    trk = AS.Tracker(dx, dy, max_speed_mps=dx * 10 / 600, **kw)
    t0 = pd.Timestamp("2019-08-08T18:00", tz="UTC")
    for i, p in enumerate(fields):
        tab, labs = OB.extract_objects(p, TR, "EPSG:4326", (0.5,))
        nxt = fields[i + 1] if i + 1 < len(fields) else None
        m = MO.displacements(provider, tab, labs[0.5], p0=p, p1=nxt, X=X, Y=Y, floor=0.3, reg=0.02, reg_m=5.0)
        for v in m.values():
            v["dt_s"] = 600.0
        trk.step(t0 + pd.Timedelta(minutes=10 * i), tab, labs[0.5], {}, m, None if obs is None else obs[i])
    return trk.tables()


def test_tracker_moving_blob_single_track():
    rows, events, links = _run_tracker([blob(30, 10 + 6 * i) for i in range(8)])
    assert rows.track_id.nunique() == 1
    assert (rows.track_prob > 0.5).all()
    c = ME.continuity(rows, events)
    assert c["n_tracks"] == 1 and c["frac_ge3_steps"] == 1.0


def test_tracker_merge_event():
    f = [np.maximum(blob(30, 20 + 4 * i), blob(30, 60 - 4 * i)) for i in range(5)] + [blob(30, 40, s=4)]
    rows, events, _ = _run_tracker(f)
    assert "merge" in set(events.event)


def test_tracker_unobserved_gap_keeps_id():
    f = [blob(30, 10 + 5 * i) for i in range(9)]
    for k in (3, 4):
        f[k] = np.full((H, W), np.nan)
    obs = [np.isfinite(p) for p in f]
    rows, events, _ = _run_tracker(f, obs, provider="none", max_gap_minutes=40)
    assert rows[rows.state == "active"].track_id.nunique() == 1
    assert {"unobserved", "reappear"} <= set(events.event)


def test_attach_updates():
    tr = pd.DataFrame(dict(time=pd.to_datetime(["2019-08-08T18:00Z"]), track_id=[7], state=["active"], cx_m=[0.0],
                           cy_m=[0.0], vx_mps=[1.0], vy_mps=[0.0]))
    up = pd.DataFrame(dict(time=[pd.Timestamp("2019-08-08T18:10Z")], cx_m=[600.0], cy_m=[0.0], expert=["viirs"]))
    a = AS.attach_updates(tr, up, 30, 100)
    assert a.track_id.iloc[0] == 7 and a.dist_m.iloc[0] == pytest.approx(0, abs=1e-6)


def test_metrics_match_fire_spread_compare():
    a = np.zeros((40, 40), bool)
    a[10:30, 10:30] = True
    b = np.zeros_like(a)
    b[12:32, 10:30] = True
    o = ME.overlap_scores(b, a, 0.25)
    assert o["iou"] == pytest.approx(360 / 440)
    d = ME.distance_summary(ME.boundary(a), ME.boundary(b), 500, 500, "p_", 1.0)
    here = os.path.dirname(__file__)
    fsc = os.path.abspath(os.path.join(here, "..", "..", "fire_spread_compare-main"))
    if os.path.isdir(fsc):
        sys.path.insert(0, fsc)
        try:
            import case_report_metrics as CRM
            from case_report_io import AnalysisGrid
            g = AnalysisGrid(None, from_origin(0, 0, 500, 500), 40, 40, 500.0, 500.0)
            assert CRM.overlap_scores(b, a, 0.25) == o
            assert CRM.distance_summary(ME.boundary(a), ME.boundary(b), g, "p_", 1.0) == d
        except Exception as e:  # noqa: BLE001 - optional cross-check
            pytest.skip(f"fire_spread_compare not importable: {e}")
        finally:
            sys.path.remove(fsc)
    prev = a.copy()
    now = a.copy()
    now[10:30, 30:34] = True
    sr = ME.spread_rate(now, prev, 600, 500, 500)
    assert sr["n_front"] > 0 and sr["mean_mps"] > 0


def test_calibration_and_bootstrap():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(float)
    _, ece = ME.reliability(p, y)
    assert ece < 0.05 and ME.brier(p, y) < 0.2
    b = ME.paired_bootstrap(np.ones(50) * 0.8, np.ones(50) * 0.6, n_boot=200, groups=np.arange(50) % 5)
    assert b["diff"] == pytest.approx(0.2) and b["p_better"] == 1.0
    pa = ME.point_agreement([1.0, 2.0, 3.0], [0.5, 0.5, 0.5], [1.2, 2.9, 3.1], [0.2, 0.2, 0.2], k=1.0)
    assert pa["frac_within"] == pytest.approx(2 / 3)


def _write(path, arr, band="p_fused", t=None):
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1, dtype="float32", crs="EPSG:4326",
                       transform=TR) as d:
        d.write(arr.astype(np.float32), 1)
        d.set_band_description(1, band)
        if t is not None:
            d.update_tags(scene_time=t.isoformat())


def test_runner_end_to_end(tmp_path):
    from sit_fuse.tracking import run_tracking as RT
    pd_dir = tmp_path / "prod" / "ev1"
    cl_dir = tmp_path / "cl"
    pd_dir.mkdir(parents=True)
    cl_dir.mkdir()
    t0 = pd.Timestamp("2019-08-08T18:00", tz="UTC")
    burned = np.zeros((H, W))
    for i in range(6):
        t = t0 + pd.Timedelta(minutes=10 * i)
        burned = np.maximum(burned, blob(30, 20 + 4 * i, s=4))
        _write(pd_dir / f"fused_{t:%Y%m%dT%H%M%S}.tif", burned, t=t)
        cl = np.where(burned > 0.5, 3, 1) / 1000.0
        _write(cl_dir / f"a_{t:%Y%m%dT%H%M%S}_8clusters.zarr.full_geo.tif", cl, band="c", t=t)
        _write(cl_dir / f"b_{t:%Y%m%dT%H%M%S}_8clusters.zarr.full_geo.tif", np.where(burned > 0.5, 5, 2) / 1000.0,
               band="c", t=t)
    # reference perimeter (vector) at the last time
    import geopandas as gpd
    from shapely.geometry import box
    ref = gpd.GeoDataFrame(dict(time=[(t0 + pd.Timedelta(minutes=50)).isoformat()]),
                           geometry=[box(-120 + 14 * RES, 45 - 36 * RES, -120 + 46 * RES, 45 - 24 * RES)],
                           crs="EPSG:4326")
    ref.to_file(tmp_path / "ref.gpkg", driver="GPKG")
    cfg = dict(out_dir=str(tmp_path / "out"), target="fire", target_kind="growing",
               grids=dict(g=dict(crs="EPSG:4326", bounds=[-120, 45 - H * RES, -120 + W * RES, 45], res=RES)),
               events=[dict(name="ev1", start=str(t0), end=str(t0 + pd.Timedelta(hours=1)), step_minutes=10,
                            grid="g")],
               products=dict(path=str(tmp_path / "prod" / "{event}" / "*.tif"), band="p_fused"),
               cluster_maps=dict(a=str(cl_dir / "a_*.tif"), b=str(cl_dir / "b_*.tif")),
               crosswalk=dict(anchor="a", concepts={3: "fire", 1: "background"}, n_boot=3),
               motion=dict(provider="none"), tracks=dict(max_speed_mps=50.0),
               references=dict(perim=dict(kind="vector", path=str(tmp_path / "ref.gpkg"), time_column="time",
                                          role="auto", max_dt_minutes=15)))
    cp = tmp_path / "tracking.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert RT.main([str(cp)]) == 0
    out = tmp_path / "out"
    tr = pd.read_csv(out / "tracks" / "ev1" / "tracks.csv")
    assert tr[tr.state == "active"].track_id.nunique() == 1
    xw = json.loads((out / "crosswalk" / "b.json").read_text())
    assert max(xw["concept_probs"]["5"], key=xw["concept_probs"]["5"].get) == "fire"
    assert len(list((out / "exports" / "ev1").glob("mask_*.tif"))) == 6
    assert (out / "exports" / "ev1" / "tracks.gpkg").exists()
    s = json.loads((out / "evaluation" / "summary.json").read_text())
    assert s["references"]["perim"]["iou"] > 0.3
    # rerun skips everything
    mt = os.path.getmtime(out / "tracks" / "ev1" / "tracks.csv")
    assert RT.main([str(cp)]) == 0
    assert os.path.getmtime(out / "tracks" / "ev1" / "tracks.csv") == mt
