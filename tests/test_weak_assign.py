"""Weak-supervision context assignment: reduction, footprint ops, synthetic recovery, LSR, self-training, CLI."""
import json
import os

import numpy as np
import pytest

from sit_fuse.matchups.footprint import NEG, POS
from sit_fuse.weak import WeakContextAssigner, count_assignment, dawid_skene, footprint_index, footprint_matrix
from sit_fuse.weak.assign import Observation, hard_assignment


def test_reduces_to_count_assignment():
    from sit_fuse.weak.run_weak_assign import collapse_pixels
    rng = np.random.default_rng(0)
    k = rng.integers(0, 5, 5000)
    lab = np.where(rng.random(5000) < np.array([.9, .1, .5, .02, .7])[k], POS, NEG).astype(np.uint8)
    th0, _ = count_assignment(k, lab, 5)
    M, y, w = collapse_pixels(k, lab, 5)
    a = WeakContextAssigner(5, {"r": {"preset": "perfect"}}, theta_prior=(1e-6, 1e-6), fit_error=False)
    a.fit([Observation("r", M, y, w=w)])
    assert np.nanmax(np.abs(a.theta - th0)) < 3e-3
    t = a.table()
    sure, unc = hard_assignment(t)
    assert set(sure) == {0, 4} and not unc


def test_dawid_skene_runs():
    rng = np.random.default_rng(1)
    z = rng.random(400) < 0.3
    Y = np.stack([np.where(rng.random(400) < .9, z, ~z) for _ in range(3)], 1).astype(float)
    out = dawid_skene(Y)
    post = out[0] if isinstance(out, tuple) else out["posterior"] if isinstance(out, dict) else out
    assert np.corrcoef(np.asarray(post).ravel()[:400], z)[0, 1] > 0.8


def test_footprint_rows_normalised():
    from rasterio.transform import from_origin
    ft, ct = from_origin(0, 600, 10, 10), from_origin(0, 600, 100, 100)
    r, c = footprint_index(ft, (60, 60), "EPSG:32611", ct, (6, 6), "EPSG:32611")
    A, ids = footprint_matrix(r, c, (6, 6), np.ones((60, 60), bool))
    assert len(ids) == 36
    assert np.allclose(np.asarray(A.sum(1)).ravel(), 1)


def test_synthetic_recovery():
    from sit_fuse.weak.synthetic import recovery_test
    res = recovery_test(n_scenes=2)
    assert res["passed"], res


def test_lsr_numpy_matches_torch():
    torch = pytest.importorskip("torch")
    from sit_fuse.weak.lsr import lsr_loss, lsr_loss_numpy
    rng = np.random.default_rng(2)
    p = rng.random(200)
    cell = rng.integers(0, 10, 200)
    lo, hi = np.full(10, .1), np.full(10, .4)
    a = lsr_loss_numpy(p, cell, lo, hi)
    b = float(lsr_loss(torch.tensor(p), torch.tensor(cell), torch.tensor(lo), torch.tensor(hi)))
    assert abs(a - b) < 1e-5


def test_persistent_pseudo_labels():
    from sit_fuse.weak.self_train import persistent_pseudo_labels
    P = np.zeros((4, 20, 20))
    P[:, 5:8, 5:8] = .95
    P[1, 15, 15] = .99  # one-frame flash: not persistent
    lab = persistent_pseudo_labels(P, min_frames=3, min_object_px=4)
    assert (lab[5:8, 5:8] == POS).all() and lab[15, 15] != POS and (lab == NEG).any()


def _write(path, arr, tr, crs="EPSG:32611", nodata=None):
    import rasterio
    arr = np.atleast_3d(arr).transpose(2, 0, 1) if arr.ndim == 2 else arr
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=tr, nodata=nodata) as d:
        d.write(arr)


def test_cli_end_to_end(tmp_path):
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from sit_fuse.weak import run_weak_assign as R
    from sit_fuse.weak.synthetic import make_scene
    cm, tc, fr = (tmp_path / d for d in ("clusters", "teacher", "fine"))
    for d in (cm, tc, fr):
        d.mkdir()
    days = ["20190806", "20190807", "20190808", "20190812"]
    for i, day in enumerate(days):
        s = make_scene(seed=i)
        H, W = s["clusters"].shape
        tr = from_origin(500000, 4000000, 30, 30)
        _write(str(cm / f"MASTER_{day}_1851.tif"), s["clusters"].astype(np.int32) + 1, tr)
        truth = s["truth"].astype(np.uint8)
        _write(str(fr / f"MASTER_{day}_1851.fire.tif"), truth, tr)
        f = 20
        frac = truth[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f).mean((1, 3))
        det = (frac > 0.01).astype(np.float32)
        _write(str(tc / f"FDC_{day}_1850.tif"), np.stack([det, frac.astype(np.float32)]),
               from_origin(500000, 4000000, 600, 600))
    cfg = dict(out_dir=str(tmp_path / "out"), target="fire", cluster_maps={"m": str(cm / "*.tif")},
               cluster_nodata=[0], splits=dict(test_days=["2019-08-12"]),
               references=dict(fdc=dict(glob=str(tc / "*.tif"), role="teacher", max_dt_minutes=10,
                                        fraction_band=2, error_model=dict(preset="abi_fdc")),
                               fine=dict(glob=str(fr / "*.tif"), role="independent", max_dt_minutes=10)),
               variants=dict(E0_majority=dict(kind="majority", teachers=["fdc"]),
                             E0_resampled=dict(kind="resampled", teachers=["fdc"]),
                             E2=dict(kind="weak", teachers=["fdc"], fit_error=True)),
               uncertainty=dict(n_boot=3), evaluation=dict(independent=["fine"], n_boot=20, min_regime_n=10),
               gate=dict(synthetic=dict(n_scenes=2)))
    p = tmp_path / "weak.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg))
    assert R.main([str(p), "--stage", "all"]) == 0
    out = json.load(open(tmp_path / "out" / "weak_summary.json"))
    assert out["status"] == "ok" and out["best_weak"] == "E2"
    assert os.path.exists(tmp_path / "out" / "E2" / "labels" / "m" / "MASTER_20190812_1851.tif")
    # resumable: a second run skips everything
    assert R.main([str(p), "--stage", "apply", "--variant", "E2"]) == 0
    st = json.load(open(tmp_path / "out" / "E2" / "apply" / "shard_0_of_1.json"))
    assert st["skipped"] == 4 and st["written"] == 0
