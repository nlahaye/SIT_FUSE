"""Synthetic end-to-end checks: QC, matchups, evaluation, instrument-expert fusion runner, stage gates, lineage."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import ndimage as ndi

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from sit_fuse.evaluation import evaluate  # noqa: E402
from sit_fuse.fusion import run_expert_fusion as RF  # noqa: E402
from sit_fuse.matchups import (NEG, POS, UNKNOWN, ReferenceSpec, aggregate_to_footprint,  # noqa: E402
                               apply_negative_rule, check_reference_semantics)
from sit_fuse.qc import QCLedger, run_channel_qc, run_geolocation_qc, run_polarization_qc  # noqa: E402
from sit_fuse.qc import registration as R  # noqa: E402
from sit_fuse.staging import gates as G  # noqa: E402
from sit_fuse.staging import lineage as L  # noqa: E402
from sit_fuse.uq_experiments import rank_limitations, registration_sensitivity  # noqa: E402


def _scene(seed=0, n=192):
    rng = np.random.default_rng(seed)
    return ndi.gaussian_filter(rng.normal(size=(n, n)), 3) * 10 + 50


def test_channel_qc_flags_striping_shift_and_censoring():
    rng = np.random.default_rng(0)
    base = _scene()
    cube = np.stack([base + rng.normal(0, .1, base.shape) for _ in range(6)])
    cube[2] += (np.arange(base.shape[0]) % 10 == 0)[:, None] * 1.0
    cube[4] = np.nan_to_num(R.shift_image(cube[4], 1.5, 0), nan=50)
    cube[5][:10] = 1e9
    ch = [dict(name=f"b{i}", wavelength_nm=400 + 50 * i, saturation=1e8, n_detectors=10) for i in range(6)]
    ch[5]["saturation_is_signal"] = True
    out = run_channel_qc(cube, ch, {"absorption_windows_nm": [[590, 610]]})
    st = dict(zip(out["channels"].name, out["channels"].status))
    assert st["b2"] == "bad" and st["b4"] == "bad"
    assert st["b5"] == "censored_signal" and st["b4"] == "bad"
    assert st["b0"] == "good" and st["b1"] == "good"
    assert out["scene"]["status"] == "restricted"


def test_geolocation_and_polarization_qc():
    base = _scene(1)
    img = np.nan_to_num(R.shift_image(base, 2.0, -1.0), nan=50)
    g = run_geolocation_qc(img, base, 30.0, footprint_m=500)
    t = g["metrics"]
    assert abs(t["translation_dy_px"] - 2.0) < 0.3 and abs(t["translation_dx_px"] + 1.0) < 0.3
    assert g["status"] == "accepted"
    g2 = run_geolocation_qc(img, base, 30.0, footprint_m=30, rules={"apply_correction": False})
    assert g2["status"] != "accepted"
    I = np.ones((40, 40))
    Q = np.full_like(I, .3)
    U = np.full_like(I, .3)
    Q[:5] = 2
    pq = run_polarization_qc({"470": dict(I=I, Q=Q, U=U), "660": dict(I=I, Q=Q * 0 + .1, U=U * 0)})
    assert pq["scene"]["drop_polarization"] == ["470"]


def test_reference_semantics_and_aggregation():
    refs = {"hand": dict(target="smoke", negative_rule="explicit", max_dt_minutes=10, derived_from=[]),
            "firms": dict(target="fire", kind="points", negative_rule="inside_coverage", max_dt_minutes=30),
            }
    probs = check_reference_semantics(refs)
    assert any("firms" in p for p in probs) and not any(p.startswith("hand") for p in probs)
    lab = np.zeros((4, 4), np.uint8)
    lab[:2, :2] = POS
    spec = ReferenceSpec.from_dict("x", dict(target="fire", negative_rule="none"))
    t = apply_negative_rule(lab, spec)
    assert (t[2:, 2:] == UNKNOWN).all()
    agg, pf, vf = aggregate_to_footprint(lab, 2)
    assert agg[0, 0] == POS and agg[1, 1] == NEG
    m = evaluate(np.r_[.9, .1, .5], np.r_[POS, NEG, UNKNOWN], n_boot=0)
    assert m["n_known"] == 2 and m["n_unknown"] == 1


def _write_tif(path, bands, names, tr, t):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    H, W = bands[0].shape
    with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=len(bands), dtype="float32",
                       crs="EPSG:4326", transform=tr, nodata=np.nan) as d:
        for i, (b, n) in enumerate(zip(bands, names), 1):
            d.write(b.astype(np.float32), i)
            d.set_band_description(i, n)
        d.update_tags(scene_time=str(t))


def test_fusion_runner_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    H = W = 40
    tr = from_origin(-120.0, 40.0, 0.01, 0.01)
    times = pd.date_range("2019-08-06T18:00Z", periods=6, freq="10min").tolist() + \
        pd.date_range("2019-08-07T18:00Z", periods=6, freq="10min").tolist() + \
        pd.date_range("2019-08-08T18:00Z", periods=6, freq="10min").tolist()
    for k, t in enumerate(times):
        truth = ndi.gaussian_filter(rng.normal(size=(H, W)), 4) > 0.05
        lab = np.where(truth, POS, NEG).astype(np.float32)
        lab[:3] = UNKNOWN
        _write_tif(str(tmp_path / "ref" / f"hand_{t:%Y%m%dT%H%M%S}.tif"), [lab], ["label"], tr, t)
        z = np.where(truth, 1.5, -1.5)
        good = np.zeros((H, W), bool)
        good[:, : W // 2] = True        # expert A good on the west half, B everywhere moderate
        pa = 1 / (1 + np.exp(-(np.where(good, z, 0) + rng.normal(0, .7, (H, W)))))
        pb = 1 / (1 + np.exp(-(0.6 * z + rng.normal(0, 1.2, (H, W)))))
        for name, p in (("A", pa), ("B", pb)):
            _write_tif(str(tmp_path / "prod" / name / f"{name}_{t:%Y%m%dT%H%M%S}.tif"),
                       [p, np.clip(p - .1, 0, 1), np.clip(p + .1, 0, 1)],
                       ["p_1", "ensemble_p1_q05", "ensemble_p1_q95"], tr, t)
    cfg = dict(out_dir=str(tmp_path / "fusion"), target="smoke",
               grids={"g1": dict(crs="EPSG:4326", bounds=[-120.0, 39.6, -119.6, 40.0], res=0.01)},
               events=[dict(name=f"e{d}", start=f"2019-08-0{d}T18:00", end=f"2019-08-0{d}T18:50", step_minutes=10)
                       for d in (6, 7, 8)],
               experts={"A": dict(path=str(tmp_path / "prod/A/*.tif"), lens_group="spatial", dependence_group="A",
                                  max_age_minutes=5),
                        "B": dict(path=str(tmp_path / "prod/B/*.tif"), lens_group="temporal", dependence_group="B",
                                  max_age_minutes=5)},
               references={"hand": dict(path=str(tmp_path / "ref/*.tif"), target="smoke", negative_rule="explicit",
                                        max_dt_minutes=2, derived_from=[])},
               fit=dict(fit_reference="hand", models=["gated_log_pool", "gated_mixture"], n_splits=3,
                        group_by="event"),
               evaluate=dict(n_boot=100))
    cp = tmp_path / "fusion.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    assert RF.main([str(cp), "--stage", "all"]) == 0
    ev = pd.read_csv(tmp_path / "fusion/evaluation/g1/fusion_evaluation.csv")
    fused = ev[ev.method == "gated_log_pool"].logloss.iloc[0]
    singles = ev[ev.family == "single"].logloss.min()
    assert fused < singles
    av = json.loads((tmp_path / "fusion/evaluation/g1/added_value.json").read_text())
    assert av["hand"]["vs_best_single"]["passed"]
    tifs = list((tmp_path / "fusion/products/g1/gated_log_pool").rglob("*.tif"))
    assert len(tifs) == len(times)
    with rasterio.open(tifs[0]) as s:
        assert "gate_w_A" in s.descriptions
    # rerun is a no-op (skips completed outputs)
    assert RF.main([str(cp), "--stage", "all"]) == 0

    gates = dict(vars=dict(root=str(tmp_path / "fusion")), report_dir="${root}/gates",
                 gates={"wp6_fusion": dict(checks=[
                     dict(type="files_exist", paths=["${root}/evaluation/g1/fusion_evaluation.csv"]),
                     dict(type="json_all", path="${root}/evaluation/added_value_summary.json",
                          pattern="*.vs_best_single.passed", equals=True)]),
                     "wp7": dict(requires=["wp6_fusion"], checks=[dict(type="json_value",
                                 path="${root}/evaluation/added_value_summary.json", key="g1.hand.independent",
                                 equals=True)]),
                     "bad": dict(checks=[dict(type="csv_rows", path="${root}/nope.csv")])})
    gp = tmp_path / "gates.yaml"
    gp.write_text(yaml.safe_dump(gates))
    assert G.main([str(gp), "--gate", "wp6_fusion"]) == 0
    assert G.main([str(gp), "--gate", "wp7"]) == 0
    assert G.main([str(gp), "--gate", "bad"]) == 2
    assert not (tmp_path / "fusion/gates/bad.passed").exists()
    m = L.build_manifest(str(tmp_path / "fusion"), ["products/**/*.tif"], [str(cp)], str(tmp_path / "fusion/gates"))
    assert m["n_files"] == 2 * len(times)       # two fusion models
    assert any("bad" in p for p in L.verify(m))


def test_registration_sensitivity_and_ranking():
    rng = np.random.default_rng(0)
    scenes = []
    for i in range(4):
        truth = ndi.gaussian_filter(rng.normal(size=(64, 64)), 2) > 0
        p = np.where(truth, .9, .1)
        scenes.append(dict(p=p, label=np.where(truth, POS, NEG), residual_px=2.0))
    curve, eff = registration_sensitivity(scenes, (0, 1, 2, 4))
    assert curve.value.is_monotonic_increasing and eff["effect"] > 0
    t = rank_limitations([eff, dict(source="timing", effect=eff["effect"] / 10)])
    assert t.source.iloc[0] == "registration" and t.dominant.iloc[0]


def test_qc_ledger_roundtrip(tmp_path):
    led = QCLedger()
    led.add("s1", "eMAS", "channel", "restricted", "b3 striping", [3])
    led.add("s1", "eMAS", "geolocation", "accepted", usable_scale_m=60)
    led.add("s2", "eMAS", "geolocation", "rejected", "residual")
    p = led.save(str(tmp_path / "ledger.csv"))
    led2 = QCLedger.load_or_new(p)
    s = led2.scenes().set_index("scene_id")
    assert s.loc["s1", "status"] == "restricted" and s.loc["s2", "status"] == "rejected"
    assert led2.allowed("s1", "eval", 100) and not led2.allowed("s1", "eval", 30)
    assert not led2.allowed("s1", "train") and not led2.allowed("s2", "eval")
