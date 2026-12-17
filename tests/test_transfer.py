"""Transfer of a trained SIT-FUSE expert to another platform: band checks, shift, recalibration, skill card,
production config, and channel-degradation periods."""
import json

import numpy as np
import pytest

from sit_fuse.qc.channel_periods import band_id, restricted_bands, scene_restriction
from sit_fuse.transfer import domain_shift as D
from sit_fuse.transfer import production as PR
from sit_fuse.transfer import recalibrate as R
from sit_fuse.transfer import skill_card as S
from sit_fuse.transfer import spectral as SP

rasterio = pytest.importorskip("rasterio")


def _tif(path, arrs, desc, tags=None, nodata=None):
    from rasterio.transform import from_origin
    a = np.stack(arrs).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0],
                       dtype="float32", crs="EPSG:4326", transform=from_origin(-120, 48, 0.01, 0.01),
                       nodata=nodata) as d:
        d.write(a)
        for i, n in enumerate(desc):
            d.set_band_description(i + 1, n)
        d.update_tags(**(tags or {}))
    return str(path)


def test_spectral_channels_and_equivalence(tmp_path):
    (tmp_path / "m.yaml").write_text("data:\n  number_channels: 16\n  delete_chans: [3, 15]\n")
    ch = SP.channels_from_model_yaml(str(tmp_path / "m.yaml"))
    assert len(ch) == 14 and 3 not in ch
    bands = SP.band_numbers(ch)
    assert bands[0] == 1 and 4 not in bands and 16 not in bands
    eq = SP.band_equivalence("abi_g18", "abi_g17", bands)
    assert set(eq.status) == {"ok"} and (eq.reason == "nominal design only").all()
    assert SP.band_equivalence("abi_g18", "ahi", [1]).status.iloc[0] == "fail"
    assert SP.required_bands_present([1, 2, 16], range(1, 11)) == [16]
    w = np.linspace(0.6, 0.7, 50)
    assert SP.srf_overlap((w, np.ones(50)), (w, np.ones(50))) == pytest.approx(1.0)
    assert SP.srf_overlap((w, np.ones(50)), (w + 1, np.ones(50))) == 0.0


def test_domain_shift_inputs_heads_level(tmp_path):
    rng = np.random.default_rng(0)
    src = [_tif(tmp_path / f"s{i}.tif", [rng.normal(0, 1, (20, 20)), rng.normal(5, 1, (20, 20))], ["a", "b"])
           for i in range(2)]
    tgt = [_tif(tmp_path / "t0.tif", [rng.normal(2, 1, (20, 20)), rng.normal(5, 1, (20, 20))], ["a", "b"])]
    lab_s = np.repeat(np.arange(4), 100).reshape(20, 20).astype(float)
    lab_t = lab_s.copy()
    lab_t[:5] = 9                                                     # a cluster never seen on the source
    hs = [_tif(tmp_path / "hs.tif", [lab_s, np.full((20, 20), 0.8)], ["joint_label", "parent_maxprob"])]
    ht = [_tif(tmp_path / "ht.tif", [lab_t, np.full((20, 20), 0.6)], ["joint_label", "parent_maxprob"])]
    rep = D.shift_report(src, tgt, [0, 1], names=["a", "b"], src_heads=hs, tgt_heads=ht,
                         strata=lambda f: "day" if "t0" in f or "ht" in f else None)
    p = rep["pooled"]
    assert p["max_abs_smd"] > 1.5 and p["heads"]["unseen_frac"] == pytest.approx(0.25)
    assert p["heads"]["d_parent_maxprob"] == pytest.approx(-0.2)
    assert "day" in rep["strata"]
    lvl, why = D.shift_level(rep)
    assert lvl == "high" and why
    assert D.shift_level({"pooled": {"max_abs_smd": 0.1, "max_frac_out": 0.01, "heads": {}}})[0] == "low"
    assert D.js_divergence([1, 0], [1, 0]) == pytest.approx(0) and D.js_divergence([1, 0], [0, 1]) == pytest.approx(1)


def test_recalibrate_fit_apply_raster(tmp_path):
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-z))).astype(float)
    p = 1 / (1 + np.exp(-0.4 * z))                                    # under-confident
    for m in ("platt", "temperature", "isotonic"):
        c = R.fit(p, y, m)
        assert c["method"] == m and c["nll_after"] < c["nll_before"]
        q = R.apply(p, c)
        assert np.all((q >= 0) & (q <= 1))
    assert R.fit(p[:50], y[:50])["method"] == "identity"
    assert R.fit(1 - p, y)["method"] == "identity"                    # negative slope refused
    c = R.fit(p, y, "platt")
    src = _tif(tmp_path / "g.tif", [np.full((4, 4), 0.7), np.full((4, 4), 3.0)], ["p_1", "other"],
               tags={"scene_time": "2019-08-06T20:00:00Z", "variant": "frozen"})
    dst = str(tmp_path / "out" / "g.tif")
    assert R.apply_raster(src, dst, c, extra_tags={"variant": "recal"}) == "ok"
    assert R.apply_raster(src, dst, c) == "exists"
    with rasterio.open(dst) as d:
        a, tags = d.read(), d.tags()
    assert a[0, 0, 0] == pytest.approx(R.apply(np.array([0.7]), c)[0], abs=1e-5) and a[1, 0, 0] == 3.0
    assert tags["scene_time"] == "2019-08-06T20:00:00Z" and tags["variant"] == "recal"
    assert json.loads(tags["recalibration"])["method"] == "platt"


def test_skill_card_decisions(tmp_path):
    good = dict(auroc=0.9, auprc=0.5, base_rate=0.1, brier=0.08, ece=0.03, n_groups=5)
    src = dict(brier=0.07)
    assert S.decide(src, good)["status"] == "transfer_ok"
    assert S.decide(src, good, dict(good, ece=0.01), selected="recal")["status"] == "recalibrate"
    assert S.decide(src, dict(good, auroc=0.6))["status"] == "not_transferable"
    assert S.decide(src, dict(good, auprc=0.12))["status"] == "not_transferable"
    assert S.decide(src, dict(good, n_groups=2))["status"] == "unscored"
    assert S.decide(src, good, missing_bands=[16])["status"] == "not_transferable"
    assert S.decide(src, good, bands=[dict(band=7, status="fail", reason="x")])["status"] == "not_transferable"
    d = S.decide(src, dict(good, ece=0.2, brier=0.2))
    assert d["status"] == "transfer_ok" and any("ece" in r for r in d["reasons"]) and any("Brier" in r for r in
                                                                                         d["reasons"])
    card = dict(name="abi_g17_xfer/smoke", source_platform="GOES-18", target_platform="GOES-17", decision=d,
                source_skill=src, target_skill={"frozen": {"viirs_adp_smoke": good}},
                bands=[dict(band=7, status="ok", reason="")], shift=dict(level="low", reasons=[], max_abs_smd=0.2),
                qc=["goes17_lhp_2019 blocked 12 scenes"], limitations=["G17 LHP hours unobserved"])
    md = S.render_md(card)
    assert "transfer_ok" in md and "| viirs_adp_smoke |" in md and "C07" in md and "LHP" in md
    j, m = S.write_card(card, str(tmp_path))
    assert json.load(open(j))["decision"]["status"] == "transfer_ok" and open(m).read() == md


def test_production_config_and_geo(tmp_path):
    cfg = PR.production_config(str(tmp_path / "run"), "2019-08-01", "2019-08-23", [-125, 30, -105, 50],
                               "/raw/ABI_G17_L1B_16B/archive", "G17",
                               {"smoke": {"uq_config": "u.yaml", "export_config": "e.yaml"}}, every_minutes=30)
    assert cfg["sensors"]["goes"]["every_minutes"] == 30 and cfg["pipelines"]["smoke"]["models"]
    p = str(tmp_path / "production.yaml")
    assert PR.write_production_config(p, cfg) == "ok" and PR.write_production_config(p, cfg) == "exists"
    g = tmp_path / "run" / "smoke" / "geo" / "a"
    g.mkdir(parents=True)
    _tif(g / "x.tif", [np.zeros((2, 2))], ["p_1"])
    _tif(g / "y.tif", [np.zeros((2, 2))], ["other"])
    assert [f.split("/")[-1] for f in PR.geo_rasters(str(tmp_path / "run"), "smoke")] == ["x.tif"]


def test_channel_periods_goes17_lhp():
    lhp = dict(name="goes17_lhp_2019", bands=[f"C{b:02d}" for b in range(8, 17)], start="2019-07-13T00:00Z",
               end="2019-12-01T00:00Z", daily_center_utc="12:40",
               daily_half_width_h={"default": 3.5, "C08": 4, "C13": 1}, action="block")
    pcal = dict(name="pre_pcal", bands=[13], periods=[["2019-07-01", "2019-07-25T17:21Z"]], action="flag")
    assert band_id("C08") == 8 and band_id("B13") == 13 and band_id(7) == 7
    assert restricted_bands("2019-08-06T13:50Z", lhp) == set(range(8, 17)) - {13}
    assert 13 in restricted_bands("2019-08-06T13:00Z", lhp)
    assert restricted_bands("2019-08-06T20:00Z", lhp) == set()
    assert restricted_bands("2019-06-01T12:40Z", lhp) == set()
    assert 8 in restricted_bands("2019-08-06T09:00Z", lhp) and 9 not in restricted_bands("2019-08-06T09:00Z", lhp)
    fire = scene_restriction("2019-08-06T12:40Z", [2, 5, 7, 14, 15], [lhp, pcal])
    assert fire["blocked"] and fire["bands"] == [14, 15]
    assert not scene_restriction("2019-08-06T12:40Z", [1, 2, 3, 7], [lhp])["blocked"]
    f = scene_restriction("2019-07-20T20:00Z", [13], [lhp, pcal])
    assert f["flagged"] and not f["blocked"]
    assert scene_restriction(None, [13], [lhp]) == dict(blocked=False, flagged=False, bands=[], reasons=[])
