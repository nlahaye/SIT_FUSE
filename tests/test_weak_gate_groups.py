"""Weak-supervision gate: scene-level bootstrap fallback with one held-out day, positive floor, validation-only refs,
and the synthetic check reported for cases without evaluation pixels."""
import json

import numpy as np
import pandas as pd

from sit_fuse.evaluation.reference_eval import paired_difference
from sit_fuse.weak import run_weak_assign as R


def _df(n=600, scenes=6, pos_every=3, seed=0):
    rng = np.random.default_rng(seed)
    lab = (np.arange(n) % pos_every == 0).astype(np.uint8)
    return pd.DataFrame(dict(label=lab, group="2019-08-08", key=[f"s{i % scenes}|r" for i in range(n)],
                             a=np.clip(lab * .9 + rng.normal(0, .05, n), 0, 1),
                             b=np.clip(lab * .5 + rng.normal(0, .05, n), 0, 1)))


def test_one_day_falls_back_to_scenes():
    d = _df()
    r0 = paired_difference(d, "a", "b")
    assert r0["n_groups"] == 1 and np.isnan(r0["hi"]) and r0["group_level"] == "group"
    r = paired_difference(d, "a", "b", fallback_group_col="key")
    assert r["group_level"] == "key" and r["n_groups"] == 6 and r["hi"] < 0
    assert r["n_pos"] == 200 and r["n_neg"] == 400


def test_summary_floor_validation_only_and_synthetic(tmp_path):
    out = tmp_path / "w"
    cfg = dict(out_dir=str(out), variants={"E0_majority": dict(kind="majority"), "E1": dict(kind="weak")},
               references={"planet": dict(), "aqs": dict(role="validation_only")}, gate=dict(min_positives=30))
    (out).mkdir()
    (out / "synthetic.json").write_text(json.dumps(dict(passed=True)))
    s = R.stage_summary(cfg)                       # no pixels yet
    assert s["status"] == "no_evaluations" and s["synthetic_passed"] is True
    d = _df()
    rows = []
    for ref, dd in (("planet", d), ("aqs", d), ("rare", d.assign(label=(np.arange(len(d)) == 0).astype(np.uint8)))):
        rows.append(dd.assign(ref=ref, pix=np.arange(len(dd))))
    allpx = pd.concat(rows, ignore_index=True)
    for v, col in (("E0_majority", "b"), ("E1", "a")):
        p = out / v / "evaluation"
        p.mkdir(parents=True, exist_ok=True)
        allpx.assign(p=allpx[col])[["key", "pix", "label", "group", "ref", "p"]].to_parquet(p / "pixels.parquet")
    s = R.stage_summary(cfg)
    c = {x["ref"]: x for x in s["comparisons"]}
    assert c["planet"]["counts"] and not c["aqs"]["counts"] and not c["rare"]["counts"]
    assert s["beats_e0"] and s["n_refs_beaten"] == 1 and s["ci_group_levels"] == ["key"]
