"""The vectorised build_matchup_table gives the same pairs as a direct per-scene / per-item loop."""
import numpy as np
import pandas as pd

from sit_fuse.matchups.footprint import build_matchup_table


def _slow(sc, rf, specs):
    rows = []
    for name, sp in specs.items():
        g = rf[rf.ref_name == name]
        for _, s in sc.iterrows():
            for _, r in g.iterrows():
                dt = (pd.Timestamp(r.time) - pd.Timestamp(s.time)).total_seconds() / 60
                if abs(dt) > sp["max_dt_minutes"]:
                    continue
                if sp["time_rule"] == "ref_after" and dt < 0 or sp["time_rule"] == "ref_before" and dt > 0:
                    continue
                w, e = max(s.west, r.west), min(s.east, r.east)
                so, n = max(s.south, r.south), min(s.north, r.north)
                ov = max(0, e - w) * max(0, n - so) / ((s.east - s.west) * (s.north - s.south))
                if ov > 0:
                    rows.append((s.scene_id, name, r.ref_id, round(dt, 6), round(ov, 6)))
    return sorted(rows)


def test_equivalent_to_loop():
    rng = np.random.default_rng(1)
    t0 = pd.Timestamp("2019-08-06T18:00:00Z")
    def boxes(k):
        w = rng.uniform(-120, -110, k); s = rng.uniform(40, 45, k)
        return w, s, w + rng.uniform(0.1, 3, k), s + rng.uniform(0.1, 3, k)
    w, s, e, n = boxes(40)
    sc = pd.DataFrame(dict(scene_id=[f"s{i}" for i in range(40)], instrument="master",
                           time=[(t0 + pd.Timedelta(minutes=float(m))).isoformat()
                                 for m in rng.uniform(0, 600, 40)], west=w, south=s, east=e, north=n))
    rows = []
    for name in ("a", "b", "c"):
        w, s, e, n = boxes(60)
        for i in range(60):
            rows.append(dict(ref_name=name, ref_id=f"{name}{i}",
                             time=(t0 + pd.Timedelta(minutes=float(rng.uniform(0, 600)))).strftime(
                                 "%Y-%m-%d %H:%M:%S.000+00:00" if i % 2 else "%Y-%m-%dT%H:%M:%SZ"),
                             west=w[i], south=s[i], east=e[i], north=n[i], path=f"{name}{i}.tif"))
    rf = pd.DataFrame(rows)
    specs = dict(a=dict(target="fire", max_dt_minutes=30, negative_rule="none", time_rule="symmetric"),
                 b=dict(target="fire", max_dt_minutes=60, negative_rule="none", time_rule="ref_after"),
                 c=dict(target="smoke", max_dt_minutes=45, negative_rule="none", time_rule="ref_before",
                        derived_from=["master"]))
    t = build_matchup_table(sc, rf, specs)
    got = sorted(zip(t.scene_id, t.ref_name, t.ref_id, t.dt_minutes.round(6), t.overlap_frac.round(6)))
    assert got == _slow(sc, rf, specs) and len(got) > 20
    assert (~t[t.ref_name == "c"].independent).all() and t[t.ref_name == "a"].independent.all()
    assert t.groupby(["scene_id", "ref_name"]).primary.sum().eq(1).all()
