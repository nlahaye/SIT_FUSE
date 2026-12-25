import pandas as pd

from sit_fuse.matchups.footprint import build_matchup_table, parse_times


def test_parse_times_mixed_forms():
    t = parse_times(pd.Series(["2019-08-06 21:45:42.000+00:00", "2019-08-06 21:45:42+00:00",
                               "2019-08-06T21:45:42Z", "garbage", ""]))
    assert t.iloc[:3].nunique() == 1 and t.iloc[3:].isna().all()


def test_matchup_table_with_mixed_reference_times():
    sc = pd.DataFrame(dict(scene_id=["s1"], instrument=["master"], time=["2019-08-06T21:40:00Z"],
                           west=[-115.0], south=[44.0], east=[-114.0], north=[45.0]))
    rf = pd.DataFrame(dict(ref_name=["r", "r"], ref_id=["a", "b"],
                           time=["2019-08-06 21:45:42.000+00:00", "2019-08-06 21:50:00+00:00"],
                           west=[-114.8, -114.8], south=[44.2, 44.2], east=[-114.2, -114.2], north=[44.8, 44.8],
                           path=["a.tif", "b.tif"]))
    spec = dict(r=dict(target="fire", max_dt_minutes=30, negative_rule="none", time_rule="symmetric"))
    t = build_matchup_table(sc, rf, spec)
    assert len(t) == 2
