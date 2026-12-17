"""Overlapping event windows: `pattern` picks the event from the scene name, `group_by_event` gives one split group
per event-day, and assign_groups can name a whole event or one event-day."""
from collections import Counter

from sit_fuse.train import matchup_splits as ms


class _AllTest:
    train_dates = set()
    entries = {}

    def lookup(self, path):
        return ms.ENCODER_TEST, path


def _matchups():
    out = []
    for ev in ["williams_flats", "horsefly"]:
        for d, j in [("2019-08-05", "217"), ("2019-08-06", "218"), ("2019-08-07", "219"), ("2019-08-08", "220")]:
            for h in ["180000", "200000"]:
                out.append(dict(product="g15", truth=f"/x/{ev}_{d}_{h}.tif", date=d,
                                sit_fuse_context_free=f"/x/G15_IMG_{ev}_s2019{j}{h}0_e2019{j}{h}0.tif"))
    return out


WINDOWS = [{"name": "williams_flats", "start": "2019-08-01", "end": "2019-08-09", "pattern": "_williams_flats_"},
           {"name": "horsefly", "start": "2019-08-05", "end": "2019-08-08", "pattern": "_horsefly_"}]


def test_event_of_pattern():
    import datetime as dt
    d = dt.date(2019, 8, 6)
    assert ms._event_of(d, WINDOWS, "g15_G15_IMG_horsefly_s20192180") == "horsefly"
    assert ms._event_of(d, WINDOWS, "g15_G15_IMG_williams_flats_s20192180") == "williams_flats"
    assert ms._event_of(d, [{"name": "a", "start": "2019-08-01", "end": "2019-08-09"}]) == "a"   # date-only still works
    assert ms._event_of(d, WINDOWS, "other") == "2019-08"


def test_group_by_event_and_assign_whole_event():
    cfg = {"encoder_split": {"unmatched_policy": "keep"},
           "classifier_split": {"group_by": "date", "buffer_days": 0, "holdout_fraction": 0.25,
                                "calibration_fraction": 0.2, "min_holdout_groups_per_stratum": 0,
                                "min_calibration_groups_per_stratum": 0,
                                "assign_groups": {"holdout": ["horsefly"], "calibration": ["williams_flats@2019-08-07"]},
                                "stratify": {"group_by_event": True, "event_windows": WINDOWS}}}
    kept, _, _ = ms.apply_splits(_matchups(), cfg, truth_field="truth", truth_date_field="date",
                                 encoder_split=_AllTest())
    got = Counter((m["split_group"], m["classifier_split"]) for m in kept)
    assert all(p == "holdout" for (g, p) in got if g.startswith("horsefly@"))
    assert got[("williams_flats@2019-08-07", "calibration")] == 2
    assert {g.split("@")[0] for g, _ in got} == {"williams_flats", "horsefly"}
