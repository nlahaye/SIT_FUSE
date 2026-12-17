"""split.pin_space keeps whole spatial units (held-out events) out of encoder training."""
import datetime as dt

from sit_fuse.datasets.scene_split import split_scenes


def _scenes():
    out = []
    for ev in ("williams_flats", "horsefly", "kaibab"):
        for k in range(12):
            d = dt.date(2019, 8, 1) + dt.timedelta(days=k)
            out.append(dict(path=f"G15_IMG_{ev}_{k}.tif", date=d, space=ev, stratum=ev, unit=f"{ev}:{k // 3}"))
    return out


def test_pin_space_test_and_date_pins():
    sc = _scenes()
    split_scenes(sc, dict(test_fraction=0.2, pin={"test": ["2019-08-08"]}, pin_space={"test": ["horsefly"]},
                          seed=0, max_train_scenes=1000))
    assert all(s["split"] == "test" for s in sc if s["space"] == "horsefly")
    assert all(s["split"] == "test" for s in sc if s["date"] == dt.date(2019, 8, 8))
    assert any(s["split"] == "train" for s in sc if s["space"] == "kaibab")
