"""split.mode=matchup: a split_group in several partitions is split per partition instead of failing training."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "sit_fuse" / "train"))
P = Path(__file__).resolve().parents[1] / "src" / "sit_fuse" / "train" / "simple_classifiers_uq.py"
spec = importlib.util.spec_from_file_location("simple_classifiers_uq", P)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def _df():
    return pd.DataFrame(dict(date=["2019-08-06"] * 4 + ["2019-08-07"] * 2,
                             split_group=["2019-08-06"] * 4 + ["2019-08-07"] * 2,
                             classifier_split=["dev", "dev", "holdout", "calibration", "dev", "dev"]))


def test_mixed_groups_separated():
    df = _df()
    dev, ho, cal = S.split_holdout(df, dict(split=dict(mode="matchup")), "split_group")
    assert set(ho.split_group) == {"2019-08-06|holdout"} and not set(dev.split_group) & set(ho.split_group)
    assert cal == {"2019-08-06|calibration"} and "2019-08-07" in set(dev.split_group)


def test_mixed_groups_error_option():
    with pytest.raises(ValueError):
        S.split_holdout(_df(), dict(split=dict(mode="matchup", mixed_groups="error")), "split_group")
