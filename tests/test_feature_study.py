import pandas as pd

from cri.feature_study import EXTRA, expanded_features
from cri.simulation import SimulationConfig, simulate


def test_expanded_features_are_point_in_time():
    raw = simulate(SimulationConfig(organisations=40, months=18))
    cutoff = raw.month.min() + pd.DateOffset(months=8)
    changed = raw.copy()
    changed.loc[changed.month > cutoff, "active_users"] = 0
    first = expanded_features(raw).query("month <= @cutoff")
    second = expanded_features(changed).query("month <= @cutoff")
    pd.testing.assert_frame_equal(first[EXTRA], second[EXTRA])
