import pandas as pd

from cri.features import build_features
from cri.simulation import SimulationConfig, simulate


def test_future_labels_and_censoring():
    raw = simulate(SimulationConfig(organisations=100, months=18))
    features = build_features(raw)
    assert not features.empty
    assert "cancelled" not in features
    assert features.month.max() + pd.DateOffset(months=3) <= raw.month.max()
    events = raw.loc[raw.cancelled].set_index("organisation_id").month
    for row in features.itertuples():
        event = events.get(row.organisation_id, pd.NaT)
        assert row.churn == int(row.month < event <= row.month + pd.DateOffset(months=3))


def test_features_do_not_use_future_usage():
    raw = simulate(SimulationConfig(organisations=30, months=12))
    cutoff = raw.month.min() + pd.DateOffset(months=4)
    changed = raw.copy()
    changed.loc[changed.month > cutoff, "active_users"] = 0
    before = build_features(raw).query("month <= @cutoff")
    after = build_features(changed).query("month <= @cutoff")
    pd.testing.assert_frame_equal(before, after)
