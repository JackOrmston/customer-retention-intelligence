import pandas as pd

from cri.features import build_features
from cri.modelling import FEATURES, benchmark, temporal_split
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig, simulate


def test_temporal_benchmark():
    raw = corrupt(simulate(SimulationConfig(organisations=500)))
    silver, _, _ = clean(raw)
    frame = build_features(silver)
    train, valid, test = temporal_split(frame)
    assert train.month.max() + pd.DateOffset(months=3) < valid.month.min()
    assert valid.month.max() + pd.DateOffset(months=3) < test.month.min()
    assert "churn" not in FEATURES
    assert "organisation_id" not in FEATURES
    report, model = benchmark(frame)
    assert len(report["validation"]) == 4
    assert 0 <= report["test"]["average_precision"] <= 1
    assert model.predict_proba(test[FEATURES]).shape == (len(test), 2)
