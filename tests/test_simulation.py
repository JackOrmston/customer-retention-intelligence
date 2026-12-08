import pandas as pd
import pytest

from cri.simulation import SimulationConfig, simulate, validate


def test_reproducibility():
    config = SimulationConfig(organisations=30, months=12)
    pd.testing.assert_frame_equal(simulate(config), simulate(config))


def test_lifecycle():
    frame = simulate(SimulationConfig(organisations=100, months=36))
    validate(frame)
    assert frame.organisation_id.nunique() == 100
    assert frame.cancelled.any()
    assert frame.groupby("organisation_id").cancelled.sum().max() <= 1
    assert (frame.contracted_mrr > 0).all()


def test_invalid_config():
    with pytest.raises(ValueError):
        simulate(SimulationConfig(organisations=0))


def test_duplicate_rejected():
    frame = simulate(SimulationConfig(organisations=2, months=4))
    with pytest.raises(ValueError):
        validate(pd.concat([frame, frame]))
