import pandas as pd

from cri.enhanced_simulation import simulate_enhanced
from cri.simulation import SimulationConfig, validate


def test_enhanced_lifecycle():
    config = SimulationConfig(organisations=100, months=18, seed=73)
    frame = simulate_enhanced(config)
    pd.testing.assert_frame_equal(frame, simulate_enhanced(config))
    validate(frame)
    assert frame.features_adopted.between(0, 12).all()
    assert frame.satisfaction_score.between(0, 100).all()
    assert frame.onboarding_completion.between(0, 1).all()
    assert (frame.open_tickets >= 0).all()
    assert not {"profile", "health", "pressure", "risk"} & set(frame.columns)
    for _, group in frame.groupby("organisation_id"):
        opening = group.open_tickets.shift(1, fill_value=0)
        assert group.open_tickets.eq(
            opening + group.support_tickets - group.resolved_tickets
        ).all()
