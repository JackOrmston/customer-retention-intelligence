import pandas as pd

from cri.quality import CorruptionConfig, clean, corrupt
from cri.simulation import SimulationConfig, simulate


def test_corruption_reproducible():
    truth = simulate(SimulationConfig(organisations=30, months=12))
    pd.testing.assert_frame_equal(corrupt(truth), corrupt(truth))


def test_cleaning_reconciles_rows():
    truth = simulate(SimulationConfig(organisations=30, months=12))
    raw = corrupt(truth, CorruptionConfig(missing=1, duplicates=1, invalid=1))
    silver, rejected, report = clean(raw)
    assert rejected.empty
    assert len(silver) == len(truth)
    assert report["duplicates_removed"] == len(truth)
    assert silver.active_users.isna().all()
    assert silver.support_tickets.isna().all()
    assert silver.plan.isin(["starter", "growth", "enterprise"]).all()
    assert report["input_rows"] == (
        report["output_rows"] + report["duplicates_removed"] + report["quarantined_rows"]
    )


def test_conflicting_keys_quarantined():
    truth = simulate(SimulationConfig(organisations=3, months=4))
    conflict = truth.iloc[[0]].copy()
    conflict["support_tickets"] += 1
    silver, rejected, report = clean(pd.concat([truth, conflict]))
    assert len(rejected) == 2
    assert len(silver) == len(truth) - 1
    assert report["quarantined_rows"] == 2
