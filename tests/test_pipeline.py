import pandas as pd

from cri.pipeline import run
from cri.simulation import SimulationConfig


def test_full_pipeline(tmp_path):
    report = run(tmp_path, SimulationConfig())
    silver = pd.read_parquet(tmp_path / "silver/monthly.parquet")
    gold = pd.read_parquet(tmp_path / "gold/features.parquet")
    metrics = pd.read_parquet(tmp_path / "gold/metrics.parquet")
    assert silver.organisation_id.nunique() == 2000
    assert report["input_rows"] == report["output_rows"] + report["duplicates_removed"]
    assert 0 < gold.churn.sum() < len(gold)
    assert len(metrics) == 36
    assert (metrics.arr == metrics.mrr * 12).all()
    assert metrics.customers.eq(
        metrics.opening_customers + metrics.new_customers - metrics.cancellations
    ).all()
