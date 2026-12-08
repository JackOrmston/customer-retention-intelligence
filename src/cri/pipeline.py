"""Run the independent synthetic data pipeline and persist its outputs."""
import json
from pathlib import Path

from cri.analytics import monthly_metrics
from cri.features import build_features
from cri.quality import clean, corrupt
from cri.simulation import SimulationConfig, simulate, validate


def run(output: Path, config: SimulationConfig | None = None) -> dict:
    if config is None:
        config = SimulationConfig()
    truth = simulate(config)
    validate(truth)
    bronze = corrupt(truth)
    silver, rejected, report = clean(bronze)
    if not rejected.empty:
        raise ValueError("Unresolved key conflicts: cannot establish complete lifecycle history")
    validate(silver)
    gold = build_features(silver)
    metrics = monthly_metrics(silver)
    for name, frame in {
        "bronze/monthly": bronze, "silver/monthly": silver,
        "gold/features": gold, "gold/metrics": metrics,
    }.items():
        path = output / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    report.update({"feature_rows": len(gold), "positive_labels": int(gold.churn.sum())})
    (output / "quality.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--organisations", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(run(args.output, SimulationConfig(organisations=args.organisations)),
                     indent=2))


if __name__ == "__main__":
    main()
