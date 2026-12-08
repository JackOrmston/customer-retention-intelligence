"""Independent, seeded monthly SaaS simulation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulationConfig:
    organisations: int = 2000
    months: int = 36
    seed: int = 42
    start: str = "2023-01"


def simulate(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    """Return paid subscription observations, including terminal cancellation months."""
    if config.organisations < 1 or config.months < 4:
        raise ValueError("Require positive organisations and at least four months")
    rng = np.random.default_rng(config.seed)
    periods = pd.period_range(config.start, periods=config.months, freq="M")
    rows = []
    for i in range(config.organisations):
        joined = int(rng.integers(0, config.months - 3))
        plan = str(rng.choice(["starter", "growth", "enterprise"], p=[.55, .35, .10]))
        seats = int(rng.integers(3, 20) if plan == "starter" else
                    rng.integers(20, 80) if plan == "growth" else rng.integers(80, 250))
        price = {"starter": 12, "growth": 24, "enterprise": 40}[plan]
        health = float(rng.beta(5, 2))
        for m in range(joined, config.months):
            health = float(np.clip(.85 * health + .15 * .65 + rng.normal(0, .10), .02, .98))
            active = int(rng.binomial(seats, health))
            tickets = int(rng.poisson(.4 + 2 * (1 - health)))
            failed = bool(rng.random() < .025 + .06 * (1 - health))
            risk = .005 + .075 * (1 - health)**2 + .035 * failed
            cancelled = bool(rng.random() < risk)
            rows.append({
                "organisation_id": f"ORG-{i:06d}", "month": periods[m].to_timestamp(),
                "plan": plan, "seats": seats, "active_users": active,
                "support_tickets": tickets, "payment_failed": failed,
                "contracted_mrr": seats * price, "cancelled": cancelled,
                "tenure_months": m - joined + 1,
            })
            if cancelled:
                break
    return pd.DataFrame(rows)


def validate(frame: pd.DataFrame) -> None:
    """Reject duplicate keys, invalid usage and nonterminal cancellations."""
    if frame.empty or frame.duplicated(["organisation_id", "month"]).any():
        raise ValueError("Empty data or duplicate organisation-month")
    if ((frame.active_users < 0) | (frame.active_users > frame.seats)).any():
        raise ValueError("Invalid active user count")
    ordered = frame.sort_values(["organisation_id", "month"])
    for _, group in ordered.groupby("organisation_id"):
        if group.cancelled.iloc[:-1].any():
            raise ValueError("Cancellation must be terminal")
        if not group.tenure_months.tolist() == list(range(1, len(group) + 1)):
            raise ValueError("Invalid tenure sequence")


def main() -> None:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/synthetic/monthly.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--organisations", type=int, default=2000)
    args = parser.parse_args()
    frame = simulate(SimulationConfig(organisations=args.organisations, seed=args.seed))
    validate(frame)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(f"Wrote {len(frame):,} observations to {output}")


if __name__ == "__main__":
    main()
