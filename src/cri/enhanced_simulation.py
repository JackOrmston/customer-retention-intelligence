"""Alternative synthetic scenario with persistent behavioural heterogeneity."""
import numpy as np
import pandas as pd

from cri.simulation import SimulationConfig


def simulate_enhanced(config: SimulationConfig | None = None) -> pd.DataFrame:
    if config is None:
        config = SimulationConfig(seed=73)
    if config.organisations < 1 or config.months < 4:
        raise ValueError("Invalid simulation dimensions")
    rng = np.random.default_rng(config.seed)
    periods = pd.period_range(config.start, periods=config.months, freq="M")
    rows = []
    for i in range(config.organisations):
        joined = int(rng.integers(0, config.months - 3))
        profile = int(rng.choice(6, p=[.30, .20, .15, .12, .13, .10]))
        plan = str(rng.choice(["starter", "growth", "enterprise"], p=[.55, .35, .10]))
        seats = int(rng.integers(3, 20) if plan == "starter" else
                    rng.integers(20, 80) if plan == "growth" else rng.integers(80, 250))
        price = {"starter": 12, "growth": 24, "enterprise": 40}[plan]
        onboarding = float(rng.beta(2, 5) if profile == 4 else rng.beta(5, 2))
        health = float(rng.uniform(.4, .8))
        satisfaction = float(rng.uniform(.5, .9))
        backlog = 0
        phase = rng.uniform(0, 2 * np.pi)
        pressure = 0.0
        for m in range(joined, config.months):
            tenure = m - joined + 1
            target = [.78, min(.85, .35 + .035 * tenure),
                      max(.15, .78 - .035 * tenure),
                      .62 + .23 * np.sin(2 * np.pi * m / 12 + phase),
                      .25 + .35 * onboarding, .65][profile]
            pressure = max(0., .8 * pressure + (rng.random() < .035) * .65)
            health = float(np.clip(.78 * health + .22 * target
                                   - .08 * pressure + rng.normal(0, .07), .02, .98))
            active = int(rng.binomial(seats, health))
            adoption = int(rng.binomial(12, np.clip(.15 + .75 * health, 0, 1)))
            tickets = int(rng.poisson(.4 + 2 * (1 - health)))
            resolved = int(rng.binomial(backlog + tickets, .65))
            backlog += tickets - resolved
            satisfaction = float(np.clip(.75 * satisfaction + .25 * health
                                         - .025 * backlog + rng.normal(0, .06), .02, .98))
            failed = bool(rng.random() < .025 + .08 * pressure + .035 * (profile == 5))
            # Stochastic hazard; external shocks and unexplained cancellations remain possible.
            risk = .004 + .045 * (1 - health)**2 + .035 * (1 - satisfaction)**2
            risk += .008 * min(backlog, 5) + .025 * pressure + .025 * failed
            cancelled = bool(rng.random() < min(risk, .35))
            rows.append({
                "organisation_id": f"ORG-{i:06d}", "month": periods[m].to_timestamp(),
                "plan": plan, "seats": seats, "active_users": active,
                "support_tickets": tickets, "payment_failed": failed,
                "contracted_mrr": seats * price, "cancelled": cancelled,
                "tenure_months": tenure, "features_adopted": adoption,
                "open_tickets": backlog, "resolved_tickets": resolved,
                "satisfaction_score": round(satisfaction * 100 + rng.normal(0, 5), 1),
                "onboarding_completion": onboarding,
            })
            if cancelled:
                break
    result = pd.DataFrame(rows)
    result["satisfaction_score"] = result.satisfaction_score.clip(0, 100)
    return result
