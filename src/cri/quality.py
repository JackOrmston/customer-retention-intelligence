"""Controlled source corruption and conservative cleaning."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CorruptionConfig:
    missing: float = .05
    duplicates: float = .02
    invalid: float = .01
    seed: int = 43


def corrupt(frame: pd.DataFrame, config: CorruptionConfig = CorruptionConfig()) -> pd.DataFrame:
    rates = (config.missing, config.duplicates, config.invalid)
    if not all(0 <= rate <= 1 for rate in rates):
        raise ValueError("Rates must be between zero and one")
    rng = np.random.default_rng(config.seed)
    raw = frame.copy().reset_index(drop=True)
    raw["active_users"] = raw.active_users.astype(float)
    raw["support_tickets"] = raw.support_tickets.astype(float)
    raw.loc[rng.random(len(raw)) < config.missing, "active_users"] = np.nan
    raw.loc[rng.random(len(raw)) < config.invalid, "support_tickets"] = -1
    mask = rng.random(len(raw)) < .1
    raw.loc[mask, "plan"] = raw.loc[mask, "plan"].str.upper()
    duplicate = raw.loc[rng.random(len(raw)) < config.duplicates]
    return pd.concat([raw, duplicate], ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Preserve unknown measurements; quarantine conflicting keys."""
    data = raw.copy()
    data["plan"] = data.plan.str.strip().str.lower()
    data["month"] = pd.to_datetime(data.month, errors="coerce")
    for column in ["active_users", "support_tickets"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    keys = ["organisation_id", "month"]
    bad = data[keys].isna().any(axis=1) | data.duplicated(keys, keep=False)
    rejected = data.loc[bad].copy()
    data = data.loc[~bad].copy()
    invalid_usage = (data.active_users < 0) | (data.active_users > data.seats)
    invalid_tickets = data.support_tickets < 0
    data.loc[invalid_usage, "active_users"] = np.nan
    data.loc[invalid_tickets, "support_tickets"] = np.nan
    report = {
        "input_rows": len(raw), "output_rows": len(data),
        "duplicates_removed": duplicates, "quarantined_rows": len(rejected),
        "invalid_usage": int(invalid_usage.sum()),
        "invalid_tickets": int(invalid_tickets.sum()),
        "missing_usage": int(data.active_users.isna().sum()),
        "missing_tickets": int(data.support_tickets.isna().sum()),
    }
    return data.reset_index(drop=True), rejected.reset_index(drop=True), report
