"""Read frozen aggregate evidence without instantiating benchmark estimators."""

import json
from pathlib import Path

import pandas as pd

DOCS = Path(__file__).resolve().parents[2] / "docs"
MODEL_NAMES = {
    "logistic": "Logistic regression",
    "survival_3m": "Landmark survival",
    "catboost": "CatBoost",
    "random_forest": "Random forest",
    "stack": "Stacked ensemble",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "tabm": "TabM-mini",
    "hist_gradient_boosting": "Histogram boosting",
    "prior": "Training prior",
    "tabpfn_v2": "TabPFN v2",
    "tabicl_v2": "TabICL v2",
}


def read_result(name: str, docs: Path = DOCS) -> dict:
    return json.loads((docs / "results" / f"{name}.json").read_text(encoding="utf-8"))


def experiment_registry(docs: Path = DOCS) -> list[tuple[str, str]]:
    lines = (docs / "experiment_registry.md").read_text(encoding="utf-8").splitlines()
    return [
        (f"{identifier.strip()} · {name.strip()}", outcome.strip())
        for line in lines if line.startswith("| EXP-")
        for _, identifier, name, outcome, _ in [line.split("|", maxsplit=4)]
    ]


def comparison(result: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for population in result["populations"]:
        for key, values in population["models"].items():
            raw, calibrated = values["raw"], values["calibrated"]
            rows.append({
                "Model": MODEL_NAMES.get(key, key),
                "Population": str(population["seed"]),
                "Average precision": raw["average_precision"],
                "ROC-AUC": raw["roc_auc"],
                "Precision @ 20%": raw["outreach_precision"],
                "Recall @ 20%": raw["outreach_recall"],
                "Lift @ 20%": raw["outreach_lift"],
                "Raw Brier": raw["brier"],
                "Calibrated Brier": calibrated["brier"],
                "Calibrated log loss": calibrated["log_loss"],
                "Inference (ms)": values["inference_seconds"] * 1000,
            })
    per_seed = pd.DataFrame(rows)
    summary = per_seed.drop(columns="Population").groupby("Model").mean()
    for key, candidate in result["candidates"].items():
        name = MODEL_NAMES.get(key, key)
        summary.loc[name, "Development AP"] = candidate["selection_ap"]
        summary.loc[name, "Fit (ms)"] = candidate["fit_seconds"] * 1000
        lower, upper = result["paired_raw_ap"][key]["mean_ap_ci95"]
        delta_low, delta_high = result["paired_raw_ap"][key]["difference_vs_logistic_ci95"]
        summary.loc[name, ["AP CI low", "AP CI high", "Paired CI low", "Paired CI high"]] = [
            lower, upper, delta_low, delta_high
        ]
    return summary.sort_values("Average precision", ascending=False).reset_index(), per_seed


def reliability(result: dict, model: str = "logistic") -> pd.DataFrame:
    rows = []
    for population in result["populations"]:
        for stage in ("raw", "calibrated"):
            for bucket in population["models"][model][stage]["reliability"]:
                rows.append({"Stage": stage.title(), **bucket})
    data = pd.DataFrame(rows)
    for name in ["mean_probability", "event_rate"]:
        data[name] *= data.rows
    pooled = data.groupby(["Stage", "bin"], as_index=False).sum(numeric_only=True)
    pooled[["mean_probability", "event_rate"]] = pooled[
        ["mean_probability", "event_rate"]
    ].div(pooled.rows, axis=0)
    return pooled.loc[pooled.rows.ge(50)]
