"""Run the frozen EXP-017 protocol or the matched foundation-model study."""
import argparse
import json
import platform
import resource
from collections.abc import Callable
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from cri.final_study import cleaned_population, population
from cri.modelling import make_pipeline
from cri.research_metrics import paired_ap_intervals, probability_metrics
from cri.survival_study import EXTRA_FEATURES, INPUTS, fit_hazard, landmarks, survival_probabilities
from cri.tabm_study import CONFIGURATIONS, TabMClassifier

DEV_SEED = 73
FINAL_SEEDS = (404, 505, 606, 707, 808)
TRAIN_END = pd.Timestamp("2024-07-01")
FINAL_START = pd.Timestamp("2025-07-01")
LOGISTIC_C = .00033615658217943465
Predict = Callable[[pd.DataFrame], np.ndarray]
CHECKPOINTS = {
    "tabicl_v2": {
        "repository": "jingang/TabICL",
        "revision": "4dcd344ece2c00be9e831fdd35bed57b5ad83e19",
        "filename": "tabicl-classifier-v2-20260212.ckpt",
        "sha256": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    },
    "tabpfn_v2": {
        "repository": "Prior-Labs/TabPFN-v2-clf",
        "revision": "275f19d2add9c2c0de38f9ebaded3856599fa2e7",
        "filename": "tabpfn-v2-classifier-v2_default.ckpt",
        "sha256": "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
    },
}


def development_windows(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Use label-complete, embargoed training, validation and calibration windows."""
    deadline = frame.month + pd.DateOffset(months=3)
    return (
        frame.loc[deadline < TRAIN_END],
        frame.loc[frame.month.between(TRAIN_END, "2024-09-01")],
        frame.loc[frame.month.between("2025-01-01", "2025-03-01")],
    )


def matched_sample(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Sample without reference to outcomes, retaining original row order."""
    return frame.sample(n=min(len(frame), limit), random_state=42).sort_index()


def peak_rss_mib() -> float:
    """Return process high-water memory, including shared imports and other models."""
    units = 1024 ** 2 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units


def model_probabilities(estimator, train: pd.DataFrame) -> Predict:
    """Fit one estimator behind the shared training-only feature preprocessing."""
    model = make_pipeline(estimator, EXTRA_FEATURES)
    model.fit(train[INPUTS], train.churn.to_numpy())
    return lambda frame: model.predict_proba(frame[INPUTS])[:, 1]


def full_models(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, dict]:
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    estimators = {
        "prior": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(C=LOGISTIC_C, max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=20, random_state=42, n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=.03, min_child_weight=10,
            reg_lambda=5, n_jobs=1, random_state=42,
        ),
        "catboost": CatBoostClassifier(
            iterations=150, depth=4, learning_rate=.03, l2_leaf_reg=5,
            thread_count=1, random_seed=42, verbose=False, allow_writing_files=False,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=150, num_leaves=7, learning_rate=.03, min_child_samples=40,
            reg_lambda=5, n_jobs=1, random_state=42, verbosity=-1,
        ),
    }
    predictors = {}
    configuration = {}
    for name, estimator in estimators.items():
        start = perf_counter()
        predictors[name] = model_probabilities(estimator, train)
        configuration[name] = {
            "parameters": estimator.get_params(), "fit_seconds": perf_counter() - start,
        }

    def base(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([predictors[model](frame) for model in ("logistic", "lightgbm")])

    start = perf_counter()
    stack = LogisticRegression(C=.1).fit(base(validation), validation.churn)
    predictors["stack"] = lambda frame: stack.predict_proba(base(frame))[:, 1]
    meta_seconds = perf_counter() - start
    configuration["stack"] = {
        "meta_C": .1, "base_models": ["logistic", "lightgbm"],
        "fit_seconds": meta_seconds + sum(
            configuration[name]["fit_seconds"] for name in ("logistic", "lightgbm")
        ),
    }

    raw = cleaned_population(DEV_SEED)
    start = perf_counter()
    survival = fit_hazard(landmarks(raw), TRAIN_END)
    predictors["survival_3m"] = lambda frame: 1 - survival_probabilities(survival, frame)[:, 2]
    configuration["survival_3m"] = {"C": .01, "fit_seconds": perf_counter() - start}

    tabm_options = []
    for config in CONFIGURATIONS:
        start = perf_counter()
        fitted = TabMClassifier(config).fit(train, validation)
        detail = {
            **asdict(config), "fit_seconds": perf_counter() - start,
            "parameters": fitted.parameters, "best_epoch": fitted.best_epoch,
            "validation_ap_by_epoch": fitted.history,
            "validation_ap": max(fitted.history),
        }
        tabm_options.append((fitted, detail))
    best, detail = max(tabm_options, key=lambda option: option[1]["validation_ap"])
    predictors["tabm"] = best.predict
    configuration["tabm"] = {**detail, "development_search": [item for _, item in tabm_options]}
    return predictors, configuration


def foundation_models(train: pd.DataFrame, tabicl_path: Path, tabpfn_path: Path) -> tuple[dict, dict]:
    from tabicl import TabICLClassifier
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    for (name, checkpoint), path in zip(CHECKPOINTS.items(), (tabicl_path, tabpfn_path)):
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != checkpoint["sha256"]:
                raise ValueError(f"Unexpected checkpoint for {name}: {path.name}")

    estimators = {
        "logistic": LogisticRegression(C=LOGISTIC_C, max_iter=1000),
        "tabicl_v2": TabICLClassifier(
            n_estimators=2, batch_size=1, kv_cache=True, n_jobs=1,
            device="cpu", model_path=tabicl_path, allow_auto_download=False,
        ),
        "tabpfn_v2": TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, model_path=tabpfn_path, n_estimators=2, device="cpu",
            random_state=42, n_preprocessing_jobs=1,
        ),
    }
    predictors = {}
    configuration = {}
    for name, estimator in estimators.items():
        start = perf_counter()
        predictors[name] = model_probabilities(estimator, train)
        configuration[name] = {
            "fit_seconds": perf_counter() - start,
            "parameters": {
                key: value.name if isinstance(value, Path) else value
                for key, value in estimator.get_params().items()
            },
        }
    return predictors, configuration


def sigmoid_inputs(scores: np.ndarray) -> np.ndarray:
    """Convert probabilities into finite log odds for sigmoid recalibration."""
    return logit(np.clip(scores, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def environment() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "torch", "tabm", "tabicl",
                 "tabpfn", "xgboost", "lightgbm", "catboost"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "platform": platform.platform(),
            "device": "cpu", "versions": packages}


def write_json(path: Path, payload: dict) -> None:
    # CatBoost and XGBoost expose some unset settings as floating-point NaN.
    def finite(value):
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(item) for item in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value

    path.write_text(json.dumps(finite(payload), indent=2, allow_nan=False) + "\n")


def run(output: Path, mode: str, checkpoints: tuple[Path, ...], development_only: bool) -> None:
    """Freeze on development history, then score previously unseen seeded populations."""
    train, validation, calibration = development_windows(population(DEV_SEED))
    if mode == "foundation":
        train = matched_sample(train, 768)
        validation = matched_sample(validation, 512)
        calibration = matched_sample(calibration, 512)
        predictors, configs = foundation_models(train, *checkpoints)
    else:
        predictors, configs = full_models(train, validation)

    calibrators = {}
    for name, predict in predictors.items():
        validation_scores = predict(validation)
        development_scores = predict(calibration)
        start = perf_counter()
        calibrator = LogisticRegression(C=1000, max_iter=1000).fit(
            sigmoid_inputs(development_scores), calibration.churn
        )
        calibrators[name] = calibrator
        configs[name].update({
            "validation_ap": float(average_precision_score(validation.churn, validation_scores)),
            "selection_ap": float(average_precision_score(calibration.churn, development_scores)),
            "calibration_seconds": perf_counter() - start,
            "sigmoid_slope": float(calibrator.coef_[0, 0]),
            "sigmoid_intercept": float(calibrator.intercept_[0]),
        })

    if mode == "foundation":
        for name, checkpoint in CHECKPOINTS.items():
            configs[name]["checkpoint"] = checkpoint
    selected = max(configs, key=lambda name: configs[name]["selection_ap"])
    freeze = {
        "mode": mode, "development_seed": DEV_SEED, "final_seeds": FINAL_SEEDS,
        "development_rows": {"train": len(train), "validation": len(validation),
                             "calibration": len(calibration)},
        "selection": selected, "candidates": configs, "environment": environment(),
    }
    write_json(output / f"{mode}_freeze.json", freeze)
    print(f"Froze {mode} candidates. Development AP selected {selected}.", flush=True)
    if development_only:
        return

    populations = []
    results = []
    for seed in FINAL_SEEDS:
        frame = population(seed)
        test = frame.loc[frame.month.between(FINAL_START, "2025-09-01")]
        if mode == "foundation":
            test = matched_sample(test, 512)
        raw_scores = {}
        outcomes = {}
        for name, predict in predictors.items():
            start = perf_counter()
            raw = predict(test)
            raw_seconds = perf_counter() - start
            calibrated = calibrators[name].predict_proba(sigmoid_inputs(raw))[:, 1]
            raw_scores[name] = raw
            outcomes[name] = {
                "raw": probability_metrics(test, raw),
                "calibrated": probability_metrics(test, calibrated),
                "inference_seconds": raw_seconds,
            }
        populations.append((test, raw_scores))
        results.append({"seed": seed, "rows": len(test),
                        "organisations": test.organisation_id.nunique(), "models": outcomes})
        print(f"Scored {len(test)} observations for seed {seed}.", flush=True)

    write_json(output / f"{mode}_benchmark.json", {
        **freeze, "populations": results, "process_peak_rss_mib": peak_rss_mib(),
        "paired_raw_ap": paired_ap_intervals(populations),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "foundation"), default="full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tabicl-checkpoint", type=Path)
    parser.add_argument("--tabpfn-v2-checkpoint", type=Path)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    checkpoints = ()
    if args.mode == "foundation":
        checkpoints = (args.tabicl_checkpoint, args.tabpfn_v2_checkpoint)
        if any(path is None or not path.is_file() for path in checkpoints):
            parser.error("Foundation mode requires local TabICL and TabPFN v2 checkpoints.")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.output, args.mode, checkpoints, args.development_only)


if __name__ == "__main__":
    main()
