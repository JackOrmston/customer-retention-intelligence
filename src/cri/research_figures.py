"""Render reproducible vector figures from aggregate research results."""
import argparse
import json
from io import StringIO
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

LABELS = {
    "prior": "Training prior", "logistic": "Logistic regression",
    "random_forest": "Random forest", "hist_gradient_boosting": "Histogram boosting",
    "xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM",
    "stack": "Stacked ensemble", "survival_3m": "Landmark survival", "tabm": "TabM",
    "tabicl_v2": "TabICL v2", "tabpfn_v2": "TabPFN v2",
}
BLUE = "#176492"
PURPLE = "#733e85"
DARK = "#213545"
GREY = "#607686"
GREEN = "#007f70"


def load(directory: Path, name: str) -> dict:
    return json.loads((directory / f"{name}.json").read_text())


def save(fig, directory: Path, name: str) -> None:
    svg = StringIO()
    fig.savefig(svg, format="svg", bbox_inches="tight", metadata={"Date": None})
    lines = [line.rstrip() for line in svg.getvalue().splitlines()]
    (directory / f"{name}.svg").write_text("\n".join(lines) + "\n")
    plt.close(fig)


def discrimination(result: dict, directory: Path) -> None:
    """Show seed-level AP beside the organisation-bootstrap interval."""
    populations = result["populations"]
    scores = {
        name: [seed["models"][name]["raw"]["average_precision"] for seed in populations]
        for name in result["candidates"]
    }
    ordered = sorted(scores, key=lambda name: mean(scores[name]))
    fig, ax = plt.subplots(figsize=(8.3, 1.6 + .36 * len(ordered)), layout="constrained")
    for row, name in enumerate(ordered):
        low, high = result["paired_raw_ap"][name]["mean_ap_ci95"]
        color = PURPLE if name == result["selection"] else BLUE
        ax.scatter(scores[name], [row] * len(populations), s=17, color=GREY, alpha=.45)
        ax.hlines(row, low, high, color=color, linewidth=2.3)
        ax.scatter(mean(scores[name]), row, s=40, color=color, zorder=3)
    ax.set_yticks(range(len(ordered)), [LABELS[name] for name in ordered])
    ax.set_xlabel("Average precision")
    scope = "Full cohort" if result["mode"] == "full" else "Matched subset"
    ax.set_title(f"{scope} across five independent populations", loc="left", pad=18)
    ax.text(0, 1.01, "Seeds in grey · 95% organisation-bootstrap intervals · selection in purple",
            transform=ax.transAxes, color=GREY, fontsize=9)
    ax.grid(axis="x", alpha=.25)
    save(fig, directory, f"{result['mode']}_average_precision")


def reliability(result: dict, directory: Path) -> None:
    """Pool fixed reliability bins by counts for legible aggregate curves."""
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.9), sharex=True, sharey=True,
                             layout="constrained")
    models = ("logistic", "catboost", "survival_3m")
    for ax, variant in zip(axes, ("raw", "calibrated")):
        for name, color in zip(models, (BLUE, PURPLE, GREEN)):
            totals = {}
            for seed in result["populations"]:
                for entry in seed["models"][name][variant]["reliability"]:
                    count, prob, actual = totals.get(entry["bin"], (0, 0., 0.))
                    n = entry["rows"]
                    totals[entry["bin"]] = (
                        count + n, prob + n * entry["mean_probability"],
                        actual + n * entry["event_rate"],
                    )
            points = [(prob / n, actual / n) for _, (n, prob, actual) in sorted(totals.items())
                      if n >= 50]
            predicted, observed = zip(*points)
            ax.plot(predicted, observed, ".-", color=color, label=LABELS[name])
        ax.axline((0, 0), slope=1, color=GREY, linestyle="--", linewidth=1)
        ax.set_title(variant.capitalize(), loc="left")
        ax.set_xlabel("Mean predicted risk")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Observed churn rate")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Reliability of three-month churn probabilities", x=.04, ha="left")
    save(fig, directory, "calibration")


def survival(result: dict, directory: Path) -> None:
    rows = result["horizons"]
    months = [0] + [row["horizon"] for row in rows]
    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
    ax.plot(months, [1] + [row["mean_survival"] for row in rows],
            "o-", color=BLUE, label="Mean predicted survival")
    ax.plot(months, [1] + [row["observed_survival"] for row in rows],
            "s--", color=GREEN, label="Observed survival")
    ax.set_xticks(months)
    ax.set_xlabel("Months after landmark")
    ax.set_ylabel("Survival probability")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    ax.grid(alpha=.22)
    ax.set_title(f"Landmark survival on {rows[0]['rows']:,} development observations", loc="left")
    save(fig, directory, "survival")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    mpl.rcParams.update({
        "svg.hashsalt": "cri-research", "svg.fonttype": "none", "font.size": 10,
        "axes.labelcolor": DARK, "axes.titlecolor": DARK, "text.color": DARK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
        "xtick.color": DARK, "ytick.color": DARK,
    })
    full = load(args.results, "full_benchmark")
    discrimination(full, args.results)
    if (args.results / "foundation_benchmark.json").is_file():
        discrimination(load(args.results, "foundation_benchmark"), args.results)
    reliability(full, args.results)
    survival(load(args.results, "survival"), args.results)


if __name__ == "__main__":
    main()
