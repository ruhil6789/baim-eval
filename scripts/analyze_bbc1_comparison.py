"""Position-clustered bootstrap comparison of BBC1 models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


RESULTS = Path("results")
OUTPUT = RESULTS / "bbc1_statistical_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "random_forest": RESULTS / "bbc1_classical_test/predictions.csv",
    "classical_ridge": RESULTS / "bbc1_classical_test/predictions.csv",
    "esm2_embedding": RESULTS / "bbc1_esm2_embedding_probe/predictions.csv",
    "esm2_zero_shot": RESULTS / "bbc1_esm2_zero_shot/predictions.csv",
}

PREDICTION_COLUMNS = {
    "random_forest": "random_forest_prediction",
    "classical_ridge": "ridge_prediction",
    "esm2_embedding": "esm2_embedding_probe_prediction",
    "esm2_zero_shot": "esm2_zero_shot_score",
}

BOOTSTRAPS = 10000
SEED = 42


def load_data():
    frames = {}

    for model, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = {"mutant", "DMS_score"}
        if not required.issubset(df.columns):
            raise ValueError(f"Missing required columns in {path}")

        frames[model] = df

    reference = frames["random_forest"]

    for model, df in frames.items():
        if not reference["mutant"].equals(df["mutant"]):
            raise ValueError(
                f"Test mutant order differs for {model}"
            )

        if not np.allclose(
            reference["DMS_score"],
            df["DMS_score"],
        ):
            raise ValueError(
                f"Test labels differ for {model}"
            )

    return reference, frames


def get_positions(mutants):
    """Extract mutation positions from identifiers such as D18A."""
    import re

    positions = []

    for mutant in mutants:
        match = re.fullmatch(r"[A-Z](\d+)[A-Z]", mutant)

        if not match:
            raise ValueError(f"Invalid single-mutant identifier: {mutant}")

        positions.append(int(match.group(1)))

    return np.asarray(positions)


def spearman(y, prediction):
    return float(spearmanr(y, prediction).statistic)


def clustered_bootstrap(y, prediction, groups, rng):
    unique_groups = np.unique(groups)
    samples = []

    for _ in range(BOOTSTRAPS):
        selected = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )

        indices = np.concatenate([
            np.flatnonzero(groups == group)
            for group in selected
        ])

        value = spearman(y[indices], prediction[indices])

        if np.isfinite(value):
            samples.append(value)

    return np.asarray(samples)


def paired_bootstrap_difference(
    y,
    prediction_a,
    prediction_b,
    groups,
    rng,
):
    unique_groups = np.unique(groups)
    samples = []

    for _ in range(BOOTSTRAPS):
        selected = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )

        indices = np.concatenate([
            np.flatnonzero(groups == group)
            for group in selected
        ])

        difference = (
            spearman(y[indices], prediction_a[indices])
            - spearman(y[indices], prediction_b[indices])
        )

        if np.isfinite(difference):
            samples.append(difference)

    return np.asarray(samples)


def summarize(samples):
    return {
        "bootstrap_median": float(np.median(samples)),
        "ci_95_lower": float(np.percentile(samples, 2.5)),
        "ci_95_upper": float(np.percentile(samples, 97.5)),
        "valid_bootstrap_samples": int(len(samples)),
    }


def main():
    reference, frames = load_data()

    y = reference["DMS_score"].to_numpy(dtype=float)
    groups = get_positions(reference["mutant"].tolist())

    predictions = {
        model: frames[model][column].to_numpy(dtype=float)
        for model, column in PREDICTION_COLUMNS.items()
    }

    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Non-finite predictions found.")

    rng = np.random.default_rng(SEED)

    print("BBC1 Position-Clustered Statistical Comparison")
    print("=" * 65)
    print("Test variants:", len(y))
    print("Held-out positions:", len(np.unique(groups)))
    print("Bootstrap iterations:", BOOTSTRAPS)

    summary = {}

    for model, prediction in predictions.items():
        samples = clustered_bootstrap(
            y, prediction, groups, rng
        )

        summary[model] = {
            "observed_spearman": spearman(y, prediction),
            **summarize(samples),
        }

    print("\nModel performance and bootstrap intervals")

    for model, result in summary.items():
        print(
            f"{model:20s} "
            f"Spearman={result['observed_spearman']:.4f} "
            f"CI=[{result['ci_95_lower']:.4f}, "
            f"{result['ci_95_upper']:.4f}]"
        )

    comparisons = [
        ("random_forest", "esm2_embedding"),
        ("random_forest", "classical_ridge"),
        ("esm2_embedding", "classical_ridge"),
        ("esm2_embedding", "esm2_zero_shot"),
        ("classical_ridge", "esm2_zero_shot"),
    ]

    comparison_results = {}

    print("\nPaired bootstrap differences in Spearman")
    print("Positive difference favors the first model.")

    for model_a, model_b in comparisons:
        samples = paired_bootstrap_difference(
            y,
            predictions[model_a],
            predictions[model_b],
            groups,
            rng,
        )

        observed = (
            spearman(y, predictions[model_a])
            - spearman(y, predictions[model_b])
        )

        key = f"{model_a}_minus_{model_b}"

        comparison_results[key] = {
            "observed_difference": observed,
            **summarize(samples),
        }

        result = comparison_results[key]

        print(
            f"{key:48s} "
            f"diff={observed:+.4f} "
            f"CI=[{result['ci_95_lower']:+.4f}, "
            f"{result['ci_95_upper']:+.4f}]"
        )

    output = {
        "experiment_id": "BBC1-STAT-001",
        "bootstrap_method": "position-clustered paired bootstrap",
        "bootstrap_iterations": BOOTSTRAPS,
        "random_seed": SEED,
        "test_variants": len(y),
        "held_out_positions": int(len(np.unique(groups))),
        "models": summary,
        "paired_comparisons": comparison_results,
        "limitations": [
            "Only one protein assay was evaluated.",
            "Only ten mutation positions are held out.",
            "Cluster bootstrap uncertainty is limited by the small number of positions.",
            "Confidence intervals are descriptive and do not establish broad generalization.",
            "No multiple-comparison correction is applied.",
        ],
    }

    with open(OUTPUT / "statistical_results.json", "w") as f:
        json.dump(output, f, indent=2)

    pd.DataFrame([
        {
            "model": model,
            **result,
        }
        for model, result in summary.items()
    ]).to_csv(
        OUTPUT / "model_confidence_intervals.csv",
        index=False,
    )

    pd.DataFrame([
        {
            "comparison": comparison,
            **result,
        }
        for comparison, result in comparison_results.items()
    ]).to_csv(
        OUTPUT / "paired_comparisons.csv",
        index=False,
    )

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
