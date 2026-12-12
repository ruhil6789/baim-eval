"""Evaluate classical ML models on the frozen BBC1 test split.

Models are fitted on training data only. Test labels are used only
for final metric calculation.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from run_classical_baseline import extract_features, load_split, evaluate


RESULTS_DIR = Path("results/bbc1_classical_test")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    test = load_split("test")

    if train["mutant"].isin(test["mutant"]).any():
        raise ValueError("Train/test mutant overlap detected.")

    vectorizer = DictVectorizer(sparse=True)

    X_train = vectorizer.fit_transform(
        [extract_features(m) for m in train["mutant"]]
    )

    X_test = vectorizer.transform(
        [extract_features(m) for m in test["mutant"]]
    )

    y_train = train["DMS_score"].to_numpy(dtype=float)
    y_test = test["DMS_score"].to_numpy(dtype=float)

    models = {
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
    }

    predictions = test[
        ["mutant", "DMS_score", "DMS_score_bin"]
    ].copy()

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        metrics = evaluate(model, X_test, y_test)

        predictions[f"{name}_prediction"] = y_pred

        results.append({
            "experiment_id": "BBC1-CLASSICAL-TEST-001",
            "model": name,
            "n_train": len(train),
            "n_test": len(test),
            **metrics,
        })

        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    results_df = pd.DataFrame(results)

    predictions.to_csv(
        RESULTS_DIR / "predictions.csv",
        index=False,
    )

    results_df.to_csv(
        RESULTS_DIR / "metrics.csv",
        index=False,
    )

    metadata = {
        "experiment_id": "BBC1-CLASSICAL-TEST-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "ProteinGym BBC1_YEAST_Tsuboyama_2023_1TG0",
        "train_split": "frozen position-grouped training split, seed 42",
        "test_split": "frozen position-grouped test split, seed 42",
        "n_train": len(train),
        "n_test": len(test),
        "target": "DMS_score",
        "features": [
            "substitution identity",
            "delta hydrophobicity",
            "delta charge",
            "delta volume",
            "wild-type residue properties",
            "alternative residue properties",
        ],
        "residue_position_included": False,
        "vectorizer": "DictVectorizer fitted on training data only",
        "models": {
            "ridge": {"alpha": 10.0},
            "random_forest": {
                "n_estimators": 300,
                "max_depth": None,
                "min_samples_leaf": 3,
                "random_state": 42,
            },
        },
        "test_labels_used_for_training_or_tuning": False,
    }

    with open(RESULTS_DIR / "experiment_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nTest-set comparison")
    print("=" * 55)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    print(RESULTS_DIR / "predictions.csv")
    print(RESULTS_DIR / "metrics.csv")
    print(RESULTS_DIR / "experiment_metadata.json")


if __name__ == "__main__":
    main()
