"""ESM-2 embedding probe on the frozen BBC1 test split."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baim_eval.plm import ESM2Adapter


CHECKPOINT = "facebook/esm2_t6_8M_UR50D"
REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"

SPLIT_DIR = Path("data/proteingym/processed/bbc1_splits")
RESULTS_DIR = Path("results/bbc1_esm2_embedding_probe")

RIDGE_ALPHA = 10.0


def load_split(name):
    path = SPLIT_DIR / f"{name}.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Missing split: {path}")

    return pd.read_csv(path)


def extract_embeddings(model, sequences, split_name):
    embeddings = []

    for index, sequence in enumerate(sequences, start=1):
        embedding = model.pooled_embedding(sequence)

        if not np.isfinite(embedding).all():
            raise ValueError(
                f"Non-finite embedding in {split_name}, row {index}"
            )

        embeddings.append(embedding)

        if index % 20 == 0 or index == len(sequences):
            print(f"{split_name}: {index}/{len(sequences)}")

    return np.stack(embeddings)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    test = load_split("test")

    required = {"mutant", "mutated_sequence", "DMS_score"}
    for name, frame in [("train", train), ("test", test)]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    if train["mutant"].isin(test["mutant"]).any():
        raise ValueError("Train/test mutant overlap detected.")

    print("BBC1 ESM-2 Embedding Probe")
    print("=" * 55)
    print("Training variants:", len(train))
    print("Test variants:", len(test))
    print("Checkpoint:", CHECKPOINT)
    print("Ridge alpha:", RIDGE_ALPHA)

    print("\nLoading ESM-2...")
    model = ESM2Adapter(
        checkpoint=CHECKPOINT,
        revision=REVISION,
        device="auto",
    )

    print("Device:", model.device)

    print("\nExtracting training embeddings...")
    X_train = extract_embeddings(
        model,
        train["mutated_sequence"].tolist(),
        "Training",
    )

    print("\nExtracting test embeddings...")
    X_test = extract_embeddings(
        model,
        test["mutated_sequence"].tolist(),
        "Test",
    )

    y_train = train["DMS_score"].to_numpy(dtype=float)
    y_test = test["DMS_score"].to_numpy(dtype=float)

    print("\nFitting Ridge probe...")
    probe = make_pipeline(
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA),
    )
    probe.fit(X_train, y_train)

    predictions = probe.predict(X_test)

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite test predictions detected.")

    metrics = {
        "experiment_id": "BBC1-ESM2-EMB-001",
        "n_train": len(train),
        "n_test": len(test),
        "target": "DMS_score",
        "spearman": float(
            spearmanr(y_test, predictions).statistic
        ),
        "mae": float(
            mean_absolute_error(y_test, predictions)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_test, predictions))
        ),
    }

    output = test[
        ["mutant", "DMS_score", "DMS_score_bin"]
    ].copy()
    output["esm2_embedding_probe_prediction"] = predictions

    output.to_csv(
        RESULTS_DIR / "predictions.csv",
        index=False,
    )

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    metadata = {
        "experiment_id": "BBC1-ESM2-EMB-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "ProteinGym BBC1_YEAST_Tsuboyama_2023_1TG0",
        "train_split": "frozen position-grouped training split, seed 42",
        "test_split": "frozen position-grouped test split, seed 42",
        "n_train": len(train),
        "n_test": len(test),
        "checkpoint": CHECKPOINT,
        "requested_revision": REVISION,
        "model_metadata": model.metadata(),
        "representation": "mean-pooled last-layer residue embeddings",
        "embedding_dim": int(X_train.shape[1]),
        "regression": {
            "model": "StandardScaler + Ridge",
            "alpha": RIDGE_ALPHA,
        },
        "target": "DMS_score",
        "test_labels_used_for_training_or_tuning": False,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }

    with open(
        RESULTS_DIR / "experiment_metadata.json", "w"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nResults")
    print("=" * 55)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nSaved:")
    print(RESULTS_DIR / "predictions.csv")
    print(RESULTS_DIR / "metrics.json")
    print(RESULTS_DIR / "experiment_metadata.json")


if __name__ == "__main__":
    main()
