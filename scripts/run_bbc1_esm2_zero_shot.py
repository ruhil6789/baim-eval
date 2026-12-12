"""ESM-2 zero-shot evaluation on the frozen BBC1 test split."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from baim_eval.plm import ESM2Adapter


REFERENCE = (
    "EVPFKVVAQFPYKSDYEDDLNFEKDQEIIVTSVEDAEWYFGEYQDSNGDVIEGIFPKSFVAVQG"
)

CHECKPOINT = "facebook/esm2_t6_8M_UR50D"
REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"

TEST_PATH = Path(
    "data/proteingym/processed/bbc1_splits/test.csv"
)

RESULTS_DIR = Path("results/bbc1_esm2_zero_shot")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"Missing test split: {TEST_PATH}")

    test = pd.read_csv(TEST_PATH)

    required = {"mutant", "mutated_sequence", "DMS_score"}
    missing = required - set(test.columns)

    if missing:
        raise ValueError(f"Missing test columns: {sorted(missing)}")

    if test.empty:
        raise ValueError("Test split is empty.")

    if test["mutant"].duplicated().any():
        raise ValueError("Duplicate mutant identifiers in test split.")

    print("BBC1 ESM-2 Zero-Shot Evaluation")
    print("=" * 55)
    print("Test variants:", len(test))
    print("Checkpoint:", CHECKPOINT)
    print("Revision:", REVISION)

    print("\nLoading ESM-2...")
    model = ESM2Adapter(
        checkpoint=CHECKPOINT,
        revision=REVISION,
        device="auto",
    )

    print("Resolved device:", model.device)

    predictions = []

    for index, row in test.iterrows():
        score = model.zero_shot_score(
            REFERENCE,
            row["mutated_sequence"],
        )

        if not np.isfinite(score):
            raise ValueError(
                f"Non-finite prediction for {row['mutant']}"
            )

        predictions.append(float(score))

        if (len(predictions) % 20 == 0) or (
            len(predictions) == len(test)
        ):
            print(f"Scored {len(predictions)}/{len(test)}")

    y_true = test["DMS_score"].to_numpy(dtype=float)
    y_pred = np.asarray(predictions, dtype=float)

    metrics = {
        "experiment_id": "BBC1-ESM2-ZS-001",
        "n_test": len(test),
        "target": "DMS_score",
        "primary_metric": "spearman",
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

    output = test[
        ["mutant", "DMS_score", "DMS_score_bin"]
    ].copy()

    output["esm2_zero_shot_score"] = y_pred

    output.to_csv(
        RESULTS_DIR / "predictions.csv",
        index=False,
    )

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    metadata = {
        "experiment_id": "BBC1-ESM2-ZS-001",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "ProteinGym BBC1_YEAST_Tsuboyama_2023_1TG0",
        "dataset_file": str(TEST_PATH),
        "split": "frozen position-grouped test split, seed 42",
        "n_test": len(test),
        "checkpoint": CHECKPOINT,
        "requested_revision": REVISION,
        "model_metadata": model.metadata(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "scoring_target": "DMS_score",
        "interpretation": (
            "Unmasked wild-type marginal scores estimate "
            "model-assigned sequence plausibility, not measured "
            "protein stability."
        ),
    }

    with open(
        RESULTS_DIR / "experiment_metadata.json", "w"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nResults")
    print("=" * 55)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nSaved files:")
    print(RESULTS_DIR / "predictions.csv")
    print(RESULTS_DIR / "metrics.json")
    print(RESULTS_DIR / "experiment_metadata.json")


if __name__ == "__main__":
    main()
