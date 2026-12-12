
"""Classical ML baseline for the BBC1 ProteinGym assay.

Predicts continuous DMS_score using mutation-level features.
Residue position is deliberately excluded from the features.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


SPLIT_DIR = Path("data/proteingym/processed/bbc1_splits")
RESULTS_DIR = Path("results/bbc1_classical")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Approximate amino-acid physicochemical descriptors.
# These are fixed biochemical features, not learned from assay labels.
AA_PROPERTIES = {
    "A": (1.8,  0.0,  88.6),
    "C": (2.5,  0.0, 108.5),
    "D": (-3.5, -1.0, 111.1),
    "E": (-3.5, -1.0, 138.4),
    "F": (2.8,  0.0, 189.9),
    "G": (-0.4,  0.0,  60.1),
    "H": (-3.2,  0.1, 153.2),
    "I": (4.5,  0.0, 166.7),
    "K": (-3.9,  1.0, 168.6),
    "L": (3.8,  0.0, 166.7),
    "M": (1.9,  0.0, 162.9),
    "N": (-3.5,  0.0, 114.1),
    "P": (-1.6,  0.0, 112.7),
    "Q": (-3.5,  0.0, 143.8),
    "R": (-4.5,  1.0, 173.4),
    "S": (-0.8,  0.0,  89.0),
    "T": (-0.7,  0.0, 116.1),
    "V": (4.2,  0.0, 140.0),
    "W": (-0.9,  0.0, 227.8),
    "Y": (-1.3,  0.0, 193.6),
}


def extract_features(mutant: str) -> dict:
    """Extract position-independent features for a single substitution."""

    import re

    match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mutant)

    if not match:
        raise ValueError(f"Expected a single substitution: {mutant}")

    wt, _position, alt = match.groups()

    if wt not in AA_PROPERTIES or alt not in AA_PROPERTIES:
        raise ValueError(f"Unsupported amino acid in {mutant}")

    wt_hydro, wt_charge, wt_volume = AA_PROPERTIES[wt]
    alt_hydro, alt_charge, alt_volume = AA_PROPERTIES[alt]

    return {
        # Categorical substitution identity.
        "substitution": f"{wt}>{alt}",

        # Changes in physicochemical properties.
        "delta_hydrophobicity": alt_hydro - wt_hydro,
        "delta_charge": alt_charge - wt_charge,
        "delta_volume": alt_volume - wt_volume,

        # Original residue properties.
        "wt_hydrophobicity": wt_hydro,
        "wt_charge": wt_charge,
        "wt_volume": wt_volume,

        # Alternative residue properties.
        "alt_hydrophobicity": alt_hydro,
        "alt_charge": alt_charge,
        "alt_volume": alt_volume,
    }


def load_split(name: str) -> pd.DataFrame:
    path = SPLIT_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing split: {path}")

    return pd.read_csv(path)


def evaluate(model, X, y):
    predictions = model.predict(X)

    correlation = spearmanr(y, predictions).statistic

    return {
        "spearman": float(correlation),
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
    }


def main():
    train = load_split("train")
    validation = load_split("validation")

    print("BBC1 Classical ML Baseline")
    print("=" * 50)

    print("Train variants:", len(train))
    print("Validation variants:", len(validation))
    print("Target: DMS_score")
    print("Features: substitution identity and physicochemical properties")
    print("Residue position: excluded")

    vectorizer = DictVectorizer(sparse=True)

    X_train = vectorizer.fit_transform(
        [extract_features(m) for m in train["mutant"]]
    )

    X_validation = vectorizer.transform(
        [extract_features(m) for m in validation["mutant"]]
    )

    y_train = train["DMS_score"].to_numpy()
    y_validation = validation["DMS_score"].to_numpy()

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

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)

        metrics = evaluate(model, X_validation, y_validation)

        results.append({
            "model": name,
            **metrics,
        })

        print(f"\n{name}")
        print(f"  Spearman: {metrics['spearman']:.4f}")
        print(f"  MAE:      {metrics['mae']:.4f}")
        print(f"  RMSE:     {metrics['rmse']:.4f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False,
    )

    print("\nSaved results:")
    print(RESULTS_DIR / "validation_results.csv")

    print("\nValidation comparison:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
