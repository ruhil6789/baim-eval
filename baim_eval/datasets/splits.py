
"""Reproducible position-grouped splits for single-mutant assays."""

import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def mutation_position(mutant: str) -> int:
    """Extract the reference residue position from a single mutation."""
    match = re.fullmatch(r"[A-Z](\d+)[A-Z]", mutant)

    if not match:
        raise ValueError(f"Expected a single mutation, got: {mutant}")

    return int(match.group(1))


def position_grouped_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split variants by mutation position into train, validation and test."""

    if df["mutant"].duplicated().any():
        raise ValueError("Duplicate mutation identifiers found")

    groups = df["mutant"].map(mutation_position)

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed,
    )

    train_idx, remaining_idx = next(
        first_split.split(df, groups=groups)
    )

    remaining = df.iloc[remaining_idx].copy()
    remaining_groups = groups.iloc[remaining_idx]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed,
    )

    val_idx, test_idx = next(
        second_split.split(remaining, groups=remaining_groups)
    )

    train = df.iloc[train_idx].copy()
    validation = remaining.iloc[val_idx].copy()
    test = remaining.iloc[test_idx].copy()

    train_positions = set(train["mutant"].map(mutation_position))
    val_positions = set(validation["mutant"].map(mutation_position))
    test_positions = set(test["mutant"].map(mutation_position))

    assert train_positions.isdisjoint(val_positions)
    assert train_positions.isdisjoint(test_positions)
    assert val_positions.isdisjoint(test_positions)

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )
