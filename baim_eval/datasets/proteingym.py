
"""Load and validate ProteinGym substitution assays."""

from pathlib import Path
import re

import pandas as pd


REQUIRED_COLUMNS = {
    "mutant",
    "mutated_sequence",
    "DMS_score",
    "DMS_score_bin",
}

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def parse_mutations(mutant: str) -> list[tuple[str, int, str]]:
    """Parse ProteinGym notation such as A36C or A36C:V40D."""
    if not isinstance(mutant, str) or not mutant:
        raise ValueError(f"Invalid mutant identifier: {mutant!r}")

    parsed = []

    for token in mutant.split(":"):
        match = re.fullmatch(r"([A-Z])(\d+)([A-Z])", token)

        if not match:
            raise ValueError(f"Invalid mutation notation: {token}")

        wt, position, alt = match.groups()
        position = int(position)

        if wt not in AMINO_ACIDS or alt not in AMINO_ACIDS:
            raise ValueError(f"Non-standard amino acid in mutation: {token}")

        if wt == alt:
            raise ValueError(f"Identity substitution is not allowed: {token}")

        if position < 1:
            raise ValueError(f"Invalid mutation position: {token}")

        parsed.append((wt, position, alt))

    positions = [position for _, position, _ in parsed]

    if len(positions) != len(set(positions)):
        raise ValueError(f"Multiple substitutions at the same position: {mutant}")

    return parsed


def validate_variant(
    mutant: str,
    mutated_sequence: str,
    reference_sequence: str,
) -> None:
    """Verify a variant identifier and sequence against the reference."""
    mutations = parse_mutations(mutant)

    if len(mutated_sequence) != len(reference_sequence):
        raise ValueError(f"{mutant}: sequence length differs from reference")

    expected = list(reference_sequence)

    for wt, position, alt in mutations:
        if position > len(reference_sequence):
            raise ValueError(f"{mutant}: mutation position exceeds sequence length")

        index = position - 1

        if reference_sequence[index] != wt:
            raise ValueError(
                f"{mutant}: expected {wt} at position {position}, "
                f"found {reference_sequence[index]}"
            )

        expected[index] = alt

    expected_sequence = "".join(expected)

    if mutated_sequence != expected_sequence:
        raise ValueError(f"{mutant}: mutated sequence does not match identifier")


def load_proteingym_assay(
    csv_path: str | Path,
    reference_sequence: str,
    single_mutants_only: bool = True,
) -> pd.DataFrame:
    """
    Load a ProteinGym assay and validate its variant sequences.

    Returns a copy of the original records with an additional
    mutation_count column. Original scores and labels are preserved.
    """
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Assay CSV not found: {csv_path}")

    if not reference_sequence:
        raise ValueError("Reference sequence cannot be empty")

    reference_sequence = reference_sequence.strip().upper()

    if not set(reference_sequence).issubset(AMINO_ACIDS):
        raise ValueError("Reference contains non-standard amino acids")

    df = pd.read_csv(csv_path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required dataset columns contain missing values")

    if df["mutant"].duplicated().any():
        duplicates = df.loc[df["mutant"].duplicated(), "mutant"].tolist()
        raise ValueError(f"Duplicate mutant identifiers: {duplicates[:10]}")

    if not pd.api.types.is_numeric_dtype(df["DMS_score"]):
        raise ValueError("DMS_score must be numeric")

    if not df["DMS_score"].map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    ).all():
        raise ValueError("DMS_score contains non-finite values")

    labels = set(df["DMS_score_bin"].unique())

    if not labels.issubset({0, 1}):
        raise ValueError(f"Unexpected binary labels: {labels}")

    mutation_counts = []

    for _, row in df.iterrows():
        mutations = parse_mutations(row["mutant"])

        validate_variant(
            mutant=row["mutant"],
            mutated_sequence=row["mutated_sequence"],
            reference_sequence=reference_sequence,
        )

        mutation_counts.append(len(mutations))

    df = df.copy()
    df["mutation_count"] = mutation_counts

    if single_mutants_only:
        df = df[df["mutation_count"] == 1].copy()

    return df.reset_index(drop=True)
