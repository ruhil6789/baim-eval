
import pandas as pd
import pytest

from baim_eval.datasets.proteingym import (
    load_proteingym_assay,
    parse_mutations,
    validate_variant,
)


REFERENCE = "ACDEFGHIKLMNPQRSTVWY"


def test_parse_single_mutation():
    assert parse_mutations("A1C") == [
        ("A", 1, "C"),
    ]


def test_parse_double_mutation():
    assert parse_mutations("A1C:D3A") == [
        ("A", 1, "C"),
        ("D", 3, "A"),
    ]


def test_invalid_mutation_notation():
    with pytest.raises(ValueError):
        parse_mutations("INVALID")


def test_validate_single_variant():
    validate_variant(
        "A1C",
        "CCDEFGHIKLMNPQRSTVWY",
        REFERENCE,
    )


def test_validate_double_variant():
    validate_variant(
        "A1C:D3A",
        "CCAEFGHIKLMNPQRSTVWY",
        REFERENCE,
    )


def test_reject_wrong_sequence():
    with pytest.raises(ValueError):
        validate_variant(
            "A1C",
            "ACDEFGHIKLMNPQRSTVWY",
            REFERENCE,
        )


def test_load_single_mutants_only(tmp_path):
    data = pd.DataFrame({
        "mutant": ["A1C", "A1C:D3A"],
        "mutated_sequence": [
            "CCDEFGHIKLMNPQRSTVWY",
            "CCAEFGHIKLMNPQRSTVWY",
        ],
        "DMS_score": [0.5, 0.2],
        "DMS_score_bin": [1, 1],
    })

    path = tmp_path / "assay.csv"
    data.to_csv(path, index=False)

    result = load_proteingym_assay(
        path,
        reference_sequence=REFERENCE,
        single_mutants_only=True,
    )

    assert len(result) == 1
    assert result.iloc[0]["mutant"] == "A1C"
    assert result.iloc[0]["mutation_count"] == 1


def test_load_all_mutants(tmp_path):
    data = pd.DataFrame({
        "mutant": ["A1C", "A1C:D3A"],
        "mutated_sequence": [
            "CCDEFGHIKLMNPQRSTVWY",
            "CCAEFGHIKLMNPQRSTVWY",
        ],
        "DMS_score": [0.5, 0.2],
        "DMS_score_bin": [1, 1],
    })

    path = tmp_path / "assay.csv"
    data.to_csv(path, index=False)

    result = load_proteingym_assay(
        path,
        reference_sequence=REFERENCE,
        single_mutants_only=False,
    )

    assert len(result) == 2
    assert result["mutation_count"].tolist() == [1, 2]
