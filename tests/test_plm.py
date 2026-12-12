
import numpy as np
import pytest

from baim_eval.plm import ESM2Adapter, MockPLM


def test_mock_embedding_is_deterministic():
    model = MockPLM(seed=42)

    sequence = "MKTAYIAKQRQISFVKSHFSRQ"

    first = model.pooled_embedding(sequence)
    second = model.pooled_embedding(sequence)

    np.testing.assert_array_equal(first, second)


def test_mock_zero_shot_identical_sequence_is_zero():
    model = MockPLM()

    sequence = "MKTAYIAKQRQISFVKSHFSRQ"

    assert model.zero_shot_score(sequence, sequence) == 0.0


@pytest.mark.parametrize(
    "sequence",
    [
        "",
        "MKTX",
        "MKT123",
    ],
)
def test_esm_rejects_invalid_sequences(sequence):
    with pytest.raises(ValueError):
        ESM2Adapter._validate_sequence(sequence)


def test_esm_normalizes_sequence():
    result = ESM2Adapter._validate_sequence(" mktay ")
    assert result == "MKTAY"


def test_esm_rejects_non_string():
    with pytest.raises(TypeError):
        ESM2Adapter._validate_sequence(None)
