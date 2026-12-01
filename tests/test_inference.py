
import numpy as np
import pytest

from om_implementation.inference import (
    validate_eeg_input,
    predict_eeg
)


class DummyModel:

    input_shape = (None, 64, 513)

    def predict(self, data, batch_size=32, verbose=0):

        probabilities = np.zeros((len(data), 4))

        probabilities[:, 0] = 0.70
        probabilities[:, 1] = 0.10
        probabilities[:, 2] = 0.10
        probabilities[:, 3] = 0.10

        return probabilities


def test_valid_single_trial():

    model = DummyModel()

    eeg = np.zeros((64, 513), dtype=np.float32)

    result = validate_eeg_input(eeg, model)

    assert result.shape == (1, 64, 513)


def test_valid_batch():

    model = DummyModel()

    eeg = np.zeros((5, 64, 513), dtype=np.float32)

    result = validate_eeg_input(eeg, model)

    assert result.shape == (5, 64, 513)


def test_invalid_shape():

    model = DummyModel()

    eeg = np.zeros((32, 100), dtype=np.float32)

    with pytest.raises(ValueError):

        validate_eeg_input(eeg, model)


def test_nan_input():

    model = DummyModel()

    eeg = np.zeros((64, 513), dtype=np.float32)

    eeg[0, 0] = np.nan

    with pytest.raises(ValueError):

        validate_eeg_input(eeg, model)


def test_empty_input():

    model = DummyModel()

    eeg = np.array([])

    with pytest.raises(ValueError):

        validate_eeg_input(eeg, model)


def test_prediction_output():

    model = DummyModel()

    eeg = np.zeros((64, 513), dtype=np.float32)

    stats = {
        "method": "test"
    }

    def identity_normalization(data, stats, name):
        return data

    import om_implementation.inference as inference

    original = inference.apply_normalization

    try:

        inference.apply_normalization = identity_normalization

        result = predict_eeg(
            eeg,
            model=model,
            stats=stats
        )

        assert result["predicted_index"] == 0
        assert result["predicted_class"] in inference.CLASS_NAMES
        assert 0 <= result["confidence"] <= 1

    finally:

        inference.apply_normalization = original
