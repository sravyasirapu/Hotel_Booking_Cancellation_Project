from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/final_model.pkl")
TRAIN_DATA_PATH = Path("data/processed/train.csv")

TARGET = "is_canceled"
VALID_CLASSES = {0, 1}


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Final model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_data():
    assert TRAIN_DATA_PATH.exists(), f"Training data not found at {TRAIN_DATA_PATH}"
    df = pd.read_csv(TRAIN_DATA_PATH)
    return df.drop(columns=[TARGET]).head(3)


def test_model_pipeline_structure(model):
    """Ensure the saved model has a prediction interface."""
    assert hasattr(model, "predict"), "Model must have predict() method"


def test_single_row_inference(model, sample_data):
    """Test inference on one hotel booking."""
    sample = sample_data.iloc[[0]]

    pred = model.predict(sample)

    assert len(pred) == 1
    assert pred[0] in VALID_CLASSES


def test_batch_inference_and_probabilities(model, sample_data):
    """Test batch inference and probability distributions."""
    preds = model.predict(sample_data)

    assert len(preds) == 3

    for prediction in preds:
        assert prediction in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(sample_data)

        assert probas.shape == (3, 2)

        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model, sample_data):
    """Ensure identical inputs produce identical predictions."""
    sample = sample_data.iloc[[0]]

    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]

    assert pred_1 == pred_2