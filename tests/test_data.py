from pathlib import Path
import pandas as pd

RAW_DATA_PATH = Path("data/raw/hotel_bookings.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_TARGET = "is_canceled"
VALID_CLASSES = {0, 1}


def test_raw_dataset_exists_and_valid():
    """Verify raw Hotel Booking dataset exists and has expected columns."""
    assert RAW_DATA_PATH.exists()

    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 119390
    assert EXPECTED_TARGET in df.columns
    assert set(df[EXPECTED_TARGET].unique()) == VALID_CLASSES


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist and have consistent columns."""
    assert TRAIN_DATA_PATH.exists()
    assert TEST_DATA_PATH.exists()

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    assert len(train_df) > 0
    assert len(test_df) > 0

    assert train_df.columns.tolist() == test_df.columns.tolist()

    assert EXPECTED_TARGET in train_df.columns
    assert EXPECTED_TARGET in test_df.columns

    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLASSES

    assert not train_df.duplicated().any()
    assert not test_df.duplicated().any()