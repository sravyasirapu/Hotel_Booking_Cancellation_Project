
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import (
    get_feature_columns,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


FEATURE_COLUMNS = [
    "lead_time",
    "adr",
    "adults",
]


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"

    input_sample = pd.DataFrame(
        [[120, 100.50, 2]],
        columns=FEATURE_COLUMNS,
    )

    log_inference(
        input_sample,
        1,
        [0.10, 0.90],
        log_path=test_log,
        feature_columns=FEATURE_COLUMNS,
    )

    assert test_log.exists()

    logged_df = pd.read_csv(test_log)

    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == 1
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["predicted_probability"] == 0.90


def test_get_feature_columns():
    """Verify numeric feature selection excludes the target column."""
    df = pd.DataFrame({
        "lead_time": [10, 20],
        "adr": [100.0, 200.0],
        "is_canceled": [0, 1],
        "hotel": ["Resort Hotel", "City Hotel"],
    })

    features = get_feature_columns(df)

    assert "lead_time" in features
    assert "adr" in features
    assert "is_canceled" not in features
    assert "hotel" not in features


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    rng = np.random.RandomState(42)

    data = {
        col: rng.normal(100, 10, 100)
        for col in FEATURE_COLUMNS
    }

    ref_df = pd.DataFrame(data)
    curr_df = ref_df.copy()

    report = analyze_drift(
        ref_df,
        curr_df,
        feature_columns=FEATURE_COLUMNS,
    )

    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts are detected by the KS test."""
    rng = np.random.RandomState(42)

    ref_data = {
        col: rng.normal(100, 5, 150)
        for col in FEATURE_COLUMNS
    }

    curr_data = {
        col: rng.normal(150, 5, 150)
        for col in FEATURE_COLUMNS
    }

    ref_df = pd.DataFrame(ref_data)
    curr_df = pd.DataFrame(curr_data)

    report = analyze_drift(
        ref_df,
        curr_df,
        feature_columns=FEATURE_COLUMNS,
    )

    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURE_COLUMNS)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert Markdown is written correctly."""
    alert_path = tmp_path / "test_alert.md"

    rng = np.random.RandomState(42)

    ref_df = pd.DataFrame({
        col: rng.normal(100, 5, 100)
        for col in FEATURE_COLUMNS
    })

    curr_df = pd.DataFrame({
        col: rng.normal(150, 5, 100)
        for col in FEATURE_COLUMNS
    })

    report = analyze_drift(
        ref_df,
        curr_df,
        feature_columns=FEATURE_COLUMNS,
    )

    md_text = generate_alert_markdown(
        report,
        output_path=alert_path,
    )

    assert alert_path.exists()
    assert "HOTEL BOOKING DATA DRIFT DETECTED" in md_text
    assert "Drifted features" in md_text
    assert "KS statistic" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify send_drift_alert handles missing webhook gracefully."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": 3,
        "total_features": 3,
        "drift_share_pct": 100.0,
    }

    result = send_drift_alert(report, webhook_url=None)

    assert result is False
