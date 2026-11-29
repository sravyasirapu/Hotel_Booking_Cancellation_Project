"""Hotel booking data drift monitoring for production inference.

Compares production inference logs with the processed training data using
the Kolmogorov-Smirnov (KS) two-sample test.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

TARGET_COLUMN = "is_canceled"
NON_FEATURE_COLUMNS = {"is_canceled"}
METADATA_COLUMNS = {"timestamp", "predicted_class", "predicted_probability"}


def get_feature_columns(reference_df):
    """Return numeric model-input columns, excluding the prediction target."""
    return [
        col for col in reference_df.select_dtypes(include=[np.number]).columns
        if col not in NON_FEATURE_COLUMNS
    ]


def load_inference_logs(log_path=INFERENCE_LOG_PATH, feature_columns=None):
    """Load inference logs and ensure the expected columns exist."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=["timestamp", *(feature_columns or []),
                                     "predicted_class", "predicted_probability"])
    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=["timestamp", *(feature_columns or []),
                                         "predicted_class", "predicted_probability"])

    expected = ["timestamp", *(feature_columns or []),
                "predicted_class", "predicted_probability"]
    for col in expected:
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(input_df, prediction, probabilities=None,
                  log_path=INFERENCE_LOG_PATH, feature_columns=None):
    """Append one hotel-booking prediction and its input features to the log."""
    if input_df.empty:
        raise ValueError("input_df must contain at least one row.")

    if feature_columns is None:
        feature_columns = [
            col for col in input_df.select_dtypes(include=[np.number]).columns
            if col != TARGET_COLUMN
        ]

    row = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **{col: pd.to_numeric(input_df[col].iloc[0], errors="coerce")
           for col in feature_columns if col in input_df.columns},
        "predicted_class": str(prediction),
        "predicted_probability": (
            float(max(probabilities)) if probabilities is not None
            and len(probabilities) > 0 else np.nan
        ),
    }
    columns = ["timestamp", *feature_columns, "predicted_class",
               "predicted_probability"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).reindex(columns=columns).to_csv(
        log_path, mode="a", index=False,
        header=not log_path.exists() or log_path.stat().st_size == 0
    )


def generate_sample_inferences(reference_df, n_samples=50, drift=False,
                               log_path=INFERENCE_LOG_PATH):
    """Create demonstration inference logs by sampling the hotel training data."""
    feature_columns = get_feature_columns(reference_df)
    if not feature_columns:
        raise ValueError("No numeric feature columns found in reference data.")

    rng = np.random.RandomState(42)
    sample = reference_df.sample(
        n=min(n_samples, len(reference_df)), replace=n_samples > len(reference_df),
        random_state=42
    )[feature_columns].reset_index(drop=True)

    if len(sample) < n_samples:
        extra = reference_df.sample(
            n=n_samples - len(sample), replace=True, random_state=43
        )[feature_columns].reset_index(drop=True)
        sample = pd.concat([sample, extra], ignore_index=True)

    if drift:
        # Shift a subset of numeric features to simulate changed production traffic.
        for col in feature_columns[:max(1, len(feature_columns) // 3)]:
            spread = float(sample[col].std())
            if np.isfinite(spread) and spread > 0:
                sample[col] = sample[col] + spread * 2.0

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc)
         - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]
    sample.insert(0, "timestamp", timestamps)
    sample["predicted_class"] = "sample"
    sample["predicted_probability"] = np.nan

    log_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(log_path, index=False)
    print(f"Generated {len(sample)} sample inference logs (drift={drift}) at: {log_path}")
    return sample


def analyze_drift(reference_df, current_df, feature_columns=None,
                  p_value_threshold=0.05, dataset_drift_threshold=0.5):
    """Run a KS two-sample test for each numeric feature."""
    feature_columns = feature_columns or get_feature_columns(reference_df)
    features_report = {}
    drifted_count = 0

    for col in feature_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        drifted_count += int(is_drift)
        features_report[col] = {
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    total_features = len(features_report)
    drift_share = drifted_count / total_features if total_features else 0.0
    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": int(len(reference_df)),
        "current_samples": int(len(current_df)),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": bool(
            total_features > 0 and drift_share >= dataset_drift_threshold
        ),
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report, output_path=DRIFT_HTML_PATH):
    """Write a simple standalone HTML drift dashboard."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"
    color = "#dc2626" if report["dataset_drift_detected"] else "#16a34a"
    cards = []
    for feature, item in report["features"].items():
        feature_color = "#dc2626" if item["drift_detected"] else "#16a34a"
        cards.append(
            f"<tr><td>{feature}</td><td style='color:{feature_color}'>"
            f"{'DRIFT' if item['drift_detected'] else 'PASS'}</td>"
            f"<td>{item['p_value']:.5f}</td><td>{item['ks_statistic']:.5f}</td>"
            f"<td>{item['reference_mean']:.3f}</td><td>{item['current_mean']:.3f}</td>"
            f"<td>{item['mean_shift']:+.3f}</td></tr>"
        )
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Hotel Booking Data Drift Report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;background:#f8fafc;color:#172033}}
main{{max-width:1100px;margin:auto;background:white;padding:24px;border-radius:12px}}
h1{{margin-top:0}}.status{{font-weight:bold;color:{color}}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}
th{{background:#f1f5f9}}</style></head><body><main>
<h1>Hotel Booking Production Data Drift</h1>
<p class="status">{status}</p><p>Generated: {report['timestamp']}</p>
<p>Reference rows: {report['reference_samples']} |
Inference rows: {report['current_samples']} |
Drifted features: {report['drifted_features']} / {report['total_features']} |
Drift share: {report['drift_share_pct']}%</p>
<table><tr><th>Feature</th><th>Status</th><th>p-value</th><th>KS statistic</th>
<th>Reference mean</th><th>Current mean</th><th>Mean shift</th></tr>
{''.join(cards)}</table></main></body></html>"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report, output_path=DRIFT_ALERT_MD_PATH):
    """Write a Markdown summary suitable for an alert or report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status = ("🚨 HIGH PRIORITY: HOTEL BOOKING DATA DRIFT DETECTED"
              if report["dataset_drift_detected"]
              else "✅ HOTEL BOOKING DATA DISTRIBUTION HEALTHY")
    lines = [
        f"# {status}", "",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Drifted features:** {report['drifted_features']} / {report['total_features']}",
        f"- **Drift share:** {report['drift_share_pct']}%",
        f"- **Reference samples:** {report['reference_samples']}",
        f"- **Inference samples:** {report['current_samples']}", "",
        "| Feature | Status | p-value | KS statistic | Reference mean | Current mean | Mean shift |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for feature, item in report["features"].items():
        state = "DRIFT" if item["drift_detected"] else "PASS"
        lines.append(
            f"| {feature} | {state} | {item['p_value']:.5f} | "
            f"{item['ks_statistic']:.5f} | {item['reference_mean']:.3f} | "
            f"{item['current_mean']:.3f} | {item['mean_shift']:+.3f} |"
        )
    lines.extend(["", ""])
    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")
    return content


def send_drift_alert(report, webhook_url=None):
    """Send a basic JSON webhook alert when drift is detected."""
    if not report.get("dataset_drift_detected"):
        return False
    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("No webhook configured; Markdown alert was generated instead.")
        return False

    payload = {
        "text": (
            "Hotel booking data drift detected: "
            f"{report['drifted_features']}/{report['total_features']} features drifted "
            f"({report['drift_share_pct']}%)."
        )
    }
    request = urllib.request.Request(
        target_url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            print(f"Alert delivered (HTTP {response.status}).")
            return True
    except Exception as exc:
        print(f"Warning: webhook alert failed: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Check hotel booking production data drift against training data."
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH)
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH)
    parser.add_argument("--generate-sample-data", action="store_true")
    parser.add_argument("--simulate-drift", action="store_true")
    parser.add_argument("--fail-on-drift", action="store_true")
    parser.add_argument("--webhook-url", type=str, default=None)
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"Error: Reference data not found at {args.reference}. Run dvc repro first.")
        sys.exit(1)

    reference_df = pd.read_csv(args.reference)
    feature_columns = get_feature_columns(reference_df)
    if not feature_columns:
        print("Error: No numeric feature columns found in reference training data.")
        sys.exit(1)

    logs_df = load_inference_logs(args.logs, feature_columns)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if not args.generate_sample_data and not args.simulate_drift:
            print("Inference logs are empty or contain fewer than 5 rows; generating sample logs.")
        logs_df = generate_sample_inferences(
            reference_df, n_samples=50, drift=args.simulate_drift, log_path=args.logs
        )

    report = analyze_drift(reference_df, logs_df, feature_columns=feature_columns)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_JSON_PATH.write_text(json.dumps(report, indent=4), encoding="utf-8")
    render_html_report(report)
    generate_alert_markdown(report)
    if report["dataset_drift_detected"]:
        send_drift_alert(report, args.webhook_url)

    print("\n=== Hotel Booking Data Drift Report ===")
    print("Status:", "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} "
          f"({report['drift_share_pct']}%)")
    for feature, item in report["features"].items():
        print(f" - {feature}: {'DRIFT' if item['drift_detected'] else 'OK'} "
              f"(p={item['p_value']:.5f}, KS={item['ks_statistic']:.5f})")
    print(f"Saved: {DRIFT_JSON_PATH}")
    print(f"Saved: {DRIFT_HTML_PATH}")
    print(f"Saved: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
