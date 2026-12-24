import numpy as np
import pandas as pd
from pathlib import Path

from anomaly_detection import _metrics, load_dataset, make_splits

ROOT = Path(__file__).resolve().parents[1]


def test_group_split_keeps_users_disjoint_and_training_normal_only():
    frame = pd.DataFrame(
        {
            "user_id": np.repeat(np.arange(100), 10),
            "amount": np.tile(np.arange(10), 100).astype(float),
        }
    )
    labels = pd.Series(np.tile([0] * 9 + [1], 100))
    splits = make_splits(frame[["amount"]], labels, "synthetic", frame)

    fit_users = set(frame.iloc[splits.fit_indices]["user_id"])
    calibration_users = set(frame.iloc[splits.calibration_indices]["user_id"])
    test_users = set(frame.iloc[splits.test_indices]["user_id"])
    assert fit_users.isdisjoint(calibration_users)
    assert fit_users.isdisjoint(test_users)
    assert calibration_users.isdisjoint(test_users)
    assert labels.iloc[splits.fit_indices].eq(0).all()
    assert labels.iloc[splits.calibration_indices].eq(0).all()
    assert len(splits.test_indices) > 0


def test_metrics_use_anomaly_score_and_threshold_consistently():
    metrics = _metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.8, 0.9]), 0.5)
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["average_precision"] == 1.0


def test_creditcard_split_is_chronological_and_partitions_are_disjoint():
    features = pd.DataFrame({"Time": np.arange(1_000), "amount": np.arange(1_000, dtype=float)})
    labels = pd.Series(np.tile([0, 0, 0, 1], 250))
    splits = make_splits(features, labels, "creditcard")

    assert max(splits.fit_indices) < min(splits.calibration_indices)
    assert max(splits.calibration_indices) < min(splits.test_indices)
    assert set(splits.fit_indices).isdisjoint(splits.calibration_indices)
    assert set(splits.calibration_indices).isdisjoint(splits.test_indices)
    assert labels.iloc[splits.fit_indices].eq(0).all()
    assert labels.iloc[splits.calibration_indices].eq(0).all()


def test_synthetic_target_proxies_and_identifiers_are_excluded():
    features, labels, numeric, categorical = load_dataset(
        ROOT / "synthetic_fraud_dataset.csv", "synthetic"
    )
    assert len(features) == len(labels) == 10_000
    assert set(numeric) == {"amount", "hour"}
    assert set(categorical) == {"transaction_type", "merchant_category"}
    assert not {
        "country", "device_risk_score", "ip_risk_score", "user_id", "transaction_id"
    } & set(features)
