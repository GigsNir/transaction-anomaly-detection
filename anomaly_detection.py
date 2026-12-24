"""Leakage-aware anomaly detection benchmark for transaction datasets."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM

RANDOM_STATE = 42
CALIBRATION_FALSE_ALARM_RATE = 0.01
OCSVM_MAX_FIT_ROWS = 5_000
SCORE_BATCH_SIZE = 4_096


@dataclass
class DataSplits:
    features: pd.DataFrame
    labels: pd.Series
    fit_indices: np.ndarray
    calibration_indices: np.ndarray
    test_indices: np.ndarray
    split_description: str


def load_dataset(path: Path, dataset: str) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Load a dataset and return features, labels, numeric and categorical columns."""
    frame = pd.read_csv(path)
    target = "is_fraud" if dataset == "synthetic" else "Class"
    if target not in frame:
        raise ValueError(f"Expected target column {target!r} in {path}.")
    if frame[target].isna().any():
        raise ValueError(f"Target column {target!r} contains missing values.")

    frame = frame.drop_duplicates().reset_index(drop=True)
    labels = frame.pop(target).astype(int)
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"Target column {target!r} must contain only 0 and 1.")

    # These synthetic risk scores are near-direct proxies for the generated label,
    # and are deliberately excluded to avoid evaluating the generator's rule.
    excluded = {"transaction_id", "user_id", "country", "device_risk_score", "ip_risk_score"}
    features = frame.drop(columns=[c for c in excluded if c in frame.columns])
    categorical = features.select_dtypes(include=["object", "category", "bool", "str"]).columns.tolist()
    numeric = features.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric and not categorical:
        raise ValueError("No usable feature columns were found.")
    return features, labels, numeric, categorical


def make_splits(
    features: pd.DataFrame, labels: pd.Series, dataset: str, original_frame: pd.DataFrame | None = None
) -> DataSplits:
    """Create disjoint fit, calibration, and test partitions without random row leakage."""
    if dataset == "synthetic":
        if original_frame is None or "user_id" not in original_frame:
            raise ValueError("The synthetic dataset requires user_id for group-aware splitting.")
        groups = original_frame["user_id"].reset_index(drop=True)
        outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_STATE)
        train_idx, test_idx = next(outer.split(features, labels, groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
        fit_local, calibration_local = next(
            inner.split(features.iloc[train_idx], labels.iloc[train_idx], groups.iloc[train_idx])
        )
        fit_idx = train_idx[fit_local]
        calibration_idx = train_idx[calibration_local]
        description = "70/30 user-group holdout; 80/20 group split of development set for fit/calibration"
    else:
        if "Time" not in features:
            raise ValueError("The credit-card dataset requires its Time column for chronological splitting.")
        ordered = np.argsort(features["Time"].to_numpy(), kind="stable")
        fit_end = int(len(ordered) * 0.60)
        calibration_end = int(len(ordered) * 0.70)
        fit_idx, calibration_idx, test_idx = (
            ordered[:fit_end],
            ordered[fit_end:calibration_end],
            ordered[calibration_end:],
        )
        description = "Chronological 60/10/30 fit/calibration/test split by transaction Time"

    # Novelty detection is trained only on legitimate transactions. Labels are not model inputs.
    fit_idx = fit_idx[labels.iloc[fit_idx].to_numpy() == 0]
    calibration_idx = calibration_idx[labels.iloc[calibration_idx].to_numpy() == 0]
    if len(fit_idx) < 10 or len(calibration_idx) < 10:
        raise ValueError("Too few normal examples in fit or calibration partition.")
    return DataSplits(features, labels, fit_idx, calibration_idx, test_idx, description)


def _build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def _batched_scores(estimator: Any, values: Any) -> np.ndarray:
    """Get larger-is-more-anomalous scores, bounding OCSVM kernel memory use."""
    scores: list[np.ndarray] = []
    for start in range(0, values.shape[0], SCORE_BATCH_SIZE):
        batch = values[start : start + SCORE_BATCH_SIZE]
        if isinstance(estimator, OneClassSVM):
            normality = estimator.score_samples(batch)
        else:
            normality = estimator.score_samples(batch)
        scores.append(-np.asarray(normality, dtype=float))
    return np.concatenate(scores)


def _metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "flagged": int(predictions.sum()),
        "test_rows": int(len(labels)),
        "fraud_rows": int(labels.sum()),
    }


def run_benchmark(dataset: str, data_path: Path, output_dir: Path) -> dict[str, Any]:
    raw = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    target = "is_fraud" if dataset == "synthetic" else "Class"
    if target not in raw:
        raise ValueError(f"Expected target column {target!r} in {data_path}.")
    has_user_groups = dataset == "synthetic" and "user_id" in raw
    features, labels, numeric, categorical = load_dataset(data_path, dataset)
    # load_dataset applies the same stable duplicate removal as raw.
    splits = make_splits(features, labels, dataset, raw if has_user_groups else None)

    fit_X = features.iloc[splits.fit_indices]
    calibration_X = features.iloc[splits.calibration_indices]
    test_X = features.iloc[splits.test_indices]
    fit_y = labels.iloc[splits.fit_indices].to_numpy()
    test_y = labels.iloc[splits.test_indices].to_numpy()

    preprocessor = _build_preprocessor(numeric, categorical)
    transformed_fit = preprocessor.fit_transform(fit_X)
    transformed_calibration = preprocessor.transform(calibration_X)
    transformed_test = preprocessor.transform(test_X)
    if hasattr(transformed_fit, "toarray"):
        transformed_fit = transformed_fit.toarray()
        transformed_calibration = transformed_calibration.toarray()
        transformed_test = transformed_test.toarray()

    if len(fit_y) > OCSVM_MAX_FIT_ROWS:
        rng = np.random.default_rng(RANDOM_STATE)
        selected = np.sort(rng.choice(len(fit_y), size=OCSVM_MAX_FIT_ROWS, replace=False))
        svm_fit = transformed_fit[selected]
        svm_note = f"Fit on reproducible random sample of {OCSVM_MAX_FIT_ROWS:,} normal training rows (RBF scalability limit)."
    else:
        svm_fit = transformed_fit
        svm_note = "Fit on all normal training rows."

    model_specs = {
        "isolation_forest": IsolationForest(
            n_estimators=300,
            contamination="auto",
            max_samples="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "one_class_svm": OneClassSVM(kernel="rbf", nu=0.05, gamma="scale", cache_size=1024),
    }
    results: dict[str, Any] = {}
    prediction_frame = pd.DataFrame({
        "row_index": splits.test_indices,
        "actual_fraud": test_y,
    })

    for name, estimator in model_specs.items():
        training_values = svm_fit if name == "one_class_svm" else transformed_fit
        estimator.fit(training_values)
        calibration_scores = _batched_scores(estimator, transformed_calibration)
        threshold = float(np.quantile(calibration_scores, 1 - CALIBRATION_FALSE_ALARM_RATE, method="higher"))
        test_scores = _batched_scores(estimator, transformed_test)
        results[name] = _metrics(test_y, test_scores, threshold)
        results[name]["notes"] = svm_note if name == "one_class_svm" else ""
        prediction_frame[f"{name}_score"] = test_scores
        prediction_frame[f"{name}_predicted_fraud"] = (test_scores > threshold).astype(int)

    # Statistical baselines are fit on normal training data only; the maximum per-feature
    # deviation is calibrated on a separate normal-only partition for a 1% false-alarm target.
    if numeric:
        numeric_fit = fit_X[numeric].astype(float)
        numeric_cal = calibration_X[numeric].astype(float)
        numeric_test = test_X[numeric].astype(float)
        means = numeric_fit.mean()
        stds = numeric_fit.std(ddof=0).replace(0, 1.0)
        z_cal = ((numeric_cal - means).abs() / stds).max(axis=1).to_numpy()
        z_test = ((numeric_test - means).abs() / stds).max(axis=1).to_numpy()
        z_threshold = float(np.quantile(z_cal, 1 - CALIBRATION_FALSE_ALARM_RATE, method="higher"))
        results["z_score"] = _metrics(test_y, z_test, z_threshold)
        results["z_score"]["notes"] = "Max absolute standardized numeric-feature deviation; fit/calibrated on normal training data."
        prediction_frame["z_score"] = z_test
        prediction_frame["z_score_predicted_fraud"] = (z_test > z_threshold).astype(int)

        q1, q3 = numeric_fit.quantile(0.25), numeric_fit.quantile(0.75)
        spread = (q3 - q1).replace(0, np.inf)
        iqr_cal = (((numeric_cal < q1 - 1.5 * spread) | (numeric_cal > q3 + 1.5 * spread)).sum(axis=1)).to_numpy()
        iqr_test = (((numeric_test < q1 - 1.5 * spread) | (numeric_test > q3 + 1.5 * spread)).sum(axis=1)).to_numpy()
        iqr_threshold = float(np.quantile(iqr_cal, 1 - CALIBRATION_FALSE_ALARM_RATE, method="higher"))
        results["iqr"] = _metrics(test_y, iqr_test, iqr_threshold)
        results["iqr"]["notes"] = "Count of numeric features outside training-set 1.5×IQR fences; threshold calibrated on normal data."
        prediction_frame["iqr_score"] = iqr_test
        prediction_frame["iqr_predicted_fraud"] = (iqr_test > iqr_threshold).astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(output_dir / f"{dataset}_test_predictions.csv", index=False)
    summary: dict[str, Any] = {
        "dataset": dataset,
        "data_path": data_path.name,
        "rows_after_duplicate_removal": int(len(features)),
        "fraud_rate_overall": float(labels.mean()),
        "features": {
            "numeric": numeric,
            "categorical": categorical,
            "excluded_identifiers": [c for c in ["transaction_id", "user_id"] if c in raw.columns],
            "excluded_proxy_features": [
                c for c in ["country", "device_risk_score", "ip_risk_score"] if c in raw.columns
            ],
        },
        "split": splits.split_description,
        "normal_fit_rows": int(len(splits.fit_indices)),
        "normal_calibration_rows": int(len(splits.calibration_indices)),
        "test_fraud_rate": float(test_y.mean()),
        "calibration_false_alarm_target": CALIBRATION_FALSE_ALARM_RATE,
        "random_state": RANDOM_STATE,
        "results": results,
    }
    with (output_dir / f"{dataset}_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "creditcard"], default="synthetic")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    default_path = Path("synthetic_fraud_dataset.csv" if args.dataset == "synthetic" else "creditcard.csv")
    data_path = args.data_path or default_path
    summary = run_benchmark(args.dataset, data_path, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
