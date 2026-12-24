# Transaction Anomaly Detection

A reproducible, leakage-aware benchmark of statistical and unsupervised anomaly detectors for highly imbalanced transaction data. It compares Isolation Forest, One-Class SVM, a standardized-deviation baseline, and an IQR baseline using held-out data, normal-only model fitting, and thresholds calibrated without fraud labels.

> **Portfolio note:** This is an educational benchmark, not a production fraud decision system. Results are specific to these datasets and one fixed holdout; they are not evidence of live-world performance.

## Results

The benchmark uses a separate calibration partition of legitimate transactions to set a 1% target false-alarm rate. Reported metrics are computed only on the held-out test partition. Average precision (AP) is emphasized because accuracy is misleading at low fraud prevalence.

### Synthetic transactions

A group holdout prevents transactions from the same user appearing in both development and test sets. The detector is fitted only on normal training rows. Risk-score columns are deliberately excluded because they nearly encode the generated target.

| Method | Precision | Recall | F1 | Average precision | ROC AUC | Alerts / test rows |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.755 | 0.525 | 0.619 | 0.723 | 0.966 | 98 / 3,009 |
| One-Class SVM | 0.901 | 0.837 | 0.868 | 0.861 | 0.919 | 131 / 3,009 |
| Z-score baseline | 0.871 | 0.716 | 0.786 | 0.843 | 0.975 | 116 / 3,009 |
| IQR baseline | 0.924 | 0.688 | 0.789 | 0.650 | 0.843 | 105 / 3,009 |

Test fraud prevalence: **4.69%** (141 of 3,009). Split seed: 42. The synthetic `country` feature is excluded because the `NG` category in this dataset maps only to fraud.

### Credit-card transactions

Exact duplicate rows are removed. A chronological 60%/10%/30% fit/calibration/test split uses transaction time; model fitting and threshold calibration use normal transactions only. The RBF One-Class SVM is fitted on a deterministic sample of up to 5,000 normal training rows for computational practicality.

| Method | Precision | Recall | F1 | Average precision | ROC AUC | Alerts / test rows |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.044 | 0.290 | 0.077 | 0.033 | 0.942 | 698 / 85,118 |
| One-Class SVM | 0.094 | 0.692 | 0.166 | 0.073 | 0.946 | 784 / 85,118 |
| Z-score baseline | 0.058 | 0.411 | 0.102 | 0.037 | 0.923 | 753 / 85,118 |
| IQR baseline | 0.065 | 0.449 | 0.114 | 0.047 | 0.941 | 738 / 85,118 |

Test fraud prevalence: **0.126%** (107 of 85,118). At this prevalence, most alerts are false positives; the table makes that operational tradeoff visible rather than hiding it behind accuracy. Split seed: 42.

These are single holdout results, not cross-validation confidence estimates. The synthetic dataset contains strong label-dependent patterns and should be treated as a pipeline demonstration, not independent evidence of real-world generalization.

## Quick start

Python 3.10+ is recommended.

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the synthetic benchmark: `python anomaly_detection.py --dataset synthetic`.
4. Optionally add the credit-card CSV locally as described below, then run `python anomaly_detection.py --dataset creditcard`.
5. Run checks with `pytest -q`.

The script writes detailed metrics JSON and test-only predictions under `results/`. Predictions and local datasets are excluded from Git; the reproducible metric summaries are kept.

## Datasets

- **Synthetic transactions:** `synthetic_fraud_dataset.csv` is included in this repository. It has 10,000 rows, 1,000 users, 500 fraud labels, and no missing values. Transaction ID and user ID are not model features; user ID is used only to make the holdout group-aware. The artificial risk-score fields are not model features.
- **Credit-card fraud:** Download `creditcard.csv` from the [ULB/Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root. The 144 MB raw file is intentionally not committed: it exceeds GitHub's 100 MB per-file limit, and users should follow the source's terms for access and redistribution. The source data has 284,807 rows, 492 fraud labels, and 1,081 duplicate rows; after duplicate removal, this project evaluates 283,726 rows with 473 fraud labels.

## Methodology

- **Leakage controls:** `Class`/`is_fraud` is used only for partition selection and final evaluation. It is never passed to a detector. Preprocessing is fitted on the normal training partition. Synthetic `device_risk_score` and `ip_risk_score` are excluded because they are near-direct proxies for the generated label; `country` is excluded because one country maps exclusively to fraud. Identifier columns are excluded.
- **Splits:** Synthetic data uses user-grouped development/test and fit/calibration splits. Credit-card data uses chronological partitions by `Time`. The calibration and test partitions are disjoint from training.
- **Unsupervised detectors:** Isolation Forest and RBF One-Class SVM are fitted on normal training examples. Numeric columns are standardized and categorical columns are one-hot encoded. Anomaly scores are oriented so larger means more anomalous.
- **Thresholding:** Each method's threshold is the 99th percentile of its scores on the separate normal-only calibration partition. No fraud labels are used to tune a threshold.
- **Baselines:** Z-score is the maximum absolute standardized deviation across numeric features, with mean and standard deviation estimated on normal training rows. IQR counts numeric features outside training-set 1.5×IQR fences. Their score thresholds use the same normal calibration partition.
- **Metrics:** Precision, recall, F1, average precision, ROC AUC, confusion counts, and alert counts are reported. Average precision summarizes the precision-recall curve; ROC AUC should be interpreted alongside AP for rare fraud.

## Repository contents

- `anomaly_detection.py` — reusable benchmark and command-line interface.
- `tests/` — unit tests for group isolation, normal-only fitting partitions, and metric calculation.
- `results/` — reproducible held-out metric summaries; row-level predictions are ignored.
- `IsolationForest.ipynb`, `OneClassSVM.ipynb`, `ZscoreIQR.ipynb`, `Untitled.ipynb` — original exploratory notebooks. Treat these as historical exploration; use the script-generated benchmark above as the validated comparison.
- `Anomaly_Detection_Report.md` — detailed project report and caveats.

## Limitations and next steps

- One group holdout and fixed seed do not quantify uncertainty; repeated grouped/temporal backtests should be added before comparing small differences.
- A 1% calibration false-alarm target is a design choice, not a business optimum. The temporal data can drift, so the realized test alert rate may differ.
- The synthetic data has conspicuous engineered patterns; excellent results there do not imply real fraud-detection capability.
- The credit-card test contains only 107 fraud cases, and all methods have low precision. Production work would need cost-based thresholding, drift monitoring, stronger temporal validation, and human review.
- Standardized-deviation and IQR baselines are simple anomaly heuristics; they are not supervised classifiers.

## License and attribution

The credit-card data is not redistributed here; consult its source for access, attribution, and license requirements. Add an explicit repository license before reusing this project's code or data. No production or financial decisions should rely on these results.
