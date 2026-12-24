# Anomaly Detection on Imbalanced Transaction Data

## Executive summary

This project compares four unsupervised anomaly-detection approaches on a synthetic transaction dataset and the ULB credit-card fraud dataset. The benchmark now uses disjoint training, normal-only calibration, and held-out test data. Fraud labels are excluded from model inputs and are only used to keep training/calibration normal and to evaluate the final test partition.

This is a reproducible educational benchmark, not a production fraud model. Results are one fixed holdout, not cross-validation estimates or evidence of live-world performance.

## Data

- **Synthetic transactions:** 10,000 rows, 1,000 users, 500 frauds (5.00%). There are no missing values or duplicate rows. User ID is used only for group-aware partitioning; identifiers and the generated device/IP risk scores are excluded from features. The risk scores are near-direct proxies for the synthetic target. The test split contains 3,009 rows and 141 frauds (4.69%).
- **Credit-card transactions:** 284,807 source rows, 492 frauds, and 1,081 duplicate rows. Exact duplicates are removed, leaving 283,726 rows and 473 frauds (0.167%). A chronological split uses 60%/10%/30% fit/calibration/test partitions. Normal-only fit and calibration sizes are 169,893 and 28,349; the test has 85,118 rows and 107 frauds (0.126%). The CSV is not included in the repository because it exceeds GitHub's 100 MB file limit; see the README for its source and download instructions.

## Evaluation protocol

- Synthetic data: user-grouped 70/30 development/test partition, followed by a group-aware 80/20 fit/calibration split inside development data. No user's transactions cross those partitions.
- Credit-card data: chronological 60/10/30 fit/calibration/test partition based on `Time`.
- All detectors are fit using legitimate rows in the fit partition. Thresholds are set using the 99th percentile of scores from legitimate rows in the separate calibration partition. Test labels are never used to set a threshold.
- Numeric features are standardized and categorical features are one-hot encoded. Preprocessing is fitted on fit data only. Synthetic `device_risk_score` and `ip_risk_score` and identifier columns are excluded.
- One-Class SVM uses an RBF kernel and is fit on at most 5,000 normal training rows for practical runtime on the larger dataset.
- Z-score uses maximum absolute standardized deviation across numeric features, with parameters learned from normal fit data. IQR counts numeric features outside fit-set 1.5×IQR fences. These are simple statistical baselines, not supervised classifiers.
- Random seed: 42. The implementation and CLI are in `anomaly_detection.py`; run `pytest -q` for unit checks.

## Held-out results

Average precision (AP) and alert counts are important with rare events; accuracy alone would hide the false-alert burden. The threshold is chosen on calibration data and remains fixed for the test set.

### Synthetic test set (3,009 rows; fraud prevalence 4.69%)

| Method | Precision | Recall | F1 | Average precision | ROC AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.755 | 0.525 | 0.619 | 0.723 | 0.966 | 98 |
| One-Class SVM | 0.901 | 0.837 | 0.868 | 0.861 | 0.919 | 131 |
| Z-score | 0.871 | 0.716 | 0.786 | 0.843 | 0.975 | 116 |
| IQR | 0.924 | 0.688 | 0.789 | 0.650 | 0.843 | 105 |

### Credit-card test set (85,118 rows; fraud prevalence 0.126%)

| Method | Precision | Recall | F1 | Average precision | ROC AUC | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.044 | 0.290 | 0.077 | 0.033 | 0.942 | 698 |
| One-Class SVM | 0.094 | 0.692 | 0.166 | 0.073 | 0.946 | 784 |
| Z-score | 0.058 | 0.411 | 0.102 | 0.037 | 0.923 | 753 |
| IQR | 0.065 | 0.449 | 0.114 | 0.047 | 0.941 | 738 |

On the credit-card test set, only 107 of 85,118 transactions are fraudulent. Every method produces many false alerts relative to true detections. The results illustrate that high ROC AUC does not guarantee useful precision at very low prevalence. No method is claimed as a production winner.

## Interpretation and caveats

1. The synthetic dataset is artificial and contains strong label-dependent patterns. Its country `NG` contains 100 fraud labels and zero normal rows; country and the near-direct device/IP risk-score proxies are excluded from the detector. Even after excluding these shortcuts, its performance should not be generalized to real fraud.
2. The benchmark is one group/temporal holdout with fixed parameters and one 1% calibration false-alarm target. Repeated backtests, uncertainty intervals, and business-cost-based threshold selection are needed for a robust comparison.
3. Credit-card time drift may change the realized alert rate. There are only 107 frauds in its test partition; point estimates are uncertain.
4. Anomaly detection flags unusual transactions, not necessarily fraud. Human review and domain constraints would be required before any operational use.
5. The original notebooks are exploratory work. Their historical cell-level outputs and earlier in-sample metrics are not the benchmark results above; use the script-generated results for a reproducible comparison.

## Reproduction

Install dependencies with `pip install -r requirements.txt`, then run `python anomaly_detection.py --dataset synthetic`. For credit-card data, download the source CSV separately and run `python anomaly_detection.py --dataset creditcard`. The script saves a JSON metrics summary and row-level test predictions under `results/`; predictions and raw credit-card data are ignored by Git.

## Attribution and responsible use

The credit-card dataset is from the ULB/Kaggle Credit Card Fraud Detection dataset. It is not redistributed here; consult its source for access and licensing terms. Add a repository license before reusing project code. This project is not suitable for financial, compliance, or production decisions.
