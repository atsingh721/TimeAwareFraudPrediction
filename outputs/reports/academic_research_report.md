# Time-Aware Fraud Prediction: Academic Research Report

## 1. Research Question

> *"How does temporal variation in transaction behavior affect the predictive performance and generalization of machine learning models for online transaction fraud detection?"*

## 2. Dataset Provenance & Scale

- **Dataset:** IBM Synthetic AML Dataset (Dataset A - 45M Transactions, Feb 2021)
- **Provenance Note:** Provided by user at /Users/ashu/Downloads/AML-data-public/Dataset_A-45M_Transactions (Feb 2021)/trans_3000p2_list.txt.bz2 as an explicit alternative to the Kaggle IEEE-CIS Fraud Detection dataset.
- **Total Records Analyzed:** `45,406,931`
- **Genuine Transactions (`0`):** `45,351,508`
- **Illicit / Laundering Transactions (`1`):** `55,423` (`0.1221%` base rate)
- **Observed Timestamp Range:** `2019/01/01 00:00` to `2019/01/31 23:59` (`31` days)
- **Missingness:** `Amount Received` had `2,912` missing entries (`(null)`); `Amount Paid` had `513` missing entries; all other raw columns had `0` missing entries.

## 3. Leakage-Safe Experimental Methodology

1. **Global Chronological Ordering:** The raw archive was not monotonically ordered by timestamp; all 45.4M records were sorted chronologically into 31 daily Parquet partitions before feature extraction.
2. **Causal Historical Features:** Prior account/bank transaction counts, prior average amounts, and inter-transaction times were computed strictly from past observations (`t' < t`) across the full 45.4M-transaction stream, followed by a deterministic 10% chronological sample (`4,540,694` rows) preserving daily class priors.
3. **Strict Temporal Split:**
   - **Training (`≤ 2019-01-21`):** `2,574,989` rows
   - **Validation (`2019-01-22` – `2019-01-26`):** `320,037` rows (used for hyperparameter & decision-threshold selection)
   - **Held-Out Test (`2019-01-27` – `2019-01-31`):** `1,645,668` rows (5 sequential daily test windows)

## 4. Feature Set Comparison (Baseline vs. Enhanced)

| feature_set | split | pr_auc | roc_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (Transaction-Only) | Validation | 0.0351 | 0.8804 | 0.0837 | 0.1548 | 0.1086 |
| Baseline (Transaction-Only) | Chronological Test | 0.0149 | 0.9552 | 0.0229 | 0.2077 | 0.0412 |
| Enhanced (+Causal History) | Validation | 0.3282 | 0.9639 | 0.3569 | 0.5930 | 0.4456 |
| Enhanced (+Causal History) | Chronological Test | 0.3005 | 0.9678 | 0.3017 | 0.5968 | 0.4008 |

## 5. Experiments A & B: Random Split vs. Chronological Split

| experiment | model | pr_auc | roc_auc | precision | recall | f1 | fpr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B_Chronological | Logistic Regression | 0.2012 | 0.9816 | 0.2045 | 0.3810 | 0.2662 | 0.0009 |
| B_Chronological | Decision Tree | 0.1537 | 0.9340 | 0.1381 | 0.5444 | 0.2204 | 0.0020 |
| B_Chronological | Random Forest | 0.2483 | 0.9687 | 0.3022 | 0.4627 | 0.3656 | 0.0006 |
| B_Chronological | XGBoost | 0.3005 | 0.9678 | 0.3017 | 0.5968 | 0.4008 | 0.0008 |
| A_Random | Logistic Regression | 0.2451 | 0.9685 | 0.4507 | 0.3085 | 0.3663 | 0.0005 |
| A_Random | Decision Tree | 0.2852 | 0.9508 | 0.4776 | 0.3578 | 0.4091 | 0.0005 |
| A_Random | Random Forest | 0.3384 | 0.9756 | 0.3893 | 0.5062 | 0.4401 | 0.0010 |
| A_Random | XGBoost | 0.3558 | 0.9786 | 0.4195 | 0.5564 | 0.4784 | 0.0010 |

For the validation-selected best model (**XGBoost**), Random Split achieved Test PR-AUC = `0.3558` (ROC-AUC = `0.9786`), compared to Chronological Test PR-AUC = `0.3005` (ROC-AUC = `0.9678`).

## 6. Experiment C: Sequential Temporal Window Performance (XGBoost)

| window | total_count | positive_count | positive_rate_pct | pr_auc | roc_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2019-01-27 | 64,222 | 122 | 0.1900 | 0.2455 | 0.9492 | 0.2434 | 0.5328 | 0.3342 |
| 2019-01-28 | 157,649 | 349 | 0.2214 | 0.3890 | 0.9734 | 0.3395 | 0.7335 | 0.4642 |
| 2019-01-29 | 63,921 | 169 | 0.2644 | 0.3397 | 0.9609 | 0.3636 | 0.5917 | 0.4505 |
| 2019-01-30 | 63,681 | 157 | 0.2465 | 0.2652 | 0.9474 | 0.3282 | 0.5478 | 0.4105 |
| 2019-01-31 | 1,296,195 | 195 | 0.0150 | 0.1735 | 0.9655 | 0.2104 | 0.4359 | 0.2838 |

## 7. Experiment D: Statistical Drift Detection (PSI, KS & Chi-Squared)

| window | window_tx_count | window_positive_rate_pct | mean_psi | max_psi | num_significant_psi_features |
| --- | --- | --- | --- | --- | --- |
| 2019-01-22 | 63,907 | 0.2378 | 0.8578 | 13.7620 | 8 |
| 2019-01-23 | 64,068 | 0.2404 | 0.7709 | 11.1292 | 8 |
| 2019-01-24 | 64,273 | 0.2443 | 0.7251 | 10.0992 | 8 |
| 2019-01-25 | 63,713 | 0.2558 | 0.8818 | 13.6999 | 8 |
| 2019-01-26 | 64,076 | 0.2731 | 1.2789 | 13.2569 | 8 |
| 2019-01-27 | 64,222 | 0.1900 | 1.2822 | 13.2569 | 8 |
| 2019-01-28 | 157,649 | 0.2214 | 0.6857 | 9.8093 | 8 |
| 2019-01-29 | 63,921 | 0.2644 | 0.9000 | 13.7620 | 8 |
| 2019-01-30 | 63,681 | 0.2465 | 0.8090 | 11.1292 | 8 |
| 2019-01-31 | 1,296,195 | 0.0150 | 1.7849 | 12.8564 | 14 |

Feature drift (covariate shift via PSI / KS / Chi-squared) and label base-rate shifts (`window_positive_rate_pct`) are reported separately from predictive metric variation across windows.

## 8. Experiment E: Periodic Model Retraining (Future Period Jan 29 – Jan 31)

| strategy | train_rows | train_positives | pr_auc | roc_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original Historical (Jan 1-21) | 2,574,989 | 3,805 | 0.2457 | 0.9646 | 0.2880 | 0.5202 | 0.3707 |
| Expanding Retrained (Jan 1-27) | 2,959,248 | 4,728 | 0.2737 | 0.9764 | 0.3382 | 0.4453 | 0.3844 |
| Rolling 13-Day Retrained (Jan 15-27) | 1,045,653 | 2,115 | 0.3290 | 0.9692 | 0.2856 | 0.6161 | 0.3903 |

## 9. Explainable AI (SHAP Global Feature Importance — Top 10)

| feature | mean_abs_shap | mean_signed_shap |
| --- | --- | --- |
| log_from_acct_prior_tx | 1.1973 | 0.2581 |
| log_from_acct_secs_since_last | 0.9509 | -0.3634 |
| Payment Format_ACH | 0.9401 | -0.3409 |
| is_same_bank | 0.3403 | -0.3337 |
| from_acct_prior_avg_amt_log | 0.3224 | -0.1294 |
| log_to_acct_prior_tx | 0.2634 | -0.0748 |
| Payment Currency_US Dollar | 0.1834 | -0.0539 |
| Payment Format_Credit Card | 0.1736 | -0.0045 |
| log_from_bank_prior_tx | 0.1726 | -0.0662 |
| from_acct_amt_vs_prior_avg | 0.1483 | 0.0134 |

*Note: SHAP values capture statistical contributions learned by the predictive model and do not imply causal mechanisms.*

## 10. Limitations & Future Work

- The evaluated dataset is a 31-day synthetic virtual-world AML benchmark rather than multi-year production card-present/card-not-present logs.
- Interactive manual scoring uses an explicit 9-field transaction-level schema so single-row inference does not rely on unavailable historical account lookup stores; deploying full causal features online requires a low-latency streaming feature store (e.g., Redis/Feast).
- **Disclaimer:** This application is an academic research prototype and must not be used as the sole basis for real financial decisions.
