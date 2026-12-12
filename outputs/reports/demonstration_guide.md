# Project Demonstration Guide

## 1. Local Launch

```bash
source .venv/bin/activate
# On macOS without Homebrew libomp:
export DYLD_LIBRARY_PATH="$(pwd)/.venv/lib/python3.14/site-packages/sklearn/.dylibs"
streamlit run app/app.py
```

## 2. Live Walkthrough Sequence

1. **Executive Overview (`app.py`):** Show `45,406,931` total records, `0.1221%` laundering base rate, and best chronological model (**XGBoost**).
2. **Page 1 — Data Overview:** Highlight the Jan 31 end-of-month transaction spike (`12.96M` rows in one day) and `(null)` missing-value handling.
3. **Page 2 — Fraud Analysis:** Contrast high-risk channels (`ACH`, `Cash`) against `Reinvestment` (`0` positives).
4. **Page 3 — Model Performance:** Walk through PR-AUC vs. Accuracy under class imbalance, inspect the confusion matrix, and review SHAP global drivers.
5. **Page 4 — Temporal Analysis:** Contrast Random Split (Exp A) vs. Chronological Split (Exp B), sequential test days (Exp C), and Retraining (Exp E).
6. **Page 5 — Drift Detection:** Show PSI/KS shifts on Jan 31 alongside label base-rate shift and model metrics.
7. **Page 6 — Fraud Prediction:** Score a cross-currency `ACH` transaction live to view predicted risk probability, class, risk badge, and SHAP local explanation, or upload `app/assets/sample_batch_template.csv` for batch scoring.
